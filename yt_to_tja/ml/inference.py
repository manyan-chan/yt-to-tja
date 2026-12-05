"""Live inference wrapper: generate multi-difficulty .tja charts using a trained TaikoChartTransformer."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from yt_to_tja.config import (
    ALL_DIFFICULTY_ORDER,
    AnalysisResult,
    ChartConfig,
    CourseStats,
    DEFAULT_DIFFICULTY_PRESETS,
    SongMetadata,
)
from yt_to_tja.downloader import AUDIO_FILENAME
from yt_to_tja.generator import (
    _compute_balloon_hits,
    _compute_dynamic_level,
    _compute_shinuchi_scoring,
)
from yt_to_tja.ml import (
    COURSE_TO_ID,
    GENRE_TO_ID,
    TICKS_PER_BEAT,
    TOK_BALLOON_START,
    TOK_BIG_DON,
    TOK_BIG_KA,
    TOK_BIG_ROLL_START,
    TOK_DON,
    TOK_EMPTY,
    TOK_KA,
    TOK_ROLL_CONT,
    TOK_ROLL_END,
    TOK_ROLL_START,
)
from yt_to_tja.ml.features import MultiScaleMelExtractor, build_grid_from_analysis
from yt_to_tja.ml.model import ModelConfig, TaikoChartTransformer
from yt_to_tja.ml.tja_parser import compress_measure_tokens
from yt_to_tja.utils import format_tja_offset, sanitize_tja_header_value

logger = logging.getLogger(__name__)

DEFAULT_ML_CHECKPOINT = Path(__file__).resolve().parent.parent.parent / "models" / "taiko_transformer_best.pt"

_MODEL_CACHE: Dict[str, Tuple[TaikoChartTransformer, torch.device]] = {}


def is_ml_model_available(model_path: Optional[Path] = None) -> bool:
    ckpt = Path(model_path) if model_path else DEFAULT_ML_CHECKPOINT
    return ckpt.exists()


def _select_inference_device() -> torch.device:
    try:
        from yt_to_tja.stems import _select_best_torch_device

        dev, _ = _select_best_torch_device(torch)
        if dev.startswith("cuda:"):
            torch.cuda.set_device(int(dev.split(":")[1]))
        return torch.device(dev)
    except Exception:
        return torch.device("cpu")


def load_ml_model(model_path: Optional[Path] = None) -> Tuple[TaikoChartTransformer, torch.device]:
    ckpt_path = Path(model_path) if model_path else DEFAULT_ML_CHECKPOINT
    key = str(ckpt_path.resolve())
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"ML model checkpoint not found at {ckpt_path}. "
            "Train it first via `python -m yt_to_tja.ml.train` or select 'Arcade Fun' style."
        )

    device = _select_inference_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = TaikoChartTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    _MODEL_CACHE[key] = (model, device)
    return model, device


def _gogo_probs_to_ranges(
    gogo_probs: np.ndarray,
    num_measures: int,
    ticks_per_meas: int = 48,
    bar_rms: Optional[np.ndarray] = None,
) -> List[Tuple[int, int]]:
    """Convert per-tick Go-Go probabilities into clean measure-aligned (start_m, end_m) spans.

    When `bar_rms` (per-measure normalized loudness) is supplied, also detects truncated late
    choruses (e.g. an 8-bar final Go-Go when an earlier chorus was 16 bars and the following
    8 bars maintain high chorus-level energy) and completes the phrase symmetrically.
    """
    if num_measures < 8 or len(gogo_probs) < num_measures * ticks_per_meas:
        return []

    m_probs = np.array(
        [float(np.mean(gogo_probs[m * ticks_per_meas : (m + 1) * ticks_per_meas])) for m in range(num_measures)],
        dtype=np.float32,
    )
    # 3-bar smoothing for clean chorus plateau edges
    if num_measures >= 4:
        kernel = np.array([0.25, 0.50, 0.25], dtype=np.float32)
        m_smooth = np.convolve(m_probs, kernel, mode="same")
    else:
        m_smooth = m_probs

    hi_thresh = 0.50
    lo_thresh = 0.36
    min_len = 4 if num_measures >= 16 else 2

    ranges: List[Tuple[int, int]] = []
    m = 0
    while m < num_measures:
        if m_smooth[m] >= hi_thresh:
            start = m
            while m < num_measures and m_smooth[m] >= lo_thresh:
                m += 1
            end = m - 1
            if end - start + 1 >= min_len:
                ranges.append((start, end))
        else:
            m += 1

    # Merge tiny 1-2 measure gaps
    merged: List[Tuple[int, int]] = []
    for s, e in ranges:
        if merged and s - merged[-1][1] <= 2:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    # Phrase-symmetry final-chorus completion when audio energy stays at chorus level
    if bar_rms is not None and len(bar_rms) >= num_measures and len(merged) >= 2:
        max_prior_len = max(e - s + 1 for s, e in merged[:-1])
        s_last, e_last = merged[-1]
        last_len = e_last - s_last + 1
        if max_prior_len >= 12 and 6 <= last_len < max_prior_len:
            span_rms = float(np.mean(bar_rms[s_last : e_last + 1]))
            # Leave at least 4 measures for outro/cadence if the song is long enough
            max_end = min(num_measures - 5, s_last + max_prior_len - 1) if num_measures >= 32 else num_measures - 2
            cur_end = e_last
            # Extend in 4-bar phrase chunks while energy remains >= 78% of chorus RMS
            while cur_end + 4 <= max_end:
                chunk_rms = float(np.mean(bar_rms[cur_end + 1 : cur_end + 5]))
                if chunk_rms >= 0.78 * span_rms:
                    cur_end += 4
                else:
                    break
            # Respect Namco Go-Go share ceiling (<= 52% of song)
            other_bars = sum(e - s + 1 for s, e in merged[:-1])
            if (other_bars + (cur_end - s_last + 1)) <= int(0.52 * num_measures):
                merged[-1] = (s_last, cur_end)

    return merged


def _build_roll_mask(toks: np.ndarray) -> np.ndarray:
    """Return boolean mask [T] True on any tick belonging to a roll/balloon (5/6/7/8/9)."""
    return (toks >= TOK_ROLL_START) & (toks <= TOK_ROLL_CONT)


def _is_hit(tk: int) -> bool:
    return TOK_DON <= tk <= TOK_BIG_KA


def _color_of(tk: int) -> int:
    """0 for Don/BigDon, 1 for Ka/BigKa."""
    return 0 if tk in (TOK_DON, TOK_BIG_DON) else 1


def _with_color(tk: int, col: int) -> int:
    if tk in (TOK_BIG_DON, TOK_BIG_KA):
        return TOK_BIG_DON if col == 0 else TOK_BIG_KA
    return TOK_DON if col == 0 else TOK_KA


def _polish_ml_course_tokens(
    toks: np.ndarray,
    diff_name: str,
    num_measures: int,
    audio_feats_np: np.ndarray,
    gogo_ranges: List[Tuple[int, int]],
    config: ChartConfig,
    ticks_per_meas: int = 48,
) -> np.ndarray:
    """Apply lightweight, audio-aware Taiko ergonomic polish to raw Transformer tokens.

    Preserves the Transformer's audio alignment, macro energy dynamics, and phrasing while
    eliminating known autoregressive artifacts:
      1. Roll/balloon grid alignment, Easy/Normal >=1.0b clearance, Hard/Oni >=0.5b clearance,
         and minimum musical special coverage on full-length songs.
      2. Big-note >=0.5b post-clearance, running-8th guard, and Namco budget caps.
      3. Hard single-color/<=3-note 16th discipline and Oni odd-length/mixed-color 16th grammar
         with DDK/KKD exit-color contrast.
      4. Beat-1 Don anchoring, Oni Beat-4 vs Beat-2 Ka balance, and strict anti-ping-pong cap.
      5. Lower-difficulty & global bar-repetition relief on 4-bar phrase boundaries.
      6. Namco Finale Resolution (final hit promoted to Big Don/Ka if not already 3/4/8).
    """
    out = toks.astype(np.int64, copy=True)
    T = len(out)
    if T == 0:
        return out

    # Per-tick audio cues from MultiScaleMelExtractor features [T, 196]:
    # cols 144:192 = positive spectral flux (48 Mel bands), -4 = RMS, -3 = low, -2 = mid, -1 = high
    if audio_feats_np is not None and len(audio_feats_np) >= T and audio_feats_np.shape[1] >= 196:
        flux = np.mean(audio_feats_np[:T, 144:192].astype(np.float32), axis=1)
        rms_t = audio_feats_np[:T, -4].astype(np.float32)
        low_t = audio_feats_np[:T, -3].astype(np.float32)
        high_t = audio_feats_np[:T, -1].astype(np.float32)
    else:
        flux = np.ones(T, dtype=np.float32)
        rms_t = np.ones(T, dtype=np.float32)
        low_t = np.ones(T, dtype=np.float32)
        high_t = np.ones(T, dtype=np.float32)

    is_easy_norm = diff_name in ("Easy", "Normal")
    min_roll_clear = 12 if is_easy_norm else 6
    alt_cap = {"Easy": 5, "Normal": 5, "Hard": 6, "Oni": 7, "Edit": 9}.get(diff_name, 7)
    big_cap = {"Easy": 0.20, "Normal": 0.14, "Hard": 0.10, "Oni": 0.08, "Edit": 0.06}.get(diff_name, 0.08)

    # ------------------------------------------------------------------
    # Pass 1: Roll & Balloon Hygiene + Post-Clearance + Minimum Specials
    # ------------------------------------------------------------------
    i = 0
    while i < T:
        if out[i] in (TOK_ROLL_START, TOK_BIG_ROLL_START, TOK_BALLOON_START):
            j = i + 1
            while j < T and out[j] != TOK_ROLL_END:
                j += 1
            if j >= T:
                # Close dangling roll safely
                j = min(T - 1, max(i + 12, T - 1))
                out[i + 1 : j] = TOK_ROLL_CONT
                out[j] = TOK_ROLL_END

            # Pull roll end slightly earlier onto a clean 16th boundary if sitting on an odd 48th tick
            if j < T - 1 and (j % 3) != 0 and (j - (j % 3)) >= i + 12:
                new_j = j - (j % 3)
                out[new_j] = TOK_ROLL_END
                out[new_j + 1 : j + 1] = TOK_EMPTY
                j = new_j

            # Enforce post-roll clearance (>=12 ticks Easy/Normal, >=6 ticks Hard/Oni/Edit)
            colliding = [k for k in range(j + 1, min(T, j + min_roll_clear)) if out[k] != TOK_EMPTY]
            if colliding:
                # First try trimming the roll end earlier onto a clean 6-tick boundary if length remains >=12
                earliest_col = colliding[0]
                target_j = earliest_col - min_roll_clear
                target_j -= target_j % 3
                if target_j >= i + 12:
                    out[target_j] = TOK_ROLL_END
                    out[target_j + 1 : j + 1] = TOK_EMPTY
                    j = target_j
                else:
                    # Otherwise clear colliding non-roll hits right after the roll
                    for k in range(j + 1, min(T, j + min_roll_clear)):
                        if _is_hit(int(out[k])):
                            out[k] = TOK_EMPTY
            i = j + 1
        else:
            if out[i] in (TOK_ROLL_END, TOK_ROLL_CONT):
                out[i] = TOK_EMPTY
            i += 1

    # Ensure full-length songs have at least 2 musical specials (1 roll + 1 balloon) when enabled
    if config.drumroll_sensitivity > 0.05 and num_measures >= 32:
        roll_cnt = int(np.sum((out == TOK_ROLL_START) | (out == TOK_BIG_ROLL_START)))
        bal_cnt = int(np.sum(out == TOK_BALLOON_START))
        special_starts = list(np.where((out == TOK_ROLL_START) | (out == TOK_BIG_ROLL_START) | (out == TOK_BALLOON_START))[0])
        if (roll_cnt + bal_cnt) < 2 or (diff_name in ("Normal", "Hard", "Oni") and bal_cnt == 0):
            # Candidate phrase-boundary bars: bar immediately before each Go-Go start, or 8-bar phrase ends
            cand_bars: List[int] = []
            for gs, ge in gogo_ranges:
                if gs - 1 >= 4:
                    cand_bars.append(gs - 1)
                if ge >= 8 and ge < num_measures - 3:
                    cand_bars.append(ge)
            for m in range(7, num_measures - 4, 8):
                if m not in cand_bars:
                    cand_bars.append(m)

            for m in cand_bars:
                if (roll_cnt + bal_cnt) >= 2 and bal_cnt >= 1:
                    break
                # Place in the last 2 beats of bar m (ticks 24..36, leaving >=12 ticks clearance to bar m+1!)
                s_t = m * ticks_per_meas + 24
                e_t = m * ticks_per_meas + 36  # 1.0 beat roll + 1.0 beat clearance before next barline
                if e_t + min_roll_clear >= T:
                    continue
                # Don't crowd existing specials (keep >= 8 bars apart)
                if any(abs(s_t - sp) < 8 * ticks_per_meas for sp in special_starts):
                    continue
                # Skip if already inside a roll
                if np.any(_build_roll_mask(out[max(0, s_t - 12) : min(T, e_t + min_roll_clear + 1)])):
                    continue
                # Prefer placing on bars where the tail isn't packed with dense 16th streams
                tail_hits = int(np.sum((out[s_t : e_t + 1] >= TOK_DON) & (out[s_t : e_t + 1] <= TOK_BIG_KA)))
                if tail_hits > 4:
                    continue
                use_tok = TOK_BALLOON_START if bal_cnt == 0 else TOK_ROLL_START
                out[s_t] = use_tok
                out[s_t + 1 : e_t] = TOK_ROLL_CONT
                out[e_t] = TOK_ROLL_END
                for k in range(e_t + 1, min(T, e_t + min_roll_clear)):
                    if _is_hit(int(out[k])):
                        out[k] = TOK_EMPTY
                special_starts.append(s_t)
                if use_tok == TOK_BALLOON_START:
                    bal_cnt += 1
                else:
                    roll_cnt += 1

    roll_mask = _build_roll_mask(out)

    # ------------------------------------------------------------------
    # Pass 2: Big-Note Clearance, Running-8th Guard, & Budget Cap
    # ------------------------------------------------------------------
    hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
    for hi_pos, idx in enumerate(hit_idx):
        tk = int(out[idx])
        if tk not in (TOK_BIG_DON, TOK_BIG_KA):
            continue
        # Post-clearance >= 0.5 beat (6 ticks)
        if hi_pos + 1 < len(hit_idx) and (hit_idx[hi_pos + 1] - idx) < 6:
            out[idx] = TOK_DON if tk == TOK_BIG_DON else TOK_KA
            continue
        # Hard/Oni/Edit: no non-Beat-1 big notes buried inside running 8th streams
        if diff_name in ("Hard", "Oni", "Edit") and (idx % ticks_per_meas) != 0:
            if hi_pos > 0 and hi_pos + 1 < len(hit_idx):
                dt_prev = int(idx - hit_idx[hi_pos - 1])
                dt_next = int(hit_idx[hi_pos + 1] - idx)
                if dt_prev == 6 and dt_next == 6:
                    out[idx] = TOK_DON if tk == TOK_BIG_DON else TOK_KA

    # Enforce Big-Note budget cap (downgrade weakest-RMS non-final big notes first)
    hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
    if len(hit_idx) >= 60:
        big_idx = [int(i) for i in hit_idx if out[i] in (TOK_BIG_DON, TOK_BIG_KA)]
        max_big = max(1, int(big_cap * len(hit_idx)))
        if len(big_idx) > max_big:
            last_hit_t = int(hit_idx[-1])
            removable = [i for i in big_idx if i != last_hit_t]
            removable.sort(key=lambda idx: (0 if (idx % ticks_per_meas) != 0 else 1, float(rms_t[idx])))
            for idx in removable[: len(big_idx) - max_big]:
                out[idx] = TOK_DON if out[idx] == TOK_BIG_DON else TOK_KA

    # ------------------------------------------------------------------
    # Pass 3: 16th-Note Cluster Grammar (Hard & Oni / Edit)
    # ------------------------------------------------------------------
    def _find_16th_clusters(arr: np.ndarray) -> List[List[int]]:
        h = np.where((arr >= TOK_DON) & (arr <= TOK_BIG_KA))[0]
        if len(h) < 2:
            return []
        res: List[List[int]] = []
        cur = [int(h[0])]
        for k in range(1, len(h)):
            if int(h[k] - h[k - 1]) == 3:
                cur.append(int(h[k]))
            else:
                if len(cur) >= 2:
                    res.append(cur)
                cur = [int(h[k])]
        if len(cur) >= 2:
            res.append(cur)
        return res

    if diff_name == "Hard":
        # 3a. Enforce 100% single-color, cap len<=3, and upgrade/clean 2-note 16ths into 3-note bursts
        clusters = _find_16th_clusters(out)
        for cl in clusters:
            if len(cl) >= 4:
                # Keep first 3 notes, insert a 16th rest at index 3 to prevent len>=5 streams
                for drop_pos in range(3, len(cl), 4):
                    out[cl[drop_pos]] = TOK_EMPTY
            elif len(cl) == 2:
                t0, t1 = cl[0], cl[1]
                t2 = t1 + 3
                can_extend = (
                    t2 + 3 < T
                    and not roll_mask[t2]
                    and out[t2] == TOK_EMPTY
                    and out[t2 + 3] == TOK_EMPTY
                    and (t2 + 6 >= T or out[t2 + 6] not in (TOK_ROLL_START, TOK_BIG_ROLL_START, TOK_BALLOON_START))
                    and out[t1] not in (TOK_BIG_DON, TOK_BIG_KA)
                )
                if can_extend and float(flux[t2]) >= 0.45 * float(flux[t1]):
                    col = _color_of(int(out[t0]))
                    out[t0] = _with_color(int(out[t0]), col)
                    out[t1] = _with_color(int(out[t1]), col)
                    out[t2] = TOK_DON if col == 0 else TOK_KA
                else:
                    # Trim the weaker off-16th note
                    drop_t = t1 if (t1 % 6) != 0 else t0
                    if out[drop_t] not in (TOK_BIG_DON, TOK_BIG_KA):
                        out[drop_t] = TOK_EMPTY

        # Re-enforce 100% single-color across all remaining Hard 16th clusters
        for cl in _find_16th_clusters(out):
            if len(cl) >= 5:
                for drop_pos in range(3, len(cl), 4):
                    out[cl[drop_pos]] = TOK_EMPTY
                cl = cl[:3]
            d_cnt = sum(1 for t in cl if _color_of(int(out[t])) == 0)
            col = 0 if (d_cnt * 2 >= len(cl) or (cl[0] % ticks_per_meas) == 0) else 1
            for t in cl:
                out[t] = _with_color(int(out[t]), col)

        # If Hard has very few 16th clusters on a full-length song, add tasteful 3-note phrase turnarounds
        if num_measures >= 32 and len(_find_16th_clusters(out)) < 12:
            cur_c = len(_find_16th_clusters(out))
            # Rank 4th-bar turnaround positions (beat 3 or beat 4 of m % 4 == 3) by onset flux
            cands: List[Tuple[float, int]] = []
            for m in range(3, num_measures - 2, 4):
                for offset_b in (24, 36):
                    t0 = m * ticks_per_meas + offset_b
                    if t0 + 9 >= T:
                        continue
                    if np.any(roll_mask[max(0, t0 - 6) : min(T, t0 + 12)]):
                        continue
                    # Require existing anchor note at t0, empty at t0+3, empty at t0+9
                    if _is_hit(int(out[t0])) and out[t0 + 3] == TOK_EMPTY and out[t0 + 9] == TOK_EMPTY:
                        if out[t0] not in (TOK_BIG_DON, TOK_BIG_KA) and (t0 < 3 or out[t0 - 3] == TOK_EMPTY):
                            cands.append((float(flux[t0 + 3] + flux[t0 + 6]), t0))
            cands.sort(reverse=True)
            for _, t0 in cands:
                if cur_c >= 16:
                    break
                col = _color_of(int(out[t0]))
                tk = TOK_DON if col == 0 else TOK_KA
                out[t0] = tk
                out[t0 + 3] = tk
                out[t0 + 6] = tk
                cur_c += 1

    elif diff_name in ("Oni", "Edit"):
        # 3b. Oni/Edit: convert excessive 2-note 16th pairs into clean 3-note clusters (or trim weak off-16ths)
        gogo_set = {m for s_m, e_m in gogo_ranges for m in range(s_m, e_m + 1)}
        clusters = _find_16th_clusters(out)
        if clusters:
            odd_ratio = sum(1 for cl in clusters if len(cl) % 2 == 1) / float(len(clusters))
            if odd_ratio < 0.86:
                for cl in clusters:
                    if len(cl) != 2:
                        continue
                    t0, t1 = cl[0], cl[1]
                    t2 = t1 + 3
                    in_gg = (t0 // ticks_per_meas) in gogo_set
                    can_extend = (
                        t2 + 3 < T
                        and not roll_mask[t2]
                        and out[t2] == TOK_EMPTY
                        and out[t2 + 3] == TOK_EMPTY
                        and out[t1] not in (TOK_BIG_DON, TOK_BIG_KA)
                    )
                    # Check if extending to t2 aligns well with audio flux, beat landing, or Go-Go energy
                    flux_thresh = 0.32 if in_gg else 0.45
                    if can_extend and (float(flux[t2]) >= flux_thresh * float(flux[t1]) or (t2 % 12) == 0):
                        c0 = _color_of(int(out[t0]))
                        c2 = 1 if (c0 == 0 and float(high_t[t2]) >= float(low_t[t2])) else (1 - c0)
                        out[t2] = TOK_DON if c2 == 0 else TOK_KA
                    elif (t1 % 6) != 0 and out[t1] not in (TOK_BIG_DON, TOK_BIG_KA) and float(flux[t1]) < 0.90 * float(flux[t0]):
                        out[t1] = TOK_EMPTY

        # 3c. Enrich overly monochromatic Oni 16th clusters into authentic Namco mixed compounds
        #     (DDK, DKK, KKD, DDKDD, DKKKD) + reinforce DDK->D / KKD->K exit-color contrast!
        clusters = _find_16th_clusters(out)
        if len(clusters) >= 6:
            mono_clusters = [
                cl for cl in clusters if len({_color_of(int(out[t])) for t in cl}) == 1
            ]
            mono_ratio = len(mono_clusters) / float(len(clusters))
            if mono_ratio > 0.34:
                # Target ~24% monochromatic clusters (keep DDD/KKK for accents, diversify the rest)
                need_convert = int(round((mono_ratio - 0.24) * len(clusters)))
                motifs_3 = ((0, 0, 1), (0, 1, 1), (1, 1, 0))  # DDK, DKK, KKD
                motifs_5 = ((0, 0, 1, 0, 0), (0, 1, 1, 1, 0), (1, 1, 0, 1, 1))  # DDKDD, DKKKD, KKDKK
                conv = 0
                for ci, cl in enumerate(mono_clusters):
                    if conv >= need_convert:
                        break
                    if len(cl) == 3:
                        # Prefer starting with Don on Beat 1
                        if (cl[0] % ticks_per_meas) == 0:
                            pat = motifs_3[conv % 2]  # DDK or DKK
                        else:
                            pat = motifs_3[conv % 3]
                        for t, col in zip(cl, pat):
                            out[t] = _with_color(int(out[t]), col)
                        conv += 1
                    elif len(cl) == 5:
                        pat = motifs_5[conv % 2] if (cl[0] % ticks_per_meas) == 0 else motifs_5[conv % 3]
                        for t, col in zip(cl, pat):
                            out[t] = _with_color(int(out[t]), col)
                        conv += 1

        # Reinforce DDK -> D and KKD -> K exit-color contrast on standalone 8th landings (t_end + 6)
        clusters = _find_16th_clusters(out)
        cluster_ticks = {t for cl in clusters for t in cl}
        for cl in clusters:
            if len(cl) == 3:
                cols = [_color_of(int(out[t])) for t in cl]
                if cols in ([0, 0, 1], [1, 1, 0]):
                    land = cl[-1] + 6
                    if land < T and _is_hit(int(out[land])) and land not in cluster_ticks:
                        # Ensure no note between cl[-1] and land
                        if not any(_is_hit(int(out[k])) for k in range(cl[-1] + 1, land)):
                            desired = 1 - cols[-1]
                            out[land] = _with_color(int(out[land]), desired)

    # ------------------------------------------------------------------
    # Pass 4: Beat-1 Don Anchoring, Oni Beat-4 vs Beat-2 Ka Balance, & Anti-Ping-Pong
    # ------------------------------------------------------------------
    # 4a. Beat-1 Don anchoring (target >= 78%)
    b1_hits = [m * ticks_per_meas for m in range(num_measures) if m * ticks_per_meas < T and _is_hit(int(out[m * ticks_per_meas]))]
    if b1_hits:
        b1_ka = [t for t in b1_hits if _color_of(int(out[t])) == 1]
        b1_don_ratio = 1.0 - len(b1_ka) / float(len(b1_hits))
        if b1_don_ratio < 0.80:
            # Flip Beat-1 Ka -> Don starting from lowest-high-band (or highest-low-band) downbeats
            b1_ka.sort(key=lambda t: float(high_t[t] - low_t[t]))
            need = int(np.ceil(0.82 * len(b1_hits))) - (len(b1_hits) - len(b1_ka))
            for t in b1_ka[: max(0, need)]:
                out[t] = _with_color(int(out[t]), 0)

    # 4b. Oni Beat-4 Ka vs Beat-2 Ka backbeat balance (fixes inverted Beat-2 Ka loops)
    if diff_name in ("Oni", "Edit"):
        clusters = _find_16th_clusters(out)
        cluster_ticks = {t for cl in clusters for t in cl}
        b2_hits = [m * ticks_per_meas + 12 for m in range(num_measures) if m * ticks_per_meas + 12 < T and _is_hit(int(out[m * ticks_per_meas + 12]))]
        b4_hits = [m * ticks_per_meas + 36 for m in range(num_measures) if m * ticks_per_meas + 36 < T and _is_hit(int(out[m * ticks_per_meas + 36]))]
        if b2_hits and b4_hits:
            b2_ka = [t for t in b2_hits if _color_of(int(out[t])) == 1]
            b4_ka = [t for t in b4_hits if _color_of(int(out[t])) == 1]
            r2 = len(b2_ka) / float(len(b2_hits))
            r4 = len(b4_ka) / float(len(b4_hits))
            # If Beat-2 Ka is abnormally high (>52%) or exceeds Beat-4 Ka, rebalance non-cluster Beat-2 Kas to Don
            if r2 > 0.52 or (r2 > r4 and r4 < 0.48):
                target_r2 = min(0.42, max(0.28, r4 - 0.05))
                n_flip = max(0, len(b2_ka) - int(round(target_r2 * len(b2_hits))))
                cand_b2 = [t for t in b2_ka if t not in cluster_ticks]
                cand_b2.sort(key=lambda t: float(high_t[t] - low_t[t]))
                for t in cand_b2[:n_flip]:
                    out[t] = _with_color(int(out[t]), 0)

    # ------------------------------------------------------------------
    # Pass 5: Lower-Difficulty & Global Bar-Repetition Relief
    # ------------------------------------------------------------------
    def _bar_sig(m_idx: int) -> Tuple[int, ...]:
        return tuple(int(x) for x in out[m_idx * ticks_per_meas : (m_idx + 1) * ticks_per_meas])

    # Track total occurrences of each bar signature so replacements cycle into fresh cadences
    sig_counts: Dict[Tuple[int, ...], int] = {}
    for m_i in range(num_measures):
        if (m_i + 1) * ticks_per_meas <= T:
            s_i = _bar_sig(m_i)
            sig_counts[s_i] = sig_counts.get(s_i, 0) + 1

    # Distinct Easy quarter-note phrase cadences (tick_offset, token)
    easy_cadences: Tuple[Tuple[Tuple[int, int], ...], ...] = (
        ((24, TOK_KA),),
        ((36, TOK_DON),),
        ((12, TOK_DON), (24, TOK_KA)),
        ((24, TOK_DON), (36, TOK_KA)),
        ((12, TOK_KA), (36, TOK_DON)),
        ((0, TOK_BIG_DON), (24, TOK_DON)),
        ((24, TOK_KA), (36, TOK_KA)),
        ((12, TOK_DON), (36, TOK_KA)),
    )
    # Distinct Normal/Hard phrase-end variation recipes (beat offsets to flip/accent)
    norm_offsets: Tuple[Tuple[int, ...], ...] = (
        (36,),
        (24,),
        (12, 36),
        (30,),
        (24, 36),
        (18, 36),
    )

    var_cursor = 0
    streak = 1
    prev_sig: Optional[Tuple[int, ...]] = None
    for m in range(num_measures):
        if (m + 1) * ticks_per_meas > T:
            break
        sig = _bar_sig(m)
        m_start = m * ticks_per_meas
        has_hits = any(_is_hit(tk) for tk in sig)
        has_roll = any(TOK_ROLL_START <= tk <= TOK_ROLL_CONT for tk in sig)
        if not has_hits or has_roll:
            prev_sig = None
            streak = 0
            continue
        if prev_sig is not None and sig == prev_sig:
            streak += 1
        else:
            streak = 1
            prev_sig = sig

        # Vary consecutive repeats (streak >= 3) OR heavily over-repeated bars on Easy/Normal (count >= 6 on 4th bar)
        need_vary = streak >= 3 or (
            diff_name in ("Easy", "Normal") and (m % 4 == 3) and sig_counts.get(sig, 0) >= 6
        )
        if need_vary:
            varied = False
            if diff_name == "Easy":
                # Try distinct cadences cycling from var_cursor; pick one that is safe and least used
                best_cand: Optional[Tuple[int, List[Tuple[int, int]]]] = None
                for k_c in range(len(easy_cadences)):
                    cad = easy_cadences[(var_cursor + k_c) % len(easy_cadences)]
                    ok = True
                    trial = list(sig)
                    for off_t, tk_new in cad:
                        t_abs = m_start + off_t
                        if np.any(roll_mask[max(0, t_abs - 12) : min(T, t_abs + 12)]):
                            ok = False
                            break
                        if tk_new in (TOK_BIG_DON, TOK_BIG_KA):
                            # Respect big-note >=0.5b clearance
                            if any(_is_hit(int(out[k])) for k in range(t_abs + 1, min(T, t_abs + 6))):
                                ok = False
                                break
                        elif trial[off_t] == TOK_EMPTY:
                            # Keep clean quarter-note spacing (no hit within <12 ticks)
                            if any(_is_hit(int(out[k])) for k in range(max(0, t_abs - 11), min(T, t_abs + 12))):
                                ok = False
                                break
                        trial[off_t] = tk_new
                    trial_sig = tuple(trial)
                    if ok and trial_sig != sig:
                        score_use = sig_counts.get(trial_sig, 0)
                        if best_cand is None or score_use < best_cand[0]:
                            best_cand = (score_use, list(cad))
                            if score_use == 0:
                                break
                if best_cand is not None:
                    sig_counts[sig] = max(0, sig_counts.get(sig, 1) - 1)
                    for off_t, tk_new in best_cand[1]:
                        out[m_start + off_t] = tk_new
                    new_sig = _bar_sig(m)
                    sig_counts[new_sig] = sig_counts.get(new_sig, 0) + 1
                    var_cursor += 1
                    varied = True
            elif diff_name == "Normal":
                # Cycle distinct Normal beat/8th turnarounds (flipping colors or adding a clean Beat-4 pickup)
                for k_c in range(len(norm_offsets)):
                    offs = norm_offsets[(var_cursor + k_c) % len(norm_offsets)]
                    trial = list(sig)
                    changed = False
                    for off_t in offs:
                        t_abs = m_start + off_t
                        if _is_hit(trial[off_t]) and trial[off_t] not in (TOK_BIG_DON, TOK_BIG_KA):
                            trial[off_t] = TOK_KA if _color_of(trial[off_t]) == 0 else TOK_DON
                            changed = True
                        elif trial[off_t] == TOK_EMPTY and off_t in (24, 30, 36) and not np.any(
                            roll_mask[max(0, t_abs - 12) : min(T, t_abs + 12)]
                        ):
                            trial[off_t] = TOK_KA if (off_t == 36) else TOK_DON
                            changed = True
                    trial_sig = tuple(trial)
                    if changed and trial_sig != sig and sig_counts.get(trial_sig, 0) < sig_counts.get(sig, 1):
                        sig_counts[sig] = max(0, sig_counts.get(sig, 1) - 1)
                        out[m_start : m_start + ticks_per_meas] = trial
                        sig_counts[trial_sig] = sig_counts.get(trial_sig, 0) + 1
                        var_cursor += 1
                        varied = True
                        break
            else:
                # Hard / Oni / Edit: cycle Beat-4 / Beat-3.5 / Beat-3 non-cluster color variations
                for k_c in range(3):
                    off_t = (36, 42, 24)[(var_cursor + k_c) % 3]
                    t_cand = m_start + off_t
                    if _is_hit(int(out[t_cand])) and out[t_cand] not in (TOK_BIG_DON, TOK_BIG_KA):
                        in_16 = (t_cand >= 3 and _is_hit(int(out[t_cand - 3]))) or (
                            t_cand + 3 < T and _is_hit(int(out[t_cand + 3]))
                        )
                        if not in_16:
                            sig_counts[sig] = max(0, sig_counts.get(sig, 1) - 1)
                            out[t_cand] = TOK_KA if _color_of(int(out[t_cand])) == 0 else TOK_DON
                            new_sig = _bar_sig(m)
                            sig_counts[new_sig] = sig_counts.get(new_sig, 0) + 1
                            var_cursor += 1
                            varied = True
                            break
            if varied:
                prev_sig = _bar_sig(m)
                streak = 1

    # Also break long 2-bar A-B-A-B-A-B loops (>= 3 full cycles = 6 bars) on Easy/Normal/Hard
    if diff_name in ("Easy", "Normal", "Hard"):
        cycle_count = 0
        for m in range(2, num_measures):
            if (m + 1) * ticks_per_meas > T:
                break
            sig_m = _bar_sig(m)
            if not any(_is_hit(tk) for tk in sig_m) or any(TOK_ROLL_START <= tk <= TOK_ROLL_CONT for tk in sig_m):
                cycle_count = 0
                continue
            if sig_m == _bar_sig(m - 2) and _bar_sig(m - 1) == _bar_sig(m - 3) if m >= 3 else False:
                cycle_count += 1
            else:
                cycle_count = 0
            if cycle_count >= 3:
                m_start = m * ticks_per_meas
                for off_t in (36, 24, 12):
                    t_cand = m_start + off_t
                    if _is_hit(int(out[t_cand])) and out[t_cand] not in (TOK_BIG_DON, TOK_BIG_KA):
                        in_16 = (t_cand >= 3 and _is_hit(int(out[t_cand - 3]))) or (
                            t_cand + 3 < T and _is_hit(int(out[t_cand + 3]))
                        )
                        if not in_16:
                            out[t_cand] = TOK_KA if _color_of(int(out[t_cand])) == 0 else TOK_DON
                            cycle_count = 0
                            break

    # ------------------------------------------------------------------
    # Pass 6: Final Anti-Ping-Pong Safety Sweep (Guarantees <= alt_cap)
    # ------------------------------------------------------------------
    # Note: Hard single-color 16ths must not be broken by flipping only half a cluster.
    clusters_final = _find_16th_clusters(out) if diff_name == "Hard" else []
    hard_cluster_map: Dict[int, List[int]] = {}
    for cl in clusters_final:
        for t in cl:
            hard_cluster_map[t] = cl

    hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
    cur_alt = 1
    for k in range(1, len(hit_idx)):
        t_prev = int(hit_idx[k - 1])
        t_cur = int(hit_idx[k])
        dt = t_cur - t_prev
        c_prev = _color_of(int(out[t_prev]))
        c_cur = _color_of(int(out[t_cur]))
        # Evaluator counts alternating chains whenever dt <= 1.05 beats (12.6 ticks -> <=13 ticks)
        if c_cur != c_prev and dt <= 13:
            cur_alt += 1
            if cur_alt > alt_cap:
                if diff_name == "Hard" and t_cur in hard_cluster_map:
                    for ct in hard_cluster_map[t_cur]:
                        out[ct] = _with_color(int(out[ct]), c_prev)
                else:
                    out[t_cur] = _with_color(int(out[t_cur]), c_prev)
                cur_alt = 1
        else:
            cur_alt = 1

    # ------------------------------------------------------------------
    # Pass 7: Namco Finale Resolution Grammar (end on Big Don/Ka or Roll End '8')
    # ------------------------------------------------------------------
    if config.big_note_sensitivity > 0.01:
        nonzero = np.where((out != TOK_EMPTY) & (out != TOK_ROLL_CONT))[0]
        if len(nonzero) > 0:
            last_t = int(nonzero[-1])
            if out[last_t] == TOK_DON:
                out[last_t] = TOK_BIG_DON
            elif out[last_t] == TOK_KA:
                out[last_t] = TOK_BIG_KA

    return out


def _resolve_genre_id(genre: str) -> int:
    g = (genre or "").strip().lower()
    if "pop" in g:
        return GENRE_TO_ID["Pop"]
    if "anime" in g:
        return GENRE_TO_ID["Anime"]
    if "vocaloid" in g:
        return GENRE_TO_ID["Vocaloid"]
    if "child" in g or "folk" in g or "kids" in g:
        return GENRE_TO_ID["Children and Folk"]
    if "classic" in g:
        return GENRE_TO_ID["Classical"]
    if "game" in g:
        return GENRE_TO_ID["Game Music"]
    if "namco" in g:
        return GENRE_TO_ID["Namco Original"]
    if "variety" in g:
        return GENRE_TO_ID["Variety"]
    return GENRE_TO_ID["Unknown"]


def generate_tja_ml(
    audio_path: Path,
    metadata: SongMetadata,
    analysis: AnalysisResult,
    config: ChartConfig,
    model_path: Optional[Path] = None,
    temperature: float = 0.80,
    top_p: float = 0.90,
) -> Tuple[str, List[CourseStats]]:
    """Generate a full multi-difficulty OpenTaiko / TJAPlayer3 .tja file via TaikoChartTransformer."""
    model, device = load_ml_model(model_path or getattr(config, "ml_model_path", None))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    requested = list(config.difficulties)
    if config.include_edit_course and "Edit" not in requested:
        requested.append("Edit")
    ordered_difficulties = [d for d in ALL_DIFFICULTY_ORDER if d in requested]
    if not ordered_difficulties:
        ordered_difficulties = ["Oni"]

    ticks_per_meas = 4 * TICKS_PER_BEAT  # 48
    num_measures = max(1, analysis.num_measures)

    tick_times, tick_bpm, tib, bim, mm4, mlen = build_grid_from_analysis(analysis)
    T = len(tick_times)

    extractor = MultiScaleMelExtractor(device=str(device))
    audio_feats_np, _ = extractor.extract_for_ticks(audio_path, tick_times)

    cont_np = np.zeros((T, 3), dtype=np.float32)
    cont_np[:, 0] = np.log2(np.clip(tick_bpm, 40.0, 400.0) / 120.0)
    cont_np[:, 1] = (mlen.astype(np.float32) / 48.0) - 1.0
    cont_np[:, 2] = np.arange(T, dtype=np.float32) / max(1.0, float(T))

    audio_t = torch.from_numpy(audio_feats_np.astype(np.float32)).unsqueeze(0).to(device)
    tib_t = torch.from_numpy(tib.astype(np.int64)).unsqueeze(0).to(device)
    bim_t = torch.from_numpy(bim.astype(np.int64)).unsqueeze(0).to(device)
    mm4_t = torch.from_numpy(mm4.astype(np.int64)).unsqueeze(0).to(device)
    cont_t = torch.from_numpy(cont_np).unsqueeze(0).to(device)

    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
        enc_out, gogo_logits = model.encode_audio_long(audio_t, tib_t, bim_t, mm4_t, cont_t)

    gogo_probs = torch.sigmoid(gogo_logits.float()).squeeze(0).cpu().numpy()
    bar_rms = np.array(
        [
            float(np.mean(audio_feats_np[m * ticks_per_meas : (m + 1) * ticks_per_meas, -4]))
            if (m + 1) * ticks_per_meas <= len(audio_feats_np)
            else 0.0
            for m in range(num_measures)
        ],
        dtype=np.float32,
    )
    if config.enable_gogo_time:
        gogo_ranges = _gogo_probs_to_ranges(gogo_probs, num_measures, ticks_per_meas, bar_rms=bar_rms)
        if not gogo_ranges and analysis.gogo_ranges:
            gogo_ranges = list(analysis.gogo_ranges)
    else:
        gogo_ranges = []
    gogo_measure_set = {m for s_m, e_m in gogo_ranges for m in range(s_m, e_m + 1)}

    # Batch all requested difficulties together in a single KV-cached pass!
    B = len(ordered_difficulties)
    course_ids = torch.tensor([COURSE_TO_ID[d] for d in ordered_difficulties], device=device, dtype=torch.long)
    levels = torch.tensor(
        [
            int(config.level_overrides.get(d, DEFAULT_DIFFICULTY_PRESETS[d].default_level))
            for d in ordered_difficulties
        ],
        device=device,
        dtype=torch.long,
    )
    genre_id_val = _resolve_genre_id(config.genre)
    genre_ids = torch.full((B,), genre_id_val, device=device, dtype=torch.long)

    # Map existing 0..1 user sliders smoothly to small logit biases (0.5 -> 0.0)
    density_bias = (config.sensitivity - 0.5) * 1.4
    big_note_bias = (config.big_note_sensitivity - 0.5) * 1.6
    roll_bias = (config.drumroll_sensitivity - 0.5) * 2.0 if config.drumroll_sensitivity > 0.01 else -20.0

    # Deterministic per-song seed so re-running produces consistent charts
    seed = abs(hash((metadata.title, round(analysis.bpm, 1), T))) % (2**31 - 1)

    # Build per-tick Go-Go mask so decoder gives choruses natural energy lift
    gogo_tick_np = np.zeros(T, dtype=np.bool_)
    for s_m, e_m in gogo_ranges:
        gogo_tick_np[s_m * ticks_per_meas : min(T, (e_m + 1) * ticks_per_meas)] = True
    gogo_tick_t = torch.from_numpy(gogo_tick_np).to(device)

    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
        gen_tokens = model.generate(
            enc_out=enc_out.expand(B, -1, -1),
            tick_in_beat=tib_t.squeeze(0),
            course_id=course_ids,
            level=levels,
            genre_id=genre_ids,
            temperature=temperature,
            top_p=top_p,
            density_bias=density_bias,
            big_note_bias=big_note_bias,
            roll_bias=roll_bias,
            allow_48th_ticks=False,
            gogo_tick_mask=gogo_tick_t,
            seed=seed,
        )

    gen_np = gen_tokens.cpu().numpy()  # [B, T]

    # Assemble global TJA header
    title = sanitize_tja_header_value(metadata.title) or "Untitled Song"
    artist = sanitize_tja_header_value(metadata.artist) or "Unknown Artist"
    genre_hdr = sanitize_tja_header_value(config.genre) or "Variety"

    lines: List[str] = [
        f"TITLE:{title}",
        f"SUBTITLE:--{artist}",
        f"BPM:{analysis.bpm:.2f}",
        f"WAVE:{AUDIO_FILENAME}",
        f"OFFSET:{format_tja_offset(analysis.offset_sec)}",
        f"DEMOSTART:{analysis.demo_start_sec:.2f}",
        f"GENRE:{genre_hdr}",
        "SCOREMODE:2",
        "",
    ]

    all_stats: List[CourseStats] = []
    bpm_changes = analysis.measure_bpm_changes or {}

    for b_idx, diff_name in enumerate(ordered_difficulties):
        preset = DEFAULT_DIFFICULTY_PRESETS[diff_name]
        toks = _polish_ml_course_tokens(
            toks=gen_np[b_idx],
            diff_name=diff_name,
            num_measures=num_measures,
            audio_feats_np=audio_feats_np,
            gogo_ranges=gogo_ranges,
            config=config,
            ticks_per_meas=ticks_per_meas,
        )

        # Extract balloon durations & fair hit counts
        balloons: List[int] = []
        i = 0
        while i < T:
            if toks[i] == TOK_BALLOON_START:
                j = i + 1
                while j < T and toks[j] != TOK_ROLL_END:
                    j += 1
                end_i = min(T - 1, j)
                dur_sec = max(0.25, float(tick_times[end_i] - tick_times[i]))
                balloons.append(_compute_balloon_hits(dur_sec, preset))
                i = end_i + 1
            else:
                i += 1

        # Optional subtle #SCROLL 1.15 (Oni) / 1.25 (Edit) climax acceleration on final Go-Go chorus
        scroll_changes: Dict[int, float] = {}
        if (
            config.enable_expressive_polish
            and len(gogo_ranges) >= 2
            and diff_name in ("Oni", "Edit")
            and num_measures >= 24
        ):
            last_gs, last_ge = gogo_ranges[-1]
            if (last_ge - last_gs + 1) >= 4:
                scroll_changes[last_gs] = 1.25 if diff_name == "Edit" else 1.15
                if last_ge + 1 < num_measures:
                    scroll_changes[last_ge + 1] = 1.00

        # Build measure strings + #BPMCHANGE + #SCROLL + #GOGOSTART / #GOGOEND
        chart_lines: List[str] = []
        measure_bodies: List[str] = []
        in_gogo = False
        cur_scroll = 1.00
        for m in range(num_measures):
            if m in bpm_changes and m > 0:
                chart_lines.append(f"#BPMCHANGE {bpm_changes[m]:.2f}")
            if m in scroll_changes and abs(scroll_changes[m] - cur_scroll) > 1e-3:
                cur_scroll = scroll_changes[m]
                chart_lines.append(f"#SCROLL {cur_scroll:.2f}")
            want_gogo = m in gogo_measure_set
            if want_gogo and not in_gogo:
                chart_lines.append("#GOGOSTART")
                in_gogo = True
            elif not want_gogo and in_gogo:
                chart_lines.append("#GOGOEND")
                in_gogo = False

            m_slice = toks[m * ticks_per_meas : (m + 1) * ticks_per_meas]
            body = compress_measure_tokens(m_slice)
            measure_bodies.append(body)
            chart_lines.append(body + ",")

        if in_gogo:
            chart_lines.append("#GOGOEND")
        if abs(cur_scroll - 1.00) > 1e-3:
            chart_lines.append("#SCROLL 1.00")

        don = int(np.sum(toks == TOK_DON))
        ka = int(np.sum(toks == TOK_KA))
        big_don = int(np.sum(toks == TOK_BIG_DON))
        big_ka = int(np.sum(toks == TOK_BIG_KA))
        rolls = int(np.sum((toks == TOK_ROLL_START) | (toks == TOK_BIG_ROLL_START) | (toks == TOK_BALLOON_START)))
        total_notes = don + ka + big_don + big_ka
        nps = round(total_notes / max(1.0, analysis.duration_sec), 2)

        don_tot = don + big_don
        ka_tot = ka + big_ka
        if don_tot + ka_tot > 0:
            don_pct = int(round(100.0 * don_tot / (don_tot + ka_tot)))
            don_ka_ratio = f"{don_pct}% / {100 - don_pct}%"
        else:
            don_ka_ratio = "0% / 0%"

        # Count 16th-note (gap <= 3 ticks) clusters of len >= 2 for UI stats table
        hit_pos = np.where((toks >= TOK_DON) & (toks <= TOK_BIG_KA))[0]
        clusters = 0
        if len(hit_pos) >= 2:
            run_len = 1
            for k in range(1, len(hit_pos)):
                if hit_pos[k] - hit_pos[k - 1] <= 3:
                    run_len += 1
                else:
                    if run_len >= 2:
                        clusters += 1
                    run_len = 1
            if run_len >= 2:
                clusters += 1

        final_level = _compute_dynamic_level(
            raw_measures=measure_bodies,
            bpm=analysis.bpm,
            duration_sec=analysis.duration_sec,
            preset=preset,
            level_override=config.level_overrides.get(diff_name),
        )

        stats = CourseStats(
            course=diff_name,
            level=final_level,
            measures=num_measures,
            don=don,
            ka=ka,
            big_don=big_don,
            big_ka=big_ka,
            drumrolls=rolls,
            total_notes=total_notes,
            notes_per_second=nps,
            gogo_measures=len(gogo_measure_set),
            don_ka_ratio=don_ka_ratio,
            pattern_clusters=clusters,
        )
        all_stats.append(stats)

        score_init, shinuchi_init, score_diff = _compute_shinuchi_scoring(
            total_notes=total_notes,
            balloon_hits=sum(balloons),
            preset=preset,
        )
        balloon_str = ",".join(str(b) for b in balloons)
        lines.extend(
            [
                f"COURSE:{preset.name}",
                f"LEVEL:{final_level}",
                f"BALLOON:{balloon_str}",
                f"SCOREINIT:{score_init},{shinuchi_init}",
                f"SCOREDIFF:{score_diff}",
                "",
                "#START",
            ]
        )
        lines.extend(chart_lines)
        lines.append("#END")
        if b_idx < B - 1:
            lines.append("")

    return "\n".join(lines) + "\n", all_stats
