"""Live inference wrapper: generate multi-difficulty .tja charts using a trained TaikoChartTransformer."""

from __future__ import annotations

import hashlib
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
    get_creativity_profile,
)
from yt_to_tja.downloader import AUDIO_FILENAME
from yt_to_tja.generator import (
    _compute_balloon_hits,
    _compute_dynamic_level,
    _compute_shinuchi_scoring,
    _dominant_bpm,
)
from yt_to_tja.scoring import enforce_monotonic_course_levels
from yt_to_tja.ml import (
    BASE_AUDIO_FEAT_DIM,
    COURSE_TO_ID,
    GENRE_TO_ID,
    TICKS_PER_BEAT,
    TOK_BALLOON_START,
    TOK_BIG_DON,
    TOK_BIG_KA,
    TOK_BIG_ROLL_START,
    TOK_DON,
    TOK_KA,
    TOK_ROLL_END,
    TOK_ROLL_START,
)
from yt_to_tja.ml.features import FEAT_SR, MultiScaleMelExtractor, build_grid_from_analysis
from yt_to_tja.ml.model import ModelConfig, TaikoChartTransformer
from yt_to_tja.ml.polish import (
    _build_roll_mask,
    _clamp_hard_mixed_16th_ratio,
    _color_of,
    _enforce_big_note_clearance_and_budget,
    _extract_stem_signals,
    _find_16th_clusters,
    _is_hit,
    _polish_ml_course_tokens,
    _reconcile_ml_course_suite,
    _with_color,
    detect_triplet_beat_mask,
)
from yt_to_tja.ml.tja_parser import compress_measure_tokens
from yt_to_tja.utils import format_tja_offset, sanitize_tja_header_value

logger = logging.getLogger(__name__)

DEFAULT_ML_CHECKPOINT = Path(__file__).resolve().parent.parent.parent / "models" / "taiko_transformer_best.pt"

_MODEL_CACHE: Dict[str, Tuple[TaikoChartTransformer, torch.device]] = {}
_EXTRACTOR_CACHE: Dict[str, MultiScaleMelExtractor] = {}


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


def _get_mel_extractor(device: torch.device) -> MultiScaleMelExtractor:
    """Return a cached MultiScaleMelExtractor for the target device (avoids rebuilding filterbanks per call)."""
    key = str(device)
    extractor = _EXTRACTOR_CACHE.get(key)
    if extractor is None:
        extractor = MultiScaleMelExtractor(device=key)
        _EXTRACTOR_CACHE[key] = extractor
    return extractor


def compute_deterministic_seed(title: str, bpm: float, num_ticks: int) -> int:
    """Cross-process deterministic 31-bit seed derived via SHA-256 (immune to PYTHONHASHSEED)."""
    payload = f"{title}|{round(float(bpm), 1):.1f}|{int(num_ticks)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") % (2**31 - 1)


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
    bpm: float = 140.0,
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
    if num_measures < 16:
        min_len = 2
    elif num_measures >= 140 or bpm >= 175.0:
        min_len = 6  # Prevent tiny ~4.5s Go-Go flickers on long / high-BPM tracks
    else:
        min_len = 4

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
            other_bars = sum(e - s + 1 for s, e in merged[:-1])
            max_total_bars = int(0.52 * num_measures)
            # Extend in 4-bar phrase chunks while energy remains >= 78% of chorus RMS
            # and total Go-Go share stays within the Namco ceiling (<= 52% of song)
            while cur_end + 4 <= max_end:
                if (other_bars + ((cur_end + 4) - s_last + 1)) > max_total_bars:
                    break
                chunk_rms = float(np.mean(bar_rms[cur_end + 1 : cur_end + 5]))
                if chunk_rms >= 0.78 * span_rms:
                    cur_end += 4
                else:
                    break
            if cur_end > e_last:
                merged[-1] = (s_last, cur_end)

    return merged


def _snap_gogo_span_to_4bars(
    start: int,
    end: int,
    num_measures: int,
    bar_energy: Optional[np.ndarray] = None,
    min_len: int = 4,
) -> Optional[Tuple[int, int]]:
    """Align a Go-Go measure span cleanly to 4-bar phrase boundaries without pulling in silent bars."""
    s = max(0, int(start))
    e = min(num_measures - 1, int(end))
    if e < s:
        return None
    if num_measures >= 24:
        if s % 4 == 1 and s >= 4 and (bar_energy is None or float(bar_energy[s - 1]) >= 0.45):
            s -= 1
        elif s % 4 == 3 and s + 1 <= e:
            s += 1
        elif s % 4 == 2 and s + 2 <= e and (e - s + 1) >= min_len + 2:
            s += 2
        if (e + 1) % 4 == 1 and e - 1 >= s:
            e -= 1
        elif (e + 1) % 4 == 3 and e + 1 < num_measures and (bar_energy is None or float(bar_energy[e + 1]) >= 0.45):
            e += 1
        elif (e + 1) % 4 == 2 and e - 2 >= s and (e - s + 1) >= min_len + 2:
            e -= 2
        if s < 4:
            s = 4
    if e - s + 1 < min_len:
        return None
    return (s, e)


def _fuse_gogo_ranges(
    ml_ranges: List[Tuple[int, int]],
    audio_ranges: List[Tuple[int, int]],
    num_measures: int,
    gogo_probs: Optional[np.ndarray] = None,
    bar_rms: Optional[np.ndarray] = None,
    measure_energies: Optional[List[float]] = None,
    ticks_per_meas: int = 48,
    bpm: float = 140.0,
) -> List[Tuple[int, int]]:
    """Fuse ML Go-Go spans with high-confidence audio chorus ranges (`analysis.gogo_ranges`).

    Prevents single-chorus ML under-coverage (e.g. <18% share when ML misses Chorus 1 or
    truncates a chorus) while respecting clean 4-bar boundaries and the <=52% Namco Go-Go ceiling.
    """
    if num_measures < 8:
        return list(ml_ranges) if ml_ranges else list(audio_ranges)

    min_len = 6 if (num_measures >= 140 or bpm >= 175.0) else 4
    max_gogo_bars = max(min_len, int(0.52 * num_measures))

    # Build normalized per-bar energy [0..1] from measure_energies (preferred) or bar_rms
    bar_energy: Optional[np.ndarray] = None
    if measure_energies and len(measure_energies) >= num_measures:
        bar_energy = np.asarray(measure_energies[:num_measures], dtype=np.float32)
    elif bar_rms is not None and len(bar_rms) >= num_measures:
        max_r = float(np.max(bar_rms[:num_measures]))
        if max_r > 1e-6:
            bar_energy = (bar_rms[:num_measures].astype(np.float32) / max_r)

    m_probs: Optional[np.ndarray] = None
    if gogo_probs is not None and len(gogo_probs) >= num_measures * ticks_per_meas:
        m_probs = np.array(
            [float(np.mean(gogo_probs[m * ticks_per_meas : (m + 1) * ticks_per_meas])) for m in range(num_measures)],
            dtype=np.float32,
        )

    def _merge_and_cap(spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        valid = sorted((max(0, s), min(num_measures - 1, e)) for s, e in spans if e >= s)
        merged_out: List[Tuple[int, int]] = []
        for s, e in valid:
            if merged_out and s <= merged_out[-1][1] + 2:
                merged_out[-1] = (merged_out[-1][0], max(merged_out[-1][1], e))
            else:
                merged_out.append((s, e))
        # Guarantee total Go-Go bars never exceed max_gogo_bars after gap-merging
        total_b = sum(e - s + 1 for s, e in merged_out)
        while total_b > max_gogo_bars and merged_out:
            excess = total_b - max_gogo_bars
            ls, le = merged_out[-1]
            cur_len = le - ls + 1
            if cur_len - excess >= min_len:
                merged_out[-1] = (ls, le - excess)
                total_b = max_gogo_bars
            else:
                merged_out.pop()
                total_b -= cur_len
        return merged_out

    if not ml_ranges:
        if not audio_ranges:
            return []
        out_fb: List[Tuple[int, int]] = []
        used = 0
        for a_s, a_e in sorted(audio_ranges):
            snapped = _snap_gogo_span_to_4bars(a_s, a_e, num_measures, bar_energy, min_len=min_len)
            if snapped is None:
                continue
            s, e = snapped
            span_len = e - s + 1
            if used + span_len > max_gogo_bars:
                rem = max_gogo_bars - used
                if rem < min_len:
                    break
                trim_len = (rem // 4) * 4 if (num_measures >= 24 and rem >= 4) else rem
                if trim_len < min_len:
                    break
                e = s + trim_len - 1
                span_len = e - s + 1
            out_fb.append((s, e))
            used += span_len
        return _merge_and_cap(out_fb)

    if not audio_ranges:
        return list(ml_ranges)

    fused = _merge_and_cap(ml_ranges)
    ml_bars = sum(e - s + 1 for s, e in fused)
    ml_share = ml_bars / float(num_measures)
    under_covered = (num_measures >= 24) and (ml_share < 0.18)

    # First: if under-covered (<18%) and an audio chorus extends a truncated overlapping ML span,
    # complete that chorus in clean 4-bar chunks within the audio chorus boundary.
    if under_covered:
        for idx_f, (ms, me) in enumerate(list(fused)):
            for a_s, a_e in audio_ranges:
                ov = min(me, a_e) - max(ms, a_s) + 1
                if ov <= 0:
                    continue
                if (a_e - a_s + 1) >= (me - ms + 1) + 4:
                    cand_s = min(ms, a_s)
                    cand_e = max(me, a_e)
                    snapped = _snap_gogo_span_to_4bars(cand_s, cand_e, num_measures, bar_energy, min_len=min_len)
                    if snapped is None:
                        continue
                    ns, ne = snapped
                    delta = (ne - ns + 1) - (me - ms + 1)
                    if delta > 0 and (ml_bars + delta) <= max_gogo_bars:
                        fused[idx_f] = (ns, ne)
                        ml_bars += delta
                        ms, me = ns, ne
        fused = _merge_and_cap(fused)
        ml_bars = sum(e - s + 1 for s, e in fused)
        ml_share = ml_bars / float(num_measures)
        under_covered = (num_measures >= 24) and (ml_share < 0.18)

    # Second: evaluate non-overlapping audio chorus spans that ML missed completely
    occupied = np.zeros(num_measures, dtype=np.bool_)
    for ms, me in fused:
        occupied[max(0, ms - 2) : min(num_measures, me + 3)] = True

    scored_cands: List[Tuple[float, int, int]] = []
    min_extra_len = min_len if under_covered else max(min_len, 8 if num_measures >= 48 else 4)
    for a_s, a_e in audio_ranges:
        a_s_c = max(0, a_s)
        a_e_c = min(num_measures - 1, a_e)
        if a_e_c < a_s_c:
            continue
        # Skip if already substantially covered by ML
        raw_ov = sum(1 for m in range(a_s_c, a_e_c + 1) if any(ms <= m <= me for ms, me in fused))
        if raw_ov >= 0.35 * (a_e_c - a_s_c + 1):
            continue
        # Extract largest contiguous uncovered piece
        cur_s = -1
        best_seg: Optional[Tuple[int, int]] = None
        for m in range(a_s_c, a_e_c + 1):
            if not occupied[m]:
                if cur_s < 0:
                    cur_s = m
            else:
                if cur_s >= 0:
                    if best_seg is None or (m - cur_s) > (best_seg[1] - best_seg[0] + 1):
                        best_seg = (cur_s, m - 1)
                    cur_s = -1
        if cur_s >= 0:
            if best_seg is None or (a_e_c - cur_s + 1) > (best_seg[1] - best_seg[0] + 1):
                best_seg = (cur_s, a_e_c)
        if best_seg is None:
            continue
        snapped = _snap_gogo_span_to_4bars(best_seg[0], best_seg[1], num_measures, bar_energy, min_len=min_extra_len)
        if snapped is None:
            continue
        cs, ce = snapped
        # Ensure snapping didn't collide with or fall within the <=2-bar gap-merge window of existing spans
        if any(not (ce < ms - 2 or cs > me + 2) for ms, me in fused):
            continue
        mean_eng = float(np.mean(bar_energy[cs : ce + 1])) if bar_energy is not None else 0.75
        mean_prob = float(np.mean(m_probs[cs : ce + 1])) if m_probs is not None else 0.35
        if under_covered:
            if mean_eng < 0.45:
                continue
        else:
            # High-confidence gate when ML already has >=18% Go-Go share
            if not (mean_eng >= 0.65 and (mean_prob >= 0.25 or mean_eng >= 0.78)):
                continue
        score = 1.2 * mean_prob + 1.0 * mean_eng + 0.01 * (ce - cs + 1)
        scored_cands.append((score, cs, ce))

    scored_cands.sort(reverse=True)
    for _, cs, ce in scored_cands:
        if ml_bars >= max_gogo_bars:
            break
        span_len = ce - cs + 1
        if ml_bars + span_len > max_gogo_bars:
            rem = max_gogo_bars - ml_bars
            trim_len = (rem // 4) * 4 if (num_measures >= 24 and rem >= 4) else rem
            if trim_len < min_len:
                continue
            ce = cs + trim_len - 1
            span_len = ce - cs + 1
        # Verify no collision or <=2-bar gap-merge bridge with previously added candidates
        if any(not (ce < ms - 2 or cs > me + 2) for ms, me in fused):
            continue
        fused.append((cs, ce))
        ml_bars += span_len

    return _merge_and_cap(fused)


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


def assemble_tja_from_tokens(
    course_tokens: Dict[str, np.ndarray],
    ordered_difficulties: List[str],
    num_measures: int,
    bpm: float,
    duration_sec: float,
    offset_sec: float,
    demo_start_sec: float,
    title: str,
    artist: str,
    genre: str,
    gogo_ranges: List[Tuple[int, int]],
    config: ChartConfig,
    tick_times: Optional[np.ndarray] = None,
    bpm_changes: Optional[Dict[int, float]] = None,
    ticks_per_meas: int = 48,
    dominant_bpm: Optional[float] = None,
) -> Tuple[str, List[CourseStats]]:
    """Serialize per-course token arrays into a complete, strictly valid multi-difficulty .tja string."""
    title_clean = sanitize_tja_header_value(title) or "Untitled Song"
    artist_clean = sanitize_tja_header_value(artist) or "Unknown Artist"
    genre_hdr = sanitize_tja_header_value(genre) or "Variety"
    gogo_measure_set = {m for s_m, e_m in gogo_ranges for m in range(s_m, e_m + 1)}
    bpm_map = bpm_changes or {}

    lines: List[str] = [
        f"TITLE:{title_clean}",
        f"SUBTITLE:--{artist_clean}",
        f"BPM:{bpm:.2f}",
        f"WAVE:{AUDIO_FILENAME}",
        f"OFFSET:{format_tja_offset(offset_sec)}",
        f"DEMOSTART:{demo_start_sec:.2f}",
        f"GENRE:{genre_hdr}",
        "SONGVOL:100",
        "SEVOL:100",
        "SCOREMODE:2",
        "",
    ]

    all_stats: List[CourseStats] = []
    sec_per_tick = (60.0 / max(40.0, float(bpm))) / float(TICKS_PER_BEAT)
    level_bpm = float(dominant_bpm) if (dominant_bpm is not None and dominant_bpm > 0) else float(bpm)
    B = len(ordered_difficulties)

    # Pre-build per-course data so we can enforce strictly monotonic Easy < Normal < Hard < Oni LEVEL ratings
    prepared: List[Tuple[str, object, List[str], List[int], CourseStats, Tuple[int, int, int]]] = []
    raw_levels: Dict[str, int] = {}

    def _prepare_course(
        diff_name: str,
        toks: np.ndarray,
    ) -> Tuple[str, object, List[str], List[int], CourseStats, Tuple[int, int, int]]:
        preset = DEFAULT_DIFFICULTY_PRESETS[diff_name]
        T = len(toks)

        # Extract balloon durations & fair hit counts
        balloons: List[int] = []
        i = 0
        while i < T:
            if toks[i] == TOK_BALLOON_START:
                j = i + 1
                while j < T and toks[j] != TOK_ROLL_END:
                    j += 1
                end_i = min(T - 1, j)
                if tick_times is not None and end_i < len(tick_times):
                    dur_sec = max(0.25, float(tick_times[end_i] - tick_times[i]))
                else:
                    dur_sec = max(0.25, float(end_i - i) * sec_per_tick)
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
            if m in bpm_map and m > 0:
                chart_lines.append(f"#BPMCHANGE {bpm_map[m]:.2f}")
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
        nps = round(total_notes / max(1.0, duration_sec), 2)

        don_tot = don + big_don
        ka_tot = ka + big_ka
        if don_tot + ka_tot > 0:
            don_pct = int(round(100.0 * don_tot / (don_tot + ka_tot)))
            don_ka_ratio = f"{don_pct}% Don / {100 - don_pct}% Ka"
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
            bpm=level_bpm,
            duration_sec=duration_sec,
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
        scoring_tuple = _compute_shinuchi_scoring(
            total_notes=total_notes,
            balloon_hits=sum(balloons),
            preset=preset,
        )
        return (diff_name, preset, chart_lines, balloons, stats, scoring_tuple)

    for diff_name in ordered_difficulties:
        entry = _prepare_course(diff_name, course_tokens[diff_name])
        raw_levels[diff_name] = entry[4].level
        prepared.append(entry)

    adj_levels = enforce_monotonic_course_levels(raw_levels, config.level_overrides)

    # Guard against conditioned-vs-final dynamic Hard level mismatch: if final emitted Hard LEVEL < 7,
    # ensure Hard 16th-cluster mixed ratio strictly obeys the Lv <= 6 rubric ceiling (>=88% single-color).
    if "Hard" in adj_levels and adj_levels["Hard"] < 7:
        for idx_p, entry in enumerate(prepared):
            if entry[0] == "Hard":
                hard_toks = course_tokens["Hard"].copy()
                if _clamp_hard_mixed_16th_ratio(
                    hard_toks,
                    gogo_ranges=gogo_ranges,
                    low_t=None,
                    high_t=None,
                    creativity=getattr(config, "creativity", "Balanced"),
                    course_level=adj_levels["Hard"],
                    ticks_per_meas=ticks_per_meas,
                    allow_promote=False,
                ):
                    prepared[idx_p] = _prepare_course("Hard", hard_toks)
                break
    for b_idx, (diff_name, preset, chart_lines, balloons, stats, scoring_tuple) in enumerate(prepared):
        final_level = adj_levels[diff_name]
        stats.level = final_level
        all_stats.append(stats)
        score_init, shinuchi_init, score_diff = scoring_tuple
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


def _infer_ml_conditioning_level(
    diff_name: str,
    bpm: float,
    audio_feats_np: np.ndarray,
    genre: str,
    sensitivity: float = 0.5,
) -> int:
    """Infer an authentic Namco conditioning star level (1..10) from tempo, onset intensity, and genre.

    Prevents high-BPM boss tracks (e.g. 191 BPM Game Music) from being under-conditioned at Oni Lv 8,
    allowing the Transformer's learned Lv 9-10 complex 5/7/9-note compound vocabulary to shine.
    """
    base = DEFAULT_DIFFICULTY_PRESETS[diff_name].default_level
    if diff_name == "Easy":
        return int(np.clip(round(base + (0.6 if bpm >= 175 else 0.0)), 2, 4))
    if diff_name == "Normal":
        return int(np.clip(round(base + (0.8 if bpm >= 175 else 0.0)), 4, 6))

    # Measure active onset-flux intensity (top quartile mean of positive spectral flux channels)
    flux_score = 0.0
    if audio_feats_np is not None and len(audio_feats_np) > 0 and audio_feats_np.shape[1] >= 192:
        flux = np.mean(audio_feats_np[:, 144:192].astype(np.float32), axis=1)
        q75 = float(np.percentile(flux, 75))
        flux_score = float(np.clip((q75 - 0.15) * 2.5, -0.4, 0.8))

    bpm_bonus = 0.0
    if bpm >= 180.0:
        bpm_bonus = 1.6
    elif bpm >= 165.0:
        bpm_bonus = 1.1
    elif bpm >= 150.0:
        bpm_bonus = 0.7
    elif bpm >= 135.0:
        bpm_bonus = 0.3
    elif bpm <= 110.0:
        bpm_bonus = -0.6

    g = (genre or "").lower()
    genre_bonus = 0.45 if any(k in g for k in ("game", "namco", "vocaloid", "classic")) else 0.0
    if "child" in g or "folk" in g:
        genre_bonus = -0.7

    sens_bonus = (sensitivity - 0.5) * 1.4
    delta = bpm_bonus + flux_score + genre_bonus + sens_bonus

    if diff_name == "Hard":
        return int(np.clip(round(base + 0.55 * delta), 5, 8))
    if diff_name == "Oni":
        return int(np.clip(round(base + delta), 7, 10))
    if diff_name == "Edit":
        return int(np.clip(round(max(9.0, base + 0.5 * delta)), 9, 10))
    return base


def generate_tja_ml(
    audio_path: Path,
    metadata: SongMetadata,
    analysis: AnalysisResult,
    config: ChartConfig,
    model_path: Optional[Path] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
) -> Tuple[str, List[CourseStats]]:
    """Generate a full multi-difficulty OpenTaiko / TJAPlayer3 .tja file via TaikoChartTransformer."""
    model, device = load_ml_model(model_path or getattr(config, "ml_model_path", None))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    c_prof = get_creativity_profile(getattr(config, "creativity", "Balanced"))
    eff_temperature = (
        float(temperature)
        if temperature is not None
        else (
            float(config.ml_temperature)
            if config.ml_temperature is not None
            else c_prof.ml_temperature
        )
    )
    eff_top_p = float(top_p) if top_p is not None else c_prof.ml_top_p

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

    # Reuse Demucs 4-stem waveforms cached by analyze_audio() when available so Demucs runs only once.
    # For v3+ checkpoints (>196 dims) called without cached stems under stem_mode="demucs", separate lazily.
    stems = getattr(analysis, "demucs_stems", None)
    needs_stems = int(model.cfg.audio_dim) > BASE_AUDIO_FEAT_DIM
    if needs_stems and stems is None and getattr(config, "stem_mode", "demucs") == "demucs":
        try:
            from yt_to_tja.stems import separate_stems_demucs

            stems = separate_stems_demucs(audio_path, target_sr=FEAT_SR, device=str(device))
        except Exception as exc:
            logger.warning("Lazy Demucs separation for ML v3 failed (%s); continuing with zeroed stem channels.", exc)
            stems = None

    extractor = _get_mel_extractor(device)
    audio_feats_np, _ = extractor.extract_for_ticks(audio_path, tick_times, stems=stems if needs_stems else None)

    # Align feature channels cleanly with checkpoint audio_dim (supports both legacy 196-dim v1/v2 and 212-dim v3)
    model_audio_dim = int(model.cfg.audio_dim)
    if audio_feats_np.shape[1] > model_audio_dim:
        model_audio_np = audio_feats_np[:, :model_audio_dim]
    elif audio_feats_np.shape[1] < model_audio_dim:
        pad = np.zeros((T, model_audio_dim - audio_feats_np.shape[1]), dtype=audio_feats_np.dtype)
        model_audio_np = np.concatenate([audio_feats_np, pad], axis=1)
    else:
        model_audio_np = audio_feats_np

    cont_np = np.zeros((T, 3), dtype=np.float32)
    cont_np[:, 0] = np.log2(np.clip(tick_bpm, 40.0, 400.0) / 120.0)
    cont_np[:, 1] = (mlen.astype(np.float32) / 48.0) - 1.0
    cont_np[:, 2] = np.arange(T, dtype=np.float32) / max(1.0, float(T))

    audio_t = torch.from_numpy(model_audio_np.astype(np.float32)).unsqueeze(0).to(device)
    tib_t = torch.from_numpy(tib.astype(np.int64)).unsqueeze(0).to(device)
    bim_t = torch.from_numpy(bim.astype(np.int64)).unsqueeze(0).to(device)
    mm4_t = torch.from_numpy(mm4.astype(np.int64)).unsqueeze(0).to(device)
    cont_t = torch.from_numpy(cont_np).unsqueeze(0).to(device)

    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
        enc_out, gogo_logits = model.encode_audio_long(audio_t, tib_t, bim_t, mm4_t, cont_t)

    gogo_probs = torch.sigmoid(gogo_logits.float()).squeeze(0).cpu().numpy()
    bar_rms = np.array(
        [
            float(np.mean(audio_feats_np[m * ticks_per_meas : (m + 1) * ticks_per_meas, 192]))
            if (m + 1) * ticks_per_meas <= len(audio_feats_np)
            else 0.0
            for m in range(num_measures)
        ],
        dtype=np.float32,
    )
    dom_bpm = _dominant_bpm(analysis)
    if config.enable_gogo_time:
        ml_gogo_ranges = _gogo_probs_to_ranges(gogo_probs, num_measures, ticks_per_meas, bar_rms=bar_rms, bpm=dom_bpm)
        gogo_ranges = _fuse_gogo_ranges(
            ml_ranges=ml_gogo_ranges,
            audio_ranges=list(analysis.gogo_ranges or []),
            num_measures=num_measures,
            gogo_probs=gogo_probs,
            bar_rms=bar_rms,
            measure_energies=analysis.measure_energies,
            ticks_per_meas=ticks_per_meas,
            bpm=dom_bpm,
        )
        # Keep analysis.gogo_ranges synced with the fused ML Go-Go spans so UI/CLI summaries agree with chart.tja
        analysis.gogo_ranges = list(gogo_ranges)
    else:
        gogo_ranges = []

    # Batch all requested difficulties together in a single KV-cached pass!
    # Use dominant (modal) BPM so slow ballad intros with #BPMCHANGE don't under-condition the main song.
    B = len(ordered_difficulties)
    course_ids = torch.tensor([COURSE_TO_ID[d] for d in ordered_difficulties], device=device, dtype=torch.long)
    levels = torch.tensor(
        [
            int(
                config.level_overrides.get(
                    d,
                    _infer_ml_conditioning_level(
                        d,
                        bpm=dom_bpm,
                        audio_feats_np=audio_feats_np,
                        genre=config.genre,
                        sensitivity=config.sensitivity,
                    ),
                )
            )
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

    # Cross-process deterministic per-song seed via SHA-256
    seed = compute_deterministic_seed(metadata.title, analysis.bpm, T)

    # Build per-tick Go-Go mask and triplet-feel mask so decoder gives choruses energy lift
    # and respects genuine 12th-note triplet phrasing
    gogo_tick_np = np.zeros(T, dtype=np.bool_)
    for s_m, e_m in gogo_ranges:
        gogo_tick_np[s_m * ticks_per_meas : min(T, (e_m + 1) * ticks_per_meas)] = True
    gogo_tick_t = torch.from_numpy(gogo_tick_np).to(device)

    stems_sig = _extract_stem_signals(audio_feats_np, T)
    triplet_beat_mask = detect_triplet_beat_mask(stems_sig.mus_flux, T, ticks_per_meas)
    triplet_tick_np = np.zeros(T, dtype=np.bool_)
    if len(triplet_beat_mask) > 0:
        n_cov = min(T, len(triplet_beat_mask) * 12)
        triplet_tick_np[:n_cov] = np.repeat(triplet_beat_mask, 12)[:n_cov]
    triplet_tick_t = torch.from_numpy(triplet_tick_np).to(device)

    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
        gen_tokens = model.generate(
            enc_out=enc_out.expand(B, -1, -1),
            tick_in_beat=tib_t.squeeze(0),
            course_id=course_ids,
            level=levels,
            genre_id=genre_ids,
            temperature=eff_temperature,
            top_p=eff_top_p,
            density_bias=density_bias,
            big_note_bias=big_note_bias,
            roll_bias=roll_bias,
            allow_48th_ticks=False,
            gogo_tick_mask=gogo_tick_t,
            triplet_tick_mask=triplet_tick_t,
            creativity=c_prof.name,
            seed=seed,
        )

    gen_np = gen_tokens.cpu().numpy()  # [B, T]
    course_levels_map = {
        diff_name: int(levels[b_idx].item())
        for b_idx, diff_name in enumerate(ordered_difficulties)
    }
    polished_map: Dict[str, np.ndarray] = {}
    for b_idx, diff_name in enumerate(ordered_difficulties):
        polished_map[diff_name] = _polish_ml_course_tokens(
            toks=gen_np[b_idx],
            diff_name=diff_name,
            num_measures=num_measures,
            audio_feats_np=audio_feats_np,
            gogo_ranges=gogo_ranges,
            config=config,
            ticks_per_meas=ticks_per_meas,
            bpm=dom_bpm,
            course_level=course_levels_map[diff_name],
            triplet_beat_mask=triplet_beat_mask,
        )

    polished_map = _reconcile_ml_course_suite(
        polished_map=polished_map,
        ordered_difficulties=ordered_difficulties,
        num_measures=num_measures,
        audio_feats_np=audio_feats_np,
        gogo_ranges=gogo_ranges,
        config=config,
        ticks_per_meas=ticks_per_meas,
        bpm=dom_bpm,
        course_levels=course_levels_map,
    )

    return assemble_tja_from_tokens(
        course_tokens=polished_map,
        ordered_difficulties=ordered_difficulties,
        num_measures=num_measures,
        bpm=analysis.bpm,
        duration_sec=analysis.duration_sec,
        offset_sec=analysis.offset_sec,
        demo_start_sec=analysis.demo_start_sec,
        title=metadata.title,
        artist=metadata.artist,
        genre=config.genre,
        gogo_ranges=gogo_ranges,
        config=config,
        tick_times=tick_times,
        bpm_changes=analysis.measure_bpm_changes,
        ticks_per_meas=ticks_per_meas,
        dominant_bpm=dom_bpm,
    )
