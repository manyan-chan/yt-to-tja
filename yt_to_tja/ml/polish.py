"""Audio-aware Taiko ergonomic post-polish passes for raw Transformer token sequences."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from yt_to_tja.config import ChartConfig
from yt_to_tja.ml import (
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


def _enforce_big_note_clearance_and_budget(
    out: np.ndarray,
    diff_name: str,
    big_cap: float,
    rms_t: np.ndarray,
    ticks_per_meas: int = 48,
    max_big_per_bar: int = 2,
    max_big_per_4bars: int = 4,
) -> None:
    """Enforce >=0.5b post-clearance, Hard/Oni running-8th guard, local Big-Note window caps, and global budget cap."""
    T = len(out)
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

    hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
    if len(hit_idx) == 0:
        return
    last_hit_t = int(hit_idx[-1])

    def _downgrade_priority(idx: int) -> Tuple[int, int, float]:
        # Downgrade non-finale, non-Beat-1, lowest-RMS Big Notes first
        return (
            1 if idx == last_hit_t else 0,
            1 if (idx % ticks_per_meas) == 0 else 0,
            float(rms_t[idx]) if idx < len(rms_t) else 0.0,
        )

    # Local Big-Note window cap 1: <= max_big_per_bar per measure
    n_bars = (T + ticks_per_meas - 1) // ticks_per_meas
    if max_big_per_bar > 0:
        for m in range(n_bars):
            s_t = m * ticks_per_meas
            e_t = min(T, s_t + ticks_per_meas)
            bar_bigs = [s_t + int(k) for k in np.where((out[s_t:e_t] == TOK_BIG_DON) | (out[s_t:e_t] == TOK_BIG_KA))[0]]
            if len(bar_bigs) > max_big_per_bar:
                bar_bigs.sort(key=_downgrade_priority)
                for idx in bar_bigs[: len(bar_bigs) - max_big_per_bar]:
                    out[idx] = TOK_DON if out[idx] == TOK_BIG_DON else TOK_KA

    # Local Big-Note window cap 2: <= max_big_per_4bars per sliding 4-bar window
    if max_big_per_4bars > 0:
        win_starts = range(max(1, n_bars - 3))
        for m in win_starts:
            s_t = m * ticks_per_meas
            e_t = min(T, (m + 4) * ticks_per_meas)
            win_bigs = [s_t + int(k) for k in np.where((out[s_t:e_t] == TOK_BIG_DON) | (out[s_t:e_t] == TOK_BIG_KA))[0]]
            if len(win_bigs) > max_big_per_4bars:
                win_bigs.sort(key=_downgrade_priority)
                for idx in win_bigs[: len(win_bigs) - max_big_per_4bars]:
                    out[idx] = TOK_DON if out[idx] == TOK_BIG_DON else TOK_KA

    # Global Big-Note budget cap (downgrade weakest-RMS non-final big notes first)
    if len(hit_idx) >= 60:
        big_idx = [int(i) for i in hit_idx if out[i] in (TOK_BIG_DON, TOK_BIG_KA)]
        max_big = max(1, int(big_cap * len(hit_idx)))
        if len(big_idx) > max_big:
            removable = [i for i in big_idx if i != last_hit_t]
            removable.sort(key=lambda idx: (0 if (idx % ticks_per_meas) != 0 else 1, float(rms_t[idx])))
            for idx in removable[: len(big_idx) - max_big]:
                out[idx] = TOK_DON if out[idx] == TOK_BIG_DON else TOK_KA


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
      2. Big-note >=0.5b post-clearance, running-8th guard, and Namco budget caps (pre-cluster).
      3. Hard single-color/<=3-note 16th discipline and Oni odd-length/mixed-color 16th grammar
         with DDK/KKD exit-color contrast.
      4. Beat-1 Don anchoring and Oni Beat-4 vs Beat-2 Ka balance.
      5. Lower-difficulty & global bar-repetition relief on 4-bar phrase boundaries, followed by
         re-verifying Big-Note clearance & budget cap so injected/shifted notes stay compliant.
      6. Final strict anti-ping-pong safety sweep (guarantees <= alt_cap).
      7. Namco Finale Resolution (final hit promoted to Big Don/Ka if not already 3/4/8).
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
    # Pass 0: Clean Leading Intro (Prune Isolated Stray Blips Before >=4 Empty Bars)
    # ------------------------------------------------------------------
    if num_measures >= 16:
        bar_hits: List[int] = []
        bar_any: List[bool] = []
        for m_i in range(num_measures):
            s_t = m_i * ticks_per_meas
            e_t = min(T, s_t + ticks_per_meas)
            seg = out[s_t:e_t]
            h_cnt = int(np.sum((seg >= TOK_DON) & (seg <= TOK_BIG_KA)))
            bar_hits.append(h_cnt)
            bar_any.append(bool(np.any(seg != TOK_EMPTY)))

        sustained_m: Optional[int] = None
        for m_i in range(num_measures):
            win_end = min(num_measures, m_i + 4)
            active_hit_bars = sum(1 for k in range(m_i, win_end) if bar_hits[k] > 0)
            total_win_hits = sum(bar_hits[m_i:win_end])
            if bar_hits[m_i] > 0 and (active_hit_bars >= 2 or total_win_hits >= 4):
                sustained_m = m_i
                break

        if sustained_m is not None and sustained_m > 0:
            # Verify there is meaningful content from sustained_m onward before pruning intro blips
            post_hits = sum(bar_hits[sustained_m:])
            if post_hits >= 8:
                spans: List[Tuple[int, int]] = []
                m_i = 0
                while m_i < sustained_m:
                    if bar_any[m_i]:
                        sp_s = m_i
                        while m_i < sustained_m and bar_any[m_i]:
                            m_i += 1
                        spans.append((sp_s, m_i - 1))
                    else:
                        m_i += 1
                anchor_m = sustained_m
                for sp_s, sp_e in reversed(spans):
                    gap_bars = anchor_m - sp_e - 1
                    if gap_bars >= 4:
                        out[sp_s * ticks_per_meas : min(T, (sp_e + 1) * ticks_per_meas)] = TOK_EMPTY
                    else:
                        anchor_m = sp_s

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
    _enforce_big_note_clearance_and_budget(out, diff_name, big_cap, rms_t, ticks_per_meas)

    # Pass 2b: Oni/Edit phrase-landmark Big-Note accents when chart is ultra-sparse on accents (<1.5%)
    if (
        diff_name in ("Oni", "Edit")
        and num_measures >= 32
        and config.big_note_sensitivity >= 0.30
    ):
        hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
        if len(hit_idx) >= 120:
            cur_big = int(np.sum((out == TOK_BIG_DON) | (out == TOK_BIG_KA)))
            if cur_big / float(len(hit_idx)) < 0.015:
                target_big = min(int(0.025 * len(hit_idx)), max(cur_big + 6, int(0.02 * len(hit_idx))))
                gogo_starts = {gs for gs, _ in gogo_ranges}
                hit_pos_map = {int(t_h): i_h for i_h, t_h in enumerate(hit_idx)}
                cands_b: List[Tuple[float, int]] = []
                for m_i in range(num_measures):
                    t_b1 = m_i * ticks_per_meas
                    if t_b1 >= T or out[t_b1] not in (TOK_DON, TOK_KA):
                        continue
                    hi_pos = hit_pos_map.get(t_b1)
                    if hi_pos is None:
                        continue
                    # Require clean >=0.5b post-clearance so 16th streams stay safe (Beat-1 pickups into 30.. are authentic!)
                    if hi_pos + 1 < len(hit_idx) and (int(hit_idx[hi_pos + 1]) - t_b1) < 6:
                        continue
                    if m_i in gogo_starts or (m_i % 4 == 0):
                        prio = (2.5 if m_i in gogo_starts else (1.0 if m_i % 8 == 0 else 0.4)) + float(rms_t[t_b1])
                        cands_b.append((prio, t_b1))
                cands_b.sort(reverse=True)
                for _, t_b1 in cands_b:
                    if cur_big >= target_big:
                        break
                    out[t_b1] = TOK_BIG_DON if out[t_b1] == TOK_DON else TOK_BIG_KA
                    cur_big += 1
                _enforce_big_note_clearance_and_budget(out, diff_name, big_cap, rms_t, ticks_per_meas)

    # ------------------------------------------------------------------
    # Pass 3: 16th-Note Cluster Grammar (Hard & Oni / Edit)
    # ------------------------------------------------------------------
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
                motifs_5 = ((0, 0, 1, 0, 0), (0, 1, 1, 1, 0), (1, 1, 0, 1, 1), (0, 0, 1, 1, 0), (0, 0, 1, 0, 1))
                motifs_7 = ((0, 0, 1, 1, 0, 0, 1), (1, 1, 0, 0, 1, 1, 0), (0, 0, 0, 1, 1, 1, 0))
                conv = 0
                for cl in mono_clusters:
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
                        pat = motifs_5[conv % len(motifs_5)]
                        if (cl[0] % ticks_per_meas) == 0 and pat[0] != 0:
                            pat = motifs_5[0]
                        for t, col in zip(cl, pat):
                            out[t] = _with_color(int(out[t]), col)
                        conv += 1
                    elif len(cl) == 7:
                        pat = motifs_7[conv % len(motifs_7)]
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
    # Pass 4: Beat-1 Don Anchoring & Oni Beat-4 vs Beat-2 Ka Balance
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
            # If Beat-2 Ka is abnormally high (>52%) or exceeds Beat-4 Ka, rebalance Beat-2 Kas to Don
            if r2 > 0.52 or (r2 > r4 and r4 < 0.48):
                target_r2 = min(0.42, max(0.24, r4 - 0.04))
                n_flip = max(0, len(b2_ka) - int(round(target_r2 * len(b2_hits))))
                # Prefer non-cluster Beat-2 Kas first, then cluster-edge Beat-2 Kas (avoid breaking DDK/KKD)
                non_cl_b2 = [t for t in b2_ka if t not in cluster_ticks]
                non_cl_b2.sort(key=lambda t: float(high_t[t] - low_t[t]))
                cl_b2 = [t for t in b2_ka if t in cluster_ticks]
                cl_b2.sort(key=lambda t: float(high_t[t] - low_t[t]))
                for t in (non_cl_b2 + cl_b2)[:n_flip]:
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
                # Hard / Oni / Edit: cycle Beat-4 / Beat-3.5 / Beat-3 variations (allow 16th flip on Oni/Edit when stuck in >=3-bar loop)
                for k_c in range(3):
                    off_t = (36, 42, 24)[(var_cursor + k_c) % 3]
                    t_cand = m_start + off_t
                    if _is_hit(int(out[t_cand])) and out[t_cand] not in (TOK_BIG_DON, TOK_BIG_KA):
                        in_16 = (t_cand >= 3 and _is_hit(int(out[t_cand - 3]))) or (
                            t_cand + 3 < T and _is_hit(int(out[t_cand + 3]))
                        )
                        if (not in_16) or (diff_name in ("Oni", "Edit") and streak >= 3):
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

    # Re-verify Big-Note clearance, running-8th guard, & budget cap after Pass 5
    # (Easy repetition relief can inject TOK_BIG_DON and Normal relief can insert hits near big notes)
    _enforce_big_note_clearance_and_budget(out, diff_name, big_cap, rms_t, ticks_per_meas)

    # ------------------------------------------------------------------
    # Pass 5b: Phrase-Aware Monochrome Run Breaker (Eliminates boring 15-60 note Don walls)
    # ------------------------------------------------------------------
    # Flips a bright, non-Beat-1 2-to-3 note answering sub-phrase (or an entire Hard 16th cluster)
    # to the opposite color so call-and-response phrasing feels lively and authentic.
    same_cap = {"Easy": 10, "Normal": 9, "Hard": 8, "Oni": 7, "Edit": 7}.get(diff_name, 8)
    for _pass_iter in range(6):
        clusters_cur = _find_16th_clusters(out) if diff_name in ("Hard", "Oni", "Edit") else []
        cluster_by_tick: Dict[int, List[int]] = {}
        for cl in clusters_cur:
            for ct in cl:
                cluster_by_tick[ct] = cl

        hit_idx = np.where((out >= TOK_DON) & (out <= TOK_BIG_KA))[0]
        if len(hit_idx) <= same_cap:
            break

        # Find contiguous same-color runs (reset across rolls or >= 1 full empty bar)
        runs: List[Tuple[int, int, int]] = []  # (start_hi, end_hi_inclusive, color)
        r_start = 0
        r_col = _color_of(int(out[hit_idx[0]]))
        for k in range(1, len(hit_idx)):
            t_prev = int(hit_idx[k - 1])
            t_cur = int(hit_idx[k])
            c_cur = _color_of(int(out[t_cur]))
            has_roll_between = bool(np.any(roll_mask[t_prev + 1 : t_cur])) if t_cur > t_prev + 1 else False
            if c_cur == r_col and (t_cur - t_prev) <= ticks_per_meas and not has_roll_between:
                continue
            if (k - r_start) > same_cap:
                runs.append((r_start, k - 1, r_col))
            r_start = k
            r_col = c_cur
        if (len(hit_idx) - r_start) > same_cap:
            runs.append((r_start, len(hit_idx) - 1, r_col))

        if not runs:
            break

        changed_any = False
        for r_s, r_e, run_col in runs:
            opp_col = 1 - run_col
            pos = r_s
            while (r_e - pos + 1) > same_cap:
                # Target break window in the second half of the allowed run
                win_lo = pos + max(2, same_cap - 4)
                win_hi = min(r_e, pos + same_cap)

                best_span: Optional[List[int]] = None
                best_score = -1e9

                for cand_i in range(win_lo, win_hi + 1):
                    t0 = int(hit_idx[cand_i])
                    # Prefer whole Hard 16th cluster flip (preserves 100% single-color Hard 16ths!)
                    if diff_name == "Hard" and t0 in cluster_by_tick:
                        cl_ticks = cluster_by_tick[t0]
                        if cl_ticks[0] == t0 and (t0 % ticks_per_meas) != 0:
                            sc = 2.0 + float(np.mean([high_t[ct] - low_t[ct] for ct in cl_ticks]))
                            if sc > best_score:
                                best_score = sc
                                best_span = list(cl_ticks)
                            continue
                        if t0 in cluster_by_tick:
                            continue
                    # Avoid splitting Oni/Edit 16th clusters mid-cluster unless we flip the whole cluster
                    if diff_name in ("Oni", "Edit") and t0 in cluster_by_tick:
                        cl_ticks = cluster_by_tick[t0]
                        if cl_ticks[0] == t0 and len(cl_ticks) <= 3:
                            sc = 1.6 + float(np.mean([high_t[ct] - low_t[ct] for ct in cl_ticks]))
                            if sc > best_score:
                                best_score = sc
                                best_span = list(cl_ticks)
                        continue

                    # Prefer musical 2-note answering sub-phrase (KK instead of lonely single K!)
                    span = [t0]
                    if cand_i + 1 <= r_e:
                        t1 = int(hit_idx[cand_i + 1])
                        if (
                            (t1 - t0) <= 12
                            and (t1 % ticks_per_meas) != 0
                            and t1 not in cluster_by_tick
                            and not np.any(roll_mask[t0 + 1 : t1])
                        ):
                            span.append(t1)
                            # Optional 3-note answer on Normal/Hard when inside a tight 8th phrase
                            if diff_name in ("Normal", "Hard") and cand_i + 2 <= r_e:
                                t2 = int(hit_idx[cand_i + 2])
                                if (
                                    (t2 - t1) == (t1 - t0)
                                    and (t2 - t1) <= 6
                                    and (t2 % ticks_per_meas) != 0
                                    and t2 not in cluster_by_tick
                                    and not np.any(roll_mask[t1 + 1 : t2])
                                ):
                                    span.append(t2)

                    b1_pen = -3.0 if (t0 % ticks_per_meas) == 0 else 0.0
                    # Bonus for Beat 3 / Beat 4 answering positions
                    pos_in_bar = t0 % ticks_per_meas
                    beat_bonus = 0.6 if pos_in_bar in (24, 30, 36, 42) else (0.2 if pos_in_bar in (12, 18) else 0.0)
                    motif_bonus = 0.7 if len(span) >= 2 else 0.0
                    timbre = float(np.mean([high_t[ct] - low_t[ct] for ct in span]))
                    sc = b1_pen + beat_bonus + motif_bonus + timbre
                    if sc > best_score:
                        best_score = sc
                        best_span = span

                if best_span is None:
                    t_fb = int(hit_idx[win_hi])
                    if diff_name == "Hard" and t_fb in cluster_by_tick:
                        best_span = list(cluster_by_tick[t_fb])
                    else:
                        best_span = [t_fb]

                for ct in best_span:
                    out[ct] = _with_color(int(out[ct]), opp_col)
                changed_any = True

                # Advance past the last flipped tick in hit_idx
                last_flipped_t = max(best_span)
                nxt_pos = win_hi + 1
                for k_adv in range(pos, r_e + 1):
                    if int(hit_idx[k_adv]) > last_flipped_t:
                        nxt_pos = k_adv
                        break
                pos = max(pos + 1, nxt_pos)

        if not changed_any:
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
            if out[last_t] in (TOK_DON, TOK_KA, TOK_BIG_DON, TOK_BIG_KA):
                # Ensure >= 0.5 beat (6 ticks) pre-clearance before the finale Big Note
                # so it doesn't sit cramped on the back of a 16th cluster (e.g. 12224 -> 12204)
                if len(nonzero) >= 2:
                    prev_t = int(nonzero[-2])
                    if (last_t - prev_t) < 6 and _is_hit(int(out[prev_t])):
                        # If last_t is off an 8th boundary and shifting onto the next 8th gives >= 6 ticks, shift
                        shift = (6 - (last_t % 6)) if (last_t % 6) != 0 else 0
                        if (
                            shift > 0
                            and (last_t + shift) < T
                            and ((last_t + shift) - prev_t) >= 6
                            and not np.any(roll_mask[last_t + 1 : last_t + shift + 1])
                        ):
                            out[last_t + shift] = (
                                TOK_BIG_DON if _color_of(int(out[last_t])) == 0 else TOK_BIG_KA
                            )
                            out[last_t] = TOK_EMPTY
                            last_t = last_t + shift
                        else:
                            for k in range(max(0, last_t - 5), last_t):
                                if _is_hit(int(out[k])):
                                    out[k] = TOK_EMPTY
                if out[last_t] == TOK_DON:
                    out[last_t] = TOK_BIG_DON
                elif out[last_t] == TOK_KA:
                    out[last_t] = TOK_BIG_KA
                # Keep the finale's bar/4-bar window compliant with local Big-Note caps (preserving last_t)
                _enforce_big_note_clearance_and_budget(out, diff_name, big_cap, rms_t, ticks_per_meas)

    return out
