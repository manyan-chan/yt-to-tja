"""Step 3: V4 Official Namco-inspired OpenTaiko / TJAPlayer3 (.tja) beatmap generator & strict validator.

Key V4 architecture:
  - Local rolling-window (±4 measures) adaptive onset normalization blended with global floor
    so quiet verses remain playable while loud choruses pop.
  - All-pairs phrase group memory (phrase_group_ids) so Chorus 1 <-> Chorus 2 and Verse 1 <-> Verse 2
    share consistent, memorable rhythmic & color motifs.
  - Normalized [-1, +1] timbre scoring + Viterbi / DP sequence optimizer tracking (color, run_len, hand_parity)
    with canonical 3/4/5/7/8-note compound motifs and symmetrical call-and-response (no destructive post-hoc pass!).
  - Hierarchical difficulty generation (Oni -> Hard -> Normal -> Easy) so lower courses are faithful rhythmic
    reductions of Oni, plus dynamic LEVEL (1-10) calculation from BPM, NPS, peak 2s burst NPS, and color switches.
  - Quarter-aligned Drumrolls (5...8), Go-Go climax Big Drumrolls (6...8), poppable Balloons (7...8 <= 13 hps),
    automatic #BPMCHANGE drift emission, and per-measure 12-step triplet grid support.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from yt_to_tja.config import (
    ALL_DIFFICULTY_ORDER,
    AnalysisResult,
    ChartConfig,
    CourseStats,
    DEFAULT_DIFFICULTY_PRESETS,
    DIFFICULTY_ORDER,
    DifficultyPreset,
    GridStepFeature,
    SongMetadata,
    get_creativity_profile,
)
from yt_to_tja.downloader import AUDIO_FILENAME
from yt_to_tja.utils import format_tja_offset, sanitize_tja_header_value

from yt_to_tja.coloring import (
    CLUSTER_VOCAB_ARCADE,
    CLUSTER_VOCAB_HARD,
    ICONIC_CLUSTER_PAIR_BONUS,
    PATTERN_FLOW_BONUS,
    _calibrate_don_bias,
    _invert_colors,
    _optimize_colors_viterbi_and_motifs,
    _pick_best_cluster_motif,
    _spectral_ka_score,
    _viterbi_color_phrase,
)
from yt_to_tja.rhythm import (
    BAR_TEMPLATES_EASY,
    HALF_TEMPLATES_NORMAL,
    HALF_TEMPLATES_ONI,
    _build_course_rolls_and_blocked,
    _build_local_adaptive_signals,
    _build_master_oni_rhythm_masks,
    _compute_balloon_hits,
    _compute_tempo_activity_mult,
    _dominant_bpm,
    _find_drumrolls_and_balloons,
    _fit_half_measure_template,
    _format_hybrid_48_measure,
    _format_triplet_measure,
    _reduce_oni_masks_hierarchically,
)
from yt_to_tja.scoring import (
    _compute_dynamic_level,
    _compute_shinuchi_scoring,
    enforce_monotonic_course_levels,
)
from yt_to_tja.validator import VALID_MEASURE_DIVISORS, VALID_NOTE_CHARS, validate_tja


def _enforce_procedural_hard_stamina_and_breathing(
    grid: List[str],
    steps: Sequence[GridStepFeature],
    gogo_measure_set: set[int],
    dom_bpm: float,
    subdivisions: int = 16,
) -> None:
    """Enforce BPM-aware Hard stamina, back-to-back 16th de-chaining, and phrase breathing on a 16-step grid.

    Mirrors the ML Hard polish guardrails:
      1. De-chains Oni-style back-to-back 16th clusters across barlines/beats (e.g. 1110 | 1110).
      2. Caps uninterrupted <= 0.5-beat (gap <= 2 steps) chains (<= 10 non-Go-Go / <= 14 Go-Go;
         <= 8 non-Go-Go / <= 12 Go-Go at >= 180 BPM) by dropping the weakest off-beat 8th note
         (never Beat 1, finale, Big Notes, or inside a 16th cluster) to open a >= 1.0-beat gap.
      3. Guarantees >= 1.5-beat (6-step) phrase breathing rests every <= 32 notes (>= 180 BPM)
         or <= 36 notes (< 180 BPM) on phrase-end bar tails.
    """
    n = len(grid)
    if subdivisions != 16 or n == 0:
        return
    num_measures = n // subdivisions

    def _find_clusters_16() -> List[List[int]]:
        hits_16 = [i for i, ch in enumerate(grid) if ch in ("1", "2", "3", "4")]
        if len(hits_16) < 2:
            return []
        res: List[List[int]] = []
        cur = [hits_16[0]]
        for k in range(1, len(hits_16)):
            if hits_16[k] - hits_16[k - 1] == 1:
                cur.append(hits_16[k])
            else:
                if len(cur) >= 2:
                    res.append(cur)
                cur = [hits_16[k]]
        if len(cur) >= 2:
            res.append(cur)
        return res

    def _step_energy(idx: int) -> float:
        if 0 <= idx < len(steps):
            return float(steps[idx].onset_strength)
        return 0.0

    # Step 1: De-chain back-to-back 16th clusters (e.g. Beat-4 1110 | Beat-1 1110)
    min_cluster_ioi = 6 if dom_bpm >= 180.0 else 4
    clusters = _find_clusters_16()
    hit_all = [i for i, ch in enumerate(grid) if ch in ("1", "2", "3", "4")]
    if not hit_all:
        return
    last_h = hit_all[-1]

    if len(clusters) >= 2:
        def _simplify_cl(cl: List[int]) -> None:
            anchor = next((t for t in cl if (t % 4) == 0), cl[0])
            for t in cl:
                if t == anchor or t == last_h or grid[t] in ("3", "4"):
                    continue
                grid[t] = "0"

        kept_prev = clusters[0]
        for cl in clusters[1:]:
            gap = cl[0] - kept_prev[-1]
            has_roll = any(grid[q] in "56789" for q in range(kept_prev[-1] + 1, cl[0]))
            if not has_roll and gap < min_cluster_ioi:
                if (cl[0] % subdivisions) == 0 and (kept_prev[0] % subdivisions) != 0:
                    _simplify_cl(kept_prev)
                    kept_prev = cl
                else:
                    _simplify_cl(cl)
            else:
                kept_prev = cl

    # Step 2: BPM-aware continuous <= 0.5-beat (gap <= 2 steps) 8th/16th chain cap
    non_gogo_cap = 8 if dom_bpm >= 180.0 else 10
    gogo_cap = 12 if dom_bpm >= 180.0 else 14
    phrase_cap = 32 if dom_bpm >= 180.0 else 36

    cluster_ticks = {t for cl in _find_clusters_16() for t in cl}
    hit_idx = [i for i, ch in enumerate(grid) if ch in ("1", "2", "3", "4")]
    if len(hit_idx) <= non_gogo_cap:
        return
    last_h = hit_idx[-1]

    chain: List[int] = [hit_idx[0]]
    for k in range(1, len(hit_idx)):
        ip, ic = hit_idx[k - 1], hit_idx[k]
        has_roll = any(grid[q] in "56789" for q in range(ip + 1, ic))
        if (ic - ip) <= 2 and not has_roll:
            chain.append(ic)
        else:
            chain = [ic]

        cap = gogo_cap if (ic // subdivisions) in gogo_measure_set else non_gogo_cap
        while len(chain) > cap:
            mid_pos = max(1, len(chain) // 2)
            cands: List[Tuple[int, float, int, int, int]] = []
            for pos in range(1, len(chain)):
                idx_c = chain[pos]
                if (
                    idx_c == last_h
                    or (idx_c % subdivisions) == 0
                    or grid[idx_c] in ("3", "4")
                    or idx_c in cluster_ticks
                ):
                    continue
                prev_i = chain[pos - 1]
                next_i = chain[pos + 1] if pos + 1 < len(chain) else (hit_idx[k + 1] if k + 1 < len(hit_idx) else n + 16)
                if (next_i - prev_i) < 4:
                    continue
                off_bar = idx_c % subdivisions
                if (idx_c % 4) == 2:
                    tier = 0 if pos >= mid_pos else 1
                elif off_bar in (4, 12):
                    tier = 2
                else:
                    tier = 3
                breath_pref = 0 if off_bar in (14, 6) else 1
                cands.append((tier, _step_energy(idx_c), breath_pref, -pos, pos))

            if not cands:
                break
            cands.sort()
            drop_pos = cands[0][4]
            grid[chain[drop_pos]] = "0"
            chain = chain[drop_pos + 1 :]

    # Step 3: Phrase breathing room (>= 1.5-beat / 6-step rest every <= phrase_cap notes)
    hit_idx = [i for i, ch in enumerate(grid) if ch in ("1", "2", "3", "4")]
    if len(hit_idx) <= phrase_cap:
        return
    last_h = hit_idx[-1]
    cluster_ticks = {t for cl in _find_clusters_16() for t in cl}

    streak: List[int] = [hit_idx[0]]
    for k in range(1, len(hit_idx)):
        ip, ic = hit_idx[k - 1], hit_idx[k]
        has_roll = any(grid[q] in "56789" for q in range(ip + 1, ic))
        if (ic - ip) < 6 and not has_roll:
            streak.append(ic)
        else:
            streak = [ic]

        if len(streak) > phrase_cap:
            lo_m = streak[max(0, len(streak) // 3)] // subdivisions
            hi_m = min(num_measures - 1, streak[-1] // subdivisions)
            bar_cands: List[Tuple[int, int, int, float, int]] = []
            for m_i in range(lo_m, hi_m + 1):
                b_s = m_i * subdivisions
                tail_s = b_s + 11  # Leave step 10 intact -> 16 - 10 = 6 steps (1.50 beats) to next Beat 1
                tail_e = min(n, b_s + subdivisions)
                if tail_s >= tail_e or tail_e > last_h - 4:
                    continue
                if any(grid[q] in "56789" for q in range(b_s, tail_e)):
                    continue
                if any(grid[q] in ("3", "4") for q in range(tail_s, tail_e)):
                    continue
                tail_hits = [q for q in range(tail_s, tail_e) if grid[q] in ("1", "2")]
                if not tail_hits:
                    continue
                if any(q in cluster_ticks for q in tail_hits):
                    continue
                prev_hits = [s_i for s_i in streak if s_i < tail_s]
                next_hits = [s_i for s_i in streak if s_i >= tail_e]
                left_i = prev_hits[-1] if prev_hits else (b_s - subdivisions)
                right_i = next_hits[0] if next_hits else (hit_idx[k + 1] if k + 1 < len(hit_idx) else n + 16)
                if (right_i - left_i) < 6:
                    continue
                phrase_rank = 0 if (m_i % 4 == 3) else (1 if (m_i % 2 == 1) else 2)
                gogo_rank = 1 if m_i in gogo_measure_set else 0
                tot_e = sum(_step_energy(q) for q in tail_hits)
                bar_cands.append((phrase_rank, gogo_rank, len(tail_hits), tot_e, m_i))

            if bar_cands:
                bar_cands.sort()
                best_m = bar_cands[0][4]
                tail_s = best_m * subdivisions + 11
                tail_e = min(n, (best_m + 1) * subdivisions)
                for q in range(tail_s, tail_e):
                    grid[q] = "0"
                streak = [s_i for s_i in streak if s_i >= tail_e]


def _assemble_course_from_masks(
    analysis: AnalysisResult,
    preset: DifficultyPreset,
    config: ChartConfig,
    measure_masks: Optional[List[str]],
    roll_events: List[Tuple[int, int, str]],
    balloon_counts: List[int],
    blocked_indices: set[int],
    raw_ka_scores: List[float],
    centroid_thresh: float,
    bandwidth_thresh: float,
    hlr_thresh: float,
    onsets_arr: np.ndarray,
    rms_floor: float,
    gogo_ranges: List[Tuple[int, int]],
    gogo_measure_set: set[int],
    shared_big_landmarks: Optional[set[int]] = None,
) -> Tuple[List[str], CourseStats, List[int], set[int]]:
    """Color a course's rhythm masks via Viterbi DP + motifs, add Big Notes, finale, triplets, and expressive directives."""
    steps = analysis.steps
    subdivisions = analysis.subdivisions_per_measure
    total_steps = len(steps)
    num_measures = total_steps // subdivisions
    style = config.chart_style
    use_fun_sculpting = style != "Strict Spectral"

    if total_steps == 0:
        empty_measure = ("0" * subdivisions) + ","
        stats = CourseStats(
            course=preset.name,
            level=config.level_overrides.get(preset.name, preset.default_level),
            measures=1,
            don=0,
            ka=0,
            big_don=0,
            big_ka=0,
            drumrolls=0,
            total_notes=0,
            notes_per_second=0.0,
        )
        return [empty_measure], stats, [], set()

    grid: List[str] = ["0"] * total_steps

    # 1. Write Drumrolls ('5'/'6'...'8'), Balloons ('7'...'8'), & Kusudama ('9'...'8')
    for start_idx, end_idx, start_char in roll_events:
        grid[start_idx] = start_char
        for k in range(start_idx + 1, end_idx):
            grid[k] = "0"
        grid[end_idx] = "8"

    # 2. Place note skeleton & calibrate bounded [-1, +1] timbre scores
    don_bias = 0.0
    if use_fun_sculpting and measure_masks is not None and subdivisions == 16:
        placed_positions: List[int] = []
        for m, mask in enumerate(measure_masks):
            m_start = m * subdivisions
            for s, ch in enumerate(mask):
                idx = m_start + s
                if ch == "1" and idx not in blocked_indices and grid[idx] == "0":
                    placed_positions.append(idx)

        don_bias = _calibrate_don_bias(raw_ka_scores, placed_positions, preset.target_don_ratio)
        ka_scores = [float(np.clip(sc - don_bias, -1.0, 1.0)) for sc in raw_ka_scores]
        for idx in placed_positions:
            grid[idx] = "2" if ka_scores[idx] > 0.0 else "1"
    else:
        ka_scores = raw_ka_scores
        base_onset_pct = float(np.clip(preset.onset_percentile + (0.5 - config.sensitivity) * 50.0, 5.0, 96.0))
        onset_thresh = float(np.percentile(onsets_arr, base_onset_pct)) if len(onsets_arr) else float("inf")
        allowed_set = set(preset.allowed_steps)
        last_note_idx = -preset.min_step_gap - 1
        for idx, step in enumerate(steps):
            if idx in blocked_indices or step.step_index not in allowed_set:
                continue
            if idx - last_note_idx < preset.min_step_gap or not step.is_onset_peak:
                continue
            if step.onset_strength < onset_thresh or step.rms < rms_floor:
                continue
            grid[idx] = "2" if ka_scores[idx] > 0.0 else "1"
            last_note_idx = idx

    # 2b. BPM-aware Hard stamina, back-to-back 16th de-chaining, & phrase breathing room
    dom_bpm = _dominant_bpm(analysis)
    if preset.name == "Hard" and use_fun_sculpting and subdivisions == 16 and total_steps > 0:
        _enforce_procedural_hard_stamina_and_breathing(
            grid, steps, gogo_measure_set, dom_bpm, subdivisions=subdivisions
        )

    # 3. Viterbi DP + canonical 16th-note compound motifs (NO destructive post-hoc pass!)
    cluster_count = _optimize_colors_viterbi_and_motifs(
        grid, ka_scores, steps, preset, dom_bpm, style, gogo_measure_set
    )

    # 4. Phrase Group Color Coherence (full 8/16-bar Chorus 1 <-> Chorus 2) & 2-Bar Mirror Symmetry!
    #    Scales non-Go-Go verse lock strictness & motif rotation by Creativity preset while keeping Go-Go hooks cohesive.
    if use_fun_sculpting and subdivisions == 16:
        c_prof = get_creativity_profile(config.creativity)
        group_ids = analysis.phrase_group_ids
        sim_refs = analysis.measure_similar_ref
        sim_scores = analysis.measure_similar_score
        has_groups = len(group_ids) == num_measures
        has_sims = len(sim_refs) == num_measures and len(sim_scores) == num_measures

        group_anchor: Dict[int, int] = {}
        group_clone_counts: Dict[int, int] = {}
        max_group_clones = max(16, int(round(num_measures * 0.28)))
        for m in range(num_measures):
            m_start = m * subdivisions
            m_slice = grid[m_start : m_start + subdivisions]
            if any(c in "56789" for c in m_slice) or not any(c in ("1", "2") for c in m_slice):
                continue

            in_gogo_m = m in gogo_measure_set
            # Creative mode skips verbatim verse color-locking while preserving Go-Go chorus hooks
            if (not in_gogo_m) and c_prof.proc_verse_group_lock == "off":
                continue

            ref: Optional[int] = None
            chosen_gid: Optional[int] = None
            verse_clone_cap = max_group_clones if in_gogo_m else (
                max_group_clones if c_prof.proc_verse_group_lock == "tight" else max(8, max_group_clones // 2)
            )
            verse_sim_req = 0.88 if in_gogo_m else (0.88 if c_prof.proc_verse_color_clone else 0.94)
            if has_groups and group_ids[m] >= 0:
                gid = group_ids[m]
                if gid in group_anchor:
                    if group_clone_counts.get(gid, 0) < verse_clone_cap:
                        if in_gogo_m or (not has_sims) or sim_scores[m] >= verse_sim_req:
                            ref = group_anchor[gid]
                            chosen_gid = gid
                else:
                    group_anchor[gid] = m
            elif has_sims and sim_refs[m] is not None and sim_scores[m] >= verse_sim_req:
                ref = sim_refs[m]

            if ref is None or ref < 0 or (m - ref) < 4 or m % 4 == 3:
                # Iconic Go-Go 2-Bar & 4-Bar "Hook-and-Twist" Color+Rhythm Locking
                # (Angel Dream, Night of Knights, Saitama 2000, Senbonzakura Ura signature flow-state groove!)
                if (
                    preset.name in ("Hard", "Oni", "Edit")
                    and in_gogo_m
                    and (m % 4 != 3)
                ):
                    for lag in (2, 4):
                        ref_m = m - lag
                        if ref_m < 0 or ref_m not in gogo_measure_set:
                            continue
                        r2_start = ref_m * subdivisions
                        r2_slice = grid[r2_start : r2_start + subdivisions]
                        if (
                            not any(c in "56789" for c in r2_slice)
                            and any(c in ("1", "2") for c in r2_slice)
                            and [c != "0" for c in m_slice] == [c != "0" for c in r2_slice]
                        ):
                            would_triple = (
                                m >= 2
                                and grid[(m - 1) * subdivisions : m * subdivisions] == r2_slice
                                and grid[(m - 2) * subdivisions : (m - 1) * subdivisions] == r2_slice
                            )
                            ref_ka = float(
                                np.mean([ka_scores[r2_start + s] for s in range(subdivisions) if r2_slice[s] != "0"])
                            )
                            cur_ka = float(
                                np.mean([ka_scores[m_start + s] for s in range(subdivisions) if m_slice[s] != "0"])
                            )
                            # Exact color hook by default (builds muscle memory!); mirror-invert on bar-3 contrast shift!
                            do_mirror = would_triple or (lag == 2 and m % 4 == 2 and abs(cur_ka - ref_ka) > 0.22)
                            for s in range(subdivisions):
                                if r2_slice[s] in ("1", "2"):
                                    grid[m_start + s] = (
                                        ("2" if r2_slice[s] == "1" else "1") if do_mirror else r2_slice[s]
                                    )
                            break
                continue
            if in_gogo_m != (ref in gogo_measure_set):
                continue

            r_start = ref * subdivisions
            r_slice = grid[r_start : r_start + subdivisions]
            if any(c in "56789" for c in r_slice) or not any(c in ("1", "2") for c in r_slice):
                continue
            if [c != "0" for c in m_slice] != [c != "0" for c in r_slice]:
                continue

            would_triple = (
                m >= 2
                and grid[(m - 1) * subdivisions : m * subdivisions] == r_slice
                and grid[(m - 2) * subdivisions : (m - 1) * subdivisions] == r_slice
            )
            ref_mean_ka = float(np.mean([ka_scores[r_start + s] for s in range(subdivisions) if r_slice[s] != "0"]))
            cur_mean_ka = float(np.mean([ka_scores[m_start + s] for s in range(subdivisions) if m_slice[s] != "0"]))
            invert_ka_thresh = 0.25 if in_gogo_m else (0.25 if c_prof.proc_verse_color_clone else 0.14)
            should_invert = would_triple or (
                (m - ref == 4) and (preset.name in ("Hard", "Oni", "Edit")) and abs(cur_mean_ka - ref_mean_ka) > invert_ka_thresh
            ) or (
                (not in_gogo_m) and (not c_prof.proc_verse_color_clone) and (m % 4 == 2)
            )
            for s in range(subdivisions):
                ch = r_slice[s]
                if ch in ("1", "2"):
                    grid[m_start + s] = ("2" if ch == "1" else "1") if should_invert else ch
            if chosen_gid is not None:
                group_clone_counts[chosen_gid] = group_clone_counts.get(chosen_gid, 0) + 1

    # 4b. Post-clone color hygiene: enforce Beat-1 Don anchor (>=76%) and cap cross-bar monochrome runs
    if use_fun_sculpting and subdivisions == 16 and total_steps > 0:
        same_cap = {"Easy": 14, "Normal": 12, "Hard": 10, "Oni": 9, "Edit": 9}.get(preset.name, 10)
        # Find 16th-note clusters on the 16-step grid (consecutive hits with gap == 1)
        hit_pos_16 = [i for i, ch in enumerate(grid) if ch in ("1", "2")]
        cl16_by_idx: Dict[int, List[int]] = {}
        if len(hit_pos_16) >= 2:
            cur_cl = [hit_pos_16[0]]
            for k_i in range(1, len(hit_pos_16)):
                if hit_pos_16[k_i] - hit_pos_16[k_i - 1] == 1:
                    cur_cl.append(hit_pos_16[k_i])
                else:
                    if len(cur_cl) >= 2:
                        for ci in cur_cl:
                            cl16_by_idx[ci] = list(cur_cl)
                    cur_cl = [hit_pos_16[k_i]]
            if len(cur_cl) >= 2:
                for ci in cur_cl:
                    cl16_by_idx[ci] = list(cur_cl)

        # Beat-1 Don anchoring (>=76%)
        b1_idxs = [m * subdivisions for m in range(num_measures) if m * subdivisions < total_steps and grid[m * subdivisions] in ("1", "2")]
        if len(b1_idxs) >= 8:
            b1_kas = [idx for idx in b1_idxs if grid[idx] == "2"]
            if (1.0 - len(b1_kas) / float(len(b1_idxs))) < 0.76:
                b1_kas.sort(key=lambda idx: raw_ka_scores[idx])
                need_b1 = int(np.ceil(0.78 * len(b1_idxs))) - (len(b1_idxs) - len(b1_kas))
                for idx in b1_kas[: max(0, need_b1)]:
                    if preset.name == "Hard" and idx in cl16_by_idx:
                        for ci in cl16_by_idx[idx]:
                            grid[ci] = "1"
                    else:
                        grid[idx] = "1"

        # Break cross-bar monochrome runs exceeding `same_cap` using bright 2-note sub-phrases (or full Hard clusters)
        for _iter in range(4):
            hit_pos_16 = [i for i, ch in enumerate(grid) if ch in ("1", "2")]
            if len(hit_pos_16) <= same_cap:
                break
            fixed_any = False
            r_start = 0
            r_col = grid[hit_pos_16[0]]
            runs_16: List[Tuple[int, int, str]] = []
            for k_i in range(1, len(hit_pos_16)):
                ip, ic = hit_pos_16[k_i - 1], hit_pos_16[k_i]
                has_roll_gap = any(grid[q] in "56789" for q in range(ip + 1, ic))
                if grid[ic] == r_col and (ic - ip) <= subdivisions and not has_roll_gap:
                    continue
                if (k_i - r_start) > same_cap:
                    runs_16.append((r_start, k_i - 1, r_col))
                r_start = k_i
                r_col = grid[ic]
            if (len(hit_pos_16) - r_start) > same_cap:
                runs_16.append((r_start, len(hit_pos_16) - 1, r_col))
            if not runs_16:
                break
            for rs, re_i, col_ch in runs_16:
                opp_ch = "2" if col_ch == "1" else "1"
                pos = rs
                while (re_i - pos + 1) > same_cap:
                    win_lo = pos + max(2, same_cap - 4)
                    win_hi = min(re_i, pos + same_cap)
                    best_span: Optional[List[int]] = None
                    best_sc = -1e9
                    for ci in range(win_lo, win_hi + 1):
                        g_idx = hit_pos_16[ci]
                        if preset.name == "Hard" and g_idx in cl16_by_idx:
                            cl_s = cl16_by_idx[g_idx]
                            if cl_s[0] == g_idx and (g_idx % subdivisions) != 0:
                                sc = 1.8 + float(np.mean([raw_ka_scores[q] if opp_ch == "2" else -raw_ka_scores[q] for q in cl_s]))
                                if sc > best_sc:
                                    best_sc = sc
                                    best_span = list(cl_s)
                            continue
                        if preset.name in ("Oni", "Edit") and g_idx in cl16_by_idx:
                            cl_s = cl16_by_idx[g_idx]
                            if cl_s[0] == g_idx and len(cl_s) <= 3:
                                sc = 1.5 + float(np.mean([raw_ka_scores[q] if opp_ch == "2" else -raw_ka_scores[q] for q in cl_s]))
                                if sc > best_sc:
                                    best_sc = sc
                                    best_span = list(cl_s)
                            continue
                        span = [g_idx]
                        if ci + 1 <= re_i:
                            g_nxt = hit_pos_16[ci + 1]
                            if (g_nxt - g_idx) <= 4 and (g_nxt % subdivisions) != 0 and g_nxt not in cl16_by_idx:
                                span.append(g_nxt)
                        b1_pen = -3.0 if (g_idx % subdivisions) == 0 else 0.0
                        timb = float(np.mean([raw_ka_scores[q] if opp_ch == "2" else -raw_ka_scores[q] for q in span]))
                        sc = b1_pen + (0.6 if len(span) >= 2 else 0.0) + timb
                        if sc > best_sc:
                            best_sc = sc
                            best_span = span
                    if best_span is None:
                        fb = hit_pos_16[win_hi]
                        best_span = list(cl16_by_idx[fb]) if (preset.name == "Hard" and fb in cl16_by_idx) else [fb]
                    for q in best_span:
                        grid[q] = opp_ch
                    fixed_any = True
                    last_f = max(best_span)
                    nxt_p = win_hi + 1
                    for ka in range(pos, re_i + 1):
                        if hit_pos_16[ka] > last_f:
                            nxt_p = ka
                            break
                    pos = max(pos + 1, nxt_p)
            if not fixed_any:
                break

    # 5. Upgrade Big Notes ('3'/'4') with authentic Namco musical isolation & budget caps:
    #    - 2/3/4-note SAME-COLOR climax runs (BB, BBB, BBBB, KK, KKK, KKKK) on phrase turnarounds / pre-Go-Go
    #    - Syncopated 8th off-beat accents ONLY when followed by genuine >=1.0-beat breathing space (NEVER inside 10201020!)
    #    - Strict per-course Big-Note budget cap (~13% Easy, ~10% Normal, ~7% Hard, ~5% Oni, ~3.5% Edit) + 1-bar cooldown!
    big_landmarks_out: set[int] = set()
    climax_big_groups: Dict[int, List[int]] = {}
    if config.big_note_sensitivity > 0.01:
        placed_indices = [i for i, ch in enumerate(grid) if ch in ("1", "2")]
        if placed_indices:
            placed_onsets = np.array([steps[i].onset_strength for i in placed_indices], dtype=np.float64)
            placed_impact = np.array(
                [steps[i].onset_strength * (steps[i].rms + 1e-4) for i in placed_indices],
                dtype=np.float64,
            )
            big_pct = float(
                np.clip(preset.big_note_percentile + (0.5 - config.big_note_sensitivity) * 16.0, 74.0, 99.0)
            )
            local_big_onset = float(np.percentile(placed_onsets, big_pct))
            local_big_impact = float(np.percentile(placed_impact, max(70.0, big_pct - 4.0)))
        else:
            local_big_onset = float("inf")
            local_big_impact = float("inf")

        gogo_start_measures = {s_m for s_m, _ in gogo_ranges}
        gogo_end_measures = {e_m for _, e_m in gogo_ranges}
        climax_big_measures: set[int] = set()

        # Empirical Namco Big-Note ratio targets scaled by user sensitivity
        base_big_ratios = {"Easy": 0.13, "Normal": 0.10, "Hard": 0.072, "Oni": 0.052, "Edit": 0.036}
        sens_scale = 0.55 + 0.90 * config.big_note_sensitivity
        max_big_budget = max(
            4,
            int(round(len(placed_indices) * base_big_ratios.get(preset.name, 0.06) * sens_scale)),
        )

        def _has_big_clearance(idx: int, require_full_beat_after: bool = False) -> bool:
            """Ensure physical + musical breathing room around a Big Note (never buried in running 8ths!)."""
            # Easy/Normal always need >=1.0 beat after (3 empty 16th steps); Hard/Oni/Edit need >=1.0 beat on offbeats/beats 2&4
            if preset.name in ("Easy", "Normal") or require_full_beat_after:
                post_empty = 3  # idx+1, idx+2, idx+3 must be '0' -> next note >= 1.0 beat away!
            else:
                post_empty = 1  # idx+1 must be '0' -> next note >= 0.5 beat away (Beat 1/3 Oni/Edit downbeat!)
            pre_empty = 2 if preset.name in ("Easy", "Normal") else 1
            for d in range(1, post_empty + 1):
                if idx + d < total_steps and grid[idx + d] != "0":
                    return False
            for d in range(1, pre_empty + 1):
                if idx - d >= 0 and grid[idx - d] != "0":
                    return False
            return True

        # 5a. Namco phrase-climax same-color 2-note Big Note accents (<=2/bar, <=4 per 4-bar window, budgeted)
        big_counts_bar = [0] * num_measures
        total_big_placed = 0

        def _window_allows_bigs(m_idx: int, add_n: int) -> bool:
            if big_counts_bar[m_idx] + add_n > 2:
                return False
            if num_measures <= 4:
                return sum(big_counts_bar) + add_n <= 4
            for w_s in range(max(0, m_idx - 3), min(num_measures - 3, m_idx + 1)):
                w_sum = sum(big_counts_bar[w_s : w_s + 4])
                if w_sum + add_n > 4:
                    return False
            return True

        if use_fun_sculpting and subdivisions == 16 and config.big_note_sensitivity >= 0.25:
            min_climax_e = 0.42 if preset.name in ("Normal", "Oni") else 0.55
            climax_budget = max(2, max_big_budget - 2)
            # Rank climax candidates so pre-Go-Go and Go-Go climax bars take priority over early verse turns
            climax_bars_ranked: List[Tuple[int, int, float, int]] = []
            for m in range(num_measures):
                m_energy = analysis.measure_energies[m] if m < len(analysis.measure_energies) else 0.5
                is_pre_gogo = (m + 1) in gogo_start_measures
                is_gogo_climax = (m in gogo_measure_set and (m % 4 == 3 or m in gogo_end_measures))
                is_phrase_turn = (m % 8 == 7) or (preset.name in ("Normal", "Oni") and m % 4 == 3 and m_energy >= 0.55)
                if not (is_pre_gogo or is_gogo_climax or is_phrase_turn) or m_energy < min_climax_e:
                    continue
                climax_bars_ranked.append((1 if is_pre_gogo else 0, 1 if is_gogo_climax else 0, m_energy, m))
            climax_bars_ranked.sort(reverse=True)

            for _, _, _, m in climax_bars_ranked:
                if total_big_placed + 2 > climax_budget:
                    break
                m_start = m * subdivisions
                m_slice = grid[m_start : m_start + subdivisions]
                if any(c in "56789" for c in m_slice):
                    continue
                is_pre_gogo = (m + 1) in gogo_start_measures
                is_gogo_climax = (m in gogo_measure_set and (m % 4 == 3 or m in gogo_end_measures))
                if not _window_allows_bigs(m, 2):
                    continue

                q_isolated: List[int] = []
                for s in (0, 4, 8, 12):
                    idx = m_start + s
                    if grid[idx] in ("1", "2") and _has_big_clearance(idx, require_full_beat_after=True):
                        q_isolated.append(idx)

                second_half_q = [idx for idx in q_isolated if steps[idx].step_index in (8, 12)]
                first_half_q = [idx for idx in q_isolated if steps[idx].step_index in (0, 4)]
                half_bar_q = [idx for idx in q_isolated if steps[idx].step_index in (0, 8)]
                has_8th_h1 = any(grid[m_start + s] in ("1", "2") for s in (2, 6))
                has_8th_h2 = any(grid[m_start + s] in ("1", "2") for s in (10, 14))
                upgrade_targets: List[int] = []
                if len(half_bar_q) == 2 and not has_8th_h1 and not has_8th_h2:
                    upgrade_targets = half_bar_q
                elif len(second_half_q) == 2 and not has_8th_h2:
                    upgrade_targets = second_half_q
                elif len(first_half_q) == 2 and not has_8th_h1 and (is_pre_gogo or is_gogo_climax):
                    upgrade_targets = first_half_q

                if upgrade_targets:
                    ka_votes = sum(1 for idx in upgrade_targets if grid[idx] == "2")
                    big_ch = "4" if ka_votes > len(upgrade_targets) / 2.0 else "3"
                    for idx in upgrade_targets:
                        grid[idx] = big_ch
                        big_landmarks_out.add(idx)
                    if len(upgrade_targets) >= 2:
                        grp = list(upgrade_targets)
                        for idx in grp:
                            climax_big_groups[idx] = grp
                    big_counts_bar[m] += len(upgrade_targets)
                    total_big_placed += len(upgrade_targets)
                    climax_big_measures.add(m)

        # 5b. Budgeted, musically-anchored single Big Notes (ranked by impact + phrase importance!)
        #     - Go-Go Beat-1 downbeats always qualify (if >=0.5b clear).
        #     - Off-beat 8th Big Notes & beats 2/4 MUST have >=1.0 beat empty after (never buried inside 10201020!).
        #     - Greedy selection enforces 1-measure (16-step) cooldown and empirical Namco budget cap!
        allowed_big_steps = (0, 4, 8, 12) if preset.name == "Easy" else (0, 2, 4, 6, 8, 10, 12, 14)
        existing_bigs = {i for i in placed_indices if grid[i] in ("3", "4")}
        candidates_5b: List[Tuple[float, int]] = []

        for idx in placed_indices:
            if idx in existing_bigs:
                big_landmarks_out.add(idx)
                continue
            step = steps[idx]
            if step.measure_index in climax_big_measures:
                continue
            if use_fun_sculpting and step.step_index not in allowed_big_steps:
                continue

            is_offbeat_8th = step.step_index in (2, 6, 10, 14)
            is_gogo_entry = step.measure_index in gogo_start_measures and step.step_index == 0
            # Require full 1.0-beat breathing space after for ALL standalone Big Notes except Go-Go Beat-1 entries!
            # Prevents weird random Big Notes from popping up inside running 10201020 8th-note streams!
            need_full_beat = not is_gogo_entry
            if use_fun_sculpting and not _has_big_clearance(idx, require_full_beat_after=need_full_beat):
                continue

            in_gogo = step.measure_index in gogo_measure_set
            is_shared_landmark = bool(shared_big_landmarks and idx in shared_big_landmarks)
            gogo_scale = 0.88 if in_gogo else 1.0
            offbeat_scale = 1.05 if is_offbeat_8th else 1.0
            impact = step.onset_strength * (step.rms + 1e-4)
            is_strong_peak = (
                step.onset_strength >= local_big_onset * gogo_scale * offbeat_scale
                and impact >= local_big_impact * gogo_scale * offbeat_scale
            )

            if is_strong_peak or (use_fun_sculpting and is_gogo_entry) or (
                use_fun_sculpting and is_shared_landmark and step.onset_strength >= local_big_onset * 0.72
            ):
                # Priority score: Go-Go entries & Beat-1 phrase anchors > strong shared peaks > off-beats
                norm_imp = impact / max(1e-6, local_big_impact)
                prio = norm_imp
                if is_gogo_entry:
                    prio += 5.0
                elif step.step_index == 0 and (step.measure_index % 4 == 0):
                    prio += 1.2
                elif step.step_index == 0:
                    prio += 0.5
                if is_shared_landmark:
                    prio += 0.65
                if is_offbeat_8th:
                    prio -= 0.15
                candidates_5b.append((prio, idx))

        # Select highest-priority Big Notes respecting 16-step (1-bar) cooldown, <=2/bar, <=4/4-bars, and budget cap
        candidates_5b.sort(reverse=True)
        chosen_bigs = set(existing_bigs)
        single_added = 0
        single_budget = max(0, max_big_budget - len(existing_bigs))
        cooldown_steps = 16 if preset.name in ("Hard", "Oni", "Edit") else 12
        for prio, idx in candidates_5b:
            is_entry = steps[idx].measure_index in gogo_start_measures and steps[idx].step_index == 0
            if single_added >= single_budget and not is_entry:
                break
            m_i = steps[idx].measure_index
            if not _window_allows_bigs(m_i, 1):
                continue
            if any(abs(idx - eb) < cooldown_steps for eb in chosen_bigs):
                continue
            grid[idx] = "3" if grid[idx] == "1" else "4"
            chosen_bigs.add(idx)
            big_landmarks_out.add(idx)
            big_counts_bar[m_i] += 1
            single_added += 1

    # 5c. Post-Big-Note final color-flow safety sweep (guarantees <= same_cap monochrome & <= alt_cap ping-pong
    #     even after Pass 5a climax color unification, preserving Big-Note size '3'/'4' and Hard single-color 16ths!)
    if use_fun_sculpting and subdivisions == 16 and total_steps > 0:
        same_cap_fin = {"Easy": 14, "Normal": 12, "Hard": 10, "Oni": 9, "Edit": 9}.get(preset.name, 10)
        alt_cap_fin = {"Easy": 5, "Normal": 5, "Hard": 6, "Oni": 7, "Edit": 9}.get(preset.name, 7)

        def _col16(ch: str) -> str:
            return "D" if ch in ("1", "3") else "K"

        def _set_col16(idx_s: int, target_col: str) -> None:
            cur_c = grid[idx_s]
            if cur_c in ("3", "4"):
                grid[idx_s] = "3" if target_col == "D" else "4"
            elif cur_c in ("1", "2"):
                grid[idx_s] = "1" if target_col == "D" else "2"

        hit_all_16 = [i for i, ch in enumerate(grid) if ch in ("1", "2", "3", "4")]
        cl16_fin: Dict[int, List[int]] = {}
        if len(hit_all_16) >= 2:
            c_run = [hit_all_16[0]]
            for k_i in range(1, len(hit_all_16)):
                if hit_all_16[k_i] - hit_all_16[k_i - 1] == 1:
                    c_run.append(hit_all_16[k_i])
                else:
                    if len(c_run) >= 2:
                        for ci in c_run:
                            cl16_fin[ci] = list(c_run)
                    c_run = [hit_all_16[k_i]]
            if len(c_run) >= 2:
                for ci in c_run:
                    cl16_fin[ci] = list(c_run)

        # Pass 1: cap alternating D-K-D-K chains (dt <= 4 steps = 1.0 beat, reset across rolls)
        cur_alt_f = 1
        for k_i in range(1, len(hit_all_16)):
            ip, ic = hit_all_16[k_i - 1], hit_all_16[k_i]
            has_roll_gap = any(grid[q] in "56789" for q in range(ip + 1, ic))
            cp, cc = _col16(grid[ip]), _col16(grid[ic])
            if cc != cp and (ic - ip) <= 4 and not has_roll_gap:
                cur_alt_f += 1
                if cur_alt_f > alt_cap_fin:
                    if preset.name == "Hard" and ic in cl16_fin:
                        for ci in cl16_fin[ic]:
                            _set_col16(ci, cp)
                    elif ic in climax_big_groups:
                        for ci in climax_big_groups[ic]:
                            _set_col16(ci, cp)
                    else:
                        _set_col16(ic, cp)
                    cur_alt_f = 1
            else:
                cur_alt_f = 1

        # Pass 2: cap monochrome runs (dt <= 16 steps = 4.0 beats, reset across rolls)
        cur_same_f = 1
        for k_i in range(1, len(hit_all_16)):
            ip, ic = hit_all_16[k_i - 1], hit_all_16[k_i]
            has_roll_gap = any(grid[q] in "56789" for q in range(ip + 1, ic))
            cp, cc = _col16(grid[ip]), _col16(grid[ic])
            if cc == cp and (ic - ip) <= 16 and not has_roll_gap:
                cur_same_f += 1
                if cur_same_f > same_cap_fin:
                    opp_c = "K" if cp == "D" else "D"
                    # Prefer flipping a non-Beat-1 hit; flip whole cluster on Hard or whole climax Big-Note pair
                    target_idx = ic if (ic % subdivisions) != 0 else ip
                    if preset.name == "Hard" and target_idx in cl16_fin:
                        for ci in cl16_fin[target_idx]:
                            _set_col16(ci, opp_c)
                        cur_same_f = 1
                    elif target_idx in climax_big_groups:
                        grp = climax_big_groups[target_idx]
                        for ci in grp:
                            _set_col16(ci, opp_c)
                        cur_same_f = 2 if (target_idx == ic and ip in grp) else 1
                    else:
                        _set_col16(target_idx, opp_c)
                        cur_same_f = 1
            else:
                cur_same_f = 1

    # 6. Slice grid into 16th-note (or detected 12-step / 48-step hybrid triplet!) measures ending with ','
    has_triplets = len(analysis.measure_is_triplet) == num_measures and bool(analysis.triplet_steps)
    raw_measures: List[str] = []
    has_beat_triplets = len(analysis.measure_beat_triplets) == num_measures
    for m in range(num_measures):
        chunk_list = grid[m * subdivisions : (m + 1) * subdivisions]
        has_roll_here = any(c in "56789" for c in chunk_list)
        has_blocked_here = any((m * subdivisions + s) in blocked_indices for s in range(subdivisions))
        if (
            use_fun_sculpting
            and has_triplets
            and analysis.measure_is_triplet[m]
            and (m in analysis.triplet_steps)
            and not has_roll_here
            and not has_blocked_here
        ):
            m_tsteps = analysis.triplet_steps[m]
            b_trips = analysis.measure_beat_triplets[m] if has_beat_triplets else (True, True, True, True)
            n_tbeats = sum(1 for flag in b_trips if flag)
            if 1 <= n_tbeats <= 3 and len(m_tsteps) == 12:
                if preset.name in ("Hard", "Oni", "Edit"):
                    raw_measures.append(
                        _format_hybrid_48_measure(
                            chunk_list, m_tsteps, b_trips, preset, centroid_thresh, bandwidth_thresh, hlr_thresh, don_bias
                        )
                    )
                else:
                    # Easy/Normal stay clean on their straight 16-step grid for mixed-beat bars
                    raw_measures.append("".join(chunk_list) + ",")
            else:
                # Fallback check for legacy half-bar split if measure_beat_triplets wasn't populated
                use_hybrid_48 = False
                if not has_beat_triplets and preset.name in ("Oni", "Edit") and len(m_tsteps) == 12:
                    h1_t = float(np.mean([st.onset_strength for st in m_tsteps[:6]]))
                    h2_t = float(np.mean([st.onset_strength for st in m_tsteps[6:]]))
                    h1_has_odd16 = any(chunk_list[s] in "1234" for s in (1, 3, 5, 7))
                    h2_has_odd16 = any(chunk_list[s] in "1234" for s in (9, 11, 13, 15))
                    if h1_has_odd16 and not h2_has_odd16 and h2_t > h1_t * 1.15:
                        raw_measures.append(
                            _format_hybrid_48_measure(
                                chunk_list, m_tsteps, (False, False, True, True), preset, centroid_thresh, bandwidth_thresh, hlr_thresh, don_bias
                            )
                        )
                        use_hybrid_48 = True
                    elif h2_has_odd16 and not h1_has_odd16 and h1_t > h2_t * 1.15:
                        raw_measures.append(
                            _format_hybrid_48_measure(
                                chunk_list, m_tsteps, (True, True, False, False), preset, centroid_thresh, bandwidth_thresh, hlr_thresh, don_bias
                            )
                        )
                        use_hybrid_48 = True
                if not use_hybrid_48:
                    raw_measures.append(
                        _format_triplet_measure(
                            m_tsteps, preset, centroid_thresh, bandwidth_thresh, hlr_thresh, don_bias
                        )
                    )
        else:
            raw_measures.append("".join(chunk_list) + ",")

    # Trim trailing empty measures
    last_nonempty = -1
    for m_idx, line in enumerate(raw_measures):
        if any(ch != "0" for ch in line[:-1]):
            last_nonempty = m_idx
    trimmed_count = min(len(raw_measures), last_nonempty + 2) if last_nonempty >= 0 else 1
    raw_measures = raw_measures[:trimmed_count]

    # 6b. Official Namco Finale Grammar (Strong-Beat Beat-1/Beat-3 Big Note '3'/'4' or Roll/Balloon '8' + Closing Cadence)!
    if use_fun_sculpting and config.big_note_sensitivity > 0.01 and last_nonempty >= 0:
        final_body = list(raw_measures[last_nonempty][:-1])
        n_div = len(final_body)
        half_beat_steps = max(1, int(round(n_div / 8.0))) if n_div >= 8 else 1
        last_pos = -1
        for pos in range(n_div - 1, -1, -1):
            if final_body[pos] != "0":
                last_pos = pos
                break

        if last_pos >= 0 and final_body[last_pos] in ("1", "2", "3", "4"):
            big_ch = "3" if final_body[last_pos] in ("1", "3") else "4"
            # Strong musical landings on 4/4 bars: Beat 1 (pos 0) or Beat 3 (pos n_div // 2)
            mid_pos = (n_div // 2) if (n_div >= 4 and n_div % 2 == 0) else 0
            strong_positions = {0, mid_pos}

            target_m = last_nonempty
            target_pos = last_pos
            if last_pos not in strong_positions and n_div >= 4 and not any(c in "56789" for c in final_body):
                # Anchor onto the strongest nearby musical landing (Beat 1 or Beat 3) and prune weak tail hits
                cand_opts: List[Tuple[float, int, int]] = []
                for cand_p in (0, mid_pos):
                    if cand_p >= n_div:
                        continue
                    step_16 = int(round(cand_p * 16.0 / float(n_div))) if n_div > 0 else 0
                    idx_s = last_nonempty * subdivisions + min(subdivisions - 1, step_16)
                    e_rms = float(analysis.steps[idx_s].rms) if idx_s < len(analysis.steps) else 0.5
                    e_ons = float(analysis.steps[idx_s].onset_strength) if idx_s < len(analysis.steps) else 0.5
                    b1_bonus = 0.45 if cand_p == 0 else 0.0
                    hit_bonus = 0.25 if final_body[cand_p] in ("1", "2", "3", "4") else 0.0
                    prox_pen = -0.06 * abs(cand_p - last_pos) * (16.0 / float(max(4, n_div)))
                    cand_opts.append((e_rms + 0.35 * e_ons + b1_bonus + hit_bonus + prox_pen, last_nonempty, cand_p))
                # Also consider Beat 1 of the next bar if present and carries real audio energy
                if last_nonempty + 1 < len(raw_measures) and last_pos > mid_pos:
                    nxt_idx = (last_nonempty + 1) * subdivisions
                    if nxt_idx < len(analysis.steps) and float(analysis.steps[nxt_idx].rms) >= 0.25 * max(
                        1e-4, float(analysis.steps[last_nonempty * subdivisions].rms)
                    ):
                        e_rms = float(analysis.steps[nxt_idx].rms)
                        e_ons = float(analysis.steps[nxt_idx].onset_strength)
                        cand_opts.append((e_rms + 0.35 * e_ons + 0.55, last_nonempty + 1, 0))
                if cand_opts:
                    cand_opts.sort(reverse=True)
                    _, target_m, target_pos = cand_opts[0]

            if target_m != last_nonempty:
                # Place Beat-1 Big Note cleanly on the next bar (keep current bar as closing lead-in)
                nxt_body = list(raw_measures[target_m][:-1])
                if not nxt_body or nxt_body == ["0"]:
                    nxt_body = ["0", "0", "0", "0"]
                nxt_body[0] = "3" if big_ch == "3" else "4"
                for k_t in range(1, len(nxt_body)):
                    nxt_body[k_t] = "0"
                raw_measures[target_m] = "".join(nxt_body) + ","
                last_nonempty = target_m
                target_pos = 0
                final_body = nxt_body
                n_div = len(final_body)
                half_beat_steps = max(1, int(round(n_div / 8.0))) if n_div >= 8 else 1
            else:
                # Prune trailing weak tail hits after the strong-beat landing
                for k_t in range(target_pos + 1, n_div):
                    if final_body[k_t] in ("1", "2", "3", "4"):
                        final_body[k_t] = "0"
                if target_pos == 0 and final_body[0] in ("1", "3"):
                    big_ch = "3"
                # Ensure >= 0.5 beat pre-clearance before the finale Big Note
                if half_beat_steps >= 2:
                    for p in range(max(0, target_pos - half_beat_steps + 1), target_pos):
                        if final_body[p] in ("1", "2", "3", "4"):
                            final_body[p] = "0"
                final_body[target_pos] = big_ch
                raw_measures[last_nonempty] = "".join(final_body) + ","

            # Shape a clean closing 3-note 16th pickup cadence on Hard/Oni/Edit into Beat-1 finale
            if (
                preset.name in ("Hard", "Oni", "Edit")
                and target_pos == 0
                and last_nonempty >= 2
                and last_nonempty < len(raw_measures)
            ):
                prev_raw = raw_measures[last_nonempty - 1][:-1]
                if len(prev_raw) == 16 and not any(c in "5678934" for c in prev_raw[8:]):
                    # Check if prev bar has active notes and doesn't already end with a 16th pickup
                    prev_hits_tail = [p for p in range(8, 16) if prev_raw[p] in ("1", "2", "3", "4")]
                    has_16th_tail = any((prev_hits_tail[i + 1] - prev_hits_tail[i]) == 1 for i in range(len(prev_hits_tail) - 1))
                    if (not has_16th_tail) and sum(1 for c in prev_raw if c in "1234") >= 2:
                        p_body = list(prev_raw)
                        p_body[11] = "0"  # Strict 3-note cluster boundary
                        if preset.name == "Hard":
                            if p_body[10] in ("1", "2") and p_body[9] == "0":
                                p_body[10] = "0"  # Clean 1.0-beat breath before closing 3-note pickup
                            p_ch = "2" if big_ch == "3" else "1"
                            p_body[12], p_body[13], p_body[14], p_body[15] = p_ch, p_ch, p_ch, "0"
                        else:
                            if big_ch == "3":
                                p_body[12], p_body[13], p_body[14], p_body[15] = "1", "1", "2", "0"
                            else:
                                p_body[12], p_body[13], p_body[14], p_body[15] = "2", "2", "1", "0"
                        raw_measures[last_nonempty - 1] = "".join(p_body) + ","

    # 6c. Final local Big-Note window cap (<=2/bar, <=4 per 4-bar window) & hard budget safety (preserving finale)
    if config.big_note_sensitivity > 0.01 and raw_measures:
        n_rm = len(raw_measures)
        # Identify finale Big Note coordinate (last_nonempty, last_hit_pos) so it is never downgraded
        finale_coord: Optional[Tuple[int, int]] = None
        if last_nonempty >= 0:
            fb = raw_measures[last_nonempty][:-1]
            for fp in range(len(fb) - 1, -1, -1):
                if fb[fp] in ("3", "4"):
                    finale_coord = (last_nonempty, fp)
                    break

        def _bar_big_positions(m_i: int) -> List[int]:
            b = raw_measures[m_i][:-1]
            return [p for p, ch in enumerate(b) if ch in ("3", "4")]

        def _downgrade_big(m_i: int, p: int) -> None:
            b = list(raw_measures[m_i][:-1])
            b[p] = "1" if b[p] == "3" else "2"
            raw_measures[m_i] = "".join(b) + ","

        # Cap per bar <= 2
        for m_i in range(n_rm):
            bpos = _bar_big_positions(m_i)
            if len(bpos) > 2:
                removable_p = [p for p in bpos if (m_i, p) != finale_coord]
                # Keep Beat-1 (pos 0) first
                removable_p.sort(key=lambda p: (1 if p == 0 else 0, -p))
                for p in removable_p[: len(bpos) - 2]:
                    _downgrade_big(m_i, p)

        # Cap sliding 4-bar window <= 4
        for w_s in range(max(1, n_rm - 3)):
            w_end = min(n_rm, w_s + 4)
            coords = [(m_i, p) for m_i in range(w_s, w_end) for p in _bar_big_positions(m_i)]
            if len(coords) > 4:
                rem_c = [c for c in coords if c != finale_coord]
                rem_c.sort(key=lambda c: (1 if c[1] == 0 else 0, c[0], c[1]))
                for m_i, p in rem_c[: len(coords) - 4]:
                    _downgrade_big(m_i, p)

        # Global budget cap aligned with rubric caps
        hard_caps = {"Easy": 0.20, "Normal": 0.145, "Hard": 0.10, "Oni": 0.08, "Edit": 0.06}
        tot_h_rm = sum(sum(1 for ch in ln[:-1] if ch in ("1", "2", "3", "4")) for ln in raw_measures)
        if tot_h_rm >= 60:
            max_b_allowed = max(1, int(hard_caps.get(preset.name, 0.10) * tot_h_rm))
            all_coords = [(m_i, p) for m_i in range(n_rm) for p in _bar_big_positions(m_i)]
            if len(all_coords) > max_b_allowed:
                rem_c = [c for c in all_coords if c != finale_coord]
                rem_c.sort(key=lambda c: (1 if c[1] == 0 else 0, c[0], c[1]))
                for m_i, p in rem_c[: len(all_coords) - max_b_allowed]:
                    _downgrade_big(m_i, p)

    total_balloons_in_chart = sum(line.count("7") + line.count("9") for line in raw_measures)
    final_balloons = balloon_counts[:total_balloons_in_chart]

    # 7. Interleave #BPMCHANGE, #GOGOSTART/#GOGOEND, plus optional subtle expressive #SCROLL & #BARLINEOFF
    clamped_gogo: List[Tuple[int, int]] = []
    for s_m, e_m in gogo_ranges:
        if s_m < trimmed_count:
            clamped_gogo.append((s_m, min(e_m, trimmed_count - 1)))

    gogo_starts = {s_m for s_m, _ in clamped_gogo}
    gogo_ends = {e_m for _, e_m in clamped_gogo}
    gogo_measures_count = sum(e_m - s_m + 1 for s_m, e_m in clamped_gogo)
    bpm_changes = analysis.measure_bpm_changes or {}

    scroll_changes: Dict[int, float] = {}
    barline_off_measures: set[int] = set()
    if use_fun_sculpting and config.enable_expressive_polish and trimmed_count >= 24:
        # 7a. Subtle #SCROLL 0.85 on a quiet >=4-bar bridge after the first Go-Go Chorus
        if clamped_gogo:
            first_gg_end = clamped_gogo[0][1]
            bridge_run: List[int] = []
            for m_i in range(first_gg_end + 1, trimmed_count - 2):
                m_e = analysis.measure_energies[m_i] if m_i < len(analysis.measure_energies) else 0.5
                if m_i not in gogo_measure_set and m_e < 0.36:
                    bridge_run.append(m_i)
                else:
                    if len(bridge_run) >= 4:
                        scroll_changes[bridge_run[0]] = 0.85
                        scroll_changes[bridge_run[-1] + 1] = 1.00
                        break
                    bridge_run = []
            if len(bridge_run) >= 4 and bridge_run[0] not in scroll_changes:
                scroll_changes[bridge_run[0]] = 0.85
                if bridge_run[-1] + 1 < trimmed_count:
                    scroll_changes[bridge_run[-1] + 1] = 1.00

        # 7b. Final Go-Go Chorus subtle climax acceleration on Oni (1.15x) / Edit (1.25x) when >=2 Go-Go sections
        if len(clamped_gogo) >= 2 and preset.name in ("Oni", "Edit"):
            last_gs, last_ge = clamped_gogo[-1]
            if (last_ge - last_gs + 1) >= 4:
                scroll_changes[last_gs] = 1.25 if preset.name == "Edit" else 1.15
                if last_ge + 1 < trimmed_count:
                    scroll_changes[last_ge + 1] = 1.00

        # 7c. #BARLINEOFF on a dramatic silent pause bar immediately preceding a Go-Go drop
        for gs in gogo_starts:
            pre_m = gs - 1
            if 2 <= pre_m < trimmed_count and pre_m not in gogo_measure_set:
                body_pre = raw_measures[pre_m][:-1]
                pre_e = analysis.measure_energies[pre_m] if pre_m < len(analysis.measure_energies) else 0.5
                if body_pre and all(c == "0" for c in body_pre) and pre_e < 0.18:
                    barline_off_measures.add(pre_m)

    chart_lines: List[str] = []
    gogo_active = False
    cur_scroll = 1.00
    barline_is_off = False

    for m_idx, measure_line in enumerate(raw_measures):
        if m_idx in bpm_changes:
            chart_lines.append(f"#BPMCHANGE {bpm_changes[m_idx]:.2f}")
        if m_idx in scroll_changes and abs(scroll_changes[m_idx] - cur_scroll) > 1e-3:
            cur_scroll = scroll_changes[m_idx]
            chart_lines.append(f"#SCROLL {cur_scroll:.2f}")
        if m_idx in barline_off_measures and not barline_is_off:
            chart_lines.append("#BARLINEOFF")
            barline_is_off = True
        elif m_idx not in barline_off_measures and barline_is_off:
            chart_lines.append("#BARLINEON")
            barline_is_off = False
        if m_idx in gogo_starts and not gogo_active:
            chart_lines.append("#GOGOSTART")
            gogo_active = True
        chart_lines.append(measure_line)
        if m_idx in gogo_ends and gogo_active:
            chart_lines.append("#GOGOEND")
            gogo_active = False
    if gogo_active:
        chart_lines.append("#GOGOEND")
    if barline_is_off:
        chart_lines.append("#BARLINEON")
    if abs(cur_scroll - 1.00) > 1e-3:
        chart_lines.append("#SCROLL 1.00")

    don = sum(line.count("1") for line in raw_measures)
    ka = sum(line.count("2") for line in raw_measures)
    big_don = sum(line.count("3") for line in raw_measures)
    big_ka = sum(line.count("4") for line in raw_measures)
    drumrolls = sum(
        line.count("5") + line.count("6") + line.count("7") + line.count("9")
        for line in raw_measures
    )
    total_notes = don + ka + big_don + big_ka
    nps = round(total_notes / analysis.duration_sec, 2) if analysis.duration_sec > 0 else 0.0

    total_don = don + big_don
    total_ka = ka + big_ka
    if total_notes > 0:
        don_pct = int(round(100.0 * total_don / total_notes))
        ka_pct = 100 - don_pct
        don_ka_ratio = f"{don_pct}% Don / {ka_pct}% Ka"
    else:
        don_ka_ratio = "0% / 0%"

    level = _compute_dynamic_level(
        raw_measures=raw_measures,
        bpm=dom_bpm,
        duration_sec=analysis.duration_sec,
        preset=preset,
        level_override=config.level_overrides.get(preset.name),
    )
    stats = CourseStats(
        course=preset.name,
        level=level,
        measures=len(raw_measures),
        don=don,
        ka=ka,
        big_don=big_don,
        big_ka=big_ka,
        drumrolls=drumrolls,
        total_notes=total_notes,
        notes_per_second=nps,
        gogo_measures=gogo_measures_count,
        don_ka_ratio=don_ka_ratio,
        pattern_clusters=cluster_count,
    )
    return chart_lines, stats, final_balloons, big_landmarks_out


def generate_tja(
    metadata: SongMetadata,
    analysis: AnalysisResult,
    config: Optional[ChartConfig] = None,
) -> Tuple[str, List[CourseStats]]:
    """Generate a complete, OpenTaiko / TJAPlayer3 compliant .tja string via hierarchical Oni -> Easy reduction."""
    config = config or ChartConfig()

    requested = [d for d in config.difficulties if d in DEFAULT_DIFFICULTY_PRESETS]
    if config.include_edit_course and "Edit" not in requested:
        requested.append("Edit")
    if not requested:
        requested = ["Oni"]
    ordered_difficulties = [d for d in ALL_DIFFICULTY_ORDER if d in requested]

    title = sanitize_tja_header_value(metadata.title) or "Untitled Song"
    artist = sanitize_tja_header_value(metadata.artist) or "Unknown Artist"
    genre = sanitize_tja_header_value(config.genre) or "Variety"

    lines: List[str] = [
        f"TITLE:{title}",
        f"SUBTITLE:--{artist}",
        f"BPM:{analysis.bpm:.2f}",
        f"WAVE:{AUDIO_FILENAME}",
        f"OFFSET:{format_tja_offset(analysis.offset_sec)}",
        f"DEMOSTART:{analysis.demo_start_sec:.2f}",
        f"GENRE:{genre}",
        "SONGVOL:100",
        "SEVOL:100",
        "SCOREMODE:2",
        "",
    ]

    steps = analysis.steps
    subdivisions = analysis.subdivisions_per_measure
    total_steps = len(steps)
    gogo_ranges = analysis.gogo_ranges if config.enable_gogo_time else []
    gogo_measure_set = {m for s_m, e_m in gogo_ranges for m in range(s_m, e_m + 1)}
    use_fun_sculpting = config.chart_style != "Strict Spectral"

    # Shared spectral stats & bounded [-1, +1] timbre scores
    candidate_steps = [s for s in steps if s.is_onset_peak and s.onset_strength > 0.0 and s.rms > 1e-5]
    if not candidate_steps:
        candidate_steps = [s for s in steps if s.onset_strength > 0.0 and s.rms > 1e-5]

    if candidate_steps:
        onsets_arr = np.array([s.onset_strength for s in candidate_steps], dtype=np.float64)
        rms_arr = np.array([s.rms for s in candidate_steps], dtype=np.float64)
        centroids_arr = np.array([s.spectral_centroid for s in candidate_steps], dtype=np.float64)
        bandwidths_arr = np.array([s.spectral_bandwidth for s in candidate_steps], dtype=np.float64)
        hlrs_arr = np.array([s.high_low_ratio for s in candidate_steps], dtype=np.float64)
        rms_floor = float(np.percentile(rms_arr, 12.0)) * 0.5
        centroid_thresh = float(np.median(centroids_arr))
        bandwidth_thresh = float(np.median(bandwidths_arr))
        hlr_thresh = float(np.median(hlrs_arr))
    else:
        onsets_arr = np.array([0.0])
        rms_floor = float("inf")
        centroid_thresh = analysis.median_centroid
        bandwidth_thresh = analysis.median_bandwidth
        hlr_thresh = 0.3

    raw_ka_scores = [
        _spectral_ka_score(s, centroid_thresh, bandwidth_thresh, hlr_thresh, use_groove_anchor=use_fun_sculpting)
        for s in steps
    ]

    # Shared master Drumrolls & Balloons positions (adapted per difficulty with cross-bar safety clearance!)
    # Use dominant BPM (handles slow ballad intros with #BPMCHANGE) for roll spacing, balloon HPS & pacing
    dom_bpm = _dominant_bpm(analysis)
    oni_preset = DEFAULT_DIFFICULTY_PRESETS["Oni"]
    master_rolls, _ = _find_drumrolls_and_balloons(
        steps=steps,
        preset=oni_preset,
        drumroll_sensitivity=config.drumroll_sensitivity,
        gogo_ranges=gogo_ranges,
        measure_energies=analysis.measure_energies,
        bpm=dom_bpm,
        subdivisions=subdivisions,
        use_fun_sculpting=use_fun_sculpting,
    )
    step_dur = (240.0 / dom_bpm) / float(subdivisions) if dom_bpm > 0 else 0.1
    oni_rolls, oni_blocked, oni_balloons = _build_course_rolls_and_blocked(
        master_rolls=master_rolls,
        preset=oni_preset,
        steps=steps,
        oni_masks=None,
        gogo_measure_set=gogo_measure_set,
        gogo_ranges=gogo_ranges,
        measure_energies=analysis.measure_energies,
        step_dur=step_dur,
        subdivisions=subdivisions,
        config=config,
        use_fun_sculpting=use_fun_sculpting,
    )

    # Generate Master Oni rhythm masks FIRST with BPM-aware & audio-activity density scaling,
    # then hierarchically reduce Oni -> Hard -> Normal -> Easy (and expand -> Edit!)
    tempo_activity_mult = _compute_tempo_activity_mult(analysis, steps) if use_fun_sculpting else 1.0
    master_oni_masks: Optional[List[str]] = None
    adaptive_signals = np.zeros(total_steps, dtype=np.float64)
    if use_fun_sculpting and subdivisions == 16 and total_steps > 0:
        master_oni_masks, adaptive_signals = _build_master_oni_rhythm_masks(
            analysis, steps, oni_preset, config, gogo_measure_set, oni_blocked, tempo_activity_mult=tempo_activity_mult
        )

    # Assemble Oni first (even if not requested, only when needed) so lower courses inherit shared Big-Note landmarks
    assembled_by_course: Dict[str, Tuple[List[str], CourseStats, List[int]]] = {}
    shared_big_landmarks: set[int] = set()
    if "Oni" in ordered_difficulties or any(d in ("Easy", "Normal", "Hard") for d in ordered_difficulties):
        oni_lines, oni_stats, oni_final_balloons, shared_big_landmarks = _assemble_course_from_masks(
            analysis=analysis,
            preset=oni_preset,
            config=config,
            measure_masks=master_oni_masks,
            roll_events=oni_rolls,
            balloon_counts=oni_balloons,
            blocked_indices=oni_blocked,
            raw_ka_scores=raw_ka_scores,
            centroid_thresh=centroid_thresh,
            bandwidth_thresh=bandwidth_thresh,
            hlr_thresh=hlr_thresh,
            onsets_arr=onsets_arr,
            rms_floor=rms_floor,
            gogo_ranges=gogo_ranges,
            gogo_measure_set=gogo_measure_set,
        )
        if "Oni" in ordered_difficulties:
            assembled_by_course["Oni"] = (oni_lines, oni_stats, oni_final_balloons)

    for diff_name in ordered_difficulties:
        if diff_name in assembled_by_course:
            continue
        preset = DEFAULT_DIFFICULTY_PRESETS[diff_name]
        course_rolls, course_blocked, course_balloons = _build_course_rolls_and_blocked(
            master_rolls=master_rolls,
            preset=preset,
            steps=steps,
            oni_masks=master_oni_masks,
            gogo_measure_set=gogo_measure_set,
            gogo_ranges=gogo_ranges,
            measure_energies=analysis.measure_energies,
            step_dur=step_dur,
            subdivisions=subdivisions,
            config=config,
            use_fun_sculpting=use_fun_sculpting,
        )

        diff_masks: Optional[List[str]] = None
        if diff_name == "Edit" and use_fun_sculpting and subdivisions == 16 and total_steps > 0:
            diff_masks, _ = _build_master_oni_rhythm_masks(
                analysis, steps, preset, config, gogo_measure_set, course_blocked, tempo_activity_mult=tempo_activity_mult
            )
        elif master_oni_masks is not None:
            diff_masks = _reduce_oni_masks_hierarchically(
                master_oni_masks,
                adaptive_signals,
                preset,
                config,
                gogo_measure_set,
                subdivisions,
                tempo_activity_mult=tempo_activity_mult,
            )

        chart_lines, stats, final_balloons, _ = _assemble_course_from_masks(
            analysis=analysis,
            preset=preset,
            config=config,
            measure_masks=diff_masks,
            roll_events=course_rolls,
            balloon_counts=course_balloons,
            blocked_indices=course_blocked,
            raw_ka_scores=raw_ka_scores,
            centroid_thresh=centroid_thresh,
            bandwidth_thresh=bandwidth_thresh,
            hlr_thresh=hlr_thresh,
            onsets_arr=onsets_arr,
            rms_floor=rms_floor,
            gogo_ranges=gogo_ranges,
            gogo_measure_set=gogo_measure_set,
            shared_big_landmarks=shared_big_landmarks if diff_name in ("Easy", "Normal", "Hard") else None,
        )
        assembled_by_course[diff_name] = (chart_lines, stats, final_balloons)

    raw_levels = {d: assembled_by_course[d][1].level for d in ordered_difficulties}
    adj_levels = enforce_monotonic_course_levels(raw_levels, config.level_overrides)

    all_stats: List[CourseStats] = []
    for idx, diff_name in enumerate(ordered_difficulties):
        preset = DEFAULT_DIFFICULTY_PRESETS[diff_name]
        chart_lines, stats, final_balloons = assembled_by_course[diff_name]
        stats.level = adj_levels[diff_name]
        all_stats.append(stats)

        score_init, shinuchi_init, score_diff = _compute_shinuchi_scoring(
            total_notes=stats.total_notes,
            balloon_hits=sum(final_balloons),
            preset=preset,
        )
        balloon_str = ",".join(str(b) for b in final_balloons)
        lines.extend(
            [
                f"COURSE:{preset.name}",
                f"LEVEL:{stats.level}",
                f"BALLOON:{balloon_str}",
                f"SCOREINIT:{score_init},{shinuchi_init}",
                f"SCOREDIFF:{score_diff}",
                "",
                "#START",
            ]
        )
        lines.extend(chart_lines)
        lines.append("#END")
        if idx < len(ordered_difficulties) - 1:
            lines.append("")

    tja_text = "\n".join(lines) + "\n"
    return tja_text, all_stats
