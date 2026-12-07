"""Rhythmic skeleton masks, hierarchical difficulty reduction, drumrolls, balloons, and triplet formatting."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from yt_to_tja.coloring import _spectral_ka_score
from yt_to_tja.config import (
    AnalysisResult,
    ChartConfig,
    DifficultyPreset,
    GridStepFeature,
    get_creativity_profile,
)


# ---------------------------------------------------------------------------
# Curated Official Namco Half-Measure (8 sixteenth-note steps = 2 beats)
# Rhythmic Skeleton Vocabulary for Master Oni & Reduced Difficulties.
# Format: (mask_8, verse_bonus, gogo_bonus, min_energy_required, is_16th_compound)
# ---------------------------------------------------------------------------
HALF_TEMPLATES_ONI: Tuple[Tuple[str, float, float, float, bool], ...] = (
    # Quiet / breathing rests & clean beat-2/beat-4 pickups (essential for padded Measure 0 pickups & post-rest entries!)
    ("00000000", 0.00, 0.00, 0.00, False),
    ("10000000", 0.02, -0.10, 0.00, False),
    ("00001000", 0.02, -0.06, 0.00, False),
    ("00001010", 0.08, 0.04, 0.00, False),
    ("00001110", 0.12, 0.16, 0.12, True),
    ("10001000", -0.02, -0.12, 0.00, False),
    # Lively 8th-note Verse backbone
    ("10101000", 0.22, 0.04, 0.00, False),
    ("10001010", 0.22, 0.04, 0.00, False),
    ("00101010", 0.08, 0.02, 0.15, False),
    ("10101010", 0.20, 0.00, 0.10, False),
    ("10010010", 0.02, -0.04, 0.30, True),
    # Signature 3-note 16th compound grooves (112, 221, 121, 212) — fun in BOTH Verse & Go-Go!
    ("11101000", 0.26, 0.26, 0.15, True),  # 112-K--- (breathing 3-note!)
    ("10001110", 0.26, 0.26, 0.15, True),  # D---112- (breathing 3-note!)
    ("11101010", 0.28, 0.34, 0.18, True),  # 221-D-K- (Senbonzakura bar 2)
    ("10101110", 0.28, 0.34, 0.18, True),  # D-K-112- (Senbonzakura main riff)
    ("10111010", 0.28, 0.36, 0.18, True),  # K-112-D- (Senbonzakura Go-Go)
    ("10110110", 0.18, 0.26, 0.24, True),  # D-11-22- (syncopated bridge)
    ("10010111", 0.18, 0.26, 0.24, True),  # D--K-221 (Bad Apple riff)
    ("10111011", 0.18, 0.28, 0.26, True),  # D-221-22
    ("10101011", 0.16, 0.22, 0.22, True),
    # Signature 3+3 (RLR-LRL) & 5-note alternating-hand compounds (11212, 22121, 11221, 11121)!
    ("11101110", 0.18, 0.32, 0.25, True),  # 112-221- (classic double-3 RLR/LRL!!)
    ("11111000", 0.18, 0.30, 0.24, True),  # 11212--- (classic 5-note + clean breath!!)
    ("10001111", 0.14, 0.26, 0.26, True),  # D---1122
    ("11111010", 0.18, 0.34, 0.26, True),  # 11212-K- (classic 5-note + groove accent!!)
    ("10111110", 0.18, 0.32, 0.26, True),  # D-11212- (beat 1 + 5-note compound!!)
    ("00111110", 0.12, 0.26, 0.30, True),  # --11212- (syncopated 5-note pickup!)
    ("10101111", 0.16, 0.28, 0.28, True),  # D-K-1122
    ("11110110", 0.12, 0.26, 0.34, True),  # 1122-22-
    ("11111011", 0.12, 0.28, 0.36, True),  # 11212-22
    ("11101111", 0.12, 0.28, 0.40, True),  # 112-2211 (3+4 compound!)
    ("11111110", 0.10, 0.30, 0.44, True),  # 7-note odd stream burst (1122112-)!
    ("11111111", -0.04, 0.14, 0.62, True),  # 8-note stream (rare on Oni: 0.3%; mainly Edit / Stream Heavy!)
)

# Curated Official Namco Easy 4-Beat Measure Templates (quarter-note grid: beats 1, 2, 3, 4)
# Grounded in 125-song Namco Easy corpus: D-D- (17.7%), DDD- (13.9%), D--- (13.5%), ---- (7.2%), DDDD (3.3%).
# Format: (mask_4, verse_bonus, gogo_bonus, gogo_or_turnaround_only)
BAR_TEMPLATES_EASY: Tuple[Tuple[str, float, float, bool], ...] = (
    ("0000", 0.00, -0.18, False),
    ("1000", 0.24, 0.04, False),   # D--- (whole-note Beat 1 anchor: 13.5%)
    ("1010", 0.38, 0.30, False),   # D-D- (primary Beat 1 + Beat 3 half-note groove: 17.7%)
    ("1110", 0.32, 0.40, False),   # DDD- (signature Beat-4 breath phrase: 13.9%, 4.2x preferred over DDDD!)
    ("1100", 0.14, 0.10, False),   # DD-- (front-loaded pair + breath)
    ("1011", 0.14, 0.20, False),   # D-DD (syncopated answer)
    ("0101", 0.04, 0.04, False),   # -K-K (occasional backbeat phrase)
    ("1111", -0.04, 0.20, True),   # DDDD (climax / turnaround only: 3.3%)
)

# Curated Official Namco Normal Half-Measure (8th-note grid ONLY: even indices 0, 2, 4, 6)
# Format: (mask_8, verse_bonus, gogo_bonus, gogo_or_turnaround_only)
# Grounded in official Namco Normal grammar (10101000 DDD-/KKK- + 10000000 half-note breaths, rare 10101010).
HALF_TEMPLATES_NORMAL: Tuple[Tuple[str, float, float, bool], ...] = (
    ("00000000", 0.00, -0.10, False),
    ("10000000", 0.16, 0.04, False),   # D------- (authentic Namco half-note breathing rest!)
    ("00001000", 0.04, -0.06, False),  # ----K--- (beat-2/4 pickup)
    ("10100000", 0.24, 0.18, False),   # D-D----- (punchy pair + breath!)
    ("00001010", 0.16, 0.14, False),   # ----D-K- (pickup pair!)
    ("10001000", 0.08, -0.06, False),  # D---K--- (quarter pulse; penalized if repeated >2 halves!)
    ("10101000", 0.38, 0.42, False),   # D-D-D--- / K-K-K--- (primary Namco Normal 3-note 8th groove!)
    ("10001010", 0.26, 0.30, False),   # D---D-D- (classic syncopated 8th answer!)
    ("00101010", 0.16, 0.22, False),   # --D-D-K- (offbeat 3-note answer!)
    ("10101010", -0.06, 0.16, True),   # D-D-K-K- (rare Go-Go/turnaround climax burst only!)
)


def _compute_balloon_hits(roll_dur_sec: float, preset: DifficultyPreset) -> int:
    """Compute a fair, poppable balloon/kusudama hit count calibrated to 125-song Namco medians & HPS ceilings."""
    hps_ceilings = {"Easy": 6.0, "Normal": 8.0, "Hard": 11.0, "Oni": 13.5, "Edit": 15.0}
    max_hps = hps_ceilings.get(preset.name, 13.5)
    effective_hps = min(max_hps, preset.balloon_hps)
    hits = int(round(roll_dur_sec * effective_hps))
    max_fair = int(np.floor(roll_dur_sec * max_hps))
    # Allow 2 hits on very short high-BPM Easy/Normal balloons (<0.5s) so HPS never exceeds course ceiling
    min_hits = 2 if (preset.name in ("Easy", "Normal") and roll_dur_sec < 0.52) else 3
    if max_fair < min_hits:
        return max(1, max_fair)
    return max(min_hits, min(max_fair, hits))


def _build_course_rolls_and_blocked(
    master_rolls: List[Tuple[int, int, str]],
    preset: DifficultyPreset,
    steps: List[GridStepFeature],
    oni_masks: Optional[List[str]],
    gogo_measure_set: set[int],
    gogo_ranges: List[Tuple[int, int]],
    measure_energies: List[float],
    step_dur: float,
    subdivisions: int,
    config: ChartConfig,
    use_fun_sculpting: bool,
) -> Tuple[List[Tuple[int, int, str]], set[int], List[int]]:
    """Adapt roll/balloon/kusudama events and cross-bar safety clearance per difficulty.

    Grounded in 125-song official Namco corpus:
      - Enforces real-time + beat post-roll clearance ACROSS measure boundaries
        (Easy/Normal >= 1.0 beat & >= 0.38s; Hard >= 0.75 beat; Oni/Edit >= 0.5 beat).
      - Easy/Normal/Hard convert selected dense non-Go-Go Oni fills into fun yellow rolls ('5'...'8')
        so lower courses have more rolls than Oni (9.9 vs 5.5 avg).
      - Optional Kusudama ('9'...'8') on Easy/Normal/Hard climax/outro when `config.enable_kusudama=True`.
    """
    total_steps = len(steps)
    num_measures = total_steps // subdivisions if subdivisions > 0 else 0
    clearance_steps = max(
        preset.min_roll_clearance_steps,
        int(np.ceil(preset.min_roll_clearance_sec / max(1e-4, step_dur))),
    )
    # Cap clearance so very slow BPMs don't wipe an entire extra measure
    clearance_steps = min(clearance_steps, 8 if preset.name in ("Easy", "Normal") else 6)

    adapted: List[Tuple[int, int, str]] = []
    occupied_measures: set[int] = set()

    for s_idx, e_idx, ch in master_rolls:
        adj_end = e_idx
        # Pull single-bar roll end slightly earlier on Easy/Normal so next Beat-1 downbeat retains >=1.0 beat clearance
        if (s_idx // subdivisions) == (e_idx // subdivisions):
            bar_end = ((e_idx // subdivisions) + 1) * subdivisions
            desired_end = bar_end - clearance_steps
            if desired_end < adj_end and (desired_end - s_idx) >= 6:
                adj_end = desired_end
        adapted.append((s_idx, adj_end, ch))
        for mm in range(s_idx // subdivisions, (adj_end // subdivisions) + 1):
            occupied_measures.add(mm)

    # Extra yellow drumrolls on Easy/Normal/Hard converting dense non-Go-Go Oni instrumental/fill bars
    if (
        use_fun_sculpting
        and preset.name in ("Easy", "Normal", "Hard")
        and oni_masks is not None
        and config.drumroll_sensitivity >= 0.35
        and num_measures >= 24
        and subdivisions == 16
    ):
        extra_base = 2 if preset.name in ("Easy", "Normal") else 1
        extra_budget = max(
            extra_base,
            min(
                6 if preset.name in ("Easy", "Normal") else 4,
                int(round(num_measures / (48.0 if preset.name in ("Easy", "Normal") else 80.0))),
            ),
        )
        gogo_starts = {s_m for s_m, _ in gogo_ranges}
        cands: List[Tuple[float, int]] = []
        for m in range(4, num_measures - 2):
            if m in occupied_measures or m in gogo_measure_set or (m + 1) in gogo_starts:
                continue
            m_e = measure_energies[m] if m < len(measure_energies) else 0.5
            oni_cnt = oni_masks[m].count("1") if m < len(oni_masks) else 0
            # Dense high-energy non-Go-Go fill bar (good candidate to turn into a fun yellow roll for lower courses!)
            if oni_cnt >= 7 and m_e >= 0.45:
                s_cand = m * subdivisions
                e_cand = m * subdivisions + max(8, subdivisions - clearance_steps)
                far_ok = all(
                    (s_cand >= ee + 32 or e_cand <= ss - 32) for ss, ee, _ in adapted
                )
                if far_ok:
                    cands.append((m_e + oni_cnt * 0.05 + (0.20 if m % 4 == 3 else 0.0), m))
        cands.sort(reverse=True)
        added = 0
        for _, m in cands:
            if added >= extra_budget:
                break
            s_cand = m * subdivisions
            e_cand = min(total_steps - 1, m * subdivisions + max(8, subdivisions - clearance_steps))
            if all((s_cand >= ee + 32 or e_cand <= ss - 32) for ss, ee, _ in adapted):
                adapted.append((s_cand, e_cand, "5"))
                occupied_measures.add(m)
                added += 1

    adapted.sort(key=lambda item: item[0])

    # Optional Kusudama ('9'...'8') on Easy/Normal/Hard (never Oni/Edit!)
    if (
        use_fun_sculpting
        and config.enable_kusudama
        and preset.name in ("Easy", "Normal", "Hard")
        and num_measures >= 16
        and adapted
    ):
        # Upgrade the last balloon (or last big/yellow roll >= 8 steps) to Kusudama '9'
        upgraded = False
        for k_i in range(len(adapted) - 1, -1, -1):
            ss, ee, ch = adapted[k_i]
            if ch == "7" and (ee - ss) >= 6:
                adapted[k_i] = (ss, ee, "9")
                upgraded = True
                break
        if not upgraded:
            for k_i in range(len(adapted) - 1, -1, -1):
                ss, ee, ch = adapted[k_i]
                if ch in ("5", "6") and (ee - ss) >= 8:
                    adapted[k_i] = (ss, ee, "9")
                    break

    # Cross-bar clearance blocking: strictly enforce post-roll clearance ACROSS measure boundaries!
    blocked: set[int] = set()
    for start_idx, end_idx, _ in adapted:
        for k in range(max(0, start_idx - 1), min(total_steps, end_idx + clearance_steps)):
            blocked.add(k)

    # Calibrate balloon & kusudama ('7' / '9') hit counts in exact chronological order
    diff_balloons = [
        _compute_balloon_hits((e_idx - s_idx) * step_dur, preset)
        for s_idx, e_idx, ch in adapted
        if ch in ("7", "9")
    ]
    return adapted, blocked, diff_balloons


def _find_drumrolls_and_balloons(
    steps: List[GridStepFeature],
    preset: DifficultyPreset,
    drumroll_sensitivity: float,
    gogo_ranges: List[Tuple[int, int]],
    measure_energies: List[float],
    bpm: float,
    subdivisions: int,
    use_fun_sculpting: bool,
) -> Tuple[List[Tuple[int, int, str]], List[int]]:
    """Place Drumrolls ('5'...'8'), Go-Go climax Big Drumrolls ('6'...'8'), & poppable Balloons ('7'...'8').

    Never overwrites active rhythmic choruses: sustained rolls strictly require low transient density,
    and section-transition rolls sit on phrase boundaries outside active Go-Go choruses (except climax
    end-of-Go-Go balloons / big drumrolls).
    """
    if drumroll_sensitivity <= 0.01 or len(steps) < preset.min_roll_steps + 4:
        return [], []

    n = len(steps)
    num_measures = n // subdivisions
    active_rms = np.array([s.rms for s in steps if s.rms > 1e-5], dtype=np.float64)
    active_onsets = np.array([s.onset_strength for s in steps if s.onset_strength > 0], dtype=np.float64)
    if len(active_rms) == 0:
        return [], []

    rms_pct = float(np.clip(86.0 - (drumroll_sensitivity - 0.5) * 30.0, 58.0, 95.0))
    rms_threshold = float(np.percentile(active_rms, rms_pct))
    low_onset_ceil = float(np.percentile(active_onsets, 60)) if len(active_onsets) else float("inf")
    if rms_threshold <= 1e-4:
        return [], []

    gogo_start_measures = {s_m for s_m, _ in gogo_ranges}
    gogo_measure_set = {m for s_m, e_m in gogo_ranges for m in range(s_m, e_m + 1)}

    events: List[Tuple[int, int, str]] = []
    occupied_measures: set[int] = set()
    step_dur = (240.0 / bpm) / float(subdivisions) if bpm > 0 else 0.1

    def _is_far_enough(start_idx: int, min_gap_steps: int) -> bool:
        for es, ee, _ in events:
            if not (start_idx >= ee + min_gap_steps or start_idx + 12 <= es - min_gap_steps):
                return False
        return True

    # 1. Pre-Go-Go buildup Balloons ('7'...'8') & End-of-Go-Go climax Balloons / Big Drumrolls ('6'...'8')
    # Strictly gated by low transient density (peak_count <= 1) so active vocal pickups are NEVER wiped!
    # At high BPM (>=150), prefer longer spans (steps 4..13) so balloons last ~0.7-1.2s (7-12 hits on Oni).
    def _pick_quiet_balloon_span(meas_idx: int) -> Optional[Tuple[int, int]]:
        if bpm >= 175.0:
            cand_spans = [(2, 13), (4, 13), (0, 12)]
        elif bpm >= 150.0:
            cand_spans = [(4, 13), (6, 13), (8, 13)]
        else:
            cand_spans = [(6, 13), (8, 13), (4, 13)]
        for s_off, e_off in cand_spans:
            s_i = meas_idx * subdivisions + s_off
            e_i = meas_idx * subdivisions + e_off
            if e_i >= n or not _is_far_enough(s_i, 32):
                continue
            seg_rms = float(np.mean([steps[k].rms for k in range(s_i, e_i + 1)]))
            if seg_rms < rms_threshold * 0.38:
                continue
            # Count genuine transient / vocal-pickup peaks inside this candidate balloon window
            peak_cnt = sum(
                1
                for k in range(s_i + 1, e_i + 1)
                if steps[k].is_onset_peak and steps[k].onset_strength > low_onset_ceil
            )
            if peak_cnt <= 1:
                return (s_i, e_i)
        return None

    if use_fun_sculpting and num_measures >= 16 and drumroll_sensitivity >= 0.20:
        max_balloons = max(1, min(6, int(round(num_measures / 32.0)))) if num_measures >= 32 else 1
        balloon_count = 0

        for g_start in sorted(gogo_start_measures):
            if balloon_count >= max_balloons:
                break
            pre_m = g_start - 1
            if pre_m < 2 or pre_m in occupied_measures or pre_m in gogo_measure_set:
                continue
            span = _pick_quiet_balloon_span(pre_m)
            if span is not None:
                events.append((span[0], span[1], "7"))
                occupied_measures.add(pre_m)
                balloon_count += 1

        # End of long (>= 8 bar) Go-Go Chorus -> Balloon or Big Drumroll ('6') on true low-transient hold
        for idx_g, (g_start, g_end) in enumerate(sorted(gogo_ranges)):
            if (g_end - g_start + 1) < 8 or g_end in occupied_measures or g_end >= num_measures - 1:
                continue
            span = _pick_quiet_balloon_span(g_end)
            if span is None or not _is_far_enough(span[0], 48):
                continue
            if balloon_count < max_balloons and idx_g % 2 == 0:
                events.append((span[0], span[1], "7"))
                balloon_count += 1
            else:
                events.append((span[0], span[1], "6"))
            occupied_measures.add(g_end)

    # 2. Genuine sustained high-RMS holds with LOW transient density (never wipes active rhythmic choruses!)
    target_rolls = max(1, min(14, int(round(num_measures / 22.0)) + 1)) if num_measures >= 20 else 1
    roll_count = sum(1 for _, _, ch in events if ch in ("5", "6"))
    cooldown_until = 0

    i = 0
    while i < n and roll_count < target_rolls:
        cur_m = i // subdivisions
        if i < cooldown_until or cur_m in occupied_measures:
            i += 4
            continue

        is_pre_gogo = (cur_m + 1) in gogo_start_measures and cur_m not in gogo_measure_set
        local_rms_thresh = rms_threshold * (0.82 if is_pre_gogo else 1.0)

        if steps[i].rms >= local_rms_thresh:
            j = i
            max_end = min(n - 1, i + 14)
            peak_count = 0
            while j <= max_end and steps[j].rms >= local_rms_thresh * 0.88:
                if steps[j].is_onset_peak and steps[j].onset_strength > low_onset_ceil:
                    peak_count += 1
                j += 1
            raw_len = j - i
            # Strict low-transient gate: active rhythmic sections (peak_count >= 2) are NEVER wiped by rolls!
            is_sustained = peak_count <= max(1, raw_len // 6)
            if raw_len >= preset.min_roll_steps and is_sustained and _is_far_enough(i, 24):
                snapped_len = max(preset.min_roll_steps, min(14, (raw_len // 2) * 2))
                end_idx = min(n - 1, i + snapped_len - 1)
                m_end_limit = (cur_m + 1) * subdivisions - 3
                if i % subdivisions == 0 and end_idx > m_end_limit and (m_end_limit - i + 1) >= preset.min_roll_steps:
                    end_idx = m_end_limit
                if end_idx - i + 1 >= preset.min_roll_steps:
                    roll_ch = "6" if (cur_m in gogo_measure_set and use_fun_sculpting) else "5"
                    events.append((i, end_idx, roll_ch))
                    occupied_measures.add(cur_m)
                    occupied_measures.add(end_idx // subdivisions)
                    roll_count += 1
                    cooldown_until = end_idx + preset.roll_cooldown_steps
                    i = ((end_idx // 4) + 1) * 4
                    continue
        i += 4

    # 3. Section-transition Drumrolls at major 8/16-bar phrase turnarounds outside Go-Go choruses
    if use_fun_sculpting and num_measures >= 24 and drumroll_sensitivity >= 0.30 and roll_count < target_rolls:
        cand_transitions: List[Tuple[float, int]] = []
        for m in range(7, num_measures - 3):
            if (m % 4 != 3) or (m in occupied_measures) or (m in gogo_measure_set):
                continue
            m_e = measure_energies[m] if m < len(measure_energies) else 0.5
            next_e = measure_energies[m + 1] if (m + 1) < len(measure_energies) else m_e
            if m_e < 0.35:
                continue
            bar8_bonus = 0.25 if (m % 8 == 7) else 0.0
            shift_score = abs(next_e - m_e) * 1.2 + m_e * 0.5 + bar8_bonus
            early_bonus = 0.20 if (11 <= m <= 23) else 0.0
            cand_transitions.append((shift_score + early_bonus, m))

        cand_transitions.sort(reverse=True)
        for _, m in cand_transitions:
            if roll_count >= target_rolls:
                break
            if m in occupied_measures:
                continue
            start_off = 4 if (m % 16 == 15) else 8
            start_idx = m * subdivisions + start_off
            end_idx = m * subdivisions + 13
            if end_idx >= n or not _is_far_enough(start_idx, max(64, preset.roll_cooldown_steps * 2)):
                continue
            roll_ch = "6" if (m % 16 == 15 and (m + 1) in gogo_start_measures) else "5"
            events.append((start_idx, end_idx, roll_ch))
            occupied_measures.add(m)
            roll_count += 1

    events.sort(key=lambda e: e[0])
    ordered_balloons: List[int] = []
    for s_idx, e_idx, ch in events:
        if ch == "7":
            roll_dur = (e_idx - s_idx) * step_dur
            ordered_balloons.append(_compute_balloon_hits(roll_dur, preset))

    return events, ordered_balloons


def _fit_half_measure_template(
    half_signals: Sequence[float],
    templates: Tuple[Tuple[str, float, float, float, bool], ...],
    threshold: float,
    odd16_extra_thresh: float,
    measure_energy: float,
    is_first_half: bool,
    in_gogo: bool,
    style: str,
    is_turnaround_end: bool,
    recent_masks: Sequence[str] = (),
    favor_five_note: bool = False,
    favor_seven_note: bool = False,
    creativity: str = "Balanced",
) -> str:
    """Select the highest-scoring official Namco 8-step half-measure rhythmic template with freshness variety."""
    best_mask = "00000000"
    best_score = -1e9
    c_prof = get_creativity_profile(creativity)
    verse_stale = 1.0 if in_gogo else c_prof.proc_verse_staleness_scale
    syncopated_oni_masks = {
        "10001010",
        "00101010",
        "10010010",
        "10110110",
        "10010111",
        "00111110",
        "10101110",
        "10111010",
        "00001010",
    }

    downbeat_boost = 0.24 if (is_first_half and measure_energy >= 0.12) else 0.06
    stream_boost = 0.16 if style == "Stream Heavy" else 0.0
    turnaround_boost = 0.20 if is_turnaround_end else 0.0

    for mask, verse_bonus, gogo_bonus, min_e, is_16th in templates:
        note_cnt = mask.count("1")
        if note_cnt >= 7 and not (in_gogo or is_turnaround_end or style == "Stream Heavy"):
            continue
        effective_min_e = max(
            0.0, min_e - (0.18 if in_gogo else 0.0) - (0.14 if style == "Stream Heavy" else 0.0)
        )
        if is_16th and measure_energy < effective_min_e and not is_turnaround_end and not in_gogo:
            continue

        score = gogo_bonus if in_gogo else verse_bonus
        if is_16th:
            score += stream_boost + turnaround_boost
        if (not in_gogo) and mask in syncopated_oni_masks:
            score += c_prof.proc_verse_syncopation_bonus

        # Explicitly showcase classic 5-note compounds & odd 7-note climaxes (8-note streams kept rare on Oni!)
        if favor_five_note and mask in ("11111000", "11111010", "10111110", "00111110", "11101110"):
            score += 0.26
        if favor_seven_note:
            if mask == "11111110":
                score += 0.30
            elif mask == "11111111" and style == "Stream Heavy":
                score += 0.24

        # Immediate-adjacency anti-staleness + lag-2/lag-4 architectural echo bonus!
        # Penalizes cookie-cutter back-to-back identical halves without fighting A-B-A-B 2-bar phrasing!
        if recent_masks and mask != "00000000":
            if recent_masks[-1] == mask:
                score -= 0.26 * verse_stale
            if len(recent_masks) >= 2 and recent_masks[-2] == mask and recent_masks[-1] == mask:
                score -= 0.36 * verse_stale
            # Reward authentic 2-bar call-and-response echo (4 halves = 2 measures ago!)
            if len(recent_masks) >= 4 and recent_masks[-4] == mask and recent_masks[-1] != mask:
                echo_bonus = 0.12 if in_gogo else (0.14 if c_prof.name == "Safe" else (0.08 if c_prof.name == "Balanced" else 0.0))
                score += echo_bonus

        for j, ch in enumerate(mask):
            raw_sig = float(half_signals[j])
            sig = raw_sig + (downbeat_boost if j == 0 else 0.0)
            slot_thresh = threshold + (odd16_extra_thresh if (j % 2 == 1) else 0.0)
            if ch == "1":
                score += sig - slot_thresh
                # Ghost-note penalty: prevent templates from hallucinating notes on dead air just for bonuses!
                if raw_sig < 0.15:
                    score -= 0.45
            else:
                if j % 2 == 0 and sig > threshold + 0.35:
                    score -= (sig - threshold - 0.35) * 0.40

        if score > best_score:
            best_score = score
            best_mask = mask

    return best_mask


def _build_local_adaptive_signals(
    steps: List[GridStepFeature],
    num_measures: int,
    subdivisions: int,
) -> Tuple[np.ndarray, float]:
    """Compute per-step rhythmic signals using 65% local (±4 measures) + 35% global adaptive normalization.

    Ensures quiet acoustic/piano verses right next to loud choruses still get musical, playable notes
    while respecting a low absolute silence floor.
    """
    n = len(steps)
    signals = np.zeros(n, dtype=np.float64)
    active_onsets = np.array(
        [s.onset_strength for s in steps if s.onset_strength > 0 and s.rms > 1e-5], dtype=np.float64
    )
    active_rms = np.array([s.rms for s in steps if s.rms > 1e-5], dtype=np.float64)
    if len(active_onsets) == 0 or len(active_rms) == 0:
        return signals, float("inf")

    global_p20 = float(np.percentile(active_onsets, 20))
    global_p90 = float(np.percentile(active_onsets, 90))
    global_span = max(1e-6, global_p90 - global_p20)
    # Low silence floor so quiet verses are NOT silenced by a booming chorus
    rms_floor = float(np.percentile(active_rms, 8)) * 0.35

    all_onsets = np.array([s.onset_strength for s in steps], dtype=np.float64)

    for m in range(num_measures):
        m_start = m * subdivisions
        m_end = min(n, m_start + subdivisions)

        # Rolling ±4 measure window for local adaptive scaling
        win_start = max(0, (m - 4) * subdivisions)
        win_end = min(n, (m + 5) * subdivisions)
        win_onsets = all_onsets[win_start:win_end]
        pos_win = win_onsets[win_onsets > 0]
        if len(pos_win) >= 8:
            local_p20 = float(np.percentile(pos_win, 20))
            local_p90 = float(np.percentile(pos_win, 90))
            local_span = max(1e-6, local_p90 - local_p20)
        else:
            local_p20, local_span = global_p20, global_span

        for idx in range(m_start, m_end):
            s = steps[idx]
            if s.rms < rms_floor:
                continue
            norm_global = float(np.clip((s.onset_strength - global_p20 * 0.6) / global_span, 0.0, 1.35))
            norm_local = float(np.clip((s.onset_strength - local_p20 * 0.6) / local_span, 0.0, 1.35))
            norm_o = 0.65 * norm_local + 0.35 * norm_global
            peak_bonus = 0.22 if s.is_onset_peak else -0.14
            beat_bonus = 0.12 if s.step_index % 4 == 0 else (0.04 if s.step_index % 2 == 0 else -0.04)
            signals[idx] = max(0.0, norm_o + peak_bonus + beat_bonus)

    return signals, rms_floor


def _dominant_bpm(analysis: AnalysisResult) -> float:
    """Return the BPM held for the most measures (handles slow ballad intros with #BPMCHANGE cleanly)."""
    base_bpm = float(analysis.bpm or 154.0)
    changes = analysis.measure_bpm_changes or {}
    if not changes or analysis.num_measures <= 0:
        return base_bpm
    counts: Dict[float, int] = {}
    cur = base_bpm
    for m in range(analysis.num_measures):
        if m in changes:
            cur = float(changes[m])
        counts[cur] = counts.get(cur, 0) + 1
    return max(counts.items(), key=lambda kv: kv[1])[0]


def _compute_tempo_activity_mult(analysis: AnalysisResult, steps: List[GridStepFeature]) -> float:
    """Compute a BPM-aware & odd-16th/instrumental activity density multiplier (reference: 154 BPM Vocaloid).

    Separates bouncy 8th-feel high-BPM vocal pop (e.g. 185 BPM Mesmerizer -> ~0.85x) from relentless
    16th-stream boss instrumentals (e.g. ANiMA / 8OROCHI / Night of Knights -> ~0.98-1.06x) while
    enriching slower classic tracks (e.g. 128 BPM Anime -> ~1.10x).
    """
    bpm = max(70.0, _dominant_bpm(analysis))
    bpm_scale = float(np.clip((154.0 / bpm) ** 0.55, 0.80, 1.20))

    in_audio = [s for s in steps if s.time_sec >= 0.0 and s.rms > 1e-5]
    if len(in_audio) >= 32:
        onsets = np.array([s.onset_strength for s in in_audio if s.onset_strength > 0], dtype=np.float64)
        p65 = float(np.percentile(onsets, 65)) if len(onsets) else 0.0
        strong_peaks = sum(1 for s in in_audio if s.is_onset_peak and s.onset_strength >= p65)
        peak_density = strong_peaks / float(len(in_audio))

        # Measure odd-16th subdivision busyness (distinguishes 16th-stream boss tracks from 8th-feel pop!)
        odd_steps = [s for s in in_audio if s.step_index % 2 == 1]
        odd_strong = sum(1 for s in odd_steps if s.is_onset_peak and s.onset_strength >= p65)
        odd_density = odd_strong / float(max(1, len(odd_steps)))

        # Instrumental-dominant tracks (game music / boss originals) naturally sustain denser 16th streams
        layers = analysis.measure_active_layers or []
        inst_frac = (
            layers.count("instrumental") / float(len(layers))
            if (layers and "vocals" in layers)
            else (0.75 if (layers and layers.count("instrumental") > 0) else 0.50)
        )
        inst_nudge = (inst_frac - 0.50) * 0.14

        activity_mult = float(
            np.clip(
                1.00 + (peak_density - 0.24) * 0.50 + max(0.0, odd_density - 0.18) * 0.75 + inst_nudge,
                0.92,
                1.12,
            )
        )
    else:
        activity_mult = 1.0

    return float(np.clip(bpm_scale * activity_mult, 0.78, 1.18))


def _build_master_oni_rhythm_masks(
    analysis: AnalysisResult,
    steps: List[GridStepFeature],
    oni_preset: DifficultyPreset,
    config: ChartConfig,
    gogo_measure_set: set[int],
    blocked_indices: set[int],
    tempo_activity_mult: float = 1.0,
) -> Tuple[List[str], np.ndarray]:
    """Build the master Oni 16-step rhythm masks using local adaptive signals, templates, and phrase/chorus hooks."""
    subdivisions = analysis.subdivisions_per_measure
    num_measures = len(steps) // subdivisions
    if num_measures == 0:
        return [], np.zeros(0, dtype=np.float64)

    signals, rms_floor = _build_local_adaptive_signals(steps, num_measures, subdivisions)
    if not np.isfinite(rms_floor):
        return ["0" * subdivisions for _ in range(num_measures)], signals

    style = config.chart_style
    sens_mult = 0.68 + 0.64 * config.sensitivity
    style_mult = 1.24 if style == "Stream Heavy" else 1.0
    gogo_frac = len(gogo_measure_set) / float(max(1, num_measures))
    target_npm = (
        (1.0 - gogo_frac) * oni_preset.target_verse_npm + gogo_frac * oni_preset.target_gogo_npm
    ) * sens_mult * style_mult * tempo_activity_mult

    # Smooth Verse <-> Go-Go pacing calibrated to official Namco 1.15x-1.40x Go-Go NPS lift!
    odd16_verse = 0.02 if style == "Stream Heavy" else 0.035
    odd16_gogo = -0.03 if style == "Stream Heavy" else 0.015

    sim_refs = analysis.measure_similar_ref
    sim_scores = analysis.measure_similar_score
    group_ids = analysis.phrase_group_ids
    has_sims = len(sim_refs) == num_measures and len(sim_scores) == num_measures
    has_groups = len(group_ids) == num_measures

    def _eval_tau(
        tau_cand: float,
        gogo_tau_delta: float = -0.030,
        verse_tau_delta: float = 0.0,
    ) -> Tuple[List[str], float]:
        masks: List[str] = []
        has_roll: List[bool] = []
        recent_halves: List[str] = []

        for m in range(num_measures):
            m_start = m * subdivisions
            m_energy = analysis.measure_energies[m] if m < len(analysis.measure_energies) else 0.5
            in_gogo = m in gogo_measure_set
            is_turnaround = (m % 4 == 3) and m_energy >= 0.25

            blocked_in_m = any((m_start + s) in blocked_indices for s in range(subdivisions))
            has_roll.append(blocked_in_m)

            # Average RMS only over in-audio steps (time_sec >= 0.0) so a padded Measure 0
            # with positive OFFSET: (leading pre-audio zeros) never dilutes a soft pickup below rms_floor.
            in_audio_rms = [
                steps[m_start + s].rms
                for s in range(subdivisions)
                if steps[m_start + s].time_sec >= 0.0
            ]
            mean_rms_m = float(np.mean(in_audio_rms)) if in_audio_rms else 0.0
            max_rms_m = max(in_audio_rms) if in_audio_rms else 0.0
            if mean_rms_m < rms_floor and max_rms_m < rms_floor * 1.5:
                masks.append("0" * subdivisions)
                continue

            if in_gogo:
                local_tau = float(np.clip(tau_cand + gogo_tau_delta, 0.02, 1.85))
                local_odd16 = odd16_gogo
            elif m_energy < 0.24:
                local_tau = float(np.clip(tau_cand + verse_tau_delta + 0.025, 0.02, 1.85))
                local_odd16 = odd16_verse + 0.02
            else:
                local_tau = float(np.clip(tau_cand + verse_tau_delta, 0.02, 1.85))
                local_odd16 = odd16_verse

            h1_sigs = signals[m_start : m_start + 8]
            h2_sigs = signals[m_start + 8 : m_start + 16]

            h1_blocked = sum(1 for s in range(8) if (m_start + s) in blocked_indices) >= 2
            h2_blocked = sum(1 for s in range(8) if (m_start + 8 + s) in blocked_indices) >= 2

            # Gate favor_five_note / favor_seven_note on real odd-16th audio activity + non-empty half-bar energy
            # (unlocks 5-note & 7-note alternating-hand bursts in active Go-Go while never hallucinating on dead air!)
            h1_odd16_max = max(float(h1_sigs[j]) for j in (1, 3, 5, 7))
            h2_odd16_max = max(float(h2_sigs[j]) for j in (1, 3, 5, 7))
            h1_active_cnt = sum(1 for j in range(8) if float(h1_sigs[j]) >= 0.20)
            h2_active_cnt = sum(1 for j in range(8) if float(h2_sigs[j]) >= 0.20)
            h1_odd16_active = (h1_odd16_max >= local_tau * 0.85) and (h1_active_cnt >= 4)
            h2_odd16_active = (h2_odd16_max >= local_tau * 0.85) and (h2_active_cnt >= 4)
            favor_five_h1 = in_gogo and (m % 4 in (1, 3)) and h1_odd16_active
            favor_five_h2 = ((in_gogo and (m % 4 in (1, 3))) or is_turnaround) and h2_odd16_active
            favor_seven_h2 = (
                in_gogo
                and (m % 8 == 7)
                and (sum(1 for j in (1, 3, 5) if float(h2_sigs[j]) >= local_tau * 0.75) >= 2)
                and (h2_active_cnt >= 6)
            )

            if h1_blocked:
                h1_mask = "00000000"
            else:
                h1_mask = _fit_half_measure_template(
                    h1_sigs,
                    HALF_TEMPLATES_ONI,
                    local_tau,
                    local_odd16,
                    m_energy,
                    True,
                    in_gogo,
                    style,
                    False,
                    recent_masks=recent_halves,
                    favor_five_note=favor_five_h1,
                    creativity=config.creativity,
                )
                if h1_mask[0] == "0" and float(h1_sigs[0]) >= max(0.28, local_tau * 0.55):
                    h1_mask = "1" + h1_mask[1:]

            if h2_blocked:
                h2_mask = "00000000"
            else:
                h2_mask = _fit_half_measure_template(
                    h2_sigs,
                    HALF_TEMPLATES_ONI,
                    local_tau,
                    local_odd16 - (0.06 if is_turnaround else 0.0),
                    m_energy,
                    False,
                    in_gogo,
                    style,
                    is_turnaround,
                    recent_masks=recent_halves + [h1_mask],
                    favor_five_note=favor_five_h2,
                    favor_seven_note=favor_seven_h2,
                    creativity=config.creativity,
                )

            recent_halves.append(h1_mask)
            recent_halves.append(h2_mask)

            half_sim = analysis.measure_half_similarity[m] if m < len(analysis.measure_half_similarity) else 0.0
            if (
                not blocked_in_m
                and not is_turnaround
                and half_sim >= 0.86
                and h1_mask != "00000000"
                and h2_mask != "00000000"
                and h1_mask != h2_mask
            ):
                def _pair_fit(msk: str) -> float:
                    return sum(
                        (
                            float(h1_sigs[j])
                            + float(h2_sigs[j])
                            - 2.0 * (local_tau + (local_odd16 if j % 2 == 1 else 0.0))
                        )
                        for j, ch in enumerate(msk)
                        if ch == "1"
                    )

                chosen_half = h1_mask if _pair_fit(h1_mask) >= _pair_fit(h2_mask) else h2_mask
                h1_mask = chosen_half
                h2_mask = chosen_half

            full_mask = h1_mask + h2_mask
            if blocked_in_m:
                full_mask = "".join(
                    "0" if (m_start + s) in blocked_indices else ch for s, ch in enumerate(full_mask)
                )
            masks.append(full_mask)

        # Bounded Phrase Group Motif Memory: links Chorus 1 <-> Chorus 2, Verse 1 <-> Verse 2, and exact 4/8-bar repeats
        # while scaling verse phrase-group strictness by Creativity preset and keeping Go-Go chorus hooks cohesive.
        c_prof = get_creativity_profile(config.creativity)
        group_anchor: Dict[int, int] = {}
        group_clone_counts: Dict[int, int] = {}
        max_group_clones = max(16, int(round(num_measures * 0.28)))
        for m in range(num_measures):
            if has_roll[m] or masks[m] == "0" * subdivisions:
                continue
            in_gogo_m = m in gogo_measure_set
            # In Creative mode, skip verbatim non-Go-Go verse cloning so verses rotate organically
            if (not in_gogo_m) and c_prof.proc_verse_group_lock == "off":
                continue
            verse_sim_thresh = 0.86 if c_prof.proc_verse_group_lock == "tight" else 0.92
            eff_clone_cap = max_group_clones if in_gogo_m else (
                max_group_clones if c_prof.proc_verse_group_lock == "tight" else max(8, max_group_clones // 2)
            )
            ref: Optional[int] = None
            sim_val = 0.0
            chosen_gid: Optional[int] = None

            if has_groups and group_ids[m] >= 0:
                gid = group_ids[m]
                if gid in group_anchor:
                    cand_ref = group_anchor[gid]
                    if (
                        (m - cand_ref) >= 4
                        and group_clone_counts.get(gid, 0) < eff_clone_cap
                        and not has_roll[cand_ref]
                        and masks[cand_ref] != "0" * subdivisions
                        and in_gogo_m == (cand_ref in gogo_measure_set)
                        and (in_gogo_m or (not has_sims) or sim_scores[m] >= verse_sim_thresh)
                    ):
                        ref = cand_ref
                        sim_val = max(0.88, sim_scores[m] if has_sims else 0.88)
                        chosen_gid = gid
                else:
                    group_anchor[gid] = m

            req_sim = 0.88 if in_gogo_m else verse_sim_thresh
            if ref is None and has_sims and sim_refs[m] is not None and sim_scores[m] >= req_sim:
                cand_ref = sim_refs[m]
                if (
                    cand_ref is not None
                    and 0 <= cand_ref <= m - 4
                    and not has_roll[cand_ref]
                    and masks[cand_ref] != "0" * subdivisions
                    and in_gogo_m == (cand_ref in gogo_measure_set)
                ):
                    ref = cand_ref
                    sim_val = sim_scores[m]

            if ref is not None:
                # Never create consecutive 1-bar clones via short-range lags (preserve long-range Chorus 1 <-> 2!)
                if (m - ref) <= 4 and m >= 2 and masks[ref] == masks[m - 1] == masks[m - 2]:
                    continue
                if m % 4 != 3:
                    masks[m] = masks[ref]
                    if chosen_gid is not None:
                        group_clone_counts[chosen_gid] = group_clone_counts.get(chosen_gid, 0) + 1
                elif sim_val >= 0.90:
                    # On 4th bar turnaround, preserve first-half motif and keep fresh second-half fill!
                    masks[m] = masks[ref][:8] + masks[m][8:]
                    if chosen_gid is not None:
                        group_clone_counts[chosen_gid] = group_clone_counts.get(chosen_gid, 0) + 1

        # Within-Chorus 2-Bar & 4-Bar Rhythmic Hook Locking (chroma-agnostic!):
        # Chord progressions often shift between bar 1 & bar 3 while vocal/drum rhythm stays identical.
        # Locking rhythmic masks on lag-2 / lag-4 gives unmistakable Namco chorus hook identity (A B A' B')!
        for m in range(2, num_measures):
            if m not in gogo_measure_set or has_roll[m] or masks[m] == "0" * subdivisions or (m % 4 == 3):
                continue
            v_cur = signals[m * subdivisions : (m + 1) * subdivisions]
            n_cur = float(np.linalg.norm(v_cur))
            if n_cur <= 1e-6:
                continue
            for lag in (2, 4):
                ref_m = m - lag
                if ref_m < 0 or ref_m not in gogo_measure_set or has_roll[ref_m]:
                    continue
                if masks[ref_m] == "0" * subdivisions:
                    continue
                # Avoid creating 3 identical adjacent bars
                if m >= 2 and masks[ref_m] == masks[m - 1] == masks[m - 2]:
                    continue
                v_ref = signals[ref_m * subdivisions : (ref_m + 1) * subdivisions]
                n_ref = float(np.linalg.norm(v_ref))
                if n_ref > 1e-6:
                    r_sim = float(np.dot(v_cur, v_ref) / (n_cur * n_ref))
                    if r_sim >= 0.82:
                        masks[m] = masks[ref_m]
                        break

        active_m_count = sum(1 for m in range(num_measures) if not has_roll[m] and masks[m] != "0" * subdivisions)
        total_n = sum(masks[m].count("1") for m in range(num_measures) if not has_roll[m])
        avg_npm = total_n / float(max(1, active_m_count))
        return masks, avg_npm

    lo_t, hi_t = 0.02, 1.90
    best_masks: List[str] = []
    best_tau = 0.50
    best_err = float("inf")
    for _ in range(12):
        mid_t = 0.5 * (lo_t + hi_t)
        m_cand, npm_cand = _eval_tau(mid_t)
        err = abs(npm_cand - target_npm)
        if err < best_err:
            best_err = err
            best_masks = m_cand
            best_tau = mid_t
        if npm_cand > target_npm:
            lo_t = mid_t
        else:
            hi_t = mid_t

    # Self-balancing Go-Go Lift guard: keep Oni/Edit Go-Go lift in the iconic 1.12x-1.44x Namco pocket!
    if best_masks and gogo_measure_set:
        def _calc_lift(msks: List[str]) -> float:
            gg_ns = [msks[m].count("1") for m in range(num_measures) if m in gogo_measure_set and msks[m] != "0" * subdivisions]
            vs_ns = [msks[m].count("1") for m in range(num_measures) if m not in gogo_measure_set and msks[m] != "0" * subdivisions]
            if not gg_ns or not vs_ns:
                return 1.0
            v_mean = sum(vs_ns) / float(len(vs_ns))
            return (sum(gg_ns) / float(len(gg_ns))) / v_mean if v_mean > 0 else 1.0

        cur_lift = _calc_lift(best_masks)
        if cur_lift > 1.44:
            for g_bump, v_drop in (
                (0.04, -0.06),
                (0.10, -0.12),
                (0.18, -0.18),
                (0.30, -0.25),
                (0.45, -0.34),
                (0.65, -0.44),
                (0.90, -0.52),
            ):
                rebal, _ = _eval_tau(best_tau, gogo_tau_delta=-0.030 + g_bump, verse_tau_delta=v_drop)
                new_lift = _calc_lift(rebal)
                if new_lift < cur_lift and new_lift >= 1.08:
                    best_masks = rebal
                    cur_lift = new_lift
                if cur_lift <= 1.44:
                    break

    return best_masks, signals


def _reduce_oni_masks_hierarchically(
    oni_masks: List[str],
    signals: np.ndarray,
    preset: DifficultyPreset,
    config: ChartConfig,
    gogo_measure_set: set[int],
    subdivisions: int,
    tempo_activity_mult: float = 1.0,
) -> List[str]:
    """Derive Hard, Normal, or Easy rhythm masks via structured hierarchical reduction of Oni.

    Guarantees every lower difficulty is a true musical subset of Oni (protecting downbeats,
    strong accents, and phrase structure) while hitting each difficulty's target density cleanly.
    """
    if preset.name == "Oni":
        return list(oni_masks)

    num_measures = len(oni_masks)
    sens_mult = 0.68 + 0.64 * config.sensitivity
    style_mult = 1.18 if config.chart_style == "Stream Heavy" else 1.0
    gogo_frac = len(gogo_measure_set) / float(max(1, num_measures))
    # Damp tempo_activity_mult gently on lower courses so Easy/Normal stay comfortable while matching Oni ratios
    lower_ta_mult = 1.0 + (tempo_activity_mult - 1.0) * (0.85 if preset.name == "Hard" else 0.70)
    target_npm = (
        (1.0 - gogo_frac) * preset.target_verse_npm + gogo_frac * preset.target_gogo_npm
    ) * sens_mult * style_mult * lower_ta_mult

    def _reduce_measure_hard(
        mask: str, m_sig: np.ndarray, in_gogo: bool, keep_thresh: float
    ) -> str:
        """Smoothly paced Namco Hard reduction (max 1 clean 3-note 16th triplet per bar + lively 8th groove).

        Avoids BOTH failure modes:
          - Never starves Verse into a quarter-note metronome (calibrated separately from Go-Go).
          - Never explodes Go-Go into back-to-back multi-triplet Oni streams (strictly <=1 triplet/bar, len <=3,
            with step 15 cleared so 16th clusters never slam across measure boundaries).
        """
        arr = list(mask)
        # Never allow a 16th note on step 15 to slam directly into the next measure's downbeat on Hard
        arr[15] = "0"

        # 1. Prune any contiguous 16th run > 3 down to <= 3 notes (protecting beats 0 & 8)
        i = 0
        while i < 16:
            if arr[i] == "1":
                j = i
                while j < 16 and arr[j] == "1":
                    j += 1
                run_len = j - i
                if run_len > 3:
                    drop_pos = i + 3
                    if drop_pos in (0, 8) and drop_pos - 1 > i:
                        drop_pos -= 1
                    arr[drop_pos] = "0"
                i = j
            else:
                i += 1

        # 2. Identify all 16th-note clusters (contiguous runs containing an odd 16th)
        #    Keep AT MOST ONE clean 3-note triplet per bar (highest odd-16th signal above threshold);
        #    reduce all other 16th clusters in the bar cleanly to 8th notes!
        sixteenth_runs: List[Tuple[float, int, int]] = []
        i = 0
        while i < 16:
            if arr[i] == "1":
                j = i
                while j < 16 and arr[j] == "1":
                    j += 1
                odd_slots = [s for s in range(i, j) if s % 2 == 1]
                if odd_slots:
                    best_odd = max(float(m_sig[s]) for s in odd_slots)
                    sixteenth_runs.append((best_odd, i, j))
                i = j
            else:
                i += 1

        kept_triplet_slots: set[int] = set()
        odd_thresh = keep_thresh * (0.76 if in_gogo else 0.80)
        # Prefer clean 3-note triplets (len == 3) starting on an even beat (0, 2, 4, 6, 8, 10, 12)
        eligible_triplets = [
            (score + (0.15 if (end - start == 3 and start % 2 == 0) else 0.0), score, start, end)
            for score, start, end in sixteenth_runs
            if (end - start == 3) and score >= odd_thresh
        ]
        if eligible_triplets:
            eligible_triplets.sort(reverse=True)
            _, _, k_start, k_end = eligible_triplets[0]
            kept_triplet_slots = set(range(k_start, k_end))

        # Drop all odd 16ths outside the single kept triplet so remaining clusters become crisp 8th notes
        for s in (1, 3, 5, 7, 9, 11, 13, 15):
            if arr[s] == "1" and s not in kept_triplet_slots:
                arr[s] = "0"

        # 3. Balance off-beat 8ths and weak quarter beats (4, 12) cleanly without starving 8ths!
        #    Give trailing half-bar off-beats (6, 14) a slightly higher threshold so Hard naturally breathes
        #    at phrase ends (e.g. 10101110 10101000) instead of solid 8-note walls or all-or-nothing drops.
        for s in (2, 6, 10, 14):
            if arr[s] == "1" and s not in kept_triplet_slots:
                metric_bump = 0.14 if s in (6, 14) else 0.0
                if float(m_sig[s]) < keep_thresh * 0.85 + metric_bump:
                    arr[s] = "0"
        for s in (4, 12):
            if arr[s] == "1" and s not in kept_triplet_slots:
                half_start = 0 if s < 8 else 8
                has_8th_in_half = any(arr[half_start + o] == "1" for o in (2, 6))
                if has_8th_in_half and float(m_sig[s]) < keep_thresh * 0.70:
                    arr[s] = "0"

        # Protect downbeat if Oni had it
        if mask[0] == "1":
            arr[0] = "1"

        # Clean up any accidental isolated odd 16th
        for s in (1, 3, 5, 7, 9, 11, 13, 15):
            if arr[s] == "1":
                left_on = (s > 0 and arr[s - 1] == "1")
                right_on = (s < 15 and arr[s + 1] == "1")
                if not left_on and not right_on:
                    arr[s] = "0"

        return "".join(arr)

    def _enforce_hard_anti_metronome(raw_masks: List[str]) -> List[str]:
        """Guarantee Hard never falls into >2 consecutive pure quarter-note metronome bars."""
        if preset.name != "Hard" or subdivisions != 16:
            return raw_masks
        grid_arr = [list(msk) for msk in raw_masks]
        consec_q = 0
        for m in range(num_measures):
            row = grid_arr[m]
            if not any(ch == "1" for ch in row):
                consec_q = 0
                continue
            has_q = any(row[s] == "1" for s in (0, 4, 8, 12))
            has_sub = any(row[s] == "1" for s in (1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15))
            if has_q and not has_sub:
                consec_q += 1
                if consec_q >= 3:
                    om = oni_masks[m]
                    cands: List[Tuple[float, int]] = []
                    for s in (2, 6, 10, 14):
                        sig_val = float(signals[m * subdivisions + s])
                        oni_has = (
                            om[s] == "1"
                            or om[s - 1] == "1"
                            or (s + 1 < 16 and om[s + 1] == "1")
                        )
                        if oni_has or sig_val >= 0.35:
                            cands.append((sig_val + (0.25 if oni_has else 0.0), s))
                    if cands:
                        cands.sort(reverse=True)
                        best_s = cands[0][1]
                        row[best_s] = "1"
                        drop_q = 12 if best_s in (2, 6) else 4
                        if row.count("1") >= 5 and row[drop_q] == "1":
                            row[drop_q] = "0"
                        consec_q = 0
            else:
                consec_q = 0
        return ["".join(row) for row in grid_arr]

    def _fit_normal_half_template(
        oni_half: str,
        half_sig: np.ndarray,
        in_gogo: bool,
        is_first_half: bool,
        is_turnaround: bool,
        keep_thresh: float,
        recent_halves: Sequence[str],
        prev_ended_active: bool,
    ) -> str:
        """Select a curated 8th-note Normal half-measure template derived from Oni + audio signal.

        Replaces quarter-biased thresholding so Normal plays real Taiko D-D-K- / D---D-K- phrasing
        with breathing rests instead of collapsing into a 1---2---1---2--- quarter-note metronome!
        """
        best_mask = "00000000"
        best_score = -1e9
        c_prof = get_creativity_profile(config.creativity)
        verse_stale = 1.0 if in_gogo else c_prof.proc_verse_staleness_scale
        quarter_only_masks = ("10001000", "10000000", "00001000")
        syncopated_norm_masks = ("10001010", "00101010", "00001010")
        recent_q_streak = 0
        for rm in reversed(recent_halves[-4:]):
            if rm in quarter_only_masks:
                recent_q_streak += 1
            else:
                break

        for mask, verse_bonus, gogo_bonus, gogo_only in HALF_TEMPLATES_NORMAL:
            if gogo_only and not (in_gogo or is_turnaround):
                continue
            # Never start a 4-note 10101010 burst right after an active slot-6 note (keeps chains <= 4)
            if mask == "10101010" and prev_ended_active:
                continue
            # Protect Beat 1 downbeats on Normal when Oni has Beat 1 (avoid weird 00101010 bar openings!)
            if is_first_half and oni_half[0] == "1" and mask[0] == "0" and mask != "00000000":
                continue

            score = gogo_bonus if in_gogo else verse_bonus
            if is_turnaround and mask in ("10101000", "00101010", "10101010"):
                score += 0.10
            if (not in_gogo) and mask in syncopated_norm_masks:
                score += c_prof.proc_verse_syncopation_bonus

            # Strongly penalize repeating pure quarter-note pulses (>1 half in a row) so metronomes can't loop
            if mask in quarter_only_masks and recent_q_streak >= 1:
                score -= 0.28 * recent_q_streak * verse_stale
                if mask == "10001000" and recent_q_streak >= 2:
                    score -= 0.35 * verse_stale

            # Anti-staleness freshness across recent 4 halves
            if recent_halves and mask != "00000000":
                recent_hits = sum(1 for rm in recent_halves[-4:] if rm == mask)
                if recent_hits >= 1:
                    score -= 0.22 * recent_hits * verse_stale
                if recent_halves[-1] == mask:
                    score -= 0.14 * verse_stale

            for j in (0, 2, 4, 6):
                raw_sig = float(half_sig[j])
                oni_active = (
                    oni_half[j] == "1"
                    or (j > 0 and oni_half[j - 1] == "1")
                    or (j + 1 < 8 and oni_half[j + 1] == "1")
                )
                sig = raw_sig + (0.18 if (j == 0 and is_first_half and oni_half[0] == "1") else 0.0)
                if mask[j] == "1":
                    score += sig - keep_thresh
                    if not oni_active:
                        score -= 0.95
                    if raw_sig < 0.12:
                        score -= 0.45
                else:
                    if oni_half[j] == "1" and sig > keep_thresh + 0.35:
                        score -= (sig - keep_thresh - 0.35) * 0.30

            if score > best_score:
                best_score = score
                best_mask = mask

        return best_mask

    def _reduce_measure_normal(
        mask: str,
        m_sig: np.ndarray,
        in_gogo: bool,
        keep_thresh: float,
        is_turnaround: bool = False,
        recent_halves: Optional[List[str]] = None,
    ) -> str:
        # Curated 8th-note half-measure templates (0, 2, 4, 6, 8, 10, 12, 14) -> ZERO odd 16ths!
        rec = recent_halves if recent_halves is not None else []
        prev_end = bool(rec and rec[-1][6] == "1")
        h1 = _fit_normal_half_template(
            mask[:8], m_sig[:8], in_gogo, True, False, keep_thresh, rec, prev_end
        )
        if mask[0] == "1" and h1 == "00000000" and float(m_sig[0]) >= max(0.22, keep_thresh * 0.55):
            h1 = "10000000"
        h2 = _fit_normal_half_template(
            mask[8:], m_sig[8:], in_gogo, False, is_turnaround, keep_thresh, rec + [h1], h1[6] == "1"
        )
        if recent_halves is not None:
            recent_halves.append(h1)
            recent_halves.append(h2)
        return h1 + h2

    def _reduce_measure_easy(
        mask: str,
        m_sig: np.ndarray,
        in_gogo: bool,
        keep_thresh: float,
        is_turnaround: bool = False,
        recent_easy: Optional[List[str]] = None,
    ) -> str:
        """Curated official Namco Easy 4-beat phrase template selection (D-D-, DDD-, D---, rare DDDD).

        Grounded in 125-song Namco Easy corpus: Beat 1 + Beat 3 carry ~69% of notes, DDD- (1110)
        is 4.2x preferred over DDDD (1111) so beginners get natural Beat-4 breathing space!
        """
        best_pat = "0000"
        best_sc = -1e9
        q_slots = (0, 4, 8, 12)
        oni_q = [
            mask[s] == "1" or (s > 0 and mask[s - 1] == "1") or (s + 1 < 16 and mask[s + 1] == "1")
            for s in q_slots
        ]

        for pat4, v_bon, g_bon, climax_only in BAR_TEMPLATES_EASY:
            if climax_only and not (in_gogo or is_turnaround):
                continue
            sc = g_bon if in_gogo else v_bon
            if is_turnaround and pat4 in ("1110", "1111"):
                sc += 0.10
            # Easy favors high phrase repetition (93% exact measure repeat in Namco corpus!):
            # mildly reward matching lag-2 / lag-4 bar structure, avoid monotonous 4+ straight empty bars
            if recent_easy and pat4 != "0000":
                if len(recent_easy) >= 2 and recent_easy[-2] == pat4:
                    sc += 0.14
                elif len(recent_easy) >= 1 and recent_easy[-1] == pat4 and pat4 in ("1010", "1110"):
                    sc += 0.08
            for bi, ch in enumerate(pat4):
                s = q_slots[bi]
                sig = float(m_sig[s])
                if bi == 0 and mask[0] == "1":
                    sig += 0.24
                elif bi == 2 and oni_q[2]:
                    sig += 0.10
                if ch == "1":
                    sc += sig - keep_thresh
                    if not oni_q[bi]:
                        sc -= 0.90
                    if float(m_sig[s]) < 0.10:
                        sc -= 0.40
                else:
                    if mask[s] == "1" and sig > keep_thresh + 0.45:
                        sc -= (sig - keep_thresh - 0.45) * 0.25
            if sc > best_sc:
                best_sc = sc
                best_pat = pat4

        if mask[0] == "1" and best_pat == "0000" and float(m_sig[0]) >= max(0.20, keep_thresh * 0.50):
            best_pat = "1000"
        if recent_easy is not None:
            recent_easy.append(best_pat)

        arr = ["0"] * 16
        for bi, ch in enumerate(best_pat):
            if ch == "1":
                arr[q_slots[bi]] = "1"
        return "".join(arr)

    def _enforce_normal_cluster_cap(raw_masks: List[str]) -> List[str]:
        """Enforce Normal's anti-metronome guarantee AND cross-measure 8th-note cluster cap (3 Verse / 4 Go-Go).

        1) Guarantees at most 2 consecutive active pure-quarter bars: on a 3rd pure-quarter bar in a row,
           promotes the strongest off-beat 8th (2, 6, 10, 14) supported by Oni or audio signal and drops
           a weak quarter beat (4 or 12) when needed for clean breathing room.
        2) Enforces max_cluster_len (3) / max_gogo_cluster_len (4) across measure boundaries by dropping
           the weakest off-beat (never beat 1 or beat 3) without re-creating >=3 quarter-only bars in a row.
        """
        if preset.name != "Normal" or subdivisions != 16:
            return raw_masks

        grid_arr = [list(msk) for msk in raw_masks]

        def _is_pure_quarter(row: List[str]) -> bool:
            has_q = any(row[s] == "1" for s in (0, 4, 8, 12))
            has_8 = any(row[s] == "1" for s in (2, 6, 10, 14))
            return has_q and not has_8

        # Pass 1: Anti-metronome guarantee (no >2 consecutive active pure-quarter measures)
        consec_q = 0
        for m in range(num_measures):
            row = grid_arr[m]
            if not any(ch == "1" for ch in row):
                consec_q = 0
                continue
            if _is_pure_quarter(row):
                consec_q += 1
                if consec_q >= 3:
                    om = oni_masks[m]
                    cands: List[Tuple[float, int]] = []
                    for s in (2, 6, 10, 14):
                        sig_val = float(signals[m * subdivisions + s])
                        oni_has = (
                            om[s] == "1"
                            or om[s - 1] == "1"
                            or (s + 1 < 16 and om[s + 1] == "1")
                        )
                        if oni_has or sig_val >= 0.35:
                            cands.append((sig_val + (0.25 if oni_has else 0.0), s))
                    if cands:
                        cands.sort(reverse=True)
                        best_s = cands[0][1]
                        row[best_s] = "1"
                        # Keep breathing room: drop a weak quarter beat (4 or 12) so promoted bar stays crisp (<=3-note run)
                        drop_q = 12 if best_s in (2, 6) else 4
                        if row.count("1") >= 4 and row[drop_q] == "1":
                            row[drop_q] = "0"
                        consec_q = 0
            else:
                consec_q = 0

        # Pass 2: Cross-measure 8th-note cluster cap (max 3 in Verse, max 4 in Go-Go)
        run: List[Tuple[int, int]] = []
        for m in range(num_measures):
            limit = preset.max_gogo_cluster_len if (m in gogo_measure_set) else preset.max_cluster_len
            for s in (0, 2, 4, 6, 8, 10, 12, 14):
                if grid_arr[m][s] == "1":
                    run.append((m, s))
                    while len(run) > limit:
                        window_hi = min(len(run), limit + 1)
                        offbeat_idxs = [k for k in range(1, window_hi) if run[k][1] in (2, 6, 10, 14)]
                        # Avoid dropping the ONLY off-beat of a measure if another safe slot exists in the window
                        safe_offbeats = [
                            k
                            for k in offbeat_idxs
                            if sum(1 for os in (2, 6, 10, 14) if grid_arr[run[k][0]][os] == "1") > 1
                        ]
                        pick_pool = safe_offbeats or offbeat_idxs
                        if not pick_pool:
                            pick_pool = [k for k in range(1, window_hi) if run[k][1] in (4, 12)]
                        if not pick_pool:
                            pick_pool = [window_hi - 1]
                        drop_k = min(
                            pick_pool,
                            key=lambda k: float(signals[run[k][0] * subdivisions + run[k][1]]),
                        )
                        dm, ds = run[drop_k]
                        grid_arr[dm][ds] = "0"
                        run = run[drop_k + 1 :]
                else:
                    run.clear()

        return ["".join(row) for row in grid_arr]

    # For Hard: calibrate Verse and Go-Go thresholds INDEPENDENTLY so Go-Go never spikes to Oni chaos
    # and never starves Verse into a quarter-note metronome!
    if preset.name == "Hard":
        target_v = preset.target_verse_npm * sens_mult * style_mult * lower_ta_mult
        raw_g = preset.target_gogo_npm * sens_mult * style_mult * lower_ta_mult
        target_g = raw_g if config.chart_style == "Stream Heavy" else min(7.0, raw_g)

        def _fit_hard_subset(is_gogo_target: bool, target_sub_npm: float) -> Dict[int, str]:
            lo_s, hi_s = 0.0, 2.40
            best_map: Dict[int, str] = {}
            best_s_err = float("inf")
            sub_indices = [
                m
                for m in range(num_measures)
                if oni_masks[m] != "0" * subdivisions and ((m in gogo_measure_set) == is_gogo_target)
            ]
            if not sub_indices:
                return best_map
            for _ in range(10):
                mid_s = 0.5 * (lo_s + hi_s)
                cur_map: Dict[int, str] = {}
                tot_n = 0
                for m in sub_indices:
                    m_sig = signals[m * subdivisions : (m + 1) * subdivisions]
                    rm = _reduce_measure_hard(oni_masks[m], m_sig, is_gogo_target, mid_s)
                    cur_map[m] = rm
                    tot_n += rm.count("1")
                npm_s = tot_n / float(len(sub_indices))
                err_s = abs(npm_s - target_sub_npm)
                if err_s < best_s_err:
                    best_s_err = err_s
                    best_map = cur_map
                if npm_s > target_sub_npm:
                    lo_s = mid_s
                else:
                    hi_s = mid_s
            return best_map

        verse_map = _fit_hard_subset(False, target_v)
        gogo_map = _fit_hard_subset(True, target_g)
        merged = [
            gogo_map.get(m, verse_map.get(m, oni_masks[m])) for m in range(num_measures)
        ]
        merged = _enforce_hard_anti_metronome(merged)

        # Proportional Hard 16th-combo density floor: scale 3-note 16th triplets cleanly with song length
        # (maintaining strictly <=1 triplet/bar, len == 3, and step 15 == '0'!)
        if subdivisions == 16 and num_measures >= 24:
            active_ms = [m for m in range(num_measures - 1) if merged[m] != "0" * 16]
            n_act = len(active_ms)
            if n_act >= 20:
                def _bar_has_16th(msk: str) -> bool:
                    return any(msk[s] == "1" for s in (1, 3, 5, 7, 9, 11, 13, 15))

                cur_16 = sum(1 for m in active_ms if _bar_has_16th(merged[m]))
                min_16 = max(6, int(round(0.20 * n_act)))
                if cur_16 < min_16:
                    cands_h16: List[Tuple[float, int, int]] = []
                    for m in active_ms:
                        if _bar_has_16th(merged[m]):
                            continue
                        in_gg = m in gogo_measure_set
                        is_turn = (m % 4 == 3) or (m % 4 == 1)
                        if not (in_gg or is_turn):
                            continue
                        m_sig = signals[m * 16 : (m + 1) * 16]
                        om = oni_masks[m]
                        # Prefer Beat 3 (8,9,10), Beat 1 (0,1,2), or Beat 4 (12,13,14) with strong Oni/audio support
                        best_slot = -1
                        best_sc = -1e9
                        for s0 in (8, 0, 12):
                            sc = (
                                float(m_sig[s0] + m_sig[s0 + 1] + m_sig[s0 + 2])
                                + (0.45 if om[s0 + 1] == "1" else 0.0)
                                + (0.60 if in_gg else (0.30 if m % 4 == 3 else 0.0))
                            )
                            if sc > best_sc:
                                best_sc = sc
                                best_slot = s0
                        if best_slot >= 0:
                            cands_h16.append((best_sc, m, best_slot))
                    cands_h16.sort(reverse=True)
                    for _, m, s0 in cands_h16:
                        if cur_16 >= min_16:
                            break
                        row = list(merged[m])
                        if s0 > 0:
                            row[s0 - 1] = "0"
                        row[s0], row[s0 + 1], row[s0 + 2] = "1", "1", "1"
                        if s0 + 3 < 16:
                            row[s0 + 3] = "0"
                        row[15] = "0"
                        merged[m] = "".join(row)
                        cur_16 += 1
        return merged

    reducer = {
        "Hard": _reduce_measure_hard,
        "Normal": _reduce_measure_normal,
        "Easy": _reduce_measure_easy,
    }[preset.name]

    # Binary search keep_thresh so hierarchical reduction hits each difficulty's target density smoothly!
    lo_k, hi_k = 0.0, (1.80 if preset.name == "Normal" else 1.40)
    best_reduced = list(oni_masks)
    best_err = float("inf")

    for _ in range(10):
        mid_k = 0.5 * (lo_k + hi_k)
        cand: List[str] = []
        active_m = 0
        recent_normal_halves: List[str] = []
        recent_easy_bars: List[str] = []
        for m in range(num_measures):
            om = oni_masks[m]
            if om == "0" * subdivisions:
                cand.append(om)
                recent_normal_halves.extend(["00000000", "00000000"])
                recent_easy_bars.append("0000")
                continue
            m_sig = signals[m * subdivisions : (m + 1) * subdivisions]
            if preset.name == "Normal":
                rm = _reduce_measure_normal(
                    om,
                    m_sig,
                    m in gogo_measure_set,
                    mid_k,
                    is_turnaround=(m % 4 == 3),
                    recent_halves=recent_normal_halves,
                )
            elif preset.name == "Easy":
                rm = _reduce_measure_easy(
                    om,
                    m_sig,
                    m in gogo_measure_set,
                    mid_k,
                    is_turnaround=(m % 4 == 3),
                    recent_easy=recent_easy_bars,
                )
            else:
                rm = reducer(om, m_sig, m in gogo_measure_set, mid_k)
            cand.append(rm)
            active_m += 1
        if preset.name == "Normal":
            cand = _enforce_normal_cluster_cap(cand)
        total_n = sum(rm.count("1") for rm in cand)
        npm_cand = total_n / float(max(1, active_m))
        err = abs(npm_cand - target_npm)
        if err < best_err:
            best_err = err
            best_reduced = cand
        if npm_cand > target_npm:
            lo_k = mid_k
        else:
            hi_k = mid_k

    return best_reduced


def _format_triplet_measure(
    m_steps: List[GridStepFeature],
    preset: DifficultyPreset,
    centroid_thresh: float,
    bandwidth_thresh: float,
    hlr_thresh: float,
    don_bias: float,
) -> str:
    """Format a 12-step triplet measure cleanly for Hard/Oni (or quarter-aligned for Easy/Normal)."""
    if len(m_steps) != 12:
        return "000000000000,"
    out = ["0"] * 12
    onsets = np.array([s.onset_strength for s in m_steps], dtype=np.float64)
    max_o = float(np.max(onsets)) if len(onsets) else 0.0
    if max_o <= 1e-6:
        return "000000000000,"

    thresh = max_o * (0.55 if preset.name == "Easy" else (0.42 if preset.name == "Normal" else 0.28))
    allowed = (0, 3, 6, 9) if preset.name == "Easy" else tuple(range(12))

    last_color = "1"
    for s_idx in allowed:
        st = m_steps[s_idx]
        if st.onset_strength >= thresh and (st.is_onset_peak or s_idx % 3 == 0):
            sc = _spectral_ka_score(st, centroid_thresh, bandwidth_thresh, hlr_thresh, use_groove_anchor=False) - don_bias
            ch = "2" if sc > 0.05 else "1"
            if s_idx == 0:
                ch = "1"
            out[s_idx] = ch
            last_color = ch

    # Ensure classic 3-note triplet feel (e.g., 112 / 221 on each beat group of 3) + dramatic Big downbeats (ANiMA style!)
    if preset.name in ("Hard", "Oni", "Edit"):
        for b in range(0, 12, 3):
            grp = out[b : b + 3]
            if grp.count("0") == 0 and len(set(grp)) == 1:
                out[b + 2] = "2" if grp[0] == "1" else "1"
        for db in (0, 6):
            if (
                out[db] in ("1", "2")
                and m_steps[db].onset_strength >= max_o * 0.90
                and out[db + 1] == "0"
                and out[db + 2] == "0"
            ):
                out[db] = "3" if out[db] == "1" else "4"

    return "".join(out) + ","


def _format_hybrid_48_measure(
    chunk_16: Sequence[str],
    m_steps_12: List[GridStepFeature],
    beat_triplets: Tuple[bool, bool, bool, bool],
    preset: DifficultyPreset,
    centroid_thresh: float,
    bandwidth_thresh: float,
    hlr_thresh: float,
    don_bias: float,
) -> str:
    """Emit a clean 48-step poly-subdivision hybrid measure (per-beat straight 16th stride-3 + 12th triplet stride-4).

    Models iconic Namco 48-step bars (ANiMA, Night of Knights, Haikei Doppelganger, Senbonzakura):
      - Each beat b in 0..3 occupies 12 characters [b*12 .. b*12+11].
      - Straight beat: maps 4 16th-note slots -> offsets 0, 3, 6, 9.
      - Triplet beat: maps 3 12th-note slots -> offsets 0, 4, 8 with 112/221 color flow & Big downbeat accents!
    """
    if len(chunk_16) != 16 or len(m_steps_12) != 12 or len(beat_triplets) != 4:
        return "".join(chunk_16) + ","

    out = ["0"] * 48
    all_t_onsets = [s.onset_strength for s in m_steps_12]
    max_o = float(max(all_t_onsets)) if all_t_onsets else 0.0
    thresh = max_o * (0.42 if preset.name == "Normal" else 0.28) if max_o > 1e-6 else float("inf")

    for b in range(4):
        base_48 = b * 12
        if not beat_triplets[b]:
            for sub in range(4):
                out[base_48 + sub * 3] = chunk_16[b * 4 + sub]
        elif max_o > 1e-6:
            t_beat = m_steps_12[b * 3 : (b + 1) * 3]
            t_notes = ["0", "0", "0"]
            for sub_t, st in enumerate(t_beat):
                if st.onset_strength >= thresh and (st.is_onset_peak or sub_t == 0):
                    sc = _spectral_ka_score(st, centroid_thresh, bandwidth_thresh, hlr_thresh, use_groove_anchor=False) - don_bias
                    t_notes[sub_t] = "2" if sc > 0.05 else "1"
            if preset.name in ("Oni", "Edit"):
                if t_notes.count("0") == 0 and len(set(t_notes)) == 1:
                    t_notes[2] = "2" if t_notes[0] == "1" else "1"
                if (
                    b in (0, 2)
                    and t_notes[0] in ("1", "2")
                    and t_beat[0].onset_strength >= max_o * 0.90
                    and t_notes[1] == "0"
                    and t_notes[2] == "0"
                ):
                    t_notes[0] = "3" if t_notes[0] == "1" else "4"
            elif preset.name == "Hard" and t_notes.count("0") == 0:
                # Hard single-color triplet discipline (111 / 222)
                lead = t_notes[0]
                t_notes = [lead, lead, lead]
            for sub_t, ch in enumerate(t_notes):
                out[base_48 + sub_t * 4] = ch

    return "".join(out) + ","
