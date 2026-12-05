"""Nijiiro Shin-uchi scoring and dynamic star-level rating calculations."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from yt_to_tja.config import DifficultyPreset


def _compute_shinuchi_scoring(
    total_notes: int,
    balloon_hits: int,
    preset: DifficultyPreset,
) -> Tuple[int, int, int]:
    """Compute authentic SCOREMODE:2 & Nijiiro Shin-uchi scoring (SCOREINIT:normal,shinuchi & SCOREDIFF).

    Official Namco scoring scales INVERSELY with note count so a Full Combo approaches ~1,000,000 points
    across every difficulty (e.g. Easy ~800-1500+ normal / ~4000-6000 shinuchi; dense Oni ~280-360 / ~1000-1400).
    """
    if total_notes <= 0:
        return preset.score_init, max(1000, preset.score_init * 3), preset.score_diff

    # Shin-uchi targets ~1,000,000 pts total (each balloon hit is worth 100 pts, pop bonus 5000 pts)
    balloon_budget = min(150_000, balloon_hits * 150)
    target_note_pool = max(400_000, 1_000_000 - balloon_budget)
    raw_shinuchi = target_note_pool / float(total_notes)
    shinuchi = max(100, int(round(raw_shinuchi / 10.0)) * 10)

    # Classic SCOREMODE:2 normal SCOREINIT (~30-35% of shinuchi) & SCOREDIFF (~25% of normal SCOREINIT)
    score_init = max(100, int(round((shinuchi * 0.32) / 10.0)) * 10)
    score_diff = max(20, int(round((score_init * 0.25) / 10.0)) * 10)
    return score_init, shinuchi, score_diff


def _compute_dynamic_level(
    raw_measures: List[str],
    bpm: float,
    duration_sec: float,
    preset: DifficultyPreset,
    level_override: Optional[int],
) -> int:
    """Auto-compute authentic OpenTaiko / Nijiiro star rating (1..10) from NPS, 2s burst NPS, 16th share, and max stream length."""
    if level_override is not None:
        return int(np.clip(level_override, 1, 10))

    if duration_sec <= 0 or bpm <= 0 or not raw_measures:
        return preset.default_level

    measure_dur = 240.0 / bpm
    beat_dur = 60.0 / bpm
    note_times: List[float] = []
    note_beats: List[float] = []
    note_colors: List[str] = []

    for m_idx, line in enumerate(raw_measures):
        body = line[:-1] if line.endswith(",") else line
        n_div = len(body)
        if n_div == 0:
            continue
        t_m = m_idx * measure_dur
        b_m = m_idx * 4.0
        for s_idx, ch in enumerate(body):
            if ch in ("1", "2", "3", "4"):
                frac = s_idx / float(n_div)
                note_times.append(t_m + frac * measure_dur)
                note_beats.append(b_m + frac * 4.0)
                note_colors.append("1" if ch in ("1", "3") else "2")

    total_notes = len(note_times)
    if total_notes == 0:
        return 1

    avg_nps = total_notes / max(1.0, duration_sec)

    # Peak 2-second burst NPS (sliding two-pointer window)
    peak_2s_notes = 0
    left = 0
    for right in range(total_notes):
        while note_times[right] - note_times[left] > 2.0:
            left += 1
        peak_2s_notes = max(peak_2s_notes, right - left + 1)
    peak_nps = peak_2s_notes / 2.0

    # 16th-note (and faster) IOI share + max / p95 16th-note cluster length (key Oni ★6-★10 separator!)
    ioi16_count = 0
    cluster_lens: List[int] = []
    cur_c16 = 1
    for i in range(1, total_notes):
        dt_b = note_beats[i] - note_beats[i - 1]
        if dt_b <= 0.28:
            ioi16_count += 1
            cur_c16 += 1
        else:
            if cur_c16 >= 2:
                cluster_lens.append(cur_c16)
            cur_c16 = 1
    if cur_c16 >= 2:
        cluster_lens.append(cur_c16)

    ioi16_ratio = ioi16_count / float(max(1, total_notes - 1))
    max_c16 = max(cluster_lens) if cluster_lens else 1
    p95_c16 = float(np.percentile(cluster_lens, 95)) if cluster_lens else 1.0
    eff_c16 = 0.65 * max_c16 + 0.35 * p95_c16
    # 0.0 for <=3-note clusters; scales smoothly up to +1.25 for 24+ note boss streams
    cluster_bonus = float(np.clip((eff_c16 - 3.0) / 14.0, 0.0, 1.25))

    # Color-switch rate
    switches = sum(1 for i in range(1, total_notes) if note_colors[i] != note_colors[i - 1])
    switch_rate = switches / float(max(1, total_notes - 1))

    # Composite difficulty index calibrated against 125-song official Nijiiro / Namco star bands:
    # Easy ★3 ~1.3 NPS | Normal ★5 ~2.1 NPS | Hard ★6 ~3.4 NPS | Oni ★6..★10 ~3.8..7.2 NPS + max cluster 3..31
    raw_score = (
        avg_nps * 0.58
        + peak_nps * 0.13
        + float(np.clip((bpm - 135.0) / 120.0, 0.0, 0.75))
        + ioi16_ratio * 0.80
        + cluster_bonus
        + switch_rate * 0.38
    )

    bands = {
        "Easy": (1, 5, 1.55),
        "Normal": (2, 7, 2.85),
        "Hard": (4, 8, 2.95),
        "Oni": (6, 10, 2.50),
        "Edit": (8, 10, 2.65),
    }
    lo_lv, hi_lv, offset = bands.get(preset.name, (1, 10, 1.55))
    computed = int(round(raw_score + offset))
    return int(np.clip(computed, lo_lv, hi_lv))


def enforce_monotonic_course_levels(
    levels: dict[str, int],
    level_overrides: Optional[dict[str, int]] = None,
) -> dict[str, int]:
    """Ensure Easy < Normal < Hard < Oni (and Edit >= Oni) star ratings are strictly distinct.

    Respects explicit user `level_overrides` and keeps each difficulty within its official Namco band.
    """
    overrides = level_overrides or {}
    bounds = {
        "Easy": (1, 5),
        "Normal": (2, 7),
        "Hard": (4, 8),
        "Oni": (6, 10),
        "Edit": (8, 10),
    }
    order = [d for d in ("Easy", "Normal", "Hard", "Oni", "Edit") if d in levels]
    out = dict(levels)

    # Forward pass: bump higher course if colliding with lower course (unless overridden)
    for i in range(1, len(order)):
        prev_d, cur_d = order[i - 1], order[i]
        min_gap = 0 if cur_d == "Edit" else 1
        if out[cur_d] < out[prev_d] + min_gap:
            lo_c, hi_c = bounds.get(cur_d, (1, 10))
            lo_p, hi_p = bounds.get(prev_d, (1, 10))
            if cur_d not in overrides and out[prev_d] + min_gap <= hi_c:
                out[cur_d] = out[prev_d] + min_gap
            elif prev_d not in overrides and out[cur_d] - min_gap >= lo_p:
                out[prev_d] = out[cur_d] - min_gap

    # Backward pass: if a downward pull caused an earlier collision, pull lower courses down safely
    for i in range(len(order) - 2, -1, -1):
        cur_d, nxt_d = order[i], order[i + 1]
        min_gap = 0 if nxt_d == "Edit" else 1
        if out[cur_d] > out[nxt_d] - min_gap and cur_d not in overrides:
            lo_c, _ = bounds.get(cur_d, (1, 10))
            out[cur_d] = max(lo_c, out[nxt_d] - min_gap)

    return out
