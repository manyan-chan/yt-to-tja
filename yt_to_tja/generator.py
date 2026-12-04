"""Step 3: Procedural OpenTaiko / TJAPlayer3 (.tja) beatmap generation with Arcade Fun pattern sculpting and strict validation."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from yt_to_tja.config import (
    AnalysisResult,
    ChartConfig,
    CourseStats,
    DEFAULT_DIFFICULTY_PRESETS,
    DIFFICULTY_ORDER,
    DifficultyPreset,
    GridStepFeature,
    SongMetadata,
)
from yt_to_tja.downloader import AUDIO_FILENAME
from yt_to_tja.utils import format_tja_offset, sanitize_tja_header_value

VALID_NOTE_CHARS = set("012345678")
VALID_MEASURE_DIVISORS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)

# Iconic, readable, alternating-hand-friendly Taiko cluster vocabularies inspired by
# beloved Namco / OpenTaiko / osu!taiko charts (Senbonzakura, Saitama 2000, Bad Apple, etc.)
CLUSTER_VOCAB_SIMPLE: Dict[int, Tuple[str, ...]] = {
    2: ("11", "22", "12", "21"),
    3: ("111", "222", "112", "221", "121", "212"),
    4: ("1111", "2222", "1122", "2211", "1212", "2121"),
}

CLUSTER_VOCAB_ARCADE: Dict[int, Tuple[str, ...]] = {
    2: ("11", "22", "12", "21"),
    3: ("111", "222", "112", "221", "121", "212", "122", "211"),
    4: ("1111", "2222", "1122", "2211", "1112", "2221", "1212", "2121", "1121", "2212"),
    5: (
        "11111",
        "22222",
        "11121",  # DDDKD
        "22212",  # KKKDK
        "11221",  # DDKKD
        "22112",  # KKDDK
        "12121",  # DKDKD
        "21212",  # KDKDK
        "11112",  # DDDDK
        "22221",  # KKKKD
        "11211",  # DDKDD
        "22122",  # KKDKK
    ),
}

# Small playability preference bonus for the most iconic, groovy hand-alternation patterns
PATTERN_FLOW_BONUS: Dict[str, float] = {
    "112": 0.18,
    "221": 0.18,
    "111": 0.12,
    "222": 0.10,
    "121": 0.12,
    "212": 0.12,
    "1122": 0.20,
    "2211": 0.18,
    "1112": 0.16,
    "2221": 0.14,
    "1212": 0.15,
    "11121": 0.22,
    "22212": 0.20,
    "11221": 0.22,
    "22112": 0.20,
    "12121": 0.16,
}


def _spectral_ka_score(
    step: GridStepFeature,
    centroid_threshold: float,
    bandwidth_threshold: float,
    hlr_threshold: float,
    use_groove_anchor: bool = True,
) -> float:
    """Return a signed spectral score: negative favors Don ('1'), positive favors Ka ('2').

    Lower-frequency / high-energy punchy transients -> negative -> '1' (Don / Red)
    Higher-frequency / sharp percussive transients -> positive -> '2' (Ka / Blue)
    """
    score = 0.0

    # Spectral centroid is the strongest Don vs Ka signal
    if centroid_threshold > 0:
        c_ratio = step.spectral_centroid / centroid_threshold
        score += float(np.clip((c_ratio - 1.0) * 3.0, -2.0, 2.0))

    # High-band (>1.8kHz) vs low-band (<350Hz) energy ratio cleanly separates kick/bass vs snare/hat/rim
    if hlr_threshold > 0:
        hlr_ratio = (step.high_low_ratio + 1e-6) / (hlr_threshold + 1e-6)
        score += float(np.clip(np.log2(hlr_ratio) * 0.85, -2.0, 2.0))

    # Spectral bandwidth rewards crisp, wide percussive attacks as Ka
    if bandwidth_threshold > 0:
        b_ratio = step.spectral_bandwidth / bandwidth_threshold
        score += float(np.clip((b_ratio - 1.0) * 1.4, -0.8, 0.8))

    # Subtle musical groove anchoring inspired by official Namco Taiko charts:
    # Measure downbeat (step 0) anchors to Don unless unmistakably bright; backbeats (4, 12) lift Ka.
    if use_groove_anchor:
        if step.step_index == 0:
            score -= 0.35
        elif step.step_index in (4, 12):
            score += 0.22

    return score


def _find_drumroll_spans(
    steps: List[GridStepFeature],
    preset: DifficultyPreset,
    drumroll_sensitivity: float,
    gogo_measure_set: set[int],
) -> List[Tuple[int, int]]:
    """Detect sustained high-energy sections to render as Taiko drumrolls ('5'...'8').

    Prefers sustained energy holds (high RMS with lower transient spikiness) or pre-chorus
    buildups right before Go-Go Time so drumrolls feel dramatic rather than interrupting melodies.
    """
    if drumroll_sensitivity <= 0.01 or len(steps) < preset.min_roll_steps + 2:
        return []

    active_rms = np.array([s.rms for s in steps if s.rms > 1e-5], dtype=np.float64)
    if len(active_rms) == 0:
        return []

    rms_pct = float(np.clip(88.0 - (drumroll_sensitivity - 0.5) * 32.0, 58.0, 96.0))
    rms_threshold = float(np.percentile(active_rms, rms_pct))
    if rms_threshold <= 1e-4:
        return []

    max_roll_steps = 16  # Up to 1 full 4/4 measure
    min_roll_steps = preset.min_roll_steps

    spans: List[Tuple[int, int]] = []
    n = len(steps)
    i = 0
    cooldown_until = 0

    while i < n:
        if i < cooldown_until:
            i += 1
            continue

        # Slight boost for pre-Go-Go buildup measures (1 measure immediately before a Go-Go chorus)
        is_pre_gogo = (steps[i].measure_index + 1) in gogo_measure_set and steps[i].measure_index not in gogo_measure_set
        local_thresh = rms_threshold * (0.85 if is_pre_gogo else 1.0)

        if steps[i].rms >= local_thresh:
            start = i
            while i < n and steps[i].rms >= local_thresh * 0.90 and (i - start) < max_roll_steps:
                i += 1
            end = i - 1
            span_len = end - start + 1

            if span_len >= min_roll_steps:
                if end >= n:
                    end = n - 1
                if end - start + 1 >= min_roll_steps:
                    spans.append((start, end))
                    cooldown_until = end + preset.roll_cooldown_steps
                    continue
        i += 1

    return spans


def _pick_best_pattern(ka_scores: Sequence[float], vocab: Tuple[str, ...]) -> str:
    """Select the canonical Taiko motif that best matches the audio's spectral Ka/Don contour."""
    best_pat = vocab[0]
    best_val = -1e9
    for pat in vocab:
        val = PATTERN_FLOW_BONUS.get(pat, 0.0)
        for ch, sc in zip(pat, ka_scores):
            val += sc if ch == "2" else -sc
        if val > best_val:
            best_val = val
            best_pat = pat
    return best_pat


def _sculpt_fun_clusters(
    grid: List[str],
    ka_scores: List[float],
    preset: DifficultyPreset,
    chart_style: str,
) -> int:
    """Transform raw consecutive note clusters into readable, groovy Taiko motifs (DDK, KKD, DDKK, etc.).

    Returns the count of multi-note rhythmic clusters sculpted.
    """
    if chart_style == "Strict Spectral":
        return 0

    # Define what spacing counts as a connected rhythmic cluster for this difficulty
    cluster_gap = 2 if preset.name == "Normal" else 1
    if preset.name == "Easy":
        # Easy uses quarter notes; simply ensure gentle Don/Ka variety without rapid flips
        return 0

    vocab_map = CLUSTER_VOCAB_SIMPLE if preset.name == "Normal" else CLUSTER_VOCAB_ARCADE

    # Find connected runs of regular notes ('1' / '2') spaced by `cluster_gap`
    n = len(grid)
    visited = [False] * n
    cluster_count = 0

    i = 0
    while i < n:
        if visited[i] or grid[i] not in ("1", "2"):
            i += 1
            continue

        run = [i]
        visited[i] = True
        cur = i
        while cur + cluster_gap < n and grid[cur + cluster_gap] in ("1", "2"):
            # Ensure intermediate slots (if cluster_gap == 2) are empty
            if cluster_gap == 2 and grid[cur + 1] != "0":
                break
            cur += cluster_gap
            run.append(cur)
            visited[cur] = True

        run_len = len(run)
        if run_len >= 2:
            cluster_count += 1
            # Chunk long runs cleanly into canonical 2..5 note Taiko motifs so streams are readable
            offset = 0
            while offset < run_len:
                rem = run_len - offset
                if rem in vocab_map:
                    chunk_len = rem
                elif rem > 5:
                    # Break 6+ streams into readable 4-note or 3-note sub-motifs (e.g. 6 -> 3+3, 7 -> 4+3, 8 -> 4+4)
                    chunk_len = 3 if rem == 6 else (4 if 4 in vocab_map else 3)
                elif rem == 5 and 5 not in vocab_map:
                    chunk_len = 3
                else:
                    chunk_len = 1

                chunk_indices = run[offset : offset + chunk_len]
                if chunk_len in vocab_map:
                    chunk_scores = [ka_scores[idx] for idx in chunk_indices]
                    pattern = _pick_best_pattern(chunk_scores, vocab_map[chunk_len])
                    for idx, ch in zip(chunk_indices, pattern):
                        grid[idx] = ch
                offset += chunk_len

        i += 1

    return cluster_count


def _balance_monotone_runs(grid: List[str], ka_scores: List[float], steps: List[GridStepFeature]) -> None:
    """Prevent boring all-Don or all-Ka stretches when a song has narrow spectral variance.

    If 10+ consecutive notes are all the same color, promote the brightest (or darkest)
    backbeat hits to the complementary color so gameplay retains Taiko's iconic red/blue contrast.
    """
    note_indices = [i for i, ch in enumerate(grid) if ch in ("1", "2")]
    if len(note_indices) < 10:
        return

    run_start = 0
    while run_start < len(note_indices):
        color = grid[note_indices[run_start]]
        run_end = run_start
        while run_end < len(note_indices) and grid[note_indices[run_end]] == color:
            run_end += 1

        run_slice = note_indices[run_start:run_end]
        if len(run_slice) >= 10:
            # Flip ~25% of the most spectrally contrasting notes on backbeats / off-beats
            other = "2" if color == "1" else "1"
            ranked = sorted(
                run_slice,
                key=lambda idx: (
                    ka_scores[idx] + (0.25 if steps[idx].step_index in (4, 12) else 0.0)
                    if other == "2"
                    else -ka_scores[idx] + (0.25 if steps[idx].step_index == 0 else 0.0)
                ),
                reverse=True,
            )
            num_flip = max(2, len(run_slice) // 4)
            for idx in ranked[:num_flip]:
                grid[idx] = other

        run_start = run_end


def _generate_course_measures(
    analysis: AnalysisResult,
    preset: DifficultyPreset,
    config: ChartConfig,
) -> Tuple[List[str], CourseStats]:
    """Generate comma-terminated 16th-note measures (plus #GOGOSTART/#GOGOEND) and stats for a single difficulty."""
    steps = analysis.steps
    subdivisions = analysis.subdivisions_per_measure
    total_steps = len(steps)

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
        return [empty_measure], stats

    gogo_ranges = analysis.gogo_ranges if config.enable_gogo_time else []
    gogo_measure_set = set()
    for s_m, e_m in gogo_ranges:
        for m in range(s_m, e_m + 1):
            gogo_measure_set.add(m)

    grid: List[str] = ["0"] * total_steps

    # 1. Place sustained high-energy drumrolls ('5' -> '0'... -> '8')
    roll_spans = _find_drumroll_spans(steps, preset, config.drumroll_sensitivity, gogo_measure_set)
    blocked_indices = set()
    for start_idx, end_idx in roll_spans:
        grid[start_idx] = "5"
        for k in range(start_idx + 1, end_idx):
            grid[k] = "0"
        grid[end_idx] = "8"
        for k in range(max(0, start_idx - 1), min(total_steps, end_idx + 3)):
            blocked_indices.add(k)

    # 2. Compute adaptive onset, big-note, and spectral thresholds
    candidate_steps = [s for s in steps if s.is_onset_peak and s.onset_strength > 0.0 and s.rms > 1e-5]
    if not candidate_steps:
        candidate_steps = [s for s in steps if s.onset_strength > 0.0 and s.rms > 1e-5]

    style = config.chart_style
    use_fun_sculpting = style != "Strict Spectral"
    style_pct_shift = -8.0 if style == "Stream Heavy" else 0.0

    if candidate_steps:
        onsets_arr = np.array([s.onset_strength for s in candidate_steps], dtype=np.float64)
        rms_arr = np.array([s.rms for s in candidate_steps], dtype=np.float64)
        centroids_arr = np.array([s.spectral_centroid for s in candidate_steps], dtype=np.float64)
        bandwidths_arr = np.array([s.spectral_bandwidth for s in candidate_steps], dtype=np.float64)
        hlrs_arr = np.array([s.high_low_ratio for s in candidate_steps], dtype=np.float64)

        base_onset_pct = float(
            np.clip(
                preset.onset_percentile + style_pct_shift + (0.5 - config.sensitivity) * 50.0,
                5.0,
                96.0,
            )
        )
        # Dynamic Verse vs Go-Go Time contrast ("more notes != more good" — make choruses pop!)
        verse_onset_pct = float(np.clip(base_onset_pct + (5.0 if use_fun_sculpting else 0.0), 5.0, 97.0))
        gogo_onset_pct = float(np.clip(base_onset_pct - (7.0 if use_fun_sculpting else 0.0), 4.0, 94.0))

        onset_thresh_normal = float(np.percentile(onsets_arr, base_onset_pct))
        onset_thresh_quiet = float(np.percentile(onsets_arr, verse_onset_pct))
        onset_thresh_gogo = float(np.percentile(onsets_arr, gogo_onset_pct))

        big_pct = float(
            np.clip(preset.big_note_percentile + (0.5 - config.big_note_sensitivity) * 18.0, 74.0, 99.0)
        )
        big_onset_threshold = float(np.percentile(onsets_arr, big_pct))
        big_rms_threshold = float(np.percentile(rms_arr, max(62.0, big_pct - 8.0)))

        rms_floor = float(np.percentile(rms_arr, 12.0)) * 0.5
        centroid_thresh = float(np.median(centroids_arr))
        bandwidth_thresh = float(np.median(bandwidths_arr))
        hlr_thresh = float(np.median(hlrs_arr))
    else:
        onset_thresh_normal = onset_thresh_quiet = onset_thresh_gogo = float("inf")
        big_onset_threshold = big_rms_threshold = rms_floor = float("inf")
        centroid_thresh = analysis.median_centroid
        bandwidth_thresh = analysis.median_bandwidth
        hlr_thresh = 0.3

    ka_scores = [
        _spectral_ka_score(s, centroid_thresh, bandwidth_thresh, hlr_thresh, use_groove_anchor=use_fun_sculpting)
        for s in steps
    ]

    allowed_set = set(preset.allowed_steps)
    last_note_idx = -preset.min_step_gap - 1
    current_tight_run = 0
    cluster_gap = 2 if preset.name == "Normal" else 1

    # 3. Map detected audio onsets onto quantized grid with verse/chorus contrast & breathing room
    for idx, step in enumerate(steps):
        if idx in blocked_indices:
            current_tight_run = 0
            continue
        if step.step_index not in allowed_set:
            continue
        if idx - last_note_idx < preset.min_step_gap:
            continue
        if not step.is_onset_peak:
            continue

        in_gogo = step.measure_index in gogo_measure_set
        m_energy = (
            analysis.measure_energies[step.measure_index]
            if step.measure_index < len(analysis.measure_energies)
            else 0.5
        )
        if in_gogo:
            local_onset_thresh = onset_thresh_gogo
        elif m_energy < 0.35 and use_fun_sculpting:
            local_onset_thresh = onset_thresh_quiet
        else:
            local_onset_thresh = onset_thresh_normal

        if step.onset_strength < local_onset_thresh or step.rms < rms_floor:
            continue

        # Enforce breathing room so fast 16th clusters stay fun, readable, and clearable
        is_continuing_cluster = (idx - last_note_idx) == cluster_gap
        max_run = preset.max_gogo_cluster_len if in_gogo else preset.max_cluster_len
        if style == "Stream Heavy":
            max_run += 3
        if use_fun_sculpting and is_continuing_cluster and current_tight_run >= max_run:
            # Insert a clean breathing rest after max cluster length
            current_tight_run = 0
            continue

        grid[idx] = "2" if ka_scores[idx] > 0.0 else "1"
        current_tight_run = (current_tight_run + 1) if is_continuing_cluster else 1
        last_note_idx = idx

    # 4. Sculpt consecutive clusters into iconic Taiko motifs (DDK, KKD, DDKK, DDDKD)
    cluster_count = _sculpt_fun_clusters(grid, ka_scores, preset, style)

    # 5. Prevent monotonous single-color walls on spectrally flat songs (in Arcade Fun / Stream Heavy)
    if use_fun_sculpting:
        _balance_monotone_runs(grid, ka_scores, steps)

    # 6. Upgrade isolated peak accents & Go-Go chorus downbeats to Big Don ('3') / Big Ka ('4')
    if config.big_note_sensitivity > 0.01:
        placed_indices = [i for i, ch in enumerate(grid) if ch in ("1", "2")]
        if placed_indices:
            placed_onsets = np.array([steps[i].onset_strength for i in placed_indices], dtype=np.float64)
            placed_impact = np.array(
                [steps[i].onset_strength * (steps[i].rms + 1e-4) for i in placed_indices],
                dtype=np.float64,
            )
            big_pct = float(
                np.clip(preset.big_note_percentile + (0.5 - config.big_note_sensitivity) * 18.0, 74.0, 99.0)
            )
            local_big_onset = float(np.percentile(placed_onsets, big_pct))
            local_big_impact = float(np.percentile(placed_impact, max(70.0, big_pct - 4.0)))
        else:
            local_big_onset = big_onset_threshold
            local_big_impact = float("inf")

        gogo_start_measures = {s_m for s_m, _ in gogo_ranges}
        last_big_idx = -12
        for idx in placed_indices:
            step = steps[idx]
            if idx - last_big_idx < 10:
                continue

            # In Arcade Fun mode, Big Notes feel best outside rapid 16th-note streams
            # (at least 1 empty 16th step before & after, allowing punchy 8th-note & downbeat accents)
            is_isolated = True
            if use_fun_sculpting:
                left_clear = (idx == 0) or (grid[idx - 1] == "0")
                right_clear = (idx + 1 >= total_steps) or (grid[idx + 1] == "0")
                is_isolated = left_clear and right_clear

            is_gogo_entry = step.measure_index in gogo_start_measures and step.step_index == 0
            impact = step.onset_strength * (step.rms + 1e-4)
            is_strong_peak = step.onset_strength >= local_big_onset and impact >= local_big_impact

            if (is_strong_peak and is_isolated) or (use_fun_sculpting and is_gogo_entry and is_isolated):
                grid[idx] = "3" if grid[idx] == "1" else "4"
                last_big_idx = idx

    # 7. Slice flat grid into strictly equal-length 16th-note measures ending with ','
    num_measures = total_steps // subdivisions
    raw_measures: List[str] = []
    for m in range(num_measures):
        chunk = "".join(grid[m * subdivisions : (m + 1) * subdivisions])
        raw_measures.append(f"{chunk},")

    # Trim excessive trailing empty measures (keep at most 1 trailing empty measure after last event)
    last_nonempty = -1
    for m_idx, line in enumerate(raw_measures):
        if any(ch != "0" for ch in line[:-1]):
            last_nonempty = m_idx
    if last_nonempty >= 0:
        trimmed_count = min(len(raw_measures), last_nonempty + 2)
    else:
        trimmed_count = 1
    raw_measures = raw_measures[:trimmed_count]

    # 8. Interleave #GOGOSTART and #GOGOEND directives cleanly at measure boundaries
    clamped_gogo: List[Tuple[int, int]] = []
    for s_m, e_m in gogo_ranges:
        if s_m < trimmed_count:
            clamped_gogo.append((s_m, min(e_m, trimmed_count - 1)))

    gogo_starts = {s_m for s_m, _ in clamped_gogo}
    gogo_ends = {e_m for _, e_m in clamped_gogo}
    gogo_measures_count = sum(e_m - s_m + 1 for s_m, e_m in clamped_gogo)

    chart_lines: List[str] = []
    gogo_active = False
    for m_idx, measure_line in enumerate(raw_measures):
        if m_idx in gogo_starts and not gogo_active:
            chart_lines.append("#GOGOSTART")
            gogo_active = True
        chart_lines.append(measure_line)
        if m_idx in gogo_ends and gogo_active:
            chart_lines.append("#GOGOEND")
            gogo_active = False
    if gogo_active:
        chart_lines.append("#GOGOEND")

    # Collect fun & flow diagnostics
    don = sum(line.count("1") for line in raw_measures)
    ka = sum(line.count("2") for line in raw_measures)
    big_don = sum(line.count("3") for line in raw_measures)
    big_ka = sum(line.count("4") for line in raw_measures)
    drumrolls = sum(line.count("5") for line in raw_measures)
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

    level = config.level_overrides.get(preset.name, preset.default_level)
    stats = CourseStats(
        course=preset.name,
        level=int(np.clip(level, 1, 10)),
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
    return chart_lines, stats


def generate_tja(
    metadata: SongMetadata,
    analysis: AnalysisResult,
    config: Optional[ChartConfig] = None,
) -> Tuple[str, List[CourseStats]]:
    """Generate a complete, OpenTaiko / TJAPlayer3 compliant .tja string and per-course stats."""
    config = config or ChartConfig()

    requested = [d for d in config.difficulties if d in DEFAULT_DIFFICULTY_PRESETS]
    if not requested:
        requested = ["Oni"]
    ordered_difficulties = [d for d in DIFFICULTY_ORDER if d in requested]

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

    all_stats: List[CourseStats] = []
    for idx, diff_name in enumerate(ordered_difficulties):
        preset = DEFAULT_DIFFICULTY_PRESETS[diff_name]
        chart_lines, stats = _generate_course_measures(analysis, preset, config)
        all_stats.append(stats)

        lines.extend(
            [
                f"COURSE:{preset.name}",
                f"LEVEL:{stats.level}",
                "BALLOON:",
                f"SCOREINIT:{preset.score_init}",
                f"SCOREDIFF:{preset.score_diff}",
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


def validate_tja(tja_content: str) -> List[str]:
    """Validate a .tja document against OpenTaiko / TJAPlayer3 syntax rules.

    Checks:
      - Required metadata headers (TITLE, SUBTITLE, BPM, WAVE, OFFSET, DEMOSTART)
      - Valid numeric BPM (>0) and OFFSET
      - Proper #START / #END pairing per COURSE
      - Proper #GOGOSTART / #GOGOEND pairing (never unclosed or nested)
      - Every measure line terminates with ',' and has a clean musical subdivision length
      - Only valid note characters ('0'-'8') inside measures
      - Proper drumroll ('5'/'6'/'7' ... '8') state machine with no notes inside rolls
    """
    errors: List[str] = []
    lines = tja_content.splitlines()

    required_headers = ("TITLE", "SUBTITLE", "BPM", "WAVE", "OFFSET", "DEMOSTART")
    seen_headers: Dict[str, str] = {}

    in_chart = False
    current_course: Optional[str] = None
    in_roll = False
    in_gogo = False
    courses_found = 0
    course_measure_count = 0

    header_pattern = re.compile(r"^([A-Z0-9_]+):(.*)$")

    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue

        if not in_chart:
            if line == "#START":
                if current_course is None:
                    errors.append(f"Line {line_no}: '#START' appeared without a preceding 'COURSE:' header.")
                in_chart = True
                in_roll = False
                in_gogo = False
                course_measure_count = 0
                courses_found += 1
                continue
            if line == "#END":
                errors.append(f"Line {line_no}: Unexpected '#END' outside of a '#START' block.")
                continue

            match = header_pattern.match(line)
            if match:
                key, val = match.group(1), match.group(2).strip()
                seen_headers[key] = val
                if key == "COURSE":
                    current_course = val
            else:
                errors.append(f"Line {line_no}: Unrecognized metadata line outside chart: {line!r}")
        else:
            if line == "#END":
                if in_roll:
                    errors.append(
                        f"Line {line_no}: Course '{current_course}' reached '#END' with an unclosed drumroll ('5'/'6' without '8')."
                    )
                if in_gogo:
                    errors.append(
                        f"Line {line_no}: Course '{current_course}' reached '#END' with an unclosed '#GOGOSTART'."
                    )
                if course_measure_count == 0:
                    errors.append(f"Line {line_no}: Course '{current_course}' contains zero measures.")
                in_chart = False
                in_roll = False
                in_gogo = False
                continue

            if line == "#GOGOSTART":
                if in_gogo:
                    errors.append(f"Line {line_no}: Nested '#GOGOSTART' without closing '#GOGOEND'.")
                in_gogo = True
                continue
            if line == "#GOGOEND":
                if not in_gogo:
                    errors.append(f"Line {line_no}: Unexpected '#GOGOEND' without preceding '#GOGOSTART'.")
                in_gogo = False
                continue

            if line.startswith("#"):
                continue

            if not line.endswith(","):
                errors.append(f"Line {line_no}: Measure line does not end with a comma ',': {line!r}")
                continue

            body = line[:-1]
            if len(body) > 0 and len(body) not in VALID_MEASURE_DIVISORS:
                errors.append(
                    f"Line {line_no}: Measure length {len(body)} is not a clean musical subdivision "
                    f"({VALID_MEASURE_DIVISORS}): {line!r}"
                )

            for ch in body:
                if ch not in VALID_NOTE_CHARS:
                    errors.append(f"Line {line_no}: Invalid note character {ch!r} in measure {line!r}")
                    continue
                if ch in ("5", "6", "7"):
                    if in_roll:
                        errors.append(f"Line {line_no}: Nested roll/balloon start {ch!r} before previous '8'.")
                    in_roll = True
                elif ch == "8":
                    if not in_roll:
                        errors.append(f"Line {line_no}: Stray roll terminator '8' without an active roll.")
                    in_roll = False
                elif ch != "0" and in_roll:
                    errors.append(
                        f"Line {line_no}: Note character {ch!r} appeared inside an active drumroll before '8'."
                    )

            course_measure_count += 1

    if in_chart:
        errors.append(f"Chart block for course '{current_course}' was never closed with '#END'.")

    for req in required_headers:
        if req not in seen_headers:
            errors.append(f"Missing required metadata header: '{req}:'")

    if "BPM" in seen_headers:
        try:
            bpm_val = float(seen_headers["BPM"])
            if bpm_val <= 0:
                errors.append(f"Invalid BPM value (must be > 0): {seen_headers['BPM']!r}")
        except ValueError:
            errors.append(f"Non-numeric BPM value: {seen_headers['BPM']!r}")

    if "OFFSET" in seen_headers:
        try:
            float(seen_headers["OFFSET"])
        except ValueError:
            errors.append(f"Non-numeric OFFSET value: {seen_headers['OFFSET']!r}")

    if courses_found == 0:
        errors.append("No '#START' ... '#END' chart blocks were found.")

    return errors
