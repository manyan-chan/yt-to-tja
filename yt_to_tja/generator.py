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
)
from yt_to_tja.downloader import AUDIO_FILENAME
from yt_to_tja.utils import format_tja_offset, sanitize_tja_header_value

VALID_NOTE_CHARS = set("0123456789")
VALID_MEASURE_DIVISORS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)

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

# Dedicated Hard 16th-note cluster vocabulary (125-song Namco Hard: 97.5% same-color 16ths!)
# Hard teaches 16th-note speed via crisp single-color bursts; Oni introduces color-switching inside 16ths.
CLUSTER_VOCAB_HARD: Dict[int, Tuple[str, ...]] = {
    2: ("11", "22", "21"),
    3: ("111", "222"),
    4: ("1111", "2222"),
    5: ("11111", "22222"),
}

# Canonical alternating-hand Oni/Edit compound vocabularies calibrated to 11,356 official Oni clusters
CLUSTER_VOCAB_ARCADE: Dict[int, Tuple[str, ...]] = {
    2: ("12", "21", "11", "22"),
    3: ("111", "112", "221", "222", "121", "122", "211", "212"),
    4: ("1121", "2112", "1221", "2211", "1122", "2212", "2222", "1111"),
    5: (
        "11111",
        "11221",
        "11112",
        "22221",
        "22111",
        "22112",
        "12221",
        "22122",
        "11122",
        "21112",
        "11211",
        "22222",
        "11212",
        "22121",
        "12112",
        "12212",
        "12111",
        "22211",
        "12121",
        "21212",
    ),
    7: (
        "2211221",
        "2212221",
        "1122112",
        "2222111",
        "2222221",
        "1111112",
        "1111111",
        "1122111",
        "1112221",
        "1121221",
    ),
    8: (
        "11221122",
        "22112211",
        "11112222",
        "22221111",
        "11212212",
        "11122212",
        "12121212",
        "21212121",
    ),
    9: (
        "112211221",
        "221122112",
        "111222112",
        "222111221",
        "111122221",
        "222211112",
        "112211212",
        "221122121",
    ),
}

# Empirical log-prior playability bonuses calibrated to 125-song official Namco Oni distribution
PATTERN_FLOW_BONUS: Dict[str, float] = {
    # 2-note Oni: DK (30.2%) & KD (29.7%) > DD (20.6%) & KK (19.5%)
    "12": 0.26,
    "21": 0.26,
    "11": 0.20,
    "22": 0.19,
    # 3-note Oni: top 4 = 87.7% (DDD 27%, DDK 24%, KKD 22%, KKK 15%); DKD/DKK/KDD/KDK only 2.5-4.5%
    "111": 0.44,
    "112": 0.43,
    "221": 0.41,
    "222": 0.40,
    "121": 0.16,
    "122": 0.07,
    "211": 0.07,
    "212": 0.14,
    # 4-note Oni: DDKD (18.5%), KDDK (15.8%), DKKD (12.7%), KKDD (11.0%), DDKK (7.2%)
    "1121": 0.40,
    "2112": 0.38,
    "1221": 0.36,
    "2211": 0.35,
    "1122": 0.34,
    "2212": 0.32,
    "2222": 0.26,
    "1111": 0.25,
    # 5-note Oni: low surface-switch chunks (DDDDD, DDKKD, DDDDK, KKKKD, KKDDD, KKDDK, DKKKD)
    "11221": 0.48,
    "11111": 0.44,
    "11112": 0.44,
    "22221": 0.43,
    "22111": 0.42,
    "22112": 0.42,
    "12221": 0.40,
    "11122": 0.39,
    "21112": 0.38,
    "22122": 0.37,
    "11211": 0.36,
    "22222": 0.34,
    "11212": 0.34,
    "22121": 0.32,
    "12112": 0.36,
    "12212": 0.35,
    "12111": 0.34,
    "22211": 0.34,
    "12121": 0.30,
    "21212": 0.26,
    # 7-note Oni
    "2211221": 0.48,
    "2212221": 0.46,
    "1122112": 0.46,
    "2222111": 0.44,
    "2222221": 0.42,
    "1111112": 0.41,
    "1111111": 0.36,
    "1122111": 0.40,
    "1112221": 0.42,
    "1121221": 0.40,
    # 8-note Oni/Edit
    "11221122": 0.44,
    "22112211": 0.42,
    "11112222": 0.40,
    "22221111": 0.38,
    "11212212": 0.38,
    "11122212": 0.36,
    "12121212": 0.28,
    "21212121": 0.26,
    # 9-note Oni/Edit climax streams
    "112211221": 0.48,
    "221122112": 0.46,
    "111222112": 0.44,
    "222111221": 0.42,
    "111122221": 0.42,
    "222211112": 0.40,
    "112211212": 0.38,
    "221122121": 0.36,
}


# Empirical cluster-to-cluster flow-state bigrams from the 7 iconic Nijiiro classics
# (Saitama 2000, Natsumatsuri, Night of Knights, Angel Dream + Ura, Senbonzakura + Ura, Doppelganger, Swan Lake Ura)
ICONIC_CLUSTER_PAIR_BONUS: Dict[Tuple[str, str], float] = {
    ("112", "221"): 0.28,
    ("221", "112"): 0.28,
    ("111", "222"): 0.26,
    ("222", "111"): 0.26,
    ("121", "112"): 0.24,
    ("212", "121"): 0.22,
    ("112", "22112"): 0.28,
    ("22112", "111"): 0.26,
    ("11112", "221"): 0.24,
    ("22122", "12221"): 0.24,
    ("12111", "12112"): 0.22,
    ("22211", "22221"): 0.22,
    ("12121", "12121"): 0.22,
}


def _invert_colors(pattern: str) -> str:
    return pattern.translate(str.maketrans("1234", "2143"))


def _spectral_ka_score(
    step: GridStepFeature,
    centroid_threshold: float,
    bandwidth_threshold: float,
    hlr_threshold: float,
    use_groove_anchor: bool = True,
) -> float:
    """Return a bounded [-1.0, +1.0] timbre score: negative -> Don ('1'), positive -> Ka ('2').

    Bounded via tanh so audio timbre guides coloring musically without drowning out Taiko motif grammar.
    """
    raw = 0.0

    has_hpss_timbre = (step.kick_energy > 0.0) or (step.snare_energy > 0.0)
    if step.active_layer == "vocals":
        # Demucs Vocal Section: vocal upward pitch leaps + snare/hi-hat -> Ka; kick + grounded syllables -> Don!
        raw += float(np.clip(step.vocal_pitch_jump * 1.1, -0.9, 1.1))
        raw += float(np.clip((step.snare_energy - step.kick_energy) * 1.35, -1.4, 1.4))
        raw += float(np.clip((step.melody_brightness - 0.5) * 0.9, -0.5, 0.5))
        weight = 0.25
    elif has_hpss_timbre:
        # Pure Demucs Drums/Other OR HPSS: Kick -> Don, Snare/Rim/Hi-Hat + bright synth -> Ka
        raw += float(np.clip((step.snare_energy - step.kick_energy) * 1.9, -1.8, 1.8))
        raw += float(np.clip((step.melody_brightness - 0.5) * 1.2, -0.6, 0.6))
        weight = 0.40
    else:
        weight = 1.0
    if centroid_threshold > 0:
        c_ratio = step.spectral_centroid / centroid_threshold
        raw += weight * float(np.clip((c_ratio - 1.0) * 2.2, -1.5, 1.5))

    if hlr_threshold > 0:
        hlr_ratio = (step.high_low_ratio + 1e-6) / (hlr_threshold + 1e-6)
        raw += weight * float(np.clip(np.log2(hlr_ratio) * 0.65, -1.5, 1.5))

    if bandwidth_threshold > 0:
        b_ratio = step.spectral_bandwidth / bandwidth_threshold
        raw += weight * float(np.clip((b_ratio - 1.0) * 0.9, -0.5, 0.5))

    if use_groove_anchor:
        # Official Namco 4/4 beat-position law: Beat 1 strong Don (83-87%), Beat 3 Don (65-74%),
        # Beat 2 mild Ka, Beat 4 strongest Ka slot (62-63% on Hard/Oni, setting up next Beat-1 Don!).
        if step.step_index == 0:
            raw -= 0.48
        elif step.step_index == 8:
            raw -= 0.18
        elif step.step_index == 4:
            raw += 0.08
        elif step.step_index == 12:
            raw += 0.46

    # Smoothly bound strictly into [-1.0, +1.0]
    return float(np.tanh(raw / 1.65))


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
        return max(2, max_fair)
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
        extra_budget = 2 if preset.name in ("Easy", "Normal") else 1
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
        max_balloons = 3 if num_measures >= 64 else (2 if num_measures >= 32 else 1)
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
    target_rolls = max(1, min(6, int(round(num_measures / 22.0)) + 1)) if num_measures >= 20 else 1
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


def _viterbi_color_phrase(
    note_positions: Sequence[int],
    ka_scores: Sequence[float],
    steps: Sequence[GridStepFeature],
    preset: DifficultyPreset,
    bpm: float,
    gogo_measure_set: set[int],
) -> List[str]:
    """Viterbi / Dynamic Programming sequence optimizer tracking (color, same_run, alt_run, hand).

    Tracks BOTH monotone runs (`same_run`) AND single-note D-K-D-K ping-pong chains (`alt_run`):
      - Respects bounded [-1, +1] timbre preferences (Kick->Don, Snare/Rim->Ka).
      - Breaks repetitive 6+ note D-K-D-K-D-K ping-pong streaks into authentic Namco color blocks
        (e.g. 1010 2020, 2020 1110, 1020 2010) instead of endless alternating metronomes!
      - Rewards natural R<->L hand alternation on fast 16th notes and penalizes awkward high-BPM doubles.
    """
    m_notes = len(note_positions)
    if m_notes == 0:
        return []

    max_run = 8 if preset.name in ("Hard", "Oni", "Edit") else (8 if preset.name == "Normal" else 7)
    soft_run_limit = 3 if preset.name in ("Hard", "Oni", "Edit") else 4
    max_alt = 5  # Tracks consecutive single-note switches: 0..5 (5 = 6+ alternating notes -> hard wall!)
    fast_bpm_factor = float(np.clip((bpm - 110.0) / 70.0, 0.3, 1.5))

    # State index: (color in {0,1}, same_run in {1..max_run}, alt_run in {0..max_alt}, hand in {0,1})
    n_runs = max_run
    n_alts = max_alt + 1
    num_states = 2 * n_runs * n_alts * 2

    def _sid(c: int, r: int, a: int, h: int) -> int:
        return (((c * n_runs + (r - 1)) * n_alts + a) * 2) + h

    def _decode(sid: int) -> Tuple[int, int, int, int]:
        h = sid % 2
        tmp = sid // 2
        a = tmp % n_alts
        tmp //= n_alts
        r = (tmp % n_runs) + 1
        c = tmp // n_runs
        return c, r, a, h

    dp = np.full((m_notes, num_states), -1e9, dtype=np.float64)
    back = np.zeros((m_notes, num_states), dtype=np.int32)

    # Initial note prefers dominant Right hand (0) and matches timbre
    idx0 = note_positions[0]
    sc0 = ka_scores[idx0]
    for c in (0, 1):
        emit = sc0 if c == 1 else -sc0
        dp[0, _sid(c, 1, 0, 0)] = emit + 0.15  # Right hand lead bonus
        dp[0, _sid(c, 1, 0, 1)] = emit

    for k in range(1, m_notes):
        prev_idx = note_positions[k - 1]
        cur_idx = note_positions[k]
        gap = cur_idx - prev_idx
        sc = ka_scores[cur_idx]
        cur_step = steps[cur_idx]
        in_gogo = cur_step.measure_index in gogo_measure_set

        # Precompute timbre emission for Don (0) and Ka (1)
        emit_vals = (-sc * 1.15, sc * 1.15)
        is_strong_beat = cur_step.step_index in (0, 8)

        for prev_sid in range(num_states):
            prev_val = dp[k - 1, prev_sid]
            if prev_val <= -1e8:
                continue
            pc, pr, pa, ph = _decode(prev_sid)

            for nc in (0, 1):
                if nc == pc:
                    nr = min(max_run, pr + 1)
                    na = 0
                else:
                    nr = 1
                    # Increment ping-pong counter when switching out of a 1-note color (D-K-D-K...)
                    na = min(max_alt, pa + 1) if pr == 1 else 1

                # Monotone run penalty
                run_pen = 0.0
                if nr > soft_run_limit:
                    step_pen = 0.34 if preset.name in ("Hard", "Oni", "Edit") else 0.18
                    if in_gogo and preset.name in ("Hard", "Oni", "Edit"):
                        step_pen *= 1.35
                    run_pen = -step_pen * (nr - soft_run_limit)
                    if nr >= max_run and preset.name in ("Easy", "Normal"):
                        run_pen -= 0.45

                # Anti-ping-pong penalty: prevent repetitive 6+ note D-K-D-K-D-K chains across ALL courses!
                alt_pen = 0.0
                if na >= 3:
                    if preset.name in ("Hard", "Oni", "Edit"):
                        if na == 3:
                            alt_pen = -0.26
                        elif na == 4:
                            alt_pen = -0.88
                        else:
                            alt_pen = -2.40
                    else:
                        if na == 3:
                            alt_pen = -0.50
                        elif na == 4:
                            alt_pen = -1.35
                        else:
                            alt_pen = -2.60

                # Color-switch flow bonus/penalty depending on gap
                switch_adj = 0.0
                if nc != pc:
                    if gap == 1:
                        # Clean color transitions after a 2-hit chunk (112, 221, 1122); avoid rapid 1-note 16th jitter
                        switch_adj = 0.10 if pr >= 2 else -0.08
                    elif gap == 2:
                        if preset.name in ("Oni", "Edit"):
                            # Lively 8th-note groove (~55-65% switch rate) without relentless ping-pong!
                            switch_adj = 0.18 if pr >= 2 else (0.04 if is_strong_beat else -0.04)
                        elif preset.name == "Hard":
                            # Prefer bold 2-beat color blocks (20201110, 1010 2020) over D-K-D-K ping-pong
                            switch_adj = -0.10 if pr == 1 else (0.18 if is_strong_beat else 0.14)
                        elif preset.name == "Normal":
                            # Block D-K-D-K ping-pong chains on Normal; reward clean switch at half-bar / after grouped bursts
                            switch_adj = -0.26 if pr == 1 else (0.24 if is_strong_beat else 0.16)
                        else:
                            switch_adj = -0.06
                    elif gap == 4 and preset.name == "Normal":
                        switch_adj = 0.16 if is_strong_beat else -0.14
                    elif gap == 4 and preset.name in ("Hard", "Oni", "Edit"):
                        switch_adj = 0.12 if is_strong_beat else -0.04
                    elif preset.name == "Easy":
                        switch_adj = -0.10
                else:
                    if gap == 1 and pr in (1, 2):
                        switch_adj = 0.14 if pr == 1 else 0.06
                    elif gap == 2 and preset.name == "Hard" and pr == 1:
                        # Crisp 2-beat same-color blocks (1010 -> 2020) on Hard
                        switch_adj = 0.16
                    elif gap == 2 and preset.name in ("Oni", "Edit") and pr == 1:
                        # Natural 2-note 8th color blocks (1010 / 2020) mixed with switches on Oni
                        switch_adj = 0.08
                    elif gap == 2 and preset.name == "Normal" and pr in (1, 2):
                        switch_adj = 0.22
                    elif gap == 4 and preset.name == "Normal" and not is_strong_beat and pr <= 3:
                        switch_adj = 0.18
                    elif gap >= 4 and preset.name == "Easy" and pr <= 3:
                        switch_adj = 0.06

                for nh in (0, 1):
                    # Hand alternation physics
                    hand_adj = 0.0
                    if gap == 1:
                        hand_adj = 0.32 if nh != ph else (-0.85 * fast_bpm_factor)
                    elif gap == 2:
                        if nh != ph:
                            hand_adj = 0.12
                        elif nh == 0 and is_strong_beat:
                            hand_adj = 0.05
                        else:
                            hand_adj = -0.12 * fast_bpm_factor
                    else:
                        hand_adj = 0.08 if (nh == 0 and is_strong_beat) else 0.0

                    cand_val = prev_val + emit_vals[nc] + run_pen + alt_pen + switch_adj + hand_adj
                    nsid = _sid(nc, nr, na, nh)
                    if cand_val > dp[k, nsid]:
                        dp[k, nsid] = cand_val
                        back[k, nsid] = prev_sid

    best_sid = int(np.argmax(dp[m_notes - 1]))
    colors = ["1"] * m_notes
    cur_sid = best_sid
    for k in range(m_notes - 1, -1, -1):
        c, _, _, _ = _decode(cur_sid)
        colors[k] = "2" if c == 1 else "1"
        cur_sid = int(back[k, cur_sid])
    return colors


def _pick_best_cluster_motif(
    ka_scores: Sequence[float],
    vocab: Tuple[str, ...],
    prefer_compound: bool,
    prev_cluster_pat: Optional[str],
    prev_note_color: Optional[str] = None,
    prefer_same_color_triplets: bool = False,
    next_note_color: Optional[str] = None,
    prev_any_cluster_pat: Optional[str] = None,
) -> str:
    """Select the canonical Taiko motif balancing [-1, +1] timbre, entry/exit boundary contrast, and iconic pair synergy.

    Grounded in 125-song official Namco empirical grammar + 7 iconic Nijiiro flow-state classics:
      - Never penalizes 3-note (111/222) or 5-note (11111) same-color clusters when contrasting with neighbors.
      - Enforces BOTH entry-color contrast (`prev_note_color != pat[0]`) AND exit-color contrast
        (`pat[-1] != next_note_color`, matching Namco's 75.7% DDK->D and 69.3% KKD->K flow!).
      - Rewards iconic cluster-to-cluster hand-switching pairs (112<->221, 111<->222, 121->112, 112->22112).
      - On Hard & Normal (`prefer_same_color_triplets=True`), strongly favors crisp single-color bursts.
    """
    best_pat = vocab[0]
    best_val = -1e9
    inverted_prev = _invert_colors(prev_cluster_pat) if prev_cluster_pat else None

    for pat in vocab:
        val = PATTERN_FLOW_BONUS.get(pat, 0.0)
        if prev_any_cluster_pat:
            val += ICONIC_CLUSTER_PAIR_BONUS.get((prev_any_cluster_pat, pat), 0.0)
        is_monotone = len(set(pat)) == 1
        if len(pat) >= 7 and prefer_compound:
            val += -0.14 if is_monotone else 0.18
        elif len(pat) in (4, 5) and prefer_compound:
            # 125-song Namco Oni: DDDDD is #1 on 5-note clusters (11.7%); only mildly boost mixed compounds
            val += 0.06 if not is_monotone else 0.0
        elif len(pat) in (2, 3):
            if prefer_same_color_triplets and is_monotone:
                val += 0.36
            elif prefer_compound and not is_monotone and len(pat) == 3:
                val += 0.04

        # Strongly reward symmetrical call-and-response pairs within the same phrase (111 -> 222, 112 -> 221)
        if inverted_prev and pat == inverted_prev:
            val += 0.32
        # Mildly discourage repeating the exact same color pattern back-to-back unless audio demands it
        if prev_cluster_pat and pat == prev_cluster_pat and len(pat) >= 3:
            val -= 0.14

        # Entry-color boundary contrast: e.g. 20 -> 111, 10 -> 222, 10 -> 221!
        if prev_note_color in ("1", "2"):
            if pat[0] != prev_note_color:
                val += 0.24 if (len(pat) == 3 and is_monotone) else 0.18
            elif is_monotone:
                val -= 0.42
            elif len(pat) >= 2 and pat[0] == prev_note_color and pat[1] == prev_note_color:
                val -= 0.12

        # Exit-color boundary contrast (Namco law: 75.7% DDK->D, 69.3% KKD->K, 55-57% DDD->K / KKK->D!)
        if next_note_color in ("1", "2"):
            if pat[-1] != next_note_color:
                val += 0.26 if len(pat) == 3 else 0.18
            else:
                val -= 0.22 if len(pat) == 3 else 0.14
                if is_monotone and prev_note_color == pat[0]:
                    val -= 0.18

        for ch, sc in zip(pat, ka_scores):
            val += 0.72 * (sc if ch == "2" else -sc)
        if val > best_val:
            best_val = val
            best_pat = pat
    return best_pat


def _optimize_colors_viterbi_and_motifs(
    grid: List[str],
    ka_scores: List[float],
    steps: List[GridStepFeature],
    preset: DifficultyPreset,
    bpm: float,
    chart_style: str,
    gogo_measure_set: set[int],
) -> int:
    """Color all regular notes ('1'/'2') via Viterbi DP + canonical 16th-note compound motifs.

    Returns the count of multi-note 16th-note (or 8th-note on Normal) clusters sculpted.
    """
    if chart_style == "Strict Spectral":
        return 0

    n = len(grid)

    # 1. Run Viterbi DP per contiguous phrase (split at drumrolls/balloons/kusudama or multi-bar rests;
    #    use 32 steps on Easy so sparse Beat-1 bars don't reset the monotone run counter!)
    phrase_split_gap = 32 if preset.name == "Easy" else 16
    phrase_notes: List[int] = []
    last_note_idx = -100
    for idx in range(n):
        ch = grid[idx]
        if ch in ("5", "6", "7", "8", "9"):
            if phrase_notes:
                cols = _viterbi_color_phrase(phrase_notes, ka_scores, steps, preset, bpm, gogo_measure_set)
                for p_i, c in zip(phrase_notes, cols):
                    grid[p_i] = c
                phrase_notes = []
            continue
        if ch in ("1", "2"):
            if phrase_notes and (idx - last_note_idx) >= phrase_split_gap:
                cols = _viterbi_color_phrase(phrase_notes, ka_scores, steps, preset, bpm, gogo_measure_set)
                for p_i, c in zip(phrase_notes, cols):
                    grid[p_i] = c
                phrase_notes = []
            phrase_notes.append(idx)
            last_note_idx = idx

    if phrase_notes:
        cols = _viterbi_color_phrase(phrase_notes, ka_scores, steps, preset, bpm, gogo_measure_set)
        for p_i, c in zip(phrase_notes, cols):
            grid[p_i] = c

    # 2. Snap contiguous 16th-note clusters (Hard / Oni / Edit) onto authentic Namco motifs:
    #    - Hard uses CLUSTER_VOCAB_HARD (97.5% same-color 16ths: 111/222, 11/22, 11111/22222)
    #    - Oni/Edit use CLUSTER_VOCAB_ARCADE (2/3/4/5/7/8/9-note compounds) with entry & exit color contrast!
    cluster_count = 0
    if preset.name in ("Hard", "Oni", "Edit"):
        vocab_map = CLUSTER_VOCAB_HARD if preset.name == "Hard" else CLUSTER_VOCAB_ARCADE
        visited = [False] * n
        cluster_member = [False] * n
        prev_pat_by_len: Dict[int, str] = {}
        prev_any_pat: Optional[str] = None
        last_cluster_end_idx = -100
        cluster_runs: List[List[int]] = []

        # First locate all contiguous 16th-note runs so exit-landing reinforcement knows standalone notes
        i = 0
        while i < n:
            if visited[i] or grid[i] not in ("1", "2"):
                i += 1
                continue
            run = [i]
            visited[i] = True
            cur = i
            while cur + 1 < n and grid[cur + 1] in ("1", "2"):
                cur += 1
                run.append(cur)
                visited[cur] = True
            if len(run) >= 2:
                cluster_runs.append(run)
                for r_idx in run:
                    cluster_member[r_idx] = True
            i = cur + 1

        for run in cluster_runs:
            run_len = len(run)
            if (run[0] - last_cluster_end_idx) > 16:
                prev_pat_by_len.clear()
                prev_any_pat = None
            near_prev_pat = prev_any_pat if (run[0] - last_cluster_end_idx) <= 5 else None

            cluster_count += 1
            offset = 0
            while offset < run_len:
                rem = run_len - offset
                if rem in vocab_map:
                    chunk_len = rem
                elif rem > 9:
                    chunk_len = 5 if (rem - 5) in vocab_map else 4
                elif rem == 6:
                    chunk_len = 3
                else:
                    chunk_len = min(rem, max(vocab_map.keys()))

                chunk_indices = run[offset : offset + chunk_len]
                if chunk_len in vocab_map:
                    first_idx = chunk_indices[0]
                    last_idx = chunk_indices[-1]
                    prev_note_col: Optional[str] = None
                    for back_off in (1, 2):
                        p_i = first_idx - back_off
                        if p_i >= 0 and grid[p_i] in ("1", "2"):
                            prev_note_col = grid[p_i]
                            break

                    next_note_col: Optional[str] = None
                    for fwd_off in (1, 2):
                        n_i = last_idx + fwd_off
                        if n_i < n and grid[n_i] in ("1", "2"):
                            next_note_col = grid[n_i]
                            break

                    chunk_scores = [ka_scores[idx] for idx in chunk_indices]
                    if preset.name == "Hard" and chunk_len == 2:
                        chunk_vocab: Tuple[str, ...] = ("11", "22")
                    else:
                        chunk_vocab = vocab_map[chunk_len]
                    pattern = _pick_best_cluster_motif(
                        chunk_scores,
                        chunk_vocab,
                        prefer_compound=(preset.name in ("Oni", "Edit")),
                        prev_cluster_pat=prev_pat_by_len.get(chunk_len),
                        prev_note_color=prev_note_col,
                        prefer_same_color_triplets=(preset.name == "Hard"),
                        next_note_color=next_note_col,
                        prev_any_cluster_pat=near_prev_pat if preset.name in ("Oni", "Edit") else None,
                    )
                    prev_pat_by_len[chunk_len] = pattern
                    prev_any_pat = pattern
                    near_prev_pat = pattern
                    for idx, ch in zip(chunk_indices, pattern):
                        grid[idx] = ch

                    # Reinforce authentic Namco exit landing after 3-note compound clusters (DDK->D, KKD->K)
                    if preset.name in ("Oni", "Edit") and chunk_len == 3 and pattern in ("112", "221"):
                        land_idx = last_idx + 2
                        if (
                            land_idx < n
                            and grid[land_idx] in ("1", "2")
                            and not cluster_member[land_idx]
                            and abs(ka_scores[land_idx]) < 0.65
                        ):
                            grid[land_idx] = "1" if pattern == "112" else "2"
                offset += chunk_len
            last_cluster_end_idx = run[-1]
    elif preset.name == "Normal":
        # Snap 2-, 3-, and 4-note 8th-note bursts on Normal to authentic Namco same-color blocks
        # (125-song Namco Normal: 90.5% DD/KK on 2-note, 86.8% DDD/KKK + 7.8% DDK on 3-note!)
        normal_eighth_vocab: Dict[int, Tuple[str, ...]] = {
            2: ("11", "22", "12"),
            3: ("111", "222", "112"),
            4: ("1111", "2222", "1122", "2211"),
        }
        prev_pat_by_len_n: Dict[int, str] = {}
        prev_burst_col_n: Optional[str] = None
        consec_don_bursts = 0
        last_cluster_end_n = -100
        i = 0
        while i < n:
            if grid[i] in ("1", "2") and i + 2 < n and grid[i + 1] == "0" and grid[i + 2] in ("1", "2"):
                run = [i]
                cur = i
                while cur + 2 < n and grid[cur + 1] == "0" and grid[cur + 2] in ("1", "2"):
                    cur += 2
                    run.append(cur)
                cluster_count += 1
                run_len = len(run)
                if run_len >= 2:
                    if (run[0] - last_cluster_end_n) > 16:
                        prev_pat_by_len_n.clear()
                        prev_burst_col_n = None
                        consec_don_bursts = 0
                    offset = 0
                    while offset < run_len:
                        rem = run_len - offset
                        chunk_len = 4 if rem == 4 else (3 if rem >= 3 else 2)
                        chunk_indices = run[offset : offset + chunk_len]
                        if chunk_len in normal_eighth_vocab:
                            first_idx = chunk_indices[0]
                            last_idx = chunk_indices[-1]
                            prev_note_col_n: Optional[str] = None
                            for back_off in (2, 4, 6):
                                p_i = first_idx - back_off
                                if p_i >= 0 and grid[p_i] in ("1", "2"):
                                    prev_note_col_n = grid[p_i]
                                    break
                            if prev_note_col_n is None and consec_don_bursts >= 2:
                                prev_note_col_n = prev_burst_col_n
                            next_note_col_n: Optional[str] = None
                            for fwd_off in (2, 4):
                                n_i = last_idx + fwd_off
                                if n_i < n and grid[n_i] in ("1", "2"):
                                    next_note_col_n = grid[n_i]
                                    break
                            # Prevent 3+ consecutive all-Don bursts on Normal so choruses breathe Red <-> Blue!
                            chunk_scores = [
                                (ka_scores[idx] + (0.28 if consec_don_bursts >= 2 else 0.0))
                                for idx in chunk_indices
                            ]
                            pattern = _pick_best_cluster_motif(
                                chunk_scores,
                                normal_eighth_vocab[chunk_len],
                                prefer_compound=False,
                                prev_cluster_pat=prev_pat_by_len_n.get(chunk_len),
                                prev_note_color=prev_note_col_n,
                                prefer_same_color_triplets=True,
                                next_note_color=next_note_col_n,
                            )
                            prev_pat_by_len_n[chunk_len] = pattern
                            prev_burst_col_n = pattern[-1]
                            if set(pattern) == {"1"}:
                                consec_don_bursts += 1
                            else:
                                consec_don_bursts = 0
                            for idx, ch in zip(chunk_indices, pattern):
                                grid[idx] = ch
                        offset += chunk_len
                    last_cluster_end_n = run[-1]
                i = cur + 1
                continue
            i += 1

    # 3. Post-cluster surgical Anti-Ping-Pong guard:
    #    Catches any remaining long D-K-D-K chain formed where a snapped 16th-cluster motif stitches
    #    onto a Viterbi alternating tail (breaks one low-confidence non-cluster note without disturbing clusters!).
    alt_cap_map = {"Easy": 5, "Normal": 5, "Hard": 6, "Oni": 7, "Edit": 8}
    alt_cap = alt_cap_map.get(preset.name, 7)
    is_in_16th = [False] * n
    for idx in range(n):
        if grid[idx] in ("1", "2"):
            if (idx > 0 and grid[idx - 1] in ("1", "2")) or (idx + 1 < n and grid[idx + 1] in ("1", "2")):
                is_in_16th[idx] = True

    play_idxs = [idx for idx in range(n) if grid[idx] in ("1", "2")]
    if len(play_idxs) > alt_cap:
        run_idxs = [play_idxs[0]]
        for k_p in range(1, len(play_idxs)):
            prev_i = play_idxs[k_p - 1]
            cur_i = play_idxs[k_p]
            gap_steps = cur_i - prev_i
            has_roll_between = any(grid[x] in "56789" for x in range(prev_i + 1, cur_i))
            if not has_roll_between and gap_steps <= 4 and grid[cur_i] != grid[prev_i]:
                run_idxs.append(cur_i)
                if len(run_idxs) > alt_cap:
                    # Pick the best breakable interior note (prefer non-16th-cluster, non-Beat-1, lowest |ka_score|)
                    cands = [
                        r_i for r_i in run_idxs[1:-1] if (not is_in_16th[r_i]) and (steps[r_i].step_index != 0)
                    ]
                    if not cands:
                        cands = [r_i for r_i in run_idxs[1:-1] if not is_in_16th[r_i]]
                    if not cands:
                        cands = run_idxs[1:-1]
                    if cands:
                        flip_i = min(cands, key=lambda r_i: abs(ka_scores[r_i]))
                        grid[flip_i] = "2" if grid[flip_i] == "1" else "1"
                        # Reset run from the flipped note onward
                        pos_f = run_idxs.index(flip_i)
                        run_idxs = run_idxs[pos_f:]
            else:
                run_idxs = [cur_i]

    return cluster_count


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
) -> str:
    """Select the highest-scoring official Namco 8-step half-measure rhythmic template with freshness variety."""
    best_mask = "00000000"
    best_score = -1e9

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
                score -= 0.26
            if len(recent_masks) >= 2 and recent_masks[-2] == mask and recent_masks[-1] == mask:
                score -= 0.36
            # Reward authentic 2-bar call-and-response echo (4 halves = 2 measures ago!)
            if len(recent_masks) >= 4 and recent_masks[-4] == mask and recent_masks[-1] != mask:
                score += 0.12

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
        # while NEVER collapsing bars 1/2/3 inside a phrase into cookie-cutter clones!
        group_anchor: Dict[int, int] = {}
        group_clone_counts: Dict[int, int] = {}
        for m in range(num_measures):
            if has_roll[m] or masks[m] == "0" * subdivisions:
                continue
            ref: Optional[int] = None
            sim_val = 0.0
            chosen_gid: Optional[int] = None

            if has_groups and group_ids[m] >= 0:
                gid = group_ids[m]
                if gid in group_anchor:
                    cand_ref = group_anchor[gid]
                    if (
                        (m - cand_ref) >= 4
                        and group_clone_counts.get(gid, 0) < 16
                        and not has_roll[cand_ref]
                        and masks[cand_ref] != "0" * subdivisions
                        and (m in gogo_measure_set) == (cand_ref in gogo_measure_set)
                    ):
                        ref = cand_ref
                        sim_val = max(0.88, sim_scores[m] if has_sims else 0.88)
                        chosen_gid = gid
                else:
                    group_anchor[gid] = m

            if ref is None and has_sims and sim_refs[m] is not None and sim_scores[m] >= 0.88:
                cand_ref = sim_refs[m]
                if (
                    cand_ref is not None
                    and 0 <= cand_ref <= m - 4
                    and not has_roll[cand_ref]
                    and masks[cand_ref] != "0" * subdivisions
                    and (m in gogo_measure_set) == (cand_ref in gogo_measure_set)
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
        quarter_only_masks = ("10001000", "10000000", "00001000")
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

            # Strongly penalize repeating pure quarter-note pulses (>1 half in a row) so metronomes can't loop
            if mask in quarter_only_masks and recent_q_streak >= 1:
                score -= 0.28 * recent_q_streak
                if mask == "10001000" and recent_q_streak >= 2:
                    score -= 0.35

            # Anti-staleness freshness across recent 4 halves
            if recent_halves and mask != "00000000":
                recent_hits = sum(1 for rm in recent_halves[-4:] if rm == mask)
                if recent_hits >= 1:
                    score -= 0.22 * recent_hits
                if recent_halves[-1] == mask:
                    score -= 0.14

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
        return _enforce_hard_anti_metronome(merged)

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


def _calibrate_don_bias(
    raw_scores: Sequence[float],
    active_indices: Sequence[int],
    target_don_ratio: float,
) -> float:
    """Compute a small scalar shift so Don ('1') vs Ka ('2') matches the difficulty's official Namco ratio."""
    if len(active_indices) < 8:
        return 0.0
    vals = np.array([raw_scores[i] for i in active_indices], dtype=np.float64)
    quantile_pct = float(np.clip(target_don_ratio * 100.0, 42.0, 86.0))
    return float(np.clip(np.percentile(vals, quantile_pct), -0.65, 0.65))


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

    # 3. Viterbi DP + canonical 16th-note compound motifs (NO destructive post-hoc pass!)
    dom_bpm = _dominant_bpm(analysis)
    cluster_count = _optimize_colors_viterbi_and_motifs(
        grid, ka_scores, steps, preset, dom_bpm, style, gogo_measure_set
    )

    # 4. Phrase Group Color Coherence (full 8/16-bar Chorus 1 <-> Chorus 2) & 2-Bar Mirror Symmetry!
    if use_fun_sculpting and subdivisions == 16:
        group_ids = analysis.phrase_group_ids
        sim_refs = analysis.measure_similar_ref
        sim_scores = analysis.measure_similar_score
        has_groups = len(group_ids) == num_measures
        has_sims = len(sim_refs) == num_measures and len(sim_scores) == num_measures

        group_anchor: Dict[int, int] = {}
        group_clone_counts: Dict[int, int] = {}
        for m in range(num_measures):
            m_start = m * subdivisions
            m_slice = grid[m_start : m_start + subdivisions]
            if any(c in "56789" for c in m_slice) or not any(c in ("1", "2") for c in m_slice):
                continue

            ref: Optional[int] = None
            chosen_gid: Optional[int] = None
            if has_groups and group_ids[m] >= 0:
                gid = group_ids[m]
                if gid in group_anchor:
                    if group_clone_counts.get(gid, 0) < 16:
                        ref = group_anchor[gid]
                        chosen_gid = gid
                else:
                    group_anchor[gid] = m
            elif has_sims and sim_refs[m] is not None and sim_scores[m] >= 0.88:
                ref = sim_refs[m]

            if ref is None or ref < 0 or (m - ref) < 4 or m % 4 == 3:
                # Iconic Go-Go 2-Bar & 4-Bar "Hook-and-Twist" Color+Rhythm Locking
                # (Angel Dream, Night of Knights, Saitama 2000, Senbonzakura Ura signature flow-state groove!)
                if (
                    preset.name in ("Hard", "Oni", "Edit")
                    and (m in gogo_measure_set)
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
            if (m in gogo_measure_set) != (ref in gogo_measure_set):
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
            should_invert = would_triple or (
                (m - ref == 4) and (preset.name in ("Hard", "Oni", "Edit")) and abs(cur_mean_ka - ref_mean_ka) > 0.25
            )
            for s in range(subdivisions):
                ch = r_slice[s]
                if ch in ("1", "2"):
                    grid[m_start + s] = ("2" if ch == "1" else "1") if should_invert else ch
            if chosen_gid is not None:
                group_clone_counts[chosen_gid] = group_clone_counts.get(chosen_gid, 0) + 1

    # 5. Upgrade Big Notes ('3'/'4') with authentic Namco musical isolation & budget caps:
    #    - 2/3/4-note SAME-COLOR climax runs (BB, BBB, BBBB, KK, KKK, KKKK) on phrase turnarounds / pre-Go-Go
    #    - Syncopated 8th off-beat accents ONLY when followed by genuine >=1.0-beat breathing space (NEVER inside 10201020!)
    #    - Strict per-course Big-Note budget cap (~13% Easy, ~10% Normal, ~7% Hard, ~5% Oni, ~3.5% Edit) + 1-bar cooldown!
    big_landmarks_out: set[int] = set()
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

        # 5a. Namco phrase-climax same-color 2/3/4-note Big Note runs (33, 333, 3333, 44, 444, 4444)
        if use_fun_sculpting and subdivisions == 16 and config.big_note_sensitivity >= 0.25:
            min_climax_e = 0.42 if preset.name in ("Normal", "Oni") else 0.55
            for m in range(num_measures):
                m_start = m * subdivisions
                m_slice = grid[m_start : m_start + subdivisions]
                if any(c in "56789" for c in m_slice):
                    continue
                m_energy = analysis.measure_energies[m] if m < len(analysis.measure_energies) else 0.5
                is_pre_gogo = (m + 1) in gogo_start_measures
                is_gogo_climax = (m in gogo_measure_set and (m % 4 == 3 or m in gogo_end_measures))
                is_phrase_turn = (m % 8 == 7) or (preset.name in ("Normal", "Oni") and m % 4 == 3 and m_energy >= 0.55)
                if not (is_pre_gogo or is_gogo_climax or is_phrase_turn):
                    continue
                if m_energy < min_climax_e:
                    continue

                q_isolated: List[int] = []
                for s in (0, 4, 8, 12):
                    idx = m_start + s
                    if grid[idx] in ("1", "2") and _has_big_clearance(idx, require_full_beat_after=True):
                        q_isolated.append(idx)

                first_three_q = [idx for idx in q_isolated if steps[idx].step_index in (0, 4, 8)]
                second_half_q = [idx for idx in q_isolated if steps[idx].step_index in (8, 12)]
                first_half_q = [idx for idx in q_isolated if steps[idx].step_index in (0, 4)]
                has_8th_h1 = any(grid[m_start + s] in ("1", "2") for s in (2, 6))
                has_8th_h2 = any(grid[m_start + s] in ("1", "2") for s in (10, 14))
                upgrade_targets: List[int] = []
                if len(q_isolated) == 4 and not has_8th_h1 and not has_8th_h2:
                    upgrade_targets = q_isolated
                elif len(first_three_q) == 3 and not has_8th_h1 and grid[m_start + 10] == "0":
                    upgrade_targets = first_three_q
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

        # Select highest-priority Big Notes respecting 16-step (1-bar) cooldown and empirical budget cap
        candidates_5b.sort(reverse=True)
        chosen_bigs = set(existing_bigs)
        single_added = 0
        # Reserve room for top standalone accents even if climax runs used part of max_big_budget
        single_budget = max(2, max_big_budget - len(existing_bigs))
        cooldown_steps = 16 if preset.name in ("Hard", "Oni", "Edit") else 12
        for prio, idx in candidates_5b:
            is_entry = steps[idx].measure_index in gogo_start_measures and steps[idx].step_index == 0
            if single_added >= single_budget and not is_entry:
                break
            if any(abs(idx - eb) < cooldown_steps for eb in chosen_bigs):
                continue
            grid[idx] = "3" if grid[idx] == "1" else "4"
            chosen_bigs.add(idx)
            big_landmarks_out.add(idx)
            single_added += 1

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

    # 6b. Official Namco Finale Grammar (66%-82% end on Big Note '3'/'4' or Roll/Balloon '8')!
    if use_fun_sculpting and config.big_note_sensitivity > 0.01 and last_nonempty >= 0:
        final_body = list(raw_measures[last_nonempty][:-1])
        for pos in range(len(final_body) - 1, -1, -1):
            ch = final_body[pos]
            if ch != "0":
                if ch == "1":
                    final_body[pos] = "3"
                    raw_measures[last_nonempty] = "".join(final_body) + ","
                elif ch == "2":
                    final_body[pos] = "4"
                    raw_measures[last_nonempty] = "".join(final_body) + ","
                break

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

    all_stats: List[CourseStats] = []
    for idx, diff_name in enumerate(ordered_difficulties):
        preset = DEFAULT_DIFFICULTY_PRESETS[diff_name]
        chart_lines, stats, final_balloons = assembled_by_course[diff_name]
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


def validate_tja(tja_content: str) -> List[str]:
    """Validate a .tja document against OpenTaiko / TJAPlayer3 syntax rules."""
    errors: List[str] = []
    lines = tja_content.splitlines()

    required_headers = ("TITLE", "SUBTITLE", "BPM", "WAVE", "OFFSET", "DEMOSTART")
    seen_headers: Dict[str, str] = {}

    in_chart = False
    current_course: Optional[str] = None
    current_balloon_header: Optional[str] = None
    in_roll = False
    in_gogo = False
    courses_found = 0
    course_measure_count = 0
    course_balloon_notes = 0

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
                course_balloon_notes = 0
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
                    current_balloon_header = None
                elif key == "BALLOON":
                    current_balloon_header = val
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
                # Verify BALLOON: header entry count matches exact number of '7' balloon notes in this course
                balloon_entries: List[int] = []
                if current_balloon_header:
                    for tok in current_balloon_header.split(","):
                        tok = tok.strip()
                        if not tok:
                            continue
                        try:
                            val_int = int(tok)
                            if val_int <= 0:
                                errors.append(
                                    f"Line {line_no}: Course '{current_course}' has non-positive BALLOON count {tok!r}."
                                )
                            balloon_entries.append(val_int)
                        except ValueError:
                            errors.append(
                                f"Line {line_no}: Course '{current_course}' has non-integer BALLOON entry {tok!r}."
                            )
                if len(balloon_entries) != course_balloon_notes:
                    errors.append(
                        f"Line {line_no}: Course '{current_course}' BALLOON header lists {len(balloon_entries)} "
                        f"count(s) but chart contains {course_balloon_notes} balloon note(s) ('7')."
                    )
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

            if line.startswith("#BPMCHANGE"):
                parts = line.split(None, 1)
                if len(parts) != 2:
                    errors.append(f"Line {line_no}: '#BPMCHANGE' missing numeric BPM value: {line!r}")
                else:
                    try:
                        if float(parts[1]) <= 0:
                            errors.append(f"Line {line_no}: '#BPMCHANGE' must be > 0: {line!r}")
                    except ValueError:
                        errors.append(f"Line {line_no}: Non-numeric '#BPMCHANGE' value: {line!r}")
                continue

            if line.startswith("#SCROLL"):
                parts = line.split(None, 1)
                if len(parts) != 2:
                    errors.append(f"Line {line_no}: '#SCROLL' missing numeric multiplier: {line!r}")
                else:
                    try:
                        if float(parts[1].split()[0]) <= 0:
                            errors.append(f"Line {line_no}: '#SCROLL' must be > 0: {line!r}")
                    except ValueError:
                        errors.append(f"Line {line_no}: Non-numeric '#SCROLL' value: {line!r}")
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
                if ch in ("5", "6", "7", "9"):
                    if in_roll:
                        errors.append(f"Line {line_no}: Nested roll/balloon start {ch!r} before previous '8'.")
                    in_roll = True
                    if ch in ("7", "9"):
                        course_balloon_notes += 1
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
