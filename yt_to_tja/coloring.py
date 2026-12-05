"""Spectral timbre scoring, canonical cluster motifs, and Viterbi Don/Ka coloring."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from yt_to_tja.config import ChartConfig, DifficultyPreset, GridStepFeature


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
