"""Step 2: High-precision audio analysis — zero-drift BPM + #BPMCHANGE drift correction, downbeat alignment, HPSS timbre (kick/snare/melody), multi-chorus Go-Go detection, and phrase similarity."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d

from yt_to_tja.config import AnalysisResult, ChartConfig, GridStepFeature
from yt_to_tja.stems import separate_stems_demucs
from yt_to_tja.utils import calculate_tja_offset

ProgressCallback = Callable[[float, str], None]

ANALYSIS_SR = 22050
HOP_LENGTH = 256
N_FFT = 1024
# Compensate for STFT frame-center + onset peak latency (~35ms after transient attack start)
ONSET_LATENCY_COMP_SEC = 0.035


def _vectorized_bpm_phase_score(
    env_smooth: np.ndarray,
    frame_times: np.ndarray,
    total_dur: float,
    bpm: float,
    num_phases: int = 64,
) -> Tuple[float, float, float, float, float]:
    """Evaluate a candidate BPM across `num_phases` phases in parallel.

    Returns (best_score, best_phi, beat_mean, half_mean, alt_balance).
    """
    beat_dur = 60.0 / bpm
    n_beats = int(total_dur / beat_dur)
    if n_beats < 4:
        return 0.0, 0.0, 0.0, 0.0, 1.0

    beat_indices = np.arange(n_beats, dtype=np.float64)
    phis = np.linspace(0.0, beat_dur, num_phases, endpoint=False)

    bt = phis[:, None] + beat_indices[None, :] * beat_dur
    valid_mask = bt < total_dur

    b_vals = np.interp(bt, frame_times, env_smooth, left=0.0, right=0.0) * valid_mask
    h_vals = np.interp(bt + 0.5 * beat_dur, frame_times, env_smooth, left=0.0, right=0.0) * valid_mask
    q1_vals = np.interp(bt + 0.25 * beat_dur, frame_times, env_smooth, left=0.0, right=0.0) * valid_mask
    q3_vals = np.interp(bt + 0.75 * beat_dur, frame_times, env_smooth, left=0.0, right=0.0) * valid_mask

    counts = np.maximum(1.0, np.sum(valid_mask, axis=1))
    b_means = np.sum(b_vals, axis=1) / counts
    h_means = np.sum(h_vals, axis=1) / counts
    q_means = 0.5 * (np.sum(q1_vals, axis=1) + np.sum(q3_vals, axis=1)) / counts

    scores = b_means + 0.35 * h_means - 0.45 * q_means
    best_i = int(np.argmax(scores))

    best_bt_vals = b_vals[best_i]
    even_b = float(np.mean(best_bt_vals[0::2])) if len(best_bt_vals) >= 2 else float(b_means[best_i])
    odd_b = float(np.mean(best_bt_vals[1::2])) if len(best_bt_vals) >= 2 else float(b_means[best_i])
    alt_balance = min(even_b, odd_b) / (max(even_b, odd_b) + 1e-9)

    return (
        float(scores[best_i]),
        float(phis[best_i]),
        float(b_means[best_i]),
        float(h_means[best_i]),
        float(alt_balance),
    )


def _detect_precise_bpm_and_phase(
    onset_env: np.ndarray,
    sr: int,
    hop_length: int,
    bpm_override: Optional[float] = None,
) -> Tuple[float, float]:
    """Detect zero-drift global BPM and sub-frame beat phase phi in [0, beat_dur)."""
    n_frames = len(onset_env)
    if n_frames == 0 or float(np.max(onset_env)) <= 1e-9:
        return round(float(bpm_override), 2) if bpm_override else 120.0, 0.0

    frame_dur = hop_length / float(sr)
    total_dur = n_frames * frame_dur
    frame_times = np.arange(n_frames, dtype=np.float64) * frame_dur

    env_norm = onset_env / (float(np.max(onset_env)) + 1e-9)
    env_smooth = gaussian_filter1d(env_norm, sigma=0.85)

    if bpm_override is not None and bpm_override > 0:
        bpm = round(float(bpm_override), 2)
        _, phi, _, _, _ = _vectorized_bpm_phase_score(env_smooth, frame_times, total_dur, bpm, num_phases=200)
        beat_dur = 60.0 / bpm
        phi = (phi - ONSET_LATENCY_COMP_SEC) % beat_dur
        return bpm, float(phi)

    seed_bpms: set[int] = set()
    try:
        tg = librosa.feature.tempogram(onset_envelope=env_norm, sr=sr, hop_length=hop_length)
        ac_global = np.mean(tg, axis=1)
        tempos_grid = librosa.tempo_frequencies(len(ac_global), sr=sr, hop_length=hop_length)
        valid = np.isfinite(tempos_grid) & (tempos_grid >= 55.0) & (tempos_grid <= 260.0)
        valid_idxs = np.where(valid)[0]
        if len(valid_idxs) > 0:
            top_idxs = valid_idxs[np.argsort(ac_global[valid_idxs])[::-1][:10]]
            for idx in top_idxs:
                t0 = float(tempos_grid[idx])
                for mult in (0.5, 1.0, 1.5, 2.0):
                    cand = t0 * mult
                    if 80.0 <= cand <= 240.0:
                        seed_bpms.add(int(round(cand)))
    except Exception:
        pass

    try:
        tempo_raw, _ = librosa.beat.beat_track(
            onset_envelope=env_norm, sr=sr, hop_length=hop_length, trim=False
        )
        t_bt = float(np.atleast_1d(tempo_raw)[0])
        if np.isfinite(t_bt) and t_bt > 0:
            for mult in (0.5, 1.0, 1.5, 2.0):
                cand = t_bt * mult
                if 80.0 <= cand <= 240.0:
                    seed_bpms.add(int(round(cand)))
    except Exception:
        pass

    if not seed_bpms:
        seed_bpms = {120, 130, 140, 150, 160}

    int_candidates: set[float] = set()
    for s in seed_bpms:
        for d in range(-6, 7):
            c = s + d
            if 75 <= c <= 240:
                int_candidates.add(float(c))

    scored: List[Tuple[float, float, float, float]] = []
    for cand in sorted(int_candidates):
        sc, phi, bm, hm, alt = _vectorized_bpm_phase_score(
            env_smooth, frame_times, total_dur, cand, num_phases=64
        )
        if 110.0 <= cand <= 200.0:
            prior = 1.0
        elif 92.0 <= cand < 110.0 or 200.0 < cand <= 220.0:
            prior = 0.97
        else:
            prior = 0.88

        alt_pen = 1.0 if alt >= 0.78 else (0.80 + 0.20 * (alt / 0.78))
        half_ratio = hm / (bm + 1e-9)
        half_pen = 1.0
        if cand < 115.0 and half_ratio > 0.72 and cand * 2.0 <= 225.0:
            # Only penalize a low-BPM candidate as a half-time alias if 2x actually sharpens beat-vs-offbeat contrast
            _, _, bm_2c, hm_2c, alt_2c = _vectorized_bpm_phase_score(
                env_smooth, frame_times, total_dur, cand * 2.0, num_phases=64
            )
            hr_2c = hm_2c / (bm_2c + 1e-9)
            if bm_2c >= 0.80 * bm and alt_2c >= 0.72 and hr_2c <= half_ratio - 0.12:
                excess = min(1.0, (half_ratio - 0.72) / 0.20)
                half_pen = 1.0 - 0.16 * excess

        adj = sc * prior * alt_pen * half_pen
        scored.append((adj, sc, cand, phi))

    scored.sort(key=lambda item: item[0], reverse=True)
    _, best_raw_sc, best_bpm, _ = scored[0]

    # Explicit 2x octave disambiguation: if a low-BPM winner (<115) has strong half-beats while its 2x octave
    # exhibits strong, balanced beats and much sharper beat-vs-offbeat contrast, promote to the true double tempo.
    if best_bpm < 115.0 and best_bpm * 2.0 <= 225.0:
        _, _, bm_1x, hm_1x, _ = _vectorized_bpm_phase_score(
            env_smooth, frame_times, total_dur, best_bpm, num_phases=128
        )
        sc_2x, _, bm_2x, hm_2x, alt_2x = _vectorized_bpm_phase_score(
            env_smooth, frame_times, total_dur, best_bpm * 2.0, num_phases=128
        )
        hr_1x = hm_1x / (bm_1x + 1e-9)
        hr_2x = hm_2x / (bm_2x + 1e-9)
        if (
            hr_1x >= 0.72
            and bm_2x >= 0.80 * bm_1x
            and alt_2x >= 0.72
            and hr_2x <= hr_1x - 0.18
        ):
            best_bpm = best_bpm * 2.0
            best_raw_sc = sc_2x

    best_frac_bpm = best_bpm
    best_frac_sc = best_raw_sc * 1.08
    for delta in (-0.5, -0.25, 0.25, 0.5):
        cand_f = round(best_bpm + delta, 2)
        if cand_f < 75.0 or cand_f > 240.0:
            continue
        sc_f, _, _, _, _ = _vectorized_bpm_phase_score(
            env_smooth, frame_times, total_dur, cand_f, num_phases=96
        )
        if sc_f > best_frac_sc:
            best_frac_sc = sc_f
            best_frac_bpm = cand_f

    final_bpm = round(best_frac_bpm, 2)
    _, best_phi, _, _, _ = _vectorized_bpm_phase_score(
        env_smooth, frame_times, total_dur, final_bpm, num_phases=240
    )
    beat_dur = 60.0 / final_bpm
    best_phi = (best_phi - ONSET_LATENCY_COMP_SEC) % beat_dur
    return final_bpm, float(best_phi)


def _detect_mid_song_bpm_drift(
    tempo_env: np.ndarray,
    sr: int,
    hop_length: int,
    base_bpm: float,
    grid_origin: float,
    num_measures: int,
) -> Tuple[Dict[int, float], List[float]]:
    """Monitor beat-phase alignment across 8-measure blocks and emit #BPMCHANGE only if genuine tempo drift occurs.

    Studio/electronic tracks with constant BPM keep zero #BPMCHANGE directives (clean constant scroll).
    Live/acoustic recordings that drift >28ms over an 8-bar block receive subtle #BPMCHANGE sync corrections.

    Returns:
        (measure_bpm_changes, measure_start_times)
    """
    beat_dur = 60.0 / base_bpm
    measure_dur = 4.0 * beat_dur
    default_starts = [grid_origin + m * measure_dur for m in range(num_measures)]

    if num_measures < 24 or len(tempo_env) == 0:
        return {}, default_starts

    frame_dur = hop_length / float(sr)
    n_frames = len(tempo_env)
    frame_times = np.arange(n_frames, dtype=np.float64) * frame_dur
    env_smooth = gaussian_filter1d(tempo_env / (float(np.max(tempo_env)) + 1e-9), sigma=0.85)

    block_size = 8
    max_shift = min(0.11, 0.25 * beat_dur)
    shifts = np.linspace(-max_shift, max_shift, 45)

    bpm_changes: Dict[int, float] = {}
    measure_starts: List[float] = []
    cur_t = grid_origin
    cur_bpm = base_bpm

    # Measure local phase error at each 8-measure boundary
    for block_start in range(0, num_measures, block_size):
        block_end = min(num_measures, block_start + block_size)
        n_m = block_end - block_start
        cur_m_dur = 4.0 * (60.0 / cur_bpm)

        # Estimate local phase error inside this block (only adjust after first block and on full 8-bar spans)
        chosen_bpm = cur_bpm
        if block_start >= block_size and n_m == block_size:
            expected_beats = cur_t + np.arange(n_m * 4, dtype=np.float64) * (60.0 / cur_bpm) + ONSET_LATENCY_COMP_SEC
            valid = expected_beats < (n_frames * frame_dur - 0.1)
            if np.sum(valid) >= 16:
                bt = expected_beats[valid]
                # Evaluate phase shift around 0
                shifted = bt[None, :] + shifts[:, None]
                vals = np.interp(shifted, frame_times, env_smooth, left=0.0, right=0.0)
                scores = np.mean(vals, axis=1)
                zero_idx = len(shifts) // 2
                best_idx = int(np.argmax(scores))
                best_shift = float(shifts[best_idx])

                # Only emit #BPMCHANGE if drift is unmistakable (>28ms AND improves alignment by >12%)
                if abs(best_shift) >= 0.028 and scores[best_idx] > scores[zero_idx] * 1.12:
                    # Target absorbing the phase drift smoothly across this 8-bar block
                    target_block_dur = n_m * cur_m_dur + best_shift
                    if target_block_dur > 0:
                        corrected_bpm = round((n_m * 4.0 * 60.0) / target_block_dur, 2)
                        # Clamp correction within ±4% of base_bpm so it never hallucinates wild tempo jumps
                        if abs(corrected_bpm - base_bpm) <= base_bpm * 0.04 and abs(corrected_bpm - cur_bpm) >= 0.25:
                            chosen_bpm = corrected_bpm
                            bpm_changes[block_start] = chosen_bpm
                elif abs(cur_bpm - base_bpm) >= 0.25 and abs(best_shift) < 0.015:
                    # Drift settled; smoothly return to base_bpm if base_bpm aligns just as well
                    chosen_bpm = base_bpm
                    bpm_changes[block_start] = base_bpm

        cur_bpm = chosen_bpm
        cur_m_dur = 4.0 * (60.0 / cur_bpm)
        for _ in range(n_m):
            measure_starts.append(cur_t)
            cur_t += cur_m_dur

    return bpm_changes, measure_starts


def _compute_waveform_attack_env(y: np.ndarray, sr: int) -> Tuple[np.ndarray, float]:
    """Compute smoothed 5ms RMS attack-rise envelope from audio waveform."""
    hop_w = max(1, int(round(0.005 * sr)))
    n_blocks = len(y) // hop_w
    if n_blocks < 4:
        return np.zeros(0, dtype=np.float64), hop_w / float(sr)
    frames = y[: n_blocks * hop_w].reshape(n_blocks, hop_w)
    rms5 = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    prev_min = np.minimum(np.roll(rms5, 1), np.roll(rms5, 2))
    d5 = np.maximum(0.0, rms5 - prev_min)
    d5[:2] = 0.0
    return gaussian_filter1d(d5, sigma=1.2), hop_w / float(sr)


def _refine_phase_with_waveform_attack(
    attack_env: np.ndarray,
    attack_dt: float,
    bpm: float,
    phi: float,
    t_start_sec: float = 0.0,
    t_end_sec: Optional[float] = None,
) -> Tuple[float, float]:
    """Refine beat phase within [-20ms, +32ms] against sharpest 5ms waveform transient attacks.

    Returns (refined_phi, applied_delta_sec). Only shifts when transient alignment improves >=12%.
    """
    beat_dur = 60.0 / bpm
    n_att = len(attack_env)
    if n_att < 20 or float(np.max(attack_env)) <= 1e-9:
        return float(phi % beat_dur), 0.0

    dur_att = n_att * attack_dt
    end_t = min(dur_att - 0.1, t_end_sec) if t_end_sec is not None else (dur_att - 0.1)
    if end_t - t_start_sec < 4.0 * beat_dur:
        return float(phi % beat_dur), 0.0

    deltas = np.linspace(-0.020, 0.032, 27)
    scores = np.zeros(len(deltas), dtype=np.float64)
    for i, dl in enumerate(deltas):
        cand_ph = (phi + dl) % beat_dur
        ts = np.arange(cand_ph, end_t, beat_dur)
        if t_start_sec > 0.0:
            ts = ts[ts >= t_start_sec]
        if len(ts) < 4:
            continue
        idx = np.clip((ts / attack_dt).astype(int), 0, n_att - 1)
        scores[i] = float(np.mean(attack_env[idx]))

    best_i = int(np.argmax(scores))
    zero_i = int(np.argmin(np.abs(deltas)))
    best_dl = float(deltas[best_i])
    if abs(best_dl) >= 0.006 and scores[zero_i] > 1e-9 and scores[best_i] >= scores[zero_i] * 1.12:
        return float((phi + best_dl) % beat_dur), best_dl
    return float(phi % beat_dur), 0.0


def _snap_downbeat_k_mod4(
    k_drop: int,
    phi_main_global: float,
    beat_main: float,
    tempo_env: np.ndarray,
    bass_diff: Optional[np.ndarray],
    chroma_diff: Optional[np.ndarray],
    n_frames: int,
    frame_dur: float,
    duration_sec: float,
    min_fwd_preferred: int = 2,
) -> int:
    """Snap beat index `k_drop` onto the true mod-4 Beat-1 downbeat of the main section."""
    if bass_diff is None or chroma_diff is None or len(bass_diff) < n_frames or len(chroma_diff) < n_frames:
        return k_drop
    all_frame_times = np.arange(n_frames, dtype=np.float64) * frame_dur
    env_all_smooth = gaussian_filter1d(tempo_env / (float(np.max(tempo_env)) + 1e-9), sigma=0.85)
    main_beat_ks = np.arange(max(0, k_drop), int((duration_sec - phi_main_global) / beat_main))
    if len(main_beat_ks) < 16:
        return k_drop
    main_bt = phi_main_global + main_beat_ks.astype(np.float64) * beat_main
    b_onset = np.interp(main_bt, all_frame_times, env_all_smooth)
    b_bass = np.interp(main_bt, all_frame_times, bass_diff[:n_frames])
    b_chroma = np.interp(main_bt, all_frame_times, chroma_diff[:n_frames])
    comb = 0.45 * b_bass + 0.35 * b_chroma + 0.20 * b_onset
    mod4_scores = [
        float(np.mean(comb[(main_beat_ks % 4) == m4])) if np.any((main_beat_ks % 4) == m4) else 0.0
        for m4 in range(4)
    ]
    best_m4 = int(np.argmax(mod4_scores))
    max_s, min_s = max(mod4_scores), min(mod4_scores)
    if max_s > 1e-9 and (max_s - min_s) / max_s >= 0.08:
        cur_m4 = k_drop % 4
        if cur_m4 != best_m4:
            diff_fwd = (best_m4 - cur_m4) % 4
            diff_bwd = diff_fwd - 4  # -1, -2, or -3 beats
            shift_k = diff_fwd if diff_fwd <= min_fwd_preferred else diff_bwd
            if k_drop + shift_k >= 2:
                return k_drop + shift_k
    return k_drop


def _detect_slow_intro_bpm_change(
    tempo_env: np.ndarray,
    perc_norm: np.ndarray,
    rms: np.ndarray,
    sr: int,
    hop_length: int,
    global_bpm: float,
    global_phi: float,
    duration_sec: float,
    bass_diff: Optional[np.ndarray] = None,
    chroma_diff: Optional[np.ndarray] = None,
) -> Optional[Tuple[float, float, Dict[int, float], List[float], int]]:
    """Detect a genuine structural slow ballad/free-time intro before the main tempo kicks in
    (e.g., A Cruel Angel's Thesis 80 -> 128 BPM).

    Uses strict non-harmonic ratio (0.56..0.84) + sustained drum-entry jump + >=20% intro alignment
    gain so constant-BPM tracks (Senbonzakura, Mesmerizer, ANiMA, 8OROCHI, etc.) NEVER false-trigger!
    Returns (intro_bpm, intro_first_beat_sec, bpm_changes, measure_starts, num_measures) or None.
    """
    n_frames = len(tempo_env)
    if duration_sec < 45.0 or global_bpm < 105.0 or n_frames < 200:
        return None

    frame_dur = hop_length / float(sr)
    # 1. Scan [7s .. min(32s, 28% duration)] for a decisive sustained percussive/RMS drop-in
    f_lo = int(round(7.0 / frame_dur))
    f_hi = min(n_frames - 64, int(round(min(32.0, duration_sec * 0.28) / frame_dur)))
    win = max(16, int(round(3.0 / frame_dur)))
    if f_hi <= f_lo + win:
        return None

    best_f = -1
    best_jump = 0.0
    step_f = max(2, int(round(0.15 / frame_dur)))
    for f in range(f_lo, f_hi, step_f):
        pre_p = float(np.mean(perc_norm[max(0, f - win) : f])) + 1e-5
        post_p = float(np.mean(perc_norm[f : min(n_frames, f + win * 2)]))
        pre_r = float(np.mean(rms[max(0, f - win) : f])) + 1e-5
        post_r = float(np.mean(rms[f : min(n_frames, f + win * 2)]))
        p_ratio = post_p / pre_p
        r_ratio = post_r / pre_r
        if p_ratio >= 1.85 and r_ratio >= 1.30:
            score = p_ratio * 0.65 + r_ratio * 0.35
            if score > best_jump:
                best_jump = score
                best_f = f

    if best_f < 0:
        return None

    t_drop = best_f * frame_dur
    # 2. Measure main BPM strictly on post-drop audio & candidate slow intro BPM on [0, t_drop]
    main_env = tempo_env[best_f:]
    intro_env = tempo_env[:best_f]
    if len(intro_env) < int(round(6.0 / frame_dur)) or len(main_env) < int(round(20.0 / frame_dur)):
        return None

    bpm_main, phi_main_rel = _detect_precise_bpm_and_phase(main_env, sr, hop_length, bpm_override=None)
    if bpm_main < 105.0:
        return None
    beat_main = 60.0 / bpm_main
    # Convert post-drop phase into global audio coordinates
    phi_main_global = (t_drop + phi_main_rel) % beat_main

    # Search slow intro BPMs in strictly non-harmonic band [0.56 * bpm_main .. 0.84 * bpm_main]
    intro_norm = intro_env / (float(np.max(intro_env)) + 1e-9)
    intro_smooth = gaussian_filter1d(intro_norm, sigma=0.85)
    intro_times = np.arange(len(intro_smooth), dtype=np.float64) * frame_dur
    intro_dur = len(intro_smooth) * frame_dur

    lo_ibpm = max(58, int(math.floor(bpm_main * 0.56)))
    hi_ibpm = min(140, int(math.ceil(bpm_main * 0.84)))
    if hi_ibpm <= lo_ibpm + 2:
        return None

    # Baseline alignment score of the intro under constant bpm_main vs main-section alignment score
    main_intro_score, _, _, _, _ = _vectorized_bpm_phase_score(
        intro_smooth, intro_times, intro_dur, bpm_main, num_phases=120
    )
    if main_intro_score <= 1e-6:
        return None
    main_norm = main_env / (float(np.max(main_env)) + 1e-9)
    main_smooth = gaussian_filter1d(main_norm, sigma=0.85)
    main_times = np.arange(len(main_smooth), dtype=np.float64) * frame_dur
    main_section_score, _, _, _, _ = _vectorized_bpm_phase_score(
        main_smooth, main_times, len(main_smooth) * frame_dur, bpm_main, num_phases=96
    )

    best_ibpm = 0.0
    best_iscore = -1.0
    best_iphi = 0.0
    for cand_bpm in range(lo_ibpm, hi_ibpm + 1, 2):
        sc, ph, _, _, _ = _vectorized_bpm_phase_score(
            intro_smooth, intro_times, intro_dur, float(cand_bpm), num_phases=90
        )
        if sc > best_iscore:
            best_iscore = sc
            best_ibpm = float(cand_bpm)
            best_iphi = ph

    # Fine ±2 BPM search around best_ibpm
    fine_best_bpm = best_ibpm
    for step_q in (0.5, 0.25):
        lo_f_b = max(float(lo_ibpm), fine_best_bpm - 2.0 * step_q)
        hi_f_b = min(float(hi_ibpm), fine_best_bpm + 2.0 * step_q)
        for cand_b in np.arange(lo_f_b, hi_f_b + 1e-6, step_q):
            sc, ph, _, _, _ = _vectorized_bpm_phase_score(
                intro_smooth, intro_times, intro_dur, float(cand_b), num_phases=120
            )
            if sc > best_iscore:
                best_iscore = sc
                fine_best_bpm = round(float(cand_b), 2)
                best_iphi = ph

    # Require decisive alignment superiority over bpm_main, non-harmonic ratio, AND genuine mismatch
    # between the intro and bpm_main (rejects soft constant-BPM intros & 2:3 / 3:4 polyrhythmic aliases!)
    ratio = fine_best_bpm / bpm_main
    if not (0.56 <= ratio <= 0.84) or best_iscore < main_intro_score * 1.20:
        return None
    if main_section_score > 1e-6 and main_intro_score >= 0.72 * main_section_score and best_iscore < main_intro_score * 1.45:
        return None
    is_polyrhythmic_alias = (abs(ratio - (2.0 / 3.0)) <= 0.025) or (abs(ratio - 0.75) <= 0.025)
    if is_polyrhythmic_alias and (
        best_iscore < main_intro_score * 1.55
        or (main_section_score > 1e-6 and main_intro_score >= 0.65 * main_section_score)
    ):
        return None

    # Snap main-section entry to the closest true main-BPM Beat-1 downbeat near t_drop!
    k_drop = int(round((t_drop - phi_main_global) / beat_main))
    k_drop = _snap_downbeat_k_mod4(
        k_drop, phi_main_global, beat_main, tempo_env, bass_diff, chroma_diff, n_frames, frame_dur, duration_sec
    )
    t_main_start = phi_main_global + k_drop * beat_main
    if t_main_start < 4.0:
        return None

    # Count integer intro measures working backward from t_main_start so main section downbeat stays ZERO-DRIFT!
    intro_m_dur = 4.0 * (60.0 / fine_best_bpm)
    n_intro_m = max(1, int(round(t_main_start / intro_m_dur)))
    intro_origin = t_main_start - n_intro_m * intro_m_dur
    # If intro_origin is way too negative (> 1 full intro measure before 0.0), trim 1 intro measure
    while intro_origin < -0.85 * intro_m_dur and n_intro_m > 1:
        n_intro_m -= 1
        intro_origin = t_main_start - n_intro_m * intro_m_dur

    main_m_dur = 4.0 * beat_main
    n_main_m = max(1, int(math.ceil(max(0.5, duration_sec - t_main_start) / main_m_dur)))
    total_m = n_intro_m + n_main_m

    measure_starts = [intro_origin + m * intro_m_dur for m in range(n_intro_m)] + [
        t_main_start + m * main_m_dur for m in range(n_main_m)
    ]
    bpm_changes = {n_intro_m: round(bpm_main, 2)}
    return round(fine_best_bpm, 2), round(intro_origin, 4), bpm_changes, measure_starts, total_m


def _detect_intro_phase_jump_bpm_change(
    tempo_env: np.ndarray,
    full_norm: np.ndarray,
    perc_norm: np.ndarray,
    rms: np.ndarray,
    sr: int,
    hop_length: int,
    global_bpm: float,
    duration_sec: float,
    attack_env: Optional[np.ndarray] = None,
    attack_dt: float = 0.005,
    bass_diff: Optional[np.ndarray] = None,
    chroma_diff: Optional[np.ndarray] = None,
) -> Optional[Tuple[float, float, Dict[int, float], List[float], int, float]]:
    """Detect a same-BPM intro-to-main phase discontinuity caused by a breath/rubato pause
    before the drums drop in (e.g., half-beat shift between acoustic intro and rock band).

    Emits a 1-bar #BPMCHANGE bridge immediately before the main section so both intro and main
    stay tightly beat-locked with zero drift across the rest of the track.
    Returns (bpm_main, intro_origin, bpm_changes, measure_starts, num_measures, main_attack_delta) or None.
    """
    n_frames = len(tempo_env)
    if duration_sec < 45.0 or global_bpm < 95.0 or n_frames < 200:
        return None

    frame_dur = hop_length / float(sr)
    beat_dur = 60.0 / global_bpm
    env_smooth = gaussian_filter1d(tempo_env / (float(np.max(tempo_env)) + 1e-9), sigma=0.85)
    full_smooth = gaussian_filter1d(full_norm / (float(np.max(full_norm)) + 1e-9), sigma=0.85)
    med_rms = float(np.percentile(rms, 60)) if len(rms) else 0.0
    frame_times_all = np.arange(n_frames, dtype=np.float64) * frame_dur

    best_cand: Optional[Tuple[float, float, int, float]] = None
    win = max(12, int(round(3.0 / frame_dur)))
    win_near = max(8, int(round(2.0 / frame_dur)))
    pad_f = max(4, int(round(1.0 / frame_dur)))

    for t_sp in np.arange(8.0, min(28.0, duration_sec * 0.28), 0.5):
        f_sp = int(round(float(t_sp) / frame_dur))
        f_end_in = f_sp - pad_f
        if f_end_in < int(round(6.0 / frame_dur)) or (n_frames - f_sp) < int(round(20.0 / frame_dur)):
            continue
        pre_p = float(np.mean(perc_norm[max(0, f_sp - win) : f_sp])) + 1e-5
        post_p = float(np.mean(perc_norm[f_sp : min(n_frames, f_sp + win * 2)]))
        p_rat = post_p / pre_p
        pre_near = float(np.mean(perc_norm[max(0, f_sp - win_near) : f_sp])) + 1e-5
        post_near = float(np.mean(perc_norm[f_sp : min(n_frames, f_sp + win_near)]))
        p_rat_near = post_near / pre_near
        if p_rat < 1.80 or p_rat_near < 1.80:
            continue

        in_seg = full_smooth[:f_end_in]
        ma_seg = env_smooth[f_sp:]
        t_in = np.arange(len(in_seg), dtype=np.float64) * frame_dur
        t_ma = np.arange(len(ma_seg), dtype=np.float64) * frame_dur

        _, ph_in, b_in, _, _ = _vectorized_bpm_phase_score(in_seg, t_in, len(in_seg) * frame_dur, global_bpm, num_phases=96)
        _, ph_ma_rel, b_ma, _, _ = _vectorized_bpm_phase_score(
            ma_seg, t_ma, len(ma_seg) * frame_dur, global_bpm, num_phases=96
        )
        ph_ma = (f_sp * frame_dur + ph_ma_rel) % beat_dur
        diff = ((ph_ma - ph_in + 0.5 * beat_dur) % beat_dur) - 0.5 * beat_dur
        if abs(diff) < 0.22 * beat_dur:
            continue

        bt_in = np.arange(ph_in, len(in_seg) * frame_dur, beat_dur)
        if len(bt_in) == 0:
            continue
        active_beats = int(np.sum(np.interp(bt_in, frame_times_all, rms) >= med_rms * 0.30))
        if active_beats < 12:
            continue

        q_in = 0.5 * (
            float(np.mean(np.interp(bt_in + 0.25 * beat_dur, t_in, in_seg)))
            + float(np.mean(np.interp(bt_in + 0.75 * beat_dur, t_in, in_seg)))
        )
        in_contrast = (b_in - q_in) / max(1e-6, b_in)
        if in_contrast < 0.48:
            continue

        b_in_at_ma = float(np.mean(np.interp(np.arange(ph_ma, len(in_seg) * frame_dur, beat_dur), t_in, in_seg)))
        ph_ma_in_seg = (ph_in - f_sp * frame_dur) % beat_dur
        b_ma_at_in = float(np.mean(np.interp(np.arange(ph_ma_in_seg, len(ma_seg) * frame_dur, beat_dur), t_ma, ma_seg)))

        in_rat = b_in / max(1e-6, b_in_at_ma)
        ma_rat = b_ma / max(1e-6, b_ma_at_in)
        if in_rat >= 1.25 and ma_rat >= 1.32:
            score = in_rat * ma_rat * min(3.5, p_rat)
            if best_cand is None or score > best_cand[0]:
                best_cand = (score, float(t_sp), f_sp, ph_in)

    if best_cand is None:
        return None

    _, t_drop, f_sp, _ = best_cand
    f_end_in = f_sp - pad_f
    bpm_main, phi_main_rel = _detect_precise_bpm_and_phase(tempo_env[f_sp:], sr, hop_length, bpm_override=None)
    beat_main = 60.0 / bpm_main
    phi_main_global = (f_sp * frame_dur + phi_main_rel) % beat_main

    applied_delta = 0.0
    if attack_env is not None and len(attack_env) > 0:
        phi_main_global, applied_delta = _refine_phase_with_waveform_attack(
            attack_env, attack_dt, bpm_main, phi_main_global, t_start_sec=t_drop
        )

    in_seg = full_smooth[:f_end_in]
    t_in = np.arange(len(in_seg), dtype=np.float64) * frame_dur
    _, raw_ph_in, _, _, _ = _vectorized_bpm_phase_score(in_seg, t_in, len(in_seg) * frame_dur, bpm_main, num_phases=128)
    phi_intro = (raw_ph_in - ONSET_LATENCY_COMP_SEC) % beat_main
    if attack_env is not None and len(attack_env) > 0:
        phi_intro, _ = _refine_phase_with_waveform_attack(
            attack_env, attack_dt, bpm_main, phi_intro, t_start_sec=0.3, t_end_sec=max(4.0, t_drop - 1.0)
        )

    # Confirm post-refinement phase shift still warrants a bridge bar
    post_diff = ((phi_main_global - phi_intro + 0.5 * beat_main) % beat_main) - 0.5 * beat_main
    if abs(post_diff) < 0.20 * beat_main:
        return None

    # Snap main-section Beat 1 downbeat near t_drop (prefer landing on/after t_drop)
    k_drop = int(math.ceil((t_drop - 0.15 * beat_main - phi_main_global) / beat_main))
    k_drop = _snap_downbeat_k_mod4(
        k_drop,
        phi_main_global,
        beat_main,
        tempo_env,
        bass_diff,
        chroma_diff,
        n_frames,
        frame_dur,
        duration_sec,
        min_fwd_preferred=3,
    )
    t_main_start = phi_main_global + k_drop * beat_main
    if t_main_start < 4.0:
        return None

    # Anchor intro Measure 0 start on intro Beat-1 phase
    if bass_diff is not None and chroma_diff is not None and len(bass_diff) >= f_end_in and len(chroma_diff) >= f_end_in:
        intro_origin = _detect_first_beat_sec(
            full_norm[:f_end_in],
            rms[:f_end_in],
            bass_diff[:f_end_in],
            chroma_diff[:f_end_in],
            sr,
            hop_length,
            bpm_main,
            phi_intro,
        )
    else:
        intro_origin = phi_intro
    while intro_origin < -0.40 * beat_main:
        intro_origin += 4.0 * beat_main

    bpm_main_r = round(bpm_main, 2)
    main_m_dur = 240.0 / bpm_main_r
    n_full = max(1, int(round((t_main_start - intro_origin - main_m_dur) / main_m_dur)))
    bridge_dur = t_main_start - (intro_origin + n_full * main_m_dur)
    while bridge_dur < 0.72 * main_m_dur and n_full > 1:
        n_full -= 1
        bridge_dur = t_main_start - (intro_origin + n_full * main_m_dur)
    while bridge_dur > 1.38 * main_m_dur:
        n_full += 1
        bridge_dur = t_main_start - (intro_origin + n_full * main_m_dur)

    if bridge_dur <= 0.5 * main_m_dur:
        return None

    bpm_bridge = round(240.0 / bridge_dur, 2)
    if bpm_bridge == bpm_main_r or bpm_bridge < 0.65 * bpm_main_r or bpm_bridge > 1.45 * bpm_main_r:
        return None

    actual_bridge_dur = 240.0 / bpm_bridge
    intro_origin = t_main_start - actual_bridge_dur - n_full * main_m_dur

    n_main_m = max(1, int(math.ceil(max(0.5, duration_sec - t_main_start) / main_m_dur)))
    total_m = n_full + 1 + n_main_m

    measure_starts = (
        [intro_origin + m * main_m_dur for m in range(n_full)]
        + [intro_origin + n_full * main_m_dur]
        + [t_main_start + m * main_m_dur for m in range(n_main_m)]
    )
    bpm_changes = {n_full: bpm_bridge, n_full + 1: bpm_main_r}
    return bpm_main_r, round(intro_origin, 4), bpm_changes, measure_starts, total_m, applied_delta


def _detect_live_rubato_beat_grid(
    tempo_env: np.ndarray,
    sr: int,
    hop_length: int,
    base_bpm: float,
    measure_starts: List[float],
    measure_bpm_changes: Dict[int, float],
    duration_sec: float,
    rms: Optional[np.ndarray] = None,
    bass_diff: Optional[np.ndarray] = None,
    chroma_diff: Optional[np.ndarray] = None,
) -> Optional[Tuple[float, Dict[int, float], List[float], int]]:
    """Track true live orchestral/acoustic rubato tempo swings (beyond ±4% clamping) using
    DP beat tracking when the fixed/±4%-clamped grid still exhibits pervasive beat drift.

    Returns (init_bpm, bpm_changes, measure_starts, num_measures) or None.
    """
    n_frames = len(tempo_env)
    if duration_sec < 60.0 or n_frames < 400 or len(measure_starts) < 24:
        return None
    if float(np.max(tempo_env)) <= 1e-9:
        return None

    frame_dur = hop_length / float(sr)
    beat_dur = 60.0 / base_bpm
    env_norm = tempo_env / (float(np.max(tempo_env)) + 1e-9)
    env_smooth = gaussian_filter1d(env_norm, sigma=0.85)

    try:
        _, beat_frames = librosa.beat.beat_track(
            onset_envelope=env_norm, sr=sr, hop_length=hop_length, start_bpm=base_bpm, tightness=65, trim=False
        )
    except Exception:
        return None

    bt_raw = np.asarray(beat_frames, dtype=np.float64) * frame_dur
    if len(bt_raw) < 32:
        return None
    # librosa beat_track frames track onset_envelope peaks; a gentle 12ms attack lead aligns directly to transients
    rubato_latency = min(0.012, ONSET_LATENCY_COMP_SEC)
    bt_comp = np.maximum(0.0, bt_raw - rubato_latency)

    # Reconstruct beat grid produced so far
    old_beats_list: List[float] = []
    cur_b = base_bpm
    for m, m_t in enumerate(measure_starts):
        if m in measure_bpm_changes:
            cur_b = measure_bpm_changes[m]
        bd = 60.0 / cur_b
        for k in range(4):
            t_k = m_t + k * bd
            if t_k < duration_sec:
                old_beats_list.append(t_k)
    old_beats = np.array(old_beats_list, dtype=np.float64)
    if len(old_beats) < 32:
        return None

    def _wrapped_errs(beats_arr: np.ndarray) -> Tuple[List[float], np.ndarray]:
        block_abs_meds: List[float] = []
        for m0 in range(0, len(beats_arr) - 15, 16):
            sub = beats_arr[m0 : m0 + 16]
            if sub[0] < 4.0 or sub[-1] > duration_sec - 4.0:
                continue
            wrapped_abs = [
                abs((((gb - bt_comp[int(np.argmin(np.abs(bt_comp - gb)))]) + 0.5 * beat_dur) % beat_dur) - 0.5 * beat_dur)
                for gb in sub
            ]
            block_abs_meds.append(float(np.median(wrapped_abs)))
        inner = beats_arr[(beats_arr >= 4.0) & (beats_arr <= duration_sec - 4.0)]
        if len(inner) == 0:
            return block_abs_meds, np.zeros(0, dtype=np.float64)
        abs_errs = np.array(
            [
                abs((((gb - bt_comp[int(np.argmin(np.abs(bt_comp - gb)))]) + 0.5 * beat_dur) % beat_dur) - 0.5 * beat_dur)
                for gb in inner
            ],
            dtype=np.float64,
        )
        return block_abs_meds, abs_errs

    block_meds, old_abs_errs = _wrapped_errs(old_beats)
    min_rubato_blocks = 6 if base_bpm < 120.0 else 10
    if len(block_meds) < min_rubato_blocks or len(old_abs_errs) < 24:
        return None

    old_med_err = float(np.median(old_abs_errs))
    p75_err = float(np.percentile(old_abs_errs, 75))
    med_thresh = min(0.060, 0.14 * beat_dur)
    p75_thresh = min(0.125, 0.25 * beat_dur)
    frac_bad = float(sum(1 for x in block_meds if x >= med_thresh)) / float(len(block_meds))
    if not (old_med_err >= med_thresh and p75_err >= p75_thresh and frac_bad >= 0.45):
        return None

    # Choose first active tracked beat >= 0.25s and refine to Beat-1 downbeat within [k_act .. k_act + 3]
    k_act = 0
    if rms is not None and len(rms) == n_frames:
        rms_floor = float(np.percentile(rms, 60)) * 0.12
        for idx, t_c in enumerate(bt_comp):
            fr = int(round((t_c + ONSET_LATENCY_COMP_SEC) / frame_dur))
            if t_c >= 0.25 and 0 <= fr < n_frames and (rms[fr] >= rms_floor or env_smooth[fr] >= 0.10):
                k_act = idx
                break
    else:
        for idx, t_c in enumerate(bt_comp):
            if t_c >= 0.25:
                k_act = idx
                break

    k0 = k_act
    if bass_diff is not None and chroma_diff is not None and len(bass_diff) >= n_frames and len(chroma_diff) >= n_frames:
        cands_k = [k for k in range(k_act, min(len(bt_comp) - 16, k_act + 4)) if bt_comp[k] <= 2.2]
        if cands_k:
            best_sc = -1.0
            frame_times_all = np.arange(n_frames, dtype=np.float64) * frame_dur
            for ck in cands_k:
                sample_ts = bt_comp[ck : min(len(bt_comp), ck + 32) : 4] + ONSET_LATENCY_COMP_SEC
                b_o = np.interp(sample_ts, frame_times_all, env_smooth)
                b_b = np.interp(sample_ts, frame_times_all, bass_diff[:n_frames])
                b_c = np.interp(sample_ts, frame_times_all, chroma_diff[:n_frames])
                sc = float(np.mean(0.45 * b_b + 0.35 * b_c + 0.20 * b_o))
                if sc > best_sc:
                    best_sc = sc
                    k0 = ck

    # Fit clean, smooth 4-bar #BPMCHANGE blocks anchored directly to bt_comp
    new_starts: List[float] = []
    new_changes: Dict[int, float] = {}
    t_cur = float(bt_comp[k0])
    cur_bpm = round(base_bpm, 2)
    init_bpm = cur_bpm
    k = k0
    m_idx = 0
    lo_bpm = round(0.84 * base_bpm, 2)
    hi_bpm = round(1.16 * base_bpm, 2)

    while k + 8 < len(bt_comp):
        b_bars = 4 if (k + 16 < len(bt_comp)) else 2
        n_beats_blk = b_bars * 4
        t_target = float(bt_comp[k + n_beats_blk])
        raw_bpm = (60.0 * n_beats_blk) / max(0.25, t_target - t_cur)
        needed_bpm = round(float(np.clip(raw_bpm, lo_bpm, hi_bpm)), 2)

        t_proj = t_cur + n_beats_blk * (60.0 / cur_bpm)
        if m_idx == 0:
            init_bpm = needed_bpm
            cur_bpm = needed_bpm
        elif abs(t_target - t_proj) >= 0.024 or abs(needed_bpm - cur_bpm) >= 1.2:
            cur_bpm = needed_bpm
            new_changes[m_idx] = cur_bpm

        m_dur_cur = 4.0 * (60.0 / cur_bpm)
        for _ in range(b_bars):
            new_starts.append(t_cur)
            t_cur += m_dur_cur
            m_idx += 1
        k += n_beats_blk

    # Pad tail measures up to duration_sec
    tail_m_dur = 4.0 * (60.0 / cur_bpm)
    while t_cur < duration_sec - 0.05:
        new_starts.append(t_cur)
        t_cur += tail_m_dur

    if len(new_starts) < 8:
        return None

    new_beats_list: List[float] = []
    cb_it = init_bpm
    for m, m_t in enumerate(new_starts):
        if m in new_changes:
            cb_it = new_changes[m]
        bd = 60.0 / cb_it
        for j in range(4):
            t_j = m_t + j * bd
            if t_j < duration_sec:
                new_beats_list.append(t_j)
    new_beats = np.array(new_beats_list, dtype=np.float64)
    if len(new_beats) < 24:
        return None

    _, new_abs_errs = _wrapped_errs(new_beats)
    if len(new_abs_errs) < 16:
        return None
    new_med_err = float(np.median(new_abs_errs))

    frame_times = np.arange(n_frames, dtype=np.float64) * frame_dur
    old_env_sc = float(np.mean(np.interp(old_beats + ONSET_LATENCY_COMP_SEC, frame_times, env_smooth, left=0.0, right=0.0)))
    new_env_sc = float(np.mean(np.interp(new_beats + rubato_latency, frame_times, env_smooth, left=0.0, right=0.0)))

    if new_med_err < old_med_err * 0.65 and new_env_sc >= old_env_sc * 1.05:
        return init_bpm, new_changes, new_starts, len(new_starts)
    return None


def _detect_first_beat_sec(
    onset_env: np.ndarray,
    rms: np.ndarray,
    bass_diff: np.ndarray,
    chroma_diff: np.ndarray,
    sr: int,
    hop_length: int,
    bpm: float,
    beat_phi: float,
) -> float:
    """Determine Beat 1 (measure downbeat) start timestamp aligned to the constant-BPM grid."""
    n_frames = len(onset_env)
    if n_frames == 0 or float(np.max(onset_env)) <= 1e-9:
        return 0.0

    beat_dur = 60.0 / bpm
    frame_dur = hop_length / float(sr)
    total_dur = n_frames * frame_dur
    frame_times = np.arange(n_frames, dtype=np.float64) * frame_dur

    env_norm = onset_env / (float(np.max(onset_env)) + 1e-9)
    env_smooth = gaussian_filter1d(env_norm, sigma=0.85)

    nonzero = onset_env[onset_env > 0]
    onset_floor = float(np.percentile(nonzero, 62)) * 0.42 if len(nonzero) else 0.0
    rms_floor = float(np.max(rms)) * 0.05 if len(rms) else 0.0

    active_indices = np.where((onset_env >= onset_floor) & (rms >= rms_floor))[0]
    if len(active_indices) > 0:
        first_idx = int(active_indices[0])
        search_end = min(n_frames, first_idx + max(2, int(0.06 * sr / hop_length)))
        peak_off = int(np.argmax(onset_env[first_idx:search_end]))
        first_active_time = max(0.0, float((first_idx + peak_off) * frame_dur) - ONSET_LATENCY_COMP_SEC)
    else:
        return round(max(0.0, beat_phi), 4)

    k_first = int(round((first_active_time - beat_phi) / beat_dur))
    first_beat_candidate = beat_phi + max(0, k_first) * beat_dur
    if first_beat_candidate - first_active_time > 0.40 * beat_dur and first_beat_candidate - beat_dur >= 0.0:
        first_beat_candidate -= beat_dur

    beat_times = np.arange(beat_phi, total_dur, beat_dur)
    if len(beat_times) >= 12:
        b_onset = np.interp(beat_times, frame_times, env_smooth)
        b_bass = np.interp(beat_times, frame_times, bass_diff)
        b_chroma = np.interp(beat_times, frame_times, chroma_diff)
        combined = 0.45 * b_bass + 0.35 * b_chroma + 0.20 * b_onset
        mod4_scores = [float(np.mean(combined[b::4])) for b in range(4)]
        best_mod4 = int(np.argmax(mod4_scores))
        max_s = max(mod4_scores)
        min_s = min(mod4_scores)

        if max_s > 1e-9 and (max_s - min_s) / max_s >= 0.10:
            cur_mod4 = int(round((first_beat_candidate - beat_phi) / beat_dur)) % 4
            if cur_mod4 != best_mod4:
                diff_fwd = (best_mod4 - cur_mod4) % 4
                diff_bwd = diff_fwd - 4  # -1, -2, or -3 beats
                cand_fwd = first_beat_candidate + diff_fwd * beat_dur
                cand_bwd = first_beat_candidate + diff_bwd * beat_dur
                if diff_fwd == 1 and (cand_fwd - first_active_time) <= 1.2 * beat_dur:
                    # Only skip forward 1 beat if first_active_time is a tiny soft pickup
                    first_b_idx = int(round(max(0.0, first_beat_candidate) / frame_dur))
                    next_b_idx = int(round(cand_fwd / frame_dur))
                    if (
                        0 <= first_b_idx < n_frames
                        and 0 <= next_b_idx < n_frames
                        and env_smooth[next_b_idx] > env_smooth[first_b_idx] * 1.15
                    ):
                        first_beat_candidate = cand_fwd
                    else:
                        first_beat_candidate = cand_bwd
                else:
                    # Step backward to align Bar 1 with true Downbeat 1 — even when cand_bwd < 0.0
                    # (produces a valid positive OFFSET: padding Measure 0 with leading 0s for 2-3 beat pickups!)
                    first_beat_candidate = cand_bwd

    return round(first_beat_candidate, 4)


def _estimate_demo_start(rms: np.ndarray, sr: int, hop_length: int, duration_sec: float) -> float:
    """Pick an energetic preview start timestamp (DEMOSTART) in seconds."""
    if duration_sec <= 6.0 or len(rms) == 0:
        return 0.0

    window_frames = max(1, int(8.0 * sr / hop_length))
    start_frame = int(0.15 * len(rms))
    end_frame = max(start_frame + 1, int(0.75 * len(rms)) - window_frames)

    if end_frame <= start_frame or window_frames >= len(rms):
        return round(min(duration_sec * 0.25, max(0.0, duration_sec - 5.0)), 2)

    kernel = np.ones(window_frames, dtype=np.float64) / float(window_frames)
    smoothed = np.convolve(rms, kernel, mode="valid")
    search_slice = smoothed[start_frame : min(end_frame, len(smoothed))]
    if len(search_slice) == 0:
        return round(duration_sec * 0.25, 2)

    best_idx = start_frame + int(np.argmax(search_slice))
    demo_sec = float(librosa.frames_to_time(best_idx, sr=sr, hop_length=hop_length))
    return round(min(max(0.0, demo_sec), max(0.0, duration_sec - 5.0)), 2)


def _detect_measure_energies_and_gogo(
    steps: List[GridStepFeature],
    num_measures: int,
    subdivisions: int,
    measure_active_layers: Optional[List[str]] = None,
) -> Tuple[List[float], List[Tuple[int, int]]]:
    """Compute per-measure energy (0..1) and detect multi-chorus Go-Go Time ranges [(start_m, end_m)].

    Combines RMS loudness, snare/cymbal/crash brilliance, and onset density with both global and
    local 16-bar contrast so compressed J-Pop/anime songs properly detect Chorus 1 AND Chorus 2,
    while never starting #GOGOSTART on a silent or quiet measure.
    """
    if num_measures == 0 or not steps:
        return [], []

    raw_energies = np.zeros(num_measures, dtype=np.float64)
    chorus_scores = np.zeros(num_measures, dtype=np.float64)
    rms_means = np.zeros(num_measures, dtype=np.float64)

    for m in range(num_measures):
        chunk = steps[m * subdivisions : (m + 1) * subdivisions]
        if not chunk:
            continue
        mean_rms = float(np.mean([s.rms for s in chunk]))
        mean_onset = float(np.mean([s.onset_strength for s in chunk]))
        mean_snare = float(np.mean([s.snare_energy for s in chunk]))
        mean_kick = float(np.mean([s.kick_energy for s in chunk]))
        rms_means[m] = mean_rms
        raw_energies[m] = mean_rms * 0.65 + mean_onset * 0.35
        # Choruses combine high loudness + full drums (kick + open cymbal/snare brilliance) + dense activity
        chorus_scores[m] = mean_rms * 0.45 + mean_onset * 0.25 + (mean_snare + mean_kick) * 0.30

    max_e = float(np.max(raw_energies))
    if max_e <= 1e-9:
        return [0.0] * num_measures, []

    norm_energies = raw_energies / max_e
    measure_energies = [round(float(x), 4) for x in norm_energies]

    if num_measures < 6:
        return measure_energies, []

    max_c = float(np.max(chorus_scores))
    norm_chorus = chorus_scores / (max_c + 1e-9)

    # Smooth over 4-bar blocks for clean chorus plateau detection
    k_short = np.array([0.2, 0.3, 0.3, 0.2], dtype=np.float64)
    smoothed = np.convolve(norm_chorus, k_short, mode="same")

    # Local contrast against a wider 24-bar moving baseline catches Chorus 1 even when Outro is slightly louder
    if num_measures >= 32:
        k_wide = np.ones(24, dtype=np.float64) / 24.0
        local_base = np.convolve(norm_chorus, k_wide, mode="same")
        blended = 0.65 * smoothed + 0.35 * np.clip(0.5 + (smoothed - local_base) * 1.8, 0.0, 1.0)
    else:
        blended = smoothed

    active = blended[norm_energies > 0.15]
    if len(active) < 4:
        return measure_energies, []

    threshold = max(float(np.percentile(active, 64)), 0.52)
    min_gogo_len = 8 if num_measures >= 48 else (4 if num_measures >= 16 else 2)

    raw_ranges: List[Tuple[int, int]] = []
    m = 0
    while m < num_measures:
        if blended[m] >= threshold and norm_energies[m] >= 0.45:
            start = m
            while m < num_measures and blended[m] >= threshold * 0.86 and norm_energies[m] >= 0.35:
                m += 1
            end = m - 1
            if end - start + 1 >= min_gogo_len:
                raw_ranges.append((start, end))
        else:
            m += 1

    # Merge tiny 1-2 measure dips
    merged: List[Tuple[int, int]] = []
    for start, end in raw_ranges:
        if merged and start - merged[-1][1] <= 2:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    # Align to clean 4-bar boundaries while NEVER pulling in a quiet/empty opening bar!
    cleaned: List[Tuple[int, int]] = []
    for start, end in merged:
        if num_measures >= 24:
            if start % 4 == 1 and start >= 4 and norm_energies[start - 1] >= 0.50:
                start -= 1
            elif start % 4 == 3 and start + 1 < end:
                start += 1
            if (end + 1) % 4 == 1 and end - 1 > start:
                end -= 1
            elif (end + 1) % 4 == 3 and end + 1 < num_measures and norm_energies[end + 1] >= 0.50:
                end += 1

        # Trim any leading quiet/empty measures inside a Go-Go block
        while start < end and norm_energies[start] < 0.42:
            start += 1
        while end > start and norm_energies[end] < 0.35:
            end -= 1

        # Avoid starting Go-Go Time during a purely instrumental opening riff on vocal songs (>= 32 bars):
        # if Demucs detected vocals in the song and this early block (start < 16) is purely instrumental, skip it!
        has_vocals_in_song = bool(measure_active_layers and ("vocals" in measure_active_layers))
        if has_vocals_in_song and num_measures >= 32 and start < 16:
            seg_layers = measure_active_layers[start : end + 1] if measure_active_layers else []
            if seg_layers and seg_layers.count("vocals") < len(seg_layers) * 0.4:
                continue

        # Avoid starting Go-Go Time right at measure 0 on full songs
        if start < 4 and num_measures >= 24:
            start = max(start, 4)
        elif start == 0 and num_measures >= 12 and (end - start + 1) > min_gogo_len:
            start = 2

        if end - start + 1 >= min_gogo_len:
            cleaned.append((start, end))

    # Deduplicate overlapping spans
    dedup: List[Tuple[int, int]] = []
    for start, end in sorted(cleaned):
        if dedup and start <= dedup[-1][1] + 1:
            dedup[-1] = (dedup[-1][0], max(dedup[-1][1], end))
        else:
            dedup.append((start, end))
    cleaned = dedup

    # Guarantee distinct multi-chorus Go-Go spans on long songs (>= 64 measures: 2 spans; >= 144 measures: up to 3)
    target_spans = 3 if num_measures >= 144 else (2 if num_measures >= 64 else 1)
    if num_measures >= 64 and 1 <= len(cleaned) < target_spans:
        span_len = 16 if num_measures >= 128 else (12 if num_measures >= 80 else 8)
        while len(cleaned) < target_spans:
            best_span: Optional[Tuple[int, int]] = None
            best_val = 0.0
            for cand_s in range(8, num_measures - span_len - 4, 4):
                cand_e = cand_s + span_len - 1
                # Require at least 8 measures separation from every existing Go-Go span
                if any(not (cand_e < s_ex - 8 or cand_s > e_ex + 8) for s_ex, e_ex in cleaned):
                    continue
                seg_e = norm_energies[cand_s : cand_e + 1]
                if float(np.min(seg_e)) < 0.42:
                    continue
                val = float(np.mean(blended[cand_s : cand_e + 1]))
                if val > best_val:
                    best_val = val
                    best_span = (cand_s, cand_e)
            if best_span is not None and best_val >= 0.48:
                cleaned = sorted(cleaned + [best_span], key=lambda r: r[0])
            else:
                break

    # Cap total Go-Go coverage at ~45% so Verse-vs-Chorus dynamics stay thrilling.
    # Trim oversized spans to their highest-energy core instead of dropping an entire chorus!
    has_vocals_in_song = bool(measure_active_layers and ("vocals" in measure_active_layers))

    def _span_priority(r: Tuple[int, int]) -> float:
        s_r, e_r = r
        base_sc = float(np.mean(norm_chorus[s_r : e_r + 1]))
        if has_vocals_in_song and measure_active_layers:
            seg_l = measure_active_layers[s_r : e_r + 1]
            vox_frac = seg_l.count("vocals") / float(max(1, len(seg_l)))
            base_sc += 0.12 * vox_frac
        # Mildly favor fuller chorus blocks (>=8 bars) over tiny 4-bar blips
        if (e_r - s_r + 1) >= 8:
            base_sc += 0.05
        return base_sc

    max_gogo_bars = max(min_gogo_len, int(num_measures * 0.45))
    total_gogo = sum(e - s + 1 for s, e in cleaned)
    if total_gogo > int(num_measures * 0.48) and cleaned:
        ranked = sorted(cleaned, key=_span_priority, reverse=True)
        selected: List[Tuple[int, int]] = []
        acc = 0
        for s_r, e_r in ranked:
            length = e_r - s_r + 1
            if acc + length <= max_gogo_bars:
                selected.append((s_r, e_r))
                acc += length
            else:
                rem = max_gogo_bars - acc
                if rem >= min_gogo_len:
                    # Pick the strongest contiguous `rem`-bar core inside [s_r, e_r]
                    best_sub_s = s_r
                    best_sub_val = -1.0
                    for sub_s in range(s_r, e_r - rem + 2):
                        sub_val = float(np.mean(norm_chorus[sub_s : sub_s + rem]))
                        if sub_val > best_sub_val:
                            best_sub_val = sub_val
                            best_sub_s = sub_s
                    selected.append((best_sub_s, best_sub_s + rem - 1))
                    acc += rem
                    break
        cleaned = sorted(selected, key=lambda r: r[0])

    # Ensure full-length songs (>= 24 bars) don't collapse to a tiny <18% Go-Go sliver;
    # on long songs (>= 72 bars) split the fallback into 2-3 distinct chorus chunks instead of 1 giant 48-bar block!
    min_target_bars = max(min_gogo_len, int(math.ceil(num_measures * 0.22)))
    total_gogo = sum(e - s + 1 for s, e in cleaned)
    if num_measures >= 24 and total_gogo < int(num_measures * 0.19):
        if num_measures >= 72 and min_target_bars >= 24:
            n_chunks = min(3, max(2, int(round(min_target_bars / 16.0))))
            chunk_len = max(8, min(20, int(round(min_target_bars / float(n_chunks)))))
            picked: List[Tuple[int, int]] = []
            for _ in range(n_chunks):
                best_s = -1
                best_v = -1.0
                for cand_s in range(4, max(5, num_measures - chunk_len - 2), 4):
                    cand_e = cand_s + chunk_len - 1
                    if any(not (cand_e < ps - 8 or cand_s > pe + 8) for ps, pe in picked):
                        continue
                    if float(np.mean(norm_energies[cand_s : cand_e + 1])) < 0.42:
                        continue
                    val = _span_priority((cand_s, cand_e))
                    if val > best_v:
                        best_v = val
                        best_s = cand_s
                if best_s >= 0:
                    picked.append((best_s, best_s + chunk_len - 1))
                else:
                    break
            if picked:
                cleaned = sorted(picked, key=lambda r: r[0])
        if sum(e - s + 1 for s, e in cleaned) < int(num_measures * 0.19):
            span_len = min(max_gogo_bars, max(8, min_target_bars))
            best_s = -1
            best_v = -1.0
            for cand_s in range(4, max(5, num_measures - span_len + 1)):
                cand_e = cand_s + span_len - 1
                if float(np.mean(norm_energies[cand_s : cand_e + 1])) < 0.42:
                    continue
                val = _span_priority((cand_s, cand_e))
                if val > best_v:
                    best_v = val
                    best_s = cand_s
            if best_s >= 0:
                cleaned = [(best_s, best_s + span_len - 1)]

    return measure_energies, cleaned


def _compute_measure_similarities_and_groups(
    steps: List[GridStepFeature],
    chroma: np.ndarray,
    mfcc: np.ndarray,
    measure_active_layers: List[str],
    num_measures: int,
    subdivisions: int,
    measure_starts: List[float],
    default_measure_dur: float,
    frame_dur: float,
) -> Tuple[List[Optional[int]], List[float], List[int], List[float]]:
    """Build an all-pairs M x M measure self-similarity matrix (Onset + Chroma + MFCC) and phrase groups.

    Detects BOTH short-range riff repetitions (2/4/8 bars) AND long-range section repetitions
    (e.g., Verse 1 <-> Verse 2, Chorus 1 <-> Chorus 2) while strictly matching active layers
    (never cloning an instrumental intro onto a vocal verse!) and verifying rhythmic similarity.
    """
    n_frames = chroma.shape[1] if chroma.ndim == 2 else 0
    n_mfcc_frames = mfcc.shape[1] if mfcc.ndim == 2 else 0
    descriptors: List[Optional[np.ndarray]] = []
    onset_units: List[Optional[np.ndarray]] = []
    half_sims: List[float] = []

    for m in range(num_measures):
        chunk = steps[m * subdivisions : (m + 1) * subdivisions]
        if len(chunk) < subdivisions:
            descriptors.append(None)
            onset_units.append(None)
            half_sims.append(0.0)
            continue

        onset_vec = np.array([s.onset_strength for s in chunk], dtype=np.float64)
        rms_mean = float(np.mean([s.rms for s in chunk]))
        if rms_mean < 1e-4 or float(np.linalg.norm(onset_vec)) < 1e-6:
            descriptors.append(None)
            onset_units.append(None)
            half_sims.append(0.0)
            continue

        h1 = onset_vec[: subdivisions // 2]
        h2 = onset_vec[subdivisions // 2 :]
        n1, n2 = float(np.linalg.norm(h1)), float(np.linalg.norm(h2))
        h_sim = float(np.dot(h1, h2) / (n1 * n2)) if (n1 > 1e-6 and n2 > 1e-6) else 0.0
        half_sims.append(round(h_sim, 4))

        onset_unit = onset_vec / (float(np.linalg.norm(onset_vec)) + 1e-9)
        onset_units.append(onset_unit)

        t0 = measure_starts[m] if m < len(measure_starts) else m * default_measure_dur
        t1 = measure_starts[m + 1] if (m + 1) < len(measure_starts) else (t0 + default_measure_dur)
        f0 = max(0, min(n_frames - 1, int(round(t0 / frame_dur))))
        f1 = max(f0 + 1, min(n_frames, int(round(t1 / frame_dur))))

        if n_frames > 0 and f1 > f0:
            c_vec = np.mean(chroma[:, f0:f1], axis=1)
            c_norm = float(np.linalg.norm(c_vec))
            c_unit = (c_vec / c_norm) if c_norm > 1e-6 else np.zeros(12, dtype=np.float64)
        else:
            c_unit = np.zeros(12, dtype=np.float64)

        if n_mfcc_frames > 0 and f1 > f0:
            mf0 = max(0, min(n_mfcc_frames - 1, f0))
            mf1 = max(mf0 + 1, min(n_mfcc_frames, f1))
            m_vec = np.mean(mfcc[1:13, mf0:mf1], axis=1)
            m_norm = float(np.linalg.norm(m_vec))
            m_unit = (m_vec / m_norm) if m_norm > 1e-6 else np.zeros(12, dtype=np.float64)
        else:
            m_unit = np.zeros(12, dtype=np.float64)

        # Blend rhythmic profile (0.55) + harmonic chroma (0.28) + vocal/instrument timbre MFCC (0.17)
        desc = np.concatenate([
            onset_unit * math.sqrt(0.55),
            c_unit * math.sqrt(0.28),
            m_unit * math.sqrt(0.17),
        ])
        d_norm = float(np.linalg.norm(desc))
        descriptors.append(desc / d_norm if d_norm > 1e-9 else None)

    sim_mat = np.zeros((num_measures, num_measures), dtype=np.float64)
    onset_sim_mat = np.zeros((num_measures, num_measures), dtype=np.float64)
    valid_idxs = [i for i, d in enumerate(descriptors) if d is not None]
    if valid_idxs:
        mat = np.stack([descriptors[i] for i in valid_idxs], axis=0)  # type: ignore[arg-type]
        omat = np.stack([onset_units[i] for i in valid_idxs], axis=0)  # type: ignore[arg-type]
        sub_sim = mat @ mat.T
        sub_osim = omat @ omat.T
        for a_i, m_a in enumerate(valid_idxs):
            for b_i, m_b in enumerate(valid_idxs):
                sim_mat[m_a, m_b] = float(sub_sim[a_i, b_i])
                onset_sim_mat[m_a, m_b] = float(sub_osim[a_i, b_i])

    sim_refs: List[Optional[int]] = [None] * num_measures
    sim_scores: List[float] = [0.0] * num_measures
    phrase_group_ids: List[int] = [-1] * num_measures
    group_anchor: Dict[int, int] = {}
    group_size: Dict[int, int] = {}
    next_group_id = 0
    max_group_members = 4  # Prevents collapsing an entire 30-bar verse/chorus into 1 cookie-cutter bar!

    for m in range(num_measures):
        if descriptors[m] is None:
            continue
        cur_layer = measure_active_layers[m] if m < len(measure_active_layers) else "mixed"

        best_ref: Optional[int] = None
        best_rank_score = 0.0
        best_raw_sim = 0.0

        # 1. Exact 4-bar / 8-bar phrase repeats ONLY (never lag 1 or 2 inside the same 4-bar phrase,
        #    so bars 1, 2, 3, and 4 follow the actual vocal/lead melody instead of cloning bar 1!)
        for lag, lag_bonus in ((4, 0.04), (8, 0.03)):
            ref = m - lag
            if ref < 0 or descriptors[ref] is None:
                continue
            ref_layer = measure_active_layers[ref] if ref < len(measure_active_layers) else "mixed"
            if ref_layer != cur_layer:
                continue
            if onset_sim_mat[m, ref] < 0.85:
                continue
            raw_sim = float(sim_mat[m, ref])
            if raw_sim >= 0.87 and raw_sim + lag_bonus > best_rank_score:
                best_rank_score = raw_sim + lag_bonus
                best_raw_sim = raw_sim
                best_ref = ref

        # 2. Long-range section matching (Chorus 1 -> Chorus 2, Verse 1 -> Verse 2, lag >= 16 bars)
        #    Strictly matches same active layer, strong rhythmic similarity (>=0.84), and 2-bar context (>=0.86)
        if m >= 20:
            for ref in range(4, m - 15):
                if descriptors[ref] is None or (ref % 4) != (m % 4):
                    continue
                ref_layer = measure_active_layers[ref] if ref < len(measure_active_layers) else "mixed"
                if ref_layer != cur_layer:
                    continue
                if onset_sim_mat[m, ref] < 0.84:
                    continue
                s0 = float(sim_mat[m, ref])
                if s0 < 0.86:
                    continue
                ctx_sims = [s0]
                if m + 1 < num_measures and ref + 1 < m and descriptors[m + 1] is not None and descriptors[ref + 1] is not None:
                    ctx_sims.append(float(sim_mat[m + 1, ref + 1]))
                if m - 1 >= 0 and ref - 1 >= 0 and descriptors[m - 1] is not None and descriptors[ref - 1] is not None:
                    ctx_sims.append(float(sim_mat[m - 1, ref - 1]))
                ctx_avg = float(np.mean(ctx_sims))
                if ctx_avg >= 0.86 and (ctx_avg + 0.05) > best_rank_score:
                    best_rank_score = ctx_avg + 0.05
                    best_raw_sim = ctx_avg
                    best_ref = ref

        sim_refs[m] = best_ref
        sim_scores[m] = round(best_raw_sim, 4)

        # Anti-transitive grouping: ONLY join `best_ref`'s group if `m` directly matches the group's
        # root anchor (>= 0.88 cosine, >= 0.85 onset) AND the group has fewer than `max_group_members` bars!
        joined_group = False
        if best_ref is not None and best_raw_sim >= 0.86:
            cand_gid = phrase_group_ids[best_ref]
            if cand_gid >= 0:
                root_m = group_anchor[cand_gid]
                if (
                    group_size.get(cand_gid, 0) < max_group_members
                    and float(sim_mat[m, root_m]) >= 0.88
                    and float(onset_sim_mat[m, root_m]) >= 0.85
                ):
                    phrase_group_ids[m] = cand_gid
                    group_size[cand_gid] = group_size.get(cand_gid, 1) + 1
                    joined_group = True

        if not joined_group:
            phrase_group_ids[m] = next_group_id
            group_anchor[next_group_id] = m
            group_size[next_group_id] = 1
            next_group_id += 1

    return sim_refs, sim_scores, phrase_group_ids, half_sims


def _detect_triplet_measures(
    peak_times: np.ndarray,
    measure_starts: List[float],
    measure_durs: List[float],
    combined_onset: np.ndarray,
    rms: np.ndarray,
    centroid: np.ndarray,
    bandwidth: np.ndarray,
    high_low_ratio: np.ndarray,
    perc_norm: np.ndarray,
    harm_norm: np.ndarray,
    kick_norm: np.ndarray,
    snare_norm: np.ndarray,
    melody_bright_arr: np.ndarray,
    frame_dur: float,
) -> Tuple[List[bool], List[Tuple[bool, bool, bool, bool]], Dict[int, List[GridStepFeature]]]:
    """Compare onset quantization error on a 16-step straight grid vs a 12-step triplet grid per measure AND per beat.

    Detects:
      - Full-bar triplets (all 4 beats triplet -> crisp 12-step bar)
      - Per-beat triplets (1..3 beats triplet -> authentic 48-step poly-subdivision hybrid bar like ANiMA / Night of Knights!)
    """
    num_measures = len(measure_starts)
    n_frames = len(combined_onset)
    is_triplet: List[bool] = [False] * num_measures
    beat_triplets: List[Tuple[bool, bool, bool, bool]] = [(False, False, False, False)] * num_measures
    triplet_steps: Dict[int, List[GridStepFeature]] = {}

    if len(peak_times) == 0 or num_measures == 0:
        return is_triplet, beat_triplets, triplet_steps

    for m in range(num_measures):
        t0 = measure_starts[m]
        m_dur = measure_durs[m]
        t1 = t0 + m_dur
        lo_i = int(np.searchsorted(peak_times, t0, side="left"))
        hi_i = int(np.searchsorted(peak_times, t1, side="left"))
        m_peaks = peak_times[lo_i:hi_i]
        if len(m_peaks) < 3:
            continue

        rel = (m_peaks - t0) / m_dur
        err_16 = np.abs(rel * 16.0 - np.round(rel * 16.0)) / 16.0
        err_12 = np.abs(rel * 12.0 - np.round(rel * 12.0)) / 12.0

        triplet_slots = np.round(rel * 12.0).astype(int) % 12
        non_quarter_triplets = int(np.sum((triplet_slots % 3) != 0))
        if non_quarter_triplets < 1:
            continue

        mean_16 = float(np.mean(err_16))
        mean_12 = float(np.mean(err_12))
        whole_bar_triplet = (
            len(m_peaks) >= 4
            and non_quarter_triplets >= 3
            and mean_12 < mean_16 * 0.76
            and mean_12 < (0.22 / 12.0)
        )

        # Evaluate each of the 4 beats independently for per-beat 48-step poly-subdivision!
        b_flags = [False, False, False, False]
        if whole_bar_triplet:
            b_flags = [True, True, True, True]
        else:
            for b in range(4):
                b_lo = b * 0.25
                b_hi = (b + 1) * 0.25
                b_mask = (rel >= b_lo) & (rel < b_hi)
                if int(np.sum(b_mask)) < 2:
                    continue
                rel_b = (rel[b_mask] - b_lo) * 4.0  # in [0, 1) within this beat
                e12_b = np.abs(rel_b * 3.0 - np.round(rel_b * 3.0)) / 3.0
                e16_b = np.abs(rel_b * 4.0 - np.round(rel_b * 4.0)) / 4.0
                # Non-downbeat triplet peaks must land cleanly near 1/3 or 2/3 of the beat
                trip_only_mask = (np.abs(rel_b - (1.0 / 3.0)) <= 0.068) | (np.abs(rel_b - (2.0 / 3.0)) <= 0.068)
                n_trip_only = int(np.sum(trip_only_mask))
                if n_trip_only < 1:
                    continue
                me12 = float(np.mean(e12_b))
                me16 = float(np.mean(e16_b))
                to_e12 = float(np.mean(e12_b[trip_only_mask]))
                to_e16 = float(np.mean(e16_b[trip_only_mask]))
                if me12 < me16 * 0.62 and me12 < 0.058 and to_e12 < to_e16 * 0.58:
                    b_flags[b] = True

        if whole_bar_triplet or any(b_flags):
            is_triplet[m] = True
            beat_triplets[m] = (b_flags[0], b_flags[1], b_flags[2], b_flags[3])
            step_dur_12 = m_dur / 12.0
            half_win = max(1, int(round((0.42 * step_dur_12) / frame_dur)))
            m_steps: List[GridStepFeature] = []
            for s_idx in range(12):
                t_step = t0 + s_idx * step_dur_12
                c_frame = int(round((t_step + ONSET_LATENCY_COMP_SEC) / frame_dur))
                if c_frame < 0 or c_frame >= n_frames:
                    m_steps.append(
                        GridStepFeature(
                            measure_index=m,
                            step_index=s_idx,
                            time_sec=round(t_step, 4),
                            onset_strength=0.0,
                            is_onset_peak=False,
                            rms=0.0,
                            spectral_centroid=0.0,
                            spectral_bandwidth=0.0,
                            high_low_ratio=0.0,
                        )
                    )
                    continue
                lo_f = max(0, c_frame - half_win)
                hi_f = min(n_frames, c_frame + half_win + 1)
                best_f = lo_f + int(np.argmax(combined_onset[lo_f:hi_f]))
                best_o = float(combined_onset[best_f])
                # Check if any peak landed in this 12th slot
                has_peak = bool(np.any(np.abs(m_peaks - t_step) <= 0.45 * step_dur_12))
                sp_hi = min(n_frames, best_f + 2)
                rms_hi = min(n_frames, best_f + half_win + 1)
                m_steps.append(
                    GridStepFeature(
                        measure_index=m,
                        step_index=s_idx,
                        time_sec=round(t_step, 4),
                        onset_strength=best_o,
                        is_onset_peak=has_peak,
                        rms=float(np.mean(rms[best_f:rms_hi])) if rms_hi > best_f else float(rms[best_f]),
                        spectral_centroid=float(np.mean(centroid[best_f:sp_hi])),
                        spectral_bandwidth=float(np.mean(bandwidth[best_f:sp_hi])),
                        high_low_ratio=float(np.mean(high_low_ratio[best_f:sp_hi])),
                        perc_onset=float(np.max(perc_norm[lo_f:hi_f])),
                        harm_onset=float(np.max(harm_norm[lo_f:hi_f])),
                        kick_energy=float(np.max(kick_norm[lo_f:hi_f])),
                        snare_energy=float(np.max(snare_norm[lo_f:hi_f])),
                        melody_brightness=float(np.mean(melody_bright_arr[best_f:sp_hi])),
                    )
                )
            triplet_steps[m] = m_steps

    return is_triplet, beat_triplets, triplet_steps


def analyze_audio(
    audio_path: Path,
    config: Optional[ChartConfig] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> AnalysisResult:
    """Analyze audio.ogg with Demucs 4-stem (or fast HPSS fallback), zero-drift BPM/downbeat, and phrase grouping."""
    config = config or ChartConfig()
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found for analysis: {audio_path}")

    if progress_callback:
        progress_callback(0.45, "Loading audio.ogg for stem separation, beat, and timbre analysis...")

    y, sr = librosa.load(str(audio_path), sr=ANALYSIS_SR, mono=True)
    duration_sec = float(len(y) / float(sr)) if len(y) > 0 else 0.0

    if len(y) == 0 or duration_sec < 0.1:
        raise ValueError(f"Audio file '{audio_path}' is empty or too short to analyze.")

    # Optional Demucs (htdemucs) 4-stem separation (vocals, drums, bass, other) with clean HPSS fallback
    stems: Optional[Dict[str, np.ndarray]] = None
    if config.stem_mode != "fast":
        stems = separate_stems_demucs(audio_path, target_sr=sr, progress_callback=progress_callback)

    stem_backend = "demucs" if stems is not None else "hpss"

    if progress_callback:
        label = "Demucs 4-stem (vocals/drums/bass/other)" if stem_backend == "demucs" else "HPSS (fast)"
        progress_callback(0.56, f"Extracting {label} features and locking zero-drift BPM...")

    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    onset_full = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    low_mask = (freqs >= 30.0) & (freqs <= 350.0)
    high_mask = (freqs >= 1800.0) & (freqs <= 10500.0)

    def _mel_stem_onset(S_stem: np.ndarray, fmin: float, fmax: float, top_db: float = 45.0) -> np.ndarray:
        """Compute artifact-resistant stem onset strength via mel-scaled power spectrogram capped at top_db=45 dB."""
        power = S_stem ** 2
        if float(np.max(power)) <= 1e-10:
            return np.zeros(S_stem.shape[1], dtype=np.float64)
        mel_p = librosa.feature.melspectrogram(
            S=power, sr=sr, n_mels=64, fmin=fmin, fmax=min(fmax, sr * 0.49)
        )
        mel_db = librosa.power_to_db(mel_p, ref=np.max, top_db=top_db)
        return librosa.onset.onset_strength(S=mel_db, sr=sr, hop_length=HOP_LENGTH)

    if stems is not None:
        # True 4-stem Demucs feature extraction with mel-scaled top_db=45 dB onset envelopes!
        y_drums = stems["drums"]
        y_bass = stems["bass"]
        y_other = stems["other"]
        y_vocals = stems["vocals"]

        S_drums = np.abs(librosa.stft(y_drums, n_fft=N_FFT, hop_length=HOP_LENGTH))
        S_vocals = np.abs(librosa.stft(y_vocals, n_fft=N_FFT, hop_length=HOP_LENGTH))
        S_other = np.abs(librosa.stft(y_other, n_fft=N_FFT, hop_length=HOP_LENGTH))
        S_bass = np.abs(librosa.stft(y_bass, n_fft=N_FFT, hop_length=HOP_LENGTH))

        # Vocal fundamentals live in 80-4000 Hz; drums & other span 30-10000 Hz; top_db=45 kills -50 dB bleed!
        onset_drums = _mel_stem_onset(S_drums, fmin=30.0, fmax=10000.0, top_db=45.0)
        onset_vocals = _mel_stem_onset(S_vocals, fmin=80.0, fmax=4000.0, top_db=45.0)
        onset_other = _mel_stem_onset(S_other, fmin=30.0, fmax=10000.0, top_db=45.0)

        n_frames = min(
            len(onset_full),
            len(onset_drums),
            len(onset_vocals),
            len(onset_other),
            S.shape[1],
            S_drums.shape[1],
            S_vocals.shape[1],
            S_other.shape[1],
            S_bass.shape[1],
        )
        S = S[:, :n_frames]
        S_drums = S_drums[:, :n_frames]
        S_vocals = S_vocals[:, :n_frames]
        S_other = S_other[:, :n_frames]
        S_bass = S_bass[:, :n_frames]
        onset_full = onset_full[:n_frames]
        onset_drums = onset_drums[:n_frames]
        onset_vocals = onset_vocals[:n_frames]
        onset_other = onset_other[:n_frames]

        perc_norm = onset_drums / (float(np.max(onset_drums)) + 1e-9)
        vocal_onset_norm = onset_vocals / (float(np.max(onset_vocals)) + 1e-9)
        other_onset_norm = onset_other / (float(np.max(onset_other)) + 1e-9)
        harm_norm = np.maximum(vocal_onset_norm, other_onset_norm * 0.85)
        full_norm = onset_full / (float(np.max(onset_full)) + 1e-9)

        # Pure drum-stem kick (30-160 Hz) and snare/hi-hat/rim (220-2500 Hz + 3000-8500 Hz)
        kick_mask = (freqs >= 30.0) & (freqs <= 160.0)
        snare_mask = ((freqs >= 220.0) & (freqs <= 2500.0)) | ((freqs >= 3000.0) & (freqs <= 8500.0))
        kick_raw = np.sqrt(np.mean(S_drums[kick_mask, :] ** 2, axis=0)) if np.any(kick_mask) else np.zeros(n_frames)
        snare_raw = np.sqrt(np.mean(S_drums[snare_mask, :] ** 2, axis=0)) if np.any(snare_mask) else np.zeros(n_frames)
        kick_norm = kick_raw / (float(np.percentile(kick_raw, 95)) + 1e-9)
        snare_norm = snare_raw / (float(np.percentile(snare_raw, 95)) + 1e-9)

        vocal_rms_arr = librosa.feature.rms(S=S_vocals, frame_length=N_FFT, hop_length=HOP_LENGTH)[0][:n_frames]
        # Fast vocal pitch contour tracking (log-frequency centroid in vocal band 100..1400 Hz) -> pitch jumps
        v_band = (freqs >= 100.0) & (freqs <= 1400.0)
        v_freqs = freqs[v_band]
        v_pow = S_vocals[v_band, :] ** 2
        v_sum = np.sum(v_pow, axis=0) + 1e-9
        v_pitch_hz = np.sum(v_freqs[:, None] * v_pow, axis=0) / v_sum
        v_semitones = 12.0 * np.log2(np.maximum(80.0, v_pitch_hz) / 220.0)
        v_semitones_smooth = gaussian_filter1d(v_semitones, sigma=1.5)
        v_diff = np.diff(v_semitones_smooth, prepend=v_semitones_smooth[0])
        vocal_pitch_jump_arr = np.clip(v_diff / 3.5, -1.0, 1.0)

        # Clean harmonic stem for chord chroma & melody brightness
        S_harm = S_other + S_vocals
        harm_centroid = librosa.feature.spectral_centroid(S=S_harm + 1e-6, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)[0][:n_frames]
        S_chroma_src = S_other + S_bass

        # Tempo envelope uses Demucs drum stem + full mix when drums are active, and gracefully
        # shifts to orchestral/melodic stems on drumless acoustic/classical recordings (e.g., Lumière).
        drum_rms_global = float(np.sqrt(np.mean(y_drums**2)))
        total_rms_global = float(np.sqrt(np.mean(y**2)))
        drums_active_weight = float(np.clip((drum_rms_global / (total_rms_global + 1e-6) - 0.03) / 0.12, 0.0, 1.0))
        melodic_tempo_env = 0.52 * other_onset_norm + 0.30 * full_norm + 0.18 * vocal_onset_norm
        tempo_env = (
            drums_active_weight * (0.72 * perc_norm + 0.28 * full_norm)
            + (1.0 - drums_active_weight) * melodic_tempo_env
        )
        onset_scale_ref = float(max(1.0, np.percentile(onset_full, 95)))
        # Per-frame vocal activity ratio determines whether frame follows vocal melody or instrumental lead+drums
        rms_total_tmp = librosa.feature.rms(S=S, frame_length=N_FFT, hop_length=HOP_LENGTH)[0][:n_frames]
        v_rms_floor = float(np.percentile(vocal_rms_arr, 50)) * 0.65 + 1e-4
        vocal_active_weight = np.clip(
            (vocal_rms_arr / (rms_total_tmp + 1e-6) - 0.16) / 0.20, 0.0, 1.0
        ) * (vocal_rms_arr >= v_rms_floor)
        inst_onset = (
            drums_active_weight * (0.55 * perc_norm + 0.45 * other_onset_norm)
            + (1.0 - drums_active_weight) * (0.70 * other_onset_norm + 0.30 * full_norm)
        )
        vox_onset = (
            drums_active_weight * (0.52 * vocal_onset_norm + 0.30 * perc_norm + 0.18 * other_onset_norm)
            + (1.0 - drums_active_weight) * (0.62 * vocal_onset_norm + 0.38 * other_onset_norm)
        )
        combined_onset = ((1.0 - vocal_active_weight) * inst_onset + vocal_active_weight * vox_onset) * onset_scale_ref
    else:
        # Fast CPU-only STFT HPSS fallback (margin=3.0) with mel-scaled top_db=45 dB onset envelopes
        drums_active_weight = 1.0
        S_harm, S_perc = librosa.decompose.hpss(S, margin=3.0)
        onset_perc = _mel_stem_onset(S_perc, fmin=30.0, fmax=10000.0, top_db=45.0)
        onset_harm = _mel_stem_onset(S_harm, fmin=80.0, fmax=6000.0, top_db=45.0)
        n_frames = min(len(onset_full), len(onset_perc), len(onset_harm), S.shape[1])
        onset_full = onset_full[:n_frames]
        onset_perc = onset_perc[:n_frames]
        onset_harm = onset_harm[:n_frames]
        S = S[:, :n_frames]
        S_harm = S_harm[:, :n_frames]
        S_perc = S_perc[:, :n_frames]

        perc_norm = onset_perc / (float(np.max(onset_perc)) + 1e-9)
        harm_norm = onset_harm / (float(np.max(onset_harm)) + 1e-9)
        full_norm = onset_full / (float(np.max(onset_full)) + 1e-9)
        vocal_onset_norm = np.zeros(n_frames, dtype=np.float64)
        other_onset_norm = harm_norm
        vocal_rms_arr = np.zeros(n_frames, dtype=np.float64)
        vocal_pitch_jump_arr = np.zeros(n_frames, dtype=np.float64)

        kick_mask = (freqs >= 35.0) & (freqs <= 230.0)
        snare_mask = (freqs >= 1200.0) & (freqs <= 9500.0)
        kick_raw = np.sqrt(np.mean(S_perc[kick_mask, :] ** 2, axis=0)) if np.any(kick_mask) else np.zeros(n_frames)
        snare_raw = np.sqrt(np.mean(S_perc[snare_mask, :] ** 2, axis=0)) if np.any(snare_mask) else np.zeros(n_frames)
        kick_norm = kick_raw / (float(np.percentile(kick_raw, 95)) + 1e-9)
        snare_norm = snare_raw / (float(np.percentile(snare_raw, 95)) + 1e-9)

        harm_centroid = librosa.feature.spectral_centroid(S=S_harm + 1e-6, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)[0][:n_frames]
        S_chroma_src = S_harm
        tempo_env = 0.60 * perc_norm + 0.40 * full_norm
        combined_onset = (0.45 * perc_norm + 0.35 * harm_norm + 0.20 * full_norm) * float(
            max(1.0, np.percentile(onset_full, 95))
        )

    rms = librosa.feature.rms(S=S, frame_length=N_FFT, hop_length=HOP_LENGTH)[0][:n_frames]
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)[0][:n_frames]
    bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)[0][:n_frames]

    low_energy = np.mean(S[low_mask, :] ** 2, axis=0) if np.any(low_mask) else np.zeros(n_frames)
    high_energy = np.mean(S[high_mask, :] ** 2, axis=0) if np.any(high_mask) else np.zeros(n_frames)
    high_low_ratio = (high_energy + 1e-9) / (low_energy + 1e-9)

    hc_p10 = float(np.percentile(harm_centroid, 10))
    hc_p90 = float(np.percentile(harm_centroid, 90))
    melody_bright_arr = np.clip((harm_centroid - hc_p10) / max(1e-6, hc_p90 - hc_p10), 0.0, 1.0)

    bass_diff = np.maximum(0.0, np.diff(np.log1p(low_energy * 100.0), prepend=0.0))
    bass_diff = gaussian_filter1d(bass_diff / (float(np.max(bass_diff)) + 1e-9), sigma=1.0)

    chroma = librosa.feature.chroma_stft(S=S_chroma_src**2, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)[:, :n_frames]
    chroma_diff = np.sum(np.maximum(0.0, np.diff(chroma, axis=1, prepend=chroma[:, :1])), axis=0)
    chroma_diff = gaussian_filter1d(chroma_diff / (float(np.max(chroma_diff)) + 1e-9), sigma=1.5)

    # MFCCs for all-pairs Chorus 1 <-> Chorus 2 vocal/instrumentation similarity
    mel_S = librosa.feature.melspectrogram(S=(S_harm if stems is not None else S) ** 2, sr=sr, n_mels=40)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel_S + 1e-9), n_mfcc=13)[:, :n_frames]

    attack_env, attack_dt = _compute_waveform_attack_env(y, sr)

    bpm, beat_phi = _detect_precise_bpm_and_phase(
        tempo_env, sr, HOP_LENGTH, bpm_override=config.bpm_override
    )
    beat_phi, applied_attack_delta = _refine_phase_with_waveform_attack(
        attack_env, attack_dt, bpm, beat_phi
    )

    first_beat_sec = _detect_first_beat_sec(
        combined_onset, rms, bass_diff, chroma_diff, sr, HOP_LENGTH, bpm, beat_phi
    )
    offset_sec = calculate_tja_offset(first_beat_sec, config.offset_adjust_sec)
    demo_start_sec = _estimate_demo_start(rms, sr, HOP_LENGTH, duration_sec)

    if progress_callback:
        progress_callback(0.68, f"Quantizing melody & drum features onto 16th-note grid ({bpm:.2f} BPM)...")

    subdivisions = config.subdivisions_per_measure
    beat_dur = 60.0 / bpm
    measure_dur = 4.0 * beat_dur
    step_dur_default = measure_dur / float(subdivisions)
    frame_dur = HOP_LENGTH / float(sr)

    # Check for a genuine structural slow ballad intro (e.g., 80 -> 128 BPM) or same-BPM phase-jump intro
    intro_perc_signal = perc_norm * drums_active_weight
    slow_intro = None
    phase_jump_intro = None
    if config.bpm_override is None:
        slow_intro = _detect_slow_intro_bpm_change(
            tempo_env,
            intro_perc_signal,
            rms,
            sr,
            HOP_LENGTH,
            bpm,
            beat_phi,
            duration_sec,
            bass_diff=bass_diff,
            chroma_diff=chroma_diff,
        )
        if slow_intro is None:
            phase_jump_intro = _detect_intro_phase_jump_bpm_change(
                tempo_env,
                full_norm,
                intro_perc_signal,
                rms,
                sr,
                HOP_LENGTH,
                bpm,
                duration_sec,
                attack_env=attack_env,
                attack_dt=attack_dt,
                bass_diff=bass_diff,
                chroma_diff=chroma_diff,
            )

    if slow_intro is not None:
        applied_attack_delta = 0.0
        bpm, first_beat_sec, measure_bpm_changes, measure_starts, num_measures = slow_intro
        offset_sec = calculate_tja_offset(first_beat_sec, config.offset_adjust_sec)
        beat_dur = 60.0 / bpm
        measure_dur = 4.0 * beat_dur
        if config.offset_adjust_sec != 0.0:
            measure_starts = [t + config.offset_adjust_sec for t in measure_starts]
    elif phase_jump_intro is not None:
        bpm, first_beat_sec, measure_bpm_changes, measure_starts, num_measures, applied_attack_delta = phase_jump_intro
        offset_sec = calculate_tja_offset(first_beat_sec, config.offset_adjust_sec)
        beat_dur = 60.0 / bpm
        measure_dur = 4.0 * beat_dur
        if config.offset_adjust_sec != 0.0:
            measure_starts = [t + config.offset_adjust_sec for t in measure_starts]
    else:
        # Allow negative grid_origin (positive TJA OFFSET:) so 2-3 beat pickups pad Measure 0 cleanly while
        # locking Bar 1 and all subsequent bar lines strictly to the true detected Beat 1 downbeat!
        grid_origin = -offset_sec
        remaining = max(step_dur_default, duration_sec - grid_origin)
        num_measures = max(1, int(math.ceil(remaining / measure_dur)))

        # Detect mid-song tempo drift (emits #BPMCHANGE only if live/acoustic recording genuinely drifts >28ms)
        if config.bpm_override is None:
            measure_bpm_changes, measure_starts = _detect_mid_song_bpm_drift(
                tempo_env, sr, HOP_LENGTH, bpm, grid_origin, num_measures
            )
            rubato_grid = _detect_live_rubato_beat_grid(
                tempo_env,
                sr,
                HOP_LENGTH,
                bpm,
                measure_starts,
                measure_bpm_changes,
                duration_sec,
                rms=rms,
                bass_diff=bass_diff,
                chroma_diff=chroma_diff,
            )
            if rubato_grid is not None:
                applied_attack_delta = max(0.0, ONSET_LATENCY_COMP_SEC - 0.012)
                bpm, measure_bpm_changes, measure_starts, num_measures = rubato_grid
                first_beat_sec = round(measure_starts[0], 4)
                offset_sec = calculate_tja_offset(first_beat_sec, config.offset_adjust_sec)
                beat_dur = 60.0 / bpm
                measure_dur = 4.0 * beat_dur
                if config.offset_adjust_sec != 0.0:
                    measure_starts = [t + config.offset_adjust_sec for t in measure_starts]
        else:
            measure_bpm_changes = {}
            measure_starts = [grid_origin + m * measure_dur for m in range(num_measures)]

    effective_onset_latency = max(0.0, ONSET_LATENCY_COMP_SEC - applied_attack_delta)

    # Build exact per-step timestamps respecting any #BPMCHANGE corrections
    step_times: List[float] = []
    step_durs: List[float] = []
    measure_durs: List[float] = []
    cur_bpm = bpm
    for m in range(num_measures):
        if m in measure_bpm_changes:
            cur_bpm = measure_bpm_changes[m]
        m_start_t = measure_starts[m]
        m_dur_cur = 4.0 * (60.0 / cur_bpm)
        measure_durs.append(m_dur_cur)
        m_step_dur = m_dur_cur / float(subdivisions)
        for s in range(subdivisions):
            step_times.append(m_start_t + s * m_step_dur)
            step_durs.append(m_step_dur)

    total_steps = len(step_times)
    step_times_arr = np.array(step_times, dtype=np.float64)

    peak_frames = librosa.onset.onset_detect(
        onset_envelope=combined_onset,
        sr=sr,
        hop_length=HOP_LENGTH,
        backtrack=False,
        units="frames",
    )
    peak_times = np.array(
        [max(0.0, int(pf) * frame_dur - effective_onset_latency) for pf in peak_frames if 0 <= int(pf) < n_frames],
        dtype=np.float64,
    )
    slot_peak_frame: dict[int, Tuple[int, float]] = {}
    for pf in peak_frames:
        pf_int = int(pf)
        if pf_int < 0 or pf_int >= n_frames:
            continue
        t_peak = max(0.0, pf_int * frame_dur - effective_onset_latency)
        slot_idx = int(np.searchsorted(step_times_arr, t_peak))
        # Compare slot_idx and slot_idx - 1 for closest match
        best_slot = slot_idx
        if slot_idx >= total_steps:
            best_slot = total_steps - 1
        elif slot_idx > 0 and abs(t_peak - step_times_arr[slot_idx - 1]) < abs(t_peak - step_times_arr[slot_idx]):
            best_slot = slot_idx - 1
        if 0 <= best_slot < total_steps and abs(t_peak - step_times_arr[best_slot]) <= 0.48 * step_durs[best_slot]:
            strength = float(combined_onset[pf_int])
            prev = slot_peak_frame.get(best_slot)
            if prev is None or strength > prev[1]:
                slot_peak_frame[best_slot] = (pf_int, strength)

    steps: List[GridStepFeature] = []
    for idx in range(total_steps):
        measure_idx = idx // subdivisions
        step_idx = idx % subdivisions
        t_step = step_times[idx]
        half_win_frames = max(1, int(round((0.42 * step_durs[idx]) / frame_dur)))
        center_frame = int(round((t_step + effective_onset_latency) / frame_dur))

        if center_frame < 0 or center_frame >= n_frames:
            steps.append(
                GridStepFeature(
                    measure_index=measure_idx,
                    step_index=step_idx,
                    time_sec=round(t_step, 4),
                    onset_strength=0.0,
                    is_onset_peak=False,
                    rms=0.0,
                    spectral_centroid=0.0,
                    spectral_bandwidth=0.0,
                    high_low_ratio=0.0,
                    perc_onset=0.0,
                    harm_onset=0.0,
                    kick_energy=0.0,
                    snare_energy=0.0,
                    melody_brightness=0.5,
                )
            )
            continue

        lo = max(0, center_frame - half_win_frames)
        hi = min(n_frames, center_frame + half_win_frames + 1)

        if idx in slot_peak_frame:
            best_frame, best_onset = slot_peak_frame[idx]
            is_peak = True
        else:
            local_slice = combined_onset[lo:hi]
            local_arg = int(np.argmax(local_slice)) if len(local_slice) else 0
            best_frame = lo + local_arg
            best_onset = float(combined_onset[best_frame])
            is_local_max = (
                best_frame > 0
                and best_frame < n_frames - 1
                and combined_onset[best_frame] >= combined_onset[best_frame - 1]
                and combined_onset[best_frame] >= combined_onset[best_frame + 1]
                and abs(best_frame - center_frame) <= max(1, half_win_frames // 2)
            )
            is_peak = bool(is_local_max and best_onset > 0.0)

        spec_lo = max(0, best_frame)
        spec_hi = min(n_frames, best_frame + 2)
        rms_hi = min(n_frames, best_frame + half_win_frames + 1)
        step_rms = float(np.mean(rms[spec_lo:rms_hi])) if rms_hi > spec_lo else float(rms[spec_lo])
        step_centroid = float(np.mean(centroid[spec_lo:spec_hi]))
        step_bandwidth = float(np.mean(bandwidth[spec_lo:spec_hi]))
        step_hlr = float(np.mean(high_low_ratio[spec_lo:spec_hi]))
        step_perc = float(np.max(perc_norm[lo:hi])) if hi > lo else float(perc_norm[spec_lo])
        step_harm = float(np.max(harm_norm[lo:hi])) if hi > lo else float(harm_norm[spec_lo])
        step_kick = float(np.max(kick_norm[lo:hi])) if hi > lo else float(kick_norm[spec_lo])
        step_snare = float(np.max(snare_norm[lo:hi])) if hi > lo else float(snare_norm[spec_lo])
        step_mb = float(np.mean(melody_bright_arr[spec_lo:spec_hi]))
        step_v_onset = float(np.max(vocal_onset_norm[lo:hi])) if hi > lo else float(vocal_onset_norm[spec_lo])
        step_v_rms = float(np.mean(vocal_rms_arr[spec_lo:rms_hi])) if rms_hi > spec_lo else float(vocal_rms_arr[spec_lo])
        step_v_jump = float(np.mean(vocal_pitch_jump_arr[spec_lo:spec_hi]))
        step_o_onset = float(np.max(other_onset_norm[lo:hi])) if hi > lo else float(other_onset_norm[spec_lo])

        steps.append(
            GridStepFeature(
                measure_index=measure_idx,
                step_index=step_idx,
                time_sec=round(t_step, 4),
                onset_strength=best_onset,
                is_onset_peak=is_peak,
                rms=step_rms,
                spectral_centroid=step_centroid,
                spectral_bandwidth=step_bandwidth,
                high_low_ratio=step_hlr,
                perc_onset=step_perc,
                harm_onset=step_harm,
                kick_energy=step_kick,
                snare_energy=step_snare,
                melody_brightness=step_mb,
                vocal_onset=step_v_onset,
                vocal_rms=step_v_rms,
                vocal_pitch_jump=step_v_jump,
                other_onset=step_o_onset,
                active_layer="mixed",
            )
        )

    # Determine per-measure active layer ("vocals" vs "instrumental") when Demucs separated vocals
    measure_active_layers: List[str] = []
    if stems is not None and num_measures > 0:
        all_v_rms = np.array([s.vocal_rms for s in steps if s.rms > 1e-5], dtype=np.float64)
        v_thresh = float(np.percentile(all_v_rms, 45)) * 0.85 if len(all_v_rms) else 0.01
        for m in range(num_measures):
            chunk = steps[m * subdivisions : (m + 1) * subdivisions]
            m_v = float(np.mean([s.vocal_rms for s in chunk])) if chunk else 0.0
            m_tot = float(np.mean([s.rms for s in chunk])) if chunk else 1e-6
            layer = "vocals" if (m_v >= v_thresh and (m_v / (m_tot + 1e-6)) >= 0.20) else "instrumental"
            measure_active_layers.append(layer)
            for s in chunk:
                s.active_layer = layer
    else:
        measure_active_layers = ["mixed"] * num_measures

    measure_energies, gogo_ranges = _detect_measure_energies_and_gogo(
        steps, num_measures, subdivisions, measure_active_layers=measure_active_layers
    )
    sim_refs, sim_scores, phrase_group_ids, half_sims = _compute_measure_similarities_and_groups(
        steps, chroma, mfcc, measure_active_layers, num_measures, subdivisions, measure_starts, measure_dur, frame_dur
    )
    measure_is_triplet, measure_beat_triplets, triplet_steps = _detect_triplet_measures(
        peak_times=peak_times,
        measure_starts=measure_starts,
        measure_durs=measure_durs,
        combined_onset=combined_onset,
        rms=rms,
        centroid=centroid,
        bandwidth=bandwidth,
        high_low_ratio=high_low_ratio,
        perc_norm=perc_norm,
        harm_norm=harm_norm,
        kick_norm=kick_norm,
        snare_norm=snare_norm,
        melody_bright_arr=melody_bright_arr,
        frame_dur=frame_dur,
    )

    active_steps = [s for s in steps if s.rms > 1e-5]
    if active_steps:
        centroids_arr = np.array([s.spectral_centroid for s in active_steps], dtype=np.float64)
        bandwidths_arr = np.array([s.spectral_bandwidth for s in active_steps], dtype=np.float64)
        rms_arr = np.array([s.rms for s in active_steps], dtype=np.float64)
        peak_onsets = np.array(
            [s.onset_strength for s in active_steps if s.is_onset_peak and s.onset_strength > 0],
            dtype=np.float64,
        )
        if len(peak_onsets) == 0:
            peak_onsets = np.array([s.onset_strength for s in active_steps], dtype=np.float64)

        median_centroid = float(np.median(centroids_arr))
        median_bandwidth = float(np.median(bandwidths_arr))
        rms_percentiles = {p: float(np.percentile(rms_arr, p)) for p in (10, 25, 50, 75, 85, 90, 95)}
        onset_percentiles = {
            p: float(np.percentile(peak_onsets, p)) for p in (10, 25, 40, 50, 60, 75, 85, 90, 95)
        }
    else:
        median_centroid = 1500.0
        median_bandwidth = 1500.0
        rms_percentiles = {p: 0.0 for p in (10, 25, 50, 75, 85, 90, 95)}
        onset_percentiles = {p: 0.0 for p in (10, 25, 40, 50, 60, 75, 85, 90, 95)}

    return AnalysisResult(
        bpm=bpm,
        first_beat_sec=first_beat_sec,
        offset_sec=offset_sec,
        demo_start_sec=demo_start_sec,
        duration_sec=round(duration_sec, 3),
        sample_rate=sr,
        num_measures=num_measures,
        subdivisions_per_measure=subdivisions,
        steps=steps,
        measure_energies=measure_energies,
        gogo_ranges=gogo_ranges,
        measure_bpm_changes=measure_bpm_changes,
        measure_similar_ref=sim_refs,
        measure_similar_score=sim_scores,
        phrase_group_ids=phrase_group_ids,
        measure_half_similarity=half_sims,
        measure_is_triplet=measure_is_triplet,
        measure_beat_triplets=measure_beat_triplets,
        triplet_steps=triplet_steps,
        stem_backend=stem_backend,
        measure_active_layers=measure_active_layers,
        demucs_stems=stems,
        median_centroid=median_centroid,
        median_bandwidth=median_bandwidth,
        rms_percentiles=rms_percentiles,
        onset_percentiles=onset_percentiles,
    )
