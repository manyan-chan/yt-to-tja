"""Step 2: Audio analysis, tempo/beat detection, offset calculation, Go-Go chorus detection, and 16th-note spectral extraction."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import librosa
import numpy as np

from yt_to_tja.config import AnalysisResult, ChartConfig, GridStepFeature
from yt_to_tja.utils import calculate_tja_offset

ProgressCallback = Callable[[float, str], None]

ANALYSIS_SR = 44100
HOP_LENGTH = 512
N_FFT = 2048


def _estimate_best_beat_phase(
    onset_env: np.ndarray,
    sr: int,
    hop_length: int,
    bpm: float,
    num_candidates: int = 100,
) -> Tuple[float, float]:
    """Find the phase offset phi in [0, beat_dur) that best aligns a constant-BPM grid to onsets.

    Returns (best_phi, best_normalized_score).
    """
    beat_dur = 60.0 / bpm
    frame_dur = hop_length / float(sr)
    n_frames = len(onset_env)
    if n_frames == 0:
        return 0.0, 0.0

    total_dur = n_frames * frame_dur
    best_phi = 0.0
    best_score = -1.0

    for i in range(num_candidates):
        phi = (i / float(num_candidates)) * beat_dur
        beat_times = np.arange(phi, total_dur, beat_dur)
        beat_frames = np.round(beat_times / frame_dur).astype(int)
        beat_frames = beat_frames[(beat_frames >= 0) & (beat_frames < n_frames)]
        if len(beat_frames) == 0:
            continue
        score = float(np.mean(onset_env[beat_frames]))
        half_times = beat_times + 0.5 * beat_dur
        half_frames = np.round(half_times / frame_dur).astype(int)
        half_frames = half_frames[(half_frames >= 0) & (half_frames < n_frames)]
        if len(half_frames) > 0:
            score += 0.35 * float(np.mean(onset_env[half_frames]))
        if score > best_score:
            best_score = score
            best_phi = phi

    return best_phi, max(0.0, best_score)


def _refine_and_snap_bpm(raw_bpm: float, onset_env: np.ndarray, sr: int, hop_length: int) -> float:
    """Normalize tempo to practical Taiko range (65..235 BPM) and snap near-integer tempos to prevent drift.

    Popular commercial tracks almost always use exact integer BPMs (e.g. 128, 140, 175).
    Snapping a raw estimate like 127.88 or 149.91 to the best-scoring integer BPM keeps
    the entire chart locked on-beat without gradual timing drift.
    """
    if not np.isfinite(raw_bpm) or raw_bpm <= 0.0:
        return 120.0

    bpm = float(raw_bpm)
    while bpm < 65.0:
        bpm *= 2.0
    while bpm > 235.0:
        bpm /= 2.0

    nearest_int = float(round(bpm))
    if abs(bpm - nearest_int) <= 1.25 and len(onset_env) > 0:
        # Compare alignment score of raw BPM vs nearby integer candidates
        candidates = [bpm, nearest_int]
        if nearest_int - 1 >= 65:
            candidates.append(nearest_int - 1.0)
        if nearest_int + 1 <= 235:
            candidates.append(nearest_int + 1.0)

        best_bpm = bpm
        best_score = -1.0
        for cand in candidates:
            _, score = _estimate_best_beat_phase(onset_env, sr, hop_length, cand, num_candidates=50)
            # Slight preference (+4%) for clean integer BPM when alignment scores are nearly tied
            if abs(cand - round(cand)) < 1e-6:
                score *= 1.04
            if score > best_score:
                best_score = score
                best_bpm = cand
        return round(best_bpm, 2)

    return round(bpm, 2)


def _detect_first_beat_sec(
    onset_env: np.ndarray,
    rms: np.ndarray,
    beat_frames: np.ndarray,
    sr: int,
    hop_length: int,
    bpm: float,
) -> float:
    """Determine the first musical beat timestamp (in seconds) aligned to the constant-BPM grid."""
    if len(onset_env) == 0 or float(np.max(onset_env)) <= 1e-9:
        return 0.0

    beat_dur = 60.0 / bpm
    phi, _ = _estimate_best_beat_phase(onset_env, sr, hop_length, bpm)

    nonzero_onsets = onset_env[onset_env > 0]
    onset_floor = float(np.percentile(nonzero_onsets, 65)) * 0.45 if len(nonzero_onsets) else 0.0
    rms_max = float(np.max(rms)) if len(rms) else 0.0
    rms_floor = rms_max * 0.05

    active_indices = np.where((onset_env >= onset_floor) & (rms >= rms_floor))[0]
    if len(active_indices) > 0:
        first_active_frame = int(active_indices[0])
        search_end = min(len(onset_env), first_active_frame + max(2, int(0.08 * sr / hop_length)))
        peak_offset = int(np.argmax(onset_env[first_active_frame:search_end]))
        first_active_time = float(
            librosa.frames_to_time(first_active_frame + peak_offset, sr=sr, hop_length=hop_length)
        )
    elif len(beat_frames) > 0:
        first_active_time = float(librosa.frames_to_time(int(beat_frames[0]), sr=sr, hop_length=hop_length))
    else:
        return round(phi, 4)

    k = round((first_active_time - phi) / beat_dur)
    snapped_beat = phi + max(0, k) * beat_dur

    if snapped_beat - first_active_time > 0.35 * beat_dur and snapped_beat - beat_dur >= 0.0:
        snapped_beat -= beat_dur

    return max(0.0, round(snapped_beat, 4))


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
) -> Tuple[List[float], List[Tuple[int, int]]]:
    """Compute per-measure energy (0..1) and detect climax/chorus Go-Go Time ranges [(start_m, end_m)].

    In popular Taiko charts, Go-Go Time highlights the song's chorus / peak-energy phrases
    aligned to clean 2- or 4-measure musical boundaries, creating exciting verse-vs-chorus contrast.
    """
    if num_measures == 0 or not steps:
        return [], []

    raw_energies = np.zeros(num_measures, dtype=np.float64)
    for m in range(num_measures):
        chunk = steps[m * subdivisions : (m + 1) * subdivisions]
        if not chunk:
            continue
        mean_rms = float(np.mean([s.rms for s in chunk]))
        mean_onset = float(np.mean([s.onset_strength for s in chunk]))
        raw_energies[m] = mean_rms * 0.7 + mean_onset * 0.3

    max_e = float(np.max(raw_energies))
    if max_e <= 1e-9:
        return [0.0] * num_measures, []

    norm_energies = raw_energies / max_e
    measure_energies = [round(float(x), 4) for x in norm_energies]

    # Very short clips (< 6 measures): only trigger Go-Go if there is a clear high-energy second half
    if num_measures < 6:
        return measure_energies, []

    # Smooth over 2-measure phrases to avoid flickering Go-Go Time on single measures
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float64)
    smoothed = np.convolve(norm_energies, kernel, mode="same")

    active = smoothed[smoothed > 0.1]
    if len(active) < 4:
        return measure_energies, []

    # Require real dynamic contrast in the track; target top ~30-35% peak sections
    threshold = max(float(np.percentile(active, 68)), 0.55)
    min_gogo_len = 4 if num_measures >= 16 else 2

    raw_ranges: List[Tuple[int, int]] = []
    m = 0
    while m < num_measures:
        if smoothed[m] >= threshold:
            start = m
            while m < num_measures and smoothed[m] >= threshold * 0.88:
                m += 1
            end = m - 1
            if end - start + 1 >= min_gogo_len:
                raw_ranges.append((start, end))
        else:
            m += 1

    # Merge ranges separated by a tiny 1-2 measure dip so choruses feel continuous
    merged: List[Tuple[int, int]] = []
    for start, end in raw_ranges:
        if merged and start - merged[-1][1] <= 2:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))

    # Avoid starting Go-Go Time on measure 0 if there's an intro, unless the entire track is tiny
    cleaned: List[Tuple[int, int]] = []
    for start, end in merged:
        if start == 0 and num_measures >= 12 and (end - start + 1) > min_gogo_len:
            start = 2
        if end - start + 1 >= min_gogo_len:
            cleaned.append((start, end))

    # Cap total Go-Go coverage at ~45% of the song so it stays special and exciting
    total_gogo = sum(e - s + 1 for s, e in cleaned)
    if total_gogo > int(num_measures * 0.50) and len(cleaned) > 1:
        # Keep the highest-energy chorus blocks
        cleaned.sort(key=lambda r: float(np.mean(norm_energies[r[0] : r[1] + 1])), reverse=True)
        selected: List[Tuple[int, int]] = []
        acc = 0
        for r in cleaned:
            length = r[1] - r[0] + 1
            if acc + length <= int(num_measures * 0.45) or not selected:
                selected.append(r)
                acc += length
        cleaned = sorted(selected, key=lambda r: r[0])

    return measure_energies, cleaned


def analyze_audio(
    audio_path: Path,
    config: Optional[ChartConfig] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> AnalysisResult:
    """Analyze audio.ogg with librosa to extract BPM, offset, Go-Go sections, and 16th-note spectral grid features."""
    config = config or ChartConfig()
    audio_path = Path(audio_path)
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found for analysis: {audio_path}")

    if progress_callback:
        progress_callback(0.45, "Loading audio.ogg for librosa beat and spectral analysis...")

    y, sr = librosa.load(str(audio_path), sr=ANALYSIS_SR, mono=True)
    duration_sec = float(len(y) / float(sr)) if len(y) > 0 else 0.0

    if len(y) == 0 or duration_sec < 0.1:
        raise ValueError(f"Audio file '{audio_path}' is empty or too short to analyze.")

    if progress_callback:
        progress_callback(0.55, "Computing onset envelope and detecting global BPM...")

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP_LENGTH)
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    rms = librosa.feature.rms(S=S, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    centroid = librosa.feature.spectral_centroid(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=S, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH)[0]

    # High-band (>1800 Hz) vs low-band (<350 Hz) spectral energy ratio for crisp Don vs Ka separation
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    low_mask = (freqs >= 30.0) & (freqs <= 350.0)
    high_mask = (freqs >= 1800.0) & (freqs <= 12000.0)
    low_energy = np.mean(S[low_mask, :] ** 2, axis=0) if np.any(low_mask) else np.zeros(S.shape[1])
    high_energy = np.mean(S[high_mask, :] ** 2, axis=0) if np.any(high_mask) else np.zeros(S.shape[1])
    high_low_ratio = (high_energy + 1e-9) / (low_energy + 1e-9)

    n_frames = min(len(onset_env), len(rms), len(centroid), len(bandwidth), len(high_low_ratio))
    onset_env = onset_env[:n_frames]
    rms = rms[:n_frames]
    centroid = centroid[:n_frames]
    bandwidth = bandwidth[:n_frames]
    high_low_ratio = high_low_ratio[:n_frames]

    tempo_raw, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=HOP_LENGTH,
        trim=False,
    )
    detected_bpm = float(np.atleast_1d(tempo_raw)[0]) if tempo_raw is not None else 120.0
    if config.bpm_override is not None and config.bpm_override > 0:
        bpm = round(float(config.bpm_override), 2)
    else:
        bpm = _refine_and_snap_bpm(detected_bpm, onset_env, sr, HOP_LENGTH)

    first_beat_sec = _detect_first_beat_sec(onset_env, rms, beat_frames, sr, HOP_LENGTH, bpm)
    offset_sec = calculate_tja_offset(first_beat_sec, config.offset_adjust_sec)
    demo_start_sec = _estimate_demo_start(rms, sr, HOP_LENGTH, duration_sec)

    if progress_callback:
        progress_callback(0.68, f"Quantizing spectral features onto 16th-note grid ({bpm:.2f} BPM)...")

    subdivisions = config.subdivisions_per_measure
    beat_dur = 60.0 / bpm
    measure_dur = 4.0 * beat_dur
    step_dur = measure_dur / float(subdivisions)
    frame_dur = HOP_LENGTH / float(sr)

    grid_origin = max(0.0, -offset_sec)
    remaining = max(step_dur, duration_sec - grid_origin)
    num_measures = max(1, int(math.ceil(remaining / measure_dur)))
    total_steps = num_measures * subdivisions

    peak_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=HOP_LENGTH,
        backtrack=False,
        units="frames",
    )
    slot_peak_frame: dict[int, Tuple[int, float]] = {}
    for pf in peak_frames:
        pf_int = int(pf)
        if pf_int < 0 or pf_int >= n_frames:
            continue
        t_peak = pf_int * frame_dur
        rel = (t_peak - grid_origin) / step_dur
        slot_idx = int(round(rel))
        if 0 <= slot_idx < total_steps and abs(rel - slot_idx) <= 0.5:
            strength = float(onset_env[pf_int])
            prev = slot_peak_frame.get(slot_idx)
            if prev is None or strength > prev[1]:
                slot_peak_frame[slot_idx] = (pf_int, strength)

    half_win_frames = max(1, int(round((0.45 * step_dur) / frame_dur)))

    steps: List[GridStepFeature] = []
    for idx in range(total_steps):
        measure_idx = idx // subdivisions
        step_idx = idx % subdivisions
        t_step = grid_origin + idx * step_dur
        center_frame = int(round(t_step / frame_dur))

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
                )
            )
            continue

        lo = max(0, center_frame - half_win_frames)
        hi = min(n_frames, center_frame + half_win_frames + 1)

        if idx in slot_peak_frame:
            best_frame, best_onset = slot_peak_frame[idx]
            is_peak = True
        else:
            local_slice = onset_env[lo:hi]
            local_arg = int(np.argmax(local_slice)) if len(local_slice) else 0
            best_frame = lo + local_arg
            best_onset = float(onset_env[best_frame])
            is_local_max = (
                best_frame > 0
                and best_frame < n_frames - 1
                and onset_env[best_frame] >= onset_env[best_frame - 1]
                and onset_env[best_frame] >= onset_env[best_frame + 1]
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
            )
        )

    measure_energies, gogo_ranges = _detect_measure_energies_and_gogo(steps, num_measures, subdivisions)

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
        median_centroid=median_centroid,
        median_bandwidth=median_bandwidth,
        rms_percentiles=rms_percentiles,
        onset_percentiles=onset_percentiles,
    )
