"""Fast GPU/CPU multi-scale log-Mel + onset flux beat-aligned audio feature extraction.

Produces a `[T, 196]` float16 feature tensor aligned to arbitrary beat-grid timestamps `tick_times`,
shared identically between offline training cache construction and live YouTube inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch

from yt_to_tja.ml import AUDIO_FEAT_DIM, TICKS_PER_BEAT

FEAT_SR = 22050
FEAT_HOP = 256  # 11.61 ms per frame
N_MELS = 48
FFT_SIZES = (512, 1024, 2048)  # 23 ms (transients), 46 ms (syllables), 93 ms (pitch/sustain)
FMIN = 30.0
FMAX = 10000.0

# Center sampling slightly after physical attack start (+15 ms) so the window covers the transient peak
TRANSIENT_CENTER_SHIFT_SEC = 0.015


class MultiScaleMelExtractor:
    """Computes 3-scale log-Mel + positive spectral flux + 4 energy summaries on GPU or CPU."""

    def __init__(self, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.windows: Dict[int, torch.Tensor] = {}
        self.mel_fbs: Dict[int, torch.Tensor] = {}
        self.band_masks: Dict[str, torch.Tensor] = {}

        for n_fft in FFT_SIZES:
            self.windows[n_fft] = torch.hann_window(n_fft, device=self.device, dtype=torch.float32)
            fb = librosa.filters.mel(
                sr=FEAT_SR,
                n_fft=n_fft,
                n_mels=N_MELS,
                fmin=FMIN,
                fmax=FMAX,
                htk=False,
                norm="slaney",
            ).astype(np.float32)
            self.mel_fbs[n_fft] = torch.from_numpy(fb).to(self.device)  # [N_MELS, n_fft//2 + 1]

        # Frequency band masks on n_fft=1024 for explicit kick / vocal-snare / cymbal energy channels
        freqs = librosa.fft_frequencies(sr=FEAT_SR, n_fft=1024)
        self.band_masks["low"] = torch.from_numpy(((freqs >= 30.0) & (freqs < 200.0)).astype(np.float32)).to(self.device)
        self.band_masks["mid"] = torch.from_numpy(((freqs >= 200.0) & (freqs < 2500.0)).astype(np.float32)).to(self.device)
        self.band_masks["high"] = torch.from_numpy(((freqs >= 2500.0) & (freqs <= 10000.0)).astype(np.float32)).to(self.device)

    def load_mono_audio(self, audio_path: Path) -> np.ndarray:
        """Load audio file as mono float32 at FEAT_SR (22050 Hz)."""
        y, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mono = y.mean(axis=1)
        if sr != FEAT_SR:
            # Fast linear/polyphase resampling via librosa (soxr_hq)
            mono = librosa.resample(mono, orig_sr=sr, target_sr=FEAT_SR, res_type="soxr_lq").astype(np.float32)
        return mono

    @torch.no_grad()
    def extract_frame_features(self, mono_wav: np.ndarray) -> Tuple[np.ndarray, float]:
        """Compute continuous frame-level `[N_frames, 196]` float32 features and duration in seconds."""
        n_samples = len(mono_wav)
        duration_sec = n_samples / float(FEAT_SR)
        if n_samples < 512:
            return np.zeros((1, AUDIO_FEAT_DIM), dtype=np.float32), duration_sec

        # Peak-normalize waveform lightly to stabilize log1p dynamic range across recordings
        peak = float(np.max(np.abs(mono_wav)))
        if peak > 1e-6:
            mono_wav = mono_wav / peak

        wav_t = torch.from_numpy(mono_wav).to(self.device, dtype=torch.float32)

        mel_scales = []
        flux_med: Optional[torch.Tensor] = None
        band_feats: Optional[torch.Tensor] = None

        for n_fft in FFT_SIZES:
            stft = torch.stft(
                wav_t,
                n_fft=n_fft,
                hop_length=FEAT_HOP,
                win_length=n_fft,
                window=self.windows[n_fft],
                center=True,
                pad_mode="reflect",
                return_complex=True,
            )  # [F, T]
            mag = stft.abs()
            power = mag * mag
            mel = torch.matmul(self.mel_fbs[n_fft], power)  # [N_MELS, T]
            log_mel = torch.log1p(10.0 * mel)  # smooth log compression

            # Per-song z-score normalization per Mel band (keeps dynamics while removing EQ/volume bias)
            mean = log_mel.mean(dim=1, keepdim=True)
            std = log_mel.std(dim=1, keepdim=True).clamp_min(1e-4)
            log_mel_norm = (log_mel - mean) / std
            mel_scales.append(log_mel_norm)

            if n_fft == 1024:
                # Positive first-order spectral flux across 2 frames (~23 ms) for crisp transient detection
                prev2 = torch.cat([log_mel[:, :2], log_mel[:, :-2]], dim=1)
                flux = torch.relu(log_mel - prev2)
                f_std = flux.std(dim=1, keepdim=True).clamp_min(1e-4)
                flux_med = flux / f_std

                # 4 explicit loudness / frequency-band envelopes (song-normalized to ~[0, 1])
                rms_f = torch.sqrt(power.mean(dim=0).clamp_min(1e-12))
                low_f = torch.sqrt((power * self.band_masks["low"][:, None]).mean(dim=0).clamp_min(1e-12))
                mid_f = torch.sqrt((power * self.band_masks["mid"][:, None]).mean(dim=0).clamp_min(1e-12))
                high_f = torch.sqrt((power * self.band_masks["high"][:, None]).mean(dim=0).clamp_min(1e-12))

                def _norm01(x: torch.Tensor) -> torch.Tensor:
                    lx = torch.log1p(10.0 * x)
                    p95 = torch.quantile(lx, 0.95).clamp_min(1e-4)
                    return (lx / p95).clamp(0.0, 2.0)

                band_feats = torch.stack([_norm01(rms_f), _norm01(low_f), _norm01(mid_f), _norm01(high_f)], dim=0)

        # Align frame counts across FFT scales (all have center=True, so identical length, but slice min safely)
        t_min = min(m.shape[1] for m in mel_scales)
        parts = [m[:, :t_min] for m in mel_scales]
        assert flux_med is not None and band_feats is not None
        parts.append(flux_med[:, :t_min])
        parts.append(band_feats[:, :t_min])

        feat = torch.cat(parts, dim=0).transpose(0, 1).contiguous()  # [T_frames, 196]
        return feat.cpu().numpy(), duration_sec

    def sample_at_ticks(
        self,
        frame_feats: np.ndarray,
        tick_times: np.ndarray,
    ) -> np.ndarray:
        """Sample frame-level features onto beat-grid timestamps `tick_times`, returning `[T, 196]` float16."""
        n_frames = frame_feats.shape[0]
        frame_dur = FEAT_HOP / float(FEAT_SR)

        # Shift slightly (+5ms, +20ms) so each tick samples right across its physical transient
        # attack and spectral peak without sub-frame aliasing.
        t_a = (tick_times + 0.005) / frame_dur
        t_b = (tick_times + 0.020) / frame_dur

        def _interp_1d(pos: np.ndarray) -> np.ndarray:
            out_of_bounds = (pos < 0.0) | (pos >= n_frames - 1)
            pos_c = np.clip(pos, 0.0, max(0.0, n_frames - 1.0001))
            i0 = np.floor(pos_c).astype(np.int64)
            i1 = np.minimum(i0 + 1, n_frames - 1)
            w = (pos_c - i0).astype(np.float32)[:, None]
            vals = frame_feats[i0] * (1.0 - w) + frame_feats[i1] * w
            vals[out_of_bounds] = 0.0
            return vals

        sampled = 0.5 * (_interp_1d(t_a) + _interp_1d(t_b))
        return sampled.astype(np.float16)

    def extract_for_ticks(self, audio_path: Path, tick_times: np.ndarray) -> Tuple[np.ndarray, float]:
        """Convenience end-to-end helper: load audio, compute features, sample at `tick_times`."""
        mono = self.load_mono_audio(audio_path)
        frame_feats, dur = self.extract_frame_features(mono)
        return self.sample_at_ticks(frame_feats, tick_times), dur


def build_grid_from_analysis(analysis) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 12-ticks-per-beat grid arrays from an `AnalysisResult` (for live YT-to-TJA inference).

    Returns:
        (tick_times, tick_bpm, tick_in_beat, beat_in_meas, meas_mod4, meas_len_ticks)
    """
    num_measures = analysis.num_measures
    ticks_per_meas = 4 * TICKS_PER_BEAT  # 48 ticks per 4/4 measure
    total_ticks = num_measures * ticks_per_meas

    tick_times = np.empty(total_ticks, dtype=np.float32)
    tick_bpm = np.empty(total_ticks, dtype=np.float32)
    tick_in_beat = np.empty(total_ticks, dtype=np.uint8)
    beat_in_meas = np.empty(total_ticks, dtype=np.uint8)
    meas_mod4 = np.empty(total_ticks, dtype=np.uint8)
    meas_len_ticks = np.full(total_ticks, ticks_per_meas, dtype=np.uint8)

    cur_bpm = float(analysis.bpm)
    cur_t = float(analysis.first_beat_sec)
    bpm_changes = analysis.measure_bpm_changes or {}

    for m in range(num_measures):
        if m in bpm_changes:
            cur_bpm = float(bpm_changes[m])
        meas_dur = 4.0 * (60.0 / cur_bpm)
        dt = meas_dur / float(ticks_per_meas)
        base = m * ticks_per_meas
        for ti in range(ticks_per_meas):
            tick_times[base + ti] = cur_t + ti * dt
            tick_bpm[base + ti] = cur_bpm
            tick_in_beat[base + ti] = ti % TICKS_PER_BEAT
            beat_in_meas[base + ti] = ti // TICKS_PER_BEAT
            meas_mod4[base + ti] = m % 4
        cur_t += meas_dur

    return tick_times, tick_bpm, tick_in_beat, beat_in_meas, meas_mod4, meas_len_ticks
