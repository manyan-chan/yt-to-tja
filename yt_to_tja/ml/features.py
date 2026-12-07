"""Fast GPU/CPU multi-scale log-Mel + onset flux + Demucs 4-stem beat-aligned audio feature extraction.

Produces a `[T, 212]` float16 feature tensor aligned to arbitrary beat-grid timestamps `tick_times`,
shared identically between offline training cache construction and live YouTube inference:
  - cols   0..143: 3-scale log-Mel (48 bands x FFT 512/1024/2048, song z-scored)
  - cols 144..191: positive spectral flux (48 Mel bands, std-normalized)
  - cols 192..195: full-mix RMS, low (30-200Hz), mid (200-2500Hz), high (2500-10000Hz) envelopes
  - cols 196..199: Demucs 4-stem song-normalized log-RMS (drums, bass, other, vocals)
  - cols 200..203: Demucs 4-stem positive onset flux (drums, bass, other, vocals)
  - cols 204..207: Demucs 4-stem song-relative chorus contrast (2s smoothed vs full-song median)
  - cols 208..211: drum kick flux, drum snare/hi-hat flux, vocal dominance ratio, full-mix 2s/16s lift
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from yt_to_tja.ml import AUDIO_FEAT_DIM, BASE_AUDIO_FEAT_DIM, STEM_FEAT_DIM, TICKS_PER_BEAT

FEAT_SR = 22050
FEAT_HOP = 256  # 11.61 ms per frame
N_MELS = 48
FFT_SIZES = (512, 1024, 2048)  # 23 ms (transients), 46 ms (syllables), 93 ms (pitch/sustain)
FMIN = 30.0
FMAX = 10000.0
STEM_ORDER = ("drums", "bass", "other", "vocals")

# Center sampling slightly after physical attack start (+15 ms) so the window covers the transient peak
TRANSIENT_CENTER_SHIFT_SEC = 0.015


def _smooth_1d(x: torch.Tensor, win_frames: int) -> torch.Tensor:
    """Zero-phase moving average of a 1D tensor `[T]` with safe reflect/replicate padding for short clips."""
    T = x.shape[0]
    if T <= 2 or win_frames <= 1:
        return x
    k = min(int(win_frames), T)
    if k % 2 == 0:
        k = max(1, k - 1)
    if k <= 1:
        return x
    pad = k // 2
    mode = "reflect" if pad < T else "replicate"
    x_pad = F.pad(x.view(1, 1, T), (pad, pad), mode=mode)
    return F.avg_pool1d(x_pad, kernel_size=k, stride=1).view(T)


class MultiScaleMelExtractor:
    """Computes 3-scale log-Mel + onset flux + 4 energy summaries + 16 Demucs 4-stem channels on GPU or CPU."""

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
        self.band_masks["drum_high"] = torch.from_numpy(((freqs >= 1500.0) & (freqs <= 10000.0)).astype(np.float32)).to(self.device)

    def load_mono_audio(self, audio_path: Path) -> np.ndarray:
        """Load audio file as mono float32 at FEAT_SR (22050 Hz)."""
        y, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mono = y.mean(axis=1)
        if sr != FEAT_SR:
            # Fast linear/polyphase resampling via librosa (soxr_lq)
            mono = librosa.resample(mono, orig_sr=sr, target_sr=FEAT_SR, res_type="soxr_lq").astype(np.float32)
        return mono

    @torch.no_grad()
    def _compute_stem_frame_features(
        self,
        stems: Optional[Dict[str, np.ndarray]],
        n_samples: int,
        t_frames: int,
        mix_peak: float,
        mix_rms_norm: torch.Tensor,
        mix_rms_p95: float,
    ) -> torch.Tensor:
        """Compute `[STEM_FEAT_DIM (16), t_frames]` float32 Demucs stem features on `self.device`."""
        if stems is None or not all(k in stems for k in STEM_ORDER):
            return torch.zeros((STEM_FEAT_DIM, t_frames), device=self.device, dtype=torch.float32)

        win = self.windows[1024]
        mel_fb = self.mel_fbs[1024]
        p95_floor = max(0.05, 0.12 * float(mix_rms_p95))

        rms_norm_list = []
        rms_raw_map: Dict[str, torch.Tensor] = {}
        flux_list = []
        contrast_list = []
        drums_power: Optional[torch.Tensor] = None

        for name in STEM_ORDER:
            arr = np.asarray(stems[name], dtype=np.float32)
            if len(arr) >= n_samples:
                arr = arr[:n_samples]
            else:
                padded = np.zeros(n_samples, dtype=np.float32)
                padded[: len(arr)] = arr
                arr = padded
            if mix_peak > 1e-6:
                arr = arr / mix_peak

            s_t = torch.from_numpy(arr).to(self.device, dtype=torch.float32)
            stft = torch.stft(
                s_t,
                n_fft=1024,
                hop_length=FEAT_HOP,
                win_length=1024,
                window=win,
                center=True,
                pad_mode="reflect",
                return_complex=True,
            )
            power = (stft.abs().pow(2))[:, :t_frames]
            if name == "drums":
                drums_power = power

            # 1) Song-normalized log-RMS (guarded against noise amplification on absent stems)
            rms_raw = torch.sqrt(power.mean(dim=0).clamp_min(1e-12))
            rms_raw_map[name] = rms_raw
            lx = torch.log1p(10.0 * rms_raw)
            p95 = torch.quantile(lx, 0.95).clamp_min(p95_floor)
            rms_norm = (lx / p95).clamp(0.0, 2.0)
            rms_norm_list.append(rms_norm)

            # 2) Positive 2-frame onset flux across Mel bands
            mel_s = torch.matmul(mel_fb, power)
            log_mel_s = torch.log1p(10.0 * mel_s)
            prev2 = torch.cat([log_mel_s[:, :2], log_mel_s[:, :-2]], dim=1)
            flux_s = torch.relu(log_mel_s - prev2).mean(dim=0)
            f_std = flux_s.std().clamp_min(0.02)
            flux_list.append((flux_s / f_std).clamp(0.0, 6.0))

            # 3) Song-relative chorus contrast (2s smoothed stem RMS minus full-song median)
            loc2 = _smooth_1d(rms_norm, win_frames=171)
            med = torch.median(rms_norm)
            sd = rms_norm.std().clamp_min(0.15)
            contrast_list.append(((loc2 - med) / sd).clamp(-3.0, 3.0))

        # 4a/4b) Drum kick (30-200 Hz -> Don) & drum snare/hi-hat (1.5-10 kHz -> Ka) onset flux
        assert drums_power is not None
        kick_env = torch.log1p(
            10.0 * torch.sqrt((drums_power * self.band_masks["low"][:, None]).mean(dim=0).clamp_min(1e-12))
        )
        kick_prev2 = torch.cat([kick_env[:2], kick_env[:-2]], dim=0)
        kick_flux = torch.relu(kick_env - kick_prev2)
        kick_flux = (kick_flux / kick_flux.std().clamp_min(0.02)).clamp(0.0, 6.0)

        snare_env = torch.log1p(
            10.0 * torch.sqrt((drums_power * self.band_masks["drum_high"][:, None]).mean(dim=0).clamp_min(1e-12))
        )
        snare_prev2 = torch.cat([snare_env[:2], snare_env[:-2]], dim=0)
        snare_flux = torch.relu(snare_env - snare_prev2)
        snare_flux = (snare_flux / snare_flux.std().clamp_min(0.02)).clamp(0.0, 6.0)

        # 4c) Vocal dominance ratio (smoothed ~0.5s)
        total_stem_rms = sum(rms_raw_map.values()) + 1e-4
        voc_dom = _smooth_1d((rms_raw_map["vocals"] / total_stem_rms).clamp(0.0, 1.0), win_frames=43)

        # 4d) Full-mix multi-scale chorus/section lift (2s vs full-song median & 16s local context)
        mix_loc2 = _smooth_1d(mix_rms_norm, win_frames=171)
        mix_loc16 = _smooth_1d(mix_rms_norm, win_frames=1377)
        mix_med = torch.median(mix_rms_norm)
        mix_sd = mix_rms_norm.std().clamp_min(0.15)
        mix_lift = (0.5 * ((mix_loc2 - mix_med) / mix_sd) + 0.5 * ((mix_loc2 - mix_loc16) / mix_sd)).clamp(-3.0, 3.0)

        stem_feat = torch.stack(
            [*rms_norm_list, *flux_list, *contrast_list, kick_flux, snare_flux, voc_dom, mix_lift],
            dim=0,
        )  # [16, t_frames]
        return stem_feat

    @torch.no_grad()
    def extract_frame_features(
        self,
        mono_wav: np.ndarray,
        stems: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, float]:
        """Compute continuous frame-level `[N_frames, 212]` float32 features and duration in seconds."""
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
        mix_rms_norm: Optional[torch.Tensor] = None
        mix_rms_p95: float = 0.5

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

                def _norm01(x: torch.Tensor) -> Tuple[torch.Tensor, float]:
                    lx = torch.log1p(10.0 * x)
                    p95 = torch.quantile(lx, 0.95).clamp_min(1e-4)
                    return (lx / p95).clamp(0.0, 2.0), float(p95.item())

                rms_n, mix_rms_p95 = _norm01(rms_f)
                low_n, _ = _norm01(low_f)
                mid_n, _ = _norm01(mid_f)
                high_n, _ = _norm01(high_f)
                mix_rms_norm = rms_n
                band_feats = torch.stack([rms_n, low_n, mid_n, high_n], dim=0)

        # Align frame counts across FFT scales (all have center=True, so identical length, but slice min safely)
        t_min = min(m.shape[1] for m in mel_scales)
        parts = [m[:, :t_min] for m in mel_scales]
        assert flux_med is not None and band_feats is not None and mix_rms_norm is not None
        parts.append(flux_med[:, :t_min])
        parts.append(band_feats[:, :t_min])

        # Append 16 Demucs 4-stem channels (cols 196..211; zeros when stems is None)
        stem_feats = self._compute_stem_frame_features(
            stems=stems,
            n_samples=n_samples,
            t_frames=t_min,
            mix_peak=peak,
            mix_rms_norm=mix_rms_norm[:t_min],
            mix_rms_p95=mix_rms_p95,
        )
        parts.append(stem_feats)

        feat = torch.cat(parts, dim=0).transpose(0, 1).contiguous()  # [T_frames, 212]
        assert feat.shape[1] == AUDIO_FEAT_DIM, f"Expected {AUDIO_FEAT_DIM} dims, got {feat.shape[1]}"
        return feat.cpu().numpy(), duration_sec

    def sample_at_ticks(
        self,
        frame_feats: np.ndarray,
        tick_times: np.ndarray,
    ) -> np.ndarray:
        """Sample frame-level features onto beat-grid timestamps `tick_times`, returning `[T, 212]` float16."""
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

    def extract_for_ticks(
        self,
        audio_path: Path,
        tick_times: np.ndarray,
        stems: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, float]:
        """Convenience end-to-end helper: load audio, compute features, sample at `tick_times`."""
        mono = self.load_mono_audio(audio_path)
        frame_feats, dur = self.extract_frame_features(mono, stems=stems)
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
