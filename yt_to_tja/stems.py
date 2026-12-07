"""Optional Demucs (htdemucs) 4-stem audio separation (vocals, drums, bass, other) with clean HPSS fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import librosa
import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[float, str], None]

_DEMUCS_MODEL_CACHE: Dict[str, Any] = {}
_FIR_DECIM2_CACHE: Dict[str, Any] = {}


def _get_fir_decim2_kernel(torch_module, device: str):
    """Cached 31-tap Kaiser-windowed low-pass FIR filter for anti-aliased 2:1 GPU decimation (44.1k -> 22.05k)."""
    key = str(device)
    if key not in _FIR_DECIM2_CACHE:
        n_taps = 31
        half = n_taps // 2
        idx = np.arange(n_taps, dtype=np.float64) - half
        # Cutoff at 0.45 * Nyquist (cleanly suppresses aliasing above 10 kHz)
        sinc = np.sinc(0.45 * idx)
        win = np.kaiser(n_taps, beta=6.0)
        h = sinc * win
        h = (h / np.sum(h)).astype(np.float32)
        _FIR_DECIM2_CACHE[key] = torch_module.from_numpy(h).to(device).view(1, 1, n_taps)
    return _FIR_DECIM2_CACHE[key]


def _downsample_2x_gpu(mono_stems, torch_module):
    """Anti-aliased 2:1 downsample of [S, L] tensor on GPU via depthwise-shared 1D FIR conv."""
    import torch.nn.functional as F

    kernel = _get_fir_decim2_kernel(torch_module, str(mono_stems.device))
    pad = kernel.shape[-1] // 2
    x = mono_stems.unsqueeze(1)  # [S, 1, L]
    x_pad = F.pad(x, (pad, pad), mode="reflect")
    y = F.conv1d(x_pad, kernel, stride=2)  # [S, 1, ceil(L/2)]
    return y.squeeze(1)


def _separate_htdemucs_batched_gpu(
    model,
    wav_norm: np.ndarray,
    device: str,
    batch_size: int = 4,
    overlap: float = 0.12,
    use_bf16: bool = True,
):
    """Run single-submodel HTDemucs via fixed-batch Hann-windowed chunk inference on GPU.

    Pads the trailing chunk batch to exact `batch_size` so ROCm/MIOpen compiles kernels once
    instead of recompiling on every song's remainder batch size.
    Returns float32 tensor [4, 2, L] on `device`.
    """
    import torch

    sub = model.models[0]
    model_sr = int(getattr(model, "samplerate", 44100))
    seg_len = int(round(float(getattr(sub, "segment", 7.8)) * model_sr))

    C, L = wav_norm.shape
    stride = max(1, int(round(seg_len * (1.0 - overlap))))
    if L <= seg_len:
        starts = [0]
    else:
        starts = list(range(0, L - seg_len + 1, stride))
        if starts[-1] + seg_len < L:
            starts.append(L - seg_len)

    n_chunks = len(starts)
    chunks = torch.zeros((n_chunks, C, seg_len), dtype=torch.float32)
    for i, s in enumerate(starts):
        e = min(L, s + seg_len)
        chunks[i, :, : e - s] = torch.from_numpy(wav_norm[:, s:e])

    out_acc = torch.zeros((4, C, L), device=device, dtype=torch.float32)
    w_acc = torch.zeros((L,), device=device, dtype=torch.float32)
    win = torch.hann_window(seg_len, periodic=False, device=device, dtype=torch.float32).clamp_min(0.05)

    eff_bs = max(1, int(batch_size))
    amp_enabled = bool(use_bf16 and device.startswith("cuda") and torch.cuda.is_bf16_supported())

    with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        for b0 in range(0, n_chunks, eff_bs):
            b_slice = chunks[b0 : b0 + eff_bs]
            actual = b_slice.shape[0]
            if actual < eff_bs:
                pad_b = torch.zeros((eff_bs - actual, C, seg_len), dtype=torch.float32)
                b_in = torch.cat([b_slice, pad_b], dim=0).to(device, non_blocking=True)
            else:
                b_in = b_slice.to(device, non_blocking=True)

            b_out = sub(b_in).float()[:actual]  # [actual, 4, 2, seg_len]
            for j, s in enumerate(starts[b0 : b0 + actual]):
                e = min(L, s + seg_len)
                n = e - s
                w = win[:n].clone()
                if s == 0:
                    w[: n // 2] = 1.0
                if e == L:
                    w[n // 2 :] = 1.0
                out_acc[:, :, s:e] += b_out[j, :, :, :n] * w[None, None, :]
                w_acc[s:e] += w

    return out_acc / w_acc.clamp_min(1e-6)[None, None, :]


def separate_stems_from_stereo(
    wav_stereo: np.ndarray,
    orig_sr: int,
    target_sr: int = 22050,
    model_name: str = "htdemucs",
    device: Optional[str] = None,
    batch_size: int = 4,
    overlap: float = 0.12,
    progress_callback: Optional[ProgressCallback] = None,
) -> Optional[Dict[str, np.ndarray]]:
    """Run Demucs on an already-loaded `[C, N]` float32 waveform and return mono stems at `target_sr`.

    Used both by live `separate_stems_demucs()` and offline `build_dataset.py` so audio is decoded
    from disk only once and 44.1k -> 22.05k stem downsampling executes directly on GPU.
    """
    if not is_demucs_available():
        return None

    try:
        import torch
        from demucs.apply import apply_model

        if progress_callback:
            progress_callback(0.47, f"Loading Demucs ({model_name}) for 4-stem vocal/drum separation...")

        model = _get_cached_model(model_name)
        model_sr = int(getattr(model, "samplerate", 44100))
        sources = list(getattr(model, "sources", ["drums", "bass", "other", "vocals"]))

        if device is None:
            device, dev_label = _select_best_torch_device(torch)
        else:
            dev_label = device
        model.to(device)

        wav_np = np.asarray(wav_stereo, dtype=np.float32)
        if wav_np.ndim == 1:
            wav_np = np.stack([wav_np, wav_np], axis=0)
        elif wav_np.shape[0] == 1:
            wav_np = np.repeat(wav_np, 2, axis=0)
        elif wav_np.shape[0] > 2:
            wav_np = wav_np[:2, :]

        if orig_sr != model_sr:
            wav_np = np.stack(
                [librosa.resample(wav_np[ch], orig_sr=orig_sr, target_sr=model_sr, res_type="soxr_lq") for ch in range(2)],
                axis=0,
            ).astype(np.float32)

        if progress_callback:
            progress_callback(0.50, f"Separating vocals, drums, bass & melody with Demucs on {dev_label}...")

        # Standard Demucs input normalization
        ref = wav_np.mean(axis=0)
        ref_mean = float(ref.mean())
        ref_std = float(ref.std()) + 1e-8
        wav_norm = (wav_np - ref_mean) / ref_std

        can_batch_gpu = (
            device.startswith("cuda")
            and hasattr(model, "models")
            and len(getattr(model, "models", [])) == 1
            and len(sources) == 4
        )
        if can_batch_gpu:
            est_t = _separate_htdemucs_batched_gpu(
                model=model,
                wav_norm=wav_norm,
                device=device,
                batch_size=batch_size,
                overlap=overlap,
                use_bf16=True,
            )  # [4, 2, L] on GPU
            # Rescale + stereo->mono + optional 2:1 GPU decimation all on GPU
            mono_t = est_t.mean(dim=1) * ref_std + ref_mean  # [4, L]
            if model_sr == 2 * target_sr:
                mono_t = _downsample_2x_gpu(mono_t, torch)
                mono_np = mono_t.cpu().numpy().astype(np.float32)
                stems = {name: mono_np[idx] for idx, name in enumerate(sources)}
            else:
                mono_np = mono_t.cpu().numpy().astype(np.float32)
                stems = {}
                for idx, name in enumerate(sources):
                    arr = mono_np[idx]
                    if model_sr != target_sr:
                        arr = librosa.resample(arr, orig_sr=model_sr, target_sr=target_sr, res_type="soxr_lq").astype(np.float32)
                    stems[name] = arr
        else:
            mix_tensor = torch.from_numpy(wav_norm).unsqueeze(0).to(device)
            with torch.no_grad():
                est = apply_model(
                    model,
                    mix_tensor,
                    device=device,
                    shifts=1,
                    split=True,
                    overlap=0.25,
                    progress=False,
                )[0]  # (n_sources, 2, samples)
            est_np = est.cpu().numpy() * ref_std + ref_mean
            stems = {}
            for idx, name in enumerate(sources):
                mono = est_np[idx].mean(axis=0).astype(np.float32)
                if model_sr != target_sr:
                    mono = librosa.resample(mono, orig_sr=model_sr, target_sr=target_sr, res_type="soxr_lq").astype(np.float32)
                stems[name] = mono

        if not all(k in stems for k in ("drums", "bass", "other", "vocals")):
            return None
        return stems

    except Exception as exc:
        logger.warning("Demucs stem separation failed (%s); falling back to fast HPSS mode.", exc)
        return None


def is_demucs_available() -> bool:
    """Return True if demucs and torch are importable in the current environment."""
    try:
        import demucs.apply  # noqa: F401
        import demucs.pretrained  # noqa: F401
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def _get_cached_model(model_name: str = "htdemucs"):
    if model_name not in _DEMUCS_MODEL_CACHE:
        from demucs.pretrained import get_model

        model = get_model(model_name)
        model.eval()
        _DEMUCS_MODEL_CACHE[model_name] = model
    return _DEMUCS_MODEL_CACHE[model_name]


def _select_best_torch_device(torch_module) -> Tuple[str, str]:
    """Select the fastest working GPU (discrete AMD ROCm / NVIDIA CUDA) with automatic smoke-test fallback to CPU.

    On dual-GPU systems (e.g. Ryzen iGPU device 0 + discrete RX 9070 device 1), ordering by
    multi_processor_count and running a tiny matmul probe ensures we always select the discrete
    GPU and cleanly skip any unsupported iGPU or sandbox-blocked device.
    """
    if not torch_module.cuda.is_available():
        return "cpu", "CPU"

    count = int(torch_module.cuda.device_count())
    if count <= 0:
        return "cpu", "CPU"

    def _gpu_rank(idx: int) -> Tuple[int, int]:
        try:
            props = torch_module.cuda.get_device_properties(idx)
            mp = int(getattr(props, "multi_processor_count", 0))
            mem = int(getattr(props, "total_memory", 0))
            return (mp, mem)
        except Exception:
            return (0, 0)

    for idx in sorted(range(count), key=_gpu_rank, reverse=True):
        dev = f"cuda:{idx}"
        try:
            torch_module.cuda.set_device(idx)
            probe = torch_module.randn(16, 16, device=dev)
            _ = float((probe @ probe).sum().item())
            name = str(torch_module.cuda.get_device_name(idx))
            return dev, f"GPU ({name})"
        except Exception as exc:
            logger.debug("Skipping GPU %s during probe: %s", dev, exc)
            continue

    return "cpu", "CPU"


def separate_stems_demucs(
    audio_path: Path,
    target_sr: int = 22050,
    model_name: str = "htdemucs",
    progress_callback: Optional[ProgressCallback] = None,
    device: Optional[str] = None,
    batch_size: int = 4,
    overlap: float = 0.12,
) -> Optional[Dict[str, np.ndarray]]:
    """Run Demucs (htdemucs) to separate audio into mono float32 stems at `target_sr`.

    Returns:
        Dict with keys {'drums', 'bass', 'other', 'vocals'} as mono float32 arrays at `target_sr`,
        or None if Demucs is unavailable or fails (caller falls back cleanly to HPSS).
    """
    if not is_demucs_available():
        return None

    try:
        # Load audio natively via soundfile (no torchaudio dependency needed)
        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        wav_np = data.T  # (channels, samples)
        return separate_stems_from_stereo(
            wav_stereo=wav_np,
            orig_sr=sr,
            target_sr=target_sr,
            model_name=model_name,
            device=device,
            batch_size=batch_size,
            overlap=overlap,
            progress_callback=progress_callback,
        )
    except Exception as exc:
        logger.warning("Demucs stem separation failed (%s); falling back to fast HPSS mode.", exc)
        return None
