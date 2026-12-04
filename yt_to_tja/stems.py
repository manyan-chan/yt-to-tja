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
) -> Optional[Dict[str, np.ndarray]]:
    """Run Demucs (htdemucs) to separate audio into mono float32 stems at `target_sr`.

    Returns:
        Dict with keys {'drums', 'bass', 'other', 'vocals'} as mono float32 arrays at `target_sr`,
        or None if Demucs is unavailable or fails (caller falls back cleanly to HPSS).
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

        device, dev_label = _select_best_torch_device(torch)
        model.to(device)

        # Load audio natively via soundfile (no torchaudio dependency needed)
        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        # data shape: (n_samples, n_channels) -> transpose to (channels, samples)
        wav_np = data.T
        if wav_np.shape[0] == 1:
            wav_np = np.repeat(wav_np, 2, axis=0)
        elif wav_np.shape[0] > 2:
            wav_np = wav_np[:2, :]

        if sr != model_sr:
            wav_np = np.stack(
                [librosa.resample(wav_np[ch], orig_sr=sr, target_sr=model_sr) for ch in range(2)],
                axis=0,
            ).astype(np.float32)

        if progress_callback:
            progress_callback(0.50, f"Separating vocals, drums, bass & melody with Demucs on {dev_label}...")

        # Normalize input (standard Demucs preprocessing)
        ref = wav_np.mean(axis=0)
        ref_mean = float(ref.mean())
        ref_std = float(ref.std()) + 1e-8
        wav_norm = (wav_np - ref_mean) / ref_std

        mix_tensor = torch.from_numpy(wav_norm).unsqueeze(0).to(device)  # (1, 2, samples)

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

        stems: Dict[str, np.ndarray] = {}
        for idx, name in enumerate(sources):
            mono = est_np[idx].mean(axis=0).astype(np.float32)
            if model_sr != target_sr:
                mono = librosa.resample(mono, orig_sr=model_sr, target_sr=target_sr).astype(np.float32)
            stems[name] = mono

        if not all(k in stems for k in ("drums", "bass", "other", "vocals")):
            return None
        return stems

    except Exception as exc:
        logger.warning("Demucs stem separation failed (%s); falling back to fast HPSS mode.", exc)
        return None
