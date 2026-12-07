"""Train and evaluate TaikoChartTransformer on the precomputed OpenTaiko Hub dataset.

Usage:
    python -m yt_to_tja.ml.train --cache-dir data/namco_cache --out-dir models --epochs 25 --batch-size 24 --lr 5e-4
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from yt_to_tja.config import ChartConfig, DEFAULT_DIFFICULTY_PRESETS, DIFFICULTY_ORDER
from yt_to_tja.evaluator import evaluate_tja_namco_quality
from yt_to_tja.ml import (
    AUDIO_FEAT_DIM,
    BASE_AUDIO_FEAT_DIM,
    COURSE_TO_ID,
    GENRE_TO_ID,
    TOK_BIG_DON,
    TOK_BIG_KA,
    TOK_BOS,
    TOK_DON,
    TOK_EMPTY,
    TOK_KA,
    TOK_ROLL_CONT,
    TOK_ROLL_START,
)
from yt_to_tja.ml.inference import (
    _gogo_probs_to_ranges,
    assemble_tja_from_tokens,
    compute_deterministic_seed,
)
from yt_to_tja.ml.model import GlobalGoGoHead, ModelConfig, TaikoChartTransformer
from yt_to_tja.ml.polish import _polish_ml_course_tokens, _reconcile_ml_course_suite


class LRUSongCache:
    """Per-worker in-memory LRU cache of loaded song .npz dictionaries."""

    def __init__(self, max_items: int = 256) -> None:
        self.max_items = max_items
        self._cache: OrderedDict[str, Dict[str, np.ndarray]] = OrderedDict()

    def get(self, path: Path) -> Dict[str, np.ndarray]:
        key = str(path)
        item = self._cache.get(key)
        if item is not None:
            self._cache.move_to_end(key)
            return item
        with np.load(path) as data:
            loaded = {k: data[k] for k in data.files}
        self._cache[key] = loaded
        if len(self._cache) > self.max_items:
            self._cache.popitem(last=False)
        return loaded


def filter_misaligned_charts(
    charts: List[Dict[str, Any]],
    songs: Optional[List[Dict[str, Any]]] = None,
    max_align_lag_ms: float = 35.0,
    min_align_ratio: float = 1.35,
) -> Tuple[List[Dict[str, Any]], int]:
    """Filter out charts whose parent song fails onset-alignment sanity thresholds."""
    song_align: Dict[int, Tuple[float, float]] = {}
    if songs:
        for s in songs:
            song_align[int(s["song_id"])] = (
                float(s.get("align_lag_ms", 0.0)),
                float(s.get("align_ratio", 99.0)),
            )

    kept: List[Dict[str, Any]] = []
    dropped = 0
    for c in charts:
        sid = int(c.get("song_id", -1))
        if sid in song_align:
            lag_ms, ratio = song_align[sid]
        else:
            lag_ms = float(c.get("align_lag_ms", 0.0))
            ratio = float(c.get("align_ratio", 99.0))
        if (max_align_lag_ms > 0 and abs(lag_ms) > max_align_lag_ms) or (
            min_align_ratio > 0 and ratio < min_align_ratio
        ):
            dropped += 1
            continue
        kept.append(c)
    return kept, dropped


def _corrupt_prev_tokens(
    prev_toks: np.ndarray,
    tib: np.ndarray,
    valid_len: int,
    corrupt_prob: float,
    spurious_hit_prob: float = 0.004,
) -> None:
    """Apply exposure-bias token dropout / color-flip corruption to prev_toks in-place.

    Only perturbs non-roll hit tokens (1..4) and occasional empty 16th slots outside rolls,
    keeping roll state-machine transitions (5/6/7/8/9) and index-0 BOS strictly clean.
    """
    if valid_len <= 1 or corrupt_prob <= 0.0:
        return

    sl = prev_toks[1:valid_len]
    hit_mask = (sl >= TOK_DON) & (sl <= TOK_BIG_KA)
    if np.any(hit_mask):
        hit_pos = np.where(hit_mask)[0]
        draws = np.random.random(len(hit_pos))
        chosen = hit_pos[draws < corrupt_prob]
        if len(chosen) > 0:
            modes = np.random.random(len(chosen))
            for pos, m in zip(chosen, modes):
                if m < 0.5:
                    sl[pos] = TOK_EMPTY
                else:
                    tk = int(sl[pos])
                    if tk == TOK_DON:
                        sl[pos] = TOK_KA
                    elif tk == TOK_KA:
                        sl[pos] = TOK_DON
                    elif tk == TOK_BIG_DON:
                        sl[pos] = TOK_BIG_KA
                    elif tk == TOK_BIG_KA:
                        sl[pos] = TOK_BIG_DON

    if spurious_hit_prob > 0.0:
        # Inject rare stray hits on clean 16th empty slots not adjacent to active rolls
        roll_mask = (prev_toks[:valid_len] >= TOK_ROLL_START) & (prev_toks[:valid_len] <= TOK_ROLL_CONT)
        empty_16 = (sl == TOK_EMPTY) & ((tib[1:valid_len] % 3) == 0) & (~roll_mask[1:valid_len]) & (~roll_mask[: valid_len - 1])
        if np.any(empty_16):
            epos = np.where(empty_16)[0]
            inject = epos[np.random.random(len(epos)) < spurious_hit_prob]
            if len(inject) > 0:
                sl[inject] = np.random.choice(np.array([TOK_DON, TOK_KA], dtype=np.int64), size=len(inject))


class NamcoChartDataset(Dataset):
    """Dataset of beat-aligned Namco charts with SpecAugment, time-masking, and exposure-bias corruption."""

    def __init__(
        self,
        cache_dir: Path,
        charts: List[Dict[str, Any]],
        seq_len: int = 1536,
        is_train: bool = True,
        genre_dropout: float = 0.15,
        spec_augment: bool = True,
        prev_tok_corrupt_prob: float = 0.12,
        time_mask_prob: float = 0.40,
        stem_dropout_prob: float = 0.12,
    ) -> None:
        self.cache_dir = cache_dir
        self.charts = charts
        self.seq_len = seq_len
        self.is_train = is_train
        self.genre_dropout = genre_dropout
        self.spec_augment = spec_augment
        self.prev_tok_corrupt_prob = prev_tok_corrupt_prob if is_train else 0.0
        self.time_mask_prob = time_mask_prob if is_train else 0.0
        self.stem_dropout_prob = stem_dropout_prob if is_train else 0.0
        self._lru: Optional[LRUSongCache] = None
        self.unknown_genre_id = GENRE_TO_ID["Unknown"]

        # Weight each chart's Go-Go loss by 1 / num_courses_in_song so each unique song
        # contributes once per epoch instead of 4-5x (fixes severe Go-Go memorization).
        song_counts = Counter(int(c["song_id"]) for c in charts)
        self.song_course_counts = {sid: max(1, cnt) for sid, cnt in song_counts.items()}

    def _get_song(self, npz_rel: str) -> Dict[str, np.ndarray]:
        if self._lru is None:
            # Keep up to 512 songs (~600MB) cached per worker for near-zero disk latency
            self._lru = LRUSongCache(max_items=512)
        return self._lru.get(self.cache_dir / npz_rel)

    def __len__(self) -> int:
        return len(self.charts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        meta = self.charts[idx]
        song_data = self._get_song(meta["npz"])

        c_idx = meta["chart_idx"]
        a_idx = meta["audio_idx"]

        audio = song_data[f"audio_{a_idx}"]          # float16 [T, 196]
        tokens = song_data[f"c{c_idx}_tokens"]       # int8 [T]
        gogo = song_data[f"c{c_idx}_gogo"]           # uint8 [T]
        tick_bpm = song_data[f"c{c_idx}_tick_bpm"]   # float16 [T]
        tib = song_data[f"c{c_idx}_tick_in_beat"]    # uint8 [T]
        bim = song_data[f"c{c_idx}_beat_in_meas"]    # uint8 [T]
        mm4 = song_data[f"c{c_idx}_meas_mod4"]       # uint8 [T]
        mlen = song_data[f"c{c_idx}_meas_len_ticks"] # uint8 [T]
        mstarts = song_data[f"c{c_idx}_measure_starts"]

        T_total = len(tokens)
        L = self.seq_len

        if T_total <= L:
            start = 0
            valid_len = T_total
        else:
            if self.is_train:
                # Prefer measure-aligned starts (85%) and opening start=0 (15%) so song intros are well-learned
                if random.random() < 0.15 or len(mstarts) < 2:
                    start = 0
                else:
                    max_start = T_total - L
                    valid_m = mstarts[mstarts <= max_start]
                    if len(valid_m) > 0:
                        start = int(valid_m[random.randint(0, len(valid_m) - 1)])
                    else:
                        start = random.randint(0, max_start)
            else:
                # Deterministic center-ish crop for validation consistency
                start = max(0, (T_total - L) // 4)
            valid_len = L

        end = start + valid_len

        # Allocate padded fixed-length arrays
        audio_out = np.zeros((L, audio.shape[1]), dtype=np.float32)
        audio_out[:valid_len] = audio[start:end].astype(np.float32)

        # Mild acoustic augmentation on training split (helps generalize to YouTube audio!)
        if self.is_train and self.spec_augment:
            # Tiny global gain/scale jitter
            gain = random.uniform(0.92, 1.08)
            audio_out[:valid_len, :192] *= gain
            # Small Gaussian noise
            if random.random() < 0.5:
                audio_out[:valid_len, :192] += np.random.normal(0.0, 0.04, size=(valid_len, 192)).astype(np.float32)
            # Demucs stem channel augmentation + random stem dropout so --stem-mode fast stays well-calibrated
            if audio_out.shape[1] > BASE_AUDIO_FEAT_DIM:
                if self.stem_dropout_prob > 0.0 and random.random() < self.stem_dropout_prob:
                    audio_out[:valid_len, BASE_AUDIO_FEAT_DIM:] = 0.0
                else:
                    s_gain = random.uniform(0.94, 1.06)
                    audio_out[:valid_len, BASE_AUDIO_FEAT_DIM:] *= s_gain
                    if random.random() < 0.4:
                        s_dim = audio_out.shape[1] - BASE_AUDIO_FEAT_DIM
                        audio_out[:valid_len, BASE_AUDIO_FEAT_DIM:] += np.random.normal(
                            0.0, 0.03, size=(valid_len, s_dim)
                        ).astype(np.float32)
            # Light frequency-band masking across the 48 Mel bins (applied consistently across scales)
            if random.random() < 0.35:
                f_w = random.randint(2, 6)
                f0 = random.randint(0, 48 - f_w)
                for scale_off in (0, 48, 96, 144):
                    audio_out[:valid_len, scale_off + f0 : scale_off + f0 + f_w] = 0.0
            # SpecAugment time-masking (1-2 short spans of 0.25..1.0 bar across Mel + stem channels)
            if self.time_mask_prob > 0.0 and valid_len >= 96 and random.random() < self.time_mask_prob:
                n_masks = random.randint(1, 2)
                for _ in range(n_masks):
                    t_w = random.randint(12, min(48, valid_len // 4))
                    t0 = random.randint(0, valid_len - t_w)
                    audio_out[t0 : t0 + t_w, :192] = 0.0
                    if audio_out.shape[1] > BASE_AUDIO_FEAT_DIM:
                        audio_out[t0 : t0 + t_w, BASE_AUDIO_FEAT_DIM:] = 0.0

        target_toks = np.full(L, -100, dtype=np.int64)
        target_toks[:valid_len] = tokens[start:end].astype(np.int64)

        prev_toks = np.zeros(L, dtype=np.int64)
        prev_toks[0] = TOK_BOS if start == 0 else int(tokens[start - 1])
        if valid_len > 1:
            prev_toks[1:valid_len] = tokens[start : end - 1].astype(np.int64)

        tib_out = np.zeros(L, dtype=np.int64)
        tib_out[:valid_len] = tib[start:end]

        if self.is_train and self.prev_tok_corrupt_prob > 0.0:
            _corrupt_prev_tokens(prev_toks, tib_out, valid_len, self.prev_tok_corrupt_prob)

        gogo_out = np.full(L, -1.0, dtype=np.float32)
        gogo_out[:valid_len] = gogo[start:end].astype(np.float32)

        bim_out = np.zeros(L, dtype=np.int64)
        bim_out[:valid_len] = bim[start:end]
        mm4_out = np.zeros(L, dtype=np.int64)
        mm4_out[:valid_len] = mm4[start:end]

        cont_out = np.zeros((L, 3), dtype=np.float32)
        bpm_slice = np.clip(tick_bpm[start:end].astype(np.float32), 40.0, 400.0)
        cont_out[:valid_len, 0] = np.log2(bpm_slice / 120.0)
        cont_out[:valid_len, 1] = (mlen[start:end].astype(np.float32) / 48.0) - 1.0
        cont_out[:valid_len, 2] = (np.arange(start, end, dtype=np.float32) / max(1.0, float(T_total)))

        genre_id = int(meta["genre_id"])
        if self.is_train and random.random() < self.genre_dropout:
            genre_id = self.unknown_genre_id

        gogo_weight_val = 1.0 / float(self.song_course_counts.get(int(meta["song_id"]), 1))

        return {
            "audio": torch.from_numpy(audio_out),
            "tib": torch.from_numpy(tib_out),
            "bim": torch.from_numpy(bim_out),
            "mm4": torch.from_numpy(mm4_out),
            "cont": torch.from_numpy(cont_out),
            "prev_toks": torch.from_numpy(prev_toks),
            "target_toks": torch.from_numpy(target_toks),
            "gogo": torch.from_numpy(gogo_out),
            "gogo_weight": torch.tensor(gogo_weight_val, dtype=torch.float32),
            "course_id": torch.tensor(int(meta["course_id"]), dtype=torch.long),
            "level": torch.tensor(int(meta["level"]), dtype=torch.long),
            "genre_id": torch.tensor(genre_id, dtype=torch.long),
        }


def _select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    from yt_to_tja.stems import _select_best_torch_device

    dev, label = _select_best_torch_device(torch)
    print(f"[train] Selected device: {dev} ({label})")
    if dev.startswith("cuda:"):
        torch.cuda.set_device(int(dev.split(":")[1]))
    return torch.device(dev)


def compute_losses(
    note_logits: torch.Tensor,
    gogo_logits: torch.Tensor,
    target_toks: torch.Tensor,
    gogo_targets: torch.Tensor,
    gogo_weight: float = 0.25,
    gogo_label_smoothing: float = 0.0,
    gogo_sample_weights: Optional[torch.Tensor] = None,
    gogo_focal_gamma: float = 0.0,
    gogo_dice_weight: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Unweighted cross-entropy keeps output probabilities calibrated for sampling!
    note_loss = F.cross_entropy(
        note_logits.reshape(-1, note_logits.shape[-1]),
        target_toks.reshape(-1),
        ignore_index=-100,
    )

    gogo_valid = gogo_targets >= 0.0
    if gogo_valid.any():
        targets_raw = gogo_targets.clamp(0.0, 1.0)
        targets = targets_raw
        if gogo_label_smoothing > 0.0:
            eps = float(gogo_label_smoothing)
            targets = targets_raw * (1.0 - eps) + 0.5 * eps

        per_tick = F.binary_cross_entropy_with_logits(
            gogo_logits,
            targets,
            reduction="none",
        )
        if gogo_focal_gamma > 0.0:
            probs_det = torch.sigmoid(gogo_logits.float()).detach()
            y_bin = (targets_raw > 0.5).float()
            pt = probs_det * y_bin + (1.0 - probs_det) * (1.0 - y_bin)
            focal_mod = (1.0 - pt).clamp_min(1e-4).pow(float(gogo_focal_gamma))
            per_tick = per_tick * focal_mod.to(per_tick.dtype)

        valid_f = gogo_valid.to(per_tick.dtype)
        if gogo_sample_weights is not None:
            per_sample_den = valid_f.sum(dim=1).clamp_min(1.0)
            per_sample_bce = (per_tick * valid_f).sum(dim=1) / per_sample_den
            has_valid = (valid_f.sum(dim=1) > 0).to(per_tick.dtype)
            # Weight by 1 / num_courses_in_song (scales each song to 1x contribution per epoch)
            bce_loss = (per_sample_bce * gogo_sample_weights.to(per_tick.dtype) * has_valid).sum() / has_valid.sum().clamp_min(1.0)
        else:
            bce_loss = (per_tick * valid_f).sum() / valid_f.sum().clamp_min(1.0)

        dice_w = float(gogo_dice_weight)
        if dice_w > 0.0:
            probs = torch.sigmoid(gogo_logits.float())
            y_bin = (targets_raw > 0.5).float()
            if gogo_sample_weights is not None:
                w_tick = valid_f.float() * gogo_sample_weights.float()[:, None]
            else:
                w_tick = valid_f.float()
            inter = (probs * y_bin * w_tick).sum()
            denom = ((probs + y_bin) * w_tick).sum()
            dice_loss = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
            gogo_loss = (1.0 - dice_w) * bce_loss + dice_w * dice_loss.to(bce_loss.dtype)
        else:
            gogo_loss = bce_loss
    else:
        gogo_loss = torch.zeros((), device=note_logits.device)

    total = note_loss + gogo_weight * gogo_loss
    return total, note_loss, gogo_loss


@torch.no_grad()
def evaluate(
    model: TaikoChartTransformer,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
) -> Dict[str, float]:
    model.eval()
    total_loss_sum = 0.0
    note_loss_sum = 0.0
    gogo_loss_sum = 0.0
    n_batches = 0

    # Musical accuracy metrics
    onset_tp = onset_fp = onset_fn = 0
    dk_correct = dk_total = 0
    gogo_tp = gogo_fp = gogo_fn = 0
    pred_notes_total = true_notes_total = 0

    for batch in loader:
        audio = batch["audio"].to(device, non_blocking=True)
        tib = batch["tib"].to(device, non_blocking=True)
        bim = batch["bim"].to(device, non_blocking=True)
        mm4 = batch["mm4"].to(device, non_blocking=True)
        cont = batch["cont"].to(device, non_blocking=True)
        prev_toks = batch["prev_toks"].to(device, non_blocking=True)
        target_toks = batch["target_toks"].to(device, non_blocking=True)
        gogo = batch["gogo"].to(device, non_blocking=True)
        course_id = batch["course_id"].to(device, non_blocking=True)
        level = batch["level"].to(device, non_blocking=True)
        genre_id = batch["genre_id"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            note_logits, gogo_logits = model(audio, tib, bim, mm4, cont, prev_toks, course_id, level, genre_id)
            loss, n_loss, g_loss = compute_losses(note_logits, gogo_logits, target_toks, gogo)

        total_loss_sum += float(loss.item())
        note_loss_sum += float(n_loss.item())
        gogo_loss_sum += float(g_loss.item())
        n_batches += 1

        valid = target_toks != -100
        preds = torch.argmax(note_logits, dim=-1)

        true_hit = valid & (target_toks >= TOK_DON) & (target_toks <= TOK_BIG_KA)
        pred_hit = valid & (preds >= TOK_DON) & (preds <= TOK_BIG_KA)
        onset_tp += int((true_hit & pred_hit).sum().item())
        onset_fp += int((~true_hit & pred_hit).sum().item())
        onset_fn += int((true_hit & ~pred_hit).sum().item())
        pred_notes_total += int(pred_hit.sum().item())
        true_notes_total += int(true_hit.sum().item())

        # Color accuracy on true Don/Ka notes (given model's Don vs Ka logit comparison)
        dk_mask = valid & ((target_toks == TOK_DON) | (target_toks == TOK_KA))
        if dk_mask.any():
            dk_logits = note_logits[dk_mask][:, [TOK_DON, TOK_KA]]
            dk_pred = torch.argmax(dk_logits, dim=-1) + 1  # 1=Don, 2=Ka
            dk_correct += int((dk_pred == target_toks[dk_mask]).sum().item())
            dk_total += int(dk_mask.sum().item())

        # Go-Go F1
        gv = gogo >= 0.0
        g_true = gv & (gogo > 0.5)
        g_pred = gv & (gogo_logits > 0.0)
        gogo_tp += int((g_true & g_pred).sum().item())
        gogo_fp += int((~g_true & g_pred).sum().item())
        gogo_fn += int((g_true & ~g_pred).sum().item())

    onset_f1 = (2.0 * onset_tp) / max(1, 2 * onset_tp + onset_fp + onset_fn)
    gogo_f1 = (2.0 * gogo_tp) / max(1, 2 * gogo_tp + gogo_fp + gogo_fn)
    dk_acc = dk_correct / max(1, dk_total)
    density_ratio = pred_notes_total / max(1, true_notes_total)

    return {
        "loss": total_loss_sum / max(1, n_batches),
        "note_loss": note_loss_sum / max(1, n_batches),
        "gogo_loss": gogo_loss_sum / max(1, n_batches),
        "onset_f1": onset_f1,
        "dk_acc": dk_acc,
        "gogo_f1": gogo_f1,
        "density_ratio": density_ratio,
    }


@torch.no_grad()
def evaluate_autoregressive_namco(
    model: TaikoChartTransformer,
    cache_dir: Path,
    songs: List[Dict[str, Any]],
    device: torch.device,
    use_bf16: bool,
    max_songs: int = 8,
    temperature: float = 0.80,
    top_p: float = 0.90,
) -> Dict[str, float]:
    """Run real autoregressive model.generate() + Namco quality rubric on held-out songs.

    Measures both RAW (unpolished) model generation quality (ping-pong, odd clusters, Go-Go lift)
    and production POLISHED Namco rubric score so training progress tracks real playtest quality.
    """
    model.eval()
    # Select deterministic held-out songs with all 4 standard difficulties and >= 32 measures
    eligible: List[Dict[str, Any]] = []
    for s in songs:
        cmap = {c["course"]: c for c in s.get("charts", [])}
        if all(d in cmap for d in DIFFICULTY_ORDER):
            oni_c = cmap["Oni"]
            if int(oni_c.get("num_measures", 0)) >= 32 and int(oni_c.get("num_ticks", 0)) >= 32 * 48:
                eligible.append(s)
    if not eligible:
        return {}

    # Deterministically spread across eligible songs
    step = max(1, len(eligible) // max(1, max_songs))
    selected = eligible[::step][:max_songs]

    ticks_per_meas = 48
    chart_cfg = ChartConfig(difficulties=list(DIFFICULTY_ORDER))
    ordered_diffs = list(DIFFICULTY_ORDER)
    B = len(ordered_diffs)
    course_ids = torch.tensor([COURSE_TO_ID[d] for d in ordered_diffs], device=device, dtype=torch.long)

    raw_scores: List[float] = []
    pol_scores: List[float] = []
    pol_passes = 0
    pol_fail_counts: Counter = Counter()
    raw_oni_alt: List[int] = []
    raw_oni_odd: List[float] = []
    raw_gogo_lifts: List[float] = []

    for s in selected:
        npz_path = cache_dir / s["npz"]
        if not npz_path.exists():
            continue
        with np.load(npz_path) as data:
            cmap = {c["course"]: c for c in s["charts"]}
            ref_c = cmap["Oni"]
            c_idx = int(ref_c["chart_idx"])
            a_idx = int(ref_c["audio_idx"])

            audio_np = data[f"audio_{a_idx}"].astype(np.float32)
            tib_np = data[f"c{c_idx}_tick_in_beat"].astype(np.int64)
            bim_np = data[f"c{c_idx}_beat_in_meas"].astype(np.int64)
            mm4_np = data[f"c{c_idx}_meas_mod4"].astype(np.int64)
            tick_bpm_np = data[f"c{c_idx}_tick_bpm"].astype(np.float32)
            mlen_np = data[f"c{c_idx}_meas_len_ticks"].astype(np.float32)

        num_measures = min(len(audio_np) // ticks_per_meas, len(tib_np) // ticks_per_meas)
        if num_measures < 16:
            continue
        T = num_measures * ticks_per_meas
        audio_np = audio_np[:T]
        tib_np = tib_np[:T]
        bim_np = bim_np[:T]
        mm4_np = mm4_np[:T]
        tick_bpm_np = tick_bpm_np[:T]
        mlen_np = mlen_np[:T]

        cont_np = np.zeros((T, 3), dtype=np.float32)
        cont_np[:, 0] = np.log2(np.clip(tick_bpm_np, 40.0, 400.0) / 120.0)
        cont_np[:, 1] = (mlen_np / 48.0) - 1.0
        cont_np[:, 2] = np.arange(T, dtype=np.float32) / max(1.0, float(T))

        audio_t = torch.from_numpy(audio_np).unsqueeze(0).to(device)
        tib_t = torch.from_numpy(tib_np).unsqueeze(0).to(device)
        bim_t = torch.from_numpy(bim_np).unsqueeze(0).to(device)
        mm4_t = torch.from_numpy(mm4_np).unsqueeze(0).to(device)
        cont_t = torch.from_numpy(cont_np).unsqueeze(0).to(device)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            enc_out, gogo_logits = model.encode_audio_long(audio_t, tib_t, bim_t, mm4_t, cont_t)

        gogo_probs = torch.sigmoid(gogo_logits.float()).squeeze(0).cpu().numpy()
        bar_rms = np.array(
            [float(np.mean(audio_np[m * ticks_per_meas : (m + 1) * ticks_per_meas, 192])) for m in range(num_measures)],
            dtype=np.float32,
        )
        base_bpm = float(s.get("base_bpm", 140.0))
        duration_sec = float(s.get("duration_sec", max(10.0, num_measures * 4.0 * 60.0 / max(40.0, base_bpm))))
        gogo_ranges = _gogo_probs_to_ranges(
            gogo_probs,
            num_measures,
            ticks_per_meas,
            bar_rms=bar_rms,
            bpm=base_bpm,
        )

        course_levels_map = {
            d: int(cmap[d].get("level", DEFAULT_DIFFICULTY_PRESETS[d].default_level))
            for d in ordered_diffs
        }
        levels = torch.tensor(
            [course_levels_map[d] for d in ordered_diffs],
            device=device,
            dtype=torch.long,
        )
        genre_ids = torch.full((B,), int(s.get("genre_id", GENRE_TO_ID["Unknown"])), device=device, dtype=torch.long)

        gogo_tick_np = np.zeros(T, dtype=np.bool_)
        for gs, ge in gogo_ranges:
            gogo_tick_np[gs * ticks_per_meas : min(T, (ge + 1) * ticks_per_meas)] = True
        gogo_tick_t = torch.from_numpy(gogo_tick_np).to(device)

        seed = compute_deterministic_seed(str(s.get("title", "val")), base_bpm, T)

        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            gen_tokens = model.generate(
                enc_out=enc_out.expand(B, -1, -1),
                tick_in_beat=tib_t.squeeze(0),
                course_id=course_ids,
                level=levels,
                genre_id=genre_ids,
                temperature=temperature,
                top_p=top_p,
                allow_48th_ticks=False,
                gogo_tick_mask=gogo_tick_t,
                seed=seed,
            )

        gen_np = gen_tokens.cpu().numpy()
        raw_map = {d: gen_np[i] for i, d in enumerate(ordered_diffs)}
        pol_map = {
            d: _polish_ml_course_tokens(
                gen_np[i],
                d,
                num_measures,
                audio_np,
                gogo_ranges,
                chart_cfg,
                ticks_per_meas,
                bpm=base_bpm,
                course_level=course_levels_map[d],
            )
            for i, d in enumerate(ordered_diffs)
        }
        pol_map = _reconcile_ml_course_suite(
            polished_map=pol_map,
            ordered_difficulties=ordered_diffs,
            num_measures=num_measures,
            audio_feats_np=audio_np,
            gogo_ranges=gogo_ranges,
            config=chart_cfg,
            ticks_per_meas=ticks_per_meas,
            bpm=base_bpm,
            course_levels=course_levels_map,
        )

        raw_tja, _ = assemble_tja_from_tokens(
            course_tokens=raw_map,
            ordered_difficulties=ordered_diffs,
            num_measures=num_measures,
            bpm=base_bpm,
            duration_sec=duration_sec,
            offset_sec=0.0,
            demo_start_sec=0.0,
            title=str(s.get("title", "ValSong")),
            artist="Val",
            genre=str(s.get("genre", "Variety")),
            gogo_ranges=gogo_ranges,
            config=chart_cfg,
            ticks_per_meas=ticks_per_meas,
        )
        pol_tja, _ = assemble_tja_from_tokens(
            course_tokens=pol_map,
            ordered_difficulties=ordered_diffs,
            num_measures=num_measures,
            bpm=base_bpm,
            duration_sec=duration_sec,
            offset_sec=0.0,
            demo_start_sec=0.0,
            title=str(s.get("title", "ValSong")),
            artist="Val",
            genre=str(s.get("genre", "Variety")),
            gogo_ranges=gogo_ranges,
            config=chart_cfg,
            ticks_per_meas=ticks_per_meas,
        )

        raw_rep = evaluate_tja_namco_quality(raw_tja)
        pol_rep = evaluate_tja_namco_quality(pol_tja)
        raw_scores.append(raw_rep.score)
        pol_scores.append(pol_rep.score)
        if pol_rep.passed:
            pol_passes += 1
        else:
            for chk in pol_rep.checks:
                if not chk.passed:
                    pol_fail_counts[f"{chk.category}/{chk.name}"] += 1

        oni_raw = raw_rep.courses.get("Oni")
        if oni_raw is not None:
            raw_oni_alt.append(oni_raw.max_alt_chain)
            if oni_raw.cluster16_total > 0:
                raw_oni_odd.append(oni_raw.cluster16_odd_ratio)
            if oni_raw.gogo_time_share > 0.0:
                raw_gogo_lifts.append(oni_raw.gogo_nps_lift)

    if not raw_scores:
        return {}

    return {
        "n_songs": len(raw_scores),
        "raw_namco_score": round(float(np.mean(raw_scores)), 2),
        "pol_namco_score": round(float(np.mean(pol_scores)), 2),
        "pol_pass_rate": round(float(pol_passes) / float(len(pol_scores)), 3),
        "raw_oni_max_alt": round(float(np.mean(raw_oni_alt)), 2) if raw_oni_alt else 0.0,
        "raw_oni_odd_ratio": round(float(np.mean(raw_oni_odd)), 3) if raw_oni_odd else 0.0,
        "raw_gogo_lift": round(float(np.mean(raw_gogo_lifts)), 3) if raw_gogo_lifts else 0.0,
        "top_failed_checks": dict(pol_fail_counts.most_common(5)),
    }


def _load_resumed_history(history_path: Path, start_epoch: int) -> List[Dict[str, Any]]:
    """Load prior training history rows (< start_epoch) when resuming so earlier epochs are preserved."""
    if not history_path.exists():
        return []
    try:
        loaded = json.loads(history_path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            return [row for row in loaded if isinstance(row, dict) and int(row.get("epoch", 0)) < start_epoch]
    except Exception:
        pass
    return []


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = _select_device(args.device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"[train] Precision: {'bf16' if use_bf16 else 'fp32'}")

    manifest_path = args.cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_songs = manifest.get("songs", [])
    all_charts = manifest["charts"]

    raw_train_charts = [c for c in all_charts if c["split"] == "train"]
    train_charts, dropped_train = filter_misaligned_charts(
        raw_train_charts,
        songs=all_songs,
        max_align_lag_ms=args.max_align_lag_ms,
        min_align_ratio=args.min_align_ratio,
    )
    val_charts = [c for c in all_charts if c["split"] == "val"]
    test_charts = [c for c in all_charts if c["split"] == "test"]
    val_songs = [s for s in all_songs if s.get("split") == "val"]
    test_songs = [s for s in all_songs if s.get("split") == "test"]
    print(
        f"[train] Splits: train={len(train_charts)} charts (filtered {dropped_train} misaligned), "
        f"val={len(val_charts)}, test={len(test_charts)}"
    )

    # Auto-detect feature dimension from cache (supports both legacy 196-dim and v3 212-dim Demucs caches)
    detected_audio_dim = int(manifest.get("summary", {}).get("audio_feat_dim", 0))
    if detected_audio_dim <= 0 and train_charts:
        sample_npz = args.cache_dir / train_charts[0]["npz"]
        if sample_npz.exists():
            with np.load(sample_npz) as sd:
                a0 = sd.get(f"audio_{train_charts[0]['audio_idx']}")
                if a0 is not None and a0.ndim == 2:
                    detected_audio_dim = int(a0.shape[1])
    if detected_audio_dim <= 0:
        detected_audio_dim = AUDIO_FEAT_DIM

    cfg = ModelConfig(
        audio_dim=detected_audio_dim,
        d_model=args.d_model,
        n_heads=args.n_heads,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        ff_dim=args.ff_dim,
        dropout=args.dropout,
        max_train_len=args.seq_len,
        gogo_pooling=args.gogo_pooling,
        gogo_multiscale=args.gogo_multiscale,
        gogo_bar_dim=args.gogo_bar_dim,
        gogo_dropout=args.gogo_dropout,
    )
    model = TaikoChartTransformer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[train] TaikoChartTransformer parameters: {n_params / 1e6:.2f}M "
        f"(audio_dim={cfg.audio_dim}, gogo_multiscale={cfg.gogo_multiscale}, gogo_pooling={cfg.gogo_pooling}, "
        f"gogo_dropout={cfg.gogo_dropout}, focal_gamma={args.gogo_focal_gamma}, dice_w={args.gogo_dice_weight}, "
        f"stem_drop={args.stem_dropout_prob}, prev_corrupt={args.prev_tok_corrupt_prob})"
    )

    train_ds = NamcoChartDataset(
        args.cache_dir,
        train_charts,
        seq_len=args.seq_len,
        is_train=True,
        prev_tok_corrupt_prob=args.prev_tok_corrupt_prob,
        time_mask_prob=args.time_mask_prob,
        stem_dropout_prob=args.stem_dropout_prob,
    )
    val_ds = NamcoChartDataset(args.cache_dir, val_charts, seq_len=args.seq_len, is_train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(0, min(4, args.num_workers)),
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )

    # Separate weight decay (no decay on norms, biases, embeddings)
    decay_params = []
    no_decay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "emb" in name or "bias" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    total_steps = args.epochs * len(train_loader)
    warmup_steps = min(500, max(50, int(total_steps * 0.04)))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.out_dir / "taiko_transformer_best.pt"
    last_path = args.out_dir / "taiko_transformer_last.pt"
    history_path = args.out_dir / "train_history.json"

    start_epoch = 1
    best_val_score = float("inf")
    history: List[Dict[str, Any]] = []

    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_score = float(ckpt.get("best_val_loss", float("inf")))
        history = _load_resumed_history(history_path, start_epoch)
        print(
            f"[train] Resumed from {args.resume} at epoch {start_epoch} "
            f"(best_val_score={best_val_score:.4f}, preserved_history={len(history)} epochs)"
        )

    global_step = (start_epoch - 1) * len(train_loader)
    t_train_start = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        tr_loss_sum = 0.0
        tr_note_sum = 0.0
        tr_gogo_sum = 0.0
        tr_gogo_w_sum = 0.0
        n_steps = 0

        for step_i, batch in enumerate(train_loader):
            audio = batch["audio"].to(device, non_blocking=True)
            tib = batch["tib"].to(device, non_blocking=True)
            bim = batch["bim"].to(device, non_blocking=True)
            mm4 = batch["mm4"].to(device, non_blocking=True)
            cont = batch["cont"].to(device, non_blocking=True)
            prev_toks = batch["prev_toks"].to(device, non_blocking=True)
            target_toks = batch["target_toks"].to(device, non_blocking=True)
            gogo = batch["gogo"].to(device, non_blocking=True)
            gogo_w = batch["gogo_weight"].to(device, non_blocking=True)
            course_id = batch["course_id"].to(device, non_blocking=True)
            level = batch["level"].to(device, non_blocking=True)
            genre_id = batch["genre_id"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                note_logits, gogo_logits = model(audio, tib, bim, mm4, cont, prev_toks, course_id, level, genre_id)
                loss, n_loss, g_loss = compute_losses(
                    note_logits,
                    gogo_logits,
                    target_toks,
                    gogo,
                    gogo_weight=args.gogo_weight,
                    gogo_label_smoothing=args.gogo_label_smoothing,
                    gogo_sample_weights=gogo_w,
                    gogo_focal_gamma=args.gogo_focal_gamma,
                    gogo_dice_weight=args.gogo_dice_weight,
                )

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            tr_loss_sum += float(loss.item())
            tr_note_sum += float(n_loss.item())
            tr_gogo_sum += float(g_loss.item())
            tr_gogo_w_sum += float(gogo_w.mean().item())
            n_steps += 1
            global_step += 1

        val_metrics = evaluate(model, val_loader, device, use_bf16)
        ep_sec = time.time() - ep_t0
        cur_lr = scheduler.get_last_lr()[0]

        tr_loss = tr_loss_sum / max(1, n_steps)
        tr_note = tr_note_sum / max(1, n_steps)
        tr_gogo_weighted = tr_gogo_sum / max(1, n_steps)
        # Rescale weighted train_gogo back to 1x BCE scale so it compares directly with val_gogo
        tr_gogo_w_mean = tr_gogo_w_sum / max(1, n_steps)
        tr_gogo = tr_gogo_weighted / max(1e-6, tr_gogo_w_mean)

        # Select best checkpoint prioritizing val_note while rewarding calibrated high-F1 Go-Go
        val_select = val_metrics["note_loss"] + args.val_gogo_select_weight * (
            0.5 * val_metrics["gogo_loss"] + 0.5 * (1.0 - val_metrics["gogo_f1"])
        )
        is_best = val_select < best_val_score
        if is_best:
            best_val_score = val_select

        row: Dict[str, Any] = {
            "epoch": epoch,
            "lr": round(cur_lr, 6),
            "train_loss": round(tr_loss, 4),
            "train_note": round(tr_note, 4),
            "train_gogo": round(tr_gogo, 4),
            "train_gogo_weighted": round(tr_gogo_weighted, 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_note": round(val_metrics["note_loss"], 4),
            "val_gogo": round(val_metrics["gogo_loss"], 4),
            "val_select": round(val_select, 4),
            "val_onset_f1": round(val_metrics["onset_f1"], 4),
            "val_dk_acc": round(val_metrics["dk_acc"], 4),
            "val_gogo_f1": round(val_metrics["gogo_f1"], 4),
            "val_density_ratio": round(val_metrics["density_ratio"], 3),
            "sec": round(ep_sec, 1),
        }

        star = " *BEST*" if is_best else ""
        print(
            f"Ep {epoch:02d}/{args.epochs:02d} ({ep_sec:5.1f}s) | lr={cur_lr:.2e} | "
            f"tr={tr_loss:.4f} (n={tr_note:.4f}, g={tr_gogo:.4f}) | "
            f"val={val_metrics['loss']:.4f} (n={val_metrics['note_loss']:.4f}, g={val_metrics['gogo_loss']:.4f}) | "
            f"onsetF1={val_metrics['onset_f1']:.3f} DK={val_metrics['dk_acc']:.3f} "
            f"gogoF1={val_metrics['gogo_f1']:.3f} dens={val_metrics['density_ratio']:.2f}{star}",
            flush=True,
        )

        # Periodic autoregressive Namco rubric validation on held-out songs
        if (
            args.eval_gen_every > 0
            and val_songs
            and (epoch % args.eval_gen_every == 0 or epoch == args.epochs)
        ):
            gen_t0 = time.time()
            gen_metrics = evaluate_autoregressive_namco(
                model=model,
                cache_dir=args.cache_dir,
                songs=val_songs,
                device=device,
                use_bf16=use_bf16,
                max_songs=args.eval_gen_songs,
            )
            if gen_metrics:
                row["val_gen"] = gen_metrics
                top_fails = gen_metrics.get("top_failed_checks") or {}
                fail_str = (
                    " | top_fails=" + ", ".join(f"{k}({v})" for k, v in top_fails.items())
                    if top_fails
                    else ""
                )
                print(
                    f"  [VAL-GEN ({gen_metrics['n_songs']} songs, {time.time() - gen_t0:.1f}s)] "
                    f"raw_namco={gen_metrics['raw_namco_score']:.1f} | "
                    f"pol_namco={gen_metrics['pol_namco_score']:.1f} "
                    f"(pass={gen_metrics['pol_pass_rate'] * 100:.0f}%) | "
                    f"raw_oni_alt={gen_metrics['raw_oni_max_alt']:.1f} "
                    f"raw_odd={gen_metrics['raw_oni_odd_ratio']:.2f} "
                    f"raw_gogo_lift={gen_metrics['raw_gogo_lift']:.2f}x{fail_str}",
                    flush=True,
                )

        history.append(row)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        ckpt_payload = {
            "model_config": cfg.to_dict(),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "best_val_loss": best_val_score,
            "val_metrics": val_metrics,
        }
        torch.save(ckpt_payload, last_path)
        if is_best:
            # Save lightweight inference checkpoint (weights + config + metrics) as best
            torch.save(
                {
                    "model_config": cfg.to_dict(),
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "best_val_loss": best_val_score,
                    "val_metrics": val_metrics,
                },
                best_path,
            )

    # Final evaluation on held-out test split with best checkpoint
    if best_path.exists() and test_charts:
        best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state"])
        test_ds = NamcoChartDataset(args.cache_dir, test_charts, seq_len=args.seq_len, is_train=False)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
        test_metrics = evaluate(model, test_loader, device, use_bf16)
        print(
            f"\n[TEST] best_epoch={best_ckpt['epoch']} | "
            f"loss={test_metrics['loss']:.4f} note={test_metrics['note_loss']:.4f} gogo={test_metrics['gogo_loss']:.4f} | "
            f"onsetF1={test_metrics['onset_f1']:.3f} DK={test_metrics['dk_acc']:.3f} "
            f"gogoF1={test_metrics['gogo_f1']:.3f} dens={test_metrics['density_ratio']:.2f}",
            flush=True,
        )
        if args.eval_gen_songs > 0 and test_songs:
            test_gen = evaluate_autoregressive_namco(
                model=model,
                cache_dir=args.cache_dir,
                songs=test_songs,
                device=device,
                use_bf16=use_bf16,
                max_songs=args.eval_gen_songs,
            )
            if test_gen:
                top_fails = test_gen.get("top_failed_checks") or {}
                fail_str = (
                    " | top_fails=" + ", ".join(f"{k}({v})" for k, v in top_fails.items())
                    if top_fails
                    else ""
                )
                print(
                    f"[TEST-GEN ({test_gen['n_songs']} songs)] "
                    f"raw_namco={test_gen['raw_namco_score']:.1f} | "
                    f"pol_namco={test_gen['pol_namco_score']:.1f} "
                    f"(pass={test_gen['pol_pass_rate'] * 100:.0f}%) | "
                    f"raw_oni_alt={test_gen['raw_oni_max_alt']:.1f} "
                    f"raw_odd={test_gen['raw_oni_odd_ratio']:.2f} "
                    f"raw_gogo_lift={test_gen['raw_gogo_lift']:.2f}x{fail_str}",
                    flush=True,
                )

    print(f"[train] Done in {(time.time() - t_train_start) / 60.0:.1f} min. Best model: {best_path}")


def train_gogo_stage2(args: argparse.Namespace) -> None:
    """Stage-2 full-song Go-Go head training on frozen encoder/decoder weights.

    Precomputes full-song 104-dim bar-level audio/Demucs/progress/self-similarity cues once per
    unique song (eliminating 4-5x course duplication), then trains a regularized `GlobalGoGoHead`
    (3-layer bar-level RoPE Transformer + multi-scale boundary convs) over full songs with
    Focal + Soft-Dice loss. Preserves exact Stage-1 note_loss / onsetF1 / DK_acc while
    dramatically lifting full-song Go-Go F1.
    """
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = _select_device(args.device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    ckpt = torch.load(args.stage2_gogo_ckpt, map_location=device, weights_only=False)

    # Upgrade config to v3.1 GlobalGoGoHead while preserving every encoder & decoder weight
    new_cfg = ModelConfig.from_dict(ckpt["model_config"])
    new_cfg.gogo_global_bigru = True
    new_cfg.gogo_pooling = True
    new_cfg.gogo_bar_dim = args.gogo_bar_dim
    new_cfg.gogo_dropout = max(0.35, float(args.gogo_dropout))

    model = TaikoChartTransformer(new_cfg).to(device)
    base_sd = {k: v for k, v in ckpt["model_state"].items() if not k.startswith("gogo_head.")}
    missing, unexpected = model.load_state_dict(base_sd, strict=False)
    assert not unexpected, f"Unexpected keys loading stage-1 weights: {unexpected}"
    assert all(k.startswith("gogo_head.") for k in missing), f"Missing non-gogo keys: {missing}"

    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("gogo_head.")

    gogo_params = sum(p.numel() for p in model.gogo_head.parameters())
    print(
        f"[stage2-gogo] Loaded frozen backbone from {args.stage2_gogo_ckpt} (ep={ckpt.get('epoch')}); "
        f"training pure song-structure GlobalGoGoHead ({gogo_params / 1e3:.1f}K params, dropout={new_cfg.gogo_dropout})",
        flush=True,
    )

    manifest = json.loads((args.cache_dir / "manifest.json").read_text(encoding="utf-8"))
    all_songs = manifest.get("songs", [])
    all_charts = manifest.get("charts", [])
    pool = max(1, int(new_cfg.gogo_pool_size))

    # Precompute full-song (bar_aux [M, 104], bar_gogo [M]) once per unique song (~10s total!)
    t0 = time.time()
    split_data: Dict[str, List[Tuple[torch.Tensor, torch.Tensor]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    with torch.no_grad():
        for s in all_songs:
            sp = s.get("split", "train")
            if sp not in split_data:
                continue
            charts = s.get("charts", [])
            if not charts:
                continue
            ch = max(charts, key=lambda c: (c["course_id"], c["num_notes"]))
            c_idx, a_idx = int(ch["chart_idx"]), int(ch["audio_idx"])
            npz_path = args.cache_dir / s["npz"]
            if not npz_path.exists():
                continue
            with np.load(npz_path) as d:
                audio = d[f"audio_{a_idx}"][:, : new_cfg.audio_dim].astype(np.float32)
                gogo = d[f"c{c_idx}_gogo"].astype(np.float32)
                tbpm = d[f"c{c_idx}_tick_bpm"].astype(np.float32)
                mlen = d[f"c{c_idx}_meas_len_ticks"].astype(np.float32)

            T = len(gogo)
            if T < pool * 4:
                continue
            num_bars = (T + pool - 1) // pool
            cont = np.zeros((T, 3), dtype=np.float32)
            cont[:, 0] = np.log2(np.clip(tbpm, 40.0, 400.0) / 120.0)
            cont[:, 1] = (mlen / 48.0) - 1.0
            cont[:, 2] = np.arange(T, dtype=np.float32) / max(1.0, float(T))

            audio_t = torch.from_numpy(audio).unsqueeze(0).to(device)
            cont_t = torch.from_numpy(cont).unsqueeze(0).to(device)
            bar_aux = GlobalGoGoHead.extract_bar_aux(
                audio_feats=audio_t,
                cont_feats=cont_t,
                num_bars=num_bars,
                pool=pool,
                batch_size=1,
                device=device,
                dtype=torch.float32,
            )
            rem = T % pool
            gogo_t = torch.from_numpy(gogo)
            if rem != 0:
                gogo_t = torch.cat([gogo_t, gogo_t[-1:].expand(pool - rem)], dim=0)
            bar_gogo = (gogo_t.view(num_bars, pool).mean(dim=1) >= 0.5).float()

            split_data[sp].append((bar_aux.squeeze(0).float().cpu(), bar_gogo.cpu()))

    print(
        f"[stage2-gogo] Precomputed full-song bar structure features in {time.time() - t0:.1f}s "
        f"(train={len(split_data['train'])}, val={len(split_data['val'])}, test={len(split_data['test'])} unique songs)",
        flush=True,
    )

    head = model.gogo_head
    assert isinstance(head, GlobalGoGoHead)

    def _collate_songs(batch_items, is_train: bool):
        B = len(batch_items)
        processed = []
        for ba, bg in batch_items:
            M = ba.shape[0]
            if is_train and M > 40 and random.random() < 0.15:
                crop_m = random.randint(32, M)
                s_m = random.randint(0, M - crop_m)
                ba = ba[s_m : s_m + crop_m]
                bg = bg[s_m : s_m + crop_m]
            processed.append((ba, bg))

        max_m = max(x[0].shape[0] for x in processed)
        ba_pad = torch.zeros((B, max_m, processed[0][0].shape[1]), dtype=torch.float32)
        bg_pad = torch.full((B, max_m), -1.0, dtype=torch.float32)
        valid_mask = torch.zeros((B, max_m), dtype=torch.bool)
        for i, (ba, bg) in enumerate(processed):
            m = ba.shape[0]
            ba_f = ba.clone()
            if is_train:
                if random.random() < float(getattr(args, "stem_dropout_prob", 0.12)):
                    # Simulate --stem-mode fast (zero Demucs stats/deltas + neutral 0.5 stem ranks)
                    ba_f = GlobalGoGoHead.mask_stem_bar_aux(ba_f)
                else:
                    ba_f[:, :62] = ba_f[:, :62] * random.uniform(0.92, 1.08) + torch.randn_like(ba_f[:, :62]) * 0.04
            ba_pad[i, :m] = ba_f
            bg_pad[i, :m] = bg
            valid_mask[i, :m] = True
        return ba_pad.to(device), bg_pad.to(device), valid_mask.to(device)

    @torch.no_grad()
    def _eval_songs(items):
        head.eval()
        tp = fp = fn = 0
        bce_sum = 0.0
        n_bars = 0
        bs = 32
        for i0 in range(0, len(items), bs):
            ba, bg, vmask = _collate_songs(items[i0 : i0 + bs], is_train=False)
            logits = head.forward_bars(None, ba, valid_bar_mask=vmask).squeeze(-1)
            bce = F.binary_cross_entropy_with_logits(logits[vmask], bg[vmask], reduction="sum")
            bce_sum += float(bce.item())
            n_bars += int(vmask.sum().item())
            pred = (logits > 0.0) & vmask
            true = (bg > 0.5) & vmask
            tp += int((pred & true).sum().item())
            fp += int((pred & ~true).sum().item())
            fn += int((~pred & true).sum().item())
        f1 = 2.0 * tp / max(1, 2 * tp + fp + fn)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        return {"bce": bce_sum / max(1, n_bars), "f1": f1, "p": prec, "r": rec}

    optimizer = torch.optim.AdamW(head.parameters(), lr=args.stage2_lr, weight_decay=args.stage2_wd)
    epochs = int(args.stage2_epochs)
    bs = 32
    total_steps = epochs * max(1, len(split_data["train"]) // bs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps), eta_min=1e-5)

    best_f1 = -1.0
    best_bce = float("inf")
    best_state = None
    best_ep = 0

    train_items = list(split_data["train"])
    for ep in range(1, epochs + 1):
        head.train()
        random.shuffle(train_items)
        tr_loss_sum = 0.0
        n_b = 0
        for i0 in range(0, len(train_items), bs):
            batch_it = train_items[i0 : i0 + bs]
            if len(batch_it) < 4:
                continue
            ba, bg, vmask = _collate_songs(batch_it, is_train=True)
            optimizer.zero_grad(set_to_none=True)
            logits = head.forward_bars(None, ba, valid_bar_mask=vmask).squeeze(-1)

            targets_raw = bg.clamp(0.0, 1.0)
            eps = 0.03
            targets = targets_raw * (1.0 - eps) + 0.5 * eps
            per_bar = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
            if args.gogo_focal_gamma > 0.0:
                probs_det = torch.sigmoid(logits).detach()
                pt = probs_det * (targets_raw > 0.5).float() + (1.0 - probs_det) * (targets_raw <= 0.5).float()
                per_bar = per_bar * (1.0 - pt).clamp_min(1e-4).pow(float(args.gogo_focal_gamma))
            vf = vmask.float()
            bce_l = (per_bar * vf).sum() / vf.sum().clamp_min(1.0)

            probs = torch.sigmoid(logits)
            y_bin = (targets_raw > 0.5).float()
            inter = (probs * y_bin * vf).sum()
            denom = ((probs + y_bin) * vf).sum()
            dice_l = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)

            loss = (1.0 - float(args.gogo_dice_weight)) * bce_l + float(args.gogo_dice_weight) * dice_l
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tr_loss_sum += float(loss.item())
            n_b += 1

        vm = _eval_songs(split_data["val"])
        score = vm["f1"] - 0.08 * vm["bce"]
        best_score = best_f1 - 0.08 * best_bce if best_state is not None else -999.0
        star = ""
        if score > best_score:
            best_f1 = vm["f1"]
            best_bce = vm["bce"]
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            star = " *BEST*"
        if ep == 1 or ep % 5 == 0 or star:
            print(
                f"  [S2 Ep {ep:02d}/{epochs:02d}] tr={tr_loss_sum/max(1,n_b):.4f} | "
                f"val_full: bce={vm['bce']:.4f} F1={vm['f1']:.3f} (P={vm['p']:.3f} R={vm['r']:.3f}){star}",
                flush=True,
            )

    assert best_state is not None
    head.load_state_dict(best_state)
    tm = _eval_songs(split_data["test"])
    print(
        f"\n[STAGE-2 FULL-SONG TEST] best_ep={best_ep} | "
        f"gogo_bce={tm['bce']:.4f} | gogoF1={tm['f1']:.3f} (P={tm['p']:.3f} R={tm['r']:.3f})",
        flush=True,
    )

    # Also verify standard 32-bar crop test metrics (confirms exact Stage-1 note_loss / onsetF1 / DK_acc!)
    test_charts = [c for c in all_charts if c["split"] == "test"]
    test_ds = NamcoChartDataset(args.cache_dir, test_charts, seq_len=new_cfg.max_train_len, is_train=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    crop_metrics = evaluate(model, test_loader, device, use_bf16)
    print(
        f"[STAGE-2 CROP TEST] note={crop_metrics['note_loss']:.4f} gogo={crop_metrics['gogo_loss']:.4f} | "
        f"onsetF1={crop_metrics['onset_f1']:.3f} DK={crop_metrics['dk_acc']:.3f} "
        f"gogoF1={crop_metrics['gogo_f1']:.3f} dens={crop_metrics['density_ratio']:.2f}",
        flush=True,
    )

    out_path = args.out_dir / "taiko_transformer_best.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_config": new_cfg.to_dict(),
            "model_state": model.state_dict(),
            "epoch": ckpt.get("epoch", 0),
            "stage2_gogo_epoch": best_ep,
            "best_val_loss": ckpt.get("best_val_loss", 0.0),
            "val_metrics": {
                **(ckpt.get("val_metrics") or {}),
                "stage2_val_full_gogo_f1": round(best_f1, 4),
                "stage2_val_full_gogo_bce": round(best_bce, 4),
                "stage2_test_full_gogo_f1": round(tm["f1"], 4),
                "stage2_test_full_gogo_bce": round(tm["bce"], 4),
            },
        },
        out_path,
    )
    print(f"[stage2-gogo] Saved merged ML v3.1 checkpoint to {out_path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train TaikoChartTransformer on OpenTaiko Hub dataset.")
    parser.add_argument("--cache-dir", type=Path, default=Path("data/namco_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("models"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=1536)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--enc-layers", type=int, default=4)
    parser.add_argument("--dec-layers", type=int, default=6)
    parser.add_argument("--ff-dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None)
    # v2/v3 ML training improvements
    parser.add_argument("--no-gogo-pooling", dest="gogo_pooling", action="store_false", default=True)
    parser.add_argument("--no-gogo-multiscale", dest="gogo_multiscale", action="store_false", default=True)
    parser.add_argument("--gogo-bar-dim", type=int, default=192)
    parser.add_argument("--gogo-dropout", type=float, default=0.35)
    parser.add_argument("--gogo-weight", type=float, default=0.35)
    parser.add_argument("--gogo-focal-gamma", type=float, default=1.5)
    parser.add_argument("--gogo-dice-weight", type=float, default=0.35)
    parser.add_argument("--gogo-label-smoothing", type=float, default=0.05)
    parser.add_argument("--val-gogo-select-weight", type=float, default=0.06)
    parser.add_argument("--stem-dropout-prob", type=float, default=0.12)
    parser.add_argument("--prev-tok-corrupt-prob", type=float, default=0.12)
    parser.add_argument("--time-mask-prob", type=float, default=0.40)
    parser.add_argument("--max-align-lag-ms", type=float, default=35.0)
    parser.add_argument("--min-align-ratio", type=float, default=1.35)
    parser.add_argument("--eval-gen-every", type=int, default=5)
    parser.add_argument("--eval-gen-songs", type=int, default=8)
    # Stage-2 full-song Go-Go head calibration on frozen backbone
    parser.add_argument("--stage2-gogo-ckpt", type=Path, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=40)
    parser.add_argument("--stage2-lr", type=float, default=1e-3)
    parser.add_argument("--stage2-wd", type=float, default=0.15)
    args = parser.parse_args()

    if args.stage2_gogo_ckpt is not None:
        train_gogo_stage2(args)
    else:
        train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
