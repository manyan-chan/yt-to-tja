"""Train and evaluate TaikoChartTransformer on the precomputed OpenTaiko Hub dataset.

Usage:
    python -m yt_to_tja.ml.train --cache-dir data/namco_cache --out-dir models --epochs 30 --batch-size 16
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from yt_to_tja.ml import (
    GENRE_TO_ID,
    TOK_BIG_KA,
    TOK_BOS,
    TOK_DON,
    TOK_EMPTY,
    TOK_KA,
)
from yt_to_tja.ml.model import ModelConfig, TaikoChartTransformer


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


class NamcoChartDataset(Dataset):
    """Dataset of beat-aligned Namco charts with random measure-aligned window cropping and SpecAugment."""

    def __init__(
        self,
        cache_dir: Path,
        charts: List[Dict[str, Any]],
        seq_len: int = 1536,
        is_train: bool = True,
        genre_dropout: float = 0.15,
        spec_augment: bool = True,
    ) -> None:
        self.cache_dir = cache_dir
        self.charts = charts
        self.seq_len = seq_len
        self.is_train = is_train
        self.genre_dropout = genre_dropout
        self.spec_augment = spec_augment
        self._lru: Optional[LRUSongCache] = None
        self.unknown_genre_id = GENRE_TO_ID["Unknown"]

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
            # Light frequency-band masking across the 48 Mel bins (applied consistently across scales)
            if random.random() < 0.35:
                f_w = random.randint(2, 6)
                f0 = random.randint(0, 48 - f_w)
                for scale_off in (0, 48, 96, 144):
                    audio_out[:valid_len, scale_off + f0 : scale_off + f0 + f_w] = 0.0

        target_toks = np.full(L, -100, dtype=np.int64)
        target_toks[:valid_len] = tokens[start:end].astype(np.int64)

        prev_toks = np.zeros(L, dtype=np.int64)
        prev_toks[0] = TOK_BOS if start == 0 else int(tokens[start - 1])
        if valid_len > 1:
            prev_toks[1:valid_len] = tokens[start : end - 1].astype(np.int64)

        gogo_out = np.full(L, -1.0, dtype=np.float32)
        gogo_out[:valid_len] = gogo[start:end].astype(np.float32)

        tib_out = np.zeros(L, dtype=np.int64)
        tib_out[:valid_len] = tib[start:end]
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

        return {
            "audio": torch.from_numpy(audio_out),
            "tib": torch.from_numpy(tib_out),
            "bim": torch.from_numpy(bim_out),
            "mm4": torch.from_numpy(mm4_out),
            "cont": torch.from_numpy(cont_out),
            "prev_toks": torch.from_numpy(prev_toks),
            "target_toks": torch.from_numpy(target_toks),
            "gogo": torch.from_numpy(gogo_out),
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Unweighted cross-entropy keeps output probabilities calibrated for sampling!
    note_loss = F.cross_entropy(
        note_logits.reshape(-1, note_logits.shape[-1]),
        target_toks.reshape(-1),
        ignore_index=-100,
    )

    gogo_valid = gogo_targets >= 0.0
    if gogo_valid.any():
        gogo_loss = F.binary_cross_entropy_with_logits(
            gogo_logits[gogo_valid],
            gogo_targets[gogo_valid],
        )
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


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = _select_device(args.device)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"[train] Precision: {'bf16' if use_bf16 else 'fp32'}")

    manifest_path = args.cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    all_charts = manifest["charts"]

    train_charts = [c for c in all_charts if c["split"] == "train"]
    val_charts = [c for c in all_charts if c["split"] == "val"]
    test_charts = [c for c in all_charts if c["split"] == "test"]
    print(f"[train] Splits: train={len(train_charts)} charts, val={len(val_charts)}, test={len(test_charts)}")

    cfg = ModelConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        ff_dim=args.ff_dim,
        dropout=args.dropout,
        max_train_len=args.seq_len,
    )
    model = TaikoChartTransformer(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] TaikoChartTransformer parameters: {n_params / 1e6:.2f}M")

    train_ds = NamcoChartDataset(args.cache_dir, train_charts, seq_len=args.seq_len, is_train=True)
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
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []

    if args.resume and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        if "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"[train] Resumed from {args.resume} at epoch {start_epoch} (best_val_loss={best_val_loss:.4f})")

    global_step = (start_epoch - 1) * len(train_loader)
    t_train_start = time.time()

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        ep_t0 = time.time()
        tr_loss_sum = 0.0
        tr_note_sum = 0.0
        tr_gogo_sum = 0.0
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
            course_id = batch["course_id"].to(device, non_blocking=True)
            level = batch["level"].to(device, non_blocking=True)
            genre_id = batch["genre_id"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                note_logits, gogo_logits = model(audio, tib, bim, mm4, cont, prev_toks, course_id, level, genre_id)
                loss, n_loss, g_loss = compute_losses(note_logits, gogo_logits, target_toks, gogo)

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            tr_loss_sum += float(loss.item())
            tr_note_sum += float(n_loss.item())
            tr_gogo_sum += float(g_loss.item())
            n_steps += 1
            global_step += 1

        val_metrics = evaluate(model, val_loader, device, use_bf16)
        ep_sec = time.time() - ep_t0
        cur_lr = scheduler.get_last_lr()[0]

        tr_loss = tr_loss_sum / max(1, n_steps)
        tr_note = tr_note_sum / max(1, n_steps)
        tr_gogo = tr_gogo_sum / max(1, n_steps)

        is_best = val_metrics["note_loss"] < best_val_loss
        if is_best:
            best_val_loss = val_metrics["note_loss"]

        row = {
            "epoch": epoch,
            "lr": round(cur_lr, 6),
            "train_loss": round(tr_loss, 4),
            "train_note": round(tr_note, 4),
            "train_gogo": round(tr_gogo, 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_note": round(val_metrics["note_loss"], 4),
            "val_gogo": round(val_metrics["gogo_loss"], 4),
            "val_onset_f1": round(val_metrics["onset_f1"], 4),
            "val_dk_acc": round(val_metrics["dk_acc"], 4),
            "val_gogo_f1": round(val_metrics["gogo_f1"], 4),
            "val_density_ratio": round(val_metrics["density_ratio"], 3),
            "sec": round(ep_sec, 1),
        }
        history.append(row)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

        star = " *BEST*" if is_best else ""
        print(
            f"Ep {epoch:02d}/{args.epochs:02d} ({ep_sec:5.1f}s) | lr={cur_lr:.2e} | "
            f"tr={tr_loss:.4f} (n={tr_note:.4f}, g={tr_gogo:.4f}) | "
            f"val={val_metrics['loss']:.4f} (n={val_metrics['note_loss']:.4f}) | "
            f"onsetF1={val_metrics['onset_f1']:.3f} DK={val_metrics['dk_acc']:.3f} "
            f"gogoF1={val_metrics['gogo_f1']:.3f} dens={val_metrics['density_ratio']:.2f}{star}",
            flush=True,
        )

        ckpt_payload = {
            "model_config": cfg.to_dict(),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": epoch,
            "best_val_loss": best_val_loss,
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
                    "best_val_loss": best_val_loss,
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
            f"loss={test_metrics['loss']:.4f} note={test_metrics['note_loss']:.4f} | "
            f"onsetF1={test_metrics['onset_f1']:.3f} DK={test_metrics['dk_acc']:.3f} "
            f"gogoF1={test_metrics['gogo_f1']:.3f} dens={test_metrics['density_ratio']:.2f}",
            flush=True,
        )

    print(f"[train] Done in {(time.time() - t_train_start) / 60.0:.1f} min. Best model: {best_path}")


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
    args = parser.parse_args()

    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
