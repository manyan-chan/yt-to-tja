"""Beat-Aligned Bidirectional Audio Encoder + Causal Autoregressive Chart Decoder (RoPE + SwiGLU + FlashAttention)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from yt_to_tja.config import get_creativity_profile
from yt_to_tja.ml import (
    AUDIO_FEAT_DIM,
    MAX_LEVEL,
    NUM_COURSES,
    NUM_GENRES,
    NUM_NOTE_CLASSES,
    TICKS_PER_BEAT,
    TOK_BALLOON_START,
    TOK_BIG_DON,
    TOK_BIG_KA,
    TOK_BIG_ROLL_START,
    TOK_BOS,
    TOK_DON,
    TOK_EMPTY,
    TOK_KA,
    TOK_ROLL_CONT,
    TOK_ROLL_END,
    TOK_ROLL_START,
    VOCAB_SIZE,
)


@dataclass
class ModelConfig:
    audio_dim: int = AUDIO_FEAT_DIM
    d_model: int = 384
    n_heads: int = 6
    enc_layers: int = 4
    dec_layers: int = 6
    ff_dim: int = 1024
    dropout: float = 0.10
    max_train_len: int = 1536  # 32 measures of 4/4 (128 beats, ~50s)
    max_rope_len: int = 16384
    # v2/v3 Go-Go head regularization & multi-scale/global pooling (defaults False so v1/v2 checkpoints load seamlessly)
    gogo_pooling: bool = False
    gogo_multiscale: bool = False
    gogo_global_bigru: bool = False
    gogo_bar_dim: int = 192
    gogo_dropout: float = 0.35
    gogo_pool_size: int = 48

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "ModelConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = x.float().pow(2).mean(dim=-1, keepdim=True)
        out = x.float() * torch.rsqrt(norm_x + self.eps)
        return (out * self.weight.float()).to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Precomputed 1D RoPE table supporting arbitrary offset slicing and dynamic length extension."""

    def __init__(self, head_dim: int, max_len: int = 16384, theta: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_len, device=inv_freq.device)

    def _build_cache(self, length: int, device: torch.device) -> None:
        t = torch.arange(length, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))  # [length, head_dim // 2]
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def _ensure_len(self, needed: int, device: torch.device) -> None:
        if needed > self.cos_cached.shape[0]:
            new_len = max(needed, self.cos_cached.shape[0] * 2)
            self._build_cache(new_len, device=device)

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        # x: [B, H, T, D]
        T = x.shape[2]
        self._ensure_len(offset + T, device=x.device)
        cos = self.cos_cached[offset : offset + T].to(device=x.device, dtype=x.dtype)[None, None, :, :]
        sin = self.sin_cached[offset : offset + T].to(device=x.device, dtype=x.dtype)[None, None, :, :]
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x1 * sin + x2 * cos
        return torch.stack((out1, out2), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ff_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w12 = nn.Linear(d_model, ff_dim * 2, bias=False)
        self.w3 = nn.Linear(ff_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(x1) * x2))


class TransformerBlock(nn.Module):
    """Pre-norm RoPE Transformer block supporting both bidirectional (encoder) and causal KV-cached (decoder) modes."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ff_dim: int,
        dropout: float = 0.1,
        is_causal: bool = False,
        use_cond_film: bool = False,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.is_causal = is_causal
        self.dropout = dropout
        self.use_cond_film = use_cond_film

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_drop = nn.Dropout(dropout)

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, ff_dim, dropout=dropout)

        if use_cond_film:
            # Lightweight FiLM modulation from course/level/genre conditioning
            self.film = nn.Linear(d_model, 2 * d_model)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        cond: Optional[torch.Tensor] = None,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pos_offset: int = 0,
        kv_window: int = 1536,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T, C = x.shape

        h = self.norm1(x)
        if self.use_cond_film and cond is not None:
            scale, shift = self.film(cond).chunk(2, dim=-1)
            h = h * (1.0 + scale) + shift

        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = rope(q, offset=pos_offset)
        k = rope(k, offset=pos_offset)

        new_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
            if k.shape[2] > kv_window:
                k = k[:, :, -kv_window:, :]
                v = v[:, :, -kv_window:, :]
            new_cache = (k, v)
            # Single-step or chunk with cached past: no causal mask needed when T == 1
            attn_out = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=0.0,
                is_causal=(self.is_causal and T > 1),
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=self.is_causal,
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.attn_drop(self.proj(attn_out))
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class MultiScaleGoGoHead(nn.Module):
    """v3 bar-level multi-scale temporal conv + window-contrast chorus / Go-Go classifier head."""

    def __init__(self, d_model: int, bar_dim: int = 192, dropout: float = 0.35) -> None:
        super().__init__()
        h = max(32, int(bar_dim))
        branch_dim = max(16, h // 2)
        self.in_drop = nn.Dropout(dropout)
        self.in_proj = nn.Linear(2 * d_model, h)
        self.in_norm = RMSNorm(h)

        # Multi-scale temporal convolutions across consecutive 48-tick measures:
        # k=3 sharpens chorus entry/exit boundaries; k=7 & k=15 capture 4..16-bar chorus spans.
        self.conv3 = nn.Conv1d(h, branch_dim, kernel_size=3, padding=1)
        self.conv7 = nn.Conv1d(h, branch_dim, kernel_size=7, padding=3)
        self.conv15 = nn.Conv1d(h, branch_dim, kernel_size=15, padding=7)

        fuse_dim = 2 * h + 3 * branch_dim
        self.fuse_norm = RMSNorm(fuse_dim)
        self.out_mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fuse_dim, h),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(h, 1),
        )

    def forward(self, bar_feat: torch.Tensor) -> torch.Tensor:
        # bar_feat: [B, M, 2*D] -> returns [B, M, 1]
        h = F.silu(self.in_norm(self.in_proj(self.in_drop(bar_feat))))  # [B, M, H]
        h_rel = h - h.mean(dim=1, keepdim=True)  # song/window-relative chorus lift contrast
        ht = h.transpose(1, 2)  # [B, H, M]
        c3 = F.silu(self.conv3(ht)).transpose(1, 2)
        c7 = F.silu(self.conv7(ht)).transpose(1, 2)
        c15 = F.silu(self.conv15(ht)).transpose(1, 2)
        fused = self.fuse_norm(torch.cat([h, h_rel, c3, c7, c15], dim=-1))
        return self.out_mlp(fused)


class _BarTransformerLayer(nn.Module):
    """Lightweight bidirectional RoPE Transformer block over bar sequences `[B, M, H]` with optional valid mask."""

    def __init__(self, d_bar: int, n_heads: int = 4, ff_dim: int = 256, dropout: float = 0.35) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_bar // n_heads
        self.dropout = dropout
        self.norm1 = RMSNorm(d_bar)
        self.qkv = nn.Linear(d_bar, 3 * d_bar, bias=False)
        self.proj = nn.Linear(d_bar, d_bar, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d_bar)
        self.ffn = SwiGLU(d_bar, ff_dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        valid_bar_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, M, C = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        q = rope(q, offset=0)
        k = rope(k, offset=0)

        attn_mask: Optional[torch.Tensor] = None
        if valid_bar_mask is not None:
            # Broadcast [B, 1, 1, M] boolean mask (True = attend, False = ignore padded bars)
            attn_mask = valid_bar_mask[:, None, None, :]

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(B, M, C)
        x = x + self.attn_drop(self.proj(out))
        x = x + self.ffn(self.norm2(x))
        return x


class GlobalGoGoHead(nn.Module):
    """v3.1 full-song Go-Go / chorus classifier operating purely on 104-dim song-structure features
    (Demucs stem stats, song-wide loudness percentile ranks, far-bar earlier/later chorus repetition,
    bar novelty, 1-bar entry/exit deltas, song progress, 4-bar hypermeter) through a 3-layer
    bar-level bidirectional RoPE Transformer & multi-scale boundary convs.

    Deliberately decoupled from Stage-1 tick-level `enc_out` so it cannot overfit to training-song
    timbre memorization, yielding calibrated full-song chorus probabilities and sharp boundaries.
    """

    AUX_DIM = 104

    def __init__(self, d_model: int, hidden: int = 128, dropout: float = 0.40) -> None:
        super().__init__()
        # Ensure hidden is divisible by 4 heads
        h = max(64, (int(hidden) // 4) * 4)
        self.aux_norm_in = RMSNorm(self.AUX_DIM)
        self.aux_proj = nn.Linear(self.AUX_DIM, h)
        self.in_drop = nn.Dropout(dropout * 0.85)

        self.bar_rope = RotaryEmbedding(h // 4, max_len=1024)
        self.bar_blocks = nn.ModuleList(
            [
                _BarTransformerLayer(h, n_heads=4, ff_dim=h * 2, dropout=dropout * 0.85)
                for _ in range(3)
            ]
        )
        self.bar_norm = RMSNorm(h)

        # Multi-scale local boundary convs (k=3 crisp chorus edges, k=7 4-8 bar phrase envelope)
        branch = h // 2
        self.bound_conv3 = nn.Conv1d(h, branch, kernel_size=3, padding=1)
        self.bound_conv7 = nn.Conv1d(h, branch, kernel_size=7, padding=3)

        fuse_dim = 2 * h + 2 * branch
        self.fuse_norm = RMSNorm(fuse_dim)
        self.out_mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fuse_dim, h),
            nn.SiLU(),
            nn.Dropout(dropout * 0.75),
            nn.Linear(h, 1),
        )

    @staticmethod
    def _rank01_batch(vals: torch.Tensor) -> torch.Tensor:
        """Compute per-song percentile rank in `[0, 1]` along bar dim=1 for `[B, M, K]`."""
        B, M, K = vals.shape
        if M <= 1:
            return torch.full_like(vals, 0.5)
        order = torch.argsort(vals, dim=1)
        lin = torch.linspace(0.0, 1.0, M, device=vals.device, dtype=vals.dtype).view(1, M, 1).expand(B, M, K)
        ranks = torch.empty_like(vals)
        ranks.scatter_(1, order, lin)
        # Constant channels (e.g. zeroed stems in --stem-mode fast or silent stems) get neutral 0.5 rank
        spread = vals.amax(dim=1, keepdim=True) - vals.amin(dim=1, keepdim=True)
        return torch.where(spread > 1e-6, ranks, torch.full_like(ranks, 0.5))

    @staticmethod
    def mask_stem_bar_aux(bar_aux: torch.Tensor) -> torch.Tensor:
        """Simulate `--stem-mode fast` on precomputed `[..., 104]` `bar_aux` by clearing all Demucs slices."""
        out = bar_aux.clone()
        out[..., 4:20] = 0.0     # e_mean stem channels
        out[..., 24:40] = 0.0    # e_max stem channels
        out[..., 44:60] = 0.0    # e_std stem channels
        out[..., 63:71] = 0.5    # stem percentile ranks (neutral tied rank)
        out[..., 92:96] = 0.0    # stem 1-bar entry deltas (d_prev)
        out[..., 100:104] = 0.0  # stem 1-bar exit deltas (d_next)
        return out

    @staticmethod
    def extract_bar_aux(
        audio_feats: Optional[torch.Tensor],
        cont_feats: Optional[torch.Tensor],
        num_bars: int,
        pool: int,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute `[B, num_bars, 104]` bar-level song-structure & Demucs/repetition summary."""
        B, M = batch_size, num_bars
        e_mean = torch.zeros((B, M, 20), device=device, dtype=torch.float32)
        e_max = torch.zeros((B, M, 20), device=device, dtype=torch.float32)
        e_std = torch.zeros((B, M, 20), device=device, dtype=torch.float32)
        f_mean = torch.zeros((B, M, 1), device=device, dtype=torch.float32)
        f_max = torch.zeros((B, M, 1), device=device, dtype=torch.float32)
        sim_nov = torch.zeros((B, M, 7), device=device, dtype=torch.float32)

        if audio_feats is not None:
            _, T, C = audio_feats.shape
            rem = T % pool
            if rem != 0:
                pad_n = pool - rem
                af_pad = torch.cat([audio_feats, audio_feats[:, -1:, :].expand(B, pad_n, C)], dim=1)
            else:
                af_pad = audio_feats
            af_b = af_pad.float().view(B, M, pool, C)  # [B, M, pool, C]

            if C >= 196:
                n_copy = min(20, C - 192)
                e_slice = af_b[:, :, :, 192 : 192 + n_copy]
                e_mean[:, :, :n_copy] = e_slice.mean(dim=2)
                e_max[:, :, :n_copy] = e_slice.amax(dim=2)
                e_std[:, :, :n_copy] = e_slice.std(dim=2, unbiased=False)

            if C >= 192:
                flux_bar = af_b[:, :, :, 144:192].mean(dim=-1)  # [B, M, pool]
                f_mean[:, :, 0] = flux_bar.mean(dim=2)
                f_max[:, :, 0] = flux_bar.amax(dim=2)

            if C >= 48:
                mel = af_b[:, :, :, :48].mean(dim=2)  # [B, M, 48]
                mel = mel - mel.mean(dim=-1, keepdim=True)
                mel_u = F.normalize(mel, dim=-1, eps=1e-5)
                if M >= 2:
                    adj_sim = (mel_u[:, 1:] * mel_u[:, :-1]).sum(dim=-1)  # [B, M-1]
                    sim_nov[:, 1:, 5] = (1.0 - adj_sim).clamp(0.0, 2.0)   # novelty vs prev bar
                    sim_nov[:, :-1, 6] = (1.0 - adj_sim).clamp(0.0, 2.0)  # novelty vs next bar
                if M >= 12:
                    sim = torch.bmm(mel_u, mel_u.transpose(1, 2))  # [B, M, M]
                    idx = torch.arange(M, device=device)
                    gap = min(12, max(4, M // 3))
                    diff = idx[:, None] - idx[None, :]  # [M, M]
                    far = diff.abs() >= gap
                    sim_far = sim.masked_fill(~far.unsqueeze(0), -1.0)
                    sim_nov[:, :, 0] = sim_far.amax(dim=-1).clamp(-1.0, 1.0)
                    k_top = min(3, max(1, int(far.sum(dim=-1).min().item())))
                    sim_nov[:, :, 1] = sim_far.topk(k=k_top, dim=-1).values.mean(dim=-1).clamp(-1.0, 1.0)
                    sim_nov[:, :, 2] = ((sim > 0.55) & far.unsqueeze(0)).float().mean(dim=-1)
                    # Earlier vs later repetition (distinguishes Chorus 1 vs Final Chorus!)
                    far_prev = diff >= gap
                    far_next = (-diff) >= gap
                    sim_nov[:, :, 3] = sim.masked_fill(~far_prev.unsqueeze(0), -1.0).amax(dim=-1).clamp(-1.0, 1.0)
                    sim_nov[:, :, 4] = sim.masked_fill(~far_next.unsqueeze(0), -1.0).amax(dim=-1).clamp(-1.0, 1.0)

        # Song-wide percentile ranks [0..1] of mix RMS, 4 stem RMS, 4 stem flux, mix flux (10 dims)
        rank_src = torch.cat(
            [e_mean[:, :, 0:1], e_mean[:, :, 4:12], f_mean],
            dim=-1,
        )  # [B, M, 10]
        ranks = GlobalGoGoHead._rank01_batch(rank_src)

        # Song position, tempo/meter & 4-bar hypermeter phase (9 dims)
        prog = torch.linspace(0.0, 1.0, M, device=device, dtype=torch.float32).view(1, M, 1).expand(B, M, 1)
        lbpm = torch.zeros((B, M, 1), device=device, dtype=torch.float32)
        mlen = torch.zeros((B, M, 1), device=device, dtype=torch.float32)
        if cont_feats is not None:
            _, T, Cc = cont_feats.shape
            rem = T % pool
            if rem != 0:
                pad_n = pool - rem
                cf_pad = torch.cat([cont_feats, cont_feats[:, -1:, :].expand(B, pad_n, Cc)], dim=1)
            else:
                cf_pad = cont_feats
            cf_b = cf_pad.float().view(B, M, pool, Cc).mean(dim=2)
            if Cc >= 1:
                lbpm = cf_b[:, :, 0:1]
            if Cc >= 2:
                mlen = cf_b[:, :, 1:2]
            if Cc >= 3:
                prog = cf_b[:, :, 2:3]
        dist_end = (1.0 - prog).clamp(0.0, 1.0)
        log_m = torch.full((B, M, 1), math.log2(max(8.0, float(M)) / 64.0), device=device, dtype=torch.float32)
        m4 = F.one_hot(torch.arange(M, device=device) % 4, num_classes=4).float().unsqueeze(0).expand(B, M, 4)

        # 1-bar entry/exit energy jump deltas (mix 4 + 4 stems = 8 + 8 = 16 dims)
        rms_seq = e_mean[:, :, :8]
        d_prev = torch.zeros_like(rms_seq)
        d_next = torch.zeros_like(rms_seq)
        if M >= 2:
            diff_r = rms_seq[:, 1:] - rms_seq[:, :-1]
            d_prev[:, 1:] = diff_r
            d_next[:, :-1] = diff_r

        aux = torch.cat(
            [e_mean, e_max, e_std, f_mean, f_max, ranks, prog, dist_end, log_m, lbpm, mlen, m4, sim_nov, d_prev, d_next],
            dim=-1,
        )  # [B, M, 104]
        return aux.to(dtype)

    def forward_bars(
        self,
        bar_feat: Optional[torch.Tensor],
        bar_aux: torch.Tensor,
        valid_bar_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward directly on bar-level song-structure tensor `bar_aux [B, M, 104]` -> `[B, M, 1]`."""
        x = self.in_drop(self.aux_proj(self.aux_norm_in(bar_aux)))
        for blk in self.bar_blocks:
            x = blk(x, self.bar_rope, valid_bar_mask=valid_bar_mask)
        x = self.bar_norm(x)

        if valid_bar_mask is not None:
            m_f = valid_bar_mask.to(x.dtype).unsqueeze(-1)  # [B, M, 1]
            # Zero padded query outputs so they cannot bleed into bound_conv3 / bound_conv7
            x = x * m_f
            mean_x = x.sum(dim=1, keepdim=True) / m_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            x_rel = (x - mean_x) * m_f
        else:
            mean_x = x.mean(dim=1, keepdim=True)
            x_rel = x - mean_x

        xt = x.transpose(1, 2)
        c3 = F.silu(self.bound_conv3(xt)).transpose(1, 2)
        c7 = F.silu(self.bound_conv7(xt)).transpose(1, 2)
        fused = self.fuse_norm(torch.cat([x, x_rel, c3, c7], dim=-1))
        return self.out_mlp(fused)


class TaikoChartTransformer(nn.Module):
    """Hybrid Bidirectional Audio Encoder + 1-to-1 Aligned Causal Chart Decoder."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        head_dim = d // cfg.n_heads
        self.rope = RotaryEmbedding(head_dim, max_len=cfg.max_rope_len)

        # --- Audio + Metrical Frontend ---
        self.audio_proj = nn.Linear(cfg.audio_dim, d)
        self.audio_conv = nn.Conv1d(d, d, kernel_size=5, padding=2, groups=d)
        self.audio_conv_proj = nn.Linear(d, d)

        self.tib_emb = nn.Embedding(TICKS_PER_BEAT, d)
        self.bim_emb = nn.Embedding(8, d)
        self.mm4_emb = nn.Embedding(4, d)
        self.cont_proj = nn.Linear(3, d)  # [log2(bpm/120), meas_len/48 - 1, song_progress]
        self.enc_in_drop = nn.Dropout(cfg.dropout)

        self.enc_blocks = nn.ModuleList(
            [
                TransformerBlock(d, cfg.n_heads, cfg.ff_dim, dropout=cfg.dropout, is_causal=False)
                for _ in range(cfg.enc_layers)
            ]
        )
        self.enc_norm = RMSNorm(d)

        # Auxiliary song-level Go-Go Time predictor from bidirectional audio encoder
        if cfg.gogo_global_bigru:
            # v3.1: full-song 3-layer RoPE Transformer + 104-dim Demucs/progress/self-similarity chorus classifier
            self.gogo_head: nn.Module = GlobalGoGoHead(
                d_model=d,
                hidden=min(128, max(64, cfg.gogo_bar_dim // 2)),
                dropout=max(0.35, cfg.gogo_dropout),
            )
        elif cfg.gogo_multiscale:
            # v3: bar-level mean+max pooling + multi-scale temporal convs (3/7/15 bars) + window contrast
            self.gogo_head = MultiScaleGoGoHead(
                d_model=d,
                bar_dim=cfg.gogo_bar_dim,
                dropout=cfg.gogo_dropout,
            )
        elif cfg.gogo_pooling:
            # v2: measure-level mean+max pooling with strong dropout to eliminate tick-level memorization
            self.gogo_head = nn.Sequential(
                nn.Dropout(cfg.gogo_dropout),
                nn.Linear(2 * d, d // 2),
                nn.SiLU(),
                nn.Dropout(cfg.gogo_dropout),
                nn.Linear(d // 2, 1),
            )
        else:
            self.gogo_head = nn.Linear(d, 1)

        # --- Conditioning & Causal Chart Decoder ---
        self.course_emb = nn.Embedding(NUM_COURSES, d)
        self.level_emb = nn.Embedding(MAX_LEVEL, d)
        self.genre_emb = nn.Embedding(NUM_GENRES, d)
        self.cond_norm = RMSNorm(d)

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d)
        self.dec_in_drop = nn.Dropout(cfg.dropout)

        self.dec_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d,
                    cfg.n_heads,
                    cfg.ff_dim,
                    dropout=cfg.dropout,
                    is_causal=True,
                    use_cond_film=True,
                )
                for _ in range(cfg.dec_layers)
            ]
        )
        self.dec_norm = RMSNorm(d)
        self.note_head = nn.Linear(d, NUM_NOTE_CLASSES)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        # Re-zero FiLM layers so conditioning starts as identity
        for blk in self.dec_blocks:
            if blk.use_cond_film:
                nn.init.zeros_(blk.film.weight)
                nn.init.zeros_(blk.film.bias)

    def encode_audio(
        self,
        audio_feats: torch.Tensor,     # [B, T, 196]
        tick_in_beat: torch.Tensor,    # [B, T] long
        beat_in_meas: torch.Tensor,    # [B, T] long
        meas_mod4: torch.Tensor,       # [B, T] long
        cont_feats: torch.Tensor,      # [B, T, 3] float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run bidirectional audio encoder; returns (enc_out [B, T, D], gogo_logits [B, T])."""
        x = self.audio_proj(audio_feats)
        # Local depthwise conv across +/- 2 ticks for tight onset & timbre envelope perception
        x = x + self.audio_conv_proj(F.silu(self.audio_conv(x.transpose(1, 2)).transpose(1, 2)))
        x = (
            x
            + self.tib_emb(tick_in_beat)
            + self.bim_emb(beat_in_meas)
            + self.mm4_emb(meas_mod4)
            + self.cont_proj(cont_feats)
        )
        x = self.enc_in_drop(x)

        for blk in self.enc_blocks:
            x, _ = blk(x, self.rope, pos_offset=0)
        enc_out = self.enc_norm(x)
        gogo_logits = self._predict_gogo(enc_out, audio_feats=audio_feats, cont_feats=cont_feats)
        return enc_out, gogo_logits

    def _pool_bars(self, enc_out: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        B, T, D = enc_out.shape
        pool = max(1, int(self.cfg.gogo_pool_size))
        rem = T % pool
        if rem != 0:
            pad_n = pool - rem
            enc_padded = torch.cat([enc_out, enc_out[:, -1:, :].expand(B, pad_n, D)], dim=1)
        else:
            enc_padded = enc_out
        num_bars = enc_padded.shape[1] // pool
        bars = enc_padded.view(B, num_bars, pool, D)
        bar_feat = torch.cat([bars.mean(dim=2), bars.amax(dim=2)], dim=-1)  # [B, num_bars, 2*D]
        return bar_feat, num_bars, pool

    def _predict_gogo(
        self,
        enc_out: torch.Tensor,
        audio_feats: Optional[torch.Tensor] = None,
        cont_feats: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict per-tick Go-Go logits [B, T], optionally via fixed-block measure mean+max pooling.

        Note: pooling uses fixed ``gogo_pool_size`` (48-tick) blocks, which aligns cleanly with 4/4
        barlines (including all live inference) but spans barlines on non-4/4 training meters (3/4, 5/4).
        """
        if not (self.cfg.gogo_pooling or self.cfg.gogo_multiscale or self.cfg.gogo_global_bigru):
            return self.gogo_head(enc_out).squeeze(-1)

        B, T, _ = enc_out.shape
        bar_feat, num_bars, pool = self._pool_bars(enc_out)
        if self.cfg.gogo_global_bigru:
            assert isinstance(self.gogo_head, GlobalGoGoHead)
            bar_aux = GlobalGoGoHead.extract_bar_aux(
                audio_feats=audio_feats,
                cont_feats=cont_feats,
                num_bars=num_bars,
                pool=pool,
                batch_size=B,
                device=enc_out.device,
                dtype=enc_out.dtype,
            )
            bar_logits = self.gogo_head.forward_bars(bar_feat, bar_aux).squeeze(-1)  # [B, num_bars]
        else:
            bar_logits = self.gogo_head(bar_feat).squeeze(-1)  # [B, num_bars]
        return bar_logits.repeat_interleave(pool, dim=1)[:, :T]

    @torch.no_grad()
    def encode_audio_long(
        self,
        audio_feats: torch.Tensor,     # [1, T, 196]
        tick_in_beat: torch.Tensor,    # [1, T]
        beat_in_meas: torch.Tensor,    # [1, T]
        meas_mod4: torch.Tensor,       # [1, T]
        cont_feats: torch.Tensor,      # [1, T, 3]
        win_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode arbitrarily long songs via Hann-blended overlapping windows (always in-distribution)."""
        win = win_len or self.cfg.max_train_len
        T = audio_feats.shape[1]
        if T <= win:
            return self.encode_audio(audio_feats, tick_in_beat, beat_in_meas, meas_mod4, cont_feats)

        stride = win // 2
        device = audio_feats.device
        dtype = audio_feats.dtype
        enc_acc = torch.zeros((1, T, self.cfg.d_model), device=device, dtype=torch.float32)
        gogo_acc = torch.zeros((1, T), device=device, dtype=torch.float32)
        weight_acc = torch.zeros((1, T), device=device, dtype=torch.float32)

        starts = list(range(0, max(1, T - win + 1), stride))
        if starts[-1] + win < T:
            starts.append(max(0, T - win))

        for s in starts:
            e = min(T, s + win)
            L = e - s
            enc_w, gogo_w = self.encode_audio(
                audio_feats[:, s:e],
                tick_in_beat[:, s:e],
                beat_in_meas[:, s:e],
                meas_mod4[:, s:e],
                cont_feats[:, s:e],
            )
            # Raised cosine blend window (keeps full weight at song start/end)
            w = torch.hann_window(L, periodic=False, device=device, dtype=torch.float32).clamp_min(0.05)
            if s == 0:
                w[: L // 2] = 1.0
            if e == T:
                w[L // 2 :] = 1.0

            enc_acc[:, s:e] += enc_w.float() * w[None, :, None]
            gogo_acc[:, s:e] += gogo_w.float() * w[None, :]
            weight_acc[:, s:e] += w[None, :]

        enc_out = (enc_acc / weight_acc.clamp_min(1e-6)[:, :, None]).to(dtype)
        if self.cfg.gogo_global_bigru:
            # Run full-song GlobalGoGoHead ONCE across all measures so the bar RoPE Transformer & self-similarity see the entire song!
            gogo_logits = self._predict_gogo(enc_out, audio_feats=audio_feats, cont_feats=cont_feats).to(dtype)
        else:
            gogo_logits = (gogo_acc / weight_acc.clamp_min(1e-6)).to(dtype)
        return enc_out, gogo_logits

    def build_cond(
        self,
        course_id: torch.Tensor,  # [B]
        level: torch.Tensor,      # [B] (1..10)
        genre_id: torch.Tensor,   # [B]
    ) -> torch.Tensor:
        lvl_idx = (level - 1).clamp(0, MAX_LEVEL - 1)
        c = self.course_emb(course_id) + self.level_emb(lvl_idx) + self.genre_emb(genre_id)
        return self.cond_norm(c).unsqueeze(1)  # [B, 1, D]

    def forward(
        self,
        audio_feats: torch.Tensor,
        tick_in_beat: torch.Tensor,
        beat_in_meas: torch.Tensor,
        meas_mod4: torch.Tensor,
        cont_feats: torch.Tensor,
        prev_tokens: torch.Tensor,  # [B, T] long in 0..10
        course_id: torch.Tensor,    # [B] long
        level: torch.Tensor,        # [B] long (1..10)
        genre_id: torch.Tensor,     # [B] long
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Full parallel teacher-forced forward pass; returns (note_logits [B, T, 10], gogo_logits [B, T])."""
        enc_out, gogo_logits = self.encode_audio(audio_feats, tick_in_beat, beat_in_meas, meas_mod4, cont_feats)
        cond = self.build_cond(course_id, level, genre_id)

        x = self.dec_in_drop(enc_out + self.tok_emb(prev_tokens) + cond)
        for blk in self.dec_blocks:
            x, _ = blk(x, self.rope, cond=cond, pos_offset=0)
        note_logits = self.note_head(self.dec_norm(x))
        return note_logits, gogo_logits

    @torch.no_grad()
    def generate(
        self,
        enc_out: torch.Tensor,       # [B, T, D] (can broadcast B=4 difficulties at once!)
        tick_in_beat: torch.Tensor,  # [T] long
        course_id: torch.Tensor,     # [B] long
        level: torch.Tensor,         # [B] long (1..10)
        genre_id: torch.Tensor,      # [B] long
        temperature: float = 0.85,
        top_p: float = 0.92,
        density_bias: float = 0.0,
        big_note_bias: float = 0.0,
        roll_bias: float = 0.0,
        allow_48th_ticks: bool = False,
        ergonomic_constraints: bool = True,
        gogo_tick_mask: Optional[torch.Tensor] = None,
        triplet_tick_mask: Optional[torch.Tensor] = None,
        creativity: str = "Balanced",
        seed: Optional[int] = 42,
    ) -> torch.Tensor:
        """Batched KV-cached autoregressive generation with legal-roll and Taiko ergonomic constraints.

        Returns:
            tokens: [B, T] int64 tensor in 0..9 (valid Taiko token sequence).
        """
        B, T, D = enc_out.shape
        device = enc_out.device
        kv_window = self.cfg.max_train_len
        c_prof = get_creativity_profile(creativity)

        cond = self.build_cond(course_id, level, genre_id)  # [B, 1, D]
        caches: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
            (
                torch.empty((B, self.cfg.n_heads, 0, D // self.cfg.n_heads), device=device, dtype=enc_out.dtype),
                torch.empty((B, self.cfg.n_heads, 0, D // self.cfg.n_heads), device=device, dtype=enc_out.dtype),
            )
            for _ in self.dec_blocks
        ]

        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(seed)

        prev_tok = torch.full((B,), TOK_BOS, device=device, dtype=torch.long)
        out_tokens = torch.zeros((B, T), device=device, dtype=torch.long)

        in_roll = [False] * B
        roll_len = [0] * B
        post_roll_cooldown = [0] * B
        between_roll_cooldown = [0] * B  # Minimum bars between consecutive rolls/balloons
        post_big_cooldown = [0] * B
        big_ticks: List[List[int]] = [[] for _ in range(B)]  # Recent Big-Note timestamps for local window caps
        last_color = [-1] * B          # 0 = Don, 1 = Ka, -1 = none
        last_hit_tick = [-999] * B
        alt_chain = [0] * B
        same_color_chain = [0] * B
        run16_len = [0] * B
        run12_len = [0] * B
        run8_len = [0] * B
        no_breath_hits = [0] * B

        # Phrase-aware repetition tracking across completed 48-tick measures
        completed_bars: List[List[List[int]]] = [[] for _ in range(B)]
        cur_bar: List[List[int]] = [[] for _ in range(B)]
        rep_ref_bar: List[Optional[List[int]]] = [None] * B
        rep_penalty = [0.0] * B
        rep_tail_only = [False] * B

        tib_cpu = tick_in_beat.detach().cpu().tolist()
        cid_cpu = course_id.detach().cpu().tolist()
        lvl_cpu = level.detach().cpu().tolist()
        gogo_cpu = gogo_tick_mask.detach().cpu().tolist() if gogo_tick_mask is not None else None
        triplet_cpu = triplet_tick_mask.detach().cpu().tolist() if triplet_tick_mask is not None else None

        # Course-indexed Taiko ergonomics: (Easy, Normal, Hard, Oni, Edit)
        alt_caps = (5, 5, 4, 7, 9)
        same_caps = (10, 9, 10, 7, 7)               # Allow clean 8-10 note Hard grooves; prevent 20-60 note Don walls
        roll_cooldowns = (11, 11, 5, 5, 5)          # 11 -> >=12 ticks (1.0b); 5 -> >=6 ticks (0.5b)
        min_roll_spacing = (192, 192, 240, 240, 240)  # >= 4-5 measures between consecutive rolls/balloons
        max_roll_lens = (48, 48, 48, 48, 48)        # Cap single roll at 1 full bar (4 beats)
        max_bar_repeats = (3, 3, 3, 3, 3)           # Preserve A-A-A-B 4-bar phrasing before varying bar 4
        gogo_density_boosts = (0.18, 0.24, 0.18, 0.24, 0.28)

        def _bars_similar(b1: List[int], b2: List[int]) -> bool:
            if b1 == b2:
                return True
            diffs = 0
            hits = 0
            for x1, x2 in zip(b1, b2):
                if (1 <= x1 <= 4) or (1 <= x2 <= 4):
                    hits += 1
                    if x1 != x2:
                        diffs += 1
                elif x1 != x2:
                    return False
            return hits >= 4 and diffs <= max(1, int(hits * 0.25))

        # 48th-only sub-ticks not part of straight 16ths (0,3,6,9) or 24th triplets (0,2,4,6,8,10)
        odd_48th_ticks = {1, 5, 7, 11}
        neg_inf = -1e9
        total_bars = max(1, T // 48)

        for t in range(T):
            pos_in_bar = t % 48
            cur_bar_idx = t // 48
            in_late_section = cur_bar_idx >= int(0.75 * total_bars)
            if ergonomic_constraints and t > 0 and pos_in_bar == 0:
                for b in range(B):
                    if len(cur_bar[b]) == 48:
                        completed_bars[b].append(cur_bar[b])
                    cur_bar[b] = []
                    bars = completed_bars[b]
                    rep_ref_bar[b] = None
                    rep_penalty[b] = 0.0
                    rep_tail_only[b] = False
                    if not bars:
                        continue
                    cid = min(int(cid_cpu[b]), 4)
                    last_b = bars[-1]
                    has_hits = any(1 <= tk <= 4 for tk in last_b)
                    if not has_hits:
                        continue
                    # Detect 1-bar loop streak (exact or near-identical hit match)
                    streak1 = 1
                    for k in range(len(bars) - 2, max(-1, len(bars) - 9), -1):
                        if _bars_similar(bars[k], last_b):
                            streak1 += 1
                        else:
                            break
                    # Detect 2-bar A-B-A-B-A-B loop streak (preserve clean 4-bar A-B-A-B!)
                    streak2 = 0
                    if len(bars) >= 4 and _bars_similar(bars[-1], bars[-3]) and _bars_similar(bars[-2], bars[-4]):
                        streak2 = 2
                        idx_k = len(bars) - 5
                        while idx_k >= 1 and _bars_similar(bars[idx_k], bars[-1]) and _bars_similar(bars[idx_k - 1], bars[-2]):
                            streak2 += 1
                            idx_k -= 2
                    # Detect alternating anchor-bar lock (A-X-C-X-A-X where every 2nd bar X repeats)
                    alt_anchor = 0
                    if len(bars) >= 4 and any(1 <= tk <= 4 for tk in bars[-2]) and _bars_similar(bars[-2], bars[-4]):
                        alt_anchor = 2
                        idx_k = len(bars) - 6
                        while idx_k >= 0 and _bars_similar(bars[idx_k], bars[-2]):
                            alt_anchor += 1
                            idx_k -= 2
                    # Detect 4-bar phrase loop (A-B-C-D repeating across consecutive 4-bar blocks)
                    streak4 = False
                    if (
                        len(bars) >= 8
                        and any(1 <= tk <= 4 for tk in bars[-4])
                        and _bars_similar(bars[-1], bars[-5])
                        and _bars_similar(bars[-2], bars[-6])
                        and _bars_similar(bars[-3], bars[-7])
                    ):
                        streak4 = True

                    in_gogo_bar = bool(gogo_cpu is not None and gogo_cpu[t])
                    verse_loop_mult = 1.0 if in_gogo_bar else c_prof.verse_anti_loop_scale
                    is_mid_verse_lower = (not in_gogo_bar) and (cid <= 2)
                    thresh = (
                        max(2, max_bar_repeats[cid] - 1)
                        if (in_late_section or ((not in_gogo_bar) and c_prof.name == "Creative"))
                        else max_bar_repeats[cid]
                    )
                    if streak1 >= thresh + 1:
                        # Genuinely stuck identical bar loop -> strongly vary
                        rep_ref_bar[b] = last_b
                        rep_penalty[b] = min(2.6, (1.0 + 0.45 * (streak1 - thresh)) * verse_loop_mult)
                        rep_tail_only[b] = False
                    elif streak4:
                        # 4-bar phrase already repeated twice -> vary the upcoming bar away from bars[-4]
                        rep_ref_bar[b] = bars[-4]
                        full_bar_s4 = in_late_section or (not in_gogo_bar and (is_mid_verse_lower or c_prof.name == "Creative"))
                        base_p4 = 1.9 if in_late_section else (1.55 if full_bar_s4 else 1.4)
                        rep_penalty[b] = min(2.6, base_p4 * verse_loop_mult)
                        rep_tail_only[b] = not full_bar_s4
                    elif alt_anchor >= (2 if (in_late_section or (is_mid_verse_lower and c_prof.name != "Safe") or ((not in_gogo_bar) and c_prof.name == "Creative")) else 3):
                        # Every-2nd-bar anchor repeat (outro OR mid-song verses) -> vary full bar
                        rep_ref_bar[b] = bars[-2]
                        rep_penalty[b] = min(2.6, (1.2 + 0.45 * (alt_anchor - 1)) * verse_loop_mult)
                        rep_tail_only[b] = False
                    elif streak1 == thresh and (cur_bar_idx % 4 == 3):
                        # Natural A-A-A-B turnaround: keep beats 1-2 cohesive, invite cadence fill on beats 3-4
                        rep_ref_bar[b] = last_b
                        rep_penalty[b] = min(2.0, 1.25 * verse_loop_mult)
                        rep_tail_only[b] = True
                    elif streak2 >= (2 if (in_late_section or ((not in_gogo_bar) and c_prof.name == "Creative")) else 3):
                        # 4-bar (late outro / Creative verse) or 6+ bar A-B-A-B lock-in -> vary away from bars[-2]
                        rep_ref_bar[b] = bars[-2]
                        rep_penalty[b] = min(2.4, (1.05 + 0.40 * max(0, streak2 - 2)) * verse_loop_mult)
                        rep_tail_only[b] = not (in_late_section or ((not in_gogo_bar) and c_prof.name == "Creative"))

            x = enc_out[:, t : t + 1, :] + self.tok_emb(prev_tok).unsqueeze(1) + cond
            for li, blk in enumerate(self.dec_blocks):
                x, caches[li] = blk(
                    x,
                    self.rope,
                    cond=cond,
                    kv_cache=caches[li],
                    pos_offset=t,
                    kv_window=kv_window,
                )
            logits = self.note_head(self.dec_norm(x)).squeeze(1).float()  # [B, 10]

            # User-tunable sensitivity biases
            if density_bias != 0.0:
                logits[:, TOK_DON : TOK_BIG_KA + 1] += density_bias
            if ergonomic_constraints and gogo_cpu is not None and gogo_cpu[t]:
                for b in range(B):
                    boost = gogo_density_boosts[min(int(cid_cpu[b]), 4)]
                    logits[b, TOK_DON : TOK_BIG_KA + 1] += boost
            if big_note_bias != 0.0:
                logits[:, TOK_BIG_DON : TOK_BIG_KA + 1] += big_note_bias
            if roll_bias != 0.0:
                logits[:, TOK_ROLL_START : TOK_BALLOON_START + 1] += roll_bias

            tib = tib_cpu[t]
            near_end = t >= T - 18

            # Strict legal-state & Taiko ergonomic masking per batch item
            for b in range(B):
                cid = min(int(cid_cpu[b]), 4)
                if in_roll[b]:
                    # Inside an active roll/balloon: ONLY TOK_ROLL_CONT (9) or TOK_ROLL_END (8)
                    logits[b, 0:8] = neg_inf
                    max_rl = max_roll_lens[cid] if ergonomic_constraints else 96
                    if t == T - 1:
                        logits[b, TOK_ROLL_CONT] = neg_inf
                    elif roll_len[b] >= max_rl and (not ergonomic_constraints or tib % 3 == 0):
                        logits[b, TOK_ROLL_CONT] = neg_inf
                    elif roll_len[b] < 12:  # At least 1 quarter-beat minimum roll length
                        logits[b, TOK_ROLL_END] = neg_inf
                    elif ergonomic_constraints and not (
                        (tib % 3 == 0) or (triplet_cpu is not None and triplet_cpu[t] and (tib % 4 == 0))
                    ):
                        # Snap roll endings cleanly to 16th-note (or 12th-triplet) boundaries
                        logits[b, TOK_ROLL_END] = neg_inf
                else:
                    # Outside a roll: TOK_ROLL_END (8) and TOK_ROLL_CONT (9) are illegal
                    logits[b, TOK_ROLL_END] = neg_inf
                    logits[b, TOK_ROLL_CONT] = neg_inf
                    if near_end or (ergonomic_constraints and between_roll_cooldown[b] > 0):
                        logits[b, TOK_ROLL_START : TOK_BALLOON_START + 1] = neg_inf
                    if post_roll_cooldown[b] > 0:
                        logits[b, 1:8] = neg_inf
                    elif ergonomic_constraints and post_big_cooldown[b] > 0:
                        logits[b, 1:8] = neg_inf
                    elif (not allow_48th_ticks) and (tib in odd_48th_ticks):
                        logits[b, 1:8] = neg_inf
                    elif ergonomic_constraints:
                        gap = t - last_hit_tick[b]
                        # 1. Anti-ping-pong penalty & hard cap (prevents 30-57 note D-K-D-K collapse)
                        if last_color[b] != -1 and gap <= 13:
                            opp_toks = (TOK_KA, TOK_BIG_KA) if last_color[b] == 0 else (TOK_DON, TOK_BIG_DON)
                            cap = alt_caps[cid]
                            if alt_chain[b] >= cap:
                                logits[b, opp_toks[0]] = neg_inf
                                logits[b, opp_toks[1]] = neg_inf
                            elif alt_chain[b] == cap - 1:
                                logits[b, opp_toks[0]] -= 3.2
                                logits[b, opp_toks[1]] -= 3.2
                            elif alt_chain[b] == cap - 2:
                                logits[b, opp_toks[0]] -= 1.2
                                logits[b, opp_toks[1]] -= 1.2

                        # 1b. Anti-monochrome color-run cap (prevents boring 20-60 note all-Don walls)
                        if last_color[b] != -1 and gap <= 48 and not (cid == 2 and gap == 3):
                            same_toks = (TOK_DON, TOK_BIG_DON) if last_color[b] == 0 else (TOK_KA, TOK_BIG_KA)
                            opp_toks = (TOK_KA, TOK_BIG_KA) if last_color[b] == 0 else (TOK_DON, TOK_BIG_DON)
                            s_cap = same_caps[cid]
                            if same_color_chain[b] >= s_cap + 2 and pos_in_bar != 0:
                                logits[b, same_toks[0]] = neg_inf
                                logits[b, same_toks[1]] = neg_inf
                                logits[b, opp_toks[0]] += 1.0
                            elif same_color_chain[b] >= s_cap:
                                logits[b, same_toks[0]] -= 3.2
                                logits[b, same_toks[1]] -= 3.2
                                if pos_in_bar != 0 and cid != 2:
                                    logits[b, opp_toks[0]] += 0.8
                            elif same_color_chain[b] == s_cap - 1:
                                logits[b, same_toks[0]] -= 1.2
                                logits[b, same_toks[1]] -= 1.2

                        # 1c. Triplet-feel guidance (clean 12th triplets {0, 4, 8} on triplet beats; suppress stray {4, 8} elsewhere)
                        is_triplet_beat = bool(triplet_cpu is not None and triplet_cpu[t])
                        if triplet_cpu is not None:
                            if is_triplet_beat:
                                if tib in (3, 9) and run16_len[b] <= 1 and gap != 3:
                                    logits[b, TOK_DON : TOK_BIG_KA + 1] -= 1.1
                                elif tib in (4, 8) and cid >= 2:
                                    logits[b, TOK_DON] += 0.35
                                    logits[b, TOK_KA] += 0.35
                            elif tib in (4, 8) and gap != 4:
                                logits[b, TOK_DON : TOK_BIG_KA + 1] -= 0.90

                        # 2. Hard 16th-note (and 12th-triplet) <=3-note cluster discipline + mixed-color combos (112/221/121) on Lv7+ / Go-Go / turnarounds
                        if cid == 2:
                            if gap == 4 and (tib in (0, 4, 8)):
                                if run12_len[b] >= 3:
                                    logits[b, TOK_DON : TOK_BIG_KA + 1] = neg_inf
                                elif last_color[b] != -1:
                                    lvl_h = int(lvl_cpu[b])
                                    opp_toks = (TOK_KA, TOK_BIG_KA) if last_color[b] == 0 else (TOK_DON, TOK_BIG_DON)
                                    allow_mixed_h = lvl_h >= c_prof.hard_mixed_min_level
                                    if not allow_mixed_h:
                                        logits[b, opp_toks[0]] = neg_inf
                                        logits[b, opp_toks[1]] = neg_inf
                                    else:
                                        logits[b, opp_toks[1]] = neg_inf
                            if gap == 3:
                                if run16_len[b] >= 3:
                                    logits[b, TOK_DON : TOK_BIG_KA + 1] = neg_inf
                                elif last_color[b] != -1:
                                    lvl_h = int(lvl_cpu[b])
                                    in_gg_h = bool(gogo_cpu is not None and gogo_cpu[t])
                                    is_turn_h = (cur_bar_idx % 4 == 3) and (pos_in_bar >= 24)
                                    opp_toks = (TOK_KA, TOK_BIG_KA) if last_color[b] == 0 else (TOK_DON, TOK_BIG_DON)
                                    same_tk = TOK_DON if last_color[b] == 0 else TOK_KA
                                    allow_mixed_h = lvl_h >= c_prof.hard_mixed_min_level
                                    if allow_mixed_h:
                                        # Never allow Big Notes mid-16th cluster; scale mixed 112/221/121 invite by Creativity & level
                                        logits[b, opp_toks[1]] = neg_inf
                                        is_lv6_cre = (lvl_h < 7)
                                        if run16_len[b] == 1:
                                            pen_2nd = 1.05 if (c_prof.name == "Safe" or is_lv6_cre) else (0.45 if c_prof.name == "Creative" else 0.70)
                                            logits[b, opp_toks[0]] -= pen_2nd
                                        elif run16_len[b] == 2 and (in_gg_h or is_turn_h or (c_prof.name == "Creative" and not is_lv6_cre)):
                                            if float(logits[b, opp_toks[0]].item()) > float(logits[b, TOK_EMPTY].item()) - 1.6:
                                                mix_3rd = 0.15 if (c_prof.name == "Safe" or is_lv6_cre) else (0.45 if c_prof.name == "Creative" else 0.35)
                                                logits[b, opp_toks[0]] += mix_3rd
                                        if (in_gg_h or is_turn_h) and tib % 3 == 0 and run16_len[b] in (1, 2):
                                            best_h_l = float(max(logits[b, same_tk].item(), logits[b, opp_toks[0]].item()))
                                            if best_h_l > float(logits[b, TOK_EMPTY].item()) - 1.35:
                                                boost_h = 0.50 if run16_len[b] == 2 else 0.30
                                                logits[b, same_tk] += boost_h
                                                if run16_len[b] == 2:
                                                    logits[b, opp_toks[0]] += boost_h
                                    else:
                                        logits[b, opp_toks[0]] = neg_inf
                                        logits[b, opp_toks[1]] = neg_inf
                                        if (in_gg_h or is_turn_h) and tib % 3 == 0 and run16_len[b] in (1, 2):
                                            if float(logits[b, same_tk].item()) > float(logits[b, TOK_EMPTY].item()) - 1.35:
                                                logits[b, same_tk] += 0.50 if run16_len[b] == 2 else 0.30

                            # 2a. Hard breathing cadences & anti-dull-8th-chain phrasing:
                            #     Prevents 40-bar relentless 8th-note marathons; invites clean phrase-end
                            #     breaths (like Dragoon's 11223000 / 11210000) and syncopated rests.
                            if no_breath_hits[b] >= 24 and (cur_bar_idx % 4 == 3) and pos_in_bar >= 24:
                                over = no_breath_hits[b] - 24
                                breath_boost = min(3.4, 1.5 + 0.08 * over)
                                if pos_in_bar >= 30:
                                    logits[b, TOK_EMPTY] += breath_boost
                                    if no_breath_hits[b] >= 44:
                                        logits[b, TOK_DON : TOK_BIG_KA + 1] -= 2.4
                                elif pos_in_bar == 24:
                                    # Invite a clean Beat-3 resolution note before the breath tail
                                    logits[b, TOK_EMPTY] += 0.35 * breath_boost
                            elif no_breath_hits[b] >= 36 and (cur_bar_idx % 2 == 1) and pos_in_bar >= 30:
                                logits[b, TOK_EMPTY] += min(3.0, 1.4 + 0.07 * (no_breath_hits[b] - 36))

                            # Break monotonous nonstop 8th-note chaining (>10 consecutive 8ths) on off-beats
                            if run8_len[b] >= 10 and pos_in_bar in (18, 30, 42):
                                logits[b, TOK_EMPTY] += min(1.8, 0.75 + 0.14 * (run8_len[b] - 10))

                        # 2b. Oni/Edit complex compound stream encouragement (unlocks official Lv8-10 5/7/9+ patterns!)
                        if cid >= 3 and gap == 3 and tib % 3 == 0:
                            lvl = int(lvl_cpu[b])
                            in_gg = bool(gogo_cpu is not None and gogo_cpu[t])
                            rl = run16_len[b]
                            best_hit_l = float(max(logits[b, TOK_DON].item(), logits[b, TOK_KA].item()))
                            empty_l = float(logits[b, TOK_EMPTY].item())
                            # Soft breathing-rest nudge after long odd streams (tighter outside Go-Go for verse contrast)
                            max_stream_len = 13 if (in_gg and (lvl >= 10 or cid == 4)) else (9 if in_gg else 5)
                            if rl >= max_stream_len and (rl % 2 == 1):
                                step_pen = 0.35 if in_gg else 0.45
                                logits[b, TOK_EMPTY] += (1.5 if in_gg else 1.25) + step_pen * (rl - max_stream_len)
                            elif best_hit_l > empty_l - 1.5:
                                # Only expand when audio encoder sees genuine musical energy (not dead air)
                                stream_boost = 0.0
                                if in_gg:
                                    if rl in (4, 6, 8):
                                        # Cleanly finish odd-length Namco compounds (5, 7, 9)
                                        stream_boost = 0.60
                                    elif rl == 3 and lvl >= 8:
                                        # 3 -> 5-note compound branch (DDKKD, DDKDK, KKDDK, DKKKD)
                                        stream_boost = 0.14 * max(0, lvl - 7) + 0.35
                                    elif rl == 5 and lvl >= 9:
                                        # 5 -> 7-note stream branch in Go-Go (DDKKDDK, KKDDKKD, DDDKKKD)
                                        stream_boost = 0.14 * max(0, lvl - 8) + 0.30
                                    elif rl == 7 and (lvl >= 10 or cid == 4):
                                        # 7 -> 9-note climax stream branch in Go-Go
                                        stream_boost = 0.35
                                elif rl == 4:
                                    # Outside Go-Go: cleanly finish 4 -> 5 odd compounds without forcing endless streams
                                    stream_boost = 0.30
                                if stream_boost > 0.0:
                                    logits[b, TOK_DON] += stream_boost
                                    logits[b, TOK_KA] += stream_boost

                                # Encourage mixed-color 2-2 / 2-1-2 / 1-3-1 chunking without breaking same-color pairs
                                if rl >= 3 and last_color[b] != -1 and same_color_chain[b] == 3:
                                    opp_tk = TOK_KA if last_color[b] == 0 else TOK_DON
                                    logits[b, opp_tk] += 0.65 * c_prof.oni_motif_variation

                        # 3. Prevent Big Notes buried inside running 8th/16th streams on Hard/Oni/Edit
                        if cid >= 2 and pos_in_bar != 0 and gap <= 6:
                            logits[b, TOK_BIG_DON] -= 3.5
                            logits[b, TOK_BIG_KA] -= 3.5

                        # 3b. Local Big-Note window cap (<= 2 per bar, <= 4 per sliding 4-bar window)
                        if big_ticks[b]:
                            cur_bar_idx = t // 48
                            bar_big = sum(1 for bt in big_ticks[b] if (bt // 48) == cur_bar_idx)
                            win4_big = sum(1 for bt in big_ticks[b] if (t - bt) < 192)
                            if bar_big >= 2 or win4_big >= 4:
                                logits[b, TOK_BIG_DON] = neg_inf
                                logits[b, TOK_BIG_KA] = neg_inf
                            elif win4_big == 3:
                                logits[b, TOK_BIG_DON] -= 2.0
                                logits[b, TOK_BIG_KA] -= 2.0
                            elif bar_big == 1:
                                logits[b, TOK_BIG_DON] -= 1.2
                                logits[b, TOK_BIG_KA] -= 1.2

                        # 4. Phrase-aware repetition relief (NEVER penalize TOK_EMPTY rests!)
                        ref_bar = rep_ref_bar[b]
                        if ref_bar is not None and rep_penalty[b] > 0.0:
                            if (not rep_tail_only[b]) or pos_in_bar >= 24:
                                ref_tk = ref_bar[pos_in_bar]
                                if 1 <= ref_tk <= 4:
                                    logits[b, ref_tk] -= rep_penalty[b]
                                    logits[b, TOK_ROLL_START : TOK_BALLOON_START + 1] -= rep_penalty[b]

            if temperature <= 1e-4:
                next_tok = torch.argmax(logits, dim=-1)
            else:
                scaled = logits / max(1e-4, temperature)
                probs = F.softmax(scaled, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
                    cum_probs = torch.cumsum(sorted_probs, dim=-1)
                    remove = cum_probs > top_p
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    sorted_probs = sorted_probs.masked_fill(remove, 0.0)
                    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    sampled_rel = torch.multinomial(sorted_probs, num_samples=1, generator=gen).squeeze(-1)
                    next_tok = sorted_idx.gather(1, sampled_rel.unsqueeze(1)).squeeze(1)
                else:
                    next_tok = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)

            out_tokens[:, t] = next_tok
            prev_tok = next_tok

            toks_cpu = next_tok.detach().cpu().tolist()
            for b in range(B):
                tk = toks_cpu[b]
                cid = min(int(cid_cpu[b]), 4)
                cur_bar[b].append(tk)
                if in_roll[b]:
                    if tk == TOK_ROLL_END:
                        in_roll[b] = False
                        roll_len[b] = 0
                        post_roll_cooldown[b] = roll_cooldowns[cid] if ergonomic_constraints else 6
                        between_roll_cooldown[b] = min_roll_spacing[cid] if ergonomic_constraints else 0
                        last_color[b] = -1
                        alt_chain[b] = 0
                        same_color_chain[b] = 0
                        run16_len[b] = 0
                        run12_len[b] = 0
                        run8_len[b] = 0
                        no_breath_hits[b] = 0
                    else:
                        roll_len[b] += 1
                else:
                    if post_roll_cooldown[b] > 0:
                        post_roll_cooldown[b] -= 1
                    if between_roll_cooldown[b] > 0:
                        between_roll_cooldown[b] -= 1
                    if post_big_cooldown[b] > 0:
                        post_big_cooldown[b] -= 1
                    if tk in (TOK_ROLL_START, TOK_BIG_ROLL_START, TOK_BALLOON_START):
                        in_roll[b] = True
                        roll_len[b] = 1
                        last_color[b] = -1
                        alt_chain[b] = 0
                        same_color_chain[b] = 0
                        run16_len[b] = 0
                        run12_len[b] = 0
                        run8_len[b] = 0
                        no_breath_hits[b] = 0
                    elif tk in (TOK_DON, TOK_KA, TOK_BIG_DON, TOK_BIG_KA):
                        col = 0 if tk in (TOK_DON, TOK_BIG_DON) else 1
                        gap = t - last_hit_tick[b]
                        if last_color[b] != -1 and col != last_color[b] and gap <= 13:
                            alt_chain[b] += 1
                        else:
                            alt_chain[b] = 1
                        if last_color[b] != -1 and col == last_color[b] and gap <= 48:
                            same_color_chain[b] += 1
                        else:
                            same_color_chain[b] = 1
                        if gap <= 3:
                            run16_len[b] += 1
                        else:
                            run16_len[b] = 1
                        if gap == 4 and (tib in (0, 4, 8)):
                            run12_len[b] += 1
                        else:
                            run12_len[b] = 1
                        if gap == 6:
                            run8_len[b] += 1
                        else:
                            run8_len[b] = 1
                        if last_color[b] != -1 and gap < 18:
                            no_breath_hits[b] += 1
                        else:
                            no_breath_hits[b] = 1
                        last_color[b] = col
                        last_hit_tick[b] = t
                        if tk in (TOK_BIG_DON, TOK_BIG_KA):
                            post_big_cooldown[b] = 5  # Clean >=0.5b breather after big note
                            big_ticks[b].append(t)
                            if len(big_ticks[b]) > 16:
                                big_ticks[b] = [bt for bt in big_ticks[b] if (t - bt) < 192]

        return out_tokens
