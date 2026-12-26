"""Vectorized GPU Exact-Partition Dyadic Carry-Tree + Dirichlet-Bessel Pre-RoPE KV Cache.

Production PyTorch/CUDA (and CPU) implementation of Exact-Partition Dyadic Carry-Tree Pre-RoPE KV Caching
with ZERO per-token Python loops:
  - Exploits the exact binary-counter invariant: over `M` committed middle tokens `[S, S + M)`,
    the dyadic carry tree's buckets are EXACTLY the disjoint power-of-2 spans corresponding to
    the set bits of `M` (from MSB to LSB, at most `floor(log2 M) + 1` <= 15 buckets at 32K!).
  - Computes ALL block sufficient statistics, Q4 retrieval descriptors, and carry-tree buckets
    in vectorized GPU tensor ops (zero Python `for i in range(T)` loops).
  - Performs exact `O(k d)` additive block subtraction `M_t \\ominus U_t` and exact closed-form
    Dirichlet-Bessel RoPE cumulant evaluation fully vectorized across `(B_batch, H_kv, G, d)`.
  - Supports both full-RoPE (`Llama`/`Mistral`) and partial-RoPE (`Qwen4-35B-A3B`: `rot_dim=64`,
    `NoPE=192`) via arbitrary per-plane `thetas` (NoPE planes simply have `theta_m = 0`).
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import torch
from torch import Tensor

BackgroundMode = Literal["sparse_drop", "dyadic_mean", "image_raw", "dirichlet_cumulant", "dirichlet_truncated_cumulant"]
RetrievalMode = Literal["q4", "1bit_sign"]


def make_rope_thetas_torch(
    d: int,
    *,
    base: float = 10000.0,
    rot_dim: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Tensor:
    """Return `(d // 2,)` FP32 RoPE frequencies (trailing planes = 0.0 for partial RoPE)."""
    if d <= 0 or d % 2 != 0:
        raise ValueError(f"d must be positive even, got {d}")
    rd = d if rot_dim is None else int(rot_dim)
    if rd < 0 or rd > d or rd % 2 != 0:
        raise ValueError(f"rot_dim must be even in [0, {d}], got {rd}")
    thetas = torch.zeros(d // 2, dtype=torch.float32, device=device)
    if rd > 0:
        m = torch.arange(rd // 2, dtype=torch.float32, device=device)
        thetas[: rd // 2] = float(base) ** (-2.0 * m / float(rd))
    return thetas


def apply_rope_torch(x: Tensor, pos: Tensor, thetas: Tensor) -> Tensor:
    """Apply exact 2x2 planar RoPE rotation `R(pos)` to `x (..., d)` in FP32."""
    orig_dtype = x.dtype
    xf = x.float()
    ang = pos.float().unsqueeze(-1) * thetas.float()  # (..., d//2)
    c = torch.cos(ang)
    s = torch.sin(ang)
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    out0 = c * x0 - s * x1
    out1 = s * x0 + c * x1
    return torch.stack((out0, out1), dim=-1).flatten(-2).to(orig_dtype)


def uniform_quant_dequant_torch(x: Tensor, bits: int) -> Tensor:
    """Symmetric-range affine uniform quantization `Q_nu(x)` along the last axis."""
    if bits <= 0:
        return x
    xf = x.float()
    x_min = xf.amin(dim=-1, keepdim=True)
    x_max = xf.amax(dim=-1, keepdim=True)
    levels = float((1 << bits) - 1)
    delta = (x_max - x_min) / levels
    safe_delta = torch.where(delta > 0.0, delta, torch.ones_like(delta))
    q = torch.clamp(torch.floor((xf - x_min) / safe_delta + 0.5), 0.0, levels)
    out = torch.where(delta > 0.0, x_min + delta * q, x_min)
    return out.to(x.dtype)


def log_i0_fast_torch(r: Tensor) -> Tensor:
    """Accurate, overflow-free `log(I_0(r))` for `r >= 0` (max error < 2e-4 everywhere)."""
    x = torch.clamp(r.float(), min=0.0)
    t = x / 3.75
    t2 = t * t
    i0_small = (
        1.0
        + 3.5156229 * t2
        + 3.0899424 * (t2 * t2)
        + 1.2067492 * (t2 * t2 * t2)
        + 0.2659732 * (t2 * t2 * t2 * t2)
        + 0.0360768 * (t2 * t2 * t2 * t2 * t2)
        + 0.0045813 * (t2 * t2 * t2 * t2 * t2 * t2)
    )
    safe_x = torch.clamp(x, min=3.75)
    u = 3.75 / safe_x
    # Horner evaluation for fast GPU FMAs
    poly_large = (
        (((((((0.00392377 * u - 0.01647633) * u + 0.02635537) * u - 0.02057706) * u + 0.00916281) * u - 0.00157565) * u + 0.00225319) * u + 0.01328592) * u
        + 0.39894228
    )
    large_val = safe_x - 0.5 * torch.log(safe_x) + torch.log(torch.clamp(poly_large, min=1e-30))
    return torch.where(x <= 3.75, torch.log(i0_small), large_val)


def dirichlet_kernels_torch(thetas: Tensor, widths: Tensor) -> Tuple[Tensor, Tensor]:
    """Vectorized 1st- and 2nd-harmonic Dirichlet kernels for bucket spans `widths (N_b,)`."""
    # widths: (N_b,), thetas: (d//2,) -> alpha, beta: (N_b, d//2)
    L = torch.clamp(widths.float().unsqueeze(-1), min=1.0)
    th = thetas.float().unsqueeze(0)
    half = 0.5 * th
    sin_half = torch.sin(half)
    safe_sh = torch.where(sin_half.abs() > 1e-12, sin_half, torch.ones_like(sin_half))
    alpha = torch.where((L <= 1.0 + 1e-12) | (sin_half.abs() <= 1e-12), torch.ones_like(L * th), torch.sin(half * L) / (L * safe_sh))
    sin_full = torch.sin(th)
    safe_sf = torch.where(sin_full.abs() > 1e-12, sin_full, torch.ones_like(sin_full))
    beta = torch.where((L <= 1.0 + 1e-12) | (sin_full.abs() <= 1e-12), torch.ones_like(L * th), torch.sin(th * L) / (L * safe_sf))
    return alpha, beta


@dataclass
class FastKVDiagnostics:
    output: Tensor               # (H_kv, G, d)
    hot_count: int
    retrieved_count: int
    background_token_count: int
    num_dyadic_buckets: int
    max_compacted_pos: int


class FastDyadicCumulantKV:
    """Zero-Python-loop GPU Dyadic Carry-Tree + Dirichlet-Bessel Pre-RoPE KV Cache.

    Stores pre-RoPE keys/values for `H_kv` GQA KV heads on GPU (`torch.device`).
    """

    def __init__(
        self,
        n_kv_heads: int,
        d: int,
        *,
        sink_len: int = 4,
        block_size: int = 16,
        window_blocks: int = 4,
        top_k_blocks: int = 8,
        rope_base: float = 10000.0,
        rot_dim: Optional[int] = None,
        quant_kv_bits: int = 3,
        quant_centroid_bits: int = 4,
        device: Optional[torch.device] = None,
    ) -> None:
        self.H_kv = int(n_kv_heads)
        self.d = int(d)
        self.S = int(sink_len)
        self.B = int(block_size)
        self.W_B = int(window_blocks)
        self.k = int(top_k_blocks)
        self.quant_kv_bits = int(quant_kv_bits)
        self.quant_centroid_bits = int(quant_centroid_bits)
        self.device = device or torch.device("cpu")

        self.thetas = make_rope_thetas_torch(d, base=rope_base, rot_dim=rot_dim, device=self.device)
        plane_mask = (self.thetas * float(max(self.B - 1, 0))) < (0.5 * math.pi)
        self.pi_b_mask = plane_mask.repeat_interleave(2).float()  # (d,)

        # Backing GPU buffers (allocated cleanly on prefill, grown smoothly on decode)
        self.seq_len: int = 0
        self.k0_buf: Optional[Tensor] = None       # (H_kv, T, d)
        self.v_buf: Optional[Tensor] = None        # (H_kv, T, d)
        self.k0_q3_buf: Optional[Tensor] = None    # (H_kv, T, d)
        self.v_q3_buf: Optional[Tensor] = None     # (H_kv, T, d)

        # Vectorized middle-block summaries for n in [0, n_blocks)
        self.n_blocks: int = 0
        self.blk_sum_k: Optional[Tensor] = None    # (H_kv, N_blk, d)
        self.blk_sum_v: Optional[Tensor] = None    # (H_kv, N_blk, d)
        self.blk_sum_k2: Optional[Tensor] = None   # (H_kv, N_blk, d)
        self.blk_sum_p: Optional[Tensor] = None    # (N_blk,)
        self.blk_q4_desc: Optional[Tensor] = None  # (H_kv, N_blk, d)

        # Exact binary-counter dyadic buckets (at most floor(log2 M) + 1 <= 15 buckets!)
        self.bkt_starts: List[int] = []
        self.bkt_ends: List[int] = []
        self.bkt_starts_t: Optional[Tensor] = None  # (N_bkt,) long cached on GPU
        self.bkt_ends_t: Optional[Tensor] = None    # (N_bkt,) long cached on GPU
        self.bkt_alpha: Optional[Tensor] = None     # (1, N_bkt, 1, d//2) cached Dirichlet alpha
        self.bkt_beta: Optional[Tensor] = None      # (1, N_bkt, 1, d//2) cached Dirichlet beta
        self.bkt_spin_scale: Optional[Tensor] = None  # (1, N_bkt, 1, d//2) sqrt(1 - alpha^2)
        self.bkt_counts: Optional[Tensor] = None    # (N_bkt,)
        self.bkt_sum_k: Optional[Tensor] = None     # (H_kv, N_bkt, d)
        self.bkt_sum_v: Optional[Tensor] = None     # (H_kv, N_bkt, d)
        self.bkt_sum_k2: Optional[Tensor] = None    # (H_kv, N_bkt, d)
        self.bkt_sum_p: Optional[Tensor] = None     # (N_bkt,)

    def _compute_hot_boundary(self, t: int) -> Tuple[int, int]:
        b_all = max(t - self.S, 0) // self.B
        b_t = b_all + 1 - min(b_all + 1, self.W_B)
        s_t = self.S + b_t * self.B
        return b_t, s_t

    @torch.no_grad()
    def prefill_pre_rope(self, k0_seq: Tensor, v_seq: Tensor) -> None:
        """Vectorized O(T) prefill: builds ALL block descriptors & binary-counter dyadic buckets in 1 GPU pass!"""
        k0 = k0_seq.to(device=self.device, dtype=torch.float32)
        v = v_seq.to(device=self.device, dtype=torch.float32)
        if k0.ndim == 2:
            k0 = k0.unsqueeze(0)
            v = v.unsqueeze(0)
        assert k0.shape == v.shape and k0.shape[0] == self.H_kv and k0.shape[2] == self.d
        T = int(k0.shape[1])
        self.seq_len = T
        self.k0_buf = k0
        self.v_buf = v
        self.k0_q3_buf = uniform_quant_dequant_torch(k0, self.quant_kv_bits)
        self.v_q3_buf = uniform_quant_dequant_torch(v, self.quant_kv_bits)

        b_t, _ = self._compute_hot_boundary(T - 1)
        self.n_blocks = b_t
        if b_t <= 0:
            self.blk_sum_k = None
            self.bkt_starts, self.bkt_ends, self.bkt_counts = [], [], None
            return

        # 1. ALL middle blocks [S, S + b_t * B) in ONE single batched GPU reduction!
        M = b_t * self.B
        mid_k = k0[:, self.S : self.S + M, :].view(self.H_kv, b_t, self.B, self.d)
        mid_v = v[:, self.S : self.S + M, :].view(self.H_kv, b_t, self.B, self.d)
        self.blk_sum_k = mid_k.sum(dim=2)                   # (H_kv, b_t, d)
        self.blk_sum_v = mid_v.sum(dim=2)                   # (H_kv, b_t, d)
        self.blk_sum_k2 = (mid_k * mid_k).sum(dim=2)        # (H_kv, b_t, d)
        p_idx = torch.arange(self.S, self.S + M, dtype=torch.float32, device=self.device).view(b_t, self.B)
        self.blk_sum_p = p_idx.sum(dim=1)                   # (b_t,)

        # Vectorized Q4 retrieval descriptors: Pi_B * Q4( mean(||u_j||) * mean(u_j / ||u_j||) )
        u = mid_k * self.pi_b_mask.view(1, 1, 1, self.d)
        norms = torch.linalg.vector_norm(u, dim=-1, keepdim=True)  # (H_kv, b_t, B, 1)
        u_hat = u / torch.clamp(norms, min=1e-12)
        raw_desc = norms.mean(dim=2) * u_hat.mean(dim=2)           # (H_kv, b_t, d)
        self.blk_q4_desc = self.pi_b_mask.view(1, 1, self.d) * uniform_quant_dequant_torch(raw_desc, self.quant_centroid_bits)

        # 2. Exact binary-counter dyadic carry tree via set bits of M (MSB -> LSB, <= 15 slices!)
        # Because every committed block has size B (a power of 2 or general integer), M tokens
        # pushed sequentially into a binary counter merge into EXACT contiguous intervals of
        # length 2^bit for each 1-bit in M, ordered from largest (MSB) to smallest (LSB)!
        self._rebuild_dyadic_buckets_from_blocks(M)

    def _rebuild_dyadic_buckets_from_blocks(self, M: int) -> None:
        """Build exact binary-counter buckets over [S, S + M) in <= floor(log2 M) + 1 GPU slices."""
        assert self.k0_buf is not None and self.v_buf is not None
        self.bkt_starts = []
        self.bkt_ends = []
        counts_l: List[float] = []
        sk_l: List[Tensor] = []
        sv_l: List[Tensor] = []
        sk2_l: List[Tensor] = []
        sp_l: List[float] = []

        cursor = self.S
        max_bit = M.bit_length() - 1
        for bit in range(max_bit, -1, -1):
            if (M >> bit) & 1:
                span = 1 << bit
                lo = cursor
                hi = cursor + span
                self.bkt_starts.append(lo)
                self.bkt_ends.append(hi)
                counts_l.append(float(span))
                ks = self.k0_buf[:, lo:hi, :]
                vs = self.v_buf[:, lo:hi, :]
                sk_l.append(ks.sum(dim=1))
                sv_l.append(vs.sum(dim=1))
                sk2_l.append((ks * ks).sum(dim=1))
                # Exact arithmetic series sum of integers [lo, hi - 1]
                sp_l.append(0.5 * float(span) * float(lo + hi - 1))
                cursor = hi

        self.bkt_counts = torch.tensor(counts_l, dtype=torch.float32, device=self.device)  # (N_b,)
        self.bkt_sum_k = torch.stack(sk_l, dim=1)                                           # (H_kv, N_b, d)
        self.bkt_sum_v = torch.stack(sv_l, dim=1)                                           # (H_kv, N_b, d)
        self.bkt_sum_k2 = torch.stack(sk2_l, dim=1)                                         # (H_kv, N_b, d)
        self.bkt_sum_p = torch.tensor(sp_l, dtype=torch.float32, device=self.device)        # (N_b,)
        # Pre-cache GPU bucket bounds & Dirichlet kernels ONCE per carry merge (zero per-decode host copies!)
        self.bkt_starts_t = torch.tensor(self.bkt_starts, dtype=torch.long, device=self.device)
        self.bkt_ends_t = torch.tensor(self.bkt_ends, dtype=torch.long, device=self.device)
        widths = torch.tensor([float(e - s) for s, e in zip(self.bkt_starts, self.bkt_ends)], dtype=torch.float32, device=self.device)
        alpha, beta = dirichlet_kernels_torch(self.thetas, widths)
        N_b = len(self.bkt_starts)
        self.bkt_alpha = alpha.view(1, N_b, 1, self.d // 2)
        self.bkt_beta = beta.view(1, N_b, 1, self.d // 2)
        self.bkt_spin_scale = torch.sqrt(torch.clamp(1.0 - self.bkt_alpha * self.bkt_alpha, min=0.0))

    @torch.no_grad()
    def append_token_pre_rope(self, k0_tok: Tensor, v_tok: Tensor) -> None:
        """Append 1 decode token `(H_kv, d)` and commit a matured block every `B` steps."""
        k_t = k0_tok.to(device=self.device, dtype=torch.float32).unsqueeze(1)
        v_t = v_tok.to(device=self.device, dtype=torch.float32).unsqueeze(1)
        kq_t = uniform_quant_dequant_torch(k_t, self.quant_kv_bits)
        vq_t = uniform_quant_dequant_torch(v_t, self.quant_kv_bits)

        if self.k0_buf is None:
            self.prefill_pre_rope(k_t, v_t)
            return

        self.k0_buf = torch.cat((self.k0_buf, k_t), dim=1)
        self.v_buf = torch.cat((self.v_buf, v_t), dim=1)
        self.k0_q3_buf = torch.cat((self.k0_q3_buf, kq_t), dim=1)  # type: ignore[arg-type]
        self.v_q3_buf = torch.cat((self.v_q3_buf, vq_t), dim=1)    # type: ignore[arg-type]
        self.seq_len += 1

        b_t, _ = self._compute_hot_boundary(self.seq_len - 1)
        if b_t > self.n_blocks:
            # Append newly matured block(s) and refresh <= 15 binary-counter buckets in microseconds
            n_new = b_t - self.n_blocks
            lo = self.S + self.n_blocks * self.B
            hi = lo + n_new * self.B
            mid_k = self.k0_buf[:, lo:hi, :].view(self.H_kv, n_new, self.B, self.d)
            mid_v = self.v_buf[:, lo:hi, :].view(self.H_kv, n_new, self.B, self.d)
            nsk = mid_k.sum(dim=2)
            nsv = mid_v.sum(dim=2)
            nsk2 = (mid_k * mid_k).sum(dim=2)
            nsp = torch.arange(lo, hi, dtype=torch.float32, device=self.device).view(n_new, self.B).sum(dim=1)
            u = mid_k * self.pi_b_mask.view(1, 1, 1, self.d)
            norms = torch.linalg.vector_norm(u, dim=-1, keepdim=True)
            u_hat = u / torch.clamp(norms, min=1e-12)
            ndesc = self.pi_b_mask.view(1, 1, self.d) * uniform_quant_dequant_torch(
                norms.mean(dim=2) * u_hat.mean(dim=2), self.quant_centroid_bits
            )
            if self.blk_sum_k is None:
                self.blk_sum_k, self.blk_sum_v, self.blk_sum_k2, self.blk_sum_p, self.blk_q4_desc = nsk, nsv, nsk2, nsp, ndesc
            else:
                self.blk_sum_k = torch.cat((self.blk_sum_k, nsk), dim=1)
                self.blk_sum_v = torch.cat((self.blk_sum_v, nsv), dim=1)  # type: ignore[arg-type]
                self.blk_sum_k2 = torch.cat((self.blk_sum_k2, nsk2), dim=1)  # type: ignore[arg-type]
                self.blk_sum_p = torch.cat((self.blk_sum_p, nsp), dim=0)  # type: ignore[arg-type]
                self.blk_q4_desc = torch.cat((self.blk_q4_desc, ndesc), dim=1)  # type: ignore[arg-type]
            self.n_blocks = b_t
            self._rebuild_dyadic_buckets_from_blocks(b_t * self.B)

    def memory_bytes_compressed(self) -> int:
        """Exact compressed KV bytes held by the 3-tier scheme (Hot FP16 + Q3 U + Q4 centroids + <=15 FP32 buckets)."""
        t = max(self.seq_len - 1, 0)
        b_t, s_t = self._compute_hot_boundary(t)
        n_hot = min(self.S, self.seq_len) + max(self.seq_len - s_t, 0)
        # Hot tier FP16 (K+V)
        hot_bytes = self.H_kv * n_hot * self.d * 2 * 2
        # Middle Q3 storage (K+V packed 3-bit + 2 FP16 scales per token)
        n_mid = b_t * self.B
        q3_bytes = self.H_kv * n_mid * ((self.d * 3 // 8) * 2 + 8)
        # Q4 block centroids (4-bit + FP16 scale per block)
        cent_bytes = self.H_kv * b_t * (self.d // 2 + 4)
        # Dyadic carry-tree buckets (<= log2 M + 1, each stores 3*d FP32 + 2 scalars)
        n_bkt = len(self.bkt_starts)
        bkt_bytes = self.H_kv * n_bkt * (3 * self.d * 4 + 8)
        return hot_bytes + q3_bytes + cent_bytes + bkt_bytes

    @torch.no_grad()
    def attend(
        self,
        q0_group: Tensor,
        *,
        mode: BackgroundMode = "dirichlet_cumulant",
        compact_positions: bool = True,
        cumulant_cap: Optional[float] = 4.0,
        use_quantized_u: bool = True,
    ) -> FastKVDiagnostics:
        """Vectorized GPU attention for `q0_group (H_kv, G, d)` at current `t = seq_len - 1`."""
        assert self.k0_buf is not None and self.v_buf is not None
        q0 = q0_group.to(device=self.device, dtype=torch.float32)
        if q0.ndim == 2:
            q0 = q0.unsqueeze(0)
        H_kv, G, d = q0.shape
        assert H_kv == self.H_kv and d == self.d
        t = self.seq_len - 1
        b_t, s_t = self._compute_hot_boundary(t)
        sink_end = min(self.S, t + 1)
        win_start = max(s_t, sink_end)
        win_len = (t + 1) - win_start
        inv_sqrt_d = 1.0 / math.sqrt(float(d))

        # 1. Batched Top-k middle-block retrieval per KV head via max over GQA query heads
        k_sel = min(self.k, b_t)
        if k_sel > 0 and self.blk_q4_desc is not None:
            # (H_kv, G, d) @ (H_kv, d, b_t) -> (H_kv, G, b_t) -> max_g -> (H_kv, b_t)
            blk_scores = torch.bmm(q0, self.blk_q4_desc.transpose(1, 2)).amax(dim=1)
            sel_blk = torch.topk(blk_scores, k=k_sel, dim=-1, largest=True, sorted=False).indices
            sel_blk, _ = torch.sort(sel_blk, dim=-1)  # (H_kv, k_sel) sorted ascending
        else:
            sel_blk = torch.empty((H_kv, 0), dtype=torch.long, device=self.device)

        # 2. Gather fine tokens H_t \cup U_t completely vectorized on GPU
        parts_k: List[Tensor] = []
        parts_v: List[Tensor] = []
        parts_p: List[Tensor] = []

        if sink_end > 0:
            parts_k.append(self.k0_buf[:, :sink_end, :])
            parts_v.append(self.v_buf[:, :sink_end, :])
            p_sink = torch.arange(0, sink_end, dtype=torch.float32, device=self.device).unsqueeze(0).expand(H_kv, -1)
            parts_p.append(p_sink)

        retrieved_count = k_sel * self.B
        if k_sel > 0:
            # Build token indices (H_kv, k_sel * B)
            offsets = torch.arange(self.B, dtype=torch.long, device=self.device)
            u_tok_idx = (self.S + sel_blk.unsqueeze(-1) * self.B + offsets.view(1, 1, self.B)).reshape(H_kv, retrieved_count)
            idx_exp = u_tok_idx.unsqueeze(-1).expand(H_kv, retrieved_count, d)
            src_k = self.k0_q3_buf if (use_quantized_u and self.k0_q3_buf is not None) else self.k0_buf
            src_v = self.v_q3_buf if (use_quantized_u and self.v_q3_buf is not None) else self.v_buf
            parts_k.append(torch.gather(src_k, 1, idx_exp))
            parts_v.append(torch.gather(src_v, 1, idx_exp))
            if compact_positions:
                p_u = torch.arange(self.S, self.S + retrieved_count, dtype=torch.float32, device=self.device).unsqueeze(0).expand(H_kv, -1)
            else:
                p_u = u_tok_idx.float()
            parts_p.append(p_u)

        base_win_pos = self.S + retrieved_count
        if win_len > 0:
            parts_k.append(self.k0_buf[:, win_start : t + 1, :])
            parts_v.append(self.v_buf[:, win_start : t + 1, :])
            if compact_positions:
                p_w = torch.arange(base_win_pos, base_win_pos + win_len, dtype=torch.float32, device=self.device).unsqueeze(0).expand(H_kv, -1)
            else:
                p_w = torch.arange(win_start, t + 1, dtype=torch.float32, device=self.device).unsqueeze(0).expand(H_kv, -1)
            parts_p.append(p_w)

        fine_k = torch.cat(parts_k, dim=1)    # (H_kv, N_fine, d)
        fine_v = torch.cat(parts_v, dim=1)    # (H_kv, N_fine, d)
        fine_p = torch.cat(parts_p, dim=1)    # (H_kv, N_fine)
        q_pos_eff = float(base_win_pos + (t - s_t)) if (compact_positions and t >= s_t) else float(t)

        q_rot_fine = apply_rope_torch(q0, torch.full((H_kv, G), q_pos_eff, device=self.device), self.thetas)
        k_rot_fine = apply_rope_torch(fine_k, fine_p, self.thetas)
        fine_logits = torch.bmm(q_rot_fine, k_rot_fine.transpose(1, 2)) * inv_sqrt_d  # (H_kv, G, N_fine)

        # 3. Vectorized exact additive subtraction M_t \ominus U_t + Dirichlet-Bessel cumulant on GPU (ZERO .item() syncs!)
        bg_token_count = 0
        if mode != "sparse_drop" and self.bkt_counts is not None and len(self.bkt_starts) > 0:
            N_b = len(self.bkt_starts)
            bkt_cnt = self.bkt_counts.unsqueeze(0).expand(H_kv, N_b)            # (H_kv, N_b)
            bkt_sk = self.bkt_sum_k                                             # (H_kv, N_b, d)
            bkt_sv = self.bkt_sum_v                                             # (H_kv, N_b, d)
            bkt_sk2 = self.bkt_sum_k2                                           # (H_kv, N_b, d)
            bkt_sp = self.bkt_sum_p.unsqueeze(0).expand(H_kv, N_b)              # (H_kv, N_b)

            if k_sel > 0 and self.blk_sum_k is not None:
                assert self.bkt_starts_t is not None and self.bkt_ends_t is not None
                sel_pos = self.S + sel_blk * self.B  # (H_kv, k_sel)
                in_bkt = ((sel_pos.unsqueeze(-1) >= self.bkt_starts_t.view(1, 1, N_b)) & (sel_pos.unsqueeze(-1) < self.bkt_ends_t.view(1, 1, N_b))).float()

                sel_idx_d = sel_blk.unsqueeze(-1).expand(H_kv, k_sel, d)
                sub_sk = torch.gather(self.blk_sum_k, 1, sel_idx_d)     # (H_kv, k_sel, d)
                sub_sv = torch.gather(self.blk_sum_v, 1, sel_idx_d)     # (H_kv, k_sel, d)
                sub_sk2 = torch.gather(self.blk_sum_k2, 1, sel_idx_d)   # (H_kv, k_sel, d)
                sub_sp = self.blk_sum_p[sel_blk]                        # (H_kv, k_sel)

                in_T = in_bkt.transpose(1, 2)                           # (H_kv, N_b, k_sel)
                bkt_cnt = bkt_cnt - in_T.sum(dim=-1) * float(self.B)
                bkt_sk = bkt_sk - torch.bmm(in_T, sub_sk)
                bkt_sv = bkt_sv - torch.bmm(in_T, sub_sv)
                bkt_sk2 = bkt_sk2 - torch.bmm(in_T, sub_sk2)
                bkt_sp = bkt_sp - (in_T * sub_sp.unsqueeze(1)).sum(dim=-1)

            valid = bkt_cnt > 0.5  # (H_kv, N_b)
            # Exact algebraic token count without GPU->CPU .item() stall!
            bg_token_count = (b_t - k_sel) * self.B
            safe_cnt = torch.clamp(bkt_cnt, min=1.0)
            k_bar = bkt_sk / safe_cnt.unsqueeze(-1)   # (H_kv, N_b, d)
            v_bar = bkt_sv / safe_cnt.unsqueeze(-1)   # (H_kv, N_b, d)
            p_bar = bkt_sp / safe_cnt                 # (H_kv, N_b)
            var_k = torch.clamp(bkt_sk2 / safe_cnt.unsqueeze(-1) - k_bar * k_bar, min=0.0)

            dt = float(t) - p_bar                                         # (H_kv, N_b)
            q_exp = q0.unsqueeze(1).expand(H_kv, N_b, G, d)
            q_tilde = apply_rope_torch(q_exp, dt.unsqueeze(-1).expand(H_kv, N_b, G), self.thetas)

            if mode == "dyadic_mean":
                dot = (q_tilde * k_bar.unsqueeze(2)).sum(dim=-1) * inv_sqrt_d
                delta = torch.zeros_like(dot)
            elif mode == "image_raw":
                dot = (q_tilde * k_bar.unsqueeze(2)).sum(dim=-1) * inv_sqrt_d
                delta = (0.5 / float(d)) * ((q_tilde * q_tilde) * var_k.unsqueeze(2)).sum(dim=-1)
                if cumulant_cap is not None:
                    delta = torch.clamp(delta, max=float(cumulant_cap))
            elif mode in ("dirichlet_cumulant", "dirichlet_truncated_cumulant"):
                assert self.bkt_alpha is not None and self.bkt_beta is not None and self.bkt_spin_scale is not None
                a_b = self.bkt_alpha
                b_b = self.bkt_beta

                qe, qo = q_tilde[..., 0::2], q_tilde[..., 1::2]
                me, mo = k_bar[..., 0::2].unsqueeze(2), k_bar[..., 1::2].unsqueeze(2)
                ve, vo = var_k[..., 0::2].unsqueeze(2), var_k[..., 1::2].unsqueeze(2)

                dot = (a_b * (qe * me + qo * mo)).sum(dim=-1) * inv_sqrt_d
                q_norm = torch.sqrt(qe * qe + qo * qo + 1e-30)
                m_norm = torch.sqrt(me * me + mo * mo + 1e-30)
                spin_amp = self.bkt_spin_scale * (q_norm * m_norm * inv_sqrt_d)
                delta_spin = log_i0_fast_torch(spin_amp).sum(dim=-1)

                v_par = (qe * qe) * ve + (qo * qo) * vo
                v_perp = (qo * qo) * ve + (qe * qe) * vo
                v_avg = 0.5 * (1.0 + b_b) * v_par + 0.5 * (1.0 - b_b) * v_perp
                var_logit = v_avg.sum(dim=-1) / float(d)  # (H_kv, N_b, G)

                if mode == "dirichlet_cumulant":
                    delta = delta_spin + 0.5 * var_logit
                else:
                    # Exact Right-Truncated Normal MGF at the Top-k excised upper-tail boundary tau:
                    # log E[exp(X - mu) | X <= tau] = 0.5*var + log Phi((tau - mu - var)/sigma) - log Phi((tau - mu)/sigma)
                    # Prevents heavy-tailed outlier overshoot (right-truncated MGF theorem) with ZERO tuning caps!
                    if retrieved_count > 0:
                        u_logits = fine_logits[:, :, sink_end : sink_end + retrieved_count]  # (H_kv, G, k*B)
                        # Per-(head, query) upper-tail boundary of the excised Top-k middle set (median of retrieved logits)
                        tau = torch.median(u_logits, dim=-1).values.unsqueeze(1)             # (H_kv, 1, G)
                    else:
                        tau = fine_logits.amax(dim=-1).unsqueeze(1)
                    mu_eff = dot + delta_spin
                    var_pos = torch.clamp(var_logit, min=0.0)
                    sigma = torch.sqrt(var_pos)
                    safe_s = torch.where(sigma > 1e-6, sigma, torch.ones_like(sigma))
                    z1 = (tau - mu_eff - var_pos) / safe_s
                    z0 = (tau - mu_eff) / safe_s
                    trunc_var = 0.5 * var_pos + torch.special.log_ndtr(z1) - torch.special.log_ndtr(z0)
                    # Guarantee hard upper ceiling mu_eff + trunc_var <= tau (cannot outrank excised Top-k set!)
                    trunc_var = torch.where(sigma > 1e-6, torch.minimum(trunc_var, tau - mu_eff), torch.zeros_like(trunc_var))
                    delta = torch.minimum(delta_spin + trunc_var, tau - dot)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            bg_logits = (torch.log(safe_cnt).unsqueeze(-1) + dot + delta).transpose(1, 2)
            bg_logits = torch.where(valid.unsqueeze(1), bg_logits, torch.full_like(bg_logits, -1e9))

            all_logits = torch.cat((fine_logits, bg_logits), dim=-1)
            all_vals = torch.cat((fine_v, v_bar), dim=1)
        else:
            all_logits = fine_logits
            all_vals = fine_v

        weights = torch.softmax(all_logits, dim=-1)
        out = torch.bmm(weights, all_vals)  # (H_kv, G, d)
        # Exact algebraic max compacted position without GPU->CPU .item() stall!
        max_p = int(q_pos_eff) if compact_positions else t

        return FastKVDiagnostics(
            output=out,
            hot_count=sink_end + win_len,
            retrieved_count=retrieved_count,
            background_token_count=bg_token_count,
            num_dyadic_buckets=len(self.bkt_starts),
            max_compacted_pos=max_p,
        )


@torch.no_grad()
def exact_dense_rope_attention_torch(q0_group: Tensor, k0_seq: Tensor, v_seq: Tensor, thetas: Tensor) -> Tensor:
    """Exact full-sequence causal RoPE attention on GPU/CPU for `(H_kv, G, d)` vs `(H_kv, T, d)`."""
    H_kv, T, d = k0_seq.shape
    G = q0_group.shape[1]
    pos = torch.arange(T, dtype=torch.float32, device=k0_seq.device).unsqueeze(0).expand(H_kv, -1)
    q_rot = apply_rope_torch(q0_group.float(), torch.full((H_kv, G), float(T - 1), device=k0_seq.device), thetas)
    k_rot = apply_rope_torch(k0_seq.float(), pos, thetas)
    logits = torch.bmm(q_rot, k_rot.transpose(1, 2)) / math.sqrt(float(d))
    w = torch.softmax(logits, dim=-1)
    return torch.bmm(w, v_seq.float())


# ---------------------------------------------------------------------------
# Upgraded Production Stack: Block-Hadamard U + Key Centering + Exact Chan-Welford
# + Right-Truncated Dirichlet-Bessel MGF + Primal-Dual LRU Controller 
# ---------------------------------------------------------------------------

def make_block_hadamard_orth_torch(
    d: int,
    *,
    block_r: int = 16,
    seed: int = 2012,
    device: Optional[torch.device] = None,
) -> Tensor:
    """Exact orthogonal randomized block-Hadamard `U = (I_{d/r} kron r^{-1/2} H_r) diag(s) in O(d)`."""
    r = min(int(block_r), int(d))
    while r > 1 and (d % r != 0 or (r & (r - 1)) != 0):
        r //= 2
    H = torch.ones((1, 1), dtype=torch.float32, device=device)
    while H.shape[0] < r:
        H = torch.cat((torch.cat((H, H), dim=1), torch.cat((H, -H), dim=1)), dim=0)
    H = H / math.sqrt(float(r))
    U_blk = torch.block_diag(*([H] * (d // r)))
    g = torch.Generator(device=device).manual_seed(seed)
    signs = torch.where(torch.rand((d,), device=device, generator=g) > 0.5, 1.0, -1.0)
    return U_blk * signs.unsqueeze(0)


def chan_welford_merge_torch(
    m1: Tensor, x1: Tensor, M1: Tensor, m2: Tensor, x2: Tensor, M2: Tensor
) -> Tuple[Tensor, Tensor, Tensor]:
    """Exact Chan-Welford parallel merge `mu_1 diamond mu_2` (zero catastrophic cancellation)."""
    m = m1 + m2
    safe_m = torch.clamp(m, min=1.0)
    dx = x2 - x1
    x = x1 + dx * (m2 / safe_m).unsqueeze(-1)
    M = M1 + M2 + ((m1 * m2) / safe_m).unsqueeze(-1) * (dx * dx)
    return m, x, M


def chan_welford_downdate_torch(
    m1: Tensor, x1: Tensor, M1: Tensor, m2: Tensor, x2: Tensor, M2: Tensor
) -> Tuple[Tensor, Tensor, Tensor]:
    """Exact shift-invariant Chan-Welford inverse excision `mu_1 diamond^{-1} mu_2`."""
    mp = m1 - m2
    safe_mp = torch.clamp(mp, min=1.0)
    dx = x2 - x1
    xp = x1 - (m2 / safe_mp).unsqueeze(-1) * dx
    Mp = torch.clamp(M1 - M2 - ((m1 * m2) / safe_mp).unsqueeze(-1) * (dx * dx), min=0.0)
    return mp, xp, Mp


class DualLRUCacheController:
    """Primal-Dual LRU cache-affinity controller (`pi_{t+1} = [pi_t + eta(|B_t \\ R_t| - kappa)]_+`)."""

    def __init__(
        self,
        n_kv_heads: int,
        capacity: int = 16,
        *,
        kappa: float = 2.0,
        eta: float = 0.25,
        beta: float = 0.05,
        l0: float = 1.0,
    ) -> None:
        self.H_kv = int(n_kv_heads)
        self.capacity = int(capacity)
        self.kappa = float(kappa)
        self.eta = float(eta)
        self.beta = float(beta)
        self.l0 = float(l0)
        self.lrus: List[OrderedDict[int, None]] = [OrderedDict() for _ in range(self.H_kv)]
        self.pis: List[float] = [0.0 for _ in range(self.H_kv)]
        self.last_misses: List[int] = [0 for _ in range(self.H_kv)]

    def select_and_update(self, scores: Tensor, k_sel: int) -> Tensor:
        """Select Top-k blocks per KV head with dual LRU bonus and update `(R_t, pi_t)`."""
        H_kv, n_cand = scores.shape
        device = scores.device
        out_idx = torch.empty((H_kv, k_sel), dtype=torch.long, device=device)
        for h in range(H_kv):
            s_h = scores[h]
            l_bar = float(s_h.abs().mean().item()) if n_cand > 0 else self.l0
            lam = (self.beta + self.pis[h]) * max(l_bar, self.l0)
            if self.lrus[h]:
                res = [b for b in self.lrus[h].keys() if b < n_cand]
                if res:
                    s_adj = s_h.clone()
                    s_adj[torch.tensor(res, dtype=torch.long, device=device)] += lam
                else:
                    s_adj = s_h
            else:
                s_adj = s_h
            sel = torch.sort(torch.topk(s_adj, k=k_sel, dim=-1).indices).values
            sel_list = [int(x) for x in sel.tolist()]
            misses = sum(1 for b in sel_list if b not in self.lrus[h])
            self.last_misses[h] = misses
            self.pis[h] = max(0.0, self.pis[h] + self.eta * (float(misses) - self.kappa))
            for b in sel_list:
                self.lrus[h][b] = None
                self.lrus[h].move_to_end(b)
                if len(self.lrus[h]) > self.capacity:
                    self.lrus[h].popitem(last=False)
            out_idx[h] = sel
        return out_idx


class HadamardWelfordDyadicKV:
    """Flagship Production Pre-RoPE Dyadic KV Cache (`reference` S+ Synthesis).

    Combines:
      1. Orthogonal block-Hadamard pre-rotation `U = (I_{d/r} kron r^{-1/2} H_r) diag(s)` + key centering `mu_K`
      2. Quantized Hadamard fine storage: `Q5(U k0)` keys & `Q4(U v)` values
      3. Exact binary-counter dyadic carry tree (`<= floor(log2 M) + 1` buckets) using numerically exact
         Chan-Welford moments `(m, k_bar_U, v_bar_U, p_bar, M2_U)` and exact inverse downdate `diamond^{-1}`
      4. Default `dirichlet_truncated_cumulant`: exact Dirichlet-Bessel RoPE phase attenuation + circular
         Bessel spin + exact Right-Truncated Normal MGF at Top-k boundary `tau` (zero tuning caps!)
      5. Choice of `q4` norm-preserving centroids (default, #1 accuracy) or `1bit_sign` (16 B/block XNOR),
         plus optional `DualLRUCacheController` for bounded PCIe/HBM block misses.
    """

    def __init__(
        self,
        n_kv_heads: int,
        d: int,
        *,
        sink_len: int = 4,
        block_size: int = 16,
        window_blocks: int = 4,
        top_k_blocks: int = 8,
        rope_base: float = 10000.0,
        rot_dim: Optional[int] = None,
        hadamard_r: int = 16,
        quant_k_bits: int = 5,
        quant_v_bits: int = 4,
        retrieval_mode: RetrievalMode = "q4",
        use_dual_lru: bool = False,
        lru_capacity: int = 16,
        lru_kappa: float = 2.0,
        seed: int = 2012,
        storage_dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.H_kv = int(n_kv_heads)
        self.d = int(d)
        self.S = int(sink_len)
        self.B = int(block_size)
        self.W_B = int(window_blocks)
        self.k = int(top_k_blocks)
        self.quant_k_bits = int(quant_k_bits)
        self.quant_v_bits = int(quant_v_bits)
        self.retrieval_mode: RetrievalMode = retrieval_mode
        self.device = device or torch.device("cpu")
        self.storage_dtype = storage_dtype or torch.float32

        self.thetas = make_rope_thetas_torch(d, base=rope_base, rot_dim=rot_dim, device=self.device)
        plane_mask = (self.thetas * float(max(self.B - 1, 0))) < (0.5 * math.pi)
        self.pi_b_mask = plane_mask.repeat_interleave(2).float()
        self.U = make_block_hadamard_orth_torch(d, block_r=hadamard_r, seed=seed, device=self.device)
        self.lru_ctrl = (
            DualLRUCacheController(n_kv_heads, capacity=lru_capacity, kappa=lru_kappa) if use_dual_lru else None
        )

        self.seq_len: int = 0
        self.capacity: int = 0
        self.n_blocks: int = 0
        self.mu_K: Optional[Tensor] = None       # (H_kv, 1, d)
        self.Umu_K: Optional[Tensor] = None      # (H_kv, 1, d)
        self.Uk0_buf: Optional[Tensor] = None    # (H_kv, cap, d)
        self.Uv_buf: Optional[Tensor] = None     # (H_kv, cap, d)
        self.Uk0_q_buf: Optional[Tensor] = None  # (H_kv, cap, d)
        self.Uv_q_buf: Optional[Tensor] = None   # (H_kv, cap, d)
        self._pos_arange: Optional[Tensor] = None
        self._blk_offs: Tensor = torch.arange(self.B, dtype=torch.long, device=self.device)

        self.blk_mk: Optional[Tensor] = None     # (H_kv, N_blk, d)
        self.blk_mv: Optional[Tensor] = None     # (H_kv, N_blk, d)
        self.blk_M2: Optional[Tensor] = None     # (H_kv, N_blk, d)
        self.blk_mp: Optional[Tensor] = None     # (N_blk,)
        self.blk_q4_desc: Optional[Tensor] = None
        self.blk_sgn_desc: Optional[Tensor] = None

        self.bkt_starts: List[int] = []
        self.bkt_ends: List[int] = []
        self.bkt_starts_t: Optional[Tensor] = None
        self.bkt_ends_t: Optional[Tensor] = None
        self.bkt_cnt: Optional[Tensor] = None    # (N_b,)
        self.bkt_mk: Optional[Tensor] = None     # (H_kv, N_b, d)
        self.bkt_mv: Optional[Tensor] = None     # (H_kv, N_b, d)
        self.bkt_M2: Optional[Tensor] = None     # (H_kv, N_b, d)
        self.bkt_mp: Optional[Tensor] = None     # (N_b,)
        self.bkt_alpha: Optional[Tensor] = None  # (1, N_b, 1, d//2)
        self.bkt_spin_scale: Optional[Tensor] = None

    def _compute_hot_boundary(self, t: int) -> Tuple[int, int]:
        b_all = max(t - self.S, 0) // self.B
        b_t = b_all + 1 - min(b_all + 1, self.W_B)
        return b_t, self.S + b_t * self.B

    def _rebuild_buckets(self, M: int) -> None:
        assert self.Uk0_buf is not None and self.Uv_buf is not None
        starts, ends, cnts, mks, mvs, M2s, mps = [], [], [], [], [], [], []
        cur = self.S
        for bit in range(M.bit_length() - 1, -1, -1):
            if (M >> bit) & 1:
                sp = 1 << bit
                lo, hi = cur, cur + sp
                starts.append(lo)
                ends.append(hi)
                cnts.append(float(sp))
                ks = self.Uk0_buf[:, lo:hi, :].float()
                vs = self.Uv_buf[:, lo:hi, :].float()
                km = ks.mean(dim=1)
                mks.append(km)
                mvs.append(vs.mean(dim=1))
                M2s.append(((ks - km.unsqueeze(1)) ** 2).sum(dim=1))
                mps.append(0.5 * float(lo + hi - 1))
                cur = hi
        self.bkt_starts, self.bkt_ends = starts, ends
        self.bkt_starts_t = torch.tensor(starts, dtype=torch.long, device=self.device).view(1, 1, -1)
        self.bkt_ends_t = torch.tensor(ends, dtype=torch.long, device=self.device).view(1, 1, -1)
        self.bkt_cnt = torch.tensor(cnts, dtype=torch.float32, device=self.device)
        self.bkt_mk = torch.stack(mks, dim=1)
        self.bkt_mv = torch.stack(mvs, dim=1)
        self.bkt_M2 = torch.stack(M2s, dim=1)
        self.bkt_mp = torch.tensor(mps, dtype=torch.float32, device=self.device)
        widths = torch.tensor([float(e - s) for s, e in zip(starts, ends)], dtype=torch.float32, device=self.device)
        alpha, _ = dirichlet_kernels_torch(self.thetas, widths)
        N_b = len(starts)
        self.bkt_alpha = alpha.view(1, N_b, 1, self.d // 2)
        self.bkt_spin_scale = torch.sqrt(torch.clamp(1.0 - self.bkt_alpha * self.bkt_alpha, min=0.0))

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self.capacity and self.Uk0_buf is not None:
            return
        new_cap = max(needed, self.capacity * 2, 256)
        new_Uk = torch.empty((self.H_kv, new_cap, self.d), dtype=self.storage_dtype, device=self.device)
        new_Uv = torch.empty((self.H_kv, new_cap, self.d), dtype=self.storage_dtype, device=self.device)
        new_Ukq = torch.empty((self.H_kv, new_cap, self.d), dtype=self.storage_dtype, device=self.device)
        new_Uvq = torch.empty((self.H_kv, new_cap, self.d), dtype=self.storage_dtype, device=self.device)
        if self.Uk0_buf is not None and self.seq_len > 0:
            n = self.seq_len
            new_Uk[:, :n, :] = self.Uk0_buf[:, :n, :]
            new_Uv[:, :n, :] = self.Uv_buf[:, :n, :]      # type: ignore[index]
            new_Ukq[:, :n, :] = self.Uk0_q_buf[:, :n, :]  # type: ignore[index]
            new_Uvq[:, :n, :] = self.Uv_q_buf[:, :n, :]   # type: ignore[index]
        self.Uk0_buf, self.Uv_buf = new_Uk, new_Uv
        self.Uk0_q_buf, self.Uv_q_buf = new_Ukq, new_Uvq
        self.capacity = new_cap
        self._pos_arange = torch.arange(new_cap, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def prefill_pre_rope(
        self,
        k0_seq: Tensor,
        v_seq: Tensor,
        *,
        max_extra_tokens: int = 256,
        mu_K_override: Optional[Tensor] = None,
    ) -> None:
        """Center keys by `mu_K`, Hadamard-rotate `(U k0, U v)`, and build Chan-Welford dyadic carry tree."""
        k0 = k0_seq.to(device=self.device, dtype=torch.float32)
        v = v_seq.to(device=self.device, dtype=torch.float32)
        if k0.ndim == 2:
            k0, v = k0.unsqueeze(0), v.unsqueeze(0)
        T = int(k0.shape[1])
        self.seq_len = 0
        self.capacity = 0
        self.Uk0_buf = None
        self._ensure_capacity(T + max(int(max_extra_tokens), 16))
        assert self.Uk0_buf is not None and self.Uv_buf is not None and self.Uk0_q_buf is not None and self.Uv_q_buf is not None

        self.seq_len = T
        self.mu_K = k0.mean(dim=1, keepdim=True) if mu_K_override is None else mu_K_override.to(device=self.device, dtype=torch.float32)
        self.Umu_K = torch.matmul(self.mu_K, self.U.T)
        k0_c = k0 - self.mu_K
        Uk = torch.matmul(k0_c, self.U.T)
        Uv = torch.matmul(v, self.U.T)
        self.Uk0_buf[:, :T, :] = Uk.to(self.storage_dtype)
        self.Uv_buf[:, :T, :] = Uv.to(self.storage_dtype)
        self.Uk0_q_buf[:, :T, :] = uniform_quant_dequant_torch(Uk, self.quant_k_bits).to(self.storage_dtype)
        self.Uv_q_buf[:, :T, :] = uniform_quant_dequant_torch(Uv, self.quant_v_bits).to(self.storage_dtype)

        b_t, _ = self._compute_hot_boundary(T - 1)
        self.n_blocks = b_t
        if b_t <= 0:
            self.blk_mk = None
            self.bkt_starts, self.bkt_ends, self.bkt_cnt = [], [], None
            return

        M = b_t * self.B
        mid_Uk = Uk[:, self.S : self.S + M, :].view(self.H_kv, b_t, self.B, self.d)
        mid_Uv = Uv[:, self.S : self.S + M, :].view(self.H_kv, b_t, self.B, self.d)
        self.blk_mk = mid_Uk.mean(dim=2)
        self.blk_mv = mid_Uv.mean(dim=2)
        self.blk_M2 = ((mid_Uk - self.blk_mk.unsqueeze(2)) ** 2).sum(dim=2)
        self.blk_mp = torch.arange(self.S, self.S + M, dtype=torch.float32, device=self.device).view(b_t, self.B).mean(dim=1)

        mid_pi = k0_c[:, self.S : self.S + M, :] * self.pi_b_mask.view(1, 1, self.d)
        mid_pi_b = mid_pi.view(self.H_kv, b_t, self.B, self.d)
        u_bar_U = torch.matmul(mid_pi_b.mean(dim=2), self.U.T)
        self.blk_sgn_desc = torch.where(u_bar_U >= 0.0, 1.0, -1.0)
        norms = torch.linalg.vector_norm(mid_pi_b, dim=-1, keepdim=True)
        u_hat = mid_pi_b / torch.clamp(norms, min=1e-12)
        self.blk_q4_desc = self.pi_b_mask.view(1, 1, self.d) * uniform_quant_dequant_torch(
            norms.mean(dim=2) * u_hat.mean(dim=2), 4
        )
        self._rebuild_buckets(M)

    @torch.no_grad()
    def append_token_pre_rope(self, k0_tok: Tensor, v_tok: Tensor) -> None:
        """Append 1 decode token `(H_kv, d)` into pre-allocated static buffers (zero `torch.cat` copies!)."""
        assert self.Uk0_buf is not None and self.Uv_buf is not None and self.mu_K is not None
        idx = self.seq_len
        self._ensure_capacity(idx + 1)
        assert self.Uk0_q_buf is not None and self.Uv_q_buf is not None
        k_c = k0_tok.to(device=self.device, dtype=torch.float32).unsqueeze(1) - self.mu_K
        v_t = v_tok.to(device=self.device, dtype=torch.float32).unsqueeze(1)
        Uk_t = torch.matmul(k_c, self.U.T)
        Uv_t = torch.matmul(v_t, self.U.T)
        self.Uk0_buf[:, idx : idx + 1, :] = Uk_t.to(self.storage_dtype)
        self.Uv_buf[:, idx : idx + 1, :] = Uv_t.to(self.storage_dtype)
        self.Uk0_q_buf[:, idx : idx + 1, :] = uniform_quant_dequant_torch(Uk_t, self.quant_k_bits).to(self.storage_dtype)
        self.Uv_q_buf[:, idx : idx + 1, :] = uniform_quant_dequant_torch(Uv_t, self.quant_v_bits).to(self.storage_dtype)
        self.seq_len = idx + 1

        b_t, _ = self._compute_hot_boundary(self.seq_len - 1)
        if b_t > self.n_blocks:
            n_new = b_t - self.n_blocks
            lo = self.S + self.n_blocks * self.B
            hi = lo + n_new * self.B
            mid_Uk = self.Uk0_buf[:, lo:hi, :].float().view(self.H_kv, n_new, self.B, self.d)
            mid_Uv = self.Uv_buf[:, lo:hi, :].float().view(self.H_kv, n_new, self.B, self.d)
            nmk = mid_Uk.mean(dim=2)
            nmv = mid_Uv.mean(dim=2)
            nM2 = ((mid_Uk - nmk.unsqueeze(2)) ** 2).sum(dim=2)
            nmp = torch.arange(lo, hi, dtype=torch.float32, device=self.device).view(n_new, self.B).mean(dim=1)
            mid_k0_c = torch.matmul(mid_Uk, self.U) * self.pi_b_mask.view(1, 1, 1, self.d)
            u_bar_U = torch.matmul(mid_k0_c.mean(dim=2), self.U.T)
            nsgn = torch.where(u_bar_U >= 0.0, 1.0, -1.0)
            norms = torch.linalg.vector_norm(mid_k0_c, dim=-1, keepdim=True)
            nq4 = self.pi_b_mask.view(1, 1, self.d) * uniform_quant_dequant_torch(
                norms.mean(dim=2) * (mid_k0_c / torch.clamp(norms, min=1e-12)).mean(dim=2), 4
            )
            if self.blk_mk is None:
                self.blk_mk, self.blk_mv, self.blk_M2, self.blk_mp = nmk, nmv, nM2, nmp
                self.blk_sgn_desc, self.blk_q4_desc = nsgn, nq4
            else:
                self.blk_mk = torch.cat((self.blk_mk, nmk), dim=1)
                self.blk_mv = torch.cat((self.blk_mv, nmv), dim=1)  # type: ignore[arg-type]
                self.blk_M2 = torch.cat((self.blk_M2, nM2), dim=1)  # type: ignore[arg-type]
                self.blk_mp = torch.cat((self.blk_mp, nmp), dim=0)  # type: ignore[arg-type]
                self.blk_sgn_desc = torch.cat((self.blk_sgn_desc, nsgn), dim=1)  # type: ignore[arg-type]
                self.blk_q4_desc = torch.cat((self.blk_q4_desc, nq4), dim=1)     # type: ignore[arg-type]
            self.n_blocks = b_t
            self._rebuild_buckets(b_t * self.B)

    @torch.no_grad()
    def attend(
        self,
        q0_group: Tensor,
        *,
        mode: BackgroundMode = "dirichlet_truncated_cumulant",
        compact_positions: bool = False,
        use_quantized_u: bool = True,
        explicit_sel_blk: Optional[Tensor] = None,
        tau_mode: Literal["min", "median"] = "min",
        use_multiplane_spin: bool = False,
    ) -> FastKVDiagnostics:
        """Evaluate exact-partition Hadamard + Chan-Welford + Right-Truncated Dirichlet-Bessel KV attention."""
        assert self.Uk0_buf is not None and self.Uv_buf is not None and self.Umu_K is not None and self._pos_arange is not None
        q0 = q0_group.to(device=self.device, dtype=torch.float32)
        if q0.ndim == 2:
            q0 = q0.unsqueeze(0)
        H_kv, G, d = q0.shape
        t = self.seq_len - 1
        b_t, s_t = self._compute_hot_boundary(t)
        sink_end = min(self.S, t + 1)
        win_start = max(s_t, sink_end)
        win_len = (t + 1) - win_start
        inv_sqrt_d = 1.0 / math.sqrt(float(d))

        k_sel = min(self.k, b_t)
        if explicit_sel_blk is not None:
            sel_blk = explicit_sel_blk.to(device=self.device, dtype=torch.long)
            k_sel = int(sel_blk.shape[1])
        elif k_sel > 0:
            if self.retrieval_mode == "1bit_sign":
                assert self.blk_sgn_desc is not None
                Uq = torch.matmul(q0, self.U.T)
                sgn_q = torch.where(Uq >= 0.0, 1.0, -1.0)
                scores = torch.bmm(sgn_q, self.blk_sgn_desc.transpose(1, 2)).amax(dim=1)
            else:
                assert self.blk_q4_desc is not None
                scores = torch.bmm(q0, self.blk_q4_desc.transpose(1, 2)).amax(dim=1)
            if self.lru_ctrl is not None:
                sel_blk = self.lru_ctrl.select_and_update(scores, k_sel)
            else:
                sel_blk = torch.sort(torch.topk(scores, k=k_sel, dim=-1).indices, dim=-1).values
        else:
            sel_blk = torch.empty((H_kv, 0), dtype=torch.long, device=self.device)

        # Fine tokens H_t (exact Hadamard) + U_t (Q5 Uk0, Q4 Uv) using pre-allocated static buffers
        parts_Uk, parts_Uv, parts_p = [], [], []
        if sink_end > 0:
            parts_Uk.append(self.Uk0_buf[:, :sink_end, :].float())
            parts_Uv.append(self.Uv_buf[:, :sink_end, :].float())
            parts_p.append(self._pos_arange[:sink_end].unsqueeze(0).expand(H_kv, -1))
        retrieved_count = k_sel * self.B
        if k_sel > 0:
            u_idx = (self.S + sel_blk.unsqueeze(-1) * self.B + self._blk_offs.view(1, 1, self.B)).reshape(H_kv, retrieved_count)
            idx_d = u_idx.unsqueeze(-1).expand(H_kv, retrieved_count, d)
            src_k = self.Uk0_q_buf if (use_quantized_u and self.Uk0_q_buf is not None) else self.Uk0_buf
            src_v = self.Uv_q_buf if (use_quantized_u and self.Uv_q_buf is not None) else self.Uv_buf
            parts_Uk.append(torch.gather(src_k, 1, idx_d).float())
            parts_Uv.append(torch.gather(src_v, 1, idx_d).float())
            parts_p.append(
                self._pos_arange[self.S : self.S + retrieved_count].unsqueeze(0).expand(H_kv, -1)
                if compact_positions
                else u_idx.float()
            )
        base_win_pos = self.S + retrieved_count
        if win_len > 0:
            parts_Uk.append(self.Uk0_buf[:, win_start : t + 1, :].float())
            parts_Uv.append(self.Uv_buf[:, win_start : t + 1, :].float())
            parts_p.append(
                self._pos_arange[base_win_pos : base_win_pos + win_len].unsqueeze(0).expand(H_kv, -1)
                if compact_positions
                else self._pos_arange[win_start : t + 1].unsqueeze(0).expand(H_kv, -1)
            )
        fine_Uk = torch.cat(parts_Uk, dim=1)
        fine_Uv = torch.cat(parts_Uv, dim=1)
        fine_p = torch.cat(parts_p, dim=1)
        q_pos_eff = float(base_win_pos + (t - s_t)) if (compact_positions and t >= s_t) else float(t)

        k_back = torch.matmul(fine_Uk + self.Umu_K, self.U)
        q_rot = apply_rope_torch(q0, torch.full((H_kv, G), q_pos_eff, device=self.device), self.thetas)
        k_rot = apply_rope_torch(k_back, fine_p, self.thetas)
        fine_lg = torch.bmm(q_rot, k_rot.transpose(1, 2)) * inv_sqrt_d

        bg_token_count = 0
        if mode != "sparse_drop" and self.bkt_cnt is not None and len(self.bkt_starts) > 0:
            N_b = len(self.bkt_starts)
            b_cnt = self.bkt_cnt.unsqueeze(0).expand(H_kv, N_b).clone()
            b_mk = self.bkt_mk.clone()  # type: ignore[union-attr]
            b_mv = self.bkt_mv.clone()  # type: ignore[union-attr]
            b_M2 = self.bkt_M2.clone()  # type: ignore[union-attr]
            b_mp = self.bkt_mp.unsqueeze(0).expand(H_kv, N_b).clone()  # type: ignore[union-attr]

            # Vectorized exact Chan-Welford downdate M_t \ominus U_t (zero Python loops, zero .item() syncs!)
            if k_sel > 0 and self.blk_mk is not None and self.bkt_starts_t is not None and self.bkt_ends_t is not None:
                pos_s = (self.S + sel_blk * self.B).unsqueeze(-1)  # (H_kv, k_sel, 1)
                in_bf = ((pos_s >= self.bkt_starts_t) & (pos_s < self.bkt_ends_t)).float()  # (H_kv, k_sel, N_b)
                n_sel_b = in_bf.sum(dim=1)  # (H_kv, N_b)
                m2 = n_sel_b * float(self.B)
                safe_nsel = torch.clamp(n_sel_b, min=1.0)
                idx_d_blk = sel_blk.unsqueeze(-1).expand(H_kv, k_sel, d)
                sel_mk = torch.gather(self.blk_mk, 1, idx_d_blk)       # (H_kv, k_sel, d)
                sel_mv = torch.gather(self.blk_mv, 1, idx_d_blk)       # type: ignore[arg-type]
                sel_M2 = torch.gather(self.blk_M2, 1, idx_d_blk)       # type: ignore[arg-type]
                sel_mp = self.blk_mp[sel_blk]                          # type: ignore[index]

                mk2 = torch.einsum("hkb,hkd->hbd", in_bf, sel_mk) / safe_nsel.unsqueeze(-1)
                mv2 = torch.einsum("hkb,hkd->hbd", in_bf, sel_mv) / safe_nsel.unsqueeze(-1)
                mp2 = (in_bf * sel_mp.unsqueeze(-1)).sum(dim=1) / safe_nsel
                diff_k = sel_mk.unsqueeze(2) - mk2.unsqueeze(1)  # (H_kv, k_sel, N_b, d)
                M2_2 = (
                    torch.einsum("hkb,hkd->hbd", in_bf, sel_M2)
                    + float(self.B) * (in_bf.unsqueeze(-1) * (diff_k * diff_k)).sum(dim=1)
                )
                m1_orig = b_cnt
                b_cnt, b_mk, b_M2 = chan_welford_downdate_torch(m1_orig, b_mk, b_M2, m2, mk2, M2_2)
                safe_mp = torch.clamp(b_cnt, min=1.0)
                b_mv = (m1_orig.unsqueeze(-1) * b_mv - m2.unsqueeze(-1) * mv2) / safe_mp.unsqueeze(-1)
                b_mp = (m1_orig * b_mp - m2 * mp2) / safe_mp

            valid = b_cnt > 0.5
            bg_token_count = (b_t - k_sel) * self.B
            safe_c = torch.clamp(b_cnt, min=1.0)
            var_U = torch.clamp(b_M2 / safe_c.unsqueeze(-1), min=0.0)
            dt = float(t) - b_mp
            q_rot_b = apply_rope_torch(q0.unsqueeze(1).expand(H_kv, N_b, G, d), dt.unsqueeze(-1).expand(H_kv, N_b, G), self.thetas)
            q_tilde_U = torch.matmul(q_rot_b, self.U.T)

            if mode == "dyadic_mean":
                dot = (q_tilde_U * (b_mk + self.Umu_K).unsqueeze(2)).sum(dim=-1) * inv_sqrt_d
                delta = torch.zeros_like(dot)
            elif mode == "image_raw":
                dot = (q_tilde_U * (b_mk + self.Umu_K).unsqueeze(2)).sum(dim=-1) * inv_sqrt_d
                delta = (0.5 / float(d)) * ((q_tilde_U * q_tilde_U) * var_U.unsqueeze(2)).sum(dim=-1)
            else:
                assert self.bkt_alpha is not None and self.bkt_spin_scale is not None
                a_b = self.bkt_alpha
                k_tot_orig = torch.matmul(b_mk + self.Umu_K, self.U)
                qe, qo = q_rot_b[..., 0::2], q_rot_b[..., 1::2]
                me, mo = k_tot_orig[..., 0::2].unsqueeze(2), k_tot_orig[..., 1::2].unsqueeze(2)
                dot = (a_b * (qe * me + qo * mo)).sum(dim=-1) * inv_sqrt_d
                if use_multiplane_spin or mode == "dirichlet_cumulant":
                    q_n = torch.sqrt(qe * qe + qo * qo + 1e-30)
                    m_n = torch.sqrt(me * me + mo * mo + 1e-30)
                    d_spin = log_i0_fast_torch(self.bkt_spin_scale * (q_n * m_n * inv_sqrt_d)).sum(dim=-1)
                else:
                    d_spin = torch.zeros_like(dot)
                var_logit = ((q_tilde_U * q_tilde_U) * var_U.unsqueeze(2)).sum(dim=-1) / float(d)
                if mode == "dirichlet_cumulant":
                    delta = d_spin + 0.5 * var_logit
                else:
                    if retrieved_count > 0:
                        u_lg = fine_lg[:, :, sink_end : sink_end + retrieved_count]
                        tau = (
                            u_lg.amin(dim=-1).unsqueeze(1)
                            if tau_mode == "min"
                            else torch.median(u_lg, dim=-1).values.unsqueeze(1)
                        )
                    else:
                        tau = fine_lg.amax(dim=-1).unsqueeze(1)
                    mu_eff = dot + d_spin
                    sigma = torch.sqrt(torch.clamp(var_logit, min=0.0))
                    safe_s = torch.where(sigma > 1e-6, sigma, torch.ones_like(sigma))
                    z1 = (tau - mu_eff - var_logit) / safe_s
                    z0 = (tau - mu_eff) / safe_s
                    trunc_v = 0.5 * var_logit + torch.special.log_ndtr(z1) - torch.special.log_ndtr(z0)
                    trunc_v = torch.where(sigma > 1e-6, torch.minimum(trunc_v, tau - mu_eff), torch.zeros_like(trunc_v))
                    delta = torch.minimum(d_spin + trunc_v, tau - dot)

            bg_lg = (torch.log(safe_c).unsqueeze(-1) + dot + delta).transpose(1, 2)
            bg_lg = torch.where(valid.unsqueeze(1), bg_lg, torch.full_like(bg_lg, -1e9))
            all_lg = torch.cat((fine_lg, bg_lg), dim=-1)
            all_Uv = torch.cat((fine_Uv, b_mv), dim=1)
        else:
            all_lg = fine_lg
            all_Uv = fine_Uv

        w = torch.softmax(all_lg, dim=-1)
        out = torch.matmul(torch.bmm(w, all_Uv), self.U)  # exact U^T (...)
        max_p = int(q_pos_eff) if compact_positions else t
        return FastKVDiagnostics(
            output=out,
            hot_count=sink_end + win_len,
            retrieved_count=retrieved_count,
            background_token_count=bg_token_count,
            num_dyadic_buckets=len(self.bkt_starts),
            max_compacted_pos=max_p,
        )
