"""Drop-in HuggingFace CausalLM wrapper (`DyadicKVCache`) for Exact-Partition Dyadic Carry-Tree Pre-RoPE KV.

Supports 3-line integration with standard RoPE HuggingFace models (Qwen2, Llama, Mistral, SmolLM2):

    from dyadic_kv import DyadicKVConfig, attach_dyadic_kv_cache

    with attach_dyadic_kv_cache(model, DyadicKVConfig(block_size=16, top_k_blocks=8)):
        out = model.generate(**inputs, max_new_tokens=128)

Also includes matched-budget `StreamingLLM` and `Quest` (min/max per-page bounding box)
baselines plus `quest_plus_dyadic` (drop-in exact-partition upgrade on top of Quest's retriever)
for apples-to-apples benchmarking.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, List, Literal, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from .core import (
    BackgroundMode,
    HadamardWelfordDyadicKV,
    RetrievalMode,
    apply_rope_torch,
    make_rope_thetas_torch,
)

HFArmMode = Literal[
    "dirichlet_truncated_cumulant",
    "sparse_drop",
    "image_raw",
    "streaming_llm",
    "quest",
    "quest_plus_dyadic",
]


def half_split_to_interleaved(x: Tensor) -> Tensor:
    """Orthogonal permutation from HF half-split `[0..d/2, d/2..d]` to interleaved `(2m, 2m+1)`."""
    half = x.shape[-1] // 2
    return torch.stack((x[..., :half], x[..., half:]), dim=-1).flatten(-2)


@dataclass
class DyadicKVConfig:
    sink_len: int = 4
    block_size: int = 16
    window_blocks: int = 4
    top_k_blocks: int = 8
    hadamard_r: int = 16
    quant_k_bits: int = 5
    quant_v_bits: int = 4
    retrieval_mode: RetrievalMode = "q4"
    mode: HFArmMode = "dirichlet_truncated_cumulant"
    compact_positions: bool = False
    use_quantized_u: bool = True
    use_dual_lru: bool = False
    max_extra_tokens: int = 512
    storage_dtype: Optional[torch.dtype] = None


class QuestPageIndex:
    """Exact Tang et al. (ICML 2024) Quest per-page channelwise `(k_min, k_max)` bounding-box retriever."""

    def __init__(self, sink_len: int, block_size: int, window_blocks: int, thetas: Tensor) -> None:
        self.S = int(sink_len)
        self.B = int(block_size)
        self.W_B = int(window_blocks)
        self.thetas = thetas
        self.device = thetas.device
        self.seq_len: int = 0
        self.n_blocks: int = 0
        self.k_rot_buf: Optional[Tensor] = None
        self.v_buf: Optional[Tensor] = None
        self.blk_kmin: Optional[Tensor] = None  # (H_kv, b_t, d)
        self.blk_kmax: Optional[Tensor] = None  # (H_kv, b_t, d)
        self._blk_offs = torch.arange(self.B, dtype=torch.long, device=self.device)

    def _compute_hot_boundary(self, t: int) -> Tuple[int, int]:
        b_all = max(t - self.S, 0) // self.B
        b_t = b_all + 1 - min(b_all + 1, self.W_B)
        return b_t, self.S + b_t * self.B

    @torch.no_grad()
    def prefill_pre_rope(self, k0_seq: Tensor, v_seq: Tensor, *, max_extra_tokens: int = 256, storage_dtype: torch.dtype = torch.bfloat16) -> None:
        H_kv, T, d = k0_seq.shape
        cap = T + max(int(max_extra_tokens), 16)
        pos = torch.arange(T, dtype=torch.float32, device=self.device).unsqueeze(0).expand(H_kv, -1)
        k_rot = apply_rope_torch(k0_seq.to(device=self.device, dtype=torch.float32), pos, self.thetas)
        self.k_rot_buf = torch.empty((H_kv, cap, d), dtype=storage_dtype, device=self.device)
        self.v_buf = torch.empty((H_kv, cap, d), dtype=storage_dtype, device=self.device)
        self.k_rot_buf[:, :T, :] = k_rot.to(storage_dtype)
        self.v_buf[:, :T, :] = v_seq.to(device=self.device, dtype=storage_dtype)
        self.seq_len = T
        b_t, _ = self._compute_hot_boundary(T - 1)
        self.n_blocks = b_t
        if b_t > 0:
            M = b_t * self.B
            mid = k_rot[:, self.S : self.S + M, :].view(H_kv, b_t, self.B, d)
            self.blk_kmin = mid.amin(dim=2)
            self.blk_kmax = mid.amax(dim=2)
        else:
            self.blk_kmin = None
            self.blk_kmax = None

    @torch.no_grad()
    def append_token_pre_rope(self, k0_tok: Tensor, v_tok: Tensor) -> None:
        assert self.k_rot_buf is not None and self.v_buf is not None
        idx = self.seq_len
        H_kv = k0_tok.shape[0]
        pos = torch.full((H_kv, 1), float(idx), dtype=torch.float32, device=self.device)
        k_rot = apply_rope_torch(k0_tok.to(device=self.device, dtype=torch.float32).unsqueeze(1), pos, self.thetas)
        self.k_rot_buf[:, idx : idx + 1, :] = k_rot.to(self.k_rot_buf.dtype)
        self.v_buf[:, idx : idx + 1, :] = v_tok.to(device=self.device, dtype=self.v_buf.dtype).unsqueeze(1)
        self.seq_len = idx + 1
        b_t, _ = self._compute_hot_boundary(self.seq_len - 1)
        if b_t > self.n_blocks:
            n_new = b_t - self.n_blocks
            lo = self.S + self.n_blocks * self.B
            hi = lo + n_new * self.B
            mid = self.k_rot_buf[:, lo:hi, :].float().view(H_kv, n_new, self.B, -1)
            nmin, nmax = mid.amin(dim=2), mid.amax(dim=2)
            if self.blk_kmin is None:
                self.blk_kmin, self.blk_kmax = nmin, nmax
            else:
                self.blk_kmin = torch.cat((self.blk_kmin, nmin), dim=1)
                self.blk_kmax = torch.cat((self.blk_kmax, nmax), dim=1)  # type: ignore[arg-type]
            self.n_blocks = b_t

    @torch.no_grad()
    def select_blocks(self, q0_group: Tensor, top_k: int) -> Tensor:
        """Exact Quest upper-bound page score: `sum_j max(q_rot_j * k_min_j, q_rot_j * k_max_j)`."""
        H_kv, G, _ = q0_group.shape
        t = self.seq_len - 1
        b_t, _ = self._compute_hot_boundary(t)
        k_sel = min(top_k, b_t)
        if k_sel <= 0 or self.blk_kmin is None or self.blk_kmax is None:
            return torch.empty((H_kv, 0), dtype=torch.long, device=self.device)
        q_rot = apply_rope_torch(
            q0_group.to(device=self.device, dtype=torch.float32),
            torch.full((H_kv, G), float(t), device=self.device),
            self.thetas,
        )
        # q_rot: (H_kv, G, d), blk_kmin/max: (H_kv, b_t, d) -> GQA max over G
        q_pos = torch.clamp(q_rot, min=0.0)
        q_neg = torch.clamp(q_rot, max=0.0)
        # Note: max(q*kmin, q*kmax) == q_pos*kmax + q_neg*kmin — exact, fast bmm with ZERO 4D expansion!
        scores_g = torch.bmm(q_pos, self.blk_kmax.transpose(1, 2)) + torch.bmm(q_neg, self.blk_kmin.transpose(1, 2))
        scores = scores_g.amax(dim=1)  # (H_kv, b_t)
        return torch.sort(torch.topk(scores, k=k_sel, dim=-1).indices, dim=-1).values

    @torch.no_grad()
    def attend_quest_drop(self, q0_group: Tensor, top_k: int) -> Tensor:
        """Standard Quest (Tang et al. 2024): exact post-RoPE attention over sinks + Quest Top-k pages + local window."""
        assert self.k_rot_buf is not None and self.v_buf is not None
        H_kv, G, d = q0_group.shape
        t = self.seq_len - 1
        b_t, s_t = self._compute_hot_boundary(t)
        sink_end = min(self.S, t + 1)
        win_start = max(s_t, sink_end)
        sel_blk = self.select_blocks(q0_group, top_k)
        k_sel = int(sel_blk.shape[1])

        parts_k, parts_v = [], []
        if sink_end > 0:
            parts_k.append(self.k_rot_buf[:, :sink_end, :].float())
            parts_v.append(self.v_buf[:, :sink_end, :].float())
        if k_sel > 0:
            u_idx = (self.S + sel_blk.unsqueeze(-1) * self.B + self._blk_offs.view(1, 1, self.B)).reshape(H_kv, k_sel * self.B)
            idx_d = u_idx.unsqueeze(-1).expand(H_kv, k_sel * self.B, d)
            parts_k.append(torch.gather(self.k_rot_buf, 1, idx_d).float())
            parts_v.append(torch.gather(self.v_buf, 1, idx_d).float())
        if win_start <= t:
            parts_k.append(self.k_rot_buf[:, win_start : t + 1, :].float())
            parts_v.append(self.v_buf[:, win_start : t + 1, :].float())

        kf = torch.cat(parts_k, dim=1)
        vf = torch.cat(parts_v, dim=1)
        q_rot = apply_rope_torch(
            q0_group.to(device=self.device, dtype=torch.float32),
            torch.full((H_kv, G), float(t), device=self.device),
            self.thetas,
        )
        lg = torch.bmm(q_rot, kf.transpose(1, 2)) / math.sqrt(float(d))
        return torch.bmm(torch.softmax(lg, dim=-1), vf)


class StreamingLLMCache:
    """Exact iso-budget Xiao et al. (ICLR 2024) StreamingLLM: sinks + recent sliding window of matched total token budget."""

    def __init__(self, sink_len: int, window_tokens: int, thetas: Tensor) -> None:
        self.S = int(sink_len)
        self.W = int(window_tokens)
        self.thetas = thetas
        self.device = thetas.device
        self.seq_len: int = 0
        self.k_rot_buf: Optional[Tensor] = None
        self.v_buf: Optional[Tensor] = None

    @torch.no_grad()
    def prefill_pre_rope(self, k0_seq: Tensor, v_seq: Tensor, *, max_extra_tokens: int = 256, storage_dtype: torch.dtype = torch.bfloat16) -> None:
        H_kv, T, d = k0_seq.shape
        cap = T + max(int(max_extra_tokens), 16)
        pos = torch.arange(T, dtype=torch.float32, device=self.device).unsqueeze(0).expand(H_kv, -1)
        k_rot = apply_rope_torch(k0_seq.to(device=self.device, dtype=torch.float32), pos, self.thetas)
        self.k_rot_buf = torch.empty((H_kv, cap, d), dtype=storage_dtype, device=self.device)
        self.v_buf = torch.empty((H_kv, cap, d), dtype=storage_dtype, device=self.device)
        self.k_rot_buf[:, :T, :] = k_rot.to(storage_dtype)
        self.v_buf[:, :T, :] = v_seq.to(device=self.device, dtype=storage_dtype)
        self.seq_len = T

    @torch.no_grad()
    def append_token_pre_rope(self, k0_tok: Tensor, v_tok: Tensor) -> None:
        assert self.k_rot_buf is not None and self.v_buf is not None
        idx = self.seq_len
        H_kv = k0_tok.shape[0]
        pos = torch.full((H_kv, 1), float(idx), dtype=torch.float32, device=self.device)
        k_rot = apply_rope_torch(k0_tok.to(device=self.device, dtype=torch.float32).unsqueeze(1), pos, self.thetas)
        self.k_rot_buf[:, idx : idx + 1, :] = k_rot.to(self.k_rot_buf.dtype)
        self.v_buf[:, idx : idx + 1, :] = v_tok.to(device=self.device, dtype=self.v_buf.dtype).unsqueeze(1)
        self.seq_len = idx + 1

    @torch.no_grad()
    def attend(self, q0_group: Tensor) -> Tensor:
        assert self.k_rot_buf is not None and self.v_buf is not None
        H_kv, G, d = q0_group.shape
        t = self.seq_len - 1
        sink_end = min(self.S, t + 1)
        win_start = max(sink_end, t + 1 - self.W)
        parts_k = [self.k_rot_buf[:, :sink_end, :].float()] if sink_end > 0 else []
        parts_v = [self.v_buf[:, :sink_end, :].float()] if sink_end > 0 else []
        if win_start <= t:
            parts_k.append(self.k_rot_buf[:, win_start : t + 1, :].float())
            parts_v.append(self.v_buf[:, win_start : t + 1, :].float())
        kf = torch.cat(parts_k, dim=1)
        vf = torch.cat(parts_v, dim=1)
        q_rot = apply_rope_torch(
            q0_group.to(device=self.device, dtype=torch.float32),
            torch.full((H_kv, G), float(t), device=self.device),
            self.thetas,
        )
        lg = torch.bmm(q_rot, kf.transpose(1, 2)) / math.sqrt(float(d))
        return torch.bmm(torch.softmax(lg, dim=-1), vf)


class _DyadicHFAttentionWrapper(torch.nn.Module):
    """Drop-in HF attention wrapper supporting full-speed SDPA prefill + single-token Dyadic KV decode."""

    def __init__(
        self,
        orig_attn: torch.nn.Module,
        layer_idx: int,
        n_q: int,
        n_kv: int,
        d_head: int,
        rope_theta: float,
        cfg: DyadicKVConfig,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.orig_attn = orig_attn
        self.layer_idx = int(layer_idx)
        self.n_q = int(n_q)
        self.n_kv = int(n_kv)
        self.gqa_g = int(n_q // n_kv)
        self.d_head = int(d_head)
        self.rope_theta = float(rope_theta)
        self.cfg = cfg
        self.device = device
        self.thetas = make_rope_thetas_torch(d_head, base=rope_theta, rot_dim=d_head, device=device)
        self.dyadic_kv: Optional[HadamardWelfordDyadicKV] = None
        self.quest_idx: Optional[QuestPageIndex] = None
        self.stream_kv: Optional[StreamingLLMCache] = None

    def reset(self) -> None:
        self.dyadic_kv = None
        self.quest_idx = None
        self.stream_kv = None

    def _prefill_cache(self, k0: Tensor, v0: Tensor) -> None:
        st_dt = self.cfg.storage_dtype or (torch.bfloat16 if self.device.type == "cuda" else torch.float32)
        if self.cfg.mode == "streaming_llm":
            # Iso-budget StreamingLLM: S sinks + (W_B + top_k_blocks) * B recent tokens
            win_toks = (self.cfg.window_blocks + self.cfg.top_k_blocks) * self.cfg.block_size
            self.stream_kv = StreamingLLMCache(self.cfg.sink_len, win_toks, self.thetas)
            self.stream_kv.prefill_pre_rope(k0, v0, max_extra_tokens=self.cfg.max_extra_tokens, storage_dtype=st_dt)
            return
        if self.cfg.mode in ("quest", "quest_plus_dyadic"):
            self.quest_idx = QuestPageIndex(self.cfg.sink_len, self.cfg.block_size, self.cfg.window_blocks, self.thetas)
            self.quest_idx.prefill_pre_rope(k0, v0, max_extra_tokens=self.cfg.max_extra_tokens, storage_dtype=st_dt)
        if self.cfg.mode != "quest":
            self.dyadic_kv = HadamardWelfordDyadicKV(
                self.n_kv,
                self.d_head,
                sink_len=self.cfg.sink_len,
                block_size=self.cfg.block_size,
                window_blocks=self.cfg.window_blocks,
                top_k_blocks=self.cfg.top_k_blocks,
                rope_base=self.rope_theta,
                rot_dim=self.d_head,
                hadamard_r=self.cfg.hadamard_r,
                quant_k_bits=self.cfg.quant_k_bits,
                quant_v_bits=self.cfg.quant_v_bits,
                retrieval_mode=self.cfg.retrieval_mode,
                use_dual_lru=self.cfg.use_dual_lru,
                seed=2012 + self.layer_idx,
                storage_dtype=st_dt,
                device=self.device,
            )
            self.dyadic_kv.prefill_pre_rope(k0, v0, max_extra_tokens=self.cfg.max_extra_tokens)

    def forward(
        self,
        hidden_states: Tensor,
        position_embeddings: Tuple[Tensor, Tensor],
        attention_mask: Optional[Tensor],
        cache: Any = None,
        **kwargs: Any,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        B, L, _ = hidden_states.shape
        if L > 1 or (self.dyadic_kv is None and self.quest_idx is None and self.stream_kv is None):
            assert B == 1, "DyadicKVCache currently supports batch size 1"
            with torch.no_grad():
                k_raw = self.orig_attn.k_proj(hidden_states).view(1, L, self.n_kv, self.d_head).transpose(1, 2)[0]
                v_raw = self.orig_attn.v_proj(hidden_states).view(1, L, self.n_kv, self.d_head).transpose(1, 2)[0]
                if hasattr(self.orig_attn, "k_norm") and self.orig_attn.k_norm is not None:
                    k_raw = self.orig_attn.k_norm(k_raw)
                k0 = half_split_to_interleaved(k_raw)
                self._prefill_cache(k0, v_raw)
            return self.orig_attn(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=None,
                **kwargs,
            )

        # Single-token decode step (L == 1)
        orig = self.orig_attn
        q_raw = orig.q_proj(hidden_states).view(self.n_kv, self.gqa_g, self.d_head)
        k_raw = orig.k_proj(hidden_states).view(self.n_kv, self.d_head)
        v_raw = orig.v_proj(hidden_states).view(self.n_kv, self.d_head)
        if hasattr(orig, "q_norm") and orig.q_norm is not None:
            q_raw = orig.q_norm(q_raw)
        if hasattr(orig, "k_norm") and orig.k_norm is not None:
            k_raw = orig.k_norm(k_raw)
        q0 = half_split_to_interleaved(q_raw)
        k0 = half_split_to_interleaved(k_raw)

        if self.cfg.mode == "streaming_llm":
            assert self.stream_kv is not None
            self.stream_kv.append_token_pre_rope(k0, v_raw)
            out = self.stream_kv.attend(q0)
        elif self.cfg.mode == "quest":
            assert self.quest_idx is not None
            self.quest_idx.append_token_pre_rope(k0, v_raw)
            out = self.quest_idx.attend_quest_drop(q0, self.cfg.top_k_blocks)
        elif self.cfg.mode == "quest_plus_dyadic":
            assert self.quest_idx is not None and self.dyadic_kv is not None
            self.quest_idx.append_token_pre_rope(k0, v_raw)
            self.dyadic_kv.append_token_pre_rope(k0, v_raw)
            sel_blk = self.quest_idx.select_blocks(q0, self.cfg.top_k_blocks)
            diag = self.dyadic_kv.attend(
                q0,
                mode="dirichlet_truncated_cumulant",
                compact_positions=self.cfg.compact_positions,
                use_quantized_u=self.cfg.use_quantized_u,
                explicit_sel_blk=sel_blk,
            )
            out = diag.output
        else:
            assert self.dyadic_kv is not None
            self.dyadic_kv.append_token_pre_rope(k0, v_raw)
            bg_mode: BackgroundMode = self.cfg.mode  # type: ignore[assignment]
            diag = self.dyadic_kv.attend(
                q0,
                mode=bg_mode,
                compact_positions=self.cfg.compact_positions,
                use_quantized_u=self.cfg.use_quantized_u,
            )
            out = diag.output

        out_flat = out.reshape(1, 1, self.n_q * self.d_head).to(hidden_states.dtype)
        return orig.o_proj(out_flat), None


class DyadicKVSession:
    """Handle returned by `attach_dyadic_kv_cache` for inspecting sequence length and resetting between prompts."""

    def __init__(self, wrappers: List[_DyadicHFAttentionWrapper]) -> None:
        self.wrappers = wrappers

    def reset(self) -> None:
        for w in self.wrappers:
            w.reset()

    @property
    def seq_len(self) -> int:
        if not self.wrappers:
            return 0
        w0 = self.wrappers[0]
        if w0.dyadic_kv is not None:
            return w0.dyadic_kv.seq_len
        if w0.quest_idx is not None:
            return w0.quest_idx.seq_len
        if w0.stream_kv is not None:
            return w0.stream_kv.seq_len
        return 0


@contextmanager
def attach_dyadic_kv_cache(model: Any, config: Optional[DyadicKVConfig] = None) -> Iterator[DyadicKVSession]:
    """Attach Exact-Partition Dyadic Carry-Tree Pre-RoPE KV to a HuggingFace RoPE CausalLM and restore cleanly on exit."""
    cfg = config or DyadicKVConfig()
    mcfg = model.config
    n_q = int(mcfg.num_attention_heads)
    n_kv = int(mcfg.num_key_value_heads)
    d_head = int(getattr(mcfg, "head_dim", mcfg.hidden_size // n_q))
    rope_theta = float(getattr(mcfg, "rope_theta", 10000.0))
    if hasattr(mcfg, "rope_parameters") and isinstance(mcfg.rope_parameters, dict) and "rope_theta" in mcfg.rope_parameters:
        rope_theta = float(mcfg.rope_parameters["rope_theta"])
    device = next(model.parameters()).device

    orig_attns = []
    wrappers: List[_DyadicHFAttentionWrapper] = []
    for li, layer in enumerate(model.model.layers):
        orig_attns.append(layer.self_attn)
        w = _DyadicHFAttentionWrapper(
            layer.self_attn,
            layer_idx=li,
            n_q=n_q,
            n_kv=n_kv,
            d_head=d_head,
            rope_theta=rope_theta,
            cfg=cfg,
            device=device,
        )
        layer.self_attn = w
        wrappers.append(w)

    try:
        yield DyadicKVSession(wrappers)
    finally:
        for layer, orig in zip(model.model.layers, orig_attns):
            layer.self_attn = orig
