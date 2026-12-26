"""Exact-Partition Dyadic Carry-Tree Pre-RoPE KV Cache with Right-Truncated Dirichlet-Bessel Cumulants."""

from .core import (
    BackgroundMode,
    DualLRUCacheController,
    FastDyadicCumulantKV,
    FastKVDiagnostics,
    HadamardWelfordDyadicKV,
    RetrievalMode,
    apply_rope_torch,
    chan_welford_downdate_torch,
    chan_welford_merge_torch,
    dirichlet_kernels_torch,
    exact_dense_rope_attention_torch,
    log_i0_fast_torch,
    make_block_hadamard_orth_torch,
    make_rope_thetas_torch,
    uniform_quant_dequant_torch,
)
from .hf import (
    DyadicKVConfig,
    DyadicKVSession,
    QuestPageIndex,
    StreamingLLMCache,
    attach_dyadic_kv_cache,
)

__version__ = "1.0.0"

__all__ = [
    "BackgroundMode",
    "DualLRUCacheController",
    "DyadicKVConfig",
    "DyadicKVSession",
    "FastDyadicCumulantKV",
    "FastKVDiagnostics",
    "HadamardWelfordDyadicKV",
    "QuestPageIndex",
    "RetrievalMode",
    "StreamingLLMCache",
    "apply_rope_torch",
    "attach_dyadic_kv_cache",
    "chan_welford_downdate_torch",
    "chan_welford_merge_torch",
    "dirichlet_kernels_torch",
    "exact_dense_rope_attention_torch",
    "log_i0_fast_torch",
    "make_block_hadamard_orth_torch",
    "make_rope_thetas_torch",
    "uniform_quant_dequant_torch",
]
