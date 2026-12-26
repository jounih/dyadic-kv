"""Standalone unit tests for dyadic-kv (zero external repo dependencies)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from dyadic_kv import (
    DualLRUCacheController,
    FastDyadicCumulantKV,
    HadamardWelfordDyadicKV,
    QuestPageIndex,
    StreamingLLMCache,
    chan_welford_downdate_torch,
    chan_welford_merge_torch,
    exact_dense_rope_attention_torch,
    make_block_hadamard_orth_torch,
    make_rope_thetas_torch,
)


def test_fast_dyadic_incremental_parity_and_partial_rope() -> None:
    rng = np.random.default_rng(77)
    H_kv, T, d, G = 2, 300, 128, 4
    k0 = torch.from_numpy(rng.normal(0.0, 1.0, size=(H_kv, T, d)).astype(np.float32))
    v = torch.from_numpy(rng.normal(0.0, 1.0, size=(H_kv, T, d)).astype(np.float32))
    q0 = torch.from_numpy(rng.normal(0.0, 1.0, size=(H_kv, G, d)).astype(np.float32))

    kv_full = FastDyadicCumulantKV(H_kv, d, sink_len=4, block_size=16, window_blocks=4, top_k_blocks=4, rot_dim=32)
    kv_full.prefill_pre_rope(k0, v)
    d_full = kv_full.attend(q0, mode="dirichlet_cumulant", compact_positions=True)

    kv_inc = FastDyadicCumulantKV(H_kv, d, sink_len=4, block_size=16, window_blocks=4, top_k_blocks=4, rot_dim=32)
    kv_inc.prefill_pre_rope(k0[:, : T - 20], v[:, : T - 20])
    for step in range(T - 20, T):
        kv_inc.append_token_pre_rope(k0[:, step], v[:, step])
    d_inc = kv_inc.attend(q0, mode="dirichlet_cumulant", compact_positions=True)

    assert d_inc.hot_count + d_inc.retrieved_count + d_inc.background_token_count == T
    assert float((d_full.output - d_inc.output).abs().max().item()) < 1e-5
    assert d_inc.max_compacted_pos < 4 + (4 + 4) * 16


def test_right_truncated_dirichlet_cures_heavy_tail_overshoot() -> None:
    rng = np.random.default_rng(2015)
    T, d, G = 512, 64, 4
    k0 = rng.normal(0.0, 0.3, size=(1, T, d)).astype(np.float32)
    v = rng.normal(0.0, 0.8, size=(1, T, d)).astype(np.float32)
    q0 = np.zeros((1, G, d), dtype=np.float32)
    q0[:, :, d // 2 :] = 1.5
    k0[0, 100:104, d // 2 :] = 1.2
    v[0, 100:104, :] = 5.0
    k0[0, 220:236, d // 2 :] = -18.0
    v[0, 220:236, :] = -6.0

    kv = FastDyadicCumulantKV(1, d, sink_len=4, block_size=16, window_blocks=4, top_k_blocks=4, rope_base=1e6)
    kv.prefill_pre_rope(torch.from_numpy(k0), torch.from_numpy(v))
    ref = exact_dense_rope_attention_torch(torch.from_numpy(q0), torch.from_numpy(k0), torch.from_numpy(v), kv.thetas)
    d_untrunc = kv.attend(torch.from_numpy(q0), mode="dirichlet_cumulant", compact_positions=False)
    d_trunc = kv.attend(torch.from_numpy(q0), mode="dirichlet_truncated_cumulant", compact_positions=False)

    assert d_trunc.hot_count + d_trunc.retrieved_count + d_trunc.background_token_count == T
    assert float(torch.linalg.vector_norm(d_trunc.output - ref).item()) < float(torch.linalg.vector_norm(d_untrunc.output - ref).item())


def test_block_hadamard_orthogonality_and_chan_welford_exactness() -> None:
    for d in (64, 128):
        U = make_block_hadamard_orth_torch(d, block_r=16, seed=2012)
        eye = torch.eye(d, dtype=torch.float32)
        assert float((U.T @ U - eye).abs().max().item()) < 1e-5

    rng = np.random.default_rng(2012)
    X = torch.from_numpy((1000.0 + rng.normal(0.0, 0.5, size=(64, 32))).astype(np.float32))
    A, B = X[:48], X[48:]
    mA, xA = torch.tensor([48.0]), A.mean(0, keepdim=True)
    MA = ((A - xA) ** 2).sum(0, keepdim=True)
    mB, xB = torch.tensor([16.0]), B.mean(0, keepdim=True)
    MB = ((B - xB) ** 2).sum(0, keepdim=True)
    mAB, xAB, MAB = chan_welford_merge_torch(mA, xA, MA, mB, xB, MB)
    mA2, xA2, MA2 = chan_welford_downdate_torch(mAB, xAB, MAB, mB, xB, MB)
    err_M = float((MA2 - MA).abs().max().item())
    naive_M = (X * X).sum(0) - (B * B).sum(0) - 48.0 * (A.mean(0) ** 2)
    naive_err = float((naive_M - MA[0]).abs().max().item())
    assert err_M < 1e-3 and naive_err / max(err_M, 1e-12) > 1000.0


@pytest.mark.parametrize("retrieval_mode", ["q4", "1bit_sign"])
def test_hadamard_welford_incremental_parity(retrieval_mode: str) -> None:
    rng = np.random.default_rng(201208)
    H_kv, T, d, G = 2, 300, 64, 4
    k0 = torch.from_numpy(rng.normal(0.0, 0.4, size=(H_kv, T, d)).astype(np.float32))
    k0[:, :, 0] += 12.0
    k0[:, :, 1] -= 9.5
    v = torch.from_numpy(rng.normal(0.0, 0.8, size=(H_kv, T, d)).astype(np.float32))
    q0 = torch.from_numpy(rng.normal(0.0, 0.7, size=(H_kv, G, d)).astype(np.float32))

    kv_full = HadamardWelfordDyadicKV(H_kv, d, sink_len=4, block_size=16, window_blocks=4, top_k_blocks=4, retrieval_mode=retrieval_mode)  # type: ignore[arg-type]
    kv_full.prefill_pre_rope(k0, v)
    d_full = kv_full.attend(q0, mode="dirichlet_truncated_cumulant", use_quantized_u=False)

    kv_inc = HadamardWelfordDyadicKV(H_kv, d, sink_len=4, block_size=16, window_blocks=4, top_k_blocks=4, retrieval_mode=retrieval_mode)  # type: ignore[arg-type]
    kv_inc.prefill_pre_rope(k0[:, : T - 20], v[:, : T - 20], mu_K_override=kv_full.mu_K)
    for step in range(T - 20, T):
        kv_inc.append_token_pre_rope(k0[:, step], v[:, step])
    d_inc = kv_inc.attend(q0, mode="dirichlet_truncated_cumulant", use_quantized_u=False)

    assert d_inc.hot_count + d_inc.retrieved_count + d_inc.background_token_count == T
    assert float((d_full.output - d_inc.output).abs().max().item()) < 2e-5


def test_dual_lru_and_quest_integration() -> None:
    rng = np.random.default_rng(99)
    ctrl = DualLRUCacheController(4, capacity=16, kappa=2.0, eta=0.35, beta=0.05)
    base = torch.from_numpy(rng.normal(0.0, 1.0, size=(4, 64)).astype(np.float32))
    tail = []
    for step in range(40):
        sel = ctrl.select_and_update(base + 0.6 * torch.from_numpy(rng.normal(0.0, 1.0, size=(4, 64)).astype(np.float32)), 8)
        assert sel.shape == (4, 8)
        if step >= 8:
            tail.append(float(np.mean(ctrl.last_misses)))
    assert float(np.mean(tail)) <= 2.35

    thetas = make_rope_thetas_torch(64, base=1e6, rot_dim=64)
    k0 = torch.from_numpy(rng.normal(0.0, 0.5, size=(2, 256, 64)).astype(np.float32))
    v = torch.from_numpy(rng.normal(0.0, 0.8, size=(2, 256, 64)).astype(np.float32))
    q0 = torch.from_numpy(rng.normal(0.0, 0.7, size=(2, 4, 64)).astype(np.float32))
    sllm = StreamingLLMCache(4, 96, thetas)
    sllm.prefill_pre_rope(k0, v, storage_dtype=torch.float32)
    assert torch.isfinite(sllm.attend(q0)).all()
    quest = QuestPageIndex(4, 16, 4, thetas)
    quest.prefill_pre_rope(k0, v, storage_dtype=torch.float32)
    dyad = HadamardWelfordDyadicKV(2, 64, sink_len=4, block_size=16, window_blocks=4, top_k_blocks=4, rope_base=1e6)
    dyad.prefill_pre_rope(k0, v)
    dg = dyad.attend(q0, mode="dirichlet_truncated_cumulant", explicit_sel_blk=quest.select_blocks(q0, 4))
    assert dg.hot_count + dg.retrieved_count + dg.background_token_count == 256
    assert torch.isfinite(dg.output).all()
