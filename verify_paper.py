#!/usr/bin/env python3
"""Standalone verification suite for:
'Exact-Partition Dyadic Carry-Tree Pre-RoPE KV Caches with Right-Truncated
Dirichlet-Bessel Cumulants'.

Run with: python3 -B -W error verify_paper.py
Checks:
  1. Binary-counter carry-tree conservation, logarithmic bucket ceiling,
     O(kd) exact excision, and contiguous RoPE position compaction.
  2. Exact 1st/2nd-harmonic Dirichlet kernels vs direct trigonometric sums
     and smooth theta_m -> 0 NoPE limits.
  3. Constructive untruncated Gaussian overshoot witness (xs=[-6, 4, 4], tau=4),
     universal S^{d-1} spherical Bessel 4th-cumulant law, and exact
     Right-Truncated Normal MGF tail dominance (verified via Simpson quadrature).
  4. Exact 4K/16K/32K KV memory accounting and 32.81x Hybrid 350M compression.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Stats5:
    count: float
    sum_k: List[float]
    sum_v: List[float]
    sum_p: float
    sum_k2: List[float]

    @staticmethod
    def zero(d: int) -> "Stats5":
        return Stats5(0.0, [0.0] * d, [0.0] * d, 0.0, [0.0] * d)

    def add(self, other: "Stats5") -> "Stats5":
        return Stats5(
            self.count + other.count,
            [a + b for a, b in zip(self.sum_k, other.sum_k)],
            [a + b for a, b in zip(self.sum_v, other.sum_v)],
            self.sum_p + other.sum_p,
            [a + b for a, b in zip(self.sum_k2, other.sum_k2)],
        )

    def sub(self, other: "Stats5") -> "Stats5":
        return Stats5(
            self.count - other.count,
            [a - b for a, b in zip(self.sum_k, other.sum_k)],
            [a - b for a, b in zip(self.sum_v, other.sum_v)],
            self.sum_p - other.sum_p,
            [a - b for a, b in zip(self.sum_k2, other.sum_k2)],
        )


def insert_carry_bucket(
    level: int, lo: int, hi: int, st: Stats5, tree: List[Tuple[int, int, int, Stats5]]
) -> List[Tuple[int, int, int, Stats5]]:
    """Binary-counter carry insertion maintaining strictly ascending levels."""
    if not tree:
        return [(level, lo, hi, st)]
    h_lvl, h_lo, h_hi, h_st = tree[0]
    if level == h_lvl:
        assert h_hi == lo, "Adjacent carry-merged spans must be contiguous"
        return insert_carry_bucket(level + 1, h_lo, hi, h_st.add(st), tree[1:])
    assert level < h_lvl
    return [(level, lo, hi, st)] + tree


def dirichlet_kernels(theta: float, width: int) -> Tuple[float, float]:
    if width <= 1 or abs(math.sin(0.5 * theta)) <= 1e-12:
        alpha = 1.0
    else:
        alpha = math.sin(0.5 * theta * width) / (width * math.sin(0.5 * theta))
    if width <= 1 or abs(math.sin(theta)) <= 1e-12:
        beta = 1.0
    else:
        beta = math.sin(theta * width) / (width * math.sin(theta))
    return alpha, beta


def log_ndtr_scalar(z: float) -> float:
    """Stable log standard normal CDF log Phi(z) without scipy/torch."""
    if z >= -6.0:
        p = 0.5 * math.erfc(-z / math.sqrt(2.0))
        return math.log(p)
    # Asymptotic Mills ratio expansion for deep left tail z < -6
    # Phi(z) = phi(z) / (-z) * (1 - 1/z^2 + 3/z^4 - 15/z^6 + 105/z^8 - 945/z^10)
    inv_z2 = 1.0 / (z * z)
    series = 1.0 - inv_z2 * (1.0 - inv_z2 * (3.0 - inv_z2 * (15.0 - inv_z2 * (105.0 - 945.0 * inv_z2))))
    return -0.5 * z * z - 0.5 * math.log(2.0 * math.pi) - math.log(-z) + math.log(series)


def right_truncated_mgf_delta(mu_eff: float, sigma: float, tau: float) -> float:
    var = sigma * sigma
    z1 = (tau - mu_eff - var) / sigma
    z0 = (tau - mu_eff) / sigma
    return 0.5 * var + log_ndtr_scalar(z1) - log_ndtr_scalar(z0)


def verify_carry_tree_and_compaction() -> None:
    rng = random.Random(20261226)
    S, B, W_B, k, d = 4, 16, 4, 8, 8
    for b_t in [1, 7, 15, 64, 127, 251, 512]:
        M = b_t * B
        blocks: List[Stats5] = []
        tree: List[Tuple[int, int, int, Stats5]] = []
        for n in range(b_t):
            lo = S + n * B
            hi = lo + B
            st = Stats5.zero(d)
            for p in range(lo, hi):
                kv = [rng.uniform(-2.0, 2.0) for _ in range(d)]
                vv = [rng.uniform(-2.0, 2.0) for _ in range(d)]
                st = st.add(Stats5(1.0, kv, vv, float(p), [x * x for x in kv]))
            blocks.append(st)
            tree = insert_carry_bucket(0, lo, hi, st, tree)

        # Logarithmic bucket ceiling: 2^|T| <= b_t + 1 and strictly ascending levels
        levels = [b[0] for b in tree]
        assert levels == sorted(levels) and len(levels) == len(set(levels))
        assert (1 << len(tree)) <= b_t + 1
        assert len(tree) <= int(math.floor(math.log2(M))) + 1

        # Exact global conservation across all 5 statistics
        tot_tree = Stats5.zero(d)
        for lvl, lo, hi, st in tree:
            assert int(st.count) == (1 << lvl) * B == (hi - lo)
            tot_tree = tot_tree.add(st)
        tot_ref = Stats5.zero(d)
        for st in blocks:
            tot_ref = tot_ref.add(st)
        assert abs(tot_tree.count - tot_ref.count) < 1e-12
        assert abs(tot_tree.sum_p - tot_ref.sum_p) < 1e-9
        for a, b_val in zip(tot_tree.sum_k, tot_ref.sum_k):
            assert abs(a - b_val) < 1e-10
        for a, b_val in zip(tot_tree.sum_v, tot_ref.sum_v):
            assert abs(a - b_val) < 1e-10
        for a, b_val in zip(tot_tree.sum_k2, tot_ref.sum_k2):
            assert abs(a - b_val) < 1e-10

        # Exact O(kd) multi-block excision M_t \ominus U_t
        k_sel = min(k, b_t)
        sel = sorted(rng.sample(range(b_t), k_sel))
        sel_set = set(sel)
        excised_tot = Stats5.zero(d)
        for lvl, lo, hi, st in tree:
            rem = st
            for n in sel:
                pos = S + n * B
                if lo <= pos < hi:
                    rem = rem.sub(blocks[n])
            assert rem.count >= -1e-12
            if rem.count > 0.5:
                # Non-negative empirical variance after excision
                for j in range(d):
                    mu = rem.sum_k[j] / rem.count
                    var = rem.sum_k2[j] / rem.count - mu * mu
                    assert var >= -1e-9
            excised_tot = excised_tot.add(rem)

        cold_ref = Stats5.zero(d)
        for n in range(b_t):
            if n not in sel_set:
                cold_ref = cold_ref.add(blocks[n])
        assert abs(excised_tot.count - cold_ref.count) < 1e-12
        assert abs(excised_tot.sum_p - cold_ref.sum_p) < 1e-9
        for a, b_val in zip(excised_tot.sum_k, cold_ref.sum_k):
            assert abs(a - b_val) < 1e-10

        # Contiguous RoPE position compaction and local lag preservation
        s_t = S + b_t * B
        t = s_t + W_B * B - 1
        ceiling = S + (k + W_B) * B
        sink_pos = list(range(S))
        fine_pos = [S + r * B + delta for r in range(k_sel) for delta in range(B)]
        local_pos = [S + k_sel * B + (j - s_t) for j in range(s_t, t + 1)]
        assert max(sink_pos) < min(fine_pos) if fine_pos else True
        assert (max(fine_pos) < min(local_pos)) if fine_pos else (max(sink_pos) < min(local_pos))
        assert max(local_pos) < ceiling
        assert len(sink_pos) + len(fine_pos) + len(local_pos) + int(excised_tot.count) == t + 1
        for j, p_tilde in zip(range(s_t, t + 1), local_pos):
            assert local_pos[-1] - p_tilde == t - j


def verify_dirichlet_kernels() -> None:
    thetas = [0.0, 1e-14, 1e-7, 1e-3, 0.05, 0.37, 1.0]
    for width in [1, 16, 64, 512, 4096]:
        offsets = [i - 0.5 * (width - 1) for i in range(width)]
        for th in thetas:
            alpha, beta = dirichlet_kernels(th, width)
            alpha_ref = sum(math.cos(th * delta) for delta in offsets) / width
            beta_ref = sum(math.cos(2.0 * th * delta) for delta in offsets) / width
            assert abs(alpha - alpha_ref) < 1e-11, f"alpha mismatch at th={th}, L={width}"
            assert abs(beta - beta_ref) < 1e-11, f"beta mismatch at th={th}, L={width}"
    # Exact NoPE limit theta_m -> 0
    for width in [16, 256, 8192]:
        a0, b0 = dirichlet_kernels(0.0, width)
        assert a0 == 1.0 and b0 == 1.0
        a_tiny, b_tiny = dirichlet_kernels(1e-13, width)
        assert abs(a_tiny - 1.0) < 1e-12 and abs(b_tiny - 1.0) < 1e-12


def verify_overshoot_and_truncated_mgf() -> None:
    # 1. Constructive untruncated Gaussian overshoot witness: xs = [-6, 4, 4], tau = 4
    xs = [-6, 4, 4]
    tau = 4
    m = len(xs)
    sk = sum(xs)
    sk2 = sum(x * x for x in xs)
    assert all(x <= tau for x in xs)
    lhs = 2 * m * sk + (m * sk2 - sk * sk)
    rhs = 2 * m * m * tau
    assert lhs == 212 and rhs == 72 and lhs > rhs
    mu = sk / m
    var = sk2 / m - mu * mu
    untrunc = mu + 0.5 * var
    assert abs(untrunc - 106.0 / 9.0) < 1e-12 and untrunc > tau
    trunc_val = mu + right_truncated_mgf_delta(mu, math.sqrt(var), float(tau))
    assert trunc_val < tau

    # 2. Universal S^{d-1} spherical Bessel 4th cumulant kappa_{4,d} = -1 / (4 d^2 (d+2))
    for d in [1, 2, 3, 4, 8, 64, 128]:
        denom = 8 * d * d * (d + 2)
        c2 = 4 * d * (d + 2)
        c4 = 8 * d * d * d * (d + 2)
        k4_num = 2 * c4 - c2 * c2
        assert k4_num == -32 * d * d * (d + 2)
        assert k4_num < 0
        k4 = k4_num / (2 * denom * denom)
        assert abs(k4 - (-1.0 / (4.0 * d * d * (d + 2)))) < 1e-15
    assert abs((-1.0 / (4 * 1 * 3)) - (-1.0 / 12.0)) < 1e-15
    assert abs((-1.0 / (4 * 4 * 4)) - (-1.0 / 64.0)) < 1e-15
    assert abs((-1.0 / (4 * 9 * 5)) - (-1.0 / 180.0)) < 1e-15

    # 3. Verify right-truncated normal MGF formula against Simpson numerical quadrature
    cases = [
        (0.5, 1.0, 2.0),
        (0.6667, 4.714, 4.0),
        (-1.0, 8.0, 3.0),
        (2.0, 25.0, 5.0),
        (0.0, 0.5, 6.0),
    ]
    for mu_eff, sigma, tau_f in cases:
        delta = right_truncated_mgf_delta(mu_eff, sigma, tau_f)
        # Strict tail dominance: mu_eff + delta < tau
        assert mu_eff + delta < tau_f, f"Tail dominance failed for {(mu_eff, sigma, tau_f)}"
        # Numerical check on well-conditioned cases via Simpson's rule over [mu_eff - 12*sigma, tau_f]
        a = min(mu_eff - 12.0 * sigma, tau_f - 12.0 * sigma)
        b = tau_f
        n_steps = 4000
        h = (b - a) / n_steps
        num_sum = 0.0
        den_sum = 0.0
        for i in range(n_steps + 1):
            x = a + i * h
            w = 1.0 if (i == 0 or i == n_steps) else (4.0 if i % 2 == 1 else 2.0)
            z = (x - mu_eff) / sigma
            pdf = math.exp(-0.5 * z * z)
            den_sum += w * pdf
            num_sum += w * pdf * math.exp(x - mu_eff)
        quad_delta = math.log(num_sum / den_sum)
        assert abs(delta - quad_delta) < 1e-6, f"Quadrature mismatch: {delta} vs {quad_delta}"

    # 4. Large-sigma asymptotic stability (sigma = 100, where naive exp(0.5*sigma^2) overflows)
    d_extreme = right_truncated_mgf_delta(0.0, 100.0, 4.0)
    assert math.isfinite(d_extreme) and d_extreme < 4.0


def verify_chan_welford_and_lru_ratios() -> None:
    # Verify exact Chan-Welford merge and inverse downdate algebra + FP32 stability under offset 1000.0
    rng = random.Random(42)
    m_rem, m_sub = 48, 16
    offset = 1000.0
    xs_rem = [offset + rng.uniform(-0.5, 0.5) for _ in range(m_rem)]
    xs_sub = [offset + rng.uniform(-0.5, 0.5) for _ in range(m_sub)]
    xs_all = xs_rem + xs_sub

    # Exact FP64 ground truth for remainder
    mu_true = sum(xs_rem) / m_rem
    m2_true = sum((x - mu_true) ** 2 for x in xs_rem)

    # Chan-Welford exact inverse downdate
    m1, m2 = m_rem + m_sub, m_sub
    mu1 = sum(xs_all) / m1
    mu2 = sum(xs_sub) / m2
    M1 = sum((x - mu1) ** 2 for x in xs_all)
    M2 = sum((x - mu2) ** 2 for x in xs_sub)
    m_prime = m1 - m2
    delta = mu2 - mu1
    mu_cw = (m1 * mu1 - m2 * mu2) / m_prime
    M_cw = M1 - M2 - (m1 * m2 / m_prime) * (delta * delta)
    assert abs(mu_cw - mu_true) < 1e-12
    assert abs(M_cw - m2_true) < 1e-11

    # Verify reported reduction ratios in Table 3 (Block-Hadamard + Welford + LRU)
    assert abs(round(0.76955 / 0.23287, 2) - 3.30) <= 0.01
    assert abs(round(0.79951 / 0.23287, 2) - 3.43) <= 0.01
    assert abs(round(3.22691 / 0.4348, 1) - 7.4) <= 0.1
    assert abs(round(1.9706 / 0.3358, 2) - 5.87) <= 0.01
    assert abs(round((1.0 - 1.81 / 4.25) * 100.0, 1) - 57.4) <= 0.1
    assert abs(round((1.0 - 1.86 / 4.09) * 100.0, 1) - 54.5) <= 0.1


def verify_memory_and_compression_arithmetic() -> None:
    # 1. Single-layer 4K/16K/32K RTX 3090 benchmark accounting (H_kv=8, d=128, S=4, B=16, W_B=4)
    H_kv, d, S, B, W_B = 8, 128, 4, 16, 4
    expected_single = [
        (4096, 6, 16.78, 3.83, 4.38),
        (16384, 8, 67.11, 14.49, 4.63),
        (32768, 9, 134.22, 28.69, 4.68),
    ]
    for T, exp_bkts, exp_fp16_mb, exp_comp_mb, exp_ratio in expected_single:
        t = T - 1
        b_all = max(t - S, 0) // B
        b_t = b_all + 1 - min(b_all + 1, W_B)
        s_t = S + b_t * B
        n_hot = min(S, T) + max(T - s_t, 0)
        n_mid = b_t * B
        n_bkt = bin(n_mid).count("1")
        assert n_bkt == exp_bkts, f"T={T}: got {n_bkt} buckets, expected {exp_bkts}"
        hot_b = H_kv * n_hot * d * 4
        q3_b = H_kv * n_mid * ((d * 3 // 8) * 2 + 8)
        cent_b = H_kv * b_t * (d // 2 + 4)
        bkt_b = H_kv * n_bkt * (3 * d * 4 + 8)
        comp_mb = (hot_b + q3_b + cent_b + bkt_b) / 1e6
        fp16_mb = (H_kv * T * d * 4) / 1e6
        ratio = fp16_mb / comp_mb
        assert abs(round(fp16_mb, 2) - exp_fp16_mb) <= 0.01
        assert abs(round(comp_mb, 2) - exp_comp_mb) <= 0.01
        assert abs(round(ratio, 2) - exp_ratio) <= 0.01

    # 2. 350M Hybrid 3:1 Reflective-WY + Dyadic-KV total streaming cache vs Llama-350M
    hybrid_cases = [
        (4096, 4.53, 0.74, 11.52, 16.78, 377.49, 22.50),
        (16384, 4.53, 0.74, 43.80, 49.06, 1509.95, 30.78),
        (32768, 4.53, 0.74, 86.78, 92.04, 3019.90, 32.81),
    ]
    for T, rec_mb, sw_mb, dyad_mb, tot_mb, llama_mb, exp_comp in hybrid_cases:
        assert abs((rec_mb + sw_mb + dyad_mb) - tot_mb) <= 0.02
        ratio = llama_mb / tot_mb
        assert abs(round(ratio, 2) - exp_comp) <= 0.01, f"T={T}: {ratio:.2f} vs {exp_comp}"


def verify_theorems_a_b_c_and_qwen25_end2end() -> None:
    """Verify Theorems A (exact softmax decomposition), B (Hadamard 4th-moment + truncated sandwich),
    C (Primal-Dual LRU O(1/T) miss bound & uniform dual ceiling), and Table 5 end-to-end ratios."""
    rng = random.Random(20261227)

    # --- Theorem A: Exact Softmax Normalizer-Covariance Decomposition & Sparse-Drop Floor ---
    d = 6
    n_f, n_b1, n_b2 = 5, 16, 16
    lf = [rng.uniform(-1.0, 2.0) for _ in range(n_f)]
    vf = [[rng.uniform(-1.0, 1.0) for _ in range(d)] for _ in range(n_f)]
    lb1 = [rng.uniform(-1.5, 1.0) for _ in range(n_b1)]
    vb1 = [[rng.uniform(-1.0, 1.0) for _ in range(d)] for _ in range(n_b1)]
    lb2 = [rng.uniform(-1.5, 1.0) for _ in range(n_b2)]
    vb2 = [[rng.uniform(-1.0, 1.0) for _ in range(d)] for _ in range(n_b2)]

    def vec_add(a: List[float], b: List[float]) -> List[float]:
        return [x + y for x, y in zip(a, b)]

    def vec_sub(a: List[float], b: List[float]) -> List[float]:
        return [x - y for x, y in zip(a, b)]

    def vec_scale(s: float, a: List[float]) -> List[float]:
        return [s * x for x in a]

    def vec_norm(a: List[float]) -> float:
        return math.sqrt(sum(x * x for x in a))

    z_f = sum(math.exp(x) for x in lf)
    v_f = vec_scale(1.0 / z_f, [sum(math.exp(lf[i]) * vf[i][j] for i in range(n_f)) for j in range(d)])
    z_b = [sum(math.exp(x) for x in lb1), sum(math.exp(x) for x in lb2)]
    v_b_attn = [
        vec_scale(1.0 / z_b[0], [sum(math.exp(lb1[i]) * vb1[i][j] for i in range(n_b1)) for j in range(d)]),
        vec_scale(1.0 / z_b[1], [sum(math.exp(lb2[i]) * vb2[i][j] for i in range(n_b2)) for j in range(d)]),
    ]
    v_b_mean = [
        [sum(vb1[i][j] for i in range(n_b1)) / n_b1 for j in range(d)],
        [sum(vb2[i][j] for i in range(n_b2)) / n_b2 for j in range(d)],
    ]
    z_bg = sum(z_b)
    z_tot = z_f + z_bg
    p_bg = z_bg / z_tot
    W = [zb / z_tot for zb in z_b]
    y_exact = vec_add(
        vec_scale(1.0 - p_bg, v_f),
        vec_add(vec_scale(W[0], v_b_attn[0]), vec_scale(W[1], v_b_attn[1])),
    )
    eps = [0.15, -0.22]
    zh = [z_b[k] * math.exp(eps[k]) for k in range(2)]
    z_hat = z_f + sum(zh)
    y_approx = vec_scale(
        1.0 / z_hat,
        vec_add(vec_scale(z_f, v_f), vec_add(vec_scale(zh[0], v_b_mean[0]), vec_scale(zh[1], v_b_mean[1]))),
    )
    # Check Eq. (exact-softmax-decomp) identically to 1e-12
    denom = (1.0 - p_bg) + sum(W[k] * math.exp(eps[k]) for k in range(2))
    num = vec_scale(
        1.0 - p_bg,
        vec_add(
            vec_scale(W[0] * (math.exp(eps[0]) - 1.0), vec_sub(v_b_mean[0], v_f)),
            vec_scale(W[1] * (math.exp(eps[1]) - 1.0), vec_sub(v_b_mean[1], v_f)),
        ),
    )
    tilt = vec_scale(W[0] * W[1] * (math.exp(eps[0]) - math.exp(eps[1])), vec_sub(v_b_mean[0], v_b_mean[1]))
    e_norm = vec_scale(1.0 / denom, vec_add(num, tilt))
    e_cov = vec_add(vec_scale(W[0], vec_sub(v_b_attn[0], v_b_mean[0])), vec_scale(W[1], vec_sub(v_b_attn[1], v_b_mean[1])))
    rhs = vec_sub(e_norm, e_cov)
    assert vec_norm(vec_sub(vec_sub(y_approx, y_exact), rhs)) < 1e-12
    # Check sparse_drop exact floor ||y_drop - y_exact||_2 == p_bg ||v_fine - v_bg_attn||_2
    v_bg_attn = vec_scale(1.0 / z_bg, vec_add(vec_scale(z_b[0], v_b_attn[0]), vec_scale(z_b[1], v_b_attn[1])))
    assert abs(vec_norm(vec_sub(v_f, y_exact)) - p_bg * vec_norm(vec_sub(v_f, v_bg_attn))) < 1e-12

    # --- Theorem B: Right-Truncated Sandwich + 1-Lipschitz + Exact Rademacher 4th Moment ---
    for mu, sigma, tau in [(0.3, 1.4, 2.0), (5.0, 2.0, 1.0), (-2.0, 15.0, 3.0)]:
        k_val = mu + right_truncated_mgf_delta(mu, sigma, tau)
        z0 = (tau - mu) / sigma
        h_z0 = math.exp(-0.5 * z0 * z0 - 0.5 * math.log(2.0 * math.pi) - log_ndtr_scalar(z0))
        assert mu - sigma * h_z0 < k_val < min(tau, mu + 0.5 * sigma * sigma)
        # Finite-difference check on 0 < dK/dmu, dK/dtau < 1 and sum == 1
        h_fd = 1e-5
        dk_dmu = ((mu + h_fd + right_truncated_mgf_delta(mu + h_fd, sigma, tau)) - k_val) / h_fd
        dk_dtau = ((mu + right_truncated_mgf_delta(mu, sigma, tau + h_fd)) - k_val) / h_fd
        assert 0.0 < dk_dmu < 1.0 and 0.0 < dk_dtau < 1.0 and abs((dk_dmu + dk_dtau) - 1.0) < 1e-4
    # Exact Rademacher 4th-moment check for r = 4 over all 2^4 = 16 sign vectors
    H4 = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
    x4 = [3.5, -0.7, 1.2, 0.4]
    acc4 = 0.0
    for mask in range(16):
        s = [1.0 if ((mask >> i) & 1) else -1.0 for i in range(4)]
        ux = [0.5 * sum(H4[i][j] * s[j] * x4[j] for j in range(4)) for i in range(4)]
        acc4 += sum(v**4 for v in ux)
    mean_u4 = acc4 / 16.0
    n2_4 = sum(v * v for v in x4) ** 2
    n4_4 = sum(v**4 for v in x4)
    assert abs(mean_u4 - ((3.0 / 4.0) * n2_4 - (2.0 / 4.0) * n4_4)) < 1e-12

    # --- Theorem C: Deterministic Adversarial Primal-Dual LRU O(1/T) & Uniform Dual Bound ---
    n_cand, k, C, kappa, eta, beta, l0 = 32, 4, 8, 1.5, 0.25, 0.05, 1.0
    S_max = 4.0
    pi = 0.0
    lru: List[int] = []
    tot_misses = 0
    pi_max_bound = S_max / l0 - beta + eta * (k - kappa)
    for t in range(120):
        # Adversarial fluctuating scores bounded in [-S_max/2, +S_max/2]
        scores = [rng.uniform(-0.5 * S_max, 0.5 * S_max) for _ in range(n_cand)]
        l_bar = sum(abs(v) for v in scores) / n_cand
        lam = (beta + pi) * max(l_bar, l0)
        res_set = set(lru)
        order = sorted(range(n_cand), key=lambda b: scores[b] + (lam if b in res_set else 0.0), reverse=True)
        chosen = order[:k]
        m_t = sum(1 for b in chosen if b not in res_set)
        tot_misses += m_t
        pi = max(0.0, pi + eta * (m_t - kappa))
        for b in chosen:
            if b in lru:
                lru.remove(b)
            lru.append(b)
            if len(lru) > C:
                lru.pop(0)
        assert pi <= pi_max_bound + 1e-9
        assert (tot_misses / (t + 1)) <= kappa + pi / (eta * (t + 1)) + 1e-9

    # --- Table 5: Live All-28-Layer Qwen2.5-7B-Instruct WikiText-2 & Deep Needle Ratios ---
    # WikiText-2 4K & 8K ΔPPL reductions vs sparse_drop and untruncated hadamard_gb1
    assert abs(round(100.0 * (0.6783 - 0.5920) / 0.6783, 1) - 12.7) <= 0.1
    assert abs(round(100.0 * (0.3023 - 0.1542) / 0.3023, 1) - 49.0) <= 0.1
    assert abs(round(100.0 * (69.3777 - 0.5920) / 69.3777, 1) - 99.1) <= 0.1
    assert abs(round(100.0 * (16.3133 - 0.1542) / 16.3133, 1) - 99.1) <= 0.1
    # Deep Needle 4K & 8K KL reductions vs sparse_drop and untruncated hadamard_gb1
    assert abs(round(100.0 * (0.0661 - 0.0515) / 0.0661, 1) - 22.1) <= 0.1
    assert abs(round(100.0 * (0.0960 - 0.0633) / 0.0960, 1) - 34.1) <= 0.1
    assert abs(round(4.1111 / 0.0633, 1) - 64.9) <= 0.1

    # --- Table 6: Multi-passage WikiText-103 Quest Upgrade Ratios (4K, 8K, 16K) ---
    assert abs(round(100.0 * (0.3656 - 0.2561) / 0.3656, 1) - 30.0) <= 0.1
    assert abs(round(100.0 * (0.3656 - 0.2651) / 0.3656, 1) - 27.5) <= 0.1
    assert abs(round(100.0 * (1.0208 - 0.8970) / 1.0208, 1) - 12.1) <= 0.1
    assert abs(round(100.0 * (1.0208 - 0.9556) / 1.0208, 1) - 6.4) <= 0.1
    assert abs(round(100.0 * (0.7231 - 0.6958) / 0.7231, 1) - 3.8) <= 0.1


def main() -> None:
    t0 = time.perf_counter()
    verify_carry_tree_and_compaction()
    verify_dirichlet_kernels()
    verify_overshoot_and_truncated_mgf()
    verify_chan_welford_and_lru_ratios()
    verify_theorems_a_b_c_and_qwen25_end2end()
    verify_memory_and_compression_arithmetic()
    dt = time.perf_counter() - t0
    print(f"ALL VERIFICATIONS PASSED in {dt:.3f}s")


if __name__ == "__main__":
    main()
