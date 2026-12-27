[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25670150.svg)](https://doi.org/10.5281/zenodo.25670150)

# `dyadic-kv` — Exact-Partition Dyadic Carry-Tree Pre-RoPE KV Caches

Standalone PyTorch / HuggingFace implementation, verification suite, and **98 zero-Mathlib Lean 4.37.1 machine-checked proofs** accompanying:

> **Exact-Partition Dyadic Carry-Tree Pre-RoPE KV Caches with Right-Truncated Dirichlet–Bessel Cumulants**
> Jouni Helminen (December 26, 2026) — [Paper PDF (`exact_partition_dyadic_dirichlet_kv.pdf`)](paper/exact_partition_dyadic_dirichlet_kv.pdf)

---

## Core Idea

Block-sparse KV caches (e.g., Quest, InfiniGen, QSA) discard unselected middle tokens ($Z_{\mathrm{cold}} \equiv 0$), creating an unavoidable $\Omega(p_{\mathrm{bg}})$ normalizer bias floor. Naive Gaussian cumulant approximations ($+\frac{1}{2}\sigma^2$) over-correct and catastrophically blow up live 28-layer LLM perplexity (`44–283` PPL) on heavy-tailed layers.

`dyadic-kv` accounts for **every token in $[0, t]$ exactly once** using at most $\lfloor \log_2 \max(M, 1) \rfloor + 1$ additive carry-tree buckets ($\le 9$ buckets at 32K) with:
1. **Exact $O(kd)$ Chan–Welford excision** ($M_t \ominus U_t$, $46{,}494\times$ higher FP32 stability than raw $\sum k^2$).
2. **Block-Hadamard pre-rotation + $\mu_K$ centering** ($1/r$ deterministic spike flattening before Q5/Q4 storage).
3. **Zero-hyperparameter Right-Truncated Normal MGF** anchored at the Top-$k$ excision boundary $\tau$ + Dirichlet rotary kernels $\alpha_m(L), \beta_m(L)$.
4. **Deterministic Primal-Dual LRU cache-miss controller** guaranteeing $\frac{1}{T}\sum m_t \le \kappa + O(1/T)$ under arbitrary adversarial score streams.

## 3-Line HuggingFace Quickstart

```python
from dyadic_kv import DyadicKVConfig, attach_dyadic_kv_cache

with attach_dyadic_kv_cache(model, DyadicKVConfig(block_size=16, top_k_blocks=8)):
    out = model.generate(**inputs, max_new_tokens=128)
```

## Headline Results

| Benchmark | Result |
|---|---|
| **Live 42-layer `Google Gemma-4-E4B` (`7` global `hd=512`, `75%` NoPE, `4K–16K`)** | **`Quest+RTrunc` (zero hyperparams):** cures untruncated overshoot (`+0.054 → -0.003` $\Delta$PPL at 4K, `4/4` non-trivial wins, `3.35×` closer to dense); at **`16K` (`3.28%` global KV, 10 buckets)** sweeps Quest **`5/5` KL (`0.2121` vs `0.2183`)** and **`4/5` PPL**, with **`25/25` (100%)** multi-depth NIH (`10%–90%`, vs `0/25` StreamingLLM) |
| **Live 10-layer `Qwen4-35B-A3B` (248K vocab, Apple Silicon MLX)** | **24/24** head wins; **-62.3% to -69.8%** live $\Delta\text{PPL}$ at `3.3%` middle KV (`17.9 tok/s`), beating `2×`-budget sparse drop |
| **Live 28-layer `Qwen2.5-7B-Instruct` WikiText-103 (15 passages, 4K–16K)** | Drop-in upgrade to **Quest**: **-30.0% $\Delta\text{PPL}$ at 4K (5/5 wins)**, **-12.1% at 8K**, **-3.8% (4/5 KL wins) at 16K**; rescues untruncated blowup (`44–178 → 5.2–6.5`) |
| **Live 28-layer `Qwen2.5-7B-Instruct` 15-Depth Needles (20%–80%, 4K–16K)** | **`Quest + Dyadic` 15/15 (100%) exact recall** vs. Quest `14/15`, `sparse_drop` `13/15`, StreamingLLM `0/15`, untruncated `0/15` |
| **RTX 3090 32K CUDAGraph Kernel (`0.39%` KV, 9 buckets)** | **`5.71×` faster decode than dense** (`0.589 ms` vs. `3.368 ms`), `4.68×` KV compression, `32×–54×` lower error |
| **350M Hybrid 3:1 Reflective-WY + Dyadic-KV at 32K** | **`32.81×` smaller total streaming cache** (`92.04 MB` vs. `3.02 GB` FP16 Llama-350M) |
| **Machine-Checked Zero-Mathlib Lean 4.37.1 Formalization** | **98 verified declarations** (`import Init` only, `leanchecker --fresh` clean, zero `sorry`, zero custom axioms) |

## Reproducibility & Formal Verification

```bash
pip install -e .
pytest -q -W error tests/test_dyadic_kv.py
python3 -B -W error verify_paper.py
lean lean/ExactPartitionLieCumulant2015.lean
lean lean/HadamardWelfordDualLRU2012.lean
shasum -a 256 -c SHA256SUMS.txt
```
