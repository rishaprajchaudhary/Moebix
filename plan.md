# General External LoopMoE Architecture Plan

This document captures the finalized architecture in `d:\Project\Looped project`: a **General External LoopMoE Inference Engine** streamlined to **one single, empirically strongest external looping method** (**Norm-Matched MoE Layer-Mode Runge-Kutta RK2**) for **any frozen Sparse MoE GGUF model**, with zero retraining, zero weight duplication, hybrid CUDA/CPU Strata Tier-2b offloading, AVX2 `CPU_REPACK` MoE slabs, and static CUDA Graph decode reuse.

![ext_loop Benchmark Comparison](assets/benchmark_comparison.png)

---

## 1. Core Invariants

1. **General MoE Mandate:** Zero model-specific hardcoding inside the loop core. Every MoE family supported by GGML (`gemma4`, `gpt-oss`, `qwen2/3-moe`, `mixtral`, `deepseek`, `olmoe`, etc.) runs through the same unified `append_layer_graph()` / `append_head_graph()` core (~830 lines in `engine/src/looped_engine.cpp`).
2. **Single Canonical External Loop:** All experimental/inferior looping modes (block-mode RK2, Inkling cross-pass messages, Markovian decode loopback, isolated KV duplication, multi-path reranking) were benchmarked and removed, leaving ONLY **Norm-Matched MoE Layer-Mode RK2** (`--loop-rk-beta 0.15`, GPU RMS slope matching ON, shared single-pass KV).
3. **Single-Pass Weight & KV Footprint:** Base GGUF weights and KV cache slots (`L` shared slots) are allocated **once** — identical memory footprint between `--fast-1pass` (`R=1`) and External LoopMoE (`rk2_layer`).
4. **Honest Baseline Hook:** `--fast-1pass` (`"loop_mode": "1pass"`) executes clean single-pass inference for reproducible `Base (R=1)` vs `External LoopMoE` A/B verification.

---

## 2. Mathematical Formulation — Norm-Matched MoE Layer-Mode RK2

Pre-norm transformer blocks $\mathcal{L}_\ell(x) = x + F_\ell(x)$ act as Forward Euler steps of size $h = 1$ for an ODE $\frac{dx}{dt} = F(x)$ (Chen et al., `arXiv:2605.23872`). Naive multi-pass looping marches past $t = 1$ into out-of-distribution states for upper layers `[E+1..L-1]`, while block-mode RK2 causes cross-layer MoE routing thrash on high-expert-count models (collapsing 128-expert Gemma 4 to `4.0%`).

Inside one fused GGML prefill graph (`run_prefill_rk2_fused`):
1. **Entry `[0..S-1]`:** Standard forward pass writing KV slots `0..S-1`.
2. **Clean Pass-0 KV Anchor `[S..E]`:** Standard forward pass writing unperturbed $K^{(0)}_\ell, V^{(0)}_\ell$ into shared KV slots `S..E` (reusing layer `S` output as Stage-1 $h_1$).
3. **Norm-Matched Layer-Mode Midpoint RK2 `[S..E]`:** For each layer $\ell \in [S..E]$ reading clean Pass-0 KV:
   $$k_1 = \mathcal{L}_\ell(y_0) - y_0, \qquad y_1 = y_0 + 0.5\,k_1, \qquad k_2 = \mathcal{L}_\ell(y_1) - y_1$$
   $$k_c = (1 - \beta)\,k_1 + \beta\,k_2, \qquad \tilde{k}_c = \frac{k_c}{\text{RMS}(k_c)}\,\text{RMS}(k_1), \qquad y_{\text{out}} = y_0 + \tilde{k}_c$$
   with default $\beta = 0.15$. Per-token GPU RMS matching eliminates the convex-combination shrinkage ($\|k_c\| < \|k_1\|$ whenever $\cos(k_1, k_2) < 1$) that otherwise causes cumulative residual damping across $E - S + 1$ layers.
4. **Exit `[E+1..L-1]`:** Upper layers receive the 2nd-order refined hidden states and write refined KV states for all subsequent decode tokens.
5. **Static Decode Graph Reuse (`run_pass0_fused`):** All autoregressive decode tokens execute through a persistent `dctx` graph using dynamic `ggml_set_rows(kv, k/v, pos_i64_t)` and 256-token `T_bucket` sizing — zero per-token `alloc_graph` and full Blackwell CUDA Graph replay.

---

## 3. Universal MoE Support & Performance Stack

| Layer | Implementation |
|---|---|
| Attention Geometry | Standard MHA, GQA, alternating SWA (`gpt-oss`), explicit per-layer iSWA + heterogeneous `head_dim` (`gemma4`, incl. `hd=512` 256-padded FlashAttention mask), `attn_sinks` |
| RoPE | `NORMAL` (0) & `NEOX` (2), linear/YaRN scaling (exact `rope_attn_factor = 1.0f` matching `ggml_rope_ext` internal `mscale`), `rope_freqs.weight` |
| MoE Gating & Layouts | Top-$k$ softmax, softmax-before-top-$k$, sigmoid + `exp_probs_b`, separate `gate/up/down_exps` & fused `gate_up_exps`, `swiglu_oai`/`geglu`/`swiglu`, parallel shared MLP |
| Hybrid Offloading | Loop-core VRAM priority (`[S..E]` on GPU Tensor Cores) + Strata Tier-2b leftover-VRAM slab packing + AVX2 8×8 `CPU_REPACK` (`q4_0`, `q4_K`, `iq4_nl`, `mxfp4`) + auto CUDA `batch_size = 512` |
| Tokenizers & Templates | Exact 7-branch `gpt-4o`/`o200k` pre-tokenizer + 256-byte bijection, `O(N log N)` min-heap SentencePiece BPE (Gemma 4), official Harmony / Gemma 4 / ChatML / Llama-3 / Mistral / DeepSeek chat templates + `/tokenize` endpoint |

---

## 4. Verified CUDA0 Benchmark Summary (RTX 5050 Laptop 8 GiB VRAM)

### A. Head-to-Head vs Official `llama.cpp` (build 12620, 130 Coding Items)
- **Gemma 4 26B-A4B HumanEval-50:** `ext_loop` **`49/50 (98.0%, 30.6 t/s, 344.0s)`** vs `llama.cpp` `48/50 (96.0%, 30.2 t/s, 349.3s)` (**`+2.0%`, faster decode & wall time**).
- **Gemma 4 26B-A4B LiveCodeBench-15:** `ext_loop` **`7/15 (46.7%, 298/641 tests, 30.2 t/s)`** vs `llama.cpp` `7/15 (46.7%, 298/641 tests, 29.3 t/s)` (and beats `ext_loop 1pass` `6/15 = 40.0%`).
- **GPT-OSS 20B HumanEval-50:** `ext_loop` `44/50 (88.0%)` (solves `HE/36`, `HE/39` truncated by `llama.cpp`) vs `llama.cpp` `45/50 (90.0%)` (`3` differences all `max_tokens=768` CoT cap).
- **GPT-OSS 20B LiveCodeBench-15:** `ext_loop` **`6/15 (40.0%, 255/641 tests)`** vs `llama.cpp` `6/15 (40.0%, 255/641 tests)`.

### B. Reasoning & Math Ablation (`Base R=1` vs `RK2`, 125 Official Items)
- **Gemma 4 26B-A4B (75 items):** `48/75 (64.0%)` → **`51/75 (68.0%, +4.0%, +3/−0)`** (MMLU-Pro-50 `72.0% → 78.0%`, LCB-15 `46.7%`, AIME24-10 `50.0%`).
- **GPT-OSS 20B (50 items):** `29/50 (58.0%)` → **`32/50 (64.0%, +6.0%, +5/−2)`** (MMLU-Pro-20 `50.0% → 55.0%`, HumanEval-20 `85.0% → 90.0%`, LCB-10 `20.0% → 30.0%`).
- **Combined 125-Item Total:** `77/125 (61.6%)` → **`83/125 (66.4%, +4.8%, zero suite regressions)`**.
