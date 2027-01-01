# Moebix (`ext_loop`): Training-Free External Recurrence and Thinking-Budget Execution for Frozen Sparse Mixture-of-Experts on Consumer GPUs

**Author:** Rishap Raj Chaudhary
**Repository:** [https://github.com/rishaprajchaudhary/Moebix](https://github.com/rishaprajchaudhary/Moebix)
**Technical White Paper — Version `v3.1`**
**License:** GNU General Public License v3.0 (`GPL-3.0-or-later`)
**Hardware Target:** Single Consumer `8 GiB` VRAM GPU (Evaluated on NVIDIA RTX 5050 Laptop `8 GiB` VRAM, `24 GiB` Host RAM)

---

## Abstract

Looped Mixture-of-Experts (MoE) architectures demonstrate that applying depth recurrence to sparse expert layers yields substantially larger capacity gains than looping dense transformers, because sparse routers can compose distinct expert pathways across passes without duplicating parameter memory. However, existing Looped-MoE systems require expensive end-to-end pretraining from scratch, while existing local MoE inference engines (such as `llama.cpp`, Colibrì, and Strata) execute strictly single-pass (`R=1`) inference and leave reasoning-model token budgets unmanaged on memory-constrained consumer hardware.

We present **`ext_loop` (`v3.1`)**, a zero-Python C++20/CUDA inference runtime purpose-built for **frozen Sparse MoE and Hybrid SSM-MoE GGUF models** (`n_expert > 0`, zero retraining, zero weight duplication). `ext_loop` combines four general, model-agnostic engine mechanisms: (1) **Middle-Core Norm-Matched Layer-Mode Midpoint RK2 (`R=2`)** executed inside a single fused GGML prefill graph with clean Pass-0 KV anchoring; (2) a **UTF-8-Safe Model-Agnostic GGUF Thinking-Budget Auto-Close FSM** that detects reasoning channel tags purely from embedded GGUF chat templates; (3) a **consumer-GPU fused MoE stack** featuring early-expanded `ggml_argsort_top_k` (`topk_moe_cuda` warp fusion), loop-core VRAM priority, AVX2 `CPU_REPACK`, and static CUDA Graph decode; and (4) optional **`0 ms`-prefill KV/SSM-shared confidence-gated verification** (`SC`, Derivation-Aware `SC_JUDGE`, and Sample-Trace `Refine`).

Across **282 fresh strictly 1-try (`pass@1`, `0` retries)** evaluations head-to-head against untouched official `llama-server.exe` on **Gemma 4 26B-A4B** and **GPT-OSS 20B**, `ext_loop v3.1` doubles High-Reasoning accuracy from **`35.3%` to `70.5%` (`+35.3%`)** while running **`9%` faster overall (`0.91×` wall time; `0.76×` on GPT-OSS)** and eliminating mid-thought empty cutoffs (`60.3% → 0.0%`). On strictly zero-truncation slices (`0%` empty cutoffs on both engines), pure frozen-weight RK2 looping alone yields a reproducible **`+1.6%` to `+6.1%`** lift (`+6.1%` on 10-option `MMLU-Pro` for both models; `+4.8%` on the High-Reasoning non-empty subset, `88.7% → 93.5%`). With adaptive multi-branch enabled across **3 distinct MoE architectures** (adding Hybrid Mamba-2 SSM+MoE **Nemotron-3 30B-A3B**), `ext_loop` reaches **`74.4%`** on Gemma 4 & GPT-OSS High Reasoning, **`48.9%`** on `AIME 2026 I` (`+37.8%` vs `llama.cpp`, `91.7%` on #1–#8), and **`75.7%`** (`+6.3%` ALL-5; `+9.8%` HARD-3) across `399` Non-Reasoning items. We also report negative ablations (sequential carry degradation and mixed selective decode RK2) and discuss the physical limits of frozen-weight recurrence alongside our Phase-2 External Loop Adapter (`ELA`) roadmap.

---

## 1. Motivation and Problem Statement

Local open-weight inference on consumer `8 GiB` GPUs faces two distinct walls:

1. **The Memory / Capacity Wall:** Addressed by expert-streaming engines (e.g., Colibrì, Strata) that tier `100B–600B` MoE weights across VRAM, host RAM, and NVMe to make huge models runnable in a single pass (`R=1`).
2. **The Single-Pass Consumer Reasoning Wall:** Fast `20B–30B` Sparse MoEs (`Gemma 4 26B-A4B`, `GPT-OSS 20B`, `Nemotron-3 30B-A3B`) already decode at `26–42 tok/s` on an `8 GiB` laptop GPU, yet stock single-pass runtimes leave significant reasoning accuracy unrealized:
   - Single-pass execution applies fixed depth (`R=1`) to both trivial prompts and multi-step Olympiad/PhD problems.
   - Under practical `8 GiB` context windows (`ctx = 8192`, `3.5K–5K` output tokens), stock `llama-server.exe --reasoning on` defaults to unbounded `--reasoning-budget -1`, causing **`60.3%` of fresh High-Reasoning prompts** (`94/156`) to exhaust their token cap mid-thought and emit empty answers.

`ext_loop` targets this second wall directly: **extracting maximum reasoning accuracy and throughput from fast `20B–30B` frozen Sparse MoEs on consumer `8 GiB` VRAM without retraining and without duplicating model weights.**

### Theoretical Grounding: Why Sparse MoE-Only? (`arXiv:2609.40316v1`)

Recent scaling-law analysis of Looped Mixture-of-Experts (*Chen, Goyal, & Krishnamoorthi, Meta AI, 2026*) establishes three structural properties that directly inform `ext_loop`'s architecture:

1. **Sparsity Amplifies Recurrence via Expert-Path Diversity:** Let $m = N_{\text{act}} / N_{\text{total}} \in (0, 1]$ denote a model's non-embedding active parameter ratio. Dense transformers ($m = 1$) reuse identical FFN weights across recurrent steps ($\Psi = 1$) and saturate rapidly. Sparse MoEs ($m \ll 1$) allow tokens to traverse distinct expert subsets across passes ($\Psi(R) > 1$), lifting effective capacity gain according to:
   $$g_{\text{eff}}(R, m) = \kappa_1 m^{-\theta} \left(1 - \exp\left(-\frac{R - 1}{\kappa_2 m^{-\theta}}\right)\right), \qquad \rho_{\text{eff}}(R, m) = 1 + g_{\text{eff}}(R, m)$$
   with empirical constants $\kappa_1 = 0.3682$, $\kappa_2 = 1.4037$, $\theta = 0.3286$. Accordingly, `ext_loop` strictly enforces `n_expert > 0` (rejecting dense models at load time) and surfaces exact non-embedding $(N_{\text{act}}, N_{\text{total}}, m, g_{\text{eff}}, \rho_{\text{eff}})$ telemetry per request.
2. **Tight Memory Budgets Favor Recurrence:** Under fixed VRAM budgets (`8 GiB`), reusing one resident copy of a fast Sparse MoE via external recurrence avoids slow disk/PCIe thrashing while expanding effective depth.
3. **Early-Exit Gating and State Reuse:** Practical looped deployment requires skipping redundant passes on high-confidence prompts and preserving exact recurrent KV/SSM states across passes so repeated reasoning incurs `0 ms` prompt prefill.

---

## 2. System Architecture

```mermaid
flowchart TD
    A["Any Sparse MoE GGUF (n_expert > 0)"] --> B["Universal Arch Registry & Planner (VRAM Loop-Core Priority [S..E] + AVX2 CPU_REPACK)"]
    B --> C["Batched Prefill: Entry [0..S-1] -> Norm-Matched Midpoint RK2 [S..E] -> Exit [E+1..L-1]"]
    C --> D["Exact Prefix Cache (Shared KV Slots + Mamba-2 SSM Snapshot + RK2 Prompt Logits)"]
    D --> E["Static CUDA Graph Decode (Fused topk_moe_cuda Router + Free Per-Token Margin/Entropy)"]
    E --> F{"GGUF ThinkProtocol FSM (UTF-8 Safe)"}
    F -- "Still in Thought at 75% Budget" --> G["Auto-Close Thought Channel (Reserve 256-1024 Answer Tokens)"]
    F -- "Natural Stop" --> H["Pass-1 Output & Confidence Telemetry"]
    G --> H
    H --> I{"verify_mode"}
    I -- "off (Strictly 1-Try: 0.91x Wall Time)" --> J["Final Answer (pass@1)"]
    I -- "auto: Confident (gate_skip)" --> J
    I -- "auto: Uncertain / Truncated" --> K["0 ms-Prefill KV/SSM-Shared SC + Derivation-Aware SC_JUDGE / Sample-Trace Refine"]
    K --> J
```

### 2.1 Middle-Core Norm-Matched Layer-Mode Midpoint RK2 (`R=2`)

Naive multi-pass layer looping on *frozen* (untrained) pre-norm residual transformers causes hidden-state norm drift because layer $l$ expects input statistics calibrated to a single Euler residual update $h_1 = F_l(y_0) = y_0 + k_1$. Treating each transformer layer $l$ in the middle third of the network ($S = \lfloor 0.33 L \rfloor$, $E = \lfloor 0.67 L \rfloor - 1$) as an ODE integration step of step size $\Delta t = 1$, `ext_loop` computes a two-stage Midpoint Runge-Kutta update anchored on a clean single-pass (`Pass-0`) KV cache:

1. **Clean KV Anchor:** Run Pass-0 across $[S \dots E]$ writing standard causal/SWA KV entries (`shared_kv_read = false`), guaranteeing zero KV-cache drift for subsequent autoregressive decoding.
2. **Midpoint Stage-2 Evaluation:** For each layer $l \in [S \dots E]$ reading the anchored KV cache (`shared_kv_read = true`):
   $$k_1 = F_l(y_0) - y_0, \qquad y_{\text{mid}} = y_0 + \tfrac{1}{2} k_1, \qquad k_2 = F_l(y_{\text{mid}}) - y_{\text{mid}}$$
3. **Norm-Matched Slope Blending ($\beta = 0.15$):** Combine Euler and midpoint slopes and match the blended update's exact per-token RMS norm back to $\|k_1\|_{\text{RMS}}$ on GPU:
   $$k_c = (1 - \beta) k_1 + \beta k_2, \qquad \tilde{k}_c = \text{RMSNorm}(k_c) \cdot \|k_1\|_{\text{RMS}}, \qquad y_{\text{next}} = y_0 + \tilde{k}_c$$
4. **Hybrid SSM+MoE Compatibility:** For hybrid architectures (`Nemotron-H-MoE`, `Jamba`, `Granite-Hybrid`), stateful Mamba-2 SSM and attention sub-layers execute strictly once to preserve exact recurrent state, while every stateless Sparse MoE sub-layer inside $[S \dots E]$ applies Norm-Matched Midpoint RK2 in-place.
5. **Single-Pass Weight Invariance:** All stages share identical underlying GGUF weight buffers (`0` extra weight memory) and execute inside one fused GGML compute graph during prefill (`0%` decode-speed penalty).

### 2.2 Universal Sparse MoE Compatibility & Fused Consumer-GPU Execution

`ext_loop` contains **zero model-name hardcoding** in its forward graph or verification logic; all architectural traits are derived strictly from GGUF metadata and tensor presence:

- **Fused `topk_moe_cuda` Router Acceleration:** Expert selection uses `ggml_argsort_top_k` (pinning the underlying `GGML_OP_ARGSORT` `src[0]` node on GPU rather than strided views) and pushes router weight nodes to graph roots early, enabling GGML's warp-fused `topk_moe_cuda` kernel (`+7.8%` to `+10.2%` decode speedup on GPT-OSS over `llama.cpp`).
- **Broad MoE Architecture Support:** Supports delayed softmax (`Mixtral`, `GPT-OSS`, `Phi-MoE`, `Granite-MoE`), sigmoid & `SQRT_SOFTPLUS` gating (`DeepSeek-V3/V4`, `GLM-5`), grouped top-K selection (`DeepSeek-V3/R1`, `GLM-4.5-Air`), pre-FFN routing weights & interleaved NoPE (`Llama-4`), `ggml_swiglu_clamp`, full-width and per-head QK-Norm (`OLMoE`, `Qwen3-MoE`), shared-expert sigmoid gates (`Qwen2-MoE`), ReLU² MoE (`Nemotron-H-MoE`), iSWA (`hd=512`, `Gemma 4`), and Attention Sinks (`GPT-OSS`).
- **Loop-Core VRAM Priority & Hybrid Offload:** Keeps attention, shared experts, Mamba-2 SSM layers, and `[S..E]` looped MoE experts prioritized on `CUDA0`, packs host-resident experts via AVX2 8×8 `CPU_REPACK` (`Q4_0`, `Q4_K`, `IQ4_NL`, `MXFP4`), and runs autoregressive decoding through a persistent static CUDA Graph with 256-token bucketed KV indexing.

### 2.3 UTF-8-Safe Model-Agnostic GGUF Thinking-Budget Auto-Close

Reasoning models serialize internal thought channels differently (`<|channel>thought` … `<channel|>`, `<|channel|>analysis` … `<|channel|>final<|message|>`, `<think>` … `</think>`, `[THINK]` … `[/THINK]`, `<thought>` … `</thought>`). `ext_loop` detects the active protocol purely by inspecting the GGUF `chat_template` and the final 6 prompt tokens.

When `enable_thinking = true`, the decode loop tracks open/close transitions with a multi-block state machine (cleanly re-arming if a model emits consecutive thought segments). If the model remains inside a thought channel at `max_avail - clamp(max_avail / 4, 256, 1024)` tokens, the engine waits up to 4 tokens for any active multi-byte UTF-8 sequence to close cleanly, then injects a concise closing transition while keeping the static CUDA decode graph hot — reserving `256–1024` tokens exclusively for the final answer.

### 2.4 Optional `0 ms`-Prefill Confidence-Gated Verification (`verify_mode=auto`)

During Pass-1 decode, `ext_loop` computes exact per-token logit margin ($\text{top}_1 - \text{top}_2$) and Shannon entropy $H(p)$ at `< 0.05 ms/tok` overhead while caching the exact prompt KV pool, Mamba-2 SSM recurrent state snapshot, and final RK2 prompt logits.

- **`verify_mode = "off"` (Strictly 1-Try Mode):** Exits immediately after Pass 1 (`0` retries, `0.91×` wall time vs `llama.cpp`).
- **`verify_mode = "auto"` (Adaptive Multi-Branch Mode):** Exits immediately on confident prompts (`gate_skip`), or spawns `0 ms`-prefill verification branches when confidence falls below threshold or when Pass 1 hit thinking-budget truncation (`thought_truncated` down-weighted `0.50×`):
  - **Math / MCQ:** Confidence-weighted Self-Consistency (`SC`) with leading-zero-safe canonical answer extraction, escalating ties or splits to a **Derivation-Aware Cross-Verify Judge (`SC_JUDGE`)** that inspects both candidate answers and reasoning tails.
  - **Coding:** **Sample-Trace Critique & Revise (`Refine`)** that detects empty outputs, unclosed fences, or truncated code and repairs edge cases in a single structured pass.

---

## 3. Experimental Setup

- **Hardware:** NVIDIA GeForce RTX 5050 Laptop GPU (`8 GiB` VRAM), `24 GiB` system RAM, Windows 11, CUDA 12/13, 12 CPU threads.
- **Baseline:** Untouched official `D:\AI\llama-cpp\llama-server.exe` (`-np 1 -t 12 -fa on --fit on --fit-target 320`, `--reasoning on` / `--reasoning-effort high` for High Reasoning; `--reasoning off` / `--reasoning-effort medium` for Non-Reasoning).
- **Models Evaluated (3 Distinct MoE Families, Identical GGUF Files):**
  1. **Gemma 4 26B-A4B** (`gemma-4-26B-A4B-it-UD-IQ4_NL.gguf`): Pure Transformer MoE, `30L`, `128` experts (top-8), GELU, iSWA `hd=512`.
  2. **GPT-OSS 20B** (`gpt-oss-20b-Q4_K_M.gguf`): MoE + Attention Sinks, `24L`, `32` experts (top-4), SwiGLU-OAI, SWA, Harmony protocol.
  3. **Nemotron-3 30B-A3B** (`Nemotron-Labs-Cascade-3-30B-A3B-Q4_0.gguf`): Hybrid Mamba-2 SSM + Non-Gated ReLU² MoE + NoPE Attention, `52L`, `128` experts (top-6).
- **Official Unmodified Benchmarks:** `LiveCodeBench` (`n=15`), `GPQA-Diamond` (`n=15`), `AIME 2026 I` (`n=15`), `MMLU-Pro` (`n=33`, 3/category across 11 categories), `MATH-500` (`n=30`), `GSM8K` (`n=30`), and `HumanEval` (`n=25`). Identical prompts, token limits, and automated execution/symbolic graders across both engines.

---

## 4. Results

### 4.1 Fresh Strictly 1-Try (`pass@1`, `0` Retries) Head-to-Head (`282` Fresh Items × `2` Engines = `564` Runs)

Both engines ran fresh side-by-side (`v31_1try_*`, zero old checkpoints reused) with strictly **1 try (`verify_mode="off"`, `verify_branches=1`)**.

![Fresh Strictly 1-Try High-Reasoning Head-to-Head](assets/benchmark_1try_head_to_head.png)

#### Table 1: Fresh Strictly 1-Try High Reasoning (`T=0.6`, `top_p=0.95`, `top_k=40`, `seed=42`, `ctx=8192`)

| Model | LiveCodeBench (`15`) | GPQA-Diamond (`15`) | AIME 2026 I (`15`) | MMLU-Pro (`33`) | **ALL-4 (`78`)** | Empty (`L → E`) | Non-Empty Subset (`L` vs `E`) | Decode `tok/s` (`L` vs `E`) | Wall (`E/L`) |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| **Gemma 4 26B-A4B** | `33.3% → 60.0%` (`+26.7%`) | `6.7% → 66.7%` (`+60.0%`) | `0.0% → 46.7%` (`+46.7%`) | `39.4% → 81.8%` (`+42.4%`) | `24.4% → 67.9%` (**`+43.6%`**) | `57 → 0` | `19/21` vs **`21/21`** (`100%`) | `28.1` vs `26.4` | `1.01×` |
| **GPT-OSS 20B** | `40.0% → 60.0%` (`+20.0%`) | `40.0% → 80.0%` (`+40.0%`) | `20.0% → 53.3%` (`+33.3%`) | `63.6% → 84.8%` (`+21.2%`) | `46.2% → 73.1%` (**`+26.9%`**) | `37 → 0` | `36/41` vs **`37/41`** (`90.2%`) | `34.4` vs **`37.1`** (`+7.8%`) | **`0.76×`** |
| **Combined (`156`)** | **`+23.3%`** | **`+50.0%`** | **`+40.0%`** | **`+31.8%`** | **`35.3% → 70.5%` (`+35.3%`)** | **`94 → 0`** | **`55/62 (88.7%) → 58/62 (93.5%, +4.8%)`** | — | **`0.91×` (9% faster)** |

#### Table 2: Fresh Zero-Truncation Non-Reasoning (`T=0.0` Greedy, `ctx=4096`, `0%` Empty Cutoffs on Both Engines)

| Model | MATH-500 (`30`) | MMLU-Pro (`33`) | **Total (`63`)** | Flips (`+ / -`) | Decode `tok/s` (`L` vs `E`) | Wall (`E/L`) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| **Gemma 4 26B-A4B** | `80.0% → 80.0%` (`+0.0%`) | `60.6% → 66.7%` (**`+6.1%`**) | `69.8% → 73.0%` (**`+3.2%`**) | `+3 / -1` | `29.5` vs `29.0` | `1.02×` |
| **GPT-OSS 20B** | `60.0% → 53.3%` (`-6.7%`) | `60.6% → 66.7%` (**`+6.1%`**) | `60.3% → 60.3%` (`+0.0%`) | `+4 / -4` | `34.0` vs **`38.0`** (`+11.8%`) | **`0.87×`** |
| **Combined (`126`)** | `70.0% → 66.7%` | **`60.6% → 66.7%` (`+6.1%`)** | **`65.1% → 66.7%` (`+1.6%`)** | **`+7 / -5`** | — | **`0.95×` (5% faster)** |

Across all **`282` fresh strictly 1-try evaluations** (`126` Non-Reasoning + `156` High-Reasoning), `ext_loop v3.1` raises accuracy from **`48.6%` (`137/282`) to `68.8%` (`194/282`, `+20.2%`)** while reducing total wall time from `5h 39m` to `5h 11m` (**`0.92×`, `8%` faster**).

---

### 4.2 Compute-Accuracy Scaling (`1-Try` vs `Multi-Branch`) & 3-MoE Ecosystem (`v3.1`)

![1-Try Pure RK2 Isolation, Compute-Accuracy Modes & Speedup](assets/benchmark_1try_summary_and_modes.png)

![Universal Sparse MoE Engine v3.1 Across 3 MoE Families](assets/benchmark_3model_ecosystem.png)

#### Table 3: Operating Mode Scaling & Universal 3-MoE Suite Results

| Evaluation Suite | Gemma 4 26B-A4B | Nemotron-3 30B-A3B | GPT-OSS 20B | **Combined** | Wall (`E/L`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **High-Reasoning `ALL-4` — Strictly 1-Try (`156`)** | `24.4% → 67.9%` (`+43.6%`) | — | `46.2% → 73.1%` (`+26.9%`) | **`35.3% → 70.5%` (`+35.3%`)** | **`0.91×`** |
| **High-Reasoning `ALL-4` — Multi-Branch (`234`)** | `24.4% → 74.4%` (`+50.0%`) | `28.2% → 59.0%` (`+30.8%`) | `53.8% → 74.4%` (`+20.5%`) | **`35.5% → 69.2%` (`+33.8%`)** | `1.79×` |
| **`v3.1` AIME 2026 I (`45` Olympiad items)** | `0.0% → 53.3%` (`+53.3%`) | `6.7% →` **`40.0%`** (`+33.3%`) | `26.7% → 53.3%` (`+26.7%`) | **`11.1% → 48.9%` (`+37.8%`, `91.7%` on #1–#8)** | `1.79×` |
| **Non-Reasoning `ALL-5` — Multi-Branch (`399`)** | `78.2% → 82.7%` (`+4.5%`) | `63.9% → 69.2%` (`+5.3%`) | `66.2% → 75.2%` (`+9.0%`) | **`69.4% → 75.7%` (`+6.3%`; `+9.8%` HARD-3)** | `2.15–3.03×` |
| **Raw Decode Speed (`tok/s`, `L` vs `E`)** | `28.1` vs `26.4` | `39.3` vs **`41.6`** (`+5.9%`) | `34.4` vs **`37.9`** (`+10.2%`) | Fused `topk_moe_cuda` + Static CUDA Graph | — |

Strictly 1-try (`70.5%` at `0.91×` wall time) captures **95%** of adaptive multi-branch High-Reasoning accuracy (`74.4%` at `1.72×` wall time), giving users a clean Pareto knob (`verify_mode="off"` vs `"auto"`).

---

## 5. Honest Ablations: What Did *Not* Work

Scientific integrity requires reporting negative experiments alongside wins:

1. **Sequential Context Carry (`v3` Carry-Forward — Rejected & Removed):** Feeding a Pass-1 draft into Pass 2 as prior context caused severe anchor/tunnel-vision bias whenever Pass 1 went down an incorrect path (`+2/-6` net regressions on Nemotron MMLU-Pro `-16.7%` and LiveCodeBench `-13.3%`). Independent `0 ms`-prefill trajectories reconciled by `SC` / Derivation-Aware `SC_JUDGE` proved strictly superior.
2. **Uncertainty-Gated Selective Decode RK2 (`decode_rk2_margin = 1.0` — Opt-In Only):** Re-evaluating decode tokens with `(top1 - top2) < 1.0` through in-place RK2 (`5.4%–20.9%` token hits) produced mixed results across `126` zero-truncation items: `+12.1%` on Gemma 4 MMLU-Pro, but `-6.7%` on Gemma 4 MATH-500 and `-1.6%` overall on GPT-OSS (`65.9%` combined at `1.13×` wall time vs `66.7%` at `0.95×` for `dm=0.0`). Consequently, `decode_rk2_margin = 0.0` (Prefill-RK2 only) remains the default.
3. **High-Temperature Sampling (`T = 1.0`) on `Q4_0` Hybrid SSM+MoE:** Raising reasoning temperature from `T = 0.6` to `T = 1.0` destabilized 4-bit `Nemotron-3 Q4_0` even on simple competitive programming tasks (`abc387_a`). `T = 0.6, top_p = 0.95, top_k = 40` proved robust across all 3 MoE families.

---

## 6. Limitations, Attribution & `v4.0` Roadmap

### Transparent Mechanism Attribution
- **Pure Frozen-Weight Recurrence Ceiling:** On zero-truncation items (`0%` empty cutoffs on both engines), pure frozen-weight RK2 looping contributes a real **`+1.6%` to `+6.1%`** gain (`+4.8%` on the `62`-item High-Reasoning non-empty subset). Achieving larger *pure* single-pass jumps akin to natively trained Looped-MoE models (e.g., Inkling 2 Mini) is physically bounded when routers remain frozen, because an untrained router selects nearly identical experts across passes.
- **Thinking-Budget Attribution:** The majority of the `+35.3%` High-Reasoning 1-try jump (`35.3% → 70.5%`) comes from eliminating stock `llama.cpp`'s `60.3%` mid-thought empty cutoffs (`--reasoning-budget -1` default) under `8 GiB` consumer context budgets (`ctx = 8192`).
- **Consumer GGUF vs Datacenter BF16:** Official model cards evaluate BF16 weights with `16K–65K` reasoning tokens on H100/B200 GPUs; our benchmarks evaluate practical local 4-bit GGUF deployment on an `8 GiB` laptop GPU.

### `v4.0` Engineering Roadmap
1. **Batched Parallel Verification Decode (`B = 2..3`):** Decode verification branches simultaneously in one memory-bandwidth-amortized pass to achieve multi-branch accuracy (`74.4%+`) at near-1-try latency (`~1.2×`).
2. **Phase-2 External Loop Adapters (`.ela.gguf`):** Train lightweight (`~30–80 MiB`) pass-conditioned router biases and low-rank residual adapters on `[S..E]` via `trainer/` to unlock genuine expert-path diversity ($\Psi(R) > 1$) inside strictly 1 try without retraining base weights.
3. **Final-Channel-Only Confidence Gating & `90%/10%` Adaptive Thinking Reserve:** Prevent Harmony analysis-channel entropy from saturating multi-branch triggers on easy prompts, and reclaim `+600–800` extra reasoning tokens on hard Olympiad problems.
4. **Dynamic Hot-Expert VRAM Cache:** Replace static layer offloading with LRU per-expert caching and async PCIe prefetching for fast `35B–120B` Sparse MoE execution on `8 GiB` VRAM.

---

## 7. References

1. Chen, Y., Goyal, A., & Krishnamoorthi, R. (2026). *Scaling Laws for Looped Mixture of Experts*. Meta AI, `arXiv:2609.40316v1`.
2. Chen et al. (2026). *Runge-Kutta Refinement for Pre-Norm Residual Networks*, `arXiv:2605.23872`.
3. Gerganov, G., & ggml contributors (2023–2026). *ggml / llama.cpp Tensor Library and Inference Runtime* (MIT License).
4. Official Benchmarks: *LiveCodeBench*, *GPQA-Diamond*, *AIME 2026* (`MathArena/aime_2026`), *MMLU-Pro* (`TIGER-Lab/MMLU-Pro`), *MATH-500*, *GSM8K*, and *HumanEval*.

---

## Citation

If you use **Moebix** (`ext_loop`) or reference the benchmark findings in your work, please cite:

```bibtex
@misc{chaudhary2026moebix,
  title        = {Moebix: Training-Free External Recurrence and Thinking-Budget Execution for Frozen Sparse Mixture-of-Experts on Consumer GPUs},
  author       = {Chaudhary, Rishap Raj},
  year         = {2026},
  howpublished = {GitHub Technical White Paper, v3.1},
  url          = {https://github.com/rishaprajchaudhary/Moebix}
}
```
