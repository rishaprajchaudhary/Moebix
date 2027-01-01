# Moebix v1.0 Technical Report

**External LoopMoE Inference, Thinking-Budget Control, and Consumer-GPU Execution for Frozen Sparse Mixture-of-Experts GGUF Models**

- **Author:** Rishap Raj Chaudhary
- **Version:** `v1.0` (2027)
- **PDF Edition:** [docs/Moebix_v1.0_Technical_Report.pdf](docs/Moebix_v1.0_Technical_Report.pdf)
- **DOI:** [10.6084/m9.figshare.35536444](https://doi.org/10.6084/m9.figshare.35536444)
- **Repository:** https://github.com/rishaprajchaudhary/Moebix
- **License:** MIT License ([LICENSE](LICENSE))

---

## Abstract

Looped Mixture-of-Experts (LoopMoE) architectures demonstrate that iterating sparse expert routing across repeated passes increases effective capacity through expert-path diversity without duplicating parameters (Chen et al., 2026, `arXiv:2609.40316v1`). Existing LoopMoE work focuses on training looped architectures from scratch. This report evaluates what is practically achievable **at inference time on already-frozen, quantized Sparse MoE and Hybrid SSM-MoE GGUF checkpoints** running on a single **`8 GB` VRAM consumer GPU**.

We introduce **Moebix (`ext_loop`)**, a zero-Python C++20/CUDA inference engine built directly on `ggml` that combines four systems components: (1) **Middle-Core Norm-Matched Layer-Mode Midpoint RK2 (`R=2`)** applied during prompt prefill with clean Pass-0 KV anchoring and zero extra weight memory; (2) a **fused consumer-GPU execution stack** featuring early-expanded `topk_moe_cuda` routing, loop-core VRAM prioritization, and persistent static CUDA Graph decoding; (3) a **UTF-8-safe, model-agnostic GGUF Thinking-Budget Auto-Close finite-state machine**; and (4) optional **`0 ms`-prefill KV/SSM-shared confidence-gated verification**.

Using unmodified `llama.cpp` (`llama-server`) as the standard single-pass (`R=1`) GGUF reference across **282 fresh strictly 1-try (`pass@1`, zero-retry) official benchmark items (564 live runs)** on `Gemma 4 26B-A4B` and `GPT-OSS 20B`, plus **3-MoE ecosystem evaluations** including Hybrid Mamba-2 SSM+MoE `Nemotron-3 30B-A3B`:

- **Strictly 1-Try High Reasoning (`156` items):** Accuracy increases from **`35.3%` (`55/156`) → `70.5%` (`110/156`, `+35.3%`, `2.0×`)** while reducing total wall time to **`0.91×`** (`0.76×` on `GPT-OSS 20B`) and eliminating empty mid-thought cutoffs (`94/156 → 0/156`).
- **Pure Frozen-Weight RK2 Isolation (`0%` truncation confound):** Across `126` zero-truncation greedy Non-Reasoning items, pure Prefill-RK2 yields **`65.1% → 66.7%` (`+1.6%`, `0.95×` wall time)**, including **`+6.1%` on 10-option `MMLU-Pro`** on both MoE models (`40/66 → 44/66`). Across the `62` High-Reasoning items where the `R=1` reference completed cleanly without truncation, Moebix 1-try improves accuracy from **`88.7%` (`55/62`) → `93.5%` (`58/62`, `+4.8%`)**, winning on both models.
- **Honest Negative Ablations:** Extending RK2 into uncertain decode tokens (`decode_rk2_margin = 1.0`) was mixed (`65.9%` at `1.13×` wall time vs. `66.7%` at `0.95×` for `0.0`), and sequential Pass-1→Pass-2 context carry introduced anchor bias (`-13%` to `-17%`).
- **Optional Adaptive Multi-Branch (`verify_mode="auto"`):** Raises Gemma 4 and GPT-OSS High Reasoning to **`74.4%`** (`58/78` each), achieves **`48.9%`** on `AIME 2026 I` (`+37.8%` over `R=1`, `91.7%` on #1–#8), and lifts 3-MoE Non-Reasoning (`399` items) from **`69.4% → 75.7%` (`+6.3%` ALL-5; `+9.8%` HARD-3)**.

---

## 1. Motivation and Scope

### 1.1 Why Sparse MoE Only (`n_expert > 0`)

Per Meta AI's LoopMoE scaling analysis (`arXiv:2609.40316v1`, Eqs. 7 and 10), looping a dense transformer ($m = 1$) reuses identical parameters on every pass ($\Psi = 1$) and saturates rapidly. By contrast, a Sparse MoE with active-to-total sparsity ratio $m = N_{\text{act}} / N_{\text{total}} \ll 1$ unlocks combinatorial expert-path diversity across passes ($\Psi(R) > 1$). Moebix enforces `n_expert > 0` at model load and computes the exact scaling telemetry per request:

$$g_{\text{eff}}(R, m) = \kappa_1 m^{-\theta}\left(1 - \exp\left(-\frac{R - 1}{\kappa_2 m^{-\theta}}\right)\right), \qquad \rho_{\text{eff}}(R, m) = 1 + g_{\text{eff}}(R, m)$$

with $\kappa_1 = 0.3682$, $\kappa_2 = 1.4037$, and $\theta = 0.3286$ (`engine/include/ext_loop.hpp`).

### 1.2 Scope and Honest Attribution

The theoretical LoopMoE foundation originates from Chen et al. (`arXiv:2609.40316v1`) and Runge-Kutta pre-norm refinement from Chen et al. (`arXiv:2605.23872`). **Moebix's original contribution is training-free systems engineering and empirical inference evaluation on frozen quantized MoE GGUF checkpoints under `8 GB` VRAM constraints.**

Crucially, this report strictly separates two distinct sources of improvement:
1. **Pure frozen-weight External Prefill-RK2 recurrence (`+1.6%` to `+6.1%`)** isolated on `0%`-cutoff evaluations.
2. **Model-agnostic GGUF Thinking-Budget Auto-Close**, which eliminates unbounded mid-thought truncation (`60.3% → 0.0%` empty completions) in `8K`-context High-Reasoning runs and combines with RK2 for the **`+35.3%`** strictly 1-try High-Reasoning gain.

---

## 2. System Architecture

Moebix is implemented as a standalone C++20/CUDA runtime on `ggml` with zero Python runtime dependencies, zero weight duplication, and zero model-name hardcoding (all routing, normalization, activation, and hybrid sub-layer geometry is derived directly from GGUF metadata and tensor names in `engine/src/arch_registry.cpp`).

### 2.0 End-to-End Engine Architecture

```mermaid
flowchart TD
    GGUF["Frozen Sparse MoE / Hybrid SSM-MoE GGUF (Sparse Experts Only)"]
    REG["Architecture Registry (arch_registry.cpp) — Metadata, Router Geometry, ThinkProtocol"]
    PLAN["Hardware Placement Planner (planner.cpp) — Loop-Core VRAM Priority"]

    subgraph MEM["8 GB VRAM Hybrid Execution Layout"]
        VRAM["CUDA0 VRAM: Attention, Shared Experts, Mamba-2 SSM States, Looped Core S..E Experts"]
        RAM["Host RAM (AVX2 CPU_REPACK): Remaining Non-Core Routed Experts"]
    end

    subgraph ENGINE["Fused Inference Runtime (looped_engine.cpp)"]
        PREFILL["Prompt Prefill Graph — Entry 0..S-1 → Middle-Core RK2 S..E → Exit E+1..L-1"]
        SNAP["Prompt State Snapshot — Clean Pass-0 KV, SSM States, Exact RK2 Logits"]
        DECODE["Static CUDA Graph Decode (R=1, 0% Overhead) — Fused topk_moe_cuda"]
        FSM["GGUF Thinking-Budget Auto-Close FSM (tokenizer.cpp) — UTF-8-Safe Reserve"]
    end

    GATE{"verify_mode"}
    OUT1["1-Try Output (verify_mode=off or High Confidence gate_skip)"]
    VER["0 ms-Prefill Multi-Branch (request_scheduler.cpp) — SC + SC_JUDGE or Sample-Trace Refine"]
    API["CLI (main.cpp) & OpenAI HTTP/SSE Server + Web UI (server.cpp)"]

    GGUF --> REG --> PLAN
    PLAN --> VRAM
    PLAN --> RAM
    VRAM --> PREFILL
    RAM --> PREFILL
    PREFILL --> SNAP --> DECODE --> FSM --> GATE
    GATE -->|"off / confident"| OUT1 --> API
    GATE -->|"auto + uncertain"| VER
    SNAP -.->|"0 ms KV/SSM Restore"| VER
    VER --> API
```

### 2.1 Middle-Core Norm-Matched Layer-Mode Midpoint RK2 (`R=2`)

Given an $L$-layer Sparse MoE model, Moebix selects the middle reasoning core:

$$S = \lfloor 0.33 L \rfloor, \qquad E = \lfloor 0.67 L \rfloor - 1$$

Because frozen weights were trained for a single forward integration step ($t = 1$), naive whole-block repetition causes activation norm drift and KV-cache distribution shift. Moebix resolves this during prompt prefill inside a single fused `ggml` graph:

```mermaid
flowchart LR
    IN["Prompt Tokens"] --> ENTRY["Entry Layers 0 .. S-1 (Single Pass)"]
    ENTRY --> Y0["Hidden State y0 entering Layer l in S..E"]

    subgraph RK2["Inside Each Middle-Core Layer l in S..E (Prefill Only)"]
        Y0 --> S1["Stage 1 (Pass-0 Clean Anchor): Run F_l(y0), Write Clean KV, Run SSM Once"]
        S1 --> K1["Stage-1 Slope: k1 = F_l(y0) - y0"]
        K1 --> MID["Euler Midpoint: y_mid = y0 + 0.5 * k1"]
        Y0 --> MID
        MID --> S2["Stage 2 (Stateless Re-Eval): Read Clean KV (No Overwrite), Skip SSM, Re-Route MoE"]
        S2 --> K2["Stage-2 Slope: k2 = F_l(y_mid) - y_mid"]
        K1 --> BLEND["Blend Slope: k_c = (1 - beta)*k1 + beta*k2 (beta = 0.15)"]
        K2 --> BLEND
        BLEND --> NORM["GPU Per-Token RMS Norm Match: RMS(k_hat_c) = RMS(k1)"]
        Y0 --> ADD["Output State: y1 = y0 + k_hat_c"]
        NORM --> ADD
    end

    ADD --> EXIT["Exit Layers E+1 .. L-1 (Single Pass)"]
    EXIT --> DEC["Autoregressive Decode: Persistent Static CUDA Graph (R=1, 0% Loop Overhead)"]
```

1. **Clean Pass-0 KV Anchor:** Each layer $l \in [S, E]$ evaluates its standard forward transform $F_l(y_0)$ once to populate the clean Pass-0 KV cache, yielding the Stage-1 slope:
   $$k_1 = F_l(y_0) - y_0$$
2. **Midpoint Evaluation:** Without overwriting the anchored Pass-0 KV state, the layer re-evaluates at the Euler midpoint $y_{\text{mid}} = y_0 + \frac{1}{2}k_1$:
   $$k_2 = F_l\left(y_0 + \frac{1}{2}k_1\right) - \left(y_0 + \frac{1}{2}k_1\right)$$
3. **Norm-Matched Slope Blending:** With default blend weight $\beta = 0.15$ (`--loop-rk-beta`), Moebix forms the combined slope and projects its per-token RMS magnitude back onto $\|k_1\|_{\text{RMS}}$ on GPU to preserve frozen downstream layer expectations:
   $$k_c = (1 - \beta)k_1 + \beta k_2, \qquad \hat{k}_c = k_c \cdot \frac{\|k_1\|_{\text{RMS}}}{\|k_c\|_{\text{RMS}} + \epsilon}, \qquad y_1 = y_0 + \hat{k}_c$$
4. **Hybrid SSM-MoE State Invariance:** On Hybrid architectures such as `Nemotron-H-MoE` (interleaved Mamba-2 SSM, ReLU² MoE, and NoPE Attention layers), stateful Mamba-2 SSM and attention sub-layers execute strictly once while stateless MoE sub-layers execute RK2 in place, preventing recurrent state corruption.
5. **Zero Decode Penalty:** Because RK2 runs over prompt prefill (`decode_rk2_margin = 0.0` default), autoregressive token generation runs on a persistent single-pass static CUDA Graph with `0%` recurrence overhead during decode.

### 2.2 Consumer-GPU MoE Execution Stack

To run `20B–30B` quantized Sparse MoEs efficiently on a single `8 GB` VRAM GPU:

- **Fused `topk_moe_cuda` Activation:** The router graph pins `ggml_argsort_top_k` (`GGML_OP_ARGSORT` on `src[0]`) in the canonical early-expanded pattern recognized by `ggml-cuda`, triggering the warp-fused `topk_moe_cuda` kernel (`+7.8%` to `+11.8%` decode throughput uplift on `GPT-OSS 20B`).
- **Loop-Core VRAM Priority (`--gpu-priority loop`):** The hardware placement planner (`engine/src/planner.cpp`) reserves VRAM first for attention projections, shared experts, Mamba-2 SSM states, and routed experts inside the looped core $[S, E]$, spilling remaining non-core routed experts to host RAM with AVX2 8×8 `CPU_REPACK` (`Q4_0`, `Q4_K`, `IQ4_NL`, `MXFP4`).
- **Persistent Static CUDA Graph Decode:** Decode steps reuse a single compiled CUDA Graph with 256-token bucketed KV-cache indexing (`engine/src/looped_engine.cpp`), minimizing host-launch latency.

### 2.3 Model-Agnostic GGUF Thinking-Budget Auto-Close

Quantized reasoning MoEs frequently exhaust `3.5K–5K` token budgets mid-thought under consumer `8K` context windows, returning empty final answers. Moebix inspects the GGUF `chat_template` and prompt tail (`ThinkProtocol` in `engine/src/tokenizer.cpp`) to detect active thinking delimiters generically (`<|channel>thought`, `<|channel|>analysis`, `<think>`, `[THINK]`, `<thought>`) with zero model-name checks.

During generation, Moebix reserves an answer budget of:

$$B_{\text{answer}} = \min\left(\max\left(\left\lfloor \frac{B_{\text{max}}}{4} \right\rfloor,\, 256\right),\, 1024\right)$$

When remaining generation tokens reach $B_{\text{answer}}$ while still inside a thought block, the finite-state machine waits for the end of any incomplete multi-byte UTF-8 sequence, injects the model's exact closing delimiter tokens into the active KV stream, and transitions cleanly into the final answer channel.

### 2.4 Optional `0 ms`-Prefill Confidence-Gated Verification (`verify_mode=auto`)

When multi-branch verification is enabled (`verify_mode="auto"`, default `verify_branches=3`, `verify_margin_thresh=3.0`, `verify_temp=0.6`), Moebix snapshots prompt KV slots, Mamba-2 SSM states, and exact RK2 prompt logits once after prefill:

- **Confident prompts (`gate_skip`):** If Pass-1 mean logit margin exceeds the threshold and finishes cleanly, Moebix exits immediately in `1` pass.
- **Uncertain or truncated prompts:** Branches `2..N` restore the prompt snapshot in **`0 ms` prefill time** and run either **Self-Consistency (`SC`) + Derivation-Aware `SC_JUDGE`** (math/MCQ) or **Sample-Trace `Refine`** (coding).
- Setting `verify_mode="off"` disables multi-branching entirely for strict 1-try (`pass@1`) execution.

---

## 3. Experimental Setup

- **Hardware:** Single consumer **`8 GB` VRAM GPU** (hybrid VRAM + host RAM expert placement).
- **Reference Baseline (`R=1`):** Unmodified official `llama.cpp` (`llama-server`), single-pass (`R=1`), zero source modifications.
- **Evaluated Engine (`R=2`):** Moebix `v1.0` (`ext_loop_moe_engine`), `loop_mode="rk2"`, `beta=0.15`, `decode_rk2_margin=0.0`.
- **Models Evaluated (identical GGUFs on both engines):**
  - **Gemma 4 26B-A4B** (`gemma-4-26B-A4B-it-UD-IQ4_NL.gguf` — Pure iSWA MoE, `128E` top-8)
  - **GPT-OSS 20B** (`gpt-oss-20b-Q4_K_M.gguf` — MoE + Attention Sinks, `32E` top-4, Harmony High)
  - **Nemotron-3 30B-A3B** *(3-MoE ecosystem suite)* — Hybrid Mamba-2 SSM + ReLU² MoE + NoPE Attention (`52L`, `128E` top-6)
- **Strict Parity Protocol:** Identical GGUF weights, prompts, context limits, token caps, sampling parameters, and automated graders across both engines.
  - **High-Reasoning (`156` fresh 1-try items):** `T=0.6`, `top_p=0.95`, `top_k=40`, `repeat_penalty=1.0`, `seed=42`, `ctx=8192`; token caps `4096` (`LiveCodeBench`), `4608` (`GPQA-Diamond`), `5120` (`AIME 2026 I`), `3584` (`MMLU-Pro`).
  - **Zero-Truncation Non-Reasoning (`126` fresh 1-try items):** Greedy `T=0.0`, `repeat_penalty=1.0`, `ctx=4096`; token caps `1024` (`MATH-500`), `768` (`MMLU-Pro`).

---

## 4. Empirical Results

### 4.1 Strictly 1-Try (`pass@1`, `0` Retries) High Reasoning (`156` Official Items)

Both engines ran fresh side-by-side with `0` retries (`verify_mode="off"` on Moebix):

![Moebix External Loop (R=2) vs Standard Single-Pass (R=1)](assets/benchmark_1try_head_to_head.png)

| MoE Model | LiveCodeBench (`15`) | GPQA-Diamond (`15`) | AIME 2026 I (`15`) | MMLU-Pro (`33`) | **ALL-4 (`78`)** | Empty (`R=1 → R=2`) | Non-Empty Subset (`R=1` vs `R=2`) | Wall (`R=2 / R=1`) |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| **Gemma 4 26B-A4B** | `33.3% → 60.0%` (**`+26.7%`**) | `6.7% → 66.7%` (**`+60.0%`**) | `0.0% → 46.7%` (**`+46.7%`**) | `39.4% → 81.8%` (**`+42.4%`**) | `24.4% → 67.9%` (**`+43.6%`**) | `57 → 0` | `19/21` vs **`21/21`** (`100%`) | `1.01×` (`11,038s / 10,930s`) |
| **GPT-OSS 20B** | `40.0% → 60.0%` (**`+20.0%`**) | `40.0% → 80.0%` (**`+40.0%`**) | `20.0% → 53.3%` (**`+33.3%`**) | `63.6% → 84.8%` (**`+21.2%`**) | `46.2% → 73.1%` (**`+26.9%`**) | `37 → 0` | `36/41` vs **`37/41`** (`90.2%`) | **`0.76×`** (`5,080s / 6,710s`) |
| **Combined (`156`)** | **`+23.3%`** | **`+50.0%`** | **`+40.0%`** | **`+31.8%`** | **`35.3% → 70.5%` (`+35.3%`)** | **`94 → 0`** | **`55/62 → 58/62 (+4.8%)`** | **`0.91×` (`16,118s / 17,640s`)** |

**Key Observation on Attribution:** On the `62` High-Reasoning items where the `R=1` reference finished without hitting the token limit (`21` on Gemma 4, `41` on GPT-OSS), Moebix 1-try still outperformed `R=1` on both models (`88.7% → 93.5%`, `+4.8%`). On the remaining `94` items where default `R=1` (`--reasoning-budget -1`) exhausted its token budget mid-thought, Moebix's Thinking-Budget Auto-Close eliminated all empty cutoffs (`94 → 0`) while finishing `9%` faster in aggregate wall time (`0.91×`).

### 4.2 Zero-Truncation Non-Reasoning (`126` Items, `0%` Empty on Both Engines)

To isolate pure frozen-weight External Prefill-RK2 with zero thinking-budget confound, both engines ran greedy (`T=0.0`) with `0%` empty completions:

| Model | Suite | Standard `R=1` (1-Try) | Moebix `R=2` `dm=0.0` (1-Try) | Delta | Flips (`+ / -`) | Decode `tok/s` (`R=1` vs `R=2`) | Wall (`R=2 / R=1`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma 4 26B-A4B** | `MATH-500` (`30`) | `24/30` (`80.0%`) | `24/30` (`80.0%`) | `+0.0%` | `+1 / -1` | `29.7` vs `28.9` | `1.03×` |
| **Gemma 4 26B-A4B** | `MMLU-Pro` (`33`) | `20/33` (`60.6%`) | **`22/33` (`66.7%`)** | **`+6.1%`** | `+2 / -0` | `29.2` vs `29.1` | `1.00×` |
| **Gemma 4 Total** | `63` items | `44/63` (`69.8%`) | **`46/63` (`73.0%`)** | **`+3.2%`** | **`+3 / -1`** | `29.5` vs `29.0` | `1.02×` |
| **GPT-OSS 20B** | `MATH-500` (`30`) | **`18/30` (`60.0%`)** | `16/30` (`53.3%`) | `-6.7%` | `+0 / -2` | `34.4` vs **`38.1`** | **`0.88×`** |
| **GPT-OSS 20B** | `MMLU-Pro` (`33`) | `20/33` (`60.6%`) | **`22/33` (`66.7%`)** | **`+6.1%`** | `+4 / -2` | `33.5` vs **`37.9`** | **`0.85×`** |
| **GPT-OSS Total** | `63` items | `38/63` (`60.3%`) | `38/63` (`60.3%`) | `+0.0%` | `+4 / -4` | `34.0` vs **`38.0`** (`+11.8%`) | **`0.87×`** |
| **Combined (`126`)** | **Zero-Trunc NR** | `82/126` (`65.1%`) | **`84/126` (`66.7%`)** | **`+1.6%`** | **`+7 / -5`** | — | **`0.95×` (`2,527s / 2,670s`)** |

**Grand Total Across All `282` Fresh Strictly 1-Try Runs (`NR 126 + HR 156`):**
- Standard Single-Pass (`R=1`): **`137 / 282` (`48.6%`)** in `20,310s` (`5h 39m`)
- **Moebix (`R=2`, 1-Try, `0` Retries):** **`194 / 282` (`68.8%`, `+20.2%`)** in **`18,645s` (`5h 11m` = `0.92×` wall time)**

### 4.3 Compute-Accuracy Modes & 3-MoE Ecosystem Verification

![Moebix Pure RK2 Isolation, Compute-Accuracy Modes & Efficiency](assets/benchmark_1try_summary_and_modes.png)

![Moebix v1.0 Across 3 Distinct Sparse MoE Families](assets/benchmark_3model_ecosystem.png)

| Evaluation Suite | Gemma 4 26B-A4B *(Pure iSWA MoE)* | Nemotron-3 30B-A3B *(Hybrid SSM+MoE)* | GPT-OSS 20B *(MoE+Sinks)* | **Combined** | Wall (`R=2 / R=1`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **HR `ALL-4` — Strictly 1-Try (`156`)** | `24.4% → 67.9%` (`+43.6%`) | — | `46.2% → 73.1%` (`+26.9%`) | **`35.3% → 70.5%` (`+35.3%`)** | **`0.91×`** |
| **HR `ALL-4` — Multi-Branch (`234`)** | `24.4% → 74.4%` (`+50.0%`) | `28.2% → 59.0%` (`+30.8%`) | `53.8% → 74.4%` (`+20.5%`) | **`35.5% → 69.2%` (`+33.8%`)** | `1.79×` |
| **`AIME 2026 I` (`45` Olympiad items)** | `0.0% → 53.3%` (`+53.3%`) | `6.7% →` **`40.0%`** (`+33.3%`) | `26.7% → 53.3%` (`+26.7%`) | **`11.1% → 48.9%` (`+37.8%`, `91.7%` #1–#8)** | `1.79×` |
| **NR `ALL-5` — Multi-Branch (`399`)** | `78.2% → 82.7%` (`+4.5%`) | `63.9% → 69.2%` (`+5.3%`) | `66.2% → 75.2%` (`+9.0%`) | **`69.4% → 75.7%` (`+6.3%`; `+9.8%` HARD-3)** | `2.15–3.03×` |
| **Raw Decode Speed (`tok/s`, `R=1` vs `R=2`)** | `28.1` vs `26.4` | `39.3` vs **`41.6`** (`+5.9%`) | `34.4` vs **`37.9`** (`+10.2%`) | Fused `topk_moe_cuda` + Static CUDA Graph | — |

---

## 5. Negative Ablations and Design Lessons

Reporting what did **not** work on frozen weights is essential for reproducibility:

### 5.1 Selective Decode-Time RK2 (`decode_rk2_margin = 1.0`)

We tested extending RK2 from prompt prefill into uncertain decode steps whenever Pass-0 logit margin `top1 - top2 < decode_rk2_margin` across all `126` zero-truncation greedy items:

| Model / Suite | Standard `R=1` | Prefill-RK2 Only (`dm=0.0`, Default) | Prefill + Selective Decode RK2 (`dm=1.0`) | Decode RK2 Trigger Rate |
| --- | ---: | ---: | ---: | ---: |
| **Gemma 4 `MATH-500` (`30`)** | `24/30` (`80.0%`) | **`24/30` (`80.0%`)** | `22/30` (`73.3%`, `-6.7%`) | `5.4%` (`26.6 t/s`) |
| **Gemma 4 `MMLU-Pro` (`33`)** | `20/33` (`60.6%`) | `22/33` (`66.7%`, `+6.1%`) | **`24/33` (`72.7%`, `+12.1%`)** | `9.3%` (`25.2 t/s`) |
| **GPT-OSS `MATH-500` (`30`)** | `18/30` (`60.0%`) | `16/30` (`53.3%`, `-6.7%`) | **`18/30` (`60.0%`, `+0.0%`)** | `18.7%` (`29.3 t/s`) |
| **GPT-OSS `MMLU-Pro` (`33`)** | `20/33` (`60.6%`) | **`22/33` (`66.7%`, `+6.1%`)** | `19/33` (`57.6%`, `-3.0%`) | `20.9%` (`27.7 t/s`) |
| **Combined (`126` items)** | `82/126` (`65.1%`, `2670s`) | **`84/126` (`66.7%`, `+1.6%`, `0.95×`)** | `83/126` (`65.9%`, `+0.8%`, `1.13×`) | Mixed on frozen weights |

**Conclusion:** Prefill-only RK2 (`dm=0.0`) strictly dominated selective decode RK2 (`dm=1.0`) in both aggregate accuracy (`66.7%` vs. `65.9%`) and runtime (`0.95×` vs. `1.13×`). Decode-time RK2 perturbs single-token KV entries inconsistently across uncalibrated frozen routers, so `decode_rk2_margin = 0.0` remains the default (exposed as `--decode-rk2-margin` for research).

### 5.2 Sequential Pass-1 → Pass-2 Context Carry

Feeding a Pass-1 completion back into Pass-2 as an iterative self-refinement prompt caused strong **anchor bias** on frozen weights (`-13%` to `-17%` accuracy regression on math and multiple-choice tasks) because models rationalized their own initial error rather than exploring an independent trajectory. Replacing sequential carry with independent KV-snapshotted `SC` + `SC_JUDGE` trajectories resolved this regression cleanly.

---

## 6. Limitations and Future Work

1. **Frozen-Weight Ceiling:** Without training pass-conditioned router parameters, pure layer recurrence yields real but modest gains (`+1.6%` to `+6.1%`) compared to models pretrained natively with looped schedules. Lightweight pass-conditioned router adapters are planned for a future release (`v2.0`) once verified end-to-end.
2. **Quantized `8 GB` Context Envelope:** Official BF16 model cards evaluate with `16K–65K` thinking tokens on datacenter GPUs; this report reflects local 4-bit GGUF inference under `4096–8192` token context limits.
3. **Sequential Multi-Branch Decode:** In `verify_mode="auto"`, branches `2..N` currently execute sequentially off the shared prompt KV snapshot; batched parallel multi-branch decoding is planned for `v1.1`.

---

## 7. Reproducibility

```bash
# Build Moebix v1.0 (CUDA)
git clone --recursive https://github.com/rishaprajchaudhary/Moebix.git
cd Moebix
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --parallel

# Strictly 1-Try High-Reasoning server (matches Section 4.1)
./build/ext_loop_moe_engine serve \
    --model /path/to/your-moe-model.gguf \
    --ctx-size 8192 --thinking --verify-mode off --port 8080

# Adaptive Multi-Branch server (matches Section 4.3)
./build/ext_loop_moe_engine serve \
    --model /path/to/your-moe-model.gguf \
    --ctx-size 8192 --thinking --verify-mode auto --verify-branches 3 --port 8080
```

---

## References

- Chen, Y., Goyal, A., & Krishnamoorthi, R. (2026). *Scaling Laws for Looped Mixture of Experts*. Meta AI. `arXiv:2609.40316v1`.
- Chen et al. (2026). *Runge-Kutta Refinement for Pre-Norm Residual Networks*. `arXiv:2605.23872`.
- Gerganov, G., & contributors. *ggml: Tensor Library for Machine Learning* and *llama.cpp*. https://github.com/ggml-org/ggml

## Citation

```bibtex
@techreport{chaudhary2027moebix,
  title       = {Moebix v1.0 Technical Report: External LoopMoE Inference, Thinking-Budget Control, and Consumer-GPU Execution for Frozen Sparse Mixture-of-Experts GGUF Models},
  author      = {Chaudhary, Rishap Raj},
  year        = {2027},
  institution = {Independent Research},
  doi         = {10.6084/m9.figshare.35536444},
  url         = {https://github.com/rishaprajchaudhary/Moebix}
}
```
