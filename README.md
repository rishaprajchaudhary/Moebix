<div align="center">

<img src="assets/moebix_banner.png" alt="Moebix — Loop the Experts, Not Just the Layers." width="100%" />

**Zero-Python C++20/CUDA External LoopMoE Inference Engine (`ext_loop`) for Frozen Sparse Mixture-of-Experts & Hybrid SSM-MoE GGUF Models on Consumer GPUs.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.6084%2Fm9.figshare.35536444-0ea5e9.svg)](https://doi.org/10.6084/m9.figshare.35536444)
[![C++20 / CUDA](https://img.shields.io/badge/Engine-C%2B%2B20%20%2F%20CUDA-10b981.svg)](engine/)
[![Sparse MoE Only](https://img.shields.io/badge/Models-Sparse%20MoE%20GGUF-7c3aed.svg)](#supported-sparse-moe-architectures)

[Quick Start](#quick-start) · [Benchmarks](#verified-official-benchmarks) · [Technical Report](TECHNICAL_REPORT.md) · [How It Works](#how-it-works) · [Supported Architectures](#supported-sparse-moe-architectures) · [API & CLI](#openai-api--cli-reference) · [License](#license)

</div>

---

Inspired by Meta AI's ***Scaling Laws for Looped Mixture of Experts*** (`arXiv:2609.40316v1`), **Moebix** (`ext_loop`) brings **external middle-core RK2 recurrence**, **model-agnostic GGUF Thinking-Budget Auto-Close**, **fused `topk_moe_cuda` routers**, and optional **`0 ms`-prefill KV/SSM-shared verification** to any frozen Sparse MoE GGUF on a single **`8 GB` VRAM GPU** — with **zero Python runtime, zero retraining, and zero weight duplication**.

- **Strictly 1-Try (`pass@1`, `0` retries):** Raises High-Reasoning accuracy from **`35.3% → 70.5%` (`+35.3%`, `2.0×`)** vs. a standard single-pass (`R=1`) baseline across `156` official items at **`0.91×` wall time** (`0.76×` on GPT-OSS 20B) with **`0/156` empty cutoffs**.
- **Pure Zero-Truncation RK2 Gain:** On `0%`-cutoff evaluations, pure frozen-weight RK2 looping adds **`+1.6%` to `+6.1%`** (`+6.1%` on 10-option `MMLU-Pro` for both Gemma 4 and GPT-OSS; `+4.8%` on the High-Reasoning non-empty subset, `88.7% → 93.5%`).
- **Adaptive Multi-Branch Mode:** Reaches **`74.4%`** on Gemma 4 & GPT-OSS High Reasoning, **`48.9%`** on `AIME 2026 I` (`+37.8%` over `R=1`, `91.7%` on #1–#8), and **`75.7%`** (`+6.3%` ALL-5; `+9.8%` HARD-3) across `399` Non-Reasoning items.

![Moebix External Loop (R=2) vs Standard Single-Pass (R=1)](assets/benchmark_1try_head_to_head.png)

---

## Where Moebix Fits in the Local MoE Ecosystem

Moebix is built on [ggml](https://github.com/ggml-org/ggml) to evaluate whether **training-free external looping (`R=2`)** improves reasoning accuracy on frozen Sparse MoE GGUF models on consumer GPUs, using unmodified `llama.cpp` as the **standard single-pass (`R=1`) reference**:

| Inference Engine | Core Focus | Execution Model | Primary Role on Consumer Hardware |
| --- | --- | --- | --- |
| **`llama.cpp`** *(ggml-org)* | **Universal Foundation** | Single-pass (`R=1`) GGUF runtime | Broadest architecture, modality & hardware ecosystem |
| **Strata** *(Niko1221)* | **VRAM Capacity Wall** | Hybrid VRAM / RAM / NVMe expert staging (`R=1`) | Fit massive `100B+` MoEs on consumer PCs |
| **Colibri** *(JustVugg)* | **VRAM Capacity Wall** | Pure-C Hot / Warm / Cold NVMe expert streaming (`R=1`) | Stream frontier MoEs directly from SSD |
| **Moebix** *(Ours)* | **External Recurrence & Reasoning** | **External LoopMoE (`R=2` RK2)** + **GGUF Thinking-Budget FSM** + **`0 ms`-Prefill Verification** | **Turn frozen `20B–30B` Sparse MoEs into external looped reasoning models on `8 GB` VRAM** |

> **Why Sparse MoE Only (`n_expert > 0`)?** Per `arXiv:2609.40316v1`, looping dense weights ($m = 1$) repeats identical parameters ($\Psi = 1$) and saturates quickly, whereas Sparse MoEs ($m = N_{\text{act}} / N_{\text{total}} \ll 1$) gain capacity from expert-path diversity ($\Psi(R) > 1$). **Moebix** strictly targets Sparse MoE & Hybrid SSM-MoE architectures and exposes exact $(N_{\text{act}}, N_{\text{total}}, m, g_{\text{eff}}, \rho_{\text{eff}})$ telemetry per request.

---

## Quick Start

### Option A: Docker / GitHub Packages (Fastest)

```bash
# NVIDIA CUDA GPU container
docker run --gpus all --rm -p 8080:8080 -v /path/to/models:/models \
    ghcr.io/rishaprajchaudhary/moebix:cuda \
    serve --model /models/your-moe-model.gguf --host 0.0.0.0 --port 8080 --ctx-size 8192 --thinking

# CPU container
docker run --rm -p 8080:8080 -v /path/to/models:/models \
    ghcr.io/rishaprajchaudhary/moebix:latest \
    serve --model /models/your-moe-model.gguf --host 0.0.0.0 --port 8080 --ctx-size 8192 --thinking
```

Prebuilt binaries for **Linux x64**, **Windows x64**, and **macOS Apple Silicon (Metal)** are also published on the [Releases](https://github.com/rishaprajchaudhary/Moebix/releases) page.

### Option B: Build from Source (Linux / macOS / Windows)

Requires **CMake 3.16+**, a **C++20 compiler**, and your preferred GPU toolkit (CUDA, Vulkan, ROCm/HIP, Metal, or CPU-only).

```bash
git clone --recursive https://github.com/rishaprajchaudhary/Moebix.git
cd Moebix

# NVIDIA CUDA
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build build --parallel

# Other supported backends (pick one):
#   Apple Silicon (Metal):  cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON
#   AMD / Intel (Vulkan):   cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
#   AMD ROCm (HIP):         cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON
#   CPU-only:               cmake -B build -DCMAKE_BUILD_TYPE=Release
```

*(On Windows, the compiled binary is `./build/ext_loop_moe_engine.exe`.)*

### 2. Interactive Terminal CLI (`chat`) & One-Shot (`run`)

Works with any Sparse MoE or Hybrid SSM-MoE `.gguf` model:

```bash
# Launch interactive Moebix terminal REPL (live RK2 core map, /think, /thought hide, /beta, /read, /stats)
./build/ext_loop_moe_engine chat \
    --model /path/to/your-moe-model.gguf \
    --thinking --ctx-size 8192

# One-shot non-interactive generation
./build/ext_loop_moe_engine run \
    --model /path/to/your-moe-model.gguf \
    --prompt "Find all positive integers n such that n^2 + 19 is a perfect square." \
    --chat --thinking --ctx-size 8192 --n-predict 4096 --stream
```

![Moebix Interactive Terminal CLI — Live RK2 Layer-Core Map, Streaming Reasoning & LoopMoE Telemetry](assets/moebix_cli_preview.png)

### 3. Launch OpenAI-Compatible Server + Built-In Web UI (`serve`)

```bash
# Start local HTTP/SSE server + Web UI at http://127.0.0.1:8080
./build/ext_loop_moe_engine serve \
    --model /path/to/your-moe-model.gguf \
    --ctx-size 8192 --thinking --port 8080
```

![Moebix Built-In Web UI — Collapsible Reasoning, Live RK2 Telemetry & Zero-Dependency Local Interface](assets/moebix_webui_preview.png)

Query with any OpenAI SDK, coding agent, or `curl`:

```bash
# Strictly 1-try mode (verify_mode="off" -> 0.91x wall time, 0 retries)
# Or omit verify_mode / set "auto" for adaptive multi-branch peak accuracy
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "your-moe-model.gguf",
    "messages": [{"role": "user", "content": "Prove that sqrt(2) is irrational."}],
    "temperature": 0.6, "top_p": 0.95, "top_k": 40,
    "max_tokens": 4096, "enable_thinking": true, "verify_mode": "off"
  }'
```

### 4. Inspect Hardware, Download Models & Benchmark (`list` / `pull` / `bench`)

```bash
./build/ext_loop_moe_engine --list-devices
./build/ext_loop_moe_engine list --models-dir /path/to/models
./build/ext_loop_moe_engine bench --model /path/to/your-moe-model.gguf
./build/ext_loop_moe_engine pull <gguf-url> --out model.gguf
```

### 5. Pack a HuggingFace MoE Model to GGUF (`packager`)

```bash
python packager/loop_packager.py <hf_model_dir> <out.gguf>
```

---

## Verified Official Benchmarks

All benchmarks evaluate **Moebix External Loop (`R=2`)** against unmodified official `llama.cpp` (`llama-server`) as the **standard single-pass (`R=1`) GGUF reference** on a single `8 GB` VRAM GPU — using identical GGUFs, identical prompts, identical context/token budgets, identical sampling, and identical automated graders.

### 1. Single-Pass (`R=1`) vs. External Loop (`R=2`) — Strictly 1 Try (`282` Items × `2` = `564` Runs)

Both runs executed strictly **1 try (`pass@1`, `verify_mode="off"`, `verify_branches=1`, zero retries)** under identical parameters.

#### High Reasoning ON (`156` Official Items · `ctx=8192`, `T=0.6`, `top_p=0.95`, `top_k=40`, `seed=42`)

| MoE Model | LiveCodeBench (`15`) | GPQA-Diamond (`15`) | AIME 2026 I (`15`) | MMLU-Pro (`33`) | **ALL-4 (`78`)** | Empty (`R=1 → R=2`) | Non-Empty Subset (`R=1` vs `R=2`) | Wall (`R=2 / R=1`) |
| --- | --- | --- | --- | --- | --- | ---: | ---: | ---: |
| **Gemma 4 26B-A4B** *(128E top-8)* | `33.3% → 60.0%` (**`+26.7%`**) | `6.7% → 66.7%` (**`+60.0%`**) | `0.0% → 46.7%` (**`+46.7%`**) | `39.4% → 81.8%` (**`+42.4%`**) | `24.4% → 67.9%` (**`+43.6%`**) | `57 → 0` | `19/21` vs **`21/21`** (`100%`) | `1.01×` |
| **GPT-OSS 20B** *(32E top-4)* | `40.0% → 60.0%` (**`+20.0%`**) | `40.0% → 80.0%` (**`+40.0%`**) | `20.0% → 53.3%` (**`+33.3%`**) | `63.6% → 84.8%` (**`+21.2%`**) | `46.2% → 73.1%` (**`+26.9%`**) | `37 → 0` | `36/41` vs **`37/41`** (`90.2%`) | **`0.76×`** |
| **COMBINED (`156` items)** | **`+23.3%`** | **`+50.0%`** | **`+40.0%`** | **`+31.8%`** | **`35.3% → 70.5%` (`+35.3%`)** | **`94 → 0`** | **`55/62 → 58/62 (+4.8%)`** | **`0.91×`** |

#### Zero-Truncation Non-Reasoning (`126` Official Items · `ctx=4096`, Greedy `T=0.0`, `0%` Empty on Both)

| MoE Model | MATH-500 (`30`) | MMLU-Pro (`33`) | **Total (`63`)** | Flips (`+ / -`) | Decode `tok/s` (`R=1` vs `R=2`) | Wall (`R=2 / R=1`) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| **Gemma 4 26B-A4B** | `80.0% → 80.0%` (`+0.0%`) | `60.6% → 66.7%` (**`+6.1%`**) | `69.8% → 73.0%` (**`+3.2%`**) | `+3 / -1` | `29.5` vs `29.0` | `1.02×` |
| **GPT-OSS 20B** | `60.0% → 53.3%` (`-6.7%`) | `60.6% → 66.7%` (**`+6.1%`**) | `60.3% → 60.3%` (`+0.0%`) | `+4 / -4` | `34.0` vs **`38.0`** (`+11.8%`) | **`0.87×`** |
| **COMBINED (`126` items)** | `70.0% → 66.7%` | **`60.6% → 66.7%` (`+6.1%`)** | **`65.1% → 66.7%` (`+1.6%`)** | **`+7 / -5`** | — | **`0.95×`** |

*Grand total across all **`282` strictly 1-try evaluations**: Standard Single-Pass (`R=1`) **`137/282 (48.6%)`** → **Moebix (`R=2`)** **`194/282 (68.8%, +20.2%)`** at **`0.92×` wall time**.*

---

### 2. Compute-Accuracy Scaling (`1-Try` vs `Multi-Branch`) & 3-MoE Ecosystem (`v1.0`)

![Moebix Pure RK2 Isolation, Compute-Accuracy Modes & Efficiency](assets/benchmark_1try_summary_and_modes.png)

![Moebix v1.0 Across 3 Distinct Sparse MoE Families](assets/benchmark_3model_ecosystem.png)

| Evaluation Suite | Gemma 4 26B-A4B *(Pure iSWA MoE)* | Nemotron-3 30B-A3B *(Hybrid SSM+MoE)* | GPT-OSS 20B *(MoE+Sinks)* | **Combined** | Wall (`R=2 / R=1`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **High-Reasoning `ALL-4` — Strictly 1-Try (`156`)** | `24.4% → 67.9%` (`+43.6%`) | — | `46.2% → 73.1%` (`+26.9%`) | **`35.3% → 70.5%` (`+35.3%`)** | **`0.91×`** |
| **High-Reasoning `ALL-4` — Multi-Branch (`234`)** | `24.4% → 74.4%` (`+50.0%`) | `28.2% → 59.0%` (`+30.8%`) | `53.8% → 74.4%` (`+20.5%`) | **`35.5% → 69.2%` (`+33.8%`)** | `1.79×` |
| **`AIME 2026 I` (`45` Olympiad items)** | `0.0% → 53.3%` (`+53.3%`) | `6.7% →` **`40.0%`** (`+33.3%`) | `26.7% → 53.3%` (`+26.7%`) | **`11.1% → 48.9%` (`+37.8%`, `91.7%` #1–#8)** | `1.79×` |
| **Non-Reasoning `ALL-5` — Multi-Branch (`399`)** | `78.2% → 82.7%` (`+4.5%`) | `63.9% → 69.2%` (`+5.3%`) | `66.2% → 75.2%` (`+9.0%`) | **`69.4% → 75.7%` (`+6.3%`; `+9.8%` HARD-3)** | `2.15–3.03×` |
| **Raw Decode Speed (`tok/s`, `R=1` vs `R=2`)** | `28.1` vs `26.4` | `39.3` vs **`41.6`** (`+5.9%`) | `34.4` vs **`37.9`** (`+10.2%`) | Fused `topk_moe_cuda` + Static CUDA Graph | — |

<details>
<summary><strong>Transparent Attribution & Negative Ablations (Click to Expand)</strong></summary>

1. **Pure RK2 vs. Thinking-Budget Attribution:** On zero-truncation frozen weights (`0%` empty cutoffs on both runs), pure external Prefill-RK2 contributes **`+1.6%`** across `126` Non-Reasoning items (`+6.1%` on `MMLU-Pro` for both MoEs) and **`+4.8%`** across `62` High-Reasoning items where the `R=1` baseline finished cleanly (`88.7% → 93.5%`, winning on both models). In High Reasoning overall (`156` items), the default `R=1` reference (`llama-server --reasoning on` with its default unbounded `--reasoning-budget -1`) hits `60.3%` mid-thought empty cutoffs (`94/156`) under `ctx=8192`; **Moebix**'s native GGUF Thinking-Budget Auto-Close cuts empty cutoffs to **`0.0%`**, combining with RK2 for **`+35.3%` (`35.3% → 70.5%`)** at **`0.91×` wall time**.
2. **Negative Ablations Reported Honestly:** Sequential Pass-1→Pass-2 context carry caused anchor bias (`-13%` to `-17%`) and was removed. Selective decode RK2 (`decode_rk2_margin=1.0`) was mixed (`65.9%` at `1.13×` vs. `66.7%` at `0.95×` for `dm=0.0`), so `0.0` remains the default.
3. **Consumer `8 GB` VRAM GGUF vs. Datacenter BF16:** Official model cards evaluate BF16 weights with `16K–65K` thinking tokens on H100/B200 GPUs; **Moebix** targets practical 4-bit GGUF reasoning under `8 GB` VRAM limits (`ctx=4096–8192`).

</details>

---

## How It Works

1. **Middle-Core Norm-Matched Layer-Mode Midpoint RK2 (`R=2`, `beta=0.15`):**
   Anchors a clean Pass-0 KV cache across `[floor(0.33L) .. floor(0.67L)-1]`, evaluates the midpoint slope $k_2 = F_l(y_0 + \tfrac{1}{2}k_1) - (y_0 + \tfrac{1}{2}k_1)$, blends $k_c = (1-\beta)k_1 + \beta k_2$, and matches $\|k_c\|_{\text{RMS}} = \|k_1\|_{\text{RMS}}$ on GPU inside one fused prefill graph (`0` extra weight memory, `0%` decode penalty). On Hybrid SSM+MoE models, stateful Mamba-2 SSM and attention sub-layers run strictly once while stateless MoE sub-layers run RK2 in-place.
2. **Fused Consumer-GPU MoE Execution Stack:**
   - Early-expanded `ggml_argsort_top_k` router pinning `GGML_OP_ARGSORT` (`src[0]`) to activate GGML's warp-fused **`topk_moe_cuda`** kernel (`+7.8%` to `+10.2%` decode speedup on GPT-OSS).
   - **Loop-Core VRAM Priority** keeps attention, shared experts, SSM states, and `[S..E]` looped experts on `CUDA0`, with AVX2 8×8 **`CPU_REPACK`** (`Q4_0`, `Q4_K`, `IQ4_NL`, `MXFP4`) for host-resident experts.
   - Persistent **static CUDA Graph** decode with 256-token bucketed KV indexing.
3. **UTF-8-Safe Model-Agnostic GGUF Thinking-Budget Auto-Close:**
   Detects `<|channel>thought`, `<|channel|>analysis`, `<think>`, `[THINK]`, and `<thought>` purely from GGUF `chat_template` + prompt tail (zero model-name hardcoding), waits for complete multi-byte UTF-8 sequences, and reserves `256–1024` tokens for the final answer.
4. **Optional `0 ms`-Prefill Confidence-Gated Verification (`verify_mode=auto`):**
   Snapshots prompt KV slots, Mamba-2 SSM states, and exact RK2 prompt logits so confident prompts exit in `1` pass (`gate_skip`) while uncertain or truncated prompts run zero-prefill **Self-Consistency (`SC`) + Derivation-Aware `SC_JUDGE`** (math/MCQ) or **Sample-Trace `Refine`** (coding).

---

## Supported Sparse MoE Architectures

**Moebix** derives all routing, activation, normalization, and hybrid sub-layer geometry purely from GGUF metadata and tensor names (zero model-name hardcoding; strict `n_expert > 0` Sparse MoE enforcement):

| Architecture Family | Key Features Supported | Status |
| --- | --- | --- |
| **Gemma 4 MoE** *(e.g. `26B-A4B`)* | Pure iSWA MoE (`hd=512`), GELU, `128E` top-8, `<\|channel>thought` | Verified on Hardware |
| **GPT-OSS** *(e.g. `20B`)* | MoE + Attention Sinks, SwiGLU-OAI, SWA, `32E` top-4, Harmony protocol | Verified on Hardware |
| **Nemotron-H-MoE** *(e.g. `Cascade-3 30B-A3B`)* | Hybrid Mamba-2 SSM + ReLU² MoE + NoPE Attention (`52L`, `128E` top-6) | Verified on Hardware |
| **Qwen2-MoE / Qwen3-MoE** | Shared-expert sigmoid gating, per-head QK-Norm, `<think>` | General GGUF Support |
| **DeepSeek-V3 / R1 / V4 & GLM-4.5 / 5** | Grouped top-K routing, sigmoid & `SQRT_SOFTPLUS`, `ggml_swiglu_clamp` | General GGUF Support |
| **Llama-4 MoE** *(Scout / Maverick)* | Pre-FFN routing weight multiplication, interleaved NoPE | General GGUF Support |
| **Mixtral / Phi-3.5-MoE / OLMoE / Granite-MoE / Jamba** | Delayed softmax, full-width QK-Norm, GGUF scaling keys, combined SSM+MoE | General GGUF Support |

---

## OpenAI API & CLI Reference

### HTTP Endpoints (`ext_loop_moe_engine serve`)
- `POST /v1/chat/completions` — OpenAI-compatible chat completions (streaming SSE & non-streaming, includes `ext_loop` telemetry)
- `POST /v1/completions` — Raw text completions
- `POST /tokenize` — Native GGUF tokenizer endpoint
- `GET  /v1/models` & `GET /health` — Model metadata, memory fit, and server health
- `GET  /` — Built-in zero-dependency Web UI

<details>
<summary><strong>Key CLI & JSON Options (Click to Expand)</strong></summary>

| Flag / JSON Field | Default | Description |
| --- | --- | --- |
| `--thinking` / `enable_thinking` | `false` | Enable native GGUF thinking channel + UTF-8-safe Thinking-Budget Auto-Close |
| `--verify-mode` / `verify_mode` | `auto` | `off` (strictly 1-try, `0.91×` wall time) · `auto` (confidence-gated multi-branch) · `sc` · `refine` |
| `--verify-branches` / `verify_branches` | `3` | Total trajectories when multi-branch verification triggers (`1..9`) |
| `--loop-rk-beta` / `loop_rk_beta` | `0.15` | Norm-Matched RK2 midpoint slope blend weight |
| `--loop-start` / `--loop-end` | `[0.33L..0.67L)` | Middle-core layer range for RK2 recurrence |
| `--gpu-priority` | `loop` | `loop` (prioritize `[S..E]` experts on VRAM) · `sequential` |
| `--n-cpu-moe` / `-ot PATTERN=CPU\|GPU` | `auto` | Fine-grained hybrid CPU/GPU expert placement overrides |
| `--kv-type` / `--kv-offload` | `f16` / `auto` | KV cache dtype (`f16`, `q8_0`, `f32`) and backend placement |
| `--decode-rk2-margin` / `decode_rk2_margin` | `0.0` | Opt-in research flag for uncertainty-gated selective decode RK2 |

</details>

---

## Repository Layout

```text
assets/                  Logo, banner, social preview, CLI/Web UI screenshots & publication benchmark charts
engine/                  C++20/CUDA External LoopMoE runtime, interactive CLI & OpenAI HTTP/SSE server
  include/               ext_loop.hpp, looped_engine.hpp, planner.hpp, tokenizer.hpp, cli_repl.hpp, web_ui.hpp, ...
  src/                   looped_engine.cpp, arch_registry.cpp, request_scheduler.cpp,
                         kv_slot_manager.cpp, loop_policy.cpp, planner.cpp, tokenizer.cpp, cli_repl.cpp, server.cpp, main.cpp
packager/                HuggingFace safetensors -> GGUF packager (loop_packager.py)
third_party/ggml/        GGML headers & standalone backend sources (MIT License)
Dockerfile               Multi-target CPU & NVIDIA CUDA container definitions (GHCR)
.github/workflows/       Automated cross-platform Release binaries & GHCR package CI
TECHNICAL_REPORT.md      Full methodology, architecture diagrams, 1-try benchmarks & negative ablations
CITATION.cff             Structured GitHub citation metadata
LICENSE                  MIT License
```

---

## Citation

If you use **Moebix** in your work, please cite:

```bibtex
@software{chaudhary2027moebix,
  title     = {Moebix: External LoopMoE Inference Engine for Frozen Sparse Mixture-of-Experts on Consumer GPUs},
  author    = {Chaudhary, Rishap Raj},
  year      = {2027},
  publisher = {figshare},
  doi       = {10.6084/m9.figshare.35536444},
  url       = {https://github.com/rishaprajchaudhary/Moebix}
}
```

---

## Acknowledgements & References

- Built on [ggml](https://github.com/ggml-org/ggml) (MIT License) and inspired by the open local MoE ecosystem ([llama.cpp](https://github.com/ggml-org/llama.cpp), [Strata](https://github.com/Niko1221/Strata), and [Colibri](https://github.com/JustVugg/colibri)).
- Chen, Y., Goyal, A., & Krishnamoorthi, R. (2026). *Scaling Laws for Looped Mixture of Experts*. Meta AI, `arXiv:2609.40316v1`.
- Chen et al. (2026). *Runge-Kutta Refinement for Pre-Norm Residual Networks*, `arXiv:2605.23872`.

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
