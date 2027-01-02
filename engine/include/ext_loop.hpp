// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// ext_loop.hpp — Shared types for the General External LoopMoE engine & orchestrator.
// Single canonical external-loop method: Norm-Matched MoE Layer-Mode Runge-Kutta RK2
// (clean-KV-anchored full-prefill RK2 over middle core [S..E] with GPU RMS slope matching,
// static decode graph reuse, and confidence-gated KV/SSM-shared external verification).
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace ext_loop {

// --------------------------------------------------------------------------
// Loop schedule resolved from GGUF metadata + LoopPolicy + CLI/API overrides.
// --------------------------------------------------------------------------
struct LoopSchedule {
    int         start_layer = 0;            // S — first looped layer index (inclusive)
    int         end_layer   = 0;            // E — last  looped layer index (inclusive)
    int         repeats     = 2;            // 2 = Norm-Matched RK2 loop active; 1 = 1pass baseline
    float       alpha       = 0.15f;        // RK2 slope blend weight (stored in GGUF/prefix key)
    std::string blend_mode  = "norm_match"; // norm_match | linear
    std::string preset_name = "rk2_layer";  // rk2_layer | 1pass

    int n_loop_layers() const { return end_layer >= start_layer ? (end_layer - start_layer + 1) : 0; }
};

// --------------------------------------------------------------------------
// KV cache storage precision (single-pass shared KV pool).
// --------------------------------------------------------------------------
enum class KvType {
    Auto, // Q8_0 if head_dim % 32 == 0 and RAM is tight, else F16
    F16,  // half-precision (default)
    Q8_0, // 8-bit quantized (requires head_dim % 32 == 0)
    F32   // debug precision
};

inline const char * kv_type_name(KvType t) {
    switch (t) {
        case KvType::F16:  return "f16";
        case KvType::Q8_0: return "q8_0";
        case KvType::F32:  return "f32";
        default:           return "auto";
    }
}

inline KvType parse_kv_type(const std::string & s) {
    if (s == "f16" || s == "F16")   return KvType::F16;
    if (s == "q8_0" || s == "Q8_0" || s == "q8") return KvType::Q8_0;
    if (s == "f32" || s == "F32")   return KvType::F32;
    return KvType::Auto;
}

// --------------------------------------------------------------------------
// Model metadata extracted from any standard or packed MoE GGUF.
// --------------------------------------------------------------------------
struct ModelMeta {
    std::string arch        = "generic"; // gemma4 | gpt-oss | mixtral | qwen2_moe | qwen3_moe | deepseek | olmoe | generic
    int   n_vocab   = 0;
    int   n_embd    = 0;
    int   n_head    = 0;      // query heads
    int   n_head_kv = 0;      // key/value heads (GQA)
    int   head_dim  = 0;      // key/value head dim
    int   n_layer   = 0;
    int   n_expert      = 0;  // routed experts per MoE layer (0 = dense)
    int   n_expert_used = 1;  // top-k routing
    float rope_theta = 10000.0f;
    std::string rope_scaling_type;       // "" | "none" | "linear" | "yarn"
    float rope_scale_factor = 1.0f;
    int   rope_orig_ctx     = 0;
    float eps         = 1e-5f;
    int   context_length = 4096;
    bool  has_qkv_bias = false;
    bool  qk_norm      = false;          // per-head RMSNorm on q/k
    bool  fused_qkv    = false;          // single attn_qkv.weight tensor present
    float attn_logit_softcap = 0.0f;     // optional tanh attention logit softcap
    int   sliding_window = 0;            // 0 = full causal attention
    int   sliding_window_pattern = 0;    // 0=none, 1=all, 2=alternating even (GPT-OSS), 3=explicit bool mask (Gemma 4)
    int   rope_mode      = 0;            // 0 = GGML_ROPE_TYPE_NORMAL, 2 = GGML_ROPE_TYPE_NEOX
    bool  swiglu_oai     = false;        // GPT-OSS clamped SwiGLU (alpha=1.702, limit=7.0)
    std::string ffn_act  = "silu";       // silu | swiglu_oai | gelu
    bool  use_v_norm     = false;        // parameter-free RMSNorm on V heads (Gemma 4)
    bool  tied_output    = false;        // output.weight absent; reuse token_embd.weight as LM head
    float embd_scale     = 1.0f;         // sqrt(n_embd) for Gemma, embedding_scale for Granite, else 1.0
    float residual_scale = 1.0f;         // optional residual branch multiplier (Granite-MoE)
    float logit_scale    = 1.0f;         // optional output logit divisor/scale (Granite-MoE)
    float attn_scale_override = 0.0f;    // >0 overrides 1/sqrt(head_dim) (Gemma 4 = 1.0, Granite)
    float final_logit_softcap = 0.0f;    // >0 applies tanh logit softcap (Gemma 4 = 30.0)
    int   head_dim_swa   = 0;            // SWA layer head_dim (0 = same as head_dim)
    float rope_theta_swa = 0.0f;         // SWA layer RoPE base (0 = same as rope_theta)
    int   rope_dim       = 0;            // full layer RoPE rotary dims (0 = head_dim)
    int   rope_dim_swa   = 0;            // SWA layer RoPE rotary dims (0 = head_dim_swa)
    bool  softmax_before_topk = false;   // softmax over all experts -> top-k -> renormalize
    int   expert_gating_func  = 0;       // 0=topk_softmax, 1=softmax, 2=sigmoid, 3=sqrt_softplus
    float expert_weights_scale = 1.0f;   // routed expert weight multiplier (e.g. DeepSeek-V3 = 2.5)
    bool  expert_weights_norm = true;    // renormalize top-k routing weights
    float expert_weights_norm_eps = 0.0f;// >0 adds eps to norm denom (DeepSeek-V4 / Inkling 2 = 1e-20)
    bool  router_bias_on_logits = false; // apply exp_probs_b to logits instead of probs
    bool  weight_before_ffn   = false;   // apply routing weight before expert MLP (Llama-4 MoE)
    int   n_expert_groups     = 0;       // >1 enables DeepSeek-V3/R1 grouped top-k routing
    int   n_group_used        = 0;       // number of expert groups selected per token
    float swiglu_clamp_exp    = 0.0f;    // >0 clamps SwiGLU expert activations (DeepSeek-V4 / GLM-5)
    bool  shared_expert  = false;        // always-on shared expert / parallel dense MLP
    bool  use_rope       = true;         // false for NoPE hybrid architectures (e.g. nemotron_h, jamba)

    // General Mamba-2 / SSM hyperparameters (zero for pure Transformer models)
    bool  has_ssm            = false;
    int   ssm_conv_kernel    = 0;        // d_conv
    int   ssm_inner_size     = 0;        // d_inner
    int   ssm_state_size     = 0;        // d_state
    int   ssm_time_step_rank = 0;        // n_ssm_head / dt_rank
    int   ssm_group_count    = 0;        // n_group
    float ssm_norm_eps       = 0.0f;     // grouped RMSNorm eps (0 -> fallback to eps)

    // Per-layer heterogeneous attention & hybrid sub-layer geometry (length n_layer)
    std::vector<bool>  layer_has_attn;
    std::vector<bool>  layer_has_ssm;
    std::vector<bool>  layer_has_ffn;
    std::vector<int>   layer_n_head_kv;
    std::vector<int>   layer_head_dim;
    std::vector<bool>  layer_is_swa;
    std::vector<bool>  layer_use_rope;
    std::vector<float> layer_rope_theta;
    std::vector<int>   layer_rope_dim;

    int max_kdim() const {
        int mx = std::max(0, n_head_kv) * std::max(0, head_dim);
        for (size_t i = 0; i < layer_n_head_kv.size() && i < layer_head_dim.size(); i++) {
            mx = std::max(mx, layer_n_head_kv[i] * layer_head_dim[i]);
        }
        return std::max(1, mx);
    }

    // Non-embedding parameter accounting (Meta AI arXiv:2609.40316v1, Appendix C.2)
    uint64_t n_params_total  = 0;
    uint64_t n_params_active = 0;
    std::vector<uint64_t> layer_active_params;

    std::string chat_template;
    LoopSchedule schedule;

    void validate(std::string & err) const;
};

// --------------------------------------------------------------------------
// Meta AI MoE Loop Scaling Law telemetry helpers (arXiv:2609.40316v1, Eqs. 7, 10)
// --------------------------------------------------------------------------
inline float moe_sparsity_ratio(const ModelMeta & meta) {
    if (meta.n_params_total > 0 && meta.n_params_active > 0) {
        return std::clamp((float) ((double) meta.n_params_active / (double) meta.n_params_total), 0.01f, 1.0f);
    }
    if (meta.n_expert > 0 && meta.n_expert_used > 0) {
        return std::clamp((float) meta.n_expert_used / (float) meta.n_expert, 0.01f, 1.0f);
    }
    return 1.0f;
}

inline float loop_law_geff(int R, float m) {
    if (R <= 1) return 0.0f;
    constexpr float kKappa1 = 0.3682f;
    constexpr float kKappa2 = 1.4037f;
    constexpr float kTheta  = 0.3286f;
    const float mc = std::clamp(m, 0.01f, 1.0f);
    const float scale = std::pow(mc, -kTheta);
    return (kKappa1 * scale) * (1.0f - std::exp(-(float)(R - 1) / (kKappa2 * scale)));
}

inline float loop_law_rho_eff(int R, float m) {
    return 1.0f + loop_law_geff(R, m);
}

inline int loop_law_optimal_R(const ModelMeta & meta) {
    (void) meta;
    return 2; // Canonical Norm-Matched Layer-Mode RK2 (2 stages per core layer at exact t=1.0)
}

// --------------------------------------------------------------------------
// Runtime parameters (CLI / Orchestrator / HTTP API).
// --------------------------------------------------------------------------
struct EngineParams {
    std::string model_path;
    std::string prompt;
    std::vector<int32_t> token_ids;
    bool use_chat_template = false;

    int   n_predict   = 128;
    int   ctx_size    = 0;               // 0 -> min(meta.context_length, 4096)
    int   batch_size  = 0;               // 0 -> auto (512 on CUDA, 64 on CPU, 32 on Vulkan)
    int   n_threads   = 0;               // 0 -> auto physical cores
    int   n_gpu_layers = -1;             // -1 auto, 0 = CPU-only, >0 forced
    int   gpu_device   = -1;             // -1 auto first GPU, >=0 explicit GPU index
    int   n_cpu_moe    = -1;             // -1 auto by VRAM, 0 all MoE eligible on GPU, >0 keep N expert layers on CPU
    std::string gpu_priority = "loop";   // loop (prioritize [S..E] experts on GPU) | sequential
    std::string kv_offload   = "auto";   // auto (match layer attn backend) | gpu | cpu
    std::vector<std::string> tensor_overrides; // PATTERN=CPU|GPU (like llama.cpp -ot)
    float vram_budget_frac = 0.85f;      // fraction of free VRAM usable (0.94 auto on CUDA)
    KvType kv_type    = KvType::F16;

    // Single canonical External Loop (Norm-Matched MoE Layer-Mode RK2 — always ON)
    std::string loop_mode       = "rk2"; // fixed External LoopMoE (rk2_layer)
    int   loop_start_override   = -1;    // --loop-start S (default floor(0.33*L))
    int   loop_end_override     = -1;    // --loop-end E   (default floor(0.67*L)-1)
    float loop_rk_beta          = 0.15f; // RK2 stage-2 slope blend weight at exact t=1.0
    bool  loop_rk_norm_match    = true;  // GPU per-token RMS matching ||kc|| = ||k1||
    float decode_rk2_margin     = 0.0f;  // >0 enables uncertainty-gated selective decode RK2 when Pass-0 (top1-top2) < thresh
    bool  single_pass           = false; // disabled: engine always runs external loop
    bool  enable_thinking       = false; // opt-in high-reasoning thinking channel in chat templates

    // Confidence-Gated KV-Shared External Reasoning Loop
    std::string verify_mode     = "auto"; // auto (default ON) | sc | refine | off
    int   verify_branches       = 3;     // total trajectories in SC mode (Pass 1 + N-1 branches)
    float verify_temp           = 0.6f;  // sampling temperature for diverse SC branches
    float verify_margin_thresh  = 3.0f;  // trigger external loop if Pass-1 mean_margin < thresh (<=0 always)

    // Sampling
    float temperature    = 0.8f;
    int   top_k          = 40;
    float top_p          = 0.9f;
    float min_p          = 0.05f;
    float repeat_penalty = 1.1f;
    uint32_t seed        = 42;
    bool  greedy         = false;
    bool  ignore_eos_stop = false;

    bool verbose      = false;
    bool quiet_logs   = false;           // suppress per-turn [ext_loop] stderr logs in interactive chat
    bool bench        = false;
    std::string dump_logits_path;
};

// --------------------------------------------------------------------------
// Execution step descriptor (used by schedule inspection & graph builder).
// --------------------------------------------------------------------------
struct ExecutionStep {
    int layer = 0;
    int pass  = 0;
    bool is_loopback = false;
    int64_t kv_slot = 0;
};

std::vector<ExecutionStep> build_schedule(const ModelMeta & meta, const LoopSchedule & s);

// --------------------------------------------------------------------------
// Telemetry — surfaced by --verbose, SSE events, and JSON responses.
// --------------------------------------------------------------------------
struct Telemetry {
    double load_ms        = 0.0;
    double prefill_ms     = 0.0;
    double decode_ms      = 0.0;
    int    tokens_prompt  = 0;
    int    tokens_decode  = 0;
    double sparsity_m     = 1.0;
    double law_gain_geff  = 0.0;
    double rho_eff        = 1.0;
    uint64_t n_params_total  = 0;
    uint64_t n_params_active = 0;
    size_t weight_bytes      = 0; // single-pass invariant
    size_t gpu_weight_bytes  = 0;
    size_t cpu_weight_bytes  = 0;
    size_t kv_bytes          = 0;
    int    gpu_kv_slots      = 0;
    int    virtual_kv_slots  = 0; // equals n_layer (shared single-pass KV pool)
    std::string kv_dtype     = "f16";
    std::string placement_report;
    std::string device_summary;
    std::string loop_method  = "rk2_layer";
    std::string loop_preset  = "rk2_layer";
    int    gpu_loop_layers   = 0; // looped core layers [S..E] resident on GPU Tensor Cores
    int    loop_repeats      = 2;
    int    loop_start        = 0;
    int    loop_end          = 0;
    float  loop_rk_beta      = 0.15f;
    bool   loop_rk_norm_match = true;
    int    gpu_layers_active = 0;
    // Free per-token decode confidence telemetry (computed from CPU logits in generate())
    double mean_margin       = 0.0; // mean (top1 - top2) logit margin
    double min_margin        = 0.0; // min  (top1 - top2) logit margin
    double mean_logprob      = 0.0; // mean log P(chosen_token)
    double mean_entropy      = 0.0; // mean Shannon entropy H(p) in nats
    int    low_conf_tokens   = 0;   // count of decoded tokens with (top1 - top2) < 1.5
    int    decode_rk2_hits   = 0;   // count of uncertain decode tokens refined via selective decode RK2
    // Confidence-Gated External Reasoning Loop telemetry (P0 / v3)
    bool   thought_truncated = false; // true iff Thinking-Budget Auto-Close fired during generate()
    bool   verify_triggered  = false;
    int    verify_branches   = 1;
    double verify_consensus  = 1.0; // winning cluster weight / total weight
    std::string verify_strategy = "none"; // none | gate_skip | sc | sc_judge | refine
    std::vector<int32_t> generated;
    std::vector<float>   last_logits;
};

// Per-token streaming callback. Return false to stop/cancel generation immediately.
using TokenCallback = std::function<bool(int32_t token_id, const Telemetry & tele)>;

} // namespace ext_loop
