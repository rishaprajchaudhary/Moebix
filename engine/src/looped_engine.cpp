// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// looped_engine.cpp — Single-Loop General External LoopMoE Inference Core.
//
// Canonical External Loop: Norm-Matched MoE Layer-Mode Runge-Kutta RK2
//   * Loads any frozen MoE GGUF once (single-pass weight-byte invariant)
//   * Hybrid GPU/CPU placement (loop core [S..E] prioritized on GPU Tensor Cores + Strata Tier-2b)
//   * AVX2 8x8 CPU_REPACK for host-resident MoE slabs (Q4_0, Q4_K, IQ4_NL, MXFP4)
//   * Single fused GGML prefill graph: [0..S-1] -> Clean Pass-0 KV [S..E] -> Layer-Mode RK2 [S..E]
//     with GPU per-token RMS slope matching (rms(k_rk2) = rms(k1), beta=0.15) -> [E+1..L-1]
//   * Static decode graph reuse via dynamic ggml_set_rows + 256-token T_bucket (Blackwell CUDA Graphs)
#include "looped_engine.hpp"
#include "orchestrator/loop_policy.hpp"

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>

namespace ext_loop {

namespace {

bool utf8_is_complete(const std::string & s) {
    if (s.empty()) return true;
    size_t i = s.size();
    size_t cont = 0;
    while (i > 0 && cont < 3 && (((unsigned char) s[i - 1] & 0xC0u) == 0x80u)) {
        i--;
        cont++;
    }
    if (i == 0) return true;
    const unsigned char lead = (unsigned char) s[i - 1];
    size_t expected = 1;
    if ((lead & 0x80u) == 0x00u)      expected = 1;
    else if ((lead & 0xE0u) == 0xC0u) expected = 2;
    else if ((lead & 0xF0u) == 0xE0u) expected = 3;
    else if ((lead & 0xF8u) == 0xF0u) expected = 4;
    else                              return true;
    return (s.size() - (i - 1)) >= expected;
}

std::string blk(int l) {
    char b[64];
    std::snprintf(b, sizeof(b), "blk.%d.", l);
    return std::string(b);
}

bool layer_uses_sliding_window(int layer, int sw, int pattern) {
    if (sw <= 0 || pattern == 0) return false;
    if (pattern == 2) return (layer % 2) == 0;
    return true;
}

struct LayerW {
    int layer = -1;
    // Per-layer sub-layer presence (general across pure Transformer, Hybrid SSM+Attn+MoE, etc.)
    bool  has_attn = true;
    bool  has_ssm  = false;
    bool  has_ffn  = true;
    // Per-layer heterogeneous attention geometry
    int   nhkv = 0, hd = 0, rope_dim = 0;
    float rope_theta = 10000.f;
    bool  is_swa = false;
    bool  use_rope = true;
    bool  qk_norm_full = false; // true when q_norm/k_norm have full {qdim}/{kdim} width (e.g. OLMoE)
    bool  k_eq_v = false;
    ggml_tensor * rope_freqs        = nullptr;
    // Attention & norms
    ggml_tensor * attn_norm_w       = nullptr;
    ggml_tensor * post_attn_norm_w  = nullptr;
    ggml_tensor * ffn_norm_w        = nullptr;
    ggml_tensor * pre_ffn_norm_2_w  = nullptr;
    ggml_tensor * post_ffn_norm_1_w = nullptr;
    ggml_tensor * post_ffn_norm_2_w = nullptr;
    ggml_tensor * post_ffn_norm_w   = nullptr;
    ggml_tensor * layer_out_scale   = nullptr;
    ggml_tensor * q_proj = nullptr, * k_proj = nullptr, * v_proj = nullptr;
    ggml_tensor * q_bias = nullptr, * k_bias = nullptr, * v_bias = nullptr;
    bool  fused_qkv = false;
    ggml_tensor * qkv = nullptr;
    int   qdim = 0, kdim = 0, vdim = 0;
    ggml_tensor * q_norm_w = nullptr, * k_norm_w = nullptr;
    ggml_tensor * attn_out = nullptr, * attn_out_bias = nullptr;
    // Mamba-2 SSM sub-layer weights
    ggml_tensor * ssm_in       = nullptr;
    ggml_tensor * ssm_conv1d   = nullptr;
    ggml_tensor * ssm_conv1d_b = nullptr;
    ggml_tensor * ssm_dt_b     = nullptr;
    ggml_tensor * ssm_a        = nullptr;
    ggml_tensor * ssm_d        = nullptr;
    ggml_tensor * ssm_norm     = nullptr;
    ggml_tensor * ssm_out      = nullptr;
    // Dense FFN
    bool  moe = false;
    bool  relu2_moe = false;
    bool  relu2_dense = false;
    ggml_tensor * gate = nullptr, * up = nullptr, * down = nullptr;
    ggml_tensor * up_bias_d = nullptr, * down_bias_d = nullptr;
    int   ffn_dim = 0;
    // Sparse MoE FFN
    int   n_expert = 0, n_expert_used = 0, expert_ffn = 0;
    ggml_tensor * router       = nullptr;
    ggml_tensor * router_scale = nullptr;
    ggml_tensor * router_bias  = nullptr;
    ggml_tensor * exp_probs_b  = nullptr;
    ggml_tensor * gate_up_slab = nullptr, * gate_up_bias = nullptr;
    ggml_tensor * gate_slab    = nullptr, * up_slab = nullptr, * down_slab = nullptr;
    ggml_tensor * down_scale   = nullptr;
    ggml_tensor * gate_bias    = nullptr, * up_bias = nullptr, * down_bias = nullptr;
    // Always-on shared expert / parallel dense MLP
    bool  has_shared = false;
    bool  relu2_shared = false;
    ggml_tensor * gate_sh = nullptr, * up_sh = nullptr, * down_sh = nullptr;
    ggml_tensor * shared_gate_inp = nullptr;
    // Attention sinks (GPT-OSS)
    std::vector<float> sinks;
};

struct TokenConf {
    float margin  = 0.0f; // top1 - top2 logit gap
    float logprob = 0.0f; // log P(chosen)
    float entropy = 0.0f; // Shannon entropy H(p) in nats
};

// Fast Pass-0 (top1 - top2) logit margin scan for uncertainty-gated selective decode RK2.
float quick_top2_margin(const std::vector<float> & logits) {
    const int V = (int) logits.size();
    if (V < 2) return 1e9f;
    float m1 = -INFINITY, m2 = -INFINITY;
    const float * lp = logits.data();
    for (int i = 0; i < V; i++) {
        const float v = lp[i];
        if (v > m1)      { m2 = m1; m1 = v; }
        else if (v > m2) { m2 = v; }
    }
    return (std::isfinite(m1) && std::isfinite(m2)) ? (m1 - m2) : 1e9f;
}

// Exact single-token confidence from raw logits before sampling mutates them (~0.05 ms/token).
// Uses max1 - 20 cutoff (exp(-20) ~ 2e-9) so 99.9% of vocab skips expf() with <1e-7 error.
TokenConf eval_token_confidence(const std::vector<float> & logits, int32_t chosen) {
    TokenConf tc;
    const int V = (int) logits.size();
    if (V <= 0) return tc;
    const float * lp = logits.data();
    float m1 = -INFINITY, m2 = -INFINITY;
    for (int i = 0; i < V; i++) {
        const float v = lp[i];
        if (v > m1) { m2 = m1; m1 = v; }
        else if (v > m2) { m2 = v; }
    }
    if (!std::isfinite(m1)) return tc;
    tc.margin = std::isfinite(m2) ? (m1 - m2) : 20.0f;

    const float cut = m1 - 20.0f;
    double sum_e = 0.0, sum_e_d = 0.0;
    for (int i = 0; i < V; i++) {
        const float v = lp[i];
        if (v > cut) {
            const double d = (double)(v - m1);
            const double e = std::exp(d);
            sum_e   += e;
            sum_e_d += e * d;
        }
    }
    if (sum_e > 0.0) {
        const double log_se = std::log(sum_e);
        const double logZ   = (double) m1 + log_se;
        const float cv = (chosen >= 0 && chosen < V) ? lp[chosen] : m1;
        tc.logprob = (float) std::max(-20.0, (double) cv - logZ);
        tc.entropy = (float) std::max(0.0, log_se - (sum_e_d / sum_e));
    }
    return tc;
}

int32_t sample_token(std::vector<float> & logits, const EngineParams & p,
                     const std::vector<int32_t> & history, std::mt19937 & rng,
                     std::vector<uint32_t> & seen_stamp, uint32_t & seen_gen) {
    const int V = (int) logits.size();
    if (V <= 0) return 0;

    if (p.repeat_penalty != 1.0f && p.repeat_penalty > 0.0f && !history.empty()) {
        if ((int) seen_stamp.size() < V) seen_stamp.assign((size_t) V, 0);
        if (++seen_gen == 0) {
            std::fill(seen_stamp.begin(), seen_stamp.end(), 0);
            seen_gen = 1;
        }
        const float rp = p.repeat_penalty;
        const float inv_rp = 1.0f / rp;
        for (int32_t id : history) {
            if (id < 0 || id >= V || seen_stamp[(size_t) id] == seen_gen) continue;
            seen_stamp[(size_t) id] = seen_gen;
            float & v = logits[(size_t) id];
            if (v > 0.0f) v *= inv_rp;
            else          v *= rp;
        }
    }

    if (p.greedy || p.temperature <= 0.0f) {
        int best = 0;
        float bv = -INFINITY;
        const float * lp = logits.data();
        for (int i = 0; i < V; i++) {
            const float v = lp[i];
            if (v > bv) { bv = v; best = i; }
        }
        return best;
    }

    for (float & x : logits) if (std::isnan(x)) x = -INFINITY;
    const float inv_t = 1.0f / p.temperature;
    for (float & x : logits) x *= inv_t;

    float mx = *std::max_element(logits.begin(), logits.end());
    std::vector<int> idx;
    idx.reserve((size_t) std::min(V, 4096));
    if (p.min_p > 0.0f && p.min_p < 1.0f) {
        const float thr = mx + std::log(p.min_p);
        for (int i = 0; i < V; i++) {
            if (logits[i] >= thr) idx.push_back(i);
        }
    } else {
        idx.resize((size_t) V);
        for (int i = 0; i < V; i++) idx[i] = i;
    }
    if (idx.empty()) return 0;

    int K = (int) idx.size();
    if (p.top_k > 0 && p.top_k < K) {
        std::partial_sort(idx.begin(), idx.begin() + p.top_k, idx.end(),
            [&](int a, int b) { return logits[a] > logits[b]; });
        idx.resize((size_t) p.top_k);
        K = p.top_k;
    } else {
        std::sort(idx.begin(), idx.end(),
            [&](int a, int b) { return logits[a] > logits[b]; });
    }

    mx = logits[idx[0]];
    if (!std::isfinite(mx)) return idx[0];

    std::vector<float> probs((size_t) K, 0.0f);
    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        const float v = logits[idx[(size_t) k]];
        if (!std::isfinite(v)) break;
        probs[(size_t) k] = std::exp(v - mx);
        sum += probs[(size_t) k];
    }
    if (!(sum > 0.0f)) return idx[0];

    int keep_k = K;
    if (p.top_p < 1.0f) {
        float acc_p = 0.0f;
        for (int k = 0; k < K; k++) {
            acc_p += probs[(size_t) k] / sum;
            if (acc_p >= p.top_p) { keep_k = k + 1; break; }
        }
    }

    float kept_sum = 0.0f;
    for (int k = 0; k < keep_k; k++) kept_sum += probs[(size_t) k];
    if (!(kept_sum > 0.0f)) return idx[0];

    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    float r = uni(rng) * kept_sum;
    float acc = 0.0f;
    for (int k = 0; k < keep_k; k++) {
        acc += probs[(size_t) k];
        if (r <= acc) return idx[(size_t) k];
    }
    return idx[(size_t) (keep_k - 1)];
}

} // namespace

// ================================================================ Impl ========
struct LoopedEngine::Impl {
    // Weights split across GPU VRAM, AVX2 CPU_REPACK, and standard CPU host buffers
    ggml_context         * wctx_gpu    = nullptr;
    ggml_backend_buffer_t  wbuf_gpu    = nullptr;
    ggml_context         * wctx_cpu    = nullptr;
    ggml_backend_buffer_t  wbuf_cpu    = nullptr;
    ggml_context         * wctx_repack = nullptr;
    ggml_backend_buffer_t  wbuf_repack = nullptr;

    ggml_context         * sctx = nullptr; // pinned host staging tensors
    ggml_backend_buffer_t  sbuf = nullptr;
    ggml_context         * gctx = nullptr; // prefill graph arena
    ggml_context         * dctx = nullptr; // persistent static decode graph arena (CUDA Graph reuse)
    struct ggml_cgraph   * decode_gf = nullptr;
    int                    decode_cached_T_used = -1;
    bool                   decode_graph_ready   = false;

    void invalidate_decode_graph() { decode_graph_ready = false; }

    KVSlotManager kv_mgr;
    std::map<std::string, ggml_tensor *> tensors;

    // Geometry
    int n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0, n_layer = 0;
    int n_vocab = 0, qdim = 0, kdim = 0;
    int T_max = 0, B_max = 1;
    int gpu_layers = 0;
    float eps = 1e-5f, rope_theta = 10000.f;
    int   rope_mode = 0;
    int   rope_n_ctx_orig = 0;
    float rope_freq_scale  = 1.0f;
    float rope_ext_factor  = 0.0f;
    float rope_attn_factor = 1.0f;
    bool  swiglu_oai = false;
    std::string ffn_act = "silu";
    bool  use_rope   = true;
    bool  use_v_norm = false;
    bool  has_ssm    = false;
    int   ssm_conv_kernel    = 0;
    int   ssm_inner_size     = 0;
    int   ssm_state_size     = 0;
    int   ssm_time_step_rank = 0;
    int   ssm_group_count    = 0;
    float ssm_norm_eps       = 0.0f;
    bool  softmax_before_topk = false;
    int   expert_gating_func = 0;
    float expert_weights_scale = 1.0f;
    bool  expert_weights_norm = true;
    float expert_weights_norm_eps = 0.0f;
    bool  router_bias_on_logits = false;
    bool  weight_before_ffn = false;
    int   n_expert_groups = 0;
    int   n_group_used = 0;
    float swiglu_clamp_exp = 0.0f;
    float embd_scale = 1.0f;
    float residual_scale = 1.0f;
    float logit_scale = 1.0f;
    float attn_scale_override = 0.0f;
    float final_logit_softcap = 0.0f;
    float attn_logit_softcap = 0.0f;
    int   sliding_window = 0;
    int   sliding_window_pattern = 0;

    // Resolved layers / global weights
    std::vector<LayerW> layers;
    ggml_tensor * tok_embd   = nullptr;
    ggml_tensor * out_norm_w = nullptr;
    ggml_tensor * head_w     = nullptr;

    // Minimal pinned staging tensors
    ggml_tensor * st_mask    = nullptr; // {T_max * B_max_pad} F16 (causal mask)
    ggml_tensor * st_mask_sw = nullptr; // {T_max * B_max_pad} F16 (sliding-window causal mask)
    std::vector<ggml_tensor *> st_sinks;
    ggml_tensor * st_logits  = nullptr; // {V} F32
    ggml_tensor * tok_t      = nullptr; // {B_max} I32
    ggml_tensor * pos_t      = nullptr; // {B_max} I32
    ggml_tensor * pos_i64_t  = nullptr; // {B_max} I64 (for dynamic ggml_set_rows KV writes)

    // Mamba-2 SSM recurrent state buffers (GPU or CPU matching ssm_in) + prefix snapshots
    ggml_context         * ssm_gpu_ctx = nullptr;
    ggml_backend_buffer_t  ssm_gpu_buf = nullptr;
    ggml_context         * ssm_cpu_ctx = nullptr;
    ggml_backend_buffer_t  ssm_cpu_buf = nullptr;
    std::vector<ggml_tensor *> ssm_conv_states; // per layer: {d_conv-1, d_conv_ch} F32 or nullptr
    std::vector<ggml_tensor *> ssm_states;      // per layer: {d_state * d_inner, 1} F32 or nullptr
    ggml_tensor * ssm_ids_gpu = nullptr;        // {1} I32 = {0} on GPU (avoids H2D sync on CUDA decode)
    ggml_tensor * ssm_ids_cpu = nullptr;        // {1} I32 = {0} on CPU
    std::vector<std::vector<uint8_t>> snap_ssm_conv;
    std::vector<std::vector<uint8_t>> snap_ssm_state;
    int snap_ssm_pos = -1;

    void clear_ssm_states() {
        if (ssm_gpu_buf) ggml_backend_buffer_clear(ssm_gpu_buf, 0);
        if (ssm_cpu_buf) ggml_backend_buffer_clear(ssm_cpu_buf, 0);
        // ssm_ids_gpu / ssm_ids_cpu are already 0 after clear!
    }
    void invalidate_ssm_snapshot() {
        snap_ssm_pos = -1;
        snap_ssm_conv.clear();
        snap_ssm_state.clear();
    }
    void snapshot_ssm_states(int pos) {
        if (!has_ssm) return;
        snap_ssm_conv.resize((size_t) n_layer);
        snap_ssm_state.resize((size_t) n_layer);
        for (int l = 0; l < n_layer; l++) {
            if (ssm_conv_states[(size_t) l]) {
                const size_t nb = ggml_nbytes(ssm_conv_states[(size_t) l]);
                snap_ssm_conv[(size_t) l].resize(nb);
                ggml_backend_tensor_get(ssm_conv_states[(size_t) l], snap_ssm_conv[(size_t) l].data(), 0, nb);
            }
            if (ssm_states[(size_t) l]) {
                const size_t nb = ggml_nbytes(ssm_states[(size_t) l]);
                snap_ssm_state[(size_t) l].resize(nb);
                ggml_backend_tensor_get(ssm_states[(size_t) l], snap_ssm_state[(size_t) l].data(), 0, nb);
            }
        }
        snap_ssm_pos = pos;
    }
    bool restore_ssm_states(int expected_pos) {
        if (!has_ssm || snap_ssm_pos != expected_pos) return false;
        if ((int) snap_ssm_conv.size() != n_layer || (int) snap_ssm_state.size() != n_layer) return false;
        for (int l = 0; l < n_layer; l++) {
            if (ssm_conv_states[(size_t) l] && !snap_ssm_conv[(size_t) l].empty()) {
                ggml_backend_tensor_set(ssm_conv_states[(size_t) l], snap_ssm_conv[(size_t) l].data(), 0, snap_ssm_conv[(size_t) l].size());
            }
            if (ssm_states[(size_t) l] && !snap_ssm_state[(size_t) l].empty()) {
                ggml_backend_tensor_set(ssm_states[(size_t) l], snap_ssm_state[(size_t) l].data(), 0, snap_ssm_state[(size_t) l].size());
            }
        }
        return true;
    }

    // Scheduler & scratch
    ggml_backend_sched_t sched = nullptr;
    std::vector<std::pair<ggml_tensor *, ggml_backend_t>> pins_buf;
    std::vector<ggml_tensor *> roots_buf;
    std::vector<uint32_t> seen_stamp;
    uint32_t seen_gen = 0;
    bool has_hd512 = false;
    bool has_swa   = false;
    int  S_eff = 0, E_eff = 0, R_eff = 2;
    bool ctx_overflow = false;
    std::mt19937 rng{42};

    std::vector<bool> layer_attn_on_gpu;
    std::vector<bool> layer_exps_on_gpu;

    std::vector<bool> build_kv_slot_layout(const std::string & kv_offload) const {
        const bool force_gpu = (kv_offload == "gpu");
        const bool force_cpu = (kv_offload == "cpu");
        std::vector<bool> layout((size_t) std::max(1, n_layer), false);
        for (int l = 0; l < n_layer; l++) {
            if (l < (int) layers.size() && !layers[(size_t) l].has_attn) {
                layout[(size_t) l] = false;
                continue;
            }
            if (force_cpu)      layout[(size_t) l] = false;
            else if (force_gpu) layout[(size_t) l] = true;
            else                layout[(size_t) l] = (l < (int) layer_attn_on_gpu.size()) ? layer_attn_on_gpu[(size_t) l] : false;
        }
        return layout;
    }

    std::vector<int> build_kv_slot_kdims() const {
        std::vector<int> kds((size_t) std::max(1, n_layer), kdim);
        for (int l = 0; l < n_layer; l++) {
            if (l < (int) layers.size()) {
                kds[(size_t) l] = layers[(size_t) l].has_attn ? layers[(size_t) l].kdim : 0;
            }
        }
        return kds;
    }

    int fill_attn_masks_data(int pos, int B, int T_used, bool need_causal, bool need_sw) const {
        const int B_pad = (B > 1) ? ((B + 63) & ~63) : 1;
        if (!need_causal && !need_sw) return B_pad;
        const ggml_fp16_t h_zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t h_ninf = ggml_fp32_to_fp16(-INFINITY);
        if (need_causal) {
            ggml_fp16_t * dst = (ggml_fp16_t *) st_mask->data;
            for (int b = 0; b < B; b++) {
                ggml_fp16_t * row = dst + (size_t) b * (size_t) T_used;
                const int hi = std::min(pos + b + 1, T_used);
                std::fill_n(row, hi, h_zero);
                if (hi < T_used) std::fill_n(row + hi, T_used - hi, h_ninf);
            }
            if (B < B_pad) {
                std::fill_n(dst + (size_t) B * (size_t) T_used,
                            (size_t)(B_pad - B) * (size_t) T_used, h_ninf);
            }
        }
        if (need_sw) {
            ggml_fp16_t * dst = (ggml_fp16_t *) st_mask_sw->data;
            for (int b = 0; b < B; b++) {
                ggml_fp16_t * row = dst + (size_t) b * (size_t) T_used;
                const int q_pos = pos + b;
                const int lo = std::clamp(q_pos - sliding_window + 1, 0, T_used);
                const int hi = std::clamp(q_pos + 1, lo, T_used);
                if (lo > 0) std::fill_n(row, lo, h_ninf);
                if (hi > lo) std::fill_n(row + lo, hi - lo, h_zero);
                if (hi < T_used) std::fill_n(row + hi, T_used - hi, h_ninf);
            }
            if (B < B_pad) {
                std::fill_n(dst + (size_t) B * (size_t) T_used,
                            (size_t)(B_pad - B) * (size_t) T_used, h_ninf);
            }
        }
        return B_pad;
    }

    void fill_attn_masks(ggml_context * c, int pos, int B, int T_used,
                         bool need_causal, bool need_sw,
                         ggml_tensor *& mask_causal, ggml_tensor *& mask_sw) const {
        mask_causal = nullptr;
        mask_sw     = nullptr;
        if (!need_causal && !need_sw) return;
        const int B_pad = fill_attn_masks_data(pos, B, T_used, need_causal, need_sw);
        if (need_causal) mask_causal = ggml_view_2d(c, st_mask,    T_used, B_pad, (size_t) T_used * sizeof(ggml_fp16_t), 0);
        if (need_sw)     mask_sw     = ggml_view_2d(c, st_mask_sw, T_used, B_pad, (size_t) T_used * sizeof(ggml_fp16_t), 0);
    }

    template <typename PinFn>
    ggml_tensor * apply_glu(ggml_context * c, ggml_tensor * g, ggml_tensor * u,
                            ggml_backend_t be, PinFn && pin_op, float clamp_limit = 0.0f) const {
        if (ffn_act == "swiglu_oai" || swiglu_oai) {
            ggml_tensor * out = ggml_swiglu_oai(c, g, u, 1.702f, 7.0f);
            pin_op(out, be);
            return out;
        }
        if (ffn_act == "gelu") {
            ggml_tensor * out = ggml_geglu_split(c, g, u);
            pin_op(out, be);
            return out;
        }
        if (ffn_act == "relu") {
            ggml_tensor * out = ggml_reglu_split(c, g, u);
            pin_op(out, be);
            return out;
        }
        if (clamp_limit > 1e-6f) {
            ggml_tensor * out = ggml_swiglu_clamp(c, g, u, clamp_limit);
            pin_op(out, be);
            return out;
        }
        ggml_tensor * out = ggml_swiglu_split(c, g, u);
        pin_op(out, be);
        return out;
    }

    // Unified single-layer graph builder supporting all GGML MoE architectures.
    // sublayer_mode: 0 = full block, 1 = SSM/Attn only, 2 = FFN/MoE only (for combined Hybrid SSM+MoE RK2).
    ggml_tensor * append_layer_graph(ggml_context * c,
                                     ggml_backend_t gpu_be,
                                     ggml_backend_t cpu_be,
                                     ggml_tensor * h_cur,
                                     int layer,
                                     ggml_tensor * pos_view,
                                     ggml_tensor * mask_causal,
                                     ggml_tensor * mask_sw,
                                     int pos,
                                     int B,
                                     int T_used,
                                     bool shared_kv_read,
                                     std::vector<ggml_tensor *> & roots,
                                     std::vector<std::pair<ggml_tensor *, ggml_backend_t>> & pins,
                                     ggml_tensor * pos_i64_view = nullptr,
                                     int sublayer_mode = 0) {
        auto pin_op = [&](ggml_tensor * t, ggml_backend_t be) {
            if (gpu_be && t && be) pins.emplace_back(t, be);
        };
        auto slab_be = [&](ggml_tensor * t) -> ggml_backend_t {
            if (!gpu_be || !t || !t->buffer) return cpu_be;
            if (wbuf_repack && t->buffer == wbuf_repack) return cpu_be;
            return ggml_backend_buffer_is_host(t->buffer) ? cpu_be : gpu_be;
        };

        LayerW & lw = layers[(size_t) layer];
        const int E = n_embd, nh = n_head;
        const int nhkv_l = lw.nhkv > 0 ? lw.nhkv : n_head_kv;
        const int hd_l   = lw.hd   > 0 ? lw.hd   : head_dim;
        const int qdim_l = lw.qdim > 0 ? lw.qdim : (nh * hd_l);
        const int kdim_l = lw.kdim > 0 ? lw.kdim : (nhkv_l * hd_l);
        const int rdim_l = lw.rope_dim > 0 ? lw.rope_dim : hd_l;
        const float rth_l = lw.rope_theta > 0.0f ? lw.rope_theta : rope_theta;
        const float attn_scale = (attn_scale_override > 0.0f) ? attn_scale_override : (1.0f / std::sqrt((float) hd_l));

        ggml_backend_t attn_be = (gpu_be && layer < (int) layer_attn_on_gpu.size() && layer_attn_on_gpu[(size_t) layer])
                               ? gpu_be : cpu_be;
        ggml_backend_t exp_be  = (gpu_be && layer < (int) layer_exps_on_gpu.size() && layer_exps_on_gpu[(size_t) layer])
                               ? gpu_be : cpu_be;

        ggml_tensor * h_after_attn = h_cur;

        // ---------------- Mamba-2 SSM Sub-Layer (Hybrid SSM+Attn+MoE) -------
        if (sublayer_mode != 2 && lw.has_ssm) {
            ggml_backend_t ssm_be = slab_be(lw.ssm_in);
            const int64_t d_conv    = ssm_conv_kernel;
            const int64_t d_inner   = ssm_inner_size;
            const int64_t d_state   = ssm_state_size;
            const int64_t n_ssm_hd  = ssm_time_step_rank;
            const int64_t ssm_hdim  = d_inner / n_ssm_hd;
            const int64_t n_group   = ssm_group_count;
            const int64_t d_conv_ch = d_inner + 2 * n_group * d_state;
            const size_t  es        = sizeof(float);

            ggml_tensor * sn0 = ggml_rms_norm(c, h_after_attn, eps);
            ggml_tensor * sn  = ggml_mul(c, sn0, lw.attn_norm_w);
            pin_op(sn0, ssm_be); pin_op(sn, ssm_be);

            ggml_tensor * zxBCdt = ggml_mul_mat(c, lw.ssm_in, sn); // {d_in_proj, B}
            pin_op(zxBCdt, ssm_be);
            zxBCdt = ggml_reshape_3d(c, zxBCdt, zxBCdt->ne[0], B, 1);

            ggml_tensor * z   = ggml_view_4d(c, zxBCdt, ssm_hdim, n_ssm_hd, B, 1,
                                             (size_t) ssm_hdim * zxBCdt->nb[0], zxBCdt->nb[1], zxBCdt->nb[2], 0);
            ggml_tensor * xBC = ggml_view_3d(c, zxBCdt, d_conv_ch, B, 1,
                                             zxBCdt->nb[1], zxBCdt->nb[2], (size_t) d_inner * es);
            ggml_tensor * dt  = ggml_view_3d(c, zxBCdt, n_ssm_hd, B, 1,
                                             zxBCdt->nb[1], zxBCdt->nb[2],
                                             (size_t)(2 * d_inner + 2 * n_group * d_state) * es);

            // Causal 1D depthwise convolution + recurrent conv_state update
            ggml_tensor * conv_s    = ggml_reshape_3d(c, ssm_conv_states[(size_t) layer], d_conv - 1, d_conv_ch, 1);
            ggml_tensor * xBC_t     = ggml_transpose(c, xBC);
            ggml_tensor * conv_x    = ggml_concat(c, conv_s, xBC_t, 0);
            pin_op(conv_x, ssm_be);
            ggml_tensor * last_conv = ggml_view_3d(c, conv_x, d_conv - 1, d_conv_ch, 1,
                                                   conv_x->nb[1], conv_x->nb[2], (size_t) B * conv_x->nb[0]);
            ggml_tensor * conv_upd  = ggml_cpy(c, last_conv, conv_s);
            pin_op(conv_upd, ssm_be);
            roots.push_back(conv_upd);

            xBC = ggml_ssm_conv(c, conv_x, lw.ssm_conv1d);
            pin_op(xBC, ssm_be);
            if (lw.ssm_conv1d_b) { xBC = ggml_add(c, xBC, lw.ssm_conv1d_b); pin_op(xBC, ssm_be); }
            xBC = ggml_silu(c, xBC);
            pin_op(xBC, ssm_be);

            // State-space associative scan + recurrent ssm_state update
            ggml_tensor * x   = ggml_view_4d(c, xBC, ssm_hdim, n_ssm_hd, B, 1,
                                             (size_t) ssm_hdim * xBC->nb[0], xBC->nb[1], xBC->nb[2], 0);
            ggml_tensor * B_t = ggml_view_4d(c, xBC, d_state, n_group, B, 1,
                                             (size_t) d_state * xBC->nb[0], xBC->nb[1], xBC->nb[2],
                                             (size_t) d_inner * es);
            ggml_tensor * C_t = ggml_view_4d(c, xBC, d_state, n_group, B, 1,
                                             (size_t) d_state * xBC->nb[0], xBC->nb[1], xBC->nb[2],
                                             (size_t)(d_inner + n_group * d_state) * es);

            ggml_tensor * dt_c = ggml_cont(c, dt);
            pin_op(dt_c, ssm_be);
            dt_c = ggml_add(c, dt_c, lw.ssm_dt_b);
            pin_op(dt_c, ssm_be);

            ggml_tensor * ssm_4d  = ggml_reshape_4d(c, ssm_states[(size_t) layer], d_state, ssm_hdim, n_ssm_hd, 1);
            ggml_tensor * ids_t   = (ssm_be == gpu_be && ssm_ids_gpu) ? ssm_ids_gpu : ssm_ids_cpu;
            ggml_tensor * y_ssm   = ggml_ssm_scan(c, ssm_4d, x, dt_c, lw.ssm_a, B_t, C_t, ids_t, /*K=*/1);
            pin_op(y_ssm, ssm_be);

            const int64_t D         = d_state * d_inner;
            const size_t  state_off = (size_t) ggml_nelements(x) * ggml_element_size(x);
            ggml_tensor * new_s     = ggml_view_1d(c, y_ssm, D, state_off);
            ggml_tensor * dst_s     = ggml_view_1d(c, ssm_states[(size_t) layer], D, 0);
            ggml_tensor * ssm_upd   = ggml_cpy(c, new_s, dst_s);
            pin_op(ssm_upd, ssm_be);
            roots.push_back(ssm_upd);

            ggml_tensor * y  = ggml_view_4d(c, y_ssm, ssm_hdim, n_ssm_hd, B, 1,
                                            x->nb[1], (size_t) n_ssm_hd * x->nb[1], (size_t) B * n_ssm_hd * x->nb[1], 0);
            ggml_tensor * xd = ggml_mul(c, x, lw.ssm_d);
            pin_op(xd, ssm_be);
            y = ggml_add(c, y, xd);
            pin_op(y, ssm_be);
            ggml_tensor * z_c = ggml_cont(c, z);
            pin_op(z_c, ssm_be);
            y = ggml_swiglu_split(c, z_c, y);
            pin_op(y, ssm_be);

            if (lw.ssm_norm) {
                const float seps = (ssm_norm_eps > 0.0f) ? ssm_norm_eps : eps;
                y = ggml_reshape_4d(c, y, d_inner / n_group, n_group, B, 1);
                ggml_tensor * yn = ggml_rms_norm(c, y, seps);
                y = ggml_mul(c, yn, lw.ssm_norm);
                pin_op(yn, ssm_be); pin_op(y, ssm_be);
            }
            y = ggml_reshape_2d(c, y, d_inner, B);
            ggml_tensor * ssm_o = ggml_mul_mat(c, lw.ssm_out, y);
            pin_op(ssm_o, ssm_be);
            if (std::fabs(residual_scale - 1.0f) > 1e-6f) { ssm_o = ggml_scale(c, ssm_o, residual_scale); pin_op(ssm_o, ssm_be); }
            h_after_attn = ggml_add(c, h_after_attn, ssm_o);
            pin_op(h_after_attn, ssm_be);
        }

        // ---------------- Attention -----------------------------------------
        if (sublayer_mode != 2 && lw.has_attn) {
        ggml_tensor * n0 = ggml_rms_norm(c, h_after_attn, eps);
        ggml_tensor * n  = ggml_mul(c, n0, lw.attn_norm_w);
        pin_op(n0, attn_be); pin_op(n, attn_be);

        ggml_tensor * q_raw = nullptr, * k_raw = nullptr, * v_raw = nullptr;
        if (lw.fused_qkv) {
            ggml_tensor * qkv = ggml_mul_mat(c, lw.qkv, n);
            pin_op(qkv, attn_be);
            const size_t es = sizeof(float);
            q_raw = ggml_view_2d(c, qkv, qdim_l, B, qkv->nb[1], 0);
            if (!shared_kv_read) {
                k_raw = ggml_view_2d(c, qkv, kdim_l, B, qkv->nb[1], (size_t) qdim_l * es);
                v_raw = ggml_view_2d(c, qkv, kdim_l, B, qkv->nb[1], (size_t)(qdim_l + kdim_l) * es);
            }
        } else {
            q_raw = ggml_mul_mat(c, lw.q_proj, n);
            pin_op(q_raw, attn_be);
            if (!shared_kv_read) {
                k_raw = ggml_mul_mat(c, lw.k_proj, n);
                pin_op(k_raw, attn_be);
                if (lw.k_eq_v || !lw.v_proj) {
                    v_raw = k_raw;
                } else {
                    v_raw = ggml_mul_mat(c, lw.v_proj, n);
                    pin_op(v_raw, attn_be);
                }
            }
        }
        if (lw.q_bias) { q_raw = ggml_add(c, q_raw, lw.q_bias); pin_op(q_raw, attn_be); }
        if (!shared_kv_read) {
            if (lw.k_bias) { k_raw = ggml_add(c, k_raw, lw.k_bias); pin_op(k_raw, attn_be); }
            if (lw.v_bias && !lw.k_eq_v) { v_raw = ggml_add(c, v_raw, lw.v_bias); pin_op(v_raw, attn_be); }
        }

        ggml_tensor * q_in = nullptr;
        if (lw.q_norm_w && lw.qk_norm_full) {
            // Full-width QK-Norm (e.g. OLMoE: RMSNorm over full {qdim} before head reshape)
            ggml_tensor * nr = ggml_rms_norm(c, q_raw, eps);
            ggml_tensor * qn = ggml_mul(c, nr, lw.q_norm_w);
            pin_op(nr, attn_be); pin_op(qn, attn_be);
            q_in = ggml_reshape_3d(c, qn, hd_l, nh, B);
        } else {
            ggml_tensor * q_3d = ggml_reshape_3d(c, q_raw, hd_l, nh, B);
            q_in = q_3d;
            if (lw.q_norm_w) {
                ggml_tensor * nr = ggml_rms_norm(c, q_3d, eps);
                q_in = ggml_mul(c, nr, lw.q_norm_w);
                pin_op(nr, attn_be); pin_op(q_in, attn_be);
            }
        }
        ggml_tensor * q_rope = q_in;
        if (lw.use_rope) {
            q_rope = ggml_rope_ext(c, q_in, pos_view, lw.rope_freqs,
                    rdim_l, rope_mode, rope_n_ctx_orig, rth_l,
                    rope_freq_scale, rope_ext_factor, rope_attn_factor, 32.f, 1.f);
            pin_op(q_rope, attn_be);
        }

        ggml_tensor * kv_slot_k = kv_mgr.key_slot(layer);
        ggml_tensor * kv_slot_v = kv_mgr.val_slot(layer);
        const size_t kv_row_b   = kv_mgr.row_bytes(layer);
        const size_t kv_hd_b    = ggml_row_size(kv_mgr.ggml_kv_type(), hd_l);

        if (!shared_kv_read) {
            ggml_tensor * k_in = nullptr;
            if (lw.k_norm_w && lw.qk_norm_full) {
                ggml_tensor * nr = ggml_rms_norm(c, k_raw, eps);
                ggml_tensor * kn = ggml_mul(c, nr, lw.k_norm_w);
                pin_op(nr, attn_be); pin_op(kn, attn_be);
                k_in = ggml_reshape_3d(c, kn, hd_l, nhkv_l, B);
            } else {
                ggml_tensor * k_3d = ggml_reshape_3d(c, k_raw, hd_l, nhkv_l, B);
                k_in = k_3d;
                if (lw.k_norm_w) {
                    ggml_tensor * nr = ggml_rms_norm(c, k_3d, eps);
                    k_in = ggml_mul(c, nr, lw.k_norm_w);
                    pin_op(nr, attn_be); pin_op(k_in, attn_be);
                }
            }
            ggml_tensor * k_rope = k_in;
            if (lw.use_rope) {
                k_rope = ggml_rope_ext(c, k_in, pos_view, lw.rope_freqs,
                        rdim_l, rope_mode, rope_n_ctx_orig, rth_l,
                        rope_freq_scale, rope_ext_factor, rope_attn_factor, 32.f, 1.f);
                pin_op(k_rope, attn_be);
            }

            ggml_tensor * k_2d  = ggml_reshape_2d(c, k_rope, kdim_l, B);
            ggml_tensor * k_dst = pos_i64_view
                ? ggml_set_rows(c, kv_slot_k, k_2d, pos_i64_view)
                : ggml_cpy(c, k_2d, ggml_view_2d(c, kv_slot_k, kdim_l, B, kv_row_b, (size_t) pos * kv_row_b));
            pin_op(k_dst, attn_be);
            roots.push_back(k_dst);

            ggml_tensor * v_store = v_raw;
            if (use_v_norm) {
                ggml_tensor * v_3d = ggml_reshape_3d(c, v_raw, hd_l, nhkv_l, B);
                ggml_tensor * vn   = ggml_rms_norm(c, v_3d, eps);
                pin_op(vn, attn_be);
                v_store = ggml_reshape_2d(c, vn, kdim_l, B);
            }
            ggml_tensor * v_dst = pos_i64_view
                ? ggml_set_rows(c, kv_slot_v, v_store, pos_i64_view)
                : ggml_cpy(c, v_store, ggml_view_2d(c, kv_slot_v, kdim_l, B, kv_row_b, (size_t) pos * kv_row_b));
            pin_op(v_dst, attn_be);
            roots.push_back(v_dst);
        }

        ggml_tensor * mask_t  = lw.is_swa ? mask_sw : mask_causal;
        ggml_tensor * k_view  = ggml_view_3d(c, kv_slot_k, hd_l, T_used, nhkv_l, kv_row_b, kv_hd_b, 0);
        ggml_tensor * v_view  = ggml_view_3d(c, kv_slot_v, hd_l, T_used, nhkv_l, kv_row_b, kv_hd_b, 0);
        ggml_tensor * q_flash = (B == 1)
            ? ggml_view_3d(c, q_rope, hd_l, 1, nh, (size_t) hd_l * nh * sizeof(float), (size_t) hd_l * sizeof(float), 0)
            : ggml_cont(c, ggml_permute(c, q_rope, 0, 2, 1, 3));
        if (B > 1) pin_op(q_flash, attn_be);

        ggml_tensor * att = ggml_flash_attn_ext(c, q_flash, k_view, v_view,
                mask_t, attn_scale, 0.f, attn_logit_softcap);
        if (st_sinks[(size_t) layer]) {
#ifdef EXT_LOOP_USE_DYNAMIC_GGML
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
            ggml_flash_attn_ext_add_sinks(att, st_sinks[(size_t) layer]);
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
#else
            ggml_flash_attn_ext_set_sinks(att, st_sinks[(size_t) layer]);
#endif
        }
        pin_op(att, attn_be);
        ggml_tensor * attn_o = ggml_mul_mat(c, lw.attn_out, ggml_reshape_2d(c, att, qdim_l, B));
        pin_op(attn_o, attn_be);
        if (lw.attn_out_bias) { attn_o = ggml_add(c, attn_o, lw.attn_out_bias); pin_op(attn_o, attn_be); }
        if (lw.post_attn_norm_w) {
            ggml_tensor * pan0 = ggml_rms_norm(c, attn_o, eps);
            attn_o = ggml_mul(c, pan0, lw.post_attn_norm_w);
            pin_op(pan0, attn_be); pin_op(attn_o, attn_be);
        }
        if (std::fabs(residual_scale - 1.0f) > 1e-6f) { attn_o = ggml_scale(c, attn_o, residual_scale); pin_op(attn_o, attn_be); }
        h_after_attn = ggml_add(c, h_after_attn, attn_o);
        pin_op(h_after_attn, attn_be);
        } // end if (sublayer_mode != 2 && lw.has_attn)

        if (sublayer_mode == 1 || !lw.has_ffn) {
            if (sublayer_mode != 1 && lw.layer_out_scale) {
                h_after_attn = ggml_mul(c, h_after_attn, lw.layer_out_scale);
                pin_op(h_after_attn, attn_be);
            }
            return h_after_attn;
        }

        // ---------------- FFN / Sparse MoE ----------------------------------
        ggml_tensor * ffn_out = nullptr;
        if (!lw.moe) {
            ggml_tensor * fn0 = ggml_rms_norm(c, h_after_attn, eps);
            ggml_tensor * fn  = ggml_mul(c, fn0, lw.ffn_norm_w);
            pin_op(fn0, exp_be); pin_op(fn, exp_be);
            ggml_tensor * act = nullptr;
            if (lw.relu2_dense || !lw.gate) {
                ggml_tensor * u  = ggml_mul_mat(c, lw.up, fn);
                pin_op(u, exp_be);
                if (lw.up_bias_d) { u = ggml_add(c, u, lw.up_bias_d); pin_op(u, exp_be); }
                ggml_tensor * ur = ggml_relu(c, u);
                act = ggml_sqr(c, ur);
                pin_op(ur, exp_be); pin_op(act, exp_be);
            } else {
                ggml_tensor * g = ggml_mul_mat(c, lw.gate, fn);
                ggml_tensor * u = ggml_mul_mat(c, lw.up,   fn);
                pin_op(g, exp_be); pin_op(u, exp_be);
                act = apply_glu(c, g, u, exp_be, pin_op);
            }
            ffn_out = ggml_mul_mat(c, lw.down, act);
            pin_op(ffn_out, exp_be);
            if (lw.down_bias_d) { ffn_out = ggml_add(c, ffn_out, lw.down_bias_d); pin_op(ffn_out, exp_be); }
        } else {
            const int ne   = lw.n_expert;
            const int ksel = std::min(lw.n_expert_used, ne);
            if (ksel > 64) {
                fprintf(stderr, "[ext_loop] n_expert_used>64 unsupported\n");
                ctx_overflow = true;
                return h_after_attn;
            }

            // Always-on shared dense MLP branch (Tier 1 on GPU)
            ggml_tensor * fn0_sh = ggml_rms_norm(c, h_after_attn, eps);
            ggml_tensor * fn_sh  = ggml_mul(c, fn0_sh, lw.ffn_norm_w);
            pin_op(fn0_sh, attn_be); pin_op(fn_sh, attn_be);

            ggml_tensor * sd = nullptr;
            if (lw.has_shared) {
                ggml_backend_t sh_be = lw.gate_sh ? slab_be(lw.gate_sh) : slab_be(lw.up_sh);
                ggml_tensor * sact = nullptr;
                if (lw.relu2_shared || !lw.gate_sh) {
                    ggml_tensor * su = ggml_mul_mat(c, lw.up_sh, fn_sh);
                    ggml_tensor * sr = ggml_relu(c, su);
                    sact = ggml_sqr(c, sr);
                    pin_op(su, sh_be); pin_op(sr, sh_be); pin_op(sact, sh_be);
                } else {
                    ggml_tensor * sg = ggml_mul_mat(c, lw.gate_sh, fn_sh);
                    ggml_tensor * su = ggml_mul_mat(c, lw.up_sh,   fn_sh);
                    pin_op(sg, sh_be); pin_op(su, sh_be);
                    sact = apply_glu(c, sg, su, sh_be, pin_op);
                }
                sd = ggml_mul_mat(c, lw.down_sh, sact);
                pin_op(sd, sh_be);
                if (lw.shared_gate_inp) {
                    // Qwen2-MoE / Qwen3-MoE / Bailing shared-expert gate takes post-ffn_norm input (fn_sh)
                    ggml_tensor * sgl = ggml_mul_mat(c, lw.shared_gate_inp, fn_sh);
                    ggml_tensor * sgs = ggml_sigmoid(c, sgl);
                    sd = ggml_mul(c, sd, sgs);
                    pin_op(sgl, sh_be); pin_op(sgs, sh_be); pin_op(sd, sh_be);
                }
                if (lw.post_ffn_norm_1_w) {
                    ggml_tensor * pn1 = ggml_rms_norm(c, sd, eps);
                    sd = ggml_mul(c, pn1, lw.post_ffn_norm_1_w);
                    pin_op(pn1, sh_be); pin_op(sd, sh_be);
                }
            }

            // Routed MoE input norm & router logits
            ggml_tensor * fn_moe = fn_sh;
            if (lw.pre_ffn_norm_2_w) {
                ggml_tensor * fm0 = ggml_rms_norm(c, h_after_attn, eps);
                fn_moe = ggml_mul(c, fm0, lw.pre_ffn_norm_2_w);
                pin_op(fm0, attn_be); pin_op(fn_moe, attn_be);
            }

            ggml_tensor * r_full = nullptr;
            if (lw.router_scale) {
                ggml_tensor * rn0 = ggml_rms_norm(c, h_after_attn, eps);
                ggml_tensor * rns = ggml_scale(c, rn0, 1.0f / std::sqrt((float) E));
                ggml_tensor * rnm = ggml_mul(c, rns, lw.router_scale);
                r_full = ggml_mul_mat(c, lw.router, rnm);
                pin_op(rn0, attn_be); pin_op(rns, attn_be); pin_op(rnm, attn_be); pin_op(r_full, attn_be);
            } else {
                r_full = ggml_mul_mat(c, lw.router, fn_moe);
                pin_op(r_full, attn_be);
            }
            if (lw.router_bias) { r_full = ggml_add(c, r_full, lw.router_bias); pin_op(r_full, attn_be); }

            ggml_backend_t g_be   = lw.gate_up_slab ? slab_be(lw.gate_up_slab)
                                  : (lw.gate_slab ? slab_be(lw.gate_slab) : slab_be(lw.up_slab));
            ggml_backend_t u_be   = lw.gate_up_slab ? g_be : slab_be(lw.up_slab);
            ggml_backend_t d_be   = slab_be(lw.down_slab);
            ggml_backend_t ffn_be = (g_be == gpu_be && u_be == gpu_be && d_be == gpu_be) ? gpu_be : d_be;

            ggml_tensor * ids_v = nullptr;
            ggml_tensor * w_v   = nullptr;
            const bool use_sigmoid       = (expert_gating_func == 2);
            const bool use_sqrt_softplus = (expert_gating_func == 3);
            const bool use_sm_pre        = softmax_before_topk || (expert_gating_func == 1);

            ggml_tensor * probs = r_full;
            if (use_sigmoid) {
                probs = ggml_sigmoid(c, r_full);
                pin_op(probs, g_be);
            } else if (use_sqrt_softplus) {
                ggml_tensor * sp = ggml_softplus(c, r_full);
                probs = ggml_sqrt(c, sp);
                pin_op(sp, g_be); pin_op(probs, g_be);
            } else if (use_sm_pre) {
                probs = ggml_soft_max(c, r_full);
                pin_op(probs, g_be);
            }

            ggml_tensor * sel_probs = weight_before_ffn ? r_full : probs;
            if (lw.exp_probs_b) {
                sel_probs = ggml_add(c, router_bias_on_logits ? r_full : sel_probs, lw.exp_probs_b);
                pin_op(sel_probs, g_be);
            }

            // DeepSeek-V3 / R1 / GLM-4.5-Air grouped top-K expert selection
            if (n_expert_groups > 1 && n_group_used > 0 && n_group_used < n_expert_groups &&
                (ne % n_expert_groups) == 0) {
                const int64_t n_exp_per_grp = ne / n_expert_groups;
                ggml_tensor * sel_grps = ggml_reshape_3d(c, sel_probs, n_exp_per_grp, n_expert_groups, B);
                ggml_tensor * g_top2   = ggml_argsort_top_k(c, sel_grps, std::min<int64_t>(2, n_exp_per_grp));
                if (g_top2->src[0]) pin_op(g_top2->src[0], g_be);
                ggml_tensor * g_vals   = ggml_get_rows(c, ggml_reshape_4d(c, sel_grps, 1, n_exp_per_grp, n_expert_groups, B), g_top2);
                pin_op(g_vals, g_be);
                ggml_tensor * g_sum    = ggml_sum_rows(c, ggml_reshape_3d(c, g_vals, g_vals->ne[1], g_vals->ne[2], g_vals->ne[3]));
                pin_op(g_sum, g_be);
                ggml_tensor * g_2d     = ggml_reshape_2d(c, g_sum, g_sum->ne[1], g_sum->ne[2]);
                ggml_tensor * top_grps = ggml_argsort_top_k(c, g_2d, n_group_used);
                if (top_grps->src[0]) pin_op(top_grps->src[0], g_be);
                ggml_tensor * kept_g   = ggml_get_rows(c, sel_grps, top_grps);
                ggml_tensor * masked_g = ggml_fill(c, sel_grps, -INFINITY);
                ggml_tensor * set_g    = ggml_set_rows(c, masked_g, kept_g, top_grps);
                pin_op(kept_g, g_be); pin_op(masked_g, g_be); pin_op(set_g, g_be);
                sel_probs = ggml_reshape_2d(c, set_g, ne, B);
            }

            // Use ggml_argsort_top_k so ggml-cuda fuses the entire router into a single warp topk_moe_cuda kernel!
            // Pin the underlying GGML_OP_ARGSORT node (src[0]), never the strided VIEW alone.
            ids_v = ggml_argsort_top_k(c, sel_probs, ksel);
            if (ids_v->src[0]) pin_op(ids_v->src[0], g_be);

            ggml_tensor * p_3d  = ggml_reshape_3d(c, probs, 1, ne, B);
            ggml_tensor * w_get = ggml_get_rows(c, p_3d, ids_v);
            pin_op(w_get, g_be);

            if (!use_sigmoid && !use_sqrt_softplus && !use_sm_pre) {
                // Delayed softmax after top-K (Mixtral / GPT-OSS / Phi-MoE / Granite-MoE / Jamba)
                ggml_tensor * w_sm = ggml_soft_max(c, ggml_reshape_2d(c, w_get, ksel, B));
                pin_op(w_sm, g_be);
                w_v = ggml_reshape_3d(c, w_sm, 1, ksel, B);
            } else if (expert_weights_norm) {
                ggml_tensor * w_sel     = ggml_reshape_2d(c, w_get, ksel, B);
                ggml_tensor * w_sum_raw = ggml_sum_rows(c, w_sel);
                ggml_tensor * w_sum     = (expert_weights_norm_eps > 0.0f)
                    ? ggml_scale_bias(c, w_sum_raw, 1.0f, expert_weights_norm_eps)
                    : ggml_clamp(c, w_sum_raw, 6.103515625e-5f, INFINITY);
                ggml_tensor * w_div     = ggml_div(c, w_sel, w_sum);
                pin_op(w_sum_raw, g_be); pin_op(w_sum, g_be); pin_op(w_div, g_be);
                w_v = ggml_reshape_3d(c, w_div, 1, ksel, B);
            } else {
                w_v = ggml_reshape_3d(c, w_get, 1, ksel, B);
            }
            if (std::fabs(expert_weights_scale - 1.0f) > 1e-6f) {
                w_v = ggml_scale(c, w_v, expert_weights_scale);
                pin_op(w_v, g_be);
            }
            // Push router weights to roots early so ggml_build_forward_expand keeps the router contiguous
            // for fused topk_moe_cuda matching (matches llama.cpp llama-graph.cpp::build_moe_ffn).
            if (g_be == gpu_be) roots.push_back(w_v);

            ggml_tensor * n_3d = ggml_reshape_3d(c, fn_moe, E, 1, B);
            if (weight_before_ffn) {
                // Llama-4 MoE: multiply routing weight into expert input BEFORE gate/up MLP
                ggml_tensor * rep = ggml_repeat_4d(c, n_3d, E, ksel, B, 1);
                n_3d = ggml_mul(c, rep, w_v);
                pin_op(rep, g_be); pin_op(n_3d, g_be);
            }
            ggml_tensor * act = nullptr;
            if (lw.gate_up_slab) {
                ggml_tensor * gu = ggml_mul_mat_id(c, lw.gate_up_slab, n_3d, ids_v);
                pin_op(gu, g_be);
                if (lw.gate_up_bias) { gu = ggml_add_id(c, gu, lw.gate_up_bias, ids_v); pin_op(gu, g_be); }
                if (ffn_act == "gelu") {
                    act = ggml_geglu(c, gu);
                    pin_op(act, g_be);
                } else if (ffn_act == "silu" && !swiglu_oai && swiglu_clamp_exp <= 1e-6f) {
                    act = ggml_swiglu(c, gu);
                    pin_op(act, g_be);
                } else {
                    ggml_tensor * gv = ggml_view_3d(c, gu, lw.expert_ffn, ksel, B, gu->nb[1], gu->nb[2], 0);
                    ggml_tensor * uv = ggml_view_3d(c, gu, lw.expert_ffn, ksel, B, gu->nb[1], gu->nb[2], (size_t) lw.expert_ffn * gu->nb[0]);
                    ggml_tensor * g  = ggml_cont(c, gv);
                    ggml_tensor * u  = ggml_cont(c, uv);
                    pin_op(g, g_be); pin_op(u, g_be);
                    act = apply_glu(c, g, u, ffn_be, pin_op, swiglu_clamp_exp);
                }
            } else if (lw.relu2_moe || !lw.gate_slab) {
                ggml_tensor * u = ggml_mul_mat_id(c, lw.up_slab, n_3d, ids_v);
                pin_op(u, u_be);
                if (lw.up_bias) { u = ggml_add_id(c, u, lw.up_bias, ids_v); pin_op(u, u_be); }
                ggml_tensor * ur = ggml_relu(c, u);
                act = ggml_sqr(c, ur);
                pin_op(ur, u_be); pin_op(act, u_be);
            } else {
                ggml_tensor * g = ggml_mul_mat_id(c, lw.gate_slab, n_3d, ids_v);
                pin_op(g, g_be);
                if (lw.gate_bias) { g = ggml_add_id(c, g, lw.gate_bias, ids_v); pin_op(g, g_be); }
                ggml_tensor * u = ggml_mul_mat_id(c, lw.up_slab, n_3d, ids_v);
                pin_op(u, u_be);
                if (lw.up_bias)   { u = ggml_add_id(c, u, lw.up_bias,   ids_v); pin_op(u, u_be); }
                act = apply_glu(c, g, u, ffn_be, pin_op, swiglu_clamp_exp);
            }
            ggml_tensor * d = ggml_mul_mat_id(c, lw.down_slab, act, ids_v);
            pin_op(d, d_be);
            if (lw.down_bias) { d = ggml_add_id(c, d, lw.down_bias, ids_v); pin_op(d, d_be); }
            if (lw.down_scale) {
                ggml_tensor * ds_2d   = ggml_reshape_2d(c, lw.down_scale, 1, ne);
                ggml_tensor * ids_c   = ggml_is_contiguous(ids_v) ? ids_v : ggml_cont(c, ids_v);
                if (ids_c != ids_v) pin_op(ids_c, d_be);
                ggml_tensor * ids_1d  = ggml_reshape_1d(c, ids_c, (int64_t) ksel * B);
                ggml_tensor * ds_rows = ggml_get_rows(c, ds_2d, ids_1d);
                pin_op(ds_rows, d_be);
                ggml_tensor * ds_sel  = ggml_reshape_3d(c, ds_rows, 1, ksel, B);
                w_v = ggml_mul(c, w_v, ds_sel);
                pin_op(w_v, d_be);
            }
            ggml_tensor * wd = weight_before_ffn ? d : ggml_mul(c, d, w_v);
            if (!weight_before_ffn) pin_op(wd, d_be);

            // Serial expert reduction matches llama.cpp FP32 accumulation order exactly.
            ggml_tensor * moe_out = nullptr;
            for (int j = 0; j < ksel; j++) {
                ggml_tensor * sl = (B == 1)
                    ? ggml_view_2d(c, wd, E, 1, (size_t) E * sizeof(float), (size_t) j * wd->nb[1])
                    : ggml_cont(c, ggml_view_2d(c, wd, E, B, wd->nb[2], (size_t) j * wd->nb[1]));
                if (B > 1) pin_op(sl, d_be);
                moe_out = moe_out ? ggml_add(c, moe_out, sl) : sl;
                if (j > 0 || B > 1) pin_op(moe_out, d_be);
            }
            if (lw.post_ffn_norm_2_w) {
                ggml_tensor * pn2 = ggml_rms_norm(c, moe_out, eps);
                moe_out = ggml_mul(c, pn2, lw.post_ffn_norm_2_w);
                pin_op(pn2, attn_be); pin_op(moe_out, attn_be);
            }
            ffn_out = sd ? ggml_add(c, sd, moe_out) : moe_out;
            pin_op(ffn_out, attn_be);
        }

        if (lw.post_ffn_norm_w) {
            ggml_tensor * pfn0 = ggml_rms_norm(c, ffn_out, eps);
            ffn_out = ggml_mul(c, pfn0, lw.post_ffn_norm_w);
            pin_op(pfn0, attn_be); pin_op(ffn_out, attn_be);
        }
        if (std::fabs(residual_scale - 1.0f) > 1e-6f) { ffn_out = ggml_scale(c, ffn_out, residual_scale); pin_op(ffn_out, attn_be); }
        h_cur = ggml_add(c, h_after_attn, ffn_out);
        pin_op(h_cur, attn_be);
        if (lw.layer_out_scale) {
            h_cur = ggml_mul(c, h_cur, lw.layer_out_scale);
            pin_op(h_cur, attn_be);
        }
        return h_cur;
    }

    ggml_tensor * append_head_graph(ggml_context * c,
                                    ggml_backend_t gpu_be,
                                    ggml_backend_t cpu_be,
                                    ggml_tensor * h_head,
                                    std::vector<std::pair<ggml_tensor *, ggml_backend_t>> & pins) const {
        auto pin_op = [&](ggml_tensor * t, ggml_backend_t be) {
            if (gpu_be && t && be) pins.emplace_back(t, be);
        };
        ggml_backend_t head_be = (gpu_be && head_w && head_w->buffer && !ggml_backend_buffer_is_host(head_w->buffer))
                               ? gpu_be : cpu_be;
        ggml_tensor * hn0 = ggml_rms_norm(c, h_head, eps);
        ggml_tensor * hn  = ggml_mul(c, hn0, out_norm_w);
        ggml_tensor * lg  = ggml_mul_mat(c, head_w, hn);
        pin_op(hn0, head_be); pin_op(hn, head_be); pin_op(lg, head_be);
        if (std::fabs(logit_scale - 1.0f) > 1e-6f && logit_scale > 0.0f) {
            lg = ggml_scale(c, lg, 1.0f / logit_scale);
            pin_op(lg, head_be);
        }
        if (final_logit_softcap > 0.0f) {
            ggml_tensor * s1 = ggml_scale(c, lg, 1.0f / final_logit_softcap);
            ggml_tensor * th = ggml_tanh(c, s1);
            lg = ggml_scale(c, th, final_logit_softcap);
            pin_op(s1, head_be); pin_op(th, head_be); pin_op(lg, head_be);
        }
        return lg;
    }
};

// ============================================================== lifecycle ====
LoopedEngine::~LoopedEngine() {
    Impl * I = d_.get();
    if (I) {
        if (I->sched)       { ggml_backend_sched_free(I->sched); I->sched = nullptr; }
        I->kv_mgr.release();
        if (I->ssm_gpu_buf) { ggml_backend_buffer_free(I->ssm_gpu_buf); I->ssm_gpu_buf = nullptr; }
        if (I->ssm_cpu_buf) { ggml_backend_buffer_free(I->ssm_cpu_buf); I->ssm_cpu_buf = nullptr; }
        if (I->ssm_gpu_ctx) { ggml_free(I->ssm_gpu_ctx); I->ssm_gpu_ctx = nullptr; }
        if (I->ssm_cpu_ctx) { ggml_free(I->ssm_cpu_ctx); I->ssm_cpu_ctx = nullptr; }
        if (I->wbuf_gpu)    { ggml_backend_buffer_free(I->wbuf_gpu);    I->wbuf_gpu    = nullptr; }
        if (I->wbuf_cpu)    { ggml_backend_buffer_free(I->wbuf_cpu);    I->wbuf_cpu    = nullptr; }
        if (I->wbuf_repack) { ggml_backend_buffer_free(I->wbuf_repack); I->wbuf_repack = nullptr; }
        if (I->sbuf)        { ggml_backend_buffer_free(I->sbuf);        I->sbuf        = nullptr; }
        if (I->wctx_gpu)    { ggml_free(I->wctx_gpu);    I->wctx_gpu    = nullptr; }
        if (I->wctx_cpu)    { ggml_free(I->wctx_cpu);    I->wctx_cpu    = nullptr; }
        if (I->wctx_repack) { ggml_free(I->wctx_repack); I->wctx_repack = nullptr; }
        if (I->sctx)        { ggml_free(I->sctx);        I->sctx        = nullptr; }
        if (I->gctx)        { ggml_free(I->gctx);        I->gctx        = nullptr; }
        if (I->dctx)        { ggml_free(I->dctx);        I->dctx        = nullptr; }
    }
    if (gctx_) { gguf_free(gctx_); gctx_ = nullptr; }
}

bool LoopedEngine::load(const std::string & model_path, const EngineParams & params) {
    using clk = std::chrono::steady_clock;
    auto t_load0 = clk::now();

    params_ = params;
    tele_   = Telemetry{};
    if (model_path.empty()) {
        fprintf(stderr, "[ext_loop] empty model path\n");
        return false;
    }
    if (gctx_) { gguf_free(gctx_); gctx_ = nullptr; }

    struct gguf_init_params ip{};
    ip.no_alloc = true;
    ip.ctx      = nullptr;
    gctx_ = gguf_init_from_file(model_path.c_str(), ip);
    if (!gctx_) {
        fprintf(stderr, "[ext_loop] cannot open GGUF: %s\n", model_path.c_str());
        return false;
    }

    std::string err;
    if (!reg_.load_metadata(model_path, err)) {
        fprintf(stderr, "[ext_loop] metadata error: %s\n", err.c_str());
        return false;
    }
    ModelMeta & m = reg_.meta;

    if (!tok_.load_from_gguf(gctx_)) {
        fprintf(stderr, "[ext_loop] tokenizer metadata missing/unreadable in %s\n", model_path.c_str());
        return false;
    }

    bs_ = init_backends(params_.n_threads, params_.gpu_device);
    if (!bs_.cpu) {
        fprintf(stderr, "[ext_loop] no CPU backend available\n");
        return false;
    }

    const int n_t = gguf_get_n_tensors(gctx_);
    size_t weight_bytes = 0;
    for (int i = 0; i < n_t; i++) weight_bytes += (size_t) gguf_get_tensor_size(gctx_, i);

    const int ctx_size = params_.ctx_size > 0
                       ? params_.ctx_size
                       : std::min(m.context_length > 0 ? m.context_length : 4096, 4096);
    const bool is_cuda_dev = bs_.gpu && (bs_.device_name.rfind("CUDA", 0) == 0);
    const int default_batch = is_cuda_dev ? 512 : 64;
    int batch_sz = std::clamp(params_.batch_size > 0 ? params_.batch_size : default_batch, 1, std::max(1, ctx_size));
    if (bs_.gpu && bs_.device_name.find("Vulkan") != std::string::npos && batch_sz > 32) {
        batch_sz = 32;
    }

    active_sched_ = LoopPolicy::resolve(m, params_, 0, &bs_);
    m.schedule = active_sched_;
    sched_ = reg_.resolve_schedule(active_sched_);

    tele_.virtual_kv_slots   = m.n_layer;
    tele_.loop_method        = "rk2_layer";
    tele_.loop_preset        = active_sched_.preset_name;
    tele_.loop_repeats       = active_sched_.repeats;
    tele_.loop_start         = active_sched_.start_layer;
    tele_.loop_end           = active_sched_.end_layer;
    tele_.loop_rk_beta       = params_.loop_rk_beta;
    tele_.loop_rk_norm_match = params_.loop_rk_norm_match;

    PlacementPlan pl = plan_placement(bs_, m, active_sched_, reg_.tensor_sizes, weight_bytes, ctx_size, params_);
    tele_.placement_report  = pl.summary;
    tele_.device_summary    = bs_.device_name;
    tele_.gpu_layers_active = pl.gpu_layers;
    tele_.gpu_weight_bytes  = pl.gpu_weight_bytes;
    tele_.cpu_weight_bytes  = pl.cpu_weight_bytes;

    d_ = std::make_shared<Impl>();
    Impl & I = *d_;
    I.n_embd = m.n_embd; I.n_head = m.n_head;
    I.n_head_kv = m.n_head_kv > 0 ? m.n_head_kv : m.n_head;
    I.head_dim = m.head_dim; I.n_layer = m.n_layer; I.n_vocab = m.n_vocab;
    I.qdim = m.n_head * m.head_dim; I.kdim = I.n_head_kv * m.head_dim;
    I.T_max = ctx_size; I.B_max = batch_sz;
    I.eps = m.eps; I.rope_theta = m.rope_theta;
    I.rope_mode = m.rope_mode; I.attn_logit_softcap = m.attn_logit_softcap;
    I.rope_n_ctx_orig = m.rope_orig_ctx > 0 ? m.rope_orig_ctx : ctx_size;
    if (m.rope_scaling_type == "yarn" && m.rope_scale_factor > 1.0f) {
        I.rope_freq_scale  = 1.0f / m.rope_scale_factor;
        I.rope_ext_factor  = 1.0f;
        // ggml_rope_ext already multiplies mscale by (1 + 0.1 * ln(1/freq_scale)) internally when ext_factor != 0
        I.rope_attn_factor = 1.0f;
    } else if (m.rope_scaling_type == "linear" && m.rope_scale_factor > 1.0f) {
        I.rope_freq_scale  = 1.0f / m.rope_scale_factor;
        I.rope_ext_factor  = 0.0f;
        I.rope_attn_factor = 1.0f;
    } else {
        I.rope_freq_scale  = 1.0f;
        I.rope_ext_factor  = 0.0f;
        I.rope_attn_factor = 1.0f;
    }
    I.swiglu_oai = m.swiglu_oai;
    I.ffn_act = m.ffn_act;
    I.use_rope = m.use_rope;
    I.use_v_norm = m.use_v_norm;
    I.has_ssm = m.has_ssm;
    I.ssm_conv_kernel = m.ssm_conv_kernel;
    I.ssm_inner_size = m.ssm_inner_size;
    I.ssm_state_size = m.ssm_state_size;
    I.ssm_time_step_rank = m.ssm_time_step_rank;
    I.ssm_group_count = m.ssm_group_count;
    I.ssm_norm_eps = m.ssm_norm_eps;
    I.softmax_before_topk = m.softmax_before_topk;
    I.expert_gating_func = m.expert_gating_func;
    I.expert_weights_scale = m.expert_weights_scale;
    I.expert_weights_norm = m.expert_weights_norm;
    I.expert_weights_norm_eps = m.expert_weights_norm_eps;
    I.router_bias_on_logits = m.router_bias_on_logits;
    I.weight_before_ffn = m.weight_before_ffn;
    I.n_expert_groups = m.n_expert_groups;
    I.n_group_used = m.n_group_used;
    I.swiglu_clamp_exp = m.swiglu_clamp_exp;
    I.embd_scale = m.embd_scale;
    I.residual_scale = m.residual_scale;
    I.logit_scale = m.logit_scale;
    I.attn_scale_override = m.attn_scale_override;
    I.final_logit_softcap = m.final_logit_softcap;
    I.sliding_window = m.sliding_window;
    I.sliding_window_pattern = m.sliding_window_pattern;
    I.gpu_layers = pl.gpu_layers;
    I.layer_attn_on_gpu = pl.layer_attn_on_gpu;
    I.layer_exps_on_gpu = pl.layer_exps_on_gpu;

    // Allocate weight descriptors across GPU, AVX2 CPU_REPACK, and standard CPU
    const size_t w_overhead = ggml_tensor_overhead() * (size_t) std::max(n_t, 1) + 1024u * 1024u;
    I.wctx_cpu = ggml_init({ .mem_size = w_overhead, .mem_buffer = nullptr, .no_alloc = true });
    if (!I.wctx_cpu) { fprintf(stderr, "[ext_loop] wctx_cpu init failed\n"); return false; }

    if (bs_.gpu && pl.gpu_weight_bytes > 0) {
        I.wctx_gpu = ggml_init({ .mem_size = w_overhead, .mem_buffer = nullptr, .no_alloc = true });
        if (!I.wctx_gpu) {
            fprintf(stderr, "[ext_loop] wctx_gpu init failed; falling back to CPU\n");
            I.gpu_layers = 0;
            I.layer_attn_on_gpu.assign((size_t) m.n_layer, false);
            I.layer_exps_on_gpu.assign((size_t) m.n_layer, false);
        }
    }

    ggml_backend_buffer_type_t repack_buft = nullptr;
    {
        ggml_backend_dev_t cdev = ggml_backend_get_device(bs_.cpu);
        ggml_backend_reg_t creg = cdev ? ggml_backend_dev_backend_reg(cdev) : nullptr;
        auto get_extra = creg ? (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(
                                    creg, "ggml_backend_dev_get_extra_bufts") : nullptr;
        if (get_extra) {
            ggml_backend_buffer_type_t * extra = get_extra(cdev);
            if (extra) {
                for (int k = 0; extra[k] != nullptr; k++) {
                    const char * bn = ggml_backend_buft_name(extra[k]);
                    if (bn && std::strcmp(bn, "CPU_REPACK") == 0) {
                        repack_buft = extra[k];
                        break;
                    }
                }
            }
        }
    }
    auto can_cpu_repack = [&](const char * name, ggml_type ty, int nd, const int64_t * ne) -> bool {
        if (!repack_buft || nd < 2 || nd > 3) return false;
        if (std::strstr(name, "_exps.weight") == nullptr) return false;
        if ((ne[1] % 8) != 0 || (ne[0] % 32) != 0) return false;
        return ty == GGML_TYPE_Q4_0 || ty == GGML_TYPE_Q4_K ||
               ty == GGML_TYPE_IQ4_NL || ty == GGML_TYPE_MXFP4;
    };
    if (repack_buft) {
        I.wctx_repack = ggml_init({ .mem_size = w_overhead, .mem_buffer = nullptr, .no_alloc = true });
    }

    int gpu_tensors = 0, repack_tensors = 0;
    for (int i = 0; i < n_t; i++) {
        const char * name = gguf_get_tensor_name(gctx_, i);
        const int64_t * ne_full = gguf_get_tensor_ne(gctx_, i);
        int nd = GGML_MAX_DIMS;
        while (nd > 1 && ne_full[nd - 1] == 1) nd--;
        std::vector<int64_t> ne(ne_full, ne_full + nd);
        ggml_type ty = gguf_get_tensor_type(gctx_, i);
        auto it_g = pl.tensor_on_gpu.find(name);
        const bool to_gpu    = (I.wctx_gpu && it_g != pl.tensor_on_gpu.end() && it_g->second);
        const bool to_repack = (!to_gpu && I.wctx_repack && can_cpu_repack(name, ty, nd, ne.data()));
        ggml_context * dst_ctx = to_gpu ? I.wctx_gpu : (to_repack ? I.wctx_repack : I.wctx_cpu);
        ggml_tensor * t = ggml_new_tensor(dst_ctx, ty, nd, ne.data());
        if (!t) { fprintf(stderr, "[ext_loop] out of ctx memory for '%s'\n", name); return false; }
        ggml_set_name(t, name);
        if (to_gpu) gpu_tensors++;
        if (to_repack) repack_tensors++;
        I.tensors[name] = t;
    }

    if (I.wctx_gpu && gpu_tensors > 0) {
        I.wbuf_gpu = ggml_backend_alloc_ctx_tensors(I.wctx_gpu, bs_.gpu);
        if (!I.wbuf_gpu) {
            fprintf(stderr, "[ext_loop] GPU weight buffer alloc failed; falling back to CPU\n");
            ggml_free(I.wctx_gpu); I.wctx_gpu = nullptr;
            if (I.wctx_repack) { ggml_free(I.wctx_repack); I.wctx_repack = nullptr; }
            repack_tensors = 0;
            I.tensors.clear();
            ggml_free(I.wctx_cpu);
            I.wctx_cpu = ggml_init({ .mem_size = w_overhead, .mem_buffer = nullptr, .no_alloc = true });
            I.gpu_layers = 0;
            I.layer_attn_on_gpu.assign((size_t) m.n_layer, false);
            I.layer_exps_on_gpu.assign((size_t) m.n_layer, false);
            tele_.gpu_weight_bytes = 0;
            tele_.cpu_weight_bytes = weight_bytes;
            for (int i = 0; i < n_t; i++) {
                const char * name = gguf_get_tensor_name(gctx_, i);
                const int64_t * ne_full = gguf_get_tensor_ne(gctx_, i);
                int nd = GGML_MAX_DIMS;
                while (nd > 1 && ne_full[nd - 1] == 1) nd--;
                std::vector<int64_t> ne(ne_full, ne_full + nd);
                ggml_type ty = gguf_get_tensor_type(gctx_, i);
                ggml_tensor * t = ggml_new_tensor(I.wctx_cpu, ty, nd, ne.data());
                ggml_set_name(t, name);
                I.tensors[name] = t;
            }
        }
    }
    if (I.wctx_repack && repack_tensors > 0) {
        I.wbuf_repack = ggml_backend_alloc_ctx_tensors_from_buft(I.wctx_repack, repack_buft);
        if (I.wbuf_repack) {
            ggml_backend_buffer_set_usage(I.wbuf_repack, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            fprintf(stderr, "[ext_loop] CPU_REPACK: enabled AVX2 8x8 SIMD repacking for %d CPU MoE slab(s)\n",
                    repack_tensors);
        } else {
            fprintf(stderr, "[ext_loop] CPU_REPACK alloc failed; falling back to standard CPU buffer\n");
            I.wbuf_repack = ggml_backend_alloc_ctx_tensors(I.wctx_repack, bs_.cpu);
        }
    }
    if (I.wbuf_gpu) ggml_backend_buffer_set_usage(I.wbuf_gpu, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    I.wbuf_cpu = ggml_backend_alloc_ctx_tensors(I.wctx_cpu, bs_.cpu);
    if (!I.wbuf_cpu) { fprintf(stderr, "[ext_loop] cannot allocate CPU weight buffer\n"); return false; }
    ggml_backend_buffer_set_usage(I.wbuf_cpu, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // Stream weights ONCE in strictly sequential file-offset order using a 4 MiB buffered FILE*
    {
#ifdef _WIN32
        auto seek64 = [](std::FILE * fp, int64_t off, int origin) -> int { return _fseeki64(fp, off, origin); };
        auto tell64 = [](std::FILE * fp) -> int64_t { return _ftelli64(fp); };
#else
        auto seek64 = [](std::FILE * fp, int64_t off, int origin) -> int { return fseeko(fp, (off_t) off, origin); };
        auto tell64 = [](std::FILE * fp) -> int64_t { return (int64_t) ftello(fp); };
#endif
        std::FILE * fp = std::fopen(model_path.c_str(), "rb");
        if (!fp) { fprintf(stderr, "[ext_loop] cannot read %s\n", model_path.c_str()); return false; }
        std::vector<char> io_buf(4u * 1024u * 1024u);
        std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());
        if (seek64(fp, 0, SEEK_END) != 0) { std::fclose(fp); return false; }
        const size_t file_size = (size_t) tell64(fp);
        const size_t data_base = gguf_get_data_offset(gctx_);

        struct LoadItem { size_t off; size_t sz; ggml_tensor * t; const char * name; };
        std::vector<LoadItem> items;
        items.reserve((size_t) n_t);
        for (int i = 0; i < n_t; i++) {
            const char * name = gguf_get_tensor_name(gctx_, i);
            auto it = I.tensors.find(name);
            if (it == I.tensors.end()) continue;
            const size_t off = data_base + (size_t) gguf_get_tensor_offset(gctx_, i);
            const size_t sz  = (size_t) gguf_get_tensor_size(gctx_, i);
            if (sz > file_size || off > file_size - sz) {
                fprintf(stderr, "[ext_loop] bad offset for '%s'\n", name);
                std::fclose(fp);
                return false;
            }
            items.push_back({ off, sz, it->second, name });
        }
        std::sort(items.begin(), items.end(), [](const LoadItem & a, const LoadItem & b) {
            return a.off < b.off;
        });

        std::vector<char> stage;
        char pad_discard[4096];
        size_t cur_pos = SIZE_MAX;
        for (const LoadItem & item : items) {
            if (cur_pos != item.off) {
                if (cur_pos != SIZE_MAX && item.off > cur_pos && (item.off - cur_pos) <= sizeof(pad_discard)) {
                    const size_t gap = item.off - cur_pos;
                    if (std::fread(pad_discard, 1, gap, fp) != gap) { std::fclose(fp); return false; }
                } else if (seek64(fp, (int64_t) item.off, SEEK_SET) != 0) {
                    std::fclose(fp);
                    return false;
                }
                cur_pos = item.off;
            }
            const bool is_repacked = (I.wbuf_repack && item.t->buffer == I.wbuf_repack && item.t->extra != nullptr);
            if (ggml_backend_buffer_is_host(item.t->buffer) && !is_repacked) {
                if (std::fread(item.t->data, 1, item.sz, fp) != item.sz) { std::fclose(fp); return false; }
            } else {
                if (stage.size() < item.sz) stage.resize(item.sz);
                if (std::fread(stage.data(), 1, item.sz, fp) != item.sz) { std::fclose(fp); return false; }
                ggml_backend_tensor_set(item.t, stage.data(), 0, item.sz);
            }
            cur_pos += item.sz;
        }
        std::fclose(fp);
    }
    tele_.weight_bytes = weight_bytes;
    params_.kv_type = pl.kv_type;

    if (!load_weights_and_kv(model_path)) return false;

    tele_.kv_bytes          = I.kv_mgr.total_bytes();
    tele_.kv_dtype          = kv_type_name(I.kv_mgr.kv_type());
    tele_.gpu_kv_slots      = I.kv_mgr.gpu_slots();
    tele_.gpu_layers_active = I.gpu_layers;
    {
        int gl = 0;
        for (int l = active_sched_.start_layer; l <= active_sched_.end_layer; l++) {
            if (l >= 0 && l < (int) I.layer_exps_on_gpu.size() && I.layer_exps_on_gpu[(size_t) l]) gl++;
        }
        tele_.gpu_loop_layers = gl;
        if (bs_.gpu) {
            fprintf(stderr, "[ext_loop] GPU-resident RK2 loop core: %d/%d layers [%d..%d] on %s Tensor Cores\n",
                    gl, active_sched_.n_loop_layers(),
                    active_sched_.start_layer, active_sched_.end_layer,
                    bs_.device_name.c_str());
        }
    }
    tele_.load_ms = std::chrono::duration<double, std::milli>(clk::now() - t_load0).count();
    fprintf(stderr, "[ext_loop] weights loaded once: %d tensors, %.1f MiB | kv=%s (%.1f MiB, %d slots) | "
            "loop=%s [%d..%d] beta=%.2f norm_match=%s | batch=%d | ready in %.0f ms\n",
            n_t, (double) weight_bytes / 1048576.0,
            tele_.kv_dtype.c_str(), (double) tele_.kv_bytes / 1048576.0,
            tele_.virtual_kv_slots,
            active_sched_.preset_name.c_str(),
            active_sched_.start_layer, active_sched_.end_layer,
            params_.loop_rk_beta, params_.loop_rk_norm_match ? "on" : "off",
            I.B_max, tele_.load_ms);
    return true;
}

bool LoopedEngine::apply_schedule(const LoopSchedule & sched, std::string & err) {
    err.clear();
    if (!d_) { err = "engine not loaded"; return false; }
    Impl & I = *d_;
    ModelMeta & m = reg_.meta;

    LoopSchedule s = sched;
    s.start_layer = std::clamp(s.start_layer, 0, std::max(0, m.n_layer - 1));
    s.end_layer   = std::clamp(s.end_layer, s.start_layer, std::max(0, m.n_layer - 1));
    s.repeats     = (s.repeats <= 1) ? 1 : 2;
    s.alpha       = std::clamp(s.alpha, 0.01f, 1.0f);
    if (s.blend_mode.empty()) s.blend_mode = "norm_match";

    active_sched_ = s;
    sched_        = reg_.resolve_schedule(s);
    I.S_eff       = s.start_layer;
    I.E_eff       = s.end_layer;
    I.R_eff       = s.repeats;

    tele_.loop_preset        = s.preset_name;
    tele_.loop_repeats       = s.repeats;
    tele_.loop_start         = s.start_layer;
    tele_.loop_end           = s.end_layer;
    tele_.loop_rk_beta       = s.alpha;
    tele_.loop_rk_norm_match = (s.blend_mode == "norm_match");
    {
        int gl = 0;
        for (int l = s.start_layer; l <= s.end_layer; l++) {
            if (l >= 0 && l < (int) I.layer_exps_on_gpu.size() && I.layer_exps_on_gpu[(size_t) l]) gl++;
        }
        tele_.gpu_loop_layers = gl;
    }
    return true;
}

void LoopedEngine::reset_kv_cache() {
    if (d_) {
        d_->kv_mgr.invalidate_prefix();
        d_->clear_ssm_states();
        d_->invalidate_ssm_snapshot();
        d_->invalidate_decode_graph();
    }
}

// ============================================== layer resolution / state ====
bool LoopedEngine::load_weights_and_kv(const std::string & path) {
    (void) path;
    Impl & I = *d_;
    ModelMeta & m = reg_.meta;
    const int E = I.n_embd, L = I.n_layer, nh = I.n_head, hd = I.head_dim;

    auto get = [&](const std::string & name) -> ggml_tensor * {
        auto it = I.tensors.find(name);
        return it == I.tensors.end() ? nullptr : it->second;
    };
    auto chk2 = [&](ggml_tensor * t, const std::string & what, long in, long out) -> bool {
        if (!t) { fprintf(stderr, "[ext_loop] missing tensor '%s'\n", what.c_str()); return false; }
        if (t->ne[0] != in || t->ne[1] != out) {
            fprintf(stderr, "[ext_loop] %s: expected {%ld,%ld} got {%lld,%lld}\n",
                    what.c_str(), in, out, (long long) t->ne[0], (long long) t->ne[1]);
            return false;
        }
        return true;
    };
    auto chk3 = [&](ggml_tensor * t, const std::string & what, long d0, long d1, long ne) -> bool {
        if (!t) { fprintf(stderr, "[ext_loop] missing tensor '%s'\n", what.c_str()); return false; }
        if (t->ne[0] != d0 || t->ne[1] != d1 || t->ne[2] != ne) {
            fprintf(stderr, "[ext_loop] %s: expected {%ld,%ld,%ld} got {%lld,%lld,%lld}\n",
                    what.c_str(), d0, d1, ne,
                    (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]);
            return false;
        }
        return true;
    };

    I.tok_embd = get("token_embd.weight");
    if (!chk2(I.tok_embd, "token_embd.weight", E, I.n_vocab)) return false;
    I.out_norm_w = get("output_norm.weight");
    if (!I.out_norm_w || I.out_norm_w->ne[0] != E) {
        fprintf(stderr, "[ext_loop] missing/bad output_norm.weight\n");
        return false;
    }
    I.head_w = get("output.weight");
    if (!I.head_w) I.head_w = I.tok_embd;
    else if (!chk2(I.head_w, "output.weight", E, I.n_vocab)) return false;

    I.has_hd512 = false;
    I.has_swa   = false;
    for (int l = 0; l < L; l++) {
        LayerW lw; lw.layer = l;
        const std::string p = blk(l);

        lw.has_attn = (l < (int) m.layer_has_attn.size()) ? (bool) m.layer_has_attn[(size_t) l] : true;
        lw.has_ssm  = (l < (int) m.layer_has_ssm.size())  ? (bool) m.layer_has_ssm[(size_t) l]  : false;
        lw.has_ffn  = (l < (int) m.layer_has_ffn.size())  ? (bool) m.layer_has_ffn[(size_t) l]  : true;

        lw.attn_norm_w = get(p + "attn_norm.weight");
        ggml_tensor * pan = get(p + "post_attention_norm.weight");
        ggml_tensor * fnw = get(p + "ffn_norm.weight");
        if (fnw) { lw.ffn_norm_w = fnw; lw.post_attn_norm_w = pan; }
        else     { lw.ffn_norm_w = pan; lw.post_attn_norm_w = nullptr; }
        if (!lw.ffn_norm_w && lw.has_ffn && !lw.has_attn && !lw.has_ssm) {
            // Single-sublayer MoE/MLP block (e.g. Nemotron-H) uses attn_norm.weight as its sole input norm.
            lw.ffn_norm_w = lw.attn_norm_w;
        }
        if ((lw.has_attn || lw.has_ssm) && !lw.attn_norm_w) {
            fprintf(stderr, "[ext_loop] layer %d: missing attn_norm.weight\n", l);
            return false;
        }
        if (lw.has_ffn && !lw.ffn_norm_w) {
            fprintf(stderr, "[ext_loop] layer %d: missing ffn_norm.weight\n", l);
            return false;
        }
        lw.pre_ffn_norm_2_w  = get(p + "pre_ffw_norm_2.weight");
        lw.post_ffn_norm_1_w = get(p + "post_ffw_norm_1.weight");
        lw.post_ffn_norm_2_w = get(p + "post_ffw_norm_2.weight");
        lw.post_ffn_norm_w   = get(p + "post_ffw_norm.weight");
        lw.layer_out_scale   = get(p + "layer_output_scale.weight");

        // --- Mamba-2 SSM sub-layer tensors ---
        if (lw.has_ssm) {
            const int64_t d_conv     = I.ssm_conv_kernel;
            const int64_t d_inner    = I.ssm_inner_size;
            const int64_t d_state    = I.ssm_state_size;
            const int64_t n_ssm_head = I.ssm_time_step_rank;
            const int64_t n_group    = I.ssm_group_count;
            const int64_t d_conv_ch  = d_inner + 2 * n_group * d_state;
            const int64_t d_in_proj  = 2 * d_inner + 2 * n_group * d_state + n_ssm_head;

            lw.ssm_in       = get(p + "ssm_in.weight");
            lw.ssm_conv1d   = get(p + "ssm_conv1d.weight");
            lw.ssm_conv1d_b = get(p + "ssm_conv1d.bias");
            lw.ssm_dt_b     = get(p + "ssm_dt.bias");
            lw.ssm_a        = get(p + "ssm_a");
            lw.ssm_d        = get(p + "ssm_d");
            lw.ssm_norm     = get(p + "ssm_norm.weight");
            lw.ssm_out      = get(p + "ssm_out.weight");
            if (!chk2(lw.ssm_in, p + "ssm_in.weight", E, (long) d_in_proj) ||
                !chk2(lw.ssm_conv1d, p + "ssm_conv1d.weight", (long) d_conv, (long) d_conv_ch) ||
                !chk2(lw.ssm_out, p + "ssm_out.weight", (long) d_inner, E) ||
                !lw.ssm_dt_b || !lw.ssm_a || !lw.ssm_d) {
                fprintf(stderr, "[ext_loop] layer %d: bad/missing Mamba-2 SSM tensors\n", l);
                return false;
            }
        }

        // --- Attention sub-layer tensors ---
        if (lw.has_attn) {
            lw.nhkv = (l < (int) m.layer_n_head_kv.size() && m.layer_n_head_kv[(size_t) l] > 0)
                    ? m.layer_n_head_kv[(size_t) l] : I.n_head_kv;
            lw.hd   = (l < (int) m.layer_head_dim.size() && m.layer_head_dim[(size_t) l] > 0)
                    ? m.layer_head_dim[(size_t) l] : hd;
            lw.qdim = nh * lw.hd;
            lw.kdim = lw.nhkv * lw.hd;
            lw.vdim = lw.kdim;
            lw.is_swa = (l < (int) m.layer_is_swa.size())
                      ? (bool) m.layer_is_swa[(size_t) l]
                      : layer_uses_sliding_window(l, I.sliding_window, I.sliding_window_pattern);
            lw.use_rope = (l < (int) m.layer_use_rope.size()) ? (bool) m.layer_use_rope[(size_t) l] : I.use_rope;
            lw.rope_theta = (l < (int) m.layer_rope_theta.size() && m.layer_rope_theta[(size_t) l] > 0.0f)
                          ? m.layer_rope_theta[(size_t) l] : I.rope_theta;
            lw.rope_dim   = (l < (int) m.layer_rope_dim.size() && m.layer_rope_dim[(size_t) l] > 0)
                          ? m.layer_rope_dim[(size_t) l] : lw.hd;
            if (lw.hd > 256) I.has_hd512 = true;
            if (lw.is_swa)   I.has_swa   = true;

            if (!lw.is_swa) {
                lw.rope_freqs = get(p + "rope_freqs.weight");
                if (!lw.rope_freqs) lw.rope_freqs = get("rope_freqs.weight");
            }

            ggml_tensor * qkv = get(p + "attn_qkv.weight");
            if (qkv) {
                if (!chk2(qkv, p + "attn_qkv.weight", E, lw.qdim + 2 * lw.kdim)) return false;
                lw.fused_qkv = true; lw.qkv = qkv;
            } else {
                if (!chk2(get(p + "attn_q.weight"), p + "attn_q.weight", E, lw.qdim)) return false;
                if (!chk2(get(p + "attn_k.weight"), p + "attn_k.weight", E, lw.kdim)) return false;
                lw.q_proj = get(p + "attn_q.weight");
                lw.k_proj = get(p + "attn_k.weight");
                ggml_tensor * vp = get(p + "attn_v.weight");
                if (vp) {
                    if (!chk2(vp, p + "attn_v.weight", E, lw.kdim)) return false;
                    lw.v_proj = vp;
                } else {
                    lw.k_eq_v = true;
                }
            }

            lw.q_bias = get(p + "attn_q.bias"); if (!lw.q_bias) lw.q_bias = get(p + "attn_q.bias.weight");
            lw.k_bias = get(p + "attn_k.bias"); if (!lw.k_bias) lw.k_bias = get(p + "attn_k.bias.weight");
            lw.v_bias = get(p + "attn_v.bias"); if (!lw.v_bias) lw.v_bias = get(p + "attn_v.bias.weight");

            // Per-layer auto-detected QK-Norm supporting both per-head {hd} (Gemma 4, Qwen3-MoE, GLM-4.5)
            // and full-projection {qdim}/{kdim} (OLMoE), plus optional per-layer omission (Llama-4 iRoPE).
            {
                ggml_tensor * qn = get(p + "attn_q_norm.weight");
                ggml_tensor * kn = get(p + "attn_k_norm.weight");
                if (qn && kn) {
                    if (qn->ne[0] == lw.hd && kn->ne[0] == lw.hd) {
                        lw.q_norm_w     = qn;
                        lw.k_norm_w     = kn;
                        lw.qk_norm_full = false;
                    } else if (qn->ne[0] == lw.qdim && kn->ne[0] == lw.kdim) {
                        lw.q_norm_w     = qn;
                        lw.k_norm_w     = kn;
                        lw.qk_norm_full = true;
                    } else {
                        fprintf(stderr, "[ext_loop] layer %d: bad qk_norm shapes (q=%lld, k=%lld vs hd=%d, qdim=%d, kdim=%d)\n",
                                l, (long long) qn->ne[0], (long long) kn->ne[0], lw.hd, lw.qdim, lw.kdim);
                        return false;
                    }
                }
            }

            if (!chk2(get(p + "attn_output.weight"), p + "attn_output.weight", lw.qdim, E)) return false;
            lw.attn_out = get(p + "attn_output.weight");
            lw.attn_out_bias = get(p + "attn_output.bias");

            ggml_tensor * sk = get(p + "attn_sinks.weight");
            if (sk) {
                if (sk->ne[0] != nh || sk->type != GGML_TYPE_F32) {
                    fprintf(stderr, "[ext_loop] layer %d: bad attn_sinks\n", l);
                    return false;
                }
                lw.sinks.resize((size_t) nh);
                if (ggml_backend_buffer_is_host(sk->buffer)) memcpy(lw.sinks.data(), sk->data, (size_t) nh * sizeof(float));
                else ggml_backend_tensor_get(sk, lw.sinks.data(), 0, (size_t) nh * sizeof(float));
            }
        }

        // --- FFN / Sparse MoE sub-layer tensors ---
        if (lw.has_ffn) {
            ggml_tensor * gue = get(p + "ffn_gate_up_exps.weight");
            ggml_tensor * ge  = get(p + "ffn_gate_exps.weight");
            ggml_tensor * ue  = get(p + "ffn_up_exps.weight");
            ggml_tensor * de  = get(p + "ffn_down_exps.weight");
            lw.router = get(p + "ffn_gate_inp.weight");
            ggml_tensor * epb = get(p + "ffn_exp_probs_b.bias");
            if (!epb) epb = get(p + "exp_probs_b.bias");
            if (gue && de && lw.router) {
                lw.moe = true;
                const int n_exp = (int) gue->ne[2];
                if (gue->ne[0] != E || (gue->ne[1] % 2) != 0) return false;
                lw.n_expert      = n_exp;
                lw.n_expert_used = m.n_expert_used > 0 ? std::min(m.n_expert_used, n_exp) : 1;
                lw.expert_ffn    = (int)(gue->ne[1] / 2);
                lw.gate_up_slab  = gue; lw.down_slab = de;
                lw.gate_up_bias  = get(p + "ffn_gate_up_exps.bias");
                lw.exp_probs_b   = epb;
                lw.router_scale  = get(p + "ffn_gate_inp.scale");
                lw.router_bias   = get(p + "ffn_gate_inp.bias");
                lw.down_scale    = get(p + "ffn_down_exps.scale");
                lw.down_bias     = get(p + "ffn_down_exps.bias");
                if (!chk3(de, p + "ffn_down_exps.weight", lw.expert_ffn, E, n_exp)) return false;
                if (!chk2(lw.router, p + "ffn_gate_inp.weight", E, n_exp)) return false;
            } else if (ge && ue && de && lw.router) {
                lw.moe = true;
                const int n_exp = (int) ge->ne[2];
                lw.n_expert      = n_exp;
                lw.n_expert_used = m.n_expert_used > 0 ? std::min(m.n_expert_used, n_exp) : 1;
                lw.expert_ffn    = (int) ge->ne[1];
                lw.gate_slab     = ge; lw.up_slab = ue; lw.down_slab = de;
                lw.exp_probs_b   = epb;
                lw.router_scale  = get(p + "ffn_gate_inp.scale");
                lw.router_bias   = get(p + "ffn_gate_inp.bias");
                lw.down_scale    = get(p + "ffn_down_exps.scale");
                lw.gate_bias     = get(p + "ffn_gate_exps.bias");
                lw.up_bias       = get(p + "ffn_up_exps.bias");
                lw.down_bias     = get(p + "ffn_down_exps.bias");
                if (!chk3(ge, p + "ffn_gate_exps.weight", E, lw.expert_ffn, n_exp) ||
                    !chk3(ue, p + "ffn_up_exps.weight",   E, lw.expert_ffn, n_exp) ||
                    !chk3(de, p + "ffn_down_exps.weight", lw.expert_ffn, E, n_exp)) return false;
                if (!chk2(lw.router, p + "ffn_gate_inp.weight", E, n_exp)) return false;
            } else if (ue && de && lw.router) {
                // Non-gated ReLU^2 MoE (e.g. Nemotron-H-MoE: ffn_up_exps + ffn_down_exps without gate)
                lw.moe = true;
                lw.relu2_moe = true;
                const int n_exp = (int) ue->ne[2];
                lw.n_expert      = n_exp;
                lw.n_expert_used = m.n_expert_used > 0 ? std::min(m.n_expert_used, n_exp) : 1;
                lw.expert_ffn    = (int) ue->ne[1];
                lw.up_slab       = ue; lw.down_slab = de;
                lw.exp_probs_b   = epb;
                lw.router_scale  = get(p + "ffn_gate_inp.scale");
                lw.router_bias   = get(p + "ffn_gate_inp.bias");
                lw.down_scale    = get(p + "ffn_down_exps.scale");
                lw.up_bias       = get(p + "ffn_up_exps.bias");
                lw.down_bias     = get(p + "ffn_down_exps.bias");
                if (!chk3(ue, p + "ffn_up_exps.weight",   E, lw.expert_ffn, n_exp) ||
                    !chk3(de, p + "ffn_down_exps.weight", lw.expert_ffn, E, n_exp)) return false;
                if (!chk2(lw.router, p + "ffn_gate_inp.weight", E, n_exp)) return false;
            } else {
                ggml_tensor * g  = get(p + "ffn_gate.weight");
                ggml_tensor * u  = get(p + "ffn_up.weight");
                ggml_tensor * dn = get(p + "ffn_down.weight");
                if (g && u && dn) {
                    if (g->ne[0] != E || u->ne[0] != E || u->ne[1] != g->ne[1] ||
                        dn->ne[0] != g->ne[1] || dn->ne[1] != E) return false;
                    lw.gate = g; lw.up = u; lw.down = dn; lw.ffn_dim = (int) g->ne[1];
                } else if (u && dn) {
                    if (u->ne[0] != E || dn->ne[0] != u->ne[1] || dn->ne[1] != E) return false;
                    lw.relu2_dense = true;
                    lw.up = u; lw.down = dn; lw.ffn_dim = (int) u->ne[1];
                    lw.up_bias_d = get(p + "ffn_up.bias");
                    lw.down_bias_d = get(p + "ffn_down.bias");
                } else {
                    return false;
                }
            }

            ggml_tensor * gs = get(p + "ffn_gate_shared.weight");
            ggml_tensor * us = get(p + "ffn_up_shared.weight");
            ggml_tensor * ds = get(p + "ffn_down_shared.weight");
            if (!us || !ds) {
                gs = get(p + "ffn_gate_shexp.weight");
                us = get(p + "ffn_up_shexp.weight");
                ds = get(p + "ffn_down_shexp.weight");
            }
            if ((!us || !ds) && lw.moe) {
                gs = get(p + "ffn_gate.weight");
                us = get(p + "ffn_up.weight");
                ds = get(p + "ffn_down.weight");
            }
            if (gs && us && ds) {
                if (!chk2(gs, p + "ffn_gate_shared", E, (long) gs->ne[1]) ||
                    !chk2(us, p + "ffn_up_shared",   E, (long) us->ne[1]) ||
                    ds->ne[0] != gs->ne[1] || ds->ne[1] != E) return false;
                lw.gate_sh = gs; lw.up_sh = us; lw.down_sh = ds; lw.has_shared = true;
                lw.shared_gate_inp = get(p + "ffn_gate_inp_shexp.weight");
            } else if (!gs && us && ds) {
                // Non-gated ReLU^2 shared expert (e.g. Nemotron-H-MoE: ffn_up_shexp + ffn_down_shexp)
                if (!chk2(us, p + "ffn_up_shexp", E, (long) us->ne[1]) ||
                    ds->ne[0] != us->ne[1] || ds->ne[1] != E) return false;
                lw.up_sh = us; lw.down_sh = ds; lw.has_shared = true; lw.relu2_shared = true;
                lw.shared_gate_inp = get(p + "ffn_gate_inp_shexp.weight");
            }
        }
        I.layers.push_back(std::move(lw));
    }

    // Hybrid GPU/CPU shared single-pass KV pool (zero-initialized for padded T_bucket safety)
    std::string kv_err;
    auto kv_layout = I.build_kv_slot_layout(params_.kv_offload);
    auto kv_kdims  = I.build_kv_slot_kdims();
    if (!I.kv_mgr.allocate_hybrid_per_slot(bs_.cpu, bs_.gpu, kv_layout, kv_kdims, I.T_max, params_.kv_type, kv_err)) {
        fprintf(stderr, "[ext_loop] %s\n", kv_err.c_str());
        return false;
    }
    int active_kv_slots = 0;
    for (int kd : kv_kdims) if (kd > 0) active_kv_slots++;
    tele_.virtual_kv_slots = active_kv_slots > 0 ? active_kv_slots : I.kv_mgr.allocated_slots();
    tele_.gpu_kv_slots     = I.kv_mgr.gpu_slots();

    // Allocate Mamba-2 SSM recurrent state buffers (matching ssm_in backend: GPU or CPU)
    if (I.has_ssm) {
        I.ssm_conv_states.assign((size_t) L, nullptr);
        I.ssm_states.assign((size_t) L, nullptr);
        const int64_t d_conv    = I.ssm_conv_kernel;
        const int64_t d_inner   = I.ssm_inner_size;
        const int64_t d_state   = I.ssm_state_size;
        const int64_t n_group   = I.ssm_group_count;
        const int64_t d_conv_ch = d_inner + 2 * n_group * d_state;
        const int64_t D_state   = d_state * d_inner;

        int n_ssm_gpu = 0, n_ssm_cpu = 0;
        for (int l = 0; l < L; l++) {
            if (!I.layers[(size_t) l].has_ssm) continue;
            const bool on_g = bs_.gpu && I.layers[(size_t) l].ssm_in &&
                              I.layers[(size_t) l].ssm_in->buffer &&
                              !ggml_backend_buffer_is_host(I.layers[(size_t) l].ssm_in->buffer);
            if (on_g) n_ssm_gpu++; else n_ssm_cpu++;
        }
        if (n_ssm_gpu > 0) {
            I.ssm_gpu_ctx = ggml_init({ .mem_size = ggml_tensor_overhead() * (size_t)(n_ssm_gpu * 2 + 4) + 65536u, .mem_buffer = nullptr, .no_alloc = true });
            if (!I.ssm_gpu_ctx) return false;
            I.ssm_ids_gpu = ggml_new_tensor_1d(I.ssm_gpu_ctx, GGML_TYPE_I32, 1);
        }
        I.ssm_cpu_ctx = ggml_init({ .mem_size = ggml_tensor_overhead() * (size_t)(n_ssm_cpu * 2 + 4) + 65536u, .mem_buffer = nullptr, .no_alloc = true });
        if (!I.ssm_cpu_ctx) return false;
        I.ssm_ids_cpu = ggml_new_tensor_1d(I.ssm_cpu_ctx, GGML_TYPE_I32, 1);

        for (int l = 0; l < L; l++) {
            if (!I.layers[(size_t) l].has_ssm) continue;
            const bool on_g = bs_.gpu && I.ssm_gpu_ctx && I.layers[(size_t) l].ssm_in &&
                              I.layers[(size_t) l].ssm_in->buffer &&
                              !ggml_backend_buffer_is_host(I.layers[(size_t) l].ssm_in->buffer);
            ggml_context * sc = on_g ? I.ssm_gpu_ctx : I.ssm_cpu_ctx;
            I.ssm_conv_states[(size_t) l] = ggml_new_tensor_2d(sc, GGML_TYPE_F32, d_conv - 1, d_conv_ch);
            I.ssm_states[(size_t) l]      = ggml_new_tensor_2d(sc, GGML_TYPE_F32, D_state, 1);
            if (!I.ssm_conv_states[(size_t) l] || !I.ssm_states[(size_t) l]) return false;
        }
        if (I.ssm_gpu_ctx) {
            I.ssm_gpu_buf = ggml_backend_alloc_ctx_tensors(I.ssm_gpu_ctx, bs_.gpu);
            if (!I.ssm_gpu_buf) { fprintf(stderr, "[ext_loop] GPU SSM state alloc failed\n"); return false; }
        }
        I.ssm_cpu_buf = ggml_backend_alloc_ctx_tensors(I.ssm_cpu_ctx, bs_.cpu);
        if (!I.ssm_cpu_buf) { fprintf(stderr, "[ext_loop] CPU SSM state alloc failed\n"); return false; }
        I.clear_ssm_states();
        const size_t ssm_b = (I.ssm_gpu_buf ? ggml_backend_buffer_get_size(I.ssm_gpu_buf) : 0) +
                             (I.ssm_cpu_buf ? ggml_backend_buffer_get_size(I.ssm_cpu_buf) : 0);
        fprintf(stderr, "[ext_loop] Mamba-2 SSM states allocated: %d layers (gpu=%d, cpu=%d, %.1f MiB)\n",
                n_ssm_gpu + n_ssm_cpu, n_ssm_gpu, n_ssm_cpu, ssm_b / 1048576.0);
    }

    // Minimal pinned host staging buffers
    I.sctx = ggml_init({ .mem_size = 1024 * 1024, .mem_buffer = nullptr, .no_alloc = true });
    if (!I.sctx) return false;
    const int64_t B_max_pad = ((int64_t) I.B_max + 63) & ~63LL;
    I.st_mask    = ggml_new_tensor_1d(I.sctx, GGML_TYPE_F16, (int64_t) I.T_max * B_max_pad);
    I.st_mask_sw = ggml_new_tensor_1d(I.sctx, GGML_TYPE_F16, (int64_t) I.T_max * B_max_pad);
    I.st_sinks.assign((size_t) L, nullptr);
    for (int l = 0; l < L; l++) {
        if (!I.layers[(size_t) l].sinks.empty()) I.st_sinks[(size_t) l] = ggml_new_tensor_1d(I.sctx, GGML_TYPE_F32, nh);
    }
    I.st_logits = ggml_new_tensor_1d(I.sctx, GGML_TYPE_F32, I.n_vocab);
    I.tok_t     = ggml_new_tensor_1d(I.sctx, GGML_TYPE_I32, I.B_max);
    I.pos_t     = ggml_new_tensor_1d(I.sctx, GGML_TYPE_I32, I.B_max);
    I.pos_i64_t = ggml_new_tensor_1d(I.sctx, GGML_TYPE_I64, I.B_max);

    if (bs_.gpu) {
        ggml_backend_dev_t gdev = ggml_backend_get_device(bs_.gpu);
        ggml_backend_buffer_type_t hbuft = gdev ? ggml_backend_dev_host_buffer_type(gdev) : nullptr;
        if (hbuft) {
            I.sbuf = ggml_backend_alloc_ctx_tensors_from_buft(I.sctx, hbuft);
            if (I.sbuf) fprintf(stderr, "[ext_loop] staging buffers allocated in pinned host memory (%s)\n",
                                ggml_backend_buft_name(hbuft));
        }
    }
    if (!I.sbuf) I.sbuf = ggml_backend_alloc_ctx_tensors(I.sctx, bs_.cpu);
    if (!I.sbuf) { fprintf(stderr, "[ext_loop] cannot allocate state buffer\n"); return false; }

    for (int l = 0; l < L; l++) {
        if (I.st_sinks[(size_t) l]) {
            memcpy(I.st_sinks[(size_t) l]->data, I.layers[(size_t) l].sinks.data(), (size_t) nh * sizeof(float));
        }
    }

    // Backend scheduler & graph arenas
    {
        std::vector<ggml_backend_t> be;
        if (bs_.gpu && bs_.gpu != bs_.cpu && I.gpu_layers > 0) be.push_back(bs_.gpu);
        be.push_back(bs_.cpu);
        I.sched = ggml_backend_sched_new(be.data(), nullptr, (int) be.size(), 16384, false, false);
        if (!I.sched) { fprintf(stderr, "[ext_loop] scheduler init failed\n"); return false; }
    }
    I.gctx = ggml_init({ .mem_size = 96 * 1024 * 1024, .mem_buffer = nullptr, .no_alloc = true });
    I.dctx = ggml_init({ .mem_size = 32 * 1024 * 1024, .mem_buffer = nullptr, .no_alloc = true });
    if (!I.gctx || !I.dctx) { fprintf(stderr, "[ext_loop] graph ctx init failed\n"); return false; }

    I.pins_buf.reserve((size_t) L * 64 + 64);
    I.roots_buf.reserve((size_t) L * 4 + 16);
    I.S_eff = active_sched_.start_layer;
    I.E_eff = active_sched_.end_layer;
    I.R_eff = active_sched_.repeats;
    I.rng.seed((uint32_t) params_.seed);

    bool any_moe = false;
    int n_attn_l = 0, n_ssm_l = 0, n_ffn_l = 0;
    for (const auto & lw : I.layers) {
        if (lw.moe) any_moe = true;
        if (lw.has_attn) n_attn_l++;
        if (lw.has_ssm)  n_ssm_l++;
        if (lw.has_ffn)  n_ffn_l++;
    }
    fprintf(stderr,
        "[ext_loop] resolved %d layers (attn=%d ssm=%d ffn=%d) | arch=%s | MoE=%s (experts %d, top-%d, act=%s) | "
        "qk_norm=%d v_norm=%d rope=%d(mode=%d) sw=%d(pat=%d) logit_cap=%.1f tied=%d embd_s=%.2f | gpu_layers=%d\n",
        L, n_attn_l, n_ssm_l, n_ffn_l, m.arch.c_str(), any_moe ? "yes" : "no",
        m.n_expert, m.n_expert_used, I.ffn_act.c_str(),
        (int) m.qk_norm, (int) I.use_v_norm, (int) I.use_rope, I.rope_mode,
        I.sliding_window, I.sliding_window_pattern, I.final_logit_softcap,
        (int) m.tied_output, I.embd_scale, I.gpu_layers);
    return true;
}

// =================================================== run_prefill_rk2_fused ===
// Single canonical External Loop: Clean-KV-Anchored Norm-Matched MoE Layer-Mode RK2.
//   1. Entry layers [0..S-1]
//   2. Pass-0 clean KV anchor [S..E] (reusing layer S output as Stage-1 h1)
//   3. Per-layer Midpoint RK2 [S..E] reading clean Pass-0 KV:
//        k1 = L_l(y0) - y0,  y1 = y0 + 0.5*k1,  k2 = L_l(y1) - y1
//        kc = (1 - beta)*k1 + beta*k2
//        kc = rms_norm(kc) * rms(k1)   (when rk_norm_match=true)
//        h_out = y0 + kc
//   4. Exit layers [E+1..L-1] (write refined KV) + optional LM head.
bool LoopedEngine::run_prefill_rk2_fused(const int32_t * tokens, int pos, int B,
                                         float rk_beta, bool rk_norm_match,
                                         bool need_logits, std::vector<float> & out_logits) {
    Impl & I = *d_;
    out_logits.clear();
    if (I.ctx_overflow || B <= 0 || B > I.B_max) return false;
    for (int b = 0; b < B; b++) {
        if (tokens[b] < 0 || tokens[b] >= I.n_vocab) {
            fprintf(stderr, "[ext_loop] token %d out of vocab (%d)\n", tokens[b], I.n_vocab);
            I.ctx_overflow = true;
            return false;
        }
    }
    if (pos < 0 || pos + B > I.T_max) {
        fprintf(stderr, "[ext_loop] positions [%d..%d] out of context (T_max=%d)\n", pos, pos + B - 1, I.T_max);
        I.ctx_overflow = true;
        return false;
    }

    ggml_context * c = I.gctx;
    ggml_reset(c);
    const int E = I.n_embd;
    const int T_used = (B > 1 || I.has_hd512) ? std::min(I.T_max, (pos + B + 255) & ~255) : (pos + B);

    auto & pins  = I.pins_buf;  pins.clear();
    auto & roots = I.roots_buf; roots.clear();
    auto pin_op = [&](ggml_tensor * t, ggml_backend_t be) {
        if (bs_.gpu && t && be) pins.emplace_back(t, be);
    };
    auto slab_be = [&](ggml_tensor * t) -> ggml_backend_t {
        if (!bs_.gpu || !t || !t->buffer) return bs_.cpu;
        if (I.wbuf_repack && t->buffer == I.wbuf_repack) return bs_.cpu;
        return ggml_backend_buffer_is_host(t->buffer) ? bs_.cpu : bs_.gpu;
    };

    memcpy(I.tok_t->data, tokens, (size_t) B * sizeof(int32_t));
    {
        int32_t * pd = (int32_t *) I.pos_t->data;
        for (int b = 0; b < B; b++) pd[b] = pos + b;
    }
    ggml_tensor * tok_view = (B == I.B_max) ? I.tok_t : ggml_view_1d(c, I.tok_t, B, 0);
    ggml_tensor * pos_view = (B == I.B_max) ? I.pos_t : ggml_view_1d(c, I.pos_t, B, 0);
    ggml_tensor * h_cur    = ggml_get_rows(c, I.tok_embd, tok_view);
    pin_op(h_cur, slab_be(I.tok_embd));
    if (std::fabs(I.embd_scale - 1.0f) > 1e-6f) {
        h_cur = ggml_scale(c, h_cur, I.embd_scale);
        pin_op(h_cur, slab_be(I.tok_embd));
    }

    ggml_tensor * mask_causal = nullptr;
    ggml_tensor * mask_sw     = nullptr;
    I.fill_attn_masks(c, pos, B, T_used, (B > 1) || I.has_hd512, I.has_swa, mask_causal, mask_sw);

    const float w2 = std::clamp(rk_beta, 0.01f, 1.0f);
    const float w1 = 1.0f - w2;

    // 1. Entry layers [0 .. S-1]
    for (int l = 0; l < I.S_eff && l < I.n_layer; l++) {
        h_cur = I.append_layer_graph(c, bs_.gpu, bs_.cpu, h_cur, l, pos_view,
                                     mask_causal, mask_sw, pos, B, T_used,
                                     /*shared_kv_read=*/false, roots, pins);
        if (I.ctx_overflow) return false;
    }

    // 2-3. Norm-Matched Layer-Mode Midpoint RK2 refinement across [S .. E]
    if (I.has_ssm) {
        // Hybrid SSM+Attn+MoE path (supports both separate-block Nemotron-H-MoE AND combined-block Jamba/Granite-Hybrid):
        // SSM and Attention sub-layers run strictly once (exact recurrent/KV state), while every stateless MoE/FFN
        // sub-layer inside [S..E] runs Norm-Matched Midpoint RK2 in-place!
        for (int l = I.S_eff; l <= I.E_eff && l < I.n_layer; l++) {
            const LayerW & lw = I.layers[(size_t) l];
            if (!lw.has_ffn) {
                h_cur = I.append_layer_graph(c, bs_.gpu, bs_.cpu, h_cur, l, pos_view,
                                             mask_causal, mask_sw, pos, B, T_used,
                                             /*shared_kv_read=*/false, roots, pins, nullptr, /*sublayer_mode=*/0);
                if (I.ctx_overflow) return false;
                continue;
            }
            const bool combined_block = (lw.has_ssm || lw.has_attn);
            if (combined_block) {
                // Step A: run SSM/Attn strictly once (sublayer_mode=1)
                h_cur = I.append_layer_graph(c, bs_.gpu, bs_.cpu, h_cur, l, pos_view,
                                             mask_causal, mask_sw, pos, B, T_used,
                                             /*shared_kv_read=*/false, roots, pins, nullptr, /*sublayer_mode=*/1);
                if (I.ctx_overflow) return false;
            }
            const int ffn_mode = combined_block ? 2 : 0;
            ggml_backend_t lay_be = (bs_.gpu && l < (int) I.layer_attn_on_gpu.size() && I.layer_attn_on_gpu[(size_t) l])
                                  ? bs_.gpu : bs_.cpu;
            ggml_tensor * y0  = h_cur;
            ggml_tensor * h1  = I.append_layer_graph(c, bs_.gpu, bs_.cpu, y0, l, pos_view,
                                                     mask_causal, mask_sw, pos, B, T_used,
                                                     /*shared_kv_read=*/false, roots, pins, nullptr, ffn_mode);
            if (I.ctx_overflow) return false;
            ggml_tensor * k1  = ggml_sub(c, h1, y0);
            ggml_tensor * hk1 = ggml_scale(c, k1, 0.5f);
            ggml_tensor * y1  = ggml_add(c, y0, hk1);
            pin_op(k1, lay_be); pin_op(hk1, lay_be); pin_op(y1, lay_be);

            ggml_tensor * h2  = I.append_layer_graph(c, bs_.gpu, bs_.cpu, y1, l, pos_view,
                                                     mask_causal, mask_sw, pos, B, T_used,
                                                     /*shared_kv_read=*/false, roots, pins, nullptr, ffn_mode);
            if (I.ctx_overflow) return false;
            ggml_tensor * k2  = ggml_sub(c, h2, y1);
            ggml_tensor * wk1 = ggml_scale(c, k1, w1);
            ggml_tensor * wk2 = ggml_scale(c, k2, w2);
            ggml_tensor * kc  = ggml_add(c, wk1, wk2);
            pin_op(k2, lay_be); pin_op(wk1, lay_be); pin_op(wk2, lay_be); pin_op(kc, lay_be);

            if (rk_norm_match) {
                ggml_tensor * k1_sq   = ggml_sqr(c, k1);
                ggml_tensor * k1_mean = ggml_mean(c, k1_sq);
                ggml_tensor * k1_clmp = ggml_clamp(c, k1_mean, 1e-12f, 1e30f);
                ggml_tensor * k1_rms  = ggml_sqrt(c, k1_clmp);
                ggml_tensor * kc_norm = ggml_rms_norm(c, kc, 1e-6f);
                kc                    = ggml_mul(c, kc_norm, k1_rms);
                pin_op(k1_sq, lay_be); pin_op(k1_mean, lay_be); pin_op(k1_clmp, lay_be);
                pin_op(k1_rms, lay_be); pin_op(kc_norm, lay_be); pin_op(kc, lay_be);
            }
            h_cur = ggml_add(c, y0, kc);
            pin_op(h_cur, lay_be);
        }
    } else {
        // Pure Transformer MoE path: Clean Pass-0 KV anchor across [S .. E], then Layer-Mode RK2
        ggml_tensor * h_entry_vram = h_cur;
        ggml_tensor * h_p0         = h_entry_vram;
        ggml_tensor * h1_first     = nullptr;
        for (int l = I.S_eff; l <= I.E_eff && l < I.n_layer; l++) {
            h_p0 = I.append_layer_graph(c, bs_.gpu, bs_.cpu, h_p0, l, pos_view,
                                        mask_causal, mask_sw, pos, B, T_used,
                                        /*shared_kv_read=*/false, roots, pins);
            if (I.ctx_overflow) return false;
            if (l == I.S_eff) h1_first = h_p0;
        }

        h_cur = h_entry_vram;
        for (int l = I.S_eff; l <= I.E_eff && l < I.n_layer; l++) {
            ggml_backend_t lay_be = (bs_.gpu && l < (int) I.layer_attn_on_gpu.size() && I.layer_attn_on_gpu[(size_t) l])
                                  ? bs_.gpu : bs_.cpu;
            ggml_tensor * y0 = h_cur;
            ggml_tensor * h1 = (l == I.S_eff && h1_first) ? h1_first : nullptr;
            if (!h1) {
                h1 = I.append_layer_graph(c, bs_.gpu, bs_.cpu, y0, l, pos_view,
                                          mask_causal, mask_sw, pos, B, T_used,
                                          /*shared_kv_read=*/true, roots, pins);
                if (I.ctx_overflow) return false;
            }
            ggml_tensor * k1  = ggml_sub(c, h1, y0);
            ggml_tensor * hk1 = ggml_scale(c, k1, 0.5f);
            ggml_tensor * y1  = ggml_add(c, y0, hk1);
            pin_op(k1, lay_be); pin_op(hk1, lay_be); pin_op(y1, lay_be);

            ggml_tensor * h2 = I.append_layer_graph(c, bs_.gpu, bs_.cpu, y1, l, pos_view,
                                                    mask_causal, mask_sw, pos, B, T_used,
                                                    /*shared_kv_read=*/true, roots, pins);
            if (I.ctx_overflow) return false;
            ggml_tensor * k2  = ggml_sub(c, h2, y1);
            ggml_tensor * wk1 = ggml_scale(c, k1, w1);
            ggml_tensor * wk2 = ggml_scale(c, k2, w2);
            ggml_tensor * kc  = ggml_add(c, wk1, wk2);
            pin_op(k2, lay_be); pin_op(wk1, lay_be); pin_op(wk2, lay_be); pin_op(kc, lay_be);

            if (rk_norm_match) {
                ggml_tensor * k1_sq   = ggml_sqr(c, k1);
                ggml_tensor * k1_mean = ggml_mean(c, k1_sq);
                ggml_tensor * k1_clmp = ggml_clamp(c, k1_mean, 1e-12f, 1e30f);
                ggml_tensor * k1_rms  = ggml_sqrt(c, k1_clmp);
                ggml_tensor * kc_norm = ggml_rms_norm(c, kc, 1e-6f);
                kc                    = ggml_mul(c, kc_norm, k1_rms);
                pin_op(k1_sq, lay_be); pin_op(k1_mean, lay_be); pin_op(k1_clmp, lay_be);
                pin_op(k1_rms, lay_be); pin_op(kc_norm, lay_be); pin_op(kc, lay_be);
            }
            h_cur = ggml_add(c, y0, kc);
            pin_op(h_cur, lay_be);
        }
    }

    // 4. Exit layers [E+1 .. L-1]
    for (int l = I.E_eff + 1; l < I.n_layer; l++) {
        h_cur = I.append_layer_graph(c, bs_.gpu, bs_.cpu, h_cur, l, pos_view,
                                     mask_causal, mask_sw, pos, B, T_used,
                                     /*shared_kv_read=*/false, roots, pins);
        if (I.ctx_overflow) return false;
    }

    if (need_logits) {
        ggml_tensor * h_head = ggml_view_1d(c, h_cur, E, (size_t)(B - 1) * h_cur->nb[1]);
        ggml_tensor * lg     = I.append_head_graph(c, bs_.gpu, bs_.cpu, h_head, pins);
        ggml_tensor * ldst   = ggml_cpy(c, lg, I.st_logits);
        pin_op(ldst, bs_.cpu);
        roots.push_back(ldst);
    }

    I.invalidate_decode_graph();
    ggml_backend_sched_reset(I.sched);
    struct ggml_cgraph * gf = ggml_new_graph_custom(c, 16384, false);
    for (ggml_tensor * r : roots) if (r) ggml_build_forward_expand(gf, r);
    for (const auto & pv : pins) ggml_backend_sched_set_tensor_backend(I.sched, pv.first, pv.second);
    if (!ggml_backend_sched_alloc_graph(I.sched, gf) ||
        ggml_backend_sched_graph_compute(I.sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "[ext_loop] fused rk2 prefill compute failed (pos %d B %d)\n", pos, B);
        I.ctx_overflow = true;
        return false;
    }

    if (need_logits) {
        out_logits.resize((size_t) I.n_vocab);
        memcpy(out_logits.data(), I.st_logits->data, (size_t) I.n_vocab * sizeof(float));
    }
    return true;
}

// ======================================================== run_pass0_fused ===
// Static CUDA-Graph-reusable 1-token decode path (ggml_set_rows + 256-token T_bucket)
// and single-pass prefill path (--fast-1pass baseline).
bool LoopedEngine::run_pass0_fused(const int32_t * tokens, int pos, int B,
                                   bool need_logits, std::vector<float> & out_logits) {
    Impl & I = *d_;
    out_logits.clear();
    if (I.ctx_overflow || B <= 0 || B > I.B_max) return false;
    for (int b = 0; b < B; b++) {
        if (tokens[b] < 0 || tokens[b] >= I.n_vocab) {
            fprintf(stderr, "[ext_loop] token %d out of vocab (%d)\n", tokens[b], I.n_vocab);
            I.ctx_overflow = true;
            return false;
        }
    }
    if (pos < 0 || pos + B > I.T_max) {
        fprintf(stderr, "[ext_loop] positions [%d..%d] out of context (T_max=%d)\n", pos, pos + B - 1, I.T_max);
        I.ctx_overflow = true;
        return false;
    }

    // Static decode graph fast path (B == 1, need_logits)
    if (B == 1 && need_logits && I.dctx && I.pos_i64_t) {
        const int E = I.n_embd;
        const int T_bucket = std::min(I.T_max, (pos + 1 + 255) & ~255);

        ((int32_t *) I.tok_t->data)[0]     = tokens[0];
        ((int32_t *) I.pos_t->data)[0]     = pos;
        ((int64_t *) I.pos_i64_t->data)[0] = (int64_t) pos;
        I.fill_attn_masks_data(pos, 1, T_bucket, /*need_causal=*/true, I.has_swa);

        if (!I.decode_graph_ready || !I.decode_gf || I.decode_cached_T_used != T_bucket) {
            ggml_reset(I.dctx);
            ggml_context * dc = I.dctx;
            auto & pins  = I.pins_buf;  pins.clear();
            auto & roots = I.roots_buf; roots.clear();
            auto pin_op = [&](ggml_tensor * t, ggml_backend_t be) {
                if (bs_.gpu && t && be) pins.emplace_back(t, be);
            };
            auto slab_be = [&](ggml_tensor * t) -> ggml_backend_t {
                if (!bs_.gpu || !t || !t->buffer) return bs_.cpu;
                if (I.wbuf_repack && t->buffer == I.wbuf_repack) return bs_.cpu;
                return ggml_backend_buffer_is_host(t->buffer) ? bs_.cpu : bs_.gpu;
            };

            ggml_tensor * tok_view     = ggml_view_1d(dc, I.tok_t, 1, 0);
            ggml_tensor * pos_view     = ggml_view_1d(dc, I.pos_t, 1, 0);
            ggml_tensor * pos_i64_view = ggml_view_1d(dc, I.pos_i64_t, 1, 0);
            ggml_tensor * h_cur        = ggml_get_rows(dc, I.tok_embd, tok_view);
            pin_op(h_cur, slab_be(I.tok_embd));
            if (std::fabs(I.embd_scale - 1.0f) > 1e-6f) {
                h_cur = ggml_scale(dc, h_cur, I.embd_scale);
                pin_op(h_cur, slab_be(I.tok_embd));
            }

            ggml_tensor * mask_causal = ggml_view_2d(dc, I.st_mask, T_bucket, 1,
                                                     (size_t) T_bucket * sizeof(ggml_fp16_t), 0);
            ggml_tensor * mask_sw     = I.has_swa
                ? ggml_view_2d(dc, I.st_mask_sw, T_bucket, 1, (size_t) T_bucket * sizeof(ggml_fp16_t), 0)
                : nullptr;

            for (int l = 0; l < I.n_layer; l++) {
                h_cur = I.append_layer_graph(dc, bs_.gpu, bs_.cpu, h_cur, l, pos_view,
                                             mask_causal, mask_sw, /*pos=*/0, /*B=*/1, T_bucket,
                                             /*shared_kv_read=*/false, roots, pins, pos_i64_view);
                if (I.ctx_overflow) return false;
            }

            ggml_tensor * lg   = I.append_head_graph(dc, bs_.gpu, bs_.cpu, ggml_view_1d(dc, h_cur, E, 0), pins);
            ggml_tensor * ldst = ggml_cpy(dc, lg, I.st_logits);
            pin_op(ldst, bs_.cpu);
            roots.push_back(ldst);

            ggml_backend_sched_reset(I.sched);
            I.decode_gf = ggml_new_graph_custom(dc, 16384, false);
            for (ggml_tensor * r : roots) if (r) ggml_build_forward_expand(I.decode_gf, r);
            for (const auto & pv : pins) ggml_backend_sched_set_tensor_backend(I.sched, pv.first, pv.second);
            if (!ggml_backend_sched_alloc_graph(I.sched, I.decode_gf)) {
                fprintf(stderr, "[ext_loop] static decode alloc failed (pos %d T_bucket %d)\n", pos, T_bucket);
                I.ctx_overflow = true;
                return false;
            }
            I.decode_cached_T_used = T_bucket;
            I.decode_graph_ready   = true;
        }

        if (ggml_backend_sched_graph_compute(I.sched, I.decode_gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "[ext_loop] static decode compute failed (pos %d T_bucket %d)\n", pos, T_bucket);
            I.invalidate_decode_graph();
            I.ctx_overflow = true;
            return false;
        }
        out_logits.resize((size_t) I.n_vocab);
        memcpy(out_logits.data(), I.st_logits->data, (size_t) I.n_vocab * sizeof(float));
        return true;
    }

    // Batched 1-pass prefill (--fast-1pass)
    ggml_context * c = I.gctx;
    ggml_reset(c);
    const int E = I.n_embd;
    const int T_used = (B > 1 || I.has_hd512) ? std::min(I.T_max, (pos + B + 255) & ~255) : (pos + B);

    auto & pins  = I.pins_buf;  pins.clear();
    auto & roots = I.roots_buf; roots.clear();
    auto pin_op = [&](ggml_tensor * t, ggml_backend_t be) {
        if (bs_.gpu && t && be) pins.emplace_back(t, be);
    };
    auto slab_be = [&](ggml_tensor * t) -> ggml_backend_t {
        if (!bs_.gpu || !t || !t->buffer) return bs_.cpu;
        if (I.wbuf_repack && t->buffer == I.wbuf_repack) return bs_.cpu;
        return ggml_backend_buffer_is_host(t->buffer) ? bs_.cpu : bs_.gpu;
    };

    memcpy(I.tok_t->data, tokens, (size_t) B * sizeof(int32_t));
    {
        int32_t * pd = (int32_t *) I.pos_t->data;
        for (int b = 0; b < B; b++) pd[b] = pos + b;
    }
    ggml_tensor * tok_view = (B == I.B_max) ? I.tok_t : ggml_view_1d(c, I.tok_t, B, 0);
    ggml_tensor * pos_view = (B == I.B_max) ? I.pos_t : ggml_view_1d(c, I.pos_t, B, 0);
    ggml_tensor * h_cur    = ggml_get_rows(c, I.tok_embd, tok_view);
    pin_op(h_cur, slab_be(I.tok_embd));
    if (std::fabs(I.embd_scale - 1.0f) > 1e-6f) {
        h_cur = ggml_scale(c, h_cur, I.embd_scale);
        pin_op(h_cur, slab_be(I.tok_embd));
    }

    ggml_tensor * mask_causal = nullptr;
    ggml_tensor * mask_sw     = nullptr;
    I.fill_attn_masks(c, pos, B, T_used, (B > 1) || I.has_hd512, I.has_swa, mask_causal, mask_sw);

    for (int l = 0; l < I.n_layer; l++) {
        h_cur = I.append_layer_graph(c, bs_.gpu, bs_.cpu, h_cur, l, pos_view,
                                     mask_causal, mask_sw, pos, B, T_used,
                                     /*shared_kv_read=*/false, roots, pins);
        if (I.ctx_overflow) return false;
    }

    if (need_logits) {
        ggml_tensor * h_head = ggml_view_1d(c, h_cur, E, (size_t)(B - 1) * h_cur->nb[1]);
        ggml_tensor * lg     = I.append_head_graph(c, bs_.gpu, bs_.cpu, h_head, pins);
        ggml_tensor * ldst   = ggml_cpy(c, lg, I.st_logits);
        pin_op(ldst, bs_.cpu);
        roots.push_back(ldst);
    }

    I.invalidate_decode_graph();
    ggml_backend_sched_reset(I.sched);
    struct ggml_cgraph * gf = ggml_new_graph_custom(c, 16384, false);
    for (ggml_tensor * r : roots) if (r) ggml_build_forward_expand(gf, r);
    for (const auto & pv : pins) ggml_backend_sched_set_tensor_backend(I.sched, pv.first, pv.second);
    if (!ggml_backend_sched_alloc_graph(I.sched, gf) ||
        ggml_backend_sched_graph_compute(I.sched, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "[ext_loop] fused pass0 compute failed (pos %d B %d)\n", pos, B);
        I.ctx_overflow = true;
        return false;
    }

    if (need_logits) {
        out_logits.resize((size_t) I.n_vocab);
        memcpy(out_logits.data(), I.st_logits->data, (size_t) I.n_vocab * sizeof(float));
    }
    return true;
}

// ================================================================ generate ====
void LoopedEngine::generate(const std::vector<int32_t> & prompt_tokens) {
    generate(prompt_tokens, params_, nullptr);
}

void LoopedEngine::generate(const std::vector<int32_t> & prompt_tokens,
                            const EngineParams & req_params,
                            const TokenCallback & on_token) {
    Impl & I = *d_;
    using clk = std::chrono::steady_clock;

    tele_.generated.clear();
    tele_.tokens_decode      = 0;
    tele_.prefill_ms         = 0.0;
    tele_.decode_ms          = 0.0;
    tele_.mean_margin        = 0.0;
    tele_.min_margin         = 0.0;
    tele_.mean_logprob       = 0.0;
    tele_.mean_entropy       = 0.0;
    tele_.low_conf_tokens    = 0;
    tele_.decode_rk2_hits    = 0;
    tele_.thought_truncated  = false;
    tele_.verify_triggered   = false;
    tele_.verify_branches    = 1;
    tele_.verify_consensus   = 1.0;
    tele_.verify_strategy    = "none";
    tele_.sparsity_m         = (double) moe_sparsity_ratio(reg_.meta);
    tele_.law_gain_geff      = (double) loop_law_geff(active_sched_.repeats, (float) tele_.sparsity_m);
    tele_.rho_eff            = (double) loop_law_rho_eff(active_sched_.repeats, (float) tele_.sparsity_m);
    tele_.n_params_total     = reg_.meta.n_params_total;
    tele_.n_params_active    = reg_.meta.n_params_active;
    tele_.loop_rk_beta       = std::clamp(req_params.loop_rk_beta, 0.01f, 1.0f);
    tele_.loop_rk_norm_match = req_params.loop_rk_norm_match;
    I.ctx_overflow = false;
    I.rng.seed((uint32_t) req_params.seed);

    if (prompt_tokens.empty()) {
        fprintf(stderr, "[ext_loop] generate(): empty prompt\n");
        return;
    }

    const int P = (int) prompt_tokens.size();
    const bool use_rk2 = (I.R_eff > 1);
    const float rk_beta = tele_.loop_rk_beta;
    const bool  rk_nm   = tele_.loop_rk_norm_match;

    // 1. Batched prefill with exact KV prefix + zero-prefill cached-logits reuse
    LoopSchedule kv_key = active_sched_;
    kv_key.start_layer  = I.S_eff;
    kv_key.end_layer    = I.E_eff;
    kv_key.repeats      = I.R_eff;
    kv_key.alpha        = use_rk2 ? rk_beta : 0.0f;
    kv_key.blend_mode   = use_rk2 ? (rk_nm ? "rk2_nm" : "rk2_raw") : "1pass";

    auto t0 = clk::now();
    std::vector<float> logits;
    bool exact_logits_hit = I.kv_mgr.match_exact_logits(prompt_tokens, kv_key, logits);
    if (exact_logits_hit && I.has_ssm) {
        if (!I.restore_ssm_states(P)) {
            exact_logits_hit = false;
            logits.clear();
        }
    }
    if (exact_logits_hit) {
        if (!req_params.quiet_logs) {
            fprintf(stderr, "[ext_loop] kv%s exact prefix+logits hit: %d/%d tokens (0 ms prefill)\n",
                    I.has_ssm ? "+ssm" : "", P, P);
        }
    } else {
        int prefix_hit = I.kv_mgr.match_prefix(prompt_tokens, kv_key);
        if (I.has_ssm) {
            // SSM recurrent states can only resume from exact snapshot position (or clean 0).
            if (prefix_hit > 0 && prefix_hit == I.kv_mgr.cached_prefix_len() && I.restore_ssm_states(prefix_hit)) {
                if (!req_params.quiet_logs) {
                    fprintf(stderr, "[ext_loop] kv+ssm prefix snapshot hit: %d/%d tokens reused\n", prefix_hit, P);
                }
            } else {
                prefix_hit = 0;
                I.clear_ssm_states();
            }
        } else if (prefix_hit > 0) {
            if (!req_params.quiet_logs) {
                fprintf(stderr, "[ext_loop] kv prefix cache hit: %d/%d tokens reused\n", prefix_hit, P);
            }
        }
        int pos = prefix_hit;
        while (pos < P) {
            const int chunk = std::min(I.B_max, P - pos);
            const bool want_logits = (pos + chunk == P);
            const bool ok = use_rk2
                ? run_prefill_rk2_fused(prompt_tokens.data() + pos, pos, chunk, rk_beta, rk_nm, want_logits, logits)
                : run_pass0_fused(prompt_tokens.data() + pos, pos, chunk, want_logits, logits);
            if (!ok || I.ctx_overflow) break;
            pos += chunk;
        }
    }
    tele_.tokens_prompt = P;
    auto t1 = clk::now();
    tele_.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (I.ctx_overflow || logits.empty()) {
        I.kv_mgr.invalidate_prefix();
        I.invalidate_ssm_snapshot();
        fprintf(stderr, "[ext_loop] prefill aborted — no output\n");
        return;
    }
    // Record [0..P-1] + final RK2 logits (+ SSM recurrent state snapshot) as exact cached prefix.
    if (!exact_logits_hit) {
        I.kv_mgr.record_prefix(prompt_tokens, kv_key, &logits);
        if (I.has_ssm) I.snapshot_ssm_states(P);
    }
    if (!params_.dump_logits_path.empty()) tele_.last_logits = logits;

    // 2. Autoregressive decode via static CUDA-Graph-reusable graph + free confidence tracking
    //    + Generic GGUF-driven Thinking-Budget Auto-Close (zero model-name hardcoding; detects
    //      thinking channel tags purely from the model's embedded chat_template & prompt tail).
    struct ThinkProtocol {
        const char * open_tag     = nullptr;
        const char * close_tag    = nullptr;
        const char * close_inject = nullptr;
    };
    static const ThinkProtocol kThinkProtocols[] = {
        { "<|channel>thought",  "<channel|>",
          "\n\nI have finished reasoning. Without repeating the derivation, I will now write only the concise final answer or complete code directly.<channel|>" },
        { "<|channel|>analysis", "<|channel|>final<|message|>",
          "\n\nI have finished analyzing. Without repeating the derivation, I will now write only the concise final answer or complete code directly."
          "<|end|><|start|>assistant<|channel|>final<|message|>" },
        { "<think>",  "</think>",
          "\n\nI have finished reasoning. Without repeating the derivation, I will now write only the concise final answer or complete code directly.\n</think>\n" },
        { "[THINK]",  "[/THINK]",
          "\n\nI have finished reasoning. Without repeating the derivation, I will now write only the concise final answer or complete code directly.\n[/THINK]\n" },
        { "<thought>", "</thought>",
          "\n\nI have finished reasoning. Without repeating the derivation, I will now write only the concise final answer or complete code directly.\n</thought>\n" },
    };
    const ThinkProtocol * think_proto = nullptr;
    bool in_thought   = false;
    bool forced_close = false;
    int  think_budget = -1;
    int  utf8_wait    = 0;
    if (req_params.enable_thinking && req_params.n_predict >= 256) {
        const std::string & ct = reg_.meta.chat_template;
        // Decode the last 6 prompt tokens to detect objectively whether the prompt opened a think tag.
        std::string prompt_tail;
        const int tail_start = std::max(0, P - 6);
        for (int ti = tail_start; ti < P; ti++) prompt_tail += tokenizer().decode(prompt_tokens[(size_t) ti]);
        for (const auto & proto : kThinkProtocols) {
            const bool ct_match = (ct.find(proto.open_tag) != std::string::npos) ||
                                  (ct.find(proto.close_tag) != std::string::npos);
            const bool ch_match = (std::strcmp(proto.open_tag, "<|channel|>analysis") == 0) &&
                                  (ct.find("<|channel|>") != std::string::npos);
            const bool pt_open  = (prompt_tail.rfind(proto.open_tag) != std::string::npos) &&
                                  (prompt_tail.rfind(proto.close_tag) == std::string::npos ||
                                   prompt_tail.rfind(proto.open_tag) > prompt_tail.rfind(proto.close_tag));
            if (ct_match || ch_match || pt_open) {
                think_proto = &proto;
                in_thought  = pt_open;
                break;
            }
        }
        if (think_proto) {
            const int max_avail = std::min(req_params.n_predict, std::max(0, I.T_max - P - 1));
            const int reserve   = std::clamp(max_avail / 4, 256, 1024);
            if (max_avail > reserve + 64) {
                think_budget = max_avail - reserve;
            }
        }
    }
    std::string gen_tail;
    gen_tail.reserve(256);
    std::string utf8_tail;
    utf8_tail.reserve(32);
    auto update_thought_state = [&](int32_t tok_id) {
        if (!think_proto || forced_close) return;
        std::string piece = tokenizer().decode(tok_id);
        utf8_tail += piece;
        if (utf8_tail.size() > 16) utf8_tail.erase(0, utf8_tail.size() - 16);
        gen_tail += piece;
        if (gen_tail.size() > 160) gen_tail.erase(0, gen_tail.size() - 160);
        const size_t p_open  = gen_tail.rfind(think_proto->open_tag);
        const size_t p_close = gen_tail.rfind(think_proto->close_tag);
        if (p_close != std::string::npos && (p_open == std::string::npos || p_close > p_open)) {
            in_thought = false;
            gen_tail.clear(); // cleanly re-arms if model opens a subsequent thought block
        } else if (p_open != std::string::npos) {
            in_thought = true;
            gen_tail.erase(0, p_open + std::strlen(think_proto->open_tag));
        }
    };

    std::vector<int32_t> history = prompt_tokens;
    std::vector<float> logits_sample = logits;
    int32_t cur = sample_token(logits_sample, req_params, history, I.rng, I.seen_stamp, I.seen_gen);
    TokenConf cur_conf = eval_token_confidence(logits, cur);

    double sum_margin = 0.0, sum_logprob = 0.0, sum_entropy = 0.0;
    double min_margin = 1e9;
    int    conf_count = 0, low_conf = 0, decode_rk2_hits = 0;

    while ((int) tele_.generated.size() < req_params.n_predict) {
        if (!req_params.ignore_eos_stop && tokenizer().is_stop_token(cur)) break;
        const int dpos = P + (int) tele_.generated.size();
        if (dpos >= I.T_max) {
            fprintf(stderr, "[ext_loop] stopping: context full at pos %d (T_max=%d)\n", dpos, I.T_max);
            break;
        }
        sum_margin  += (double) cur_conf.margin;
        sum_logprob += (double) cur_conf.logprob;
        sum_entropy += (double) cur_conf.entropy;
        if ((double) cur_conf.margin < min_margin) min_margin = (double) cur_conf.margin;
        if (cur_conf.margin < 1.5f) low_conf++;
        conf_count++;

        tele_.generated.push_back(cur);
        history.push_back(cur);
        update_thought_state(cur);
        tele_.tokens_decode = (int) tele_.generated.size();
        tele_.decode_ms     = std::chrono::duration<double, std::milli>(clk::now() - t1).count();

        if (on_token && !on_token(cur, tele_)) break;
        if ((int) tele_.generated.size() >= req_params.n_predict) break;

        const int single_pos = P + (int) tele_.generated.size() - 1;
        // Generic Thinking-Budget Auto-Close (UTF-8-safe FSM learned from llama.cpp reasoning-budget):
        // if still inside thinking at 75% budget, wait up to 4 tokens for any multi-byte UTF-8 sequence
        // to complete, then inject the closing thought tag so the remaining 25% emits the final answer.
        const bool ready_to_close = (think_proto && think_budget > 0 && in_thought && !forced_close &&
                                     (int) tele_.generated.size() >= think_budget &&
                                     (utf8_is_complete(utf8_tail) || ++utf8_wait >= 4));
        if (ready_to_close) {
            forced_close = true;
            in_thought   = false;
            std::vector<int32_t> close_ids = tokenizer().encode(think_proto->close_inject, /*add_special=*/false);
            if (!close_ids.empty()) {
                // Keep need_logits=true so the static CUDA decode graph stays hot without reallocating.
                if (!run_pass0_fused(&cur, single_pos, 1, /*need_logits=*/true, logits) || I.ctx_overflow) {
                    break;
                }
                const int rem_after = req_params.n_predict - (int) tele_.generated.size() - (int) close_ids.size();
                if (!req_params.quiet_logs) {
                    fprintf(stderr, "%s[ext_loop] thinking budget reached (%d/%d tok) — auto-closing thought channel (%zu tok injected, %d tok reserved for answer)\n",
                            on_token ? "\n" : "",
                            (int) tele_.generated.size(), req_params.n_predict, close_ids.size(), std::max(0, rem_after));
                }
                bool inj_ok = true;
                for (size_t ci = 0; ci < close_ids.size(); ci++) {
                    if ((int) tele_.generated.size() >= req_params.n_predict) { inj_ok = false; break; }
                    const int ipos = P + (int) tele_.generated.size();
                    if (ipos >= I.T_max) { inj_ok = false; break; }
                    int32_t itok = close_ids[ci];
                    tele_.generated.push_back(itok);
                    history.push_back(itok);
                    tele_.tokens_decode = (int) tele_.generated.size();
                    if (on_token && !on_token(itok, tele_)) { inj_ok = false; break; }
                    if (!run_pass0_fused(&itok, ipos, 1, /*need_logits=*/true, logits) || I.ctx_overflow) {
                        inj_ok = false;
                        break;
                    }
                }
                if (!inj_ok || logits.empty() || (int) tele_.generated.size() >= req_params.n_predict) break;
                if (!params_.dump_logits_path.empty()) tele_.last_logits = logits;
                logits_sample = logits;
                cur = sample_token(logits_sample, req_params, history, I.rng, I.seen_stamp, I.seen_gen);
                cur_conf = eval_token_confidence(logits, cur);
                continue;
            }
        }

        if (!run_pass0_fused(&cur, single_pos, 1, /*need_logits=*/true, logits) ||
            I.ctx_overflow || logits.empty()) {
            break;
        }
        // Optional Uncertainty-Gated Selective Decode RK2 (pure Transformer MoE only; never double-steps SSM):
        // when Pass-0's (top1 - top2) logit margin falls below decode_rk2_margin (uncertain fork token),
        // refine this single position in-place via Norm-Matched Layer-Mode RK2 [S..E] inside 1 try!
        if (use_rk2 && !I.has_ssm && req_params.decode_rk2_margin > 0.0f) {
            if (quick_top2_margin(logits) < req_params.decode_rk2_margin) {
                std::vector<float> rk2_logits;
                if (run_prefill_rk2_fused(&cur, single_pos, 1, rk_beta, rk_nm, /*need_logits=*/true, rk2_logits) &&
                    !I.ctx_overflow && !rk2_logits.empty()) {
                    logits = std::move(rk2_logits);
                    decode_rk2_hits++;
                }
            }
        }
        if (!params_.dump_logits_path.empty()) tele_.last_logits = logits;
        logits_sample = logits;
        cur = sample_token(logits_sample, req_params, history, I.rng, I.seen_stamp, I.seen_gen);
        cur_conf = eval_token_confidence(logits, cur);
    }

    tele_.tokens_decode   = (int) tele_.generated.size();
    tele_.decode_ms       = std::chrono::duration<double, std::milli>(clk::now() - t1).count();
    tele_.mean_margin     = conf_count > 0 ? (sum_margin  / (double) conf_count) : 0.0;
    tele_.min_margin      = conf_count > 0 ? min_margin : 0.0;
    tele_.mean_logprob    = conf_count > 0 ? (sum_logprob / (double) conf_count) : 0.0;
    tele_.mean_entropy      = conf_count > 0 ? (sum_entropy / (double) conf_count) : 0.0;
    tele_.low_conf_tokens   = low_conf;
    tele_.decode_rk2_hits   = decode_rk2_hits;
    tele_.thought_truncated = forced_close;
    const double tot = tele_.prefill_ms + tele_.decode_ms;
    if (!req_params.quiet_logs) {
        fprintf(stderr, "%s[ext_loop] generated %d tokens (loop=%s [%d..%d] beta=%.2f%s%s) | "
                "prefill %.0f ms, decode %.0f ms (%.1f tok/s) | conf: margin=%.2f logp=%.3f H=%.3f low=%d rk2_dec=%d\n",
                on_token ? "\n" : "",
                tele_.tokens_decode, active_sched_.preset_name.c_str(),
                active_sched_.start_layer, active_sched_.end_layer, rk_beta,
                forced_close ? " thought_trunc" : "",
                decode_rk2_hits > 0 ? " sel_dec_rk2" : "",
                tele_.prefill_ms, tele_.decode_ms,
                tot > 0 ? (double)(P + tele_.tokens_decode) / (tot / 1000.0) : 0.0,
                tele_.mean_margin, tele_.mean_logprob, tele_.mean_entropy, tele_.low_conf_tokens, decode_rk2_hits);
    }
}

// ============================================================ forward_logits ==
void LoopedEngine::forward_logits(const std::vector<int32_t> & tokens, std::vector<float> & out) {
    Impl & I = *d_;
    out.clear();
    I.ctx_overflow = false;
    I.kv_mgr.invalidate_prefix();
    I.clear_ssm_states();
    I.invalidate_ssm_snapshot();
    if (tokens.empty()) return;

    const bool use_rk2 = (I.R_eff > 1);
    const int P = (int) tokens.size();
    int pos = 0;
    while (pos < P) {
        const int chunk = std::min(I.B_max, P - pos);
        const bool want_logits = (pos + chunk == P);
        const bool ok = use_rk2
            ? run_prefill_rk2_fused(tokens.data() + pos, pos, chunk,
                                    params_.loop_rk_beta, params_.loop_rk_norm_match, want_logits, out)
            : run_pass0_fused(tokens.data() + pos, pos, chunk, want_logits, out);
        if (!ok || I.ctx_overflow) break;
        pos += chunk;
    }
}

} // namespace ext_loop
