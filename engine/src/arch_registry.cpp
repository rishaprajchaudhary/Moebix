// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// arch_registry.cpp — GGUF metadata extraction (ext_loop.* + llama.cpp <arch>.*)
// and loop-schedule resolution. Metadata-only parse: weights are read once by
// the engine's loader directly from file offsets (see looped_engine.cpp).
#include "arch_registry.hpp"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

namespace ext_loop {

namespace {

struct Reader {
    gguf_context * ctx = nullptr;
    explicit Reader(const std::string & path) {
        gguf_init_params p{};
        p.no_alloc = true;
        p.ctx      = nullptr;
        ctx = gguf_init_from_file(path.c_str(), p);
    }
    ~Reader() { if (ctx) gguf_free(ctx); }

    int64_t id(const char * key) const { return ctx ? gguf_find_key(ctx, key) : -1; }
    bool has(const char * key) const { return id(key) >= 0; }

    std::string get_str(const char * key, const char * dflt) const {
        int64_t k = id(key);
        if (k < 0 || gguf_get_kv_type(ctx, k) != GGUF_TYPE_STRING) return dflt;
        const char * s = gguf_get_val_str(ctx, k);
        return s ? s : dflt;
    }
    uint32_t get_u32(const char * key, uint32_t dflt) const {
        int64_t k = id(key);
        if (k < 0) return dflt;
        switch (gguf_get_kv_type(ctx, k)) {
            case GGUF_TYPE_UINT32: return gguf_get_val_u32(ctx, k);
            case GGUF_TYPE_INT32:  { int32_t v = gguf_get_val_i32(ctx, k); return v >= 0 ? (uint32_t) v : dflt; }
            case GGUF_TYPE_UINT64: return (uint32_t) gguf_get_val_u64(ctx, k);
            case GGUF_TYPE_INT64:  { int64_t v = gguf_get_val_i64(ctx, k); return v >= 0 ? (uint32_t) v : dflt; }
            default:               return dflt;
        }
    }
    int32_t get_i32(const char * key, int32_t dflt) const {
        int64_t k = id(key);
        if (k < 0) return dflt;
        switch (gguf_get_kv_type(ctx, k)) {
            case GGUF_TYPE_INT32:  return gguf_get_val_i32(ctx, k);
            case GGUF_TYPE_UINT32: return (int32_t) gguf_get_val_u32(ctx, k);
            case GGUF_TYPE_INT64:  return (int32_t) gguf_get_val_i64(ctx, k);
            case GGUF_TYPE_UINT64: return (int32_t) gguf_get_val_u64(ctx, k);
            default:               return dflt;
        }
    }
    float get_f32(const char * key, float dflt) const {
        int64_t k = id(key);
        if (k < 0) return dflt;
        switch (gguf_get_kv_type(ctx, k)) {
            case GGUF_TYPE_FLOAT32: return gguf_get_val_f32(ctx, k);
            case GGUF_TYPE_FLOAT64: return (float) gguf_get_val_f64(ctx, k);
            case GGUF_TYPE_INT32:   return (float) gguf_get_val_i32(ctx, k);
            case GGUF_TYPE_UINT32:  return (float) gguf_get_val_u32(ctx, k);
            default:                return dflt;
        }
    }
    bool get_bool(const char * key, bool dflt) const {
        int64_t k = id(key);
        if (k < 0 || gguf_get_kv_type(ctx, k) != GGUF_TYPE_BOOL) return dflt;
        return gguf_get_val_bool(ctx, k);
    }
    bool get_u32_arr(const char * key, std::vector<int> & out) const {
        out.clear();
        int64_t k = id(key);
        if (k < 0) return false;
        const auto kt = gguf_get_kv_type(ctx, k);
        if (kt == GGUF_TYPE_ARRAY) {
            const uint32_t n = gguf_get_arr_n(ctx, k);
            const auto et = gguf_get_arr_type(ctx, k);
            const void * data = gguf_get_arr_data(ctx, k);
            if (!data || n == 0) return false;
            out.reserve(n);
            for (uint32_t i = 0; i < n; i++) {
                switch (et) {
                    case GGUF_TYPE_UINT32: out.push_back((int) ((const uint32_t *) data)[i]); break;
                    case GGUF_TYPE_INT32:  out.push_back((int) ((const int32_t *) data)[i]);  break;
                    case GGUF_TYPE_UINT64: out.push_back((int) ((const uint64_t *) data)[i]); break;
                    case GGUF_TYPE_INT64:  out.push_back((int) ((const int64_t *) data)[i]);  break;
                    default: return false;
                }
            }
            return true;
        }
        return false;
    }
    bool get_bool_arr(const char * key, std::vector<bool> & out) const {
        out.clear();
        int64_t k = id(key);
        if (k < 0 || gguf_get_kv_type(ctx, k) != GGUF_TYPE_ARRAY) return false;
        if (gguf_get_arr_type(ctx, k) != GGUF_TYPE_BOOL) return false;
        const uint32_t n = gguf_get_arr_n(ctx, k);
        const int8_t * data = (const int8_t *) gguf_get_arr_data(ctx, k);
        if (!data || n == 0) return false;
        out.reserve(n);
        for (uint32_t i = 0; i < n; i++) out.push_back(data[i] != 0);
        return true;
    }
};

// Default RoPE pairing mode per model family when not explicitly stored.
// GGML_ROPE_TYPE_NEOX = 2 (Gemma, Qwen2/3, OLMoE, GPT-OSS, GLM, Phi, MiniMax, Bailing); NORMAL = 0 (Llama/Mixtral/DeepSeek).
int infer_rope_mode(const std::string & arch) {
    if (arch.find("gemma") != std::string::npos ||
        arch.find("qwen") != std::string::npos ||
        arch.find("olmo") != std::string::npos ||
        arch.find("gpt_oss") != std::string::npos ||
        arch.find("gpt-oss") != std::string::npos ||
        arch.find("glm") != std::string::npos ||
        arch.find("phi") != std::string::npos ||
        arch.find("minimax") != std::string::npos ||
        arch.find("bailing") != std::string::npos) {
        return 2; // GGML_ROPE_TYPE_NEOX
    }
    return 0; // GGML_ROPE_TYPE_NORMAL
}

} // namespace

void ModelMeta::validate(std::string & err) const {
    err.clear();
    auto need = [&](bool ok, const char * what) {
        if (!ok && err.empty()) err = what;
    };
    need(n_embd > 0 && head_dim > 0, "n_embd/head_dim invalid");
    need(n_head > 0 && n_head_kv > 0 && n_head >= n_head_kv && (n_head % n_head_kv == 0),
         "head counts invalid (n_head must be a multiple of n_head_kv)");
    for (size_t l = 0; l < layer_n_head_kv.size(); l++) {
        const bool has_a = layer_has_attn.empty() || (l < layer_has_attn.size() && layer_has_attn[l]);
        if (!has_a) continue;
        need(layer_n_head_kv[l] > 0 && n_head >= layer_n_head_kv[l] && (n_head % layer_n_head_kv[l] == 0),
             "per-layer n_head_kv invalid (n_head must be a multiple of layer n_head_kv)");
    }
    for (size_t l = 0; l < layer_head_dim.size(); l++) {
        const bool has_a = layer_has_attn.empty() || (l < layer_has_attn.size() && layer_has_attn[l]);
        if (!has_a) continue;
        need(layer_head_dim[l] > 0, "per-layer head_dim invalid");
    }
    if (has_ssm) {
        need(ssm_conv_kernel >= 2 && ssm_inner_size > 0 && ssm_state_size > 0 &&
             ssm_time_step_rank > 0 && ssm_group_count > 0 &&
             (ssm_inner_size % ssm_time_step_rank == 0) &&
             (ssm_inner_size % ssm_group_count == 0),
             "SSM hyperparameters invalid");
    }
    need(n_layer > 0, "no transformer blocks found");
    need(n_expert > 0, "ext_loop requires a Sparse MoE GGUF model (n_expert > 0); dense models are not supported");
    need(n_vocab > 0, "vocabulary missing");
    need(schedule.start_layer >= 0 && schedule.end_layer < n_layer
         && schedule.start_layer <= schedule.end_layer, "loop range invalid");
    need(schedule.repeats >= 1, "loop repeats must be >= 1");
}

const char * ArchRegistry::family_name() const { return meta.arch.c_str(); }

bool ArchRegistry::load_metadata(const std::string & path, std::string & err) {
    Reader r(path);
    if (!r.ctx) { err = "gguf parse failed: " + path; return false; }

    ModelMeta & m = meta;
    m = ModelMeta{}; // reset cleanly on reuse
    tensor_sizes.clear();

    const std::string g_arch = r.get_str("general.architecture", "");
    auto arch_key = [&](const char * suffix) -> std::string {
        return g_arch.empty() ? std::string() : (g_arch + "." + suffix);
    };
    auto get_u32_fb = [&](const char * ext_k1, const char * ext_k2, const char * std_suffix, uint32_t dflt) -> uint32_t {
        if (ext_k1 && r.has(ext_k1)) return r.get_u32(ext_k1, dflt);
        if (ext_k2 && r.has(ext_k2)) return r.get_u32(ext_k2, dflt);
        if (!g_arch.empty() && std_suffix) {
            std::string sk = arch_key(std_suffix);
            if (r.has(sk.c_str())) return r.get_u32(sk.c_str(), dflt);
        }
        return dflt;
    };
    auto get_f32_fb = [&](const char * ext_k1, const char * ext_k2, const char * std_suffix, float dflt) -> float {
        if (ext_k1 && r.has(ext_k1)) return r.get_f32(ext_k1, dflt);
        if (ext_k2 && r.has(ext_k2)) return r.get_f32(ext_k2, dflt);
        if (!g_arch.empty() && std_suffix) {
            std::string sk = arch_key(std_suffix);
            if (r.has(sk.c_str())) return r.get_f32(sk.c_str(), dflt);
        }
        return dflt;
    };
    auto get_bool_fb = [&](const char * ext_k1, const char * ext_k2, bool dflt) -> bool {
        if (ext_k1 && r.has(ext_k1)) return r.get_bool(ext_k1, dflt);
        if (ext_k2 && r.has(ext_k2)) return r.get_bool(ext_k2, dflt);
        return dflt;
    };

    if (r.has("ext_loop.base_arch"))    m.arch = r.get_str("ext_loop.base_arch", "generic");
    else if (r.has("ext_loop.arch"))    m.arch = r.get_str("ext_loop.arch", "generic");
    else if (!g_arch.empty())           m.arch = g_arch;
    else                                m.arch = "generic";

    m.n_layer       = (int) get_u32_fb("ext_loop.n_layer", "ext_loop.block_count", "block_count", 0);
    m.n_embd        = (int) get_u32_fb("ext_loop.n_embd", "ext_loop.embedding_length", "embedding_length", 0);
    m.n_vocab       = (int) get_u32_fb("ext_loop.vocab_size", nullptr, "vocab_size", 0);
    m.n_head        = (int) get_u32_fb("ext_loop.n_head", "ext_loop.attention.head_count", "attention.head_count", 0);
    std::vector<int> kv_head_arr;
    if (!g_arch.empty() && r.get_u32_arr(arch_key("attention.head_count_kv").c_str(), kv_head_arr)) {
        m.layer_n_head_kv = kv_head_arr;
        int mx_kv = 0;
        for (int v : kv_head_arr) mx_kv = std::max(mx_kv, v);
        m.n_head_kv = mx_kv > 0 ? mx_kv : m.n_head;
    } else {
        m.n_head_kv = (int) get_u32_fb("ext_loop.n_head_kv", "ext_loop.attention.head_count_kv", "attention.head_count_kv", (uint32_t) m.n_head);
    }
    m.head_dim      = (int) get_u32_fb("ext_loop.head_dim", "ext_loop.attention.key_length", "attention.key_length", 0);
    if (m.head_dim == 0 && m.n_embd > 0 && m.n_head > 0 && (m.n_embd % m.n_head == 0)) {
        m.head_dim = m.n_embd / m.n_head;
    }
    m.head_dim_swa   = (int) get_u32_fb("ext_loop.head_dim_swa", nullptr, "attention.key_length_swa", 0);
    m.context_length = (int) get_u32_fb("ext_loop.ctx_length", nullptr, "context_length", 4096);
    m.rope_theta     = get_f32_fb("ext_loop.rope.base", "ext_loop.rope.freq_base", "rope.freq_base", 10000.0f);
    m.rope_theta_swa = get_f32_fb("ext_loop.rope.base_swa", "ext_loop.rope.freq_base_swa", "rope.freq_base_swa", 0.0f);
    m.rope_dim       = (int) get_u32_fb("ext_loop.rope.dimension_count", nullptr, "rope.dimension_count", 0);
    m.rope_dim_swa   = (int) get_u32_fb("ext_loop.rope.dimension_count_swa", nullptr, "rope.dimension_count_swa", 0);
    m.final_logit_softcap = get_f32_fb("ext_loop.final_logit_softcapping", nullptr, "final_logit_softcapping", 0.0f);
    if (!g_arch.empty()) {
        std::string rst = arch_key("rope.scaling.type");
        std::string rsf = arch_key("rope.scaling.factor");
        std::string rso = arch_key("rope.scaling.original_context_length");
        if (r.has("ext_loop.rope.scaling_type")) m.rope_scaling_type = r.get_str("ext_loop.rope.scaling_type", "");
        else if (r.has(rst.c_str()))             m.rope_scaling_type = r.get_str(rst.c_str(), "");
        if (r.has(rsf.c_str()))                  m.rope_scale_factor = std::max(1.0f, r.get_f32(rsf.c_str(), 1.0f));
        if (r.has(rso.c_str()))                  m.rope_orig_ctx     = (int) r.get_u32(rso.c_str(), 0);
    }
    const bool is_gpt_oss = (m.arch == "gpt-oss" || m.arch == "gpt_oss");
    const bool is_gemma4  = (m.arch == "gemma4");
    const bool is_qwen2m  = (m.arch == "qwen2moe");
    const bool is_qwen3m  = (m.arch == "qwen3moe" || m.arch == "qwen3_moe");
    const bool is_olmoe   = (m.arch == "olmoe");
    const bool is_llama4  = (m.arch == "llama4");
    m.swiglu_oai = is_gpt_oss;
    if (is_gpt_oss) {
        m.ffn_act = "swiglu_oai";
    } else if (is_gemma4) {
        m.ffn_act             = "gelu";
        m.use_v_norm          = true;
        m.attn_scale_override = 1.0f;
        m.softmax_before_topk = true;
    } else if (is_qwen2m) {
        m.softmax_before_topk = true;
        m.expert_weights_norm = false; // Qwen2-MoE uses unnormalized top-k softmax unless GGUF overrides
    } else if (is_qwen3m || is_olmoe || m.arch.find("deepseek") != std::string::npos) {
        m.softmax_before_topk = true;
        m.expert_weights_norm = true;
    } else if (is_llama4) {
        m.expert_gating_func  = 2;     // Llama-4 MoE: top-k on raw logits -> sigmoid -> weight before FFN
        m.expert_weights_norm = false;
        m.weight_before_ffn   = true;
    }
    // Generic GGUF scaling keys (Granite-MoE, Gemma, etc.)
    m.embd_scale          = get_f32_fb("ext_loop.embedding_scale", nullptr, "embedding_scale", m.embd_scale);
    m.residual_scale      = get_f32_fb("ext_loop.residual_scale",  nullptr, "residual_scale",  1.0f);
    m.logit_scale         = get_f32_fb("ext_loop.logit_scale",     nullptr, "logit_scale",     1.0f);
    m.attn_scale_override = get_f32_fb("ext_loop.attention.scale", nullptr, "attention.scale", m.attn_scale_override);

    m.eps            = get_f32_fb("ext_loop.eps", nullptr, "attention.layer_norm_rms_epsilon", 1e-5f);
    m.has_qkv_bias   = get_bool_fb("ext_loop.attn.has_qkv_bias", "ext_loop.has_qkv_bias", false);
    m.qk_norm        = get_bool_fb("ext_loop.attn.qk_norm", "ext_loop.has_qk_norm", is_gemma4);
    m.fused_qkv      = get_bool_fb("ext_loop.attn.fused_qkv", nullptr, false);
    m.attn_logit_softcap = get_f32_fb("ext_loop.attn.softcap", nullptr, "attn_logit_softcapping", 0.0f);
    m.sliding_window = (int) get_u32_fb("ext_loop.attn.sliding_window", "ext_loop.attention.sliding_window", "attention.sliding_window", 0);
    std::vector<bool> swa_bool_arr;
    if (!g_arch.empty() && r.get_bool_arr(arch_key("attention.sliding_window_pattern").c_str(), swa_bool_arr)) {
        m.layer_is_swa = swa_bool_arr;
        m.sliding_window_pattern = 3; // explicit per-layer boolean mask
    } else {
        m.sliding_window_pattern = (int) get_u32_fb("ext_loop.attention.sliding_window_pattern", nullptr, nullptr,
            m.sliding_window > 0 ? (is_gpt_oss ? 2 : 1) : 0);
    }

    if (r.has("ext_loop.attn.rope_mode")) {
        m.rope_mode = (int) r.get_u32("ext_loop.attn.rope_mode", 0);
    } else if (!g_arch.empty() && r.has(arch_key("rope.type").c_str())) {
        m.rope_mode = (int) r.get_u32(arch_key("rope.type").c_str(), (uint32_t) infer_rope_mode(m.arch));
    } else {
        m.rope_mode = infer_rope_mode(m.arch);
    }
    // NoPE architectures (e.g. Nemotron-H / Nemotron-H-MoE / Mamba2 / Jamba) apply no RoPE to Q/K.
    m.use_rope = !(m.arch.find("nemotron_h") != std::string::npos ||
                   m.arch == "mamba" || m.arch == "mamba2" || m.arch == "jamba");
    const int nope_interval = (int) get_u32_fb("ext_loop.rope.nope_layer_interval", nullptr, "attention.no_rope_layer_step",
                                               is_llama4 ? 4 : 0);

    // General Mamba-2 / SSM hyperparameters (present in hybrid SSM+Attention+MoE GGUFs)
    m.ssm_conv_kernel    = (int) get_u32_fb("ext_loop.ssm.conv_kernel",    nullptr, "ssm.conv_kernel",    0);
    m.ssm_inner_size     = (int) get_u32_fb("ext_loop.ssm.inner_size",     nullptr, "ssm.inner_size",     0);
    m.ssm_state_size     = (int) get_u32_fb("ext_loop.ssm.state_size",     nullptr, "ssm.state_size",     0);
    m.ssm_time_step_rank = (int) get_u32_fb("ext_loop.ssm.time_step_rank", nullptr, "ssm.time_step_rank", 0);
    m.ssm_group_count    = (int) get_u32_fb("ext_loop.ssm.group_count",    nullptr, "ssm.group_count",    0);
    m.ssm_norm_eps       =       get_f32_fb("ext_loop.ssm.norm_eps",       nullptr, "ssm.norm_eps",       0.0f);

    m.shared_expert  = get_bool_fb("ext_loop.moe.has_shared_expert", "ext_loop.has_shared_expert", false);
    m.n_expert       = (int) get_u32_fb("ext_loop.moe.expert_count", "ext_loop.expert_count", "expert_count", 0);
    m.n_expert_used  = std::max(1, (int) get_u32_fb("ext_loop.moe.expert_used_count", "ext_loop.expert_used_count", "expert_used_count", 1));
    m.expert_gating_func      = (int) get_u32_fb("ext_loop.moe.gating_func", nullptr, "expert_gating_func", (uint32_t) m.expert_gating_func);
    m.expert_weights_scale    = get_f32_fb("ext_loop.moe.weights_scale", nullptr, "expert_weights_scale", 1.0f);
    m.expert_weights_norm_eps = get_f32_fb("ext_loop.moe.weights_norm_eps", nullptr, "expert_weights_norm_eps", 0.0f);
    m.n_expert_groups         = (int) get_u32_fb("ext_loop.moe.expert_group_count", nullptr, "expert_group_count", 0);
    m.n_group_used            = (int) get_u32_fb("ext_loop.moe.expert_group_used_count", nullptr, "expert_group_used_count", 0);
    m.swiglu_clamp_exp        = get_f32_fb("ext_loop.moe.swiglu_clamp_exp", nullptr, "ffn_swiglu_clamp_exp", 0.0f);
    if (!g_arch.empty()) {
        std::string rbl = arch_key("expert_router_bias_on_logits");
        if (r.has(rbl.c_str())) m.router_bias_on_logits = r.get_bool(rbl.c_str(), false);
    }
    if (!g_arch.empty()) {
        std::string ewn = arch_key("expert_weights_norm");
        if (r.has("ext_loop.moe.weights_norm")) m.expert_weights_norm = r.get_bool("ext_loop.moe.weights_norm", m.expert_weights_norm);
        else if (r.has(ewn.c_str()))            m.expert_weights_norm = r.get_bool(ewn.c_str(), m.expert_weights_norm);
    }
    if (m.expert_gating_func == 1) {
        m.softmax_before_topk = true;
    }
    m.chat_template  = r.get_str("tokenizer.chat_template", "");

    // --- scan tensors for shape fallbacks & auto-detection ---
    const int64_t nt = gguf_get_n_tensors(r.ctx);
    tensor_sizes.reserve((size_t) nt);
    int max_block = -1;
    for (int64_t i = 0; i < nt; i++) {
        const char * name = gguf_get_tensor_name(r.ctx, i);
        size_t bytes = gguf_get_tensor_size(r.ctx, i);
        tensor_sizes.emplace_back(name, bytes);
        if (std::strncmp(name, "blk.", 4) == 0) {
            int blk = std::atoi(name + 4);
            max_block = std::max(max_block, blk);
        }
    }
    if (m.n_layer == 0 && max_block >= 0) m.n_layer = max_block + 1;

    auto find_ne = [&](const char * name, int64_t * ne) -> bool {
        int64_t tid = gguf_find_tensor(r.ctx, name);
        if (tid < 0) return false;
        const int64_t * p = gguf_get_tensor_ne(r.ctx, tid);
        for (int d = 0; d < GGML_MAX_DIMS; d++) ne[d] = p[d];
        return true;
    };
    int64_t ne[GGML_MAX_DIMS] = {1,1,1,1};
    if (find_ne("token_embd.weight", ne)) {
        if (m.n_embd == 0)  m.n_embd  = (int) ne[0];
        if (m.n_vocab == 0) m.n_vocab = (int) ne[1];
    }
    if (m.n_head * m.head_dim == 0 && find_ne("blk.0.attn_q.weight", ne)) {
        int qdim = (int) ne[1];
        if (m.head_dim == 0) {
            int64_t qn_id = gguf_find_tensor(r.ctx, "blk.0.attn_q_norm.weight");
            if (qn_id >= 0) m.head_dim = (int) gguf_get_tensor_ne(r.ctx, qn_id)[0];
        }
        if (m.head_dim > 0 && m.n_head == 0) m.n_head = qdim / m.head_dim;
    }
    if (m.n_head_kv == 0 && find_ne("blk.0.attn_k.weight", ne)) {
        int kdim = (int) ne[1];
        if (m.head_dim > 0) m.n_head_kv = std::max(1, kdim / m.head_dim);
    }
    m.tied_output = (gguf_find_tensor(r.ctx, "output.weight") < 0);
    if (is_gemma4 && m.n_embd > 0 && std::fabs(m.embd_scale - 1.0f) < 1e-6f) {
        m.embd_scale = std::sqrt((float) m.n_embd);
    }
    if (m.n_expert == 0) {
        for (int l = 0; l < m.n_layer; l++) {
            char nb[96];
            std::snprintf(nb, sizeof(nb), "blk.%d.ffn_gate_up_exps.weight", l);
            if (find_ne(nb, ne) && ne[2] > 1) { m.n_expert = (int) ne[2]; break; }
            std::snprintf(nb, sizeof(nb), "blk.%d.ffn_gate_exps.weight", l);
            if (find_ne(nb, ne) && ne[2] > 1) { m.n_expert = (int) ne[2]; break; }
            std::snprintf(nb, sizeof(nb), "blk.%d.ffn_up_exps.weight", l);
            if (find_ne(nb, ne) && ne[2] > 1) { m.n_expert = (int) ne[2]; break; }
        }
    }

    // Per-block sub-layer presence & general ReLU^2 / sigmoid-bias auto-detection
    m.has_ssm = false;
    bool has_exp_probs_b = false;
    bool has_relu2_ffn   = false;
    if (m.n_layer > 0) {
        m.layer_has_attn.assign((size_t) m.n_layer, false);
        m.layer_has_ssm.assign((size_t) m.n_layer, false);
        m.layer_has_ffn.assign((size_t) m.n_layer, false);
        for (int l = 0; l < m.n_layer; l++) {
            char nb[96];
            auto has_t = [&](const char * suf) -> bool {
                std::snprintf(nb, sizeof(nb), "blk.%d.%s", l, suf);
                return gguf_find_tensor(r.ctx, nb) >= 0;
            };
            const bool ha = has_t("attn_q.weight") || has_t("attn_qkv.weight");
            const bool hs = has_t("ssm_in.weight");
            const bool has_gu = has_t("ffn_gate_up_exps.weight");
            const bool has_ge = has_t("ffn_gate_exps.weight");
            const bool has_ue = has_t("ffn_up_exps.weight");
            const bool has_de = has_t("ffn_down_exps.weight");
            const bool has_g  = has_t("ffn_gate.weight");
            const bool has_u  = has_t("ffn_up.weight");
            const bool has_d  = has_t("ffn_down.weight");
            const bool hf = (has_gu && has_de) || (has_ue && has_de) || (has_u && has_d);
            m.layer_has_attn[(size_t) l] = ha;
            m.layer_has_ssm[(size_t) l]  = hs;
            m.layer_has_ffn[(size_t) l]  = hf;
            if (hs) m.has_ssm = true;
            if (has_t("ffn_exp_probs_b.bias") || has_t("exp_probs_b.bias")) has_exp_probs_b = true;
            if ((has_ue && has_de && !has_ge && !has_gu) || (has_u && has_d && !has_g && !has_gu && !has_ge)) {
                has_relu2_ffn = true;
            }
            if (!m.qk_norm && has_t("attn_q_norm.weight") && has_t("attn_k_norm.weight")) m.qk_norm = true;
            if (!m.has_qkv_bias && (has_t("attn_q.bias") || has_t("attn_q.bias.weight"))) m.has_qkv_bias = true;
            if (!m.shared_expert &&
                (has_t("ffn_gate_shared.weight") || has_t("ffn_gate_shexp.weight") ||
                 has_t("ffn_up_shexp.weight") ||
                 (has_t("ffn_gate_inp.weight") && has_g))) {
                m.shared_expert = true;
            }
        }
    }
    if (has_relu2_ffn && m.ffn_act == "silu") {
        m.ffn_act = "relu2";
    }
    if (m.expert_gating_func == 0 && has_exp_probs_b) {
        m.expert_gating_func = 2; // Sigmoid routing with load-balancing selection bias (DeepSeek-V3 / Nemotron-H-MoE)
    }

    // Populate per-layer heterogeneous attention geometry arrays
    if (m.n_layer > 0) {
        m.layer_is_swa.resize((size_t) m.n_layer, false);
        if (m.sliding_window_pattern == 1) {
            std::fill(m.layer_is_swa.begin(), m.layer_is_swa.end(), m.sliding_window > 0);
        } else if (m.sliding_window_pattern == 2) {
            for (int l = 0; l < m.n_layer; l++) m.layer_is_swa[(size_t) l] = (m.sliding_window > 0 && (l % 2) == 0);
        } else if (m.sliding_window_pattern == 3) {
            m.layer_is_swa.resize((size_t) m.n_layer, false); // keep values parsed from GGUF bool array
        }

        if ((int) m.layer_n_head_kv.size() != m.n_layer) {
            m.layer_n_head_kv.assign((size_t) m.n_layer, m.n_head_kv > 0 ? m.n_head_kv : m.n_head);
        }
        m.layer_head_dim.assign((size_t) m.n_layer, m.head_dim);
        m.layer_use_rope.assign((size_t) m.n_layer, m.use_rope);
        m.layer_rope_theta.assign((size_t) m.n_layer, m.rope_theta);
        m.layer_rope_dim.assign((size_t) m.n_layer, m.rope_dim > 0 ? m.rope_dim : m.head_dim);

        for (int l = 0; l < m.n_layer; l++) {
            if (!m.layer_has_attn[(size_t) l]) {
                m.layer_n_head_kv[(size_t) l] = 0;
                m.layer_head_dim[(size_t) l]  = 0;
                m.layer_is_swa[(size_t) l]    = false;
                m.layer_use_rope[(size_t) l]  = false;
                continue;
            }
            if (m.use_rope && nope_interval > 0 && ((l + 1) % nope_interval) == 0) {
                m.layer_use_rope[(size_t) l] = false; // interleaved NoPE layer (e.g. Llama-4 iRoPE)
            }
            const bool swa = m.layer_is_swa[(size_t) l];
            int hd_l = (swa && m.head_dim_swa > 0) ? m.head_dim_swa : m.head_dim;
            if (hd_l <= 0) {
                char qname[64];
                std::snprintf(qname, sizeof(qname), "blk.%d.attn_q.weight", l);
                if (find_ne(qname, ne) && m.n_head > 0) hd_l = (int)(ne[1] / m.n_head);
            }
            if (hd_l > 0) {
                char kname[64];
                std::snprintf(kname, sizeof(kname), "blk.%d.attn_k.weight", l);
                if (kv_head_arr.empty() && find_ne(kname, ne)) {
                    m.layer_n_head_kv[(size_t) l] = std::max(1, (int)(ne[1] / hd_l));
                }
            }
            m.layer_head_dim[(size_t) l]   = hd_l;
            m.layer_rope_theta[(size_t) l] = (swa && m.rope_theta_swa > 0.0f) ? m.rope_theta_swa : m.rope_theta;
            m.layer_rope_dim[(size_t) l]   = (swa && m.rope_dim_swa > 0) ? m.rope_dim_swa
                                           : (m.rope_dim > 0 ? m.rope_dim : hd_l);
        }
    }

    // --- exact non-embedding parameter accounting (Meta AI arXiv:2609.40316v1, Appendix C.2) ---
    m.n_params_total  = 0;
    m.n_params_active = 0;
    m.layer_active_params.assign((size_t) std::max(0, m.n_layer), 0);
    for (int64_t i = 0; i < nt; i++) {
        const char * name = gguf_get_tensor_name(r.ctx, i);
        if (!name) continue;
        // Exclude token embeddings and LM output head per Meta Appendix C.2
        if (std::strcmp(name, "token_embd.weight") == 0 ||
            std::strcmp(name, "output.weight") == 0) {
            continue;
        }
        const int64_t * tne = gguf_get_tensor_ne(r.ctx, i);
        uint64_t elems = 1;
        for (int d = 0; d < GGML_MAX_DIMS; d++) {
            if (tne[d] > 0) elems *= (uint64_t) tne[d];
        }
        const bool is_routed_exp = (std::strstr(name, "_exps.") != nullptr);
        uint64_t active_elems = elems;
        if (is_routed_exp && m.n_expert > 0 && m.n_expert_used > 0) {
            active_elems = (uint64_t) std::llround((double) elems * (double) m.n_expert_used / (double) m.n_expert);
        }
        m.n_params_total  += elems;
        m.n_params_active += active_elems;
        if (std::strncmp(name, "blk.", 4) == 0) {
            int blk_idx = std::atoi(name + 4);
            if (blk_idx >= 0 && blk_idx < (int) m.layer_active_params.size()) {
                m.layer_active_params[(size_t) blk_idx] += active_elems;
            }
        }
    }

    // --- default loop schedule (ext_loop.loop.*) — Meta AI sparsity-aware R* & middle band ---
    LoopSchedule & s = m.schedule;
    const int dflt_s = m.n_layer >= 3 ? (int)(0.33 * m.n_layer) : 0;
    const int dflt_e = m.n_layer >= 3 ? std::max(dflt_s, (int)(0.67 * m.n_layer) - 1) : std::max(0, m.n_layer - 1);
    const int law_r  = loop_law_optimal_R(m);
    s.start_layer   = (int) r.get_u32("ext_loop.loop.start_layer", (uint32_t) dflt_s);
    s.end_layer     = (int) r.get_u32("ext_loop.loop.end_layer",   (uint32_t) dflt_e);
    s.repeats       = std::max(1, (int) r.get_u32("ext_loop.loop.repeats", (uint32_t) law_r));
    s.alpha         = r.get_f32("ext_loop.loop.alpha", 0.15f);
    s.blend_mode    = r.get_str("ext_loop.loop.blend_mode", "norm_match");
    s.preset_name   = (s.repeats == 1) ? "1pass" : "standard";

    if (m.n_layer <= 0 || m.n_embd <= 0) {
        err = "model dimensions not found in GGUF: " + path;
        return false;
    }
    if (s.end_layer >= m.n_layer || s.start_layer < 0 || s.start_layer > s.end_layer) {
        s.start_layer = dflt_s;
        s.end_layer   = dflt_e;
    }
    s.alpha = std::clamp(s.alpha, 0.0f, 0.50f);

    m.validate(err);
    return err.empty();
}

std::vector<ExecutionStep> ArchRegistry::resolve_schedule(const LoopSchedule & s) const {
    return build_schedule(meta, s);
}

std::vector<ExecutionStep> build_schedule(const ModelMeta & meta, const LoopSchedule & s) {
    std::vector<ExecutionStep> steps;
    const int L = meta.n_layer;
    const int S = std::clamp(s.start_layer, 0, std::max(0, L - 1));
    const int E = std::clamp(s.end_layer, S, std::max(0, L - 1));
    const int R = std::max(1, s.repeats);
    const int n_loop = E - S + 1;

    for (int l = 0; l < S; l++) {
        steps.push_back(ExecutionStep{ l, 0, false, l });
    }
    for (int r = 0; r < R; r++) {
        int64_t base = L + (r - 1) * n_loop;
        for (int l = S; l <= E; l++) {
            int slot = (r == 0) ? l : (int)(base + (l - S));
            steps.push_back(ExecutionStep{ l, r, r > 0, slot });
        }
    }
    for (int l = E + 1; l < L; l++) {
        steps.push_back(ExecutionStep{ l, 0, false, l });
    }
    return steps;
}

} // namespace ext_loop
