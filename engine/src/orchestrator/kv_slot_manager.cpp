// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// kv_slot_manager.cpp — Virtual KV slot pool + exact prefix cache.
#include "orchestrator/kv_slot_manager.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace ext_loop {

namespace {

ggml_type to_ggml_kv(KvType t) {
    switch (t) {
        case KvType::Q8_0: return GGML_TYPE_Q8_0;
        case KvType::F32:  return GGML_TYPE_F32;
        default:           return GGML_TYPE_F16;
    }
}

} // namespace

KVSlotManager::~KVSlotManager() {
    release();
}

void KVSlotManager::release() {
    slot_k_.clear();
    slot_v_.clear();
    slot_on_gpu_.clear();
    slot_kdim_.clear();
    slot_row_bytes_.clear();
    if (gpu_buf_) { ggml_backend_buffer_free(gpu_buf_); gpu_buf_ = nullptr; }
    if (gpu_ctx_) { ggml_free(gpu_ctx_); gpu_ctx_ = nullptr; }
    if (buf_)     { ggml_backend_buffer_free(buf_); buf_ = nullptr; }
    if (ctx_)     { ggml_free(ctx_); ctx_ = nullptr; }
    allocated_slots_ = 0;
    gpu_slots_ = 0;
    total_bytes_ = 0;
    invalidate_prefix();
}

bool KVSlotManager::allocate_hybrid_per_slot(ggml_backend_t cpu_backend,
                                             ggml_backend_t gpu_backend,
                                             const std::vector<bool> & slot_on_gpu,
                                             const std::vector<int> & slot_kdims,
                                             int max_ctx,
                                             KvType kv_type,
                                             std::string & err) {
    release();
    err.clear();
    const int max_slots = (int) slot_on_gpu.size();
    if (!cpu_backend || max_slots <= 0 || (int) slot_kdims.size() != max_slots || max_ctx <= 0) {
        err = "invalid KV slot allocation parameters";
        return false;
    }

    int max_kdim = 0;
    int active_slots = 0;
    bool all_q8_ok = true;
    for (int kd : slot_kdims) {
        if (kd < 0) {
            err = "invalid per-slot KV dimension";
            return false;
        }
        if (kd == 0) continue; // non-attention block (e.g. SSM-only / MoE-only in hybrid architectures)
        active_slots++;
        max_kdim = std::max(max_kdim, kd);
        if ((kd % 32) != 0) all_q8_ok = false;
    }

    KvType eff_type = kv_type;
    if (eff_type == KvType::Auto) eff_type = KvType::F16;
    if (eff_type == KvType::Q8_0 && !all_q8_ok) eff_type = KvType::F16;
    const ggml_type gt = to_ggml_kv(eff_type);

    int n_gpu = 0, n_cpu = 0;
    for (int s = 0; s < max_slots; s++) {
        if (slot_kdims[(size_t) s] <= 0) continue;
        if (slot_on_gpu[s] && gpu_backend) n_gpu++;
        else n_cpu++;
    }

    auto try_build = [&](bool allow_gpu) -> bool {
        slot_k_.assign((size_t) max_slots, nullptr);
        slot_v_.assign((size_t) max_slots, nullptr);
        slot_on_gpu_.assign((size_t) max_slots, false);

        const int ng = allow_gpu ? n_gpu : 0;
        const int nc = allow_gpu ? n_cpu : active_slots;
        if (ng > 0) {
            const size_t gov = ggml_tensor_overhead() * (size_t) ng * 2u + 65536u;
            gpu_ctx_ = ggml_init({ .mem_size = gov, .mem_buffer = nullptr, .no_alloc = true });
            if (!gpu_ctx_) return false;
        }
        if (nc > 0) {
            const size_t cov = ggml_tensor_overhead() * (size_t) nc * 2u + 65536u;
            ctx_ = ggml_init({ .mem_size = cov, .mem_buffer = nullptr, .no_alloc = true });
            if (!ctx_) return false;
        }

        for (int s = 0; s < max_slots; s++) {
            if (slot_kdims[(size_t) s] <= 0) continue;
            const bool on_g = allow_gpu && gpu_backend && slot_on_gpu[s];
            ggml_context * c = on_g ? gpu_ctx_ : ctx_;
            ggml_tensor * k = ggml_new_tensor_2d(c, gt, slot_kdims[(size_t) s], max_ctx);
            ggml_tensor * v = ggml_new_tensor_2d(c, gt, slot_kdims[(size_t) s], max_ctx);
            if (!k || !v) return false;
            slot_k_[s] = k;
            slot_v_[s] = v;
            slot_on_gpu_[s] = on_g;
        }

        if (ng > 0) {
            gpu_buf_ = ggml_backend_alloc_ctx_tensors(gpu_ctx_, gpu_backend);
            if (!gpu_buf_) return false;
            ggml_backend_buffer_clear(gpu_buf_, 0);
        }
        if (nc > 0) {
            buf_ = ggml_backend_alloc_ctx_tensors(ctx_, cpu_backend);
            if (!buf_) return false;
            ggml_backend_buffer_clear(buf_, 0);
        }
        gpu_slots_ = ng;
        return true;
    };

    if (!try_build(/*allow_gpu=*/true)) {
        if (n_gpu > 0) {
            fprintf(stderr, "[ext_loop] GPU virtual KV alloc failed; falling back to CPU KV pool\n");
            release();
            if (!try_build(/*allow_gpu=*/false)) {
                release();
                err = "failed to allocate virtual KV backend buffer";
                return false;
            }
        } else {
            release();
            err = "failed to allocate virtual KV backend buffer";
            return false;
        }
    }

    allocated_slots_ = max_slots;
    kdim_            = max_kdim;
    max_ctx_         = max_ctx;
    kv_type_         = eff_type;
    ggml_kv_type_    = gt;
    slot_kdim_       = slot_kdims;
    slot_row_bytes_.assign((size_t) max_slots, 0);
    row_bytes_       = 0;
    total_bytes_     = 0;
    for (int s = 0; s < max_slots; s++) {
        if (slot_kdims[(size_t) s] <= 0) {
            slot_row_bytes_[(size_t) s] = 0;
            continue;
        }
        const size_t rb = ggml_row_size(gt, slot_kdims[(size_t) s]);
        slot_row_bytes_[(size_t) s] = rb;
        row_bytes_ = std::max(row_bytes_, rb);
        total_bytes_ += 2u * (size_t) max_ctx * rb;
    }
    invalidate_prefix();
    return true;
}

bool KVSlotManager::ensure_slots_hybrid_per_slot(ggml_backend_t cpu_backend,
                                                 ggml_backend_t gpu_backend,
                                                 const std::vector<bool> & slot_on_gpu,
                                                 const std::vector<int> & slot_kdims,
                                                 std::string & err) {
    const int needed = (int) slot_on_gpu.size();
    bool same_layout = (needed == allocated_slots_) &&
                       (slot_on_gpu_.size() == slot_on_gpu.size()) &&
                       (slot_kdim_.size() == slot_kdims.size());
    if (same_layout) {
        for (int i = 0; i < needed; i++) {
            const bool want_g = gpu_backend && slot_on_gpu[i];
            if (slot_on_gpu_[i] != want_g || slot_kdim_[(size_t) i] != slot_kdims[(size_t) i]) {
                same_layout = false;
                break;
            }
        }
    }
    if (same_layout) return true;
    const int max_ctx = max_ctx_;
    const KvType kt = kv_type_;
    return allocate_hybrid_per_slot(cpu_backend, gpu_backend, slot_on_gpu, slot_kdims, max_ctx, kt, err);
}

int KVSlotManager::match_prefix(const std::vector<int32_t> & prompt_tokens,
                                const LoopSchedule & sched) const {
    if (cached_tokens_.empty() || prompt_tokens.size() <= 1) return 0;
    if (cached_S_ != sched.start_layer ||
        cached_E_ != sched.end_layer ||
        cached_R_ != sched.repeats ||
        std::fabs(cached_alpha_ - sched.alpha) > 1e-6f ||
        cached_blend_ != sched.blend_mode) {
        return 0;
    }
    const size_t lim = std::min(cached_tokens_.size(), prompt_tokens.size() - 1);
    size_t matched = 0;
    while (matched < lim && cached_tokens_[matched] == prompt_tokens[matched]) {
        matched++;
    }
    return (int) matched;
}

bool KVSlotManager::match_exact_logits(const std::vector<int32_t> & prompt_tokens,
                                       const LoopSchedule & sched,
                                       std::vector<float> & out_logits) const {
    if (cached_tokens_.empty() || cached_last_logits_.empty()) return false;
    if (cached_tokens_.size() != prompt_tokens.size()) return false;
    if (cached_S_ != sched.start_layer ||
        cached_E_ != sched.end_layer ||
        cached_R_ != sched.repeats ||
        std::fabs(cached_alpha_ - sched.alpha) > 1e-6f ||
        cached_blend_ != sched.blend_mode) {
        return false;
    }
    if (cached_tokens_ != prompt_tokens) return false;
    out_logits = cached_last_logits_;
    return true;
}

void KVSlotManager::record_prefix(const std::vector<int32_t> & tokens_processed,
                                  const LoopSchedule & sched,
                                  const std::vector<float> * last_logits) {
    cached_tokens_ = tokens_processed;
    if (last_logits && !last_logits->empty()) {
        cached_last_logits_ = *last_logits;
    } else {
        cached_last_logits_.clear();
    }
    cached_S_      = sched.start_layer;
    cached_E_      = sched.end_layer;
    cached_R_      = sched.repeats;
    cached_alpha_  = sched.alpha;
    cached_blend_  = sched.blend_mode;
}

void KVSlotManager::invalidate_prefix() {
    cached_tokens_.clear();
    cached_last_logits_.clear();
    cached_S_ = cached_E_ = cached_R_ = -1;
    cached_alpha_ = -1.0f;
    cached_blend_.clear();
}

} // namespace ext_loop
