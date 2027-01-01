// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// kv_slot_manager.hpp — Virtual KV slot pool & prompt prefix cache.
// Owns slot_k/slot_v descriptors for all T_virt = L + (R-1)*(E-S+1) virtual slots
// and tracks the cached prompt prefix across requests. Changing (S,E,R,alpha)
// invalidates only the cached prefix — weights stay completely untouched.
#pragma once

#include "ext_loop.hpp"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ext_loop {

class KVSlotManager {
public:
    KVSlotManager() = default;
    ~KVSlotManager();

    KVSlotManager(const KVSlotManager &) = delete;
    KVSlotManager & operator=(const KVSlotManager &) = delete;

    // Hybrid GPU/CPU allocation with heterogeneous per-slot kdim (e.g. Gemma 4 iSWA: 2048 SWA / 1024 Full).
    bool allocate_hybrid_per_slot(ggml_backend_t cpu_backend,
                                  ggml_backend_t gpu_backend,
                                  const std::vector<bool> & slot_on_gpu,
                                  const std::vector<int> & slot_kdims,
                                  int max_ctx,
                                  KvType kv_type,
                                  std::string & err);

    void release();

    // Ensure virtual KV pool matches requested per-slot GPU placement and kdims (reuses pool when unchanged).
    bool ensure_slots_hybrid_per_slot(ggml_backend_t cpu_backend,
                                      ggml_backend_t gpu_backend,
                                      const std::vector<bool> & slot_on_gpu,
                                      const std::vector<int> & slot_kdims,
                                      std::string & err);

    // Prefix cache: returns number of leading prompt tokens whose exact K/V states
    // are already valid in ALL virtual slots for the given loop schedule.
    int match_prefix(const std::vector<int32_t> & prompt_tokens,
                     const LoopSchedule & sched) const;

    // Exact P-token prefix + cached final-token logits check (0.0 ms prefill for SC branches 2..N).
    bool match_exact_logits(const std::vector<int32_t> & prompt_tokens,
                            const LoopSchedule & sched,
                            std::vector<float> & out_logits) const;

    // Update cached prefix (and optional final-token logits) after prefill finishes.
    void record_prefix(const std::vector<int32_t> & tokens_processed,
                       const LoopSchedule & sched,
                       const std::vector<float> * last_logits = nullptr);

    // Drop cached prefix (e.g. on loop preset change or explicit reset).
    void invalidate_prefix();

    int    cached_prefix_len() const { return (int) cached_tokens_.size(); }

    ggml_tensor * key_slot(int64_t slot) const { return slot_k_[slot]; }
    ggml_tensor * val_slot(int64_t slot) const { return slot_v_[slot]; }

    int    allocated_slots() const { return allocated_slots_; }
    int    gpu_slots()       const { return gpu_slots_; }
    int    kdim()            const { return kdim_; }
    int    kdim(int64_t slot) const {
        return (slot >= 0 && (size_t) slot < slot_kdim_.size()) ? slot_kdim_[(size_t) slot] : kdim_;
    }
    int    max_ctx()         const { return max_ctx_; }
    KvType kv_type()         const { return kv_type_; }
    ggml_type ggml_kv_type() const { return ggml_kv_type_; }
    size_t row_bytes()       const { return row_bytes_; }
    size_t row_bytes(int64_t slot) const {
        return (slot >= 0 && (size_t) slot < slot_row_bytes_.size()) ? slot_row_bytes_[(size_t) slot] : row_bytes_;
    }
    size_t total_bytes()     const { return total_bytes_; }

private:
    ggml_context *          ctx_     = nullptr; // CPU KV slot descriptors
    ggml_backend_buffer_t   buf_     = nullptr; // CPU KV buffer
    ggml_context *          gpu_ctx_ = nullptr; // GPU KV slot descriptors
    ggml_backend_buffer_t   gpu_buf_ = nullptr; // GPU KV buffer
    std::vector<ggml_tensor *> slot_k_;
    std::vector<ggml_tensor *> slot_v_;
    std::vector<bool>          slot_on_gpu_;
    std::vector<int>           slot_kdim_;
    std::vector<size_t>        slot_row_bytes_;

    int    allocated_slots_ = 0;
    int    gpu_slots_       = 0;
    int    kdim_            = 0;
    int    max_ctx_         = 0;
    KvType kv_type_         = KvType::F16;
    ggml_type ggml_kv_type_ = GGML_TYPE_F16;
    size_t row_bytes_       = 0;
    size_t total_bytes_     = 0;

    // Cached prefix state (invalidated if schedule fingerprint changes)
    std::vector<int32_t> cached_tokens_;
    std::vector<float>   cached_last_logits_;
    int   cached_S_     = -1;
    int   cached_E_     = -1;
    int   cached_R_     = -1;
    float cached_alpha_ = -1.0f;
    std::string cached_blend_;
};

} // namespace ext_loop
