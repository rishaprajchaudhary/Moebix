// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// planner.hpp — machine-adaptive RAM+VRAM placement.
// Probes compiled ggml backends (CUDA/Metal/Vulkan/CPU), reads free VRAM and
// host RAM, picks safe KV precision and context size, and computes exact GPU
// layer offload counts.
#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "ext_loop.hpp"
#include "ggml.h"
#include "ggml-backend.h"

namespace ext_loop {

struct PlacementPlan {
    int    gpu_layers        = 0;
    int    gpu_attn_layers   = 0;
    int    gpu_expert_layers = 0;
    int    gpu_kv_slots      = 0;
    int    max_ctx_safe      = 4096;
    KvType kv_type           = KvType::F16;
    size_t kv_bytes          = 0;
    size_t gpu_weight_bytes  = 0;
    size_t cpu_weight_bytes  = 0;
    bool   fits_in_ram       = true;
    bool   fits_in_vram      = false;
    std::unordered_map<std::string, bool> tensor_on_gpu;
    std::vector<bool> layer_attn_on_gpu;
    std::vector<bool> layer_exps_on_gpu;
    std::string summary;
};

struct BackendSet {
    ggml_backend_t gpu = nullptr;   // null => CPU-only machine
    ggml_backend_t cpu = nullptr;
    size_t vram_total = 0;
    size_t vram_free  = 0;
    size_t ram_total  = 0;
    size_t ram_free   = 0;
    int    n_threads  = 4;
    int    gpu_index  = -1;
    std::string device_name  = "cpu";
    std::string report;             // human-readable hardware summary

    BackendSet() = default;
    ~BackendSet();

    BackendSet(BackendSet && o) noexcept;
    BackendSet & operator=(BackendSet && o) noexcept;
    BackendSet(const BackendSet &) = delete;
    BackendSet & operator=(const BackendSet &) = delete;
};

// Query host system memory (free/total bytes). Returns true on success.
bool query_host_memory(size_t & free_bytes, size_t & total_bytes);

// List all discovered GGML backend devices (CPU, Vulkan, CUDA, Metal, HIP, SYCL).
std::string list_backend_devices();

// Init CPU (+GPU if compiled/loaded & present). n_threads<=0 => auto-detect; gpu_device<0 => first GPU.
BackendSet init_backends(int n_threads, int gpu_device = -1);

// Estimate bytes for one KV type given (n_slots, kdim, ctx_len).
size_t estimate_kv_bytes(int n_slots, int kdim, int ctx_len, KvType kv_type);

// Resolve KvType::Auto against head_dim and available memory.
KvType resolve_kv_type(KvType requested, int head_dim, size_t kv_f16_bytes, size_t ram_free);

// Full hardware placement plan (MoE + loop-aware per-tensor GPU/CPU split).
PlacementPlan plan_placement(const BackendSet & bs,
                             const ModelMeta & meta,
                             const LoopSchedule & sched,
                             const std::vector<std::pair<std::string, size_t>> & tensor_sizes,
                             size_t total_weight_bytes,
                             int requested_ctx,
                             const EngineParams & params);

// Legacy overload (no per-tensor table).
PlacementPlan plan_placement(const BackendSet & bs,
                             const ModelMeta & meta,
                             const LoopSchedule & sched,
                             size_t total_weight_bytes,
                             int requested_ctx,
                             const EngineParams & params);

} // namespace ext_loop
