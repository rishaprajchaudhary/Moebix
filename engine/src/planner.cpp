// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// planner.cpp — machine-adaptive backend setup, RAM/VRAM probing, and
// layer + KV cache placement planner.
#include "planner.hpp"

#include "ggml-cpu.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <fstream>
#include <string>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace ext_loop {

bool query_host_memory(size_t & free_bytes, size_t & total_bytes) {
    free_bytes = 0;
    total_bytes = 0;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        free_bytes  = (size_t) ms.ullAvailPhys;
        total_bytes = (size_t) ms.ullTotalPhys;
        return true;
    }
    return false;
#elif defined(__linux__)
    std::ifstream f("/proc/meminfo");
    if (!f) return false;
    std::string k;
    size_t v = 0;
    std::string unit;
    while (f >> k >> v >> unit) {
        if (k == "MemTotal:")     total_bytes = v * 1024;
        if (k == "MemAvailable:") free_bytes  = v * 1024;
    }
    return total_bytes > 0;
#elif defined(__APPLE__)
    int64_t mem = 0;
    size_t len = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) == 0 && mem > 0) {
        total_bytes = (size_t) mem;
        free_bytes  = (size_t) (mem / 2); // conservative fallback
        return true;
    }
    return false;
#else
    return false;
#endif
}

BackendSet::~BackendSet() {
    if (gpu) ggml_backend_free(gpu);
    if (cpu) ggml_backend_free(cpu);
}

BackendSet::BackendSet(BackendSet && o) noexcept
    : gpu(o.gpu), cpu(o.cpu), vram_total(o.vram_total), vram_free(o.vram_free),
      ram_total(o.ram_total), ram_free(o.ram_free), n_threads(o.n_threads),
      gpu_index(o.gpu_index), device_name(std::move(o.device_name)), report(std::move(o.report)) {
    o.gpu = nullptr; o.cpu = nullptr;
}

BackendSet & BackendSet::operator=(BackendSet && o) noexcept {
    if (this != &o) {
        if (gpu) ggml_backend_free(gpu);
        if (cpu) ggml_backend_free(cpu);
        gpu = o.gpu; cpu = o.cpu;
        vram_total = o.vram_total; vram_free = o.vram_free;
        ram_total = o.ram_total; ram_free = o.ram_free;
        n_threads = o.n_threads; gpu_index = o.gpu_index;
        device_name = std::move(o.device_name);
        report = std::move(o.report);
        o.gpu = nullptr; o.cpu = nullptr;
    }
    return *this;
}

static void ensure_backends_loaded() {
    static std::once_flag once;
    std::call_once(once, []() {
#if defined(_WIN32)
        // Auto-discover local CUDA runtime DLLs (e.g. Ollama cuda_v12/v13 or llama.cpp dir)
        // so ggml-cuda.dll loads cleanly without manual PATH edits.
        const char * local_app = std::getenv("LOCALAPPDATA");
        const char * cur_path  = std::getenv("PATH");
        std::string extra_path;
        if (local_app && *local_app) {
            extra_path += std::string(local_app) + "\\Programs\\Ollama\\lib\\ollama\\cuda_v12;";
            extra_path += std::string(local_app) + "\\Programs\\Ollama\\lib\\ollama\\cuda_v13;";
        }
#ifdef EXT_LOOP_BACKEND_SEARCH_DIR
        extra_path += std::string(EXT_LOOP_BACKEND_SEARCH_DIR) + ";";
#endif
        if (!extra_path.empty()) {
            std::string new_path = "PATH=" + extra_path + (cur_path ? cur_path : "");
            _putenv(new_path.c_str());
        }
#if defined(__MINGW32__) && !defined(EXT_LOOP_USE_DYNAMIC_GGML)
        // MSYS2 shaderc does not yet parse experimental GL_NV_cooperative_matrix_decode_vector / GL_EXT_float_e2m1.
        // Disabling those two keeps full KHR_cooperative_matrix FP16 tensor cores & MXFP4 decode enabled on RTX 40/50 GPUs.
        if (!std::getenv("GGML_VK_DISABLE_COOPMAT2")) {
            _putenv("GGML_VK_DISABLE_COOPMAT2=1");
        }
        if (!std::getenv("GGML_VK_DISABLE_OCP_FP4")) {
            _putenv("GGML_VK_DISABLE_OCP_FP4=1");
        }
#endif
#endif
#ifdef _WIN32
        // Enable Blackwell / CUDA host-registered DMA & Programmatic Dependent Launch (PDL).
        // Keep cuBLAS at safe FP32 accumulation (f16 compute showed rounding drift on long reasoning chains).
        if (!std::getenv("GGML_CUDA_REGISTER_HOST")) {
            _putenv("GGML_CUDA_REGISTER_HOST=1");
        }
        if (!std::getenv("GGML_CUDA_PDL")) {
            _putenv("GGML_CUDA_PDL=1");
        }
#endif
#ifdef EXT_LOOP_BACKEND_SEARCH_DIR
        ggml_backend_load_all_from_path(EXT_LOOP_BACKEND_SEARCH_DIR);
#endif
        ggml_backend_load_all();
    });
}

static const char * dev_name_or(ggml_backend_dev_t d, const char * fallback) {
    if (!d) return fallback;
    const char * n = ggml_backend_dev_name(d);
    return (n && *n) ? n : fallback;
}

static const char * dev_type_str(enum ggml_backend_dev_type t) {
    switch (t) {
        case GGML_BACKEND_DEVICE_TYPE_CPU:   return "CPU";
        case GGML_BACKEND_DEVICE_TYPE_GPU:   return "GPU";
        case GGML_BACKEND_DEVICE_TYPE_IGPU:  return "IGPU";
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: return "ACCEL";
        default:                             return "OTHER";
    }
}

std::string list_backend_devices() {
    ensure_backends_loaded();
    std::ostringstream oss;
    const size_t n = ggml_backend_dev_count();
    int gpu_idx = 0;
    for (size_t i = 0; i < n; i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (!d) continue;
        const auto dt = ggml_backend_dev_type(d);
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(d, &free_b, &total_b);
        const char * name = dev_name_or(d, "unknown");
        const char * desc = ggml_backend_dev_description(d);
        oss << "  [" << i << "] " << dev_type_str(dt);
        if (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            oss << " (gpu_device=" << gpu_idx++ << ")";
        }
        oss << " : " << name;
        if (desc && *desc && std::strcmp(desc, name) != 0) oss << " (" << desc << ")";
        if (total_b > 0) {
            char mb[96];
            std::snprintf(mb, sizeof(mb), " | mem=%.1f/%.1f GiB",
                          free_b / 1073741824.0, total_b / 1073741824.0);
            oss << mb;
        }
        oss << "\n";
    }
    if (n == 0) oss << "  (no ggml backend devices registered)\n";
    return oss.str();
}

BackendSet init_backends(int n_threads, int gpu_device) {
    ensure_backends_loaded();
    BackendSet bs;

    int hw = (int) std::thread::hardware_concurrency();
    if (hw <= 0) hw = 4;
    // Match llama.cpp physical-core heuristic: avoid SMT/hyperthread contention on bandwidth-bound CPU MoE.
    int auto_nt = (hw >= 8) ? std::clamp(hw / 2, 4, 16) : hw;
    int nt = n_threads > 0 ? n_threads : auto_nt;
    bs.n_threads = nt;

#ifdef EXT_LOOP_USE_DYNAMIC_GGML
    ggml_backend_dev_t cdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    GGML_ASSERT(cdev && "failed to locate dynamic CPU backend device");
    bs.cpu = ggml_backend_dev_init(cdev, nullptr);
    GGML_ASSERT(bs.cpu && "failed to init dynamic CPU backend");
    {
        ggml_backend_reg_t creg = ggml_backend_dev_backend_reg(cdev);
        auto set_nt = creg ? (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(creg, "ggml_backend_set_n_threads") : nullptr;
        if (set_nt) set_nt(bs.cpu, nt);
    }
#else
    bs.cpu = ggml_backend_cpu_init();
    GGML_ASSERT(bs.cpu && "failed to init CPU backend");
    ggml_backend_cpu_set_n_threads(bs.cpu, nt);
#endif

    query_host_memory(bs.ram_free, bs.ram_total);

    // Collect all discrete GPU and iGPU devices discovered by GGML
    std::vector<ggml_backend_dev_t> gdevs;
    const size_t ndev = ggml_backend_dev_count();
    for (size_t i = 0; i < ndev; i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (!d) continue;
        const auto dt = ggml_backend_dev_type(d);
        if (dt == GGML_BACKEND_DEVICE_TYPE_GPU) gdevs.push_back(d);
    }
    for (size_t i = 0; i < ndev; i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (!d) continue;
        const auto dt = ggml_backend_dev_type(d);
        if (dt == GGML_BACKEND_DEVICE_TYPE_IGPU) gdevs.push_back(d);
    }

    ggml_backend_dev_t chosen = nullptr;
    int chosen_idx = -1;
    if (!gdevs.empty()) {
        if (gpu_device >= 0 && (size_t) gpu_device < gdevs.size()) {
            chosen = gdevs[(size_t) gpu_device];
            chosen_idx = gpu_device;
        } else {
            chosen = gdevs[0];
            chosen_idx = 0;
        }
    }
    if (chosen) {
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(chosen, &free_b, &total_b);
        bs.gpu = ggml_backend_dev_init(chosen, nullptr);
        if (bs.gpu) {
            bs.vram_free   = free_b;
            bs.vram_total  = total_b;
            bs.gpu_index   = chosen_idx;
            bs.device_name = dev_name_or(chosen, "gpu");
        }
    }

    char buf[256];
    std::snprintf(buf, sizeof(buf), "threads=%d", nt);
    bs.report += buf;
    if (bs.ram_total > 0) {
        std::snprintf(buf, sizeof(buf), ", ram_free=%.1f/%.1fGiB",
            bs.ram_free / 1073741824.0, bs.ram_total / 1073741824.0);
        bs.report += buf;
    }
    if (bs.gpu) {
        std::snprintf(buf, sizeof(buf),
            ", device=%s vram_free=%.1f/%.1fGiB", bs.device_name.c_str(),
            bs.vram_free / 1073741824.0, bs.vram_total / 1073741824.0);
        bs.report += buf;
    } else {
        bs.report += ", device=cpu-only";
    }
    return bs;
}

size_t estimate_kv_bytes(int n_slots, int kdim, int ctx_len, KvType kv_type) {
    if (n_slots <= 0 || kdim <= 0 || ctx_len <= 0) return 0;
    ggml_type gt = GGML_TYPE_F16;
    if (kv_type == KvType::F32)  gt = GGML_TYPE_F32;
    if (kv_type == KvType::Q8_0) gt = GGML_TYPE_Q8_0;
    const size_t row_b = ggml_row_size(gt, kdim);
    return (size_t) n_slots * 2u * (size_t) ctx_len * row_b;
}

KvType resolve_kv_type(KvType requested, int head_dim, size_t kv_f16_bytes, size_t ram_free) {
    const bool q8_ok = (head_dim > 0 && (head_dim % 32) == 0);
    if (requested == KvType::Q8_0) {
        if (q8_ok) return KvType::Q8_0;
        return KvType::F16; // fallback cleanly when head_dim isn't block-aligned
    }
    if (requested == KvType::F32) return KvType::F32;
    if (requested == KvType::F16) return KvType::F16;
    // Auto: prefer Q8_0 when KV would consume >25% of free RAM and head_dim aligns
    if (q8_ok && ram_free > 0 && kv_f16_bytes > (ram_free / 4)) {
        return KvType::Q8_0;
    }
    return KvType::F16;
}

namespace {

int plan_gpu_layers(const BackendSet & bs, size_t bytes_per_layer,
                    size_t total_bytes, int n_layer,
                    const EngineParams & params) {
    if (!bs.gpu || n_layer <= 0 || bytes_per_layer == 0 || params.n_gpu_layers == 0) return 0;

    if (params.n_gpu_layers > 0) {
        return std::min(params.n_gpu_layers, n_layer);
    }

    double budget = (double) bs.vram_free * std::clamp(params.vram_budget_frac, 0.1f, 0.98f);
    if (budget < 0.0) budget = 0.0;
    long fit = (long) (budget / (double) bytes_per_layer);
    int n = (int) std::min<long>(fit, n_layer);
    if ((size_t) n * bytes_per_layer > total_bytes) {
        n = (int) (total_bytes / bytes_per_layer);
    }
    return std::max(0, n);
}

int parse_blk_id(const std::string & name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    return std::atoi(name.c_str() + 4);
}

bool is_moe_expert_slab(const std::string & name) {
    return name.find("ffn_gate_up_exps") != std::string::npos ||
           name.find("ffn_gate_exps")    != std::string::npos ||
           name.find("ffn_up_exps")      != std::string::npos ||
           name.find("ffn_down_exps")    != std::string::npos;
}

bool is_dense_ffn_weight(const std::string & name) {
    return name.find("ffn_gate.weight") != std::string::npos ||
           name.find("ffn_up.weight")   != std::string::npos ||
           name.find("ffn_down.weight") != std::string::npos;
}

bool is_slab_aux_param(const std::string & name) {
    return name.find(".bias") != std::string::npos || name.find(".scale") != std::string::npos;
}

// Match --override-tensor PATTERN=CPU|GPU (simple substring or wildcard '*' matching)
int match_tensor_override(const std::string & name, const std::vector<std::string> & overrides) {
    for (const std::string & ov : overrides) {
        size_t eq = ov.rfind('=');
        if (eq == std::string::npos || eq == 0 || eq + 1 >= ov.size()) continue;
        std::string pat = ov.substr(0, eq);
        std::string tgt = ov.substr(eq + 1);
        for (char & c : tgt) c = (char) std::toupper((unsigned char) c);
        bool matched = false;
        if (pat.find('*') == std::string::npos) {
            matched = (name.find(pat) != std::string::npos);
        } else {
            // Simple glob '*' matcher
            size_t pi = 0, ni = 0, star = std::string::npos, match_n = 0;
            while (ni < name.size()) {
                if (pi < pat.size() && pat[pi] == name[ni]) { pi++; ni++; }
                else if (pi < pat.size() && pat[pi] == '*') { star = pi++; match_n = ni; }
                else if (star != std::string::npos) { pi = star + 1; ni = ++match_n; }
                else { break; }
            }
            while (pi < pat.size() && pat[pi] == '*') pi++;
            matched = (ni == name.size() && pi == pat.size());
        }
        if (matched) {
            if (tgt == "GPU" || tgt == "CUDA" || tgt == "VULKAN" || tgt == "METAL") return 1;
            if (tgt == "CPU") return 0;
        }
    }
    return -1; // no override
}

} // namespace

PlacementPlan plan_placement(const BackendSet & bs,
                             const ModelMeta & meta,
                             const LoopSchedule & sched,
                             const std::vector<std::pair<std::string, size_t>> & tensor_sizes,
                             size_t total_weight_bytes,
                             int requested_ctx,
                             const EngineParams & params) {
    PlacementPlan pl;
    const int L = std::max(0, meta.n_layer);
    const int n_slots = L;
    const int kdim_max = meta.max_kdim();
    auto layer_kdim = [&](int l) -> int {
        if (l >= 0 && (size_t) l < meta.layer_has_attn.size() && !meta.layer_has_attn[(size_t) l]) {
            return 0;
        }
        if (l >= 0 && (size_t) l < meta.layer_n_head_kv.size() && (size_t) l < meta.layer_head_dim.size()) {
            return std::max(0, meta.layer_n_head_kv[(size_t) l] * meta.layer_head_dim[(size_t) l]);
        }
        return std::max(1, kdim_max);
    };
    auto layer_ssm_state_bytes = [&](int l) -> size_t {
        if (!meta.has_ssm || l < 0 || (size_t) l >= meta.layer_has_ssm.size() || !meta.layer_has_ssm[(size_t) l]) {
            return 0;
        }
        const size_t conv_ch = (size_t) meta.ssm_inner_size + 2u * (size_t) meta.ssm_group_count * (size_t) meta.ssm_state_size;
        const size_t conv_b  = (size_t) std::max(1, meta.ssm_conv_kernel - 1) * conv_ch * sizeof(float);
        const size_t ssm_b   = (size_t) meta.ssm_state_size * (size_t) meta.ssm_inner_size * sizeof(float);
        return conv_b + ssm_b;
    };
    const size_t per_layer = L > 0 ? total_weight_bytes / (size_t) L : total_weight_bytes;

    size_t kv_f16 = 0;
    int attn_slots = 0;
    for (int l = 0; l < L; l++) {
        const int kd = layer_kdim(l);
        if (kd > 0) {
            kv_f16 += estimate_kv_bytes(1, kd, requested_ctx, KvType::F16);
            attn_slots++;
        }
    }
    pl.kv_type  = resolve_kv_type(params.kv_type, meta.head_dim, kv_f16, bs.ram_free);
    pl.kv_bytes = 0;
    for (int l = 0; l < L; l++) {
        const int kd = layer_kdim(l);
        if (kd > 0) pl.kv_bytes += estimate_kv_bytes(1, kd, requested_ctx, pl.kv_type);
    }

    pl.layer_attn_on_gpu.assign((size_t) L, false);
    pl.layer_exps_on_gpu.assign((size_t) L, false);

    // MoE + loop-aware per-tensor hybrid GPU/CPU placement
    if (!bs.gpu || params.n_gpu_layers == 0 || L == 0) {
        for (const auto & kv : tensor_sizes) pl.tensor_on_gpu[kv.first] = false;
        pl.gpu_weight_bytes = 0;
        pl.cpu_weight_bytes = total_weight_bytes;
        pl.gpu_layers = 0;
        pl.fits_in_vram = false;
    } else if (tensor_sizes.empty()) {
        // Legacy fallback when tensor_sizes not supplied
        pl.gpu_layers = plan_gpu_layers(bs, per_layer, total_weight_bytes, L, params);
        for (int l = 0; l < pl.gpu_layers && l < L; l++) {
            pl.layer_attn_on_gpu[l] = true;
            pl.layer_exps_on_gpu[l] = true;
        }
        pl.gpu_attn_layers = pl.gpu_layers;
        pl.gpu_expert_layers = pl.gpu_layers;
        pl.gpu_weight_bytes = (size_t) pl.gpu_layers * per_layer;
        pl.cpu_weight_bytes = total_weight_bytes > pl.gpu_weight_bytes ? (total_weight_bytes - pl.gpu_weight_bytes) : 0;
        pl.fits_in_vram = (pl.gpu_layers == L);
    } else {
        // CUDA VMM handles compute scratch cleanly, so a tighter 320 MiB reserve leaves room for extra expert slabs.
        const bool is_cuda = (bs.device_name.rfind("CUDA", 0) == 0);
        const size_t reserve = is_cuda
            ? std::min<size_t>(320u * 1024u * 1024u, bs.vram_free / 10u)
            : std::min<size_t>(512u * 1024u * 1024u, bs.vram_free / 8u);
        // On CUDA, raise untouched default 0.85 -> 0.94 so all 12 Inkling core layers + Coda L18 fit out of the box.
        const float eff_frac = (is_cuda && std::fabs(params.vram_budget_frac - 0.85f) < 1e-4f)
            ? 0.94f
            : std::clamp(params.vram_budget_frac, 0.1f, 0.98f);
        const size_t raw_budget = (size_t)((double) bs.vram_free * eff_frac);
        const size_t safe_cap   = bs.vram_free > reserve ? (bs.vram_free - reserve) : 0;
        const size_t vram_budget = std::min(raw_budget, safe_cap);

        // Pre-scan which layers are MoE so their small always-active shared dense MLP
        // (e.g. Gemma 4 blk.L.ffn_gate/up/down.weight) stays in Tier 1 on GPU alongside Attention/Router.
        std::vector<bool> layer_is_moe((size_t) L, false);
        for (const auto & kv : tensor_sizes) {
            const std::string & name = kv.first;
            int b = parse_blk_id(name);
            if (b >= 0 && b < L) {
                if (is_moe_expert_slab(name) || name.find("ffn_gate_inp.weight") != std::string::npos) {
                    layer_is_moe[(size_t) b] = true;
                }
            }
        }
        auto is_tier2_ffn = [&](int b, const std::string & name) -> bool {
            if (is_moe_expert_slab(name)) return true;
            if (b >= 0 && b < L && !layer_is_moe[(size_t) b] && is_dense_ffn_weight(name)) return true;
            return false;
        };
        auto is_head_tensor = [&](const std::string & name) -> bool {
            return name == "output.weight" || name == "output_norm.weight" ||
                   (meta.tied_output && name == "token_embd.weight");
        };

        // Partition tensors into Tier 1 (Attn/Norm/Router/Shared/OutputHead) vs per-layer FFN/Experts
        std::vector<size_t> layer_tier1_bytes((size_t) L, 0);
        std::vector<size_t> layer_exp_bytes((size_t) L, 0);
        size_t global_head_bytes = 0;

        for (const auto & kv : tensor_sizes) {
            const std::string & name = kv.first;
            const size_t sz = kv.second;
            int ov = match_tensor_override(name, params.tensor_overrides);
            if (ov >= 0) {
                pl.tensor_on_gpu[name] = (ov == 1);
                continue;
            }
            int b = parse_blk_id(name);
            if (b >= 0 && b < L) {
                if (is_tier2_ffn(b, name)) layer_exp_bytes[b] += sz;
                else layer_tier1_bytes[b] += sz;
            } else if (is_head_tensor(name)) {
                global_head_bytes += sz;
            }
        }

        size_t used_vram = 0;
        for (const auto & kv : tensor_sizes) {
            auto it = pl.tensor_on_gpu.find(kv.first);
            if (it != pl.tensor_on_gpu.end() && it->second) used_vram += kv.second;
        }

        // Priority order of layers: Core [S..E] FIRST (runs R times!), Coda [E+1..L-1] SECOND
        // (re-runs during Stage-2/3 verification), Prelude [0..S-1] LAST (runs only ONCE per token!).
        std::vector<int> layer_order;
        layer_order.reserve((size_t) L);
        if (params.gpu_priority == "loop" && sched.repeats > 1) {
            const int S = std::clamp(sched.start_layer, 0, L - 1);
            const int E = std::clamp(sched.end_layer, S, L - 1);
            for (int l = S; l <= E; l++)     layer_order.push_back(l);
            for (int l = E + 1; l < L; l++)  layer_order.push_back(l);
            for (int l = 0; l < S; l++)      layer_order.push_back(l);
        } else {
            for (int l = 0; l < L; l++) layer_order.push_back(l);
        }

        const bool want_gpu_kv = (params.kv_offload != "cpu");

        // Tier 1: Output head + all layers' Attention/Norm/Router/Shared + matching GPU KV slots
        bool head_on_gpu = false;
        if (global_head_bytes > 0 && used_vram + global_head_bytes <= vram_budget) {
            head_on_gpu = true;
            used_vram += global_head_bytes;
        }
        const int max_attn_gpu = (params.n_gpu_layers > 0) ? std::min(params.n_gpu_layers, L) : L;
        int attn_placed = 0;
        for (int l : layer_order) {
            if (attn_placed >= max_attn_gpu) break;
            const int kd = layer_kdim(l);
            const size_t kv_add = (want_gpu_kv && kd > 0)
                ? estimate_kv_bytes(1, kd, requested_ctx, pl.kv_type)
                : 0;
            const size_t ssm_add = layer_ssm_state_bytes(l);
            if (used_vram + layer_tier1_bytes[l] + kv_add + ssm_add <= vram_budget) {
                pl.layer_attn_on_gpu[l] = true;
                used_vram += layer_tier1_bytes[l] + kv_add + ssm_add;
                attn_placed++;
                if (want_gpu_kv && kd > 0) pl.gpu_kv_slots += 1;
            }
        }

        // Tier 2 & 3: MoE expert slabs / dense FFN weights (respecting --n-cpu-moe and --gpu-layers)
        int moe_layers_total = 0;
        for (int l = 0; l < L; l++) if (layer_exp_bytes[l] > 0) moe_layers_total++;
        const int cpu_moe_keep = (params.n_cpu_moe >= 0) ? std::min(params.n_cpu_moe, moe_layers_total) : 0;
        const int max_exp_gpu = std::min(
            moe_layers_total - cpu_moe_keep,
            (params.n_gpu_layers > 0) ? std::min(params.n_gpu_layers, moe_layers_total) : moe_layers_total);
        int exp_placed = 0;
        for (int l : layer_order) {
            if (layer_exp_bytes[l] == 0) continue;
            if (exp_placed >= max_exp_gpu) break;
            if (used_vram + layer_exp_bytes[l] <= vram_budget) {
                pl.layer_exps_on_gpu[l] = true;
                used_vram += layer_exp_bytes[l];
                exp_placed++;
            }
        }

        // Tier 2b — Strata-style granular leftover VRAM packing:
        // When a full layer's expert trio doesn't fit in the remaining 150-390 MiB VRAM gap,
        // pack individual MoE expert slabs (ffn_gate/up/down_exps + matching biases/scales) on GPU so VRAM isn't wasted.
        int extra_slabs_gpu = 0;
        if (cpu_moe_keep == 0 && (params.n_gpu_layers <= 0 || exp_placed < max_exp_gpu)) {
            for (int l : layer_order) {
                if (pl.layer_exps_on_gpu[l]) continue;
                for (const auto & kv : tensor_sizes) {
                    const std::string & name = kv.first;
                    if (parse_blk_id(name) != l) continue;
                    if (!is_tier2_ffn(l, name)) continue;
                    if (is_slab_aux_param(name)) continue; // pair bias/scale after weight
                    if (pl.tensor_on_gpu.find(name) != pl.tensor_on_gpu.end()) continue;
                    if (used_vram + kv.second <= vram_budget) {
                        pl.tensor_on_gpu[name] = true;
                        used_vram += kv.second;
                        extra_slabs_gpu++;
                    }
                }
                // Match any corresponding expert bias/scale tensor to its parent slab's device
                for (const auto & kv : tensor_sizes) {
                    const std::string & name = kv.first;
                    if (parse_blk_id(name) != l) continue;
                    if (!is_moe_expert_slab(name) || !is_slab_aux_param(name)) continue;
                    if (pl.tensor_on_gpu.find(name) != pl.tensor_on_gpu.end()) continue;
                    std::string wname = name;
                    size_t bp = wname.find(".bias");
                    if (bp != std::string::npos) wname.replace(bp, 5, ".weight");
                    size_t sp = wname.find(".scale");
                    if (sp != std::string::npos) wname.replace(sp, 6, ".weight");
                    auto wit = pl.tensor_on_gpu.find(wname);
                    if (wit != pl.tensor_on_gpu.end() && wit->second && used_vram + kv.second <= vram_budget) {
                        pl.tensor_on_gpu[name] = true;
                        used_vram += kv.second;
                    }
                }
            }
        }
        if (extra_slabs_gpu > 0) {
            std::fprintf(stderr, "[ext_loop] Strata Tier-2b: packed %d extra MoE expert slab(s) into leftover VRAM\n",
                         extra_slabs_gpu);
        }

        // Materialize final per-tensor map & byte totals
        for (const auto & kv : tensor_sizes) {
            const std::string & name = kv.first;
            const size_t sz = kv.second;
            bool on_gpu = false;
            auto it = pl.tensor_on_gpu.find(name);
            if (it != pl.tensor_on_gpu.end()) {
                on_gpu = it->second;
            } else {
                int b = parse_blk_id(name);
                if (b >= 0 && b < L) {
                    on_gpu = is_tier2_ffn(b, name)
                           ? pl.layer_exps_on_gpu[b]
                           : pl.layer_attn_on_gpu[b];
                } else if (is_head_tensor(name)) {
                    on_gpu = head_on_gpu;
                } else if (name.find("rope_freqs") != std::string::npos) {
                    on_gpu = (bs.gpu && attn_placed > 0);
                } else {
                    // token_embd.weight (when untied): keep on CPU by default unless full model fits easily in VRAM
                    on_gpu = (used_vram + sz <= vram_budget && exp_placed == L);
                    if (on_gpu) used_vram += sz;
                }
                pl.tensor_on_gpu[name] = on_gpu;
            }
            if (on_gpu) pl.gpu_weight_bytes += sz;
            else        pl.cpu_weight_bytes += sz;
        }

        pl.gpu_attn_layers   = attn_placed;
        pl.gpu_expert_layers = exp_placed;
        pl.gpu_layers        = std::max(attn_placed, exp_placed);
        pl.fits_in_vram      = (pl.cpu_weight_bytes == 0);
    }

    if (bs.ram_free > 0) {
        const size_t headroom = bs.ram_free / 8; // keep 12.5% free for OS/scratch
        const size_t usable   = bs.ram_free > headroom ? (bs.ram_free - headroom) : bs.ram_free;
        const size_t cpu_kv   = (attn_slots > 0 && pl.gpu_kv_slots < attn_slots)
                              ? (pl.kv_bytes * (size_t)(attn_slots - pl.gpu_kv_slots) / (size_t) attn_slots)
                              : 0;
        const size_t needed   = pl.cpu_weight_bytes + cpu_kv;
        pl.fits_in_ram = (needed <= usable);

        if (usable > pl.cpu_weight_bytes && attn_slots > 0) {
            const size_t rem = usable - pl.cpu_weight_bytes;
            const size_t bytes_per_tok = estimate_kv_bytes(attn_slots, kdim_max, 1, pl.kv_type);
            if (bytes_per_tok > 0) {
                pl.max_ctx_safe = (int) std::min<size_t>((size_t) meta.context_length, rem / bytes_per_tok);
            }
        } else {
            pl.max_ctx_safe = std::min(requested_ctx, 512);
        }
    } else {
        pl.max_ctx_safe = requested_ctx;
    }

    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "%s | gpu_attn=%d/%d gpu_exp=%d/%d (gpu=%.1f MiB cpu=%.1f MiB, prio=%s) | "
        "kv=%s (%.1f MiB, %d slots, %d gpu) | fits_ram=%s",
        bs.report.c_str(), pl.gpu_attn_layers, L, pl.gpu_expert_layers, L,
        (double) pl.gpu_weight_bytes / 1048576.0,
        (double) pl.cpu_weight_bytes / 1048576.0,
        params.gpu_priority.c_str(),
        kv_type_name(pl.kv_type), (double) pl.kv_bytes / 1048576.0,
        attn_slots > 0 ? attn_slots : n_slots, pl.gpu_kv_slots, pl.fits_in_ram ? "yes" : "tight");
    pl.summary = buf;
    return pl;
}

PlacementPlan plan_placement(const BackendSet & bs,
                             const ModelMeta & meta,
                             const LoopSchedule & sched,
                             size_t total_weight_bytes,
                             int requested_ctx,
                             const EngineParams & params) {
    static const std::vector<std::pair<std::string, size_t>> kEmpty;
    return plan_placement(bs, meta, sched, kEmpty, total_weight_bytes, requested_ctx, params);
}

} // namespace ext_loop
