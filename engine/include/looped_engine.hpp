// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// looped_engine.hpp — Single-loop General External LoopMoE inference core.
// Loads any frozen MoE GGUF once (hybrid CUDA/CPU Strata Tier-2b + AVX2 CPU_REPACK),
// executes Norm-Matched MoE Layer-Mode RK2 in one fused prefill graph over [S..E]
// anchored to clean Pass-0 KV, and decodes via a static CUDA-Graph-reusable graph.
#pragma once

#include "ext_loop.hpp"
#include "arch_registry.hpp"
#include "planner.hpp"
#include "tokenizer.hpp"
#include "orchestrator/kv_slot_manager.hpp"

#include <memory>
#include <string>
#include <vector>

struct gguf_context;

namespace ext_loop {

class LoopedEngine {
public:
    ~LoopedEngine();

    bool load(const std::string & model_path, const EngineParams & params);

    // Instant control-plane switch between Norm-Matched RK2 and 1pass baseline (< 1 ms, zero reload).
    bool apply_schedule(const LoopSchedule & sched, std::string & err);

    void generate(const std::vector<int32_t> & prompt_tokens);
    void generate(const std::vector<int32_t> & prompt_tokens,
                  const EngineParams & req_params,
                  const TokenCallback & on_token);

    void forward_logits(const std::vector<int32_t> & tokens, std::vector<float> & out);
    void reset_kv_cache();

    const Telemetry & telemetry() const { return tele_; }
    const ModelMeta  & meta()       const { return reg_.meta; }
    const Tokenizer  & tokenizer()  const { return tok_; }
    const BackendSet & backends()   const { return bs_; }
    const std::vector<ExecutionStep> & schedule() const { return sched_; }

private:
    struct Impl;
    std::shared_ptr<Impl> d_;

    ArchRegistry        reg_;
    Tokenizer           tok_;
    BackendSet          bs_;
    EngineParams        params_;
    LoopSchedule        active_sched_;
    std::vector<ExecutionStep> sched_;
    Telemetry           tele_;
    gguf_context       * gctx_ = nullptr;

    bool load_weights_and_kv(const std::string & path);
    bool run_pass0_fused(const int32_t * tokens, int pos, int B,
                         bool need_logits, std::vector<float> & out_logits);
    bool run_prefill_rk2_fused(const int32_t * tokens, int pos, int B,
                               float rk_beta, bool rk_norm_match,
                               bool need_logits, std::vector<float> & out_logits);
};

} // namespace ext_loop
