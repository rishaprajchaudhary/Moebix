// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// loop_policy.hpp — Schedule resolver for the single canonical External LoopMoE method
// (Norm-Matched MoE Layer-Mode RK2 over middle core [S..E], with --fast-1pass baseline hook).
#pragma once

#include "ext_loop.hpp"
#include "planner.hpp"
#include <string>

namespace ext_loop {

struct LoopPolicy {
    // Resolve the active LoopSchedule:
    //   - Default: Norm-Matched MoE Layer-Mode RK2 (repeats=2) over [floor(0.33L)..floor(0.67L)-1]
    //   - Baseline hook (--fast-1pass or loop_mode=="1pass"): single-pass R=1
    static LoopSchedule resolve(const ModelMeta & meta,
                                const EngineParams & params,
                                size_t prompt_len = 0,
                                const BackendSet * hw = nullptr);

    static bool is_valid_mode(const std::string & mode);
};

} // namespace ext_loop
