// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// loop_policy.cpp — Schedule resolver for the single canonical External LoopMoE method
// (Norm-Matched MoE Layer-Mode RK2 over middle core [S..E]).
#include "orchestrator/loop_policy.hpp"

#include <algorithm>
#include <cctype>
#include <string>

namespace ext_loop {

namespace {

std::string to_lower(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

} // namespace

bool LoopPolicy::is_valid_mode(const std::string & mode) {
    std::string m = to_lower(mode);
    return m.empty() || m == "rk2" || m == "rk2_layer" || m == "standard";
}

LoopSchedule LoopPolicy::resolve(const ModelMeta & meta,
                                 const EngineParams & params,
                                 size_t prompt_len,
                                 const BackendSet * hw) {
    (void) prompt_len;
    (void) hw;

    LoopSchedule s = meta.schedule;
    const std::string m = to_lower(params.loop_mode);

    // Middle-third core [floor(0.33L) .. floor(0.67L)-1] (e.g. [9..19] on 30L, [7..15] on 24L)
    if (meta.n_layer >= 3) {
        s.start_layer = (int)(0.33 * meta.n_layer);
        s.end_layer   = std::max(s.start_layer, (int)(0.67 * meta.n_layer) - 1);
    } else {
        s.start_layer = 0;
        s.end_layer   = std::max(0, meta.n_layer - 1);
    }

    if (params.loop_start_override >= 0) s.start_layer = params.loop_start_override;
    if (params.loop_end_override   >= 0) s.end_layer   = params.loop_end_override;

    if (meta.n_layer > 0) {
        s.start_layer = std::clamp(s.start_layer, 0, meta.n_layer - 1);
        s.end_layer   = std::clamp(s.end_layer, s.start_layer, meta.n_layer - 1);
    }

    s.alpha      = std::clamp(params.loop_rk_beta, 0.01f, 1.0f);
    s.blend_mode = params.loop_rk_norm_match ? "norm_match" : "linear";

    // Always run External LoopMoE (Norm-Matched MoE Layer-Mode RK2, R=2).
    // Single-pass 1pass mode is intentionally disabled — ext_loop is dedicated to external looping.
    (void) m;
    s.repeats     = 2;
    s.preset_name = "rk2_layer";
    return s;
}

} // namespace ext_loop
