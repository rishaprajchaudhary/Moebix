// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// arch_registry.hpp — GGUF metadata reader: family detection, model dims and
// the ext_loop.* external-loop schedule contract (spec §3.2).
//
// The Stage-1 packager writes every config value as an explicit ext_loop.* key
// so the engine never has to guess. Shape-derived fallbacks exist for plain
// llama.cpp-style exports that lack them.
#pragma once

#include <string>
#include "ext_loop.hpp"

namespace ext_loop {

struct ArchRegistry {
    ModelMeta meta;          // filled by load_metadata()
    std::vector<std::pair<std::string, size_t>> tensor_sizes; // name -> bytes (for placement)

    // Parse a packed GGUF (metadata only, no weight data). Returns false + err
    // on malformed/unsupported files. Populates meta + tensor_sizes.
    bool load_metadata(const std::string & path, std::string & err);

    // Build the flat layer execution schedule for a resolved LoopSchedule.
    std::vector<ExecutionStep> resolve_schedule(const LoopSchedule & s) const;

    const char * family_name() const; // "gpt_oss" etc. for chat-template selection
};

} // namespace ext_loop