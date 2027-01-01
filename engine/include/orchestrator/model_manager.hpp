// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// model_manager.hpp — Local model registry, metadata probe, LRU hot residency,
// and model pull helper.
#pragma once

#include "ext_loop.hpp"
#include "arch_registry.hpp"
#include "planner.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace ext_loop {

class LoopedEngine;

struct ModelEntry {
    std::string id;          // filename stem or alias
    std::string path;        // full filesystem path
    std::string arch;
    int    n_layer   = 0;
    int    n_embd    = 0;
    int    n_expert  = 0;
    size_t file_bytes = 0;
    bool   fits_ram  = true;
    int    default_repeats = 4;
    std::string fit_summary;
};

class ModelManager {
public:
    explicit ModelManager(std::string models_dir = "");

    // Resolve ~/.extloop/models/ (or $EXTLOOP_HOME/models/).
    static std::string default_models_dir();
    const std::string & models_dir() const { return models_dir_; }

    // Scan models_dir_ (plus optional extra file/dir) and probe metadata without loading weights.
    std::vector<ModelEntry> list_models(const BackendSet * hw = nullptr) const;

    // Register a specific GGUF path directly (used by CLI --model / serve --model).
    bool register_model(const std::string & path, const std::string & alias = "");

    // Resolve a model name/alias/path to a concrete GGUF file path.
    std::string resolve_path(const std::string & name_or_path) const;

    // Return the hot resident engine for `name_or_path`, loading once on miss and
    // evicting the previous model (LRU, max_resident=1 by default) if needed.
    std::shared_ptr<LoopedEngine> acquire(const std::string & name_or_path,
                                          const EngineParams & load_params,
                                          std::string & err);

    // Explicitly unload the resident model.
    void unload_all();

    // Download a GGUF file from URL into models_dir_ using curl.
    bool pull_url(const std::string & url, const std::string & filename, std::string & err);

    std::string active_model_id() const;

private:
    std::string models_dir_;
    mutable std::mutex mu_;
    std::vector<std::pair<std::string, std::string>> aliases_; // alias -> path

    struct Resident {
        std::string id;
        std::string path;
        std::shared_ptr<LoopedEngine> engine;
        std::chrono::steady_clock::time_point last_used;
    };
    std::vector<Resident> resident_;
    size_t max_resident_ = 1;
};

} // namespace ext_loop
