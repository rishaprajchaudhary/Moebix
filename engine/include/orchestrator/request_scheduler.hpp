// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// request_scheduler.hpp — Serialized request queue, LoopPolicy routing,
// cancellation, and streaming event bridge.
#pragma once

#include "ext_loop.hpp"
#include "tokenizer.hpp"
#include "orchestrator/loop_policy.hpp"
#include "orchestrator/model_manager.hpp"

#include <atomic>
#include <mutex>
#include <string>
#include <vector>

namespace ext_loop {

struct GenerationRequest {
    std::string model;                 // path or alias
    std::string prompt;                // raw text (or formatted chat prompt)
    std::vector<ChatMessage> messages; // optional structured chat messages (enables KV-cached refine turns)
    std::vector<int32_t> token_ids;    // optional pre-tokenized prompt
    bool use_chat_template = false;
    EngineParams params;               // sampling, loop_mode, verify_mode, n_predict, etc.
    TokenCallback on_token;            // streaming callback (return false to cancel)
    std::atomic<bool> * cancel = nullptr; // optional external cancellation token
};

struct GenerationResult {
    bool ok = false;
    std::string error;
    std::string text;
    std::string finish_reason = "stop"; // "stop" | "length" | "cancelled" | "error"
    Telemetry telemetry;
};

class RequestScheduler {
public:
    explicit RequestScheduler(ModelManager & models);

    // Execute a single generation request with serialized access to the engine.
    // Applies LoopPolicy dynamically (< 1 ms, zero weight reload!).
    GenerationResult submit(const GenerationRequest & req);

    uint64_t total_requests()  const { return total_requests_.load(); }
    uint64_t active_requests() const { return active_requests_.load(); }

private:
    ModelManager & models_;
    std::mutex exec_mu_;
    std::atomic<uint64_t> total_requests_{0};
    std::atomic<uint64_t> active_requests_{0};
};

} // namespace ext_loop
