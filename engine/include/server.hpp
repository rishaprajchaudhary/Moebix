// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// server.hpp — Lightweight OpenAI-compatible HTTP/SSE gateway + built-in Web UI.
// Zero third-party deps (Winsock2 / POSIX sockets).
#pragma once

#include "orchestrator/model_manager.hpp"
#include "orchestrator/request_scheduler.hpp"
#include "ext_loop.hpp"

#include <atomic>
#include <string>

namespace ext_loop {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int         port = 8080;
    std::string default_model;
    EngineParams default_params;
};

class HttpServer {
public:
    HttpServer(ModelManager & models, RequestScheduler & scheduler, ServerConfig cfg);
    ~HttpServer();

    // Blocking listen/serve loop until stop() is called or fatal socket error.
    bool serve(std::string & err);
    void stop();

private:
    ModelManager & models_;
    RequestScheduler & scheduler_;
    ServerConfig cfg_;
    std::atomic<bool> running_{false};
    intptr_t listen_sock_ = -1;

    void handle_client(intptr_t sock);
};

} // namespace ext_loop
