// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// cli_repl.hpp — Original Moebix interactive terminal CLI (UTF-8 + ANSI, live reasoning formatter,
// ASCII RK2 layer-core visualizer, Ctrl+C generation cancel, and live LoopMoE slash commands).
#pragma once

#include "ext_loop.hpp"
#include "orchestrator/model_manager.hpp"
#include "orchestrator/request_scheduler.hpp"
#include <string>

namespace ext_loop {

// Configure console UTF-8 & ANSI virtual terminal mode (fixes garbled UTF-8 on Windows PowerShell).
void init_console_utf8_ansi();

// Launch interactive multi-turn Moebix terminal REPL. Returns process exit code.
int run_interactive_cli(ModelManager & mgr,
                        RequestScheduler & sched,
                        const std::string & model_path,
                        EngineParams params,
                        const std::string & thought_display = "dim");

} // namespace ext_loop
