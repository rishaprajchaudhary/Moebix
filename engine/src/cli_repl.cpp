// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// cli_repl.cpp — Original Moebix interactive terminal REPL with live RK2 layer map,
// universal reasoning stream formatter (dim/hide/raw), Ctrl+C cancel, and file context loading.
#include "cli_repl.hpp"
#include "looped_engine.hpp"
#include "orchestrator/loop_policy.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <io.h>
#include <windows.h>
#define IS_TTY(fd) (_isatty(fd) != 0)
#else
#include <unistd.h>
#define IS_TTY(fd) (isatty(fd) != 0)
#endif

namespace fs = std::filesystem;

namespace ext_loop {

namespace {

std::atomic<bool> g_in_generation{false};
std::atomic<bool> g_cancel_req{false};
std::atomic<bool> g_exit_req{false};

void sigint_handler(int) {
    if (g_in_generation.load()) {
        g_cancel_req.store(true);
    } else {
        g_exit_req.store(true);
    }
}

bool g_ansi_enabled = false;

const char * c_reset()    { return g_ansi_enabled ? "\033[0m" : ""; }
const char * c_bold()     { return g_ansi_enabled ? "\033[1m" : ""; }
const char * c_bright()   { return g_ansi_enabled ? "\033[1;97m" : ""; }
const char * c_dim()      { return g_ansi_enabled ? "\033[2m" : ""; }
const char * c_dimit()    { return g_ansi_enabled ? "\033[2;3m" : ""; }
const char * c_slate()    { return g_ansi_enabled ? "\033[38;5;242m" : ""; }
const char * c_cobalt()   { return g_ansi_enabled ? "\033[38;5;75m" : ""; }
const char * c_cobalt_b() { return g_ansi_enabled ? "\033[1;38;5;75m" : ""; }
const char * c_cobalt_s() { return g_ansi_enabled ? "\033[38;5;68m" : ""; }
const char * c_em()       { return g_ansi_enabled ? "\033[38;5;42m" : ""; }
const char * c_amber()    { return g_ansi_enabled ? "\033[38;5;214m" : ""; }
const char * c_err()      { return g_ansi_enabled ? "\033[38;5;203m" : ""; }

// Pure 7-bit-ASCII-source UTF-8 box/symbol constants (portable across MSVC, GCC, Clang).
constexpr const char * kBlk  = "\xE2\x96\x88"; // █
constexpr const char * kDot  = "\xC2\xB7";     // ·
constexpr const char * kTL   = "\xE2\x95\x94"; // ╔
constexpr const char * kTR   = "\xE2\x95\x97"; // ╗
constexpr const char * kBL   = "\xE2\x95\x9A"; // ╚
constexpr const char * kBR   = "\xE2\x95\x9D"; // ╝
constexpr const char * kH    = "\xE2\x95\x90"; // ═
constexpr const char * kV    = "\xE2\x95\x91"; // ║
constexpr const char * kRTop = "\xE2\x95\xAD\xE2\x94\x80"; // ╭─
constexpr const char * kRMid = "\xE2\x94\x82"; // │
constexpr const char * kRBot = "\xE2\x95\xB0\xE2\x94\x80"; // ╰─
constexpr const char * kDash = "\xE2\x94\x80"; // ─
constexpr const char * kRho  = "\xCF\x81";     // ρ
constexpr const char * kMul  = "\xC3\x97";     // ×
constexpr const char * kArr  = "\xE2\x9D\xAF"; // ❯

std::string make_rule(int n) {
    std::string r;
    r.reserve((size_t) n * 3);
    for (int i = 0; i < n; i++) r += kDash;
    return r;
}

void print_wordmark() {
    // Hand-aligned 6-row isometric shadow MOEBIX wordmark (52 cols; X accented in Moebix cobalt).
    static constexpr const char * kRows[6] = {
        "###>   ###>  ######>  #######> ######>  ##> XX>  XX>",
        "####> ####| ##+===##> ##+====/ ##+==##> ##| <XX>XX+/",
        "##+####+##| ##|   ##| #####>   ######+/ ##|  <XXX+/ ",
        "##|<##+/##| ##|   ##| ##+==/   ##+==##> ##|  XX+XX> ",
        "##| <=/ ##| <######+/ #######> ######+/ ##| XX+/ XX>",
        "<=/     <=/  <=====/  <======/ <=====/  <=/ <=/  <=/"
    };
    constexpr int kXStartCol = 44; // column where 'X' starts for cobalt shadow tinting
    std::printf("\n");
    for (const char * row : kRows) {
        std::printf("  ");
        for (int col = 0; row[col] != '\0'; col++) {
            const char ch = row[col];
            const char * sh = (col >= kXStartCol) ? c_cobalt_s() : c_slate();
            switch (ch) {
                case '#': std::printf("%s%s%s", c_bright(),   kBlk, c_reset()); break;
                case 'X': std::printf("%s%s%s", c_cobalt_b(), kBlk, c_reset()); break;
                case '+': std::printf("%s%s%s", sh, kTL, c_reset()); break;
                case '>': std::printf("%s%s%s", sh, kTR, c_reset()); break;
                case '<': std::printf("%s%s%s", sh, kBL, c_reset()); break;
                case '/': std::printf("%s%s%s", sh, kBR, c_reset()); break;
                case '=': std::printf("%s%s%s", sh, kH,  c_reset()); break;
                case '|': std::printf("%s%s%s", sh, kV,  c_reset()); break;
                default:  std::fputc(ch, stdout); break;
            }
        }
        std::printf("\n");
    }
}

std::string trim_ws(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char) s[a])) a++;
    while (b > a && std::isspace((unsigned char) s[b - 1])) b--;
    return s.substr(a, b - a);
}

std::string render_core_bar(int n_layer, int s, int e) {
    if (n_layer <= 0) return "[]";
    const int width = std::min(n_layer, 36);
    std::string bar = std::string(c_dim()) + "[" + c_reset();
    for (int i = 0; i < width; i++) {
        int l = (i * n_layer) / width;
        bool core = (l >= s && l <= e);
        if (core) {
            bar += std::string(c_cobalt()) + kBlk + c_reset();
        } else {
            bar += std::string(c_dim()) + kDot + c_reset();
        }
    }
    bar += std::string(c_dim()) + "]" + c_reset();
    return bar;
}

// Strip reasoning tags cleanly for conversation history storage (matching Web UI behavior).
std::string strip_reasoning_for_history(const std::string & raw) {
    static const struct { const char * o; const char * c; } kPairs[] = {
        { "<|channel|>analysis<|message|>", "<|channel|>final<|message|>" },
        { "<|channel|>analysis",            "<|channel|>final<|message|>" },
        { "<|channel>thought",              "<channel|>" },
        { "<think>",                        "</think>" },
        { "[THINK]",                        "[/THINK]" },
        { "<thought>",                      "</thought>" },
    };
    std::string s = raw;
    for (const auto & p : kPairs) {
        if (auto pos = s.rfind(p.c); pos != std::string::npos) {
            s = s.substr(pos + std::strlen(p.c));
            break;
        }
    }
    auto erase_all = [&](const char * tok) {
        size_t len = std::strlen(tok), pos = 0;
        while ((pos = s.find(tok, pos)) != std::string::npos) s.erase(pos, len);
    };
    for (const auto & p : kPairs) { erase_all(p.o); erase_all(p.c); }
    erase_all("<|end|><|start|>assistant");
    erase_all("<|end|>");
    erase_all("<|return|>");
    erase_all("<turn|>");
    erase_all("<|im_end|>");
    return trim_ws(s);
}

// Streaming reasoning formatter: cleanly handles Harmony, Gemma 4, Qwen/DeepSeek/Nemotron tags live.
class CliStreamFormatter {
public:
    enum class Mode { Dim, Hide, Raw };

    explicit CliStreamFormatter(Mode m, bool start_in_thought = false)
        : mode_(m), in_thought_(start_in_thought) {}

    void feed(const std::string & piece) {
        if (piece.empty()) return;
        if (mode_ == Mode::Raw) {
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            return;
        }
        buf_ += piece;
        process(false);
    }

    void finish() {
        if (mode_ == Mode::Raw) {
            std::printf("\n");
            std::fflush(stdout);
            return;
        }
        process(true);
        if (in_thought_ && mode_ == Mode::Dim && printed_reason_hdr_) {
            std::printf("%s\n  %s%s%s\n", c_reset(), c_dim(), kRBot, c_reset());
        } else if (hide_spinner_active_) {
            clear_spinner();
        }
        std::printf("%s\n", c_reset());
        std::fflush(stdout);
    }

private:
    Mode mode_;
    bool in_thought_ = false;
    bool printed_reason_hdr_ = false;
    bool printed_answer_hdr_ = false;
    bool hide_spinner_active_ = false;
    int  hidden_thought_chars_ = 0;
    std::string buf_;

    static constexpr const char * kOpenTags[] = {
        "<|channel|>analysis<|message|>",
        "<|channel|>analysis",
        "<|channel>thought",
        "<think>",
        "[THINK]",
        "<thought>"
    };
    static constexpr const char * kCloseTags[] = {
        "<|end|><|start|>assistant<|channel|>final<|message|>",
        "<|channel|>final<|message|>",
        "<channel|>",
        "</think>",
        "[/THINK]",
        "</thought>"
    };
    static constexpr const char * kNoiseTags[] = {
        "<|end|><|start|>assistant",
        "<|start|>assistant",
        "<|message|>",
        "<|return|>",
        "<turn|>",
        "<|im_end|>",
        "<|end|>"
    };

    void clear_spinner() {
        if (!hide_spinner_active_) return;
        if (g_ansi_enabled) {
            std::printf("\r\033[2K");
        } else {
            std::printf("\n");
        }
        hide_spinner_active_ = false;
    }

    void emit_text(const std::string & s) {
        if (s.empty()) return;
        if (in_thought_) {
            if (mode_ == Mode::Hide) {
                hidden_thought_chars_ += (int) s.size();
                if (g_ansi_enabled) {
                    std::printf("\r\033[2K%s  thinking... (%d chars)%s", c_dim(), hidden_thought_chars_, c_reset());
                    std::fflush(stdout);
                    hide_spinner_active_ = true;
                }
                return;
            }
            if (!printed_reason_hdr_) {
                std::printf("  %s%s reasoning%s\n  %s%s%s %s", c_dim(), kRTop, c_reset(), c_dim(), kRMid, c_reset(), c_dimit());
                printed_reason_hdr_ = true;
            }
            for (char ch : s) {
                std::fputc(ch, stdout);
                if (ch == '\n') std::printf("%s  %s%s%s %s", c_reset(), c_dim(), kRMid, c_reset(), c_dimit());
            }
            std::fflush(stdout);
        } else {
            if (hide_spinner_active_) clear_spinner();
            if (printed_reason_hdr_ && !printed_answer_hdr_) {
                std::printf("%s\n  %s%s%s\n\n", c_reset(), c_dim(), kRBot, c_reset());
                printed_answer_hdr_ = true;
            }
            std::fwrite(s.data(), 1, s.size(), stdout);
            std::fflush(stdout);
        }
    }

    static size_t longest_partial_prefix(const std::string & s) {
        size_t keep = 0;
        auto check = [&](const char * tag) {
            size_t tlen = std::strlen(tag);
            size_t max_k = std::min(s.size(), tlen - 1);
            for (size_t k = max_k; k > keep; k--) {
                if (s.compare(s.size() - k, k, tag, 0, k) == 0) {
                    keep = k;
                    break;
                }
            }
        };
        for (const char * t : kOpenTags)  check(t);
        for (const char * t : kCloseTags) check(t);
        for (const char * t : kNoiseTags) check(t);
        return keep;
    }

    void process(bool flush_all) {
        while (!buf_.empty()) {
            size_t best_pos = std::string::npos;
            size_t best_len = 0;
            int    best_kind = 0; // 1=open, 2=close, 3=noise

            auto scan = [&](const char * tag, int kind) {
                size_t p = buf_.find(tag);
                if (p != std::string::npos) {
                    size_t tl = std::strlen(tag);
                    if (p < best_pos || (p == best_pos && tl > best_len)) {
                        best_pos = p; best_len = tl; best_kind = kind;
                    }
                }
            };
            for (const char * t : kOpenTags)  scan(t, 1);
            for (const char * t : kCloseTags) scan(t, 2);
            for (const char * t : kNoiseTags) scan(t, 3);

            if (best_pos != std::string::npos) {
                if (best_pos > 0) emit_text(buf_.substr(0, best_pos));
                buf_.erase(0, best_pos + best_len);
                if (best_kind == 1) {
                    in_thought_ = true;
                } else if (best_kind == 2) {
                    in_thought_ = false;
                    // Trim leading whitespace right after closing tag for crisp output
                    while (!buf_.empty() && (buf_.front() == '\n' || buf_.front() == '\r')) buf_.erase(buf_.begin());
                }
                continue;
            }

            if (flush_all) {
                emit_text(buf_);
                buf_.clear();
                break;
            }
            size_t hold = longest_partial_prefix(buf_);
            if (buf_.size() > hold) {
                emit_text(buf_.substr(0, buf_.size() - hold));
                buf_.erase(0, buf_.size() - hold);
            }
            break;
        }
    }
};

void print_banner(const LoopedEngine & eng, const std::string & model_id,
                  const EngineParams & p, const std::string & thought_mode) {
    const auto & M = eng.meta();
    const auto & T = eng.telemetry();
    const int n_core = std::max(0, T.loop_end - T.loop_start + 1);
    const float rho_disp = T.rho_eff > 1.0f ? T.rho_eff : loop_law_rho_eff(2, moe_sparsity_ratio(M));
    const std::string bar = render_core_bar(M.n_layer, T.loop_start, T.loop_end);
    const std::string rule = make_rule(68);

    print_wordmark();
    std::printf("  %sExternal LoopMoE Inference Engine%s  %s%s%s  %sv1.0.5%s  %s%s%s  %sNorm-Matched RK2 (R=2)%s\n",
                c_dim(), c_reset(), c_dim(), kDot, c_reset(),
                c_em(), c_reset(), c_dim(), kDot, c_reset(),
                c_cobalt(), c_reset());
    std::printf("  %s%s%s\n", c_dim(), rule.c_str(), c_reset());
    std::printf("  %smodel%s      %s%s%s  %s(%s %s %dL %s %dE top-%d)%s\n",
                c_dim(), c_reset(), c_bright(), model_id.c_str(), c_reset(),
                c_dim(), M.arch.c_str(), kDot, M.n_layer, kDot, M.n_expert, M.n_expert_used, c_reset());
    std::printf("  %sloop core%s  %s  RK2 [%d..%d]  %s(%d/%d GPU %s beta=%.2f %s %s=%.3f%s)%s\n",
                c_dim(), c_reset(), bar.c_str(), T.loop_start, T.loop_end,
                c_dim(), T.gpu_loop_layers, n_core, kDot, p.loop_rk_beta, kDot, kRho, rho_disp, kMul, c_reset());
    std::printf("  %smemory%s     VRAM %.2f GiB %s RAM %.2f GiB %s KV %s (%.0f MiB, %d/%d GPU)\n",
                c_dim(), c_reset(),
                T.gpu_weight_bytes / 1073741824.0, kDot,
                T.cpu_weight_bytes / 1073741824.0, kDot,
                T.kv_dtype.c_str(), T.kv_bytes / 1048576.0,
                T.gpu_kv_slots, T.virtual_kv_slots);
    std::printf("  %ssession%s    think=%s (%s) %s verify=%s %s ctx=%d %s max=%d %s temp=%.2f\n",
                c_dim(), c_reset(),
                p.enable_thinking ? "on" : "off", thought_mode.c_str(), kDot,
                p.verify_mode.c_str(), kDot,
                p.ctx_size > 0 ? p.ctx_size : std::min(M.context_length, 4096), kDot,
                p.n_predict, kDot, p.temperature);
    std::printf("  %s%s%s\n", c_dim(), rule.c_str(), c_reset());
    std::printf("  %s/think%s    toggle reasoning            %s/read <file>%s  attach text/code\n",
                c_cobalt(), c_dim(), c_cobalt(), c_dim());
    std::printf("  %s/thought%s  dim | hide | raw            %s/stats%s        LoopMoE telemetry\n",
                c_cobalt(), c_dim(), c_cobalt(), c_dim());
    std::printf("  %s/verify%s   off | auto | sc | refine    %s/regen%s        retry last reply\n",
                c_cobalt(), c_dim(), c_cobalt(), c_dim());
    std::printf("  %s/beta%s     tune RK2 slope weight       %s/clear%s        reset chat history\n",
                c_cobalt(), c_dim(), c_cobalt(), c_dim());
    std::printf("  %s/core%s     set looped core [S..E]      %s/quit%s         exit (Ctrl+C stops gen)%s\n\n",
                c_cobalt(), c_dim(), c_cobalt(), c_dim(), c_reset());
    std::fflush(stdout);
}

void print_help() {
    std::printf("\n%s  Moebix CLI Commands%s\n", c_bright(), c_reset());
    std::printf("  /think [on|off]               Toggle thinking/reasoning channel\n");
    std::printf("  /thought [dim|hide|raw]       Control reasoning display in terminal\n");
    std::printf("  /verify [off|auto|sc|refine]  Switch 1-Try vs Multi-Branch verification\n");
    std::printf("  /beta <0.01..0.50>            Tune RK2 midpoint slope weight (default 0.15)\n");
    std::printf("  /core <S> <E>                 Set RK2 looped layer core [S..E] live\n");
    std::printf("  /temp <0.0..2.0>              Set sampling temperature\n");
    std::printf("  /max <32..32768>              Set max generated tokens per turn\n");
    std::printf("  /system <text|clear>          Set or clear system prompt\n");
    std::printf("  /read <file>                  Attach a text/code file (<=512 KiB) to next prompt\n");
    std::printf("  /stats  (/info)               Show detailed LoopMoE telemetry & RK2 layer map\n");
    std::printf("  /regen                        Regenerate last assistant reply\n");
    std::printf("  /clear  (/reset)              Reset conversation history (keeps model in VRAM)\n");
    std::printf("  /save <file.md>               Save conversation transcript to Markdown\n");
    std::printf("  /quit   (/exit)               Exit (Ctrl+C cancels active generation)\n");
    std::printf("  %sMulti-line input: end a line with '\\' or wrap a block in '\"\"\"'.%s\n\n", c_dim(), c_reset());
}

void print_turn_footer(const Telemetry & T, double elapsed_s) {
    const double dtps = T.decode_ms > 0.0 ? (double) T.tokens_decode * 1000.0 / T.decode_ms : 0.0;
    std::printf("%s  %s %.1f tok/s %s %d gen %s %d prompt %s prefill %.2fs %s RK2 [%d..%d] %s=%.2f%s %s margin %.2f",
                c_dim(), kDash, dtps, kDot, T.tokens_decode, kDot, T.tokens_prompt, kDot,
                T.prefill_ms / 1000.0, kDot, T.loop_start, T.loop_end, kRho, T.rho_eff, kMul, kDot, T.mean_margin);
    if (T.verify_triggered) {
        std::printf(" %s verified %dx (%.0f%%)", kDot, T.verify_branches, T.verify_consensus * 100.0);
    }
    if (T.thought_truncated) {
        std::printf(" %s auto-closed", kDot);
    }
    if (elapsed_s > 0.0) {
        std::printf(" %s %.1fs", kDot, elapsed_s);
    }
    std::printf("%s\n\n", c_reset());
    std::fflush(stdout);
}

void print_detailed_stats(const LoopedEngine & eng, const Telemetry & T, const EngineParams & p) {
    const auto & M = eng.meta();
    const int n_core = std::max(0, T.loop_end - T.loop_start + 1);
    const double dtps = T.decode_ms > 0.0 ? (double) T.tokens_decode * 1000.0 / T.decode_ms : 0.0;
    std::printf("\n%s  Moebix LoopMoE Telemetry%s\n", c_bright(), c_reset());
    std::printf("  %slayer map%s   %s  core=[%d..%d] (%d/%d GPU)\n",
                c_dim(), c_reset(),
                render_core_bar(M.n_layer, T.loop_start, T.loop_end).c_str(),
                T.loop_start, T.loop_end, T.gpu_loop_layers, n_core);
    std::printf("  %sscaling%s     active=%.2fB / total=%.2fB %s m=%.4f %s g_eff=+%.3f %s %s_eff=%.3f%s\n",
                c_dim(), c_reset(),
                T.n_params_active / 1e9, T.n_params_total / 1e9, kDot,
                T.sparsity_m, kDot, T.law_gain_geff, kDot, kRho, T.rho_eff, kMul);
    std::printf("  %srk2 config%s  beta=%.2f %s norm_match=%s %s decode_margin=%.1f %s verify=%s\n",
                c_dim(), c_reset(),
                p.loop_rk_beta, kDot, p.loop_rk_norm_match ? "on" : "off", kDot,
                p.decode_rk2_margin, kDot, p.verify_mode.c_str());
    std::printf("  %smemory%s      GPU=%.2f GiB %s Host RAM=%.2f GiB %s KV=%s %.0f MiB (%d/%d GPU)\n",
                c_dim(), c_reset(),
                T.gpu_weight_bytes / 1073741824.0, kDot, T.cpu_weight_bytes / 1073741824.0, kDot,
                T.kv_dtype.c_str(), T.kv_bytes / 1048576.0, T.gpu_kv_slots, T.virtual_kv_slots);
    if (T.tokens_decode > 0) {
        std::printf("  %slast turn%s   %.1f tok/s %s prefill %.1f ms %s decode %.1f ms %s margin=%.2f %s H=%.3f\n",
                    c_dim(), c_reset(),
                    dtps, kDot, T.prefill_ms, kDot, T.decode_ms, kDot, T.mean_margin, kDot, T.mean_entropy);
    }
    std::printf("\n");
}

} // namespace

void init_console_utf8_ansi() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
    auto enable_vt = [](DWORD handle_id) -> bool {
        HANDLE h = GetStdHandle(handle_id);
        if (h == INVALID_HANDLE_VALUE || h == nullptr) return false;
        DWORD mode = 0;
        if (!GetConsoleMode(h, &mode)) return false;
        return SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING) != 0;
    };
    bool vt_ok = enable_vt(STD_OUTPUT_HANDLE);
    enable_vt(STD_ERROR_HANDLE);
    g_ansi_enabled = vt_ok && IS_TTY(_fileno(stdout));
#else
    g_ansi_enabled = IS_TTY(STDOUT_FILENO);
#endif
    if (const char * cf = std::getenv("CLICOLOR_FORCE"); cf && *cf && std::strcmp(cf, "0") != 0) {
        g_ansi_enabled = true;
    }
    if (const char * nc = std::getenv("NO_COLOR"); nc && *nc) {
        g_ansi_enabled = false;
    }
}

int run_interactive_cli(ModelManager & mgr,
                        RequestScheduler & sched,
                        const std::string & model_path,
                        EngineParams params,
                        const std::string & initial_thought_mode) {
    init_console_utf8_ansi();

    if (!mgr.register_model(model_path)) {
        std::fprintf(stderr, "%s[moebix] model file not found: %s%s\n", c_err(), model_path.c_str(), c_reset());
        return 1;
    }

    const std::string model_id = fs::path(model_path).stem().string();
    std::printf("%s  Loading %s ...%s\n", c_dim(), model_id.c_str(), c_reset());
    std::fflush(stdout);

    std::string err;
    auto eng = mgr.acquire(model_path, params, err);
    if (!eng) {
        std::fprintf(stderr, "%s[moebix] failed to load model: %s%s\n", c_err(), err.c_str(), c_reset());
        return 1;
    }

    std::string thought_mode = initial_thought_mode;
    if (thought_mode != "dim" && thought_mode != "hide" && thought_mode != "raw") thought_mode = "dim";
    params.quiet_logs = !params.verbose;

    print_banner(*eng, model_id, params, thought_mode);

    std::signal(SIGINT, sigint_handler);

    std::vector<ChatMessage> history;
    std::string system_prompt;
    std::string pending_attachment;
    Telemetry last_tele = eng->telemetry();

    auto run_assistant_turn = [&]() {
        std::vector<ChatMessage> msgs;
        if (!system_prompt.empty()) msgs.push_back(ChatMessage{ "system", system_prompt });
        for (const auto & m : history) msgs.push_back(m);

        GenerationRequest req;
        req.model             = model_path;
        req.messages          = msgs;
        req.use_chat_template = true;
        req.params            = params;
        req.cancel            = &g_cancel_req;

        // Detect whether formatted chat template opens inside a thinking channel (e.g. Gemma 4 / Qwen)
        bool opens_in_thought = false;
        if (params.enable_thinking) {
            std::string formatted = eng->tokenizer().apply_chat_template(msgs, true);
            size_t tail_n = std::min<size_t>(formatted.size(), 48);
            std::string tail = formatted.substr(formatted.size() - tail_n);
            if (tail.find("<|channel>thought") != std::string::npos ||
                tail.find("<think>") != std::string::npos ||
                tail.find("[THINK]") != std::string::npos) {
                opens_in_thought = true;
            }
        }

        auto mode_enum = thought_mode == "hide" ? CliStreamFormatter::Mode::Hide
                       : thought_mode == "raw"  ? CliStreamFormatter::Mode::Raw
                                                : CliStreamFormatter::Mode::Dim;
        CliStreamFormatter fmt(mode_enum, opens_in_thought);

        std::string utf8_buf;
        auto flush_utf8 = [&](bool flush_all) {
            if (utf8_buf.empty()) return;
            size_t len = utf8_buf.size();
            if (!flush_all) {
                size_t i = 0;
                while (i < len) {
                    unsigned char c = (unsigned char) utf8_buf[i];
                    size_t need = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : ((c & 0xF8) == 0xF0) ? 4 : 1;
                    if (i + need > len) break;
                    i += need;
                }
                len = i;
            }
            if (len > 0) {
                fmt.feed(utf8_buf.substr(0, len));
                utf8_buf.erase(0, len);
            }
        };

        const bool stream_live = (params.verify_mode == "off" || params.verify_mode == "none");
        if (stream_live) {
            req.on_token = [&](int32_t tok, const Telemetry &) -> bool {
                if (g_cancel_req.load()) return false;
                utf8_buf += eng->tokenizer().decode(tok);
                flush_utf8(false);
                return !g_cancel_req.load();
            };
        } else {
            std::printf("%s  running RK2 + verify=%s (branches=%d)...%s\n",
                        c_dim(), params.verify_mode.c_str(), params.verify_branches, c_reset());
            std::fflush(stdout);
        }

        std::printf("\n");
        std::fflush(stdout);
        g_cancel_req.store(false);
        g_in_generation.store(true);
        auto t0 = std::chrono::steady_clock::now();
        GenerationResult res = sched.submit(req);
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        g_in_generation.store(false);

        flush_utf8(true);
        if (!stream_live && res.ok && !res.text.empty()) {
            fmt.feed(res.text);
        }
        fmt.finish();

        if (g_cancel_req.load()) {
            std::printf("%s  [generation interrupted]%s\n\n", c_amber(), c_reset());
            g_cancel_req.store(false);
        }
        if (!res.ok) {
            std::fprintf(stderr, "%s  [error] %s%s\n\n", c_err(), res.error.c_str(), c_reset());
            return;
        }

        last_tele = res.telemetry;
        std::string clean_reply = strip_reasoning_for_history(res.text);
        if (!clean_reply.empty()) {
            history.push_back(ChatMessage{ "assistant", clean_reply });
        }
        print_turn_footer(res.telemetry, sec);
    };

    std::string line;
    while (!g_exit_req.load()) {
        std::printf("%smoebix%s %s[%s%s]%s %s%s%s ",
                    c_bright(), c_reset(),
                    c_dim(),
                    params.enable_thinking ? "rk2 \xC2\xB7 think" : "rk2",
                    (params.verify_mode != "off" && params.verify_mode != "none") ? (" \xC2\xB7 " + params.verify_mode).c_str() : "",
                    c_reset(),
                    c_cobalt_b(), kArr, c_reset());
        std::fflush(stdout);

        if (!std::getline(std::cin, line)) {
            if (g_exit_req.load()) break;
            if (std::cin.eof()) { std::printf("\n"); break; }
            std::cin.clear();
            continue;
        }
        if (g_exit_req.load()) break;

        // Multi-line block input: """ ... """ or trailing backslash continuation
        if (trim_ws(line) == "\"\"\"") {
            std::string block, ln;
            while (!g_exit_req.load()) {
                std::printf("%s  ... %s", c_dim(), c_reset());
                std::fflush(stdout);
                if (!std::getline(std::cin, ln)) break;
                if (trim_ws(ln) == "\"\"\"") break;
                if (!block.empty()) block += '\n';
                block += ln;
            }
            line = block;
        } else {
            while (!line.empty() && line.back() == '\\') {
                line.pop_back();
                std::printf("%s  ... %s", c_dim(), c_reset());
                std::fflush(stdout);
                std::string cont;
                if (!std::getline(std::cin, cont)) break;
                line += '\n';
                line += cont;
            }
        }

        std::string input = trim_ws(line);
        if (input.empty()) continue;
        if (input == "exit" || input == "quit") break;

        if (input[0] == '/') {
            std::istringstream iss(input);
            std::string cmd;
            iss >> cmd;
            std::string rest;
            std::getline(iss, rest);
            rest = trim_ws(rest);

            if (cmd == "/quit" || cmd == "/exit" || cmd == "/q") {
                break;
            } else if (cmd == "/help" || cmd == "/?") {
                print_help();
            } else if (cmd == "/clear" || cmd == "/reset") {
                history.clear();
                pending_attachment.clear();
                std::printf("%s  conversation cleared.%s\n\n", c_dim(), c_reset());
            } else if (cmd == "/think") {
                if (rest == "on" || rest == "true" || rest == "1") params.enable_thinking = true;
                else if (rest == "off" || rest == "false" || rest == "0") params.enable_thinking = false;
                else params.enable_thinking = !params.enable_thinking;
                std::printf("%s  thinking = %s%s\n\n", c_em(), params.enable_thinking ? "on" : "off", c_reset());
            } else if (cmd == "/thought") {
                if (rest == "dim" || rest == "hide" || rest == "raw") {
                    thought_mode = rest;
                } else {
                    thought_mode = (thought_mode == "dim") ? "hide" : (thought_mode == "hide" ? "raw" : "dim");
                }
                std::printf("%s  thought display = %s%s\n\n", c_em(), thought_mode.c_str(), c_reset());
            } else if (cmd == "/verify" || cmd == "/mode") {
                if (rest == "off" || rest == "none" || rest == "auto" || rest == "sc" || rest == "refine") {
                    params.verify_mode = (rest == "none") ? "off" : rest;
                    std::printf("%s  verify_mode = %s%s\n\n", c_em(), params.verify_mode.c_str(), c_reset());
                } else {
                    std::printf("%s  usage: /verify off|auto|sc|refine (current: %s)%s\n\n",
                                c_amber(), params.verify_mode.c_str(), c_reset());
                }
            } else if (cmd == "/beta") {
                double b = std::strtod(rest.c_str(), nullptr);
                if (!rest.empty() && b >= 0.01 && b <= 0.50) {
                    params.loop_rk_beta = (float) b;
                    std::printf("%s  rk2 beta = %.2f%s\n\n", c_em(), params.loop_rk_beta, c_reset());
                } else {
                    std::printf("%s  usage: /beta <0.01..0.50> (current: %.2f)%s\n\n",
                                c_amber(), params.loop_rk_beta, c_reset());
                }
            } else if (cmd == "/core") {
                int s = -1, e = -1;
                std::istringstream css(rest);
                if ((css >> s >> e) && s >= 0 && e >= s && e < eng->meta().n_layer) {
                    params.loop_start_override = s;
                    params.loop_end_override   = e;
                    std::printf("%s  loop core = [%d..%d]  %s%s\n\n",
                                c_em(), s, e, render_core_bar(eng->meta().n_layer, s, e).c_str(), c_reset());
                } else {
                    std::printf("%s  usage: /core <S> <E> (0..%d)%s\n\n",
                                c_amber(), eng->meta().n_layer - 1, c_reset());
                }
            } else if (cmd == "/temp") {
                char * endp = nullptr;
                double v = std::strtod(rest.c_str(), &endp);
                if (endp != rest.c_str() && v >= 0.0 && v <= 2.0) {
                    params.temperature = (float) v;
                    params.greedy = (params.temperature <= 0.0f);
                    std::printf("%s  temperature = %.2f%s\n\n", c_em(), params.temperature, c_reset());
                } else {
                    std::printf("%s  usage: /temp <0.0..2.0> (current: %.2f)%s\n\n",
                                c_amber(), params.temperature, c_reset());
                }
            } else if (cmd == "/max") {
                int m = std::atoi(rest.c_str());
                if (m >= 32 && m <= 32768) {
                    params.n_predict = m;
                    std::printf("%s  max_tokens = %d%s\n\n", c_em(), params.n_predict, c_reset());
                } else {
                    std::printf("%s  usage: /max <32..32768> (current: %d)%s\n\n",
                                c_amber(), params.n_predict, c_reset());
                }
            } else if (cmd == "/system") {
                if (rest.empty() || rest == "clear") {
                    system_prompt.clear();
                    std::printf("%s  system prompt cleared.%s\n\n", c_dim(), c_reset());
                } else {
                    system_prompt = rest;
                    std::printf("%s  system prompt set (%zu chars).%s\n\n", c_em(), system_prompt.size(), c_reset());
                }
            } else if (cmd == "/read") {
                if (rest.empty()) {
                    std::printf("%s  usage: /read <file>%s\n\n", c_amber(), c_reset());
                } else {
                    std::error_code ec;
                    auto sz = fs::file_size(rest, ec);
                    constexpr std::uintmax_t kMaxFileBytes = 512u * 1024u;
                    if (ec || !fs::is_regular_file(rest, ec)) {
                        std::printf("%s  cannot read file: %s%s\n\n", c_err(), rest.c_str(), c_reset());
                    } else if (sz > kMaxFileBytes) {
                        std::printf("%s  file too large (limit 512 KiB): %s%s\n\n", c_err(), rest.c_str(), c_reset());
                    } else {
                        std::ifstream f(rest, std::ios::binary);
                        std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
                        if (data.find('\0') != std::string::npos) {
                            std::printf("%s  refused binary file: %s%s\n\n", c_err(), rest.c_str(), c_reset());
                        } else {
                            pending_attachment += "\n[File: " + fs::path(rest).filename().string() + "]\n```\n" + data + "\n```\n";
                            std::printf("%s  attached %s (%zu bytes) to next prompt.%s\n\n",
                                        c_em(), fs::path(rest).filename().string().c_str(), data.size(), c_reset());
                        }
                    }
                }
            } else if (cmd == "/stats" || cmd == "/info") {
                print_detailed_stats(*eng, last_tele, params);
            } else if (cmd == "/regen") {
                if (history.empty()) {
                    std::printf("%s  nothing to regenerate.%s\n\n", c_amber(), c_reset());
                } else {
                    if (history.back().role == "assistant") history.pop_back();
                    if (!history.empty() && history.back().role == "user") {
                        run_assistant_turn();
                    }
                }
            } else if (cmd == "/save") {
                if (rest.empty()) {
                    std::printf("%s  usage: /save <transcript.md>%s\n\n", c_amber(), c_reset());
                } else {
                    std::ofstream out(rest);
                    if (!out) {
                        std::printf("%s  cannot write file: %s%s\n\n", c_err(), rest.c_str(), c_reset());
                    } else {
                        out << "# Moebix Session (" << model_id << ")\n\n";
                        for (const auto & m : history) {
                            out << "## " << (m.role == "user" ? "User" : "Moebix") << "\n\n" << m.content << "\n\n";
                        }
                        std::printf("%s  saved %zu messages to %s%s\n\n", c_em(), history.size(), rest.c_str(), c_reset());
                    }
                }
            } else {
                std::printf("%s  unknown command '%s' (type /help)%s\n\n", c_amber(), cmd.c_str(), c_reset());
            }
            continue;
        }

        std::string full_prompt = input;
        if (!pending_attachment.empty()) {
            full_prompt = pending_attachment + "\n" + input;
            pending_attachment.clear();
        }
        history.push_back(ChatMessage{ "user", full_prompt });
        run_assistant_turn();
    }

    std::printf("%s  bye.%s\n", c_dim(), c_reset());
    return 0;
}

} // namespace ext_loop
