// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// main.cpp — Unified CLI + OpenAI HTTP/SSE server for General External LoopMoE.
// Single canonical external loop: Norm-Matched MoE Layer-Mode RK2 (default ON).
#include "cli_repl.hpp"
#include "ext_loop.hpp"
#include "looped_engine.hpp"
#include "orchestrator/loop_policy.hpp"
#include "orchestrator/model_manager.hpp"
#include "orchestrator/request_scheduler.hpp"
#include "server.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace ext_loop;

namespace {

void usage(const char * argv0) {
    std::printf(
"Moebix (ext_loop_moe_engine) — External LoopMoE inference engine\n"
"External looping is ON by default: Norm-Matched MoE Layer-Mode RK2 (rk_beta=0.15, shared KV).\n\n"
"Subcommands:\n"
"  %s chat   --model FILE.gguf [options]   interactive Moebix terminal REPL\n"
"  %s run    --model FILE.gguf [options]   one-shot (with --prompt) or interactive chat\n"
"  %s serve  [--model FILE.gguf] [--host 127.0.0.1] [--port 8080] [options]\n"
"  %s list   [--models-dir DIR] [--model FILE]  list models & RAM/VRAM fit\n"
"  %s pull   <url> [--out NAME.gguf] [--models-dir DIR]\n"
"  %s bench  --model FILE.gguf [--prompt TEXT] [--n-predict N]\n\n"
"Options:\n"
"  --model FILE            GGUF model path or registered alias\n"
"  --models-dir DIR        model registry directory [~/.extloop/models]\n"
"  --prompt TEXT           prompt text (omit in 'run'/'chat' for interactive REPL)\n"
"  --tokens F              read token ids from file (one int per line)\n"
"  --chat                  wrap --prompt in model chat template\n"
"  --thinking              enable model thought/reasoning channel in --chat / chat\n"
"  --thought-display M     terminal reasoning display: dim|hide|raw [dim]\n"
"  --n-predict N           tokens to generate            [128]\n"
"  --ctx-size N            context size                  [min(model, 4096)]\n"
"  --batch-size N          prefill chunk size            [auto: 512 CUDA, 64 CPU, 32 Vulkan]\n"
"  --kv-type T             KV cache: auto|f16|q8_0|f32   [f16]\n"
"  --threads N             CPU threads                   [auto physical cores]\n"
"  --gpu-layers N          layers on GPU (-1 auto, 0 cpu)[-1]\n"
"  --device N              GPU device index              [auto]\n"
"  --list-devices          list discovered GGML backends/GPUs and exit\n"
"  --n-cpu-moe N           keep N layers' MoE experts on CPU [-1 auto]\n"
"  --gpu-priority P        loop|sequential VRAM priority [loop]\n"
"  --kv-offload M          auto|gpu|cpu KV pool          [auto]\n"
"  --override-tensor S     PATTERN=CPU|GPU (repeatable, like llama.cpp -ot)\n"
"  --vram-frac F           VRAM budget fraction          [auto: 0.94 CUDA, 0.85 other]\n"
"  --loop-mode M           rk2 (External LoopMoE fixed)  [rk2]\n"
"  --loop-start S --loop-end E   looped layer core [S..E] [middle third]\n"
"  --loop-rk-beta F        RK2 stage-2 slope blend weight [0.15]\n"
"  --no-rk-norm-match      disable GPU RMS norm-matching of RK2 slope to Euler slope\n"
"  --verify-mode M         external verify loop: auto|sc|refine|off [auto]\n"
"  --verify-branches N     SC branches when verify loop triggers    [3]\n"
"  --verify-temp F         SC branch sampling temperature           [0.6]\n"
"  --verify-margin F       Pass-1 margin gate (<=0 always triggers) [3.0]\n"
"  --temp F --top-k N --top-p F --min-p F --repeat-penalty F [--greedy]\n"
"  --seed N                RNG seed                      [42]\n"
"  --no-eos-stop           ignore EOS stop tokens\n"
"  --stream                stream tokens to stdout as generated\n"
"  --verbose               print detailed telemetry\n"
"  --bench                 timing telemetry only (no text output)\n"
"  --dump-logits FILE      dump final logits as raw F32 floats\n",
        argv0, argv0, argv0, argv0, argv0, argv0);
}

void print_telemetry(const LoopedEngine & eng, const Telemetry & T) {
    const double total_tok = (double)(T.tokens_prompt + T.tokens_decode);
    const double sec_total = 1e-3 * (T.prefill_ms + T.decode_ms);
    std::printf("\n=== ext_loop_engine telemetry ===\n");
    std::printf("model            : %s (%d layers, n_embd=%d, vocab=%d)\n",
                eng.meta().arch.c_str(), eng.meta().n_layer, eng.meta().n_embd, eng.meta().n_vocab);
    std::printf("external loop    : %s | core=[%d..%d] (gpu_core=%d/%d) | rk_beta=%.2f | norm_match=%s\n",
                T.loop_repeats > 1 ? "Norm-Matched Layer-Mode RK2 (ON)" : "OFF (1pass baseline)",
                T.loop_start, T.loop_end,
                T.gpu_loop_layers, std::max(0, T.loop_end - T.loop_start + 1),
                T.loop_rk_beta, T.loop_rk_norm_match ? "on" : "off");
    if (T.n_params_total > 0)
        std::printf("params (non-emb) : active=%.2fB / total=%.2fB (m=%.4f, rho_eff=%.3fx, g_eff=%.3f)\n",
                    (double) T.n_params_active / 1e9, (double) T.n_params_total / 1e9,
                    T.sparsity_m, T.rho_eff, T.law_gain_geff);
    std::printf("kv cache         : %d slots (%s, %.2f MiB, gpu_slots=%d, shared single-pass)\n",
                T.virtual_kv_slots, T.kv_dtype.c_str(), T.kv_bytes / 1048576.0, T.gpu_kv_slots);
    std::printf("placement        : %s\n", T.placement_report.c_str());
    std::printf("weight bytes     : %.1f MiB (gpu=%.1f MiB, cpu=%.1f MiB — single-pass invariant)\n",
                T.weight_bytes / 1048576.0,
                T.gpu_weight_bytes / 1048576.0,
                T.cpu_weight_bytes / 1048576.0);
    if (T.prefill_ms > 0)
        std::printf("prefill          : %d tok in %.1f ms (%.1f tok/s)\n",
                    T.tokens_prompt, T.prefill_ms, T.tokens_prompt * 1000.0 / T.prefill_ms);
    if (T.decode_ms > 0)
        std::printf("decode           : %d tok in %.1f ms (%.2f tok/s)\n",
                    T.tokens_decode, T.decode_ms, T.tokens_decode * 1000.0 / T.decode_ms);
    if (sec_total > 0.0)
        std::printf("end-to-end       : %.1f tok/s\n", total_tok / sec_total);
    if (T.tokens_decode > 0)
        std::printf("confidence       : margin=%.2f (min=%.2f) logp=%.3f H=%.3f low_conf=%d | verify=%s (branches=%d, consensus=%.2f)\n",
                    T.mean_margin, T.min_margin, T.mean_logprob, T.mean_entropy, T.low_conf_tokens,
                    T.verify_strategy.c_str(), T.verify_branches, T.verify_consensus);
}

} // namespace

int main(int argc, char ** argv) {
    init_console_utf8_ansi();

    std::string cmd = "run";
    int arg_start = 1;
    if (argc >= 2) {
        std::string first = argv[1];
        if (first == "chat" || first == "run" || first == "serve" || first == "list" || first == "pull" || first == "bench") {
            cmd = first;
            arg_start = 2;
        } else if (first == "--help" || first == "-h") {
            usage(argv[0]);
            return 0;
        }
    }

    EngineParams p;
    std::string model_path, models_dir, prompt_text, tokens_file, dump_path;
    std::string host = "127.0.0.1", pull_url, pull_out;
    std::string thought_display = "dim";
    int port = 8080;
    bool chat = false, stream_out = false;
    bool n_predict_set = false, verify_mode_set = false, temp_set = false;

    for (int i = arg_start; i < argc; i++) {
        auto next = [&](const char * what) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", what); std::exit(2); }
            return argv[++i];
        };
        std::string a = argv[i];
        if      (a == "--model")              model_path   = next("--model");
        else if (a == "--models-dir")         models_dir   = next("--models-dir");
        else if (a == "--host")               host         = next("--host");
        else if (a == "--port")               port         = std::atoi(next("--port").c_str());
        else if (a == "--out")                pull_out     = next("--out");
        else if (a == "--prompt")             prompt_text  = next("--prompt");
        else if (a == "--tokens")             tokens_file  = next("--tokens");
        else if (a == "--chat")               chat = true;
        else if (a == "--thinking")           p.enable_thinking = true;
        else if (a == "--thought-display")    thought_display = next("--thought-display");
        else if (a == "--stream")             stream_out = true;
        else if (a == "--n-predict")          { p.n_predict  = std::atoi(next("--n-predict").c_str()); n_predict_set = true; }
        else if (a == "--ctx-size")           p.ctx_size   = std::atoi(next("--ctx-size").c_str());
        else if (a == "--batch-size")         p.batch_size = std::atoi(next("--batch-size").c_str());
        else if (a == "--kv-type")            p.kv_type    = parse_kv_type(next("--kv-type"));
        else if (a == "--threads")            p.n_threads  = std::atoi(next("--threads").c_str());
        else if (a == "--gpu-layers" || a == "--n-gpu-layers")
                                              p.n_gpu_layers = std::atoi(next("--gpu-layers").c_str());
        else if (a == "--device")             p.gpu_device   = std::atoi(next("--device").c_str());
        else if (a == "--list-devices") {
            std::printf("Discovered GGML backend devices:\n%s", list_backend_devices().c_str());
            return 0;
        }
        else if (a == "--n-cpu-moe")          p.n_cpu_moe    = std::atoi(next("--n-cpu-moe").c_str());
        else if (a == "--gpu-priority")       p.gpu_priority = next("--gpu-priority");
        else if (a == "--kv-offload")         p.kv_offload   = next("--kv-offload");
        else if (a == "--override-tensor" || a == "-ot")
                                              p.tensor_overrides.push_back(next("--override-tensor"));
        else if (a == "--vram-frac")          p.vram_budget_frac = (float) std::atof(next("--vram-frac").c_str());
        else if (a == "--loop-mode")          p.loop_mode = next("--loop-mode");
        else if (a == "--loop-start")         p.loop_start_override = std::atoi(next("--loop-start").c_str());
        else if (a == "--loop-end")           p.loop_end_override   = std::atoi(next("--loop-end").c_str());
        else if (a == "--loop-rk-beta")       p.loop_rk_beta = (float) std::atof(next("--loop-rk-beta").c_str());
        else if (a == "--decode-rk2-margin")  p.decode_rk2_margin = std::clamp((float) std::atof(next("--decode-rk2-margin").c_str()), 0.0f, 20.0f);
        else if (a == "--loop-rk-norm-match") p.loop_rk_norm_match = true;
        else if (a == "--no-rk-norm-match")   p.loop_rk_norm_match = false;
        else if (a == "--verify-mode")        { p.verify_mode = next("--verify-mode"); verify_mode_set = true; }
        else if (a == "--verify-branches")    p.verify_branches = std::clamp(std::atoi(next("--verify-branches").c_str()), 1, 9);
        else if (a == "--verify-temp")        p.verify_temp = std::clamp((float) std::atof(next("--verify-temp").c_str()), 0.1f, 1.5f);
        else if (a == "--verify-margin")      p.verify_margin_thresh = (float) std::atof(next("--verify-margin").c_str());
        else if (a == "--temp")               { p.temperature    = (float) std::atof(next("--temp").c_str()); temp_set = true; }
        else if (a == "--top-k")              p.top_k          = std::atoi(next("--top-k").c_str());
        else if (a == "--top-p")              p.top_p          = (float) std::atof(next("--top-p").c_str());
        else if (a == "--min-p")              p.min_p          = (float) std::atof(next("--min-p").c_str());
        else if (a == "--repeat-penalty")     p.repeat_penalty = (float) std::atof(next("--repeat-penalty").c_str());
        else if (a == "--seed")               p.seed           = (unsigned) std::atoi(next("--seed").c_str());
        else if (a == "--greedy")             p.greedy = true;
        else if (a == "--no-eos-stop")        p.ignore_eos_stop = true;
        else if (a == "--verbose")            p.verbose = true;
        else if (a == "--bench")              p.bench = true;
        else if (a == "--dump-logits")        { dump_path = next("--dump-logits"); p.dump_logits_path = dump_path; }
        else if (a == "--help" || a == "-h")  { usage(argv[0]); return 0; }
        else if (cmd == "pull" && pull_url.empty() && a.rfind("--", 0) != 0) pull_url = a;
        else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); usage(argv[0]); return 2; }
    }

    if (!LoopPolicy::is_valid_mode(p.loop_mode)) {
        std::fprintf(stderr, "invalid --loop-mode '%s' (ext_loop always uses rk2)\n", p.loop_mode.c_str());
        return 2;
    }
    if (p.gpu_priority != "loop" && p.gpu_priority != "sequential") {
        std::fprintf(stderr, "invalid --gpu-priority '%s' (use loop|sequential)\n", p.gpu_priority.c_str());
        return 2;
    }
    if (p.kv_offload != "auto" && p.kv_offload != "gpu" && p.kv_offload != "cpu") {
        std::fprintf(stderr, "invalid --kv-offload '%s' (use auto|gpu|cpu)\n", p.kv_offload.c_str());
        return 2;
    }
    if (p.verify_mode != "off" && p.verify_mode != "none" &&
        p.verify_mode != "auto" && p.verify_mode != "sc" && p.verify_mode != "refine") {
        std::fprintf(stderr, "invalid --verify-mode '%s' (use off|auto|sc|refine)\n", p.verify_mode.c_str());
        return 2;
    }

    try {
        ModelManager mgr(models_dir);

        if (cmd == "list") {
            if (!model_path.empty()) mgr.register_model(model_path);
            BackendSet hw = init_backends(p.n_threads);
            auto entries = mgr.list_models(&hw);
            std::printf("Models dir: %s\nHardware  : %s\n\n", mgr.models_dir().c_str(), hw.report.c_str());
            if (entries.empty()) {
                std::printf("(no .gguf models found — pass --model FILE or run 'pull <url>')\n");
                return 0;
            }
            for (const auto & e : entries) {
                std::printf("  %-24s arch=%-10s L=%-3d E=%-5d exp=%-3d size=%7.1f MiB fits=%s\n",
                            e.id.c_str(), e.arch.c_str(), e.n_layer, e.n_embd, e.n_expert,
                            e.file_bytes / 1048576.0, e.fits_ram ? "yes" : "tight");
            }
            return 0;
        }

        if (cmd == "pull") {
            if (pull_url.empty()) { std::fprintf(stderr, "usage: %s pull <url> [--out name.gguf]\n", argv[0]); return 2; }
            std::string err;
            if (!mgr.pull_url(pull_url, pull_out, err)) {
                std::fprintf(stderr, "[ext_loop] pull failed: %s\n", err.c_str());
                return 1;
            }
            std::printf("[ext_loop] pulled model into %s\n", mgr.models_dir().c_str());
            return 0;
        }

        if (cmd == "serve") {
            if (!model_path.empty()) {
                if (!mgr.register_model(model_path)) {
                    std::fprintf(stderr, "model file not found: %s\n", model_path.c_str());
                    return 1;
                }
            }
            RequestScheduler sched(mgr);
            ServerConfig scfg;
            scfg.host = host;
            scfg.port = port;
            scfg.default_model = model_path;
            scfg.default_params = p;
            HttpServer srv(mgr, sched, scfg);
            std::string err;
            if (!srv.serve(err)) {
                std::fprintf(stderr, "[ext_loop] server error: %s\n", err.c_str());
                return 1;
            }
            return 0;
        }

        if (cmd == "bench") {
            if (model_path.empty()) { usage(argv[0]); return 2; }

        // Interactive Moebix CLI REPL ('chat' subcommand, or 'run' with no --prompt/--tokens)
        if (cmd == "chat" || (cmd == "run" && prompt_text.empty() && tokens_file.empty() && !p.bench && dump_path.empty())) {
            if (!n_predict_set)   p.n_predict   = 2048;
            if (!verify_mode_set) p.verify_mode = "off";
            if (!temp_set)        p.temperature = p.enable_thinking ? 0.6f : 0.7f;
            RequestScheduler sched(mgr);
            return run_interactive_cli(mgr, sched, model_path, p, thought_display);
        }
            LoopedEngine eng;
            if (!eng.load(model_path, p)) return 1;
            std::string pr = prompt_text.empty() ? "hello world" : prompt_text;
            auto ids = eng.tokenizer().encode(pr, true);
            if (ids.empty()) ids = eng.tokenizer().encode(pr, false);
            if (ids.empty()) { std::fprintf(stderr, "empty prompt tokens\n"); return 2; }

            EngineParams bp = p;
            bp.greedy = true;
            bp.ignore_eos_stop = true;
            if (bp.n_predict <= 0) bp.n_predict = 16;

            std::printf("=== ext_loop Norm-Matched RK2 External Loop benchmark ===\n");
            const size_t base_w = eng.telemetry().weight_bytes;
            {
                const char * mname = "rk2";
                std::string err;
                EngineParams mp = bp;
                mp.loop_mode = mname;
                mp.single_pass = false;
                auto t0 = std::chrono::steady_clock::now();
                LoopSchedule s = LoopPolicy::resolve(eng.meta(), mp, ids.size(), &eng.backends());
                if (!eng.apply_schedule(s, err)) {
                    std::fprintf(stderr, "mode %s failed: %s\n", mname, err.c_str());
                    return 1;
                }
                double sw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                eng.generate(ids, mp, nullptr);
                const Telemetry & T = eng.telemetry();
                double ptps = T.prefill_ms > 0 ? T.tokens_prompt * 1000.0 / T.prefill_ms : 0.0;
                double dtps = T.decode_ms  > 0 ? T.tokens_decode * 1000.0 / T.decode_ms  : 0.0;
                std::printf("  %-6s core=[%d..%d] | switch=%.3f ms | w=%.1f MiB (%s) | pref=%.1f t/s | dec=%.1f t/s\n",
                            mname, T.loop_start, T.loop_end, sw_ms,
                            T.weight_bytes / 1048576.0,
                            T.weight_bytes == base_w ? "OK" : "CHANGED!",
                            ptps, dtps);
            }
            return 0;
        }

        if (model_path.empty()) { usage(argv[0]); return 2; }

        // Interactive Moebix CLI REPL ('chat' subcommand, or 'run' with no --prompt/--tokens)
        if (cmd == "chat" || (cmd == "run" && prompt_text.empty() && tokens_file.empty() && !p.bench && dump_path.empty())) {
            if (!n_predict_set)   p.n_predict   = 2048;
            if (!verify_mode_set) p.verify_mode = "off";
            if (!temp_set)        p.temperature = p.enable_thinking ? 0.6f : 0.7f;
            RequestScheduler sched(mgr);
            return run_interactive_cli(mgr, sched, model_path, p, thought_display);
        }

        // Route CLI 'run' through RequestScheduler when P0 external verification loop is enabled.
        const bool use_verify_sched = (p.verify_mode != "off" && p.verify_mode != "none" && dump_path.empty() && !stream_out);
        if (use_verify_sched) {
            if (!mgr.register_model(model_path)) {
                std::fprintf(stderr, "model file not found: %s\n", model_path.c_str());
                return 1;
            }
            RequestScheduler sched(mgr);
            GenerationRequest req;
            req.model             = model_path;
            req.params            = p;
            req.use_chat_template = chat;
            if (!tokens_file.empty()) {
                std::ifstream f(tokens_file);
                if (!f) { std::fprintf(stderr, "cannot open tokens file: %s\n", tokens_file.c_str()); return 2; }
                int t; while (f >> t) req.token_ids.push_back(t);
            } else if (!prompt_text.empty()) {
                req.prompt = prompt_text;
            } else {
                std::fprintf(stderr, "provide --prompt or --tokens\n");
                return 2;
            }
            GenerationResult gr = sched.submit(req);
            if (!gr.ok) {
                std::fprintf(stderr, "[ext_loop] generation failed: %s\n", gr.error.c_str());
                return 1;
            }
            if (!p.bench) std::printf("%s\n", gr.text.c_str());
            std::string dummy_err;
            auto eng_ptr = mgr.acquire(model_path, p, dummy_err);
            if (eng_ptr) print_telemetry(*eng_ptr, gr.telemetry);
            return 0;
        }

        LoopedEngine eng;
        if (!eng.load(model_path, p)) return 1;

        std::vector<int32_t> ids;
        if (!tokens_file.empty()) {
            std::ifstream f(tokens_file);
            if (!f) { std::fprintf(stderr, "cannot open tokens file: %s\n", tokens_file.c_str()); return 2; }
            int t; while (f >> t) ids.push_back(t);
        } else if (!prompt_text.empty()) {
            std::string text = chat ? eng.tokenizer().apply_chat_template(prompt_text, p.enable_thinking) : prompt_text;
            ids = eng.tokenizer().encode(text, /*add_special=*/true);
            if (ids.empty() && !chat) ids = eng.tokenizer().encode(prompt_text, false);
        } else {
            std::fprintf(stderr, "provide --prompt or --tokens\n");
            return 2;
        }
        if (ids.empty()) { std::fprintf(stderr, "empty prompt tokens\n"); return 2; }

        TokenCallback cb = nullptr;
        if (stream_out && !p.bench) {
            cb = [&](int32_t tok, const Telemetry &) -> bool {
                std::string piece = eng.tokenizer().decode(tok);
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                return true;
            };
        }

        eng.generate(ids, p, cb);

        if (!dump_path.empty()) {
            std::ofstream o(dump_path, std::ios::binary);
            const auto & lg = eng.telemetry().last_logits;
            if (!o || !o.write(reinterpret_cast<const char *>(lg.data()), (std::streamoff)(lg.size() * sizeof(float)))) {
                std::fprintf(stderr, "failed to write logits to %s\n", dump_path.c_str());
                return 1;
            }
        }

        if (!p.bench) {
            if (stream_out) {
                std::printf("\n");
            } else {
                std::string out = eng.tokenizer().decode(eng.telemetry().generated);
                std::printf("%s\n", out.c_str());
            }
        }

        print_telemetry(eng, eng.telemetry());
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[ext_loop] error: %s\n", e.what());
        return 1;
    }
}
