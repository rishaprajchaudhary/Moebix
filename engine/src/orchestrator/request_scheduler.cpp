// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// request_scheduler.cpp — Serialized request execution, instant LoopPolicy switching,
// and Confidence-Gated KV-Shared External Reasoning Loop.
#include "orchestrator/request_scheduler.hpp"
#include "looped_engine.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace ext_loop {

namespace {

std::string to_lower_copy(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

std::string trim_copy(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char) s[a])) a++;
    while (b > a && std::isspace((unsigned char) s[b - 1])) b--;
    return s.substr(a, b - a);
}

// Generic thinking-channel tag pairs (zero model-name hardcoding).
struct ThinkTagPair { const char * open_tag; const char * close_tag; };
static const ThinkTagPair kThinkTags[] = {
    { "<|channel|>analysis", "<|channel|>final<|message|>" },
    { "<|channel>thought",   "<channel|>" },
    { "<think>",             "</think>" },
    { "[THINK]",             "[/THINK]" },
    { "<thought>",           "</thought>" },
};

// Detect whether formatted_prompt ended inside an unclosed thinking tag (returns kThinkTags index or -1).
int prompt_opened_think_idx(const std::string & formatted_prompt) {
    const size_t tail_len = std::min<size_t>(formatted_prompt.size(), 48);
    const std::string tail = formatted_prompt.substr(formatted_prompt.size() - tail_len);
    for (int i = 0; i < (int) (sizeof(kThinkTags) / sizeof(kThinkTags[0])); i++) {
        const auto & p = kThinkTags[i];
        const size_t po = tail.rfind(p.open_tag);
        if (po == std::string::npos) continue;
        const size_t pc = tail.rfind(p.close_tag);
        if (pc == std::string::npos || po > pc) return i;
    }
    return -1;
}

// Detect whether generation was truncated inside an unclosed thinking channel.
bool has_unclosed_thought(const std::string & raw, int prompt_think_idx = -1) {
    for (int i = 0; i < (int) (sizeof(kThinkTags) / sizeof(kThinkTags[0])); i++) {
        const auto & p = kThinkTags[i];
        const bool has_open  = (raw.find(p.open_tag) != std::string::npos) ||
                               (prompt_think_idx == i);
        const bool has_close = (raw.find(p.close_tag) != std::string::npos);
        if (has_open && !has_close) return true;
    }
    return false;
}

// Strip all generic thinking tags from raw text (for fallback scratchpad extraction).
std::string strip_all_think_tags(std::string s) {
    auto strip_marker = [&](const std::string & tok) {
        size_t p = 0;
        while ((p = s.find(tok, p)) != std::string::npos) s.erase(p, tok.size());
    };
    strip_marker("<|channel|>analysis<|message|>");
    strip_marker("<|channel|>commentary<|message|>");
    for (const auto & pair : kThinkTags) {
        strip_marker(pair.open_tag);
        strip_marker(pair.close_tag);
    }
    strip_marker("<|end|>");
    strip_marker("<|return|>");
    strip_marker("<turn|>");
    strip_marker("<|im_end|>");
    return trim_copy(s);
}

// Strip generic reasoning channels to obtain clean user-facing answer text.
std::string extract_final_text(const std::string & raw) {
    std::string s = raw;
    auto strip_marker = [&](const std::string & tok) {
        size_t p = 0;
        while ((p = s.find(tok, p)) != std::string::npos) s.erase(p, tok.size());
    };
    for (const auto & pair : kThinkTags) {
        if (auto p = s.rfind(pair.close_tag); p != std::string::npos) {
            s = s.substr(p + std::strlen(pair.close_tag));
            break;
        }
    }
    strip_marker("<|channel|>analysis<|message|>");
    strip_marker("<|channel|>commentary<|message|>");
    for (const auto & pair : kThinkTags) {
        strip_marker(pair.open_tag);
        strip_marker(pair.close_tag);
    }
    strip_marker("<|end|>");
    strip_marker("<|return|>");
    strip_marker("<turn|>");
    strip_marker("<|im_end|>");
    return trim_copy(s);
}

// Extract bounded tail excerpt (including derivation tail when final text is a bare answer like \boxed{79}).
std::string tail_excerpt(const std::string & raw, size_t max_chars = 900) {
    std::string clean = extract_final_text(raw);
    if (clean.size() < 120) {
        std::string stripped = strip_all_think_tags(raw);
        if (stripped.size() > max_chars) {
            stripped = "..." + stripped.substr(stripped.size() - max_chars);
        }
        return trim_copy(stripped);
    }
    if (clean.size() > max_chars) {
        clean = "..." + clean.substr(clean.size() - max_chars);
    }
    return trim_copy(clean);
}

// Canonicalize extracted math/MCQ answer so "42", "$42$", "42,000" vs "42000", "(B)" vs "b" cluster cleanly.
std::string normalize_answer(std::string a) {
    a = trim_copy(a);
    // Normalize common equivalent LaTeX wrappers (\dfrac -> \frac, strip \left / \right)
    auto replace_all = [&](const std::string & from, const std::string & to) {
        size_t p = 0;
        while ((p = a.find(from, p)) != std::string::npos) {
            a.replace(p, from.size(), to);
            p += to.size();
        }
    };
    replace_all("\\dfrac", "\\frac");
    replace_all("\\tfrac", "\\frac");
    replace_all("\\left", "");
    replace_all("\\right", "");
    // Unwrap \text{...} or \mathrm{...}
    auto unwrap_cmd = [&](const std::string & cmd) {
        while (a.rfind(cmd, 0) == 0 && a.size() > cmd.size() + 1 && a.back() == '}') {
            a = trim_copy(a.substr(cmd.size(), a.size() - cmd.size() - 1));
        }
    };
    unwrap_cmd("\\text{");
    unwrap_cmd("\\mathrm{");
    unwrap_cmd("\\mathbf{");
    // Strip surrounding $, *, backticks, and trailing sentence punctuation
    while (!a.empty() && (a.front() == '$' || a.front() == '*' || a.front() == '`')) a.erase(a.begin());
    while (!a.empty() && (a.back() == '$' || a.back() == '*' || a.back() == '`' || a.back() == '.' || a.back() == ',')) a.pop_back();
    a = trim_copy(a);
    // Unwrap single parenthesized MCQ letter like "(B)" -> "b"
    if (a.size() == 3 && a[0] == '(' && a[2] == ')' && std::isalpha((unsigned char) a[1])) {
        a = std::string(1, (char) std::tolower((unsigned char) a[1]));
        return a;
    }
    // Remove thousands commas inside pure numbers (e.g. "1,250" -> "1250")
    bool numeric_like = !a.empty();
    for (char c : a) {
        if (!std::isdigit((unsigned char) c) && c != ',' && c != '.' && c != '-' && c != '+') {
            numeric_like = false;
            break;
        }
    }
    if (numeric_like) {
        std::string clean;
        for (char c : a) if (c != ',') clean.push_back(c);
        // Normalize trailing ".0" / ".00" on integers
        if (auto dot = clean.find('.'); dot != std::string::npos) {
            bool all_zero = true;
            for (size_t i = dot + 1; i < clean.size(); i++) if (clean[i] != '0') { all_zero = false; break; }
            if (all_zero) clean = clean.substr(0, dot);
        }
        // Strip leading '+' and leading zeros on pure integers (e.g. "070" -> "70", "-005" -> "-5", "000" -> "0")
        if (!clean.empty() && clean[0] == '+') clean.erase(clean.begin());
        if (clean.find('.') == std::string::npos) {
            const bool neg = (!clean.empty() && clean[0] == '-');
            size_t start = neg ? 1 : 0;
            size_t nz = start;
            while (nz + 1 < clean.size() && clean[nz] == '0') nz++;
            if (nz > start) clean.erase(start, nz - start);
            if (clean == "-0") clean = "0";
        }
        return clean;
    }
    // Collapse internal whitespace and lowercase
    std::string out;
    bool prev_ws = false;
    for (char c : a) {
        if (std::isspace((unsigned char) c)) {
            if (!prev_ws) { out.push_back(' '); prev_ws = true; }
        } else {
            out.push_back((char) std::tolower((unsigned char) c));
            prev_ws = false;
        }
    }
    return trim_copy(out);
}

// Extract canonical final answer from a reasoning/math/MCQ response (for Self-Consistency voting).
// When is_truncated is true (hit max_tokens), only accept explicit final-answer markers so
// cut-off intermediate derivation numbers are never mistaken for a final answer.
std::string extract_canonical_answer(const std::string & raw, bool is_truncated = false,
                                     int prompt_think_idx = -1) {
    if (has_unclosed_thought(raw, prompt_think_idx)) return "";
    const std::string text = extract_final_text(raw);
    if (text.empty()) return "";

    // 1. Last brace-balanced \boxed{...}
    if (auto p = text.rfind("\\boxed{"); p != std::string::npos) {
        size_t i = p + 7;
        int depth = 1;
        std::string inner;
        while (i < text.size() && depth > 0) {
            char c = text[i++];
            if (c == '{') { depth++; inner.push_back(c); }
            else if (c == '}') { if (--depth > 0) inner.push_back(c); }
            else inner.push_back(c);
        }
        std::string norm = normalize_answer(inner);
        if (!norm.empty()) return norm;
    }

    // 2. GSM8K-style "#### <answer>"
    if (auto p = text.rfind("####"); p != std::string::npos) {
        size_t start = p + 4;
        size_t end = text.find('\n', start);
        std::string seg = text.substr(start, end == std::string::npos ? std::string::npos : end - start);
        std::string norm = normalize_answer(seg);
        if (!norm.empty()) return norm;
    }

    // 3. Explicit answer phrase near the end ("final answer:", "the answer is", "answer:")
    const std::string low = to_lower_copy(text);
    static const char * kCues[] = {
        "final answer:", "final answer is", "the correct answer is", "the answer is",
        "answer:", "answer is", "correct option is", "option:"
    };
    size_t best_pos = std::string::npos;
    size_t best_len = 0;
    for (const char * cue : kCues) {
        size_t p = low.rfind(cue);
        if (p != std::string::npos && (best_pos == std::string::npos || p > best_pos)) {
            best_pos = p;
            best_len = std::strlen(cue);
        }
    }
    if (best_pos != std::string::npos) {
        size_t start = best_pos + best_len;
        size_t end = text.find('\n', start);
        std::string seg = trim_copy(text.substr(start, end == std::string::npos ? std::string::npos : end - start));
        // Trim leading bold markers or punctuation
        while (!seg.empty() && (seg.front() == '*' || seg.front() == ':' || seg.front() == ' ')) seg.erase(seg.begin());
        // If starts with single MCQ letter like "B)" or "(B)" or "B." or "B "
        if (seg.size() >= 3 && seg[0] == '(' && std::isalpha((unsigned char) seg[1]) && seg[2] == ')') {
            return std::string(1, (char) std::tolower((unsigned char) seg[1]));
        }
        if (seg.size() >= 1 && std::isalpha((unsigned char) seg[0]) &&
            (seg.size() == 1 || seg[1] == '.' || seg[1] == ')' || seg[1] == ':' || seg[1] == '*' || std::isspace((unsigned char) seg[1]))) {
            char ch = (char) std::toupper((unsigned char) seg[0]);
            if (ch >= 'A' && ch <= 'J') return std::string(1, (char) std::tolower((unsigned char) ch));
        }
        std::string norm = normalize_answer(seg);
        if (!norm.empty() && norm.size() <= 48) return norm;
    }

    // 4. Fallback: inspect last non-empty line for standalone MCQ letter or last number (only if completed!)
    if (is_truncated) return "";
    size_t end = text.size();
    while (end > 0 && std::isspace((unsigned char) text[end - 1])) end--;
    size_t line_start = text.rfind('\n', end > 0 ? end - 1 : 0);
    std::string last_line = trim_copy(text.substr(line_start == std::string::npos ? 0 : line_start + 1,
                                                  end - (line_start == std::string::npos ? 0 : line_start + 1)));
    // Check standalone single MCQ letter
    std::string ll_norm = normalize_answer(last_line);
    if (ll_norm.size() == 1 && ll_norm[0] >= 'a' && ll_norm[0] <= 'j') return ll_norm;

    // Extract last number in last 250 chars
    size_t scan_from = text.size() > 250 ? text.size() - 250 : 0;
    std::string last_num;
    for (size_t i = scan_from; i < text.size(); ) {
        if (std::isdigit((unsigned char) text[i]) ||
            (text[i] == '-' && i + 1 < text.size() && std::isdigit((unsigned char) text[i + 1]))) {
            size_t j = i + 1;
            while (j < text.size() && (std::isdigit((unsigned char) text[j]) || text[j] == ',' || text[j] == '.')) j++;
            last_num = text.substr(i, j - i);
            i = j;
        } else {
            i++;
        }
    }
    return normalize_answer(last_num);
}

bool is_code_prompt(const std::string & user_text) {
    const std::string low = to_lower_copy(user_text);
    const bool has_mcq = (low.find("\na)") != std::string::npos || low.find("\n(a)") != std::string::npos ||
                          low.find("multiple choice") != std::string::npos);
    if (has_mcq) return false;
    static const char * kCodeCues[] = {
        "```python", "```cpp", "```c++", "```java", "```javascript", "```rust", "```go",
        "def ", "complete the following python", "write a python", "implement a function",
        "return only valid python", "stdin", "stdout", "time limit", "codeforces", "leetcode"
    };
    for (const char * cue : kCodeCues) {
        if (low.find(cue) != std::string::npos) return true;
    }
    return false;
}

bool should_trigger_verify(const Telemetry & T, float margin_thresh,
                           const std::string & pass1_fin, const std::string & pass1_text,
                           bool enable_thinking, int prompt_think_idx) {
    if (margin_thresh <= 0.0f) return true; // explicit always-on mode
    if (T.tokens_decode <= 0) return false;
    if (T.thought_truncated || pass1_fin == "length" || has_unclosed_thought(pass1_text, prompt_think_idx)) {
        return true; // cut-off / truncated / incomplete Pass-1 must never gate_skip
    }
    const double low_frac = (double) T.low_conf_tokens / (double) T.tokens_decode;
    if (T.mean_margin < (double) margin_thresh) return true;
    // Scale-invariant Shannon entropy + low-margin fraction gate (works uniformly across
    // softcapped models like Gemma 4 and unbounded-logit models like GPT-OSS / Nemotron).
    // When explicit thinking/high-reasoning is enabled, internal thought tokens carry higher
    // exploratory entropy (~0.15-0.27 even on confident solves), so use thinking-calibrated bounds.
    const double low_thresh = enable_thinking ? 0.22 : 0.11;
    const double ent_thresh = enable_thinking ? 0.28 : 0.13;
    if (T.tokens_decode >= 12 && (low_frac >= low_thresh || T.mean_entropy >= ent_thresh)) return true;
    return false;
}

} // namespace

RequestScheduler::RequestScheduler(ModelManager & models) : models_(models) {}

GenerationResult RequestScheduler::submit(const GenerationRequest & req) {
    GenerationResult res;
    total_requests_.fetch_add(1);
    active_requests_.fetch_add(1);
    struct ActiveGuard {
        std::atomic<uint64_t> & a;
        ~ActiveGuard() { a.fetch_sub(1); }
    } guard{active_requests_};

    std::lock_guard<std::mutex> lk(exec_mu_);

    std::string err;
    std::shared_ptr<LoopedEngine> eng = models_.acquire(req.model, req.params, err);
    if (!eng) {
        res.ok = false;
        res.error = err;
        res.finish_reason = "error";
        return res;
    }

    // Resolve formatted prompt text + token IDs
    std::string formatted_prompt = req.prompt;
    std::string raw_user_text    = req.prompt;
    if (!req.messages.empty()) {
        formatted_prompt = eng->tokenizer().apply_chat_template(req.messages, req.params.enable_thinking);
        for (auto it = req.messages.rbegin(); it != req.messages.rend(); ++it) {
            if (it->role == "user") { raw_user_text = it->content; break; }
        }
    } else if (req.use_chat_template && !req.prompt.empty()) {
        formatted_prompt = eng->tokenizer().apply_chat_template(req.prompt, req.params.enable_thinking);
    }

    std::vector<int32_t> prompt_ids = req.token_ids;
    if (prompt_ids.empty() && !formatted_prompt.empty()) {
        prompt_ids = eng->tokenizer().encode(formatted_prompt, /*add_special=*/true);
        if (prompt_ids.empty()) {
            prompt_ids = eng->tokenizer().encode(formatted_prompt, false);
        }
    }
    if (prompt_ids.empty()) {
        res.ok = false;
        res.error = "empty prompt tokens";
        res.finish_reason = "error";
        return res;
    }

    // Instant LoopPolicy preset routing (< 1 ms, ZERO weight reload!)
    const auto t_sw0 = std::chrono::steady_clock::now();
    LoopSchedule target = LoopPolicy::resolve(eng->meta(), req.params, prompt_ids.size(), &eng->backends());
    if (!eng->apply_schedule(target, err)) {
        res.ok = false;
        res.error = err;
        res.finish_reason = "error";
        return res;
    }
    const double switch_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sw0).count();
    if (req.params.verbose) {
        fprintf(stderr, "[orchestrator] schedule %s: R=%d [%d..%d] alpha=%.2f (switched in %.3f ms, zero reload)\n",
                target.preset_name.c_str(), target.repeats, target.start_layer, target.end_layer,
                target.alpha, switch_ms);
    }

    const std::string vmode = to_lower_copy(req.params.verify_mode);
    const bool want_verify = (!vmode.empty() && vmode != "off" && vmode != "none" && !req.on_token);
    const bool is_multiturn_agent = (req.messages.size() >= 3 && vmode == "auto");
    const bool is_code = is_code_prompt(raw_user_text);

    const int max_ctx  = eng->meta().context_length > 0 ? eng->meta().context_length : 4096;
    const int safe_ctx = req.params.ctx_size > 0 ? req.params.ctx_size : std::min(max_ctx, 4096);

    // Bridge external cancellation token + user callback (streaming stays direct on Pass 1)
    bool cancelled = false;
    TokenCallback cb = [&](int32_t tok, const Telemetry & tele) -> bool {
        if (req.cancel && req.cancel->load()) { cancelled = true; return false; }
        if (req.on_token) {
            if (!req.on_token(tok, tele)) { cancelled = true; return false; }
        }
        return true;
    };

    // Pass 1 (always runs first with Norm-Matched RK2 prefill + exact KV/SSM & logits caching).
    eng->generate(prompt_ids, req.params, req.on_token ? cb : TokenCallback(nullptr));

    Telemetry pass1_tele = eng->telemetry();
    std::string pass1_text = eng->tokenizer().decode(pass1_tele.generated);
    std::string pass1_fin = cancelled ? "cancelled"
        : ((int) pass1_tele.generated.size() >= req.params.n_predict ? "length" : "stop");

    if (!want_verify || cancelled || pass1_tele.generated.empty()) {
        res.ok            = true;
        res.telemetry     = std::move(pass1_tele);
        res.text          = std::move(pass1_text);
        res.finish_reason = std::move(pass1_fin);
        return res;
    }

    const int prompt_think_idx = prompt_opened_think_idx(formatted_prompt);

    // Confidence gate: easy/high-confidence naturally-completed prompts exit immediately at 1x speed!
    const bool trig = is_multiturn_agent
        ? (pass1_tele.thought_truncated || pass1_fin == "length" || has_unclosed_thought(pass1_text, prompt_think_idx) ||
           (req.params.verify_margin_thresh > 0.0f && pass1_tele.mean_margin < (double) req.params.verify_margin_thresh))
        : should_trigger_verify(pass1_tele, req.params.verify_margin_thresh, pass1_fin, pass1_text,
                                req.params.enable_thinking, prompt_think_idx);

    if (!trig) {
        pass1_tele.verify_triggered = false;
        pass1_tele.verify_branches  = 1;
        pass1_tele.verify_consensus = 1.0;
        pass1_tele.verify_strategy  = "gate_skip";
        if (!req.params.quiet_logs) {
            fprintf(stderr, "[ext_loop] verify gate: SKIP (confident Pass-1: margin=%.2f >= %.2f, H=%.3f, low=%d/%d)\n",
                    pass1_tele.mean_margin, req.params.verify_margin_thresh, pass1_tele.mean_entropy,
                    pass1_tele.low_conf_tokens, pass1_tele.tokens_decode);
        }
        res.ok            = true;
        res.telemetry     = std::move(pass1_tele);
        res.text          = std::move(pass1_text);
        res.finish_reason = std::move(pass1_fin);
        return res;
    }

    // Choose strategy (sc vs refine)
    std::string strategy = vmode;
    if (strategy == "auto") {
        strategy = (is_multiturn_agent || is_code) ? "refine" : "sc";
    }
    if (strategy != "refine") strategy = "sc";

    // =========================================================================
    // Strategy A: Confidence-Weighted Self-Consistency (0.0 ms prefill branches)
    // =========================================================================
    if (strategy == "sc") {
        const int max_branches = std::clamp(req.params.verify_branches, 2, 9);
        struct Branch {
            std::string text;
            std::string answer;
            std::string finish_reason;
            double      weight = 1.0;
            Telemetry   tele;
        };
        std::vector<Branch> branches;
        branches.reserve((size_t) max_branches);

        auto branch_weight = [](const Telemetry & t, const std::string & fin) -> double {
            // Confidence-weighted CISC score from exact token log-prob; down-weight cut-off/truncated traces.
            const double lp = std::clamp(t.mean_logprob, -4.0, 0.0);
            const double w  = std::exp(lp);
            if (fin == "length")      return 0.25 * w;
            if (t.thought_truncated)  return 0.50 * w;
            return w;
        };

        Branch b0;
        b0.text          = pass1_text;
        b0.answer        = extract_canonical_answer(pass1_text, pass1_fin == "length", prompt_think_idx);
        b0.finish_reason = pass1_fin;
        b0.weight        = branch_weight(pass1_tele, pass1_fin);
        b0.tele          = pass1_tele;
        branches.push_back(std::move(b0));

        double total_prefill_ms = pass1_tele.prefill_ms;
        double total_decode_ms  = pass1_tele.decode_ms;
        int    total_decode_tok = pass1_tele.tokens_decode;

        // Run diverse branches reusing the exact cached RK2 KV prefix + cached_last_logits_ (0 ms prefill!)
        for (int k = 1; k < max_branches; k++) {
            if (req.cancel && req.cancel->load()) { cancelled = true; break; }

            // Smart early majority exit: if an answer already holds strict > max_branches/2 count, stop early!
            if ((int) branches.size() >= 2) {
                std::map<std::string, int> cnts;
                int top_c = 0;
                int empty_trunc = 0;
                for (const auto & br : branches) {
                    if (!br.answer.empty()) {
                        int c = ++cnts[br.answer];
                        if (c > top_c) top_c = c;
                    } else if (br.finish_reason == "length") {
                        empty_trunc++;
                    }
                }
                if (top_c * 2 > max_branches) {
                    if (!req.params.quiet_logs) {
                        fprintf(stderr, "[ext_loop] verify SC early consensus (%d/%d agree) — skipping remaining branch(es)\n",
                                top_c, max_branches);
                    }
                    break;
                }
                const int min_trunc_stop = req.params.enable_thinking ? 2 : 3;
                if ((int) branches.size() >= min_trunc_stop && empty_trunc == (int) branches.size()) {
                    if (!req.params.quiet_logs) {
                        fprintf(stderr, "[ext_loop] verify SC early stop (all %d branches truncated without answer)\n",
                                empty_trunc);
                    }
                    break;
                }
            }

            EngineParams bp = req.params;
            bp.greedy         = false;
            bp.temperature    = req.params.enable_thinking
                ? (req.params.temperature > 0.0f ? req.params.temperature : 0.6f)
                : std::clamp(req.params.verify_temp, 0.25f, 1.2f);
            bp.top_p          = req.params.enable_thinking
                ? (req.params.top_p > 0.0f ? req.params.top_p : 0.95f)
                : 0.92f;
            bp.top_k          = req.params.top_k > 0 ? req.params.top_k : 40;
            bp.repeat_penalty = std::max(req.params.repeat_penalty, 1.05f);
            bp.seed           = req.params.seed + 101u * (uint32_t) k;

            eng->generate(prompt_ids, bp, nullptr);
            Telemetry bt = eng->telemetry();
            std::string btxt = eng->tokenizer().decode(bt.generated);
            std::string bfin = (int) bt.generated.size() >= bp.n_predict ? "length" : "stop";

            total_prefill_ms += bt.prefill_ms;
            total_decode_ms  += bt.decode_ms;
            total_decode_tok += bt.tokens_decode;

            Branch bk;
            bk.text          = std::move(btxt);
            bk.answer        = extract_canonical_answer(bk.text, bfin == "length", prompt_think_idx);
            bk.finish_reason = std::move(bfin);
            bk.weight        = branch_weight(bt, bk.finish_reason);
            bk.tele          = std::move(bt);
            branches.push_back(std::move(bk));
        }

        // Confidence-weighted cluster voting over canonical answers
        std::map<std::string, double> cluster_w;
        std::map<std::string, int>    cluster_c;
        double total_w = 0.0;
        int    valid_ans_count = 0;
        for (const auto & br : branches) {
            if (!br.answer.empty()) {
                cluster_w[br.answer] += br.weight;
                cluster_c[br.answer] += 1;
                total_w += br.weight;
                valid_ans_count++;
            }
        }

        size_t best_idx = 0;
        double consensus = 1.0;
        std::string best_ans;
        int top_votes = 0;
        if (!cluster_w.empty() && total_w > 0.0) {
            double best_cw = -1.0;
            for (const auto & kv : cluster_w) {
                if (kv.second > best_cw) {
                    best_cw   = kv.second;
                    best_ans  = kv.first;
                    top_votes = cluster_c[kv.first];
                }
            }
            consensus = best_cw / total_w;
            // Pick best branch in winning cluster (prefer Pass-1 if it agrees with winner)
            if (branches[0].answer == best_ans) {
                best_idx = 0;
            } else {
                double best_bw = -1.0;
                for (size_t i = 0; i < branches.size(); i++) {
                    if (branches[i].answer == best_ans && branches[i].weight > best_bw) {
                        best_bw = branches[i].weight;
                        best_idx = i;
                    }
                }
            }
        } else {
            // No canonical answer extracted: pick highest confidence branch
            double best_bw = -1.0;
            for (size_t i = 0; i < branches.size(); i++) {
                if (branches[i].weight > best_bw) { best_bw = branches[i].weight; best_idx = i; }
            }
            consensus = 1.0 / (double) std::max<size_t>(1, branches.size());
        }

        // v3 Cross-Verify Disagreement Judge: when branches disagree with NO strict majority
        // (e.g., 3-way split A/B/C or tie), adjudicate the top 2 competing candidate solutions directly!
        const bool sc_disagreed = (cluster_w.size() >= 2 && top_votes * 2 <= valid_ans_count &&
                                   (req.use_chat_template || !req.messages.empty()) &&
                                   !(req.cancel && req.cancel->load()));
        if (sc_disagreed) {
            std::vector<std::pair<double, std::string>> ranked;
            for (const auto & kv : cluster_w) ranked.push_back({ kv.second, kv.first });
            std::sort(ranked.begin(), ranked.end(),
                      [](const auto & a, const auto & b) { return a.first > b.first; });
            const std::string ans1 = ranked[0].second;
            const std::string ans2 = ranked[1].second;
            auto best_excerpt_for = [&](const std::string & ans) -> std::string {
                size_t bi = 0;
                double bw = -1.0;
                for (size_t i = 0; i < branches.size(); i++) {
                    if (branches[i].answer == ans && branches[i].weight > bw) { bw = branches[i].weight; bi = i; }
                }
                return tail_excerpt(branches[bi].text, 900);
            };
            std::string ex1 = best_excerpt_for(ans1);
            std::string ex2 = best_excerpt_for(ans2);

            std::vector<ChatMessage> jmsgs = req.messages;
            if (jmsgs.empty()) jmsgs.push_back(ChatMessage{ "user", raw_user_text });
            std::ostringstream juser;
            juser << "Two independent attempts gave different answers:\n\n"
                  << "Candidate 1 (answer: " << ans1 << "):\n" << ex1 << "\n\n"
                  << "Candidate 2 (answer: " << ans2 << "):\n" << ex2 << "\n\n"
                  << "Carefully verify both candidates against the problem constraints, identify any error "
                  << "in arithmetic, algebra, or reasoning, and output the single verified final answer in the exact requested format.";
            jmsgs.push_back(ChatMessage{ "assistant", "I will carefully compare both candidate solutions to verify which one is completely sound." });
            jmsgs.push_back(ChatMessage{ "user", juser.str() });

            std::string jprompt = eng->tokenizer().apply_chat_template(jmsgs, req.params.enable_thinking);
            std::vector<int32_t> jids = eng->tokenizer().encode(jprompt, /*add_special=*/true);
            if (!jids.empty() && (int) jids.size() + 1024 < safe_ctx) {
                const int j_think_idx = prompt_opened_think_idx(jprompt);
                EngineParams jp = req.params;
                if (!req.params.enable_thinking) {
                    jp.greedy      = true;
                    jp.temperature = 0.0f;
                } else {
                    jp.greedy         = false;
                    jp.temperature    = req.params.temperature > 0.0f ? req.params.temperature : 0.6f;
                    jp.top_p          = req.params.top_p > 0.0f ? req.params.top_p : 0.95f;
                    jp.repeat_penalty = std::max(req.params.repeat_penalty, 1.05f);
                    jp.seed           = req.params.seed + 701u;
                }
                if (!req.params.quiet_logs) {
                    fprintf(stderr, "[ext_loop] verify SC_JUDGE tie-break: '%s' vs '%s' (%zu branches had no majority)\n",
                            ans1.c_str(), ans2.c_str(), branches.size());
                }
                eng->generate(jids, jp, nullptr);
                Telemetry jt = eng->telemetry();
                std::string jtxt = eng->tokenizer().decode(jt.generated);
                std::string jfin = (int) jt.generated.size() >= jp.n_predict ? "length" : "stop";

                total_prefill_ms += jt.prefill_ms;
                total_decode_ms  += jt.decode_ms;
                total_decode_tok += jt.tokens_decode;

                const bool j_unclosed = has_unclosed_thought(jtxt, j_think_idx);
                const std::string j_ans = extract_canonical_answer(jtxt, jfin == "length", j_think_idx);
                if (!jt.generated.empty() && !j_unclosed && !j_ans.empty()) {
                    if (!req.params.quiet_logs) {
                        fprintf(stderr, "[ext_loop] verify SC_JUDGE picked ans='%s' (fin=%s)\n", j_ans.c_str(), jfin.c_str());
                    }
                    Telemetry out_tele        = jt;
                    out_tele.tokens_prompt    = pass1_tele.tokens_prompt;
                    out_tele.prefill_ms       = total_prefill_ms;
                    out_tele.decode_ms        = total_decode_ms;
                    out_tele.tokens_decode    = total_decode_tok;
                    out_tele.verify_triggered = true;
                    out_tele.verify_branches  = (int) branches.size() + 1;
                    out_tele.verify_consensus = (j_ans == ans1 || j_ans == ans2) ? 0.75 : 0.5;
                    out_tele.verify_strategy  = "sc_judge";

                    res.ok            = true;
                    res.text          = std::move(jtxt);
                    res.finish_reason = std::move(jfin);
                    res.telemetry     = std::move(out_tele);
                    return res;
                }
            }
        }

        if (!req.params.quiet_logs) {
            fprintf(stderr, "[ext_loop] verify SC done: %zu branches | winner=branch[%zu] ans='%s' consensus=%.2f | total_dec=%d tok\n",
                    branches.size(), best_idx, best_ans.c_str(), consensus, total_decode_tok);
        }

        Telemetry out_tele        = branches[best_idx].tele;
        out_tele.tokens_prompt    = pass1_tele.tokens_prompt;
        out_tele.prefill_ms       = total_prefill_ms;
        out_tele.decode_ms        = total_decode_ms;
        out_tele.tokens_decode    = total_decode_tok;
        out_tele.verify_triggered = true;
        out_tele.verify_branches  = (int) branches.size();
        out_tele.verify_consensus = consensus;
        out_tele.verify_strategy  = "sc";

        res.ok            = true;
        res.text          = std::move(branches[best_idx].text);
        res.finish_reason = std::move(branches[best_idx].finish_reason);
        res.telemetry     = std::move(out_tele);
        return res;
    }

    // =========================================================================
    // Strategy B: KV-Shared Draft -> Critique -> Revise (for Code & Open-Ended)
    // =========================================================================
    {
        const bool pass1_unclosed = has_unclosed_thought(pass1_text, prompt_think_idx);
        std::string clean_draft   = pass1_unclosed ? std::string() : extract_final_text(pass1_text);
        if (clean_draft.size() > 8000) clean_draft.resize(8000);

        // If Pass-1 had an unclosed thought or empty final draft, avoid stuffing a raw truncated
        // thought into assistant history; instead run a clean 0-ms-prefill diverse retry!
        if (clean_draft.empty()) {
            EngineParams rp = req.params;
            rp.greedy         = false;
            rp.temperature    = std::clamp(req.params.verify_temp, 0.25f, 1.2f);
            rp.top_p            = 0.92f;
            rp.top_k            = 40;
            rp.repeat_penalty   = std::max(req.params.repeat_penalty, 1.05f);
            rp.seed             = req.params.seed + 202u;

            eng->generate(prompt_ids, rp, nullptr);
            Telemetry rt = eng->telemetry();
            std::string rtxt = eng->tokenizer().decode(rt.generated);
            const std::string rfin = (int) rt.generated.size() >= rp.n_predict ? "length" : "stop";
            const bool retry_valid = !rt.generated.empty() && !has_unclosed_thought(rtxt, prompt_think_idx);

            Telemetry out_tele        = retry_valid ? rt : pass1_tele;
            out_tele.tokens_prompt    = pass1_tele.tokens_prompt;
            out_tele.prefill_ms       = pass1_tele.prefill_ms + rt.prefill_ms;
            out_tele.decode_ms        = pass1_tele.decode_ms + rt.decode_ms;
            out_tele.tokens_decode    = pass1_tele.tokens_decode + rt.tokens_decode;
            out_tele.verify_triggered = true;
            out_tele.verify_branches  = 2;
            out_tele.verify_consensus = 1.0;
            out_tele.verify_strategy  = retry_valid ? "refine_retry" : "refine_keep_p1";

            res.ok            = true;
            res.text          = retry_valid ? std::move(rtxt) : std::move(pass1_text);
            res.finish_reason = retry_valid ? rfin : std::move(pass1_fin);
            res.telemetry     = std::move(out_tele);
            return res;
        }

        std::vector<ChatMessage> ref_msgs;
        if (!req.messages.empty()) {
            ref_msgs = req.messages;
        } else {
            ref_msgs.push_back(ChatMessage{ "user", raw_user_text });
        }
        ref_msgs.push_back(ChatMessage{ "assistant", clean_draft });
        ref_msgs.push_back(ChatMessage{
            "user",
            is_code
                ? "Trace your code above step-by-step on every sample input/output from the problem statement "
                  "and on boundary cases (minimum/maximum N, zeros, duplicates, modulo/overflow, and worst-case "
                  "time/space complexity). If any trace or complexity check fails, fix every bug and output ONLY "
                  "the complete, clean, self-contained corrected solution in the exact requested format; otherwise "
                  "output the clean verified final solution."
                : "Carefully verify your solution above for edge cases, off-by-one errors, logic bugs, "
                  "or missing requirements. If it is completely correct, output the clean final solution "
                  "in the exact requested format; otherwise fix every issue and output the corrected final solution."
        });

        std::string ref_prompt = eng->tokenizer().apply_chat_template(ref_msgs, req.params.enable_thinking);
        std::vector<int32_t> ref_ids = eng->tokenizer().encode(ref_prompt, /*add_special=*/true);

        // Guard against overflowing context on long drafts (reserve >= 512 tokens for Pass-2 answer)
        if (ref_ids.empty() || (int) ref_ids.size() + 512 >= safe_ctx) {
            pass1_tele.verify_triggered = false;
            pass1_tele.verify_branches  = 1;
            pass1_tele.verify_strategy  = "refine_ctx_skip";
            res.ok            = true;
            res.text          = std::move(pass1_text);
            res.finish_reason = std::move(pass1_fin);
            res.telemetry     = std::move(pass1_tele);
            return res;
        }

        const int ref_think_idx = prompt_opened_think_idx(ref_prompt);
        EngineParams rp = req.params;
        if (!req.params.enable_thinking) {
            rp.greedy       = true;
            rp.temperature  = 0.0f;
        } else {
            // Preserve non-zero sampling in High-Reasoning mode to prevent greedy <think> repetition loops.
            rp.greedy         = false;
            rp.temperature    = req.params.temperature > 0.0f ? req.params.temperature : 0.6f;
            rp.top_p          = req.params.top_p > 0.0f ? req.params.top_p : 0.95f;
            rp.repeat_penalty = std::max(req.params.repeat_penalty, 1.05f);
            rp.seed           = req.params.seed + 202u;
        }

        // Reuses cached prompt KV [0..P-1] automatically via KVSlotManager::match_prefix!
        eng->generate(ref_ids, rp, nullptr);
        Telemetry rt = eng->telemetry();
        std::string rtxt = eng->tokenizer().decode(rt.generated);

        const std::string rfin = (int) rt.generated.size() >= rp.n_predict ? "length" : "stop";
        const bool pass2_worse_trunc = (pass1_fin == "stop") && (rfin == "length" || has_unclosed_thought(rtxt, ref_think_idx));

        if (rt.generated.empty() || pass2_worse_trunc) {
            if (!req.params.quiet_logs) {
                fprintf(stderr, "[ext_loop] verify REFINE keep pass1 (pass2 %s)\n",
                        rt.generated.empty() ? "empty" : "truncated");
            }
            pass1_tele.prefill_ms      += rt.prefill_ms;
            pass1_tele.decode_ms       += rt.decode_ms;
            pass1_tele.tokens_decode   += rt.tokens_decode;
            pass1_tele.verify_triggered = true;
            pass1_tele.verify_branches  = 2;
            pass1_tele.verify_consensus = 1.0;
            pass1_tele.verify_strategy  = "refine_keep_p1";
            res.ok            = true;
            res.text          = std::move(pass1_text);
            res.finish_reason = std::move(pass1_fin);
            res.telemetry     = std::move(pass1_tele);
            return res;
        }

        if (!req.params.quiet_logs) {
            fprintf(stderr, "[ext_loop] verify REFINE done: pass1=%d tok (margin=%.2f) -> pass2=%d tok (margin=%.2f)\n",
                    pass1_tele.tokens_decode, pass1_tele.mean_margin, rt.tokens_decode, rt.mean_margin);
        }

        Telemetry out_tele        = rt;
        out_tele.tokens_prompt    = pass1_tele.tokens_prompt;
        out_tele.prefill_ms       = pass1_tele.prefill_ms + rt.prefill_ms;
        out_tele.decode_ms        = pass1_tele.decode_ms + rt.decode_ms;
        out_tele.tokens_decode    = pass1_tele.tokens_decode + rt.tokens_decode;
        out_tele.verify_triggered = true;
        out_tele.verify_branches  = 2;
        out_tele.verify_consensus = 1.0;
        out_tele.verify_strategy  = "refine";

        res.ok            = true;
        res.text          = std::move(rtxt);
        res.finish_reason = rfin;
        res.telemetry     = std::move(out_tele);
        return res;
    }
}

} // namespace ext_loop
