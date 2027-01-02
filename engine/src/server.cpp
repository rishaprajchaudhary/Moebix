// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// server.cpp — OpenAI-compatible HTTP/SSE server + built-in External LoopMoE Web UI.
#include "server.hpp"
#include "looped_engine.hpp"
#include "orchestrator/loop_policy.hpp"
#include "web_ui.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using socklen_t = int;
#define CLOSESOCK closesocket
#define SOCK_ERR  INVALID_SOCKET
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using SOCKET = int;
#define CLOSESOCK close
#define SOCK_ERR  (-1)
#endif

namespace ext_loop {

namespace {

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char) c;
                }
        }
    }
    return out;
}

size_t skip_ws(const std::string & s, size_t i) {
    while (i < s.size() && std::isspace((unsigned char) s[i])) i++;
    return i;
}

bool parse_json_string_at(const std::string & s, size_t & i, std::string & out) {
    i = skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    i++;
    out.clear();
    while (i < s.size()) {
        char c = s[i++];
        if (c == '"') return true;
        if (c == '\\' && i < s.size()) {
            char e = s[i++];
            switch (e) {
                case '"':  out += '"';  break;
                case '\\': out += '\\'; break;
                case '/':  out += '/';  break;
                case 'b':  out += '\b'; break;
                case 'f':  out += '\f'; break;
                case 'n':  out += '\n'; break;
                case 'r':  out += '\r'; break;
                case 't':  out += '\t'; break;
                case 'u':
                    if (i + 4 <= s.size()) {
                        unsigned code = (unsigned) std::strtoul(s.substr(i, 4).c_str(), nullptr, 16);
                        i += 4;
                        if (code < 0x80) out += (char) code;
                        else if (code < 0x800) {
                            out += (char) (0xC0 | (code >> 6));
                            out += (char) (0x80 | (code & 0x3F));
                        } else {
                            out += (char) (0xE0 | (code >> 12));
                            out += (char) (0x80 | ((code >> 6) & 0x3F));
                            out += (char) (0x80 | (code & 0x3F));
                        }
                    }
                    break;
                default: out += e; break;
            }
        } else {
            out += c;
        }
    }
    return false;
}

size_t find_json_key(const std::string & json, const std::string & key) {
    // Match only depth-1 keys of the JSON object (ignoring nested objects/arrays & string values).
    const size_t n = json.size();
    size_t i = skip_ws(json, 0);
    if (i >= n || json[i] != '{') return std::string::npos;
    i++;
    int depth = 1;
    while (i < n && depth > 0) {
        i = skip_ws(json, i);
        if (i >= n) break;
        char c = json[i];
        if (c == '"') {
            std::string str;
            size_t next_i = i;
            if (!parse_json_string_at(json, next_i, str)) break;
            size_t after = skip_ws(json, next_i);
            if (depth == 1 && after < n && json[after] == ':') {
                if (str == key) return skip_ws(json, after + 1);
                i = after + 1;
                continue;
            }
            i = next_i;
            continue;
        }
        if (c == '{' || c == '[') depth++;
        else if (c == '}' || c == ']') depth--;
        i++;
    }
    return std::string::npos;
}

// Longest prefix of `s` ending on a complete UTF-8 codepoint boundary (prevents split-BPE emoji U+FFFD).
size_t utf8_complete_prefix_len(const std::string & s) {
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char) s[i];
        size_t need = 1;
        if (c < 0x80) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        else { i++; continue; }
        if (i + need > n) break;
        i += need;
    }
    return i;
}

bool json_get_str(const std::string & json, const std::string & key, std::string & out) {
    size_t i = find_json_key(json, key);
    if (i == std::string::npos) return false;
    return parse_json_string_at(json, i, out);
}

bool json_get_num(const std::string & json, const std::string & key, double & out) {
    size_t i = find_json_key(json, key);
    if (i == std::string::npos) return false;
    const char * start = json.c_str() + i;
    char * end = nullptr;
    double v = std::strtod(start, &end);
    if (end == start || !std::isfinite(v)) return false;
    out = v;
    return true;
}

bool json_get_bool(const std::string & json, const std::string & key, bool & out) {
    size_t i = find_json_key(json, key);
    if (i == std::string::npos) return false;
    if (json.compare(i, 4, "true") == 0)  { out = true;  return true; }
    if (json.compare(i, 5, "false") == 0) { out = false; return true; }
    return false;
}

std::vector<ChatMessage> json_get_messages(const std::string & json) {
    std::vector<ChatMessage> msgs;
    size_t i = find_json_key(json, "messages");
    if (i == std::string::npos || i >= json.size() || json[i] != '[') return msgs;
    i++;
    while (i < json.size()) {
        i = skip_ws(json, i);
        if (i >= json.size() || json[i] == ']') break;
        if (json[i] == ',') { i++; continue; }
        if (json[i] != '{') break;
        size_t obj_start = i;
        int depth = 0;
        bool in_str = false;
        while (i < json.size()) {
            char c = json[i++];
            if (in_str) {
                if (c == '\\' && i < json.size()) i++;
                else if (c == '"') in_str = false;
            } else {
                if (c == '"') in_str = true;
                else if (c == '{') depth++;
                else if (c == '}') { depth--; if (depth == 0) break; }
            }
        }
        std::string obj = json.substr(obj_start, i - obj_start);
        ChatMessage m;
        json_get_str(obj, "role", m.role);
        json_get_str(obj, "content", m.content);
        if (!m.role.empty()) msgs.push_back(std::move(m));
    }
    return msgs;
}

std::string telemetry_json(const Telemetry & T) {
    const double sec  = 1e-3 * (T.prefill_ms + T.decode_ms);
    const double tps  = sec > 0.0 ? (double)(T.tokens_prompt + T.tokens_decode) / sec : 0.0;
    const double dtps = T.decode_ms > 0.0 ? (double) T.tokens_decode * 1000.0 / T.decode_ms : 0.0;
    std::ostringstream oss;
    oss << "{\"loop_method\":\"" << json_escape(T.loop_method) << "\""
        << ",\"loop_preset\":\"" << json_escape(T.loop_preset) << "\""
        << ",\"loop_repeats\":" << T.loop_repeats
        << ",\"loop_start\":" << T.loop_start
        << ",\"loop_end\":" << T.loop_end
        << ",\"loop_rk_beta\":" << T.loop_rk_beta
        << ",\"loop_rk_norm_match\":" << (T.loop_rk_norm_match ? "true" : "false")
        << ",\"gpu_loop_layers\":" << T.gpu_loop_layers
        << ",\"virtual_kv_slots\":" << T.virtual_kv_slots
        << ",\"gpu_kv_slots\":" << T.gpu_kv_slots
        << ",\"kv_dtype\":\"" << json_escape(T.kv_dtype) << "\""
        << ",\"kv_bytes\":" << T.kv_bytes
        << ",\"weight_bytes\":" << T.weight_bytes
        << ",\"gpu_weight_bytes\":" << T.gpu_weight_bytes
        << ",\"cpu_weight_bytes\":" << T.cpu_weight_bytes
        << ",\"tokens_prompt\":" << T.tokens_prompt
        << ",\"tokens_decode\":" << T.tokens_decode
        << ",\"sparsity_m\":" << T.sparsity_m
        << ",\"law_gain_geff\":" << T.law_gain_geff
        << ",\"rho_eff\":" << T.rho_eff
        << ",\"n_params_total\":" << T.n_params_total
        << ",\"n_params_active\":" << T.n_params_active
        << ",\"prefill_ms\":" << T.prefill_ms
        << ",\"decode_ms\":" << T.decode_ms
        << ",\"decode_tok_s\":" << dtps
        << ",\"end_to_end_tok_s\":" << tps
        << ",\"mean_margin\":" << T.mean_margin
        << ",\"min_margin\":" << T.min_margin
        << ",\"mean_logprob\":" << T.mean_logprob
        << ",\"mean_entropy\":" << T.mean_entropy
        << ",\"low_conf_tokens\":" << T.low_conf_tokens
        << ",\"decode_rk2_hits\":" << T.decode_rk2_hits
        << ",\"thought_truncated\":" << (T.thought_truncated ? "true" : "false")
        << ",\"verify_triggered\":" << (T.verify_triggered ? "true" : "false")
        << ",\"verify_branches\":" << T.verify_branches
        << ",\"verify_consensus\":" << T.verify_consensus
        << ",\"verify_strategy\":\"" << json_escape(T.verify_strategy) << "\""
        << "}";
    return oss.str();
}

bool send_all(intptr_t sock, const char * data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int chunk = (int) std::min<size_t>(len - sent, 65536u);
        int n = send((SOCKET) sock, data + sent, chunk, 0);
        if (n <= 0) return false;
        sent += (size_t) n;
    }
    return true;
}

bool send_response(intptr_t sock, int status, const char * status_text,
                   const char * content_type, const std::string & body,
                   const char * extra_headers = nullptr) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "X-Content-Type-Options: nosniff\r\n"
        << "X-Frame-Options: DENY\r\n"
        << "Referrer-Policy: no-referrer\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    if (extra_headers && *extra_headers) hdr << extra_headers;
    hdr << "Connection: close\r\n\r\n";
    std::string h = hdr.str();
    return send_all(sock, h.data(), h.size()) && send_all(sock, body.data(), body.size());
}

} // namespace

HttpServer::HttpServer(ModelManager & models, RequestScheduler & scheduler, ServerConfig cfg)
    : models_(models), scheduler_(scheduler), cfg_(std::move(cfg)) {}

HttpServer::~HttpServer() {
    stop();
}

void HttpServer::stop() {
    running_.store(false);
    intptr_t s = listen_sock_;
    listen_sock_ = -1;
    if (s != -1) CLOSESOCK((SOCKET) s);
}

bool HttpServer::serve(std::string & err) {
    err.clear();
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        err = "WSAStartup failed";
        return false;
    }
#endif
    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == SOCK_ERR) {
        err = "socket() failed";
        return false;
    }
    int yes = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char *) &yes, sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((u_short) cfg_.port);
    if (inet_pton(AF_INET, cfg_.host.c_str(), &addr.sin_addr) != 1) {
        CLOSESOCK(ls);
        err = "invalid bind host: " + cfg_.host;
        return false;
    }
    if (bind(ls, (sockaddr *) &addr, sizeof(addr)) != 0) {
        CLOSESOCK(ls);
        err = "bind() failed on " + cfg_.host + ":" + std::to_string(cfg_.port);
        return false;
    }
    if (listen(ls, 16) != 0) {
        CLOSESOCK(ls);
        err = "listen() failed";
        return false;
    }

    listen_sock_ = (intptr_t) ls;
    running_.store(true);
    fprintf(stderr, "[ext_loop] serving OpenAI-compatible API + Web UI at http://%s:%d\n",
            cfg_.host.c_str(), cfg_.port);

    while (running_.load()) {
        sockaddr_in caddr{};
        socklen_t clen = sizeof(caddr);
        SOCKET cs = accept(ls, (sockaddr *) &caddr, &clen);
        if (cs == SOCK_ERR) {
            if (!running_.load()) break;
            continue;
        }
#ifdef _WIN32
        DWORD io_ms = 30000;
        setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, (const char *) &io_ms, sizeof(io_ms));
        setsockopt(cs, SOL_SOCKET, SO_SNDTIMEO, (const char *) &io_ms, sizeof(io_ms));
#else
        struct timeval io_tv{};
        io_tv.tv_sec = 30;
        setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, &io_tv, sizeof(io_tv));
        setsockopt(cs, SOL_SOCKET, SO_SNDTIMEO, &io_tv, sizeof(io_tv));
#endif
        handle_client((intptr_t) cs);
        CLOSESOCK(cs);
    }

#ifdef _WIN32
    WSACleanup();
#endif
    return true;
}

void HttpServer::handle_client(intptr_t sock) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0;

    constexpr size_t kMaxBodyBytes = 8u * 1024u * 1024u;
    constexpr size_t kMaxHdrBytes  = 64u * 1024u;

    while (true) {
        int n = recv((SOCKET) sock, buf, sizeof(buf), 0);
        if (n <= 0) return;
        raw.append(buf, (size_t) n);
        if (hdr_end == std::string::npos) {
            if (raw.size() > kMaxHdrBytes) {
                send_response(sock, 431, "Request Header Fields Too Large", "application/json", "{\"error\":\"headers too large\"}");
                return;
            }
            hdr_end = raw.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                std::string hdrs = raw.substr(0, hdr_end);
                std::string lower = hdrs;
                for (char & c : lower) c = (char) std::tolower((unsigned char) c);
                if (lower.find("\r\ntransfer-encoding:") != std::string::npos) {
                    send_response(sock, 501, "Not Implemented", "application/json", "{\"error\":\"transfer-encoding not supported\"}");
                    return;
                }
                size_t cl = lower.find("\r\ncontent-length:");
                if (cl != std::string::npos) {
                    if (lower.find("\r\ncontent-length:", cl + 17) != std::string::npos) {
                        send_response(sock, 400, "Bad Request", "application/json", "{\"error\":\"duplicate content-length\"}");
                        return;
                    }
                    const char * p = lower.c_str() + cl + 17;
                    while (*p == ' ' || *p == '\t') p++;
                    if (*p < '0' || *p > '9') {
                        send_response(sock, 400, "Bad Request", "application/json", "{\"error\":\"invalid content-length\"}");
                        return;
                    }
                    char * endp = nullptr;
                    unsigned long long parsed = std::strtoull(p, &endp, 10);
                    while (*endp == ' ' || *endp == '\t') endp++;
                    if (endp == p || (*endp != '\r' && *endp != '\n' && *endp != '\0')) {
                        send_response(sock, 400, "Bad Request", "application/json", "{\"error\":\"invalid content-length\"}");
                        return;
                    }
                    if (parsed > kMaxBodyBytes) {
                        send_response(sock, 413, "Payload Too Large", "application/json", "{\"error\":\"body too large\"}");
                        return;
                    }
                    content_len = (size_t) parsed;
                }
            }
        }
        if (hdr_end != std::string::npos && raw.size() - (hdr_end + 4) >= content_len) break;
        if (raw.size() > kMaxHdrBytes + kMaxBodyBytes) {
            send_response(sock, 413, "Payload Too Large", "application/json", "{\"error\":\"body too large\"}");
            return;
        }
    }

    const std::string header = raw.substr(0, hdr_end);
    const std::string body   = raw.substr(hdr_end + 4, content_len);
    size_t sp1 = header.find(' ');
    size_t sp2 = sp1 != std::string::npos ? header.find(' ', sp1 + 1) : std::string::npos;
    if (sp1 == std::string::npos || sp2 == std::string::npos) {
        send_response(sock, 400, "Bad Request", "application/json", "{\"error\":\"malformed request\"}");
        return;
    }
    const std::string method = header.substr(0, sp1);
    std::string path = header.substr(sp1 + 1, sp2 - sp1 - 1);
    if (auto q = path.find('?'); q != std::string::npos) path = path.substr(0, q);

    if (method == "OPTIONS") {
        send_response(sock, 204, "No Content", "text/plain", "");
        return;
    }

    if (method == "GET" && (path == "/" || path == "/index.html")) {
        static const char * kCsp =
            "Content-Security-Policy: default-src 'none'; script-src 'unsafe-inline'; "
            "style-src 'unsafe-inline'; img-src data:; connect-src 'self'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'\r\n";
        send_response(sock, 200, "OK", "text/html; charset=utf-8", web_ui_html(), kCsp);
        return;
    }

    if (method == "GET" && path == "/health") {
        std::string safe_default_model;
        if (!cfg_.default_model.empty()) {
            safe_default_model = std::filesystem::path(cfg_.default_model).stem().string();
        }
        std::ostringstream oss;
        oss << "{\"status\":\"ok\",\"version\":\"1.0.5\",\"active_model\":\"" << json_escape(models_.active_model_id())
            << "\",\"default_model\":\"" << json_escape(safe_default_model) << "\""
            << ",\"default_thinking\":" << (cfg_.default_params.enable_thinking ? "true" : "false")
            << ",\"default_verify_mode\":\"" << json_escape(cfg_.default_params.verify_mode) << "\""
            << ",\"default_ctx_size\":" << cfg_.default_params.ctx_size
            << ",\"loop_method\":\"rk2_layer\""
            << ",\"requests_total\":" << scheduler_.total_requests() << "}";
        send_response(sock, 200, "OK", "application/json", oss.str());
        return;
    }

    if (method == "GET" && path == "/v1/models") {
        BackendSet hw = init_backends(cfg_.default_params.n_threads);
        auto entries = models_.list_models(&hw);
        std::ostringstream oss;
        oss << "{\"object\":\"list\",\"data\":[";
        for (size_t i = 0; i < entries.size(); i++) {
            const auto & e = entries[i];
            if (i > 0) oss << ",";
            oss << "{\"id\":\"" << json_escape(e.id) << "\",\"object\":\"model\",\"owned_by\":\"ext_loop\""
                << ",\"ext_loop\":{\"arch\":\"" << json_escape(e.arch) << "\""
                << ",\"n_layer\":" << e.n_layer
                << ",\"n_embd\":" << e.n_embd
                << ",\"n_expert\":" << e.n_expert
                << ",\"file_bytes\":" << e.file_bytes
                << ",\"fits_ram\":" << (e.fits_ram ? "true" : "false")
                << "}}";
        }
        oss << "]}";
        send_response(sock, 200, "OK", "application/json", oss.str());
        return;
    }

    if (method == "POST" && path == "/tokenize") {
        std::string content;
        bool add_special = false;
        json_get_str(body, "content", content);
        json_get_bool(body, "add_special", add_special);
        std::string model_req = cfg_.default_model;
        std::string mr;
        if (json_get_str(body, "model", mr) && !mr.empty()) model_req = mr;
        std::string err;
        auto eng = models_.acquire(model_req, cfg_.default_params, err);
        if (!eng) {
            send_response(sock, 404, "Not Found", "application/json",
                          "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
            return;
        }
        auto ids = eng->tokenizer().encode(content, add_special);
        std::ostringstream oss;
        oss << "{\"tokens\":[";
        for (size_t i = 0; i < ids.size(); i++) {
            if (i > 0) oss << ",";
            oss << ids[i];
        }
        oss << "]}";
        send_response(sock, 200, "OK", "application/json", oss.str());
        return;
    }

    if (method == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions")) {
        const bool is_chat = (path == "/v1/chat/completions");
        GenerationRequest req;
        req.params = cfg_.default_params;
        req.model  = cfg_.default_model;

        std::string model_req;
        if (json_get_str(body, "model", model_req) && !model_req.empty()) req.model = model_req;

        bool stream = false;
        json_get_bool(body, "stream", stream);

        double d = 0.0;
        if (json_get_num(body, "max_tokens", d))      req.params.n_predict      = std::clamp((int) d, 1, 32768);
        if (json_get_num(body, "temperature", d))     { req.params.temperature  = std::clamp((float) d, 0.0f, 5.0f); req.params.greedy = (req.params.temperature <= 0.0f); }
        if (json_get_num(body, "top_p", d))           req.params.top_p          = std::clamp((float) d, 0.01f, 1.0f);
        if (json_get_num(body, "top_k", d))           req.params.top_k          = std::clamp((int) d, 0, 100000);
        if (json_get_num(body, "min_p", d))           req.params.min_p          = std::clamp((float) d, 0.0f, 1.0f);
        if (json_get_num(body, "repeat_penalty", d))  req.params.repeat_penalty = std::clamp((float) d, 0.5f, 3.0f);
        if (json_get_num(body, "seed", d))            req.params.seed           = (uint32_t) std::clamp(d, 0.0, 4294967295.0);
        if (json_get_num(body, "loop_rk_beta", d))      req.params.loop_rk_beta   = std::clamp((float) d, 0.01f, 1.0f);
        if (json_get_num(body, "decode_rk2_margin", d)) req.params.decode_rk2_margin = std::clamp((float) d, 0.0f, 20.0f);
        if (json_get_num(body, "loop_start", d))      req.params.loop_start_override = std::clamp((int) d, 0, 1024);
        if (json_get_num(body, "loop_end", d))        req.params.loop_end_override   = std::clamp((int) d, 0, 1024);
        if (json_get_num(body, "verify_branches", d)) req.params.verify_branches = std::clamp((int) d, 1, 9);
        if (json_get_num(body, "verify_temp", d))     req.params.verify_temp     = std::clamp((float) d, 0.1f, 1.5f);
        if (json_get_num(body, "verify_margin", d))   req.params.verify_margin_thresh = std::clamp((float) d, -1.0f, 100.0f);
        json_get_bool(body, "loop_rk_norm_match", req.params.loop_rk_norm_match);
        json_get_bool(body, "enable_thinking",    req.params.enable_thinking);

        std::string reff;
        if (json_get_str(body, "reasoning_effort", reff) && !reff.empty()) {
            for (char & c : reff) c = (char) std::tolower((unsigned char) c);
            if (reff == "high" || reff == "on" || reff == "true") {
                req.params.enable_thinking = true;
            } else if (reff == "off" || reff == "none" || reff == "false") {
                req.params.enable_thinking = false;
            }
        }

        std::string vmode;
        if (json_get_str(body, "verify_mode", vmode) && !vmode.empty()) {
            req.params.verify_mode = vmode;
        }

        // External loop (rk2) is always enforced; ignore any non-loop mode override.
        req.params.loop_mode   = "rk2";
        req.params.single_pass = false;
        if (req.params.temperature <= 0.0f) req.params.greedy = true;

        if (is_chat) {
            auto msgs = json_get_messages(body);
            if (!msgs.empty()) {
                req.messages = std::move(msgs);
                req.use_chat_template = true;
            } else {
                json_get_str(body, "prompt", req.prompt);
                req.use_chat_template = true;
            }
        } else {
            json_get_str(body, "prompt", req.prompt);
        }

        if (req.prompt.empty() && req.messages.empty()) {
            send_response(sock, 400, "Bad Request", "application/json",
                          "{\"error\":{\"message\":\"missing prompt/messages\"}}");
            return;
        }

        const long long created = (long long) std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const std::string req_id = "chatcmpl-extloop-" + std::to_string(scheduler_.total_requests() + 1);

        if (stream) {
            std::string hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream\r\n"
                "Cache-Control: no-cache\r\n"
                "X-Content-Type-Options: nosniff\r\n"
                "X-Frame-Options: DENY\r\n"
                "Referrer-Policy: no-referrer\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Connection: close\r\n\r\n";
            if (!send_all(sock, hdr.data(), hdr.size())) return;

            std::string err;
            auto eng = models_.acquire(req.model, req.params, err);
            if (!eng) {
                std::string ev = "data: {\"error\":\"" + json_escape(err) + "\"}\n\ndata: [DONE]\n\n";
                send_all(sock, ev.data(), ev.size());
                return;
            }

            std::string utf8_buf;
            auto emit_sse_piece = [&](const std::string & piece, const Telemetry & tele) -> bool {
                std::ostringstream ev;
                if (is_chat) {
                    ev << "data: {\"id\":\"" << req_id << "\",\"object\":\"chat.completion.chunk\""
                       << ",\"created\":" << created << ",\"model\":\"" << json_escape(req.model) << "\""
                       << ",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" << json_escape(piece) << "\"},\"finish_reason\":null}]"
                       << ",\"ext_loop\":" << telemetry_json(tele) << "}\n\n";
                } else {
                    ev << "data: {\"id\":\"" << req_id << "\",\"object\":\"text_completion\""
                       << ",\"created\":" << created << ",\"model\":\"" << json_escape(req.model) << "\""
                       << ",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(piece) << "\",\"finish_reason\":null}]"
                       << ",\"ext_loop\":" << telemetry_json(tele) << "}\n\n";
                }
                std::string s = ev.str();
                return send_all(sock, s.data(), s.size());
            };

            req.on_token = [&](int32_t tok, const Telemetry & tele) -> bool {
                utf8_buf += eng->tokenizer().decode(tok);
                size_t complete = utf8_complete_prefix_len(utf8_buf);
                if (complete == 0) return true;
                std::string ready = utf8_buf.substr(0, complete);
                utf8_buf.erase(0, complete);
                return emit_sse_piece(ready, tele);
            };

            GenerationResult res = scheduler_.submit(req);
            if (!utf8_buf.empty()) {
                emit_sse_piece(utf8_buf, res.telemetry);
                utf8_buf.clear();
            }
            std::ostringstream fin;
            if (is_chat) {
                fin << "data: {\"id\":\"" << req_id << "\",\"object\":\"chat.completion.chunk\""
                    << ",\"created\":" << created << ",\"model\":\"" << json_escape(req.model) << "\""
                    << ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << json_escape(res.finish_reason) << "\"}]";
                if (res.telemetry.verify_triggered && !res.text.empty()) {
                    fin << ",\"verified_content\":\"" << json_escape(res.text) << "\"";
                }
                fin << ",\"ext_loop\":" << telemetry_json(res.telemetry) << "}\n\ndata: [DONE]\n\n";
            } else {
                fin << "data: {\"id\":\"" << req_id << "\",\"object\":\"text_completion\""
                    << ",\"created\":" << created << ",\"model\":\"" << json_escape(req.model) << "\""
                    << ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" << json_escape(res.finish_reason) << "\"}]"
                    << ",\"ext_loop\":" << telemetry_json(res.telemetry) << "}\n\ndata: [DONE]\n\n";
            }
            std::string fs = fin.str();
            send_all(sock, fs.data(), fs.size());
            return;
        }

        GenerationResult res = scheduler_.submit(req);
        if (!res.ok) {
            send_response(sock, 500, "Internal Server Error", "application/json",
                          "{\"error\":{\"message\":\"" + json_escape(res.error) + "\"}}");
            return;
        }

        std::ostringstream oss;
        if (is_chat) {
            oss << "{\"id\":\"" << req_id << "\",\"object\":\"chat.completion\""
                << ",\"created\":" << created << ",\"model\":\"" << json_escape(req.model) << "\""
                << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                << json_escape(res.text) << "\"},\"finish_reason\":\"" << json_escape(res.finish_reason) << "\"}]"
                << ",\"usage\":{\"prompt_tokens\":" << res.telemetry.tokens_prompt
                << ",\"completion_tokens\":" << res.telemetry.tokens_decode
                << ",\"total_tokens\":" << (res.telemetry.tokens_prompt + res.telemetry.tokens_decode) << "}"
                << ",\"ext_loop\":" << telemetry_json(res.telemetry) << "}";
        } else {
            oss << "{\"id\":\"" << req_id << "\",\"object\":\"text_completion\""
                << ",\"created\":" << created << ",\"model\":\"" << json_escape(req.model) << "\""
                << ",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(res.text)
                << "\",\"finish_reason\":\"" << json_escape(res.finish_reason) << "\"}]"
                << ",\"usage\":{\"prompt_tokens\":" << res.telemetry.tokens_prompt
                << ",\"completion_tokens\":" << res.telemetry.tokens_decode
                << ",\"total_tokens\":" << (res.telemetry.tokens_prompt + res.telemetry.tokens_decode) << "}"
                << ",\"ext_loop\":" << telemetry_json(res.telemetry) << "}";
        }
        send_response(sock, 200, "OK", "application/json", oss.str());
        return;
    }

    send_response(sock, 404, "Not Found", "application/json", "{\"error\":\"not found\"}");
}

} // namespace ext_loop
