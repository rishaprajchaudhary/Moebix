// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// server.cpp — OpenAI-compatible HTTP/SSE server + built-in External LoopMoE Web UI.
#include "server.hpp"
#include "looped_engine.hpp"
#include "orchestrator/loop_policy.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    const std::string needle = "\"" + key + "\"";
    size_t pos = 0;
    while ((pos = json.find(needle, pos)) != std::string::npos) {
        size_t after = skip_ws(json, pos + needle.size());
        if (after < json.size() && json[after] == ':') return skip_ws(json, after + 1);
        pos += needle.size();
    }
    return std::string::npos;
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
    if (end == start) return false;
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
        int n = send((SOCKET) sock, data + sent, (int) (len - sent), 0);
        if (n <= 0) return false;
        sent += (size_t) n;
    }
    return true;
}

bool send_response(intptr_t sock, int status, const char * status_text,
                   const char * content_type, const std::string & body) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Connection: close\r\n\r\n";
    std::string h = hdr.str();
    return send_all(sock, h.data(), h.size()) && send_all(sock, body.data(), body.size());
}

const char * WEB_UI_HTML = R"HTML(<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ext_loop — External LoopMoE</title>
<style>
  body { font-family: system-ui, sans-serif; background:#0f1117; color:#e6e8ee; margin:0; padding:24px; max-width:960px; margin-inline:auto; }
  h1 { font-size:20px; margin:0 0 6px; }
  .sub { color:#8b93a7; font-size:13px; margin-bottom:16px; }
  .bar { display:flex; gap:12px; flex-wrap:wrap; align-items:center; background:#171b24; border:1px solid #262c3a; border-radius:10px; padding:12px 14px; margin-bottom:14px; }
  select, input, textarea, button { background:#0f1117; color:#e6e8ee; border:1px solid #2d3445; border-radius:8px; padding:8px 10px; font:inherit; }
  textarea { width:100%; box-sizing:border-box; min-height:74px; resize:vertical; }
  button { background:#3b82f6; border:none; cursor:pointer; font-weight:600; }
  button.alt { background:#2a3142; }
  .grid { display:grid; grid-template-columns:1fr; gap:12px; margin-top:12px; }
  .grid.cmp { grid-template-columns:1fr 1fr; }
  .card { background:#171b24; border:1px solid #262c3a; border-radius:10px; padding:12px; }
  .out { white-space:pre-wrap; font-family:ui-monospace, monospace; font-size:13px; min-height:80px; }
  .tele { font-size:12px; color:#93c5fd; margin-top:8px; font-family:ui-monospace, monospace; }
</style>
</head>
<body>
  <h1>ext_loop — General External LoopMoE</h1>
  <div class="sub">Zero retraining, zero weight duplication. Norm-Matched MoE Layer-Mode RK2 with static CUDA Graph decode.</div>
  <div class="bar">
    <label>Model <select id="model"></select></label>
    <label>Verify Loop
      <select id="mode">
        <option value="auto" selected>RK2 + Confidence-Gated Auto Loop</option>
        <option value="sc">RK2 + Self-Consistency (SC)</option>
        <option value="refine">RK2 + Critique-Revise (Refine)</option>
        <option value="off">RK2 Prefill Loop Only</option>
      </select>
    </label>
    <label>Max tokens <input id="maxtok" type="number" value="256" min="1" max="8192" style="width:76px"></label>
    <button id="send">Generate</button>
  </div>
  <textarea id="prompt" placeholder="Enter your prompt..."></textarea>
  <div id="results" class="grid">
    <div class="card"><div id="titleA">External LoopMoE (Norm-Matched RK2)</div><div id="outA" class="out"></div><div id="teleA" class="tele"></div></div>
  </div>
<script>
async function loadModels() {
  const r = await fetch('/v1/models'); const j = await r.json();
  const sel = document.getElementById('model'); sel.innerHTML = '';
  for (const m of (j.data || [])) {
    const o = document.createElement('option'); o.value = m.id;
    o.textContent = `${m.id} (${m.ext_loop?.arch || ''}, ${m.ext_loop?.fits_ram ? 'fits' : 'tight'})`;
    sel.appendChild(o);
  }
}
async function runOne(vmode, titleEl, outEl, teleEl) {
  titleEl.textContent = `External LoopMoE (RK2 + verify=${vmode})`;
  outEl.textContent = ''; teleEl.textContent = 'running...';
  const body = { model: document.getElementById('model').value,
    messages: [{ role: 'user', content: document.getElementById('prompt').value || 'hello' }],
    max_tokens: Number(document.getElementById('maxtok').value || 256),
    loop_mode: 'rk2', verify_mode: vmode, stream: false };
  const r = await fetch('/v1/chat/completions', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body) });
  const j = await r.json();
  outEl.textContent = j.choices?.[0]?.message?.content ?? JSON.stringify(j);
  const t = j.ext_loop;
  teleEl.textContent = t ? `mode=${t.loop_preset} [${t.loop_start}..${t.loop_end}] beta=${t.loop_rk_beta.toFixed(2)} | verify=${t.verify_strategy}(br=${t.verify_branches}) | kv=${t.kv_dtype} (${t.virtual_kv_slots} slots) | ${t.decode_tok_s.toFixed(1)} tok/s` : '';
}
document.getElementById('send').onclick = async () => {
  await runOne(document.getElementById('mode').value, document.getElementById('titleA'), document.getElementById('outA'), document.getElementById('teleA'));
};
loadModels();
</script>
</body>
</html>)HTML";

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
        DWORD rcv_ms = 30000;
        setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, (const char *) &rcv_ms, sizeof(rcv_ms));
#else
        struct timeval rcv_tv{};
        rcv_tv.tv_sec = 30;
        setsockopt(cs, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));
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
                size_t cl = lower.find("content-length:");
                if (cl != std::string::npos) {
                    const char * p = lower.c_str() + cl + 15;
                    while (*p == ' ' || *p == '\t') p++;
                    if (*p == '-') {
                        send_response(sock, 400, "Bad Request", "application/json", "{\"error\":\"invalid content-length\"}");
                        return;
                    }
                    char * endp = nullptr;
                    unsigned long long parsed = std::strtoull(p, &endp, 10);
                    if (endp == p || parsed > kMaxBodyBytes) {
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
        send_response(sock, 200, "OK", "text/html; charset=utf-8", WEB_UI_HTML);
        return;
    }

    if (method == "GET" && path == "/health") {
        std::ostringstream oss;
        oss << "{\"status\":\"ok\",\"active_model\":\"" << json_escape(models_.active_model_id())
            << "\",\"loop_method\":\"rk2_layer\""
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
        if (json_get_num(body, "max_tokens", d))      req.params.n_predict      = std::max(1, (int) d);
        if (json_get_num(body, "temperature", d))     { req.params.temperature  = (float) d; req.params.greedy = (req.params.temperature <= 0.0f); }
        if (json_get_num(body, "top_p", d))           req.params.top_p          = (float) d;
        if (json_get_num(body, "top_k", d))           req.params.top_k          = (int) d;
        if (json_get_num(body, "min_p", d))           req.params.min_p          = (float) d;
        if (json_get_num(body, "repeat_penalty", d))  req.params.repeat_penalty = (float) d;
        if (json_get_num(body, "seed", d))            req.params.seed           = (uint32_t) d;
        if (json_get_num(body, "loop_rk_beta", d))      req.params.loop_rk_beta   = std::clamp((float) d, 0.01f, 1.0f);
        if (json_get_num(body, "decode_rk2_margin", d)) req.params.decode_rk2_margin = std::clamp((float) d, 0.0f, 20.0f);
        if (json_get_num(body, "loop_start", d))      req.params.loop_start_override = (int) d;
        if (json_get_num(body, "loop_end", d))        req.params.loop_end_override   = (int) d;
        if (json_get_num(body, "verify_branches", d)) req.params.verify_branches = std::clamp((int) d, 1, 9);
        if (json_get_num(body, "verify_temp", d))     req.params.verify_temp     = std::clamp((float) d, 0.1f, 1.5f);
        if (json_get_num(body, "verify_margin", d))   req.params.verify_margin_thresh = (float) d;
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

            req.on_token = [&](int32_t tok, const Telemetry & tele) -> bool {
                std::string piece = eng->tokenizer().decode(tok);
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

            GenerationResult res = scheduler_.submit(req);
            std::ostringstream fin;
            if (is_chat) {
                fin << "data: {\"id\":\"" << req_id << "\",\"object\":\"chat.completion.chunk\""
                    << ",\"created\":" << created << ",\"model\":\"" << json_escape(req.model) << "\""
                    << ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << res.finish_reason << "\"}]"
                    << ",\"ext_loop\":" << telemetry_json(res.telemetry) << "}\n\ndata: [DONE]\n\n";
            } else {
                fin << "data: {\"id\":\"" << req_id << "\",\"object\":\"text_completion\""
                    << ",\"created\":" << created << ",\"model\":\"" << json_escape(req.model) << "\""
                    << ",\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" << res.finish_reason << "\"}]"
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
                << json_escape(res.text) << "\"},\"finish_reason\":\"" << res.finish_reason << "\"}]"
                << ",\"usage\":{\"prompt_tokens\":" << res.telemetry.tokens_prompt
                << ",\"completion_tokens\":" << res.telemetry.tokens_decode
                << ",\"total_tokens\":" << (res.telemetry.tokens_prompt + res.telemetry.tokens_decode) << "}"
                << ",\"ext_loop\":" << telemetry_json(res.telemetry) << "}";
        } else {
            oss << "{\"id\":\"" << req_id << "\",\"object\":\"text_completion\""
                << ",\"created\":" << created << ",\"model\":\"" << json_escape(req.model) << "\""
                << ",\"choices\":[{\"index\":0,\"text\":\"" << json_escape(res.text)
                << "\",\"finish_reason\":\"" << res.finish_reason << "\"}]"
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
