// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// model_manager.cpp — Local model registry, metadata scan, LRU hot residency,
// and pull helper.
#include "orchestrator/model_manager.hpp"
#include "looped_engine.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>

namespace fs = std::filesystem;

namespace ext_loop {

std::string ModelManager::default_models_dir() {
    if (const char * env = std::getenv("EXTLOOP_HOME")) {
        if (*env) return (fs::path(env) / "models").string();
    }
#ifdef _WIN32
    if (const char * home = std::getenv("USERPROFILE")) {
        if (*home) return (fs::path(home) / ".extloop" / "models").string();
    }
#else
    if (const char * home = std::getenv("HOME")) {
        if (*home) return (fs::path(home) / ".extloop" / "models").string();
    }
#endif
    return ".extloop/models";
}

ModelManager::ModelManager(std::string models_dir)
    : models_dir_(models_dir.empty() ? default_models_dir() : std::move(models_dir)) {}

bool ModelManager::register_model(const std::string & path, const std::string & alias) {
    if (!fs::exists(path)) return false;
    std::string id = alias.empty() ? fs::path(path).stem().string() : alias;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto & kv : aliases_) {
        if (kv.first == id) { kv.second = path; return true; }
    }
    aliases_.emplace_back(id, path);
    return true;
}

std::string ModelManager::resolve_path(const std::string & name_or_path) const {
    if (name_or_path.empty()) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!resident_.empty()) return resident_.front().path;
        if (!aliases_.empty())  return aliases_.front().second;
        return "";
    }
    // 1. Match explicitly registered models (by alias, exact registered path, or basename)
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto & kv : aliases_) {
            if (kv.first == name_or_path || kv.second == name_or_path ||
                fs::path(kv.second).filename().string() == name_or_path) {
                return kv.second;
            }
        }
    }
    // 2. Allow only safe plain filenames inside models_dir_ (block path traversal & arbitrary fs probes)
    if (name_or_path.find('/') != std::string::npos ||
        name_or_path.find('\\') != std::string::npos ||
        name_or_path.find("..") != std::string::npos ||
        name_or_path.find(':') != std::string::npos) {
        return "";
    }
    fs::path p1 = fs::path(models_dir_) / name_or_path;
    if (p1.extension() == ".gguf" && fs::exists(p1)) return p1.string();
    fs::path p2 = fs::path(models_dir_) / (name_or_path + ".gguf");
    if (fs::exists(p2)) return p2.string();
    return "";
}

std::vector<ModelEntry> ModelManager::list_models(const BackendSet * hw) const {
    std::vector<ModelEntry> out;
    std::vector<std::pair<std::string, std::string>> seen;

    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto & kv : aliases_) seen.push_back(kv);
    }

    if (fs::exists(models_dir_) && fs::is_directory(models_dir_)) {
        for (const auto & de : fs::directory_iterator(models_dir_)) {
            if (!de.is_regular_file()) continue;
            if (de.path().extension() != ".gguf") continue;
            std::string p = de.path().string();
            std::string id = de.path().stem().string();
            bool dup = false;
            for (const auto & kv : seen) {
                if (kv.second == p) { dup = true; break; }
            }
            if (!dup) seen.emplace_back(id, p);
        }
    }

    for (const auto & kv : seen) {
        ModelEntry e;
        e.id = kv.first;
        e.path = kv.second;
        std::error_code ec;
        e.file_bytes = fs::file_size(e.path, ec);

        ArchRegistry reg;
        std::string err;
        if (reg.load_metadata(e.path, err)) {
            e.arch            = reg.meta.arch;
            e.n_layer         = reg.meta.n_layer;
            e.n_embd          = reg.meta.n_embd;
            e.n_expert        = reg.meta.n_expert;
            e.default_repeats = reg.meta.schedule.repeats;
            if (hw) {
                EngineParams ep;
                ep.kv_type = KvType::Auto;
                const int ctx = std::min(reg.meta.context_length, 4096);
                auto pl = plan_placement(*hw, reg.meta, reg.meta.schedule, e.file_bytes, ctx, ep);
                e.fits_ram    = pl.fits_in_ram;
                e.fit_summary = pl.summary;
            }
        } else {
            e.arch = "invalid (" + err + ")";
            e.fits_ram = false;
        }
        out.push_back(std::move(e));
    }
    return out;
}

std::shared_ptr<LoopedEngine> ModelManager::acquire(const std::string & name_or_path,
                                                    const EngineParams & load_params,
                                                    std::string & err) {
    const std::string path = resolve_path(name_or_path);
    if (path.empty() || !fs::exists(path)) {
        err = "model not found: " + name_or_path;
        return nullptr;
    }

    std::lock_guard<std::mutex> lk(mu_);
    for (auto & r : resident_) {
        if (r.path == path) {
            r.last_used = std::chrono::steady_clock::now();
            return r.engine;
        }
    }

    // Evict least-recently-used resident model when at capacity
    while (resident_.size() >= max_resident_) {
        auto it = std::min_element(resident_.begin(), resident_.end(),
            [](const Resident & a, const Resident & b) { return a.last_used < b.last_used; });
        if (it != resident_.end()) resident_.erase(it);
    }

    auto eng = std::make_shared<LoopedEngine>();
    if (!eng->load(path, load_params)) {
        err = "failed to load model: " + path;
        return nullptr;
    }

    Resident res;
    res.id        = fs::path(path).stem().string();
    res.path      = path;
    res.engine    = eng;
    res.last_used = std::chrono::steady_clock::now();
    resident_.push_back(res);
    return eng;
}

void ModelManager::unload_all() {
    std::lock_guard<std::mutex> lk(mu_);
    resident_.clear();
}

std::string ModelManager::active_model_id() const {
    std::lock_guard<std::mutex> lk(mu_);
    return resident_.empty() ? "" : resident_.front().id;
}

bool ModelManager::pull_url(const std::string & url, const std::string & filename, std::string & err) {
    if (url.empty()) { err = "empty URL"; return false; }
    std::error_code ec;
    fs::create_directories(models_dir_, ec);
    if (ec) { err = "cannot create models dir: " + models_dir_; return false; }

    std::string out_name = filename;
    if (out_name.empty()) {
        auto pos = url.find_last_of('/');
        out_name = (pos != std::string::npos && pos + 1 < url.size()) ? url.substr(pos + 1) : "model.gguf";
        auto q = out_name.find('?');
        if (q != std::string::npos) out_name = out_name.substr(0, q);
    }
    if (out_name.find(".gguf") == std::string::npos) out_name += ".gguf";

    // Validate URL scheme and reject shell metacharacters across both URL and destination path
    const bool valid_scheme = (url.rfind("https://", 0) == 0 || url.rfind("http://", 0) == 0);
    if (!valid_scheme) {
        err = "URL must start with https:// or http://";
        return false;
    }
    auto has_unsafe_shell_char = [](const std::string & s, bool allow_space) {
        for (unsigned char uc : s) {
            char c = (char) uc;
            if (uc < 0x20 || uc == 0x7f) return true;
            if (!allow_space && c == ' ') return true;
            if (c == '"' || c == '\'' || c == '`' || c == '$' || c == ';' || c == '&' ||
                c == '|' || c == '%' || c == '^' || c == '!' || c == '<' || c == '>' ||
                c == '(' || c == ')') {
                return true;
            }
        }
        return false;
    };
    if (has_unsafe_shell_char(url, /*allow_space=*/false)) {
        err = "unsafe character in URL";
        return false;
    }
    fs::path dest = fs::path(models_dir_) / fs::path(out_name).filename();
    if (has_unsafe_shell_char(dest.string(), /*allow_space=*/true)) {
        err = "unsafe character in destination path";
        return false;
    }
    std::string cmd = "curl -L --fail --progress-bar -o \"" + dest.string() + "\" -- \"" + url + "\"";
    fprintf(stderr, "[ext_loop] pulling %s -> %s\n", url.c_str(), dest.string().c_str());
    int rc = std::system(cmd.c_str());
    if (rc != 0) {
        err = "download failed (curl exit code " + std::to_string(rc) + ")";
        return false;
    }
    register_model(dest.string(), dest.stem().string());
    return true;
}

} // namespace ext_loop
