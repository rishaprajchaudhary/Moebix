// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// tokenizer.cpp — High-precision BPE tokenizer with exact gpt-4o/o200k & SentencePiece BPE
// (Gemma 4) parity, full 256-byte GPT-2 byte-level bijection, O(N log N) min-heap BPE merges,
// and embedded chat_template support (Harmony, Gemma 4, ChatML, Llama-3, Mistral, DeepSeek).
#include "tokenizer.hpp"

#include "gguf.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <queue>
#include <string_view>

namespace ext_loop {

namespace {

// UTF-8 marker for SentencePiece space (U+2581 = 0xE2 0x96 0x81)
constexpr const char * SP_SPACE   = "\xE2\x96\x81";
constexpr const char * GPT2_SPACE = "\xC4\xA0"; // U+0120 'Ġ'

void replace_all(std::string & s, const std::string & from, const std::string & to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0)    return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

uint32_t utf8_next_cp(std::string_view s, size_t & i) {
    if (i >= s.size()) return 0;
    unsigned char c0 = (unsigned char) s[i];
    if (c0 < 0x80) { i += 1; return c0; }
    if ((c0 & 0xE0) == 0xC0 && i + 1 < s.size()) {
        uint32_t cp = ((uint32_t)(c0 & 0x1F) << 6) | ((uint32_t)((unsigned char) s[i + 1] & 0x3F));
        i += 2;
        return cp;
    }
    if ((c0 & 0xF0) == 0xE0 && i + 2 < s.size()) {
        uint32_t cp = ((uint32_t)(c0 & 0x0F) << 12) |
                      ((uint32_t)((unsigned char) s[i + 1] & 0x3F) << 6) |
                      ((uint32_t)((unsigned char) s[i + 2] & 0x3F));
        i += 3;
        return cp;
    }
    if ((c0 & 0xF8) == 0xF0 && i + 3 < s.size()) {
        uint32_t cp = ((uint32_t)(c0 & 0x07) << 18) |
                      ((uint32_t)((unsigned char) s[i + 1] & 0x3F) << 12) |
                      ((uint32_t)((unsigned char) s[i + 2] & 0x3F) << 6) |
                      ((uint32_t)((unsigned char) s[i + 3] & 0x3F));
        i += 4;
        return cp;
    }
    i += 1;
    return c0;
}

std::string cp_to_utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back((char) cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return out;
}

// Official OpenAI GPT-2 / o200k / Llama-3 / Qwen2 256-byte <-> Unicode bijection.
struct ByteLevelTables {
    std::array<std::string, 256> b2u;
    std::unordered_map<uint32_t, unsigned char> u2b;

    ByteLevelTables() {
        std::array<bool, 256> direct{};
        for (int b = 0x21; b <= 0x7E; b++) direct[(size_t) b] = true;
        for (int b = 0xA1; b <= 0xAC; b++) direct[(size_t) b] = true;
        for (int b = 0xAE; b <= 0xFF; b++) direct[(size_t) b] = true;
        uint32_t next_cp = 0x100;
        for (int b = 0; b < 256; b++) {
            uint32_t cp = direct[(size_t) b] ? (uint32_t) b : next_cp++;
            b2u[(size_t) b] = cp_to_utf8(cp);
            u2b[cp] = (unsigned char) b;
        }
    }
};

const ByteLevelTables & byte_tables() {
    static const ByteLevelTables tbl;
    return tbl;
}

std::string encode_byte_level_str(std::string_view raw) {
    const auto & b2u = byte_tables().b2u;
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) out += b2u[c];
    return out;
}

std::string decode_byte_level_str(std::string_view tok) {
    const auto & u2b = byte_tables().u2b;
    std::string out;
    out.reserve(tok.size());
    size_t i = 0;
    while (i < tok.size()) {
        const size_t start = i;
        uint32_t cp = utf8_next_cp(tok, i);
        auto it = u2b.find(cp);
        if (it != u2b.end()) out.push_back((char) it->second);
        else                 out.append(tok.data() + start, i - start);
    }
    return out;
}

// Unicode category helpers covering ASCII + Latin/Greek/Cyrillic/CJK/Arabic/etc.
bool is_cp_ws(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
           cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
           cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

bool is_cp_digit(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10 && cp <= 0xFF19);
}

bool is_cp_upper(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return true;
    if ((cp >= 0x00C0 && cp <= 0x00D6) || (cp >= 0x00D8 && cp <= 0x00DE)) return true;
    if (cp >= 0x0391 && cp <= 0x03AB) return true; // Greek upper
    if (cp >= 0x0410 && cp <= 0x042F) return true; // Cyrillic upper
    return false;
}

bool is_cp_lower(uint32_t cp) {
    if (cp >= 'a' && cp <= 'z') return true;
    if ((cp >= 0x00DF && cp <= 0x00F6) || (cp >= 0x00F8 && cp <= 0x00FF)) return true;
    if (cp >= 0x03B1 && cp <= 0x03CB) return true; // Greek lower
    if (cp >= 0x0430 && cp <= 0x044F) return true; // Cyrillic lower
    return false;
}

bool is_cp_other_letter(uint32_t cp) {
    if (cp < 0x80) return false;
    if (is_cp_ws(cp) || is_cp_digit(cp) || is_cp_upper(cp) || is_cp_lower(cp)) return false;
    // Latin Extended, Greek/Cyrillic ext, Hebrew/Arabic/Indic/CJK/Hangul/Kana letters & combining marks
    if ((cp >= 0x0100 && cp <= 0x02AF) || (cp >= 0x0300 && cp <= 0x036F) ||
        (cp >= 0x0590 && cp <= 0x1FFF) || (cp >= 0x3040 && cp <= 0x9FFF) ||
        (cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0xF900 && cp <= 0xFAFF)) return true;
    return false;
}

bool is_cp_letter(uint32_t cp) {
    return is_cp_upper(cp) || is_cp_lower(cp) || is_cp_other_letter(cp);
}

// Match o200k / Llama-3 English contraction suffix (?i:'s|'t|'re|'ve|'m|'ll|'d)
size_t match_contraction(std::string_view s, size_t pos) {
    if (pos + 2 > s.size() || s[pos] != '\'') return 0;
    auto lo = [](char c) -> char { return (char) std::tolower((unsigned char) c); };
    const char c1 = lo(s[pos + 1]);
    if (pos + 3 <= s.size()) {
        const char c2 = lo(s[pos + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    return 0;
}

// Exact OpenAI gpt-4o / o200k_base / o200k_harmony pre-tokenizer matching llama.cpp GPT4O:
//   1) [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   2) [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
//   3) \p{N}{1,3}
//   4)  ?[^\s\p{L}\p{N}]+[\r\n/]*
//   5) \s*[\r\n]+
//   6) \s+(?!\S)
//   7) \s+
std::vector<std::string> pretokenize_gpt4o(std::string_view s) {
    std::vector<std::string> out;
    size_t i = 0;
    const size_t n = s.size();

    auto peek_at = [&](size_t pos, size_t & next_pos) -> uint32_t {
        next_pos = pos;
        return utf8_next_cp(s, next_pos);
    };

    while (i < n) {
        size_t i1 = i;
        uint32_t c0 = utf8_next_cp(s, i1);

        // Branches 1 & 2: [^\r\n\p{L}\p{N}]? followed by letter sequence
        {
            size_t wstart = i;
            bool ok_word = false;
            if (is_cp_letter(c0)) {
                wstart = i;
                ok_word = true;
            } else if (c0 != '\r' && c0 != '\n' && !is_cp_digit(c0) && i1 < n) {
                size_t i2 = i1;
                uint32_t c1 = utf8_next_cp(s, i2);
                if (is_cp_letter(c1)) {
                    wstart = i1;
                    ok_word = true;
                }
            }
            if (ok_word) {
                // Collect contiguous letters and distinguish Upper vs Lower/Other for exact B1|B2 split.
                // B1: [Upper|Other]* [Lower|Other]+
                // B2: [Upper|Other]+ [Lower|Other]*
                size_t p = wstart;
                size_t n_up = 0, n_lo = 0;
                // Greedy scan of [Upper|Other]* followed by [Lower|Other]+
                // If an Upper follows a Lower, the word stops there (camelCase / PascalCase split).
                while (p < n) {
                    size_t pn = p;
                    uint32_t cp = peek_at(p, pn);
                    if (is_cp_upper(cp)) {
                        if (n_lo > 0) break; // new Upper starts next token after Lower run
                        n_up++;
                        p = pn;
                    } else if (is_cp_lower(cp) || is_cp_other_letter(cp)) {
                        n_lo++;
                        p = pn;
                    } else {
                        break;
                    }
                }
                if (n_up > 0 || n_lo > 0) {
                    p += match_contraction(s, p);
                    out.emplace_back(s.substr(i, p - i));
                    i = p;
                    continue;
                }
            }
        }

        // Branch 3: \p{N}{1,3}
        if (is_cp_digit(c0)) {
            size_t p = i1;
            int cnt = 1;
            while (p < n && cnt < 3) {
                size_t pn = p;
                uint32_t cp = peek_at(p, pn);
                if (!is_cp_digit(cp)) break;
                p = pn;
                cnt++;
            }
            out.emplace_back(s.substr(i, p - i));
            i = p;
            continue;
        }

        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        {
            size_t p = i;
            bool has_punct = false;
            if (c0 == ' ' && i1 < n) {
                size_t i2 = i1;
                uint32_t c1 = peek_at(i1, i2);
                if (!is_cp_ws(c1) && !is_cp_letter(c1) && !is_cp_digit(c1)) {
                    p = i2;
                    has_punct = true;
                }
            } else if (!is_cp_ws(c0) && !is_cp_letter(c0) && !is_cp_digit(c0)) {
                p = i1;
                has_punct = true;
            }
            if (has_punct) {
                while (p < n) {
                    size_t pn = p;
                    uint32_t cp = peek_at(p, pn);
                    if (is_cp_ws(cp) || is_cp_letter(cp) || is_cp_digit(cp)) break;
                    p = pn;
                }
                while (p < n && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) p++;
                out.emplace_back(s.substr(i, p - i));
                i = p;
                continue;
            }
        }

        // Branches 5, 6, 7: whitespace (\s*[\r\n]+ | \s+(?!\S) | \s+)
        if (is_cp_ws(c0)) {
            // Scan maximal whitespace run, recording last \r/\n position for Branch 5
            size_t p = i;
            size_t last_nl_end = std::string::npos;
            size_t prev_p = i;
            while (p < n) {
                size_t pn = p;
                uint32_t cp = peek_at(p, pn);
                if (!is_cp_ws(cp)) break;
                if (cp == '\r' || cp == '\n') last_nl_end = pn;
                prev_p = p;
                p = pn;
            }
            if (last_nl_end != std::string::npos) {
                // Branch 5: \s*[\r\n]+
                out.emplace_back(s.substr(i, last_nl_end - i));
                i = last_nl_end;
            } else if (p < n && prev_p > i) {
                // Branch 6: \s+(?!\S) — leave final whitespace char for next token's leading space
                out.emplace_back(s.substr(i, prev_p - i));
                i = prev_p;
            } else {
                // Branch 7: \s+ (single space or trailing whitespace at EOF)
                out.emplace_back(s.substr(i, p - i));
                i = p;
            }
            continue;
        }

        // Defensive fallback
        out.emplace_back(s.substr(i, i1 - i));
        i = i1;
    }
    return out;
}

// Tekken / Pixtral pre-tokenizer matching llama.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN:
// identical to gpt-4o except NO English contraction suffix and single-digit \p{N}.
std::vector<std::string> pretokenize_tekken(std::string_view s) {
    std::vector<std::string> out;
    size_t i = 0;
    const size_t n = s.size();
    auto peek_at = [&](size_t pos, size_t & next_pos) -> uint32_t {
        next_pos = pos;
        return utf8_next_cp(s, next_pos);
    };

    while (i < n) {
        size_t i1 = i;
        uint32_t c0 = utf8_next_cp(s, i1);

        // Branches 1 & 2: [^\r\n\p{L}\p{N}]? followed by Upper/Lower word run (no contractions)
        {
            size_t wstart = i;
            bool ok_word = false;
            if (is_cp_letter(c0)) {
                wstart = i;
                ok_word = true;
            } else if (c0 != '\r' && c0 != '\n' && !is_cp_digit(c0) && i1 < n) {
                size_t i2 = i1;
                uint32_t c1 = utf8_next_cp(s, i2);
                if (is_cp_letter(c1)) {
                    wstart = i1;
                    ok_word = true;
                }
            }
            if (ok_word) {
                size_t p = wstart;
                size_t n_up = 0, n_lo = 0;
                while (p < n) {
                    size_t pn = p;
                    uint32_t cp = peek_at(p, pn);
                    if (is_cp_upper(cp)) {
                        if (n_lo > 0) break;
                        n_up++;
                        p = pn;
                    } else if (is_cp_lower(cp) || is_cp_other_letter(cp)) {
                        n_lo++;
                        p = pn;
                    } else {
                        break;
                    }
                }
                if (n_up > 0 || n_lo > 0) {
                    out.emplace_back(s.substr(i, p - i));
                    i = p;
                    continue;
                }
            }
        }

        // Branch 3: single digit \p{N}
        if (is_cp_digit(c0)) {
            out.emplace_back(s.substr(i, i1 - i));
            i = i1;
            continue;
        }

        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        {
            size_t p = i;
            bool has_punct = false;
            if (c0 == ' ' && i1 < n) {
                size_t i2 = i1;
                uint32_t c1 = peek_at(i1, i2);
                if (!is_cp_ws(c1) && !is_cp_letter(c1) && !is_cp_digit(c1)) {
                    p = i2;
                    has_punct = true;
                }
            } else if (!is_cp_ws(c0) && !is_cp_letter(c0) && !is_cp_digit(c0)) {
                p = i1;
                has_punct = true;
            }
            if (has_punct) {
                while (p < n) {
                    size_t pn = p;
                    uint32_t cp = peek_at(p, pn);
                    if (is_cp_ws(cp) || is_cp_letter(cp) || is_cp_digit(cp)) break;
                    p = pn;
                }
                while (p < n && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) p++;
                out.emplace_back(s.substr(i, p - i));
                i = p;
                continue;
            }
        }

        // Branches 5, 6, 7: whitespace (\s*[\r\n]+ | \s+(?!\S) | \s+)
        if (is_cp_ws(c0)) {
            size_t p = i, prev_p = i;
            size_t last_nl_end = std::string::npos;
            while (p < n) {
                size_t pn = p;
                uint32_t cp = peek_at(p, pn);
                if (!is_cp_ws(cp)) break;
                if (cp == '\r' || cp == '\n') last_nl_end = pn;
                prev_p = p;
                p = pn;
            }
            if (last_nl_end != std::string::npos) {
                out.emplace_back(s.substr(i, last_nl_end - i));
                i = last_nl_end;
            } else if (p < n && prev_p > i) {
                out.emplace_back(s.substr(i, prev_p - i));
                i = prev_p;
            } else {
                out.emplace_back(s.substr(i, p - i));
                i = p;
            }
            continue;
        }

        out.emplace_back(s.substr(i, i1 - i));
        i = i1;
    }
    return out;
}

// Llama-3 / Qwen2 style contraction-aware pre-tokenizer (max_digits=3 for Llama-3, 1 for Qwen2/Qwen3-MoE).
std::vector<std::string> pretokenize_llama3(std::string_view s, int max_digits = 3) {
    std::vector<std::string> out;
    size_t i = 0;
    const size_t n = s.size();
    auto peek_at = [&](size_t pos, size_t & next_pos) -> uint32_t {
        next_pos = pos;
        return utf8_next_cp(s, next_pos);
    };

    while (i < n) {
        // Branch 1: Contractions (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (size_t clen = match_contraction(s, i); clen > 0) {
            out.emplace_back(s.substr(i, clen));
            i += clen;
            continue;
        }
        size_t i1 = i;
        uint32_t c0 = utf8_next_cp(s, i1);

        // Branch 2: [^\r\n\p{L}\p{N}]?\p{L}+
        {
            size_t wstart = i;
            bool ok = false;
            if (is_cp_letter(c0)) { ok = true; }
            else if (c0 != '\r' && c0 != '\n' && !is_cp_digit(c0) && i1 < n) {
                size_t i2 = i1;
                if (is_cp_letter(peek_at(i1, i2))) { wstart = i1; ok = true; }
            }
            if (ok) {
                size_t p = wstart;
                while (p < n) {
                    size_t pn = p;
                    if (!is_cp_letter(peek_at(p, pn))) break;
                    p = pn;
                }
                out.emplace_back(s.substr(i, p - i));
                i = p;
                continue;
            }
        }

        // Branch 3: \p{N}{1,max_digits} (3 for Llama-3, 1 for Qwen2/Qwen3-MoE)
        if (is_cp_digit(c0)) {
            size_t p = i1;
            int cnt = 1;
            while (p < n && cnt < max_digits) {
                size_t pn = p;
                if (!is_cp_digit(peek_at(p, pn))) break;
                p = pn;
                cnt++;
            }
            out.emplace_back(s.substr(i, p - i));
            i = p;
            continue;
        }

        // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
        {
            size_t p = i;
            bool has_punct = false;
            if (c0 == ' ' && i1 < n) {
                size_t i2 = i1;
                uint32_t c1 = peek_at(i1, i2);
                if (!is_cp_ws(c1) && !is_cp_letter(c1) && !is_cp_digit(c1)) {
                    p = i2; has_punct = true;
                }
            } else if (!is_cp_ws(c0) && !is_cp_letter(c0) && !is_cp_digit(c0)) {
                p = i1; has_punct = true;
            }
            if (has_punct) {
                while (p < n) {
                    size_t pn = p;
                    uint32_t cp = peek_at(p, pn);
                    if (is_cp_ws(cp) || is_cp_letter(cp) || is_cp_digit(cp)) break;
                    p = pn;
                }
                while (p < n && (s[p] == '\r' || s[p] == '\n')) p++;
                out.emplace_back(s.substr(i, p - i));
                i = p;
                continue;
            }
        }

        // Branches 5-7: whitespace
        if (is_cp_ws(c0)) {
            size_t p = i, prev_p = i;
            size_t last_nl_end = std::string::npos;
            while (p < n) {
                size_t pn = p;
                uint32_t cp = peek_at(p, pn);
                if (!is_cp_ws(cp)) break;
                if (cp == '\r' || cp == '\n') last_nl_end = pn;
                prev_p = p;
                p = pn;
            }
            if (last_nl_end != std::string::npos) {
                out.emplace_back(s.substr(i, last_nl_end - i));
                i = last_nl_end;
            } else if (p < n && prev_p > i) {
                out.emplace_back(s.substr(i, prev_p - i));
                i = prev_p;
            } else {
                out.emplace_back(s.substr(i, p - i));
                i = p;
            }
            continue;
        }

        out.emplace_back(s.substr(i, i1 - i));
        i = i1;
    }
    return out;
}

// Fast O(N log N) linked-list + min-heap BPE merge engine (exact lowest-rank, leftmost tie-break).
void run_bpe_merges(std::vector<std::string> & symbols,
                    const std::unordered_map<std::string, int> & merge_rank) {
    const size_t m = symbols.size();
    if (m <= 1 || merge_rank.empty()) return;

    std::vector<int> prev(m), next(m);
    std::vector<uint8_t> alive(m, 1);
    std::vector<uint32_t> ver(m, 0);
    for (size_t i = 0; i < m; i++) {
        prev[i] = (int) i - 1;
        next[i] = (i + 1 < m) ? (int)(i + 1) : -1;
    }

    struct Cand {
        int rank;
        int left;
        int right;
        uint32_t lver;
        uint32_t rver;
        bool operator>(const Cand & o) const {
            if (rank != o.rank) return rank > o.rank;
            return left > o.left;
        }
    };
    std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;

    std::string key;
    auto push_pair = [&](int l, int r) {
        if (l < 0 || r < 0) return;
        key.clear();
        key.reserve(symbols[(size_t) l].size() + 1 + symbols[(size_t) r].size());
        key.append(symbols[(size_t) l]);
        key.push_back(' ');
        key.append(symbols[(size_t) r]);
        auto it = merge_rank.find(key);
        if (it != merge_rank.end()) {
            pq.push(Cand{ it->second, l, r, ver[(size_t) l], ver[(size_t) r] });
        }
    };

    for (size_t i = 0; i + 1 < m; i++) push_pair((int) i, (int)(i + 1));

    while (!pq.empty()) {
        Cand c = pq.top();
        pq.pop();
        if (!alive[(size_t) c.left] || !alive[(size_t) c.right]) continue;
        if (next[(size_t) c.left] != c.right) continue;
        if (ver[(size_t) c.left] != c.lver || ver[(size_t) c.right] != c.rver) continue;

        symbols[(size_t) c.left].append(symbols[(size_t) c.right]);
        ver[(size_t) c.left]++;
        alive[(size_t) c.right] = 0;
        const int nr = next[(size_t) c.right];
        next[(size_t) c.left] = nr;
        if (nr >= 0) prev[(size_t) nr] = c.left;

        push_pair(prev[(size_t) c.left], c.left);
        push_pair(c.left, nr);
    }

    std::vector<std::string> compacted;
    compacted.reserve(m);
    for (int cur = 0; cur >= 0; cur = next[(size_t) cur]) {
        if (alive[(size_t) cur]) compacted.push_back(std::move(symbols[(size_t) cur]));
    }
    symbols = std::move(compacted);
}

std::string current_date_ymd() {
    std::time_t now = std::time(nullptr);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &now);
#else
    localtime_r(&now, &tm_buf);
#endif
    char buf[32];
    if (std::strftime(buf, sizeof(buf), "%Y-%m-%d", &tm_buf) > 0) return std::string(buf);
    return "2026-01-01";
}

} // namespace

bool Tokenizer::load_from_gguf(struct gguf_context * ctx) {
    auto find = [&](const char * k) { return gguf_find_key(ctx, k); };

    if (find("tokenizer.ggml.tokens") < 0 && find("tokenizer.ggml.model") < 0) return false;

    id_to_token_.clear();
    token_to_id_.clear();
    merge_rank_.clear();
    special_tokens_.clear();
    meta_.stop_ids.clear();

    int64_t id_tok = find("tokenizer.ggml.tokens");
    if (id_tok >= 0) {
        uint32_t n = gguf_get_arr_n(ctx, id_tok);
        id_to_token_.resize(n);
        token_to_id_.reserve((size_t) n + 64);
        for (uint32_t i = 0; i < n; i++) {
            const char * s = gguf_get_arr_str(ctx, id_tok, i);
            std::string t = s ? s : "";
            id_to_token_[i] = t;
            token_to_id_.emplace(t, (int32_t) i);
            if (!meta_.has_byte_space_marker && t.find(GPT2_SPACE) != std::string::npos && t.size() > 2)
                meta_.has_byte_space_marker = true;
            if (!meta_.has_sp_space_marker && t.find(SP_SPACE) != std::string::npos && t.size() > 3)
                meta_.has_sp_space_marker = true;
        }
    }

    // Collect atomic special/control tokens (GGUF token_type 3=CONTROL, 4=USER_DEFINED + known tags)
    {
        std::unordered_map<std::string, bool> seen_spec;
        auto add_spec = [&](const std::string & t) {
            if (t.size() < 2) return;
            auto it = token_to_id_.find(t);
            if (it == token_to_id_.end()) return;
            if (seen_spec.emplace(t, true).second) special_tokens_.emplace_back(t, it->second);
        };
        int64_t id_tt = find("tokenizer.ggml.token_type");
        if (id_tt >= 0 && gguf_get_arr_type(ctx, id_tt) == GGUF_TYPE_INT32) {
            const uint32_t nt = std::min<uint32_t>(gguf_get_arr_n(ctx, id_tt), (uint32_t) id_to_token_.size());
            const int32_t * tt = (const int32_t *) gguf_get_arr_data(ctx, id_tt);
            for (uint32_t i = 0; i < nt; i++) {
                if (tt[i] == 3 || tt[i] == 4) add_spec(id_to_token_[i]);
            }
        }
        static const char * kKnownSpecials[] = {
            "<|start|>", "<|message|>", "<|channel|>", "<|end|>", "<|return|>",
            "<|call|>", "<|constrain|>", "<|endoftext|>",
            "<|im_start|>", "<|im_end|>", "<think>", "</think>",
            "<|begin_of_text|>", "<|end_of_text|>", "<|eot_id|>", "<|eot|>", "<|eom|>",
            "<|start_header_id|>", "<|end_header_id|>", "<|header_start|>", "<|header_end|>",
            "<|user|>", "<|assistant|>", "<|system|>", "<|observation|>", "[gMASK]", "<sop>",
            "<bos>", "<eos>", "<|turn>", "<turn|>", "<|channel>", "<channel|>",
            "<|think|>", "<|thought|>", "[THINK]", "[/THINK]", "<thought>", "</thought>",
            "<end_of_turn>", "<start_of_turn>",
            "<s>", "</s>", "[INST]", "[/INST]",
            "<\xEF\xBD\x9C" "begin\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>",
            "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"
        };
        for (const char * ks : kKnownSpecials) add_spec(ks);
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto & a, const auto & b) { return a.first.size() > b.first.size(); });
    }

    int64_t id_model = find("tokenizer.ggml.model");
    if (id_model >= 0 && gguf_get_kv_type(ctx, id_model) == GGUF_TYPE_STRING) {
        const char * m = gguf_get_val_str(ctx, id_model);
        meta_.model = m ? m : "bpe";
    }

    int64_t id_pre = find("tokenizer.ggml.pre");
    if (id_pre >= 0 && gguf_get_kv_type(ctx, id_pre) == GGUF_TYPE_STRING) {
        const char * p = gguf_get_val_str(ctx, id_pre);
        meta_.pre = p ? p : "";
    }

    auto get_i32 = [&](const char * k, int32_t d) -> int32_t {
        int64_t id = find(k);
        if (id < 0) return d;
        switch (gguf_get_kv_type(ctx, id)) {
            case GGUF_TYPE_INT32:  return (int32_t) gguf_get_val_i32(ctx, id);
            case GGUF_TYPE_UINT32: return (int32_t) gguf_get_val_u32(ctx, id);
            case GGUF_TYPE_INT64:  return (int32_t) gguf_get_val_i64(ctx, id);
            case GGUF_TYPE_UINT64: return (int32_t) gguf_get_val_u64(ctx, id);
            default:               return d;
        }
    };
    int64_t id_addb = find("tokenizer.ggml.add_bos_token");
    meta_.add_bos = id_addb >= 0 && gguf_get_kv_type(ctx, id_addb) == GGUF_TYPE_BOOL
                 && gguf_get_val_bool(ctx, id_addb);
    int64_t id_addsp = find("tokenizer.ggml.add_space_prefix");
    meta_.add_space_prefix = id_addsp >= 0 && gguf_get_kv_type(ctx, id_addsp) == GGUF_TYPE_BOOL
                          && gguf_get_val_bool(ctx, id_addsp);
    meta_.bos_id = get_i32("tokenizer.ggml.bos_token_id", 1);
    meta_.eos_id = get_i32("tokenizer.ggml.eos_token_id", 2);
    meta_.unk_id = get_i32("tokenizer.ggml.unknown_token_id", 0);

    {
        int64_t id_arch = find("ext_loop.base_arch");
        if (id_arch < 0) id_arch = find("ext_loop.arch");
        if (id_arch < 0) id_arch = find("general.architecture");
        if (id_arch >= 0 && gguf_get_kv_type(ctx, id_arch) == GGUF_TYPE_STRING) {
            const char * a = gguf_get_val_str(ctx, id_arch);
            if (a && *a) meta_.arch = a;
        }
    }

    int64_t id_ct = find("tokenizer.chat_template");
    if (id_ct >= 0 && gguf_get_kv_type(ctx, id_ct) == GGUF_TYPE_STRING) {
        const char * ct = gguf_get_val_str(ctx, id_ct);
        if (ct && *ct) meta_.chat_template = ct;
    }

    // Populate multi-EOS stop token list AFTER reading arch & chat_template.
    // Note: on gpt-oss (Harmony format), <|end|> terminates a single channel (e.g. analysis -> final),
    // whereas <|return|> terminates the assistant turn. Only stop on <|end|> for non-Harmony models.
    {
        auto add_stop = [&](int32_t id) {
            if (id < 0 || (size_t) id >= id_to_token_.size()) return;
            if (std::find(meta_.stop_ids.begin(), meta_.stop_ids.end(), id) == meta_.stop_ids.end())
                meta_.stop_ids.push_back(id);
        };
        if (meta_.eos_id > 0) add_stop(meta_.eos_id);
        const bool is_harmony = (meta_.arch == "gpt-oss" || meta_.arch == "gpt_oss" ||
                                 meta_.chat_template.find("<|channel|>") != std::string::npos);
        const bool is_gemma4  = (meta_.arch == "gemma4" || meta_.model == "gemma4");
        static const char * kStopToks[] = {
            "<|return|>", "<|call|>", "<|endoftext|>", "<|im_end|>", "<|eot_id|>", "<|eot|>",
            "<|end_of_text|>", "<|user|>", "<|observation|>",
            "<turn|>", "<end_of_turn>", "<eos>",
            "<\xEF\xBD\x9C" "end\xE2\x96\x81" "of\xE2\x96\x81" "sentence\xEF\xBD\x9C>"
        };
        for (const char * st : kStopToks) {
            auto it = token_to_id_.find(st);
            if (it != token_to_id_.end()) add_stop(it->second);
        }
        if (!is_gemma4) {
            auto it = token_to_id_.find("</s>");
            if (it != token_to_id_.end()) add_stop(it->second);
        }
        if (!is_harmony) {
            auto it = token_to_id_.find("<|end|>");
            if (it != token_to_id_.end()) add_stop(it->second);
        }
    }

    int64_t id_merges = find("tokenizer.ggml.merges");
    if (id_merges >= 0) {
        uint32_t n = gguf_get_arr_n(ctx, id_merges);
        merge_rank_.reserve(n);
        for (uint32_t i = 0; i < n; i++) {
            const char * s = gguf_get_arr_str(ctx, id_merges, i);
            if (!s) continue;
            merge_rank_.emplace(std::string(s), (int) i);
        }
    }
    return true;
}

bool Tokenizer::is_stop_token(int32_t id) const {
    return std::find(meta_.stop_ids.begin(), meta_.stop_ids.end(), id) != meta_.stop_ids.end();
}

void Tokenizer::encode_bpe(const std::string & text, std::vector<int32_t> & out) const {
    if (special_tokens_.empty()) {
        encode_span(text, out);
        return;
    }
    // Split around atomic special tokens so <|start|>, <|channel|>, <|turn>, etc.
    // are never fragmented into subwords by pre-tokenization.
    size_t pos = 0;
    const size_t n = text.size();
    while (pos < n) {
        size_t best_pos = std::string::npos;
        size_t best_len = 0;
        int32_t best_id = -1;
        for (const auto & st : special_tokens_) {
            size_t found = text.find(st.first, pos);
            if (found != std::string::npos) {
                if (found < best_pos || (found == best_pos && st.first.size() > best_len)) {
                    best_pos = found;
                    best_len = st.first.size();
                    best_id  = st.second;
                }
            }
        }
        if (best_pos == std::string::npos) {
            encode_span(text.substr(pos), out);
            break;
        }
        if (best_pos > pos) encode_span(text.substr(pos, best_pos - pos), out);
        out.push_back(best_id);
        pos = best_pos + best_len;
    }
}

void Tokenizer::encode_span(const std::string & text, std::vector<int32_t> & out) const {
    if (text.empty()) return;

    const bool use_sp_bpe = (meta_.model == "gemma4") ||
                            (meta_.has_sp_space_marker && !meta_.has_byte_space_marker);

    if (use_sp_bpe) {
        // SentencePiece BPE (e.g. Gemma 4): replace ' ' -> '▁' across the whole span (NO pre-split
        // on spaces or newlines!) so multi-space indentation ('▁▁▁▁', '▁▁▁▁▁▁▁▁') and newline runs
        // ('\n\n\n') merge identically to llama.cpp via O(N log N) min-heap BPE.
        std::string sp = text;
        replace_all(sp, " ", SP_SPACE);

        std::vector<std::string> symbols;
        symbols.reserve(sp.size());
        size_t i = 0;
        while (i < sp.size()) {
            unsigned char c = (unsigned char) sp[i];
            size_t len = utf8_char_len(c);
            if (i + len > sp.size()) len = 1;
            std::string sym = sp.substr(i, len);
            if (token_to_id_.find(sym) != token_to_id_.end()) {
                symbols.push_back(std::move(sym));
            } else {
                for (size_t b = 0; b < len; b++) {
                    unsigned char bc = (unsigned char) sp[i + b];
                    char hex[8];
                    std::snprintf(hex, sizeof(hex), "<0x%02X>", bc);
                    auto it = token_to_id_.find(hex);
                    if (it != token_to_id_.end()) symbols.emplace_back(hex);
                    else                          symbols.emplace_back(1, (char) bc);
                }
            }
            i += len;
        }
        run_bpe_merges(symbols, merge_rank_);
        for (const auto & sym : symbols) {
            auto it = token_to_id_.find(sym);
            if (it != token_to_id_.end()) out.push_back(it->second);
            else if (meta_.unk_id > 0)    out.push_back(meta_.unk_id);
        }
        return;
    }

    const bool use_tekken = (meta_.pre == "tekken" || meta_.pre == "pixtral");
    const bool use_gpt4o  = (meta_.pre == "gpt-4o" || meta_.pre == "o200k" ||
                             meta_.arch == "gpt-oss" || meta_.arch == "gpt_oss");
    const bool use_qwen2  = (meta_.pre == "qwen2" || meta_.pre == "qwen3");
    std::vector<std::string> chunks = use_tekken ? pretokenize_tekken(text)
                                    : (use_gpt4o ? pretokenize_gpt4o(text)
                                                 : pretokenize_llama3(text, use_qwen2 ? 1 : 3));

    for (const auto & raw_chunk : chunks) {
        if (raw_chunk.empty()) continue;

        if (meta_.has_byte_space_marker) {
            std::string mapped = encode_byte_level_str(raw_chunk);
            if (auto it = token_to_id_.find(mapped); it != token_to_id_.end()) {
                out.push_back(it->second);
                continue;
            }
            const auto & b2u = byte_tables().b2u;
            std::vector<std::string> symbols;
            symbols.reserve(raw_chunk.size());
            for (unsigned char bc : raw_chunk) symbols.push_back(b2u[bc]);
            run_bpe_merges(symbols, merge_rank_);
            for (const auto & sym : symbols) {
                auto it = token_to_id_.find(sym);
                if (it != token_to_id_.end()) out.push_back(it->second);
                else if (meta_.unk_id > 0)    out.push_back(meta_.unk_id);
            }
            continue;
        }

        // Generic UTF-8 BPE fallback
        if (auto direct = token_to_id_.find(raw_chunk); direct != token_to_id_.end()) {
            out.push_back(direct->second);
            continue;
        }
        std::vector<std::string> symbols;
        size_t i = 0;
        while (i < raw_chunk.size()) {
            unsigned char c = (unsigned char) raw_chunk[i];
            size_t len = utf8_char_len(c);
            if (i + len > raw_chunk.size()) len = 1;
            std::string sym = raw_chunk.substr(i, len);
            if (token_to_id_.find(sym) != token_to_id_.end()) {
                symbols.push_back(std::move(sym));
            } else {
                for (size_t b = 0; b < len; b++) {
                    unsigned char bc = (unsigned char) raw_chunk[i + b];
                    char hex[8];
                    std::snprintf(hex, sizeof(hex), "<0x%02X>", bc);
                    auto it = token_to_id_.find(hex);
                    if (it != token_to_id_.end()) symbols.emplace_back(hex);
                    else                          symbols.emplace_back(1, (char) bc);
                }
            }
            i += len;
        }
        run_bpe_merges(symbols, merge_rank_);
        for (const auto & sym : symbols) {
            auto it = token_to_id_.find(sym);
            if (it != token_to_id_.end()) out.push_back(it->second);
            else if (meta_.unk_id > 0)    out.push_back(meta_.unk_id);
        }
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string & text, bool add_special) const {
    std::vector<int32_t> ids;
    if (add_special && meta_.add_bos) ids.push_back(meta_.bos_id);
    if (meta_.add_space_prefix && !text.empty() && text[0] != ' ') {
        encode_bpe(" " + text, ids);
    } else {
        encode_bpe(text, ids);
    }
    return ids;
}

std::string Tokenizer::decode(int32_t id) const {
    if (id < 0 || (size_t) id >= id_to_token_.size()) return "";
    std::string tok = id_to_token_[id];
    if (tok.size() == 6 && tok[0] == '<' && tok[1] == '0' && (tok[2] == 'x' || tok[2] == 'X') && tok[5] == '>') {
        unsigned int byte_val = 0;
        if (std::sscanf(tok.c_str(), "<0x%02X>", &byte_val) == 1 ||
            std::sscanf(tok.c_str(), "<0x%02x>", &byte_val) == 1) {
            return std::string(1, (char)(byte_val & 0xFFu));
        }
    }
    if (meta_.has_byte_space_marker) {
        return decode_byte_level_str(tok);
    }
    if (meta_.has_sp_space_marker) replace_all(tok, SP_SPACE, " ");
    return tok;
}

std::string Tokenizer::decode(const std::vector<int32_t> & ids) const {
    std::string out;
    for (int32_t id : ids) out += decode(id);
    return out;
}

std::string Tokenizer::apply_chat_template(const std::string & user_text, bool enable_thinking) const {
    return apply_chat_template(std::vector<ChatMessage>{ { "user", user_text } }, enable_thinking);
}

std::string Tokenizer::apply_chat_template(const std::vector<ChatMessage> & messages, bool enable_thinking) const {
    const std::string & ct = meta_.chat_template;
    const std::string & a  = meta_.arch;

    auto use_chatml = [&]() -> bool {
        return ct.find("<|im_start|>") != std::string::npos;
    };
    auto use_gemma4 = [&]() -> bool {
        return a == "gemma4" || meta_.model == "gemma4" || ct.find("<|turn>") != std::string::npos;
    };
    auto use_harmony = [&]() -> bool {
        return ct.find("<|channel|>") != std::string::npos || a == "gpt_oss" || a == "gpt-oss";
    };
    auto use_llama4 = [&]() -> bool {
        return ct.find("<|header_start|>") != std::string::npos || a == "llama4";
    };
    auto use_llama3 = [&]() -> bool {
        return ct.find("<|start_header_id|>") != std::string::npos;
    };
    auto use_glm4 = [&]() -> bool {
        return ct.find("[gMASK]") != std::string::npos || a.find("glm4") != std::string::npos;
    };
    auto use_phi3 = [&]() -> bool {
        return ct.find("<|user|>") != std::string::npos && ct.find("<|end|>") != std::string::npos;
    };
    auto use_mistral = [&]() -> bool {
        return ct.find("[INST]") != std::string::npos || a == "mistral" || a == "mixtral" || a == "llama";
    };
    auto use_deepseek = [&]() -> bool {
        return ct.find("User:") != std::string::npos || a.find("deepseek") != std::string::npos;
    };

    std::string out;
    if (use_gemma4()) {
        // Exact official Gemma 4 chat template:
        // - System turn injects `<|think|>\n` at the very top when enable_thinking=true.
        // - Past assistant/model turns render stripped final content only.
        // - Generation prompt opens `<|turn>model\n` (plus empty thought block when thinking disabled).
        size_t start_idx = 0;
        const bool has_sys = !messages.empty() &&
                             (messages[0].role == "system" || messages[0].role == "developer");
        if (enable_thinking || has_sys) {
            out += "<|turn>system\n";
            if (enable_thinking) out += "<|think|>\n";
            if (has_sys) {
                out += messages[0].content;
                start_idx = 1;
            }
            out += "<turn|>\n";
        }
        for (size_t i = start_idx; i < messages.size(); i++) {
            const auto & m = messages[i];
            if (m.role == "assistant" || m.role == "model") {
                out += "<|turn>model\n" + m.content + "<turn|>\n";
            } else {
                out += "<|turn>" + m.role + "\n" + m.content + "<turn|>\n";
            }
        }
        out += enable_thinking
             ? "<|turn>model\n"
             : "<|turn>model\n<|channel>thought\n<channel|>";
        return out;
    }
    if (use_harmony()) {
        // Exact Harmony system prompt from embedded gpt-oss tokenizer.chat_template.
        // When enable_thinking=false, use minimal effort and pre-close an empty analysis
        // channel so the model writes directly into the final answer channel (0 thought tokens).
        const std::string effort = enable_thinking ? "high" : "low";
        out += "<|start|>system<|message|>"
               "You are ChatGPT, a large language model trained by OpenAI.\n"
               "Knowledge cutoff: 2024-06\n"
               "Current date: " + current_date_ymd() + "\n\n"
               "Reasoning: " + effort + "\n\n"
               "# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>";
        std::string dev_msg;
        for (const auto & m : messages) {
            if ((m.role == "system" || m.role == "developer") && !m.content.empty()) {
                dev_msg = m.content;
                break;
            }
        }
        if (!dev_msg.empty()) {
            out += "<|start|>developer<|message|># Instructions\n\n" + dev_msg + "<|end|>";
        }
        for (const auto & m : messages) {
            if (m.role == "system" || m.role == "developer") continue;
            if (m.role == "assistant") {
                out += "<|start|>assistant<|channel|>final<|message|>" + m.content + "<|end|>";
            } else {
                out += "<|start|>" + m.role + "<|message|>" + m.content + "<|end|>";
            }
        }
        out += enable_thinking
             ? "<|start|>assistant"
             : "<|start|>assistant<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>";
        return out;
    }
    if (use_llama4()) {
        for (const auto & m : messages) {
            out += "<|header_start|>" + m.role + "<|header_end|>\n\n" + m.content + "<|eot|>";
        }
        out += "<|header_start|>assistant<|header_end|>\n\n";
        return out;
    }
    if (use_llama3()) {
        for (const auto & m : messages) {
            out += "<|start_header_id|>" + m.role + "<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
        }
        out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        return out;
    }
    if (use_glm4()) {
        out += "[gMASK]<sop>";
        for (const auto & m : messages) {
            out += "<|" + m.role + "|>\n" + m.content;
        }
        const bool has_think_tag = (ct.find("<think>") != std::string::npos);
        if (has_think_tag) {
            out += enable_thinking ? "<|assistant|>\n<think>\n" : "<|assistant|>\n<think></think>\n";
        } else {
            out += "<|assistant|>\n";
        }
        return out;
    }
    if (use_phi3()) {
        for (const auto & m : messages) {
            out += "<|" + m.role + "|>\n" + m.content + "<|end|>\n";
        }
        out += "<|assistant|>\n";
        return out;
    }
    if (use_chatml()) {
        const bool has_think_tag = (ct.find("<think>") != std::string::npos);
        const bool force_empty_sys = has_think_tag &&
            (ct.find("<|im_start|>system\\n") != std::string::npos ||
             ct.find("<|im_start|>system\n") != std::string::npos) &&
            (messages.empty() || messages[0].role != "system");
        if (force_empty_sys) {
            out += "<|im_start|>system\n<|im_end|>\n";
        }
        for (const auto & m : messages) {
            out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
        if (has_think_tag) {
            if (enable_thinking) {
                const bool nl_after = (ct.find("assistant\\n<think>\\n") != std::string::npos ||
                                       ct.find("assistant\n<think>\n") != std::string::npos);
                out += nl_after ? "<|im_start|>assistant\n<think>\n"
                                : "<|im_start|>assistant\n<think>";
            } else {
                out += "<|im_start|>assistant\n<think>\n</think>\n\n";
            }
        } else {
            out += "<|im_start|>assistant\n";
        }
        return out;
    }
    if (use_mistral()) {
        for (const auto & m : messages) {
            if (m.role == "assistant") out += m.content + "</s>";
            else                       out += "[INST] " + m.content + " [/INST]";
        }
        return out;
    }
    if (use_deepseek()) {
        out += "<｜begin▁of▁sentence｜>";
        for (const auto & m : messages) {
            if (m.role == "user")      out += "\n\nUser: " + m.content;
            else if (m.role == "assistant") out += "\n\nAssistant: " + m.content;
            else                       out += m.content;
        }
        out += "\n\nAssistant:";
        return out;
    }
    // ChatML default (Qwen2/3-MoE, OLMoE-style exports).
    for (const auto & m : messages) {
        out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
    }
    out += "<|im_start|>assistant\n";
    return out;
}

} // namespace ext_loop
