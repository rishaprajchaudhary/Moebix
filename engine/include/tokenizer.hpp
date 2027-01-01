// Copyright (c) 2027 Rishap Raj Chaudhary
// SPDX-License-Identifier: MIT
// tokenizer.hpp — zero-dependency BPE tokenizer driven by GGUF tokenizer.ggml.*
// metadata + embedded tokenizer.chat_template support.
#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

#include "gguf.h"

namespace ext_loop {

struct TokenizerMeta {
    std::string model = "bpe";        // bpe | sentencepiece | gpt2 | gemma4 | unknown
    std::string pre;                  // tokenizer.ggml.pre (e.g. "gpt-4o", "llama-bpe", "qwen2")
    bool add_bos = false;
    bool add_space_prefix = false;
    int bos_id = 1;
    int eos_id = 2;
    int unk_id = 0;
    std::vector<int32_t> stop_ids;    // all stop/EOT token IDs (eos + <|return|>/<|end|>/<|im_end|>/<|eot_id|>)
    std::string arch = "generic";     // for family template fallback
    std::string chat_template;        // embedded tokenizer.chat_template from GGUF
    bool has_byte_space_marker = false; // vocab uses 'Ġ' (U+0120) GPT-2 byte-level space
    bool has_sp_space_marker   = false; // vocab uses '▁' (U+2581) SentencePiece space
};

struct ChatMessage {
    std::string role;    // "system" | "user" | "assistant"
    std::string content;
};

class Tokenizer {
public:
    bool load_from_gguf(struct gguf_context * ctx);

    std::vector<int32_t> encode(const std::string & text, bool add_special = true) const;
    std::string decode(int32_t id) const;
    std::string decode(const std::vector<int32_t> & ids) const;

    // Wrap a single user prompt or multi-turn message list in the model's chat template.
    std::string apply_chat_template(const std::string & user_text, bool enable_thinking = false) const;
    std::string apply_chat_template(const std::vector<ChatMessage> & messages, bool enable_thinking = false) const;

    int vocab_size() const { return (int) token_to_id_.size(); }
    bool is_stop_token(int32_t id) const;
    TokenizerMeta & meta() { return meta_; }
    const TokenizerMeta & meta() const { return meta_; }

private:
    TokenizerMeta meta_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int> merge_rank_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // atomic control/special tokens, longest-first

    void encode_span(const std::string & text, std::vector<int32_t> & out) const;
    void encode_bpe(const std::string & text, std::vector<int32_t> & out) const;
};

} // namespace ext_loop
