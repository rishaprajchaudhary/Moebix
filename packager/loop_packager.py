#!/usr/bin/env python3
"""Stage-1 packager: any HuggingFace sparse-MoE checkpoint -> single external-loop GGUF.

Spec: spec_external_looped_moe_engine_md.md §3. Weights are copied byte-for-byte
(no retraining, no requantization beyond the optional F32/F16 storage choice,
no architecture changes). The external layer-looping schedule is embedded as
ext_loop.* metadata; the C++ engine (Stage 2) executes it at inference time.

Usage:
    python loop_packager.py <hf_model_dir> <out.gguf> [options]

Options:
    --start S        loop entry layer (default floor(0.33*L))
    --end E          loop exit layer   (default floor(0.67*L)-1)
    --repeats R      default loop passes written to metadata (default 4)
    --alpha A        feedback blend factor in [0.15, 0.40] (default 0.25)
    --ctx N          context length (default from config, clamped to 131072)
    --dtype {auto,f32,f16}   storage dtype (auto: keep F32, others -> F16)
    --add-bos {auto,true,false}
    --bos-id I / --eos-id I / --unk-id I
    --arch NAME      override general.architecture (chat-template family)

Tensor orientation contract (matches engine/src/looped_engine.cpp chk2/chk3):
  * rank-1 norms: raw bytes, dims as-is
  * rank-2 matrices: HF row-major [out, in] stored AS-IS with declared dims
    reversed -> {in, out}; ne[0] is the contracted dim (ggml_mul_mat order)
  * expert slabs: per-expert raw HF bytes concatenated on the slowest axis;
    gate/up = {E, ffn_e, n_exp}, down = {ffn_e, E, n_exp}
"""
import argparse
import json
import os
import struct
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError:
    sys.exit("[packager] numpy is required: pip install numpy (or use packager/.venv)")

# ---------------------------------------------------------------- GGUF writer
GGUF_VERSION = 3
ALIGN = 32
# gguf type codes (third_party/ggml/include/gguf.h)
T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR = range(10)
T_U64, T_I64, T_F64 = 10, 11, 12
# ggml tensor type codes
GT_F32, GT_F16 = 0, 1


class GgufWriter:
    def __init__(self):
        self.kvs = []      # (key, type_code, encoded_value_bytes)
        self.tensors = []  # (name, [dims], type_code, callable -> writes bytes)

    @staticmethod
    def _s(val: str) -> bytes:
        b = val.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def kv(self, key, code, payload: bytes):
        self.kvs.append((key, code, payload))

    def kv_str(self, k, v):   self.kv(k, T_STR, self._s(v))
    def kv_u32(self, k, v):   self.kv(k, T_U32, struct.pack("<I", int(v)))
    def kv_i32(self, k, v):   self.kv(k, T_I32, struct.pack("<i", int(v)))
    def kv_f32(self, k, v):   self.kv(k, T_F32, struct.pack("<f", float(v)))
    def kv_bool(self, k, v):  self.kv(k, T_BOOL, b"\x01" if v else b"\x00")

    def kv_arr_str(self, k, items):
        body = b"".join(self._s(x) for x in items)
        self.kv(k, T_ARR, struct.pack("<IQ", T_STR, len(items)) + body)

    def tensor(self, name, dims, tcode, writer_fn):
        """writer_fn(f) streams the tensor bytes to file object f."""
        self.tensors.append((name, list(dims), tcode, writer_fn))

    def _header_size(self):
        h = 4 + 4 + 8 + 8                      # magic, version, n_tensors, n_kv
        for k, code, payload in self.kvs:
            h += len(self._s(k)) + 4 + len(payload)   # key str + u32 type + value
        for name, dims, _t, _w in self.tensors:
            h += len(self._s(name)) + 4 + 8 * len(dims) + 4 + 8  # + type i32 + offset u64
        pad = (-h) % ALIGN
        return h + pad

    @staticmethod
    def _tsize(tcode):
        assert tcode in (GT_F32, GT_F16), "packager emits F32/F16 only"
        return 4 if tcode == GT_F32 else 2

    def finish(self, path):
        data_off = self._header_size()
        # offsets: sequential within the data section, each tensor padded to ALIGN
        offs, cum = [], 0
        for name, dims, tc, _w in self.tensors:
            n = 1
            for d in dims:
                n *= int(d)
            offs.append(cum)
            nbytes = n * self._tsize(tc)
            cum += (nbytes + ALIGN - 1) // ALIGN * ALIGN
        with open(path, "wb") as f:
            f.write(b"GGUF")
            f.write(struct.pack("<I", GGUF_VERSION))
            f.write(struct.pack("<Q", len(self.tensors)))
            f.write(struct.pack("<Q", len(self.kvs)))
            for k, code, payload in self.kvs:
                f.write(self._s(k)); f.write(struct.pack("<I", code)); f.write(payload)
            for (name, dims, tcode, _w), off in zip(self.tensors, offs):
                f.write(self._s(name))
                f.write(struct.pack("<I", len(dims)))
                for d in dims:
                    f.write(struct.pack("<q", int(d)))
                f.write(struct.pack("<i", tcode))
                f.write(struct.pack("<Q", off))
            f.write(b"\x00" * (data_off - f.tell()))
            assert f.tell() == data_off, "alignment bug"
            for (name, _dims, _t, w), off in zip(self.tensors, offs):
                pos = f.tell()
                expect = data_off + off
                assert pos == expect, f"tensor stream misaligned at {name}: {pos} != {expect}"
                n_before = f.tell()
                w(f)
                written = f.tell() - n_before
                pad = (-written) % ALIGN
                if pad:
                    f.write(b"\x00" * pad)


# ---------------------------------------------------------- safetensors reader
class StFile:
    def __init__(self, path):
        self.path = str(path)
        with open(self.path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(hlen).rstrip(b"\x00"))
        self.data_off = 8 + hlen

    def get(self, name):
        meta = self.header.get(name)
        if meta is None:
            return None
        with open(self.path, "rb") as f:
            f.seek(self.data_off + meta["data_offsets"][0])
            raw = f.read(meta["data_offsets"][1] - meta["data_offsets"][0])
        dt = {"F32": np.float32, "F16": np.float16, "BF16": None,  # bf16 handled below
              "F64": np.float64}[meta["dtype"]]
        if meta["dtype"] == "BF16":
            u = np.frombuffer(raw, dtype=np.uint16)
            arr = (u.astype(np.uint32) << 16).view(np.float32)
            return arr.reshape(meta["shape"])
        arr = np.frombuffer(raw, dtype=dt).reshape(meta["shape"])
        return arr


class StIndex:
    def __init__(self, model_dir):
        self.files = {}   # name -> (StFile, meta)
        for p in sorted(Path(model_dir).rglob("*.safetensors")):
            st = StFile(p)
            for name, meta in st.header.items():
                if name == "__metadata__":
                    continue
                self.files[name] = (st, meta)

    def has(self, name):  return name in self.files

    def get(self, name):
        st, _m = self.files[name]
        return st.get(name)


# ------------------------------------------------------------ dtype conversion
def emit_array(f, arr, out_dtype):
    """Convert + stream one numpy array to GGUF storage (F32 or F16)."""
    a = np.asarray(arr)
    if out_dtype == GT_F32:
        a.astype(np.float32, copy=False).tofile(f)
    else:
        a.astype(np.float16, copy=False).tofile(f)


def gguf_type_of(out_dtype):
    return GT_F32 if out_dtype == GT_F32 else GT_F16


# --------------------------------------------------------------- family detect
FAMILIES = {  # config model_type / architectures substring -> (base_arch, template arch)
    "gpt_oss":       ("gpt_oss",      "gpt_oss"),
    "mixtral":       ("mixtral",      "mistral"),
    "qwen2_moe":     ("qwen_moe",     "qwen2_moe"),
    "qwen3_moe":     ("qwen_moe",     "qwen3_moe"),
    "deepseek_v3":   ("deepseek_moe", "deepseek_v3"),
    "deepseek_v2":   ("deepseek_moe", "deepseek_v2"),
    "deepseek":      ("deepseek_moe", "deepseek"),
    "olmoe":         ("generic_moe",  "olmoe"),
}


def detect_family(cfg, idx):
    keys = [str(a).lower() for a in cfg.get("architectures", [])] + \
           [str(cfg.get("model_type", "")).lower()]
    for k in keys:
        for probe, val in FAMILIES.items():
            if probe in k:
                return val
    # tensor-key fallback
    sample = next(iter(idx.files), "")
    if "block_sparse_moe" in sample: return ("mixtral", "mistral")
    if "mlp.experts" in sample or "experts" in sample: return ("generic_moe", "olmoe")
    sys.exit("[packager] could not detect a supported MoE family from config.json/keys")


def layer_prefixes(idx, l):
    """Candidate HF prefixes for layer l (families vary)."""
    p = []
    if idx.has(f"model.layers.{l}.self_attn.q_proj.weight"):
        p.append(f"model.layers.{l}")
    elif idx.has(f"transformer.h.{l}"):  # olmo-ish alt naming handled below
        pass
    return p or [f"model.layers.{l}"]


def find_key(idx, l, *suffixes):
    for pre in layer_prefixes(idx, l):
        for s in suffixes:
            name = f"{pre}.{s}"
            if idx.has(name):
                return name
    return None


# --------------------------------------------------------------- tokenizer map
def parse_tokenizer(model_dir):
    tj_path = Path(model_dir) / "tokenizer.json"
    if not tj_path.exists():
        sys.exit("[packager] tokenizer.json not found in model dir")
    tj = json.loads(tj_path.read_text(encoding="utf-8"))
    model = tj.get("model", {})
    vocab = model.get("vocab", {})
    merges = model.get("merges", [])
    added = tj.get("added_tokens", []) or []
    if not vocab:
        sys.exit("[packager] tokenizer.json has no model.vocab (SentencePiece? unsupported in V1)")
    max_id = max((int(tid) for tid in vocab.values()), default=-1)
    for tok in added:
        if "id" in tok:
            max_id = max(max_id, int(tok["id"]))
    tokens = [""] * (max_id + 1)
    for tok, tid in vocab.items():
        tokens[int(tid)] = tok
    for tok in added:
        if "id" in tok and "content" in tok:
            tokens[int(tok["id"])] = tok["content"]
    return tj, tokens, merges


def guess_special_ids(tj, tokens, family):
    """bos/eos/unk detection: config-ish heuristics on special token strings."""
    ids = {}
    patterns = {
        "bos": ["<｜begin▁of▁sentence｜>", "<s>", "<｜begin▁of▁text｜>", "<|begin_of_text|>", "<｜reserved_0｜>"],
        "eos": ["<｜end▁of▁sentence｜>", "</s>", "<|endoftext|>", "<|eot_id|>", "<｜end▁of▁text｜>", "<|return|>", "<|end|>"],
    }
    for kind, pats in patterns.items():
        for pat in pats:
            if pat in tokens:
                ids[kind] = tokens.index(pat)
                break
    return ids


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("out_gguf")
    ap.add_argument("--start", type=int, default=None)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--ctx", type=int, default=None)
    ap.add_argument("--dtype", choices=["auto", "f32", "f16"], default="auto")
    ap.add_argument("--add-bos", dest="add_bos", choices=["auto", "true", "false"], default="auto")
    ap.add_argument("--bos-id", type=int, default=None)
    ap.add_argument("--eos-id", type=int, default=None)
    ap.add_argument("--unk-id", type=int, default=0)
    ap.add_argument("--arch", default=None, help="override general.architecture (template family)")
    args = ap.parse_args()

    model_dir = Path(args.model_dir)
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        sys.exit(f"[packager] config.json not found in {model_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    print(f"[packager] scanning safetensors in {model_dir} ...")
    idx = StIndex(model_dir)
    if not idx.files:
        sys.exit("[packager] no *.safetensors files found")
    base_arch, tmpl_arch = detect_family(cfg, idx)
    print(f"[packager] family: base={base_arch} template={tmpl_arch}, {len(idx.files)} tensors indexed")

    out_dtype = GT_F32 if args.dtype == "f32" else (GT_F16 if args.dtype == "f16" else None)

    L = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or
            cfg.get("num_layers") or 0)
    E_dim = int(cfg.get("hidden_size") or cfg.get("n_embd") or 0)
    n_head = int(cfg.get("num_attention_heads") or cfg.get("n_head") or 0)
    n_kv = int(cfg.get("num_key_value_heads") or cfg.get("num_kv_heads") or n_head)
    head_dim = int(cfg.get("head_dim") or (E_dim // max(n_head, 1)))
    rope_theta = float(cfg.get("rope_theta") or cfg.get("rotary_emb_base") or 10000.0)
    eps = float(cfg.get("rms_norm_eps") or cfg.get("layer_norm_epsilon") or 1e-5)
    ctx_len = args.ctx or int(cfg.get("max_position_embeddings") or 4096)
    ctx_len = min(ctx_len, 131072)
    tied = bool(cfg.get("tie_word_embeddings", False))

    # MoE metadata (scan a few layers; families differ in key names)
    n_expert = int(cfg.get("num_local_experts") or cfg.get("n_routed_experts") or
                   cfg.get("num_experts") or 0)
    k_used = int(cfg.get("num_experts_per_tok") or cfg.get("top_k") or
                 cfg.get("num_experts_selected") or 1)
    has_shared = False
    for probe_l in range(min(L, 4)):
        pre = layer_prefixes(idx, probe_l)[0]
        if idx.has(f"{pre}.mlp.shared_expert.gate_proj.weight") or \
           idx.has(f"{pre}.mlp.shared_experts.gate_proj.weight"):
            has_shared = True
    sliding_window = int(cfg.get("sliding_window") or 0)

    S = args.start if args.start is not None else max(0, int(0.33 * L))
    Eex = args.end if args.end is not None else max(S + 1, int(0.67 * L) - 1)
    if not (0 <= S <= Eex < L):
        sys.exit(f"[packager] invalid loop range start={S} end={Eex} for L={L}")
    if not (0.15 <= args.alpha <= 0.40):
        print(f"[packager] WARNING: alpha={args.alpha} outside spec band [0.15, 0.40]")

    # tokenizer
    tj, tokens, merges = parse_tokenizer(model_dir)
    n_vocab = len(tokens)
    specials = guess_special_ids(tj, tokens, base_arch)
    bos_id = args.bos_id if args.bos_id is not None else specials.get("bos", 1)
    eos_id = args.eos_id if args.eos_id is not None else specials.get("eos", 2)
    add_bos = {"auto": base_arch in ("gpt_oss", "qwen_moe", "deepseek_moe"),
               "true": True, "false": False}[args.add_bos]

    w = GgufWriter()
    arch_name = args.arch or tmpl_arch
    # ---- metadata (dual export: ext_loop.* + llama.cpp <arch>.* so GGUFs work in both) ----
    w.kv_str("general.name", cfg.get("_name_", model_dir.name))
    w.kv_str("general.architecture", arch_name)
    w.kv_u32("general.file_type", 0)  # storage types are per-tensor below
    w.kv_str("ext_loop.arch", base_arch)
    w.kv_str("ext_loop.base_arch", base_arch)
    w.kv_u32("ext_loop.n_layer", L);            w.kv_u32("ext_loop.block_count", L)
    w.kv_u32(f"{arch_name}.block_count", L)
    w.kv_u32("ext_loop.n_embd", E_dim);         w.kv_u32("ext_loop.embedding_length", E_dim)
    w.kv_u32(f"{arch_name}.embedding_length", E_dim)
    w.kv_u32("ext_loop.vocab_size", n_vocab)
    w.kv_u32(f"{arch_name}.vocab_size", n_vocab)
    w.kv_u32("ext_loop.n_head", n_head);        w.kv_u32("ext_loop.attention.head_count", n_head)
    w.kv_u32(f"{arch_name}.attention.head_count", n_head)
    w.kv_u32("ext_loop.n_head_kv", n_kv);       w.kv_u32("ext_loop.attention.head_count_kv", n_kv)
    w.kv_u32(f"{arch_name}.attention.head_count_kv", n_kv)
    w.kv_u32("ext_loop.head_dim", head_dim);    w.kv_u32("ext_loop.attention.key_length", head_dim)
    w.kv_u32(f"{arch_name}.attention.key_length", head_dim)
    w.kv_u32(f"{arch_name}.attention.value_length", head_dim)
    w.kv_u32("ext_loop.ctx_length", ctx_len)
    w.kv_u32(f"{arch_name}.context_length", ctx_len)
    w.kv_f32("ext_loop.rope.base", rope_theta); w.kv_f32("ext_loop.rope.freq_base", rope_theta)
    w.kv_f32(f"{arch_name}.rope.freq_base", rope_theta)
    scaling = cfg.get("rope_scaling") or {}
    w.kv_str("ext_loop.rope.scaling_type", str(scaling.get("type") or scaling.get("rope_type") or "none"))
    w.kv_f32("ext_loop.eps", eps)
    w.kv_f32(f"{arch_name}.attention.layer_norm_rms_epsilon", eps)
    has_qkv_bias = False; has_qk_norm = False
    for l in range(L):
        pre = layer_prefixes(idx, l)[0]
        if idx.has(f"{pre}.self_attn.q_proj.bias"): has_qkv_bias = True
        if idx.has(f"{pre}.self_attn.q_norm.weight") or idx.has(f"{pre}.self_attn.q_a_layernorm.weight"):
            has_qk_norm = True
    w.kv_bool("ext_loop.attn.has_qkv_bias", has_qkv_bias)
    w.kv_bool("ext_loop.has_qkv_bias", has_qkv_bias)
    w.kv_bool("ext_loop.attn.qk_norm", has_qk_norm)
    w.kv_bool("ext_loop.has_qk_norm", has_qk_norm)
    w.kv_bool("ext_loop.attn.fused_qkv", False)
    softcap = float(cfg.get("attn_logit_softcapping") or 0.0)
    w.kv_f32("ext_loop.attn.softcap", softcap)
    if softcap > 0.0:
        w.kv_f32(f"{arch_name}.attn_logit_softcapping", softcap)
    w.kv_u32("ext_loop.attn.sliding_window", sliding_window)
    w.kv_u32("ext_loop.attention.sliding_window", sliding_window)
    if sliding_window > 0:
        w.kv_u32(f"{arch_name}.attention.sliding_window", sliding_window)
    sw_pat = 2 if (sliding_window and base_arch == "gpt_oss") else (1 if sliding_window else 0)
    w.kv_u32("ext_loop.attention.sliding_window_pattern", sw_pat)
    # RoPE pairing mode: NEOX (2) for Qwen/OLMoE/GPT-OSS; NORMAL (0) otherwise.
    rope_mode = 2 if base_arch in ("qwen_moe", "gpt_oss") or "olmo" in arch_name.lower() else 0
    w.kv_u32("ext_loop.attn.rope_mode", rope_mode)
    w.kv_u32("ext_loop.moe.expert_count", n_expert)
    w.kv_u32("ext_loop.expert_count", n_expert)
    if n_expert > 0:
        w.kv_u32(f"{arch_name}.expert_count", n_expert)
    w.kv_u32("ext_loop.moe.expert_used_count", k_used)
    w.kv_u32("ext_loop.expert_used_count", k_used)
    if n_expert > 0:
        w.kv_u32(f"{arch_name}.expert_used_count", k_used)
    w.kv_bool("ext_loop.moe.has_shared_expert", has_shared)
    w.kv_bool("ext_loop.has_shared_expert", has_shared)
    w.kv_u32("ext_loop.loop.start_layer", S)
    w.kv_u32("ext_loop.loop.end_layer", Eex)
    w.kv_u32("ext_loop.loop.repeats", args.repeats)
    w.kv_f32("ext_loop.loop.alpha", args.alpha)
    w.kv_str("ext_loop.loop.blend_mode", "norm_match")
    # tokenizer metadata (spec §3.2): engine reads tokens/model/merges/bos/eos/add_bos
    w.kv_arr_str("tokenizer.ggml.tokens", tokens)
    w.kv_str("tokenizer.ggml.model", "bpe")
    w.kv_arr_str("tokenizer.ggml.merges", [m if isinstance(m, str) else " ".join(m) for m in merges])
    w.kv_i32("tokenizer.ggml.bos_token_id", bos_id)
    w.kv_i32("tokenizer.ggml.eos_token_id", eos_id)
    w.kv_i32("tokenizer.ggml.unknown_token_id", args.unk_id)
    w.kv_bool("tokenizer.ggml.add_bos_token", add_bos)
    ct = tj.get("chat_template")
    if isinstance(ct, str):
        w.kv_str("tokenizer.chat_template", ct)

    def dtype_for(meta_dtype):
        if out_dtype is not None:
            return out_dtype
        return GT_F32 if meta_dtype == "F32" else GT_F16  # auto: bf16/f16 -> f16

    def stream_hf(name, dims_override=None):
        """Return (dims_for_gguf, type_code, writer_fn) for one HF tensor, bytes as-is/reversed."""
        st, meta = idx.files[name]
        dt = dtype_for(meta["dtype"])
        shape = list(meta["shape"])
        if len(shape) == 1:
            dims = shape
        else:
            dims = shape[::-1]                      # reversed -> {in, out, ...}
        if dims_override:
            dims = dims_override
        tcode = gguf_type_of(dt)
        def wfn(f):
            emit_array(f, st.get(name), dt)
        return dims, tcode, wfn

    # ---- global tensors ------------------------------------------------------
    def find_global(*suffixes):
        for s in suffixes:
            if idx.has(s):
                return s
        cand = next((k for k in idx.files if k.endswith(suffixes[0]) and ".layers." not in k), None)
        return cand

    emb_name = find_global("model.embed_tokens.weight", "embed_tokens.weight",
                           "tok_embeddings.weight", "transformer.wte.weight")
    if not emb_name:
        sys.exit("[packager] cannot find token embedding tensor")
    dims, tcode, wfn = stream_hf(emb_name)   # HF [V, E] -> {E, V} as-is bytes
    w.tensor("token_embd.weight", dims, tcode, wfn)
    on_name = find_global("model.norm.weight", "norm.weight", "transformer.ln_f.weight")
    if on_name:
        dims, tcode, wfn = stream_hf(on_name)
        w.tensor("output_norm.weight", dims, tcode, wfn)
    head_name = None if tied else find_global("lm_head.weight")
    if head_name:
        dims, tcode, wfn = stream_hf(head_name)
        w.tensor("output.weight", dims, tcode, wfn)

    # ---- per-layer tensors ---------------------------------------------------
    for l in range(L):
        pre = layer_prefixes(idx, l)[0]
        B = f"blk.{l}."
        # norms
        an = find_key(idx, l, "input_layernorm.weight", "ln_1.weight")
        fn = find_key(idx, l, "post_attention_layernorm.weight", "ln_2.weight")
        if not (an and fn):
            sys.exit(f"[packager] layer {l}: missing norm tensors")
        for hf_name, gguf_name in ((an, B + "attn_norm.weight"), (fn, B + "ffn_norm.weight")):
            dims, tcode, wfn = stream_hf(hf_name)
            w.tensor(gguf_name, dims, tcode, wfn)
        # attention projections (llama-style self_attn.* first, then bare attn.*)
        q = find_key(idx, l, "self_attn.q_proj.weight", "attn.q_proj.weight",
                     "attention.wq.weight")
        k = find_key(idx, l, "self_attn.k_proj.weight", "attn.k_proj.weight",
                     "attention.wk.weight")
        v = find_key(idx, l, "self_attn.v_proj.weight", "attn.v_proj.weight",
                     "attention.wv.weight")
        o = find_key(idx, l, "self_attn.o_proj.weight", "attn.o_proj.weight",
                     "attention.wo.weight")
        if not (q and k and v and o):
            sys.exit(f"[packager] layer {l}: missing attention tensors ({q},{k},{v},{o})")
        for hf_name, gguf_suffix in ((q, "attn_q"), (k, "attn_k"), (v, "attn_v"), (o, "attn_output")):
            dims, tcode, wfn = stream_hf(hf_name)
            w.tensor(B + gguf_suffix + ".weight", dims, tcode, wfn)
        # optional biases (canonical llama.cpp naming; engine applies them)
        if has_qkv_bias:
            for sfx in ("q", "k", "v"):
                bn = find_key(idx, l, f"self_attn.{sfx}_proj.bias")
                if bn:
                    dims, tcode, wfn = stream_hf(bn)
                    w.tensor(B + f"attn_{sfx}.bias", dims, tcode, wfn)
        # qk-norm (rank-1 {head_dim})
        for gguf_suffix, cands in (("attn_q_norm", ("self_attn.q_norm.weight", "self_attn.q_a_layernorm.weight")),
                                   ("attn_k_norm", ("self_attn.k_norm.weight", "self_attn.k_a_layernorm.weight"))):
            nn = find_key(idx, l, *cands)
            if nn:
                dims, tcode, wfn = stream_hf(nn)
                w.tensor(B + gguf_suffix + ".weight", dims, tcode, wfn)
        # attention sinks (gpt-oss): must be F32 {n_head} for the engine
        sk_name = find_key(idx, l, "self_attn.sinks")
        if sk_name:
            st, meta = idx.files[sk_name]
            arr = np.asarray(st.get(sk_name), dtype=np.float32).reshape(-1)
            def sink_writer(f, _a=arr):
                _a.astype(np.float32, copy=False).tofile(f)
            w.tensor(B + "attn_sinks.weight", [int(arr.shape[0])], GT_F32, sink_writer)
        # FFN: MoE slabs or dense
        exp_pre = find_key(idx, l,
                           "mlp.experts.0.gate_proj.weight",
                           "mlp.experts.0.gate_up_proj.weight",
                           "block_sparse_moe.experts.0.w1.weight")
        if exp_pre:
            # expert-major stack; discover per-expert key template from layer 0 pattern
            base = exp_pre.rsplit(".0.", 1)[0] + ".{e}."   # e.g. model.layers.N.mlp.experts.{e}.
            def probe(e, *cands):
                return next((c for c in cands if idx.has(base.replace("{e}", str(e)) + c)), None)
            gate_c = ("gate_proj.weight", "w1.weight")
            up_c   = ("up_proj.weight", "w3.weight")
            down_c = ("down_proj.weight", "w2.weight")
            fused_up_c = ("gate_up_proj.weight",)      # gpt-oss: one [2f, h] tensor
            g0 = probe(0, *gate_c)
            u0 = probe(0, *up_c)
            d0 = probe(0, *down_c)
            f0 = probe(0, *fused_up_c)
            fused = (g0 is None and u0 is None and f0 is not None)
            if (not fused and (g0 is None or u0 is None)) or d0 is None:
                sys.exit(f"[packager] layer {l}: expert tensors incomplete")

            def collect(cands):
                names, e = [], 0
                while True:
                    nm = probe(e, *cands)
                    if nm is None:
                        break
                    names.append(base.replace("{e}", str(e)) + nm)   # full HF key
                    e += 1
                return names

            if fused:
                gu_names = collect(fused_up_c)          # [2f, h] each -> split rows in half
                names_g, names_u = gu_names, gu_names
            else:
                names_g = collect(gate_c)
                names_u = collect(up_c)
            names_d = collect(down_c)
            n_exp_layer = len(names_g)
            if not (names_g and names_d):
                sys.exit(f"[packager] layer {l}: expert slab assembly failed")

            def emit_slab(names, dt, half=False):
                """Concatenate per-expert tensors; half=True takes first ffn rows (fused gate_up)."""
                def wfn(f):
                    for nm in names:
                        stx = idx.files[nm][0]
                        arr = np.asarray(stx.get(nm))
                        if half and len(arr.shape) == 2:
                            arr = arr[:arr.shape[0] // 2]
                        emit_array(f, arr, dt)
                return wfn

            # dims: gate/up slabs {E, ffn_e, n_exp}; down slab {ffn_e, E, n_exp}
            shp_g = idx.files[names_g[0]][1]["shape"]
            if fused:
                ffn_e = shp_g[0] // 2                   # split [2f, h] -> two {E, f} halves
            elif len(shp_g) == 3:                      # already stacked in the checkpoint
                ffn_e = int(np.prod(shp_g[:-1]) / E_dim) if shp_g[0] != E_dim else shp_g[1]
            else:
                ffn_e = int(shp_g[0])                  # HF [ffn, E]; declared dims reversed below
            dt_g = dtype_for(idx.files[names_g[0]][1]["dtype"])
            dt_u = dtype_for(idx.files[names_u[0]][1]["dtype"]) if not fused else dt_g
            dt_d = dtype_for(idx.files[names_d[0]][1]["dtype"])
            w.tensor(B + "ffn_gate_exps.weight", [E_dim, ffn_e, n_exp_layer], gguf_type_of(dt_g),
                     emit_slab(names_g, dt_g, half=fused))
            if not fused:
                w.tensor(B + "ffn_up_exps.weight", [E_dim, ffn_e, n_exp_layer], gguf_type_of(dt_u),
                         emit_slab(names_u, dt_u))
            else:
                # up = second half of the same fused tensor -> re-emit with offset view
                def up_writer(f, _names=names_u, _dt=dt_u):
                    for nm in _names:
                        stx = idx.files[nm][0]
                        arr = np.asarray(stx.get(nm))
                        arr = arr[arr.shape[0] // 2:]          # second half = up rows
                        emit_array(f, arr, _dt)
                w.tensor(B + "ffn_up_exps.weight", [E_dim, ffn_e, n_exp_layer], gguf_type_of(dt_u),
                         up_writer)
            w.tensor(B + "ffn_down_exps.weight", [ffn_e, E_dim, n_exp_layer], gguf_type_of(dt_d),
                     emit_slab(names_d, dt_d))
            # router
            r_name = find_key(idx, l, "mlp.gate.weight", "mlp.router.weight",
                              "block_sparse_moe.gate.weight")
            if not r_name:
                sys.exit(f"[packager] layer {l}: MoE router tensor missing")
            dims, tcode, wfn = stream_hf(r_name)   # HF [n_exp, E] -> {E, n_exp} as-is
            w.tensor(B + "ffn_gate_inp.weight", dims, tcode, wfn)
        else:
            gn = find_key(idx, l, "mlp.gate_proj.weight", "feed_forward.w1.weight")
            un = find_key(idx, l, "mlp.up_proj.weight", "feed_forward.w3.weight")
            dn = find_key(idx, l, "mlp.down_proj.weight", "feed_forward.w2.weight")
            if not (gn and un and dn):
                sys.exit(f"[packager] layer {l}: neither MoE experts nor dense FFN found")
            for hf_name, gguf_suffix in ((gn, "ffn_gate"), (un, "ffn_up"), (dn, "ffn_down")):
                dims, tcode, wfn = stream_hf(hf_name)
                w.tensor(B + gguf_suffix + ".weight", dims, tcode, wfn)
        # shared expert (optional)
        for role, cands in (("gate", ("mlp.shared_expert.gate_proj.weight", "mlp.shared_experts.gate_proj.weight")),
                            ("up",   ("mlp.shared_expert.up_proj.weight", "mlp.shared_experts.up_proj.weight")),
                            ("down", ("mlp.shared_expert.down_proj.weight", "mlp.shared_experts.down_proj.weight"))):
            sn = find_key(idx, l, *cands)
            if sn:
                dims, tcode, wfn = stream_hf(sn)
                w.tensor(B + f"ffn_{role}_shared.weight", dims, tcode, wfn)

    out_path = Path(args.out_gguf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[packager] writing {out_path} ({len(w.tensors)} tensors, {len(w.kvs)} KV entries) ...")
    w.finish(str(out_path))
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[packager] done: {out_path} ({size_mb:.1f} MB)")
    print(f"[packager] schedule defaults: S={S} E={Eex} R={args.repeats} alpha={args.alpha} "
          f"(engine CLI flags override at runtime)")
    if has_qkv_bias:
        print("[packager] NOTE: has_qkv_bias=true — engine V1 stores biases but does NOT apply them")


if __name__ == "__main__":
    main()