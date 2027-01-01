#!/usr/bin/env python3
"""
train_loop_adapter.py — Minimal-Train ELA2 v2 Loopback Adapter Trainer for ext_loop_moe_engine.

Freezes 100% of the base Sparse MoE weights and trains ONLY a tiny low-rank E -> S
loopback bridge (rank=32..64, <0.5% of model params, ~5-15 MB) + optional Layer-E
pre-exit adaptive router (w_gate, b_gate).

Because each per-channel gate `gate_r` is initialized negative (sigmoid ~ 0.01) or zero
with B_r = 0, training starts identically equal to 1-pass R=1 (zero initial degradation)
and learns to translate Layer E's representation basis back into Layer S's input basis.

Binary format exported ("ELA2" v2, directly loadable via --loop-adapter model.elad):
  magic    : 4 bytes ("ELA2")
  dim      : uint32 (hidden_size E)
  rank     : uint32 (adapter rank r)
  n_passes : uint32 (R - 1 loopback transitions)
  flags    : uint32 (bit 0 = has_bias, bit 1 = has_loop_router)
  A        : float32[n_passes, rank, E]
  B        : float32[n_passes, E, rank]
  gate     : float32[n_passes, E]        (engine applies sigmoid(gate))
  bias     : float32[n_passes, E]        (if flags & 1)
  w_gate   : float32[E]                  (if flags & 2)
  b_gate   : float32[1]                  (if flags & 2)

Example (1x 24-48 GB GPU):
  python trainer/train_loop_adapter.py \
      --model Qwen/Qwen3-30B-A3B \
      --dataset openai/gsm8k --dataset-config main \
      --repeats 2 --rank 32 --steps 1000 \
      --out adapters/qwen3_loop_r32.elad
"""
import argparse
import math
import os
import struct
import sys
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ELA2LoopAdapter(nn.Module):
    """Per-pass low-rank E -> S bridge + Layer-E pre-exit loop router."""

    def __init__(self, hidden_size: int, rank: int, n_passes: int, use_bias: bool = True, use_router: bool = True):
        super().__init__()
        self.hidden_size = hidden_size
        self.rank = rank
        self.n_passes = n_passes
        self.use_bias = use_bias
        self.use_router = use_router

        self.A = nn.Parameter(torch.empty(n_passes, rank, hidden_size))
        self.B = nn.Parameter(torch.zeros(n_passes, hidden_size, rank))  # zero-init => starts identical to 1-pass!
        self.gate = nn.Parameter(torch.full((n_passes, hidden_size), -2.0))  # sigmoid(-2) ~ 0.12
        self.bias = nn.Parameter(torch.zeros(n_passes, hidden_size)) if use_bias else None

        for p in range(n_passes):
            nn.init.kaiming_uniform_(self.A[p], a=math.sqrt(5))

        if use_router:
            self.w_gate = nn.Parameter(torch.zeros(hidden_size))
            self.b_gate = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("w_gate", None)
            self.register_parameter("b_gate", None)

    @staticmethod
    def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x.float() * x.float(), dim=-1, keepdim=True) + eps)
        return (x.float() / rms).to(x.dtype)

    def loopback(self, h_entry: torch.Tensor, h_exit: torch.Tensor, pass_idx: int, norm_match: bool = True) -> torch.Tensor:
        p = min(pass_idx, self.n_passes - 1)
        x = self.rms_norm(h_exit).float()
        h_r = F.linear(x, self.A[p])            # [..., rank]
        delta = F.linear(h_r, self.B[p])        # [..., E]
        if self.bias is not None:
            delta = delta + self.bias[p]
        g = torch.sigmoid(self.gate[p])
        bv = h_entry.float() + g * delta
        if norm_match:
            re = torch.sqrt(torch.mean(h_entry.float() ** 2, dim=-1, keepdim=True) + 1e-8)
            rb = torch.sqrt(torch.mean(bv ** 2, dim=-1, keepdim=True) + 1e-8)
            bv = bv * (re / rb)
        return bv.to(h_entry.dtype)

    def router_logits(self, h_exit: torch.Tensor) -> torch.Tensor:
        assert self.w_gate is not None and self.b_gate is not None
        x = self.rms_norm(h_exit).float()
        return F.linear(x, self.w_gate.unsqueeze(0), self.b_gate).squeeze(-1)

    @torch.no_grad()
    def export_ela2(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        flags = (1 if self.bias is not None else 0) | (2 if self.w_gate is not None else 0)
        with open(path, "wb") as f:
            f.write(b"ELA2")
            f.write(struct.pack("<IIII", self.hidden_size, self.rank, self.n_passes, flags))
            f.write(self.A.detach().cpu().float().contiguous().numpy().tobytes())
            f.write(self.B.detach().cpu().float().contiguous().numpy().tobytes())
            f.write(self.gate.detach().cpu().float().contiguous().numpy().tobytes())
            if self.bias is not None:
                f.write(self.bias.detach().cpu().float().contiguous().numpy().tobytes())
            if self.w_gate is not None and self.b_gate is not None:
                f.write(self.w_gate.detach().cpu().float().contiguous().numpy().tobytes())
                f.write(self.b_gate.detach().cpu().float().contiguous().numpy().tobytes())
        sz_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"[ELA2] exported {path} ({sz_mb:.2f} MiB, E={self.hidden_size}, rank={self.rank}, passes={self.n_passes}, flags={flags})")


    @torch.no_grad()
    def export_ela3(self, path: str, n_layers: int) -> None:
        """Export LoopMoE ELA3 format: ELA2 + per-pass/per-layer asymmetric attention-branch gate."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        flags = (1 if self.bias is not None else 0) | (2 if self.w_gate is not None else 0)
        attn_scale = torch.ones(self.n_passes, n_layers, dtype=torch.float32)
        if hasattr(self, "adaln_attn_scale") and self.adaln_attn_scale is not None:
            attn_scale = self.adaln_attn_scale.detach().cpu().float().contiguous()
        with open(path, "wb") as f:
            f.write(b"ELA3")
            f.write(struct.pack("<IIIII", self.hidden_size, self.rank, self.n_passes, n_layers, flags))
            f.write(self.A.detach().cpu().float().contiguous().numpy().tobytes())
            f.write(self.B.detach().cpu().float().contiguous().numpy().tobytes())
            f.write(self.gate.detach().cpu().float().contiguous().numpy().tobytes())
            f.write(attn_scale.numpy().tobytes())
            if self.bias is not None:
                f.write(self.bias.detach().cpu().float().contiguous().numpy().tobytes())
            if self.w_gate is not None and self.b_gate is not None:
                f.write(self.w_gate.detach().cpu().float().contiguous().numpy().tobytes())
                f.write(self.b_gate.detach().cpu().float().contiguous().numpy().tobytes())
        sz_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"[ELA3] exported {path} ({sz_mb:.2f} MiB, E={self.hidden_size}, L={n_layers}, rank={self.rank}, passes={self.n_passes}, flags={flags})")


def get_decoder_layers(model: nn.Module) -> Tuple[nn.Module, nn.ModuleList, nn.Module, nn.Module]:
    """Locate (embed_tokens, layers, final_norm, lm_head) across Llama/Qwen/Mixtral/OLMoE/GPT-OSS HF models."""
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    if base is None:
        raise RuntimeError("Could not locate base transformer module (.model or .transformer)")
    embed = getattr(base, "embed_tokens", None) or getattr(base, "wte", None)
    layers = getattr(base, "layers", None) or getattr(base, "h", None)
    norm = getattr(base, "norm", None) or getattr(base, "ln_f", None)
    head = getattr(model, "lm_head", None)
    if embed is None or layers is None or norm is None or head is None:
        raise RuntimeError("Unsupported HF model structure; expected embed_tokens, layers, norm, lm_head")
    return embed, layers, norm, head


def forward_looped(
    model: nn.Module,
    adapter: ELA2LoopAdapter,
    input_ids: torch.Tensor,
    start_layer: int,
    end_layer: int,
    repeats: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Runs pass-0 logits (1pass reference) AND looped logits (R passes over [S..E])
    with gradient flowing ONLY through `adapter` (base model stays completely frozen).
    Returns: (logits_looped, logits_1pass, h_pass0_exit)
    """
    embed, layers, norm, head = get_decoder_layers(model)
    B, T = input_ids.shape
    device = input_ids.device

    position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    rotary_emb = getattr(base, "rotary_emb", None)

    with torch.no_grad():
        h = embed(input_ids)
        pos_emb = rotary_emb(h, position_ids) if rotary_emb is not None else None
        # Causal mask [1, 1, T, T]
        causal = torch.triu(torch.full((T, T), float("-inf"), device=device, dtype=h.dtype), diagonal=1)
        causal = causal.unsqueeze(0).unsqueeze(0)

        def call_layer(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
            kwargs = {"attention_mask": causal, "position_ids": position_ids, "use_cache": False}
            if pos_emb is not None:
                kwargs["position_embeddings"] = pos_emb
            out = layer(x, **kwargs)
            return out[0] if isinstance(out, tuple) else out

        # Entry layers [0 .. S-1]
        for l in range(0, start_layer):
            h = call_layer(layers[l], h)
        h_entry = h.detach()

        # Pass 0 through [S .. E]
        h0 = h_entry
        for l in range(start_layer, end_layer + 1):
            h0 = call_layer(layers[l], h0)
        h_pass0_exit = h0.detach()

        # 1-pass reference logits (no grad)
        h_ref = h_pass0_exit
        for l in range(end_layer + 1, len(layers)):
            h_ref = call_layer(layers[l], h_ref)
        logits_1pass = head(norm(h_ref)).detach()

    # Looped passes [1 .. R-1] with gradient through `adapter` (checkpointed to save VRAM)
    h_cur = h_pass0_exit
    for r in range(repeats - 1):
        h_cur = adapter.loopback(h_entry, h_cur, pass_idx=r, norm_match=True)
        for l in range(start_layer, end_layer + 1):
            def _fn(x, layer=layers[l]):
                kwargs = {"attention_mask": causal, "position_ids": position_ids, "use_cache": False}
                if pos_emb is not None:
                    kwargs["position_embeddings"] = pos_emb
                out = layer(x, **kwargs)
                return out[0] if isinstance(out, tuple) else out
            h_cur = torch.utils.checkpoint.checkpoint(_fn, h_cur, use_reentrant=False)

    # Exit layers [E+1 .. L-1] with gradient back to `adapter`
    for l in range(end_layer + 1, len(layers)):
        def _fn(x, layer=layers[l]):
            kwargs = {"attention_mask": causal, "position_ids": position_ids, "use_cache": False}
            if pos_emb is not None:
                kwargs["position_embeddings"] = pos_emb
            out = layer(x, **kwargs)
            return out[0] if isinstance(out, tuple) else out
        h_cur = torch.utils.checkpoint.checkpoint(_fn, h_cur, use_reentrant=False)

    logits_looped = head(norm(h_cur))
    return logits_looped, logits_1pass, h_pass0_exit


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a tiny ELA2 loopback adapter for ext_loop_moe_engine.")
    ap.add_argument("--model", required=True, help="HuggingFace model ID or local path (frozen base MoE)")
    ap.add_argument("--dataset", default="openai/gsm8k", help="HuggingFace dataset name")
    ap.add_argument("--dataset-config", default="main", help="HuggingFace dataset config")
    ap.add_argument("--split", default="train")
    ap.add_argument("--repeats", type=int, default=2, help="Loop repeats R (>= 2)")
    ap.add_argument("--start-layer", type=int, default=-1, help="Loop start layer S (default 0.33*L)")
    ap.add_argument("--end-layer", type=int, default=-1, help="Loop end layer E (default 0.67*L - 1)")
    ap.add_argument("--rank", type=int, default=32, help="Low-rank bridge dimension (16..128)")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--kl-weight", type=float, default=0.10, help="KL anchor weight toward 1pass on easy tokens")
    ap.add_argument("--gate-weight", type=float, default=0.05, help="Exit-gate BCE supervision weight")
    ap.add_argument("--out", required=True, help="Output .elad (ELA2/ELA3) binary path")
    ap.add_argument("--format", choices=["ela2", "ela3"], default="ela2", help="Adapter binary format (ela2 default, ela3 LoopMoE IterAdaLN)")
    ap.add_argument("--export-init-only", action="store_true", help="Export zero-init adapter without training (smoke test)")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[ELA2] loading frozen base model: {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    _, layers, _, _ = get_decoder_layers(model)
    L = len(layers)
    E = model.config.hidden_size
    S = args.start_layer if args.start_layer >= 0 else int(0.33 * L)
    End = args.end_layer if args.end_layer >= 0 else max(S, int(0.67 * L) - 1)
    R = max(2, args.repeats)
    print(f"[ELA2] L={L}, E={E}, loop=[{S}..{End}] x R={R}, rank={args.rank}")

    device = next(model.parameters()).device
    adapter = ELA2LoopAdapter(E, args.rank, n_passes=R - 1, use_bias=True, use_router=True).to(device)
    n_params = sum(p.numel() for p in adapter.parameters())
    print(f"[ELA2] trainable adapter params: {n_params:,} ({n_params * 4 / 1e6:.2f} MB fp32)")

    if args.export_init_only:
        if args.format == "ela3":
            adapter.export_ela3(args.out, L)
        else:
            adapter.export_ela2(args.out)
        return

    from datasets import load_dataset
    ds = load_dataset(args.dataset, args.dataset_config, split=args.split)

    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    for step in range(1, args.steps + 1):
        row = ds[(step - 1) % len(ds)]
        if "question" in row and "answer" in row:
            text = f"Question: {row['question']}\nAnswer: {row['answer']}"
        elif "prompt" in row and "completion" in row:
            text = f"{row['prompt']}\n{row['completion']}"
        else:
            text = str(next(iter(row.values())))

        enc = tok(text, return_tensors="pt", truncation=True, max_length=args.max_len)
        input_ids = enc["input_ids"].to(device)
        if input_ids.shape[1] < 4:
            continue

        opt.zero_grad(set_to_none=True)
        logits_loop, logits_1p, h_pass0_exit = forward_looped(model, adapter, input_ids, S, End, R)

        shift_loop = logits_loop[:, :-1, :].float()
        shift_1p = logits_1p[:, :-1, :].float()
        shift_tgt = input_ids[:, 1:]

        # 1. Task CE loss on looped pass
        loss_loop_tok = F.cross_entropy(shift_loop.reshape(-1, shift_loop.size(-1)), shift_tgt.reshape(-1), reduction="none")
        loss_1p_tok = F.cross_entropy(shift_1p.reshape(-1, shift_1p.size(-1)), shift_tgt.reshape(-1), reduction="none")
        loss_ce = loss_loop_tok.mean()

        # 2. KL anchor toward 1pass on easy tokens (prevents regressing tokens 1pass already nailed)
        p_1p = F.softmax(shift_1p, dim=-1)
        log_p_loop = F.log_softmax(shift_loop, dim=-1)
        kl_tok = F.kl_div(log_p_loop, p_1p, reduction="none").sum(dim=-1).reshape(-1)
        easy_mask = (loss_1p_tok.detach() < 0.5).float()
        loss_kl = (kl_tok * easy_mask).sum() / (easy_mask.sum() + 1e-6)

        # 3. Auxiliary pre-exit router loss: predict tokens where looping lowered loss
        gate_logits = adapter.router_logits(h_pass0_exit[:, :-1, :]).reshape(-1)
        helped = (loss_loop_tok.detach() + 0.05 < loss_1p_tok.detach()).float()
        loss_gate = F.binary_cross_entropy_with_logits(gate_logits, helped)

        loss = loss_ce + args.kl_weight * loss_kl + args.gate_weight * loss_gate
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 25 == 0 or step == 1:
            gain = (loss_1p_tok.mean() - loss_ce).item()
            print(f"step {step:4d}/{args.steps} | ce_loop={loss_ce.item():.4f} ce_1p={loss_1p_tok.mean().item():.4f} "
                  f"gain={gain:+.4f} kl={loss_kl.item():.4f} gate={loss_gate.item():.4f}")

    if args.format == "ela3":
        adapter.export_ela3(args.out, L)
    else:
        adapter.export_ela2(args.out)


if __name__ == "__main__":
    main()
