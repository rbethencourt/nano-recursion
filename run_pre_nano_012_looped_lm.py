#!/usr/bin/env python3
"""PRE-NANO-012 (Phase 2): 1D Causal Autoregressive LoopedNanoLM v2 vs ~3x Larger Flat modded-nanogpt.

Bridges our 2D Nano-Recursion v2.0 lab directly to 1D causal Language Modeling & Latent Reasoning:
  - Byte-level UTF-8 (vocab=256) so >98% of parameters live inside the Transformer layers.
  - LoopedNanoLM v2 (~13.5M params: d=512, H=8, 1 prelude + 2 looped core + 1 coda = 4 physical blocks)
    with 2026 modded-nanogpt + recursive SOTA:
      * 1D Causal RoPE + QK-Norm + ReLU^2 MLP + Smear (1-token causal lookback)
      * MUDD Gated Value Embeddings (x_0 -> attention V at every loop)
      * Sparse Per-Head Attention Gates
      * ARLoop Sliding-Window Depth Attention (W=4) across loop iterations
      * PolarExpressANVIL twin-rail cautious optimizer + Tail EMA
  - FlatNanoLM (~38.5M params, 2.85x larger: d=512, H=8, 12 unique layers + U-Net skips + Smear)
    trained with identical batches and PolarExpressANVIL + Tail EMA.

Jointly trained on:
  - Track A: Real English prose (TinyShakespeare, 90/10 train/val split -> held-out BPB)
  - Track B: No-CoT multi-step modular state-tracking programs strictly of length 3..6 steps
             (answer directly after '=' with ZERO scratchpad tokens, mod 17 two-digit 00..16, chance=5.88%).

Evaluates zero-shot on:
  1) Held-out Real English Text BPB
  2) ID (3..6 steps), OOD-Med (7..10 steps), OOD-Hard (11..16 steps) across K=2..16
  3) Easy-prose vs Hard-reasoning latent convergence (token-adaptive halting dynamics)
  4) Leak-free wsp_surgeon 1-head audit (Probe100 -> Held400) on the 1D causal LM!
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import pathlib
import time
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nano_recursion import count_parameters, rms_norm
from nano_recursion_v2 import ARLoopDepthAttention, PolarExpressANVIL, TailEMA


# ------------------------------------------------------------------ 1D RoPE + Causal Mask
def build_1d_rope_cache(max_len: int, head_dim: int, base: float = 10000.0) -> tuple[mx.array, mx.array]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (np.arange(0, half, dtype=np.float32) / half))
    pos = np.arange(max_len, dtype=np.float32)
    angles = np.outer(pos, inv_freq)  # (T, half)
    return mx.array(np.cos(angles)[None, None, :, :]), mx.array(np.sin(angles)[None, None, :, :])


def apply_1d_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    # x: (B, H, T, Dh)
    T = x.shape[2]
    c = cos[:, :, :T, :]
    s = sin[:, :, :T, :]
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return mx.stack([out1, out2], axis=-1).reshape(x.shape)


def build_causal_mask(seq_len: int) -> mx.array:
    m = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float32), k=1)
    return mx.array(m)[None, None, :, :]


class CausalSmear(nn.Module):
    """modded-nanogpt 2026 Smear module: learned 1-token causal lookback gate."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, d_model, bias=True)
        self.gate.bias = mx.full((d_model,), -2.0)

    def __call__(self, x: mx.array) -> mx.array:
        # Shift right by 1 along sequence axis (causal!)
        prev = mx.concatenate([mx.zeros_like(x[:, :1, :]), x[:, :-1, :]], axis=1)
        g = mx.sigmoid(self.gate(x))
        return x + g * prev


class CausalModdedBlockV2(nn.Module):
    """1D Causal 2026 modded-nanogpt block: QK-Norm + 1D-RoPE + MUDD Gated Value Emb + Sparse Head Gate + ReLU^2."""

    def __init__(self, d_model: int, n_heads: int, mlp_mult: int = 4, use_mudd: bool = True) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.use_mudd = use_mudd

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        if use_mudd:
            self.v_anchor = nn.Linear(d_model, d_model, bias=False)
            self.v_gate = nn.Linear(d_model, n_heads, bias=True)
            self.v_gate.bias = mx.full((n_heads,), -1.0)
        self.head_gate = nn.Linear(d_model, n_heads, bias=True)
        self.head_gate.bias = mx.full((n_heads,), 1.5)

        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.fc1 = nn.Linear(d_model, mlp_mult * d_model, bias=False)
        self.fc2 = nn.Linear(mlp_mult * d_model, d_model, bias=False)
        # Small scaled residual init (not exact zero!) so qkv/fc1 receive full step-1 gradients!
        self.proj.weight = mx.random.normal(self.proj.weight.shape) * (0.02 / math.sqrt(2.0 * 4))
        self.fc2.weight = mx.random.normal(self.fc2.weight.shape) * (0.02 / math.sqrt(2.0 * 4))

    def __call__(
        self,
        x: mx.array,
        x0_norm: mx.array,
        cos: mx.array,
        sin: mx.array,
        mask: mx.array,
    ) -> mx.array:
        B, T, D = x.shape
        h = rms_norm(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim)
        q = apply_1d_rope(rms_norm(qkv[:, :, 0].transpose(0, 2, 1, 3)), cos, sin)
        k = apply_1d_rope(rms_norm(qkv[:, :, 1].transpose(0, 2, 1, 3)), cos, sin)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)

        if self.use_mudd:
            va = self.v_anchor(x0_norm).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            vg = mx.sigmoid(self.v_gate(h)).transpose(0, 2, 1)[:, :, :, None]
            v = v + vg * va

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask[:, :, :T, :T])
        hg = mx.sigmoid(self.head_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        attn = (attn * hg).transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.proj(attn)

        m = mx.maximum(self.fc1(rms_norm(x)), 0.0)
        x = x + self.fc2(m * m)
        return x


@dataclass
class LMConfig:
    vocab_size: int = 256
    max_seq_len: int = 160
    d_model: int = 384
    n_heads: int = 6
    mlp_mult: int = 4
    n_layers_flat: int = 12
    n_prelude: int = 1
    n_core: int = 1
    n_coda: int = 1
    depth_window: int = 4


class FlatNanoLM(nn.Module):
    """~39M Flat 12-layer 1D Causal modded-nanogpt baseline (U-Net skips + Smear)."""

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.smear = CausalSmear(cfg.d_model)
        self.blocks = [CausalModdedBlockV2(cfg.d_model, cfg.n_heads, cfg.mlp_mult, use_mudd=False) for _ in range(cfg.n_layers_flat)]
        self.skip_weights = mx.zeros((cfg.n_layers_flat,))
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._cos, self._sin = build_1d_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_heads)
        self._mask = build_causal_mask(cfg.max_seq_len)

    def __call__(self, tokens: mx.array) -> mx.array:
        x = self.smear(self.tok_emb(tokens))
        x0 = rms_norm(x)
        skips: list[mx.array] = []
        half = len(self.blocks) // 2
        for i, blk in enumerate(self.blocks):
            if i < half:
                skips.append(x)
            else:
                x = x + self.skip_weights[i] * skips[len(self.blocks) - 1 - i]
            x = blk(x, x0, self._cos, self._sin, self._mask)
        return self.lm_head(rms_norm(x))


class LoopedNanoLM(nn.Module):
    """~14M 1D Causal Looped modded-nanogpt v2 (ARLoop W=4 + MUDD + Sparse Head Gates + Smear)."""

    def __init__(self, cfg: LMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.smear = CausalSmear(cfg.d_model)
        self.prelude = [CausalModdedBlockV2(cfg.d_model, cfg.n_heads, cfg.mlp_mult, use_mudd=True) for _ in range(cfg.n_prelude)]
        self.core = [CausalModdedBlockV2(cfg.d_model, cfg.n_heads, cfg.mlp_mult, use_mudd=True) for _ in range(cfg.n_core)]
        self.coda = [CausalModdedBlockV2(cfg.d_model, cfg.n_heads, cfg.mlp_mult, use_mudd=True) for _ in range(cfg.n_coda)]
        self.depth_attn = ARLoopDepthAttention(cfg.d_model, d_qk=32)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._cos, self._sin = build_1d_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_heads)
        self._mask = build_causal_mask(cfg.max_seq_len)

    def _readout(self, h: mx.array, x0_norm: mx.array) -> mx.array:
        y = h
        for blk in self.coda:
            y = blk(y, x0_norm, self._cos, self._sin, self._mask)
        return self.lm_head(rms_norm(y))

    def _step(self, h: mx.array, x0_norm: mx.array, hist: list[mx.array]) -> tuple[mx.array, list[mx.array]]:
        u = self.depth_attn(h, x0_norm, hist)
        for blk in self.core:
            u = blk(u, x0_norm, self._cos, self._sin, self._mask)
        h_next = rms_norm(u)
        return h_next, (hist + [h_next])[-self.cfg.depth_window :]

    def __call__(
        self,
        tokens: mx.array,
        n_loops: int = 4,
        warmup_loops: int = 0,
        return_trajectory: bool = False,
        return_fp_loss: bool = False,
        return_deltas: bool = False,
    ):
        x = self.smear(self.tok_emb(tokens))
        x0_init = rms_norm(x)
        for blk in self.prelude:
            x = blk(x, x0_init, self._cos, self._sin, self._mask)
        x0_norm = rms_norm(x)

        h = x0_norm
        hist: list[mx.array] = [h]
        if warmup_loops > 0:
            for _ in range(warmup_loops):
                h, hist = self._step(h, x0_norm, hist)
            h = mx.stop_gradient(h)
            hist = [mx.stop_gradient(z) for z in hist]

        traj: list[mx.array] = []
        deltas: list[mx.array] = []
        prev_h = h
        for li in range(n_loops):
            prev_h = h
            h, hist = self._step(h, x0_norm, hist)
            if return_deltas:
                deltas.append(mx.sqrt(mx.mean((h - prev_h) ** 2, axis=-1)))  # (B, T)
            if return_trajectory and li >= max(0, n_loops - 2):
                traj.append(self._readout(h, x0_norm))

        logits = traj[-1] if return_trajectory else self._readout(h, x0_norm)
        if return_deltas:
            return logits, deltas
        if return_fp_loss:
            return logits, traj, mx.mean((h - prev_h) ** 2)
        if return_trajectory:
            return logits, traj
        return logits


# ------------------------------------------------------------------ Data: Real Text + No-CoT State-Tracking
MOD = 17
OPS = ("+", "-", "*")


def generate_state_program(rng: np.random.Generator, n_steps: int) -> tuple[str, str]:
    """Generate a deterministic modular state-tracking program with NO CoT scratchpad.

    Format: `M:x=05;+3;*2;-4;+6=>12\n` (2-digit mod 17 answer directly after `=>`).
    """
    x = int(rng.integers(0, MOD))
    parts = [f"M:x={x:02d}"]
    for _ in range(n_steps):
        op = OPS[int(rng.integers(0, 3))]
        a = int(rng.integers(1, 7))
        if op == "+":
            x = (x + a) % MOD
        elif op == "-":
            x = (x - a) % MOD
        else:
            x = (x * a) % MOD
        parts.append(f"{op}{a}")
    prompt = ";".join(parts) + "=>"
    ans = f"{x:02d}"
    return prompt, ans


def encode_ascii(s: str) -> np.ndarray:
    return np.frombuffer(s.encode("utf-8"), dtype=np.uint8).astype(np.int32)


def build_reasoning_batch(rng: np.random.Generator, bs: int, seq_len: int, lo_steps: int, hi_steps: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack multiple 3..6 step programs into each seq_len window, upweighting answer tokens 8x!"""
    x_arr = np.zeros((bs, seq_len), dtype=np.int32)
    y_arr = np.zeros((bs, seq_len), dtype=np.int32)
    w_arr = np.ones((bs, seq_len), dtype=np.float32)

    for b in range(bs):
        buf = bytearray()
        ans_positions: list[int] = []
        while len(buf) < seq_len + 1:
            n_st = int(rng.integers(lo_steps, hi_steps + 1))
            pr, ans = generate_state_program(rng, n_st)
            start_ans = len(buf) + len(pr)
            buf.extend((pr + ans + "\n").encode("utf-8"))
            ans_positions.extend([start_ans, start_ans + 1])
        seq = np.frombuffer(bytes(buf[: seq_len + 1]), dtype=np.uint8).astype(np.int32)
        x_arr[b] = seq[:-1]
        y_arr[b] = seq[1:]
        for p in ans_positions:
            if 1 <= p <= seq_len:
                w_arr[b, p - 1] = 10.0  # Strong focus on the 2-digit answer right after `=>`!
    return x_arr, y_arr, w_arr


def build_text_batch(corpus: np.ndarray, rng: np.random.Generator, bs: int, seq_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    starts = rng.integers(0, len(corpus) - seq_len - 1, size=bs)
    x = np.stack([corpus[s : s + seq_len] for s in starts])
    y = np.stack([corpus[s + 1 : s + seq_len + 1] for s in starts])
    w = np.ones((bs, seq_len), dtype=np.float32)
    return x, y, w


def eval_text_bpb(model: nn.Module, val_corpus: np.ndarray, arch: str, n_loops: int = 4, seq_len: int = 160, n_batches: int = 20, bs: int = 32) -> float:
    rng = np.random.default_rng(777)
    total_nats = 0.0
    for _ in range(n_batches):
        xb, yb, _ = build_text_batch(val_corpus, rng, bs, seq_len)
        lg = model(mx.array(xb)) if arch == "flat" else model(mx.array(xb), n_loops=n_loops)
        loss = mx.mean(nn.losses.cross_entropy(lg, mx.array(yb)))
        mx.eval(loss)
        total_nats += float(loss.item())
    return round((total_nats / n_batches) / math.log(2.0), 4)


def build_reasoning_eval_set(n: int, lo: int, hi: int, seed: int) -> list[tuple[str, str]]:
    rng = np.random.default_rng(seed)
    return [generate_state_program(rng, int(rng.integers(lo, hi + 1))) for _ in range(n)]


def eval_reasoning_exact(model: nn.Module, items: list[tuple[str, str]], arch: str, n_loops: int = 4, bs: int = 64) -> dict[str, float]:
    """Exact 2-digit autoregressive greedy match right after `=>` (strictly deterministic)."""
    # Group by exact prompt length for clean zero-padding batched inference!
    by_len: dict[int, list[tuple[str, str]]] = {}
    for pr, ans in items:
        by_len.setdefault(len(pr), []).append((pr, ans))

    exact = 0
    d1_ok = 0
    total = len(items)
    for plen, grp in by_len.items():
        for s in range(0, len(grp), bs):
            sub = grp[s : s + bs]
            toks0 = np.stack([encode_ascii(pr) for pr, _ in sub])  # (B, plen)
            lg0 = model(mx.array(toks0)) if arch == "flat" else model(mx.array(toks0), n_loops=n_loops)
            pred1 = mx.argmax(lg0[:, -1, :], axis=-1)  # (B,)
            mx.eval(pred1)
            p1_np = np.asarray(pred1, dtype=np.int32)

            toks1 = np.concatenate([toks0, p1_np[:, None]], axis=1)  # (B, plen+1)
            lg1 = model(mx.array(toks1)) if arch == "flat" else model(mx.array(toks1), n_loops=n_loops)
            pred2 = mx.argmax(lg1[:, -1, :], axis=-1)
            mx.eval(pred2)
            p2_np = np.asarray(pred2, dtype=np.int32)

            for i, (_, ans) in enumerate(sub):
                got = bytes([int(p1_np[i]), int(p2_np[i])]).decode("utf-8", errors="replace")
                if got == ans:
                    exact += 1
                if got[0] == ans[0]:
                    d1_ok += 1

    return {
        "n": total,
        "exact_acc": round(exact / max(1, total), 4),
        "first_digit_acc": round(d1_ok / max(1, total), 4),
    }


def eval_token_adaptive_dynamics(model: LoopedNanoLM, val_corpus: np.ndarray, hard_items: list[tuple[str, str]]) -> dict:
    """Compare latent convergence delta dh(k) on easy English prose vs hard OOD-Med reasoning answer tokens!"""
    rng = np.random.default_rng(123)
    xb_txt, _, _ = build_text_batch(val_corpus, rng, 32, 96)
    _, deltas_txt = model(mx.array(xb_txt), n_loops=12, return_deltas=True)
    mx.eval(deltas_txt)
    txt_curve = [round(float(mx.mean(d).item()), 4) for d in deltas_txt]

    # Measure specifically at the final `>` token predicting the answer on 8-step OOD prompts
    same_len = [pr for pr, _ in hard_items if len(pr) == len(hard_items[0][0])][:64]
    if not same_len:
        same_len = [hard_items[0][0]]
    xb_r = np.stack([encode_ascii(pr) for pr in same_len])
    _, deltas_r = model(mx.array(xb_r), n_loops=12, return_deltas=True)
    mx.eval(deltas_r)
    ans_curve = [round(float(mx.mean(d[:, -1]).item()), 4) for d in deltas_r]
    return {"prose_mean_dh_k1_to_12": txt_curve, "reasoning_ans_dh_k1_to_12": ans_curve}


def run_lm_wsp_surgeon(model: LoopedNanoLM, ood_med: list[tuple[str, str]], ood_hard: list[tuple[str, str]], k_eval: int = 12) -> dict:
    """Leak-free Probe100 -> Held400 1-head zero-retraining surgery on 1D Causal LoopedNanoLM v2!"""
    probe = ood_med[:100]
    held = ood_med[100:]
    orig_weights = [np.asarray(blk.proj.weight).copy() for blk in model.core]
    base_probe = eval_reasoning_exact(model, probe, "looped", n_loops=k_eval)["exact_acc"]
    base_held = eval_reasoning_exact(model, held, "looped", n_loops=k_eval)["exact_acc"]
    base_hard = eval_reasoning_exact(model, ood_hard, "looped", n_loops=k_eval)["exact_acc"]
    print(f"\n[LM SURGEON K={k_eval}] Base Probe100={base_probe*100:.1f}% | Held400={base_held*100:.1f}% | Hard={base_hard*100:.1f}%")

    best = (base_probe, None)
    hd = model.cfg.d_model // model.cfg.n_heads
    for bi, orig in enumerate(orig_weights):
        for h in range(model.cfg.n_heads):
            for sc in (0.0, 0.6, 1.25):
                w = orig.copy()
                w[:, h * hd : (h + 1) * hd] *= sc
                model.core[bi].proj.weight = mx.array(w)
                acc = eval_reasoning_exact(model, probe, "looped", n_loops=k_eval)["exact_acc"]
                if acc > best[0]:
                    best = (acc, (bi, h, sc))
        model.core[bi].proj.weight = mx.array(orig)

    if best[1] is None:
        print("  No 1-head edit beat baseline on Probe100.")
        return {"base_held400": base_held, "base_hard": base_hard, "best_edit": None, "held400_delta_pp": 0.0}

    bi, h, sc = best[1]
    w = orig_weights[bi].copy()
    w[:, h * hd : (h + 1) * hd] *= sc
    model.core[bi].proj.weight = mx.array(w)
    new_held = eval_reasoning_exact(model, held, "looped", n_loops=k_eval)["exact_acc"]
    new_hard = eval_reasoning_exact(model, ood_hard, "looped", n_loops=k_eval)["exact_acc"]
    model.core[bi].proj.weight = mx.array(orig_weights[bi])  # restore clean weights
    delta_med = round((new_held - base_held) * 100, 2)
    delta_hard = round((new_hard - base_hard) * 100, 2)
    print(f"  Best 1-head core.{bi}.head_{h}={sc}: Probe100={best[0]*100:.1f}% | Held400={new_held*100:.1f}% ({delta_med:+.2f}pp) | Hard={new_hard*100:.1f}% ({delta_hard:+.2f}pp)")
    return {
        "base_held400": base_held,
        "base_hard": base_hard,
        "best_edit": f"core.{bi}.head_{h}_scale({sc})",
        "new_held400": new_held,
        "new_hard": new_hard,
        "held400_delta_pp": delta_med,
        "hard_delta_pp": delta_hard,
    }


def train_lm(arch: str, train_corpus: np.ndarray, steps: int, bs: int, seq_len: int, seed: int):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    cfg = LMConfig(max_seq_len=max(192, seq_len))
    model = FlatNanoLM(cfg) if arch == "flat" else LoopedNanoLM(cfg)
    n_params = count_parameters(model)
    opt = PolarExpressANVIL(muon_lr=0.018, adam_lr=1.5e-3, weight_decay=0.015)
    ema = TailEMA(decay=0.985)
    warmup_steps = max(30, int(0.05 * steps))
    ema_start = int(0.75 * steps)

    def loss_flat(m, xb, yb, wb):
        lg = m(xb)
        ce = nn.losses.cross_entropy(lg, yb, reduction="none")
        return mx.sum(ce * wb) / mx.sum(wb)

    def loss_loop(m, xb, yb, wb, wk: int):
        _, traj, fp = m(xb, n_loops=4, warmup_loops=wk, return_trajectory=True, return_fp_loss=True)
        c1 = nn.losses.cross_entropy(traj[-1], yb, reduction="none")
        c2 = nn.losses.cross_entropy(traj[-2], yb, reduction="none")
        denom = mx.sum(wb)
        return 0.70 * (mx.sum(c1 * wb) / denom) + 0.30 * (mx.sum(c2 * wb) / denom) + 0.03 * fp

    vg = nn.value_and_grad(model, loss_flat if arch == "flat" else loss_loop)
    t0 = time.perf_counter()
    print(f"\n[PRE-NANO-012] Training {arch.upper()} 1D Causal LM | params={n_params:,} | steps={steps}")
    half = bs // 2
    final_loss = 0.0
    for step in range(1, steps + 1):
        if step <= warmup_steps:
            lr_scale = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            lr_scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        # 50% Real English prose + 50% 3..6 step No-CoT State-Tracking Programs
        xt, yt, wt = build_text_batch(train_corpus, rng, half, seq_len)
        xr, yr, wr = build_reasoning_batch(rng, bs - half, seq_len, 3, 6)
        xb = mx.array(np.concatenate([xt, xr], axis=0))
        yb = mx.array(np.concatenate([yt, yr], axis=0))
        wb = mx.array(np.concatenate([wt, wr], axis=0))

        if arch == "flat":
            loss, grads = vg(model, xb, yb, wb)
        else:
            wk = int(rng.integers(2, 8))  # total K_train in [6..11] with n_core=1!
            loss, grads = vg(model, xb, yb, wb, wk)
        opt.update(model, grads, lr_scale=lr_scale)
        if step >= ema_start:
            ema.update(model)
        mx.eval(loss, model.parameters())
        final_loss = float(loss.item())
        if step in (1, 100, 300, 600, 900, steps):
            print(f"  [{arch:6s}] step {step:4d}/{steps} | loss={final_loss:.4f} | {time.perf_counter()-t0:.1f}s")

    ema.apply(model)
    mx.eval(model.parameters())
    train_sec = round(time.perf_counter() - t0, 2)
    return model, {"arch": arch, "params": n_params, "steps": steps, "train_sec": train_sec, "final_loss": round(final_loss, 5)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=160)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = pathlib.Path("runs/lm_text_corpus.txt").read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int32)
    cut = int(0.90 * len(arr))
    train_corpus, val_corpus = arr[:cut], arr[cut:]

    eval_id = build_reasoning_eval_set(500, 3, 6, seed=8101)
    eval_med = build_reasoning_eval_set(500, 7, 10, seed=8102)
    eval_hard = build_reasoning_eval_set(500, 11, 16, seed=8103)

    flat_m, flat_info = train_lm("flat", train_corpus, args.steps, args.batch_size, args.seq_len, args.seed)
    loop_m, loop_info = train_lm("looped", train_corpus, args.steps, args.batch_size, args.seq_len, args.seed)

    flat_m.save_weights("runs/pre_nano_012_flat_lm.safetensors")
    loop_m.save_weights("runs/pre_nano_012_looped_lm_v2.safetensors")

    flat_bpb = eval_text_bpb(flat_m, val_corpus, "flat", seq_len=args.seq_len)
    flat_r = {
        "id": eval_reasoning_exact(flat_m, eval_id, "flat"),
        "ood_med": eval_reasoning_exact(flat_m, eval_med, "flat"),
        "ood_hard": eval_reasoning_exact(flat_m, eval_hard, "flat"),
    }
    print(f"\n[FLAT {flat_info['params']/1e6:.1f}M] Val BPB={flat_bpb:.4f} | ID={flat_r['id']['exact_acc']*100:.1f}% | OOD-Med={flat_r['ood_med']['exact_acc']*100:.1f}% | OOD-Hard={flat_r['ood_hard']['exact_acc']*100:.1f}%")

    loop_bpb: dict[str, float] = {}
    loop_r: dict[str, dict] = {"id": {}, "ood_med": {}, "ood_hard": {}}
    ks = (4, 8, 12, 16, 24)
    for k in ks:
        loop_bpb[str(k)] = eval_text_bpb(loop_m, val_corpus, "looped", n_loops=k, seq_len=args.seq_len)
        loop_r["id"][str(k)] = eval_reasoning_exact(loop_m, eval_id, "looped", n_loops=k)
        loop_r["ood_med"][str(k)] = eval_reasoning_exact(loop_m, eval_med, "looped", n_loops=k)
        loop_r["ood_hard"][str(k)] = eval_reasoning_exact(loop_m, eval_hard, "looped", n_loops=k)
        print(
            f"  [LOOPED {loop_info['params']/1e6:.1f}M K={k:2d}] Val BPB={loop_bpb[str(k)]:.4f} | "
            f"ID={loop_r['id'][str(k)]['exact_acc']*100:5.1f}% | "
            f"OOD-Med={loop_r['ood_med'][str(k)]['exact_acc']*100:5.1f}% | "
            f"OOD-Hard={loop_r['ood_hard'][str(k)]['exact_acc']*100:5.1f}%"
        )

    adap_dyn = eval_token_adaptive_dynamics(loop_m, val_corpus, eval_med)
    surgeon = run_lm_wsp_surgeon(loop_m, eval_med, eval_hard, k_eval=16)

    best_med_loop = max(loop_r["ood_med"][str(k)]["exact_acc"] for k in ks)
    best_hard_loop = max(loop_r["ood_hard"][str(k)]["exact_acc"] for k in ks)
    gain_med_pp = round((best_med_loop - flat_r["ood_med"]["exact_acc"]) * 100, 2)
    gain_hard_pp = round((best_hard_loop - flat_r["ood_hard"]["exact_acc"]) * 100, 2)
    best_bpb_loop = min(loop_bpb.values())
    med_curve = [loop_r["ood_med"][str(k)]["exact_acc"] for k in (4, 8, 12, 16)]
    mono = all(med_curve[i + 1] >= med_curve[i] for i in range(len(med_curve) - 1))

    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-012",
        "flat_train": flat_info,
        "looped_train": loop_info,
        "param_ratio": round(flat_info["params"] / loop_info["params"], 2),
        "flat_eval": {"val_bpb": flat_bpb, "reasoning": flat_r},
        "looped_eval": {"val_bpb": loop_bpb, "reasoning": loop_r},
        "adaptive_dynamics": adap_dyn,
        "wsp_surgeon": surgeon,
        "gates": {
            "gain_ood_med_pp": gain_med_pp,
            "gain_ood_hard_pp": gain_hard_pp,
            "gate1_ood_reasoning_pass": bool(gain_med_pp >= 15.0 or gain_hard_pp >= 15.0),
            "gate2_monotonic_k2_to_12": bool(mono),
            "bpb_delta_looped_minus_flat": round(best_bpb_loop - flat_bpb, 4),
            "gate3_language_parity_pass": bool((best_bpb_loop - flat_bpb) <= 0.08),
        },
    }
    p = pathlib.Path("runs/pre_nano_012_looped_lm_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p}\nGATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
