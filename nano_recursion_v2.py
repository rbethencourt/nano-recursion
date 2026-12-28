"""Nano-Recursion v2 Core Library (2026 Beyond-SOTA Recursive modded-nanogpt in MLX).

Integrates key 2026 KellerJordan/modded-nanogpt + Recursive Transformer SOTA:
  1. PolarExpressANVIL optimizer:
     - 5-step Polar Express minimax polynomial coefficients for matrix sign orthogonalization
       (Amsel et al. / modded-nanogpt 2026) — faster & sharper than fixed Newton-Schulz.
     - Twin-rail momentum (fast beta1=0.85 + slow beta2=0.98) inspired by ANVIL.
     - Cautious Weight Decay gated on slow-rail parameter alignment (update * w > 0).
     - Tail Weight Averaging (EMA) helper for the final 25% of training.
  2. ModdedBlockV2:
     - 2D-RoPE (or 1D/peer mask), QK-Norm, ReLU^2 MLP, optional 3x3 depthwise conv.
     - MUDD Gated Value Embedding injection (x_0 mixed directly into attention V via learned gate).
     - Sparse Per-Head Attention Gate (sigmoid gate per head per token to prevent overfit head dominance).
     - Zero-initialized residual projections (muP-like stability).
  3. ARLoopDepthAttention:
     - Sliding-window attention over recent loop states [x_0, h_{k-W}, ..., h_{k-1}]
       eliminating PreNorm dilution across 32-128 loops.
"""
from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

from nano_recursion import apply_2d_rope, rms_norm

# Polar Express 5-step minimax coefficients (Amsel et al. / modded-nanogpt 2026)
# Tight minimax polynomial approximations to matrix sign on [1e-3, 1].
POLAR_EXPRESS_COEFFS: tuple[tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def polar_express_orthogonalize(g: mx.array, steps: int = 5) -> mx.array:
    """Compute Polar Express minimax orthogonalization of a 2D gradient matrix."""
    transposed = g.shape[0] > g.shape[1]
    x = g.T if transposed else g
    x = x / (mx.linalg.norm(x) + 1e-7)
    for a, b, c in POLAR_EXPRESS_COEFFS[:steps]:
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    return x.T if transposed else x


class PolarExpressANVIL:
    """Twin-rail ANVIL + Polar Express orthogonalized optimizer with Cautious Weight Decay."""

    def __init__(
        self,
        muon_lr: float = 0.022,
        adam_lr: float = 1.8e-3,
        beta_fast: float = 0.85,
        beta_slow: float = 0.97,
        fast_mix: float = 0.35,
        weight_decay: float = 0.015,
        grad_clip: float = 1.0,
    ) -> None:
        self.muon_lr = muon_lr
        self.adam_lr = adam_lr
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.fast_mix = fast_mix
        self.weight_decay = weight_decay
        self.grad_clip = grad_clip
        self.step_count = 0
        self.state: dict[str, dict[str, mx.array]] = {}

    def update(self, model: nn.Module, grads: dict[str, Any], lr_scale: float = 1.0) -> None:
        self.step_count += 1
        flat_params = dict(tree_flatten(model.trainable_parameters()))
        flat_grads = dict(tree_flatten(grads))

        # Global gradient norm clip for rock-solid deep-loop stability
        sq_norms = [mx.sum(g * g) for g in flat_grads.values() if g is not None]
        if sq_norms:
            gnorm = mx.sqrt(sum(sq_norms) + 1e-12)
            clip_scale = mx.minimum(1.0, self.grad_clip / (gnorm + 1e-12))
        else:
            clip_scale = mx.array(1.0)

        new_params: dict[str, mx.array] = {}
        for k, p in flat_params.items():
            g = flat_grads.get(k)
            if g is None:
                new_params[k] = p
                continue
            g = g * clip_scale
            st = self.state.setdefault(k, {})

            use_muon = (
                p.ndim == 2
                and min(p.shape) >= 32
                and "emb" not in k
                and "head" not in k
                and "gate" not in k
                and "depth_" not in k
            )
            if use_muon:
                mf = st.get("mf")
                ms = st.get("ms")
                mf = g if mf is None else (self.beta_fast * mf + (1.0 - self.beta_fast) * g)
                ms = g if ms is None else (self.beta_slow * ms + (1.0 - self.beta_slow) * g)
                st["mf"] = mf
                st["ms"] = ms
                # Twin-rail ANVIL blend + Polar Express orthogonalization
                rail = self.fast_mix * (mf + 0.5 * g) + (1.0 - self.fast_mix) * ms
                upd = polar_express_orthogonalize(rail, steps=5)
                rms_scale = math.sqrt(max(1.0, p.shape[0] / p.shape[1]))
                lr = self.muon_lr * lr_scale
                # Cautious Weight Decay gated on slow-rail parameter alignment!
                cwd_mask = (ms * p > 0.0).astype(p.dtype)
                p_next = p - lr * self.weight_decay * (p * cwd_mask) - lr * rms_scale * upd
                new_params[k] = p_next
            else:
                m = st.get("m")
                v = st.get("v")
                b1, b2 = 0.9, 0.99
                m = (1.0 - b1) * g if m is None else (b1 * m + (1.0 - b1) * g)
                v = (1.0 - b2) * (g * g) if v is None else (b2 * v + (1.0 - b2) * (g * g))
                st["m"] = m
                st["v"] = v
                m_hat = m / (1.0 - b1**self.step_count)
                v_hat = v / (1.0 - b2**self.step_count)
                upd = m_hat / (mx.sqrt(v_hat) + 1e-8)
                lr = self.adam_lr * lr_scale
                wd = self.weight_decay if (p.ndim >= 2 and "emb" not in k) else 0.0
                if wd > 0.0:
                    cwd_mask = (m_hat * p > 0.0).astype(p.dtype)
                    p = p - lr * wd * (p * cwd_mask)
                new_params[k] = p - lr * upd

        model.update(tree_unflatten(list(new_params.items())))


class TailEMA:
    """Tail Weight Averaging (modded-nanogpt 2026) over the final phase of training."""

    def __init__(self, decay: float = 0.985) -> None:
        self.decay = decay
        self.shadow: dict[str, mx.array] | None = None

    def update(self, model: nn.Module) -> None:
        flat = dict(tree_flatten(model.trainable_parameters()))
        if self.shadow is None:
            self.shadow = {k: mx.array(v) for k, v in flat.items()}
        else:
            d = self.decay
            for k, v in flat.items():
                self.shadow[k] = d * self.shadow[k] + (1.0 - d) * v

    def apply(self, model: nn.Module) -> None:
        if self.shadow is not None:
            model.update(tree_unflatten(list(self.shadow.items())))


class ModdedBlockV2(nn.Module):
    """2026 modded-nanogpt block: QK-Norm + 2D-RoPE + MUDD Gated Value Emb + Sparse Head Gate + ReLU^2."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        grid_size: int = 15,
        mlp_mult: int = 4,
        use_dwconv: bool = True,
        use_2d_rope: bool = True,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.grid_size = grid_size
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.use_dwconv = use_dwconv
        self.use_2d_rope = use_2d_rope

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        # MUDD-style Gated Value Embedding from input anchor x_0 (prevents deep-loop forgetting!)
        self.v_anchor = nn.Linear(d_model, d_model, bias=False)
        self.v_gate = nn.Linear(d_model, n_heads, bias=True)
        # Sparse Per-Head Attention Gate (modded-nanogpt 2026; stops overfit heads from hijacking OOD!)
        self.head_gate = nn.Linear(d_model, n_heads, bias=True)
        self.head_gate.bias = mx.full((n_heads,), 1.5)  # start open (~0.82), learn to gate down!
        self.v_gate.bias = mx.full((n_heads,), -1.0)    # start gentle (~0.27)

        self.proj = nn.Linear(d_model, d_model, bias=False)
        if use_dwconv:
            self.dwconv = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=False)
        self.fc1 = nn.Linear(d_model, mlp_mult * d_model, bias=False)
        self.fc2 = nn.Linear(mlp_mult * d_model, d_model, bias=False)

        # muP-like near-zero residual output init for clean deep-loop convergence
        self.proj.weight = mx.zeros_like(self.proj.weight)
        self.fc2.weight = mx.zeros_like(self.fc2.weight)

    def __call__(
        self,
        x: mx.array,
        x0_norm: mx.array,
        cos: mx.array | None = None,
        sin: mx.array | None = None,
        attn_mask: mx.array | None = None,
    ) -> mx.array:
        B, N, D = x.shape
        h = rms_norm(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)  # (B, H, N, Dh)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)

        # MUDD Gated Value Embedding mix from x_0
        va = self.v_anchor(x0_norm).reshape(B, N, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        vg = mx.sigmoid(self.v_gate(h)).transpose(0, 2, 1)[:, :, :, None]  # (B, H, N, 1)
        v = v + vg * va

        # QK-Norm (+ optional 2D-RoPE)
        q = rms_norm(q)
        k = rms_norm(k)
        if self.use_2d_rope and cos is not None and sin is not None:
            q = apply_2d_rope(q, cos, sin)
            k = apply_2d_rope(k, cos, sin)

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=attn_mask)
        # Sparse Per-Head Attention Gate
        hg = mx.sigmoid(self.head_gate(h)).transpose(0, 2, 1)[:, :, :, None]  # (B, H, N, 1)
        attn = (attn * hg).transpose(0, 2, 1, 3).reshape(B, N, D)

        if self.use_dwconv:
            G = self.grid_size
            local = self.dwconv(h.reshape(B, G, G, D)).reshape(B, N, D)
            x = x + self.proj(attn + local)
        else:
            x = x + self.proj(attn)

        m = mx.maximum(self.fc1(rms_norm(x)), 0.0)
        x = x + self.fc2(m * m)
        return x


class ARLoopDepthAttention(nn.Module):
    """ARLoop (2026) Sliding-Window Depth Attention over [x_0, h_{k-W}, ..., h_{k-1}].

    Eliminates PreNorm dilution across deep recursion by letting each token dynamically
    attend over its recent loop history and original input anchor.
    """

    def __init__(self, d_model: int, d_qk: int = 32) -> None:
        super().__init__()
        self.d_qk = d_qk
        self.scale = 1.0 / math.sqrt(d_qk)
        self.depth_q = nn.Linear(d_model, d_qk, bias=False)
        self.depth_k = nn.Linear(d_model, d_qk, bias=False)
        self.depth_mix = nn.Linear(d_model * 2, d_model, bias=False)

    def __call__(self, h_cur: mx.array, x0_norm: mx.array, hist: list[mx.array]) -> mx.array:
        # hist contains normalized past states (up to W entries)
        cands = [x0_norm] + hist  # list of (B, N, D), length M <= W + 1
        stacked = mx.stack(cands, axis=2)  # (B, N, M, D)
        hn = rms_norm(h_cur)
        q = self.depth_q(hn)[:, :, None, :]  # (B, N, 1, d_qk)
        k = self.depth_k(stacked)            # (B, N, M, d_qk)
        scores = mx.sum(q * k, axis=-1) * self.scale  # (B, N, M)
        weights = mx.softmax(scores, axis=-1)[:, :, :, None]  # (B, N, M, 1)
        agg = mx.sum(weights * stacked, axis=2)  # (B, N, D)
        return hn + self.depth_mix(mx.concatenate([hn, agg], axis=-1))
