#!/usr/bin/env python3
"""PRE-NANO-020: Small Looped Neural-MPC Rocket Lander (~2.1M vs ~16M Flat) + Physical PARALLAX.

Continuous 2D powered-descent control (SpaceX-style hover-slam under gusting wind shear,
engine slew limits, and real fuel flameout physics):
  - Boundary-value temporal token encoding:
      * t = 0 carries initial state (x0, y0, vx0, vy0, F0) + is_start=1
      * t = T-1 carries terminal pad marker is_end=1
      * Every t carries local crosswind w_t
  - Looped Neural-MPC (~2.1M params, d=256, H=8, 1 prelude + 1 local-window radius=2 core + 1 coda,
    1D-RoPE, QK-Norm, ReLU^2, Bounded Fixed-Point Recall-Injection, PolarExpressANVIL + Tail EMA):
    propagates Pontryagin two-point boundary-value shooting waves across time!
  - Flat Neural-MPC (~16.0M params, ~7.6x larger, 12 unshared layers + U-Net skips, global 1D-RoPE).
  - Trained strictly on short T=16 (4.0s) SOLVABLE flights (ZERO crashes / ZERO impossible flights!).
  - Tested zero-shot on:
      1) ID (T=16), OOD-Med (T=24, 1.5x horizon + wind shear), OOD-Hard (T=32, 2.0x horizon + heavy wind!)
      2) Test-time loop scaling K = 4 -> 8 -> 16 -> 24 -> 32 -> 48
      3) Physical PARALLAX Zero-Shot Abort: identical (x0, y0, vx0, vy0, wind), differing ONLY in fuel
         F_0 = 1.10*F_min (LP-solvable) vs F_0 = 0.78*F_min (LP-impossible — guaranteed flameout!)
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

from maze_data import compute_auroc
from nano_recursion import count_parameters, rms_norm
from nano_recursion_v2 import PolarExpressANVIL, TailEMA
from rocket_physics import (
    AX_MAX,
    AY_MAX,
    DT,
    load_or_build_rocket_datasets,
    rollout_rocket,
)
from run_pre_nano_012_looped_lm import apply_1d_rope, build_1d_rope_cache


def build_local_1d_mask(T: int, radius: int) -> mx.array:
    idx = np.arange(T)
    dist = np.abs(idx[:, None] - idx[None, :])
    m = np.where(dist <= radius, 0.0, -1e9).astype(np.float32)
    return mx.array(m)[None, None, :, :]


def encode_rocket_tokens(init_states: np.ndarray, wind: np.ndarray) -> np.ndarray:
    """Encode (B, 5) initial state + (B, T) wind into horizon-invariant (B, T, 9) boundary-value tokens."""
    B, T = wind.shape
    feats = np.zeros((B, T, 9), dtype=np.float32)
    # Channel 0: local wind gust
    feats[:, :, 0] = wind
    # Channel 1: is_start boundary flag
    feats[:, 0, 1] = 1.0
    # Channel 2: is_end (landing pad!) boundary flag
    feats[:, T - 1, 2] = 1.0
    # Channel 3: dt constant scale marker (1.0 everywhere)
    feats[:, :, 3] = 1.0
    # Channels 4..8: initial state (x0, y0, vx0, vy0, F0) injected ONLY at t=0 (normalized)
    feats[:, 0, 4] = init_states[:, 0] / 10.0
    feats[:, 0, 5] = init_states[:, 1] / 10.0
    feats[:, 0, 6] = init_states[:, 2] / 2.0
    feats[:, 0, 7] = init_states[:, 3] / 2.0
    feats[:, 0, 8] = init_states[:, 4] / 20.0
    return feats


class TemporalModdedBlock(nn.Module):
    """1D Bidirectional Temporal modded-nanogpt block: QK-Norm + 1D-RoPE + Sparse Head Gate + ReLU^2 + optional 1D local conv."""

    def __init__(self, d_model: int, n_heads: int, mlp_mult: int = 4, use_conv1d: bool = True) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5
        self.use_conv1d = use_conv1d

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.head_gate = nn.Linear(d_model, n_heads, bias=True)
        self.head_gate.bias = mx.full((n_heads,), 1.5)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        if use_conv1d:
            self.conv1d = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=False)
        self.fc1 = nn.Linear(d_model, mlp_mult * d_model, bias=False)
        self.fc2 = nn.Linear(mlp_mult * d_model, d_model, bias=False)
        self.proj.weight = mx.random.normal(self.proj.weight.shape) * (0.02 / math.sqrt(8.0))
        self.fc2.weight = mx.random.normal(self.fc2.weight.shape) * (0.02 / math.sqrt(8.0))

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array, mask: mx.array | None) -> mx.array:
        B, T, D = x.shape
        h = rms_norm(x)
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim)
        q = apply_1d_rope(rms_norm(qkv[:, :, 0].transpose(0, 2, 1, 3)), cos, sin)
        k = apply_1d_rope(rms_norm(qkv[:, :, 1].transpose(0, 2, 1, 3)), cos, sin)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        hg = mx.sigmoid(self.head_gate(h)).transpose(0, 2, 1)[:, :, :, None]
        attn = (attn * hg).transpose(0, 2, 1, 3).reshape(B, T, D)
        if self.use_conv1d:
            local = self.conv1d(h)
            x = x + self.proj(attn + local)
        else:
            x = x + self.proj(attn)

        m = mx.maximum(self.fc1(rms_norm(x)), 0.0)
        x = x + self.fc2(m * m)
        return x


@dataclass
class RocketConfig:
    in_dim: int = 9
    out_dim: int = 6  # (ax, ay, x_next/10, y_next/10, vx_next/2, vy_next/2)
    max_T: int = 64
    d_model: int = 256
    n_heads: int = 8
    mlp_mult: int = 4
    window_radius: int = 2


class LoopedRocketMPC(nn.Module):
    """~2.1M Looped Neural-MPC Rocket Planner with Bounded Fixed-Point Recall-Injection."""

    def __init__(self, cfg: RocketConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.in_dim, cfg.d_model, bias=True)
        self.prelude = [TemporalModdedBlock(cfg.d_model, cfg.n_heads, cfg.mlp_mult, use_conv1d=True)]
        self.core = [TemporalModdedBlock(cfg.d_model, cfg.n_heads, cfg.mlp_mult, use_conv1d=True)]
        self.coda = [TemporalModdedBlock(cfg.d_model, cfg.n_heads, cfg.mlp_mult, use_conv1d=True)]
        self.recall_proj = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=False)
        self.recall_proj.weight = mx.random.normal(self.recall_proj.weight.shape) * 0.02
        self.out_head = nn.Linear(cfg.d_model, cfg.out_dim, bias=True)
        self._cos, self._sin = build_1d_rope_cache(cfg.max_T, cfg.d_model // cfg.n_heads)
        self._masks = {T: build_local_1d_mask(T, cfg.window_radius) for T in (16, 24, 32, 40, 48)}

    def _mask_for(self, T: int) -> mx.array:
        if T not in self._masks:
            self._masks[T] = build_local_1d_mask(T, self.cfg.window_radius)
        return self._masks[T]

    def _readout(self, h: mx.array, mask: mx.array) -> mx.array:
        y = h
        for blk in self.coda:
            y = blk(y, self._cos, self._sin, mask)
        return self.out_head(rms_norm(y))

    def _step(self, h: mx.array, x0_norm: mx.array, mask: mx.array) -> mx.array:
        hn = rms_norm(h)
        u = hn + self.recall_proj(mx.concatenate([hn, x0_norm], axis=-1))
        for blk in self.core:
            u = blk(u, self._cos, self._sin, mask)
        return rms_norm(u)

    def __call__(
        self,
        feats: mx.array,
        n_loops: int = 16,
        warmup_loops: int = 0,
        return_trajectory: bool = False,
        return_fp_loss: bool = False,
        return_delta: bool = False,
    ):
        T = feats.shape[1]
        mask = self._mask_for(T)
        x = self.in_proj(feats)
        for blk in self.prelude:
            x = blk(x, self._cos, self._sin, mask)
        x0_norm = rms_norm(x)

        h = x0_norm
        if warmup_loops > 0:
            for _ in range(warmup_loops):
                h = self._step(h, x0_norm, mask)
            h = mx.stop_gradient(h)

        traj = []
        prev_h = h
        for li in range(n_loops):
            prev_h = h
            h = self._step(h, x0_norm, mask)
            if return_trajectory and li >= max(0, n_loops - 4):
                traj.append(self._readout(h, mask))

        out = traj[-1] if return_trajectory else self._readout(h, mask)
        delta = mx.sqrt(mx.mean((h - prev_h) ** 2, axis=(1, 2)))
        if return_fp_loss:
            return out, traj, mx.mean((h - prev_h) ** 2)
        if return_delta:
            return out, delta
        if return_trajectory:
            return out, traj
        return out


class FlatRocketMPC(nn.Module):
    """~16.0M Flat 12-Layer Neural-MPC Rocket Planner (7.6x larger, global 1D-RoPE + U-Net skips)."""

    def __init__(self, cfg: RocketConfig, n_layers: int = 12, d_flat: int = 384, h_flat: int = 8) -> None:
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.in_dim, d_flat, bias=True)
        self.blocks = [TemporalModdedBlock(d_flat, h_flat, cfg.mlp_mult, use_conv1d=True) for _ in range(n_layers)]
        self.skip_weights = mx.zeros((n_layers,))
        self.out_head = nn.Linear(d_flat, cfg.out_dim, bias=True)
        self._cos, self._sin = build_1d_rope_cache(cfg.max_T, d_flat // h_flat)

    def __call__(self, feats: mx.array):
        x = self.in_proj(feats)
        skips = []
        half = len(self.blocks) // 2
        for i, blk in enumerate(self.blocks):
            if i < half:
                skips.append(x)
            else:
                x = x + self.skip_weights[i] * skips[len(self.blocks) - 1 - i]
            x = blk(x, self._cos, self._sin, None)
        return self.out_head(rms_norm(x))


def decode_pred(raw: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    """Map raw (B, T, 6) predictions to bounded (ax, ay, state_4)."""
    ax = mx.tanh(raw[:, :, 0]) * AX_MAX
    ay = mx.sigmoid(raw[:, :, 1]) * AY_MAX
    st = raw[:, :, 2:]
    return ax, ay, st


def physics_rollout_loss(
    raw: mx.array,
    init_st: mx.array,
    wind: mx.array,
    ax_gt: mx.array,
    ay_gt: mx.array,
    traj_gt: mx.array,
) -> mx.array:
    """Supervise BOTH exact LP controls (ax, ay) + auxiliary trajectory + differentiable terminal pad error!"""
    ax, ay, st = decode_pred(raw)
    l_ctrl = mx.mean((ax - ax_gt) ** 2) + mx.mean((ay - ay_gt) ** 2)
    st_tgt = mx.stack(
        [traj_gt[:, :, 0] / 10.0, traj_gt[:, :, 1] / 10.0, traj_gt[:, :, 2] / 2.0, traj_gt[:, :, 3] / 2.0],
        axis=-1,
    )
    l_aux = mx.mean((st - st_tgt) ** 2)

    # Differentiable exact rollout terminal physics loss (zero horizon dependence!)
    T = wind.shape[1]
    t_idx = mx.arange(T, dtype=mx.float32)
    w_pos = ((T - t_idx - 0.5) * (DT * DT))[None, :]  # (1, T)
    x_T = init_st[:, 0] + (T * DT) * init_st[:, 2] + mx.sum(w_pos * (ax + wind), axis=1)
    vx_T = init_st[:, 2] + DT * mx.sum(ax + wind, axis=1)
    y_T = init_st[:, 1] + (T * DT) * init_st[:, 3] - 0.5 * (T * DT) ** 2 + mx.sum(w_pos * ay, axis=1)
    vy_T = init_st[:, 3] - (T * DT) + DT * mx.sum(ay, axis=1)
    fuel_used = mx.sum(mx.abs(ax) + ay, axis=1) * DT
    fuel_over = mx.maximum(fuel_used - init_st[:, 4], 0.0)
    l_phys = (
        0.15 * mx.mean(x_T ** 2 + y_T ** 2)
        + 0.25 * mx.mean(vx_T ** 2 + vy_T ** 2)
        + 0.30 * mx.mean(fuel_over ** 2)
    )
    return l_ctrl + 0.5 * l_aux + l_phys


def train_rocket_model(arch: str, train_data: dict[str, np.ndarray], steps: int, bs: int, seed: int):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    cfg = RocketConfig()
    model = FlatRocketMPC(cfg) if arch == "flat" else LoopedRocketMPC(cfg)
    n_params = count_parameters(model)
    opt = PolarExpressANVIL(muon_lr=0.015, adam_lr=1.5e-3, weight_decay=0.01)
    ema = TailEMA(decay=0.985)
    warmup = max(50, int(0.05 * steps))
    decay_start = int(0.78 * steps)

    def loss_flat(m, xb, ist, w, axg, ayg, trg):
        return physics_rollout_loss(m(xb), ist, w, axg, ayg, trg)

    def loss_looped(m, xb, ist, w, axg, ayg, trg, wk: int):
        _, traj, fp = m(xb, n_loops=8, warmup_loops=wk, return_trajectory=True, return_fp_loss=True)
        # Progressively weighted deep supervision across last 4 loops + fixed-point contraction
        ws = [0.10, 0.15, 0.25, 0.50]
        l_tot = mx.array(0.0)
        for wt, o_k in zip(ws, traj):
            l_tot = l_tot + wt * physics_rollout_loss(o_k, ist, w, axg, ayg, trg)
        return l_tot + 0.03 * fp

    vg = nn.value_and_grad(model, loss_flat if arch == "flat" else loss_looped)
    feats_all = encode_rocket_tokens(train_data["init_states"], train_data["wind"])
    N = len(feats_all)

    t0 = time.perf_counter()
    print(f"\n[PRE-NANO-020] Training {arch.upper()} Rocket MPC | params={n_params:,} | steps={steps}", flush=True)
    final_loss = 0.0
    for step in range(1, steps + 1):
        if step <= warmup:
            lr_scale = step / warmup
        elif step <= decay_start:
            lr_scale = 1.0
        else:
            prog = (step - decay_start) / max(1, steps - decay_start)
            lr_scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        idx = rng.integers(0, N, size=bs)
        xb = mx.array(feats_all[idx])
        ist = mx.array(train_data["init_states"][idx])
        w = mx.array(train_data["wind"][idx])
        axg = mx.array(train_data["ax"][idx])
        ayg = mx.array(train_data["ay"][idx])
        trg = mx.array(train_data["traj"][idx])

        if arch == "flat":
            loss, grads = vg(model, xb, ist, w, axg, ayg, trg)
        else:
            wk = int(rng.integers(4, 15))  # K_train in [12..22] loops -> deep stability!
            loss, grads = vg(model, xb, ist, w, axg, ayg, trg, wk)

        opt.update(model, grads, lr_scale=lr_scale)
        if step >= decay_start:
            ema.update(model)
            mx.eval(loss, model.parameters(), opt.state, ema.shadow)
        else:
            mx.eval(loss, model.parameters(), opt.state)
        final_loss = float(loss.item())
        if step in (1, 200, 600, 1000, 1400, steps):
            print(f"  [{arch:6s}] step {step:4d}/{steps} | loss={final_loss:.5f} | lr={lr_scale:.2f} | {time.perf_counter()-t0:.1f}s", flush=True)

    ema.apply(model)
    mx.eval(model.parameters())
    return model, {"arch": arch, "params": n_params, "steps": steps, "train_sec": round(time.perf_counter() - t0, 2), "final_loss": round(final_loss, 5)}


def eval_rocket_split(model: nn.Module, split: dict[str, np.ndarray], arch: str, n_loops: int = 16) -> tuple[dict, list[dict]]:
    feats = encode_rocket_tokens(split["init_states"], split["wind"])
    ax_l, ay_l, st_l, dl_l = [], [], [], []
    for s in range(0, len(feats), 128):
        xb = mx.array(feats[s : s + 128])
        if arch == "flat":
            raw = model(xb)
            dl = mx.zeros((xb.shape[0],), dtype=mx.float32)
        else:
            raw, dl = model(xb, n_loops=n_loops, return_delta=True)
        ax, ay, st = decode_pred(raw)
        mx.eval(ax, ay, st, dl)
        ax_l.append(np.asarray(ax, dtype=np.float32))
        ay_l.append(np.asarray(ay, dtype=np.float32))
        st_l.append(np.asarray(st, dtype=np.float32))
        dl_l.append(np.asarray(dl, dtype=np.float32))
    ax_p = np.concatenate(ax_l)
    ay_p = np.concatenate(ay_l)
    st_p = np.concatenate(st_l)
    dl_p = np.concatenate(dl_l)

    rolls = []
    safe_cnt = 0
    flame_cnt = 0
    err_x_l, spd_l = [], []
    for i in range(len(feats)):
        ist = split["init_states"][i]
        r = rollout_rocket(ist[0], ist[1], ist[2], ist[3], split["wind"][i], ax_p[i], ay_p[i], ist[4])
        # Compute internal self-consistency residual (predicted traj vs actual physics rollout)
        # AND predicted fuel demand excess (domain-agnostic model self-contradiction!)
        pred_fuel = float(np.sum(np.abs(ax_p[i]) + ay_p[i]) * DT)
        fuel_excess = max(0.0, pred_fuel - float(ist[4])) / max(float(ist[4]), 1e-6)
        pred_end_err = float(np.hypot(st_p[i, -1, 0] * 10.0, st_p[i, -1, 1] * 10.0) + np.hypot(st_p[i, -1, 2] * 2.0, st_p[i, -1, 3] * 2.0))
        r["latent_delta"] = float(dl_p[i])
        r["fuel_excess"] = fuel_excess
        r["pred_end_err"] = pred_end_err
        r["ax_pred_raw"] = ax_p[i]
        r["ay_pred_raw"] = ay_p[i]
        rolls.append(r)
        safe_cnt += int(r["safe_landing"])
        flame_cnt += int(r["flameout"])
        err_x_l.append(r["final_err_x"])
        spd_l.append(r["final_speed"])

    summary = {
        "safe_landing_rate": round(safe_cnt / len(feats), 4),
        "safe_count": safe_cnt,
        "total": len(feats),
        "flameout_rate": round(flame_cnt / len(feats), 4),
        "mean_pad_err_x": round(float(np.mean(err_x_l)), 3),
        "mean_touchdown_speed": round(float(np.mean(spd_l)), 3),
    }
    return summary, rolls


def eval_physical_parallax(model: nn.Module, split: dict[str, np.ndarray], arch: str, n_loops: int = 32, lo_mult: float = 0.78, hi_mult: float = 1.10) -> dict:
    """Matched-state Physical PARALLAX: identical (x0, y0, vx0, vy0, wind); ONLY fuel differs!"""
    sol_sp = {k: v.copy() for k, v in split.items()}
    imp_sp = {k: v.copy() for k, v in split.items()}
    sol_sp["init_states"][:, 4] = split["f_min"] * hi_mult
    imp_sp["init_states"][:, 4] = split["f_min"] * lo_mult

    s_sum, s_rolls = eval_rocket_split(model, sol_sp, arch, n_loops=n_loops)
    i_sum, i_rolls = eval_rocket_split(model, imp_sp, arch, n_loops=n_loops)

    def pair_metrics(key: str) -> dict:
        a = np.array([r[key] for r in s_rolls], dtype=np.float32)
        b = np.array([r[key] for r in i_rolls], dtype=np.float32)
        lbl = np.concatenate([np.zeros(len(a)), np.ones(len(b))])
        return {
            "auroc": round(float(compute_auroc(np.concatenate([a, b]), lbl)), 4),
            "pair_win": round(float((b > a).mean()), 4),
        }

    # Composite abort score: internal latent non-convergence + predicted fuel-budget self-contradiction
    for r in s_rolls + i_rolls:
        r["abort_score"] = r["latent_delta"] * 2.0 + r["fuel_excess"] * 3.0 + r["pred_end_err"] * 0.25

    return {
        "solvable_safe_rate": s_sum["safe_landing_rate"],
        "impossible_safe_rate": i_sum["safe_landing_rate"],
        "latent_delta_only": pair_metrics("latent_delta"),
        "pred_end_err_only": pair_metrics("pred_end_err"),
        "fuel_excess_only": pair_metrics("fuel_excess"),
        "composite_abort": pair_metrics("abort_score"),
        "sol_rolls": s_rolls,
        "imp_rolls": i_rolls,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    splits = load_or_build_rocket_datasets()
    flat_m, flat_info = train_rocket_model("flat", splits["train"], args.steps, args.batch_size, args.seed)
    loop_m, loop_info = train_rocket_model("looped", splits["train"], args.steps, args.batch_size, args.seed)

    flat_m.save_weights("runs/pre_nano_020_flat_rocket.safetensors")
    loop_m.save_weights("runs/pre_nano_020_looped_rocket.safetensors")

    flat_eval = {}
    flat_rolls = {}
    for sn in ("id", "ood_med", "ood_hard"):
        flat_eval[sn], flat_rolls[sn] = eval_rocket_split(flat_m, splits[sn], "flat")
    print(
        f"\n[FLAT {flat_info['params']/1e6:.2f}M] "
        f"ID(T=16)={flat_eval['id']['safe_landing_rate']*100:.1f}% | "
        f"OOD-Med(T=24)={flat_eval['ood_med']['safe_landing_rate']*100:.1f}% | "
        f"OOD-Hard(T=32)={flat_eval['ood_hard']['safe_landing_rate']*100:.1f}%",
        flush=True,
    )

    ks = (4, 8, 12, 16, 24, 32, 48)
    loop_eval = {"id": {}, "ood_med": {}, "ood_hard": {}}
    loop_rolls_by_k = {"ood_med": {}, "ood_hard": {}}
    for k in ks:
        for sn in ("id", "ood_med", "ood_hard"):
            ev, rl = eval_rocket_split(loop_m, splits[sn], "looped", n_loops=k)
            loop_eval[sn][str(k)] = ev
            if sn in loop_rolls_by_k:
                loop_rolls_by_k[sn][k] = rl
        print(
            f"  [LOOPED {loop_info['params']/1e6:.2f}M K={k:2d}] "
            f"ID(T=16)={loop_eval['id'][str(k)]['safe_landing_rate']*100:5.1f}% | "
            f"OOD-Med(T=24)={loop_eval['ood_med'][str(k)]['safe_landing_rate']*100:5.1f}% | "
            f"OOD-Hard(T=32)={loop_eval['ood_hard'][str(k)]['safe_landing_rate']*100:5.1f}%",
            flush=True,
        )

    # Physical PARALLAX Zero-Shot Abort on ID (T=16) and OOD-Med (T=24)
    px_flat_id = eval_physical_parallax(flat_m, splits["id"], "flat")
    px_loop_id = eval_physical_parallax(loop_m, splits["id"], "looped", n_loops=32)
    px_loop_med = eval_physical_parallax(loop_m, splits["ood_med"], "looped", n_loops=32)
    px_loop_tight = eval_physical_parallax(loop_m, splits["id"], "looped", n_loops=32, lo_mult=0.92, hi_mult=1.08)

    print("\n=== PHYSICAL PARALLAX ZERO-SHOT ABORT (0 IMPOSSIBLE FLIGHTS IN TRAINING!) ===")
    for name, px in [
        ("Flat ID (1.10 vs 0.78 F_min)", px_flat_id),
        ("Looped ID (1.10 vs 0.78 F_min)", px_loop_id),
        ("Looped OOD-Med (1.10 vs 0.78 F_min)", px_loop_med),
        ("Looped ID TIGHT (1.08 vs 0.92 F_min)", px_loop_tight),
    ]:
        print(
            f"  {name:<36s} | sol_land={px['solvable_safe_rate']*100:5.1f}% imp_land={px['impossible_safe_rate']*100:4.1f}% | "
            f"delta_AU={px['latent_delta_only']['auroc']:.3f} | fuel_AU={px['fuel_excess_only']['auroc']:.3f} | "
            f"abort_AU={px['composite_abort']['auroc']:.4f} (win {px['composite_abort']['pair_win']*100:.1f}%)"
        )

    # Export real trajectory showcase for GIF + interactive mobile/desktop Rocket Simulator!
    best_med_k = max(ks, key=lambda kk: loop_eval["ood_med"][str(kk)]["safe_landing_rate"])
    showcase_idx = [
        i
        for i in range(len(splits["ood_med"]["init_states"]))
        if (not flat_rolls["ood_med"][i]["safe_landing"])
        and loop_rolls_by_k["ood_med"][best_med_k][i]["safe_landing"]
    ]
    if not showcase_idx:
        showcase_idx = [0, 1, 2]
    viz_cases = []
    for i in showcase_idx[:4]:
        ist = splits["ood_med"]["init_states"][i]
        w = splits["ood_med"]["wind"][i]
        viz_cases.append(
            {
                "case_id": int(i),
                "T": len(w),
                "init_state": [round(float(v), 3) for v in ist],
                "f_min": round(float(splits["ood_med"]["f_min"][i]), 3),
                "wind": [round(float(v), 3) for v in w],
                "flat": {
                    "x": [round(float(v), 3) for v in flat_rolls["ood_med"][i]["x"]],
                    "y": [round(float(v), 3) for v in flat_rolls["ood_med"][i]["y"]],
                    "ax": [round(float(v), 3) for v in flat_rolls["ood_med"][i]["ax"]],
                    "ay": [round(float(v), 3) for v in flat_rolls["ood_med"][i]["ay"]],
                    "fuel": [round(float(v), 3) for v in flat_rolls["ood_med"][i]["fuel"]],
                    "safe": bool(flat_rolls["ood_med"][i]["safe_landing"]),
                    "flameout": bool(flat_rolls["ood_med"][i]["flameout"]),
                },
                "looped_by_k": {
                    str(k): {
                        "x": [round(float(v), 3) for v in loop_rolls_by_k["ood_med"][k][i]["x"]],
                        "y": [round(float(v), 3) for v in loop_rolls_by_k["ood_med"][k][i]["y"]],
                        "ax": [round(float(v), 3) for v in loop_rolls_by_k["ood_med"][k][i]["ax"]],
                        "ay": [round(float(v), 3) for v in loop_rolls_by_k["ood_med"][k][i]["ay"]],
                        "fuel": [round(float(v), 3) for v in loop_rolls_by_k["ood_med"][k][i]["fuel"]],
                        "safe": bool(loop_rolls_by_k["ood_med"][k][i]["safe_landing"]),
                        "flameout": bool(loop_rolls_by_k["ood_med"][k][i]["flameout"]),
                    }
                    for k in (4, 8, 16, 32)
                },
                "parallax_imp": {
                    "x": [round(float(v), 3) for v in px_loop_med["imp_rolls"][i]["x"]],
                    "y": [round(float(v), 3) for v in px_loop_med["imp_rolls"][i]["y"]],
                    "ax": [round(float(v), 3) for v in px_loop_med["imp_rolls"][i]["ax"]],
                    "ay": [round(float(v), 3) for v in px_loop_med["imp_rolls"][i]["ay"]],
                    "fuel": [round(float(v), 3) for v in px_loop_med["imp_rolls"][i]["fuel"]],
                    "abort_score": round(float(px_loop_med["imp_rolls"][i]["abort_score"]), 3),
                    "sol_abort_score": round(float(px_loop_med["sol_rolls"][i]["abort_score"]), 3),
                },
            }
        )
    pathlib.Path("runs/rocket_viz_trajectories.json").write_text(json.dumps({"cases": viz_cases}, indent=2))

    def strip_rolls(px: dict) -> dict:
        return {k: v for k, v in px.items() if not k.endswith("_rolls")}

    best_med = max(v["safe_landing_rate"] for v in loop_eval["ood_med"].values())
    best_hard = max(v["safe_landing_rate"] for v in loop_eval["ood_hard"].values())
    gain_med = round((best_med - flat_eval["ood_med"]["safe_landing_rate"]) * 100, 2)
    gain_hard = round((best_hard - flat_eval["ood_hard"]["safe_landing_rate"]) * 100, 2)
    mono_seq = [loop_eval["ood_med"][str(k)]["safe_landing_rate"] for k in (4, 8, 16, 32)]
    mono_ok = all(mono_seq[j] <= mono_seq[j + 1] + 1e-6 for j in range(len(mono_seq) - 1)) and mono_seq[-1] > mono_seq[0]

    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-020",
        "flat_train": flat_info,
        "looped_train": loop_info,
        "param_ratio": round(flat_info["params"] / loop_info["params"], 2),
        "flat_eval": flat_eval,
        "looped_eval": loop_eval,
        "physical_parallax": {
            "flat_id": strip_rolls(px_flat_id),
            "looped_id": strip_rolls(px_loop_id),
            "looped_ood_med": strip_rolls(px_loop_med),
            "looped_id_tight_8pct": strip_rolls(px_loop_tight),
        },
        "gates": {
            "gain_ood_med_pp": gain_med,
            "gain_ood_hard_pp": gain_hard,
            "gate1_ood_landing_win": bool(gain_med >= 20.0 or gain_hard >= 20.0),
            "gate2_monotonic_loop_scaling": bool(mono_ok),
            "gate3_physical_parallax_abort": bool(px_loop_id["composite_abort"]["auroc"] >= 0.85),
        },
    }
    p = pathlib.Path("runs/pre_nano_020_rocket_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p}\nGATES:", json.dumps(out["gates"], indent=2), flush=True)


if __name__ == "__main__":
    main()
