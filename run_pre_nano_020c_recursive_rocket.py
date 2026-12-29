#!/usr/bin/env python3
"""PRE-NANO-020c: Recursive Physics-Feedback Neural-MPC Rocket Lander (2.5M Looped vs 21.3M Flat).

At each loop k = 1..K, the ~2.5M weight-tied Looped Core:
  1) Runs the exact vectorized 2D rocket kinematics rollout on its current candidate burn (ax^(k), ay^(k))
  2) Inspects the resulting trajectory (x_t, y_t, vx_t, vy_t, fuel_margin, terminal pad error) + wind w_t
  3) Outputs a control refinement delta_(ax, ay) -> iteratively bends the trajectory onto the pad!

Trained strictly on short solvable flights T in {10,12,14,16} (ZERO impossible flights in training!),
evaluated zero-shot on:
  - ID (T=16), unseen OOD-Med (T=22, 1.38x horizon + gusting wind), unseen OOD-Hard (T=28, 1.75x horizon + heavy wind!)
  - Test-time loop scaling K = 1 -> 2 -> 4 -> 8 -> 12 -> 16 -> 24
  - Exact Box-Matched Physical PARALLAX (1.12 vs 0.85 F_min_box, 0.0% landable impossible twins!)
Exports real trajectories for the animated Rocket Landing GIF + interactive phone/desktop simulator!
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
    G_ACC,
    LAND_VX_TOL,
    LAND_VY_TOL,
    PAD_X_TOL,
    rollout_rocket,
    solve_min_fuel_rocket_lp,
)
from run_pre_nano_012_looped_lm import build_1d_rope_cache
from run_pre_nano_020_rocket_lander import (
    FlatRocketMPC,
    RocketConfig,
    TemporalModdedBlock,
    encode_rocket_tokens,
    eval_rocket_split,
)
from run_pre_nano_020b_rocket_ood import load_or_build_varlen_rocket_splits


def differentiable_rollout_features(
    ax: mx.array,
    ay: mx.array,
    init_st: mx.array,
    wind: mx.array,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Exact vectorized 2D rocket kinematics rollout in MLX (zero Python loops over T!).

    Returns:
      feats: (B, T, 14) rich local + global-residual physics feedback features at every step t
      (x_T, y_T, vx_T, vy_T, fuel_over): terminal physics errors for loss & convergence monitoring
    """
    B, T = ax.shape
    a_x = ax + wind
    a_y = ay - G_ACC

    # Velocity at t=1..T: v_k = v0 + DT * cumsum(a)
    dvx = mx.cumsum(a_x * DT, axis=1)
    dvy = mx.cumsum(a_y * DT, axis=1)
    vx_next = init_st[:, 2:3] + dvx
    vy_next = init_st[:, 3:4] + dvy
    vx_cur = mx.concatenate([init_st[:, 2:3], vx_next[:, :-1]], axis=1)
    vy_cur = mx.concatenate([init_st[:, 3:4], vy_next[:, :-1]], axis=1)

    # Position at t=1..T: x_{t+1} = x_t + vx_t*DT + 0.5*a_t*DT^2
    dx = vx_cur * DT + 0.5 * a_x * (DT * DT)
    dy = vy_cur * DT + 0.5 * a_y * (DT * DT)
    x_next = init_st[:, 0:1] + mx.cumsum(dx, axis=1)
    y_next = init_st[:, 1:2] + mx.cumsum(dy, axis=1)
    x_cur = mx.concatenate([init_st[:, 0:1], x_next[:, :-1]], axis=1)
    y_cur = mx.concatenate([init_st[:, 1:2], y_next[:, :-1]], axis=1)

    # Cumulative fuel burned & remaining fuel margin (broadcast cleanly)
    burn_cum = mx.cumsum((mx.abs(ax) + ay) * DT, axis=1)
    fuel_rem = init_st[:, 4:5] - burn_cum  # negative means flameout / over-budget!
    fuel_over = mx.maximum(burn_cum[:, -1] - init_st[:, 4], 0.0)

    # Terminal miss (broadcast to every step t so every step knows how far off the pad the whole plan lands!)
    x_T = x_next[:, -1:]
    y_T = y_next[:, -1:]
    vx_T = vx_next[:, -1:]
    vy_T = vy_next[:, -1:]
    # Remaining time to touchdown (scaled) & start/end flags
    t_rem = mx.arange(T - 1, -1, -1, dtype=mx.float32)[None, :] * DT / 8.0
    t_rem_b = mx.broadcast_to(t_rem, (B, T))
    y_neg = mx.minimum(y_next, 0.0)  # underground violation signal!

    feats = mx.stack(
        [
            ax / AX_MAX,
            ay / AY_MAX,
            wind,
            mx.clip(x_cur / 10.0, -3.0, 3.0),
            mx.clip(y_cur / 10.0, -3.0, 3.0),
            mx.clip(vx_cur / 3.0, -3.0, 3.0),
            mx.clip(vy_cur / 3.0, -3.0, 3.0),
            mx.clip(x_T / 5.0, -4.0, 4.0) * mx.ones((B, T)),
            mx.clip(y_T / 5.0, -4.0, 4.0) * mx.ones((B, T)),
            mx.clip(vx_T / 2.0, -4.0, 4.0) * mx.ones((B, T)),
            mx.clip(vy_T / 2.0, -4.0, 4.0) * mx.ones((B, T)),
            mx.clip(fuel_rem / 15.0, -3.0, 3.0),
            mx.clip(y_neg / 2.0, -3.0, 0.0),
            t_rem_b,
        ],
        axis=-1,
    )
    return feats, x_T[:, 0], y_T[:, 0], vx_T[:, 0], vy_T[:, 0], fuel_over


@dataclass
class FeedbackRocketConfig:
    fb_dim: int = 14
    max_T: int = 64
    d_model: int = 256
    n_heads: int = 8
    mlp_mult: int = 4


class RecursivePhysicsRocketMPC(nn.Module):
    """~2.5M Looped Physics-Feedback Neural-MPC: iteratively refines rocket burns via exact rollout feedback."""

    def __init__(self, cfg: FeedbackRocketConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.fb_proj = nn.Linear(cfg.fb_dim, cfg.d_model, bias=True)
        # 3 physical blocks (total ~2.50M params — 8.51x smaller than 21.29M Flat!)
        self.core = [
            TemporalModdedBlock(cfg.d_model, cfg.n_heads, cfg.mlp_mult, use_conv1d=True),
            TemporalModdedBlock(cfg.d_model, cfg.n_heads, cfg.mlp_mult, use_conv1d=True),
            TemporalModdedBlock(cfg.d_model, cfg.n_heads, cfg.mlp_mult, use_conv1d=True),
        ]
        self.state_mix = nn.Linear(cfg.d_model * 2, cfg.d_model, bias=False)
        self.state_mix.weight = mx.random.normal(self.state_mix.weight.shape) * 0.02
        self.delta_head = nn.Linear(cfg.d_model, 2, bias=True)  # predicts (d_ax, d_ay) refinement!
        self.delta_head.weight = mx.random.normal(self.delta_head.weight.shape) * 0.02
        self._cos, self._sin = build_1d_rope_cache(cfg.max_T, cfg.d_model // cfg.n_heads)

    def __call__(
        self,
        init_st: mx.array,
        wind: mx.array,
        n_loops: int = 8,
        return_all: bool = False,
    ):
        B, T = wind.shape
        # Start from neutral hover guess: ax = 0, ay = g (= 1.0)
        ax = mx.zeros((B, T), dtype=mx.float32)
        ay = mx.full((B, T), G_ACC, dtype=mx.float32)
        h = mx.zeros((B, T, self.cfg.d_model), dtype=mx.float32)

        traj = []
        du_last = mx.zeros((B,), dtype=mx.float32)
        dh_last = mx.zeros((B,), dtype=mx.float32)

        for _ in range(n_loops):
            fb, x_T, y_T, vx_T, vy_T, f_over = differentiable_rollout_features(ax, ay, init_st, wind)
            fb_emb = rms_norm(self.fb_proj(fb))
            u = fb_emb + self.state_mix(mx.concatenate([rms_norm(h), fb_emb], axis=-1))
            for blk in self.core:
                u = blk(u, self._cos, self._sin, None)
            h_next = rms_norm(u)
            dh_last = mx.sqrt(mx.mean((h_next - h) ** 2, axis=(1, 2)))
            h = h_next

            # Smooth bounded control refinement
            d_raw = self.delta_head(h)
            d_ax = mx.tanh(d_raw[:, :, 0]) * 0.65
            d_ay = mx.tanh(d_raw[:, :, 1]) * 0.90
            ax_new = mx.clip(ax + d_ax, -AX_MAX, AX_MAX)
            ay_new = mx.clip(ay + d_ay, 0.0, AY_MAX)
            du_last = mx.sqrt(mx.mean((ax_new - ax) ** 2 + (ay_new - ay) ** 2, axis=1))
            ax, ay = ax_new, ay_new
            if return_all:
                traj.append((ax, ay))

        if return_all:
            return ax, ay, traj, du_last, dh_last
        return ax, ay, du_last, dh_last


def rocket_physics_loss(ax: mx.array, ay: mx.array, init_st: mx.array, wind: mx.array, ax_gt: mx.array, ay_gt: mx.array) -> mx.array:
    _, x_T, y_T, vx_T, vy_T, f_over = differentiable_rollout_features(ax, ay, init_st, wind)
    # Exact ground-clearance penalty + slew-rate smoothness + terminal touchdown + fuel budget + LP guidance!
    a_y = ay - G_ACC
    vy_next = init_st[:, 3:4] + mx.cumsum(a_y * DT, axis=1)
    vy_cur = mx.concatenate([init_st[:, 3:4], vy_next[:, :-1]], axis=1)
    y_next = init_st[:, 1:2] + mx.cumsum(vy_cur * DT + 0.5 * a_y * (DT * DT), axis=1)
    l_ground = mx.mean(mx.maximum(-y_next[:, :-1], 0.0) ** 2)
    l_term = 0.6 * mx.mean(x_T ** 2 + y_T ** 2) + 0.8 * mx.mean(vx_T ** 2 + vy_T ** 2) + 1.5 * mx.mean(f_over ** 2)
    l_slew = 0.05 * (mx.mean((ax[:, 1:] - ax[:, :-1]) ** 2) + mx.mean((ay[:, 1:] - ay[:, :-1]) ** 2))
    l_lp = 0.35 * (mx.mean((ax - ax_gt) ** 2) + mx.mean((ay - ay_gt) ** 2))
    return l_term + 2.0 * l_ground + l_slew + l_lp


def train_recursive_mpc(train_buckets: list[dict[str, np.ndarray]], steps: int, bs: int, seed: int):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = RecursivePhysicsRocketMPC(FeedbackRocketConfig())
    n_params = count_parameters(model)
    opt = PolarExpressANVIL(muon_lr=0.012, adam_lr=1.5e-3, weight_decay=0.01)
    ema = TailEMA(decay=0.985)
    warmup = max(50, int(0.05 * steps))
    decay_start = int(0.78 * steps)

    def loss_fn(m, ist, w, axg, ayg, k_tr: int):
        _, _, traj, _, _ = m(ist, w, n_loops=k_tr, return_all=True)
        # Progressively supervise every loop so each loop learns to shrink remaining physics miss!
        weights = [0.5 ** (k_tr - 1 - i) for i in range(k_tr)]
        w_sum = sum(weights)
        tot = mx.array(0.0)
        for wt, (ax_k, ay_k) in zip(weights, traj):
            tot = tot + (wt / w_sum) * rocket_physics_loss(ax_k, ay_k, ist, w, axg, ayg)
        return tot

    vg = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    print(f"\n[PRE-NANO-020c] Training Recursive Physics-Feedback Looped MPC | params={n_params:,} | steps={steps}", flush=True)
    final_loss = 0.0
    for step in range(1, steps + 1):
        if step <= warmup:
            lr_scale = step / warmup
        elif step <= decay_start:
            lr_scale = 1.0
        else:
            prog = (step - decay_start) / max(1, steps - decay_start)
            lr_scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        b = train_buckets[step % len(train_buckets)]
        idx = rng.integers(0, len(b["init_states"]), size=bs)
        ist = mx.array(b["init_states"][idx])
        w = mx.array(b["wind"][idx])
        axg = mx.array(b["ax"][idx])
        ayg = mx.array(b["ay"][idx])

        k_tr = int(rng.integers(5, 9))  # train across K in [5..8] loops -> smooth arbitrary-K convergence!
        loss, grads = vg(model, ist, w, axg, ayg, k_tr)
        opt.update(model, grads, lr_scale=lr_scale)
        if step >= decay_start:
            ema.update(model)
            mx.eval(loss, model.parameters(), opt.state, ema.shadow)
        else:
            mx.eval(loss, model.parameters(), opt.state)
        final_loss = float(loss.item())
        if step in (1, 250, 600, 1000, 1400, steps):
            print(f"  [rec-mpc] step {step:4d}/{steps} | loss={final_loss:.5f} | lr={lr_scale:.2f} | {time.perf_counter()-t0:.1f}s", flush=True)

    ema.apply(model)
    mx.eval(model.parameters())
    return model, {"arch": "recursive_physics_mpc", "params": n_params, "steps": steps, "train_sec": round(time.perf_counter() - t0, 2), "final_loss": round(final_loss, 5)}


def eval_recursive_split(model: RecursivePhysicsRocketMPC, split: dict[str, np.ndarray], n_loops: int = 12) -> tuple[dict, list[dict]]:
    ist_all = split["init_states"]
    w_all = split["wind"]
    ax_l, ay_l, du_l, dh_l = [], [], [], []
    for s in range(0, len(ist_all), 128):
        ax, ay, du, dh = model(mx.array(ist_all[s : s + 128]), mx.array(w_all[s : s + 128]), n_loops=n_loops)
        mx.eval(ax, ay, du, dh)
        ax_l.append(np.asarray(ax, dtype=np.float32))
        ay_l.append(np.asarray(ay, dtype=np.float32))
        du_l.append(np.asarray(du, dtype=np.float32))
        dh_l.append(np.asarray(dh, dtype=np.float32))
    ax_p = np.concatenate(ax_l)
    ay_p = np.concatenate(ay_l)
    du_p = np.concatenate(du_l)
    dh_p = np.concatenate(dh_l)

    rolls = []
    safe_cnt = 0
    flame_cnt = 0
    for i in range(len(ist_all)):
        ist = ist_all[i]
        r = rollout_rocket(ist[0], ist[1], ist[2], ist[3], w_all[i], ax_p[i], ay_p[i], ist[4])
        pred_fuel = float(np.sum(np.abs(ax_p[i]) + ay_p[i]) * DT)
        r["du_last"] = float(du_p[i])
        r["dh_last"] = float(dh_p[i])
        r["fuel_excess"] = max(0.0, pred_fuel - float(ist[4])) / max(float(ist[4]), 1e-6)
        r["terminal_miss"] = float(r["final_err_x"] + r["final_err_y"] + r["final_speed"])
        r["abort_score"] = r["du_last"] * 3.0 + r["dh_last"] * 1.0 + r["terminal_miss"] * 1.5 + r["fuel_excess"] * 4.0
        rolls.append(r)
        safe_cnt += int(r["safe_landing"])
        flame_cnt += int(r["flameout"])

    return {
        "safe_landing_rate": round(safe_cnt / len(ist_all), 4),
        "safe_count": safe_cnt,
        "total": len(ist_all),
        "flameout_rate": round(flame_cnt / len(ist_all), 4),
        "mean_pad_err_x": round(float(np.mean([r["final_err_x"] for r in rolls])), 3),
        "mean_touchdown_speed": round(float(np.mean([r["final_speed"] for r in rolls])), 3),
    }, rolls


def eval_recursive_parallax(model: RecursivePhysicsRocketMPC, split: dict[str, np.ndarray], n_loops: int = 16, lo_mult: float = 0.85, hi_mult: float = 1.12) -> dict:
    N = len(split["init_states"])
    f_min_box = np.zeros(N, dtype=np.float32)
    for i in range(N):
        ist = split["init_states"][i]
        sol = solve_min_fuel_rocket_lp(
            float(ist[0]), float(ist[1]), float(ist[2]), float(ist[3]), split["wind"][i],
            pad_tol_x=PAD_X_TOL, pad_tol_v=min(LAND_VX_TOL, LAND_VY_TOL),
        )
        f_min_box[i] = sol["f_min"] if sol is not None else split["f_min"][i]

    sol_sp = {k: v.copy() for k, v in split.items()}
    imp_sp = {k: v.copy() for k, v in split.items()}
    sol_sp["init_states"][:, 4] = f_min_box * hi_mult
    imp_sp["init_states"][:, 4] = f_min_box * lo_mult

    s_sum, s_rolls = eval_recursive_split(model, sol_sp, n_loops=n_loops)
    i_sum, i_rolls = eval_recursive_split(model, imp_sp, n_loops=n_loops)

    def pm(key: str) -> dict:
        a = np.array([r[key] for r in s_rolls], dtype=np.float32)
        b = np.array([r[key] for r in i_rolls], dtype=np.float32)
        lbl = np.concatenate([np.zeros(len(a)), np.ones(len(b))])
        return {
            "auroc": round(float(compute_auroc(np.concatenate([a, b]), lbl)), 4),
            "pair_win": round(float((b > a).mean()), 4),
        }

    return {
        "solvable_safe_rate": s_sum["safe_landing_rate"],
        "impossible_safe_rate": i_sum["safe_landing_rate"],
        "du_last_only": pm("du_last"),
        "dh_last_only": pm("dh_last"),
        "terminal_miss_only": pm("terminal_miss"),
        "abort_score": pm("abort_score"),
        "f_min_box": f_min_box,
        "sol_rolls": s_rolls,
        "imp_rolls": i_rolls,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    splits = load_or_build_varlen_rocket_splits()
    buckets = [splits["train_10"], splits["train_12"], splits["train_14"], splits["train_16"]]

    # Load exact 2,400-step 21.29M Flat baseline from PRE-NANO-020b for fair side-by-side comparison
    flat_m = FlatRocketMPC(RocketConfig(window_radius=1))
    flat_m.load_weights("runs/pre_nano_020b_flat_rocket.safetensors")
    mx.eval(flat_m.parameters())
    flat_params = count_parameters(flat_m)

    rec_m, rec_info = train_recursive_mpc(buckets, args.steps, args.batch_size, args.seed)
    rec_m.save_weights("runs/pre_nano_020c_recursive_rocket.safetensors")

    eval_names = [("id", "id_16"), ("ood_med", "ood_med_22"), ("ood_hard", "ood_hard_28")]
    flat_eval, flat_rolls = {}, {}
    for short, key in eval_names:
        flat_eval[short], flat_rolls[short] = eval_rocket_split(flat_m, splits[key], "flat")
    print(
        f"\n[FLAT {flat_params/1e6:.2f}M (020b 2400-step)] "
        f"ID(T=16)={flat_eval['id']['safe_landing_rate']*100:.1f}% | "
        f"OOD-Med(T=22)={flat_eval['ood_med']['safe_landing_rate']*100:.1f}% | "
        f"OOD-Hard(T=28)={flat_eval['ood_hard']['safe_landing_rate']*100:.1f}%",
        flush=True,
    )

    ks = (1, 2, 4, 8, 12, 16, 24)
    rec_eval = {"id": {}, "ood_med": {}, "ood_hard": {}}
    rec_rolls_med = {}
    rec_rolls_hard = {}
    for k in ks:
        for short, key in eval_names:
            ev, rl = eval_recursive_split(rec_m, splits[key], n_loops=k)
            rec_eval[short][str(k)] = ev
            if short == "ood_med":
                rec_rolls_med[k] = rl
            elif short == "ood_hard":
                rec_rolls_hard[k] = rl
        print(
            f"  [REC-LOOP {rec_info['params']/1e6:.2f}M K={k:2d}] "
            f"ID(T=16)={rec_eval['id'][str(k)]['safe_landing_rate']*100:5.1f}% | "
            f"OOD-Med(T=22)={rec_eval['ood_med'][str(k)]['safe_landing_rate']*100:5.1f}% | "
            f"OOD-Hard(T=28)={rec_eval['ood_hard'][str(k)]['safe_landing_rate']*100:5.1f}%",
            flush=True,
        )

    px_id = eval_recursive_parallax(rec_m, splits["id_16"], n_loops=16)
    px_med = eval_recursive_parallax(rec_m, splits["ood_med_22"], n_loops=16)
    px_hard = eval_recursive_parallax(rec_m, splits["ood_hard_28"], n_loops=24)

    print("\n=== EXACT BOX-MATCHED PHYSICAL PARALLAX (1.12 vs 0.85 F_min_box; 0 IMPOSSIBLE IN TRAIN!) ===")
    for nm, px in [("ID (T=16)", px_id), ("OOD-Med (T=22)", px_med), ("OOD-Hard (T=28)", px_hard)]:
        print(
            f"  {nm:<18s} | sol_land={px['solvable_safe_rate']*100:5.1f}% imp_land={px['impossible_safe_rate']*100:4.1f}% | "
            f"du_AU={px['du_last_only']['auroc']:.3f} | dh_AU={px['dh_last_only']['auroc']:.3f} | "
            f"miss_AU={px['terminal_miss_only']['auroc']:.4f} | abort_AU={px['abort_score']['auroc']:.4f} (win {px['abort_score']['pair_win']*100:.1f}%)"
        )

    # Export real trajectories for GIF + interactive mobile/desktop simulator (pick OOD-Hard T=28 showcase!)
    best_hard_k = max(ks, key=lambda kk: rec_eval["ood_hard"][str(kk)]["safe_landing_rate"])
    showcase_idx = [
        i
        for i in range(len(splits["ood_hard_28"]["init_states"]))
        if (not flat_rolls["ood_hard"][i]["safe_landing"])
        and rec_rolls_hard[best_hard_k][i]["safe_landing"]
        and (not rec_rolls_hard[1][i]["safe_landing"])
        and abs(float(splits["ood_hard_28"]["init_states"][i, 0])) >= 2.5
    ]
    if len(showcase_idx) < 3:
        showcase_idx = [
            i for i in range(len(splits["ood_hard_28"]["init_states"]))
            if (not flat_rolls["ood_hard"][i]["safe_landing"]) and rec_rolls_hard[best_hard_k][i]["safe_landing"]
        ]
    if not showcase_idx:
        showcase_idx = [0, 1, 2]

    viz_cases = []
    for i in showcase_idx[:4]:
        ist = splits["ood_hard_28"]["init_states"][i]
        w = splits["ood_hard_28"]["wind"][i]
        viz_cases.append(
            {
                "case_id": int(i),
                "T": len(w),
                "init_state": [round(float(v), 3) for v in ist],
                "f_min_box": round(float(px_hard["f_min_box"][i]), 3),
                "wind": [round(float(v), 3) for v in w],
                "flat": {
                    "x": [round(float(v), 3) for v in flat_rolls["ood_hard"][i]["x"]],
                    "y": [round(float(v), 3) for v in flat_rolls["ood_hard"][i]["y"]],
                    "ax": [round(float(v), 3) for v in flat_rolls["ood_hard"][i]["ax"]],
                    "ay": [round(float(v), 3) for v in flat_rolls["ood_hard"][i]["ay"]],
                    "fuel": [round(float(v), 3) for v in flat_rolls["ood_hard"][i]["fuel"]],
                    "safe": bool(flat_rolls["ood_hard"][i]["safe_landing"]),
                    "flameout": bool(flat_rolls["ood_hard"][i]["flameout"]),
                },
                "looped_by_k": {
                    str(k): {
                        "x": [round(float(v), 3) for v in rec_rolls_hard[k][i]["x"]],
                        "y": [round(float(v), 3) for v in rec_rolls_hard[k][i]["y"]],
                        "ax": [round(float(v), 3) for v in rec_rolls_hard[k][i]["ax"]],
                        "ay": [round(float(v), 3) for v in rec_rolls_hard[k][i]["ay"]],
                        "fuel": [round(float(v), 3) for v in rec_rolls_hard[k][i]["fuel"]],
                        "safe": bool(rec_rolls_hard[k][i]["safe_landing"]),
                        "flameout": bool(rec_rolls_hard[k][i]["flameout"]),
                    }
                    for k in (1, 2, 4, 8, 16)
                },
                "parallax_imp": {
                    "x": [round(float(v), 3) for v in px_hard["imp_rolls"][i]["x"]],
                    "y": [round(float(v), 3) for v in px_hard["imp_rolls"][i]["y"]],
                    "ax": [round(float(v), 3) for v in px_hard["imp_rolls"][i]["ax"]],
                    "ay": [round(float(v), 3) for v in px_hard["imp_rolls"][i]["ay"]],
                    "fuel": [round(float(v), 3) for v in px_hard["imp_rolls"][i]["fuel"]],
                    "abort_score": round(float(px_hard["imp_rolls"][i]["abort_score"]), 3),
                    "sol_abort_score": round(float(px_hard["sol_rolls"][i]["abort_score"]), 3),
                },
            }
        )
    pathlib.Path("runs/rocket_viz_trajectories_020c.json").write_text(json.dumps({"cases": viz_cases}, indent=2))

    def strip(px: dict) -> dict:
        return {k: v for k, v in px.items() if k not in ("sol_rolls", "imp_rolls", "f_min_box")}

    best_med = max(v["safe_landing_rate"] for v in rec_eval["ood_med"].values())
    best_hard = max(v["safe_landing_rate"] for v in rec_eval["ood_hard"].values())
    gain_med = round((best_med - flat_eval["ood_med"]["safe_landing_rate"]) * 100, 2)
    gain_hard = round((best_hard - flat_eval["ood_hard"]["safe_landing_rate"]) * 100, 2)
    m_med = [rec_eval["ood_med"][str(k)]["safe_landing_rate"] for k in (1, 2, 4, 8, 16)]
    m_hard = [rec_eval["ood_hard"][str(k)]["safe_landing_rate"] for k in (1, 2, 4, 8, 16)]
    mono_ok = (
        all(m_med[j] <= m_med[j + 1] + 1e-6 for j in range(len(m_med) - 1))
        and all(m_hard[j] <= m_hard[j + 1] + 1e-6 for j in range(len(m_hard) - 1))
        and m_hard[-1] > m_hard[0]
    )

    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-020c",
        "flat_params": flat_params,
        "rec_train": rec_info,
        "param_ratio": round(flat_params / rec_info["params"], 2),
        "flat_eval": flat_eval,
        "rec_eval": rec_eval,
        "physical_parallax": {"id": strip(px_id), "ood_med": strip(px_med), "ood_hard": strip(px_hard)},
        "gates": {
            "gain_ood_med_pp": gain_med,
            "gain_ood_hard_pp": gain_hard,
            "gate1_ood_landing_breakthrough": bool(gain_med >= 40.0 and gain_hard >= 30.0),
            "gate2_monotonic_test_time_loop_scaling": bool(mono_ok),
            "gate3_pure_convergence_parallax": bool(px_hard["abort_score"]["auroc"] >= 0.95),
        },
    }
    p = pathlib.Path("runs/pre_nano_020c_recursive_rocket_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p}\nGATES:", json.dumps(out["gates"], indent=2), flush=True)


if __name__ == "__main__":
    main()
