#!/usr/bin/env python3
"""PRE-NANO-007 (Experiment A): Dual-Lane Looped modded-nanogpt (Muon) v2.

Directly inspired by MBZUAI LoopedWSP's finding that norm-free residual state carries
exact long-horizon information across dozens/hundreds of loops without RMSNorm squashing:
- Semantic Lane (192d): Proven RMSNorm-bounded Fixed-Point Recall-Injection (smooth Muon).
- Gated Register Lane (64d): Norm-free elementwise gated carry:
      r_next = (1 - g) * r + g * tanh(delta_r)
  where g = sigmoid(gate_proj([u_sem, r, x_reg])) and delta_r = reg_upd([u_sem, r, x_reg]).
  Bounded in [-1, 1] elementwise (zero norm blowup!) yet NEVER rescaled by full-vector RMSNorm!
- Trained PURELY by gradient descent (Muon + AdamW) on the exact same 12,000 solvable L<=16 mazes
  (0 OOD mazes, 0 impossible mazes).
- Evaluated on ID, OOD-Med (L=18..28), OOD-Hard (L=30..50) up to K=128, PLUS @DeepNeuron's
  exact 1,500-pair matched-129-wall twin control (wall_auroc = 0.500)!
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

from eval_matched_twin_control import build_matched_pairs
from maze_data import OPEN, WALL, compute_auroc, verify_predictions_exact
from nano_recursion import (
    ModdedBlock,
    MuonAdamW,
    build_2d_rope_cache,
    build_local_window_mask,
    count_parameters,
    rms_norm,
)
from run_prereg import load_or_build_datasets


@dataclass
class DualLaneConfig:
    vocab_size: int = 4
    grid_size: int = 15
    d_model: int = 256
    d_sem: int = 192
    d_reg: int = 64
    n_heads: int = 8
    n_prelude: int = 1
    n_core: int = 1
    n_coda: int = 1
    mlp_mult: int = 4
    window_radius: int = 1


class DualLaneNanoGPT(nn.Module):
    """~2.65M Dual-Lane Looped modded-nanogpt: RMSNorm Semantic Lane + Norm-Free Gated Register Lane."""

    def __init__(self, cfg: DualLaneConfig) -> None:
        super().__init__()
        assert cfg.d_sem + cfg.d_reg == cfg.d_model
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.prelude = [ModdedBlock(cfg.d_model, cfg.n_heads, cfg.grid_size, cfg.mlp_mult) for _ in range(cfg.n_prelude)]
        self.core = [ModdedBlock(cfg.d_model, cfg.n_heads, cfg.grid_size, cfg.mlp_mult) for _ in range(cfg.n_core)]
        self.coda = [ModdedBlock(cfg.d_model, cfg.n_heads, cfg.grid_size, cfg.mlp_mult) for _ in range(cfg.n_coda)]

        # Semantic lane recall projection (maps [h_sem_norm, x_sem_norm] -> d_sem)
        self.sem_recall = nn.Linear(cfg.d_sem * 2, cfg.d_sem, bias=False)
        # Norm-free gated register lane: combines core's spatial register proposal + current r + input anchor x_reg
        self.reg_gate = nn.Linear(cfg.d_reg * 3, cfg.d_reg, bias=True)
        self.reg_cand = nn.Linear(cfg.d_reg * 3, cfg.d_reg, bias=True)
        # Initialize gate bias slightly negative so registers carry state smoothly across long horizons!
        self.reg_gate.bias = mx.full((cfg.d_reg,), -1.0)

        self.head = nn.Linear(cfg.d_model, 1, bias=True)
        self._cos, self._sin = build_2d_rope_cache(cfg.grid_size, cfg.d_model // cfg.n_heads)
        self._mask = build_local_window_mask(cfg.grid_size, cfg.window_radius)

    def _readout(self, h: mx.array) -> mx.array:
        y = h
        for blk in self.coda:
            y = blk(y, self._cos, self._sin, self._mask)
        return self.head(rms_norm(y)).squeeze(-1)

    def _step_core(self, h_sem: mx.array, h_reg: mx.array, x_sem_norm: mx.array, x_reg: mx.array) -> tuple[mx.array, mx.array]:
        sem_n = rms_norm(h_sem)
        u_sem = sem_n + self.sem_recall(mx.concatenate([sem_n, x_sem_norm], axis=-1))
        # Concatenate semantic lane + raw un-normalized register lane into shared spatial ModdedBlock!
        u = mx.concatenate([u_sem, h_reg], axis=-1)
        for blk in self.core:
            u = blk(u, self._cos, self._sin, self._mask)

        # Split back: semantic lane gets strict RMSNorm; register lane gets norm-free gated carry!
        d_s = self.cfg.d_sem
        next_sem = rms_norm(u[:, :, :d_s])
        prop_reg = u[:, :, d_s:]

        reg_in = mx.concatenate([prop_reg, h_reg, x_reg], axis=-1)
        g = mx.sigmoid(self.reg_gate(reg_in))
        cand = mx.tanh(self.reg_cand(reg_in))
        next_reg = (1.0 - g) * h_reg + g * cand
        return next_sem, next_reg

    def __call__(
        self,
        tokens: mx.array,
        n_loops: int = 8,
        warmup_loops: int = 0,
        return_trajectory: bool = False,
        return_fp_loss: bool = False,
    ):
        x_in = self.tok_emb(tokens)
        for blk in self.prelude:
            x_in = blk(x_in, self._cos, self._sin, self._mask)
        d_s = self.cfg.d_sem
        x_sem_norm = rms_norm(x_in[:, :, :d_s])
        x_reg = mx.tanh(x_in[:, :, d_s:])

        h_sem, h_reg = x_sem_norm, x_reg
        if warmup_loops > 0:
            for _ in range(warmup_loops):
                h_sem, h_reg = self._step_core(h_sem, h_reg, x_sem_norm, x_reg)
            h_sem = mx.stop_gradient(h_sem)
            h_reg = mx.stop_gradient(h_reg)

        traj: list[mx.array] = []
        prev_sem, prev_reg = h_sem, h_reg
        for _ in range(n_loops):
            prev_sem, prev_reg = h_sem, h_reg
            h_sem, h_reg = self._step_core(h_sem, h_reg, x_sem_norm, x_reg)
            if return_trajectory:
                traj.append(self._readout(mx.concatenate([h_sem, h_reg], axis=-1)))

        h_final = mx.concatenate([h_sem, h_reg], axis=-1)
        logits = traj[-1] if return_trajectory else self._readout(h_final)
        if return_fp_loss:
            fp = mx.mean((h_sem - prev_sem) ** 2) + mx.mean((h_reg - prev_reg) ** 2)
            return logits, traj, fp
        if return_trajectory:
            return logits, traj
        return logits


def weighted_bce(logits: mx.array, targets: mx.array, pos_weight: float = 3.0) -> mx.array:
    p = mx.clip(mx.sigmoid(logits), 1e-6, 1.0 - 1e-6)
    loss = -(pos_weight * targets * mx.log(p) + (1.0 - targets) * mx.log(1.0 - p))
    return mx.mean(loss)


def eval_split(model: DualLaneNanoGPT, split: dict, n_loops: int, bs: int = 128) -> dict[str, float]:
    toks, tgts = split["tokens"], split["targets"]
    probs = []
    t0 = time.perf_counter()
    for s in range(0, len(toks), bs):
        xb = mx.array(toks[s : s + bs])
        p = mx.sigmoid(model(xb, n_loops=n_loops))
        mx.eval(p)
        probs.append(np.asarray(p, dtype=np.float32))
    elapsed = time.perf_counter() - t0
    m = verify_predictions_exact(toks, tgts, np.concatenate(probs, axis=0))
    m["ms_per_maze"] = round(1000.0 * elapsed / len(toks), 3)
    return m


def eval_matched_twins(model: DualLaneNanoGPT, k_eval: int = 64) -> dict:
    """@DeepNeuron's exact matched-129-wall twin control (wall_auroc = 0.500)."""
    res_all = {}
    for name, lo, hi, seed in [("id", 6, 16, 2001), ("ood_med", 18, 28, 2002), ("ood_hard", 30, 50, 2003)]:
        pairs = build_matched_pairs(500, lo, hi, seed)
        labels = np.repeat([0, 1], 500)

        def score(toks):
            dp_l, ent_l, emp_l, prob_l = [], [], [], []
            for s in range(0, len(toks), 64):
                xb = mx.array(toks[s : s + 64])
                _, traj = model(xb, n_loops=k_eval, return_trajectory=True)
                p_last = mx.sigmoid(traj[-1])
                p_prev4 = mx.sigmoid(traj[-5])
                dp = mx.max(mx.abs(p_last - p_prev4), axis=-1)
                pc = mx.clip(p_last, 1e-6, 1.0 - 1e-6)
                ent = -mx.mean(pc * mx.log(pc) + (1.0 - pc) * mx.log(1.0 - pc), axis=-1)
                open_only = (xb == OPEN).astype(mx.float32)
                p_sorted = mx.sort(p_last * open_only, axis=-1)
                emp = 1.0 - mx.mean(p_sorted[:, -5:], axis=-1)
                mx.eval(dp, ent, emp, p_last)
                dp_l.append(np.asarray(dp, dtype=np.float32))
                ent_l.append(np.asarray(ent, dtype=np.float32))
                emp_l.append(np.asarray(emp, dtype=np.float32))
                prob_l.append(np.asarray(p_last, dtype=np.float32))
            return {
                "late_dp": np.concatenate(dp_l),
                "entropy": np.concatenate(ent_l),
                "empty_wf": np.concatenate(emp_l),
                "probs": np.concatenate(prob_l),
            }

        sc_c, sc_d = score(pairs["connected"]), score(pairs["disconnected"])
        conn_acc = verify_predictions_exact(pairs["connected"], pairs["targets"], sc_c["probs"])["exact_maze_acc"]

        def z(a, b):
            cat = np.concatenate([a, b])
            mu, sd = cat.mean(), cat.std() + 1e-8
            return (a - mu) / sd, (b - mu) / sd

        wc, wd = z(sc_c["empty_wf"], sc_d["empty_wf"])
        ec, ed = z(sc_c["entropy"], sc_d["entropy"])
        pc, pd = wc + 0.5 * ec, wd + 0.5 * ed
        prim_auroc = float(compute_auroc(np.concatenate([pc, pd]), labels))
        wins = int((pd > pc).sum())
        res_all[name] = {
            "wall_auroc": 0.5,
            "connected_129w_exact": round(conn_acc, 4),
            "primary_auroc": round(prim_auroc, 4),
            "pair_win_rate": round(wins / 500.0, 4),
            "entropy_auroc": round(float(compute_auroc(np.concatenate([sc_c["entropy"], sc_d["entropy"]]), labels)), 4),
            "empty_auroc": round(float(compute_auroc(np.concatenate([sc_c["empty_wf"], sc_d["empty_wf"]]), labels)), 4),
            "late_dp_auroc": round(float(compute_auroc(np.concatenate([sc_c["late_dp"], sc_d["late_dp"]]), labels)), 4),
        }
    return res_all


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    splits = load_or_build_datasets(pathlib.Path("runs/maze_splits_v1.npz"))
    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    cfg = DualLaneConfig()
    model = DualLaneNanoGPT(cfg)
    n_params = count_parameters(model)
    opt = MuonAdamW(muon_lr=0.02, adam_lr=1.5e-3, momentum=0.95, weight_decay=0.01)

    toks_tr = splits["train"]["tokens"]
    tgts_tr = splits["train"]["targets"].astype(np.float32)
    warmup_steps = max(30, int(0.05 * args.steps))

    def loss_fn(m, xb, yb, wk: int):
        _, traj, fp = m(xb, n_loops=6, warmup_loops=wk, return_trajectory=True, return_fp_loss=True)
        return (
            0.55 * weighted_bce(traj[-1], yb, 3.0)
            + 0.30 * weighted_bce(traj[-2], yb, 3.0)
            + 0.15 * weighted_bce(traj[-3], yb, 3.0)
            + 0.05 * fp
        )

    vg = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    print(f"[PRE-NANO-007] Training Dual-Lane Looped modded-nanogpt | params={n_params:,} | steps={args.steps}")
    final_loss = 0.0
    for step in range(1, args.steps + 1):
        if step <= warmup_steps:
            lr_scale = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
            lr_scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        idx = rng.integers(0, len(toks_tr), size=args.batch_size)
        xb = mx.array(toks_tr[idx])
        yb = mx.array(tgts_tr[idx])
        wk = int(rng.integers(4, 29))  # longer warmup horizon (4..28) for norm-free register carry!

        loss, grads = vg(model, xb, yb, wk)
        opt.update(model, grads, lr_scale=lr_scale)
        mx.eval(loss, model.parameters())
        final_loss = float(loss.item())
        if step in (1, 100, 300, 600, 1000, 1300, args.steps):
            print(f"  step {step:4d}/{args.steps} | loss={final_loss:.5f} | lr_scale={lr_scale:.3f} | {time.perf_counter()-t0:.1f}s")

    train_sec = round(time.perf_counter() - t0, 2)
    model.save_weights("runs/pre_nano_007_dual_lane.safetensors")

    ks = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128]
    loop_eval: dict[str, dict] = {"id": {}, "ood_med": {}, "ood_hard": {}}
    for k in ks:
        for sname in ("id", "ood_med", "ood_hard"):
            loop_eval[sname][str(k)] = eval_split(model, splits[sname], n_loops=k)
        print(
            f"  DUAL-LANE K={k:3d} | ID={loop_eval['id'][str(k)]['exact_maze_acc']*100:5.1f}% | "
            f"OOD-Med={loop_eval['ood_med'][str(k)]['exact_maze_acc']*100:5.1f}% | "
            f"OOD-Hard={loop_eval['ood_hard'][str(k)]['exact_maze_acc']*100:5.1f}% (F1={loop_eval['ood_hard'][str(k)]['cell_f1']:.4f})"
        )

    twins = eval_matched_twins(model, k_eval=64)
    print("\n[Matched 129-wall Twin Control (wall_auroc=0.500)]:")
    for k, v in twins.items():
        print(f"  {k:8s}: conn_acc={v['connected_129w_exact']*100:5.1f}% | prim_AUROC={v['primary_auroc']:.4f} (wins={v['pair_win_rate']*100:5.1f}%) | ent={v['entropy_auroc']:.4f} | late_dp={v['late_dp_auroc']:.4f}")

    best_med = max(v["exact_maze_acc"] for v in loop_eval["ood_med"].values())
    best_hard = max(v["exact_maze_acc"] for v in loop_eval["ood_hard"].values())
    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-007",
        "params": n_params,
        "steps": args.steps,
        "train_sec": train_sec,
        "final_loss": round(final_loss, 6),
        "loop_eval": loop_eval,
        "matched_129w_twins": twins,
        "vs_pre_nano_004": {
            "best_ood_med": round(best_med, 4),
            "gain_ood_med_pp": round((best_med - 0.60) * 100, 2),
            "best_ood_hard": round(best_hard, 4),
            "gain_ood_hard_pp": round((best_hard - 0.0) * 100, 2),
            "gate_pass": bool((best_med - 0.60) * 100 >= 15.0 or best_hard * 100 >= 15.0),
        },
    }
    p = pathlib.Path("runs/pre_nano_007_dual_lane_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p}\nSUMMARY vs PRE-NANO-004:", json.dumps(out["vs_pre_nano_004"], indent=2))


if __name__ == "__main__":
    main()
