#!/usr/bin/env python3
"""PRE-NANO-030 Upgrade 2: 3-Seed DiracLoopMaze Horizon-Dial Probe + Symmetric Multi-View JEPA Maze.

Part 2a (Zero-Retraining Mechanistic Probe on saved Track 4 DiracLoopMaze checkpoints, seeds 42, 123, 777):
  - Tests whether Paper 1's strict leak-free Probe100 -> Held400 / Hard500 attention-head Horizon-Dial
    unlocks OOD-Hard (L=30..50) on DiracLoopMaze (proving whether DiracLoopMaze ALREADY learned the
    universal wavefront algorithm underneath a suppressor head!).

Part 2b (Symmetric Bidirectional Multi-View JEPA-Dirac-Loop on 15x15 Mazes, L<=16 train only!):
  - Uses exact Start <-> Goal endpoint reversal (swap token 2 <-> 3) as two complementary views of
    the EXACT SAME shortest path (zero longer paths beyond L<=16!).
  - Controlled matched-view comparison (seed 42, 1200 steps, L<=16 only):
      `sym_mv_ce` (CE on both Start->Goal and Goal->Start) vs
      `sym_mv_jepa` (exact same views + EMA target latent alignment + VICReg)!
  - Tests whether Symmetric Multi-View JEPA breaks Maze Horizon Interference zero-surgery!
"""
from __future__ import annotations

import datetime
import json
import math
import pathlib
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from maze_data import verify_predictions_exact
from nano_recursion import MuonAdamW, count_parameters, rms_norm
from run_pre_nano_030_track1_jepa_dirac_sudoku import JEPAPredictor, vicreg_loss
from run_pre_nano_030_track4_dirac_maze import (
    DiracLoopMaze,
    build_grid_dirac_topology,
    eval_dirac_maze,
    eval_dirac_twins_129w,
)
from run_prereg import bce_with_logits, load_or_build_datasets

ROOT = pathlib.Path(__file__).resolve().parent


def apply_dirac_maze_knobs(model: DiracLoopMaze, orig: dict[str, np.ndarray], knobs: dict[str, float]) -> None:
    pw = orig["proj"].copy()
    hd = pw.shape[1] // 8
    for h in range(8):
        pw[:, h * hd : (h + 1) * hd] *= knobs[f"head_{h}"]
    model.core[0].proj.weight = mx.array(pw)
    model.core[0].dwconv.weight = mx.array(orig["dwconv"] * knobs["dwconv"])
    model.core[0].fc2.weight = mx.array(orig["fc2"] * knobs["fc2"])
    model.recall_proj.weight = mx.array(orig["recall"] * knobs["recall"])


def probe_dirac_maze_dial(topo: dict[str, np.ndarray], splits: dict) -> dict:
    print("\n================ [UPGRADE 2a: 3-SEED DIRAC-LOOP MAZE ZERO-RETRAINING HORIZON-DIAL] ================", flush=True)
    probe_t, probe_y = splits["ood_med"]["tokens"][:100], splits["ood_med"]["targets"][:100]
    held_t, held_y = splits["ood_med"]["tokens"][100:], splits["ood_med"]["targets"][100:]
    id_t, id_y = splits["id"]["tokens"], splits["id"]["targets"]
    hard_t, hard_y = splits["ood_hard"]["tokens"], splits["ood_hard"]["targets"]

    per_seed = {}
    for sd in (42, 123, 777):
        model = DiracLoopMaze(topo=topo, d_model=256, n_heads=8, d_e=32)
        model.load_weights(str(ROOT / "runs" / f"pre_nano_030_dirac_maze_seed{sd}.safetensors"))
        mx.eval(model.parameters())
        orig = {
            "proj": np.asarray(model.core[0].proj.weight).copy(),
            "dwconv": np.asarray(model.core[0].dwconv.weight).copy(),
            "fc2": np.asarray(model.core[0].fc2.weight).copy(),
            "recall": np.asarray(model.recall_proj.weight).copy(),
        }
        base_knobs = {f"head_{h}": 1.0 for h in range(8)}
        base_knobs.update({"dwconv": 1.0, "fc2": 1.0, "recall": 1.0})

        def acc(t, y, k=128) -> float:
            r, _, _ = eval_dirac_maze(model, t, y, ks=(k,), use_taps=False)
            return r[str(k)]

        base_p = acc(probe_t, probe_y, k=96)
        head_deltas = {}
        for h in range(8):
            kb = dict(base_knobs)
            kb[f"head_{h}"] = 0.0
            apply_dirac_maze_knobs(model, orig, kb)
            head_deltas[f"head_{h}"] = round(acc(probe_t, probe_y, k=96) - base_p, 4)

        sorted_h = sorted(range(8), key=lambda h: head_deltas[f"head_{h}"], reverse=True)
        top_sup = sorted_h[0]
        helpers = [h for h in range(8) if head_deltas[f"head_{h}"] <= -0.15]

        best_k = dict(base_knobs)
        best_s = base_p
        for sup_s in (0.0, 0.05, 0.2, 0.5):
            for sup2_s in (1.0, 0.05, 0.25):
                for h_b in (1.0, 1.2, 1.4):
                    cand = dict(base_knobs)
                    cand[f"head_{top_sup}"] = sup_s
                    if head_deltas[f"head_{sorted_h[1]}"] > 0.0:
                        cand[f"head_{sorted_h[1]}"] = sup2_s
                    for hh in helpers[:3]:
                        cand[f"head_{hh}"] = h_b
                    apply_dirac_maze_knobs(model, orig, cand)
                    ap = acc(probe_t, probe_y, k=128)
                    if ap > best_s + 1e-6 and acc(id_t[:100], id_y[:100], k=64) >= 0.99:
                        best_s = ap
                        best_k = dict(cand)

        for h in range(8):
            cur = best_k[f"head_{h}"]
            for v in (0.0, 0.05, 0.25, 0.5, 1.0, 1.25, 1.5):
                if abs(v - cur) < 1e-6:
                    continue
                cand = dict(best_k)
                cand[f"head_{h}"] = v
                apply_dirac_maze_knobs(model, orig, cand)
                ap = acc(probe_t, probe_y, k=128)
                if ap > best_s + 1e-6 and acc(id_t[:100], id_y[:100], k=64) >= 0.99:
                    best_s = ap
                    best_k = dict(cand)

        apply_dirac_maze_knobs(model, orig, best_k)
        d_id = acc(id_t, id_y, k=64)
        d_held = acc(held_t, held_y, k=128)
        d_hard = acc(hard_t, hard_y, k=128)
        d_hard192 = acc(hard_t, hard_y, k=192)
        d_tw = eval_dirac_twins_129w(model, hard_t, hard_y, k=128)["auroc"]
        print(
            f"  [DIRAC-MAZE DIAL s={sd}] top_sup=head_{top_sup} ({head_deltas[f'head_{top_sup}']*100:+.1f} pp) | "
            f"ID={d_id*100:.1f}% | Held400={d_held*100:.1f}% | Hard500 K128={d_hard*100:.1f}% K192={d_hard192*100:.1f}% | 129w Hard AU={d_tw:.4f}",
            flush=True,
        )
        per_seed[str(sd)] = {
            "top_sup": f"head_{top_sup}",
            "top_sup_delta_pp": round(head_deltas[f"head_{top_sup}"] * 100.0, 2),
            "head_deltas": head_deltas,
            "dial_id": d_id,
            "dial_held400": d_held,
            "dial_hard500_k128": d_hard,
            "dial_hard500_k192": d_hard192,
            "dial_twins_hard_auroc": d_tw,
        }
    return per_seed


def swap_start_goal(tokens: np.ndarray) -> np.ndarray:
    """Exact maze symmetry: swap START (2) <-> GOAL (3), preserving the exact same shortest path!"""
    out = tokens.copy()
    m2 = tokens == 2
    m3 = tokens == 3
    out[m2] = 3
    out[m3] = 2
    return out


class JEPADiracLoopMaze(DiracLoopMaze):
    def __init__(self, topo: dict[str, np.ndarray], d_model: int = 256, n_heads: int = 8, d_e: int = 32) -> None:
        super().__init__(topo=topo, d_model=d_model, n_heads=n_heads, d_e=d_e)
        self.jepa_pred = JEPAPredictor(d_model=d_model, d_hid=d_model)

    def forward_with_latent(self, tokens: mx.array, n_loops: int = 5, warmup_loops: int = 0):
        B = tokens.shape[0]
        x0_norm = self._encode_prelude(tokens)
        h = x0_norm
        e = mx.zeros((B, self.n_edges, self.d_e), dtype=mx.float32)
        if warmup_loops > 0:
            for _ in range(warmup_loops):
                h, e = self._step(h, e, x0_norm)
            h, e = mx.stop_gradient(h), mx.stop_gradient(e)
        traj = []
        prev_h, prev_e = h, e
        for _ in range(n_loops):
            prev_h, prev_e = h, e
            h, e = self._step(h, e, x0_norm)
            traj.append(self._readout(h))
        fp = mx.mean((h - prev_h) ** 2) + 0.25 * mx.mean((e - prev_e) ** 2)
        return traj, fp, h


def copy_ema(src: nn.Module, dst: nn.Module, tau: float = 0.99) -> None:
    sf = dict(tree_flatten(src.parameters()))
    df = dict(tree_flatten(dst.parameters()))
    dst.update(tree_unflatten([(k, tau * df[k] + (1.0 - tau) * sf[k]) for k in sf]))


def run_sym_maze_arm(topo: dict[str, np.ndarray], splits: dict, use_jepa: bool, steps: int = 1200, seed: int = 42) -> dict:
    name = "sym_mv_jepa" if use_jepa else "sym_mv_ce"
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = JEPADiracLoopMaze(topo=topo)
    ema_t = JEPADiracLoopMaze(topo=topo) if use_jepa else None
    if ema_t is not None:
        copy_ema(model, ema_t, tau=0.0)
        mx.eval(ema_t.parameters())

    opt = MuonAdamW(muon_lr=0.02, adam_lr=1.5e-3, weight_decay=0.01)
    toks = splits["train"]["tokens"]
    tgts = splits["train"]["targets"]
    N = len(toks)
    warmup = max(30, steps // 10)
    eff_bs = 32  # 32x2 = 64 views/step matched to bs=64!

    def loss_ce(m: JEPADiracLoopMaze, x1: mx.array, x2: mx.array, y: mx.array, wk: int):
        t1, fp1, _ = m.forward_with_latent(x1, n_loops=5, warmup_loops=wk)
        t2, fp2, _ = m.forward_with_latent(x2, n_loops=5, warmup_loops=wk)
        l1 = 0.55 * bce_with_logits(t1[-1], y) + 0.30 * bce_with_logits(t1[-2], y) + 0.15 * bce_with_logits(t1[-3], y) + 0.05 * fp1
        l2 = 0.55 * bce_with_logits(t2[-1], y) + 0.30 * bce_with_logits(t2[-2], y) + 0.15 * bce_with_logits(t2[-3], y) + 0.05 * fp2
        return 0.5 * (l1 + l2)

    def loss_jepa(m: JEPADiracLoopMaze, x1: mx.array, x2: mx.array, y: mx.array, h1_t: mx.array, h2_t: mx.array, wk: int, jw: float):
        t1, fp1, h1 = m.forward_with_latent(x1, n_loops=5, warmup_loops=wk)
        t2, fp2, h2 = m.forward_with_latent(x2, n_loops=5, warmup_loops=wk)
        l1 = 0.55 * bce_with_logits(t1[-1], y) + 0.30 * bce_with_logits(t1[-2], y) + 0.15 * bce_with_logits(t1[-3], y) + 0.05 * fp1
        l2 = 0.55 * bce_with_logits(t2[-1], y) + 0.30 * bce_with_logits(t2[-2], y) + 0.15 * bce_with_logits(t2[-3], y) + 0.05 * fp2
        p1, p2 = m.jepa_pred(h1), m.jepa_pred(h2)
        jepa_l = 0.5 * (mx.mean((p1 - h2_t) ** 2) + mx.mean((p2 - h1_t) ** 2))
        vreg = 0.5 * (vicreg_loss(h1) + vicreg_loss(h2))
        return 0.5 * (l1 + l2) + jw * (jepa_l + 0.08 * vreg)

    vg_ce = nn.value_and_grad(model, loss_ce)
    vg_jp = nn.value_and_grad(model, loss_jepa)
    t0 = time.perf_counter()
    print(f"\n================ [UPGRADE 2b: MAZE {name} (Start<->Goal Views, L<=16)] ================", flush=True)
    fl = 0.0
    for step in range(1, steps + 1):
        lr_s = step / warmup if step <= warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))
        idx = rng.integers(0, N, size=eff_bs)
        x1_np = toks[idx]
        x2_np = swap_start_goal(x1_np)
        x1, x2, yb = mx.array(x1_np), mx.array(x2_np), mx.array(tgts[idx])
        wk = int(rng.integers(4, 19))
        if use_jepa:
            assert ema_t is not None
            _, _, h1t = ema_t.forward_with_latent(x1, n_loops=1, warmup_loops=wk + 4)
            _, _, h2t = ema_t.forward_with_latent(x2, n_loops=1, warmup_loops=wk + 4)
            jw = 0.15 * min(1.0, step / max(1.0, 0.10 * steps))
            loss, grads = vg_jp(model, x1, x2, yb, mx.stop_gradient(h1t), mx.stop_gradient(h2t), wk, jw)
        else:
            loss, grads = vg_ce(model, x1, x2, yb, wk)
        opt.update(model, grads, lr_scale=lr_s)
        if use_jepa and ema_t is not None:
            copy_ema(model, ema_t, tau=0.99)
        mx.eval(loss, model.parameters())
        fl = float(loss.item())
        if step in (1, 400, 800, steps):
            print(f"  [{name}] step {step:4d}/{steps} | loss={fl:.5f} | {time.perf_counter()-t0:.1f}s", flush=True)

    sec = round(time.perf_counter() - t0, 1)
    id_r, _, _ = eval_dirac_maze(model, splits["id"]["tokens"], splits["id"]["targets"], ks=(64,), use_taps=False)
    med_r, _, _ = eval_dirac_maze(model, splits["ood_med"]["tokens"][100:], splits["ood_med"]["targets"][100:], ks=(64, 96, 128), use_taps=False)
    hard_r, _, _ = eval_dirac_maze(model, splits["ood_hard"]["tokens"], splits["ood_hard"]["targets"], ks=(96, 128, 192), use_taps=False)
    tw_m = eval_dirac_twins_129w(model, splits["ood_med"]["tokens"], splits["ood_med"]["targets"], k=128)
    print(
        f"  [{name} ZERO-SURGERY] ID={id_r['64']*100:.1f}% | Held400(K128)={med_r['128']*100:.1f}% | "
        f"Hard500(K128/192)={hard_r['128']*100:.1f}%/{hard_r['192']*100:.1f}% | 129w Med AU={tw_m['auroc']:.4f} ({sec}s)",
        flush=True,
    )
    return {
        "name": name,
        "train_sec": sec,
        "final_loss": round(fl, 5),
        "id_k64": id_r["64"],
        "held400": med_r,
        "hard500": hard_r,
        "twins_129w_med": tw_m,
    }


def main() -> None:
    t0 = time.perf_counter()
    topo = build_grid_dirac_topology(15)
    splits = load_or_build_datasets(ROOT / "runs" / "maze_splits_v1.npz")

    dial_res = probe_dirac_maze_dial(topo, splits)
    ce_res = run_sym_maze_arm(topo, splits, use_jepa=False, steps=1200, seed=42)
    jepa_res = run_sym_maze_arm(topo, splits, use_jepa=True, steps=1200, seed=42)

    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "upgrade2a_dirac_maze_3seed_dial": dial_res,
        "upgrade2b_sym_mv_ce": ce_res,
        "upgrade2b_sym_mv_jepa": jepa_res,
        "total_sec": round(time.perf_counter() - t0, 1),
    }
    p = ROOT / "runs" / "pre_nano_030_upgrade2_maze_sym_jepa.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p} ({out['total_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
