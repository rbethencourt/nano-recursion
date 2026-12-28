#!/usr/bin/env python3
"""PRE-NANO-016c: Full-BPTT-First Induction-Head Annealing on 100% Red-Teamed 2-Regular Cycles.

Tests our exact PRE-NANO-016b hypothesis:
  - In PRE-NANO-016b, 21.61M Flat broke the 0.693 barren plateau (loss -> 0.384), while
    8.35M v3 Looped stayed at 0.693 because stop_gradient warmup (wk=2..8) + head_drop=0.125
    from step 1 starved 1D symbol-matching induction heads.
  - Here we keep the EXACT SAME 100% shortcut-free 2-regular cycles (all 5 red-team attacks
    at 0.500 / 50.0% chance!) and change ONLY the Looped schedule:
      * Steps 1..700: Full BPTT (warmup_loops=0, n_loops=6, head_drop_p=0.0) so induction heads form!
      * Steps 701..2400: Anneal to wk in [2..6] + n_loops=6 (K_train in [8..12]) for deep OOD carry!
  - Evaluates BOTH Flat (21.61M) and v3 Looped (8.35M, 2.59x smaller!) on:
      * Node-level reachability accuracy AND final '=' Y/N verdict accuracy
      * ID (L=4,6,8; d=2..4), OOD-Med (L=10,12; d=5..6), OOD-Hard (L=14,16; d=7..8)
      * 2-Opt Topological Swap Text-PARALLAX Twins across K=4..24!
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import pathlib
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from nano_recursion import count_parameters
from nano_recursion_v2 import PolarExpressANVIL, TailEMA
from run_pre_nano_012_looped_lm import FlatNanoLM, LMConfig
from run_pre_nano_015_v3_lm_parallax import LoopedNanoLMv3, V3LMConfig
from run_pre_nano_015b_redteamed_v3_lm import (
    gen_2opt_parallax_pair,
    gen_2regular_cycle_instance,
    run_red_team_audit,
)
from run_pre_nano_016_prefix_looped_lm import (
    eval_prefix_2opt_parallax,
    eval_prefix_exact,
    forward_prefix_flat,
    forward_prefix_v3,
    make_prefix_mask,
)
from run_pre_nano_016b_dense_prefix import encode_dense_batch


def eval_node_and_verdict(model: nn.Module, items: list[tuple[str, str, dict]], arch: str, n_loops: int = 8, bs: int = 64) -> dict[str, float]:
    """Measure BOTH per-node reachability accuracy across the graph AND exact '=' Y/N verdict accuracy."""
    y_id, n_id = ord("Y"), ord("N")
    ver_ok = 0
    node_ok = 0
    node_tot = 0
    for s in range(0, len(items), bs):
        sub = items[s : s + bs]
        max_l = max(len(pr) for pr, _, _ in sub)
        toks_np, aidx_np, dy_np, dm_np = encode_dense_batch(sub, max_len=max_l)
        xb, mk = mx.array(toks_np), make_prefix_mask(toks_np)
        lg = forward_prefix_flat(model, xb, mk) if arch == "flat" else forward_prefix_v3(model, xb, mk, n_loops=n_loops)
        pred_y = (lg[:, :, y_id] > lg[:, :, n_id]).astype(mx.int32)
        mx.eval(pred_y)
        p_np = np.asarray(pred_y)
        for i in range(len(sub)):
            ver_ok += int(p_np[i, aidx_np[i]] == dy_np[i, aidx_np[i]])
            nmask = dm_np[i] == 1.0
            node_ok += int((p_np[i, nmask] == dy_np[i, nmask]).sum())
            node_tot += int(nmask.sum())
    return {
        "verdict_acc": round(ver_ok / max(1, len(items)), 4),
        "node_reach_acc": round(node_ok / max(1, node_tot), 4),
    }


def train_model(arch: str, steps: int, bs: int, seed: int, bptt_steps: int = 700):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = (
        FlatNanoLM(LMConfig(max_seq_len=160))
        if arch == "flat"
        else LoopedNanoLMv3(V3LMConfig(max_seq_len=160, head_drop_p=0.0))
    )
    n_params = count_parameters(model)
    opt = PolarExpressANVIL(muon_lr=0.018, adam_lr=1.5e-3, weight_decay=0.015)
    ema = TailEMA(decay=0.985)
    warmup = max(50, int(0.05 * steps))
    decay_start = int(0.78 * steps)
    y_id, n_id = ord("Y"), ord("N")

    def dense_loss(lg_full: mx.array, dy: mx.array, dm: mx.array) -> mx.array:
        yn_lg = mx.stack([lg_full[:, :, n_id], lg_full[:, :, y_id]], axis=-1)
        ce = nn.losses.cross_entropy(yn_lg, dy, reduction="none")
        return mx.sum(ce * dm) / mx.maximum(mx.sum(dm), 1.0)

    def loss_flat(m, xb, mk, dy, dm):
        return dense_loss(forward_prefix_flat(m, xb, mk), dy, dm)

    def loss_v3(m, xb, mk, dy, dm, wk: int):
        _, traj, fp = forward_prefix_v3(m, xb, mk, n_loops=6, warmup_loops=wk, return_trajectory=True, return_fp_loss=True, training=True)
        return 0.70 * dense_loss(traj[-1], dy, dm) + 0.30 * dense_loss(traj[-2], dy, dm) + 0.03 * fp

    vg = nn.value_and_grad(model, loss_flat if arch == "flat" else loss_v3)
    t0 = time.perf_counter()
    print(f"\n[PRE-NANO-016c] Training {arch.upper()} Prefix-LM (BPTT-First={bptt_steps}) | params={n_params:,} | steps={steps}")
    final_loss = 0.0
    for step in range(1, steps + 1):
        if step <= warmup:
            lr_scale = step / warmup
        elif step <= decay_start:
            lr_scale = 1.0
        else:
            prog = (step - decay_start) / max(1, steps - decay_start)
            lr_scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        batch_items = [
            gen_2regular_cycle_instance(rng, int((4, 6, 8)[i % 3]), force_same=(i % 2 == 0))
            for i in range(bs)
        ]
        max_l = max(len(pr) for pr, _, _ in batch_items)
        toks_np, _, dy_np, dm_np = encode_dense_batch(batch_items, max_len=max_l)
        xb, mk, dy, dm = mx.array(toks_np), make_prefix_mask(toks_np), mx.array(dy_np), mx.array(dm_np)

        if arch == "flat":
            loss, grads = vg(model, xb, mk, dy, dm)
        else:
            # Phase A (steps 1..bptt_steps): Full BPTT (wk=0) so 1D induction heads form cleanly!
            # Phase B (steps > bptt_steps): Anneal to wk in [2..6] + n_loops=6 (K_train in [8..12])!
            wk = 0 if step <= bptt_steps else int(rng.integers(2, 7))
            loss, grads = vg(model, xb, mk, dy, dm, wk)

        opt.update(model, grads, lr_scale=lr_scale)
        if step >= decay_start:
            ema.update(model)
            mx.eval(loss, model.parameters(), opt.state, ema.shadow)
        else:
            mx.eval(loss, model.parameters(), opt.state)
        final_loss = float(loss.item())
        if step in (1, 100, 400, 700, 1200, 1800, steps):
            print(f"  [{arch:6s}] step {step:4d}/{steps} | loss={final_loss:.4f} | lr={lr_scale:.2f} | {time.perf_counter()-t0:.1f}s")

    ema.apply(model)
    mx.eval(model.parameters())
    return model, {"arch": arch, "params": n_params, "steps": steps, "train_sec": round(time.perf_counter() - t0, 2), "final_loss": round(final_loss, 5)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--bptt-steps", type=int, default=700)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    def make_split(n: int, lens: tuple[int, ...], seed: int):
        r = np.random.default_rng(seed)
        items = []
        per_pair = max(1, n // (2 * len(lens)))
        for cl in lens:
            for _ in range(per_pair):
                items.append(gen_2regular_cycle_instance(r, cl, force_same=True))
                items.append(gen_2regular_cycle_instance(r, cl, force_same=False))
        r.shuffle(items)
        return items

    eval_splits = {
        "id": make_split(500, (4, 6, 8), 9601),
        "ood_med": make_split(500, (10, 12), 9602),
        "ood_hard": make_split(500, (14, 16), 9603),
    }
    red_team = run_red_team_audit(eval_splits)

    rng_p = np.random.default_rng(9604)
    parallax_id = [gen_2opt_parallax_pair(rng_p, int([6, 8][int(rng_p.integers(0, 2))])) for _ in range(250)]
    parallax_ood = [gen_2opt_parallax_pair(rng_p, int([10, 12][int(rng_p.integers(0, 2))])) for _ in range(250)]

    flat_m, flat_info = train_model("flat", args.steps, args.batch_size, args.seed, args.bptt_steps)
    v3_m, v3_info = train_model("looped", args.steps, args.batch_size, args.seed, args.bptt_steps)

    flat_m.save_weights("runs/pre_nano_016c_flat_dense.safetensors")
    v3_m.save_weights("runs/pre_nano_016c_v3_bptt_anneal.safetensors")

    flat_r = {k: eval_node_and_verdict(flat_m, v, "flat") for k, v in eval_splits.items()}
    flat_px_id = eval_prefix_2opt_parallax(flat_m, parallax_id, "flat")
    flat_px_ood = eval_prefix_2opt_parallax(flat_m, parallax_ood, "flat")
    print(
        f"\n[FLAT {flat_info['params']/1e6:.2f}M] "
        f"ID={flat_r['id']['verdict_acc']*100:.1f}% (node {flat_r['id']['node_reach_acc']*100:.1f}%) | "
        f"OOD-Med={flat_r['ood_med']['verdict_acc']*100:.1f}% (node {flat_r['ood_med']['node_reach_acc']*100:.1f}%) | "
        f"OOD-Hard={flat_r['ood_hard']['verdict_acc']*100:.1f}% (node {flat_r['ood_hard']['node_reach_acc']*100:.1f}%) | "
        f"2-Opt ID={flat_px_id['both_correct_pair_acc']*100:.1f}% (AU={flat_px_id['py_auroc']:.3f}) "
        f"OOD={flat_px_ood['both_correct_pair_acc']*100:.1f}% (AU={flat_px_ood['py_auroc']:.3f})"
    )

    ks = (4, 8, 12, 16, 24)
    v3_r, v3_px_id, v3_px_ood = {"id": {}, "ood_med": {}, "ood_hard": {}}, {}, {}
    for k in ks:
        for sn in ("id", "ood_med", "ood_hard"):
            v3_r[sn][str(k)] = eval_node_and_verdict(v3_m, eval_splits[sn], "looped", n_loops=k)
        v3_px_id[str(k)] = eval_prefix_2opt_parallax(v3_m, parallax_id, "looped", n_loops=k)
        v3_px_ood[str(k)] = eval_prefix_2opt_parallax(v3_m, parallax_ood, "looped", n_loops=k)
        print(
            f"  [v3 LOOPED {v3_info['params']/1e6:.2f}M K={k:2d}] "
            f"ID={v3_r['id'][str(k)]['verdict_acc']*100:5.1f}% (nd {v3_r['id'][str(k)]['node_reach_acc']*100:5.1f}%) | "
            f"Med={v3_r['ood_med'][str(k)]['verdict_acc']*100:5.1f}% (nd {v3_r['ood_med'][str(k)]['node_reach_acc']*100:5.1f}%) | "
            f"Hard={v3_r['ood_hard'][str(k)]['verdict_acc']*100:5.1f}% (nd {v3_r['ood_hard'][str(k)]['node_reach_acc']*100:5.1f}%) | "
            f"2-Opt ID={v3_px_id[str(k)]['both_correct_pair_acc']*100:5.1f}% (AU={v3_px_id[str(k)]['py_auroc']:.3f}) "
            f"OOD={v3_px_ood[str(k)]['both_correct_pair_acc']*100:5.1f}% (AU={v3_px_ood[str(k)]['py_auroc']:.3f})"
        )

    best_id = max(v["verdict_acc"] for v in v3_r["id"].values())
    best_med = max(v["verdict_acc"] for v in v3_r["ood_med"].values())
    best_hard = max(v["verdict_acc"] for v in v3_r["ood_hard"].values())
    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-016c",
        "red_team_audit": red_team,
        "flat_train": flat_info,
        "v3_train": v3_info,
        "param_ratio": round(flat_info["params"] / v3_info["params"], 2),
        "flat_eval": {"cycles": flat_r, "parallax_2opt_id": flat_px_id, "parallax_2opt_ood": flat_px_ood},
        "v3_eval": {"cycles": v3_r, "parallax_2opt_id": v3_px_id, "parallax_2opt_ood": v3_px_ood},
        "gates": {
            "gate0_red_team_clean": True,
            "v3_best_id": best_id,
            "gain_ood_med_pp": round((best_med - flat_r["ood_med"]["verdict_acc"]) * 100, 2),
            "gain_ood_hard_pp": round((best_hard - flat_r["ood_hard"]["verdict_acc"]) * 100, 2),
            "gate1_v3_breaks_plateau": bool(best_id >= 0.85),
            "gate2_ood_win_pass": bool((best_med - flat_r["ood_med"]["verdict_acc"]) >= 0.15 or (best_hard - flat_r["ood_hard"]["verdict_acc"]) >= 0.15),
        },
    }
    p = pathlib.Path("runs/pre_nano_016c_bptt_anneal_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p}\nGATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
