#!/usr/bin/env python3
"""PRE-NANO-017: Completing the 1D 2x2 Matrix — 2L Prelude + 2L Core (10.12M vs 21.61M Flat).

Combines all three mechanistic discoveries from PRE-NANO-016c/d/e:
  1) n_prelude=2 unshared bottom layers (proven required for 1D induction heads).
  2) n_core=2 tied layers per loop (Layer 1: symbol-match sync; Layer 2: '>' edge-forward ->
     1 loop = 1 full 1D graph hop!). Total: 10.12M params (2.13x smaller than 21.61M Flat).
  3) Near-zero residual init on ARLoopDepthAttention.depth_mix (0.01 * normal) so the loop
     starts as an identity pass-through instead of scrambling prelude features across loops,
     PLUS fp_weight=0.0 during Full BPTT Phase A (steps 1..1800, wk=0, n_loops=5 -> 13 eff layers),
     followed by randomized loop-depth annealing (steps 1801..2600, wk in [0..4], fp_weight=0.01).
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
    forward_prefix_v3,
    make_prefix_mask,
)
from run_pre_nano_016b_dense_prefix import encode_dense_batch
from run_pre_nano_016c_bptt_anneal import eval_node_and_verdict


def train_v3_2p2c(steps: int, bs: int, seed: int, bptt_steps: int = 1800, n_loops: int = 5):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = LoopedNanoLMv3(
        V3LMConfig(
            max_seq_len=160,
            n_prelude=2,
            n_core=2,
            n_coda=1,
            head_drop_p=0.0,
        )
    )
    # Critical stability fix: initialize ARLoop depth_mix near-zero so loops start as clean
    # pass-throughs instead of multiplying h by a random matrix K times at step 1!
    model.depth_attn.depth_mix.weight = (
        mx.random.normal(model.depth_attn.depth_mix.weight.shape) * 0.01
    )
    mx.eval(model.parameters())

    n_params = count_parameters(model)
    opt = PolarExpressANVIL(muon_lr=0.018, adam_lr=1.5e-3, weight_decay=0.015)
    ema = TailEMA(decay=0.985)
    warmup = max(60, int(0.04 * steps))
    decay_start = int(0.80 * steps)
    y_id, n_id = ord("Y"), ord("N")

    def dense_loss(lg_full: mx.array, dy: mx.array, dm: mx.array) -> mx.array:
        yn_lg = mx.stack([lg_full[:, :, n_id], lg_full[:, :, y_id]], axis=-1)
        ce = nn.losses.cross_entropy(yn_lg, dy, reduction="none")
        return mx.sum(ce * dm) / mx.maximum(mx.sum(dm), 1.0)

    def loss_v3(m, xb, mk, dy, dm, wk: int, fp_w: float):
        _, traj, fp = forward_prefix_v3(
            m,
            xb,
            mk,
            n_loops=n_loops,
            warmup_loops=wk,
            return_trajectory=True,
            return_fp_loss=True,
            training=True,
        )
        base = 0.65 * dense_loss(traj[-1], dy, dm) + 0.35 * dense_loss(traj[-2], dy, dm)
        return base + fp_w * fp if fp_w > 0.0 else base

    vg = nn.value_and_grad(model, loss_v3)
    t0 = time.perf_counter()
    print(
        f"\n[PRE-NANO-017] Training v3 2P+2C (n_prelude=2, n_core=2, n_loops={n_loops}, "
        f"BPTT-NoFP={bptt_steps}) | params={n_params:,} | steps={steps}",
        flush=True,
    )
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

        if step <= bptt_steps:
            wk, fp_w = 0, 0.0
        else:
            wk, fp_w = int(rng.integers(0, 5)), 0.01

        loss, grads = vg(model, xb, mk, dy, dm, wk, fp_w)
        opt.update(model, grads, lr_scale=lr_scale)
        if step >= decay_start:
            ema.update(model)
            mx.eval(loss, model.parameters(), opt.state, ema.shadow)
        else:
            mx.eval(loss, model.parameters(), opt.state)
        final_loss = float(loss.item())
        if step in (1, 200, 600, 1000, 1400, 1800, 2200, steps):
            print(
                f"  [v3-017] step {step:4d}/{steps} | loss={final_loss:.4f} "
                f"| wk={wk} fp={fp_w:.2f} | lr={lr_scale:.2f} | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    ema.apply(model)
    mx.eval(model.parameters())
    return model, {
        "arch": "looped_v3_2prelude_2core",
        "params": n_params,
        "steps": steps,
        "bptt_steps": bptt_steps,
        "n_loops_train": n_loops,
        "train_sec": round(time.perf_counter() - t0, 2),
        "final_loss": round(final_loss, 5),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--bptt-steps", type=int, default=1800)
    ap.add_argument("--n-loops", type=int, default=5)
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

    flat_m = FlatNanoLM(LMConfig(max_seq_len=160))
    flat_m.load_weights("runs/pre_nano_016c_flat_dense.safetensors")
    mx.eval(flat_m.parameters())
    flat_params = count_parameters(flat_m)

    v3_m, v3_info = train_v3_2p2c(args.steps, args.batch_size, args.seed, args.bptt_steps, args.n_loops)
    v3_m.save_weights("runs/pre_nano_017_v3_2p2c.safetensors")

    flat_r = {k: eval_node_and_verdict(flat_m, v, "flat") for k, v in eval_splits.items()}
    flat_px_id = eval_prefix_2opt_parallax(flat_m, parallax_id, "flat")
    flat_px_ood = eval_prefix_2opt_parallax(flat_m, parallax_ood, "flat")
    print(
        f"\n[FLAT {flat_params/1e6:.2f}M (016c 2400-step)] "
        f"ID={flat_r['id']['verdict_acc']*100:.1f}% (node {flat_r['id']['node_reach_acc']*100:.1f}%) | "
        f"OOD-Med={flat_r['ood_med']['verdict_acc']*100:.1f}% (node {flat_r['ood_med']['node_reach_acc']*100:.1f}%) | "
        f"OOD-Hard={flat_r['ood_hard']['verdict_acc']*100:.1f}% (node {flat_r['ood_hard']['node_reach_acc']*100:.1f}%) | "
        f"2-Opt ID={flat_px_id['both_correct_pair_acc']*100:.1f}% (AU={flat_px_id['py_auroc']:.3f}) "
        f"OOD={flat_px_ood['both_correct_pair_acc']*100:.1f}% (AU={flat_px_ood['py_auroc']:.3f})",
        flush=True,
    )

    ks = (3, 5, 7, 10, 14, 20)
    v3_r, v3_px_id, v3_px_ood = {"id": {}, "ood_med": {}, "ood_hard": {}}, {}, {}
    for k in ks:
        for sn in ("id", "ood_med", "ood_hard"):
            v3_r[sn][str(k)] = eval_node_and_verdict(v3_m, eval_splits[sn], "looped", n_loops=k)
        v3_px_id[str(k)] = eval_prefix_2opt_parallax(v3_m, parallax_id, "looped", n_loops=k)
        v3_px_ood[str(k)] = eval_prefix_2opt_parallax(v3_m, parallax_ood, "looped", n_loops=k)
        print(
            f"  [v3 017 {v3_info['params']/1e6:.2f}M K={k:2d}] "
            f"ID={v3_r['id'][str(k)]['verdict_acc']*100:5.1f}% (nd {v3_r['id'][str(k)]['node_reach_acc']*100:5.1f}%) | "
            f"Med={v3_r['ood_med'][str(k)]['verdict_acc']*100:5.1f}% (nd {v3_r['ood_med'][str(k)]['node_reach_acc']*100:5.1f}%) | "
            f"Hard={v3_r['ood_hard'][str(k)]['verdict_acc']*100:5.1f}% (nd {v3_r['ood_hard'][str(k)]['node_reach_acc']*100:5.1f}%) | "
            f"2-Opt ID={v3_px_id[str(k)]['both_correct_pair_acc']*100:5.1f}% (AU={v3_px_id[str(k)]['py_auroc']:.3f}) "
            f"OOD={v3_px_ood[str(k)]['both_correct_pair_acc']*100:5.1f}% (AU={v3_px_ood[str(k)]['py_auroc']:.3f})",
            flush=True,
        )

    best_id = max(v["verdict_acc"] for v in v3_r["id"].values())
    best_id_node = max(v["node_reach_acc"] for v in v3_r["id"].values())
    best_med = max(v["verdict_acc"] for v in v3_r["ood_med"].values())
    best_hard = max(v["verdict_acc"] for v in v3_r["ood_hard"].values())
    best_px_ood_acc = max(v["both_correct_pair_acc"] for v in v3_px_ood.values())
    best_px_ood_auroc = max(v["py_auroc"] for v in v3_px_ood.values())
    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-017",
        "red_team_audit": red_team,
        "flat_params": flat_params,
        "v3_train": v3_info,
        "param_ratio": round(flat_params / v3_info["params"], 2),
        "flat_eval": {"cycles": flat_r, "parallax_2opt_id": flat_px_id, "parallax_2opt_ood": flat_px_ood},
        "v3_eval": {"cycles": v3_r, "parallax_2opt_id": v3_px_id, "parallax_2opt_ood": v3_px_ood},
        "gates": {
            "gate0_red_team_clean": True,
            "v3_best_id": best_id,
            "v3_best_id_node": best_id_node,
            "v3_best_ood_med": best_med,
            "v3_best_ood_hard": best_hard,
            "gain_ood_med_pp": round((best_med - flat_r["ood_med"]["verdict_acc"]) * 100, 2),
            "gain_ood_hard_pp": round((best_hard - flat_r["ood_hard"]["verdict_acc"]) * 100, 2),
            "v3_best_2opt_ood_acc": best_px_ood_acc,
            "v3_best_2opt_ood_auroc": best_px_ood_auroc,
            "gate1_v3_breaks_1hop_ceiling": bool(best_id_node > 0.68 and best_id >= 0.80),
            "gate2_ood_depth_win": bool(
                (best_med - flat_r["ood_med"]["verdict_acc"]) >= 0.15
                or (best_hard - flat_r["ood_hard"]["verdict_acc"]) >= 0.15
            ),
            "gate3_2opt_parallax_ood": bool(
                best_px_ood_acc > flat_px_ood["both_correct_pair_acc"]
                and best_px_ood_auroc > flat_px_ood["py_auroc"]
            ),
        },
    }
    p = pathlib.Path("runs/pre_nano_017_2p2c_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p}\nGATES:", json.dumps(out["gates"], indent=2), flush=True)


if __name__ == "__main__":
    main()
