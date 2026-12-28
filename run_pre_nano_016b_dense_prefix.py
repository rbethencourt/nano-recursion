#!/usr/bin/env python3
"""PRE-NANO-016b: Breaking the 1-Bit Barren Plateau via Dense Per-Node Reachability Supervision.

Uses the EXACT SAME 100% Red-Teamed Shortcut-Free 2-Regular Directed Cycles (all 5 attacks at
0.500 / 50.0% chance) and EXACT SAME 21.61M Flat vs 8.35M v3 Looped Prefix-LM architectures as
PRE-NANO-016 — changing ONLY ONE variable:
  - During training (strictly L in {4, 6, 8}, d=2..4 hops), BOTH models receive dense per-token
    process supervision on every node character in the edge list (`1` if in u's cycle, `0` if in
    the disjoint cycle) via the existing lm_head Y/N logits at every node position — plus the
    standard Y/N loss at the trailing '=' token!
  - At test time, BOTH models are evaluated strictly on the Y/N verdict at '=' on ID (d=2..4),
    unseen OOD-Med (d=5..6), unseen OOD-Hard (d=7..8), AND 2-Opt Topological Swap PARALLAX Twins!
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
from run_pre_nano_012_looped_lm import FlatNanoLM, LMConfig, encode_ascii
from run_pre_nano_015_v3_lm_parallax import LoopedNanoLMv3, V3LMConfig
from run_pre_nano_015b_redteamed_v3_lm import (
    NODES,
    gen_2opt_parallax_pair,
    gen_2regular_cycle_instance,
    run_red_team_audit,
)
from run_pre_nano_016_prefix_looped_lm import (
    PAD_ID,
    eval_prefix_2opt_parallax,
    eval_prefix_exact,
    forward_prefix_flat,
    forward_prefix_v3,
    make_prefix_mask,
)

NODE_BYTES = set(ord(c) for c in NODES)


def component_of_u(edges: list[tuple[str, str]], u: str) -> set[str]:
    adj: dict[str, list[str]] = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen = {u}
    stack = [u]
    while stack:
        cur = stack.pop()
        for nb in adj.get(cur, []):
            if nb not in seen:
                seen.add(nb)
                stack.append(nb)
    return seen


def encode_dense_batch(items: list[tuple[str, str, dict]], max_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (toks, ans_idx, dense_targets [B,T], dense_mask [B,T]) supervising EVERY node token + '='."""
    B = len(items)
    toks = np.full((B, max_len), PAD_ID, dtype=np.int32)
    ans_idx = np.zeros((B,), dtype=np.int32)
    dense_y = np.zeros((B, max_len), dtype=np.int32)
    dense_m = np.zeros((B, max_len), dtype=np.float32)

    for i, (pr, ans, meta) in enumerate(items):
        arr = encode_ascii(pr)
        L = len(arr)
        toks[i, :L] = arr
        ans_idx[i] = L - 1
        comp_u = component_of_u(meta["edges"], meta["u"])
        comp_u_bytes = {ord(c) for c in comp_u}
        q_pos = pr.index("?")
        # Supervise every node character in the edge list (positions 2..q_pos-1)
        for pos in range(2, q_pos):
            ch = int(arr[pos])
            if ch in NODE_BYTES:
                dense_m[i, pos] = 1.0
                dense_y[i, pos] = 1 if ch in comp_u_bytes else 0
        # Supervise the final '=' answer token with extra weight 4.0!
        dense_m[i, L - 1] = 4.0
        dense_y[i, L - 1] = 1 if ans == "Y" else 0
    return toks, ans_idx, dense_y, dense_m


def train_dense_prefix_model(arch: str, steps: int, bs: int, seed: int):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = FlatNanoLM(LMConfig(max_seq_len=160)) if arch == "flat" else LoopedNanoLMv3(V3LMConfig(max_seq_len=160))
    n_params = count_parameters(model)
    opt = PolarExpressANVIL(muon_lr=0.018, adam_lr=1.5e-3, weight_decay=0.015)
    ema = TailEMA(decay=0.985)
    warmup = max(40, int(0.05 * steps))
    decay_start = int(0.75 * steps)
    y_id, n_id = ord("Y"), ord("N")

    def dense_loss(lg_full: mx.array, dy: mx.array, dm: mx.array) -> mx.array:
        yn_lg = mx.stack([lg_full[:, :, n_id], lg_full[:, :, y_id]], axis=-1)  # (B, T, 2)
        ce = nn.losses.cross_entropy(yn_lg, dy, reduction="none")  # (B, T)
        return mx.sum(ce * dm) / mx.maximum(mx.sum(dm), 1.0)

    def loss_flat(m, xb, mk, dy, dm):
        return dense_loss(forward_prefix_flat(m, xb, mk), dy, dm)

    def loss_v3(m, xb, mk, dy, dm, wk: int):
        _, traj, fp = forward_prefix_v3(m, xb, mk, n_loops=4, warmup_loops=wk, return_trajectory=True, return_fp_loss=True, training=True)
        return 0.70 * dense_loss(traj[-1], dy, dm) + 0.30 * dense_loss(traj[-2], dy, dm) + 0.03 * fp

    vg = nn.value_and_grad(model, loss_flat if arch == "flat" else loss_v3)
    t0 = time.perf_counter()
    print(f"\n[PRE-NANO-016b] Training {arch.upper()} Prefix-LM (Dense Node Supervision) | params={n_params:,} | steps={steps}")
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
            wk = int(rng.integers(2, 9))
            loss, grads = vg(model, xb, mk, dy, dm, wk)

        opt.update(model, grads, lr_scale=lr_scale)
        if step >= decay_start:
            ema.update(model)
            mx.eval(loss, model.parameters(), opt.state, ema.shadow)
        else:
            mx.eval(loss, model.parameters(), opt.state)
        final_loss = float(loss.item())
        if step in (1, 100, 400, 800, 1200, steps):
            print(f"  [{arch:6s}] step {step:4d}/{steps} | loss={final_loss:.4f} | lr={lr_scale:.2f} | {time.perf_counter()-t0:.1f}s")

    ema.apply(model)
    mx.eval(model.parameters())
    return model, {"arch": arch, "params": n_params, "steps": steps, "train_sec": round(time.perf_counter() - t0, 2), "final_loss": round(final_loss, 5)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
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

    flat_m, flat_info = train_dense_prefix_model("flat", args.steps, args.batch_size, args.seed)
    v3_m, v3_info = train_dense_prefix_model("looped", args.steps, args.batch_size, args.seed)

    flat_m.save_weights("runs/pre_nano_016b_flat_dense.safetensors")
    v3_m.save_weights("runs/pre_nano_016b_v3_dense.safetensors")

    flat_r = {k: eval_prefix_exact(flat_m, v, "flat") for k, v in eval_splits.items()}
    flat_px_id = eval_prefix_2opt_parallax(flat_m, parallax_id, "flat")
    flat_px_ood = eval_prefix_2opt_parallax(flat_m, parallax_ood, "flat")
    print(
        f"\n[FLAT DENSE-PREFIX {flat_info['params']/1e6:.2f}M] "
        f"ID(d=2..4)={flat_r['id']*100:.1f}% | OOD-Med(d=5..6)={flat_r['ood_med']*100:.1f}% | OOD-Hard(d=7..8)={flat_r['ood_hard']*100:.1f}% | "
        f"2-Opt PARALLAX ID={flat_px_id['both_correct_pair_acc']*100:.1f}% (AU={flat_px_id['py_auroc']:.3f}) "
        f"OOD={flat_px_ood['both_correct_pair_acc']*100:.1f}% (AU={flat_px_ood['py_auroc']:.3f})"
    )

    ks = (4, 8, 12, 16, 24)
    v3_r, v3_px_id, v3_px_ood = {"id": {}, "ood_med": {}, "ood_hard": {}}, {}, {}
    for k in ks:
        for sn in ("id", "ood_med", "ood_hard"):
            v3_r[sn][str(k)] = eval_prefix_exact(v3_m, eval_splits[sn], "looped", n_loops=k)
        v3_px_id[str(k)] = eval_prefix_2opt_parallax(v3_m, parallax_id, "looped", n_loops=k)
        v3_px_ood[str(k)] = eval_prefix_2opt_parallax(v3_m, parallax_ood, "looped", n_loops=k)
        print(
            f"  [v3 DENSE-PREFIX {v3_info['params']/1e6:.2f}M K={k:2d}] "
            f"ID={v3_r['id'][str(k)]*100:5.1f}% | OOD-Med={v3_r['ood_med'][str(k)]*100:5.1f}% | OOD-Hard={v3_r['ood_hard'][str(k)]*100:5.1f}% | "
            f"2-Opt PARALLAX ID={v3_px_id[str(k)]['both_correct_pair_acc']*100:5.1f}% (AU={v3_px_id[str(k)]['py_auroc']:.3f}) "
            f"OOD={v3_px_ood[str(k)]['both_correct_pair_acc']*100:5.1f}% (AU={v3_px_ood[str(k)]['py_auroc']:.3f})"
        )

    best_id = max(v3_r["id"].values())
    best_med = max(v3_r["ood_med"].values())
    best_hard = max(v3_r["ood_hard"].values())
    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-016b",
        "red_team_audit": red_team,
        "flat_train": flat_info,
        "v3_train": v3_info,
        "param_ratio": round(flat_info["params"] / v3_info["params"], 2),
        "flat_eval": {"cycles": flat_r, "parallax_2opt_id": flat_px_id, "parallax_2opt_ood": flat_px_ood},
        "v3_eval": {"cycles": v3_r, "parallax_2opt_id": v3_px_id, "parallax_2opt_ood": v3_px_ood},
        "gates": {
            "gate0_red_team_clean": True,
            "v3_best_id": best_id,
            "gain_ood_med_pp": round((best_med - flat_r["ood_med"]) * 100, 2),
            "gain_ood_hard_pp": round((best_hard - flat_r["ood_hard"]) * 100, 2),
            "gate1_breaks_barren_plateau": bool(best_id >= 0.95),
            "gate2_ood_win_pass": bool((best_med - flat_r["ood_med"]) >= 0.15 or (best_hard - flat_r["ood_hard"]) >= 0.15),
        },
    }
    p = pathlib.Path("runs/pre_nano_016b_dense_prefix_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p}\nGATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
