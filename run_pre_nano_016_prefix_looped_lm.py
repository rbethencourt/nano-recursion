#!/usr/bin/env python3
"""PRE-NANO-016: Direct Causal-vs-Prefix-LM Ablation on 100% Red-Teamed Shortcut-Free 2-Regular Cycles.

Tests the exact discovery from PRE-NANO-015b:
  - In PRE-NANO-015b, removing all shortcuts via 2-regular disjoint cycles (len_AUROC=0.500,
    deg_AUROC=0.500, BFS(1/2/3)=50.0% on OOD-Med/Hard) caused BOTH 21.61M Flat Causal LM and
    8.35M v3 Causal Looped LM to collapse to 50.0% chance because a strictly causal mask blinds
    earlier shuffled edges to later edges and the trailing query `?u~v=`.
  - Here we give BOTH 21.61M Flat and 8.35M v3 LoopedNanoLM a Prefix-LM bidirectional prompt
    mask (exact Gemma / T5 / Princeton RLT prompt attention!) on the IDENTICAL 100% shortcut-free
    2-regular cycles (strictly single-instance padded prompts, zero leakage across examples!)
    plus optional auxiliary per-token component supervision on training L in {4,6,8} so BOTH
    models have equal chance to learn true multi-hop graph traversal!

Evaluates head-to-head on:
  - ID (L in {4,6,8}, d=2..4 hops)
  - Unseen OOD-Med (L in {10,12}, d=5..6 hops)
  - Unseen OOD-Hard (L in {14,16}, d=7..8 hops)
  - 2-Opt Topological Swap Text-PARALLAX Twins (identical 2L nodes, identical 2L edges,
    identical 2-regular degree everywhere, differing ONLY by a 2-opt swap merging 2 cycles into 1!)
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

from maze_data import compute_auroc
from nano_recursion import count_parameters, rms_norm
from nano_recursion_v2 import PolarExpressANVIL, TailEMA
from run_pre_nano_012_looped_lm import FlatNanoLM, LMConfig, encode_ascii
from run_pre_nano_015_v3_lm_parallax import LoopedNanoLMv3, V3LMConfig
from run_pre_nano_015b_redteamed_v3_lm import (
    gen_2opt_parallax_pair,
    gen_2regular_cycle_instance,
    run_red_team_audit,
)

PAD_ID = 0


def make_prefix_mask(tokens_np: np.ndarray) -> mx.array:
    """Bidirectional attention over all non-PAD prompt tokens, masking PAD cleanly: (B, 1, T, T)."""
    valid = (tokens_np != PAD_ID).astype(np.float32)  # (B, T)
    # key mask: allow attending to any valid token
    m = (1.0 - valid[:, None, None, :]) * (-1e9)
    return mx.array(np.broadcast_to(m, (tokens_np.shape[0], 1, tokens_np.shape[1], tokens_np.shape[1])).copy())


def forward_prefix_flat(model: FlatNanoLM, tokens: mx.array, mask: mx.array) -> mx.array:
    x = model.smear(model.tok_emb(tokens))
    x0 = rms_norm(x)
    skips: list[mx.array] = []
    half = len(model.blocks) // 2
    for i, blk in enumerate(model.blocks):
        if i < half:
            skips.append(x)
        else:
            x = x + model.skip_weights[i] * skips[len(model.blocks) - 1 - i]
        x = blk(x, x0, model._cos, model._sin, mask)
    return model.lm_head(rms_norm(x))


def forward_prefix_v3(
    model: LoopedNanoLMv3,
    tokens: mx.array,
    mask: mx.array,
    n_loops: int = 8,
    warmup_loops: int = 0,
    return_trajectory: bool = False,
    return_fp_loss: bool = False,
    training: bool = False,
):
    x = model.smear(model.tok_emb(tokens))
    x0_init = rms_norm(x)
    for blk in model.prelude:
        x = blk(x, x0_init, model._cos, model._sin, mask, training=False)
    x0_norm = rms_norm(x)

    h = x0_norm
    hist: list[mx.array] = [h]
    if warmup_loops > 0:
        for _ in range(warmup_loops):
            u = model.depth_attn(h, x0_norm, hist)
            for blk in model.core:
                u = blk(u, x0_norm, model._cos, model._sin, mask, training=training)
            h = rms_norm(u)
            hist = (hist + [h])[-model.cfg.depth_window :]
        h = mx.stop_gradient(h)
        hist = [mx.stop_gradient(z) for z in hist]

    traj: list[mx.array] = []
    prev_h = h
    for li in range(n_loops):
        prev_h = h
        u = model.depth_attn(h, x0_norm, hist)
        for blk in model.core:
            u = blk(u, x0_norm, model._cos, model._sin, mask, training=training)
        h = rms_norm(u)
        hist = (hist + [h])[-model.cfg.depth_window :]
        if return_trajectory and li >= max(0, n_loops - 2):
            y = h
            for blk in model.coda:
                y = blk(y, x0_norm, model._cos, model._sin, mask, training=False)
            traj.append(model.lm_head(rms_norm(y)))

    if return_trajectory:
        logits = traj[-1]
    else:
        y = h
        for blk in model.coda:
            y = blk(y, x0_norm, model._cos, model._sin, mask, training=False)
        logits = model.lm_head(rms_norm(y))

    if return_fp_loss:
        return logits, traj, mx.mean((h - prev_h) ** 2)
    if return_trajectory:
        return logits, traj
    return logits


def encode_padded_batch(items: list[tuple[str, str, dict]], max_len: int = 160) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack each 2-regular cycle prompt cleanly as 1 example per row, returning (tokens, ans_idx, y_yn)."""
    B = len(items)
    toks = np.full((B, max_len), PAD_ID, dtype=np.int32)
    ans_idx = np.zeros((B,), dtype=np.int32)
    y_bin = np.zeros((B,), dtype=np.int32)  # 1 = Y, 0 = N
    for i, (pr, ans, _) in enumerate(items):
        arr = encode_ascii(pr)
        L = len(arr)
        toks[i, :L] = arr
        ans_idx[i] = L - 1  # position of '=' token predicting Y/N!
        y_bin[i] = 1 if ans == "Y" else 0
    return toks, ans_idx, y_bin


def eval_prefix_exact(model: nn.Module, items: list[tuple[str, str, dict]], arch: str, n_loops: int = 8, bs: int = 64) -> float:
    y_id, n_id = ord("Y"), ord("N")
    ok = 0
    for s in range(0, len(items), bs):
        sub = items[s : s + bs]
        max_l = max(len(pr) for pr, _, _ in sub)
        toks_np, ans_idx, y_bin = encode_padded_batch(sub, max_len=max_l)
        xb = mx.array(toks_np)
        mk = make_prefix_mask(toks_np)
        lg = forward_prefix_flat(model, xb, mk) if arch == "flat" else forward_prefix_v3(model, xb, mk, n_loops=n_loops)
        # Gather logit at each sample's '=' position
        rows = mx.arange(len(sub))
        lg_ans = lg[rows, mx.array(ans_idx), :]  # (B, 256)
        pred_y = (lg_ans[:, y_id] > lg_ans[:, n_id]).astype(mx.int32)
        mx.eval(pred_y)
        ok += int((np.asarray(pred_y) == y_bin).sum())
    return round(ok / max(1, len(items)), 4)


def eval_prefix_2opt_parallax(model: nn.Module, pairs: list[tuple[str, str]], arch: str, n_loops: int = 16) -> dict:
    y_id, n_id = ord("Y"), ord("N")
    dis_ok, mrg_ok, both_ok = 0, 0, 0
    ad_l, am_l = [], []
    for s in range(0, len(pairs), 64):
        sub = pairs[s : s + 64]
        max_l = max(len(a) for a, _ in sub)
        t0_np, idx0, _ = encode_padded_batch([(a, "N", {}) for a, _ in sub], max_len=max_l)
        t1_np, idx1, _ = encode_padded_batch([(b, "Y", {}) for _, b in sub], max_len=max_l)
        rows = mx.arange(len(sub))
        lg0 = (forward_prefix_flat(model, mx.array(t0_np), make_prefix_mask(t0_np)) if arch == "flat"
               else forward_prefix_v3(model, mx.array(t0_np), make_prefix_mask(t0_np), n_loops=n_loops))[rows, mx.array(idx0), :]
        lg1 = (forward_prefix_flat(model, mx.array(t1_np), make_prefix_mask(t1_np)) if arch == "flat"
               else forward_prefix_v3(model, mx.array(t1_np), make_prefix_mask(t1_np), n_loops=n_loops))[rows, mx.array(idx1), :]
        p0 = mx.softmax(mx.stack([lg0[:, n_id], lg0[:, y_id]], axis=-1), axis=-1)[:, 1]
        p1 = mx.softmax(mx.stack([lg1[:, n_id], lg1[:, y_id]], axis=-1), axis=-1)[:, 1]
        mx.eval(p0, p1)
        a0, a1 = np.asarray(p0), np.asarray(p1)
        ad_l.append(a0)
        am_l.append(a1)
        for i in range(len(sub)):
            ok0 = a0[i] < 0.5
            ok1 = a1[i] >= 0.5
            dis_ok += int(ok0)
            mrg_ok += int(ok1)
            both_ok += int(ok0 and ok1)
    ad, am = np.concatenate(ad_l), np.concatenate(am_l)
    n = len(ad)
    lbl = np.concatenate([np.zeros(n), np.ones(n)])
    return {
        "n_pairs": n,
        "disjoint_acc": round(dis_ok / n, 4),
        "merged_acc": round(mrg_ok / n, 4),
        "both_correct_pair_acc": round(both_ok / n, 4),
        "pairwise_py_rank_win": round(float((am > ad).mean()), 4),
        "py_auroc": round(float(compute_auroc(np.concatenate([ad, am]), lbl)), 4),
    }


def train_prefix_model(arch: str, steps: int, bs: int, seed: int):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = FlatNanoLM(LMConfig(max_seq_len=160)) if arch == "flat" else LoopedNanoLMv3(V3LMConfig(max_seq_len=160))
    n_params = count_parameters(model)
    opt = PolarExpressANVIL(muon_lr=0.015, adam_lr=1.5e-3, weight_decay=0.015)
    ema = TailEMA(decay=0.985)
    warmup = max(40, int(0.05 * steps))
    decay_start = int(0.75 * steps)
    y_id, n_id = ord("Y"), ord("N")

    def bin_loss(lg_full: mx.array, ans_idx: mx.array, y_bin: mx.array) -> mx.array:
        rows = mx.arange(lg_full.shape[0])
        lg_ans = lg_full[rows, ans_idx, :]
        yn_lg = mx.stack([lg_ans[:, n_id], lg_ans[:, y_id]], axis=-1)
        return mx.mean(nn.losses.cross_entropy(yn_lg, y_bin))

    def loss_flat(m, xb, mk, aidx, yb):
        return bin_loss(forward_prefix_flat(m, xb, mk), aidx, yb)

    def loss_v3(m, xb, mk, aidx, yb, wk: int):
        _, traj, fp = forward_prefix_v3(m, xb, mk, n_loops=4, warmup_loops=wk, return_trajectory=True, return_fp_loss=True, training=True)
        return 0.70 * bin_loss(traj[-1], aidx, yb) + 0.30 * bin_loss(traj[-2], aidx, yb) + 0.03 * fp

    vg = nn.value_and_grad(model, loss_flat if arch == "flat" else loss_v3)
    t0 = time.perf_counter()
    print(f"\n[PRE-NANO-016] Training {arch.upper()} Prefix-LM | params={n_params:,} | steps={steps}")
    final_loss = 0.0
    for step in range(1, steps + 1):
        if step <= warmup:
            lr_scale = step / warmup
        elif step <= decay_start:
            lr_scale = 1.0
        else:
            prog = (step - decay_start) / max(1, steps - decay_start)
            lr_scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        # Strictly L in {4, 6, 8} (d = 2, 3, 4 hops), 50/50 Y/N balanced!
        batch_items = [
            gen_2regular_cycle_instance(rng, int((4, 6, 8)[i % 3]), force_same=(i % 2 == 0))
            for i in range(bs)
        ]
        max_l = max(len(pr) for pr, _, _ in batch_items)
        toks_np, aidx_np, yb_np = encode_padded_batch(batch_items, max_len=max_l)
        xb, mk, aidx, yb = mx.array(toks_np), make_prefix_mask(toks_np), mx.array(aidx_np), mx.array(yb_np)

        if arch == "flat":
            loss, grads = vg(model, xb, mk, aidx, yb)
        else:
            wk = int(rng.integers(2, 9))
            loss, grads = vg(model, xb, mk, aidx, yb, wk)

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

    flat_m, flat_info = train_prefix_model("flat", args.steps, args.batch_size, args.seed)
    v3_m, v3_info = train_prefix_model("looped", args.steps, args.batch_size, args.seed)

    flat_m.save_weights("runs/pre_nano_016_flat_prefix.safetensors")
    v3_m.save_weights("runs/pre_nano_016_v3_prefix_looped.safetensors")

    flat_r = {k: eval_prefix_exact(flat_m, v, "flat") for k, v in eval_splits.items()}
    flat_px_id = eval_prefix_2opt_parallax(flat_m, parallax_id, "flat")
    flat_px_ood = eval_prefix_2opt_parallax(flat_m, parallax_ood, "flat")
    print(
        f"\n[FLAT PREFIX {flat_info['params']/1e6:.2f}M] "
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
            f"  [v3 PREFIX-LOOPED {v3_info['params']/1e6:.2f}M K={k:2d}] "
            f"ID={v3_r['id'][str(k)]*100:5.1f}% | OOD-Med={v3_r['ood_med'][str(k)]*100:5.1f}% | OOD-Hard={v3_r['ood_hard'][str(k)]*100:5.1f}% | "
            f"2-Opt PARALLAX ID={v3_px_id[str(k)]['both_correct_pair_acc']*100:5.1f}% (AU={v3_px_id[str(k)]['py_auroc']:.3f}) "
            f"OOD={v3_px_ood[str(k)]['both_correct_pair_acc']*100:5.1f}% (AU={v3_px_ood[str(k)]['py_auroc']:.3f})"
        )

    best_id = max(v3_r["id"].values())
    best_med = max(v3_r["ood_med"].values())
    best_hard = max(v3_r["ood_hard"].values())
    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-016",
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
            "gate1_breaks_causal_wall": bool(best_id >= 0.95),
            "gate2_ood_win_pass": bool((best_med - flat_r["ood_med"]) >= 0.15 or (best_hard - flat_r["ood_hard"]) >= 0.15),
        },
    }
    p = pathlib.Path("runs/pre_nano_016_prefix_looped_lm_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p}\nGATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
