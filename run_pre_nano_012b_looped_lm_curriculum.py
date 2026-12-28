#!/usr/bin/env python3
"""PRE-NANO-012b (Phase 2 Follow-Up): 6.43M 1D Causal LoopedNanoLM v2 vs 21.61M Flat (3.36x larger).

Fixes the PRE-NANO-012 undertraining diagnosis cleanly:
  - Uses 1..6 step curriculum (so both Flat and Looped learn the base operators cleanly!)
  - Single-digit mod-10 signed state-tracking programs (`S:x=5;+3;-2;+4=>0`, chance=10.0%)
    where EVERY op is `±a` (a in 1..4) and answer is 1 digit immediately after `=>` (zero CoT!).
  - Jointly trains 50% real TinyShakespeare English prose + 50% 1..6 step reasoning (1400 steps).
  - Evaluates zero-shot on:
      * Held-out Real English Text Val BPB
      * ID (1..6 steps), OOD-Med (7..10 steps), OOD-Hard (11..16 steps) across K=4..24
      * Easy-prose vs Hard-reasoning per-token latent delta dynamics
      * Leak-free wsp_surgeon head audit (Probe100 -> Held400) on 1D Causal LoopedNanoLM v2!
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
from run_pre_nano_012_looped_lm import (
    FlatNanoLM,
    LMConfig,
    LoopedNanoLM,
    build_text_batch,
    encode_ascii,
    eval_text_bpb,
)


def gen_mod10_program(rng: np.random.Generator, n_steps: int) -> tuple[str, str]:
    """Generate 1-digit mod-10 state-tracking program (`S:x=5;+3;-2;+4=>0`, zero CoT)."""
    x = int(rng.integers(0, 10))
    parts = [f"S:x={x}"]
    for _ in range(n_steps):
        sign = "+" if rng.random() < 0.5 else "-"
        a = int(rng.integers(1, 5))
        x = (x + a) % 10 if sign == "+" else (x - a) % 10
        parts.append(f"{sign}{a}")
    return ";".join(parts) + "=>", str(x)


def build_mod10_batch(rng: np.random.Generator, bs: int, seq_len: int, lo: int = 1, hi: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_arr = np.zeros((bs, seq_len), dtype=np.int32)
    y_arr = np.zeros((bs, seq_len), dtype=np.int32)
    w_arr = np.ones((bs, seq_len), dtype=np.float32)
    for b in range(bs):
        buf = bytearray()
        ans_pos: list[int] = []
        while len(buf) < seq_len + 1:
            n_st = int(rng.integers(lo, hi + 1))
            pr, ans = gen_mod10_program(rng, n_st)
            pos = len(buf) + len(pr)
            buf.extend((pr + ans + "\n").encode("utf-8"))
            ans_pos.append(pos)
        seq = np.frombuffer(bytes(buf[: seq_len + 1]), dtype=np.uint8).astype(np.int32)
        x_arr[b] = seq[:-1]
        y_arr[b] = seq[1:]
        for p in ans_pos:
            if 1 <= p <= seq_len:
                w_arr[b, p - 1] = 15.0  # Strong supervision on exact answer token after `=>`
    return x_arr, y_arr, w_arr


def eval_mod10_exact(model: nn.Module, items: list[tuple[str, str]], arch: str, n_loops: int = 8, bs: int = 128) -> float:
    by_len: dict[int, list[tuple[str, str]]] = {}
    for pr, ans in items:
        by_len.setdefault(len(pr), []).append((pr, ans))
    ok = 0
    for _, grp in by_len.items():
        for s in range(0, len(grp), bs):
            sub = grp[s : s + bs]
            toks = np.stack([encode_ascii(pr) for pr, _ in sub])
            lg = model(mx.array(toks)) if arch == "flat" else model(mx.array(toks), n_loops=n_loops)
            pred = mx.argmax(lg[:, -1, :], axis=-1)
            mx.eval(pred)
            p_np = np.asarray(pred, dtype=np.int32)
            for i, (_, ans) in enumerate(sub):
                if chr(int(p_np[i])) == ans:
                    ok += 1
    return round(ok / max(1, len(items)), 4)


def run_surgeon_1d(model: LoopedNanoLM, ood_med: list[tuple[str, str]], ood_hard: list[tuple[str, str]], k_eval: int = 16) -> dict:
    probe, held = ood_med[:100], ood_med[100:]
    orig = np.asarray(model.core[0].proj.weight).copy()
    base_p = eval_mod10_exact(model, probe, "looped", n_loops=k_eval)
    base_h = eval_mod10_exact(model, held, "looped", n_loops=k_eval)
    base_hd = eval_mod10_exact(model, ood_hard, "looped", n_loops=k_eval)
    print(f"\n[1D LM SURGEON K={k_eval}] Base Probe100={base_p*100:.1f}% | Held400={base_h*100:.1f}% | Hard={base_hd*100:.1f}%")
    best = (base_p, None)
    hd = model.cfg.d_model // model.cfg.n_heads
    for h in range(model.cfg.n_heads):
        for sc in (0.0, 0.5, 1.25, 1.5):
            w = orig.copy()
            w[:, h * hd : (h + 1) * hd] *= sc
            model.core[0].proj.weight = mx.array(w)
            acc = eval_mod10_exact(model, probe, "looped", n_loops=k_eval)
            if acc > best[0]:
                best = (acc, (h, sc))
    if best[1] is None:
        model.core[0].proj.weight = mx.array(orig)
        return {"base_held400": base_h, "base_hard": base_hd, "best_edit": None, "held400_delta_pp": 0.0}
    h, sc = best[1]
    w = orig.copy()
    w[:, h * hd : (h + 1) * hd] *= sc
    model.core[0].proj.weight = mx.array(w)
    nh = eval_mod10_exact(model, held, "looped", n_loops=k_eval)
    nhd = eval_mod10_exact(model, ood_hard, "looped", n_loops=k_eval)
    model.core[0].proj.weight = mx.array(orig)
    dm = round((nh - base_h) * 100, 2)
    dh = round((nhd - base_hd) * 100, 2)
    print(f"  Best 1-head core.0.head_{h}={sc}: Probe100={best[0]*100:.1f}% | Held400={nh*100:.1f}% ({dm:+.2f}pp) | Hard={nhd*100:.1f}% ({dh:+.2f}pp)")
    return {"base_held400": base_h, "base_hard": base_hd, "best_edit": f"core.0.head_{h}_scale({sc})", "new_held400": nh, "new_hard": nhd, "held400_delta_pp": dm, "hard_delta_pp": dh}


def train_model(arch: str, train_corpus: np.ndarray, steps: int, bs: int, seq_len: int, seed: int):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    cfg = LMConfig(max_seq_len=max(160, seq_len))
    model = FlatNanoLM(cfg) if arch == "flat" else LoopedNanoLM(cfg)
    n_params = count_parameters(model)
    opt = PolarExpressANVIL(muon_lr=0.020, adam_lr=1.8e-3, weight_decay=0.015)
    ema = TailEMA(decay=0.985)
    warmup_steps = max(40, int(0.05 * steps))
    ema_start = int(0.75 * steps)

    def loss_flat(m, xb, yb, wb):
        ce = nn.losses.cross_entropy(m(xb), yb, reduction="none")
        return mx.sum(ce * wb) / mx.sum(wb)

    def loss_loop(m, xb, yb, wb, wk: int):
        _, traj, fp = m(xb, n_loops=4, warmup_loops=wk, return_trajectory=True, return_fp_loss=True)
        c1 = nn.losses.cross_entropy(traj[-1], yb, reduction="none")
        c2 = nn.losses.cross_entropy(traj[-2], yb, reduction="none")
        denom = mx.sum(wb)
        return 0.70 * (mx.sum(c1 * wb) / denom) + 0.30 * (mx.sum(c2 * wb) / denom) + 0.03 * fp

    vg = nn.value_and_grad(model, loss_flat if arch == "flat" else loss_loop)
    t0 = time.perf_counter()
    print(f"\n[PRE-NANO-012b] Training {arch.upper()} 1D Causal LM | params={n_params:,} | steps={steps}")
    half = bs // 2
    final_loss = 0.0
    for step in range(1, steps + 1):
        if step <= warmup_steps:
            lr_scale = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            lr_scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        xt, yt, wt = build_text_batch(train_corpus, rng, half, seq_len)
        xr, yr, wr = build_mod10_batch(rng, bs - half, seq_len, 1, 6)
        xb = mx.array(np.concatenate([xt, xr], axis=0))
        yb = mx.array(np.concatenate([yt, yr], axis=0))
        wb = mx.array(np.concatenate([wt, wr], axis=0))

        if arch == "flat":
            loss, grads = vg(model, xb, yb, wb)
        else:
            wk = int(rng.integers(2, 8))
            loss, grads = vg(model, xb, yb, wb, wk)
        opt.update(model, grads, lr_scale=lr_scale)
        if step >= ema_start:
            ema.update(model)
        mx.eval(loss, model.parameters())
        final_loss = float(loss.item())
        if step in (1, 200, 600, 1000, steps):
            print(f"  [{arch:6s}] step {step:4d}/{steps} | loss={final_loss:.4f} | {time.perf_counter()-t0:.1f}s")

    ema.apply(model)
    mx.eval(model.parameters())
    return model, {"arch": arch, "params": n_params, "steps": steps, "train_sec": round(time.perf_counter() - t0, 2), "final_loss": round(final_loss, 5)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = pathlib.Path("runs/lm_text_corpus.txt").read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int32)
    cut = int(0.90 * len(arr))
    train_corpus, val_corpus = arr[:cut], arr[cut:]

    def make_eval(n, lo, hi, s):
        r = np.random.default_rng(s)
        return [gen_mod10_program(r, int(r.integers(lo, hi + 1))) for _ in range(n)]

    eval_id = make_eval(500, 1, 6, 9101)
    eval_med = make_eval(500, 7, 10, 9102)
    eval_hard = make_eval(500, 11, 16, 9103)

    flat_m, flat_info = train_model("flat", train_corpus, args.steps, args.batch_size, args.seq_len, args.seed)
    loop_m, loop_info = train_model("looped", train_corpus, args.steps, args.batch_size, args.seq_len, args.seed)

    flat_m.save_weights("runs/pre_nano_012b_flat_lm.safetensors")
    loop_m.save_weights("runs/pre_nano_012b_looped_lm_v2.safetensors")

    flat_bpb = eval_text_bpb(flat_m, val_corpus, "flat", seq_len=args.seq_len)
    flat_r = {
        "id": eval_mod10_exact(flat_m, eval_id, "flat"),
        "ood_med": eval_mod10_exact(flat_m, eval_med, "flat"),
        "ood_hard": eval_mod10_exact(flat_m, eval_hard, "flat"),
    }
    print(f"\n[FLAT {flat_info['params']/1e6:.2f}M] Val BPB={flat_bpb:.4f} | ID(1..6)={flat_r['id']*100:.1f}% | OOD-Med(7..10)={flat_r['ood_med']*100:.1f}% | OOD-Hard(11..16)={flat_r['ood_hard']*100:.1f}%")

    ks = (4, 8, 12, 16, 24)
    loop_bpb, loop_r = {}, {"id": {}, "ood_med": {}, "ood_hard": {}}
    for k in ks:
        loop_bpb[str(k)] = eval_text_bpb(loop_m, val_corpus, "looped", n_loops=k, seq_len=args.seq_len)
        loop_r["id"][str(k)] = eval_mod10_exact(loop_m, eval_id, "looped", n_loops=k)
        loop_r["ood_med"][str(k)] = eval_mod10_exact(loop_m, eval_med, "looped", n_loops=k)
        loop_r["ood_hard"][str(k)] = eval_mod10_exact(loop_m, eval_hard, "looped", n_loops=k)
        print(
            f"  [LOOPED {loop_info['params']/1e6:.2f}M K={k:2d}] Val BPB={loop_bpb[str(k)]:.4f} | "
            f"ID(1..6)={loop_r['id'][str(k)]*100:5.1f}% | OOD-Med(7..10)={loop_r['ood_med'][str(k)]*100:5.1f}% | "
            f"OOD-Hard(11..16)={loop_r['ood_hard'][str(k)]*100:5.1f}%"
        )

    # Token-adaptive latent convergence: easy English prose vs hard OOD answer tokens
    rng_d = np.random.default_rng(123)
    xb_t, _, _ = build_text_batch(val_corpus, rng_d, 32, 96)
    _, d_txt = loop_m(mx.array(xb_t), n_loops=12, return_deltas=True)
    mx.eval(d_txt)
    prose_dh = [round(float(mx.mean(d).item()), 4) for d in d_txt]
    same_l = [pr for pr, _ in eval_med if len(pr) == len(eval_med[0][0])][:64]
    _, d_r = loop_m(mx.array(np.stack([encode_ascii(pr) for pr in same_l])), n_loops=12, return_deltas=True)
    mx.eval(d_r)
    ans_dh = [round(float(mx.mean(d[:, -1]).item()), 4) for d in d_r]
    print(f"\n[Token-Adaptive Latent Delta dh(k)]")
    print(f"  Prose  K=1..12: {prose_dh}")
    print(f"  Reason K=1..12: {ans_dh}")

    surgeon = run_surgeon_1d(loop_m, eval_med, eval_hard, k_eval=16)

    best_med = max(loop_r["ood_med"].values())
    best_hard = max(loop_r["ood_hard"].values())
    best_bpb = min(loop_bpb.values())
    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-012b",
        "flat_train": flat_info,
        "looped_train": loop_info,
        "param_ratio": round(flat_info["params"] / loop_info["params"], 2),
        "flat_eval": {"val_bpb": flat_bpb, "reasoning": flat_r},
        "looped_eval": {"val_bpb": loop_bpb, "reasoning": loop_r},
        "adaptive_dynamics": {"prose_dh": prose_dh, "reasoning_ans_dh": ans_dh},
        "wsp_surgeon": surgeon,
        "gates": {
            "gain_ood_med_pp": round((best_med - flat_r["ood_med"]) * 100, 2),
            "gain_ood_hard_pp": round((best_hard - flat_r["ood_hard"]) * 100, 2),
            "bpb_delta_looped_minus_flat": round(best_bpb - flat_bpb, 4),
            "gate_ood_pass": bool((best_med - flat_r["ood_med"]) >= 0.15 or (best_hard - flat_r["ood_hard"]) >= 0.15),
            "gate_bpb_pass": bool((best_bpb - flat_bpb) <= 0.08),
        },
    }
    p = pathlib.Path("runs/pre_nano_012b_looped_lm_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p}\nGATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
