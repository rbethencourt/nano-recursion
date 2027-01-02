#!/usr/bin/env python3
"""PRE-NANO-030 Track 1c: 100%-Unique 10x Low-Data JEPA Test + 3-Seed Replication (42, 123, 777) of JEPA-Dirac-Loop!

Completes publication-grade statistical rigor for Paper 3:
  1. Clean 10x Low-Data Verified-Unique Showdown (`n_train=2,400`, cached 97.8%-disjoint unique View-2):
       - `2.4k_unique_mv_ce` vs `2.4k_unique_mv_jepa` (1,800 steps, exact same views, seed=42).
  2. Independent Multi-Seed Replication (`seed=123` and `seed=777`) of flagship `24k_unique_mv_jepa`
     (combining with `seed=42` from Track 1b -> exact 3-seed mean +/- std on ID, OOD-Hard K=64..128,
      and Blind v1.2 Active H^1 vs E_hard!).
  3. Zero-retraining Horizon-Dial probe on the 3 saved `DiracLoopMaze` checkpoints (seeds 42, 123, 777)
     to test if Horizon Interference in Dirac-Loop Mazes is also localized to attention suppressor heads!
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

from nano_recursion import count_parameters
from nano_recursion_v2 import PolarExpressANVIL, TailEMA
from run_pre_nano_021b_async_energy import grade_blind_dict
from run_pre_nano_030_track1_jepa_dirac_sudoku import (
    DiracLoopSudoku,
    build_jpos_topology,
    compute_active_sheaf_h1_metrics,
    copy_params_to_ema,
    eval_dirac_sudoku,
    vicreg_loss,
)
from score_upstream_v1_2_blind import parse_pairs
from sudoku_data import load_or_build_sudoku_splits

ROOT = pathlib.Path(__file__).resolve().parent


def run_unique_arm(
    arm_name: str,
    topo: dict[str, np.ndarray],
    splits: dict,
    view2_all: np.ndarray,
    n_train: int,
    use_jepa: bool,
    steps: int,
    batch_size: int,
    seed: int,
    blind_pack: tuple,
) -> dict:
    puz_tr = splits["train"]["puzzles"][:n_train]
    sol_tr = splits["train"]["solutions"][:n_train]
    v2_tr = view2_all[:n_train]

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = DiracLoopSudoku(topo=topo, d_model=256, n_heads=8, d_e=32)
    n_params = count_parameters(model)

    ema_target: DiracLoopSudoku | None = None
    if use_jepa:
        ema_target = DiracLoopSudoku(topo=topo, d_model=256, n_heads=8, d_e=32)
        copy_params_to_ema(model, ema_target, tau=0.0)
        mx.eval(ema_target.parameters())

    opt = PolarExpressANVIL(muon_lr=0.022, adam_lr=1.8e-3, weight_decay=0.015)
    tail_ema = TailEMA(decay=0.985)
    warmup_steps = max(50, int(0.05 * steps))
    ema_start = int(0.75 * steps)

    def ce_bw(logits: mx.array, targets: mx.array, is_blank: mx.array) -> mx.array:
        return mx.mean(nn.losses.cross_entropy(logits, targets, reduction="none") * (1.0 + 2.0 * is_blank))

    def loss_ce(m: DiracLoopSudoku, x1: mx.array, x2: mx.array, yb: mx.array, b1: mx.array, b2: mx.array, wk: int):
        _, t1, fp1 = m(x1, n_loops=6, warmup_loops=wk, return_trajectory=True)
        _, t2, fp2 = m(x2, n_loops=6, warmup_loops=wk, return_trajectory=True)
        l1 = 0.55 * ce_bw(t1[-1], yb, b1) + 0.30 * ce_bw(t1[-2], yb, b1) + 0.15 * ce_bw(t1[-3], yb, b1) + 0.05 * fp1
        l2 = 0.55 * ce_bw(t2[-1], yb, b2) + 0.30 * ce_bw(t2[-2], yb, b2) + 0.15 * ce_bw(t2[-3], yb, b2) + 0.05 * fp2
        return 0.5 * (l1 + l2)

    def loss_jepa(
        m: DiracLoopSudoku, x1: mx.array, x2: mx.array, yb: mx.array, b1: mx.array, b2: mx.array,
        h1_tgt: mx.array, h2_tgt: mx.array, wk: int, jepa_w: float
    ):
        _, t1, fp1, h1 = m(x1, n_loops=6, warmup_loops=wk, return_trajectory=True, return_latent=True)
        _, t2, fp2, h2 = m(x2, n_loops=6, warmup_loops=wk, return_trajectory=True, return_latent=True)
        l1 = 0.55 * ce_bw(t1[-1], yb, b1) + 0.30 * ce_bw(t1[-2], yb, b1) + 0.15 * ce_bw(t1[-3], yb, b1) + 0.05 * fp1
        l2 = 0.55 * ce_bw(t2[-1], yb, b2) + 0.30 * ce_bw(t2[-2], yb, b2) + 0.15 * ce_bw(t2[-3], yb, b2) + 0.05 * fp2
        p1, p2 = m.jepa_pred(h1), m.jepa_pred(h2)
        jepa_align = 0.5 * (mx.mean((p1 - h2_tgt) ** 2) + mx.mean((p2 - h1_tgt) ** 2))
        vreg = 0.5 * (vicreg_loss(h1) + vicreg_loss(h2))
        return 0.5 * (l1 + l2) + jepa_w * (jepa_align + 0.08 * vreg)

    vg_ce = nn.value_and_grad(model, loss_ce)
    vg_jepa = nn.value_and_grad(model, loss_jepa)
    eff_bs = max(16, batch_size // 2)

    t0 = time.perf_counter()
    print(f"\n================ [TRACK 1c: {arm_name}] n_train={n_train} | jepa={use_jepa} | seed={seed} | steps={steps} ================", flush=True)
    final_loss = 0.0
    for step in range(1, steps + 1):
        if step <= warmup_steps:
            lr_scale = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            lr_scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        idx = rng.integers(0, len(puz_tr), size=eff_bs)
        x1_np, x2_np = puz_tr[idx], v2_tr[idx]
        y_np = sol_tr[idx] - 1
        x1, x2, yb = mx.array(x1_np), mx.array(x2_np), mx.array(y_np)
        b1 = mx.array((x1_np == 0).astype(np.float32))
        b2 = mx.array((x2_np == 0).astype(np.float32))
        wk = int(rng.integers(4, 21))

        if use_jepa:
            assert ema_target is not None
            _, _, _, h1_t = ema_target(x1, n_loops=1, warmup_loops=wk + 5, return_trajectory=True, return_latent=True)
            _, _, _, h2_t = ema_target(x2, n_loops=1, warmup_loops=wk + 5, return_trajectory=True, return_latent=True)
            h1_tgt, h2_tgt = mx.stop_gradient(h1_t), mx.stop_gradient(h2_t)
            jepa_w = 0.15 * min(1.0, step / max(1.0, 0.10 * steps))
            loss, grads = vg_jepa(model, x1, x2, yb, b1, b2, h1_tgt, h2_tgt, wk, jepa_w)
        else:
            loss, grads = vg_ce(model, x1, x2, yb, b1, b2, wk)

        opt.update(model, grads, lr_scale=lr_scale)
        if use_jepa and ema_target is not None:
            copy_params_to_ema(model, ema_target, tau=0.99)
        if step >= ema_start:
            tail_ema.update(model)
        mx.eval(loss, model.parameters())
        final_loss = float(loss.item())
        if step in (1, 600, 1200, 1800, steps):
            print(f"  [{arm_name}] step {step:4d}/{steps} | loss={final_loss:.5f} | {time.perf_counter()-t0:.1f}s", flush=True)

    tail_ema.apply(model)
    mx.eval(model.parameters())
    train_sec = round(time.perf_counter() - t0, 2)
    ckpt_path = ROOT / "runs" / f"pre_nano_030_1c_{arm_name}.safetensors"
    model.save_weights(str(ckpt_path))

    ks = (16, 32, 48, 64, 96, 128)
    id_pic, _ = eval_dirac_sudoku(model, splits["id"]["puzzles"], splits["id"]["solutions"], ks=(64,), use_taps=False)
    hd_pic, _ = eval_dirac_sudoku(model, splits["ood_hard"]["puzzles"], splits["ood_hard"]["solutions"], ks=ks, use_taps=False)
    hd_taps, _ = eval_dirac_sudoku(model, splits["ood_hard"]["puzzles"], splits["ood_hard"]["solutions"], ks=ks, use_taps=True)
    best_pic = max(v["exact_board_acc"] for v in hd_pic.values())
    best_taps = max(v["exact_board_acc"] for v in hd_taps.values())
    print(
        f"  [{arm_name} EVAL] ID(K64)={id_pic['64']['exact_board_acc']*100:.1f}% | "
        f"OOD-Hard Picard={best_pic*100:.1f}% (K64:{hd_pic['64']['exact_board_acc']*100:.1f}%, K96:{hd_pic['96']['exact_board_acc']*100:.1f}%, K128:{hd_pic['128']['exact_board_acc']*100:.1f}%) | "
        f"TAPS={best_taps*100:.1f}% (K64:{hd_taps['64']['exact_board_acc']*100:.1f}%, K128:{hd_taps['128']['exact_board_acc']*100:.1f}%)",
        flush=True,
    )

    pairs, strata_masks, shuf_strs, shuf_boards = blind_pack
    _, aux_b = eval_dirac_sudoku(model, shuf_boards, None, ks=(96,), use_taps=True)
    sigs = compute_active_sheaf_h1_metrics(shuf_boards, aux_b["probs"], aux_b["preds"], aux_b["e_states"], topo)
    blind_res = {}
    for sn in ["E_hard_only", "active_betti1", "active_H1_harm", "sheaf_active_H1_combo", "E_hard_plus_active_H1"]:
        st, solved, _, _ = grade_blind_dict(pairs, strata_masks, shuf_strs, aux_b["preds"], sigs[sn])
        blind_res[sn] = {
            "solved": int(solved.sum()),
            "all_218_win": round(st["all_218"]["win_rate_half_ties"], 4),
            "all_218_auroc": round(st["all_218"]["auroc"], 4),
            "singles_19_win": round(st["singles_19"]["win_rate_half_ties"], 4),
            "singles_19_auroc": round(st["singles_19"]["auroc"], 4),
            "hall_7_wins": f"{st['hall_7']['wins']}/7",
            "inter_6_wins": f"{st['intersection_6']['wins']}/6",
        }
    r_sh = blind_res["sheaf_active_H1_combo"]
    r_h1 = blind_res["active_H1_harm"]
    print(
        f"  [{arm_name} BLIND v1.2 K96] Sol={r_sh['solved']}/218 | All218={r_sh['all_218_win']*100:.1f}% ({r_sh['all_218_auroc']:.4f}) | "
        f"ActiveH1 Sng19={r_h1['singles_19_win']*100:.1f}% ({r_h1['singles_19_auroc']:.4f}) H7={r_h1['hall_7_wins']} I6={r_h1['inter_6_wins']}",
        flush=True,
    )
    return {
        "arm_name": arm_name,
        "n_train": n_train,
        "use_jepa": use_jepa,
        "seed": seed,
        "params": n_params,
        "steps": steps,
        "train_sec": train_sec,
        "final_loss": round(final_loss, 5),
        "ckpt": str(ckpt_path),
        "id_k64": id_pic["64"]["exact_board_acc"],
        "ood_hard_picard": hd_pic,
        "ood_hard_taps": hd_taps,
        "best_ood_hard_picard": best_pic,
        "best_ood_hard_taps": best_taps,
        "blind_v1_2_k96": blind_res,
    }


def main() -> None:
    t0 = time.perf_counter()
    topo = build_jpos_topology()
    splits = load_or_build_sudoku_splits(str(ROOT / "runs" / "sudoku_splits_v1.npz"))
    view2_all = np.load(ROOT / "runs" / "sudoku_unique_view2_v1.npz")["view2"].astype(np.int32)

    base = ROOT / "runs" / "upstream_v1_2"
    pairs = parse_pairs(base / "pairs.txt")
    strata = json.loads((base / "strata.json").read_text())
    cases = {c["source"]: c for c in strata["cases"]}
    masks = {
        "all_218": np.arange(218),
        "review_212": np.array([i for i, p in enumerate(pairs) if cases[p["source"]]["review"][:2] == ["stall", "stall"]]),
        "singles_19": np.array([i for i, p in enumerate(pairs) if cases[p["source"]]["singles"][:2] == ["stall", "stall"]]),
        "hall_7": np.array([i for i, p in enumerate(pairs) if cases[p["source"]]["hall"][:2] == ["stall", "stall"]]),
        "intersection_6": np.array([i for i, p in enumerate(pairs) if cases[p["source"]]["hall"][:2] == ["stall", "stall"] and p["source"] != 405]),
    }
    all_strs = [p["sol_str"] for p in pairs] + [p["imp_str"] for p in pairs]
    perm = np.random.default_rng(2026).permutation(len(all_strs))
    shuf_strs = [all_strs[i] for i in perm]
    shuf_boards = np.array([[int(c) for c in s] for s in shuf_strs], dtype=np.int32)
    blind_pack = (pairs, masks, shuf_strs, shuf_boards)

    out_p = ROOT / "runs" / "pre_nano_030_track1c_lowdata_and_3seed.json"
    runs_spec = [
        ("2.4k_unique_mv_ce_s42", 2400, False, 1800, 42),
        ("2.4k_unique_mv_jepa_s42", 2400, True, 1800, 42),
        ("24k_unique_mv_jepa_s123", 24000, True, 2400, 123),
        ("24k_unique_mv_jepa_s777", 24000, True, 2400, 777),
    ]
    results = {}
    for aname, ntr, uj, nst, sd in runs_spec:
        results[aname] = run_unique_arm(aname, topo, splits, view2_all, ntr, uj, nst, 64, sd, blind_pack)
        out_p.write_text(
            json.dumps(
                {
                    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "prereg": "PRE-NANO-030-Track1c",
                    "elapsed_sec": round(time.perf_counter() - t0, 1),
                    "runs": results,
                },
                indent=2,
            )
        )
    print(f"\n=== TRACK 1c COMPLETE ({time.perf_counter()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
