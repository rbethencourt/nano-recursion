#!/usr/bin/env python3
"""PRE-NANO-030 Track 1b: 100%-Verified-Unique Multi-View JEPA-Dirac-Loop SOTA Push.

Fixes the single confound discovered in Track 1 (random 34-44 clue View-2 masks were occasionally
under-determined, creating a CE floor of ~0.12-0.24):
  1. Precomputes 100%-VERIFIED-UNIQUE (`count_solutions == 1`) low-overlap complementary View-2
     puzzles for all 24,000 training Sudoku boards (cached to runs/sudoku_unique_view2_v1.npz).
  2. Runs a clean 3-arm SOTA showdown (2,400 steps, bs=64, ~3.02M params, zero hardcoded rules):
       - Arm A (`24k_fixed_dirac_ce`): exact 1-to-1 apples-to-apples match to Paper 1's
         TitansLoopedSudoku (58.6% TAPS record), testing Sparse Dirac-Loop + InfiLoop + TAPS alone.
       - Arm B (`24k_unique_mv_ce`): 100%-unique 2-view control (exact same views as Arm C, CE-only).
       - Arm C (`24k_unique_mv_jepa`): 100%-unique Multi-View Recursive JEPA-Dirac-Loop!
  3. Evaluates ID(500), OOD-Hard(500) (Picard vs TAPS up to K=96), and @DeepNeuron's 436 Blind v1.2
     boards (single-pass D0 Active Signed-Sheaf H^1 + Active Betti-1 + zero-search PARALLAX).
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
from sudoku_data import count_solutions, load_or_build_sudoku_splits

ROOT = pathlib.Path(__file__).resolve().parent


def build_or_load_unique_view2(puz_tr: np.ndarray, sol_tr: np.ndarray, cache_path: pathlib.Path, seed: int = 2027) -> np.ndarray:
    """Build 100%-verified-unique low-overlap View-2 puzzles for every training board."""
    if cache_path.exists():
        d = np.load(cache_path)
        print(f"[unique-view2] Loaded cached verified-unique View-2 from {cache_path} (overlap={float(d['mean_overlap']):.3f}, clues={float(d['mean_clues']):.1f})", flush=True)
        return d["view2"].astype(np.int32)

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    N = len(puz_tr)
    v2_all = np.zeros_like(puz_tr, dtype=np.int32)
    overlaps = []
    clue_counts = []

    for i in range(N):
        p1 = puz_tr[i]
        sol = sol_tr[i]
        is_g1 = p1 > 0
        blanks = np.where(~is_g1)[0].copy()
        givens = np.where(is_g1)[0].copy()
        rng.shuffle(blanks)
        rng.shuffle(givens)

        # Start with ALL blanks of View 1 + enough givens of View 1 so count_solutions == 1
        # (typically ~42-46 clues total, heavily complementary to View 1!)
        order = np.concatenate([blanks, givens])
        # Binary/incremental find minimal prefix of `order` (starting at 42) that is uniquely solvable
        k = min(81, max(40, len(blanks) + 4))
        board = [0] * 81
        for idx in order[:k]:
            board[int(idx)] = int(sol[idx])
        while count_solutions(board, limit=2) != 1 and k < 81:
            add = min(4, 81 - k)
            for idx in order[k : k + add]:
                board[int(idx)] = int(sol[idx])
            k += add

        # Now greedily prune overlapping clues (from `givens` first, then random) down to target in [33, 42]
        target_clues = int(rng.integers(33, 43))
        cur_clues = sum(1 for v in board if v > 0)
        if cur_clues > target_clues:
            # Prefer removing clues that overlap View 1 so View 2 stays genuinely complementary!
            prune_cands = [int(c) for c in givens if board[int(c)] > 0] + [int(c) for c in blanks if board[int(c)] > 0]
            for c in prune_cands:
                if cur_clues <= target_clues:
                    break
                saved = board[c]
                board[c] = 0
                if count_solutions(board, limit=2) == 1:
                    cur_clues -= 1
                else:
                    board[c] = saved

        v2 = np.array(board, dtype=np.int32)
        v2_all[i] = v2
        g2 = v2 > 0
        overlaps.append(float(np.sum(is_g1 & g2)) / max(1, int(np.sum(g2))))
        clue_counts.append(int(np.sum(g2)))
        if (i + 1) % 6000 == 0:
            print(f"  [unique-view2] {i+1:5d}/{N} | mean_clues={np.mean(clue_counts):.1f} | mean_overlap={np.mean(overlaps):.3f} | {time.perf_counter()-t0:.1f}s", flush=True)

    mean_ov = float(np.mean(overlaps))
    mean_cl = float(np.mean(clue_counts))
    np.savez_compressed(cache_path, view2=v2_all, mean_overlap=mean_ov, mean_clues=mean_cl)
    print(f"[unique-view2] Built & verified {N} unique View-2 puzzles in {time.perf_counter()-t0:.1f}s (clues={mean_cl:.1f}, overlap={mean_ov:.3f})", flush=True)
    return v2_all


def train_arm_unique(
    arm_name: str,
    topo: dict[str, np.ndarray],
    splits: dict,
    view2_tr: np.ndarray,
    use_jepa: bool,
    fixed_single_view: bool,
    steps: int,
    batch_size: int,
    seed: int,
    blind_pack: tuple,
) -> dict:
    puz_tr = splits["train"]["puzzles"]
    sol_tr = splits["train"]["solutions"]  # 1..9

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

    def loss_ce_only(m: DiracLoopSudoku, x1: mx.array, x2: mx.array, yb: mx.array, b1: mx.array, b2: mx.array, wk: int):
        _, t1, fp1 = m(x1, n_loops=6, warmup_loops=wk, return_trajectory=True)
        l1 = 0.55 * ce_bw(t1[-1], yb, b1) + 0.30 * ce_bw(t1[-2], yb, b1) + 0.15 * ce_bw(t1[-3], yb, b1) + 0.05 * fp1
        if fixed_single_view:
            return l1
        _, t2, fp2 = m(x2, n_loops=6, warmup_loops=wk, return_trajectory=True)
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
        p1 = m.jepa_pred(h1)
        p2 = m.jepa_pred(h2)
        jepa_align = 0.5 * (mx.mean((p1 - h2_tgt) ** 2) + mx.mean((p2 - h1_tgt) ** 2))
        vreg = 0.5 * (vicreg_loss(h1) + vicreg_loss(h2))
        return 0.5 * (l1 + l2) + jepa_w * (jepa_align + 0.08 * vreg)

    vg_ce = nn.value_and_grad(model, loss_ce_only)
    vg_jepa = nn.value_and_grad(model, loss_jepa)
    eff_bs = batch_size if fixed_single_view else max(16, batch_size // 2)

    t0 = time.perf_counter()
    print(
        f"\n================ [TRACK 1b ARM: {arm_name}] jepa={use_jepa} | fixed={fixed_single_view} "
        f"| params={n_params:,} | steps={steps} | eff_bs={eff_bs}x{1 if fixed_single_view else 2} ================",
        flush=True,
    )
    final_loss = 0.0
    for step in range(1, steps + 1):
        if step <= warmup_steps:
            lr_scale = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            lr_scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

        idx = rng.integers(0, len(puz_tr), size=eff_bs)
        x1_np = puz_tr[idx]
        x2_np = x1_np if fixed_single_view else view2_tr[idx]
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
    ckpt_path = ROOT / "runs" / f"pre_nano_030_1b_{arm_name}_seed{seed}.safetensors"
    model.save_weights(str(ckpt_path))

    ks = (8, 16, 32, 48, 64, 96)
    id_pic, _ = eval_dirac_sudoku(model, splits["id"]["puzzles"], splits["id"]["solutions"], ks=(16, 48, 64), use_taps=False)
    hd_pic, _ = eval_dirac_sudoku(model, splits["ood_hard"]["puzzles"], splits["ood_hard"]["solutions"], ks=ks, use_taps=False)
    hd_taps, _ = eval_dirac_sudoku(model, splits["ood_hard"]["puzzles"], splits["ood_hard"]["solutions"], ks=ks, use_taps=True)
    best_pic = max(v["exact_board_acc"] for v in hd_pic.values())
    best_taps = max(v["exact_board_acc"] for v in hd_taps.values())
    print(
        f"  [{arm_name} EVAL] ID(K64)={id_pic['64']['exact_board_acc']*100:.1f}% | "
        f"OOD-Hard Picard={best_pic*100:.1f}% (K48:{hd_pic['48']['exact_board_acc']*100:.1f}%, K64:{hd_pic['64']['exact_board_acc']*100:.1f}%, K96:{hd_pic['96']['exact_board_acc']*100:.1f}%) | "
        f"OOD-Hard TAPS={best_taps*100:.1f}% (K64:{hd_taps['64']['exact_board_acc']*100:.1f}%, K96:{hd_taps['96']['exact_board_acc']*100:.1f}%)",
        flush=True,
    )

    pairs, strata_masks, shuf_strs, shuf_boards = blind_pack
    _, aux_b = eval_dirac_sudoku(model, shuf_boards, None, ks=(64,), use_taps=True)
    sigs = compute_active_sheaf_h1_metrics(shuf_boards, aux_b["probs"], aux_b["preds"], aux_b["e_states"], topo)
    sigs["dh_last_only"] = aux_b["dh_last"]

    blind_res = {}
    print(f"  [{arm_name} BLIND v1.2 D0 (K=64 TAPS, ZERO SEARCH)]:", flush=True)
    for sname in [
        "dh_last_only",
        "E_hard_only",
        "active_betti1",
        "active_H1_harm",
        "active_dirac_H1",
        "sheaf_active_H1_combo",
        "E_hard_plus_active_H1",
    ]:
        st, solved, _, _ = grade_blind_dict(pairs, strata_masks, shuf_strs, aux_b["preds"], sigs[sname])
        blind_res[sname] = {
            "solved": int(solved.sum()),
            "all_218_win": round(st["all_218"]["win_rate_half_ties"], 4),
            "all_218_auroc": round(st["all_218"]["auroc"], 4),
            "review_212_auroc": round(st["review_212"]["auroc"], 4),
            "singles_19_win": round(st["singles_19"]["win_rate_half_ties"], 4),
            "singles_19_auroc": round(st["singles_19"]["auroc"], 4),
            "hall_7_wins": f"{st['hall_7']['wins']}/7",
            "inter_6_wins": f"{st['intersection_6']['wins']}/6",
        }
        r = blind_res[sname]
        print(
            f"    {sname:<22s} | Sol={r['solved']:3d}/218 | All218={r['all_218_win']*100:5.1f}% ({r['all_218_auroc']:.4f}) | "
            f"Sng19={r['singles_19_win']*100:5.1f}% ({r['singles_19_auroc']:.4f}) | H7={r['hall_7_wins']} I6={r['inter_6_wins']}",
            flush=True,
        )

    return {
        "arm_name": arm_name,
        "use_jepa": use_jepa,
        "fixed_single_view": fixed_single_view,
        "seed": seed,
        "params": n_params,
        "steps": steps,
        "train_sec": train_sec,
        "final_loss": round(final_loss, 5),
        "ckpt": str(ckpt_path),
        "id_picard": id_pic,
        "ood_hard_picard": hd_pic,
        "ood_hard_taps": hd_taps,
        "best_ood_hard_picard": best_pic,
        "best_ood_hard_taps": best_taps,
        "blind_v1_2_d0": blind_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prep-only", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    splits = load_or_build_sudoku_splits(str(ROOT / "runs" / "sudoku_splits_v1.npz"))
    view2_tr = build_or_load_unique_view2(
        splits["train"]["puzzles"], splits["train"]["solutions"], ROOT / "runs" / "sudoku_unique_view2_v1.npz"
    )
    if args.prep_only:
        return

    topo = build_jpos_topology()
    base = ROOT / "runs" / "upstream_v1_2"
    pairs = parse_pairs(base / "pairs.txt")
    strata = json.loads((base / "strata.json").read_text())
    cases_by_src = {c["source"]: c for c in strata["cases"]}
    strata_masks = {
        "all_218": np.arange(218),
        "review_212": np.array([i for i, p in enumerate(pairs) if cases_by_src[p["source"]]["review"][:2] == ["stall", "stall"]]),
        "singles_19": np.array([i for i, p in enumerate(pairs) if cases_by_src[p["source"]]["singles"][:2] == ["stall", "stall"]]),
        "hall_7": np.array([i for i, p in enumerate(pairs) if cases_by_src[p["source"]]["hall"][:2] == ["stall", "stall"]]),
        "intersection_6": np.array([i for i, p in enumerate(pairs) if cases_by_src[p["source"]]["hall"][:2] == ["stall", "stall"] and p["source"] != 405]),
    }
    all_strs = [p["sol_str"] for p in pairs] + [p["imp_str"] for p in pairs]
    perm = np.random.default_rng(2026).permutation(len(all_strs))
    shuf_strs = [all_strs[i] for i in perm]
    shuf_boards = np.array([[int(c) for c in s] for s in shuf_strs], dtype=np.int32)
    blind_pack = (pairs, strata_masks, shuf_strs, shuf_boards)

    out_p = ROOT / "runs" / "pre_nano_030_track1b_unique_jepa.json"
    arms = [
        ("24k_fixed_dirac_ce", False, True),
        ("24k_unique_mv_ce", False, False),
        ("24k_unique_mv_jepa", True, False),
    ]
    results = {}
    for aname, uj, fsv in arms:
        results[aname] = train_arm_unique(
            aname, topo, splits, view2_tr, uj, fsv, args.steps, args.batch_size, args.seed, blind_pack
        )
        out_p.write_text(
            json.dumps(
                {
                    "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "prereg": "PRE-NANO-030-Track1b",
                    "seed": args.seed,
                    "elapsed_sec": round(time.perf_counter() - t0, 1),
                    "arms": results,
                },
                indent=2,
            )
        )

    print(f"\n=== PRE-NANO-030 TRACK 1b COMPLETE ({time.perf_counter()-t0:.1f}s) ===", flush=True)
    for k, v in results.items():
        s = v["blind_v1_2_d0"]["sheaf_active_H1_combo"]
        print(
            f"  {k:<20s} | ID={v['id_picard']['64']['exact_board_acc']*100:5.1f}% | "
            f"OOD-Hard Picard={v['best_ood_hard_picard']*100:5.1f}% | TAPS={v['best_ood_hard_taps']*100:5.1f}% | "
            f"Blind Sol={s['solved']:3d}/218 | All218 AU={s['all_218_auroc']:.4f} | Sng19 AU={s['singles_19_auroc']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
