#!/usr/bin/env python3
"""PRE-NANO-013: Nano-Recursion v2.0 x PARALLAX Matched-Position Hard Sudoku Control.

Implements the exact paired control proposed by @DeepNeuron on DeepNeuron/open-recursion#276:
  1. Reproduces the exact naked-single propagation breakdown on splits['imp_id'] and
     splits['imp_ood'] (verifying ~310/489/11 on ID and ~127/282/218 on OOD-Hard).
  2. For all 500 OOD-Hard boards (including the exact unresolved/stalled subset), creates
     matched pairs filling the EXACT SAME cell with:
       - Solvable twin: the true solution digit (1 global solution)
       - Impossible twin: the locally legal wrong digit (0 global solutions, 0 duplicate givens)
     guaranteeing identical clue counts (clue_auroc = 0.500) and identical clue positions!
  3. Evaluates Flat 21.24M, Looped v1 2.50M, Looped v2 2.72M (ARLoop+MUDD+ANVIL), and
     Looped v2 + 1-Head Surgery (head_7 * 1.3) across K in [8, 16, 24, 32, 48, 64],
     stratified by propagation depth AND by whether the model solved the solvable twin
     (including the critical `both_stalled` bucket!).
"""
from __future__ import annotations

import datetime
import json
import pathlib
import time

import mlx.core as mx
import numpy as np

from maze_data import compute_auroc
from run_pre_nano_009_arloop_v2 import LoopedNanoGPTv2, LoopedV2Config
from sudoku_data import BOX_IDX, COL_IDX, ROW_IDX, count_solutions, load_or_build_sudoku_splits, verify_sudoku_exact
from sudoku_recursion import FlatSudokuNanoGPT, LoopedSudokuNanoGPT, SudokuFlatConfig, SudokuLoopedConfig

# Precompute peer and unit index tables
ROWS = [[r * 9 + c for c in range(9)] for r in range(9)]
COLS = [[r * 9 + c for r in range(9)] for c in range(9)]
BOXES = [[(br + dr) * 9 + (bc + dc) for dr in range(3) for dc in range(3)] for br in (0, 3, 6) for bc in (0, 3, 6)]
UNITS = ROWS + COLS + BOXES
PEERS = [
    sorted({j for j in range(81) if j != i and (ROW_IDX[j] == ROW_IDX[i] or COL_IDX[j] == COL_IDX[i] or BOX_IDX[j] == BOX_IDX[i])})
    for i in range(81)
]


def check_local_contradiction(board: np.ndarray) -> bool:
    """True if duplicate digit in any unit, any blank has 0 legal digits, or any missing digit has 0 legal cells."""
    # 1. Duplicate digits in any unit
    for u in UNITS:
        seen = 0
        for idx in u:
            d = int(board[idx])
            if d > 0:
                bit = 1 << d
                if seen & bit:
                    return True
                seen |= bit
    # 2. Candidate bitmask per blank cell
    cands = [0] * 81
    for i in range(81):
        if board[i] == 0:
            used = 0
            for p in PEERS[i]:
                d = int(board[p])
                if d > 0:
                    used |= 1 << d
            avail = 0x3FE & ~used  # bits 1..9
            if avail == 0:
                return True
            cands[i] = avail
    # 3. Missing digit in a unit has nowhere to go
    for u in UNITS:
        present = 0
        possible = 0
        for idx in u:
            d = int(board[idx])
            if d > 0:
                present |= 1 << d
            else:
                possible |= cands[idx]
        if (present | possible) != 0x3FE:
            return True
    return False


def propagation_rounds_to_contradiction(board_in: np.ndarray) -> int | None:
    """Return 0 if immediate candidate failure, r>=1 if exposed after r simultaneous naked-single rounds, or None if stalled."""
    b = board_in.copy()
    if check_local_contradiction(b):
        return 0
    rnd = 0
    while True:
        singles: list[tuple[int, int]] = []
        for i in range(81):
            if b[i] == 0:
                used = 0
                for p in PEERS[i]:
                    d = int(b[p])
                    if d > 0:
                        used |= 1 << d
                avail = 0x3FE & ~used
                if avail == 0:
                    return rnd
                if avail & (avail - 1) == 0:
                    singles.append((i, avail.bit_length() - 1))
        if not singles:
            return None
        rnd += 1
        for i, d in singles:
            b[i] = d
        if check_local_contradiction(b):
            return rnd


def score_model_at_k(model, arch: str, puzzles: np.ndarray, k: int, bs: int = 128) -> dict[str, np.ndarray]:
    """Return domain-agnostic uncertainty scores (entropy, min_conf, late_dp, pred_digits)."""
    ent_l, minc_l, dp_l, pred_l = [], [], [], []
    for s in range(0, len(puzzles), bs):
        xb = mx.array(puzzles[s : s + bs])
        if arch == "flat":
            lg = model(xb)
            probs = mx.softmax(lg, axis=-1)
            dp = mx.zeros((xb.shape[0],), dtype=mx.float32)
        else:
            # Need penultimate & final loop for late_dp
            _, traj = model(xb, n_loops=k, return_trajectory=True)
            probs = mx.softmax(traj[-1], axis=-1)
            prev_p = mx.softmax(traj[max(0, len(traj) - 5)], axis=-1)
            dp = mx.mean(mx.abs(probs - prev_p), axis=(1, 2))
        pc = mx.clip(probs, 1e-6, 1.0)
        ent = -mx.mean(mx.sum(pc * mx.log(pc), axis=-1), axis=-1)
        minc = 1.0 - mx.min(mx.max(probs, axis=-1), axis=-1)
        pred = mx.argmax(probs, axis=-1) + 1
        mx.eval(ent, minc, dp, pred)
        ent_l.append(np.asarray(ent, dtype=np.float32))
        minc_l.append(np.asarray(minc, dtype=np.float32))
        dp_l.append(np.asarray(dp, dtype=np.float32))
        pred_l.append(np.asarray(pred, dtype=np.int32))
    return {
        "entropy": np.concatenate(ent_l),
        "min_conf": np.concatenate(minc_l),
        "late_dp": np.concatenate(dp_l),
        "pred_digits": np.concatenate(pred_l),
    }


def summarize_subset(sc_sol: dict, sc_imp: dict, idx: np.ndarray, arch: str) -> dict:
    if len(idx) == 0:
        return {"n": 0}
    labels = np.concatenate([np.zeros(len(idx)), np.ones(len(idx))])

    def z_pair(key: str):
        a, b = sc_sol[key][idx], sc_imp[key][idx]
        cat = np.concatenate([a, b])
        sd = float(cat.std())
        if sd < 1e-9:
            return np.zeros_like(a), np.zeros_like(b), 0.5, 0.5
        za, zb = (a - cat.mean()) / sd, (b - cat.mean()) / sd
        au = float(compute_auroc(np.concatenate([za, zb]), labels))
        wins = float((zb > za).mean())
        return za, zb, au, wins

    es, ei, ent_au, ent_w = z_pair("entropy")
    ms, mi, mc_au, mc_w = z_pair("min_conf")
    ds, di, dp_au, dp_w = z_pair("late_dp")

    if arch == "flat":
        ps, pi = es + ms, ei + mi
    else:
        ps, pi = es + ms + 0.5 * ds, ei + mi + 0.5 * di
    prim_au = float(compute_auroc(np.concatenate([ps, pi]), labels))
    prim_w = float((pi > ps).mean())
    return {
        "n": int(len(idx)),
        "primary_win_rate": round(prim_w, 4),
        "primary_auroc": round(prim_au, 4),
        "entropy_win_rate": round(ent_w, 4),
        "entropy_auroc": round(ent_au, 4),
        "min_conf_win_rate": round(mc_w, 4),
        "late_dp_win_rate": round(dp_w, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    splits = load_or_build_sudoku_splits("runs/sudoku_splits_v1.npz")

    # 1. Verify exact reproduction of @DeepNeuron's propagation breakdown
    prop_check = {}
    for sp_name in ("imp_id", "imp_ood"):
        puzs = splits[sp_name]["puzzles"]
        rounds = [propagation_rounds_to_contradiction(p) for p in puzs]
        r0 = sum(1 for r in rounds if r == 0)
        resolved = sum(1 for r in rounds if r is not None)
        stalled = sum(1 for r in rounds if r is None)
        prop_check[sp_name] = {"n": len(rounds), "before_blanks_r0": r0, "cumulative_after_forced": resolved, "still_unresolved": stalled}
        print(f"[PROP CHECK {sp_name:7s}] r0={r0}/{len(rounds)} | cumulative_forced={resolved}/{len(rounds)} | unresolved={stalled}/{len(rounds)}")

    # 2. Build the 500 matched-position, matched-clue OOD-Hard pairs
    src_puz = splits["ood_hard"]["puzzles"]
    src_sol = splits["ood_hard"]["solutions"]
    imp_puz = splits["imp_ood"]["puzzles"]
    c_pos = splits["imp_ood"]["corrupt_pos"]

    sol_twins = src_puz.copy()
    for i in range(len(src_puz)):
        p = int(c_pos[i])
        sol_twins[i, p] = src_sol[i, p]
    imp_twins = imp_puz.copy()

    # Exact verification of matched clue count, matched positions, and exact solution counts!
    assert np.array_equal(sol_twins > 0, imp_twins > 0), "Clue position mismatch!"
    clue_counts_sol = (sol_twins > 0).sum(axis=1)
    clue_counts_imp = (imp_twins > 0).sum(axis=1)
    assert np.array_equal(clue_counts_sol, clue_counts_imp), "Clue count mismatch!"
    sol_ok = all(count_solutions(sol_twins[i].tolist(), limit=2) == 1 for i in range(len(sol_twins)))
    imp_ok = all(count_solutions(imp_twins[i].tolist(), limit=1) == 0 for i in range(len(imp_twins)))
    assert sol_ok and imp_ok, f"Solution count verification failed: sol_ok={sol_ok}, imp_ok={imp_ok}"
    print(f"[PAIRS VERIFIED] 500 matched OOD-Hard pairs: identical clue counts & positions, clue_auroc=0.5000, 100% sol=1 & imp=0!")

    rounds_ood = [propagation_rounds_to_contradiction(p) for p in imp_twins]
    buckets = {
        "all_500": np.arange(len(imp_twins)),
        "round_0": np.array([i for i, r in enumerate(rounds_ood) if r == 0]),
        "round_1_2": np.array([i for i, r in enumerate(rounds_ood) if r in (1, 2)]),
        "round_3_plus": np.array([i for i, r in enumerate(rounds_ood) if r is not None and r >= 3]),
        "unresolved_stalled": np.array([i for i, r in enumerate(rounds_ood) if r is None]),
    }
    print("  Bucket sizes:", {k: len(v) for k, v in buckets.items()})

    # 3. Load all 4 models
    m_flat = FlatSudokuNanoGPT(SudokuFlatConfig())
    m_flat.load_weights("runs/pre_nano_005_sudoku_flat.safetensors")

    m_v1 = LoopedSudokuNanoGPT(SudokuLoopedConfig())
    m_v1.load_weights("runs/pre_nano_005_sudoku_looped.safetensors")

    m_v2 = LoopedNanoGPTv2(LoopedV2Config(vocab_size=10, out_dim=9, grid_size=9, use_dwconv=False, domain="sudoku"))
    m_v2.load_weights("runs/pre_nano_009_sudoku_arloop_v2.safetensors")

    m_v2s = LoopedNanoGPTv2(LoopedV2Config(vocab_size=10, out_dim=9, grid_size=9, use_dwconv=False, domain="sudoku"))
    m_v2s.load_weights("runs/pre_nano_009_sudoku_arloop_v2.safetensors")
    pw = np.asarray(m_v2s.core[0].proj.weight).copy()
    pw[:, 7 * 32 : 8 * 32] *= 1.3
    m_v2s.core[0].proj.weight = mx.array(pw)

    models_spec = [
        ("flat_21m", m_flat, "flat", [1]),
        ("looped_v1_2.5m", m_v1, "looped", [8, 16, 24, 32, 48, 64]),
        ("looped_v2_arloop_2.7m", m_v2, "looped", [8, 16, 24, 32, 48, 64]),
        ("looped_v2_surg_h7x1.3", m_v2s, "looped", [8, 16, 24, 32, 48, 64]),
    ]

    results: dict = {"propagation_check": prop_check, "bucket_sizes": {k: int(len(v)) for k, v in buckets.items()}, "models": {}}

    for name, model, arch, ks in models_spec:
        print(f"\n=== MODEL: {name} ===")
        results["models"][name] = {}
        for k in ks:
            sc_sol = score_model_at_k(model, arch, sol_twins, k)
            sc_imp = score_model_at_k(model, arch, imp_twins, k)
            solved_mask = np.array([bool(np.array_equal(sc_sol["pred_digits"][i], src_sol[i])) for i in range(len(src_sol))])

            # Stratify overall AND specifically inside the unresolved_stalled (~218) hard bucket!
            unres = buckets["unresolved_stalled"]
            unres_solved = np.array([i for i in unres if solved_mask[i]])
            unres_both_stalled = np.array([i for i in unres if not solved_mask[i]])

            k_doc = {
                "solvable_twin_exact_acc": round(float(solved_mask.mean()), 4),
                "by_propagation_depth": {bname: summarize_subset(sc_sol, sc_imp, bidx, arch) for bname, bidx in buckets.items()},
                "unresolved_split_by_model_solve": {
                    "solvable_solved": summarize_subset(sc_sol, sc_imp, unres_solved, arch),
                    "both_stalled": summarize_subset(sc_sol, sc_imp, unres_both_stalled, arch),
                },
            }
            results["models"][name][str(k)] = k_doc
            u_all = k_doc["by_propagation_depth"]["unresolved_stalled"]
            u_sol = k_doc["unresolved_split_by_model_solve"]["solvable_solved"]
            u_st = k_doc["unresolved_split_by_model_solve"]["both_stalled"]
            print(
                f"  K={k:2d} | sol_twin_acc={k_doc['solvable_twin_exact_acc']*100:5.1f}% | "
                f"ALL500 win={k_doc['by_propagation_depth']['all_500']['primary_win_rate']*100:5.1f}% (AUROC={k_doc['by_propagation_depth']['all_500']['primary_auroc']:.3f}) | "
                f"UNRES({u_all['n']}) win={u_all['primary_win_rate']*100:5.1f}% (AUROC={u_all['primary_auroc']:.3f}) | "
                f"unres_solved({u_sol['n']})={u_sol.get('primary_win_rate',0)*100:5.1f}% | "
                f"BOTH_STALLED({u_st['n']})={u_st.get('primary_win_rate',0)*100:5.1f}% (AUROC={u_st.get('primary_auroc',0):.3f})"
            )

    results["timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    results["prereg_id"] = "PRE-NANO-013"
    results["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    out_p = pathlib.Path("runs/pre_nano_013_parallax_sudoku_v2_results.json")
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {out_p} in {results['elapsed_sec']}s")


if __name__ == "__main__":
    main()
