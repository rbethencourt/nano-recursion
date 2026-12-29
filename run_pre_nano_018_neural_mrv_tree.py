#!/usr/bin/env python3
"""PRE-NANO-018: Neural-MRV Depth-0/1/2/3 Tree-of-Loops on Frozen 2.72M Looped Sudoku v2 + PARALLAX.

100% domain-agnostic inference-time recursion (ZERO Sudoku rules, ZERO constraint checks, ZERO retraining):
  - Strictly reads the frozen 2.72M Looped v2 (+1-Head Surgery) model's own softmax at K=24..48.
  - Compares Max-Entropy pivot (PRE-NANO-014) vs Neural-MRV pivot (among undecided blank cells with
    top1_prob < 0.92, select the cell maximizing p1 + p2 — the sharpest binary neural fork!).
  - Recursively expands up to Depth 3 (1 -> 2 -> 4 -> 8 branches) with adaptive convergence pruning
    (settled branches with max_blank_entropy < 0.02 halt expansion automatically).
  - Evaluates on:
      1) @DeepNeuron's exact 218 propagation-unresolved Hard PARALLAX pairs (clue_auroc = 0.5000)
      2) Full 500 OOD-Hard (22-28 clue) Sudokus (vs 21.24M Flat's 2.0%!)
  - Exports real-activation traces for the interactive Sudoku + PARALLAX Tree visualizer!
"""
from __future__ import annotations

import datetime
import json
import pathlib
import time

import mlx.core as mx
import numpy as np

from eval_parallax_both_stalled_probes import forward_with_latents
from eval_parallax_sudoku_v2 import propagation_rounds_to_contradiction
from maze_data import compute_auroc
from run_pre_nano_009_arloop_v2 import LoopedNanoGPTv2, LoopedV2Config
from sudoku_data import load_or_build_sudoku_splits


def run_batched(model: LoopedNanoGPTv2, boards: np.ndarray, n_loops: int = 36, bs: int = 128):
    pr_l, ent_l, mc_l = [], [], []
    for s in range(0, len(boards), bs):
        pr, ent, mc, _ = forward_with_latents(model, mx.array(boards[s : s + bs]), n_loops=n_loops)
        mx.eval(pr, ent, mc)
        pr_l.append(np.asarray(pr, dtype=np.float32))
        ent_l.append(np.asarray(ent, dtype=np.float32))
        mc_l.append(np.asarray(mc, dtype=np.float32))
    return np.concatenate(pr_l), np.concatenate(ent_l), np.concatenate(mc_l)


def select_pivot(board: np.ndarray, probs: np.ndarray, mode: str = "neural_mrv") -> tuple[int, int, int, float]:
    """Select (pivot_cell, top1_digit, top2_digit, max_blank_ent) strictly from model softmax."""
    blanks = np.where(board == 0)[0]
    if len(blanks) == 0:
        return -1, 0, 0, 0.0
    p_b = probs[blanks]  # (B_cells, 9)
    pc = np.clip(p_b, 1e-6, 1.0)
    cell_ent = -np.sum(pc * np.log(pc), axis=-1)
    max_ent = float(cell_ent.max())

    order = np.argsort(-p_b, axis=-1)  # descending
    p1 = p_b[np.arange(len(blanks)), order[:, 0]]
    p2 = p_b[np.arange(len(blanks)), order[:, 1]]

    if mode == "max_entropy":
        idx = int(np.argmax(cell_ent))
    else:
        # Neural-MRV: sharpest binary fork among genuinely undecided cells (p1 < 0.92).
        # Score = (p1 + p2) * min(p2 / max(p1, 1e-6), 1.0) -> prefers ~50/50 two-candidate splits!
        undec = np.where(p1 < 0.92)[0]
        if len(undec) > 0:
            balance = np.minimum(p2[undec] / np.maximum(p1[undec], 1e-6), 1.0)
            score = (p1[undec] + p2[undec]) ** 2 * (0.25 + 0.75 * balance)
            idx = int(undec[int(np.argmax(score))])
        else:
            idx = int(np.argmax(cell_ent))

    pivot = int(blanks[idx])
    d1 = int(order[idx, 0]) + 1
    d2 = int(order[idx, 1]) + 1
    return pivot, d1, d2, max_ent


def tree_of_loops(
    model: LoopedNanoGPTv2,
    puzzles: np.ndarray,
    max_depth: int = 3,
    mode: str = "neural_mrv",
    k_branch: int = 24,
    k_leaf: int = 48,
    halt_ent: float = 0.025,
) -> dict[int, dict]:
    """Run adaptive Neural Tree-of-Loops returning depth-0..max_depth predictions & uncertainties."""
    N = len(puzzles)
    # Depth 0: single pass at K=k_leaf
    pr0, e0, m0 = run_batched(model, puzzles, n_loops=k_leaf)
    u0 = e0 + 0.35 * m0
    pred0 = np.argmax(pr0, axis=-1) + 1
    results: dict[int, dict] = {
        0: {
            "min_u": u0.copy(),
            "min_ent": e0.copy(),
            "min_mc": m0.copy(),
            "best_pred": pred0.copy(),
            "avg_branches_evaluated": 1.0,
            "tree_trace": None,
        }
    }

    # Track per-puzzle active frontier: list of (board, probs_for_split, u_val, pred)
    # Use K=k_branch probabilities for internal splitting, K=k_leaf for final scoring of best/all leaves
    best_u = u0.copy()
    best_ent = e0.copy()
    best_mc = m0.copy()
    best_pred = pred0.copy()

    # Maintain active frontier arrays across puzzles: (puzzle_idx, board, probs_for_pivot)
    frontier_idx: list[int] = []
    frontier_boards: list[np.ndarray] = []
    frontier_probs: list[np.ndarray] = []

    # Check which puzzles already converged at Depth 0
    for i in range(N):
        _, _, _, max_e = select_pivot(puzzles[i], pr0[i], mode=mode)
        if max_e >= halt_ent:
            frontier_idx.append(i)
            frontier_boards.append(puzzles[i])
            frontier_probs.append(pr0[i])

    # Keep small trace for first 12 puzzles for the interactive visualizer!
    traces: dict[int, list[dict]] = {i: [] for i in range(min(12, N))}
    total_evals = N

    for depth in range(1, max_depth + 1):
        if len(frontier_idx) == 0:
            results[depth] = {
                "min_u": best_u.copy(),
                "min_ent": best_ent.copy(),
                "min_mc": best_mc.copy(),
                "best_pred": best_pred.copy(),
                "avg_branches_evaluated": round(total_evals / N, 2),
            }
            continue

        child_idx: list[int] = []
        child_boards: list[np.ndarray] = []
        for p_i, brd, prb in zip(frontier_idx, frontier_boards, frontier_probs):
            piv, d1, d2, max_e = select_pivot(brd, prb, mode=mode)
            if piv < 0:
                continue
            b1 = brd.copy()
            b1[piv] = d1
            b2 = brd.copy()
            b2[piv] = d2
            child_idx.extend([p_i, p_i])
            child_boards.extend([b1, b2])
            if p_i in traces:
                traces[p_i].append(
                    {
                        "depth": depth,
                        "pivot_rc": [piv // 9, piv % 9],
                        "candidates": [d1, d2],
                        "probs": [round(float(prb[piv, d1 - 1]), 3), round(float(prb[piv, d2 - 1]), 3)],
                        "max_blank_ent": round(max_e, 4),
                    }
                )

        if not child_boards:
            break

        cb_arr = np.stack(child_boards, axis=0)
        k_use = k_leaf if depth == max_depth else k_branch
        c_pr, c_ent, c_mc = run_batched(model, cb_arr, n_loops=k_use)
        total_evals += len(child_boards)
        c_u = c_ent + 0.35 * c_mc
        c_pred = np.argmax(c_pr, axis=-1) + 1

        # Update best branch per puzzle & collect next frontier (only puzzles still unconverged!)
        next_by_puzzle: dict[int, list[tuple[float, np.ndarray, np.ndarray]]] = {}
        for j, p_i in enumerate(child_idx):
            if c_u[j] < best_u[p_i]:
                best_u[p_i] = c_u[j]
                best_ent[p_i] = c_ent[j]
                best_mc[p_i] = c_mc[j]
                best_pred[p_i] = c_pred[j]
            _, _, _, max_e = select_pivot(cb_arr[j], c_pr[j], mode=mode)
            if max_e >= halt_ent:
                next_by_puzzle.setdefault(p_i, []).append((float(c_u[j]), cb_arr[j], c_pr[j]))

        # Adaptive beam pruning: if ANY branch for puzzle p_i already converged (best_ent < halt_ent/3
        # and best_mc < 0.03), stop expanding that puzzle! Otherwise keep all unconverged children.
        next_idx, next_boards, next_probs = [], [], []
        for p_i, cand_list in next_by_puzzle.items():
            if best_mc[p_i] < 0.03 and best_ent[p_i] < 0.01:
                continue
            for _, brd, prb in cand_list:
                next_idx.append(p_i)
                next_boards.append(brd)
                next_probs.append(prb)

        frontier_idx, frontier_boards, frontier_probs = next_idx, next_boards, next_probs
        results[depth] = {
            "min_u": best_u.copy(),
            "min_ent": best_ent.copy(),
            "min_mc": best_mc.copy(),
            "best_pred": best_pred.copy(),
            "avg_branches_evaluated": round(total_evals / N, 2),
        }

    results["traces"] = traces
    return results


def metric_pair(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> dict:
    aa, bb = a[idx], b[idx]
    lbl = np.concatenate([np.zeros(len(idx)), np.ones(len(idx))])
    return {
        "win_rate": round(float((bb > aa).mean()), 4),
        "auroc": round(float(compute_auroc(np.concatenate([aa, bb]), lbl)), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    splits = load_or_build_sudoku_splits("runs/sudoku_splits_v1.npz")
    src_puz = splits["ood_hard"]["puzzles"]
    src_sol = splits["ood_hard"]["solutions"]
    imp_puz = splits["imp_ood"]["puzzles"]
    c_pos = splits["imp_ood"]["corrupt_pos"]

    sol_twins = src_puz.copy()
    for i in range(len(src_puz)):
        sol_twins[i, int(c_pos[i])] = src_sol[i, int(c_pos[i])]
    imp_twins = imp_puz.copy()

    rounds = [propagation_rounds_to_contradiction(p) for p in imp_twins]
    unres_idx = np.array([i for i, r in enumerate(rounds) if r is None])
    N_u = len(unres_idx)
    print(f"[PRE-NANO-018] Loaded OOD-Hard(500) & UNRES({N_u}) matched PARALLAX pairs (clue_auroc=0.5000)")

    # Load frozen 2.72M v2 + 1-Head Surgery (head_7 * 1.3)
    model = LoopedNanoGPTv2(LoopedV2Config(vocab_size=10, out_dim=9, grid_size=9, use_dwconv=False, domain="sudoku"))
    model.load_weights("runs/pre_nano_009_sudoku_arloop_v2.safetensors")
    pw = np.asarray(model.core[0].proj.weight).copy()
    pw[:, 7 * 32 : 8 * 32] *= 1.3
    model.core[0].proj.weight = mx.array(pw)
    mx.eval(model.parameters())

    sol_u, imp_u, gt_u = sol_twins[unres_idx], imp_twins[unres_idx], src_sol[unres_idx]

    # 1. Head-to-head Depth-1 pivot comparison: Max-Entropy vs Neural-MRV on UNRES(218)
    print("\n=== 1. PIVOT STRATEGY ABLATION AT DEPTH 1 (UNRES 218) ===")
    res_maxent_s = tree_of_loops(model, sol_u, max_depth=1, mode="max_entropy")
    res_maxent_i = tree_of_loops(model, imp_u, max_depth=1, mode="max_entropy")
    res_mrv_s = tree_of_loops(model, sol_u, max_depth=3, mode="neural_mrv")
    res_mrv_i = tree_of_loops(model, imp_u, max_depth=3, mode="neural_mrv")

    solved_base = np.array([bool(np.array_equal(res_mrv_s[0]["best_pred"][i], gt_u[i])) for i in range(N_u)])
    st_idx = np.where(~solved_base)[0]
    all_idx = np.arange(N_u)

    def summarize_depth(res_s, res_i, d: int, label: str) -> dict:
        sol_arr = np.array([bool(np.array_equal(res_s[d]["best_pred"][i], gt_u[i])) for i in range(N_u)])
        still_idx = np.where(~sol_arr)[0]
        m_all = metric_pair(res_s[d]["min_u"], res_i[d]["min_u"], all_idx)
        m_st = metric_pair(res_s[d]["min_u"], res_i[d]["min_u"], st_idx)
        m_ss = metric_pair(res_s[d]["min_u"], res_i[d]["min_u"], still_idx) if len(still_idx) > 0 else {"win_rate": 0.0, "auroc": 0.5}
        rec = {
            "depth": d,
            "avg_branches_sol": res_s[d]["avg_branches_evaluated"],
            "avg_branches_imp": res_i[d]["avg_branches_evaluated"],
            "unres_solved": int(sol_arr.sum()),
            "unres_solve_rate": round(float(sol_arr.mean()), 4),
            "unres_218": m_all,
            "both_stalled_base": m_st,
            "still_stalled_n": int(len(still_idx)),
            "still_stalled": m_ss,
        }
        print(
            f"  {label:<24s} | solved={sol_arr.sum():3d}/{N_u} ({sol_arr.mean()*100:5.1f}%) | "
            f"UNRES win={m_all['win_rate']*100:5.1f}% (AU={m_all['auroc']:.3f}) | "
            f"BOTH_STALLED={m_st['win_rate']*100:5.1f}% (AU={m_st['auroc']:.3f}) | "
            f"STILL_ST(n={len(still_idx):2d})={m_ss['win_rate']*100:5.1f}% | "
            f"avg_br={res_s[d]['avg_branches_evaluated']:.2f}/{res_i[d]['avg_branches_evaluated']:.2f}"
        )
        return rec

    d1_maxent = summarize_depth(res_maxent_s, res_maxent_i, 1, "Depth-1 Max-Entropy")
    mrv_by_depth = {}
    for d in (0, 1, 2, 3):
        mrv_by_depth[str(d)] = summarize_depth(res_mrv_s, res_mrv_i, d, f"Depth-{d} Neural-MRV")

    # 2. Full 500 OOD-Hard (22-28 clue) original puzzles (vs 21.24M Flat 2.0%!)
    print("\n=== 2. FULL 500 OOD-HARD (22-28 CLUE) EXACT SOLVE SCALING ===")
    res_full = tree_of_loops(model, src_puz, max_depth=3, mode="neural_mrv")
    full_500 = {}
    for d in (0, 1, 2, 3):
        ok = np.array([bool(np.array_equal(res_full[d]["best_pred"][i], src_sol[i])) for i in range(len(src_puz))])
        full_500[str(d)] = {
            "exact_solved": int(ok.sum()),
            "exact_acc": round(float(ok.mean()), 4),
            "vs_flat_2pct_ratio": round(float(ok.mean() / 0.02), 1),
            "avg_branches": res_full[d]["avg_branches_evaluated"],
        }
        print(
            f"  OOD-Hard(500) Depth-{d} Neural-MRV: {ok.sum():3d}/500 ({ok.mean()*100:5.1f}% = "
            f"{ok.mean()/0.02:4.1f}x Flat 2.0%!) | avg_branches={res_full[d]['avg_branches_evaluated']:.2f}"
        )

    # 3. Export interactive visualizer JSON (4 hand-picked showcase pairs from UNRES(218) where
    # Depth-0 stalled on solvable twin and Depth-1..3 solved it cleanly while impossible stayed conflicted!)
    viz_cases = []
    sol_d0 = np.array([bool(np.array_equal(res_mrv_s[0]["best_pred"][i], gt_u[i])) for i in range(N_u)])
    sol_d3 = np.array([bool(np.array_equal(res_mrv_s[3]["best_pred"][i], gt_u[i])) for i in range(N_u)])
    showcase = [i for i in range(min(12, N_u)) if (not sol_d0[i]) and sol_d3[i]]
    if len(showcase) < 4:
        showcase = list(range(min(6, N_u)))
    for i in showcase[:6]:
        viz_cases.append(
            {
                "pair_id": int(unres_idx[i]),
                "corrupt_pos": int(c_pos[unres_idx[i]]),
                "clues": int((sol_u[i] > 0).sum()),
                "sol_puzzle": sol_u[i].tolist(),
                "imp_puzzle": imp_u[i].tolist(),
                "ground_truth": gt_u[i].tolist(),
                "d0_sol_pred": res_mrv_s[0]["best_pred"][i].tolist(),
                "d3_sol_pred": res_mrv_s[3]["best_pred"][i].tolist(),
                "d3_imp_pred": res_mrv_i[3]["best_pred"][i].tolist(),
                "d0_sol_solved": bool(sol_d0[i]),
                "d3_sol_solved": bool(sol_d3[i]),
                "u_by_depth_sol": [round(float(res_mrv_s[d]["min_u"][i]), 4) for d in (0, 1, 2, 3)],
                "u_by_depth_imp": [round(float(res_mrv_i[d]["min_u"][i]), 4) for d in (0, 1, 2, 3)],
                "sol_tree_steps": res_mrv_s["traces"].get(i, [])[:8],
                "imp_tree_steps": res_mrv_i["traces"].get(i, [])[:8],
            }
        )
    pathlib.Path("runs/sudoku_parallax_tree_viz.json").write_text(json.dumps({"cases": viz_cases}, indent=2))

    d1_mrv = mrv_by_depth["1"]
    d3_mrv = mrv_by_depth["3"]
    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-018",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "model": "Frozen 2.72M Looped v2 + 1-Head Surgery (head_7 * 1.3), ZERO Sudoku rules, ZERO retraining",
        "pivot_ablation_depth1": {"max_entropy": d1_maxent, "neural_mrv": d1_mrv},
        "unres_218_by_depth": mrv_by_depth,
        "ood_hard_500_by_depth": full_500,
        "gates": {
            "gate1_neural_mrv_beats_maxent": bool(
                d1_mrv["unres_solve_rate"] > d1_maxent["unres_solve_rate"]
                and d1_mrv["unres_218"]["auroc"] > d1_maxent["unres_218"]["auroc"]
            ),
            "gate2_ood_hard_breakthrough": bool(
                full_500["3"]["exact_acc"] >= 0.70 and d3_mrv["unres_solve_rate"] >= 0.80
            ),
            "gate3_parallax_090_auroc": bool(
                d3_mrv["unres_218"]["auroc"] >= 0.90
                and d3_mrv["unres_218"]["win_rate"] >= 0.88
                and d3_mrv["both_stalled_base"]["win_rate"] >= 0.75
            ),
        },
    }
    p = pathlib.Path("runs/pre_nano_018_neural_mrv_tree_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p} in {out['elapsed_sec']}s\nGATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
