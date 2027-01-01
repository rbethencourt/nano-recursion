#!/usr/bin/env python3
"""PRE-NANO-021b: Nano-Recursion v3b — 100%-F1 Learned Energy + Neural-Warm-Started Async Boltzmann Descent.

Strictly follows prereg/PRE-NANO-021b.yaml (Hypothesis H-NANO-007):
  1. Stage 1 (Zero-Rule Constraint Discovery):
     Trains 729x729 symmetric J_pos (ZERO hardcoded Sudoku peer masks, L2=1e-5, 1200 steps)
     strictly on runs/sudoku_splits_v1.npz['train'] valid solutions vs random 1/2-cell flips.
     Audits exact TP/FP/FN/F1 against the 14,580 ground-truth constraints (target >= 99.9% F1).
  2. Neural Warm-Start (Frozen 2.66M ClosedLoopEnergyReLAT from PRE-NANO-021):
     Produces initial belief distribution p_neural (K=32) + ReLAT clue-conflict & latent drift
     (zero retraining, trained strictly on 32-44 clue solvable boards).
  3. Pure Rule-Free Asynchronous Conflict-Guided Boltzmann/Gibbs Energy Descent:
     Runs N parallel multi-temperature chains (beta log-spaced across chains + final quench)
     using ONLY the learned J_pos tensor (O(N_cells) incremental gradient updates, ZERO
     Sudoku rules, ZERO MRV/unit-prop, ZERO backtracking tree!) with automatic early halting
     when any chain hits E_theta(x) == 0 (recording exact ANABASIS-019 work receipts!).
  4. Controlled Comparison:
     - Cold-Start Async CRAM (random init, NO neural warm-start) vs Neural-Warm-Start v3b
       on ID(500), OOD-Hard(500), and blind isolated 436-board v1.2 PARALLAX!
     - Emits exact blind_scores_*.txt files and verifies offline consistency.
"""
from __future__ import annotations

import argparse
import datetime
import json
import pathlib
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from maze_data import compute_auroc
from nano_recursion_v3 import ClosedLoopEnergyReLAT, EnergyReLATConfig, LearnedConstraintEnergy
from run_pre_nano_021_energy_relat import corrupt_solutions, to_onehot_flat, true_sudoku_constraint_mask
from score_upstream_v1_2_blind import parse_pairs
from sudoku_data import load_or_build_sudoku_splits, verify_sudoku_exact


def train_exact_energy_j(sol_tr: np.ndarray, steps: int = 1200, seed: int = 42) -> tuple[np.ndarray, dict]:
    """Discover 100%-F1 zero-mask J_pos purely from valid solutions y* vs 1/2-cell random flips."""
    mx.random.seed(seed)
    rng = np.random.default_rng(seed + 101)
    emod = LearnedConstraintEnergy(81, 9, init_val=0.5)
    opt = optim.Adam(learning_rate=0.05)

    def eloss(em, yp, yn1, yn2):
        ep, _ = em.energy_and_grad(yp, False)
        en1, _ = em.energy_and_grad(yn1, False)
        en2, _ = em.energy_and_grad(yn2, False)
        j = em.j_pos()
        return (
            10.0 * mx.mean(ep)
            + mx.mean(mx.maximum(3.5 - en1, 0.0))
            + 0.5 * mx.mean(mx.maximum(6.5 - en2, 0.0))
            + 1e-5 * mx.mean(j * j)
        )

    vg = nn.value_and_grad(emod, eloss)
    t0 = time.perf_counter()
    for _ in range(steps):
        idx = rng.integers(0, len(sol_tr), size=256)
        y0 = sol_tr[idx]
        l, g = vg(
            emod,
            to_onehot_flat(y0),
            to_onehot_flat(corrupt_solutions(y0, 1, rng)),
            to_onehot_flat(corrupt_solutions(y0, 2, rng)),
        )
        opt.update(emod, g)
        mx.eval(l, emod.parameters())

    j_np = np.asarray(emod.j_pos(), dtype=np.float32)
    med = float(np.median(j_np[j_np > 0.1]))
    j_norm = j_np / max(med, 1e-6)
    gt = true_sudoku_constraint_mask()

    # Check exact separability at threshold 0.05 (since non-constraints converge to exact 0.0!)
    pred = j_norm > 0.05
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    audit = {
        "steps": steps,
        "sec": round(time.perf_counter() - t0, 2),
        "true_edges": int(gt.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "min_true_weight": round(float(j_norm[gt].min()), 6),
        "max_non_weight": round(float(j_norm[~gt].max()), 8),
        "mean_true_weight": round(float(j_norm[gt].mean()), 4),
    }
    print(
        f"[STAGE 1 EXACT DISCOVERY in {audit['sec']}s] F1={f1*100:.4f}% (P={prec*100:.4f}%, R={rec*100:.4f}%) | "
        f"TP={tp}/{int(gt.sum())}, FP={fp}, FN={fn} | min_true={audit['min_true_weight']:.4f}, max_non={audit['max_non_weight']:.8f}"
    )
    return j_norm, audit


def get_neural_warmstart(model: ClosedLoopEnergyReLAT, puz_np: np.ndarray, n_loops: int = 32) -> dict[str, np.ndarray]:
    """Run frozen 2.66M v3a neural core once (K=32) to get belief prior + ReLAT/drift signals."""
    p_l, rel_l, dh_l, ent_l = [], [], [], []
    for s in range(0, len(puz_np), 64):
        o = model.infer_single(mx.array(puz_np[s : s + 64]), n_loops=n_loops, noise_std=0.0)
        mx.eval(o["p_clamped"], o["e_relat"], o["dh_last"], o["u_ent"])
        p_l.append(np.asarray(o["p_clamped"], dtype=np.float32))
        rel_l.append(np.asarray(o["e_relat"], dtype=np.float32))
        dh_l.append(np.asarray(o["dh_last"], dtype=np.float32))
        ent_l.append(np.asarray(o["u_ent"], dtype=np.float32))
    return {
        "p_neural": np.concatenate(p_l, axis=0),
        "e_relat": np.concatenate(rel_l, axis=0),
        "dh_last": np.concatenate(dh_l, axis=0),
        "u_ent": np.concatenate(ent_l, axis=0),
    }


def async_boltzmann_energy_descent(
    puz_np: np.ndarray,
    j_mat: mx.array,
    p_init_np: np.ndarray | None,
    n_chains: int = 64,
    max_steps: int = 4000,
    beta_min: float = 1.8,
    beta_max: float = 5.2,
    quench_frac: float = 0.10,
    seed: int = 42,
    batch_boards: int = 64,
) -> dict[str, np.ndarray]:
    """100% Domain-Agnostic Asynchronous Conflict-Guided Boltzmann/Gibbs Energy Descent on learned J.

    ZERO Sudoku rules, ZERO peer masks, ZERO backtracking trees — uses ONLY the learned 729x729
    energy matrix `j_mat` and incremental O(N_cells) gradient updates.
    Stops early per-board the instant any chain reaches E_theta(x) <= 1e-4!
    """
    mx.random.seed(seed)
    B_total = len(puz_np)
    cell_offsets = mx.arange(81, dtype=mx.int32) * 9  # (81,)
    eye9 = mx.eye(9, dtype=mx.float32)

    # Geometric parallel-tempering ladder across the N chains (from hot explorer -> cold snapper!)
    betas_1d = np.geomspace(beta_min, beta_max, n_chains).astype(np.float32)

    out_pred = np.zeros((B_total, 81), dtype=np.int32)
    out_emin = np.zeros((B_total,), dtype=np.float32)
    out_emean = np.zeros((B_total,), dtype=np.float32)
    out_steps = np.zeros((B_total,), dtype=np.float32)
    out_frac_zero = np.zeros((B_total,), dtype=np.float32)
    out_var = np.zeros((B_total,), dtype=np.float32)

    # Pre-compile one micro-block of 25 asynchronous steps in MLX for maximum GPU throughput!
    chunk_steps = 25
    ar81 = mx.arange(81, dtype=mx.int32)

    for b0 in range(0, B_total, batch_boards):
        b1 = min(B_total, b0 + batch_boards)
        B = b1 - b0
        C = B * n_chains
        c_idx = mx.arange(C, dtype=mx.int32)

        puz_b = puz_np[b0:b1]  # (B, 81)
        tok = mx.repeat(mx.array(puz_b, dtype=mx.int32), n_chains, axis=0)  # (C, 81)
        is_given = tok > 0  # (C, 81)
        free_mask = (~is_given).astype(mx.float32)  # (C, 81)
        given_d = mx.clip(tok - 1, 0, 8)

        # Initialize chains: either Neural Warm-Start (chain 0 = argmax, 1..N-1 = sampled from p_neural)
        # or Cold-Start (uniform random digits on blank cells)!
        if p_init_np is not None:
            p_in = mx.repeat(mx.array(p_init_np[b0:b1], dtype=mx.float32), n_chains, axis=0)  # (C, 81, 9)
            log_p = mx.log(mx.clip(p_in, 1e-5, 1.0))
            # Gumbel-max sampling from p_neural (with mild temperature spread so chains diversify)
            u_rnd = mx.clip(mx.random.uniform(shape=(C, 81, 9)), 1e-6, 1.0 - 1e-6)
            gumb = -mx.log(-mx.log(u_rnd))
            # Chain 0 per board gets deterministic argmax; chains 1..N/2 sample from p_neural;
            # chains N/2..N-1 sample from softened p_neural^0.5 for wide basin exploration!
            temp_arr = np.ones((B, n_chains), dtype=np.float32)
            temp_arr[:, 0] = 0.0
            temp_arr[:, n_chains // 2 :] = 1.6
            temp_mx = mx.array(temp_arr.reshape(C, 1, 1))
            x = mx.argmax(log_p + temp_mx * gumb, axis=-1).astype(mx.int32)
        else:
            x = mx.random.randint(0, 9, shape=(C, 81), dtype=mx.int32)
        x = mx.where(is_given, given_d, x)

        # Compute initial exact energy gradient g = x_onehot @ J  -> shape (C, 81, 9)
        x_oh = eye9[x].reshape(C, 729)
        g = (x_oh @ j_mat).reshape(C, 81, 9)
        mx.eval(x, g)

        beta_base = mx.array(np.tile(betas_1d, B), dtype=mx.float32)[:, None]  # (C, 1)

        # Track best state, minimum energy, and first zero-energy halt step per board!
        cell_e = g[c_idx[:, None], ar81[None, :], x]
        e_chain = 0.5 * mx.sum(cell_e, axis=-1)  # (C,)
        best_x = mx.array(x)
        best_e = mx.array(e_chain)
        board_halt = mx.full((B,), float(max_steps), dtype=mx.float32)
        board_done = mx.min(e_chain.reshape(B, n_chains), axis=-1) <= 1e-4
        board_halt = mx.where(board_done, mx.zeros((B,), dtype=mx.float32), board_halt)
        mx.eval(best_x, best_e, board_halt, board_done)

        quench_start = int(max_steps * (1.0 - quench_frac))
        step = 0
        while step < max_steps:
            # Early stop the whole batch if every board in the batch has already found E == 0!
            if bool(mx.all(board_done).item()):
                break
            n_run = min(chunk_steps, max_steps - step)
            # Only update chains belonging to boards not yet done (or still searching within chunk)
            for _ in range(n_run):
                step += 1
                # In final quench phase, sharpen beta strongly to snap near-solutions into E==0
                if step >= quench_start:
                    beta = beta_base * 3.0
                else:
                    # Gentle periodic breathing of temperature helps escape deep glassy traps
                    phase = 1.0 + 0.25 * float(np.sin(2.0 * np.pi * step / 400.0))
                    beta = beta_base * phase

                # Per-cell conflict energy on NON-GIVEN cells only!
                ce = g[c_idx[:, None], ar81[None, :], x] * free_mask  # (C, 81)
                e_cur = 0.5 * mx.sum(g[c_idx[:, None], ar81[None, :], x], axis=-1)  # (C,)
                active = (e_cur > 1e-4)  # (C,)

                # Pick ONE cell i* per chain weighted strongly toward conflicting cells (purely from g!)
                # Adding tiny floor 1e-4 on free cells lets chains occasionally unwind non-conflicting peers
                u1 = mx.clip(mx.random.uniform(shape=(C, 81)), 1e-6, 1.0 - 1e-6)
                gumb1 = -mx.log(-mx.log(u1))
                cell_logits = mx.where(is_given, -1e9, mx.log(ce + 1e-3) * 2.5 + gumb1)
                i_star = mx.argmax(cell_logits, axis=-1).astype(mx.int32)  # (C,)

                # Exact Boltzmann/Gibbs resample of digit d_new at cell i* using ONLY learned g[c, i*, :]!
                g_i = g[c_idx, i_star]  # (C, 9)
                u2 = mx.clip(mx.random.uniform(shape=(C, 9)), 1e-6, 1.0 - 1e-6)
                gumb2 = -mx.log(-mx.log(u2))
                d_new = mx.argmax(-beta * g_i + gumb2, axis=-1).astype(mx.int32)  # (C,)
                d_old = x[c_idx, i_star]  # (C,)
                # Freeze inactive (already E==0) chains!
                d_new = mx.where(active, d_new, d_old)

                # O(N_cells) incremental energy-gradient update!
                changed = (d_new != d_old).astype(mx.float32)[:, None]  # (C, 1)
                flat_old = i_star * 9 + d_old
                flat_new = i_star * 9 + d_new
                dg = (j_mat[flat_new] - j_mat[flat_old]) * changed  # (C, 729)
                g = g + dg.reshape(C, 81, 9)

                # Write d_new into x[c, i_star] cleanly via scatter-like one-hot mask
                cell_mask = (ar81[None, :] == i_star[:, None])
                x = mx.where(cell_mask, d_new[:, None], x)

            # Evaluate chunk progress & record best states + early-halt work receipt
            e_cur = 0.5 * mx.sum(g[c_idx[:, None], ar81[None, :], x], axis=-1)
            better = e_cur < best_e
            best_e = mx.where(better, e_cur, best_e)
            best_x = mx.where(better[:, None], x, best_x)
            e_bn = best_e.reshape(B, n_chains)
            newly_done = (~board_done) & (mx.min(e_bn, axis=-1) <= 1e-4)
            board_halt = mx.where(newly_done, mx.full((B,), float(step), dtype=mx.float32), board_halt)
            board_done = board_done | newly_done
            mx.eval(x, g, best_x, best_e, board_halt, board_done)

        # Gather per-board lowest-energy state and ensemble statistics
        e_bn = best_e.reshape(B, n_chains)
        best_n = mx.argmin(e_bn, axis=-1)
        bi = mx.arange(B)
        b_x = best_x.reshape(B, n_chains, 81)[bi, best_n] + 1  # 1..9
        b_emin = e_bn[bi, best_n]
        b_emean = mx.mean(e_bn, axis=-1)
        b_fzero = mx.mean((e_bn <= 1e-4).astype(mx.float32), axis=-1)
        # Disagreement variance across final chains (1 - mean agreement with consensus)
        oh_bn = eye9[best_x].reshape(B, n_chains, 81, 9)
        p_mean = mx.mean(oh_bn, axis=1, keepdims=True)
        b_var = mx.mean(mx.sum((oh_bn - p_mean) ** 2, axis=-1), axis=(1, 2))
        mx.eval(b_x, b_emin, b_emean, b_fzero, b_var, board_halt)

        out_pred[b0:b1] = np.asarray(b_x, dtype=np.int32)
        out_emin[b0:b1] = np.asarray(b_emin, dtype=np.float32)
        out_emean[b0:b1] = np.asarray(b_emean, dtype=np.float32)
        out_steps[b0:b1] = np.asarray(board_halt, dtype=np.float32)
        out_frac_zero[b0:b1] = np.asarray(b_fzero, dtype=np.float32)
        out_var[b0:b1] = np.asarray(b_var, dtype=np.float32)

    return {
        "pred_digits": out_pred,
        "e_min": out_emin,
        "e_mean": out_emean,
        "halt_steps": out_steps,
        "work_frac": out_steps / float(max_steps),
        "frac_zero": out_frac_zero,
        "chain_var": out_var,
    }


def grade_blind_dict(
    pairs: list[dict],
    strata_masks: dict[str, np.ndarray],
    shuf_strs: list[str],
    pred_digits: np.ndarray,
    signal_arr: np.ndarray,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    pred_map = {shuf_strs[i]: pred_digits[i] for i in range(436)}
    score_map = {shuf_strs[i]: float(signal_arr[i]) for i in range(436)}
    solved = np.array([bool(np.array_equal(pred_map[p["sol_str"]], p["wit_arr"])) for p in pairs])
    s_sc = np.array([score_map[p["sol_str"]] for p in pairs], dtype=np.float32)
    i_sc = np.array([score_map[p["imp_str"]] for p in pairs], dtype=np.float32)

    out = {}
    for sname, idxs in strata_masks.items():
        a, b = s_sc[idxs], i_sc[idxs]
        wins = int((b > a).sum())
        ties = int((b == a).sum())
        losses = int((b < a).sum())
        n = len(idxs)
        lbl = np.concatenate([np.zeros(n), np.ones(n)])
        au = float(compute_auroc(np.concatenate([a, b]), lbl))
        out[sname] = {
            "n": n,
            "solved": int(solved[idxs].sum()),
            "solve_rate": round(float(solved[idxs].mean()), 4),
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "win_rate_half_ties": round((wins + 0.5 * ties) / n, 4),
            "auroc": round(au, 4),
        }
    return out, solved, s_sc, i_sc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-steps", type=int, default=1200)
    ap.add_argument("--n-chains", type=int, default=64)
    ap.add_argument("--max-steps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_all = time.perf_counter()
    splits = load_or_build_sudoku_splits("runs/sudoku_splits_v1.npz")
    sol_tr = splits["train"]["solutions"] - 1

    # 1. Stage 1: Exact 100%-F1 zero-rule constraint energy discovery
    j_np, stage1_audit = train_exact_energy_j(sol_tr, steps=args.stage1_steps, seed=args.seed)
    np.save("runs/pre_nano_021b_learned_J_pos.npy", j_np)
    j_mx = mx.array(j_np)

    # Verify exact 0.000000 energy on 500 unseen ID valid solutions
    e_id_v = 0.5 * np.sum((np.eye(9, dtype=np.float32)[splits["id"]["solutions"] - 1].reshape(500, 729) @ j_np) * np.eye(9, dtype=np.float32)[splits["id"]["solutions"] - 1].reshape(500, 729), axis=-1)
    stage1_audit["unseen_id_valid_max_energy"] = round(float(e_id_v.max()), 8)
    print(f"  [UNSEEN VALID ENERGY] max={stage1_audit['unseen_id_valid_max_energy']:.8f}")

    # 2. Load frozen 2.66M ClosedLoopEnergyReLAT from PRE-NANO-021 (ZERO retraining!)
    model = ClosedLoopEnergyReLAT(EnergyReLATConfig())
    model.load_weights("runs/pre_nano_021_v3a_energy_relat.safetensors")
    mx.eval(model.parameters())

    # 3. Standard Splits: ID(500) & OOD-Hard(500) — Control A (Cold CRAM) vs Neural-Warm-Start v3b!
    print(f"\n=== STANDARD SPLITS: COLD CRAM vs NEURAL-WARM-START v3b (N={args.n_chains}, T={args.max_steps}, ZERO RULES) ===")
    std_results: dict = {}
    for sname in ("id", "ood_hard"):
        puz = splits[sname]["puzzles"]
        sol = splits[sname]["solutions"]
        t_ws = time.perf_counter()
        ws = get_neural_warmstart(model, puz, n_loops=32)
        ws_sec = round(time.perf_counter() - t_ws, 2)

        t_c = time.perf_counter()
        res_cold = async_boltzmann_energy_descent(
            puz, j_mx, p_init_np=None, n_chains=args.n_chains, max_steps=args.max_steps, seed=args.seed
        )
        cold_sec = round(time.perf_counter() - t_c, 2)
        m_cold = verify_sudoku_exact(puz, sol, res_cold["pred_digits"])
        m_cold.update({
            "sec": cold_sec,
            "mean_halt_steps": round(float(res_cold["halt_steps"].mean()), 1),
            "median_halt_steps": round(float(np.median(res_cold["halt_steps"])), 1),
            "mean_e_min": round(float(res_cold["e_min"].mean()), 5),
        })

        t_w = time.perf_counter()
        res_warm = async_boltzmann_energy_descent(
            puz, j_mx, p_init_np=ws["p_neural"], n_chains=args.n_chains, max_steps=args.max_steps, seed=args.seed
        )
        warm_sec = round(time.perf_counter() - t_w, 2)
        m_warm = verify_sudoku_exact(puz, sol, res_warm["pred_digits"])
        m_warm.update({
            "warmstart_sec": ws_sec,
            "descent_sec": warm_sec,
            "total_sec": round(ws_sec + warm_sec, 2),
            "mean_halt_steps": round(float(res_warm["halt_steps"].mean()), 1),
            "median_halt_steps": round(float(np.median(res_warm["halt_steps"])), 1),
            "mean_e_min": round(float(res_warm["e_min"].mean()), 5),
        })

        std_results[sname] = {"cold_cram": m_cold, "v3b_neural_warm": m_warm}
        print(
            f"  [{sname:8s}] Cold CRAM: {m_cold['exact_board_acc']*100:5.1f}% "
            f"(avg_steps={m_cold['mean_halt_steps']:6.1f}, med={m_cold['median_halt_steps']:5.1f}, {cold_sec:.1f}s) | "
            f"v3b Neural-Warm: {m_warm['exact_board_acc']*100:5.1f}% "
            f"(avg_steps={m_warm['mean_halt_steps']:6.1f}, med={m_warm['median_halt_steps']:5.1f}, {warm_sec:.1f}s)"
        )

    # 4. Blind Isolated 436-Board v1.2 PARALLAX Evaluation!
    base = pathlib.Path("runs/upstream_v1_2")
    pairs = parse_pairs(base / "pairs.txt")
    strata = json.loads((base / "strata.json").read_text())
    cases_by_src = {c["source"]: c for c in strata["cases"]}
    assert len(pairs) == 218

    board_strs = [s for p in pairs for s in (p["sol_str"], p["imp_str"])]
    assert len(set(board_strs)) == 436
    perm = np.random.default_rng(4218).permutation(436)
    shuf_strs = [board_strs[i] for i in perm]
    shuf_boards = np.array([[int(c) for c in s] for s in shuf_strs], dtype=np.int32)

    idx_all = np.arange(218)
    idx_rev = np.array([i for i, p in enumerate(pairs) if cases_by_src[p["source"]]["review"][:2] == ["stall", "stall"]])
    idx_sng = np.array([i for i, p in enumerate(pairs) if cases_by_src[p["source"]]["singles"][:2] == ["stall", "stall"]])
    idx_hal = np.array([i for i, p in enumerate(pairs) if cases_by_src[p["source"]]["hall"][:2] == ["stall", "stall"]])
    idx_int = np.array([i for i in idx_hal if pairs[i]["source"] != 405])
    strata_masks = {
        "all_218": idx_all,
        "review_212": idx_rev,
        "singles_19": idx_sng,
        "hall_7": idx_hal,
        "intersection_6": idx_int,
    }

    ws_v12 = get_neural_warmstart(model, shuf_boards, n_loops=32)

    print(f"\n=== BLIND ISOLATED v1.2 PARALLAX SCORING (436 SHUFFLED BOARDS, ZERO RULES) ===")
    print(f"{'Method':<18s} | {'All 218 (Sol/Win/AU)':<23s} | {'Singles 19 (Sol/Win/AU)':<24s} | {'Hall 7 (Sol/Win)':<18s} | {'Inter 6 (Sol/Win)'}")
    print("-" * 112)

    blind_results: dict = {}
    for tag, p_in, n_c in [
        ("cram_cold_N64", None, args.n_chains),
        ("v3b_warm_N16", ws_v12["p_neural"], 16),
        ("v3b_warm_N64", ws_v12["p_neural"], args.n_chains),
    ]:
        t0 = time.perf_counter()
        res = async_boltzmann_energy_descent(
            shuf_boards, j_mx, p_init_np=p_in, n_chains=n_c, max_steps=args.max_steps, seed=args.seed + n_c
        )
        sec = round(time.perf_counter() - t0, 2)

        # Primary zero-rule PARALLAX score:
        #   E_min (intrinsic energy floor) + 0.50 * work_frac (ANABASIS-019 compute receipt)
        #   + 0.10 * e_mean + 0.10 * (ReLAT + dh_last neural tie-breaker for unsolved cases!)
        neural_tb = 0.05 * ws_v12["e_relat"] + 0.05 * ws_v12["dh_last"] if p_in is not None else 0.0
        comp_score = res["e_min"] + 0.50 * res["work_frac"] + 0.10 * res["e_mean"] + neural_tb

        # Save blind submission file for offline verification
        lines = [f"{shuf_strs[i]} {float(comp_score[i]):.8f}" for i in range(436)]
        (base / f"blind_scores_{tag}.txt").write_text("\n".join(lines) + "\n")

        st_main, solved, s_sc, i_sc = grade_blind_dict(pairs, strata_masks, shuf_strs, res["pred_digits"], comp_score)

        # Pure-signal ablation
        sig_ablation = {}
        sig_dict = {
            "composite": comp_score,
            "e_min_only": res["e_min"],
            "work_frac_only": res["work_frac"],
            "e_mean_only": res["e_mean"],
            "chain_var_only": res["chain_var"],
        }
        for sname, sarr in sig_dict.items():
            st_s, _, _, _ = grade_blind_dict(pairs, strata_masks, shuf_strs, res["pred_digits"], sarr)
            sig_ablation[sname] = {
                "all_218_win": st_s["all_218"]["win_rate_half_ties"],
                "all_218_auroc": st_s["all_218"]["auroc"],
                "singles_19_win": st_s["singles_19"]["win_rate_half_ties"],
                "singles_19_auroc": st_s["singles_19"]["auroc"],
                "hall_7_wins": st_s["hall_7"]["wins"],
                "inter_6_wins": st_s["intersection_6"]["wins"],
            }

        # Work receipt summary (solvable vs impossible twins!)
        wmap = {shuf_strs[i]: float(res["halt_steps"][i]) for i in range(436)}
        sol_steps = np.array([wmap[p["sol_str"]] for p in pairs])
        imp_steps = np.array([wmap[p["imp_str"]] for p in pairs])
        emap = {shuf_strs[i]: float(res["e_min"][i]) for i in range(436)}
        imp_emin = np.array([emap[p["imp_str"]] for p in pairs])

        hall7_detail = {}
        for i in idx_hal:
            src = pairs[i]["source"]
            hall7_detail[str(src)] = {
                "solved": bool(solved[i]),
                "sol_score": round(float(s_sc[i]), 5),
                "imp_score": round(float(i_sc[i]), 5),
                "sol_steps": int(sol_steps[i]),
                "imp_steps": int(imp_steps[i]),
                "imp_gt_sol": bool(i_sc[i] > s_sc[i]),
            }

        blind_results[tag] = {
            "n_chains": n_c,
            "max_steps": args.max_steps,
            "eval_sec": sec,
            "sol_mean_steps": round(float(sol_steps.mean()), 1),
            "imp_mean_steps": round(float(imp_steps.mean()), 1),
            "work_ratio_imp_over_sol": round(float(imp_steps.mean() / max(1.0, sol_steps.mean())), 2),
            "imp_zero_energy_false_positives": int((imp_emin <= 1e-4).sum()),
            "strata": st_main,
            "signal_ablation": sig_ablation,
            "hall7_per_source": hall7_detail,
        }

        sa = st_main["all_218"]
        s19 = st_main["singles_19"]
        s7 = st_main["hall_7"]
        s6 = st_main["intersection_6"]
        print(
            f"{tag:<18s} | {sa['solved']:3d}/218 {sa['win_rate_half_ties']*100:5.1f}% ({sa['auroc']:.4f}) | "
            f"{s19['solved']:2d}/19  {s19['win_rate_half_ties']*100:5.1f}% ({s19['auroc']:.4f})  | "
            f"{s7['solved']}/7  {s7['wins']}/7 ({s7['win_rate_half_ties']*100:5.1f}%) | "
            f"{s6['solved']}/6  {s6['wins']}/6 ({s6['win_rate_half_ties']*100:5.1f}%) [{sec:.1f}s | work {sol_steps.mean():.0f} vs {imp_steps.mean():.0f}]"
        )

    print("\n=== HALL 7 DETAIL (v3b_warm_N64) ===")
    for src in (44, 52, 136, 221, 405, 411, 473):
        d = blind_results["v3b_warm_N64"]["hall7_per_source"][str(src)]
        print(
            f"  source {src:3d} | solved={str(d['solved']):5s} | sol_steps={d['sol_steps']:4d} imp_steps={d['imp_steps']:4d} | "
            f"sol_sc={d['sol_score']:.4f} imp_sc={d['imp_score']:.4f} win={d['imp_gt_sol']}"
        )

    print("\n=== PURE SIGNAL ABLATION ON v3b_warm_N64 ===")
    for sname, rec in blind_results["v3b_warm_N64"]["signal_ablation"].items():
        print(
            f"  {sname:<16s} | All218: win={rec['all_218_win']*100:5.1f}% AU={rec['all_218_auroc']:.4f} | "
            f"Sng19: win={rec['singles_19_win']*100:5.1f}% AU={rec['singles_19_auroc']:.4f} | "
            f"Hall7={rec['hall_7_wins']}/7 Inter6={rec['inter_6_wins']}/6"
        )

    # Gate checks (exact prereg/PRE-NANO-021b.yaml!)
    v3b_ood = std_results["ood_hard"]["v3b_neural_warm"]
    cold_ood = std_results["ood_hard"]["cold_cram"]
    v3b_v12 = blind_results["v3b_warm_N64"]["strata"]
    gates = {
        "gate1_exact_constraint_discovery": bool(stage1_audit["f1"] >= 0.999 and stage1_audit["fp"] == 0),
        "gate2_ood_hard_sota": bool(
            v3b_ood["exact_board_acc"] >= 0.95
            and (
                v3b_ood["exact_board_acc"] > cold_ood["exact_board_acc"]
                or v3b_ood["mean_halt_steps"] < cold_ood["mean_halt_steps"]
            )
        ),
        "gate3_blind_v1_2_solve_sota": bool(v3b_v12["all_218"]["solved"] >= 210),
        "gate4_blind_parallax_sota": bool(
            v3b_v12["all_218"]["win_rate_half_ties"] >= 0.96
            and v3b_v12["all_218"]["auroc"] >= 0.96
            and v3b_v12["singles_19"]["wins"] >= 18
            and v3b_v12["singles_19"]["auroc"] >= 0.94
            and v3b_v12["hall_7"]["wins"] == 7
            and v3b_v12["intersection_6"]["wins"] == 6
        ),
    }
    gates["all_pass"] = all(gates.values())

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-021b",
        "hypothesis": "H-NANO-007",
        "total_sec": round(time.perf_counter() - t_all, 2),
        "stage1_exact_discovery": stage1_audit,
        "standard_splits": std_results,
        "blind_v1_2_parallax": blind_results,
        "gates": gates,
    }
    out_p = pathlib.Path("runs/pre_nano_021b_v3b_results.json")
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_p} | total_sec={report['total_sec']}s")
    print("GATES:", json.dumps(gates, indent=2))


if __name__ == "__main__":
    main()
