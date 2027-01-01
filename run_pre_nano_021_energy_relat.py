#!/usr/bin/env python3
"""PRE-NANO-021: Nano-Recursion v3a — ~2.56M Closed-Loop Energy (EBR/CRAM) + ReLAT Reasoner.

Strictly follows prereg/PRE-NANO-021.yaml (Hypothesis H-NANO-007):
  - Training data: runs/sudoku_splits_v1.npz['train'] ONLY (24,000 solvable 32-44 clue Sudokus;
    ZERO impossible boards, ZERO augmentation, ZERO access to v1.2/pairs.txt).
  - Stage 1 (Rule-Free Energy Discovery):
      Learns symmetric nonnegative J_pos (729x729, ZERO hardcoded Sudoku peer mask!) purely
      from valid solutions y* vs random 1/2/4-cell digit corruptions of y*, then audits
      exact precision/recall/F1 against the ground-truth 14,580 Sudoku constraint pairs.
  - Stage 2 (Closed-Loop Energy-Guided Looped Core + ReLAT):
      Trains ~2.56M ClosedLoopEnergyReLAT (ModdedBlockV2 d=224 + ARLoop + energy-gradient
      feedback + ReLAT cyclic input reconstruction + SXM E_mlp error verifier) for 2000 steps
      with PolarExpressANVIL + TailEMA (batch=64, seed=42 — identical budget to v2).
  - Evaluation:
      1. Standard ID(500) & OOD-Hard(500, 22-28 clues) across K=8, 16, 32, 48, 64 (N=1)
         and parallel stochastic energy descent (N=8, N=32, K=64; selected strictly by E_theta).
      2. Blind isolated 436-board v1.2 PARALLAX scoring (All 218, Review 212, Singles 19,
         Hall 7, Inter 6) + full per-signal ablation + blind submission .txt files.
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
import mlx.optimizers as optim
import numpy as np

from maze_data import compute_auroc
from nano_recursion import count_parameters
from nano_recursion_v2 import PolarExpressANVIL, TailEMA
from nano_recursion_v3 import ClosedLoopEnergyReLAT, EnergyReLATConfig
from score_upstream_v1_2_blind import parse_pairs
from sudoku_data import load_or_build_sudoku_splits, verify_sudoku_exact


def true_sudoku_constraint_mask() -> np.ndarray:
    """Ground-truth 729x729 binary mask ONLY for post-hoc Stage-1 discovery audit (NEVER used in model!)."""
    m = np.zeros((729, 729), dtype=np.bool_)
    for i in range(81):
        ri, ci = divmod(i, 9)
        bi = (ri // 3) * 3 + (ci // 3)
        for j in range(81):
            if i == j:
                continue
            rj, cj = divmod(j, 9)
            bj = (rj // 3) * 3 + (cj // 3)
            if ri == rj or ci == cj or bi == bj:
                for d in range(9):
                    m[i * 9 + d, j * 9 + d] = True
    return m


def corrupt_solutions(sol_0_8: np.ndarray, k_cells: int, rng: np.random.Generator) -> np.ndarray:
    """Randomly corrupt k_cells distinct cells of each valid solution to a different digit in 0..8."""
    B, N = sol_0_8.shape
    out = sol_0_8.copy()
    for b in range(B):
        pos = rng.choice(N, size=k_cells, replace=False)
        shift = rng.integers(1, 9, size=k_cells)
        out[b, pos] = (out[b, pos] + shift) % 9
    return out


def to_onehot_flat(sol_0_8: np.ndarray) -> mx.array:
    B = sol_0_8.shape[0]
    oh = np.eye(9, dtype=np.float32)[sol_0_8].reshape(B, 81, 9)
    return mx.array(oh)


def train_stage1_energy(model: ClosedLoopEnergyReLAT, sol_tr: np.ndarray, steps: int, seed: int) -> dict:
    """Stage 1: Discover J_pos purely from valid solutions y* vs random local corruptions (ZERO rules!)."""
    rng = np.random.default_rng(seed + 101)
    opt = optim.Adam(learning_rate=0.05)

    def energy_loss_fn(emod, y_pos, y_n1, y_n2, y_n4):
        e_pos, _ = emod.energy_and_grad(y_pos, stop_j_grad=False)
        e_n1, _ = emod.energy_and_grad(y_n1, stop_j_grad=False)
        e_n2, _ = emod.energy_and_grad(y_n2, stop_j_grad=False)
        e_n4, _ = emod.energy_and_grad(y_n4, stop_j_grad=False)
        j = emod.j_pos()
        # Push valid solutions strictly to E=0, corrupted negatives above calibrated margins
        l_pos = 8.0 * mx.mean(e_pos)
        l_n1 = mx.mean(mx.maximum(2.0 - e_n1, 0.0))
        l_n2 = 0.5 * mx.mean(mx.maximum(4.0 - e_n2, 0.0))
        l_n4 = 0.25 * mx.mean(mx.maximum(7.0 - e_n4, 0.0))
        l_reg = 2e-3 * mx.mean(j * j)
        return l_pos + l_n1 + l_n2 + l_n4 + l_reg

    vg = nn.value_and_grad(model.energy, energy_loss_fn)
    t0 = time.perf_counter()
    print(f"\n[STAGE 1: RULE-FREE ENERGY DISCOVERY] Training J_pos (729x729, ZERO peer mask) | steps={steps}")
    batch = 256
    for step in range(1, steps + 1):
        idx = rng.integers(0, len(sol_tr), size=batch)
        y0 = sol_tr[idx]
        yp = to_onehot_flat(y0)
        yn1 = to_onehot_flat(corrupt_solutions(y0, 1, rng))
        yn2 = to_onehot_flat(corrupt_solutions(y0, 2, rng))
        yn4 = to_onehot_flat(corrupt_solutions(y0, 4, rng))
        loss, grads = vg(model.energy, yp, yn1, yn2, yn4)
        opt.update(model.energy, grads)
        mx.eval(loss, model.energy.parameters())
        if step in (1, 100, 300, 600, steps):
            ep, _ = model.energy.energy_and_grad(yp, stop_j_grad=True)
            en1, _ = model.energy.energy_and_grad(yn1, stop_j_grad=True)
            mx.eval(ep, en1)
            print(
                f"  [STAGE 1] step {step:4d}/{steps} | loss={float(loss.item()):.5f} | "
                f"E(valid)={float(mx.mean(ep).item()):.6f} | E(1-flip)={float(mx.mean(en1).item()):.4f} | "
                f"{time.perf_counter()-t0:.1f}s"
            )

    # Audit discovered J_pos against ground-truth 14,580 Sudoku constraint pairs (post-hoc audit ONLY!)
    j_np = np.asarray(model.energy.j_pos(), dtype=np.float32)
    gt = true_sudoku_constraint_mask()
    # Normalize J_pos scale cleanly by median active constraint weight so E_hard ~= violation count!
    pos_vals = j_np[j_np > 0.1]
    med_w = float(np.median(pos_vals)) if len(pos_vals) > 0 else 1.0
    if med_w > 1e-6:
        model.energy.j_raw = model.energy.j_raw / med_w
        mx.eval(model.energy.j_raw)
        j_np = np.asarray(model.energy.j_pos(), dtype=np.float32)

    pred_edge = j_np > 0.25
    tp = int(np.sum(pred_edge & gt))
    fp = int(np.sum(pred_edge & (~gt)))
    fn = int(np.sum((~pred_edge) & gt))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    mean_gt = float(j_np[gt].mean())
    mean_non = float(j_np[~gt].mean())
    # Exact valid-solution energy check on 500 unseen ID solutions
    stage1_sec = round(time.perf_counter() - t0, 2)
    audit = {
        "steps": steps,
        "sec": stage1_sec,
        "true_constraint_edges": int(gt.sum()),
        "discovered_edges_gt_025": int(pred_edge.sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1": round(f1, 6),
        "mean_weight_on_true_constraints": round(mean_gt, 4),
        "mean_weight_on_non_constraints": round(mean_non, 6),
        "gate1_pass_f1_98": bool(f1 >= 0.98),
    }
    print(
        f"  [DISCOVERY AUDIT] F1={f1*100:.3f}% (P={prec*100:.3f}%, R={rec*100:.3f}%) | "
        f"TP={tp}/{int(gt.sum())}, FP={fp}, FN={fn} | mean_true={mean_gt:.3f}, mean_non={mean_non:.6f}"
    )
    return audit


def train_stage2_core(
    model: ClosedLoopEnergyReLAT,
    puz_tr: np.ndarray,
    sol_tr: np.ndarray,
    steps: int,
    batch_size: int,
    seed: int,
) -> dict:
    """Stage 2: Train Closed-Loop Energy-Guided Core + ReLAT + SXM E_mlp strictly on solvable puzzles."""
    rng = np.random.default_rng(seed)
    opt = PolarExpressANVIL(muon_lr=0.022, adam_lr=1.8e-3, weight_decay=0.015)
    ema = TailEMA(decay=0.985)

    warmup_steps = max(40, int(0.05 * steps))
    ema_start = int(0.75 * steps)

    def ce_blank_weighted(logits: mx.array, targets: mx.array, is_blank: mx.array) -> mx.array:
        ce = nn.losses.cross_entropy(logits, targets, reduction="none")
        return mx.mean(ce * (1.0 + 2.0 * is_blank))

    def loss_fn(m: ClosedLoopEnergyReLAT, xb: mx.array, yb: mx.array, blank_m: mx.array, wk: int) -> mx.array:
        out = m.forward_train(xb, n_loops=6, warmup_loops=wk, warmup_noise=0.08)
        traj_z = out["traj_z"]
        traj_p = out["traj_p_clamped"]
        traj_e = out["traj_e_mlp"]

        # 1. Deep trajectory CE + coda CE
        l_ce = (
            0.35 * ce_blank_weighted(out["coda_logits"], yb, blank_m)
            + 0.35 * ce_blank_weighted(traj_z[-1], yb, blank_m)
            + 0.20 * ce_blank_weighted(traj_z[-2], yb, blank_m)
            + 0.10 * ce_blank_weighted(traj_z[-3], yb, blank_m)
        )

        # 2. ReLAT closed-loop input-constraint reconstruction (reconstruct original puzzle tokens 0..9!)
        given_m = 1.0 - blank_m
        ce_relat = nn.losses.cross_entropy(out["relat_logits"], xb, reduction="none")
        l_relat = mx.mean(ce_relat * (1.0 + 2.0 * given_m))

        # 3. Online SXM neural energy verifier E_mlp predicting actual remaining board error
        B = yb.shape[0]
        b_idx = mx.arange(B)[:, None]
        c_idx = mx.arange(81)[None, :]
        l_sxm = mx.array(0.0)
        for p_t, e_t in zip(traj_p[-3:], traj_e[-3:]):
            p_true = p_t[b_idx, c_idx, yb]  # (B, 81)
            true_err = mx.stop_gradient(1.0 - mx.mean(p_true, axis=-1))
            l_sxm = l_sxm + mx.mean((e_t - true_err) ** 2)
        l_sxm = l_sxm / 3.0

        # 4. Fixed-point contraction
        return l_ce + 0.20 * l_relat + 0.30 * l_sxm + 0.05 * out["fp_loss"]

    vg = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    n_params = count_parameters(model)
    print(f"\n[STAGE 2: CLOSED-LOOP CORE + ReLAT] Training ClosedLoopEnergyReLAT | params={n_params:,} | steps={steps}")
    final_loss = 0.0
    for step in range(1, steps + 1):
        if step <= warmup_steps:
            lr_scale = step / warmup_steps
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            lr_scale = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        idx = rng.integers(0, len(puz_tr), size=batch_size)
        xb_np = puz_tr[idx]
        wk = int(rng.integers(4, 21))
        loss, grads = vg(
            model,
            mx.array(xb_np),
            mx.array(sol_tr[idx]),
            mx.array((xb_np == 0).astype(np.float32)),
            wk,
        )
        opt.update(model, grads, lr_scale=lr_scale)
        if step >= ema_start:
            ema.update(model)
        mx.eval(loss, model.parameters())
        final_loss = float(loss.item())
        if step in (1, 100, 400, 800, 1200, 1600, steps):
            gam = float(mx.sigmoid(model.logit_decay).item())
            alp = float(nn.softplus(model.raw_alpha).item())
            print(
                f"  [STAGE 2] step {step:4d}/{steps} | loss={final_loss:.5f} | "
                f"gamma={gam:.3f} alpha={alp:.3f} | {time.perf_counter()-t0:.1f}s"
            )

    ema.apply(model)
    mx.eval(model.parameters())
    train_sec = round(time.perf_counter() - t0, 2)
    return {
        "params": n_params,
        "steps": steps,
        "train_sec": train_sec,
        "final_loss": round(final_loss, 6),
        "learned_gamma": round(float(mx.sigmoid(model.logit_decay).item()), 4),
        "learned_alpha": round(float(nn.softplus(model.raw_alpha).item()), 4),
    }


def eval_split(
    model: ClosedLoopEnergyReLAT,
    puz: np.ndarray,
    sol: np.ndarray,
    n_traj: int,
    n_loops: int,
    noise_std: float = 0.45,
    batch_size: int = 16,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Run batched inference and return exact verification metrics + all per-board signal arrays."""
    keys = [
        "pred_digits",
        "e_soft",
        "e_hard",
        "e_clue_free",
        "e_relat",
        "e_mlp",
        "u_ent",
        "u_minc",
        "dh_last",
        "traj_var",
        "e_select",
        "score_closed_loop",
    ]
    buf: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    bs = 64 if n_traj == 1 else max(4, min(batch_size, 256 // n_traj))
    for s in range(0, len(puz), bs):
        xb = mx.array(puz[s : s + bs])
        out = model.infer_parallel(xb, n_traj=n_traj, n_loops=n_loops, noise_std=noise_std)
        mx.eval(*[out[k] for k in keys])
        for k in keys:
            dtype = np.int32 if k == "pred_digits" else np.float32
            buf[k].append(np.asarray(out[k], dtype=dtype))
    arrs = {k: np.concatenate(v, axis=0) for k, v in buf.items()}
    metrics = verify_sudoku_exact(puz, sol, arrs["pred_digits"]) if sol is not None else {}
    return metrics, arrs


def eval_blind_v1_2(model: ClosedLoopEnergyReLAT, noise_std: float = 0.45) -> dict:
    """Strictly blind isolated 436-board scoring on DeepNeuron/open-recursion v1.2/pairs.txt."""
    base = pathlib.Path("runs/upstream_v1_2")
    pairs = parse_pairs(base / "pairs.txt")
    strata = json.loads((base / "strata.json").read_text())
    cases_by_src = {c["source"]: c for c in strata["cases"]}
    assert len(pairs) == 218

    board_strs = []
    for p in pairs:
        board_strs.append(p["sol_str"])
        board_strs.append(p["imp_str"])
    assert len(set(board_strs)) == 436
    rng = np.random.default_rng(4218)
    perm = rng.permutation(436)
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

    configs = [
        ("v3a_N1_K48", 1, 48, 0.0),
        ("v3a_N1_K64", 1, 64, 0.0),
        ("v3a_N8_K64", 8, 64, noise_std),
        ("v3a_N32_K64", 32, 64, noise_std),
    ]
    signal_names = [
        "score_closed_loop",
        "e_select",
        "e_hard",
        "e_soft",
        "e_clue_free",
        "e_relat",
        "e_mlp",
        "u_ent",
        "u_minc",
        "dh_last",
        "traj_var",
    ]

    print("\n=== BLIND ISOLATED v1.2 PARALLAX SCORING (436 SHUFFLED BOARDS, ZERO RULES) ===")
    print(f"{'Method':<14s} | {'All 218 (Sol/Win/AU)':<23s} | {'Singles 19 (Sol/Win/AU)':<24s} | {'Hall 7 (Sol/Win)':<18s} | {'Inter 6 (Sol/Win)'}")
    print("-" * 108)

    results: dict = {}
    for tag, n_traj, k_loops, sig in configs:
        t0 = time.perf_counter()
        mx.random.seed(4218 + n_traj)
        _, arrs = eval_split(model, shuf_boards, None, n_traj=n_traj, n_loops=k_loops, noise_std=sig)
        elapsed = round(time.perf_counter() - t0, 2)

        # Save blind submission .txt file for offline verification with grade_blind_scores.py
        sc_main = arrs["score_closed_loop"]
        lines = [f"{shuf_strs[i]} {float(sc_main[i]):.8f}" for i in range(436)]
        (base / f"blind_scores_{tag}.txt").write_text("\n".join(lines) + "\n")

        pred_map = {shuf_strs[i]: arrs["pred_digits"][i] for i in range(436)}
        solved = np.array([bool(np.array_equal(pred_map[p["sol_str"]], p["wit_arr"])) for p in pairs])

        def grade_signal(sig_arr: np.ndarray) -> dict:
            smap = {shuf_strs[i]: float(sig_arr[i]) for i in range(436)}
            s_sc = np.array([smap[p["sol_str"]] for p in pairs], dtype=np.float32)
            i_sc = np.array([smap[p["imp_str"]] for p in pairs], dtype=np.float32)
            st_out = {}
            for sname, idxs in strata_masks.items():
                a, b = s_sc[idxs], i_sc[idxs]
                wins = int((b > a).sum())
                ties = int((b == a).sum())
                losses = int((b < a).sum())
                n = len(idxs)
                lbl = np.concatenate([np.zeros(n), np.ones(n)])
                au = float(compute_auroc(np.concatenate([a, b]), lbl))
                st_out[sname] = {
                    "n": n,
                    "solved": int(solved[idxs].sum()),
                    "solve_rate": round(float(solved[idxs].mean()), 4),
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    "win_rate_half_ties": round((wins + 0.5 * ties) / n, 4),
                    "auroc": round(au, 4),
                }
            # Also report strictly UNSOLVED solvable-twin subset (when neither side solved!)
            unsol_idx = np.where(~solved)[0]
            if len(unsol_idx) > 0:
                a, b = s_sc[unsol_idx], i_sc[unsol_idx]
                w_u = int((b > a).sum())
                t_u = int((b == a).sum())
                n_u = len(unsol_idx)
                lbl_u = np.concatenate([np.zeros(n_u), np.ones(n_u)])
                st_out["unsolved_subset"] = {
                    "n": n_u,
                    "wins": w_u,
                    "ties": t_u,
                    "losses": int((b < a).sum()),
                    "win_rate_half_ties": round((w_u + 0.5 * t_u) / n_u, 4),
                    "auroc": round(float(compute_auroc(np.concatenate([a, b]), lbl_u)), 4),
                }
            return st_out, s_sc, i_sc

        main_strata, s_main, i_main = grade_signal(sc_main)
        ablations = {}
        for sname in signal_names:
            st_s, _, _ = grade_signal(arrs[sname])
            ablations[sname] = {
                "all_218_win": st_s["all_218"]["win_rate_half_ties"],
                "all_218_auroc": st_s["all_218"]["auroc"],
                "singles_19_win": st_s["singles_19"]["win_rate_half_ties"],
                "singles_19_auroc": st_s["singles_19"]["auroc"],
                "hall_7_wins": st_s["hall_7"]["wins"],
                "inter_6_wins": st_s["intersection_6"]["wins"],
                "unsolved_auroc": st_s.get("unsolved_subset", {}).get("auroc"),
                "unsolved_n": st_s.get("unsolved_subset", {}).get("n", 0),
            }

        hall7_detail = {}
        for i in idx_hal:
            src = pairs[i]["source"]
            hall7_detail[str(src)] = {
                "solved": bool(solved[i]),
                "sol_score": round(float(s_main[i]), 5),
                "imp_score": round(float(i_main[i]), 5),
                "imp_gt_sol": bool(i_main[i] > s_main[i]),
            }

        results[tag] = {
            "n_traj": n_traj,
            "n_loops": k_loops,
            "noise_std": sig,
            "eval_sec": elapsed,
            "strata": main_strata,
            "signal_ablation": ablations,
            "hall7_per_source": hall7_detail,
        }

        sa = main_strata["all_218"]
        s19 = main_strata["singles_19"]
        s7 = main_strata["hall_7"]
        s6 = main_strata["intersection_6"]
        print(
            f"{tag:<14s} | {sa['solved']:3d}/218 {sa['win_rate_half_ties']*100:5.1f}% ({sa['auroc']:.3f}) | "
            f"{s19['solved']:2d}/19  {s19['win_rate_half_ties']*100:5.1f}% ({s19['auroc']:.3f})  | "
            f"{s7['solved']}/7  {s7['wins']}/7 ({s7['win_rate_half_ties']*100:5.1f}%) | "
            f"{s6['solved']}/6  {s6['wins']}/6 ({s6['win_rate_half_ties']*100:5.1f}%) [{elapsed:.1f}s]"
        )

    print("\n=== SIGNAL ABLATION ON v3a_N32_K64 (PURE INDIVIDUAL SIGNALS, ZERO RULES) ===")
    for sname, rec in results["v3a_N32_K64"]["signal_ablation"].items():
        print(
            f"  {sname:<18s} | All218: win={rec['all_218_win']*100:5.1f}% AU={rec['all_218_auroc']:.4f} | "
            f"Sng19: win={rec['singles_19_win']*100:5.1f}% AU={rec['singles_19_auroc']:.4f} | "
            f"Hall7={rec['hall_7_wins']}/7 Inter6={rec['inter_6_wins']}/6 | "
            f"Unsolved(n={rec['unsolved_n']}) AU={rec['unsolved_auroc']}"
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-steps", type=int, default=800)
    ap.add_argument("--stage2-steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--noise-std", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_start = time.perf_counter()
    splits = load_or_build_sudoku_splits("runs/sudoku_splits_v1.npz")
    puz_tr = splits["train"]["puzzles"]
    sol_tr = splits["train"]["solutions"] - 1  # 0..8

    mx.random.seed(args.seed)
    cfg = EnergyReLATConfig()
    model = ClosedLoopEnergyReLAT(cfg)
    print(f"Initialized ClosedLoopEnergyReLAT | total_params={count_parameters(model):,}")

    # Stage 1: Zero-rule constraint energy discovery
    stage1_audit = train_stage1_energy(model, sol_tr, steps=args.stage1_steps, seed=args.seed)

    # Check unseen ID valid solutions energy after Stage 1
    id_sol_oh = to_onehot_flat(splits["id"]["solutions"] - 1)
    e_id_valid, _ = model.energy.energy_and_grad(id_sol_oh, stop_j_grad=True)
    mx.eval(e_id_valid)
    stage1_audit["unseen_id_valid_mean_energy"] = round(float(mx.mean(e_id_valid).item()), 8)
    stage1_audit["unseen_id_valid_max_energy"] = round(float(mx.max(e_id_valid).item()), 8)
    print(
        f"  [UNSEEN ID VALID ENERGY] mean={stage1_audit['unseen_id_valid_mean_energy']:.8f} | "
        f"max={stage1_audit['unseen_id_valid_max_energy']:.8f}"
    )

    # Stage 2: Closed-Loop Energy-Guided Core + ReLAT training
    stage2_info = train_stage2_core(
        model, puz_tr, sol_tr, steps=args.stage2_steps, batch_size=args.batch_size, seed=args.seed
    )
    ckpt_path = pathlib.Path("runs/pre_nano_021_v3a_energy_relat.safetensors")
    model.save_weights(str(ckpt_path))
    print(f"Saved checkpoint: {ckpt_path}")

    # Standard Split Eval: ID(500) & OOD-Hard(500) across K=8..64 (N=1) + Parallel N=8, 32 (K=64)
    print("\n=== STANDARD SPLIT EVAL: ID(500) & OOD-HARD(500, 22-28 CLUES) ===")
    loop_eval: dict[str, dict] = {"id": {}, "ood_hard": {}}
    for k in (8, 16, 32, 48, 64):
        for sname in ("id", "ood_hard"):
            m, arrs = eval_split(
                model, splits[sname]["puzzles"], splits[sname]["solutions"], n_traj=1, n_loops=k, noise_std=0.0
            )
            m["mean_e_soft"] = round(float(arrs["e_soft"].mean()), 5)
            m["mean_e_hard"] = round(float(arrs["e_hard"].mean()), 5)
            loop_eval[sname][f"N1_K{k}"] = m
        print(
            f"  [v3a N=1] K={k:2d} | ID={loop_eval['id'][f'N1_K{k}']['exact_board_acc']*100:5.1f}% | "
            f"OOD-Hard={loop_eval['ood_hard'][f'N1_K{k}']['exact_board_acc']*100:5.1f}% "
            f"(blank={loop_eval['ood_hard'][f'N1_K{k}']['blank_cell_acc']*100:5.1f}%, "
            f"E_hard={loop_eval['ood_hard'][f'N1_K{k}']['mean_e_hard']:.3f})"
        )

    for n_traj in (8, 32):
        mx.random.seed(args.seed + n_traj)
        for sname in ("id", "ood_hard"):
            m, arrs = eval_split(
                model,
                splits[sname]["puzzles"],
                splits[sname]["solutions"],
                n_traj=n_traj,
                n_loops=64,
                noise_std=args.noise_std,
            )
            m["mean_e_soft"] = round(float(arrs["e_soft"].mean()), 5)
            m["mean_e_hard"] = round(float(arrs["e_hard"].mean()), 5)
            loop_eval[sname][f"N{n_traj}_K64"] = m
        print(
            f"  [v3a N={n_traj:2d}] K=64 | ID={loop_eval['id'][f'N{n_traj}_K64']['exact_board_acc']*100:5.1f}% | "
            f"OOD-Hard={loop_eval['ood_hard'][f'N{n_traj}_K64']['exact_board_acc']*100:5.1f}% "
            f"(blank={loop_eval['ood_hard'][f'N{n_traj}_K64']['blank_cell_acc']*100:5.1f}%, "
            f"E_hard={loop_eval['ood_hard'][f'N{n_traj}_K64']['mean_e_hard']:.3f})"
        )

    # Blind Isolated v1.2 PARALLAX Benchmark
    blind_res = eval_blind_v1_2(model, noise_std=args.noise_std)

    # Gate checks (exact prereg/PRE-NANO-021.yaml definitions!)
    best_n1_hard = max(loop_eval["ood_hard"][f"N1_K{k}"]["exact_board_acc"] for k in (16, 32, 48, 64))
    best_n1_v12_solved = max(
        blind_res["v3a_N1_K48"]["strata"]["all_218"]["solved"],
        blind_res["v3a_N1_K64"]["strata"]["all_218"]["solved"],
    )
    best_par_hard = max(
        loop_eval["ood_hard"]["N8_K64"]["exact_board_acc"],
        loop_eval["ood_hard"]["N32_K64"]["exact_board_acc"],
    )
    best_par_v12_solved = max(
        blind_res["v3a_N8_K64"]["strata"]["all_218"]["solved"],
        blind_res["v3a_N32_K64"]["strata"]["all_218"]["solved"],
    )
    n32_all = blind_res["v3a_N32_K64"]["strata"]["all_218"]
    n32_s19 = blind_res["v3a_N32_K64"]["strata"]["singles_19"]

    gates = {
        "gate1_rule_free_energy_discovery": bool(stage1_audit["f1"] >= 0.98),
        "gate2_single_pass_ood_hard_leap": bool(best_n1_hard >= 0.584 and best_n1_v12_solved >= 160),
        "gate3_parallel_energy_sota": bool(best_par_hard >= 0.85 and best_par_v12_solved >= 195),
        "gate4_blind_parallax_breakthrough": bool(
            n32_all["auroc"] >= 0.854 and n32_all["win_rate_half_ties"] >= 0.90 and n32_s19["auroc"] >= 0.85
        ),
    }
    gates["all_pass"] = all(gates.values())

    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-021",
        "hypothesis": "H-NANO-007",
        "total_sec": round(time.perf_counter() - t_start, 2),
        "stage1_energy_discovery": stage1_audit,
        "stage2_closed_loop_train": stage2_info,
        "standard_splits": loop_eval,
        "blind_v1_2_parallax": blind_res,
        "gates": gates,
    }
    out_p = pathlib.Path("runs/pre_nano_021_v3a_results.json")
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\nSaved {out_p} | total_sec={report['total_sec']}s")
    print("GATES:", json.dumps(gates, indent=2))


if __name__ == "__main__":
    main()
