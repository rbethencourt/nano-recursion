#!/usr/bin/env python3
"""PRE-NANO-014: Zero-Retraining PARALLAX Pre-Solve Probes on the BOTH_STALLED Hard Sudoku Subset.

Tests whether inference-time recursive dynamics can answer @DeepNeuron's exact open question:
  "Can the loop distinguish 'I haven't solved it yet' from 'this has no solution' when
   naked-single local checks run out of moves AND single-pass solving stalls?"

All 3 probes are 100% domain-agnostic (zero Sudoku constraint rules used inside the score!)
and run on our frozen 2.72M Looped v2 / v2+Surgery checkpoints (0 impossible boards in training):
  A) PARALLAX Top-2 Pivot Bifurcation (branch on highest-entropy blank's top-2 model digits -> min_branch_unc)
     + Bonus: check how many MORE of the 218 unresolved boards get SOLVED by 2-branch bifurcation!
  B) Multi-Seed Latent Perturbation (M=4 tiny noise perturbations eps=0.04 on h_0 -> min_branch_unc)
  C) Loop-Oscillation / Second-Difference Chatter (||h_k - 2 h_{k-1} + h_{k-2}|| across K=16..48)
"""
from __future__ import annotations

import datetime
import json
import pathlib
import time

import mlx.core as mx
import numpy as np

from eval_parallax_sudoku_v2 import propagation_rounds_to_contradiction
from maze_data import compute_auroc
from nano_recursion import rms_norm
from run_pre_nano_009_arloop_v2 import LoopedNanoGPTv2, LoopedV2Config
from sudoku_data import load_or_build_sudoku_splits


def forward_with_latents(
    model: LoopedNanoGPTv2,
    tokens: mx.array,
    n_loops: int = 48,
    h0_noise: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Run LoopedNanoGPTv2 returning (final_probs, osc_energy, drift_energy, final_ent, final_minc)."""
    x0 = model.tok_emb(tokens)
    x0_init = rms_norm(x0)
    x_in = x0
    for blk in model.prelude:
        x_in = blk(x_in, x0_init, model._cos, model._sin, model._mask)
    x0_norm = rms_norm(x_in)

    h = rms_norm(x0_norm + h0_noise) if h0_noise is not None else x0_norm
    hist: list[mx.array] = [h]

    h_prev2 = h
    h_prev1 = h
    osc_acc = mx.zeros((tokens.shape[0],), dtype=mx.float32)
    cnt = 0
    for k in range(1, n_loops + 1):
        h_next, hist = model._step(h, x0_norm, hist)
        if k >= 16:
            # Second-difference chatter: ||h_k - 2*h_{k-1} + h_{k-2}||_RMS
            d2 = mx.sqrt(mx.mean((h_next - 2.0 * h_prev1 + h_prev2) ** 2, axis=(1, 2)))
            osc_acc = osc_acc + d2
            cnt += 1
        h_prev2 = h_prev1
        h_prev1 = h_next
        h = h_next

    logits = model._readout(h, x0_norm)
    probs = mx.softmax(logits, axis=-1)
    pc = mx.clip(probs, 1e-6, 1.0)
    ent = -mx.mean(mx.sum(pc * mx.log(pc), axis=-1), axis=-1)
    minc = 1.0 - mx.min(mx.max(probs, axis=-1), axis=-1)
    osc = osc_acc / max(1, cnt)
    return probs, ent, minc, osc


def eval_probes_for_model(model: LoopedNanoGPTv2, sol_twins: np.ndarray, imp_twins: np.ndarray, src_sol: np.ndarray, unres_idx: np.ndarray) -> dict:
    sol_u = sol_twins[unres_idx]
    imp_u = imp_twins[unres_idx]
    gt_u = src_sol[unres_idx]
    N = len(unres_idx)

    # 1. Baseline single-pass at K=48 (with oscillation chatter!)
    def run_base(puz):
        pr_l, ent_l, mc_l, osc_l = [], [], [], []
        for s in range(0, len(puz), 64):
            pr, ent, mc, osc = forward_with_latents(model, mx.array(puz[s : s + 64]), n_loops=48)
            mx.eval(pr, ent, mc, osc)
            pr_l.append(np.asarray(pr, dtype=np.float32))
            ent_l.append(np.asarray(ent, dtype=np.float32))
            mc_l.append(np.asarray(mc, dtype=np.float32))
            osc_l.append(np.asarray(osc, dtype=np.float32))
        return np.concatenate(pr_l), np.concatenate(ent_l), np.concatenate(mc_l), np.concatenate(osc_l)

    pr_s, ent_s, mc_s, osc_s = run_base(sol_u)
    pr_i, ent_i, mc_i, osc_i = run_base(imp_u)

    pred_s = np.argmax(pr_s, axis=-1) + 1
    solved_base = np.array([bool(np.array_equal(pred_s[i], gt_u[i])) for i in range(N)])
    stalled_mask = ~solved_base
    st_idx = np.where(stalled_mask)[0]
    print(f"  Baseline K=48 on 218 Unresolved: solved={solved_base.sum()}/218 ({solved_base.mean()*100:.1f}%) | BOTH_STALLED n={len(st_idx)}")

    # 2. Signal A: PARALLAX Top-2 Pivot Bifurcation (strictly model's own softmax at K=24, ZERO Sudoku rules!)
    def run_bifurcate(puz):
        # First get K=24 softmax to locate each board's single highest-entropy blank cell
        p24_l = []
        for s in range(0, len(puz), 64):
            pr, _, _, _ = forward_with_latents(model, mx.array(puz[s : s + 64]), n_loops=24)
            mx.eval(pr)
            p24_l.append(np.asarray(pr, dtype=np.float32))
        p24 = np.concatenate(p24_l)  # (N, 81, 9)

        b1_puz = puz.copy()
        b2_puz = puz.copy()
        for i in range(len(puz)):
            blanks = np.where(puz[i] == 0)[0]
            if len(blanks) == 0:
                continue
            pc = np.clip(p24[i, blanks], 1e-6, 1.0)
            cell_ent = -np.sum(pc * np.log(pc), axis=-1)
            pivot = blanks[int(np.argmax(cell_ent))]
            top2 = np.argsort(-p24[i, pivot])[:2] + 1  # top-2 digits in 1..9
            b1_puz[i, pivot] = int(top2[0])
            b2_puz[i, pivot] = int(top2[1])

        pr1, e1, m1, o1 = run_base(b1_puz)
        pr2, e2, m2, o2 = run_base(b2_puz)
        # Combined branch uncertainty = entropy + 0.5*min_conf; take the BETTER (lower-unc) branch!
        u1 = e1 + 0.35 * m1
        u2 = e2 + 0.35 * m2
        best_u = np.minimum(u1, u2)
        best_ent = np.minimum(e1, e2)
        best_mc = np.minimum(m1, m2)
        best_osc = np.minimum(o1, o2)
        # Also pick the better branch's predicted digits for bonus solve-rate check!
        choose1 = (u1 <= u2)[:, None]
        best_pred = np.where(choose1, np.argmax(pr1, axis=-1) + 1, np.argmax(pr2, axis=-1) + 1)
        return {"min_u": best_u, "min_ent": best_ent, "min_mc": best_mc, "min_osc": best_osc, "best_pred": best_pred}

    bif_s = run_bifurcate(sol_u)
    bif_i = run_bifurcate(imp_u)
    solved_bif = np.array([bool(np.array_equal(bif_s["best_pred"][i], gt_u[i])) for i in range(N)])
    print(f"  PARALLAX Top-2 Bifurcation Bonus Solve Rate on 218 Unresolved: {solved_bif.sum()}/218 ({solved_bif.mean()*100:.1f}%, +{(solved_bif.sum()-solved_base.sum())} newly solved!)")

    # 3. Signal B: Multi-Seed Latent Perturbation (M=4 seeds, eps=0.05 on h_0)
    def run_noise_seeds(puz, n_seeds: int = 4, eps: float = 0.05):
        all_e, all_m, all_o = [], [], []
        for sd in range(n_seeds):
            mx.random.seed(500 + sd)
            el, ml, ol = [], [], []
            for s in range(0, len(puz), 64):
                xb = mx.array(puz[s : s + 64])
                noise = mx.random.normal((xb.shape[0], 81, 256)) * eps
                _, ent, mc, osc = forward_with_latents(model, xb, n_loops=48, h0_noise=noise)
                mx.eval(ent, mc, osc)
                el.append(np.asarray(ent, dtype=np.float32))
                ml.append(np.asarray(mc, dtype=np.float32))
                ol.append(np.asarray(osc, dtype=np.float32))
            all_e.append(np.concatenate(el))
            all_m.append(np.concatenate(ml))
            all_o.append(np.concatenate(ol))
        e_mat = np.stack(all_e, axis=0)  # (M, N)
        m_mat = np.stack(all_m, axis=0)
        o_mat = np.stack(all_o, axis=0)
        return {"min_ent": e_mat.min(axis=0), "min_mc": m_mat.min(axis=0), "min_osc": o_mat.min(axis=0)}

    ns_s = run_noise_seeds(sol_u)
    ns_i = run_noise_seeds(imp_u)

    def metric_pair(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> dict:
        aa, bb = a[idx], b[idx]
        lbl = np.concatenate([np.zeros(len(idx)), np.ones(len(idx))])
        au = float(compute_auroc(np.concatenate([aa, bb]), lbl))
        win = float((bb > aa).mean())
        return {"win_rate": round(win, 4), "auroc": round(au, 4)}

    all_idx = np.arange(N)
    # Also define strict STILL_STALLED_AFTER_BIFURCATION (where even 2-branch bifurcation didn't solve!)
    still_st_idx = np.where(~solved_bif)[0]

    signals = {
        "base_entropy": (ent_s, ent_i),
        "base_min_conf": (mc_s, mc_i),
        "signal_C_osc_chatter": (osc_s, osc_i),
        "signal_A_bifurcate_min_ent": (bif_s["min_ent"], bif_i["min_ent"]),
        "signal_A_bifurcate_min_u": (bif_s["min_u"], bif_i["min_u"]),
        "signal_A_bifurcate_min_osc": (bif_s["min_osc"], bif_i["min_osc"]),
        "signal_B_noise4_min_ent": (ns_s["min_ent"], ns_i["min_ent"]),
        "signal_B_noise4_min_osc": (ns_s["min_osc"], ns_i["min_osc"]),
    }

    report = {
        "n_unresolved": N,
        "base_solved": int(solved_base.sum()),
        "bifurcate_solved": int(solved_bif.sum()),
        "n_both_stalled_base": int(len(st_idx)),
        "n_still_stalled_after_bif": int(len(still_st_idx)),
        "signals": {},
    }
    print(f"  {'Signal':<28s} | {'UNRES(218) win (AUROC)':<24s} | {'BOTH_STALLED win (AUROC)':<25s} | {'STILL_STALLED_BIF win (AUROC)'}")
    for sname, (sa, sb) in signals.items():
        m_all = metric_pair(sa, sb, all_idx)
        m_st = metric_pair(sa, sb, st_idx)
        m_ss = metric_pair(sa, sb, still_st_idx)
        report["signals"][sname] = {"unres_218": m_all, "both_stalled_base": m_st, "still_stalled_after_bif": m_ss}
        print(
            f"  {sname:<28s} | {m_all['win_rate']*100:5.1f}% ({m_all['auroc']:.3f})          | "
            f"{m_st['win_rate']*100:5.1f}% ({m_st['auroc']:.3f})           | "
            f"{m_ss['win_rate']*100:5.1f}% ({m_ss['auroc']:.3f})"
        )
    return report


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
    print(f"[PRE-NANO-014] Evaluating {len(unres_idx)} unresolved hard pairs (clue_auroc=0.5000)")

    # Model 1: Frozen v2 (PRE-NANO-009)
    print("\n=== MODEL 1: Frozen 2.72M Looped v2 (ARLoop+MUDD+ANVIL) ===")
    m_v2 = LoopedNanoGPTv2(LoopedV2Config(vocab_size=10, out_dim=9, grid_size=9, use_dwconv=False, domain="sudoku"))
    m_v2.load_weights("runs/pre_nano_009_sudoku_arloop_v2.safetensors")
    rep_v2 = eval_probes_for_model(m_v2, sol_twins, imp_twins, src_sol, unres_idx)

    # Model 2: Frozen v2 + 1-Head Surgery (head_7 * 1.3)
    print("\n=== MODEL 2: Frozen 2.72M Looped v2 + 1-Head Surgery (head_7 * 1.3) ===")
    pw = np.asarray(m_v2.core[0].proj.weight).copy()
    pw[:, 7 * 32 : 8 * 32] *= 1.3
    m_v2.core[0].proj.weight = mx.array(pw)
    rep_v2s = eval_probes_for_model(m_v2, sol_twins, imp_twins, src_sol, unres_idx)

    best_st_win = max(
        max(v["both_stalled_base"]["win_rate"] for v in rep_v2["signals"].values()),
        max(v["both_stalled_base"]["win_rate"] for v in rep_v2s["signals"].values()),
    )
    best_st_au = max(
        max(v["both_stalled_base"]["auroc"] for v in rep_v2["signals"].values()),
        max(v["both_stalled_base"]["auroc"] for v in rep_v2s["signals"].values()),
    )
    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-014",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "v2_arloop": rep_v2,
        "v2_surgery_h7x1.3": rep_v2s,
        "gates": {
            "best_both_stalled_win_rate": best_st_win,
            "best_both_stalled_auroc": best_st_au,
            "gate_pass": bool(best_st_win >= 0.62 and best_st_au >= 0.62),
        },
    }
    p = pathlib.Path("runs/pre_nano_014_parallax_both_stalled_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p} in {out['elapsed_sec']}s\nGATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
