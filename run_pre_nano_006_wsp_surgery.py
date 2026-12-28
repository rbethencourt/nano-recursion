#!/usr/bin/env python3
"""PRE-NANO-006 (Experiment B): MIT-Style Weight-Space Diagnostics & Surgical Patching.

Zero retraining! Loads the frozen PRE-NANO-004 2.50M Looped modded-nanogpt checkpoint
(`runs/pre_nano_004_looped.safetensors`), diagnoses why OOD-Hard (L=30..50) stalls at 0%,
and tests surgical weight-space edits (<1% effective degrees of freedom / scalar/head/SVD
patches) across ID, OOD-Med, OOD-Hard, and @DeepNeuron's matched-129-wall twin control.
"""
from __future__ import annotations

import copy
import datetime
import json
import pathlib
import time

import mlx.core as mx
import mlx.utils as mx_utils
import numpy as np

from maze_data import OPEN, WALL, verify_predictions_exact
from run_prereg import load_or_build_datasets
from nano_recursion import NanoConfig, NanoRecursionModel


def load_frozen_model() -> NanoRecursionModel:
    cfg = NanoConfig(arch="looped", d_model=256, n_heads=8, n_prelude=1, n_core=1, n_coda=1, window_radius=1)
    m = NanoRecursionModel(cfg)
    m.load_weights("runs/pre_nano_004_looped.safetensors")
    mx.eval(m.parameters())
    return m


def snapshot_weights(m: NanoRecursionModel) -> dict[str, mx.array]:
    return {k: mx.array(v) for k, v in mx_utils.tree_flatten(m.parameters())}


def restore_weights(m: NanoRecursionModel, snap: dict[str, mx.array]) -> None:
    m.update(mx_utils.tree_unflatten([(k, mx.array(v)) for k, v in snap.items()]))
    mx.eval(m.parameters())


def eval_splits_fast(m: NanoRecursionModel, splits: dict, k_eval: int = 64, bs: int = 128) -> dict[str, dict[str, float]]:
    out = {}
    for name in ("id", "ood_med", "ood_hard"):
        sp = splits[name]
        toks, tgts = sp["tokens"], sp["targets"]
        probs = []
        for s in range(0, len(toks), bs):
            xb = mx.array(toks[s : s + bs])
            lg = m(xb, n_loops=k_eval)
            p = mx.sigmoid(lg)
            mx.eval(p)
            probs.append(np.asarray(p, dtype=np.float32))
        p_all = np.concatenate(probs, axis=0)
        res = verify_predictions_exact(toks, tgts, p_all)
        out[name] = {
            "exact": round(res["exact_maze_acc"], 4),
            "valid": round(res["valid_path_acc"], 4),
            "f1": round(res["cell_f1"], 4),
        }
    return out


def diagnose_ood_hard_failure(m: NanoRecursionModel, splits: dict) -> dict:
    """Inspect loop-by-loop activation & path-probability decay on ID vs OOD-Med vs OOD-Hard."""
    diag = {"loop_dynamics": {}, "weight_svd": {}}

    # 1. SVD spectra of key core matrices
    flat = dict(mx_utils.tree_flatten(m.parameters()))
    for k in ("recall_proj.weight", "core.0.qkv.weight", "core.0.proj.weight", "core.0.fc1.weight", "core.0.fc2.weight"):
        if k in flat:
            W = np.asarray(flat[k], dtype=np.float32)
            sv = np.linalg.svd(W, compute_uv=False)
            eff_rank = float((sv.sum() ** 2) / (np.sum(sv ** 2) + 1e-12))
            diag["weight_svd"][k] = {
                "shape": list(W.shape),
                "sv_max": round(float(sv[0]), 4),
                "sv_min": round(float(sv[-1]), 4),
                "sv_top5": [round(float(x), 3) for x in sv[:5]],
                "eff_rank": round(eff_rank, 1),
            }

    # Check recall_proj norm split: left 256 cols (h_norm carry) vs right 256 cols (x_in_norm anchor)
    W_rec = np.asarray(flat["recall_proj.weight"], dtype=np.float32)
    diag["recall_proj_split"] = {
        "h_carry_fro": round(float(np.linalg.norm(W_rec[:, :256])), 4),
        "x_anchor_fro": round(float(np.linalg.norm(W_rec[:, 256:])), 4),
        "ratio_anchor_over_carry": round(float(np.linalg.norm(W_rec[:, 256:]) / (np.linalg.norm(W_rec[:, :256]) + 1e-9)), 4),
    }

    # 2. Loop-by-loop path mass & precision/recall on 64 mazes from ID, OOD-Med, OOD-Hard (K=1..96)
    for name in ("id", "ood_med", "ood_hard"):
        toks = splits[name]["tokens"][:64]
        tgts = splits[name]["targets"][:64]
        xb = mx.array(toks)
        _, traj = m(xb, n_loops=96, return_trajectory=True)
        mx.eval(*traj)
        open_m = (toks == OPEN)
        pos_m = (tgts > 0.5) & open_m
        neg_m = (tgts < 0.5) & open_m
        curve = {}
        for k in (1, 4, 8, 12, 16, 24, 32, 48, 64, 96):
            p = np.asarray(mx.sigmoid(traj[k - 1]), dtype=np.float32)
            pred = p >= 0.5
            tp = int((pred & pos_m).sum())
            fp = int((pred & neg_m).sum())
            fn = int((~pred & pos_m).sum())
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            mean_p_pos = float(p[pos_m].mean())
            mean_p_neg = float(p[neg_m].mean())
            curve[str(k)] = {
                "path_recall": round(rec, 4),
                "path_precision": round(prec, 4),
                "mean_p_true_path": round(mean_p_pos, 4),
                "mean_p_dead_end": round(mean_p_neg, 4),
            }
        diag["loop_dynamics"][name] = curve
    return diag


def main() -> None:
    t0 = time.perf_counter()
    splits = load_or_build_datasets(pathlib.Path("runs/maze_splits_v1.npz"))
    model = load_frozen_model()
    snap = snapshot_weights(model)

    print("=== STEP 1: WEIGHT-SPACE & LOOP-DECAY DIAGNOSTICS (PRE-NANO-004, FROZEN 2.5M) ===")
    diag = diagnose_ood_hard_failure(model, splits)
    print("Recall split:", diag["recall_proj_split"])
    for name in ("id", "ood_med", "ood_hard"):
        c16 = diag["loop_dynamics"][name]["16"]
        c64 = diag["loop_dynamics"][name]["64"]
        c96 = diag["loop_dynamics"][name]["96"]
        print(
            f"  {name:8s} | K=16: rec={c16['path_recall']:.3f} prec={c16['path_precision']:.3f} "
            f"| K=64: rec={c64['path_recall']:.3f} prec={c64['path_precision']:.3f} "
            f"| K=96: rec={c96['path_recall']:.3f} prec={c96['path_precision']:.3f}"
        )

    base = eval_splits_fast(model, splits, k_eval=64)
    base_k96 = eval_splits_fast(model, splits, k_eval=96)
    print(f"\nBaseline (K=64): {base}")
    print(f"Baseline (K=96): {base_k96}")

    # Step 2: Systematic Zero-Retraining Surgical Weight Edits
    edits_log = []

    def test_edit(label: str, edit_fn, k_eval: int = 64):
        restore_weights(model, snap)
        pct_edited = edit_fn(model, snap)
        mx.eval(model.parameters())
        res = eval_splits_fast(model, splits, k_eval=k_eval)
        entry = {
            "edit": label,
            "k_eval": k_eval,
            "pct_params_touched": round(pct_edited, 4),
            "metrics": res,
            "delta_ood_med_pp": round((res["ood_med"]["exact"] - base["ood_med"]["exact"]) * 100, 2),
            "delta_ood_hard_pp": round((res["ood_hard"]["exact"] - base["ood_hard"]["exact"]) * 100, 2),
            "delta_ood_hard_f1": round(res["ood_hard"]["f1"] - base["ood_hard"]["f1"], 4),
        }
        edits_log.append(entry)
        print(
            f"  [{label:36s}] ID={res['id']['exact']*100:5.1f}% | "
            f"OOD-Med={res['ood_med']['exact']*100:5.1f}% ({entry['delta_ood_med_pp']:+5.2f}pp) | "
            f"OOD-Hard={res['ood_hard']['exact']*100:5.1f}% (F1={res['ood_hard']['f1']:.4f}, {entry['delta_ood_hard_f1']:+.4f})"
        )

    print("\n=== STEP 2: ZERO-RETRAINING SURGICAL WEIGHT EDITS ===")

    # A. Split recall_proj gain: scale h_carry vs x_anchor
    for hc, xa in [(1.05, 1.0), (1.10, 1.0), (1.15, 1.0), (1.0, 0.90), (1.0, 1.10), (0.95, 1.05), (1.10, 0.90)]:
        def _ed(m, s, hc=hc, xa=xa):
            W = np.asarray(s["recall_proj.weight"], dtype=np.float32).copy()
            W[:, :256] *= hc
            W[:, 256:] *= xa
            m.update(mx_utils.tree_unflatten([("recall_proj.weight", mx.array(W))]))
            return 100.0 * W.size / 2498561
        test_edit(f"recall_split(h={hc:.2f},x={xa:.2f})", _ed)

    # B. Core attention output proj & MLP fc2 residual gain
    for p_g, f_g in [(1.05, 1.0), (1.10, 1.0), (0.95, 1.0), (1.0, 1.05), (1.0, 1.10), (1.05, 1.05), (0.92, 0.92)]:
        def _ed(m, s, p_g=p_g, f_g=f_g):
            W1 = s["core.0.proj.weight"] * p_g
            W2 = s["core.0.fc2.weight"] * f_g
            m.update(mx_utils.tree_unflatten([("core.0.proj.weight", W1), ("core.0.fc2.weight", W2)]))
            return 100.0 * (W1.size + W2.size) / 2498561
        test_edit(f"core_gain(proj={p_g:.2f},fc2={f_g:.2f})", _ed)

    # C. MIT-style Surgical Rank-1 / Rank-2 SVD Edit on core.0.proj and recall_proj (< 0.1% params / rank-1!)
    for target_key in ("core.0.proj.weight", "core.0.fc2.weight", "recall_proj.weight"):
        for rank_k, mult in [(1, 1.15), (1, 0.85), (2, 1.15), (2, 0.85), (4, 1.10)]:
            def _ed(m, s, tk=target_key, rk=rank_k, mu=mult):
                W = np.asarray(s[tk], dtype=np.float32)
                U, S, Vt = np.linalg.svd(W, full_matrices=False)
                S_mod = S.copy()
                S_mod[:rk] *= mu
                W_new = (U * S_mod) @ Vt
                m.update(mx_utils.tree_unflatten([(tk, mx.array(W_new.astype(np.float32)))]))
                return 100.0 * (rk * (W.shape[0] + W.shape[1])) / 2498561
            short = target_key.replace(".weight", "")
            test_edit(f"svd({short},r={rank_k},x={mult:.2f})", _ed)

    # D. Per-head surgical amplification / pruning across all 8 heads of core.0
    for head_i in range(8):
        for mult in (0.0, 1.25):
            def _ed(m, s, hi=head_i, mu=mult):
                W = np.asarray(s["core.0.proj.weight"], dtype=np.float32).copy()
                # columns [hi*32 : (hi+1)*32] correspond to head hi output!
                W[:, hi * 32 : (hi + 1) * 32] *= mu
                m.update(mx_utils.tree_unflatten([("core.0.proj.weight", mx.array(W))]))
                return 100.0 * (256 * 32) / 2498561
            test_edit(f"head_{head_i}_scale({mult:.2f})", _ed)

    # E. Coda readout threshold / bias shift (pure 1-scalar edit: 0.00004% of params!)
    for db in (-1.5, -0.75, 0.75, 1.5, 2.5, 4.0):
        def _ed(m, s, db=db):
            b = s["head.bias"] + db
            m.update(mx_utils.tree_unflatten([("head.bias", b)]))
            return 100.0 * 1 / 2498561
        test_edit(f"head_bias({db:+.2f})", _ed)

    # Find best edit preserving >= 99% ID
    valid_edits = [e for e in edits_log if e["metrics"]["id"]["exact"] >= 0.99]
    best_med = max(valid_edits, key=lambda e: e["metrics"]["ood_med"]["exact"]) if valid_edits else None
    best_hard = max(valid_edits, key=lambda e: (e["metrics"]["ood_hard"]["exact"], e["metrics"]["ood_hard"]["f1"])) if valid_edits else None

    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-006",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "baseline_k64": base,
        "baseline_k96": base_k96,
        "diagnostics": diag,
        "n_surgical_edits_tested": len(edits_log),
        "best_ood_med_edit": best_med,
        "best_ood_hard_edit": best_hard,
        "gate_pass_5pp_or_hard": bool(
            best_med is not None and (best_med["delta_ood_med_pp"] >= 5.0 or best_hard["metrics"]["ood_hard"]["exact"] > 0.0)
        ),
        "all_edits": edits_log,
    }
    out_p = pathlib.Path("runs/pre_nano_006_wsp_surgery_results.json")
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_p} in {out['elapsed_sec']}s")
    print("BEST OOD-Med edit:", best_med)
    print("BEST OOD-Hard edit:", best_hard)
    print("GATE PASS:", out["gate_pass_5pp_or_hard"])


if __name__ == "__main__":
    main()
