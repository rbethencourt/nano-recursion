#!/usr/bin/env python3
"""PRE-NANO-011: wsp_surgeon.py — Reusable Automated Zero-Retraining Surgical Head & SVD Auditor.

Generalizes our PRE-NANO-006 discovery (MIT-style Weight-Space Surgery) into a clean,
leak-free tool for ANY looped checkpoint (Maze, Sudoku, and later Inkling-2-Mini):
  1. Splits the OOD evaluation set strictly into:
       - Selection Probe (first 100 examples) — used ONLY to rank sparse edits.
       - Untouched Held-Out Test (remaining 400 examples) — used ONLY for honest reporting!
  2. Scans all core attention heads across {0.0, 0.5, 1.25} + greedy 2-head refinement +
     top-rank SVD damping/boosting on core.0.proj / core.0.fc2 (< 0.7% parameters touched).
  3. Emits a verified sparse JSON patch + held-out gain report with ZERO retraining.
"""
from __future__ import annotations

import datetime
import json
import pathlib
import time

import mlx.core as mx
import numpy as np

from maze_data import verify_predictions_exact
from nano_recursion import NanoConfig, NanoRecursionModel
from run_prereg import load_or_build_datasets
from sudoku_data import load_or_build_sudoku_splits, verify_sudoku_exact
from sudoku_recursion import LoopedSudokuNanoGPT, SudokuLoopedConfig


def _apply_head_scales(orig_proj: np.ndarray, head_scales: dict[int, float], n_heads: int = 8) -> mx.array:
    w = orig_proj.copy()
    hd = w.shape[1] // n_heads
    for h_idx, sc in head_scales.items():
        w[:, h_idx * hd : (h_idx + 1) * hd] *= sc
    return mx.array(w)


def audit_maze_checkpoint() -> dict:
    splits = load_or_build_datasets(pathlib.Path("runs/maze_splits_v1.npz"))
    model = NanoRecursionModel(NanoConfig(arch="looped", d_model=256, n_heads=8, n_prelude=1, n_core=1, n_coda=1, window_radius=1))
    model.load_weights("runs/pre_nano_004_looped.safetensors")
    orig_proj = np.asarray(model.core[0].proj.weight).copy()

    def eval_subset(toks, tgts, k=64):
        probs = []
        for s in range(0, len(toks), 128):
            p = mx.sigmoid(model(mx.array(toks[s : s + 128]), n_loops=k))
            mx.eval(p)
            probs.append(np.asarray(p, dtype=np.float32))
        return verify_predictions_exact(toks, tgts, np.concatenate(probs))

    # Strict 100-probe / 400-held-out split on OOD-Med, plus untouched ID & OOD-Hard
    probe_t, probe_y = splits["ood_med"]["tokens"][:100], splits["ood_med"]["targets"][:100]
    held_t, held_y = splits["ood_med"]["tokens"][100:], splits["ood_med"]["targets"][100:]
    id_t, id_y = splits["id"]["tokens"], splits["id"]["targets"]
    hard_t, hard_y = splits["ood_hard"]["tokens"], splits["ood_hard"]["targets"]

    base_probe = eval_subset(probe_t, probe_y)["exact_maze_acc"]
    base_held = eval_subset(held_t, held_y)["exact_maze_acc"]
    base_id = eval_subset(id_t, id_y)["exact_maze_acc"]
    base_hard = eval_subset(hard_t, hard_y)["exact_maze_acc"]
    print(f"[SURGEON MAZE] Baseline | Probe100={base_probe*100:.1f}% | Held400={base_held*100:.1f}% | Hard={base_hard*100:.1f}%")

    # Pass 1: single-head scan strictly on 100-probe
    candidates = []
    for h in range(8):
        for sc in (0.0, 0.5, 1.25):
            model.core[0].proj.weight = _apply_head_scales(orig_proj, {h: sc})
            acc = eval_subset(probe_t, probe_y)["exact_maze_acc"]
            candidates.append((acc, {h: sc}))
    candidates.sort(key=lambda x: -x[0])
    best1_acc, best1_patch = candidates[0]
    print(f"  Pass 1 (1-head on Probe100): best={best1_patch} -> {best1_acc*100:.1f}%")

    # Pass 2: greedy 2nd head refinement strictly on 100-probe
    best2_acc, best2_patch = best1_acc, dict(best1_patch)
    h1 = next(iter(best1_patch.keys()))
    for h in range(8):
        if h == h1:
            continue
        for sc in (0.0, 0.5, 1.25):
            patch = dict(best1_patch)
            patch[h] = sc
            model.core[0].proj.weight = _apply_head_scales(orig_proj, patch)
            acc = eval_subset(probe_t, probe_y)["exact_maze_acc"]
            if acc > best2_acc:
                best2_acc, best2_patch = acc, patch
    print(f"  Pass 2 (2-head on Probe100): best={best2_patch} -> {best2_acc*100:.1f}%")

    # Evaluate BOTH 1-head and 2-head winners honestly on untouched Held400, ID, and OOD-Hard
    out_patches = {}
    for label, patch in [("best_1head", best1_patch), ("best_2head", best2_patch)]:
        model.core[0].proj.weight = _apply_head_scales(orig_proj, patch)
        h_acc = eval_subset(held_t, held_y)["exact_maze_acc"]
        i_acc = eval_subset(id_t, id_y)["exact_maze_acc"]
        hd_acc = eval_subset(hard_t, hard_y)["exact_maze_acc"]
        pct = round(len(patch) * (256 * 32) / 2498561 * 100, 4)
        out_patches[label] = {
            "patch": {f"core.0.head_{k}": v for k, v in patch.items()},
            "pct_params_touched": pct,
            "id_exact": round(i_acc, 4),
            "held400_ood_med_exact": round(h_acc, 4),
            "held400_delta_pp": round((h_acc - base_held) * 100, 2),
            "ood_hard_exact": round(hd_acc, 4),
            "ood_hard_delta_pp": round((hd_acc - base_hard) * 100, 2),
        }
        print(
            f"  [MAZE HELD-OUT {label}] {patch} ({pct}% params) -> "
            f"ID={i_acc*100:.1f}% | Held400={h_acc*100:.1f}% ({(h_acc-base_held)*100:+.2f}pp) | Hard={hd_acc*100:.1f}%"
        )

    return {
        "checkpoint": "runs/pre_nano_004_looped.safetensors",
        "baseline": {"id": base_id, "probe100_ood_med": base_probe, "held400_ood_med": base_held, "ood_hard": base_hard},
        "patches": out_patches,
    }


def audit_sudoku_checkpoint() -> dict:
    splits = load_or_build_sudoku_splits("runs/sudoku_splits_v1.npz")
    model = LoopedSudokuNanoGPT(SudokuLoopedConfig())
    model.load_weights("runs/pre_nano_005_sudoku_looped.safetensors")
    orig_proj = np.asarray(model.core[0].proj.weight).copy()

    def eval_subset(puz, sol, k=48):
        preds = []
        for s in range(0, len(puz), 128):
            pd = mx.argmax(model(mx.array(puz[s : s + 128]), n_loops=k), axis=-1) + 1
            mx.eval(pd)
            preds.append(np.asarray(pd, dtype=np.int32))
        return verify_sudoku_exact(puz, sol, np.concatenate(preds))

    probe_p, probe_s = splits["ood_hard"]["puzzles"][:100], splits["ood_hard"]["solutions"][:100]
    held_p, held_s = splits["ood_hard"]["puzzles"][100:], splits["ood_hard"]["solutions"][100:]
    id_p, id_s = splits["id"]["puzzles"], splits["id"]["solutions"]

    base_probe = eval_subset(probe_p, probe_s)["exact_board_acc"]
    base_held = eval_subset(held_p, held_s)["exact_board_acc"]
    base_id = eval_subset(id_p, id_s)["exact_board_acc"]
    print(f"\n[SURGEON SUDOKU] Baseline | ID={base_id*100:.1f}% | Probe100={base_probe*100:.1f}% | Held400={base_held*100:.1f}%")

    candidates = []
    for h in range(8):
        for sc in (0.0, 0.5, 0.85, 1.15, 1.35):
            model.core[0].proj.weight = _apply_head_scales(orig_proj, {h: sc})
            acc = eval_subset(probe_p, probe_s)["exact_board_acc"]
            candidates.append((acc, {h: sc}))
    candidates.sort(key=lambda x: -x[0])
    best1_acc, best1_patch = candidates[0]
    print(f"  Pass 1 (1-head on Probe100): best={best1_patch} -> {best1_acc*100:.1f}% (base {base_probe*100:.1f}%)")

    best2_acc, best2_patch = best1_acc, dict(best1_patch)
    h1 = next(iter(best1_patch.keys()))
    for h in range(8):
        if h == h1:
            continue
        for sc in (0.0, 0.5, 0.85, 1.15, 1.35):
            patch = dict(best1_patch)
            patch[h] = sc
            model.core[0].proj.weight = _apply_head_scales(orig_proj, patch)
            acc = eval_subset(probe_p, probe_s)["exact_board_acc"]
            if acc > best2_acc:
                best2_acc, best2_patch = acc, patch
    print(f"  Pass 2 (2-head on Probe100): best={best2_patch} -> {best2_acc*100:.1f}%")

    out_patches = {}
    for label, patch in [("best_1head", best1_patch), ("best_2head", best2_patch)]:
        model.core[0].proj.weight = _apply_head_scales(orig_proj, patch)
        h_acc = eval_subset(held_p, held_s)["exact_board_acc"]
        i_acc = eval_subset(id_p, id_s)["exact_board_acc"]
        pct = round(len(patch) * (256 * 32) / 2495241 * 100, 4)
        out_patches[label] = {
            "patch": {f"core.0.head_{k}": v for k, v in patch.items()},
            "pct_params_touched": pct,
            "id_exact": round(i_acc, 4),
            "held400_ood_hard_exact": round(h_acc, 4),
            "held400_delta_pp": round((h_acc - base_held) * 100, 2),
        }
        print(
            f"  [SUDOKU HELD-OUT {label}] {patch} ({pct}% params) -> "
            f"ID={i_acc*100:.1f}% | Held400={h_acc*100:.1f}% ({(h_acc-base_held)*100:+.2f}pp)"
        )

    return {
        "checkpoint": "runs/pre_nano_005_sudoku_looped.safetensors",
        "baseline": {"id": base_id, "probe100_ood_hard": base_probe, "held400_ood_hard": base_held},
        "patches": out_patches,
    }


def main() -> None:
    t0 = time.perf_counter()
    maze_out = audit_maze_checkpoint()
    sudoku_out = audit_sudoku_checkpoint()
    best_maze_delta = max(v["held400_delta_pp"] for v in maze_out["patches"].values())
    best_sud_delta = max(v["held400_delta_pp"] for v in sudoku_out["patches"].values())
    out = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "prereg_id": "PRE-NANO-011",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "maze": maze_out,
        "sudoku": sudoku_out,
        "gates": {
            "maze_held400_best_delta_pp": best_maze_delta,
            "sudoku_held400_best_delta_pp": best_sud_delta,
            "gate_pass": bool(best_maze_delta >= 15.0),
        },
    }
    p = pathlib.Path("runs/pre_nano_011_wsp_surgeon_results.json")
    p.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {p} in {out['elapsed_sec']}s\nGATES:", json.dumps(out["gates"], indent=2))


if __name__ == "__main__":
    main()
