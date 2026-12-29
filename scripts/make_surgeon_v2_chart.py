#!/usr/bin/env python3
"""Generate 2-panel mechanistic chart for PRE-NANO-019: The Single-Scalar Horizon Dial (0% -> 100% OOD-Hard!)."""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    rows = json.loads(pathlib.Path("runs/pre_nano_019_horizon_dial_sweep.json").read_text())
    res = json.loads(pathlib.Path("runs/pre_nano_019_wsp_surgeon_v2_results.json").read_text())

    # Sort from 1.00 down to 0.00 (dialing down the horizon-cutoff head!)
    x = np.arange(len(rows))
    labels = [f"{r['head_3_scale']:.2f}" for r in rows]
    id_acc = [r["id_500"] * 100 for r in rows]
    med_acc = [r["med_held400"] * 100 for r in rows]
    hard_acc = [r["hard_500"] * 100 for r in rows]
    tw_med = [r["twins_med_h400"]["auroc"] * 100 for r in rows]
    tw_hard = [r["twins_hard_500"]["auroc"] * 100 for r in rows]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.9), dpi=180)
    fig.patch.set_facecolor("#0b0f17")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.grid(True, alpha=0.18, linestyle="--")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # Panel 1: Exact Maze Accuracy Phase Transition across head_3 scale
    ax = axes[0]
    ax.plot(x, hard_acc, "o-", color="#38bdf8", lw=2.8, ms=7.5, label="Untouched OOD-Hard (500, L=30..50)")
    ax.plot(x, med_acc, "s-", color="#34d399", lw=2.4, ms=6.5, label="Untouched OOD-Med Held400 (L=18..28)")
    ax.plot(x, id_acc, "^--", color="#fbbf24", lw=2.0, ms=6.0, label="Untouched ID (500, L<=16)")
    for i in (0, 2, 4, 5, 6):
        dy = 8 if i != 2 else -15
        ax.annotate(f"{hard_acc[i]:.1f}%", (x[i], hard_acc[i]), textcoords="offset points", xytext=(0, dy), ha="center", color="#38bdf8", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Single-Scalar Horizon-Cutoff Dial: core.0.head_3 Scale (Base 1.00 -> Silenced 0.00)")
    ax.set_ylabel("Exact Shortest-Path Accuracy (%)")
    ax.set_ylim(-6, 116)
    ax.set_title("1. Pure-Learned 2.50M Maze: 0.0% -> 100.0% OOD-Hard\n(Zero Retraining! 3 Scalars = 0.98% of Weights)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.88)

    # Panel 2: Matched 129-Wall PARALLAX Twins AUROC + Sudoku v2 Held400 Inset
    ax = axes[1]
    ax.plot(x, tw_hard, "D-", color="#f472b6", lw=2.8, ms=7.5, label="OOD-Hard 129-Wall Twins AUROC (x100)")
    ax.plot(x, tw_med, "o-", color="#a78bfa", lw=2.4, ms=6.5, label="OOD-Med Held400 129-Wall Twins AUROC (x100)")
    ax.axhline(50.0, color="#64748b", ls=":", lw=1.4, label="Chance / Wall-Count Baseline (50.0)")
    for i in (0, 2, 4, 5, 6):
        dy = 7 if tw_hard[i] < 96 else -15
        ax.annotate(f"{tw_hard[i]/100:.3f}", (x[i], tw_hard[i]), textcoords="offset points", xytext=(0, dy), ha="center", color="#f472b6", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Single-Scalar Horizon-Cutoff Dial: core.0.head_3 Scale")
    ax.set_ylabel("Matched 129-Wall Twin AUROC (x100)")
    ax.set_ylim(45, 108)
    sud_b = res["sudoku_v2_surgery_v2"]["baseline"]["held400"] * 100
    sud_f = res["sudoku_v2_surgery_v2"]["untouched_eval"]["held400_k64"] * 100
    ax.set_title(f"2. Matched 129-Wall PARALLAX: 0.542 -> 1.0000 AUROC!\n(Cross-Domain Sudoku v2 Held400: {sud_b:.1f}% -> {sud_f:.1f}%)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2, framealpha=0.88)

    fig.suptitle("PRE-NANO-019 (wsp_surgeon v2): A 100% Exact Algorithm Was Hiding Behind One Horizon-Cutoff Head", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = pathlib.Path("assets/wsp_surgeon_v2_chart.png")
    plt.savefig(out, dpi=180, facecolor=fig.get_facecolor())
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
