#!/usr/bin/env python3
"""Generate 3-panel publication chart for PRE-NANO-018 (Neural-MRV Tree-of-Loops on 2.72M Sudoku + PARALLAX)."""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    d = json.loads(pathlib.Path("runs/pre_nano_018_neural_mrv_tree_results.json").read_text())
    depths = [0, 1, 2, 3]
    x = np.arange(len(depths))

    full_acc = [d["ood_hard_500_by_depth"][str(k)]["exact_acc"] * 100 for k in depths]
    unres_acc = [d["unres_218_by_depth"][str(k)]["unres_solve_rate"] * 100 for k in depths]
    unres_win = [d["unres_218_by_depth"][str(k)]["unres_218"]["win_rate"] * 100 for k in depths]
    unres_au = [d["unres_218_by_depth"][str(k)]["unres_218"]["auroc"] * 100 for k in depths]
    bs_win = [d["unres_218_by_depth"][str(k)]["both_stalled_base"]["win_rate"] * 100 for k in depths]
    br_sol = [d["unres_218_by_depth"][str(k)]["avg_branches_sol"] for k in depths]
    br_imp = [d["unres_218_by_depth"][str(k)]["avg_branches_imp"] for k in depths]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=180)
    fig.patch.set_facecolor("#0b0f17")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.grid(True, alpha=0.18, linestyle="--")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # Panel 1: Exact Solve Scaling (OOD-Hard 500 & UNRES 218 vs Flat 2.0%)
    ax = axes[0]
    ax.plot(x, unres_acc, "o-", color="#38bdf8", lw=2.6, ms=7, label="UNRES(218) Solvable Twins")
    ax.plot(x, full_acc, "s-", color="#34d399", lw=2.6, ms=7, label="Full OOD-Hard(500) 22-28 Clues")
    ax.axhline(2.0, color="#f87171", ls="--", lw=1.8, label="21.24M Flat Baseline (2.0%)")
    for i in range(len(depths)):
        ax.annotate(f"{unres_acc[i]:.1f}%", (x[i], unres_acc[i]), textcoords="offset points", xytext=(0, 8), ha="center", color="#38bdf8", fontsize=8.5, fontweight="bold")
        ax.annotate(f"{full_acc[i]:.1f}%", (x[i], full_acc[i]), textcoords="offset points", xytext=(0, -14), ha="center", color="#34d399", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["D0\n(1 pass)", "D1\n(2 br)", "D2\n(4 br)", "D3\n(8 br)"])
    ax.set_ylim(0, 108)
    ax.set_ylabel("Exact Valid Solution (%)")
    ax.set_title("1. 2.72M Neural-MRV Solve Scaling\n(0 Sudoku Rules, 0 Retraining -> 41.9x Flat!)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.85)

    # Panel 2: PARALLAX Unresolved(218) & BOTH_STALLED Win Rate / AUROC
    ax = axes[1]
    ax.plot(x, unres_win, "o-", color="#a78bfa", lw=2.6, ms=7, label="UNRES(218) Pairwise Win (%)")
    ax.plot(x, bs_win, "D-", color="#fbbf24", lw=2.6, ms=7, label="BOTH_STALLED (n=84) Win (%)")
    ax.plot(x, unres_au, "^--", color="#f472b6", lw=2.0, ms=6, label="UNRES(218) AUROC (x100)")
    ax.axhline(50.0, color="#64748b", ls=":", lw=1.4, label="Chance (50%)")
    for i in range(len(depths)):
        ax.annotate(f"{unres_win[i]:.1f}%", (x[i], unres_win[i]), textcoords="offset points", xytext=(0, 8), ha="center", color="#a78bfa", fontsize=8.5, fontweight="bold")
        dy = -14 if i != 3 else -15
        ax.annotate(f"{bs_win[i]:.1f}%", (x[i], bs_win[i]), textcoords="offset points", xytext=(0, dy), ha="center", color="#fbbf24", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["D0", "D1", "D2", "D3"])
    ax.set_ylim(25, 112)
    ax.set_ylabel("Accuracy / AUROC (%)")
    ax.set_title("2. Matched-Clue PARALLAX (clue AUROC=0.50)\nBOTH_STALLED: 36.9% -> 89.3% (+52.4 pp!)", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.85)

    # Panel 3: Emergent Adaptive Compute Burn (Solvable vs Impossible)
    ax = axes[2]
    w = 0.34
    b1 = ax.bar(x - w / 2, br_sol, width=w, color="#34d399", label="Solvable Twins (Halts Early)")
    b2 = ax.bar(x + w / 2, br_imp, width=w, color="#f87171", label="Impossible Twins (Keeps Branching)")
    for rect in b1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}", (rect.get_x() + rect.get_width() / 2, h), textcoords="offset points", xytext=(0, 4), ha="center", color="#34d399", fontsize=8.5, fontweight="bold")
    for rect in b2:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}", (rect.get_x() + rect.get_width() / 2, h), textcoords="offset points", xytext=(0, 4), ha="center", color="#f87171", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["D0", "D1", "D2", "D3"])
    ax.set_ylim(0, 17.5)
    ax.set_ylabel("Mean Branches Evaluated per Board")
    ax.set_title("3. Emergent Adaptive Compute Divergence\nImpossible Twins Burn 2.80x More Branches!", fontsize=10.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.85)

    fig.suptitle("PRE-NANO-018: Frozen 2.72M Looped Sudoku v2 + Neural-MRV Adaptive Tree-of-Loops (Zero Rules, Zero Retraining)", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = pathlib.Path("assets/sudoku_tree_parallax_chart.png")
    plt.savefig(out, dpi=180, facecolor=fig.get_facecolor())
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
