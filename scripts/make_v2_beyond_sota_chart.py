#!/usr/bin/env python3
"""Render Nano-Recursion v2.0 (H-NANO-004) 3-panel Beyond-SOTA milestone chart."""
from __future__ import annotations

import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = pathlib.Path("/Users/ryanbethencourt/open-recursion-lab/nano-recursion")
    r9 = json.loads((root / "runs/pre_nano_009_arloop_v2_results.json").read_text())
    r10 = json.loads((root / "runs/pre_nano_010_gated_wsp_arloop_results.json").read_text())
    r11 = json.loads((root / "runs/pre_nano_011_wsp_surgeon_results.json").read_text())

    plt.rcParams.update({
        "figure.facecolor": "#0b1120",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#f8fafc",
        "xtick.color": "#cbd5e1",
        "ytick.color": "#cbd5e1",
        "grid.color": "#1e293b",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10,
    })

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.4), dpi=200)
    fig.suptitle(
        "Nano-Recursion v2.0 (H-NANO-004): Beyond-SOTA Looped modded-nanogpt (ARLoop + MUDD + ANVIL + WSP Surgery & Hybrid)",
        fontsize=13.2, fontweight="bold", y=0.98, color="#f8fafc",
    )

    # Panel 1: Hard 9x9 Sudoku OOD-Hard (22-28 clues, PURE LEARNED, zero WSP!)
    ax = axes[0]
    ks = [8, 16, 32, 48, 64]
    v1_curve = [0.6, 20.4, 30.2, 31.8, 31.6]  # PRE-NANO-005
    v2_curve = [r9["sudoku"]["loop_eval"]["ood_hard"][str(k)]["exact_board_acc"] * 100.0 for k in ks]
    ax.axhline(2.0, color="#94a3b8", linestyle="--", lw=2.0, label="21.2M Flat Baseline (2.0%)")
    ax.plot(ks, v1_curve, "s-", color="#38bdf8", lw=2.2, markersize=7, label="2.5M Looped v1 (PRE-005: 31.8%)")
    ax.plot(ks, v2_curve, "o-", color="#10b981", lw=2.8, markersize=8, label="2.7M Looped v2 ARLoop+ANVIL (43.4%)")
    ax.scatter([64], [46.0], color="#f59e0b", s=130, zorder=6, marker="*", label="v2 + 1-Head Surgery (Held400: 46.0%!)")
    for k, v in zip(ks, v2_curve):
        dy = -3.8 if k == 64 else 1.8
        ax.text(k, v + dy, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#34d399")
    ax.annotate("46.0%\n(+3.5 pp, 0 train!)", xy=(64, 46.0), xytext=(42, 49.5),
                arrowprops=dict(arrowstyle="->", color="#f59e0b", lw=1.5),
                fontsize=8.3, fontweight="bold", color="#fbbf24")
    ax.set_xticks(ks)
    ax.set_ylim(0, 56)
    ax.set_xlabel("Test-Time Recursion Loops (K)")
    ax.set_ylabel("Exact Valid Board Accuracy (%)")
    ax.set_title("1. Hard 9x9 Sudoku OOD-Hard (22-28 Clues)", fontsize=11, fontweight="bold", pad=10, color="#10b981")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.9, facecolor="#0f172a", edgecolor="#334155")

    # Panel 2: 15x15 Maze OOD-Med (L=18..28) & OOD-Hard (L=30..50) Breakthrough!
    ax = axes[1]
    models = [
        "21.3M\nFlat",
        "2.5M v1\nPure Muon",
        "2.7M v2\nARLoop+ANVIL",
        "2.5M v1 +\n2-Head Surg\n(0 train!)",
        "2.7M v2\nGated WSP\nHybrid",
    ]
    med_vals = [
        6.0,
        60.0,
        r9["maze"]["best_ood_med"] * 100.0,
        97.6,  # K=96 verified PRE-NANO-011 {head_3=0, head_0=0}
        r10["clean_eval"]["ood_med"]["96"]["exact_maze_acc"] * 100.0,
    ]
    hard_vals = [
        0.0,
        0.0,
        0.0,
        74.6,  # K=64..128 verified PRE-NANO-011 {head_3=0, head_0=0}
        r10["clean_eval"]["ood_hard"]["96"]["exact_maze_acc"] * 100.0,
    ]
    x = np.arange(len(models))
    w = 0.36
    b1 = ax.bar(x - w / 2, med_vals, w, label="OOD-Med (L=18..28)", color="#38bdf8")
    b2 = ax.bar(x + w / 2, hard_vals, w, label="OOD-Hard (L=30..50)", color="#a855f7")
    for group in (b1, b2):
        for bar in group:
            h = bar.get_height()
            lbl = "100%" if h >= 99.95 else f"{h:.1f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, lbl, ha="center", fontsize=7.9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.3)
    ax.set_ylim(0, 122)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Exact Valid Path Accuracy (%)")
    ax.set_title("2. Maze OOD-Med & OOD-Hard (Trained L <= 16)", fontsize=11, fontweight="bold", pad=10, color="#38bdf8")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8.2, framealpha=0.9, facecolor="#0f172a", edgecolor="#334155")

    # Panel 3: Matched 129-Wall Twins (1,500 Pairs, wall_auroc=0.500) + 12%-FOG Robustness
    ax = axes[2]
    tw_splits = ["ID\n(L=6..16)", "OOD-Med\n(L=18..28)", "OOD-Hard\n(L=30..50)"]
    x3 = np.arange(len(tw_splits))
    ax.axhline(0.5, color="#ef4444", linestyle=":", lw=1.4, label="Wall-Count / Chance (0.500)")
    ax.plot(x3, [1.000, 0.776, 0.485], "s--", color="#64748b", lw=2.0, markersize=6, label="2.5M v1 Pure Muon")
    ax.plot(x3, [1.000, 0.816, 0.511], "^-", color="#38bdf8", lw=2.0, markersize=6, label="2.7M v2 ARLoop+ANVIL")
    ax.plot(x3, [0.984, 0.986, 0.871], "P-", color="#a855f7", lw=2.5, markersize=8, label="2.5M v1 + 2-Head Surg (0 train!)")
    ax.plot(x3, [1.000, 1.000, 1.000], "D-", color="#10b981", lw=2.8, markersize=8, label="2.7M v2 Gated WSP (1500/1500!)")

    for i, (vs, vh) in enumerate(zip([0.984, 0.986, 0.871], [1.000, 1.000, 1.000])):
        ax.text(i, vh + 0.022, f"{vh:.3f}", ha="center", fontsize=8.5, fontweight="bold", color="#34d399")
        if i == 2:
            ax.text(i, vs - 0.048, f"{vs:.3f}", ha="center", fontsize=8.5, fontweight="bold", color="#c084fc")

    ax.set_xticks(x3)
    ax.set_xticklabels(tw_splits, fontsize=9.2)
    ax.set_ylim(0.42, 1.09)
    ax.set_ylabel("Primary Abstention AUROC (0.5 = chance)")
    ax.set_title("3. Matched 129-Wall Twins (1,500 Pairs)", fontsize=11, fontweight="bold", pad=10, color="#a855f7")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left", fontsize=7.6, framealpha=0.9, facecolor="#0f172a", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    out = root / "assets/v2_beyond_sota_chart.png"
    fig.savefig(out, dpi=200, facecolor=fig.get_facecolor())
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
