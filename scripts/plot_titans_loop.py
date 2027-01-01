#!/usr/bin/env python3
"""Generate 2-panel chart for PRE-NANO-022 (Titans-Loop Rocket MPC + Sudoku Causal Ablation)."""
from __future__ import annotations

import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    d22 = json.loads(pathlib.Path("runs/pre_nano_022_titans_loop_results.json").read_text())
    d20d = json.loads(pathlib.Path("runs/pre_nano_020d_dim_inv_rocket_results.json").read_text())

    plt.rcParams.update({
        "figure.facecolor": "#0d1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#e6edf3",
        "xtick.color": "#c9d1d9",
        "ytick.color": "#c9d1d9",
        "text.color": "#e6edf3",
        "font.size": 9.5,
    })

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=180)
    fig.suptitle(
        "PRE-NANO-022 (Titans-Loop): Training-Time Fast-Weight Scaffold Cures Rocket Dip & Lifts Sudoku D0 (+12.6 pp)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: 2D Rocket MPC OOD-Hard (T=28) K=1..24 — 020d vs Titans-Loop
    ax = axes[0]
    ks = [1, 2, 4, 8, 12, 16, 24]
    r020 = [d20d["rec_eval"]["ood_hard"][str(k)]["safe_landing_rate"] * 100 for k in ks]
    rtit = [d22["rocket"]["loop_eval"]["ood_hard"][str(k)]["safe_landing_rate"] * 100 for k in ks]
    rmed = [d22["rocket"]["loop_eval"]["ood_med"][str(k)]["safe_landing_rate"] * 100 for k in ks]
    off_k16 = d22["rocket"]["causal_ablation_k16"]["ood_hard"]["mem_off"] * 100

    ax.plot(ks, r020, "o--", color="#f85149", lw=2.0, ms=6, label="PR #401 020d OOD-Hard (K=2 peak -> K=24 dip: 89.8%)")
    ax.plot(ks, rtit, "^-", color="#3fb950", lw=2.3, ms=6.5, label="Titans-Loop OOD-Hard (Monotonic K=1..16 -> 93.8%)")
    ax.plot(ks, rmed, "s:", color="#58a6ff", lw=1.9, ms=5.5, label="Titans-Loop OOD-Med (99.5% peak @K=12)")
    ax.scatter([16], [off_k16], color="#d2a8ff", s=95, zorder=6, marker="*", label=f"Causal M_k=0 Ablation @K=16 ({off_k16:.1f}%)")
    ax.axhline(0.75, color="#8b949e", ls="-.", lw=1.2, alpha=0.8, label="Flat 21.29M OOD-Hard (0.8%)")

    ax.set_title("1. Continuous 2D Rocket MPC (T=28 OOD-Hard)\nCuring the K=2 -> K=24 Settling Dip (1.0000 PARALLAX)", fontsize=10.2, pad=8)
    ax.set_xlabel("Test-Time Loop Depth K")
    ax.set_ylabel("Exact Soft-Landing Rate (%)")
    ax.set_xticks(ks)
    ax.set_ylim(-3, 107)
    ax.grid(alpha=0.22, color="#8b949e")
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.88, facecolor="#0d1117", edgecolor="#30363d")

    # Panel 2: Hard 9x9 Sudoku Single-Pass D0 (Zero Search!) + Causal Ablation + Blind v1.2 Surprise
    ax = axes[1]
    bars_lbl = [
        "Flat\n21.2M",
        "v2 Loop\n2.72M",
        "v3a Energy\n2.66M",
        "Titans ON\n2.85M",
        "Titans M=0\n(Causal Abl.)",
    ]
    ood_vals = [2.0, 43.4, 46.0, 53.2, 56.0]
    colors = ["#8b949e", "#58a6ff", "#79c0ff", "#3fb950", "#d2a8ff"]
    x = np.arange(len(bars_lbl))
    bs = ax.bar(x, ood_vals, width=0.56, color=colors, edgecolor="#30363d")
    for b in bs:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")

    ax.annotate(
        "+12.6 pp vs v2!\n(Scaffold effect;\nM=0 cuts K=64 drag)",
        xy=(4, 59.2),
        xytext=(3.05, 70.0),
        arrowprops=dict(arrowstyle="->", color="#d2a8ff", lw=1.3),
        color="#d2a8ff",
        fontsize=8.2,
    )
    ax.text(
        0.02, 0.96,
        "Blind v1.2 Single-Pass D0 (Zero Search):\n"
        "• dh_last: 84.4% wins / 0.8258 AUROC\n"
        "• Surprise ||v-kM||: 81.2% / 0.7834 (6/7 H7)",
        transform=ax.transAxes,
        va="top", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#0d1117", edgecolor="#30363d", alpha=0.92),
    )
    ax.set_title("2. Hard 9x9 Sudoku Single-Pass D0 (OOD-Hard 500)\nCausal Ablation Exposes Training-Scaffold vs Horizon-Drag", fontsize=10.2, pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(bars_lbl, fontsize=8.5)
    ax.set_ylabel("Exact Board Accuracy (%) — Single Pass D0")
    ax.set_ylim(0, 84)
    ax.grid(axis="y", alpha=0.22, color="#8b949e")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = pathlib.Path("assets/titans_loop_ablation_chart.png")
    fig.savefig(out, dpi=180)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
