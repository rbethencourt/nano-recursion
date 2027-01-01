#!/usr/bin/env python3
"""Generate publication-grade 2-panel Memory-Horizon Dial chart from PRE-NANO-023."""
from __future__ import annotations

import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    d23 = json.loads(pathlib.Path("runs/pre_nano_023_synergy_dial_results.json").read_text())
    dial = d23["experiment_c_memory_horizon_dial"]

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

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=180)
    fig.suptitle(
        "The Memory-Horizon Dial (PRE-NANO-023, Zero Retraining): Fast-Weight Memory Helps In-Horizon, Drags Beyond Training Depth",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Sudoku K_cut (Forward vs Reverse) showing exact inverted-U peak at K_cut=16 (Training Horizon!)
    ax = axes[0]
    kcs = [0, 4, 8, 12, 16, 24, 32, 48, 64]
    fwd_ood = [dial["sudoku_k_cut_fwd"][str(k)]["ood_hard"] * 100 for k in kcs]
    rev_ood = [dial["sudoku_k_cut_rev"][str(k)]["ood_hard"] * 100 for k in kcs]

    ax.axvspan(0, 16, color="#3fb950", alpha=0.10, label="Training horizon (k <= 16)")
    ax.axvline(16, color="#3fb950", ls="--", lw=1.2, alpha=0.7)
    ax.plot(kcs, fwd_ood, "o-", color="#58a6ff", lw=2.3, ms=6.5, label="Forward cutoff: M_k ON for k < K_cut")
    ax.plot(kcs, rev_ood, "s--", color="#f0883e", lw=2.0, ms=5.5, label="Reverse cutoff: M_k ON for k >= K_cut")

    ax.annotate(
        "Peak: 57.2% @ K_cut=16\n(+13.8 pp over v2, 28.6x Flat!)",
        xy=(16, 57.2),
        xytext=(24, 57.8),
        arrowprops=dict(arrowstyle="->", color="#58a6ff", lw=1.3),
        color="#58a6ff",
        fontsize=8.3,
        fontweight="bold",
    )
    ax.annotate(
        "-4.0 pp horizon drag\npast K_cut=16",
        xy=(64, 53.2),
        xytext=(41, 52.3),
        arrowprops=dict(arrowstyle="->", color="#f85149", lw=1.2),
        color="#f85149",
        fontsize=8.2,
    )
    ax.set_title("1. Loop Cutoff Sweep K_cut (Hard 9x9 Sudoku, K=64 D0)", fontsize=10.2, pad=8)
    ax.set_xlabel("Memory Cutoff Loop K_cut")
    ax.set_ylabel("OOD-Hard Exact Board Accuracy (%)")
    ax.set_xticks(kcs)
    ax.set_ylim(51.5, 59.5)
    ax.grid(alpha=0.22, color="#8b949e")
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.88, facecolor="#0d1117", edgecolor="#30363d")

    # Panel 2: Continuous Read-Gain Dial g_mem across BOTH Sudoku AND 2D Rocket MPC (twin y-axes!)
    ax = axes[1]
    gms_s = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    y_sud = [dial["sudoku_g_mem"][f"{g:.2f}"]["ood_hard"] * 100 for g in gms_s]
    gms_r = [0.0, 0.5, 1.0, 1.5, 2.0]
    y_rk = [dial["rocket_g_mem"][f"{g:.2f}"]["ood_hard"] * 100 for g in gms_r]

    l1 = ax.plot(gms_s, y_sud, "o-", color="#d2a8ff", lw=2.3, ms=6.5, label="Sudoku OOD-Hard (K=64, 8/8 monotonic)")
    ax.set_xlabel("Continuous Fast-Weight Read Gain g_mem")
    ax.set_ylabel("Sudoku OOD-Hard Exact Acc (%)", color="#d2a8ff")
    ax.tick_params(axis="y", labelcolor="#d2a8ff")
    ax.set_ylim(50.0, 57.5)
    ax.grid(alpha=0.22, color="#8b949e")

    ax2 = ax.twinx()
    l2 = ax2.plot(gms_r, y_rk, "s--", color="#3fb950", lw=2.2, ms=6.5, label="Rocket MPC OOD-Hard (K=24, 5/5 monotonic)")
    ax2.set_ylabel("Rocket OOD-Hard Safe Landing (%)", color="#3fb950")
    ax2.tick_params(axis="y", labelcolor="#3fb950")
    ax2.set_ylim(91.5, 95.5)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="upper right", fontsize=7.8, framealpha=0.88, facecolor="#0d1117", edgecolor="#30363d")
    ax.set_title("2. Continuous Read-Gain Dial g_mem (Discrete Logic + Continuous Physics)", fontsize=10.2, pad=8)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = pathlib.Path("assets/memory_horizon_dial_chart.png")
    fig.savefig(out, dpi=180)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
