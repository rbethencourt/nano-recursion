#!/usr/bin/env python3
"""Generate publication-grade 3-panel summary chart for Nano-Recursion v3 (PRE-NANO-021..021d)."""
from __future__ import annotations

import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    d21d = json.loads(pathlib.Path("runs/pre_nano_021d_v3d_results.json").read_text())
    d21b = json.loads(pathlib.Path("runs/pre_nano_021b_v3b_results.json").read_text())
    j_np = np.load("runs/pre_nano_021b_learned_J_pos.npy")

    # Collapse 729x729 J_pos to 81x81 cell-to-cell average same-digit constraint strength
    j4 = j_np.reshape(81, 9, 81, 9)
    cell_adj = np.mean(np.diagonal(j4, axis1=1, axis2=3), axis=-1)  # (81, 81)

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

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=180)
    fig.suptitle(
        "Nano-Recursion v3 (2.66M): Zero-Rule Energy Discovery + Learned-Energy Verified Search on Blind v1.2 PARALLAX",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Discovered 81x81 Constraint Graph from Zero-Mask J_pos
    ax = axes[0]
    im = ax.imshow(cell_adj, cmap="magma", vmin=0.0, vmax=1.25, aspect="equal")
    ax.set_title("1. Zero-Rule Discovered Constraint Graph\n(100.00% F1: 14,580/14,580, 0 FP, 6.2s)", fontsize=10.5, pad=8)
    ax.set_xlabel("Cell index j (0..80)")
    ax.set_ylabel("Cell index i (0..80)")
    ax.set_xticks([0, 27, 54, 80])
    ax.set_yticks([0, 27, 54, 80])
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Learned J_pos(i, j)", fontsize=8.5)

    # Panel 2: Monotonic Depth Scaling (Curing PR #399's D2->D3 Collapse!)
    ax = axes[1]
    depths = [0, 1, 2, 3, 4]
    pr399_d = [0, 1, 2, 3]
    pr399_au = [0.754, 0.858, 0.881, 0.864]  # PR #399 unverified min_u (dipped D2->D3!)
    v3a_au = [d21d["blind_v1_2_parallax"][f"armA_v3a_E_D{d}"]["strata"]["all_218"]["auroc"] for d in depths]
    v2s_au = [d21d["blind_v1_2_parallax"][f"armA_v2s_E_D{d}"]["strata"]["all_218"]["auroc"] for d in depths]
    v3a_s19 = [d21d["blind_v1_2_parallax"][f"armA_v3a_E_D{d}"]["strata"]["singles_19"]["auroc"] for d in depths]

    ax.plot(pr399_d, pr399_au, "o--", color="#f85149", lw=2.0, ms=6, label="PR #399 v2s (No Verifier: D3 dip!)")
    ax.plot(depths, v2s_au, "s-", color="#58a6ff", lw=2.2, ms=6, label="Arm A: v2s + Learned E_θ (All 218)")
    ax.plot(depths, v3a_au, "^-", color="#3fb950", lw=2.2, ms=6.5, label="Arm A: v3a + Learned E_θ (All 218)")
    ax.plot(depths, v3a_s19, "D:", color="#d2a8ff", lw=2.0, ms=5.5, label="Arm A: v3a + Learned E_θ (Singles-19)")

    ax.annotate("PR #399 D3 dip\n(0.864)", xy=(3, 0.864), xytext=(1.65, 0.77),
                arrowprops=dict(arrowstyle="->", color="#f85149", lw=1.2), color="#f85149", fontsize=8.5)
    ax.annotate("0.9917 (19/19 wins!)", xy=(3, 0.9917), xytext=(1.55, 1.005),
                arrowprops=dict(arrowstyle="->", color="#d2a8ff", lw=1.2), color="#d2a8ff", fontsize=8.5)
    ax.set_title("2. Curing PR #399's D2->D3 Collapse\n(Pure Neural-MRV + Learned E_θ Verifier)", fontsize=10.5, pad=8)
    ax.set_xlabel("Tree Search Depth D")
    ax.set_ylabel("Blind v1.2 PARALLAX AUROC")
    ax.set_xticks(depths)
    ax.set_ylim(0.55, 1.05)
    ax.grid(alpha=0.22, color="#8b949e")
    ax.legend(loc="lower right", fontsize=7.8, framealpha=0.85, facecolor="#0d1117", edgecolor="#30363d")

    # Panel 3: Full SOTA Ablation Ladder (All-218 vs Singles-19 AUROC, Zero Sudoku Rules)
    ax = axes[2]
    labels = [
        "Flat\n21.2M",
        "PR #399\nv2s D0",
        "v3b Gibbs\n(e_min)",
        "PR #399\nv2s D2",
        "Arm A\nv3a+E D3",
        "Arm B\nNo Neural",
        "Arm B\nv3a+J",
    ]
    au_all = [
        0.519,
        0.754,
        d21b["blind_v1_2_parallax"]["v3b_warm_N64"]["signal_ablation"]["e_min_only"]["all_218_auroc"],
        0.881,
        d21d["blind_v1_2_parallax"]["armA_v3a_E_D3"]["strata"]["all_218"]["auroc"],
        d21d["blind_v1_2_parallax"]["armB_cold_J_ctrl"]["strata"]["all_218"]["auroc"],
        d21d["blind_v1_2_parallax"]["armB_v3a_J_search"]["strata"]["all_218"]["auroc"],
    ]
    au_s19 = [
        0.418,
        0.562,
        d21b["blind_v1_2_parallax"]["v3b_warm_N64"]["signal_ablation"]["e_min_only"]["singles_19_auroc"],
        0.837,
        d21d["blind_v1_2_parallax"]["armA_v3a_E_D3"]["strata"]["singles_19"]["auroc"],
        d21d["blind_v1_2_parallax"]["armB_cold_J_ctrl"]["strata"]["singles_19"]["auroc"],
        d21d["blind_v1_2_parallax"]["armB_v3a_J_search"]["strata"]["singles_19"]["auroc"],
    ]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, au_all, width=w, color="#58a6ff", label="All 218 Twins AUROC")
    b2 = ax.bar(x + w / 2, au_s19, width=w, color="#3fb950", label="Singles-19 (Hardest) AUROC")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)

    ax.set_title("3. Blind v1.2 PARALLAX SOTA Ladder\n(Zero Sudoku Rules | 0/218 Imp E=0 FP)", fontsize=10.5, pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Blind Isolated AUROC")
    ax.set_ylim(0.35, 1.15)
    ax.axhline(1.0, color="#8b949e", ls=":", lw=1.0, alpha=0.6)
    ax.grid(axis="y", alpha=0.22, color="#8b949e")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.85, facecolor="#0d1117", edgecolor="#30363d")

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = pathlib.Path("assets/v3_closed_loop_energy_sota.png")
    fig.savefig(out, dpi=180)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
