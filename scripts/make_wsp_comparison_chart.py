#!/usr/bin/env python3
"""Generate a clean 3-panel comparison chart for H-NANO-003 (PRE-NANO-006..008)."""
from __future__ import annotations

import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = pathlib.Path("/Users/ryanbethencourt/open-recursion-lab/nano-recursion")
    r6 = json.loads((root / "runs/pre_nano_006_wsp_surgery_results.json").read_text())
    r7 = json.loads((root / "runs/pre_nano_007_dual_lane_results.json").read_text())
    r8 = json.loads((root / "runs/pre_nano_008_wsp_hybrid_results.json").read_text())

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

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=200)
    fig.suptitle(
        "Nano-Recursion v1.2 (H-NANO-003): Weight-Space Programming x Looped modded-nanogpt (All Trained Strictly on L <= 16)",
        fontsize=13.5, fontweight="bold", y=0.98, color="#f8fafc",
    )

    # Panel 1: Clean OOD-Med (L=18..28) Exact Accuracy Progression
    ax = axes[0]
    labels = [
        "21.3M Flat\n(Baseline)",
        "2.5M Dual-Lane\n(PRE-007)",
        "2.5M Pure Muon\n(PRE-004)",
        "2.5M + Head-3=0\n(PRE-006, 0 train!)",
        "2.5M WSP+Muon\nHybrid (PRE-008)",
        "Pure WSP Only\n(Rigid, 0 train)",
    ]
    vals = [
        6.0,
        r7["loop_eval"]["ood_med"]["96"]["exact_maze_acc"] * 100.0,
        r6["baseline_k64"]["ood_med"]["exact"] * 100.0,
        r6["best_ood_med_edit"]["metrics"]["ood_med"]["exact"] * 100.0,
        r8["hybrid_clean"]["ood_med"]["96"]["exact_maze_acc"] * 100.0,
        r8["pure_wsp"]["clean"]["ood_med"]["exact_maze_acc"] * 100.0,
    ]
    colors = ["#64748b", "#f59e0b", "#38bdf8", "#a855f7", "#10b981", "#94a3b8"]
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, vals, color=colors, height=0.62, edgecolor="#0f172a", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 114)
    ax.set_xlabel("Exact Valid Path Accuracy (%)")
    ax.set_title("1. Clean Unseen OOD-Med (L = 18..28)", fontsize=11, fontweight="bold", pad=10, color="#38bdf8")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    for bar, v in zip(bars, vals):
        ax.text(v + 1.8, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=9.5, fontweight="bold")

    # Panel 2: Clean vs 12%-FOG Noisy-Sensor Mazes (Why Hybrid Beats Rigid Pure WSP!)
    ax = axes[1]
    splits = ["ID\n(L <= 16)", "OOD-Med\n(L = 18..28)"]
    wsp_clean = [r8["pure_wsp"]["clean"]["id"]["exact_maze_acc"] * 100, r8["pure_wsp"]["clean"]["ood_med"]["exact_maze_acc"] * 100]
    wsp_fog = [r8["pure_wsp"]["fog_as_wall"]["id"]["exact_maze_acc"] * 100, r8["pure_wsp"]["fog_as_wall"]["ood_med"]["exact_maze_acc"] * 100]
    hyb_clean = [r8["hybrid_clean"]["id"]["96"]["exact_maze_acc"] * 100, r8["hybrid_clean"]["ood_med"]["96"]["exact_maze_acc"] * 100]
    hyb_fog = [r8["hybrid_foggy_12pct"]["id"]["96"]["exact_maze_acc"] * 100, r8["hybrid_foggy_12pct"]["ood_med"]["96"]["exact_maze_acc"] * 100]

    x = np.arange(len(splits))
    w = 0.19
    b1 = ax.bar(x - 1.5 * w, wsp_clean, w, label="Pure WSP (Clean)", color="#64748b", alpha=0.85)
    b2 = ax.bar(x - 0.5 * w, hyb_clean, w, label="Hybrid WSP+Muon (Clean)", color="#38bdf8")
    b3 = ax.bar(x + 0.5 * w, wsp_fog, w, label="Pure WSP (12% FOG)", color="#ef4444")
    b4 = ax.bar(x + 1.5 * w, hyb_fog, w, label="Hybrid WSP+Muon (12% FOG)", color="#10b981")

    for group in (b1, b2, b3, b4):
        for bar in group:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=9.5)
    ax.set_ylim(0, 136)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Exact Valid Path Accuracy (%)")
    ax.set_title("2. Clean vs. 12%-FOG Noisy Sensors", fontsize=11, fontweight="bold", pad=10, color="#10b981")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper center", ncol=2, fontsize=7.6, framealpha=0.9, facecolor="#0f172a", edgecolor="#334155")
    ax.annotate(
        "+44.8 pp\n(7.2x Pure WSP!)",
        xy=(1 + 1.5 * w, hyb_fog[1] + 6),
        xytext=(0.76, 76),
        arrowprops=dict(arrowstyle="->", color="#10b981", lw=1.6),
        fontsize=8.5, fontweight="bold", color="#34d399",
        bbox=dict(boxstyle="round,pad=0.25", fc="#064e3b", ec="#10b981", alpha=0.92),
    )

    # Panel 3: @DeepNeuron's 1,500-Pair Matched 129-Wall Twin Control (wall_auroc = 0.500)
    ax = axes[2]
    tw_splits = ["ID\n(L = 6..16)", "OOD-Med\n(L = 18..28)", "OOD-Hard\n(L = 30..50)"]
    flat_au = [1.000, 0.730, 0.504]
    muon_au = [1.000, 0.776, 0.485]
    surg_au = [0.989, 0.889, 0.512]
    dual_au = [
        r7["matched_129w_twins"]["id"]["primary_auroc"],
        r7["matched_129w_twins"]["ood_med"]["primary_auroc"],
        r7["matched_129w_twins"]["ood_hard"]["primary_auroc"],
    ]
    hyb_au = [
        r8["matched_129w_twins"]["id"]["primary_auroc"],
        r8["matched_129w_twins"]["ood_med"]["primary_auroc"],
        r8["matched_129w_twins"]["ood_hard"]["primary_auroc"],
    ]

    x3 = np.arange(len(tw_splits))
    ax.axhline(0.5, color="#ef4444", linestyle=":", linewidth=1.4, label="Wall-Count / Chance (0.500)")
    ax.plot(x3, flat_au, "o--", color="#94a3b8", lw=2.0, markersize=6, label="21.3M Flat (PRE-004)")
    ax.plot(x3, muon_au, "s-", color="#38bdf8", lw=2.0, markersize=6, label="2.5M Pure Muon (PRE-004)")
    ax.plot(x3, dual_au, "^-", color="#f59e0b", lw=1.8, markersize=6, label="2.5M Dual-Lane (PRE-007)")
    ax.plot(x3, surg_au, "P-", color="#a855f7", lw=2.2, markersize=7, label="2.5M + Head-3=0 (PRE-006)")
    ax.plot(x3, hyb_au, "D-", color="#10b981", lw=2.8, markersize=8, label="2.5M WSP+Muon Hybrid (PRE-008)")

    for i, v in enumerate(hyb_au):
        ax.text(i, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#34d399")

    ax.set_xticks(x3)
    ax.set_xticklabels(tw_splits, fontsize=9.5)
    ax.set_ylim(0.42, 1.09)
    ax.set_ylabel("Primary Abstention AUROC (0.5 = chance)")
    ax.set_title("3. Matched 129-Wall Twins (1,500 Pairs)", fontsize=11, fontweight="bold", pad=10, color="#a855f7")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.88, facecolor="#0f172a", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    out = root / "assets/wsp_hybrid_chart.png"
    fig.savefig(out, dpi=200, facecolor=fig.get_facecolor())
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
