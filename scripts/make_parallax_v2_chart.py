#!/usr/bin/env python3
"""Render Nano-Recursion v2.0 x PARALLAX (PRE-NANO-013) 3-panel collaboration chart."""
from __future__ import annotations

import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = pathlib.Path("/Users/ryanbethencourt/open-recursion-lab/nano-recursion")
    d = json.loads((root / "runs/pre_nano_013_parallax_sudoku_v2_results.json").read_text())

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
        "Nano-Recursion v2.0 x PARALLAX (PRE-NANO-013): Matched-Position Control on 218 Unresolved Hard Sudokus (clue_auroc = 0.500)",
        fontsize=12.8, fontweight="bold", y=0.98, color="#f8fafc",
    )

    ks = [8, 16, 24, 32, 48, 64]
    m_flat = d["models"]["flat_21m"]["1"]
    m_v1 = d["models"]["looped_v1_2.5m"]
    m_v2 = d["models"]["looped_v2_arloop_2.7m"]
    m_v2s = d["models"]["looped_v2_surg_h7x1.3"]

    # Panel 1: Pairwise Win Rate on the exact 218 Unresolved Hard Cases across K
    ax = axes[0]
    ax.axhline(50.0, color="#ef4444", linestyle=":", lw=1.4, label="Chance (50.0%)")
    ax.axhline(m_flat["by_propagation_depth"]["unresolved_stalled"]["primary_win_rate"] * 100,
               color="#94a3b8", linestyle="--", lw=2.0, label=f"21.2M Flat (K=1: {m_flat['by_propagation_depth']['unresolved_stalled']['primary_win_rate']*100:.1f}%)")
    v1_u = [m_v1[str(k)]["by_propagation_depth"]["unresolved_stalled"]["primary_win_rate"] * 100 for k in ks]
    v2_u = [m_v2[str(k)]["by_propagation_depth"]["unresolved_stalled"]["primary_win_rate"] * 100 for k in ks]
    v2s_u = [m_v2s[str(k)]["by_propagation_depth"]["unresolved_stalled"]["primary_win_rate"] * 100 for k in ks]
    ax.plot(ks, v1_u, "s-", color="#38bdf8", lw=2.2, markersize=6, label="2.5M Looped v1 (75.2%)")
    ax.plot(ks, v2_u, "^-", color="#a855f7", lw=2.2, markersize=7, label="2.7M Looped v2 ARLoop+ANVIL (80.3%)")
    ax.plot(ks, v2s_u, "o-", color="#10b981", lw=2.8, markersize=7, label="2.7M v2 + 1-Head Surg (80.7%!)")
    for k, v in zip([8, 24, 64], [v2s_u[0], v2s_u[2], v2s_u[-1]]):
        ax.text(k, v + 1.8, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold", color="#34d399")
    ax.set_xticks(ks)
    ax.set_ylim(45, 90)
    ax.set_xlabel("Test-Time Loops (K)")
    ax.set_ylabel("Pairwise Win Rate: P(unc_imp > unc_sol) (%)")
    ax.set_title("1. 218 Unresolved Hard Cases (Zero Local Cues)", fontsize=10.8, fontweight="bold", pad=10, color="#10b981")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.9, facecolor="#0f172a", edgecolor="#334155")

    # Panel 2: Breakdown by Naked-Single Propagation Depth at K=64
    ax = axes[1]
    bkeys = ["round_0", "round_1_2", "round_3_plus", "unresolved_stalled"]
    blabels = ["Round 0\n(n=127)", "Rounds 1-2\n(n=66)", "Rounds 3+\n(n=89)", "Unresolved\n(n=218)"]
    f_vals = [m_flat["by_propagation_depth"][b]["primary_win_rate"] * 100 for b in bkeys]
    v1_vals = [m_v1["64"]["by_propagation_depth"][b]["primary_win_rate"] * 100 for b in bkeys]
    v2s_vals = [m_v2s["64"]["by_propagation_depth"][b]["primary_win_rate"] * 100 for b in bkeys]
    x = np.arange(len(bkeys))
    w = 0.26
    ax.axhline(50.0, color="#ef4444", linestyle=":", lw=1.2)
    b1 = ax.bar(x - w, f_vals, w, label="21.2M Flat (K=1)", color="#64748b")
    b2 = ax.bar(x, v1_vals, w, label="2.5M Looped v1 (K=64)", color="#38bdf8")
    b3 = ax.bar(x + w, v2s_vals, w, label="2.7M v2 + Surg (K=64)", color="#10b981")
    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(blabels, fontsize=8.8)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Pairwise Win Rate (%)")
    ax.set_title("2. Win Rate by Propagation Depth (K=64)", fontsize=10.8, fontweight="bold", pad=10, color="#38bdf8")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper center", ncol=2, fontsize=7.5, framealpha=0.92, facecolor="#0f172a", edgecolor="#334155")

    # Panel 3: The Killer Question — Solvable Solved vs BOTH_STALLED inside the 218 Unresolved Cases!
    ax = axes[2]
    mlabs = ["21.2M Flat\n(10 solved)", "2.5M v1\n(89 solved)", "2.7M v2\n(124 solved)", "2.7M v2+Surg\n(132 solved!)"]
    src_models = [m_flat, m_v1["64"], m_v2["64"], m_v2s["64"]]
    sol_w = [m["unresolved_split_by_model_solve"]["solvable_solved"]["primary_win_rate"] * 100 for m in src_models]
    st_w = [m["unresolved_split_by_model_solve"]["both_stalled"]["primary_win_rate"] * 100 for m in src_models]
    x3 = np.arange(len(mlabs))
    w3 = 0.34
    ax.axhline(50.0, color="#ef4444", linestyle=":", lw=1.4, label="Chance (50.0%)")
    bs1 = ax.bar(x3 - w3 / 2, sol_w, w3, label="Solvable Twin Solved", color="#10b981")
    bs2 = ax.bar(x3 + w3 / 2, st_w, w3, label="BOTH STALLED (Unsolved)", color="#f59e0b")
    for grp in (bs1, bs2):
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=8.0, fontweight="bold")
    ax.set_xticks(x3)
    ax.set_xticklabels(mlabs, fontsize=8.4)
    ax.set_ylim(0, 126)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Pairwise Win Rate (%)")
    ax.set_title("3. Solved vs. BOTH_STALLED (Inside 218 Unres.)", fontsize=10.8, fontweight="bold", pad=10, color="#f59e0b")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper center", ncol=2, fontsize=7.5, framealpha=0.92, facecolor="#0f172a", edgecolor="#334155")

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    out = root / "assets/parallax_v2_chart.png"
    fig.savefig(out, dpi=200, facecolor=fig.get_facecolor())
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
