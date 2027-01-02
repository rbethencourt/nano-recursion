#!/usr/bin/env python3
"""Render two museum-grade, ultra-clean 300-DPI Hero Figures for the 2-page Machine Hermeneutics paper."""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIGS = ROOT / "paper3" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "font.size": 9.0,
})

t1 = json.loads((ROOT / "runs" / "pre_nano_030_track1_jepa_dirac_sudoku.json").read_text())
t1b = json.loads((ROOT / "runs" / "pre_nano_030_track1b_unique_jepa.json").read_text())
t1b_deep = json.loads((ROOT / "runs" / "pre_nano_030_track1b_deep_loop.json").read_text())
t1c = json.loads((ROOT / "runs" / "pre_nano_030_track1c_lowdata_and_3seed.json").read_text())


def render_hero1_concept_diagram() -> None:
    """Hero Figure 1: Visual explainer of Machine Hermeneutics (The 3 Pillars in One Glance)."""
    fig, ax = plt.subplots(figsize=(13.2, 3.85), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 32)
    ax.axis("off")

    # Helper for sleek rounded cards
    def card(x, y, w, h, fc, ec, title, num_badge, badge_c):
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.3",
                             facecolor=fc, edgecolor=ec, linewidth=1.3, zorder=1)
        ax.add_patch(box)
        # Badge pill
        pill = FancyBboxPatch((x + 1.2, y + h - 4.0), 3.2, 2.7, boxstyle="round,pad=0.1,rounding_size=0.8",
                              facecolor=badge_c, edgecolor="none", zorder=2)
        ax.add_patch(pill)
        ax.text(x + 2.8, y + h - 2.65, num_badge, ha="center", va="center",
                color="white", fontweight="bold", fontsize=9.5, zorder=3)
        ax.text(x + 5.2, y + h - 2.65, title, ha="left", va="center",
                color="#0f172a", fontweight="bold", fontsize=10.2, zorder=3)

    # ---- CARD 1: MULTI-VIEW JEPA (LEFT) ----
    card(0.8, 1.2, 30.2, 29.6, "#f8fafc", "#3b82f6", "Multi-View JEPA", "1", "#2563eb")
    ax.text(15.9, 24.4, "Two 97.8%-disjoint windows of the SAME reality",
            ha="center", va="center", fontsize=8.3, color="#334155", style="italic")

    # Draw two tiny 4x4 stylized clue masks (blue vs amber clues, almost disjoint!)
    def mini_grid(gx, gy, sz, clues, color, lbl):
        cell = sz / 4.0
        for r in range(4):
            for c in range(4):
                fc = color if (r, c) in clues else "white"
                rect = mpatches.Rectangle((gx + c * cell, gy + (3 - r) * cell), cell, cell,
                                          facecolor=fc, edgecolor="#94a3b8", linewidth=0.7, zorder=2)
                ax.add_patch(rect)
        ax.text(gx + sz / 2, gy - 1.5, lbl, ha="center", va="top", fontsize=7.6, fontweight="bold", color="#334155")

    mini_grid(2.6, 16.0, 5.6, {(0, 0), (0, 3), (1, 1), (2, 2), (3, 0), (3, 2)}, "#60a5fa", "View 1 (clues)")
    mini_grid(2.6, 6.8, 5.6, {(0, 1), (1, 0), (1, 3), (2, 0), (2, 3), (3, 3)}, "#fbbf24", "View 2 (disjoint)")

    # Converging arrows to invariant latent fixed point
    ax.annotate("", xy=(15.8, 15.0), xytext=(8.8, 18.8),
                arrowprops=dict(arrowstyle="-|>", color="#2563eb", lw=1.6, connectionstyle="arc3,rad=-0.12"))
    ax.annotate("", xy=(15.8, 12.2), xytext=(8.8, 9.6),
                arrowprops=dict(arrowstyle="-|>", color="#d97706", lw=1.6, connectionstyle="arc3,rad=0.12"))

    # Latent invariant orb
    orb = FancyBboxPatch((16.2, 8.8), 13.5, 9.6, boxstyle="round,pad=0.2,rounding_size=1.1",
                         facecolor="#eff6ff", edgecolor="#2563eb", linewidth=1.3, zorder=2)
    ax.add_patch(orb)
    ax.text(22.95, 16.1, "Invariant Attractor", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#1e3a8a")
    ax.text(22.95, 13.2, "3.02M Looped Core\nEMA Target + VICReg", ha="center", va="center", fontsize=7.5, color="#334155")
    ax.text(22.95, 10.1, "61.2% @ K=256 (30.6x Flat)", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#2563eb")

    ax.text(15.9, 2.6, "5-for-5 wins vs CE (Sudoku+Maze) · 2.4K beats 24K (+8.4 pp)",
            ha="center", va="center", fontsize=6.9, fontweight="bold", color="#1e40af")

    # Connector Arrow 1 -> 2
    ax.annotate("", xy=(34.4, 16.0), xytext=(31.3, 16.0),
                arrowprops=dict(arrowstyle="-|>", color="#64748b", lw=2.2))

    # ---- CARD 2: DIRAC-HODGE & ACTIVE H^1 (CENTER) ----
    card(34.7, 1.2, 30.6, 29.6, "#faf5ff", "#7c3aed", "Dirac-Hodge & Active H¹", "2", "#7c3aed")
    ax.text(50.0, 24.4, "Track edges (C¹) + isolate cyclic Escher contradictions",
            ha="center", va="center", fontsize=8.3, color="#3b0764", style="italic")

    # Left sub-diagram: Solvable tree (flat, H^1 = 0)
    ax.text(42.2, 21.3, "Solvable: Flat (H¹ = 0)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#059669")
    s_pts = [(38.0, 15.8), (42.2, 18.5), (46.4, 15.8), (42.2, 12.6)]
    for (x1, y1), (x2, y2) in [(s_pts[0], s_pts[1]), (s_pts[1], s_pts[2]), (s_pts[1], s_pts[3])]:
        ax.plot([x1, x2], [y1, y2], color="#10b981", lw=1.8, zorder=2)
    for px, py in s_pts:
        ax.add_patch(Circle((px, py), 0.9, facecolor="#d1fae5", edgecolor="#059669", lw=1.2, zorder=3))
    ax.text(42.2, 10.2, "Tension resolves cleanly", ha="center", va="center", fontsize=7.3, color="#065f46")

    # Right sub-diagram: Impossible Active Conflict Cycle (H^1 > 0, Escher knot!)
    ax.text(57.5, 21.3, "Impossible: Cycle (H¹ > 0)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#7c3aed")
    ang = np.linspace(0, 2 * np.pi, 5, endpoint=False) + np.pi / 2
    cx, cy, rad = 57.5, 15.5, 3.3
    c_pts = [(cx + rad * np.cos(a), cy + rad * np.sin(a)) for a in ang]
    for i in range(5):
        x1, y1 = c_pts[i]
        x2, y2 = c_pts[(i + 1) % 5]
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#7c3aed", lw=1.9, shrinkA=6, shrinkB=6), zorder=2)
    for px, py in c_pts:
        ax.add_patch(Circle((px, py), 0.85, facecolor="#ede9fe", edgecolor="#6d28d9", lw=1.2, zorder=3))
    ax.text(cx, cy, "H¹≠0", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#5b21b6", zorder=4)
    ax.text(57.5, 10.2, "Zero-leaf cycle (Thm. 1)", ha="center", va="center", fontsize=7.3, color="#5b21b6")

    # Formula & headline pill
    fbox = FancyBboxPatch((36.6, 4.4), 26.8, 4.0, boxstyle="round,pad=0.15,rounding_size=0.8",
                          facecolor="#f3e8ff", edgecolor="#a855f7", linewidth=1.0, zorder=2)
    ax.add_patch(fbox)
    ax.text(50.0, 6.4, "D²(x, ω) = (L₀x, L₁ω)   |   ||d₀φ + h||² = ||d₀φ||² + ||h||²",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color="#4c1d95", zorder=3)
    ax.text(50.0, 2.6, "Zero-Search Blind v1.2:  94.7% Sng-19  ·  7/7 Hall  ·  6/6 Inter",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color="#5b21b6")

    # Connector Arrow 2 -> 3
    ax.annotate("", xy=(68.6, 16.0), xytext=(65.6, 16.0),
                arrowprops=dict(arrowstyle="-|>", color="#64748b", lw=2.2))

    # ---- CARD 3: LEAN 4 CERTIFIED IMPOSSIBILITY (RIGHT) ----
    card(68.9, 1.2, 30.3, 29.6, "#f0fdf4", "#059669", "Lean 4 Proof Kernel", "3", "#059669")
    ax.text(84.05, 24.4, "Close the hermeneutic circle with auditable receipts",
            ha="center", va="center", fontsize=8.3, color="#064e3b", style="italic")

    # Two crisp green verification receipt rows
    def receipt(rx, ry, rw, rh, t_top, t_bot):
        b = FancyBboxPatch((rx, ry), rw, rh, boxstyle="round,pad=0.2,rounding_size=0.9",
                           facecolor="white", edgecolor="#10b981", linewidth=1.2, zorder=2)
        ax.add_patch(b)
        ax.add_patch(Circle((rx + 2.1, ry + rh / 2), 1.15, facecolor="#059669", edgecolor="none", zorder=3))
        ax.text(rx + 2.1, ry + rh / 2, "✓", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5, zorder=4)
        ax.text(rx + 4.1, ry + rh * 0.67, t_top, ha="left", va="center", fontsize=8.2, fontweight="bold", color="#064e3b", zorder=3)
        ax.text(rx + 4.1, ry + rh * 0.28, t_bot, ha="left", va="center", fontsize=7.4, color="#334155", zorder=3)

    receipt(70.7, 15.6, 26.7, 6.2, "218 / 218 Blind 9×9 Sudokus (Thm. 2)", "Active H¹ cuts max 1.86× (943 ms/bd) · 0 FP")
    receipt(70.7, 7.6, 26.7, 6.2, "12 / 12 Primes -> 10¹⁸ (19 digits, Thm. 3)", "3-Step Pocklington + Euler · 803 ms total")

    ax.text(84.05, 4.6, "Zero imports  ·  Zero warnings  ·  Core axioms only",
            ha="center", va="center", fontsize=7.7, fontweight="bold", color="#047857")
    ax.text(84.05, 2.5, "No black-box authority: every impossibility is machine-proved",
            ha="center", va="center", fontsize=7.4, style="italic", color="#065f46")

    plt.tight_layout(pad=0.2)
    plt.savefig(FIGS / "hero1_hermeneutic_diagram.png", dpi=300, bbox_inches="tight")
    plt.close()


def render_hero2_quad_dashboard() -> None:
    """Hero Figure 2: Ultra-clean 4-panel visual proof dashboard for Page 2."""
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.25), dpi=300)
    for ax in axes:
        ax.set_facecolor("#fcfdff")
        ax.grid(True, color="#e2e8f0", linewidth=0.6, axis="y")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # ---- Panel A: K=8..256 Extrapolation (JEPA Smooths the Attractor!) ----
    ax = axes[0]
    ks = [8, 16, 32, 48, 64, 96, 128, 192, 256]
    def curve(arm, mode):
        b = t1b["arms"][arm][f"ood_hard_{mode}"]
        d = t1b_deep[arm][f"ood_hard_{mode}_deep"]
        return [(b[str(k)]["exact_board_acc"] if str(k) in b else d[str(k)]["exact_board_acc"]) * 100 for k in ks]

    ax.plot(ks, curve("24k_unique_mv_jepa", "picard"), "-o", color="#2563eb", lw=2.0, ms=4.0, label="JEPA Picard (61.2%)")
    ax.plot(ks, curve("24k_unique_mv_ce", "taps"), "-s", color="#10b981", lw=1.6, ms=3.5, label="CE + TAPS (60.8%)")
    ax.plot(ks, curve("24k_unique_mv_ce", "picard"), "--^", color="#94a3b8", lw=1.5, ms=3.5, label="CE Picard (52.2%)")
    ax.axvspan(10, 26, color="#dbeafe", alpha=0.55)
    ax.axhline(2.0, color="#ef4444", ls=":", lw=1.1, label="21.3M Flat (2.0%)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 16, 32, 64, 128, 256])
    ax.set_xticklabels(["8", "16", "32", "64", "128", "256"], fontsize=7.5)
    ax.set_ylim(0, 70)
    ax.set_xlabel("Test-Time Loops K", fontsize=8.2)
    ax.set_ylabel("OOD-Hard Exact (%)", fontsize=8.2)
    ax.set_title("A. Depth Extrapolation to K=256", fontweight="bold", fontsize=9.0, color="#0f172a")
    ax.legend(loc="lower right", fontsize=6.7, frameon=True, facecolor="white", framealpha=0.95)

    # ---- Panel B: 5-for-5 Cross-Domain Matched-View JEPA Wins (Sudoku + Maze!) ----
    ax = axes[1]
    regs = ["2.4K\nRand", "24K\nRand", "2.4K\nUniq", "24K\nUniq", "Maze\nSym"]
    ce_v = [31.8, 30.8, 42.8, 52.2, 40.2]
    jp_v = [38.0, 45.4, 46.6, 61.2, 49.2]
    x = np.arange(5)
    w = 0.36
    ax.bar(x - w / 2, ce_v, w, color="#cbd5e1", edgecolor="#64748b", lw=0.7, label="Matched CE")
    ax.bar(x + w / 2, jp_v, w, color="#2563eb", edgecolor="#1e3a8a", lw=0.7, label="JEPA-Dirac")
    ax.axhline(38.2, color="#f97316", ls="--", lw=1.0, label="24K 1-View (38.2%)")
    for i in range(5):
        ax.text(x[i] + w / 2, jp_v[i] + 1.2, f"+{jp_v[i]-ce_v[i]:.1f}", ha="center", va="bottom",
                fontsize=6.9, fontweight="bold", color="#1e3a8a")
    ax.set_xticks(x)
    ax.set_xticklabels(regs, fontsize=7.2)
    ax.set_ylim(0, 72)
    ax.set_ylabel("OOD Exact Acc (%)", fontsize=8.2)
    ax.set_title("B. 5-for-5 JEPA Wins (Cross-Domain)", fontweight="bold", fontsize=9.0, color="#0f172a")
    ax.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="white")

    # ---- Panel C: Active Hodge H^1 vs Scalar Energy on Blind v1.2 ----
    ax = axes[2]
    strata = ["All-218", "Sng-19", "Hall-7", "Inter-6"]
    eh = [86.7, 73.7, 42.9, 50.0]
    h1 = [88.1, 94.7, 100.0, 100.0]
    x = np.arange(4)
    ax.bar(x - w / 2, eh, w, color="#cbd5e1", edgecolor="#64748b", lw=0.7, label="Scalar E_hard")
    ax.bar(x + w / 2, h1, w, color="#7c3aed", edgecolor="#4c1d95", lw=0.7, label="Active H¹ (Thm 1)")
    for i in range(4):
        ax.text(x[i] + w / 2, h1[i] + 1.8, f"{h1[i]:.0f}%" if h1[i] == 100 else f"{h1[i]:.1f}%",
                ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#4c1d95")
    ax.set_xticks(x)
    ax.set_xticklabels(strata, fontsize=7.6)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Pair Win Rate (%, Zero Search)", fontsize=8.2)
    ax.set_title("C. Active H¹ vs Scalar Energy", fontweight="bold", fontsize=9.0, color="#0f172a")
    ax.legend(loc="lower left", fontsize=6.7, frameon=True, facecolor="white")

    # ---- Panel D: Standalone Lean 4 Prime Scaling to 19-Digit (>10^18!) ----
    ax = axes[3]
    p_lbls = ["163\n(P2 Cap)", "10,007", "65,537", "10⁹+7", "10¹⁸\n(19 dig)"]
    log_ps = [np.log10(p) for p in [163, 10007, 65537, 1000000007, 1000000026333333461]]
    cols = ["#94a3b8", "#3b82f6", "#2563eb", "#1d4ed8", "#059669"]
    x = np.arange(len(p_lbls))
    ax.bar(x, log_ps, 0.58, color=cols, edgecolor="#0f172a", lw=0.7)
    ax.axhline(np.log10(163), color="#dc2626", ls="--", lw=1.0)
    ax.text(4, log_ps[4] + 0.45, "6.1×10¹⁵×\n803ms", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color="#065f46")
    ax.text(0.04, 0.93, "Lean 4.37.1 Certified:\n• 218/218 9×9 Sudokus\n• 12/12 Primes -> 10¹⁸\n• 0 False Refutations",
            transform=ax.transAxes, fontsize=6.8, va="top", color="#064e3b",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ecfdf5", edgecolor="#10b981", lw=0.8))
    ax.set_xticks(x)
    ax.set_xticklabels(p_lbls, fontsize=7.1)
    ax.set_ylim(0, 22.0)
    ax.set_ylabel("Prime Modulus log₁₀(p)", fontsize=8.2)
    ax.set_title("D. Lean 4 Formal Certification", fontweight="bold", fontsize=9.0, color="#0f172a")

    plt.tight_layout(w_pad=1.1)
    plt.savefig(FIGS / "hero2_results_quad.png", dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    render_hero1_concept_diagram()
    render_hero2_quad_dashboard()
    print("Rendered hero1_hermeneutic_diagram.png and hero2_results_quad.png!")
