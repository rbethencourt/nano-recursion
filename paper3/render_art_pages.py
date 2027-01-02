#!/usr/bin/env python3
"""Render serene, gallery-grade 300-DPI visual canvases for the 2-page visual paper 'Machine Hermeneutics'."""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, Circle
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
FIGS = ROOT / "paper3" / "figs"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "figure.facecolor": "white",
    "axes.edgecolor": "#e2e8f0",
    "axes.linewidth": 0.9,
})

t1b = json.loads((ROOT / "runs" / "pre_nano_030_track1b_unique_jepa.json").read_text())
t1b_deep = json.loads((ROOT / "runs" / "pre_nano_030_track1b_deep_loop.json").read_text())


def render_page1_visual_canvas() -> None:
    """Page 1 Centerpiece: Large, serene, airy diagram of the Hermeneutic Circle in a 3M Machine."""
    fig, ax = plt.subplots(figsize=(13.0, 5.25), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    def pillar_card(x, y, w, h, bg, edge, num, title, subtitle, accent):
        # Soft drop shadow
        sh = FancyBboxPatch((x + 0.35, y - 0.35), w, h, boxstyle="round,pad=0.2,rounding_size=1.8",
                            facecolor="#e2e8f0", edgecolor="none", alpha=0.45, zorder=0)
        ax.add_patch(sh)
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.8",
                             facecolor=bg, edgecolor=edge, linewidth=1.4, zorder=1)
        ax.add_patch(box)
        # Number circle
        ax.add_patch(Circle((x + 3.1, y + h - 3.6), 1.75, facecolor=accent, edgecolor="none", zorder=2))
        ax.text(x + 3.1, y + h - 3.6, num, ha="center", va="center", color="white",
                fontsize=11.5, fontweight="bold", zorder=3)
        ax.text(x + 6.0, y + h - 2.9, title, ha="left", va="center", color="#0f172a",
                fontsize=12.2, fontweight="bold", zorder=3)
        ax.text(x + 6.0, y + h - 5.3, subtitle, ha="left", va="center", color="#475569",
                fontsize=9.0, zorder=3)

    # ==================== PILLAR 1: MULTI-VIEW JEPA ====================
    pillar_card(0.8, 1.5, 30.0, 39.2, "#f8fbff", "#93c5fd", "1", "Multi-View JEPA",
                "One reality from disjoint windows", "#2563eb")

    def draw_grid(gx, gy, sz, clues, fill, label):
        cell = sz / 4.0
        for r in range(4):
            for c in range(4):
                fc = fill if (r, c) in clues else "white"
                ax.add_patch(mpatches.Rectangle(
                    (gx + c * cell, gy + (3 - r) * cell), cell, cell,
                    facecolor=fc, edgecolor="#94a3b8", linewidth=0.9, zorder=2))
        ax.text(gx + sz / 2, gy - 1.35, label, ha="center", va="top", fontsize=8.8,
                fontweight="bold", color="#334155")

    draw_grid(3.2, 22.8, 7.6, {(0, 0), (0, 3), (1, 1), (2, 2), (3, 0), (3, 2)}, "#60a5fa", "View A (clues)")
    draw_grid(3.2, 10.6, 7.6, {(0, 1), (1, 0), (1, 3), (2, 0), (2, 3), (3, 3)}, "#fbbf24", "View B (disjoint)")

    # Smooth converging curves into a glowing attractor spiral
    ax.annotate("", xy=(17.6, 22.2), xytext=(11.1, 26.5),
                arrowprops=dict(arrowstyle="-|>", color="#2563eb", lw=2.2, connectionstyle="arc3,rad=-0.16"))
    ax.annotate("", xy=(17.6, 18.8), xytext=(11.1, 14.5),
                arrowprops=dict(arrowstyle="-|>", color="#d97706", lw=2.2, connectionstyle="arc3,rad=0.16"))

    # Concentric attractor orb
    cx1, cy1 = 23.4, 20.5
    for r, a in [(5.4, 0.14), (4.0, 0.24), (2.7, 0.42)]:
        ax.add_patch(Circle((cx1, cy1), r, facecolor="#3b82f6", edgecolor="none", alpha=a, zorder=2))
    ax.add_patch(Circle((cx1, cy1), 2.7, facecolor="#eff6ff", edgecolor="#2563eb", lw=1.8, zorder=3))
    ax.text(cx1, cy1 + 0.55, "3M Core", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1e3a8a", zorder=4)
    ax.text(cx1, cy1 - 0.95, "K = 1..256", ha="center", va="center", fontsize=8.0, color="#1d4ed8", zorder=4)
    ax.text(cx1, cy1 - 6.7, "Invariant Fixed Point", ha="center", va="top", fontsize=8.8, fontweight="bold", color="#1e3a8a")

    # Clean bottom stat strip
    pill1 = FancyBboxPatch((2.6, 3.2), 26.4, 4.0, boxstyle="round,pad=0.15,rounding_size=1.0",
                           facecolor="#eff6ff", edgecolor="#bfdbfe", lw=1.0, zorder=2)
    ax.add_patch(pill1)
    ax.text(15.8, 5.2, "5/5 JEPA wins  ·  2.4K beats 24K (+8.4 pp)",
            ha="center", va="center", fontsize=8.7, fontweight="bold", color="#1e40af", zorder=3)

    # Big flow arrow 1 -> 2
    ax.annotate("", xy=(34.5, 21.0), xytext=(31.3, 21.0),
                arrowprops=dict(arrowstyle="-|>", color="#94a3b8", lw=2.8, mutation_scale=16))

    # ==================== PILLAR 2: DIRAC-HODGE & ACTIVE H^1 ====================
    pillar_card(35.0, 1.5, 30.0, 39.2, "#fdfaff", "#c4b5fd", "2", "Active Hodge H¹",
                "Sensing Escher-staircase cycles", "#7c3aed")

    # Left: Flat solvable tree
    ax.text(42.5, 30.8, "Solvable", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#059669")
    ax.text(42.5, 28.6, "Flat  (H¹ = 0)", ha="center", va="center", fontsize=8.5, color="#047857")
    t_pts = [(38.2, 20.6), (42.5, 24.4), (46.8, 20.6), (42.5, 16.0)]
    for p1, p2 in [(t_pts[0], t_pts[1]), (t_pts[1], t_pts[2]), (t_pts[1], t_pts[3])]:
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#10b981", lw=2.6, zorder=2)
    for px, py in t_pts:
        ax.add_patch(Circle((px, py), 1.25, facecolor="#d1fae5", edgecolor="#059669", lw=1.6, zorder=3))
    ax.text(42.5, 12.6, "Tension drains\ncleanly to zero", ha="center", va="center", fontsize=8.4, color="#065f46")

    # Subtle vertical divider
    ax.plot([50.0, 50.0], [11.5, 31.8], color="#e9d5ff", lw=1.1, ls="--", zorder=2)

    # Right: Luminous violet cycle knot
    ax.text(57.5, 30.8, "Impossible", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#6d28d9")
    ax.text(57.5, 28.6, "Cycle  (H¹ ≠ 0)", ha="center", va="center", fontsize=8.5, color="#7c3aed")
    ang = np.linspace(0, 2 * np.pi, 5, endpoint=False) + np.pi / 2
    cx2, cy2, rad = 57.5, 20.6, 4.2
    ax.add_patch(Circle((cx2, cy2), rad + 0.9, facecolor="#ede9fe", edgecolor="none", alpha=0.6, zorder=1))
    c_pts = [(cx2 + rad * np.cos(a), cy2 + rad * np.sin(a)) for a in ang]
    for i in range(5):
        x1, y1 = c_pts[i]
        x2, y2 = c_pts[(i + 1) % 5]
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#7c3aed", lw=2.4, shrinkA=9, shrinkB=9), zorder=2)
    for px, py in c_pts:
        ax.add_patch(Circle((px, py), 1.1, facecolor="white", edgecolor="#6d28d9", lw=1.7, zorder=3))
    ax.text(cx2, cy2, "β₁ ≥ 1", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#5b21b6", zorder=4)
    ax.text(57.5, 12.6, "Trapped harmonic\nobstruction (Thm. 1)", ha="center", va="center", fontsize=8.4, color="#5b21b6")

    pill2 = FancyBboxPatch((36.8, 3.2), 26.4, 4.0, boxstyle="round,pad=0.15,rounding_size=1.0",
                           facecolor="#f5f3ff", edgecolor="#ddd6fe", lw=1.0, zorder=2)
    ax.add_patch(pill2)
    ax.text(50.0, 5.2, "94.7% Singles-19  ·  7/7 Hall  ·  6/6 Inter",
            ha="center", va="center", fontsize=8.7, fontweight="bold", color="#5b21b6", zorder=3)

    # Big flow arrow 2 -> 3
    ax.annotate("", xy=(68.7, 21.0), xytext=(65.5, 21.0),
                arrowprops=dict(arrowstyle="-|>", color="#94a3b8", lw=2.8, mutation_scale=16))

    # ==================== PILLAR 3: LEAN 4 PROOF KERNEL ====================
    pillar_card(69.2, 1.5, 30.0, 39.2, "#f4fdf7", "#86efac", "3", "Lean 4 Kernel",
                "Certified impossibility receipts", "#059669")

    def cert_badge(bx, by, bw, bh, big, small):
        b = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.2,rounding_size=1.2",
                           facecolor="white", edgecolor="#34d399", lw=1.4, zorder=2)
        ax.add_patch(b)
        ax.add_patch(Circle((bx + 2.8, by + bh / 2), 1.65, facecolor="#059669", edgecolor="none", zorder=3))
        ax.text(bx + 2.8, by + bh / 2, "✓", ha="center", va="center", color="white",
                fontsize=12.0, fontweight="bold", zorder=4)
        ax.text(bx + 5.5, by + bh * 0.65, big, ha="left", va="center", fontsize=10.0,
                fontweight="bold", color="#064e3b", zorder=3)
        ax.text(bx + 5.5, by + bh * 0.28, small, ha="left", va="center", fontsize=8.3,
                color="#475569", zorder=3)

    cert_badge(71.2, 22.8, 26.0, 8.2, "218 / 218  9×9 Sudokus", "100% Blind v1.2 · 0 FP · 1.86× H¹ cut")
    cert_badge(71.2, 11.8, 26.0, 8.2, "19-Digit Prime  (> 10¹⁸)", "3-Step Pocklington + Euler · 0.80 s")

    pill3 = FancyBboxPatch((71.0, 3.2), 26.4, 4.0, boxstyle="round,pad=0.15,rounding_size=1.0",
                           facecolor="#ecfdf5", edgecolor="#a7f3d0", lw=1.0, zorder=2)
    ax.add_patch(pill3)
    ax.text(84.2, 5.2, "Zero imports  ·  Zero custom axioms",
            ha="center", va="center", fontsize=8.7, fontweight="bold", color="#047857", zorder=3)

    plt.tight_layout(pad=0.15)
    plt.savefig(FIGS / "art_p1_hermeneutic_canvas.png", dpi=300, bbox_inches="tight")
    plt.close()


def render_page2_evidence_grid() -> None:
    """Page 2 Centerpiece: Airy, museum-grade 2x2 Tufte visual dashboard (large fonts, zero clutter!)."""
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 6.45), dpi=300)
    for ax in axes.flat:
        ax.set_facecolor("#fcfdff")
        ax.grid(True, color="#e2e8f0", linewidth=0.75, axis="y")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(colors="#334155", labelsize=9.2)

    # ---------- (0, 0) Smooth Depth Extrapolation to K=256 ----------
    ax = axes[0, 0]
    ks = [8, 16, 32, 48, 64, 96, 128, 192, 256]
    def curve(arm, mode):
        b = t1b["arms"][arm][f"ood_hard_{mode}"]
        d = t1b_deep[arm][f"ood_hard_{mode}_deep"]
        return [(b[str(k)]["exact_board_acc"] if str(k) in b else d[str(k)]["exact_board_acc"]) * 100 for k in ks]

    y_jp = curve("24k_unique_mv_jepa", "picard")
    y_ct = curve("24k_unique_mv_ce", "taps")
    y_cp = curve("24k_unique_mv_ce", "picard")

    ax.axvspan(10, 26, color="#dbeafe", alpha=0.55, label="Training depth (K=10..26)")
    ax.plot(ks, y_jp, "-o", color="#2563eb", lw=2.6, ms=5.5, label="JEPA-Dirac Picard  → 61.2%")
    ax.plot(ks, y_ct, "-s", color="#10b981", lw=2.0, ms=4.5, label="Matched CE + TAPS → 60.8%")
    ax.plot(ks, y_cp, "--^", color="#94a3b8", lw=1.9, ms=4.5, label="Matched CE Picard  → 52.2%")
    ax.axhline(2.0, color="#ef4444", ls=":", lw=1.4, label="21.3M Flat Model   →  2.0%")
    ax.annotate("61.2%  (30.6× Flat)\nMonotonic to 10× train depth",
                xy=(256, 61.2), xytext=(38, 36.5),
                arrowprops=dict(arrowstyle="-|>", color="#1e3a8a", lw=1.5),
                fontsize=9.0, fontweight="bold", color="#1e3a8a",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#eff6ff", edgecolor="#93c5fd"))
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 16, 32, 64, 128, 256])
    ax.set_xticklabels(["8", "16", "32", "64", "128", "256"])
    ax.set_ylim(0, 70)
    ax.set_xlabel("Test-Time Thinking Loops (K)", fontsize=9.6, color="#1e293b", fontweight="bold")
    ax.set_ylabel("OOD-Hard Exact (%)", fontsize=9.6, color="#1e293b", fontweight="bold")
    ax.set_title("A. Thinking Deeper Without Degradation (3.02M Params)", fontweight="bold", fontsize=11.0, color="#0f172a", pad=8)
    ax.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.96)

    # ---------- (0, 1) 5-for-5 Cross-Domain Multi-View JEPA Wins ----------
    ax = axes[0, 1]
    regs = ["2.4K\nRand", "24K\nRand", "2.4K\nUnique", "24K\nUnique", "Maze\nSym"]
    ce_v = [31.8, 30.8, 42.8, 52.2, 40.2]
    jp_v = [38.0, 45.4, 46.6, 61.2, 49.2]
    x = np.arange(5)
    w = 0.36
    ax.bar(x - w / 2, ce_v, w, color="#cbd5e1", edgecolor="#64748b", lw=0.9, label="Matched-View CE")
    ax.bar(x + w / 2, jp_v, w, color="#2563eb", edgecolor="#1e3a8a", lw=0.9, label="JEPA-Dirac-Loop")
    ax.axhline(38.2, color="#f97316", ls="--", lw=1.4, label="24K Single-View (38.2%)")
    for i in range(5):
        ax.text(x[i] + w / 2, jp_v[i] + 1.4, f"+{jp_v[i]-ce_v[i]:.1f}", ha="center", va="bottom",
                fontsize=9.0, fontweight="bold", color="#1e3a8a")
    ax.set_xticks(x)
    ax.set_xticklabels(regs, fontsize=9.0)
    ax.set_ylim(0, 73)
    ax.set_ylabel("OOD Exact Accuracy (%)", fontsize=9.6, color="#1e293b", fontweight="bold")
    ax.set_title("B. 5-for-5 Cross-Domain JEPA Wins (10× Data Efficiency)", fontweight="bold", fontsize=11.0, color="#0f172a", pad=8)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.96)

    # ---------- (1, 0) Active Hodge H^1 vs Scalar Energy on Blind v1.2 ----------
    ax = axes[1, 0]
    strata = ["All-218", "Singles-19\n(Hard)", "Hall-7\n(Harder)", "Inter-6\n(Hardest)"]
    eh = [86.7, 73.7, 42.9, 50.0]
    h1 = [88.1, 94.7, 100.0, 100.0]
    x = np.arange(4)
    ax.bar(x - w / 2, eh, w, color="#cbd5e1", edgecolor="#64748b", lw=0.9, label="Scalar Violation Energy (Paper 1)")
    ax.bar(x + w / 2, h1, w, color="#7c3aed", edgecolor="#4c1d95", lw=0.9, label="Active Hodge H¹ Cycle (Theorem 1)")
    for i in range(4):
        ax.text(x[i] - w / 2, eh[i] + 1.8, f"{eh[i]:.0f}%", ha="center", va="bottom", fontsize=8.6, color="#475569")
        lbl = "100%" if h1[i] == 100 else f"{h1[i]:.1f}%"
        ax.text(x[i] + w / 2, h1[i] + 1.8, lbl, ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#4c1d95")
    ax.set_xticks(x)
    ax.set_xticklabels(strata, fontsize=9.0)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Pairwise Twin Win Rate (%)", fontsize=9.6, color="#1e293b", fontweight="bold")
    ax.set_title("C. Detecting Non-Local Contradictions (Zero Search, Zero Rules)", fontweight="bold", fontsize=11.0, color="#0f172a", pad=8)
    ax.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.96)

    # ---------- (1, 1) Standalone Zero-Import Lean 4 Prime Scaling to 10^18 ----------
    ax = axes[1, 1]
    p_lbls = ["163\n(Paper 2)", "1,009", "10,007", "65,537", "10⁹+7\n(10 dig)", "10¹⁸\n(19 dig)"]
    log_ps = [np.log10(p) for p in [163, 1009, 10007, 65537, 1000000007, 1000000026333333461]]
    cols = ["#94a3b8", "#60a5fa", "#3b82f6", "#2563eb", "#1d4ed8", "#059669"]
    x = np.arange(len(p_lbls))
    ax.bar(x, log_ps, 0.56, color=cols, edgecolor="#0f172a", lw=0.8)
    ax.axhline(np.log10(163), color="#dc2626", ls="--", lw=1.3, label="Paper 2 Fin-p decide Ceiling (p = 163)")
    ax.text(5, log_ps[5] + 0.45, "6.13×10¹⁵×\n803 ms", ha="center", va="bottom",
            fontsize=8.8, fontweight="bold", color="#065f46")
    ax.text(0.04, 0.80, "Standalone Lean v4.37.1 (0 imports, 0 warnings):\n• 218 / 218 Blind 9×9 Sudokus refuted (0 FP)\n• Active H¹ cuts worst-case proof tree 1.86×\n• 12 / 12 Primes up to 10¹⁸ in 803 ms total",
            transform=ax.transAxes, fontsize=8.3, va="top", color="#064e3b",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#10b981", lw=1.0))
    ax.set_xticks(x)
    ax.set_xticklabels(p_lbls, fontsize=8.7)
    ax.set_ylim(0, 22.2)
    ax.set_ylabel("Prime Modulus Scale  log₁₀(p)", fontsize=9.6, color="#1e293b", fontweight="bold")
    ax.set_title("D. Machine-Verified Impossibility at 19-Digit Scale", fontweight="bold", fontsize=11.0, color="#0f172a", pad=8)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.96)

    plt.tight_layout(h_pad=1.6, w_pad=1.5)
    plt.savefig(FIGS / "art_p2_evidence_grid.png", dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    render_page1_visual_canvas()
    render_page2_evidence_grid()
    print("Rendered art_p1_hermeneutic_canvas.png and art_p2_evidence_grid.png!")
