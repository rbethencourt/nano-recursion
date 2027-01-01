#!/usr/bin/env python3
"""Render all 4 publication figures on crisp white backgrounds (300 DPI) into paper/figs/."""
from __future__ import annotations

import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = pathlib.Path("paper/figs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def set_pub_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.9,
        "axes.labelcolor": "#0f172a",
        "xtick.color": "#1e293b",
        "ytick.color": "#1e293b",
        "text.color": "#0f172a",
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "grid.color": "#cbd5e1",
        "grid.alpha": 0.65,
        "legend.framealpha": 0.94,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#cbd5e1",
    })


def render_fig1() -> None:
    sweep = json.loads(pathlib.Path("runs/pre_nano_019_horizon_dial_sweep.json").read_text())
    xs = list(range(len(sweep)))
    xlabels = [f"{r['head_3_scale']:.2f}" for r in sweep]
    id_v = [r["id_500"] * 100 for r in sweep]
    med_v = [r["med_held400"] * 100 for r in sweep]
    hard_v = [r["hard_500"] * 100 for r in sweep]
    tw_med = [r["twins_med_h400"]["auroc"] * 100 for r in sweep]
    tw_hard = [r["twins_hard_500"]["auroc"] * 100 for r in sweep]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=300)

    ax = axes[0]
    ax.plot(xs, hard_v, "o-", color="#0072B2", lw=2.3, ms=6.5, label="Untouched OOD-Hard (500, L=30..50)")
    ax.plot(xs, med_v, "s--", color="#009E73", lw=2.0, ms=5.8, label="Untouched OOD-Med Held400 (L=18..28)")
    ax.plot(xs, id_v, "^:", color="#D55E00", lw=1.8, ms=5.5, label="Untouched ID (500, L<=16)")
    ax.annotate("0.0% -> 100.0%\n(500/500 exact!)", xy=(5, 100.0), xytext=(2.8, 52.0),
                arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.3), color="#0072B2", fontsize=8.5, fontweight="bold")
    ax.set_title("(a) Zero-Retraining Exact Path Solving", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Single-Scalar Cutoff Dial: core.0.head_3 Gain (1.00 -> 0.00)")
    ax.set_ylabel("Exact Shortest-Path Accuracy (%)")
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(-5, 109)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.0)

    ax = axes[1]
    ax.plot(xs, tw_hard, "D-", color="#CC79A7", lw=2.3, ms=6.2, label="OOD-Hard 129-Wall Twins (500 pairs)")
    ax.plot(xs, tw_med, "s--", color="#0072B2", lw=2.0, ms=5.8, label="OOD-Med Held400 129-Wall Twins (400 pairs)")
    ax.axhline(50.0, color="#64748b", ls=":", lw=1.2, label="Chance / Wall-Count Baseline (50.0)")
    ax.annotate("0.542 -> 1.0000\nAUROC", xy=(5, 100.0), xytext=(2.85, 65.0),
                arrowprops=dict(arrowstyle="->", color="#CC79A7", lw=1.3), color="#9d174d", fontsize=8.5, fontweight="bold")
    ax.set_title("(b) Matched 129-Wall Impossible Twins (wall AUROC = 0.500)", fontsize=10.5, fontweight="bold", pad=8)
    ax.set_xlabel("Single-Scalar Cutoff Dial: core.0.head_3 Gain (1.00 -> 0.00)")
    ax.set_ylabel("Matched 129-Wall Twin AUROC (x100)")
    ax.set_xticks(xs)
    ax.set_xticklabels(xlabels)
    ax.set_ylim(44, 106)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=8.0)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_horizon_dial.png", dpi=300)
    plt.close(fig)


def render_fig2() -> None:
    d21d = json.loads(pathlib.Path("runs/pre_nano_021d_v3d_results.json").read_text())
    d21b = json.loads(pathlib.Path("runs/pre_nano_021b_v3b_results.json").read_text())
    j_np = np.load("runs/pre_nano_021b_learned_J_pos.npy")
    j4 = j_np.reshape(81, 9, 81, 9)
    cell_adj = np.mean(np.diagonal(j4, axis1=1, axis2=3), axis=-1)

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), dpi=300)

    ax = axes[0]
    im = ax.imshow(cell_adj, cmap="viridis", vmin=0.0, vmax=1.25, aspect="equal")
    ax.set_title("(a) Zero-Rule Discovered Graph\n(100.00% F1: 14,580/14,580, 0 FP)", fontsize=10.0, fontweight="bold", pad=8)
    ax.set_xlabel("Cell index j (0..80)")
    ax.set_ylabel("Cell index i (0..80)")
    ax.set_xticks([0, 27, 54, 80])
    ax.set_yticks([0, 27, 54, 80])
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Learned J_pos(i, j)", fontsize=8.5)

    ax = axes[1]
    depths = [0, 1, 2, 3, 4]
    pr399_au = [0.754, 0.858, 0.881, 0.864]
    v3a_au = [d21d["blind_v1_2_parallax"][f"armA_v3a_E_D{d}"]["strata"]["all_218"]["auroc"] for d in depths]
    v2s_au = [d21d["blind_v1_2_parallax"][f"armA_v2s_E_D{d}"]["strata"]["all_218"]["auroc"] for d in depths]
    v3a_s19 = [d21d["blind_v1_2_parallax"][f"armA_v3a_E_D{d}"]["strata"]["singles_19"]["auroc"] for d in depths]

    ax.plot([0, 1, 2, 3], pr399_au, "o--", color="#D55E00", lw=2.0, ms=6, label="PR #399 v2s (No Verifier: D3 dip)")
    ax.plot(depths, v2s_au, "s-", color="#0072B2", lw=2.2, ms=6, label="Arm A: v2s + Learned E_theta (All 218)")
    ax.plot(depths, v3a_au, "^-", color="#009E73", lw=2.2, ms=6.5, label="Arm A: v3a + Learned E_theta (All 218)")
    ax.plot(depths, v3a_s19, "D:", color="#CC79A7", lw=2.0, ms=5.5, label="Arm A: v3a + Learned E_theta (Singles-19)")

    ax.annotate("D3 collapse\n(0.864)", xy=(3, 0.864), xytext=(1.75, 0.77),
                arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.2), color="#D55E00", fontsize=8.3, fontweight="bold")
    ax.annotate("0.9917 (19/19 wins)", xy=(3, 0.9917), xytext=(1.35, 1.012),
                arrowprops=dict(arrowstyle="->", color="#9d174d", lw=1.2), color="#9d174d", fontsize=8.3, fontweight="bold")
    ax.set_title("(b) Curing PR #399's D2->D3 Collapse\n(Pure Neural-MRV + Learned E_theta)", fontsize=10.0, fontweight="bold", pad=8)
    ax.set_xlabel("Tree Search Depth D")
    ax.set_ylabel("Blind v1.2 PARALLAX AUROC")
    ax.set_xticks(depths)
    ax.set_ylim(0.55, 1.06)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.5)

    ax = axes[2]
    labels = ["Flat\n21.2M", "PR #399\nv2s D0", "v3b Gibbs\n(e_min)", "PR #399\nv2s D2", "Arm A\nv3a+E D3", "Arm B\nNo Neural", "Arm B\nv3a+J"]
    au_all = [
        0.519, 0.754,
        d21b["blind_v1_2_parallax"]["v3b_warm_N64"]["signal_ablation"]["e_min_only"]["all_218_auroc"],
        0.881,
        d21d["blind_v1_2_parallax"]["armA_v3a_E_D3"]["strata"]["all_218"]["auroc"],
        d21d["blind_v1_2_parallax"]["armB_cold_J_ctrl"]["strata"]["all_218"]["auroc"],
        d21d["blind_v1_2_parallax"]["armB_v3a_J_search"]["strata"]["all_218"]["auroc"],
    ]
    au_s19 = [
        0.590, 0.637,
        d21b["blind_v1_2_parallax"]["v3b_warm_N64"]["signal_ablation"]["e_min_only"]["singles_19_auroc"],
        0.837,
        d21d["blind_v1_2_parallax"]["armA_v3a_E_D3"]["strata"]["singles_19"]["auroc"],
        d21d["blind_v1_2_parallax"]["armB_cold_J_ctrl"]["strata"]["singles_19"]["auroc"],
        d21d["blind_v1_2_parallax"]["armB_v3a_J_search"]["strata"]["singles_19"]["auroc"],
    ]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, au_all, width=w, color="#0072B2", edgecolor="#0f172a", lw=0.5, label="All 218 Twins AUROC")
    b2 = ax.bar(x + w / 2, au_s19, width=w, color="#009E73", edgecolor="#0f172a", lw=0.5, label="Singles-19 (Hardest) AUROC")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
    ax.set_title("(c) Blind v1.2 PARALLAX SOTA Ladder\n(Zero Sudoku Rules | 0/218 Imp E=0 FP)", fontsize=10.0, fontweight="bold", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylabel("Blind Isolated AUROC")
    ax.set_ylim(0.40, 1.15)
    ax.axhline(1.0, color="#64748b", ls=":", lw=1.0)
    ax.grid(axis="y")
    ax.legend(loc="upper left", fontsize=7.8)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_energy_parallax.png", dpi=300)
    plt.close(fig)


def render_fig3() -> None:
    d22 = json.loads(pathlib.Path("runs/pre_nano_022_titans_loop_results.json").read_text())
    d20d = json.loads(pathlib.Path("runs/pre_nano_020d_dim_inv_rocket_results.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=300)

    ax = axes[0]
    ks = [1, 2, 4, 8, 12, 16, 24]
    r020 = [d20d["rec_eval"]["ood_hard"][str(k)]["safe_landing_rate"] * 100 for k in ks]
    rtit = [d22["rocket"]["loop_eval"]["ood_hard"][str(k)]["safe_landing_rate"] * 100 for k in ks]
    rmed = [d22["rocket"]["loop_eval"]["ood_med"][str(k)]["safe_landing_rate"] * 100 for k in ks]
    off_k16 = d22["rocket"]["causal_ablation_k16"]["ood_hard"]["mem_off"] * 100

    ax.plot(ks, r020, "o--", color="#D55E00", lw=2.0, ms=6, label="PR #401 020d OOD-Hard (K=2 -> K=24 dip: 89.8%)")
    ax.plot(ks, rtit, "^-", color="#009E73", lw=2.3, ms=6.5, label="Titans-Loop OOD-Hard (Monotonic K=1..16: 93.8%)")
    ax.plot(ks, rmed, "s:", color="#0072B2", lw=1.9, ms=5.5, label="Titans-Loop OOD-Med (99.5% peak @K=12)")
    ax.scatter([16], [off_k16], color="#9d174d", s=105, zorder=6, marker="*", label=f"Causal M_k=0 Ablation @K=16 ({off_k16:.1f}%)")
    ax.axhline(0.75, color="#64748b", ls="-.", lw=1.2, label="Flat 21.29M OOD-Hard (0.8%)")
    ax.set_title("(a) 2D Rocket MPC (T=28 OOD-Hard)\nCuring the K=2 -> K=24 Settling Dip", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_xlabel("Test-Time Loop Depth K")
    ax.set_ylabel("Exact Soft-Landing Rate (%)")
    ax.set_xticks(ks)
    ax.set_ylim(-4, 108)
    ax.grid(True)
    ax.legend(loc="lower right", fontsize=7.6)

    ax = axes[1]
    bars_lbl = ["Flat\n21.2M", "v2 Loop\n2.72M", "v3a Energy\n2.66M", "Titans ON\n2.85M", "Titans M=0\n(Causal Abl.)"]
    ood_vals = [2.0, 43.4, 46.0, 53.2, 56.0]
    colors = ["#94a3b8", "#0072B2", "#56B4E9", "#009E73", "#CC79A7"]
    x = np.arange(len(bars_lbl))
    bs = ax.bar(x, ood_vals, width=0.56, color=colors, edgecolor="#0f172a", lw=0.6)
    for b in bs:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.annotate("+12.6 pp vs v2!\n(Scaffold effect;\nM=0 cuts K=64 drag)", xy=(4, 59.2), xytext=(2.85, 70.0),
                arrowprops=dict(arrowstyle="->", color="#9d174d", lw=1.3), color="#9d174d", fontsize=8.1, fontweight="bold")
    ax.text(
        0.02, 0.96,
        "Blind v1.2 Single-Pass D0 (Zero Search):\n"
        "• dh_last: 84.4% wins / 0.8258 AUROC\n"
        "• Surprise ||v-kM||: 81.2% / 0.7834 (6/7 H7)",
        transform=ax.transAxes, va="top", ha="left", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1"),
    )
    ax.set_title("(b) Hard 9x9 Sudoku Single-Pass D0 (OOD-Hard 500)\nCausal Ablation: Training-Scaffold vs Horizon-Drag", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(bars_lbl, fontsize=8.3)
    ax.set_ylabel("Exact Board Accuracy (%) — Single Pass D0")
    ax.set_ylim(0, 84)
    ax.grid(axis="y")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig3_titans_ablation.png", dpi=300)
    plt.close(fig)


def render_fig4() -> None:
    d23 = json.loads(pathlib.Path("runs/pre_nano_023_synergy_dial_results.json").read_text())
    dial = d23["experiment_c_memory_horizon_dial"]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4), dpi=300)

    ax = axes[0]
    kcs = [0, 4, 8, 12, 16, 24, 32, 48, 64]
    fwd_ood = [dial["sudoku_k_cut_fwd"][str(k)]["ood_hard"] * 100 for k in kcs]
    rev_ood = [dial["sudoku_k_cut_rev"][str(k)]["ood_hard"] * 100 for k in kcs]
    ax.axvspan(0, 16, color="#009E73", alpha=0.10, label="Training horizon (k <= 16)")
    ax.axvline(16, color="#009E73", ls="--", lw=1.2)
    ax.plot(kcs, fwd_ood, "o-", color="#0072B2", lw=2.3, ms=6.2, label="Forward cutoff: M_k ON for k < K_cut")
    ax.plot(kcs, rev_ood, "s--", color="#D55E00", lw=2.0, ms=5.5, label="Reverse cutoff: M_k ON for k >= K_cut")
    ax.annotate("Peak: 57.2% @ K_cut=16\n(+13.8 pp vs v2, 28.6x Flat)", xy=(16, 57.2), xytext=(24, 57.9),
                arrowprops=dict(arrowstyle="->", color="#0072B2", lw=1.3), color="#0072B2", fontsize=8.2, fontweight="bold")
    ax.annotate("-4.0 pp drag\npast K_cut=16", xy=(64, 53.2), xytext=(44, 52.2),
                arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.2), color="#b91c1c", fontsize=8.2, fontweight="bold")
    ax.set_title("(a) Loop Cutoff Sweep K_cut (Hard 9x9 Sudoku, K=64 D0)", fontsize=10.2, fontweight="bold", pad=8)
    ax.set_xlabel("Memory Cutoff Loop K_cut")
    ax.set_ylabel("OOD-Hard Exact Board Accuracy (%)")
    ax.set_xticks(kcs)
    ax.set_ylim(51.5, 59.6)
    ax.grid(True)
    ax.legend(loc="lower left", fontsize=7.6)

    ax = axes[1]
    gms_s = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
    y_sud = [dial["sudoku_g_mem"][f"{g:.2f}"]["ood_hard"] * 100 for g in gms_s]
    gms_r = [0.0, 0.5, 1.0, 1.5, 2.0]
    y_rk = [dial["rocket_g_mem"][f"{g:.2f}"]["ood_hard"] * 100 for g in gms_r]

    l1 = ax.plot(gms_s, y_sud, "o-", color="#7e22ce", lw=2.3, ms=6.2, label="Sudoku OOD-Hard (K=64, 8/8 monotonic)")
    ax.set_xlabel("Continuous Fast-Weight Read Gain g_mem")
    ax.set_ylabel("Sudoku OOD-Hard Exact Acc (%)", color="#7e22ce")
    ax.tick_params(axis="y", labelcolor="#7e22ce")
    ax.set_ylim(50.0, 57.5)
    ax.grid(True)

    ax2 = ax.twinx()
    l2 = ax2.plot(gms_r, y_rk, "s--", color="#009E73", lw=2.2, ms=6.2, label="Rocket MPC OOD-Hard (K=24, 5/5 monotonic)")
    ax2.set_ylabel("Rocket OOD-Hard Safe Landing (%)", color="#009E73")
    ax2.tick_params(axis="y", labelcolor="#009E73")
    ax2.set_ylim(91.5, 95.5)

    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.6)
    ax.set_title("(b) Continuous Read-Gain Dial g_mem (Logic + Physics)", fontsize=10.2, fontweight="bold", pad=8)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig4_memory_dial.png", dpi=300)
    plt.close(fig)


def main() -> None:
    set_pub_style()
    render_fig1()
    render_fig2()
    render_fig3()
    render_fig4()
    print("Rendered all 4 crisp white-background 300-DPI figures into paper/figs/!")


if __name__ == "__main__":
    main()
