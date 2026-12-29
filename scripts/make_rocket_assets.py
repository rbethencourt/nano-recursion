#!/usr/bin/env python3
"""Generate 3-panel publication chart (assets/rocket_mpc_chart.png) and animated GIF (assets/rocket_landing_demo.gif)
from 100% real exported PRE-NANO-020d trajectories!
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def make_chart(res: dict, case: dict) -> None:
    ks = [1, 2, 4, 8, 12, 16, 24]
    x = np.arange(len(ks))
    id_acc = [res["rec_eval"]["id"][str(k)]["safe_landing_rate"] * 100 for k in ks]
    med_acc = [res["rec_eval"]["ood_med"][str(k)]["safe_landing_rate"] * 100 for k in ks]
    hard_acc = [res["rec_eval"]["ood_hard"][str(k)]["safe_landing_rate"] * 100 for k in ks]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), dpi=180)
    fig.patch.set_facecolor("#0b0f17")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.grid(True, alpha=0.18, linestyle="--")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # Panel 1: Test-Time Loop Scaling (OOD-Med & OOD-Hard vs 21.29M Flat!)
    ax = axes[0]
    ax.plot(x, id_acc, "^--", color="#fbbf24", lw=2.0, ms=6, label="2.50M Looped ID (T=16)")
    ax.plot(x, med_acc, "o-", color="#34d399", lw=2.6, ms=7, label="2.50M Looped OOD-Med (T=22)")
    ax.plot(x, hard_acc, "s-", color="#38bdf8", lw=2.6, ms=7, label="2.50M Looped OOD-Hard (T=28)")
    ax.axhline(res["flat_eval"]["ood_hard"]["safe_landing_rate"] * 100, color="#f87171", ls="--", lw=1.8, label="21.29M Flat OOD-Hard (0.8%)")
    ax.annotate(f"{med_acc[-1]:.1f}%", (x[-1], med_acc[-1]), textcoords="offset points", xytext=(-4, 7), ha="center", color="#34d399", fontsize=8.5, fontweight="bold")
    ax.annotate(f"{hard_acc[1]:.1f}%", (x[1], hard_acc[1]), textcoords="offset points", xytext=(0, 7), ha="center", color="#38bdf8", fontsize=8.5, fontweight="bold")
    ax.annotate(f"{hard_acc[0]:.1f}%", (x[0], hard_acc[0]), textcoords="offset points", xytext=(8, -12), ha="left", color="#38bdf8", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in ks])
    ax.set_ylim(-5, 114)
    ax.set_ylabel("Exact Soft Landing Rate (%)")
    ax.set_title("1. 2.50M Looped vs 21.29M Flat (8.51x Larger)\nOOD-Med: 99.0% vs 0.2% (495x!) | Hard: 94.0% vs 0.8%", fontsize=10, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.88)

    # Panel 2: Real OOD-Hard (T=28) 2D Flight Paths (Flat Crash vs Looped K=1 -> K=16 Soft Landing!)
    ax = axes[1]
    fl = case["flat"]
    l1 = case["looped_by_k"]["1"]
    l2 = case["looped_by_k"]["2"]
    l16 = case["looped_by_k"]["16"]
    ax.plot(fl["x"], fl["y"], "--", color="#f87171", lw=2.2, label="21.29M Flat (CRASH)")
    ax.plot(l1["x"], l1["y"], ":", color="#94a3b8", lw=1.8, label="2.50M Looped K=1 (miss)")
    ax.plot(l2["x"], l2["y"], "-.", color="#fbbf24", lw=1.8, alpha=0.85, label="2.50M Looped K=2")
    ax.plot(l16["x"], l16["y"], "-", color="#34d399", lw=2.8, label="2.50M Looped K=16 (SOFT LAND!)")
    # Landing pad
    ax.plot([-0.6, 0.6], [0, 0], color="#38bdf8", lw=5.5, solid_capstyle="round", label="Landing Pad (|x|<=0.6m)")
    ax.scatter([fl["x"][-1]], [fl["y"][-1]], color="#f87171", s=70, marker="x", zorder=6)
    ax.scatter([l16["x"][-1]], [l16["y"][-1]], color="#34d399", s=70, marker="o", zorder=6)
    ax.set_xlabel("Horizontal Position x (m)")
    ax.set_ylabel("Altitude y (m)")
    ax.set_title(f"2. Real Unseen OOD-Hard Flight (T=28, Wind Shear)\nLooping Bends Trajectory Straight Onto Pad!", fontsize=10, fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.88)

    # Panel 3: Exact Box-Matched Physical PARALLAX Zero-Shot Abort (0 impossible flights in training!)
    ax = axes[2]
    px = res["physical_parallax"]
    cats = ["ID\n(T=16)", "OOD-Med\n(T=22)", "OOD-Hard\n(T=28)"]
    px_x = np.arange(3)
    au = [px["id"]["abort_score"]["auroc"] * 100, px["ood_med"]["abort_score"]["auroc"] * 100, px["ood_hard"]["abort_score"]["auroc"] * 100]
    sol_r = [px["id"]["solvable_safe_rate"] * 100, px["ood_med"]["solvable_safe_rate"] * 100, px["ood_hard"]["solvable_safe_rate"] * 100]
    imp_r = [px["id"]["impossible_safe_rate"] * 100, px["ood_med"]["impossible_safe_rate"] * 100, px["ood_hard"]["impossible_safe_rate"] * 100]
    w = 0.27
    b1 = ax.bar(px_x - w, au, width=w, color="#a78bfa", label="Zero-Shot Abort AUROC (x100)")
    b2 = ax.bar(px_x, sol_r, width=w, color="#34d399", label="Solvable Twin (1.12 F_min) Land %")
    b3 = ax.bar(px_x + w, imp_r, width=w, color="#f87171", label="Impossible Twin (0.85 F_min) Land %")
    for rect in b1:
        ax.annotate(f"{rect.get_height()/100:.3f}", (rect.get_x() + rect.get_width() / 2, rect.get_height()), textcoords="offset points", xytext=(0, 4), ha="center", color="#a78bfa", fontsize=8, fontweight="bold")
    for rect in b2:
        ax.annotate(f"{rect.get_height():.0f}%", (rect.get_x() + rect.get_width() / 2, rect.get_height()), textcoords="offset points", xytext=(0, 4), ha="center", color="#34d399", fontsize=8, fontweight="bold")
    ax.set_xticks(px_x)
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Percent / AUROC (x100)")
    ax.set_title("3. Physical PARALLAX Zero-Shot Abort\n1.0000 AUROC Across All 3 Horizons (0 Imp. in Train!)", fontsize=10, fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.5, framealpha=0.88)

    fig.suptitle("PRE-NANO-020d: 2.50M Dimensionally-Invariant Looped Rocket Neural-MPC vs 21.29M Flat (Trained Only on T=10..16)", fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = pathlib.Path("assets/rocket_mpc_chart.png")
    plt.savefig(out, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


def make_gif(case: dict) -> None:
    """Render clean 3-panel animated SpaceX-style Rocket Landing GIF from real T=28 trajectories."""
    T = case["T"]
    fl = case["flat"]
    lp = case["looped_by_k"]["16"]
    im = case["parallax_imp"]
    wind = case["wind"]

    all_x = fl["x"] + lp["x"] + im["x"]
    all_y = fl["y"] + lp["y"] + im["y"]
    xmin, xmax = min(-2.5, min(all_x) - 1.2), max(2.5, max(all_x) + 1.2)
    ymax = max(12.5, max(all_y) + 1.5)

    frames = []
    plt.style.use("dark_background")
    for step in list(range(T + 1)) + [T] * 8:
        fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.2), dpi=110)
        fig.patch.set_facecolor("#0b0f17")
        panels = [
            ("21.29M Flat (8.5x Larger)\nOOD-Hard T=28: CRASHES!", fl, "#f87171", "CRASH"),
            ("2.50M Looped MPC (K=16)\nOOD-Hard T=28: SOFT LAND!", lp, "#34d399", "SAFE LANDING"),
            ("2.50M Physical PARALLAX\n0.85 F_min Twin: ZERO-SHOT ABORT!", im, "#fbbf24", "ABORT DETECTED"),
        ]
        for ax, (title, tr, col, tag) in zip(axes, panels):
            ax.set_facecolor("#0f172a")
            ax.set_xlim(xmin, xmax)
            ax.set_ylim(-0.9, ymax)
            ax.grid(True, alpha=0.14, linestyle="--")
            # Ground & Landing Pad
            ax.axhline(0.0, color="#475569", lw=1.5)
            ax.plot([-0.6, 0.6], [0.0, 0.0], color="#38bdf8", lw=5.5, solid_capstyle="round")
            # Wind indicator arrow at top
            w_now = wind[min(step, T - 1)]
            ax.annotate(
                "",
                xy=(0.0 + w_now * 2.2, ymax - 0.9),
                xytext=(0.0, ymax - 0.9),
                arrowprops=dict(arrowstyle="->", color="#94a3b8", lw=2.0),
            )
            ax.text(0.0, ymax - 0.5, f"wind={w_now:+.2f}", ha="center", va="bottom", fontsize=7.5, color="#94a3b8")

            # Flight trail
            ax.plot(tr["x"][: step + 1], tr["y"][: step + 1], "-", color=col, lw=2.4, alpha=0.9)
            rx, ry = tr["x"][step], tr["y"][step]
            # Rocket body + exhaust plume
            if step < T:
                ax_t, ay_t = tr["ax"][step], tr["ay"][step]
                if abs(ax_t) + ay_t > 0.05:
                    ax.plot([rx, rx - ax_t * 0.45], [ry, ry - ay_t * 0.55], color="#fb923c", lw=3.2, alpha=0.9)
            ax.scatter([rx], [ry], color="#f8fafc", edgecolor=col, s=75, marker="^", zorder=6, lw=1.6)

            # Fuel bar text
            f_now = tr["fuel"][step]
            ax.text(xmin + 0.3, ymax - 1.7, f"t={step*0.25:4.2f}s\nfuel={f_now:4.1f}", fontsize=7.8, color="#e2e8f0", family="monospace")

            if step >= T - 1:
                badge_col = "#34d399" if tag == "SAFE LANDING" else ("#fbbf24" if tag == "ABORT DETECTED" else "#f87171")
                ax.text(
                    0.5, 0.14, tag, transform=ax.transAxes, ha="center", va="center",
                    fontsize=9.5, fontweight="bold", color="#0b0f17",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_col, edgecolor="none"),
                )
            ax.set_title(title, fontsize=9.2, fontweight="bold", color=col)
            ax.set_xlabel("x (m)", fontsize=8)
        axes[0].set_ylabel("Altitude y (m)", fontsize=8)
        fig.suptitle(f"Nano-Recursion PRE-NANO-020d · Real Unseen T=28 Wind-Shear Flight (Case #{case['case_id']})", fontsize=10.8, fontweight="bold", y=0.99)
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(buf[:, :, :3]))
        plt.close(fig)

    out = pathlib.Path("assets/rocket_landing_demo.gif")
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=110, loop=0)
    print(f"Saved {out} ({len(frames)} frames, {out.stat().st_size/1024:.1f} KB)")


def main() -> None:
    res = json.loads(pathlib.Path("runs/pre_nano_020d_dim_inv_rocket_results.json").read_text())
    viz = json.loads(pathlib.Path("runs/rocket_viz_trajectories_020d.json").read_text())
    case = viz["cases"][0]
    make_chart(res, case)
    make_gif(case)


if __name__ == "__main__":
    main()
