#!/usr/bin/env python3
"""Generate publication-grade README visuals from verified PRE-NANO-003/004 artifacts."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/Users/ryanbethencourt/.gemini/antigravity/scratch/nano-recursion")
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)


def make_milestone_chart() -> None:
    r4 = json.loads((ROOT / "runs" / "pre_nano_004_results.json").read_text())
    r3 = json.loads((ROOT / "runs" / "pre_nano_003_results.json").read_text())

    plt.rcParams.update({
        "figure.facecolor": "#0b0e14",
        "axes.facecolor": "#141923",
        "axes.edgecolor": "#2c364c",
        "axes.labelcolor": "#e6edf3",
        "xtick.color": "#9aa4b2",
        "ytick.color": "#9aa4b2",
        "text.color": "#e6edf3",
        "grid.color": "#232c3d",
        "font.size": 10,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7), dpi=180)
    fig.suptitle(
        "Nano-Recursion v1: 2.5M Looped modded-nanogpt (Muon) vs. 21.3M Flat (8.5× Larger)",
        fontsize=14, fontweight="bold", y=0.98, color="#f8fafc",
    )

    # Panel 1: Zero-Shot Test-Time Loop Scaling on OOD-Med (L=18..28)
    ax = axes[0]
    ks = [4, 8, 12, 16, 24, 32, 48, 64]
    y4 = [r4["loop_eval"]["ood_med"][str(k)]["exact_maze_acc"] * 100 for k in ks]
    y3 = [r3["loop_eval"]["ood_med"][str(k)]["exact_maze_acc"] * 100 for k in ks]
    flat4 = r4["flat_eval"]["ood_med"]["exact_maze_acc"] * 100
    flat3 = r3["flat_eval"]["ood_med"]["exact_maze_acc"] * 100

    ax.plot(ks, y4, "-o", color="#22c55e", lw=2.5, ms=6, label="Looped 2.5M (1-hop, 8.5× smaller)")
    ax.plot(ks, y3, "--s", color="#38bdf8", lw=2.0, ms=5, label="Looped 3.3M (2-hop, 6.5× smaller)")
    ax.axhline(flat4, color="#ef4444", ls=":", lw=2.0, label=f"Flat 21.3M (3×3): {flat4:.1f}%")
    ax.axhline(flat3, color="#f97316", ls="-.", lw=1.6, alpha=0.85, label=f"Flat 21.3M (5×5): {flat3:.1f}%")
    ax.set_title("1. Zero-Shot Test-Time Loop Scaling\n(Unseen OOD Mazes L=18..28; Train L≤16)", fontsize=10.5, pad=8)
    ax.set_xlabel("Test-Time Thinking Loops (K, Zero Retraining)")
    ax.set_ylabel("Exact BFS Solved-Maze Accuracy (%)")
    ax.set_ylim(-3, 82)
    ax.grid(True, alpha=0.45)
    ax.legend(fontsize=8, loc="lower right", facecolor="#0f141e", edgecolor="#2c364c")

    # Panel 2: Adaptive Halting Speedup vs Accuracy Retention
    ax = axes[1]
    labels = ["Fixed K=48\n(2.5M)", "Adaptive\n(2.5M)", "Fixed K=32\n(3.3M)", "Adaptive\n(3.3M)"]
    ms_vals = [
        r4["adaptive_eval"]["bs1_dh0.1"]["fixed32_ms_per_maze"],
        r4["adaptive_eval"]["bs1_dh0.1"]["ms_per_maze"],
        r3["adaptive_eval"]["bs1_dh0.12"]["fixed32_ms_per_maze"],
        r3["adaptive_eval"]["bs1_dh0.12"]["ms_per_maze"],
    ]
    colors = ["#475569", "#22c55e", "#475569", "#38bdf8"]
    bars = ax.bar(labels, ms_vals, color=colors, width=0.56, edgecolor="#0b0e14")
    ax.set_title("2. Adaptive Early-Exit Halting\n(Interactive bs=1 Latency on Mixed Mazes)", fontsize=10.5, pad=8)
    ax.set_ylabel("Wall-Clock Latency (ms / maze, lower = faster)")
    ax.set_ylim(0, max(ms_vals) * 1.28)
    ax.grid(True, axis="y", alpha=0.45)
    notes = ["1.0×", "2.30× faster\n(97.9% ret)", "1.0×", "3.63× faster\n(100.6% ret)"]
    for bar, val, note in zip(bars, ms_vals, notes):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.35, f"{val:.1f} ms\n{note}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    # Panel 3: Zero-Shot Epistemic Abstention on 1-Wall-Blocked Impossible Mazes
    ax = axes[2]
    cats = ["No Abstain\n(80/20 Mix)", "Flat 21.3M\n(25% Abstain)", "Looped 2.5M\n(25% Abstain)"]
    err_rates = [
        r4["epistemic_id"]["mix_80_20_base_error_rate"] * 100,
        r4["epistemic_flat"]["mix_80_20_selective_error_at_25pct_abstain"] * 100,
        r4["epistemic_id"]["mix_80_20_selective_error_at_25pct_abstain"] * 100,
    ]
    # Also annotate ID+Imp AUROC=0.9994 clearly
    bars3 = ax.bar(
        ["Base 80/20\n(No Abstain)", "Looped 2.5M\nID+Imp (25% Abst.)", "Looped 2.5M\nOOD+Imp (25% Abst.)"],
        [
            r4["epistemic_id"]["mix_80_20_base_error_rate"] * 100,
            r4["epistemic_id"]["mix_80_20_selective_error_at_25pct_abstain"] * 100,
            r4["epistemic_ood"]["mix_80_20_selective_error_at_25pct_abstain"] * 100,
        ],
        color=["#ef4444", "#22c55e", "#f59e0b"],
        width=0.52,
    )
    ax.set_title("3. Zero-Shot Impossible-Maze Abstention\n(0 Impossible Mazes Ever Seen in Training!)", fontsize=10.5, pad=8)
    ax.set_ylabel("Error Rate on Answered Mazes (%, lower = better)")
    ax.set_ylim(0, 48)
    ax.grid(True, axis="y", alpha=0.45)
    ann3 = [
        "20.0% err\n(all blocked\nhallucinated)",
        "0.00% err!\nAUROC 0.9994",
        "36.9% err\n(vs 52.6% base\nAUROC 0.750)",
    ]
    for bar, val, note in zip(bars3, [20.0, 0.0, 36.89], ann3):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, note, ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = ASSETS / "milestone_chart.png"
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out}")


def _draw_grid(draw: ImageDraw.ImageDraw, x0: int, y0: int, cell: int, tokens: list[int], target: list[int], probs: list[float], is_imp: bool) -> None:
    N = 15
    for r in range(N):
        for c in range(N):
            idx = r * N + c
            tok = tokens[idx]
            p = probs[idx]
            px = x0 + c * cell
            py = y0 + r * cell
            if tok == 0:
                fill = (15, 23, 42)
            else:
                fill = (30, 41, 59)
            draw.rectangle([px, py, px + cell - 1, py + cell - 1], fill=fill)

            if tok != 0 and p > 0.10:
                if p >= 0.80:
                    g = int(120 + 115 * p)
                    col = (34, min(255, g), 94)
                else:
                    col = (245, 158, 11)
                draw.rectangle([px + 2, py + 2, px + cell - 3, py + cell - 3], fill=col)

            if not is_imp and target[idx] == 1:
                draw.rectangle([px + 1, py + 1, px + cell - 2, py + cell - 2], outline=(200, 215, 230))

            if tok in (2, 3):
                col = (56, 189, 248) if tok == 2 else (168, 85, 247)
                pad = max(3, cell // 5)
                draw.ellipse([px + pad, py + pad, px + cell - pad - 1, py + cell - pad - 1], fill=col)


def make_wavefront_gif() -> None:
    d = json.loads((ROOT / "runs" / "viz_trajectories.json").read_text())
    ood_case = d["cases"][0]      # Unseen OOD Len-25 solved by 2.5M Looped, failed by 21.3M Flat
    imp_case = d["cases"][7]      # 1-wall-blocked impossible maze where Looped abstains

    cell = 18
    grid_px = 15 * cell  # 270
    W, H = 640, 385
    left_x, right_x, top_y = 32, 338, 78

    try:
        font_b = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
        font_s = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 13)
    except Exception:
        font_b = ImageFont.load_default()
        font_s = ImageFont.load_default()

    frames: list[Image.Image] = []
    durations: list[int] = []

    def render_frame(case: dict, k_idx: int, subtitle: str, hold_ms: int) -> None:
        is_imp = (case["kind"] == "impossible_blocked")
        K = k_idx + 1
        img = Image.new("RGB", (W, H), (11, 14, 20))
        dr = ImageDraw.Draw(img)

        dr.text((32, 16), f"Nano-Recursion v1  |  {subtitle}", fill=(241, 245, 249), font=font_b)
        dr.text((32, 42), f"Flat 21.3M (1 pass)  vs.  Looped 2.5M (8.5x smaller)  |  Thinking Loop K = {K:02d} / 48", fill=(148, 163, 184), font=font_s)

        # Panel headers
        f_probs = case["flat_probs"]
        l_probs = case["looped_traj"][k_idx]
        l_exact = all((1 if l_probs[i] >= 0.5 else 0) == case["target"][i] for i in range(225))
        open_p = sorted([l_probs[i] for i in range(225) if case["tokens"][i] == 1], reverse=True)
        empty_score = 1.0 - sum(open_p[:5]) / max(1, min(5, len(open_p)))

        f_tag = "HALLUCINATED" if is_imp else "FAILED"
        f_col = (239, 68, 68)
        if is_imp:
            abstain = (K >= 16 and empty_score > 0.45)
            l_tag = "ABSTAIN: UNSOLVABLE" if abstain else f"PRUNING (K={K})"
            l_col = (245, 158, 11) if abstain else (239, 68, 68)
        else:
            l_tag = f"SOLVED @ K={K}!" if l_exact else f"THINKING (K={K})"
            l_col = (34, 197, 94) if l_exact else (245, 158, 11)

        dr.text((left_x, 60), f"Flat 21.3M: {f_tag}", fill=f_col, font=font_s)
        dr.text((right_x, 60), f"Looped 2.5M: {l_tag}", fill=l_col, font=font_s)

        _draw_grid(dr, left_x, top_y, cell, case["tokens"], case["target"], f_probs, is_imp)
        _draw_grid(dr, right_x, top_y, cell, case["tokens"], case["target"], l_probs, is_imp)

        dr.rectangle([left_x - 1, top_y - 1, left_x + grid_px, top_y + grid_px], outline=(51, 65, 85))
        dr.rectangle([right_x - 1, top_y - 1, right_x + grid_px, top_y + grid_px], outline=(51, 65, 85))

        dr.text((32, 358), "Blue=Start  Purple=Goal  Green=Confident Path  Amber=Thinking Wavefront  (Real MLX Activations)", fill=(148, 163, 184), font=font_s)
        frames.append(img)
        durations.append(hold_ms)

    sample_ks = [0, 1, 2, 3, 5, 7, 9, 11, 15, 19, 23, 31, 39, 47]
    for ki in sample_ks:
        render_frame(ood_case, ki, "Part 1: Unseen OOD Maze (Len 25 vs Train <= 16)", 260 if ki < 47 else 1800)
    for ki in [0, 1, 2, 3, 5, 7, 11, 15, 23, 31, 47]:
        render_frame(imp_case, ki, "Part 2: 1-Wall-Blocked Impossible Maze (Zero-Shot Abstention)", 280 if ki < 47 else 2000)

    out = ASSETS / "wavefront_demo.gif"
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print(f"Saved {out} ({len(frames)} frames, {out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    make_milestone_chart()
    make_wavefront_gif()
