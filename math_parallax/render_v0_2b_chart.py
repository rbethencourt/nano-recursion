#!/usr/bin/env python3
"""Render crisp white-background 300-DPI Paper-2 VG-TTT Breakthrough Ladder chart."""
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.8,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=300)
fig.patch.set_facecolor("white")

# Panel A: Full 5-Arm Equal-Budget Ladder on Held-Out 48 Shuffled Propositions
labels = [
    "Frozen\nOne-Sided\n(PRE-026)",
    "Frozen\nDual-Sided\n(PRE-026)",
    "Frozen 5-Shot\nDual-Sided\n(Arm A)",
    "VG-TTT LoRA\nOne-Sided\n(Arm B)",
    "VG-TTT LoRA\nDual-Sided\n(Arm C)",
]
proved = np.array([5, 5, 6, 10, 10]) / 48 * 100
refuted = np.array([0, 6, 15, 0, 15]) / 48 * 100
calls = [3.69, 3.52, 3.00, 3.40, 2.79]
full_twins = [0, 0, 5, 0, 10]
x = np.arange(len(labels))
w = 0.56

ax1.bar(x, proved, width=w, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.9, label="Lean-Certified PROVED (P_true)")
ax1.bar(x, refuted, width=w, bottom=proved, color="#059669", edgecolor="#065f46", linewidth=0.9, label="Lean-Certified REFUTED (¬P_false)")

for i in range(len(labels)):
    tot = proved[i] + refuted[i]
    txt = f"{tot:.1f}%\n({int(round(tot*48/100))}/48)\n{calls[i]:.2f} calls"
    color = "#065f46" if i == 4 else "#1e293b"
    weight = "bold" if i in (2, 4) else "normal"
    ax1.text(x[i], tot + 1.8, txt, ha="center", va="bottom", fontsize=8.0, fontweight=weight, color=color)

ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=8.2)
ax1.set_ylabel("Lean-Certified Accuracy on Held-Out 48 (%)", fontweight="bold")
ax1.set_ylim(0, 72)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.set_title("A. Math-PARALLAX Ladder (Qwen3-4B, <=4 Calls, 0% Err)", fontweight="bold", fontsize=10.2, pad=10)
ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#cbd5e1")

# Panel B: Full-Twin Mechanical Resolution (BOTH P_true PROVED & P_false REFUTED)
fams = [
    "Quadratic\n(6 twins)",
    "2-Var SoS\n(4 twins)",
    "Non-Square\n(5 twins)",
    "Mod QR\n(5 twins)",
    "Bilinear\n(4 twins)",
    "ALL TWINS\n(24 total)",
]
# Full twins resolved (%) for Arm A (Frozen 5-Shot) vs Arm C (VG-TTT 19.2s LoRA)
arm_a_pct = [1/6*100, 4/4*100, 0/5*100, 0/5*100, 0/4*100, 5/24*100]
arm_c_pct = [6/6*100, 4/4*100, 0/5*100, 0/5*100, 0/4*100, 10/24*100]
arm_a_lbl = ["1/6", "4/4", "0/5", "0/5", "0/4", "5/24"]
arm_c_lbl = ["6/6", "4/4", "0/5", "0/5", "0/4", "10/24"]

xf = np.arange(len(fams))
wf = 0.34
ax2.bar(xf - wf/2, arm_a_pct, width=wf, color="#94a3b8", edgecolor="#475569", linewidth=0.9, label="Arm A: Frozen 5-Shot Dual-Sided (5/24)")
ax2.bar(xf + wf/2, arm_c_pct, width=wf, color="#7c3aed", edgecolor="#4c1d95", linewidth=0.9, label="Arm C: +19.2s Zero-Label VG-TTT LoRA (10/24, 2.0x)")

for i in range(len(fams)):
    if arm_a_pct[i] > 0:
        ax2.text(xf[i] - wf/2, arm_a_pct[i] + 2.0, arm_a_lbl[i], ha="center", va="bottom", fontsize=8.0, color="#334155")
    if arm_c_pct[i] > 0:
        ax2.text(xf[i] + wf/2, arm_c_pct[i] + 2.0, arm_c_lbl[i], ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#4c1d95")

ax2.axvline(4.5, color="#94a3b8", linestyle=":", linewidth=1.2)
ax2.set_xticks(xf)
ax2.set_xticklabels(fams, fontsize=8.1)
ax2.set_ylabel("Full-Twin Mechanical Resolution (%)", fontweight="bold")
ax2.set_ylim(0, 126)
ax2.set_yticks([0, 20, 40, 60, 80, 100])
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.set_title("B. Full-Twin Resolution (P_true Proved & P_false Refuted)", fontweight="bold", fontsize=10.2, pad=10)
ax2.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#cbd5e1")

plt.tight_layout(w_pad=2.4)
out = pathlib.Path("math_parallax/math_parallax_v0_2b_vgttt_chart.png")
plt.savefig(out, dpi=300, facecolor="white")
print(f"Saved {out}")
