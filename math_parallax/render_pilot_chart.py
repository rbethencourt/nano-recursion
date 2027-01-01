#!/usr/bin/env python3
"""Render crisp white-background 300-DPI Paper-2 Pilot chart for Math-PARALLAX v0.1."""
import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

summary = json.loads(pathlib.Path("math_parallax/pilot_summary_qwen4b.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=300)
fig.patch.set_facecolor("white")

# Panel A: Three Equal-Model Arms on Shuffled 48 Propositions
arms = [
    "Arm 1: Single-Pass\nQwen3-4B\n(No Verifier)",
    "Arm 2: One-Sided\nLean Prover\n(<=4 calls, avg 3.69)",
    "Arm 3: Dual-Sided\nProver-Refuter\n(<=4 calls, avg 3.52)",
]
x = np.arange(len(arms))
w = 0.25

proved_cert = [0.0, 5 / 48 * 100, 5 / 48 * 100]
refuted_cert = [0.0, 0.0, 6 / 48 * 100]
informal_only = [39 / 48 * 100, 0.0, 0.0]
sound_err = [9 / 48 * 100, 0.0, 0.0]  # 4 false-TRUE + 5 false-FALSE

b1 = ax1.bar(x - w, informal_only, width=w, color="#94a3b8", edgecolor="#334155", linewidth=0.8, label="Informal Correct (Uncertified)")
b2 = ax1.bar(x, proved_cert, width=w, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.8, label="Lean-Certified PROVED (P_true)")
b3 = ax1.bar(x, refuted_cert, width=w, bottom=proved_cert, color="#059669", edgecolor="#065f46", linewidth=0.8, label="Lean-Certified REFUTED (¬P_false)")
b4 = ax1.bar(x + w, sound_err, width=w, color="#dc2626", edgecolor="#7f1d1d", linewidth=0.8, label="False Claims / Hallucinations")

ax1.text(0 - w, 81.25 + 2.2, "81.3%\n(0 cert)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#334155")
ax1.text(0 + w, 18.75 + 2.2, "18.8%\n(4 FP, 5 FN)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#b91c1c")
ax1.text(1, 10.42 + 2.2, "10.4%\n(5/48)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e3a8a")
ax1.text(1 + w, 2.2, "0.0%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065f46")
ax1.text(2, 22.92 + 2.2, "22.9% (2.20x)\n(5P + 6R)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065f46")
ax1.text(2 + w, 2.2, "0.0%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#065f46")

ax1.set_xticks(x)
ax1.set_xticklabels(arms, fontsize=8.8)
ax1.set_ylabel("Share of 48 Shuffled Propositions (%)", fontweight="bold")
ax1.set_ylim(0, 102)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.set_title("A. Math-PARALLAX v0.1 Blind Pilot (Frozen Qwen3-4B)", fontweight="bold", pad=10)
ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#cbd5e1")

# Panel B: Per-Family Informal vs Formal Gap + Complementary Asymmetry
fams = [
    ("quadratic_completion", "Quadratic\n(6 twins)"),
    ("two_var_sum_of_squares", "2-Var SoS\n(4 twins)"),
    ("bilinear_diophantine", "Bilinear\n(4 twins)"),
    ("modular_quadratic_residue", "Mod QR\n(5 twins)"),
    ("perfect_square_barrier", "Non-Square\n(5 twins)"),
]
xf = np.arange(len(fams))
wf = 0.26
arm1_fam = []
arm3_p_fam = []
arm3_r_fam = []
for key, _ in fams:
    d = summary["by_family"][key]
    nt = d["n_twins"]
    arm1_fam.append(d["arm1_acc"] * 100)
    p_cnt = int(d["arm3_proved_true"].split("/")[0])
    r_cnt = int(d["arm3_refuted_false"].split("/")[0])
    arm3_p_fam.append(p_cnt / nt * 100)
    arm3_r_fam.append(r_cnt / nt * 100)

ax2.bar(xf - wf, arm1_fam, width=wf, color="#cbd5e1", edgecolor="#475569", linewidth=0.8, label="Arm 1 Informal Acc (%)")
ax2.bar(xf, arm3_p_fam, width=wf, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.8, label="Arm 3 Certified PROVED (% of P_true)")
ax2.bar(xf + wf, arm3_r_fam, width=wf, color="#059669", edgecolor="#065f46", linewidth=0.8, label="Arm 3 Certified REFUTED (% of P_false)")

for i in range(len(fams)):
    ax2.text(xf[i] - wf, arm1_fam[i] + 2.0, f"{arm1_fam[i]:.0f}%", ha="center", va="bottom", fontsize=7.8, color="#334155")
    if arm3_p_fam[i] > 0:
        ax2.text(xf[i], arm3_p_fam[i] + 2.0, f"{arm3_p_fam[i]:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1e3a8a")
    if arm3_r_fam[i] > 0:
        ax2.text(xf[i] + wf, arm3_r_fam[i] + 2.0, f"{arm3_r_fam[i]:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#065f46")

ax2.set_xticks(xf)
ax2.set_xticklabels([lbl for _, lbl in fams], fontsize=8.5)
ax2.set_ylabel("Accuracy / Certified Rate (%)", fontweight="bold")
ax2.set_ylim(0, 132)
ax2.set_yticks([0, 20, 40, 60, 80, 100])
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.set_title("B. The Informal-to-Formal Gap & Proof/Refute Asymmetry", fontweight="bold", pad=10)
ax2.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#cbd5e1", ncol=1)

plt.tight_layout()
out = pathlib.Path("math_parallax/math_parallax_pilot_chart.png")
plt.savefig(out, dpi=300, facecolor="white")
print(f"Saved {out}")
