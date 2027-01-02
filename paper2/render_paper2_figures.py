#!/usr/bin/env python3
"""Render crisp white-background 300-DPI figures for Paper 2 (Math-PARALLAX v1.0)."""
import json
import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.9,
})

out_dir = pathlib.Path("paper2/figs")
out_dir.mkdir(parents=True, exist_ok=True)

qwen = json.loads(pathlib.Path("math_parallax/v1_0_runs/qwen4b/summary_qwen4b_v1_0.json").read_text())
spec = json.loads(pathlib.Path("math_parallax/v1_0_runs/summary_specialists_v1_0.json").read_text())
kim = spec["kimina_1_7b"]
goe = spec["goedel_8b"]

# =====================================================================
# FIG 1: Breaking Mathlib Lock-In & 1.7B -> 4B -> 8B Scaling + Equal-Budget Dominance
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.6), dpi=300)
fig.patch.set_facecolor("white")

# Panel A: Frozen 8-Shot vs Balanced VG-TTT across 1.7B -> 4B -> 8B
models = ["Kimina-Prover\n1.7B (4-bit)\n[Lean Spec.]", "Qwen3-Instruct\n4B (4-bit)\n[General LLM]", "Goedel-Prover-V2\n8B (4-bit)\n[Lean Spec.]"]
x = np.arange(len(models))
w = 0.34

frz_vals = [
    kim["frozen_8shot_dual"]["total_certified_acc"] * 100,
    qwen["arm2_frozen_8shot_dual"]["total_certified_acc"] * 100,
    goe["frozen_8shot_dual"]["total_certified_acc"] * 100,
]
ttt_p = [
    int(kim["vgttt_dual"]["proved_true"].split("/")[0]) / 200 * 100,
    int(qwen["arm4_vgttt_dual"]["proved_true"].split("/")[0]) / 200 * 100,
    int(goe["vgttt_dual"]["proved_true"].split("/")[0]) / 200 * 100,
]
ttt_r = [
    int(kim["vgttt_dual"]["refuted_false"].split("/")[0]) / 200 * 100,
    int(qwen["arm4_vgttt_dual"]["refuted_false"].split("/")[0]) / 200 * 100,
    int(goe["vgttt_dual"]["refuted_false"].split("/")[0]) / 200 * 100,
]
ttt_tot = [p + r for p, r in zip(ttt_p, ttt_r)]
ttt_calls = [
    kim["vgttt_dual"]["avg_lean_calls"],
    qwen["arm4_vgttt_dual"]["avg_lean_calls"],
    goe["vgttt_dual"]["avg_lean_calls"],
]
ttt_twins = [11, 27, 34]

ax1.bar(x - w/2, frz_vals, width=w, color="#cbd5e1", edgecolor="#475569", linewidth=0.9, label="Frozen 8-Shot Dual-Sided (Zero LoRA)")
ax1.bar(x + w/2, ttt_p, width=w, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.9, label="Balanced VG-TTT: Certified PROVED")
ax1.bar(x + w/2, ttt_r, width=w, bottom=ttt_p, color="#059669", edgecolor="#065f46", linewidth=0.9, label="Balanced VG-TTT: Certified REFUTED")

for i in range(len(models)):
    lbl_f = f"{frz_vals[i]:.1f}%" + ("\n(Lock-In)" if frz_vals[i] == 0 else "")
    ax1.text(x[i] - w/2, frz_vals[i] + 1.5, lbl_f, ha="center", va="bottom", fontsize=7.8,
             color="#b91c1c" if frz_vals[i] == 0 else "#334155", fontweight="bold" if frz_vals[i] == 0 else "normal")
    ax1.text(x[i] + w/2, ttt_tot[i] + 1.5, f"{ttt_tot[i]:.1f}%\n({ttt_twins[i]} twins)\n{ttt_calls[i]:.2f} calls",
             ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#065f46")

ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=8.4)
ax1.set_ylabel("Lean-Certified Accuracy on 200 Held-Out Props (%)", fontweight="bold")
ax1.set_ylim(0, 78)
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.set_title("(a) Breaking Mathlib Lock-In & 1.7B -> 4B -> 8B Scaling", fontweight="bold", fontsize=10.2, pad=10)
ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#cbd5e1")

# Panel B: Equal-Budget Dominance (One-Sided vs Dual-Sided + Single-Pass Hallucinations)
arms = [
    "Qwen3-4B\nSingle-Pass\n(No Lean)",
    "Qwen3-4B\nOne-Sided\n(3.10 calls)",
    "Qwen3-4B\nDual-Sided\n(2.66 calls)",
    "Goedel-8B\nOne-Sided\n(3.04 calls)",
    "Goedel-8B\nDual-Sided\n(2.50 calls)",
]
xb = np.arange(len(arms))
wb = 0.52
b_p = [0.0, 30.5, 30.0, 32.0, 32.0]
b_r = [0.0, 0.0, 22.0, 0.0, 27.0]
b_err = [25.0, 0.0, 0.0, 0.0, 0.0]

ax2.bar(xb, b_p, width=wb, color="#2563eb", edgecolor="#1e3a8a", linewidth=0.9, label="Certified PROVED (P_true)")
ax2.bar(xb, b_r, width=wb, bottom=b_p, color="#059669", edgecolor="#065f46", linewidth=0.9, label="Certified REFUTED (¬P_false)")
ax2.bar(xb, b_err, width=wb, color="#dc2626", edgecolor="#7f1d1d", linewidth=0.9, label="False-TRUE Hallucinations (on P_false)")

annots = [
    (0, 25.0, "25.0% FP\n(0% cert)", "#b91c1c"),
    (1, 30.5, "30.5%\n(0 twins)", "#1e3a8a"),
    (2, 52.0, "52.0% (+21.5pp)\n(27 twins, 0% err)", "#065f46"),
    (3, 32.0, "32.0%\n(0 twins)", "#1e3a8a"),
    (4, 59.0, "59.0% (+27.0pp)\n(34 twins, 0% err)", "#065f46"),
]
for idx, val, txt, col in annots:
    ax2.text(idx, val + 1.8, txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=col)

ax2.set_xticks(xb)
ax2.set_xticklabels(arms, fontsize=8.0)
ax2.set_ylabel("Share of 200 Props / False-TRUE Rate (%)", fontweight="bold")
ax2.set_ylim(0, 78)
ax2.grid(axis="y", linestyle="--", alpha=0.35)
ax2.set_title("(b) Equal-Budget Dominance (<=4 Calls, 0% Soundness Err)", fontweight="bold", fontsize=10.2, pad=10)
ax2.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", edgecolor="#cbd5e1")

plt.tight_layout(w_pad=2.4)
plt.savefig(out_dir / "fig1_scaling_mathlib_unlock.png", dpi=300, facecolor="white")
plt.close()

# =====================================================================
# FIG 2: 8-Family x 3-Model Per-Family Heatmap (Proved vs Refuted vs Full Twins)
# =====================================================================
fams_order = [
    ("quadratic_completion", "Quadratic\nCompletion (14)"),
    ("two_var_sum_of_squares", "2-Var Sum of\nSquares (12)"),
    ("scaled_quadratic_bound", "Scaled\nQuadratic (12)"),
    ("modular_quadratic_residue", "Modular QR\n(14)"),
    ("oblong_modular_residue", "Oblong Mod\n(12)"),
    ("perfect_square_barrier", "Non-Square\nBarrier (12)"),
    ("shifted_cube_barrier", "Non-Cube\nBarrier (12)"),
    ("bilinear_diophantine", "Bilinear\nDiophantine (12)"),
]
model_dicts = [
    ("Kimina-1.7B\nVG-TTT", kim["vgttt_dual"]["by_family"]),
    ("Qwen3-4B\nVG-TTT", qwen["arm4_vgttt_dual"]["by_family"]),
    ("Goedel-8B\nVG-TTT", goe["vgttt_dual"]["by_family"]),
]

mat_p = np.zeros((3, 8))
mat_r = np.zeros((3, 8))
txt_p = [[""] * 8 for _ in range(3)]
txt_r = [[""] * 8 for _ in range(3)]

for r_i, (_, fdict) in enumerate(model_dicts):
    for c_i, (fkey, _) in enumerate(fams_order):
        d = fdict[fkey]
        nt = d["n_twins"]
        mat_p[r_i, c_i] = d["proved"] / nt * 100
        mat_r[r_i, c_i] = d["refuted"] / nt * 100
        txt_p[r_i][c_i] = f"{d['proved']}/{nt}\n({mat_p[r_i, c_i]:.0f}%)"
        txt_r[r_i][c_i] = f"{d['refuted']}/{nt}\n({mat_r[r_i, c_i]:.0f}%)"

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.8, 5.6), dpi=300, sharex=True)
fig.patch.set_facecolor("white")

im1 = ax1.imshow(mat_p, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax1.set_yticks(range(3))
ax1.set_yticklabels([m[0] for m in model_dicts], fontsize=8.8, fontweight="bold")
ax1.set_title("(a) Lean-Certified Proofs on True Twins (P_true) Across All 8 Mathematical Families", fontweight="bold", fontsize=10.2, pad=8)
for r_i in range(3):
    for c_i in range(8):
        col = "white" if mat_p[r_i, c_i] >= 55 else "#1e293b"
        ax1.text(c_i, r_i, txt_p[r_i][c_i], ha="center", va="center", fontsize=8.1, fontweight="bold", color=col)

im2 = ax2.imshow(mat_r, cmap="Greens", vmin=0, vmax=100, aspect="auto")
ax2.set_yticks(range(3))
ax2.set_yticklabels([m[0] for m in model_dicts], fontsize=8.8, fontweight="bold")
ax2.set_xticks(range(8))
ax2.set_xticklabels([f[1] for f in fams_order], fontsize=8.2)
ax2.set_title("(b) Lean-Certified Refutations on Minimal-Edit False Twins (¬P_false) Across All 8 Families", fontweight="bold", fontsize=10.2, pad=8)
for r_i in range(3):
    for c_i in range(8):
        col = "white" if mat_r[r_i, c_i] >= 55 else "#1e293b"
        ax2.text(c_i, r_i, txt_r[r_i][c_i], ha="center", va="center", fontsize=8.1, fontweight="bold", color=col)

plt.tight_layout(h_pad=1.6)
plt.savefig(out_dir / "fig2_family_heatmap.png", dpi=300, facecolor="white")
plt.close()

# =====================================================================
# FIG 3: Replay-Buffer Ablation (Curing Overfit & Modular Forgetting) + Self-Play Compute Curve
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300)
fig.patch.set_facecolor("white")

# Panel A: LoRA TTT Regime Comparison (Qwen3-4B)
regimes = [
    "Aggressive 10-Seed\nWarmup (60 it, 1.5e-4)\n[PRE-027 Overfit]",
    "Unbalanced Replay\n(25 it, 3e-5, no anc)\n[PRE-027b v0.1]",
    "Balanced Replay\n(16x2 anc + self-play)\n[PRE-028 v1.0]",
]
xr = np.arange(len(regimes))
wr = 0.25
quad_p = [0.0, 100.0, 100.0]
mod_p = [0.0, 0.0, 92.9]     # 13/14 modqr (and 12/12 oblong = 100%!)
tot_c = [0.0, 52.1, 52.0]

ax1.bar(xr - wr, quad_p, width=wr, color="#7c3aed", edgecolor="#4c1d95", linewidth=0.9, label="Quadratic Proofs (%)")
ax1.bar(xr, mod_p, width=wr, color="#0284c7", edgecolor="#0c4a6e", linewidth=0.9, label="Modular QR Proofs (Retention %)")
ax1.bar(xr + wr, tot_c, width=wr, color="#059669", edgecolor="#065f46", linewidth=0.9, label="Overall Certified Acc (%)")

for i in range(3):
    ax1.text(xr[i] - wr, quad_p[i] + 2.0, f"{quad_p[i]:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#4c1d95")
    ax1.text(xr[i], mod_p[i] + 2.0, f"{mod_p[i]:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0c4a6e")
    ax1.text(xr[i] + wr, tot_c[i] + 2.0, f"{tot_c[i]:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#065f46")

ax1.annotate("High modular retention\n(13/14 = 92.9% vs 14/14 frozen)", xy=(2.0, 95.0), xytext=(1.45, 118),
             arrowprops=dict(arrowstyle="->", color="#0c4a6e", lw=1.3),
             fontsize=7.6, fontweight="bold", color="#0c4a6e", ha="center")

ax1.set_xticks(xr)
ax1.set_xticklabels(regimes, fontsize=8.0)
ax1.set_ylabel("Certified Rate (%)", fontweight="bold")
ax1.set_ylim(0, 134)
ax1.set_yticks([0, 20, 40, 60, 80, 100])
ax1.grid(axis="y", linestyle="--", alpha=0.35)
ax1.set_title("(a) Replay-Buffer Design Ablation (Qwen3-4B)", fontweight="bold", fontsize=10.2, pad=10)
ax1.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#cbd5e1")

# Panel B: Zero-Label Stream Yield vs Held-Out Full Twins & Verifier Calls across 1.7B -> 4B -> 8B
scales = [1.7, 4.0, 8.0]
stream_yield = [19/80*100, 42/80*100, 47/80*100]
held_twins = [11.0, 27.0, 34.0]
avg_calls = [3.08, 2.66, 2.50]

l1 = ax2.plot(scales, stream_yield, marker="o", linewidth=2.3, markersize=7, color="#2563eb", label="Unlabeled Stream Self-Play Yield (%)")
l2 = ax2.plot(scales, held_twins, marker="s", linewidth=2.3, markersize=7, color="#7c3aed", label="Held-Out Full Twins Resolved (/100)")
ax2.set_xlabel("Model Scale (Billion Parameters, 4-bit MLX)", fontweight="bold")
ax2.set_ylabel("Self-Play Yield / Full-Twin Resolution (%)", fontweight="bold", color="#1e293b")
ax2.set_xticks(scales)
ax2.set_xticklabels(["1.7B\n(Kimina)", "4.0B\n(Qwen3)", "8.0B\n(Goedel)"], fontsize=8.6)
ax2.set_ylim(0, 72)
ax2.grid(True, linestyle="--", alpha=0.35)

for sc, sy, ht in zip(scales, stream_yield, held_twins):
    ax2.text(sc, sy + 2.2, f"{sy:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1d4ed8")
    y_ht = ht + 2.2 if sc == 8.0 else ht - 4.8
    va_ht = "bottom" if sc == 8.0 else "top"
    ax2.text(sc, y_ht, f"{ht:.0f}/100", ha="center", va=va_ht, fontsize=8.0, fontweight="bold", color="#6d28d9")

ax2_r = ax2.twinx()
l3 = ax2_r.plot(scales, avg_calls, marker="^", linestyle="--", linewidth=2.0, markersize=7, color="#059669", label="Avg Lean Calls per Prop (Lower = Faster)")
ax2_r.set_ylabel("Avg Lean Verifier Calls (<=4 cap)", fontweight="bold", color="#065f46")
ax2_r.set_ylim(2.0, 3.6)
ax2_r.tick_params(axis="y", labelcolor="#065f46")
for sc, ac in zip(scales, avg_calls):
    if sc == 8.0:
        ax2_r.text(sc, ac - 0.11, f"{ac:.2f}", ha="center", va="top", fontsize=7.9, fontweight="bold", color="#065f46")
    else:
        ax2_r.text(sc + 0.22, ac + 0.04, f"{ac:.2f}", ha="left", va="bottom", fontsize=7.9, fontweight="bold", color="#065f46")

lines = l1 + l2 + l3
labels_leg = [l.get_label() for l in lines]
ax2.legend(lines, labels_leg, loc="upper left", fontsize=7.3, frameon=True, facecolor="white", edgecolor="#cbd5e1")
ax2.set_title("(b) Self-Play Yield, Full Twins, & Compute Scaling", fontweight="bold", fontsize=10.2, pad=10)

plt.tight_layout(w_pad=2.4)
plt.savefig(out_dir / "fig3_replay_ablation.png", dpi=300, facecolor="white")
plt.close()

print("Saved all 3 Paper 2 figures cleanly to paper2/figs/!")
