"""Plot 5V benchmark centering YINHE CN-2 CS (118.0 g @ Q_SAFE_RET) vs Extended HOME / 90 g / 200 g / Optional R2."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ev_bal = ROOT / "balance" / "evidence"
ev_pad = ROOT / "paddle" / "evidence"

p2 = json.loads((ev_bal / "p2_5v_and_dr_summary.json").read_text(encoding="utf-8"))
cn2_5v = json.loads((ev_bal / "eval_cn2_5v.json").read_text(encoding="utf-8"))["results"]
cn2_cam = json.loads((ev_bal / "eval_cn2_cam.json").read_text(encoding="utf-8"))["results"]
r2_5v = json.loads((ev_bal / "eval_r2_5v.json").read_text(encoding="utf-8"))["results"]
drop5v = json.loads((ev_pad / "vertical_drop_hit_5v.json").read_text(encoding="utf-8"))["conditions"]

vc = p2["voltage_comparison_90g"]
ab = p2["dr_and_mass_ablation"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})

fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2), dpi=220)
fig.patch.set_facecolor("white")

# Panel A: 200-ep State-Space Balance @ 5V 0.876 N·m (Posture Rescue on CN-2 CS 118 g)
ax = axes[0]
labels = [
    "CN-2 118g\nQ_SAFE_RET",
    "CN-2 118g\nExt. HOME",
    "CN-2 118g\nQ_OPT+6°",
    "Bare Wood\n(90 g)",
    "Adult\n(200 g)",
]
s_vals = [
    100 * cn2_5v["cn2_safe_ret_5v_0876"]["success_rate"],
    100 * cn2_5v["cn2_extended_home_5v_0876"]["success_rate"],
    100 * cn2_5v["cn2_overdeep_opt_sag6_5v_0876"]["success_rate"],
    100 * vc["5v_0876_peak65_90g"]["success_rate"],
    100 * ab["paddle_200g_5v_0876"]["success_rate"],
]
cols_a = ["#D97706", "#DC2626", "#991B1B", "#2563EB", "#6B7280"]
x = np.arange(len(labels))
bars = ax.bar(x, s_vals, width=0.55, color=cols_a)
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8.3)
ax.set_ylim(0, 116)
ax.set_ylabel("200-Episode Survival (%)")
ax.set_title("A. 5V (0.876 N·m) Balance Survival (Zero Retrain)", fontweight="bold", pad=10)

# Panel B: Elbow Saturation (%) @ 5V 0.876 N·m
ax = axes[1]
b_labels = [
    "CN-2 118g\nQ_SAFE_RET",
    "CN-2 118g\nExt. HOME",
    "Opt. R2\n(46.9 g)",
    "Bare Wood\n(90 g @ HOME)",
    "Adult\n(200 g)",
]
sat_vals = [
    100 * cn2_5v["cn2_safe_ret_5v_0876"]["mean_sat_frac"],
    100 * cn2_5v["cn2_extended_home_5v_0876"]["mean_sat_frac"],
    100 * r2_5v["r2_136_5v_0876_peak65"]["mean_sat_frac"],
    100 * vc["5v_0876_peak65_90g"]["mean_sat_frac"],
    100 * ab["paddle_200g_5v_0876"]["mean_sat_frac"],
]
cols_b = ["#D97706", "#DC2626", "#059669", "#F59E0B", "#7F1D1D"]
xb = np.arange(len(b_labels))
bars = ax.bar(xb, sat_vals, width=0.55, color=cols_b)
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
ax.set_xticks(xb)
ax.set_xticklabels(b_labels, fontsize=8.3)
ax.set_ylim(0, 116)
ax.set_ylabel("Elbow Saturation Time (%)")
ax.set_title("B. Elbow Saturation @ 5V 65% (0.876 N·m)", fontweight="bold", pad=10)

# Panel C: CN-2 CS (118 g) Camera Closed-Loop & Dual-Face Drop-Hit @ 5V
ax = axes[2]
c_labels = [
    "Cam Loop\nRubber UP\n(120 ep)",
    "Cam Loop\nWood UP\n(120 ep)",
    "Drop-Hit\nFixed\n(>=5 hits)",
    "Drop-Hit\nRubber UP\n(>=5 hits)",
    "Drop-Hit\nWood 1.348\n(>=5 hits)",
    "Drop-Hit\nWood 0.876\n(>=5 hits)",
]
c_vals = [
    100 * cn2_cam["cn2_safe_ret_cam_rubber_0876"]["success_rate"],
    100 * cn2_cam["cn2_safe_ret_cam_wood_0876"]["success_rate"],
    100 * drop5v["cn2_wood_5v_fixed_paddle_control"]["ge5_rate"],
    100 * drop5v["cn2_rubber_5v_peak65_0876_active"]["ge5_rate"],
    100 * drop5v["cn2_wood_5v_stall_1348_active"]["ge5_rate"],
    100 * drop5v["cn2_wood_5v_peak65_0876_active"]["ge5_rate"],
]
cols_c = ["#DC2626", "#D97706", "#9CA3AF", "#F87171", "#2563EB", "#7C3AED"]
xc = np.arange(len(c_labels))
bars = ax.bar(xc, c_vals, width=0.56, color=cols_c)
for bar in bars:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
ax.set_xticks(xc)
ax.set_xticklabels(c_labels, fontsize=7.8)
ax.set_ylim(0, 116)
ax.set_ylabel("Success Rate (%)")
ax.set_title("C. CN-2 CS (118 g) Camera & 180° Flip Drop-Hit", fontweight="bold", pad=10)

fig.suptitle(
    "SO-101 5V Sim2Real Benchmark: Commercial YINHE CN-2 CS (118.0 g Short-Handle Penhold) @ Q_SAFE_RET (r=0.24 m)",
    fontsize=11.8,
    fontweight="bold",
    y=0.975,
)
fig.text(
    0.5,
    0.012,
    "Pure-CPU MuJoCo (Mesa llvmpipe). Zero-retrain controller.pt & estimator.pt at Q_SAFE_RET (grip_rot=-90 fixed); 50-seed 5V drop-hit compares Rubber UP vs 180° flipped 5-Ply Wood UP.",
    ha="center",
    fontsize=8.0,
    color="#4B5563",
)
fig.tight_layout(rect=[0, 0.045, 1, 0.925])
out = ev_bal / "p2_r2_vs_90g_vs_200g.png"
fig.savefig(out, dpi=220)
print("Saved", out)
