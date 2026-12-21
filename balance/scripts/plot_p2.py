"""Generate clean P2 figure from balance/evidence/p2_5v_and_dr_summary.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    summary = json.loads((root / "evidence" / "p2_5v_and_dr_summary.json").read_text(encoding="utf-8"))
    by_name = {}
    for val in summary.values():
        if isinstance(val, dict):
            for k, v in val.items():
                if isinstance(v, dict) and "success_rate" in v:
                    by_name[k] = v

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 180,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))

    # Left panel: 200-seed success rate across torque limits (90g vs 200g)
    labels = [
        "3.35 N·m\n(Upstream)",
        "12V\n(2.94)",
        "7.4V\n(1.91)",
        "5V Stall\n(1.348)",
        "5V 65%\n(0.876)",
        "5V Cont\n(0.350)",
    ]
    g90 = [
        by_name["baseline_335_dr"]["success_rate"] * 100,
        by_name["12v_294_fixed"]["success_rate"] * 100,
        by_name["74v_191_fixed"]["success_rate"] * 100,
        by_name["5v_1348_fixed_90g"]["success_rate"] * 100,
        by_name["5v_0876_peak65_90g"]["success_rate"] * 100,
        by_name["5v_0350_cont_90g"]["success_rate"] * 100,
    ]
    g200 = [
        by_name["paddle_200g_335"]["success_rate"] * 100,
        by_name["paddle_200g_12v_294"]["success_rate"] * 100,
        by_name["paddle_200g_74v_191"]["success_rate"] * 100,
        by_name["paddle_200g_5v_1348"]["success_rate"] * 100,
        by_name["paddle_200g_5v_0876"]["success_rate"] * 100,
        0.0,  # 200g at 0.350 N·m cannot lift static wrist floor (0.626 N·m > 0.350 N·m)
    ]

    x = np.arange(len(labels))
    w = 0.38
    b1 = ax1.bar(x - w / 2, g90, w, label="90 g Paddle (Upstream Baseline)", color="#0d6efd")
    b2 = ax1.bar(x + w / 2, g200, w, label="200 g Paddle (Unrandomized by DR)", color="#ff4733")

    for idx_grp, bars in enumerate((b1, b2)):
        dx = -0.02 if idx_grp == 0 else 0.02
        for bar in bars:
            val = bar.get_height()
            txt = f"{val:.1f}%" if val not in (0.0, 100.0) else f"{val:.0f}%"
            ax1.text(
                bar.get_x() + bar.get_width() / 2 + dx,
                val + 1.8,
                txt,
                ha="center",
                va="bottom",
                fontsize=6.9,
                fontweight="bold",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 122)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("200-Episode Balance Success Rate (%)")
    ax1.set_title("Matched 200-Seed Success: 5V Cliff at 200 g Paddle")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95)

    # Right panel: DR & paddle-mass ablation mean peak elbow/wrist torque
    ab_keys = [
        ("dr_full_90g_335", "Full DR\n(90 g)"),
        ("no_ball_noise_90g", "No Ball\nNoise"),
        ("paddle_150g_335", "150 g\nPaddle"),
        ("paddle_200g_335", "200 g\nPaddle"),
        ("no_domain_rand_90g", "No DR\n(Clean)"),
        ("no_servo_rand_90g", "No Servo\nRand"),
    ]
    elbow = [by_name[k]["mean_elbow_peak_nm"] for k, _ in ab_keys]
    wrist = [by_name[k]["mean_wrist_peak_nm"] for k, _ in ab_keys]
    ab_labels = [lbl for _, lbl in ab_keys]

    x2 = np.arange(len(ab_keys))
    e_bars = ax2.bar(x2 - w / 2, elbow, w, label="Mean Peak Elbow Torque", color="#ff7f11")
    w_bars = ax2.bar(x2 + w / 2, wrist, w, label="Mean Peak Wrist Torque", color="#28c744")

    ax2.axhline(0.876, color="#ff7f11", linestyle="--", linewidth=1.4, label="5V 65% (0.876 N·m)", zorder=2)
    ax2.axhline(1.348, color="#a000c8", linestyle="-.", linewidth=1.5, label="5V Stall (1.348 N·m)", zorder=2)
    ax2.axhline(1.910, color="#111111", linestyle=":", linewidth=1.5, label="7.4V Stall / 12V 65% (1.91 N·m)", zorder=2)

    lbl_bbox = dict(facecolor="white", alpha=0.88, edgecolor="none", pad=1.0)
    for bars in (e_bars, w_bars):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.055,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                bbox=lbl_bbox,
                zorder=5,
            )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ab_labels)
    ax2.set_ylim(0, 2.75)
    ax2.set_ylabel("Mean Episode Peak Joint Torque (N·m)")
    ax2.set_title("DR & Unrandomized Paddle-Mass Ablation (Peak Torque)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.95)

    fig.tight_layout()
    out = root / "evidence" / "p2_5v_and_mass_ablation.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
