"""5V Safe-Retracted Posture Guide (`Q_SAFE_RET`, r=0.24 m, z=0.32 m) for YINHE CN-2 CS (118 g).

Leaves vendored upstream `balance/hardware/pose_guide.py` 100% untouched (`MANIFEST.json` intact).
Provides real-degree joint targets and URDF ±95° wrist margin checks for:
- `safe_ret` (default): r = 0.24 m, z = 0.32 m -> [0.0, -65.8, -2.4, +68.2, +92.8] deg (>= 26.8 deg margin)
- `hit_ready`: r = 0.19 m, z = 0.29 m -> [0.0, -81.4, +2.9, +78.5, +92.8] deg (vertical drop-and-hit)
- `upstream_home`: extended upstream pose -> [0.0, -37.2, +8.6, +28.6, +92.8] deg (for comparison only)

Usage (from `balance/`):
    uv run python scripts/pose_guide_5v.py --preset safe_ret
    uv run python scripts/pose_guide_5v.py --preset safe_ret --dry-print
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
PARTS = ["base turn", "upper arm", "forearm", "wrist tilt", "wrist twist"]
URDF_LIMIT_DEG = np.array([110.0, 100.0, 97.0, 95.0, 160.0], dtype=np.float64)

PRESETS_REAL_DEG: dict[str, list[float]] = {
    "safe_ret": [0.0, -65.8, -2.4, 68.2, 92.8],
    "hit_ready": [0.0, -81.4, 2.9, 78.5, 92.8],
    "upstream_home": [0.0, -37.2, 8.6, 28.6, 92.8],
}


def compute_min_margin_deg(q_real_deg: np.ndarray) -> float:
    """Compute minimum clearance to SO-101 URDF mechanical joint limits (wrist_roll centered at +90 deg)."""
    q_centered = q_real_deg.copy()
    q_centered[4] -= 90.0
    return float(np.min(URDF_LIMIT_DEG - np.abs(q_centered)))


def main() -> int:
    ap = argparse.ArgumentParser(description="5V retracted home-pose guide for YINHE CN-2 CS (118 g)")
    ap.add_argument("--preset", choices=sorted(PRESETS_REAL_DEG), default="safe_ret")
    ap.add_argument("--port", default="/dev/ttyACM0")
    ap.add_argument("--id", default="my_follower_arm")
    ap.add_argument("--save", default=str(ROOT / "hardware/home.json"))
    ap.add_argument("--dry-print", action="store_true", help="Print target angles and joint margins without connecting hardware")
    a = ap.parse_args()

    tgt = np.array(PRESETS_REAL_DEG[a.preset], dtype=np.float64)
    margin = compute_min_margin_deg(tgt)
    print(f"=== 5V Posture Guide · preset={a.preset} (min URDF limit margin = {margin:.1f} deg; grip_rot = -90 deg fixed) ===")
    print("        " + "  ".join(f"{p:>13s}" for p in PARTS))
    print("        " + "  ".join(f"{j:>13s}" for j in JOINTS))
    print("target  " + "  ".join(f"{v:13.1f}" for v in tgt))
    print("note    Flip CN-2 CS 180 deg physically inside open jaws to switch rubber/wood face; NEVER change --grip-rot -90.")

    if a.dry_print:
        return 0

    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
    from lerobot.robots.so_follower.so_follower import SOFollower

    robot = SOFollower(SOFollowerRobotConfig(port=a.port, id=a.id, disable_torque_on_disconnect=False))
    robot.bus.connect()
    d: dict[str, float] = {}
    try:
        input("\nHold the arm firmly, then press Enter: arm joints go limp while gripper holds CN-2 CS handle. ")
        robot.bus.disable_torque(JOINTS)
        while True:
            d = robot.bus.sync_read("Present_Position")
            q = np.array([d[j] for j in JOINTS], dtype=np.float64)
            off = q - tgt
            cur_margin = compute_min_margin_deg(q)
            print(
                "\roff by  " + "  ".join(f"{o:+13.1f}" for o in off) + f"  | margin {cur_margin:5.1f} deg",
                end="",
                flush=True,
            )
            time.sleep(0.15)
    except KeyboardInterrupt:
        pass
    try:
        if d:
            q_saved = np.array([float(d[j]) for j in JOINTS], dtype=np.float64)
            if compute_min_margin_deg(q_saved) < 12.0:
                print("\nWARNING: wrist_flex is within 12 deg of ±95 deg URDF limit; move slightly forward toward r=0.24 m.")
            Path(a.save).write_text(json.dumps({f"{k}.pos": float(v) for k, v in d.items()}, indent=1) + "\n")
            print(f"\nsaved {a.save}: " + ", ".join(f"{k} {v:.1f}" for k, v in d.items()))
            robot.bus.sync_write("Goal_Position", {j: float(d[j]) for j in JOINTS})
            robot.bus.enable_torque(JOINTS, num_retry=5)
    finally:
        robot.bus.disconnect(False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
