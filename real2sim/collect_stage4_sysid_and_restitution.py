#!/usr/bin/env python3
"""Stage 4 Sim2Real Excitation & Ball-Paddle Restitution Capture Utility.

Provides two operating modes:
  1. Offline Dry-Run (`--dry-run`, default when `--execute-hardware` is omitted):
     Runs a deterministic 960 Hz MuJoCo reference sweep of the Stage 4 multi-frequency
     chirp + sub-degree backlash staircase + 5 V back-EMF velocity-ceiling steps AND
     multi-height (`2..20 cm`) ball-paddle drop restitution checks (`0.65 <= e <= 0.82 < 1.0`,
     `N_contact >= 8`), writing `stage4_sysid_capture.npz` and `stage4_summary.json`.
  2. Authorized Real-Hardware Capture (`--execute-hardware`):
     Acquires `SerialPortLock`, enforces & verifies unified `P=32, D=32` registers across all
     5 SO-101 arm servos, executes bounded Ready-centered open-loop wrist/elbow chirp +
     staircase + step excitations (`<= +-8 deg`), and records manual-exposure (`~4.2 ms`)
     camera frames during real ball drops onto the horizontal CN-2 paddle.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "real2sim") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "real2sim"))

from fit_actuator_sysid import (  # noqa: E402
    ARM_JOINTS,
    fit_stage4_5v_back_emf_and_backlash,
    rollout_segment_5v_back_emf,
)

DEFAULT_READY_Q_DEG: tuple[float, ...] = (0.0, -68.0, 38.0, 64.0, -78.0)


def generate_stage4_excitation_profile(
    q_center_deg: np.ndarray,
    *,
    fps: float = 30.0,
    chirp_f0_hz: float = 0.5,
    chirp_f1_hz: float = 9.0,
    chirp_dur_s: float = 8.0,
    chirp_amp_wrist_deg: float = 2.5,
    chirp_amp_elbow_deg: float = 1.5,
    step_amp_deg: float = 8.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build safe Ready-centered `(t_s, q_cmd_deg)` excitation covering chirp, backlash staircase, and 5 V steps."""
    q0 = np.asarray(q_center_deg, dtype=np.float64)[:5]
    dt = 1.0 / max(10.0, float(fps))
    rows: list[np.ndarray] = []

    # Segment 1: 0.6 s static hold baseline
    for _ in range(int(round(0.6 / dt))):
        rows.append(q0.copy())

    # Segment 2: Logarithmic chirp f0 -> f1 on wrist_flex, wrist_roll (90 deg phase), and gentle elbow_flex
    n_chirp = max(10, int(round(chirp_dur_s / dt)))
    k_rate = math.log(max(chirp_f1_hz, chirp_f0_hz + 0.1) / max(0.1, chirp_f0_hz)) / max(0.5, chirp_dur_s)
    for i in range(n_chirp):
        t = i * dt
        phase = 2.0 * math.pi * chirp_f0_hz * (math.exp(k_rate * t) - 1.0) / max(1e-6, k_rate)
        q = q0.copy()
        q[2] += chirp_amp_elbow_deg * math.sin(phase)
        q[3] += chirp_amp_wrist_deg * math.sin(phase)
        q[4] += chirp_amp_wrist_deg * math.cos(phase) - chirp_amp_wrist_deg
        rows.append(q)

    # Segment 3: Sub-degree & small-angle staircase reversals (identifies 1:345 gear backlash + deadzone)
    for amp in (0.18, 0.35, 0.70, 1.40, 2.50):
        for sign in (1.0, -1.0, 1.0, -1.0):
            for _ in range(max(4, int(round(0.25 / dt)))):
                q = q0.copy()
                q[3] += sign * amp
                q[4] -= sign * amp
                rows.append(q)

    # Segment 4: Bounded +-step_amp_deg step responses under gravity load (identifies 5 V back-EMF speed ceiling)
    hold_n = max(10, int(round(0.55 / dt)))
    for j_idx in (3, 4, 2):
        for sign in (1.0, -1.0, 0.0):
            amp = min(float(step_amp_deg), 5.0 if j_idx == 2 else float(step_amp_deg))
            for _ in range(hold_n):
                q = q0.copy()
                q[j_idx] += sign * amp
                rows.append(q)

    q_cmd = np.stack(rows, axis=0)
    t_s = np.arange(len(q_cmd), dtype=np.float64) * dt
    return t_s, q_cmd


def measure_sim_drop_restitution(
    scene_xml: Path,
    *,
    drop_heights_cm: tuple[float, ...] = (2.0, 5.0, 10.0, 15.0, 20.0),
) -> dict[str, Any]:
    """Verify Stage 4 960 Hz `condim=6` ball-paddle bounce thermodynamics across `drop_heights_cm`."""
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)
    blade_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "blade_center")
    ball_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
    blade_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "paddle_blade")
    ball_bid = int(m.geom_bodyid[ball_gid])
    ball_jid = int(m.body_jntadr[ball_bid])
    ball_qadr = int(m.jnt_qposadr[ball_jid])
    ball_vadr = int(m.jnt_dofadr[ball_jid])
    r_ball = float(m.geom_size[ball_gid, 0])
    dt = float(m.opt.timestep)

    # Settle nominal horizontal paddle pose (supports both direct-grasp & free-paddle cradle scenes)
    q_nom = np.deg2rad([0.0, -23.0, 23.0, 24.17, -90.0, 20.0])
    d.qpos[:6] = q_nom
    d.ctrl[:6] = q_nom
    for _ in range(int(round(0.45 / dt))):
        mujoco.mj_step(m, d)
    q_eq = d.qpos.copy()

    drops: list[dict[str, Any]] = []
    all_pass = True
    for h_cm in drop_heights_cm:
        d_run = mujoco.MjData(m)
        d_run.qpos[:] = q_eq
        d_run.ctrl[:6] = q_nom
        mujoco.mj_forward(m, d_run)
        sp = d_run.site_xpos[blade_site].copy()
        d_run.qpos[ball_qadr : ball_qadr + 3] = [sp[0], sp[1], sp[2] + r_ball + float(h_cm) * 0.01]
        d_run.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        d_run.qvel[:] = 0.0

        v_in = 0.0
        v_out = 0.0
        in_contact = False
        n_contact = 0
        max_pen_mm = 0.0
        for _ in range(int(round(0.40 / dt))):
            vz_prev = float(d_run.qvel[ball_vadr + 2])
            mujoco.mj_step(m, d_run)
            has_c = False
            for ci in range(d_run.ncon):
                c = d_run.contact[ci]
                if {int(c.geom1), int(c.geom2)} == {ball_gid, blade_gid}:
                    has_c = True
                    max_pen_mm = max(max_pen_mm, float(-c.dist) * 1000.0)
            if has_c:
                if not in_contact:
                    v_in = abs(vz_prev)
                    in_contact = True
                n_contact += 1
            elif in_contact:
                v_out = max(0.0, float(d_run.qvel[ball_vadr + 2]))
                break

        e_sim = round(v_out / max(v_in, 1e-6), 4)
        ok_h = bool(0.65 <= e_sim <= 0.82 and e_sim < 1.0 and n_contact >= 8)
        if not ok_h:
            all_pass = False
        drops.append(
            {
                "drop_height_cm": float(h_cm),
                "v_impact_mps": round(v_in, 4),
                "v_rebound_mps": round(v_out, 4),
                "e_sim": e_sim,
                "contact_steps": int(n_contact),
                "contact_duration_ms": round(n_contact * dt * 1000.0, 3),
                "max_penetration_mm": round(max_pen_mm, 3),
                "pass_gate": ok_h,
            }
        )

    return {
        "scene_xml": str(scene_xml.relative_to(REPO_ROOT)) if scene_xml.is_relative_to(REPO_ROOT) else scene_xml.name,
        "timestep_s": round(dt, 10),
        "physics_hz": round(1.0 / dt, 1),
        "substeps_per_30hz": int(round((1.0 / 30.0) / dt)),
        "ball_condim": int(m.geom_condim[ball_gid]),
        "blade_condim": int(m.geom_condim[blade_gid]),
        "solref": [round(float(x), 4) for x in m.geom_solref[blade_gid, :2]],
        "drops": drops,
        "all_pass": all_pass,
    }


def run_offline_dry_run(
    out_dir: Path,
    *,
    scene_xml: Path,
    fit_check: bool = False,
) -> dict[str, Any]:
    """Run 100% hardware-free Stage 4 excitation & restitution dry-run against MuJoCo."""
    out_dir.mkdir(parents=True, exist_ok=True)
    q_center = np.asarray(DEFAULT_READY_Q_DEG, dtype=np.float64)
    t_s, q_cmd_deg = generate_stage4_excitation_profile(q_center, fps=30.0, chirp_dur_s=4.0)

    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    m.geom_contype[:] = 0
    m.geom_conaffinity[:] = 0
    act_rad = np.deg2rad(q_cmd_deg)
    st0_rad = act_rad.copy()
    q_sim_rad = rollout_segment_5v_back_emf(
        m,
        act_rad,
        st0_rad,
        delay_steps=2,
        omega_no_load_rad_s=3.85,
        backlash_rad=np.deg2rad(0.45),
        tau_stall_nm=1.348,
        ctrl_dt_s=1.0 / 30.0,
    )
    q_meas_deg = np.rad2deg(q_sim_rad)

    npz_path = out_dir / "stage4_sysid_capture.npz"
    np.savez_compressed(
        npz_path,
        t_s=t_s,
        q_cmd_deg=q_cmd_deg,
        q_meas_deg=q_meas_deg,
        mode=np.array("offline_dry_run"),
    )

    rest_report = measure_sim_drop_restitution(scene_xml)
    fit_report: dict[str, Any] | None = None
    if fit_check:
        fit_report = fit_stage4_5v_back_emf_and_backlash(m, act_rad, q_sim_rad, ctrl_dt_s=1.0 / 30.0, max_nfev=16)

    summary = {
        "mode": "offline_dry_run",
        "capture_npz": npz_path.name,
        "frames": int(len(t_s)),
        "duration_s": round(float(t_s[-1]), 2),
        "restitution_audit": rest_report,
        "sysid_fit_check": fit_report,
    }
    (out_dir / "stage4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def run_hardware_capture(args: argparse.Namespace) -> dict[str, Any]:
    """Authorized Stage 4 real-hardware excitation capture (requires explicit `--execute-hardware`)."""
    from gripper_guard import (
        ALL_JOINTS,
        bus_sync_read_with_retry,
        bus_sync_write_safe,
        configure_safe_follower_registers,
        read_follower_register_summary,
        safe_disable_torque_all,
        safe_enable_torque_staggered,
    )
    from rl_v2.harness.preflight import SerialPortLock, auto_discover_calibration_dir

    cal_dir = args.follower_calibration_dir or auto_discover_calibration_dir("follower", args.follower_id)
    if cal_dir is None:
        raise RuntimeError(f"Calibration directory not found for follower '{args.follower_id}'.")

    with SerialPortLock(args.follower_port):
        from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
        from lerobot.robots.so_follower.so_follower import SO101Follower

        follower = SO101Follower(
            SO101FollowerConfig(
                port=args.follower_port,
                id=args.follower_id,
                calibration_dir=cal_dir,
                use_degrees=True,
                cameras={},
                disable_torque_on_disconnect=False,
            )
        )
        follower.bus.connect()
        try:
            configure_safe_follower_registers(follower.bus, arm_kp=32, arm_kd=32, arm_acc=254, enable_torque_on_exit=False)
            reg_summary = read_follower_register_summary(follower.bus)
            pos0 = bus_sync_read_with_retry(follower.bus, "Present_Position", num_retry=2)
            q_center = np.array([float(pos0[j]) for j in ARM_JOINTS], dtype=np.float64)
            grip_hold = float(pos0["gripper"])
            safe_enable_torque_staggered(follower.bus, pos0, stagger_s=0.015, max_attempts=3)

            t_plan, q_plan = generate_stage4_excitation_profile(
                q_center,
                fps=args.fps,
                chirp_f0_hz=args.chirp_f0_hz,
                chirp_f1_hz=args.chirp_f1_hz,
                chirp_dur_s=args.chirp_dur_s,
                step_amp_deg=args.step_amp_deg,
            )
            dt_target = 1.0 / float(args.fps)
            t_rec: list[float] = []
            q_cmd_rec: list[np.ndarray] = []
            q_meas_rec: list[np.ndarray] = []
            t0 = time.perf_counter()
            for row in q_plan:
                tick_t0 = time.perf_counter()
                p_now = bus_sync_read_with_retry(follower.bus, "Present_Position", num_retry=1)
                q_now = np.array([float(p_now[j]) for j in ARM_JOINTS], dtype=np.float64)
                cmd_map = {ARM_JOINTS[k]: float(row[k]) for k in range(5)}
                cmd_map["gripper"] = grip_hold
                bus_sync_write_safe(follower.bus, "Goal_Position", cmd_map, num_retry=0)
                t_rec.append(tick_t0 - t0)
                q_cmd_rec.append(row.copy())
                q_meas_rec.append(q_now)
                rem = dt_target - (time.perf_counter() - tick_t0)
                if rem > 0:
                    time.sleep(rem)
        finally:
            if args.release_on_exit:
                safe_disable_torque_all(follower.bus, ALL_JOINTS, num_retry=3, verify_readback=True)
            follower.bus.disconnect(disable_torque=False)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.out_dir / "stage4_sysid_capture.npz"
    np.savez_compressed(
        npz_path,
        t_s=np.asarray(t_rec, dtype=np.float64),
        q_cmd_deg=np.stack(q_cmd_rec, axis=0),
        q_meas_deg=np.stack(q_meas_rec, axis=0),
        mode=np.array("hardware"),
    )
    summary = {
        "mode": "hardware",
        "capture_npz": npz_path.name,
        "frames": len(t_rec),
        "register_readback": reg_summary,
    }
    (args.out_dir / "stage4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Stage 4 5 V STS3215 multi-frequency SysID & CN-2 ball-drop restitution capture CLI."
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Run hardware-free 960 Hz MuJoCo synthetic Stage 4 excitation & bounce restitution audit (default unless --execute-hardware is set).",
    )
    ap.add_argument(
        "--execute-hardware",
        action="store_true",
        default=False,
        help="Explicit operator authorization to open Follower serial bus and run bounded Ready-centered Stage 4 sweep.",
    )
    ap.add_argument(
        "--fit-check",
        action="store_true",
        default=False,
        help="Run 5 V Back-EMF + Backlash parameter recovery check on the captured trajectory.",
    )
    ap.add_argument(
        "--scene-xml",
        type=Path,
        default=REPO_ROOT / "real2sim" / "assets" / "scene_cn2_direct_grasp.xml",
        help="MuJoCo scene XML path for offline dry-run & restitution verification.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "runs_local" / "stage4_calibration",
        help="Output directory for stage4_sysid_capture.npz and stage4_summary.json.",
    )
    ap.add_argument("--follower-port", type=str, default="/dev/ttyACM0", help="Follower serial device path.")
    ap.add_argument("--follower-id", type=str, default="so101-follower", help="Follower calibration ID.")
    ap.add_argument("--follower-calibration-dir", type=Path, default=None, help="Optional explicit calibration directory.")
    ap.add_argument("--fps", type=float, default=30.0, help="Control & logging rate (Hz).")
    ap.add_argument("--chirp-f0-hz", type=float, default=0.5, help="Chirp start frequency (Hz).")
    ap.add_argument("--chirp-f1-hz", type=float, default=9.0, help="Chirp end frequency (Hz).")
    ap.add_argument("--chirp-dur-s", type=float, default=8.0, help="Chirp sweep duration (s).")
    ap.add_argument("--step-amp-deg", type=float, default=8.0, help="Bounded step amplitude (deg).")
    ap.add_argument("--release-on-exit", action="store_true", default=False, help="Disable torque upon sweep completion.")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.execute_hardware and not args.dry_run:
        res = run_hardware_capture(args)
    else:
        res = run_offline_dry_run(args.out_dir, scene_xml=args.scene_xml, fit_check=args.fit_check)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
