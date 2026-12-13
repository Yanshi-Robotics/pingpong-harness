"""MuJoCo-backed Forward Kinematics & Damped Least-Squares Cartesian Micro-Control for HOLD leveling.

Computes:
  - Live `blade_center` world position (mm) and paddle pitch/roll/tilt relative to world horizontal.
  - Smooth cosine-ramped Cartesian nudges (dx, dy, dz in meters; dpitch, droll in degrees)
    strictly capped at <= 0.35 rad/s and enforcing wrist_flex in [-90, +85] deg.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from rl_v2.env_cn2 import ARM_JOINTS, CN2DirectGraspEnv, GRIPPER_CLAMPED_RAD, SCENE_V2


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def decompose_gripper_pose_so101(
    R: np.ndarray,
    R_ref: np.ndarray,
    yaw_rad: float | None = None,
) -> tuple[float, float, float]:
    """Exact SO-101 `gripperframe` orientation decomposition aligned with `Cartesian/so101_model.py`.

    Returns `(yaw_deg, pitch_deg, roll_deg)` where:
      - `pitch_deg == +(shoulder_lift + elbow_flex + wrist_flex)` (nose-down positive)
      - `roll_deg == wrist_roll` across `(-180, +180]` with zero pitch coupling!
    """
    d_vec = R[:, 0]
    if yaw_rad is None:
        yaw_rad = math.atan2(float(d_vec[1]), float(d_vec[0]))
    d_local = _rot_z(-yaw_rad) @ d_vec
    pitch_rad = math.atan2(-float(d_local[2]), float(d_local[0]))
    M = (_rot_z(yaw_rad) @ _rot_y(pitch_rad) @ R_ref).T @ R
    roll_rad = -math.atan2(float(M[2, 1]), float(M[1, 1]))
    return math.degrees(yaw_rad), math.degrees(pitch_rad), math.degrees(roll_rad)


def load_calibration_half_travel_deg(calib_json: Path | None) -> dict[str, float]:
    """Read LeRobot calibration JSON and return symmetric per-joint half-travel (deg), skipping 360-deg wrist_roll."""
    if calib_json is None or not Path(calib_json).is_file():
        return {}
    try:
        raw = json.loads(Path(calib_json).read_text(encoding="utf-8"))
    except Exception:
        return {}
    out: dict[str, float] = {}
    for j in ARM_JOINTS:
        entry = raw.get(j)
        if not isinstance(entry, dict):
            continue
        rmin = entry.get("range_min")
        rmax = entry.get("range_max")
        if rmin is None or rmax is None:
            continue
        span = abs(float(rmax) - float(rmin))
        if span >= 4000.0:
            continue
        half_deg = 0.5 * span * (360.0 / 4096.0)
        if half_deg > 10.0:
            out[j] = half_deg
    return out


class CartesianLeveler:
    """Analytical MuJoCo Jacobian IK + FK readout for the 5-DoF SO-101 arm holding CN-2 CS."""

    def __init__(self, scene_xml: Path = SCENE_V2, *, calibration_json: Path | None = None) -> None:
        self.m = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.d = mujoco.MjData(self.m)
        self.q_adr = np.array([self.m.joint(j).qposadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.v_adr = np.array([self.m.joint(j).dofadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.grip_qadr = int(self.m.joint("gripper").qposadr[0])
        self.blade_site = int(self.m.site("blade_center").id)
        self.gripper_site = int(self.m.site("gripperframe").id)
        jids = [self.m.joint(j).id for j in ARM_JOINTS]
        self.q_lo = self.m.jnt_range[jids, 0].copy()
        self.q_hi = self.m.jnt_range[jids, 1].copy()
        self.q_lo[3] = max(self.q_lo[3], math.radians(-90.0))
        self.q_hi[3] = min(self.q_hi[3], math.radians(85.0))
        cal_half = load_calibration_half_travel_deg(calibration_json)
        for idx, j in enumerate(ARM_JOINTS):
            if j in cal_half:
                lim_rad = math.radians(max(10.0, cal_half[j] - 2.0))
                self.q_lo[idx] = max(self.q_lo[idx], -lim_rad)
                self.q_hi[idx] = min(self.q_hi[idx], lim_rad)
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.q_adr] = 0.0
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(self.m, self.d)
        self._R_grip_ref = self.d.site_xmat[self.gripper_site].reshape(3, 3).copy()
        self._tool_pitch_offset_deg: float = 0.0
        self._tool_roll_offset_deg: float = 0.0
        self._R_tool_cal = np.eye(3, dtype=np.float64)

    def set_tool_calibration(self, grasp_pitch_offset_deg: float = 0.0, grasp_roll_offset_deg: float = 0.0) -> None:
        """Apply runtime tool-frame pitch/roll calibration delta (deg) in memory without mutating XML."""
        self._tool_pitch_offset_deg = float(np.clip(grasp_pitch_offset_deg, -35.0, 35.0))
        self._tool_roll_offset_deg = float(np.clip(grasp_roll_offset_deg, -35.0, 35.0))
        self._R_tool_cal = _rot_y(-math.radians(self._tool_pitch_offset_deg)) @ _rot_x(
            math.radians(self._tool_roll_offset_deg)
        )

    def get_tool_calibration(self) -> dict[str, float]:
        return {
            "grasp_pitch_offset_deg": round(self._tool_pitch_offset_deg, 2),
            "grasp_roll_offset_deg": round(self._tool_roll_offset_deg, 2),
        }

    def gripper_fk(self, q_deg: np.ndarray) -> dict[str, float]:
        """Return world `gripperframe` xyz (mm) and pitch/roll (deg) matching `Cartesian/so101_model.py`."""
        q_arr = np.asarray(q_deg, dtype=np.float64)[:5]
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.q_adr] = np.deg2rad(q_arr)
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(self.m, self.d)
        pos = self.d.site_xpos[self.gripper_site]
        R = self.d.site_xmat[self.gripper_site].reshape(3, 3)
        yaw_deg, pitch_deg, roll_deg = decompose_gripper_pose_so101(
            R, self._R_grip_ref, yaw_rad=-math.radians(float(q_arr[0]))
        )
        return {
            "x_mm": round(float(pos[0] * 1000.0), 1),
            "y_mm": round(float(pos[1] * 1000.0), 1),
            "z_mm": round(float(pos[2] * 1000.0), 1),
            "yaw_deg": round(yaw_deg, 2),
            "pitch_deg": round(pitch_deg, 2),
            "roll_deg": round(roll_deg, 2),
        }

    def solve_gripper_nudge(
        self,
        q_cur_deg: np.ndarray,
        dx_m: float = 0.0,
        dy_m: float = 0.0,
        dz_m: float = 0.0,
        damping: float = 0.03,
        iters: int = 8,
    ) -> tuple[bool, np.ndarray, str]:
        """Solve a small bounded 3-DoF Cartesian XYZ step on `gripperframe` when ungrasped in HOLD."""
        q_rad = np.deg2rad(np.asarray(q_cur_deg, dtype=np.float64)).copy()
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.q_adr] = q_rad
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(self.m, self.d)

        p_tgt = self.d.site_xpos[self.gripper_site].copy() + np.array([dx_m, dy_m, dz_m], dtype=np.float64)
        jacp = np.zeros((3, self.m.nv), dtype=np.float64)
        jacr = np.zeros((3, self.m.nv), dtype=np.float64)
        for _ in range(iters):
            self.d.qpos[self.q_adr] = q_rad
            mujoco.mj_forward(self.m, self.d)
            e_p = p_tgt - self.d.site_xpos[self.gripper_site]
            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.gripper_site)
            Jp = jacp[:, self.v_adr]  # (3, 5)
            A = Jp @ Jp.T + (damping ** 2) * np.eye(3)
            dq = Jp.T @ np.linalg.solve(A, e_p)
            q_rad = np.clip(q_rad + dq, self.q_lo, self.q_hi)

        q_out_deg = np.rad2deg(q_rad)
        max_delta = float(np.max(np.abs(q_out_deg - q_cur_deg)))
        if max_delta > 15.0:
            return False, np.asarray(q_cur_deg, dtype=np.float64), f"已拒绝微调：关节跳变 {max_delta:.1f}° > 15°。"
        return True, q_out_deg, f"夹爪末端 XYZ 逆解完成（最大关节步长 {max_delta:.2f}°）。"

    def blade_fk(self, q_deg: np.ndarray) -> dict[str, float]:
        """Return world blade_center xyz (mm) and calibrated surface pitch/roll/total tilt (deg)."""
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.q_adr] = np.deg2rad(q_deg)
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(self.m, self.d)
        pos = self.d.site_xpos[self.blade_site]
        R = self.d.site_xmat[self.blade_site].reshape(3, 3) @ self._R_tool_cal
        w_ax = R[:, 0]  # butt -> tip
        u_ax = R[:, 1]  # left
        n_ax = R[:, 2]  # outward rubber normal
        # Pitch: how much tip tilts UP (+) or DOWN (-) from horizontal
        pitch_deg = math.degrees(math.asin(float(np.clip(w_ax[2], -1.0, 1.0))))
        # Roll: how much left side tilts UP (+) or DOWN (-) from horizontal
        roll_deg = math.degrees(math.asin(float(np.clip(u_ax[2], -1.0, 1.0))))
        total_tilt_deg = math.degrees(math.acos(float(np.clip(n_ax[2], -1.0, 1.0))))
        return {
            "x_mm": round(float(pos[0] * 1000.0), 1),
            "y_mm": round(float(pos[1] * 1000.0), 1),
            "z_mm": round(float(pos[2] * 1000.0), 1),
            "pitch_deg": round(pitch_deg, 2),
            "roll_deg": round(roll_deg, 2),
            "total_tilt_deg": round(total_tilt_deg, 2),
        }

    def solve_level_trim(
        self,
        q_cur_deg: np.ndarray,
        *,
        dpitch_deg: float = 0.0,
        droll_deg: float = 0.0,
        dz_mm: float = 0.0,
        wrist_soft_cap_deg: float = 78.0,
    ) -> tuple[bool, np.ndarray, str]:
        """5-DoF level trim (`Pitch / Roll / Z`) with automatic shoulder/elbow load-sharing so wrist_flex never hits +85 deg!

        Conventions:
          - `dpitch_deg > 0`: tilt paddle tip UP (decreases `sl + ef + wf`).
          - `dpitch_deg < 0`: tilt paddle tip DOWN (increases `sl + ef + wf`, fixing nose-up tilt!).
          - `droll_deg > 0`: tilt paddle left side UP (`wrist_roll` decreases/increases per `d(roll)/d(wr) < 0`).
          - `dz_mm > 0`: raise blade center vertically while preserving horizontal orientation.
        """
        q_start = np.asarray(q_cur_deg, dtype=np.float64)[:5].copy()
        dp = float(np.clip(dpitch_deg, -8.0, 8.0))
        dr = float(np.clip(droll_deg, -10.0, 10.0))
        dz_m = float(np.clip(dz_mm, -15.0, 15.0)) * 1e-3

        q_work = q_start.copy()
        # 1. Apply Z lift/lower via 5-DoF Jacobian IK (preserving current orientation) if requested
        if abs(dz_m) > 1e-5:
            ok_z, q_z, msg_z = self.solve_nudge(q_work, dz_m=dz_m, dpitch_deg=0.0, droll_deg=0.0, iters=10)
            if not ok_z:
                return False, q_start, msg_z
            q_work = q_z

        # 2. Apply pitch trim (`d(tip_up) = -d(sl + ef + wf)`):
        #    Prefer wrist_flex when comfortably inside [-76, +wrist_soft_cap_deg];
        #    automatically rebalance onto (shoulder_lift, elbow_flex) if wrist_flex nears the soft wall!
        if abs(dp) > 1e-4:
            d_sum_deg = -dp  # tip DOWN (dp < 0) requires increasing sl + ef + wf
            wf_now = float(q_work[3])
            wf_desired = wf_now + d_sum_deg
            wf_lo = max(-76.0, math.degrees(float(self.q_lo[3])) + 4.0)
            wf_hi = min(float(wrist_soft_cap_deg), math.degrees(float(self.q_hi[3])) - 5.0)
            if wf_lo <= wf_desired <= wf_hi:
                q_work[3] = wf_desired
            else:
                # Clamp wrist_flex inside soft margin and absorb the remainder into (shoulder_lift, elbow_flex)
                # using roughly opposite shoulder/elbow share (-0.35 / +1.35) to keep blade height nearly constant!
                wf_clamped = float(np.clip(wf_desired, wf_lo, wf_hi))
                rem = d_sum_deg - (wf_clamped - wf_now)
                q_work[3] = wf_clamped
                q_work[1] = float(
                    np.clip(q_work[1] - 0.35 * rem, math.degrees(float(self.q_lo[1])) + 2.0, math.degrees(float(self.q_hi[1])) - 2.0)
                )
                rem_ef = d_sum_deg - ((q_work[3] - wf_now) + (q_work[1] - q_start[1]))
                q_work[2] = float(
                    np.clip(q_work[2] + rem_ef, math.degrees(float(self.q_lo[2])) + 2.0, math.degrees(float(self.q_hi[2])) - 2.0)
                )

        # 3. Apply roll trim around physical paddle roll axis (`d(left_up) = -cos(pitch_grip) * d(wrist_roll)`):
        if abs(dr) > 1e-4:
            grip_pitch_deg = float(q_work[1] + q_work[2] + q_work[3])
            cos_p = max(0.55, abs(math.cos(math.radians(grip_pitch_deg))))
            d_wr = float(np.clip(-dr / cos_p, -12.0, 12.0))
            q_work[4] = float(
                np.clip(q_work[4] + d_wr, math.degrees(float(self.q_lo[4])) + 2.0, math.degrees(float(self.q_hi[4])) - 2.0)
            )

        max_delta = float(np.max(np.abs(q_work - q_start)))
        if max_delta > 15.0:
            return False, q_start, f"单步微调关节跳变 {max_delta:.1f}° > 15°，已拦截。"
        return (
            True,
            q_work,
            f"水平微调已解算（ΔPitch={dp:+.1f}°, ΔRoll={dr:+.1f}°, ΔZ={dz_mm:+.0f}mm, wf={q_work[3]:+.1f}°）",
        )

    def solve_nudge(
        self,
        q_cur_deg: np.ndarray,
        dx_m: float = 0.0,
        dy_m: float = 0.0,
        dz_m: float = 0.0,
        dpitch_deg: float = 0.0,
        droll_deg: float = 0.0,
        damping: float = 0.025,
        iters: int = 8,
    ) -> tuple[bool, np.ndarray, str]:
        """Solve a small bounded Cartesian/tilt step around `q_cur_deg` using DLS Jacobian IK."""
        q_rad = np.deg2rad(np.asarray(q_cur_deg, dtype=np.float64)).copy()
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.q_adr] = q_rad
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(self.m, self.d)

        p0 = self.d.site_xpos[self.blade_site].copy()
        R0 = self.d.site_xmat[self.blade_site].reshape(3, 3).copy()
        p_tgt = p0 + np.array([dx_m, dy_m, dz_m], dtype=np.float64)

        # Target blade normal rotated by small pitch (about blade +Y left) and roll (about blade -X tip)
        w0, u0, n0 = R0[:, 0], R0[:, 1], R0[:, 2]
        dp = math.radians(dpitch_deg)
        dr = math.radians(droll_deg)
        # Small rotation vector in world frame: pitch up rotates about -u0; roll left-up rotates about +w0
        rot_vec = -dp * u0 + dr * w0
        n_tgt = n0 + np.cross(rot_vec, n0)
        n_tgt /= max(np.linalg.norm(n_tgt), 1e-8)

        jacp = np.zeros((3, self.m.nv), dtype=np.float64)
        jacr = np.zeros((3, self.m.nv), dtype=np.float64)
        for _ in range(iters):
            self.d.qpos[self.q_adr] = q_rad
            mujoco.mj_forward(self.m, self.d)
            p_cur = self.d.site_xpos[self.blade_site]
            n_cur = self.d.site_xmat[self.blade_site].reshape(3, 3)[:, 2]
            e_p = p_tgt - p_cur
            # Angular error aligning n_cur -> n_tgt (2-DoF surface tilt expressed via cross product)
            e_r = np.cross(n_cur, n_tgt)

            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.blade_site)
            Jp = jacp[:, self.v_adr]  # (3, 5)
            Jr = jacr[:, self.v_adr]  # (3, 5)
            # Project rotational error onto blade tangent plane (u0, w0) -> 5x5 well-conditioned system!
            J_tilt = np.vstack([u0 @ Jr, w0 @ Jr])  # (2, 5)
            e_tilt = np.array([float(u0 @ e_r), float(w0 @ e_r)], dtype=np.float64)

            J = np.vstack([Jp * 4.0, J_tilt])  # Weight 10 mm ~ 0.04 rad (~2.3 deg)
            e = np.concatenate([e_p * 4.0, e_tilt])
            A = J @ J.T + (damping ** 2) * np.eye(5)
            dq = J.T @ np.linalg.solve(A, e)
            q_rad = np.clip(q_rad + dq, self.q_lo, self.q_hi)

        q_out_deg = np.rad2deg(q_rad)
        max_delta = float(np.max(np.abs(q_out_deg - q_cur_deg)))
        if max_delta > 15.0:
            return False, np.asarray(q_cur_deg, dtype=np.float64), f"Rejected nudge: joint jump {max_delta:.1f} deg > 15 deg."
        return True, q_out_deg, f"IK solved (max joint delta {max_delta:.2f} deg)."

    def solve_wrist_level(
        self,
        q_meas_deg: np.ndarray,
        *,
        q_cmd_deg: np.ndarray | None = None,
        live_blade_fk: dict[str, float] | None = None,
        deadband_deg: float = 2.0,
        max_tilt_deg: float = 25.0,
        min_z_mm: float = 115.0,
        max_wrist_delta_deg: float = 25.0,
        target_max_tilt_deg: float = 5.0,
        damping: float = 0.015,
        iters: int = 15,
    ) -> tuple[str, np.ndarray, dict[str, float | str | list[float]]]:
        """Solve safe wrist-only (`wrist_flex` + `wrist_roll`) leveling while freezing `q[0:3]`.

        Why wrist-only:
          - Zero shoulder/elbow motion -> zero 5 V inrush surge and zero risk of pushing `shoulder_lift`
            into its `-101 deg` physical hard stop.
          - Adds the solved wrist delta onto `q_cmd_deg` so existing 5 V gravity-sag feed-forward is
            fully preserved on all 5 joints.

        Returns `(status, q_target_deg, meta)` where `status` is `"already_level"`, `"leveled"`, or `"skipped"`.
        """
        q_meas = np.asarray(q_meas_deg, dtype=np.float64).copy()
        q_cmd = q_meas.copy() if q_cmd_deg is None else np.asarray(q_cmd_deg, dtype=np.float64).copy()

        fk_nom = self.blade_fk(q_meas)
        fk_eff = live_blade_fk if live_blade_fk is not None else fk_nom
        tilt_before = float(fk_eff.get("total_tilt_deg", fk_nom["total_tilt_deg"]))
        z_before = float(fk_eff.get("z_mm", fk_nom["z_mm"]))
        pitch_before = float(fk_eff.get("pitch_deg", fk_nom["pitch_deg"]))
        roll_before = float(fk_eff.get("roll_deg", fk_nom["roll_deg"]))

        base_meta: dict[str, float | str | list[float]] = {
            "before_tilt_deg": round(tilt_before, 2),
            "after_tilt_deg": round(tilt_before, 2),
            "z_before_mm": round(z_before, 1),
            "z_after_mm": round(z_before, 1),
            "dq_wrist_deg": [0.0, 0.0],
            "reason": "",
        }

        if tilt_before <= float(deadband_deg):
            base_meta["reason"] = f"拍面已基本水平（倾角 {tilt_before:.1f}° ≤ {deadband_deg:.1f}°），无需调平"
            return "already_level", q_cmd, base_meta

        if tilt_before > float(max_tilt_deg):
            base_meta["reason"] = (
                f"当前拍面倾角 {tilt_before:.1f}° 超过安全自动调平上限（≤ {max_tilt_deg:.0f}°），已原地定住防甩拍"
            )
            return "skipped", q_cmd, base_meta

        if z_before < float(min_z_mm):
            base_meta["reason"] = (
                f"当前拍面过低（z = {z_before:.0f} mm < {min_z_mm:.0f} mm），为防刮桌已跳过自动调平"
            )
            return "skipped", q_cmd, base_meta

        # Account for any live grasp-skew residual (SIM live_blade_fk vs nominal FK) so actual rubber levels to ~0 deg
        d_pitch_skew = float(np.clip(pitch_before - float(fk_nom["pitch_deg"]), -10.0, 10.0))
        d_roll_skew = float(np.clip(roll_before - float(fk_nom["roll_deg"]), -10.0, 10.0))

        # Build target nominal blade normal compensating grasp skew (when skew == 0, n_tgt == [0, 0, 1])
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.q_adr] = np.deg2rad(q_meas)
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(self.m, self.d)
        R0 = self.d.site_xmat[self.blade_site].reshape(3, 3)
        w_h = np.array([float(R0[0, 0]), float(R0[1, 0]), 0.0], dtype=np.float64)
        w_h_norm = float(np.linalg.norm(w_h))
        if w_h_norm < 1e-6:
            w_h = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            w_h /= w_h_norm
        z_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_h = np.cross(z_up, w_h)
        u_h /= max(1e-9, float(np.linalg.norm(u_h)))

        sp = math.sin(math.radians(-d_pitch_skew))
        sr = math.sin(math.radians(-d_roll_skew))
        nz = math.sqrt(max(0.1, 1.0 - sp * sp - sr * sr))
        n_tgt = (-sp * w_h) + (-sr * u_h) + (nz * z_up)
        n_tgt /= max(1e-9, float(np.linalg.norm(n_tgt)))

        q_rad = np.deg2rad(q_meas).copy()
        w_lo = np.array(
            [max(float(self.q_lo[3]), math.radians(-85.0)), max(float(self.q_lo[4]), math.radians(-170.0))],
            dtype=np.float64,
        )
        w_hi = np.array(
            [min(float(self.q_hi[3]), math.radians(85.0)), min(float(self.q_hi[4]), math.radians(170.0))],
            dtype=np.float64,
        )
        jacp = np.zeros((3, self.m.nv), dtype=np.float64)
        jacr = np.zeros((3, self.m.nv), dtype=np.float64)
        for _ in range(max(1, int(iters))):
            mujoco.mj_resetData(self.m, self.d)
            self.d.qpos[self.q_adr] = q_rad
            self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
            mujoco.mj_forward(self.m, self.d)
            R_cur = self.d.site_xmat[self.blade_site].reshape(3, 3)
            w_cur, u_cur, n_cur = R_cur[:, 0], R_cur[:, 1], R_cur[:, 2]
            e_r = np.cross(n_cur, n_tgt)
            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.blade_site)
            Jr_w = jacr[:, self.v_adr[3:5]]  # (3, 2): ONLY wrist_flex & wrist_roll
            J_tilt = np.vstack([u_cur @ Jr_w, w_cur @ Jr_w])  # (2, 2)
            e_tilt = np.array([float(u_cur @ e_r), float(w_cur @ e_r)], dtype=np.float64)
            A = J_tilt @ J_tilt.T + (damping ** 2) * np.eye(2)
            dq_w = J_tilt.T @ np.linalg.solve(A, e_tilt)
            q_rad[3:5] = np.clip(q_rad[3:5] + dq_w, w_lo, w_hi)

        q_solved_deg = np.rad2deg(q_rad)
        dq_w_deg = np.clip(q_solved_deg[3:5] - q_meas[3:5], -float(max_wrist_delta_deg), float(max_wrist_delta_deg))
        q_solved_deg[3:5] = np.clip(
            q_meas[3:5] + dq_w_deg,
            np.rad2deg(w_lo),
            np.rad2deg(w_hi),
        )
        dq_w_deg = q_solved_deg[3:5] - q_meas[3:5]

        # Re-evaluate desk clearance & post-level residual tilt on solved wrist pose
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.q_adr] = np.deg2rad(q_solved_deg)
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(self.m, self.d)
        n_after = self.d.site_xmat[self.blade_site].reshape(3, 3)[:, 2]
        fk_after_nom = self.blade_fk(q_solved_deg)
        z_after = float(fk_after_nom["z_mm"]) + (z_before - float(fk_nom["z_mm"]))
        tilt_after = math.degrees(math.acos(float(np.clip(float(n_after @ n_tgt), -1.0, 1.0))))

        base_meta["after_tilt_deg"] = round(tilt_after, 2)
        base_meta["z_after_mm"] = round(z_after, 1)
        base_meta["dq_wrist_deg"] = [round(float(dq_w_deg[0]), 2), round(float(dq_w_deg[1]), 2)]

        if z_after < float(min_z_mm):
            base_meta["reason"] = (
                f"自动调平后拍面过低（预计 z = {z_after:.0f} mm < {min_z_mm:.0f} mm），为防刮桌已跳过调平"
            )
            return "skipped", q_cmd, base_meta

        if tilt_after > float(target_max_tilt_deg):
            base_meta["reason"] = (
                f"受腕部限位约束，调平后残余倾角仍为 {tilt_after:.1f}° > {target_max_tilt_deg:.0f}°，已原地定住"
            )
            return "skipped", q_cmd, base_meta

        # Preserve gravity-sag feed-forward on all 5 joints (shoulder/elbow strictly untouched!)
        q_target = q_cmd.copy()
        q_target[3] = float(np.clip(q_cmd[3] + dq_w_deg[0], -85.0, 85.0))
        q_target[4] = float(np.clip(q_cmd[4] + dq_w_deg[1], -170.0, 170.0))
        base_meta["reason"] = (
            f"仅动腕部平滑调平（{tilt_before:.1f}° → {tilt_after:.1f}°，"
            f"Δwrist_flex={dq_w_deg[0]:+.1f}°, Δwrist_roll={dq_w_deg[1]:+.1f}°）"
        )
        return "leveled", q_target, base_meta

    @staticmethod
    def cosine_ramp(
        q_start_deg: np.ndarray,
        q_end_deg: np.ndarray,
        fps: float = 30.0,
        max_speed_rad_s: float = 0.35,
    ) -> list[np.ndarray]:
        """Generate zero-endpoint-velocity cosine ramp capped at <= max_speed_rad_s."""
        q0 = np.asarray(q_start_deg, dtype=np.float64)
        q1 = np.asarray(q_end_deg, dtype=np.float64)
        max_rad = float(np.max(np.abs(np.deg2rad(q1 - q0))))
        if max_rad < 1e-4:
            return [q1.copy()]
        # Peak speed of cosine ramp is (pi/2) * max_rad / T <= max_speed_rad_s
        min_t = (math.pi * 0.5 * max_rad) / max(0.05, max_speed_rad_s)
        n_steps = max(4, int(math.ceil(min_t * fps)))
        pts = []
        for i in range(1, n_steps + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * i / n_steps))
            pts.append(q0 + alpha * (q1 - q0))
        return pts
