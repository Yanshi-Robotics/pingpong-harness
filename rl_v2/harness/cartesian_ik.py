"""MuJoCo-backed Forward Kinematics, Exact SE(3) Jaw-Pivot Tool Calibration & DLS Cartesian Micro-Control.

Computes:
  - Exact SE(3) jaw-pivoted `blade_center` world position (mm) and calibrated paddle pitch/roll/tilt
    relative to world horizontal (`T_grip_blade` pivoted at `CLAMP_PIVOT_M`, eliminating lever-arm height
    under-reporting, Euler roll-pitch cross-talk, and uncalibrated wrist-leveling snap-back).
  - Pure `blade_center`-pivoted `Pitch / Roll / Z` trims (`Δz = 0 mm` on pure angular trims while respecting
    `wrist_flex <= wrist_soft_cap_deg` and `min_gripper_z_mm` desk-clearance floor).
  - Smooth cosine-ramped Cartesian nudges strictly capped at <= 0.35 rad/s.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import mujoco
import numpy as np

from rl_v2.env_cn2 import ARM_JOINTS, CLAMP_PIVOT_M, GRIPPER_CLAMPED_RAD, SCENE_V2

# Nominal XML level reference angles (deg) for `scene_cn2_direct_grasp.xml`
_XML_NOM_READY_DEG = np.array([0.0, -64.47, 16.0, 72.64, -85.89], dtype=np.float64)
_XML_NOM_PITCH_SUM_DEG: float = float(_XML_NOM_READY_DEG[1] + _XML_NOM_READY_DEG[2] + _XML_NOM_READY_DEG[3])  # +24.17
_XML_NOM_WRIST_ROLL_DEG: float = float(_XML_NOM_READY_DEG[4])  # -85.89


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
    """Exact SO-101 `gripperframe` orientation decomposition aligned with `Cartesian/so101_model.py`."""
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
    """Analytical MuJoCo SE(3)-calibrated Jacobian IK + FK readout for the 5-DoF SO-101 arm holding CN-2 CS."""

    def __init__(self, scene_xml: Path = SCENE_V2, *, calibration_json: Path | None = None) -> None:
        self.m = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.d = mujoco.MjData(self.m)
        self.q_adr = np.array([self.m.joint(j).qposadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.v_adr = np.array([self.m.joint(j).dofadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.grip_qadr = int(self.m.joint("gripper").qposadr[0])
        self.blade_site = int(self.m.site("blade_center").id)
        self.gripper_site = int(self.m.site("gripperframe").id)
        self.blade_body_id = int(self.m.site_bodyid[self.blade_site])
        self.gripper_body_id = int(self.m.body("gripper").id)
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
        p_g0 = self.d.site_xpos[self.gripper_site].copy()
        p_b0 = self.d.site_xpos[self.blade_site].copy()
        self._r_grip_to_blade_nom = (self._R_grip_ref.T @ (p_b0 - p_g0)).copy()

        self._tool_pitch_offset_deg: float = 0.0
        self._tool_roll_offset_deg: float = 0.0
        self._R_tool_cal = np.eye(3, dtype=np.float64)
        self._r_grip_to_blade_grip = self._r_grip_to_blade_nom.copy()
        self._has_se3_cal: bool = False

    def _forward_q_rad(self, q_rad: np.ndarray) -> None:
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.q_adr] = np.asarray(q_rad, dtype=np.float64)[:5]
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(self.m, self.d)

    def _calibrated_blade_pose(self, q_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(p_blade_world, R_blade_world)` under exact SE(3) jaw-pivot calibration."""
        self._forward_q_rad(q_rad)
        R_xml = self.d.site_xmat[self.blade_site].reshape(3, 3)
        R_cal = R_xml @ self._R_tool_cal
        if self._has_se3_cal:
            p_grip = self.d.site_xpos[self.gripper_site]
            R_grip = self.d.site_xmat[self.gripper_site].reshape(3, 3)
            p_cal = p_grip + R_grip @ self._r_grip_to_blade_grip
        else:
            p_cal = self.d.site_xpos[self.blade_site].copy()
        return p_cal, R_cal

    def _calibrated_blade_jacobian(self, p_blade_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(Jp_3x5, Jr_3x5)` evaluated at true calibrated `p_blade_world` (assumes `_forward_q_rad` called)."""
        jacp = np.zeros((3, self.m.nv), dtype=np.float64)
        jacr = np.zeros((3, self.m.nv), dtype=np.float64)
        if self._has_se3_cal:
            mujoco.mj_jac(self.m, self.d, jacp, jacr, np.asarray(p_blade_world, dtype=np.float64), self.blade_body_id)
        else:
            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.blade_site)
        return jacp[:, self.v_adr].copy(), jacr[:, self.v_adr].copy()

    def calibrate_from_level_pose(self, q_level_deg: Sequence[float]) -> dict[str, float | list[float]]:
        """Compute exact SE(3) jaw-pivoted `T_grip_blade` from a verified physical horizontal Ready pose `q_level_deg`."""
        q5 = np.asarray(q_level_deg, dtype=np.float64)[:5].copy()
        grasp_pitch_in_jaws = float(q5[1] + q5[2] + q5[3])
        gp_off = float(np.clip(grasp_pitch_in_jaws - _XML_NOM_PITCH_SUM_DEG, -40.0, 40.0))
        gr_off = float(np.clip(float(q5[4]) - _XML_NOM_WRIST_ROLL_DEG, -45.0, 45.0))
        self.set_tool_calibration(gp_off, gr_off, ready_q_deg=q5)
        return self.get_tool_calibration()

    def set_tool_calibration(
        self,
        grasp_pitch_offset_deg: float = 0.0,
        grasp_roll_offset_deg: float = 0.0,
        *,
        ready_q_deg: Sequence[float] | None = None,
        R_tool_cal: Sequence[Sequence[float]] | None = None,
        r_grip_to_blade_grip: Sequence[float] | None = None,
    ) -> None:
        """Apply exact SE(3) jaw-pivoted tool calibration in memory (100% backward-compatible with `(gp_off, gr_off)`)."""
        self._tool_pitch_offset_deg = float(np.clip(grasp_pitch_offset_deg, -40.0, 40.0))
        self._tool_roll_offset_deg = float(np.clip(grasp_roll_offset_deg, -45.0, 45.0))

        if R_tool_cal is not None and r_grip_to_blade_grip is not None:
            self._R_tool_cal = np.asarray(R_tool_cal, dtype=np.float64).reshape(3, 3).copy()
            self._r_grip_to_blade_grip = np.asarray(r_grip_to_blade_grip, dtype=np.float64).reshape(3).copy()
            self._has_se3_cal = True
            return

        if (
            ready_q_deg is None
            and abs(self._tool_pitch_offset_deg) < 1e-6
            and abs(self._tool_roll_offset_deg) < 1e-6
        ):
            self._R_tool_cal = np.eye(3, dtype=np.float64)
            self._r_grip_to_blade_grip = self._r_grip_to_blade_nom.copy()
            self._has_se3_cal = False
            return

        # Reconstruct canonical horizontal calibration configuration:
        # Note: shoulder_pan rotates purely around world +Z, so horizontal level depends ONLY on (q1+q2+q3) and q4!
        if ready_q_deg is not None and len(ready_q_deg) >= 5:
            q_ref_deg = np.asarray(ready_q_deg, dtype=np.float64)[:5].copy()
        else:
            q_ref_deg = _XML_NOM_READY_DEG.copy()
            q_ref_deg[3] = _XML_NOM_READY_DEG[3] + self._tool_pitch_offset_deg
            q_ref_deg[4] = _XML_NOM_WRIST_ROLL_DEG + self._tool_roll_offset_deg

        self._forward_q_rad(np.deg2rad(q_ref_deg))
        R_xml = self.d.site_xmat[self.blade_site].reshape(3, 3).copy()
        p_xml = self.d.site_xpos[self.blade_site].copy()
        p_grip = self.d.site_xpos[self.gripper_site].copy()
        R_grip = self.d.site_xmat[self.gripper_site].reshape(3, 3).copy()

        # Physical jaw clamp pivot in world space at q_ref
        p_body_g = self.d.xpos[self.gripper_body_id].copy()
        R_body_g = self.d.xmat[self.gripper_body_id].reshape(3, 3).copy()
        p_pivot = p_body_g + R_body_g @ CLAMP_PIVOT_M

        # Build exact horizontal blade target basis R_level at q_ref (normal == [0, 0, 1] -> 0.00 deg pitch & roll!)
        pan_rad = math.radians(float(q_ref_deg[0]))
        w_rad_hint = np.array([math.cos(-pan_rad), math.sin(-pan_rad), 0.0], dtype=np.float64)
        w_h = np.array([float(R_xml[0, 0]), float(R_xml[1, 0]), 0.0], dtype=np.float64)
        w_norm = float(np.linalg.norm(w_h))
        if w_norm < 1e-6:
            w_h = w_rad_hint
        else:
            w_h /= w_norm
            if float(np.dot(w_h, w_rad_hint)) < 0.0:
                w_h = -w_h
        n_level = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_h = np.cross(n_level, w_h)
        u_h /= max(1e-9, float(np.linalg.norm(u_h)))
        R_level = np.column_stack([w_h, u_h, n_level])

        # Exact orthogonal tool rotation & jaw-pivoted blade center offset in gripperframe
        self._R_tool_cal = (R_xml.T @ R_level).copy()
        R_corr_world = R_level @ R_xml.T
        p_blade_cal = p_pivot + R_corr_world @ (p_xml - p_pivot)
        self._r_grip_to_blade_grip = (R_grip.T @ (p_blade_cal - p_grip)).copy()
        self._has_se3_cal = True

    def get_tool_calibration(self) -> dict[str, float | list[float]]:
        return {
            "grasp_pitch_offset_deg": round(self._tool_pitch_offset_deg, 2),
            "grasp_roll_offset_deg": round(self._tool_roll_offset_deg, 2),
            "r_grip_to_blade_mm": [round(float(x * 1000.0), 2) for x in self._r_grip_to_blade_grip],
            "R_tool_cal": [[round(float(v), 6) for v in row] for row in self._R_tool_cal],
        }

    def gripper_fk(self, q_deg: np.ndarray) -> dict[str, float]:
        """Return world `gripperframe` xyz (mm) and pitch/roll (deg) matching `Cartesian/so101_model.py`."""
        q_arr = np.asarray(q_deg, dtype=np.float64)[:5]
        self._forward_q_rad(np.deg2rad(q_arr))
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
        q_rad = np.deg2rad(np.asarray(q_cur_deg, dtype=np.float64)[:5]).copy()
        self._forward_q_rad(q_rad)

        p_tgt = self.d.site_xpos[self.gripper_site].copy() + np.array([dx_m, dy_m, dz_m], dtype=np.float64)
        jacp = np.zeros((3, self.m.nv), dtype=np.float64)
        jacr = np.zeros((3, self.m.nv), dtype=np.float64)
        for _ in range(iters):
            self.d.qpos[self.q_adr] = q_rad
            mujoco.mj_forward(self.m, self.d)
            e_p = p_tgt - self.d.site_xpos[self.gripper_site]
            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.gripper_site)
            Jp = jacp[:, self.v_adr]
            A = Jp @ Jp.T + (damping ** 2) * np.eye(3)
            dq = Jp.T @ np.linalg.solve(A, e_p)
            q_rad = np.clip(q_rad + dq, self.q_lo, self.q_hi)

        q_out_deg = np.rad2deg(q_rad)
        max_delta = float(np.max(np.abs(q_out_deg - np.asarray(q_cur_deg, dtype=np.float64)[:5])))
        if max_delta > 15.0:
            return False, np.asarray(q_cur_deg, dtype=np.float64), f"已拒绝微调：关节跳变 {max_delta:.1f}° > 15°。"
        return True, q_out_deg, f"夹爪末端 XYZ 逆解完成（最大关节步长 {max_delta:.2f}°）。"

    def blade_fk(self, q_deg: np.ndarray) -> dict[str, float]:
        """Return calibrated jaw-pivoted `blade_center` xyz (mm) and surface pitch/roll/total tilt (deg)."""
        pos, R = self._calibrated_blade_pose(np.deg2rad(np.asarray(q_deg, dtype=np.float64)[:5]))
        w_ax = R[:, 0]  # butt -> tip
        u_ax = R[:, 1]  # wrist-cam left (+Y_paddle)
        n_ax = R[:, 2]  # outward rubber normal
        pitch_deg = math.degrees(math.asin(float(np.clip(w_ax[2], -1.0, 1.0))))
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
        wrist_soft_cap_deg: float = 75.0,
        min_gripper_z_mm: float = 75.0,
        preserve_blade_z: bool = True,
    ) -> tuple[bool, np.ndarray, str]:
        """5-DoF calibrated SE(3) level trim (`Pitch / Roll / Z`) pivoting around `p_blade` (`Δz = 0` inside wrist band).

        Conventions (verified against MuJoCo `blade_fk` & wrist-cam view):
          - `dpitch_deg > 0`: tilt paddle tip UP (`fk.pitch_deg` increases by `+dpitch_deg`).
          - `dpitch_deg < 0`: tilt paddle tip DOWN (`fk.pitch_deg` decreases by `|dpitch_deg|`).
          - `droll_deg > 0`: tilt `+u` (wrist-cam LEFT) UP / wrist-cam RIGHT DOWN (`fk.roll_deg` increases, `wrist_roll` decreases).
          - `droll_deg < 0`: tilt `+u` (wrist-cam LEFT) DOWN / wrist-cam RIGHT UP (`fk.roll_deg` decreases, `wrist_roll` increases).
          - `dz_mm > 0`: raise `blade_center` vertically while preserving calibrated orientation.
        """
        q_start = np.asarray(q_cur_deg, dtype=np.float64)[:5].copy()
        dp = float(np.clip(dpitch_deg, -8.0, 8.0))
        dr = float(np.clip(droll_deg, -10.0, 10.0))
        dz_m = float(np.clip(dz_mm, -15.0, 15.0)) * 1e-3
        gfk_start = self.gripper_fk(q_start)

        wf_lo_deg = max(-76.0, math.degrees(float(self.q_lo[3])) + 4.0)
        wf_hi_deg = min(float(wrist_soft_cap_deg), math.degrees(float(self.q_hi[3])) - 5.0)
        q_lo_eff = self.q_lo.copy()
        q_hi_eff = self.q_hi.copy()
        q_lo_eff[3] = math.radians(wf_lo_deg)
        q_hi_eff[3] = math.radians(wf_hi_deg)

        p0, R0 = self._calibrated_blade_pose(np.deg2rad(q_start))
        q_work = q_start.copy()

        # 1. Apply Z lift/lower via calibrated 5-DoF Jacobian IK
        if abs(dz_m) > 1e-5:
            ok_z, q_z, msg_z = self.solve_nudge(q_work, dz_m=dz_m, dpitch_deg=0.0, droll_deg=0.0, iters=10)
            if not ok_z:
                return False, q_start, msg_z
            q_work = np.clip(q_z, np.rad2deg(q_lo_eff), np.rad2deg(q_hi_eff))
            # preserve pan & roll on pure Z trim
            q_work[0] = q_start[0]

        # 2. Apply Pitch trim (+ pure blade-center Z stabilization when wrist_flex is inside [wf_lo, wf_hi]!)
        hit_wf_cap = False
        if abs(dp) > 1e-4:
            d_sum_deg = -dp
            wf_now = float(q_work[3])
            wf_desired = wf_now + d_sum_deg
            if wf_lo_deg <= wf_desired <= wf_hi_deg:
                q_work[3] = wf_desired
                if preserve_blade_z:
                    # Compensate the vertical lever-arm swing of p_blade using planar [sl, ef, wf] while locking pitch!
                    p_after_wf, _ = self._calibrated_blade_pose(np.deg2rad(q_work))
                    z_target = float(p0[2]) + dz_m
                    z_err = z_target - float(p_after_wf[2])
                    if abs(z_err) > 2e-4:
                        q_rad_z = np.deg2rad(q_work).copy()
                        pitch_sum_lock = float(q_rad_z[1] + q_rad_z[2] + q_rad_z[3])
                        for _ in range(6):
                            p_c, _ = self._calibrated_blade_pose(q_rad_z)
                            ez_m = z_target - float(p_c[2])
                            if abs(ez_m) < 1e-4:
                                break
                            Jp, _ = self._calibrated_blade_jacobian(p_c)
                            jz_sl, jz_ef, jz_wf = float(Jp[2, 1]), float(Jp[2, 2]), float(Jp[2, 3])
                            # Constrained to dq_wf = -(dq_sl + dq_ef) so pitch stays exact!
                            j_eff = np.array([jz_sl - jz_wf, jz_ef - jz_wf], dtype=np.float64)
                            dq_se = (j_eff / (float(np.dot(j_eff, j_eff)) + 0.004)) * ez_m
                            dq_se = np.clip(dq_se, -math.radians(4.0), math.radians(4.0))
                            cand_sl = float(np.clip(q_rad_z[1] + dq_se[0], q_lo_eff[1] + 0.03, q_hi_eff[1] - 0.03))
                            cand_ef = float(np.clip(q_rad_z[2] + dq_se[1], q_lo_eff[2] + 0.03, q_hi_eff[2] - 0.03))
                            cand_wf = pitch_sum_lock - cand_sl - cand_ef
                            if q_lo_eff[3] <= cand_wf <= q_hi_eff[3]:
                                q_rad_z[1], q_rad_z[2], q_rad_z[3] = cand_sl, cand_ef, cand_wf
                            else:
                                break
                        # Keep height compensation only if it respects gripper desk floor & max step
                        q_cand_deg = np.rad2deg(q_rad_z)
                        if (
                            float(np.max(np.abs(q_cand_deg - q_start))) <= 14.5
                            and float(self.gripper_fk(q_cand_deg)["z_mm"]) >= float(min_gripper_z_mm)
                        ):
                            q_work = q_cand_deg
            else:
                hit_wf_cap = True
                wf_clamped = float(np.clip(wf_desired, wf_lo_deg, wf_hi_deg))
                rem = d_sum_deg - (wf_clamped - wf_now)
                q_work[3] = wf_clamped

                p_c, _ = self._calibrated_blade_pose(np.deg2rad(q_work))
                Jp, _ = self._calibrated_blade_jacobian(p_c)
                jz_sl = float(Jp[2, 1])
                jz_ef = float(Jp[2, 2])
                lam = 0.015
                diff_j = jz_sl - jz_ef
                alpha = (lam - diff_j * jz_ef) / (diff_j * diff_j + 2.0 * lam)
                alpha = float(np.clip(alpha, -0.35, 1.35))

                sl_lo = math.degrees(float(self.q_lo[1])) + 2.0
                sl_hi = math.degrees(float(self.q_hi[1])) - 2.0
                ef_lo = math.degrees(float(self.q_lo[2])) + 2.0
                ef_hi = math.degrees(float(self.q_hi[2])) - 2.0
                sl_before = float(q_work[1])
                q_work[1] = float(np.clip(sl_before + alpha * rem, sl_lo, sl_hi))
                rem_ef = rem - (q_work[1] - sl_before)
                q_work[2] = float(np.clip(float(q_work[2]) + rem_ef, ef_lo, ef_hi))

        # 3. Apply Roll trim via exact calibrated SE(3) wrist-tilt Jacobian (`d([roll_u, pitch_w]) / d([wf, wr])`)
        if abs(dr) > 1e-4:
            q_rad_r = np.deg2rad(q_work).copy()
            ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            fk_mid = self.blade_fk(q_work)
            target_roll_rad = math.asin(float(np.clip(math.sin(math.radians(float(fk_mid["roll_deg"]) + dr)), -0.98, 0.98)))
            target_pitch_rad = math.asin(float(np.clip(math.sin(math.radians(float(fk_mid["pitch_deg"]))), -0.98, 0.98)))
            for _ in range(5):
                p_c, R_c = self._calibrated_blade_pose(q_rad_r)
                _, Jr = self._calibrated_blade_jacobian(p_c)
                w_c, u_c = R_c[:, 0], R_c[:, 1]
                Jr_w = Jr[:, 3:5]
                J_uw = np.vstack([np.cross(u_c, ez) @ Jr_w, np.cross(w_c, ez) @ Jr_w])
                err_uw = np.array([math.sin(target_roll_rad) - float(u_c[2]), math.sin(target_pitch_rad) - float(w_c[2])], dtype=np.float64)
                dq_w = J_uw.T @ np.linalg.solve(J_uw @ J_uw.T + 1e-4 * np.eye(2), err_uw)
                if hit_wf_cap:
                    dq_w[0] = 0.0
                q_rad_r[3] = float(np.clip(q_rad_r[3] + dq_w[0], q_lo_eff[3], q_hi_eff[3]))
                q_rad_r[4] = float(np.clip(q_rad_r[4] + dq_w[1], self.q_lo[4] + 0.035, self.q_hi[4] - 0.035))
            q_work = np.rad2deg(q_rad_r)

        max_delta = float(np.max(np.abs(q_work - q_start)))
        if max_delta > 15.0:
            return False, q_start, f"单步微调关节跳变 {max_delta:.1f}° > 15°，已拦截。"

        gfk_end = self.gripper_fk(q_work)
        if float(gfk_end["z_mm"]) < float(min_gripper_z_mm) and float(gfk_end["z_mm"]) < float(gfk_start["z_mm"]) - 0.5:
            return (
                False,
                q_start,
                f"微调后夹爪高度 {gfk_end['z_mm']:.0f} mm < {min_gripper_z_mm:.0f} mm 防撞桌底线，请先点 Z +5mm 抬高后再下压。",
            )
        parts: list[str] = []
        if abs(dp) > 1e-4:
            parts.append(f"拍尖{'抬高' if dp > 0 else '压低'} {abs(dp):.0f}°")
        if abs(dr) > 1e-4:
            parts.append(f"腕摄画面{'右侧' if dr > 0 else '左侧'}压低 {abs(dr):.0f}°")
        if abs(dz_mm) > 1e-4:
            parts.append(f"整体{'抬高' if dz_mm > 0 else '降低'} {abs(dz_mm):.0f}mm")
        desc = "、".join(parts) if parts else "保持当前姿态"
        return True, q_work, f"已微调：{desc}"

    def solve_nudge(
        self,
        q_cur_deg: np.ndarray,
        dx_m: float = 0.0,
        dy_m: float = 0.0,
        dz_m: float = 0.0,
        dpitch_deg: float = 0.0,
        droll_deg: float = 0.0,
        damping: float = 0.025,
        iters: int = 10,
    ) -> tuple[bool, np.ndarray, str]:
        """Solve a small bounded Cartesian/tilt step around `q_cur_deg` using calibrated SE(3) DLS Jacobian IK."""
        q_start = np.asarray(q_cur_deg, dtype=np.float64)[:5]
        q_rad = np.deg2rad(q_start).copy()
        p0, R0 = self._calibrated_blade_pose(q_rad)
        p_tgt = p0 + np.array([dx_m, dy_m, dz_m], dtype=np.float64)

        w0, u0, n0 = R0[:, 0].copy(), R0[:, 1].copy(), R0[:, 2].copy()
        dp = math.radians(dpitch_deg)
        dr = math.radians(droll_deg)
        rot_vec = -dp * u0 + dr * w0
        n_tgt = n0 + np.cross(rot_vec, n0)
        n_tgt /= max(float(np.linalg.norm(n_tgt)), 1e-8)

        for _ in range(max(1, int(iters))):
            p_cur, R_cur = self._calibrated_blade_pose(q_rad)
            n_cur = R_cur[:, 2]
            e_p = p_tgt - p_cur
            e_r = np.cross(n_cur, n_tgt)

            Jp, Jr = self._calibrated_blade_jacobian(p_cur)
            J_tilt = np.vstack([u0 @ Jr, w0 @ Jr])
            e_tilt = np.array([float(u0 @ e_r), float(w0 @ e_r)], dtype=np.float64)

            J = np.vstack([Jp * 4.0, J_tilt])
            e = np.concatenate([e_p * 4.0, e_tilt])
            A = J @ J.T + (damping ** 2) * np.eye(5)
            dq = J.T @ np.linalg.solve(A, e)
            q_rad = np.clip(q_rad + dq, self.q_lo, self.q_hi)

        q_out_deg = np.rad2deg(q_rad)
        max_delta = float(np.max(np.abs(q_out_deg - q_start)))
        if max_delta > 15.0:
            return False, q_start.copy(), f"Rejected nudge: joint jump {max_delta:.1f} deg > 15 deg."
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
        """Solve safe wrist-only (`wrist_flex` + `wrist_roll`) leveling while freezing `q[0:3]` (SE(3)-calibrated!)."""
        q_meas = np.asarray(q_meas_deg, dtype=np.float64)[:5].copy()
        q_cmd = q_meas.copy() if q_cmd_deg is None else np.asarray(q_cmd_deg, dtype=np.float64)[:5].copy()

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

        # Account for any live grasp-skew residual (SIM live_blade_fk vs calibrated FK)
        d_pitch_skew = float(np.clip(pitch_before - float(fk_nom["pitch_deg"]), -10.0, 10.0))
        d_roll_skew = float(np.clip(roll_before - float(fk_nom["roll_deg"]), -10.0, 10.0))

        _, R0 = self._calibrated_blade_pose(np.deg2rad(q_meas))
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
        for _ in range(max(1, int(iters))):
            p_cur, R_cur = self._calibrated_blade_pose(q_rad)
            w_cur, u_cur, n_cur = R_cur[:, 0], R_cur[:, 1], R_cur[:, 2]
            e_r = np.cross(n_cur, n_tgt)
            _, Jr = self._calibrated_blade_jacobian(p_cur)
            Jr_w = Jr[:, 3:5]
            J_tilt = np.vstack([u_cur @ Jr_w, w_cur @ Jr_w])
            e_tilt = np.array([float(u_cur @ e_r), float(w_cur @ e_r)], dtype=np.float64)
            A = J_tilt @ J_tilt.T + (damping ** 2) * np.eye(2)
            dq_w = J_tilt.T @ np.linalg.solve(A, e_tilt)
            q_rad[3:5] = np.clip(q_rad[3:5] + dq_w, w_lo, w_hi)

        q_solved_deg = np.rad2deg(q_rad)
        dq_w_deg = np.clip(q_solved_deg[3:5] - q_meas[3:5], -float(max_wrist_delta_deg), float(max_wrist_delta_deg))
        q_solved_deg[3:5] = np.clip(q_meas[3:5] + dq_w_deg, np.rad2deg(w_lo), np.rad2deg(w_hi))
        dq_w_deg = q_solved_deg[3:5] - q_meas[3:5]

        # Re-evaluate desk clearance & post-level residual tilt using calibrated SE(3) blade frame!
        _, R_after = self._calibrated_blade_pose(np.deg2rad(q_solved_deg))
        n_after = R_after[:, 2]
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
        min_t = (math.pi * 0.5 * max_rad) / max(0.05, max_speed_rad_s)
        n_steps = max(4, int(math.ceil(min_t * fps)))
        pts = []
        for i in range(1, n_steps + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * i / n_steps))
            pts.append(q0 + alpha * (q1 - q0))
        return pts
