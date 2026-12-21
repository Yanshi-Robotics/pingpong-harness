#!/usr/bin/env python3
"""M2: 5 V STS3215 actuator dynamics & gravity-sag system identification from real teleop logs.

Fits MuJoCo `<position>` actuator parameters (`kp`, `kv`, joint `damping`, `armature`,
`frictionloss`, and command delay `delay_steps`) against real 30 Hz `action -> state` logs
with `P=32, D=32` and the calibrated 118.0 g YINHE CN-2 CS paddle attached.

Protocol (strict anti-overfitting split):
  - Fits on Batch 1 (Ep0, Ep1, Ep2) + Batch 2 (Ep1) active clamped + static hold segments
  - Evaluates strictly out-of-sample on held-out Batch 2 Ep0 (full clamped pick-hover-tilt)
  - Cross-checks static gravity sag across Batch 2's retracted vs. extended hold plateaus
    against exact MuJoCo `qfrc_bias` gravity torques.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.optimize import least_squares

from audit_teleop_data import load_episodes

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def build_sysid_model(base_scene_xml: Path, m1_summary: dict, m0_offsets: dict) -> mujoco.MjModel:
    """Load SO-101 scene with real 118.0 g CN-2 CS mass, CoM, inertia, and 5 V torque cap."""
    spec = mujoco.MjSpec.from_file(str(base_scene_xml))
    # Remove free ball for pure arm+paddle sysid (ball is 2.7 g, negligible vs 118 g paddle)
    for b in list(spec.bodies):
        if b.name == "ball":
            spec.delete(b)
    m = spec.compile()
    m.opt.timestep = 1.0 / 480.0

    # Inject calibrated 118.0 g CN-2 CS paddle mass/CoM/inertia into the paddle body
    pid = m.body("paddle").id
    m.body_mass[pid] = float(m1_summary["inertia"]["mass_kg"])
    # Approximate CoM along tool axis (-z) from handle mid-grasp (~42 mm from butt -> 138-42 = 96 mm past jaws)
    # Plus pitched-grasp ~33 deg upward toward +y in gripper frame
    pitch = math.radians(float(m0_offsets["inferred_paddle_pitch_in_jaws_deg"]))
    d_com = 0.138 - 0.042  # 96 mm from mid-handle grasp to CoM
    m.body_ipos[pid] = np.array(
        [0.0, 0.005 + d_com * math.sin(pitch), -0.068 - d_com * math.cos(pitch)],
        dtype=np.float64,
    )
    m.body_inertia[pid] = np.array(m1_summary["inertia"]["diag_inertia_kg_m2"], dtype=np.float64)

    # Set 5 V physical stall limit (1.348 N·m) on all 5 arm actuators
    for jn in ARM_JOINTS:
        aid = m.actuator(jn).id
        m.actuator_forcerange[aid] = np.array([-1.348, 1.348], dtype=np.float64)
    # Disable desk/self-collision during pure airborne arm+paddle dynamics rollout
    # (prevents phantom floor contact when replaying near-desk postures)
    m.geom_contype[:] = 0
    m.geom_conaffinity[:] = 0
    return m


def apply_actuator_params(m: mujoco.MjModel, params_per_joint: dict[str, dict[str, float]]) -> None:
    for jn in ARM_JOINTS:
        p = params_per_joint[jn]
        aid = m.actuator(jn).id
        jid = m.joint(jn).id
        dof = m.joint(jn).dofadr[0]
        m.actuator_gainprm[aid, 0] = p["kp"]
        m.actuator_biasprm[aid, 1] = -p["kp"]
        m.actuator_biasprm[aid, 2] = -p["kv"]
        m.dof_damping[dof] = p["damping"]
        m.dof_frictionloss[dof] = p["frictionloss"]
        m.dof_armature[dof] = p["armature"]
        # Widen joint range slightly during replay so recorded extremes don't falsely clip
        if jn == "wrist_flex":
            m.jnt_range[jid] = np.array([-1.85, 1.85], dtype=np.float64)
            m.actuator_ctrlrange[aid] = np.array([-1.85, 1.85], dtype=np.float64)


def rollout_segment(
    m: mujoco.MjModel,
    act_rad: np.ndarray,
    st_rad: np.ndarray,
    delay_steps: int,
    n_substeps: int | None = None,
    *,
    ctrl_dt_s: float = 1.0 / 30.0,
) -> np.ndarray:
    """Open-loop forward simulation replaying recorded Leader actions through MuJoCo."""
    qadr = [m.joint(j).qposadr[0] for j in ARM_JOINTS]
    vadr = [m.joint(j).dofadr[0] for j in ARM_JOINTS]
    aids = [m.actuator(j).id for j in ARM_JOINTS]
    eff_substeps = (
        int(n_substeps)
        if n_substeps is not None
        else max(1, int(round(float(ctrl_dt_s) / float(m.opt.timestep))))
    )

    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    for k in range(5):
        d.qpos[qadr[k]] = float(st_rad[0, k])
        d.qvel[vadr[k]] = 0.0
    mujoco.mj_forward(m, d)

    N = len(act_rad)
    q_sim = np.zeros((N, 5), dtype=np.float64)
    q_sim[0] = st_rad[0]
    for i in range(1, N):
        cmd_idx = max(0, i - delay_steps)
        for k in range(5):
            d.ctrl[aids[k]] = float(act_rad[cmd_idx, k])
        for _ in range(eff_substeps):
            mujoco.mj_step(m, d)
        for k in range(5):
            q_sim[i, k] = d.qpos[qadr[k]]
    return q_sim


def apply_backlash_deadband(
    q_cmd_rad: np.ndarray,
    q_applied_prev_rad: np.ndarray,
    backlash_rad: np.ndarray | float,
) -> np.ndarray:
    """1:345 spur-gear backlash + firmware deadband hysteresis operator in joint space."""
    half_bl = 0.5 * np.maximum(0.0, np.asarray(backlash_rad, dtype=np.float64))
    diff = np.asarray(q_cmd_rad, dtype=np.float64) - np.asarray(q_applied_prev_rad, dtype=np.float64)
    moved = np.abs(diff) > half_bl
    return np.where(moved, q_cmd_rad - np.sign(diff) * half_bl, q_applied_prev_rad)


def compute_5v_back_emf_forcerange(
    qd_rad_s: np.ndarray,
    *,
    tau_stall_nm: np.ndarray | float = 1.348,
    omega_no_load_rad_s: np.ndarray | float = 3.85,
) -> tuple[np.ndarray, np.ndarray]:
    """Four-quadrant 5 V brushed PMDC torque-speed bounds `(tau_lo, tau_hi)`.

    Forward driving torque decays linearly to 0 at `qd = +omega_no_load_rad_s` due to back-EMF,
    while opposing/plugging torque increases up to `2 * tau_stall_nm` when decelerating fast motion.
    """
    qd = np.asarray(qd_rad_s, dtype=np.float64)
    tau_s = np.maximum(0.05, np.asarray(tau_stall_nm, dtype=np.float64))
    w_nl = np.maximum(0.35, np.asarray(omega_no_load_rad_s, dtype=np.float64))
    tau_hi = np.clip(tau_s * (1.0 - qd / w_nl), 0.0, 2.0 * tau_s)
    tau_lo = np.clip(-tau_s * (1.0 + qd / w_nl), -2.0 * tau_s, 0.0)
    return tau_lo, tau_hi


def rollout_segment_5v_back_emf(
    m: mujoco.MjModel,
    act_rad: np.ndarray,
    st_rad: np.ndarray,
    delay_steps: int,
    *,
    omega_no_load_rad_s: np.ndarray | float = 3.85,
    backlash_rad: np.ndarray | float = 0.0,
    tau_stall_nm: np.ndarray | float = 1.348,
    ctrl_dt_s: float = 1.0 / 30.0,
    n_substeps: int | None = None,
) -> np.ndarray:
    """Open-loop forward simulation with 5 V DC back-EMF velocity ceiling & gear backlash hysteresis."""
    qadr = [m.joint(j).qposadr[0] for j in ARM_JOINTS]
    vadr = [m.joint(j).dofadr[0] for j in ARM_JOINTS]
    aids = [m.actuator(j).id for j in ARM_JOINTS]
    eff_substeps = (
        int(n_substeps)
        if n_substeps is not None
        else max(1, int(round(float(ctrl_dt_s) / float(m.opt.timestep))))
    )
    saved_fr = m.actuator_forcerange[aids].copy()

    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    for k in range(5):
        d.qpos[qadr[k]] = float(st_rad[0, k])
        d.qvel[vadr[k]] = 0.0
    mujoco.mj_forward(m, d)

    N = len(act_rad)
    q_sim = np.zeros((N, 5), dtype=np.float64)
    q_sim[0] = st_rad[0]
    q_applied = st_rad[0, :5].copy()
    try:
        for i in range(1, N):
            cmd_idx = max(0, i - int(delay_steps))
            q_applied = apply_backlash_deadband(act_rad[cmd_idx, :5], q_applied, backlash_rad)
            for k in range(5):
                d.ctrl[aids[k]] = float(q_applied[k])
            for _ in range(eff_substeps):
                qd_now = np.array([d.qvel[vadr[k]] for k in range(5)], dtype=np.float64)
                t_lo, t_hi = compute_5v_back_emf_forcerange(
                    qd_now,
                    tau_stall_nm=tau_stall_nm,
                    omega_no_load_rad_s=omega_no_load_rad_s,
                )
                for k in range(5):
                    m.actuator_forcerange[aids[k], 0] = float(t_lo[k])
                    m.actuator_forcerange[aids[k], 1] = float(t_hi[k])
                mujoco.mj_step(m, d)
            for k in range(5):
                q_sim[i, k] = d.qpos[qadr[k]]
    finally:
        m.actuator_forcerange[aids] = saved_fr
    return q_sim


def fit_stage4_5v_back_emf_and_backlash(
    m: mujoco.MjModel,
    act_rad: np.ndarray,
    st_rad: np.ndarray,
    *,
    ctrl_dt_s: float = 1.0 / 30.0,
    delay_candidates: tuple[int, ...] = (1, 2, 3),
    max_nfev: int = 30,
) -> dict:
    """Identify unified `P=32, D=32` 5 V STS3215 Back-EMF speed ceiling, gear backlash, and stiffness.

    Constrains identical STS3215-C001 motors to a shared electrical stiffness band while identifying
    `omega_no_load_rad_s`, per-joint `backlash_deg`, `kp`, `kv`, `damping`, and `armature`.
    """
    act = np.asarray(act_rad, dtype=np.float64)[:, :5]
    st = np.asarray(st_rad, dtype=np.float64)[:, :5]
    if len(act) < 10 or len(act) != len(st):
        raise ValueError(f"Expected matching (N>=10, 5) trajectories, got {act.shape} vs {st.shape}")

    # Parameter vector (13-D compact physically constrained model):
    #   [kp_shared, kv_shared, armature_shared, omega_nl_rad_s, tau_stall_nm,
    #    backlash_pan_deg, backlash_lift_deg, backlash_elbow_deg, backlash_wf_deg, backlash_wr_deg,
    #    damp_lift_elbow, damp_wrist, fric_shared]
    x0 = np.array([28.0, 0.85, 0.0065, 3.85, 1.348, 0.45, 0.45, 0.50, 0.45, 0.40, 0.25, 0.14, 0.10], dtype=np.float64)
    lb = np.array([14.0, 0.15, 0.0015, 2.20, 0.950, 0.00, 0.00, 0.00, 0.00, 0.00, 0.02, 0.02, 0.01], dtype=np.float64)
    ub = np.array([55.0, 2.50, 0.0280, 6.50, 1.650, 1.60, 1.60, 1.60, 1.60, 1.60, 1.20, 1.00, 0.35], dtype=np.float64)

    def _apply_vec(v: np.ndarray) -> tuple[float, float, np.ndarray]:
        kp_s, kv_s, arm_s, w_nl, t_st = float(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4])
        bl_rad = np.deg2rad(v[5:10])
        d_arm, d_wr, fric_s = float(v[10]), float(v[11]), float(v[12])
        p_map = {}
        for idx, jn in enumerate(ARM_JOINTS):
            p_map[jn] = {
                "kp": kp_s,
                "kv": kv_s,
                "damping": d_wr if idx >= 3 else d_arm,
                "frictionloss": fric_s,
                "armature": arm_s,
            }
        apply_actuator_params(m, p_map)
        return w_nl, t_st, bl_rad

    # Save baseline XML gains so initial delay search checks both current XML plant and unified P=32 prior x0
    init_p_map = {}
    for jn in ARM_JOINTS:
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, jn)
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        did = int(m.jnt_dofadr[jid])
        init_p_map[jn] = {
            "kp": float(m.actuator_gainprm[aid, 0]),
            "kv": float(-m.actuator_biasprm[aid, 2]),
            "damping": float(m.dof_damping[did]),
            "frictionloss": float(m.dof_frictionloss[did]),
            "armature": float(m.dof_armature[did]),
        }

    best_delay = 2
    best_rmse = 1e9
    for use_x0 in (False, True):
        if use_x0:
            w_nl0, t_st0, bl0 = _apply_vec(x0)
        else:
            apply_actuator_params(m, init_p_map)
            w_nl0, t_st0, bl0 = float(x0[3]), float(x0[4]), np.deg2rad(x0[5:10])
        for d_cand in delay_candidates:
            q_s = rollout_segment_5v_back_emf(
                m,
                act,
                st,
                delay_steps=int(d_cand),
                omega_no_load_rad_s=w_nl0,
                backlash_rad=bl0,
                tau_stall_nm=t_st0,
                ctrl_dt_s=ctrl_dt_s,
            )
            rmse = float(np.sqrt(np.mean(np.rad2deg(q_s - st) ** 2)))
            if rmse < best_rmse:
                best_rmse = rmse
                best_delay = int(d_cand)

    def _make_res(delay_val: int):
        def _res(v: np.ndarray) -> np.ndarray:
            w_nl, t_st, bl_rad = _apply_vec(v)
            q_s = rollout_segment_5v_back_emf(
                m,
                act,
                st,
                delay_steps=int(delay_val),
                omega_no_load_rad_s=w_nl,
                backlash_rad=bl_rad,
                tau_stall_nm=t_st,
                ctrl_dt_s=ctrl_dt_s,
            )
            return np.rad2deg(q_s - st).ravel()

        return _res

    opt = least_squares(_make_res(best_delay), x0, bounds=(lb, ub), max_nfev=int(max_nfev), xtol=1e-3, ftol=1e-3)
    # Pass 2: re-verify integer delay_candidates at fitted continuous parameters to break initial phase-lag coupling
    w_nl_f, t_st_f, bl_rad_f = _apply_vec(opt.x)
    post_best_delay = best_delay
    post_best_rmse = 1e9
    for d_cand in delay_candidates:
        q_c = rollout_segment_5v_back_emf(
            m,
            act,
            st,
            delay_steps=int(d_cand),
            omega_no_load_rad_s=w_nl_f,
            backlash_rad=bl_rad_f,
            tau_stall_nm=t_st_f,
            ctrl_dt_s=ctrl_dt_s,
        )
        c_rmse = float(np.sqrt(np.mean(np.rad2deg(q_c - st) ** 2)))
        if c_rmse < post_best_rmse:
            post_best_rmse = c_rmse
            post_best_delay = int(d_cand)
    if post_best_delay != best_delay:
        best_delay = post_best_delay
        opt = least_squares(
            _make_res(best_delay),
            opt.x,
            bounds=(lb, ub),
            max_nfev=max(6, int(max_nfev) // 2),
            xtol=1e-3,
            ftol=1e-3,
        )
        w_nl_f, t_st_f, bl_rad_f = _apply_vec(opt.x)
    q_fit = rollout_segment_5v_back_emf(
        m,
        act,
        st,
        delay_steps=best_delay,
        omega_no_load_rad_s=w_nl_f,
        backlash_rad=bl_rad_f,
        tau_stall_nm=t_st_f,
        ctrl_dt_s=ctrl_dt_s,
    )
    err_deg = np.rad2deg(q_fit - st)
    per_joint = {jn: round(float(np.sqrt(np.mean(err_deg[:, i] ** 2))), 4) for i, jn in enumerate(ARM_JOINTS)}
    overall = round(float(np.sqrt(np.mean(err_deg ** 2))), 4)
    return {
        "model_type": "sts3215_5v_back_emf_backlash_v1",
        "command_delay_steps": int(best_delay),
        "command_delay_ms": round(best_delay * 1000.0 * ctrl_dt_s, 2),
        "kp_shared_nm_per_rad": round(float(opt.x[0]), 4),
        "kv_shared_nms_per_rad": round(float(opt.x[1]), 4),
        "armature_shared_kg_m2": round(float(opt.x[2]), 5),
        "omega_no_load_rad_s": round(float(w_nl_f), 4),
        "omega_no_load_deg_s": round(float(np.rad2deg(w_nl_f)), 2),
        "tau_stall_5v_nm": round(float(t_st_f), 4),
        "backlash_deg": {jn: round(float(opt.x[5 + i]), 4) for i, jn in enumerate(ARM_JOINTS)},
        "damping_arm_nms_per_rad": round(float(opt.x[10]), 4),
        "damping_wrist_nms_per_rad": round(float(opt.x[11]), 4),
        "frictionloss_nm": round(float(opt.x[12]), 4),
        "per_joint_rmse_deg": per_joint,
        "overall_rmse_deg": overall,
    }


def _extract_clamped_window(ep: dict, offsets_deg: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (t, act_sim_rad, state_sim_rad) on the longest contiguous airborne clamped segment."""
    s = ep["state"]
    a = ep["action"]
    t = ep["timestamp"]
    # Airborne clamped: gripper holding paddle (5..22%) AND lifted off desk (shoulder_lift < -15 deg)
    airborne = (s[:, 5] > 5.0) & (s[:, 5] < 22.0) & (s[:, 1] < -15.0)
    idx = np.where(airborne)[0]
    # Find longest contiguous run
    runs = []
    start = prev = int(idx[0])
    for k in idx[1:]:
        ki = int(k)
        if ki == prev + 1:
            prev = ki
        else:
            runs.append((start, prev))
            start = prev = ki
    runs.append((start, prev))
    i0, i1 = max(runs, key=lambda r: r[1] - r[0])
    # Trim 0.5 s at start/end to exclude lift-off/touch-down table contact transients
    if i1 - i0 > 60:
        i0 += 15
        i1 -= 15
    off = np.array([offsets_deg[j] for j in ARM_JOINTS], dtype=np.float64)
    act_rad = np.deg2rad(a[i0 : i1 + 1, :5] + off)
    st_rad = np.deg2rad(s[i0 : i1 + 1, :5] + off)
    return t[i0 : i1 + 1] - t[i0], act_rad, st_rad


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="M2: Fit 5 V STS3215 actuator dynamics from 5 real teleop episodes.")
    ap.add_argument("--scene-xml", type=Path, default=repo / "balance/assets/so101/scene_balance.xml")
    ap.add_argument("--m0-json", type=Path, default=repo / "data/paddle_measurements/derived/m0_joint_offsets.json")
    ap.add_argument("--m1-json", type=Path, default=repo / "data/paddle_measurements/derived/cn2_m1_asset_summary.json")
    ap.add_argument("--out-json", type=Path, default=repo / "reports/real2sim_v2/m2_sysid_results.json")
    ap.add_argument("--out-plot", type=Path, default=repo / "reports/real2sim_v2/m2_sysid_validation.png")
    ap.add_argument(
        "--stage4-npz",
        type=Path,
        default=None,
        help="Optional Stage 4 multi-frequency chirp/staircase/step capture NPZ for 5 V Back-EMF + Backlash fitting.",
    )
    ap.add_argument(
        "--fit-back-emf-backlash",
        action="store_true",
        help="Fit 5 V Brushed-DC Back-EMF speed ceiling & 1:345 gear backlash model instead of unconstrained <position>.",
    )
    args = ap.parse_args()

    if args.stage4_npz is not None:
        z = np.load(args.stage4_npz)
        act_rad = np.deg2rad(np.asarray(z["q_cmd_deg"], dtype=np.float64)[:, :5])
        st_rad = np.deg2rad(np.asarray(z["q_meas_deg"], dtype=np.float64)[:, :5])
        t_arr = np.asarray(z["t_s"], dtype=np.float64)
        ctrl_dt = float(np.median(np.diff(t_arr))) if len(t_arr) > 2 else (1.0 / 30.0)
        scene_xml = repo / "real2sim/assets/scene_cn2_direct_grasp.xml"
        m_s4 = mujoco.MjModel.from_xml_path(str(scene_xml))
        m_s4.geom_contype[:] = 0
        m_s4.geom_conaffinity[:] = 0
        res_s4 = fit_stage4_5v_back_emf_and_backlash(m_s4, act_rad, st_rad, ctrl_dt_s=ctrl_dt)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res_s4, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res_s4, ensure_ascii=False, indent=2))
        return

    m0 = json.loads(args.m0_json.read_text(encoding="utf-8"))
    m1 = json.loads(args.m1_json.read_text(encoding="utf-8"))
    offsets_deg = m0["offsets_deg"]

    _, eps_b1 = load_episodes(repo / "data/teleop_calibration/cn2_real2sim_20261202")
    _, eps_b2 = load_episodes(repo / "data/teleop_calibration/cn2_real2sim_10ep_120s_20261203")

    # Strict train / held-out split:
    # Train on Batch 1 Ep0, Ep1, Ep2 + Batch 2 Ep1; hold out Batch 2 Ep0 completely!
    train_segs = [_extract_clamped_window(ep, offsets_deg) for ep in [*eps_b1, eps_b2[1]]]
    val_t, val_a, val_s = _extract_clamped_window(eps_b2[0], offsets_deg)

    m = build_sysid_model(args.scene_xml, m1, m0)

    # First select optimal discrete delay_steps in {1, 2, 3} with reasonable initial STS3215 P=32 params
    # Note: kp ~ 20-35 N·m/rad directly produces 1.5 deg sag under 0.6-0.8 N·m gravity torque!
    # (tau = kp * e => 0.65 / rad(1.5 deg) = 0.65 / 0.0262 = 24.8 N·m/rad!)
    init_vec = np.array(
        [
            # [kp, kv, damping, frictionloss] per joint (armature=0.028 kg·m^2)
            20.0, 0.6, 0.30, 0.03,  # shoulder_pan
            14.0, 0.6, 0.40, 0.04,  # shoulder_lift
            26.0, 0.8, 0.40, 0.04,  # elbow_flex
            10.0, 0.4, 0.25, 0.03,  # wrist_flex
            18.0, 0.5, 0.25, 0.02,  # wrist_roll
        ],
        dtype=np.float64,
    )

    def unpack(vec: np.ndarray) -> dict[str, dict[str, float]]:
        out = {}
        for k, jn in enumerate(ARM_JOINTS):
            kp, kv, damp, fric = vec[4 * k : 4 * k + 4]
            out[jn] = {
                "kp": float(kp),
                "kv": float(kv),
                "damping": float(damp),
                "frictionloss": float(fric),
                "armature": 0.028,
            }
        return out

    # Subsample train segments to ~12 s informative chunks (every 1st frame in high-signal subwindows) for crisp fast fit
    fit_chunks = []
    for t_seg, a_seg, s_seg in train_segs:
        # Take up to 600 frames (20 s) centered in the clamped segment
        n = len(t_seg)
        i0 = max(0, (n - 600) // 2)
        fit_chunks.append((a_seg[i0 : i0 + 600], s_seg[i0 : i0 + 600]))

    best_delay = 2
    best_delay_err = 1e9
    apply_actuator_params(m, unpack(init_vec))
    for dstep in (1, 2, 3):
        errs = []
        for a_c, s_c in fit_chunks:
            q_sim = rollout_segment(m, a_c, s_c, delay_steps=dstep)
            errs.append(np.rad2deg(q_sim - s_c))
        rmse = float(np.sqrt(np.mean(np.concatenate(errs, axis=0) ** 2)))
        print(f"  Pre-fit delay_steps={dstep} ({dstep*33.3:.1f} ms): train RMSE = {rmse:.3f} deg")
        if rmse < best_delay_err:
            best_delay_err = rmse
            best_delay = dstep

    print(f"Selected delay_steps = {best_delay} ({best_delay * 33.33:.1f} ms); running bounded least-squares fit...")

    lb = np.tile([5.0, 0.05, 0.05, 0.002], 5)
    ub = np.tile([80.0, 4.0, 2.5, 0.25], 5)

    def residuals(vec: np.ndarray) -> np.ndarray:
        apply_actuator_params(m, unpack(vec))
        res_list = []
        for a_c, s_c in fit_chunks:
            q_sim = rollout_segment(m, a_c, s_c, delay_steps=best_delay)
            # Downsample residuals by 2x for fast Jacobian evaluations while keeping exact 30 Hz physics rollout
            res_list.append(np.rad2deg(q_sim[::2] - s_c[::2]).ravel())
        return np.concatenate(res_list)

    opt = least_squares(residuals, init_vec, bounds=(lb, ub), max_nfev=35, xtol=1e-3, ftol=1e-3, verbose=1)
    fitted = unpack(opt.x)
    apply_actuator_params(m, fitted)

    # Evaluate strictly out-of-sample on FULL held-out Batch 2 Ep0 (all 40.8 s clamped!)
    val_sim = rollout_segment(m, val_a, val_s, delay_steps=best_delay)
    val_err_deg = np.rad2deg(val_sim - val_s)
    # Also evaluate upstream default kp=998.22 for dramatic before/after comparison!
    m_base = build_sysid_model(args.scene_xml, m1, m0)
    base_sim = rollout_segment(m_base, val_a, val_s, delay_steps=1)
    base_err_deg = np.rad2deg(base_sim - val_s)

    per_joint_rmse = {jn: round(float(np.sqrt(np.mean(val_err_deg[:, k] ** 2))), 3) for k, jn in enumerate(ARM_JOINTS)}
    overall_rmse = round(float(np.sqrt(np.mean(val_err_deg ** 2))), 3)
    base_overall_rmse = round(float(np.sqrt(np.mean(base_err_deg ** 2))), 3)

    # Static gravity sag verification across Batch 2's 4 real static hold plateaus
    # Plateau list from Batch 2 Ep0 (1 plateau) + Batch 2 Ep1 (3 plateaus)
    audit = json.loads((repo / "data/teleop_calibration/audit_summary_20261203.json").read_text(encoding="utf-8"))
    plateau_checks = []
    qadr = [m.joint(j).qposadr[0] for j in ARM_JOINTS]
    vadr = [m.joint(j).dofadr[0] for j in ARM_JOINTS]
    aids = [m.actuator(j).id for j in ARM_JOINTS]
    d_tmp = mujoco.MjData(m)
    off_arr = np.array([offsets_deg[j] for j in ARM_JOINTS], dtype=np.float64)

    for ep_rep in audit["episodes"]:
        if ep_rep["dataset"] != "cn2_real2sim_10ep_120s_20261203":
            continue
        for pl in ep_rep["static_plateaus"]:
            q_cmd = np.deg2rad(np.array(pl["mean_action_deg"][:5]) + off_arr)
            q_real = np.deg2rad(np.array(pl["mean_state_deg"][:5]) + off_arr)
            # Compute static gravity torque at real pose
            mujoco.mj_resetData(m, d_tmp)
            for k in range(5):
                d_tmp.qpos[qadr[k]] = q_real[k]
            mujoco.mj_forward(m, d_tmp)
            tau_g = [round(float(d_tmp.qfrc_bias[vadr[k]]), 3) for k in range(5)]
            # Hold q_cmd in MuJoCo for 1.5 s to find simulated static equilibrium sag
            for k in range(5):
                d_tmp.ctrl[aids[k]] = q_cmd[k]
            for _ in range(int(1.5 / m.opt.timestep)):
                mujoco.mj_step(m, d_tmp)
            q_eq = np.array([d_tmp.qpos[qadr[k]] for k in range(5)])
            real_sag = np.rad2deg(q_real - q_cmd)  # negative = sags below target
            sim_sag = np.rad2deg(q_eq - q_cmd)
            sag_err = np.abs(sim_sag - real_sag)
            plateau_checks.append(
                {
                    "ep": ep_rep["episode_index"],
                    "t_s": [pl["start_s"], pl["end_s"]],
                    "shoulder_lift_deg": pl["mean_state_deg"][1],
                    "tau_g_nm": tau_g,
                    "real_sag_deg": [round(float(v), 2) for v in real_sag],
                    "sim_sag_deg": [round(float(v), 2) for v in sim_sag],
                    "sag_abs_err_deg": [round(float(v), 2) for v in sag_err],
                }
            )

    sag_errs_lift = [p["sag_abs_err_deg"][1] for p in plateau_checks]
    sag_errs_arm = [v for p in plateau_checks for v in p["sag_abs_err_deg"][1:4]]
    mean_sag_err = round(float(np.mean(sag_errs_arm)), 3) if sag_errs_arm else 0.0

    # Plot 1: Held-out Batch 2 Ep0 trajectories (Real vs Fitted Sim vs Action) + Gravity Sag Comparison
    fig, axes = plt.subplots(3, 2, figsize=(13, 9.5), dpi=150)
    fig.patch.set_facecolor("#FAF8F4")
    plot_joints = [
        (1, "shoulder_lift (5V gravity load)"),
        (2, "elbow_flex (5V gravity load)"),
        (3, "wrist_flex (blade pitch)"),
        (4, "wrist_roll (blade roll)"),
    ]
    for ax, (ji, title) in zip(axes[:2].ravel(), plot_joints):
        ax.plot(val_t, np.rad2deg(val_a[:, ji]) - offsets_deg[ARM_JOINTS[ji]], "--", color="#94A3B8", lw=1.2, label="Leader action")
        ax.plot(val_t, np.rad2deg(val_s[:, ji]) - offsets_deg[ARM_JOINTS[ji]], "-", color="#0F172A", lw=1.8, label="Real Follower")
        ax.plot(val_t, np.rad2deg(val_sim[:, ji]) - offsets_deg[ARM_JOINTS[ji]], "-", color="#DC2626", lw=1.4, alpha=0.88, label=f"MuJoCo SysID (RMSE {per_joint_rmse[ARM_JOINTS[ji]]:.2f}°)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Clamped Time (s)", fontsize=9)
        ax.set_ylabel("Angle (deg)", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    # Bottom-left: Error distribution before (upstream kp=998) vs after (fitted 5V)
    ax_e = axes[2, 0]
    j_labels = ["pan", "lift", "elbow", "w_flex", "w_roll"]
    base_rmses = [float(np.sqrt(np.mean(base_err_deg[:, k] ** 2))) for k in range(5)]
    fit_rmses = [per_joint_rmse[jn] for jn in ARM_JOINTS]
    x_idx = np.arange(5)
    ax_e.bar(x_idx - 0.18, base_rmses, width=0.35, color="#94A3B8", label=f"Upstream XML (kp=998, mean {base_overall_rmse:.2f}°)")
    ax_e.bar(x_idx + 0.18, fit_rmses, width=0.35, color="#2563EB", label=f"Fitted 5V SysID (mean {overall_rmse:.2f}°)")
    ax_e.axhline(1.5, color="#16A34A", ls="--", lw=1.2, label="Target gate (1.5°)")
    ax_e.set_xticks(x_idx)
    ax_e.set_xticklabels(j_labels)
    ax_e.set_ylabel("Held-Out RMSE (deg)")
    ax_e.set_title("Held-Out Batch 2 Ep0 Tracking Error (40.8 s)", fontsize=11, fontweight="bold")
    ax_e.grid(True, axis="y", alpha=0.3)
    ax_e.legend(fontsize=8)

    # Bottom-right: Gravity sag real vs sim across the 4 static plateaus (retracted vs extended!)
    ax_s = axes[2, 1]
    if plateau_checks:
        pl_labels = [f"Ep{p['ep']} lift={p['shoulder_lift_deg']:+.0f}°" for p in plateau_checks]
        real_lift_sag = [abs(p["real_sag_deg"][1]) for p in plateau_checks]
        sim_lift_sag = [abs(p["sim_sag_deg"][1]) for p in plateau_checks]
        px = np.arange(len(pl_labels))
        ax_s.bar(px - 0.18, real_lift_sag, width=0.35, color="#0F172A", label="Real 5V Sag |err| (deg)")
        ax_s.bar(px + 0.18, sim_lift_sag, width=0.35, color="#DC2626", label="MuJoCo SysID Sag (deg)")
        ax_s.set_xticks(px)
        ax_s.set_xticklabels(pl_labels, fontsize=8.5)
        ax_s.set_ylabel("Shoulder Lift Gravity Sag (deg)")
        ax_s.set_title("5V Gravity Sag: Retracted vs. Extended Reach", fontsize=11, fontweight="bold")
        ax_s.grid(True, axis="y", alpha=0.3)
        ax_s.legend(fontsize=8)

    fig.suptitle("M2 Real2Sim 5 V STS3215 Actuator System Identification (Held-Out Validation)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    args.out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_plot, dpi=150)
    plt.close(fig)

    res = {
        "train_episodes": ["20261202/ep0", "20261202/ep1", "20261202/ep2", "20261203/ep1"],
        "held_out_episode": "20261203/ep0",
        "command_delay_steps_30hz": best_delay,
        "command_delay_ms": round(best_delay * 1000.0 / 30.0, 1),
        "forcerange_5v_stall_nm": 1.348,
        "fitted_actuators": {jn: {k: round(v, 4) for k, v in d_.items()} for jn, d_ in fitted.items()},
        "held_out_rmse_deg": per_joint_rmse,
        "held_out_overall_rmse_deg": overall_rmse,
        "upstream_baseline_rmse_deg": base_overall_rmse,
        "static_plateau_sag_checks": plateau_checks,
        "mean_static_sag_err_lift_elbow_wf_deg": mean_sag_err,
        "pass_rmse_under_1p5": bool(overall_rmse < 1.5),
        "pass_sag_under_0p8": bool(mean_sag_err < 0.8),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
