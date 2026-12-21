"""Unit, Kinematic & 5V MuJoCo Closed-Loop Physics Tests for v0.8.0 Operational-Space Framework.

Covers:
  1. Exact SE(3) Jaw-Pivot Tool Calibration (`CartesianLeveler` in `rl_v2/harness/cartesian_ik.py`):
     - `blade_fk`, `solve_wrist_level`, `solve_level_trim` pure `p_blade` pivot (`Δz ≈ 0 mm`),
       zero Euler roll residual on `bench_level_calib_185407`, and physical front-viewer roll polarity.
  2. Stage 1 Pre-Arming Optical Hard Gate (`rl_v2/harness/capabilities.py`).
  3. Single Source of Truth `rl_v2/control_contract.py` (`HOLLOW_BALL_G_EFF_MPS2 = 5.886`,
     `DeployContractV2`, `BiasConsistentBallEKF3State` + Smith Predictor, `BladeOperationalSpaceMapper`
     bit-exact `q[:3]` lock and `0.00 deg` pitch handoff continuity).
  4. Stage 6 Unified 5-Phase Hybrid Energy Automaton (`UnifiedOperationalJuggleController` in
     `rl_v2/harness/juggle_supervisor.py`) closed-loop 30 Hz 5V MuJoCo cycle:
     `armed -> soft_catch (<2 cm rebound) -> balance_lock -> pop_launch -> rhythm_juggle (>=8 in-band
     5-15 cm bounces) -> request_catch_and_hold() -> soft_catch (<2 cm rebound) -> balance_lock`.
  5. Stage 3 Above-the-Fold Workbench UI & Bilingual Contract (`index.html`, `i18n.js`, `studio.css`,
     `main.js`, `state_view.js`).
"""
from __future__ import annotations

import math
from pathlib import Path
import re

import mujoco
import numpy as np
import pytest

from rl_v2.control_contract import (
    BLADE_RADIUS_NOM_M,
    BallEKFConfig,
    BiasConsistentBallEKF3State,
    BladeOperationalSpaceMapper,
    BladeTaskCommand,
    DeployContractV2,
    HOLLOW_BALL_G_EFF_MPS2,
    ema_joint_vel,
    extract_deploy_contract_v2,
    normalize_uv_to_meters,
)
from rl_v2.env_cn2_juggle import CN2JuggleEnv
from rl_v2.harness.capabilities import CapabilityInput, evaluate_capabilities
from rl_v2.harness.cartesian_ik import CartesianLeveler
from rl_v2.harness.config import HarnessConfig
from rl_v2.harness.juggle_supervisor import (
    BalanceFirstJuggleSupervisor,
    UnifiedJuggleConfig,
    UnifiedOperationalJuggleController,
)
from rl_v2.harness.state_machine import HarnessMode


REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = REPO_ROOT / "rl_v2" / "harness" / "static"


# ==============================================================================
# 1. Exact SE(3) Jaw-Pivot Tool Calibration (`cartesian_ik.py`)
# ==============================================================================
def test_se3_jaw_pivot_calibration_bench_185407() -> None:
    """Verify exact SE(3) jaw-pivoted `T_grip_blade` eliminates Euler cross-talk & lever-arm Z drop."""
    leveler = CartesianLeveler()
    # Real workbench calibrated level pose from runs_local/real_20261221_185407:
    # q_sum = -50.64 + 29.71 + 58.73 = +37.80 deg -> gp_off = 37.80 - 24.17 = +13.63 deg
    # wrist_roll = -91.04 deg -> gr_off = -91.04 - (-85.89) = -5.15 deg
    q_bench = np.array([-11.87, -50.64, 29.71, 58.73, -91.04], dtype=np.float64)
    leveler.set_tool_calibration(13.63, -5.15)

    fk = leveler.blade_fk(q_bench)
    assert abs(fk["pitch_deg"]) < 0.08, f"Expected 0.0 deg pitch residual, got {fk['pitch_deg']}"
    assert abs(fk["roll_deg"]) < 0.08, f"Expected 0.0 deg Euler roll residual, got {fk['roll_deg']}"
    assert fk["total_tilt_deg"] < 0.10, f"Expected <0.10 deg total tilt, got {fk['total_tilt_deg']}"
    # Jaw-pivoted SE(3) height must stay at true ~180 mm workbench elevation (not depressed to ~81 mm)
    assert 165.0 <= fk["z_mm"] <= 215.0, f"Unexpected SE(3) blade z_mm={fk['z_mm']}"

    # Direct `calibrate_from_level_pose` must yield 0.00 deg tilt even under non-zero pan
    leveler2 = CartesianLeveler()
    leveler2.calibrate_from_level_pose(q_bench)
    fk2 = leveler2.blade_fk(q_bench)
    assert fk2["total_tilt_deg"] < 0.05

    # `solve_wrist_level` on a tilted perturbation must level to 0.0 deg around calibrated tool frame
    # without snapping 14.5 deg back to uncalibrated XML!
    q_perturbed = q_bench + np.array([0.0, 0.0, 0.0, -4.0, +3.5])
    assert leveler.blade_fk(q_perturbed)["total_tilt_deg"] > 4.0
    status_lvl, q_leveled, _ = leveler.solve_wrist_level(q_perturbed)
    assert status_lvl in ("leveled", "already_level", True)
    assert np.allclose(q_leveled[:3], q_perturbed[:3], atol=1e-9)
    assert np.max(np.abs(q_leveled[3:5] - q_bench[3:5])) < 0.35
    assert leveler.blade_fk(q_leveled)["total_tilt_deg"] < 0.15


def test_se3_pure_blade_pivot_trim_and_physical_roll_polarity() -> None:
    """Verify pure `p_blade` pitch/roll trims keep `Δz ≈ 0 mm` and physical front-viewer left/right match."""
    leveler = CartesianLeveler()
    q_bench = np.array([-11.87, -50.64, 29.71, 58.73, -91.04], dtype=np.float64)
    leveler.calibrate_from_level_pose(q_bench)
    fk0 = leveler.blade_fk(q_bench)

    # Pure +3.0 deg pitch trim should pivot cleanly around `blade_center` (Δz ≈ 0 mm)
    ok_p, q_pitch, _ = leveler.solve_level_trim(q_bench, dpitch_deg=3.0, droll_deg=0.0, dz_mm=0.0)
    assert ok_p is True
    fk_p = leveler.blade_fk(q_pitch)
    assert fk_p["pitch_deg"] == pytest.approx(fk0["pitch_deg"] + 3.0, abs=0.35)
    assert abs(fk_p["z_mm"] - fk0["z_mm"]) <= 0.8

    # Physical front-viewer polarity check (standing in front of desk facing robot):
    # - Operator's physical RIGHT is +Y_world (+u_ax); pressing "↘ 右侧压低" (`dpad-right`, sign=-1 -> droll_deg=-2.0)
    #   MUST lower the +u_ax (+Y_world) edge (`u_ax[2] < 0`, `roll_deg` decreases by ~2.0 deg)!
    # - Operator's physical LEFT is -Y_world (-u_ax); pressing "↙ 左侧压低" (`dpad-left`, sign=+1 -> droll_deg=+2.0)
    #   MUST lower the -u_ax (-Y_world) edge (`u_ax[2] > 0`, `roll_deg` increases by ~2.0 deg)!
    ok_r, q_right_down, _ = leveler.solve_level_trim(q_bench, droll_deg=-2.0)
    ok_l, q_left_down, _ = leveler.solve_level_trim(q_bench, droll_deg=+2.0)
    assert ok_r and ok_l

    _, R_r = leveler._calibrated_blade_pose(np.deg2rad(q_right_down))
    _, R_l = leveler._calibrated_blade_pose(np.deg2rad(q_left_down))
    # u_ax = R[:, 1] points toward operator's physical right (+Y_world when pan ~ 0)
    assert float(R_r[2, 1]) < -0.02, "dpad-right (sign=-1) must lower physical right (+u_ax) edge!"
    assert float(R_l[2, 1]) > +0.02, "dpad-left (sign=+1) must lower physical left (-u_ax) edge!"


# ==============================================================================
# 2. Stage 1 Pre-Arming Optical Hard Gate (`capabilities.py`)
# ==============================================================================
def _ready_real_cap_input(**overrides) -> CapabilityInput:
    base = dict(
        backend="real",
        mode=HarnessMode.HOLD,
        torque_enabled=True,
        dry_run=False,
        hw_fault=False,
        leader_connected=True,
        leader_aligned=True,
        gripper_locked=True,
        grip_pct=25.0,
        blade_visible=True,
        blade_visible_consec=10,
        wrist_cam_ok=True,
        blade_fk={"x_mm": 330.0, "y_mm": 0.0, "z_mm": 205.0, "pitch_deg": 0.0, "roll_deg": 0.0, "total_tilt_deg": 0.0},
        wrist_flex_deg=60.0,
        min_voltage_v=5.05,
        max_temp_c=32.0,
        workflow_stage="rl",
        estop_active=False,
        retract_active=False,
        lift_active=False,
        prepare_started=True,
        rl_policy_enabled=False,
        prepare_method="teleop",
        rl_task_mode="balance",
        juggle_policy_available=True,
        juggle_tape_confirmed=True,
        blade_scale_ratio=1.02,
        blade_top_clipped=False,
        juggle_sensor_mode="wrist_only",
    )
    base.update(overrides)
    return CapabilityInput(**base)


def test_stage1_pre_arming_optical_hard_gate() -> None:
    cfg = HarnessConfig()
    expected_msg = "拍面过近或远端出画，请回 Prepare 按木柄低位标线重握"

    # 1. Compliant grasp passes cleanly
    rep_ok = evaluate_capabilities(_ready_real_cap_input(blade_scale_ratio=1.05, blade_top_clipped=False), cfg)
    assert rep_ok.optical_fov_ok is True
    assert rep_ok.can_start_rl_mode is True
    assert rep_ok.rl_launch_ready is True

    # 2. Top-clipped far rim blocks REAL wrist-only launch
    rep_clip = evaluate_capabilities(_ready_real_cap_input(blade_top_clipped=True), cfg)
    assert rep_clip.optical_fov_ok is False
    assert rep_clip.optical_fov_blocker == expected_msg
    assert rep_clip.can_start_rl_mode is False
    assert rep_clip.rl_launch_ready is False
    assert expected_msg in rep_clip.start_rl_mode_blockers

    # 3. Choked-up oversize scale (> 1.24x) blocks REAL wrist-only launch
    rep_big = evaluate_capabilities(_ready_real_cap_input(blade_scale_ratio=1.34), cfg)
    assert rep_big.optical_fov_ok is False
    assert rep_big.can_start_rl_mode is False
    assert expected_msg in rep_big.rl_launch_blockers

    # 4. Too-small scale (< 0.78x) blocks REAL wrist-only launch
    rep_small = evaluate_capabilities(_ready_real_cap_input(blade_scale_ratio=0.71), cfg)
    assert rep_small.optical_fov_ok is False
    assert rep_small.can_start_rl_mode is False

    # 5. Unmeasured legacy/mock default (`blade_scale_ratio=0.0`) & dual-cam mode remain unblocked
    rep_unmeas = evaluate_capabilities(_ready_real_cap_input(blade_scale_ratio=0.0, blade_top_clipped=False), cfg)
    assert rep_unmeas.optical_fov_ok is True and rep_unmeas.can_start_rl_mode is True

    rep_dual = evaluate_capabilities(
        _ready_real_cap_input(
            rl_task_mode="juggle",
            blade_scale_ratio=1.34,
            blade_top_clipped=True,
            juggle_sensor_mode="wrist_top_fusion",
        ),
        cfg,
    )
    assert rep_dual.optical_fov_ok is True and rep_dual.can_start_rl_mode is True


# ==============================================================================
# 3. Single Source of Truth `control_contract.py`
# ==============================================================================
def test_control_contract_v2_and_bias_ekf_smith_predictor() -> None:
    assert HOLLOW_BALL_G_EFF_MPS2 == pytest.approx(5.886, abs=1e-6)

    # DeployContractV2 roundtrip & legacy checkpoint fallback
    dc = DeployContractV2(control_space="wrist_2dof_residual", act_dim=2, obs_dim=20)
    dc2 = extract_deploy_contract_v2({"deploy_contract": dc.to_dict()})
    assert dc2.schema_version == 2 and dc2.control_space == "wrist_2dof_residual"
    legacy = extract_deploy_contract_v2({"model_state": {}})
    assert legacy.schema_version == 1 and legacy.control_space == "legacy_joint_5dof" and legacy.act_dim == 5

    # Causal EMA & normalized uv->meters
    v_f = ema_joint_vel(np.zeros(5), np.ones(5), alpha=0.30)
    assert np.allclose(v_f, 0.30 * np.ones(5))
    uv_m = normalize_uv_to_meters(np.array([0.5, -0.5]), blade_radius_m=BLADE_RADIUS_NOM_M, blade_scale_ratio=1.20, apply_scale_correction=True)
    assert np.allclose(uv_m, np.array([0.5, -0.5]) * BLADE_RADIUS_NOM_M / 1.20)

    # 3-State Bias-Consistent Ball EKF + Smith Predictor convergence on [+5.0, -4.5] deg static bias
    ekf = BiasConsistentBallEKF3State(BallEKFConfig(vis_delay_steps=2, act_delay_steps=3))
    true_bias = np.deg2rad([5.0, -4.5])
    p = np.array([-0.015, 0.012], dtype=np.float64)
    v = np.zeros(2, dtype=np.float64)
    dt = 1.0 / 30.0

    # Test arming seed without f000 double-stepping
    ekf.seed_from_arming([p - np.array([0.001, 0.0]), p], frame_dts_s=dt, vis_seq=10)
    x_now0, _, _ = ekf.step(p + np.array([0.05, 0.05]), ball_visible=True, dt_s=dt, tilt_meas_uw_rad=np.zeros(2), vis_seq=10)
    assert np.allclose(x_now0[:, 0], p, atol=5e-3), "f000 seeded vis_seq must not double-update!"

    p_hist = [p.copy(), p.copy(), p.copy()]
    for k in range(1, 46):
        # Hold ball gently near center using true physics with uncalibrated bias
        tilt_cmd = np.clip(0.8 * p + 0.5 * v, -0.14, 0.14)
        acc = -HOLLOW_BALL_G_EFF_MPS2 * (tilt_cmd + true_bias)
        p = np.clip(p + v * dt + 0.5 * acc * dt * dt, -0.065, 0.065)
        v = np.clip(v + acc * dt, -0.4, 0.4)
        p_hist.append(p.copy())
        p_del = p_hist[-3]  # 2-tick vision lag
        # Simulate 15 Hz camera frame freshness (every 2nd 30 Hz control tick)
        v_seq = 10 + (k // 2)
        ekf.push_sent_command(tilt_cmd)
        _, x_smith, b_est = ekf.step(
            p_del,
            ball_visible=True,
            dt_s=dt,
            tilt_meas_uw_rad=tilt_cmd,
            vis_seq=v_seq,
        )
        assert np.all(np.isfinite(x_smith))

    bias_err_deg = np.max(np.abs(np.rad2deg(b_est - true_bias)))
    assert bias_err_deg < 0.75, f"Expected <0.75 deg bias estimation error in 1.5s, got {bias_err_deg:.2f} deg"

    # Gap-scaled re-acquisition (`prev_lost_ticks >= 2`) snaps position immediately while preserving bias
    b_saved = ekf.tilt_bias_rad.copy()
    for k in range(3):
        ekf.step(None, ball_visible=False, dt_s=dt, tilt_meas_uw_rad=np.zeros(2), vis_seq=100 + k)
    assert ekf.prev_lost_ticks >= 2
    p_jump = np.array([0.042, -0.038])
    x_now_snap, _, b_after = ekf.step(
        p_jump, ball_visible=True, dt_s=dt, tilt_meas_uw_rad=np.zeros(2), vis_seq=200, ball_conf=0.90
    )
    assert np.allclose(ekf.x_del[:, 0], p_jump, atol=1e-6)
    assert np.allclose(ekf.x_del[:, 1], 0.0, atol=1e-6)
    assert np.allclose(b_after, b_saved, atol=0.02)

    # Monocular +dw bounce parallax spike freezes w-bias corruption
    b_w_before = float(ekf.tilt_bias_rad[1])
    p_par = p_jump + np.array([0.0, 0.020])  # +0.60 m/s apparent +w jump in 1 tick
    ekf.step(p_par, ball_visible=True, dt_s=dt, tilt_meas_uw_rad=np.zeros(2), vis_seq=201, ball_conf=0.90)
    assert abs(float(ekf.tilt_bias_rad[1]) - b_w_before) < 1e-3


def test_operational_space_mapper_arm_lock_and_zero_handoff_step() -> None:
    mapper = BladeOperationalSpaceMapper()
    q_ctrl0 = np.deg2rad([0.0, -64.47, 16.0, 72.63, -85.89])
    q_meas0 = q_ctrl0 + np.deg2rad([0.0, -1.1, -2.4, -1.8, 0.0])
    mapper.calibrate_anchor(q_ctrl0, q_meas0)

    # Perturbed measured arm sag + moving arm velocity (simulating end of SOFT_CATCH -> BALANCE_LOCK)
    q_meas = q_meas0 + np.deg2rad([0.0, -1.5, +3.2, -1.7, 0.0])
    qd_meas = np.deg2rad([0.0, +8.0, -14.0, +6.0, 0.0])

    cmd_free = BladeTaskCommand(dz_m=0.0, vz_mps=0.0, theta_u_rad=0.02, theta_w_rad=-0.03, freeze_arm=False)
    cmd_lock = BladeTaskCommand(dz_m=0.0, vz_mps=0.0, theta_u_rad=0.02, theta_w_rad=-0.03, freeze_arm=True)
    q_free = mapper.map_command(cmd_free, q_meas, qd_meas)
    q_lock = mapper.map_command(cmd_lock, q_meas, qd_meas)

    # Bit-exact lock of shoulder_pan, shoulder_lift, elbow_flex in BALANCE_LOCK
    assert np.array_equal(q_lock[:3], q_ctrl0[:3])
    # 0.00 deg pitch & roll step discontinuity across SOFT_CATCH <-> BALANCE_LOCK handoff!
    assert np.allclose(q_free, q_lock, atol=1e-12)


# ==============================================================================
# 4. Stage 6 5-Phase `UnifiedOperationalJuggleController` in 30 Hz 5V MuJoCo
# ==============================================================================
def test_5phase_unified_operational_juggle_controller_5v_mujoco() -> None:
    """Closed-loop 30 Hz 5V MuJoCo proof of all 5 phases + >=8 consecutive 5-15 cm bounces."""
    env = CN2JuggleEnv(
        obs_mode="oracle",
        domain_rand=False,
        use_balance_residual=False,
        fixed_start_mode="rest",
        seed=42,
    )
    env.reset(seed=42)
    m, d = env.m, env.d
    dt_sim = float(m.opt.timestep)
    substeps = max(1, int(round((1.0 / 30.0) / dt_sim)))
    eff_dt = substeps * dt_sim
    ball_r = float(env.ball_radius)

    # Settle physical 5V arm under gravity at bent-elbow juggle-ready pose and level wrist
    mujoco.mj_resetData(m, d)
    q_base = np.deg2rad([0.0, -68.0, 38.0, 54.16, -85.89])
    d.qpos[env.q_adr] = q_base.copy()
    d.qpos[env.grip_qadr] = 0.45
    d.ctrl[env.grip_act] = 0.45
    q_ctrl = q_base.copy()
    steps_250ms = max(1, int(round(0.25 / dt_sim)))
    for _ in range(8):
        for _ in range(steps_250ms):
            d.ctrl[:5] = q_ctrl
            mujoco.mj_step(m, d)
        _, _, u_ax, w_ax = env.blade_frame()
        q_ctrl[3] += 0.9 * w_ax[2]
        q_ctrl[4] += 0.9 * u_ax[2] / 0.912

    q_ctrl0 = q_ctrl.copy()
    q_meas0 = d.qpos[env.q_adr].copy()
    p0 = d.site_xpos[env.blade_site].copy()

    # Drop ball from 10 cm above paddle with (+10, -8) mm lateral offset
    d.qpos[env.ball_qadr : env.ball_qadr + 3] = p0 + np.array([0.010, -0.008, ball_r + 0.100])
    d.qpos[env.ball_qadr + 3 : env.ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[env.ball_vadr : env.ball_vadr + 6] = 0.0
    mujoco.mj_forward(m, d)

    hcfg = HarnessConfig(juggle_rhythm="rhythm_juggle")
    ctl = UnifiedOperationalJuggleController(harness_cfg=hcfg, juggle_cfg=UnifiedJuggleConfig())
    ctl.reset(q_ctrl0_deg=np.rad2deg(q_ctrl0), q_meas0_deg=np.rad2deg(q_meas0))
    ctl.mapper.calibrate_from_mujoco(
        m,
        d,
        blade_site=env.blade_site,
        q_adr=env.q_adr,
        v_adr=env.v_adr,
        q_ctrl0_rad=q_ctrl0,
        q_meas0_rad=q_meas0,
    )

    phases_seen: list[str] = [ctl.phase]
    apexes_cm: list[float] = []
    in_air = False
    cur_apex_cm = 0.0
    catch1_reb_cm = 0.0
    touched1 = False
    catch2_reb_cm = 0.0
    touched2 = False
    park_requested = False

    for step in range(int(10.5 / eff_dt)):
        c_b, n_ax, u_ax, w_ax = env.blade_frame()
        w_h = np.array([w_ax[0], w_ax[1], 0.0])
        w_h /= max(1e-6, float(np.linalg.norm(w_h)))
        u_h = np.array([u_ax[0], u_ax[1], 0.0])
        u_h /= max(1e-6, float(np.linalg.norm(u_h)))
        rel = d.xpos[env.ball_body] - c_b
        u_m = float(rel @ u_h)
        w_m = float(rel @ w_h)
        h_gap = max(0.0, float(rel @ n_ax) - ball_r)

        site_v6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, env.blade_site, site_v6, 0)
        v_rel = d.qvel[env.ball_vadr : env.ball_vadr + 3] - site_v6[3:6]
        vu = float(v_rel @ u_h)
        vw = float(v_rel @ w_h)
        vz = float(d.qvel[env.ball_vadr + 2])

        if sum(5.0 <= a <= 15.0 for a in apexes_cm) >= 8 and not park_requested:
            park_requested = True
            ctl.request_catch_and_hold(True)

        vis = step >= 1
        res = ctl.step_joints(
            dt_s=eff_dt,
            q_meas_deg=np.rad2deg(d.qpos[env.q_adr]),
            qd_meas_deg_s=np.rad2deg(d.qvel[env.v_adr]),
            ball_visible=vis,
            u_m=u_m,
            w_m=w_m,
            vu_mps=vu,
            vw_mps=vw,
            ball_z_gap_m=h_gap if vis else None,
            ball_vz_mps=vz if vis else None,
        )
        if phases_seen[-1] != res.phase:
            phases_seen.append(res.phase)

        if res.phase == "balance_lock":
            assert np.allclose(res.q_target_deg[:3], np.rad2deg(q_ctrl0[:3]), atol=1e-11)

        d.ctrl[:5] = np.deg2rad(res.q_target_deg)
        for _ in range(substeps):
            mujoco.mj_step(m, d)
            _, _, hs_raw, _ = env.ball_in_blade()
            hs = max(0.0, hs_raw - ball_r)
            vzs = float(d.qvel[env.ball_vadr + 2])
            if res.phase == "soft_catch" and not park_requested:
                if hs < 0.0015:
                    touched1 = True
                elif touched1 and vzs > 0.02 and (ctl._stroke_t0 < 0 or (ctl._t_total - ctl._stroke_t0) < 0.24):
                    catch1_reb_cm = max(catch1_reb_cm, hs * 100.0)
            elif res.phase == "soft_catch" and park_requested:
                if hs < 0.0015:
                    touched2 = True
                elif touched2 and vzs > 0.02 and (ctl._stroke_t0 < 0 or (ctl._t_total - ctl._stroke_t0) < 0.24):
                    catch2_reb_cm = max(catch2_reb_cm, hs * 100.0)
            if res.phase in ("pop_launch", "rhythm_juggle"):
                if hs * 100.0 > 2.0 and vzs > 0.08:
                    in_air = True
                    cur_apex_cm = max(cur_apex_cm, hs * 100.0)
                elif in_air and hs * 100.0 < 0.55 and vzs <= 0.05:
                    apexes_cm.append(round(cur_apex_cm, 2))
                    cur_apex_cm = 0.0
                    in_air = False

    u_end, w_end, h_end, _ = env.ball_in_blade()
    final_r_mm = math.hypot(u_end, w_end) * 1000.0
    in_band_count = sum(5.0 <= a <= 15.0 for a in apexes_cm)

    assert phases_seen == [
        "armed",
        "soft_catch",
        "balance_lock",
        "pop_launch",
        "rhythm_juggle",
        "soft_catch",
        "balance_lock",
    ], f"Expected complete 5-phase lifecycle, got {phases_seen}"
    assert catch1_reb_cm < 2.0, f"Initial Soft-Catch rebound {catch1_reb_cm:.2f} cm exceeded 2.0 cm"
    assert in_band_count >= 8, f"Expected >=8 in-band [5,15] cm bounces, got {in_band_count} ({apexes_cm})"
    assert catch2_reb_cm < 2.0, f"Final Soft-Catch rebound {catch2_reb_cm:.2f} cm exceeded 2.0 cm"
    assert final_r_mm < 20.0, f"Expected parked ball centered <20 mm, got {final_r_mm:.2f} mm"
    assert abs((h_end - ball_r) * 1000.0) < 2.0


def test_wrist_only_schaal_fallback_and_legacy_supervisor_compat() -> None:
    ctl = UnifiedOperationalJuggleController()
    ctl.reset(q_ctrl0_deg=np.array([0.0, -64.47, 16.0, 72.63, -85.89]), start_phase="rhythm_juggle")
    r1 = ctl.step_joints(dt_s=1.0 / 30.0, q_meas_deg=np.array([0.0, -64.47, 16.0, 72.63, -85.89]), ball_visible=False)
    assert r1.phase == "rhythm_juggle" and r1.q_target_deg is not None and r1.q_target_deg.shape == (5,)

    sup = BalanceFirstJuggleSupervisor(HarnessConfig(), balance_policy_fn=lambda obs: np.zeros(5))
    act = sup.compute_action(
        obs_34=np.zeros(34, dtype=np.float32),
        b_obs_4d=np.zeros(4, dtype=np.float64),
        ball_visible=True,
        dist_mm=5.0,
        dt_s=1.0 / 30.0,
        q_meas_deg=np.zeros(5),
        qd_meas_deg_s=np.zeros(5),
        q_home_deg=np.zeros(5),
        q_target_deg=np.zeros(5),
    )
    assert act.phase == "lock_center" and act.action_5.shape == (5,)


# ==============================================================================
# 5. Stage 3 Above-the-Fold Workbench UI & Bilingual Contract
# ==============================================================================
def test_stage3_above_the_fold_ui_and_i18n_contract() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    css = (STATIC_DIR / "css" / "studio.css").read_text(encoding="utf-8")
    i18n = (STATIC_DIR / "js" / "i18n.js").read_text(encoding="utf-8")
    main_js = (STATIC_DIR / "js" / "main.js").read_text(encoding="utf-8")
    sv_js = (STATIC_DIR / "js" / "state_view.js").read_text(encoding="utf-8")

    # 1. Above-the-fold DOM ordering: Hero Card & Start/Cancel buttons MUST precede `<details id="rlLevelTrimBox">`
    idx_hero = html.index('id="rlHeroCard"')
    idx_start = html.index('id="btnStartRlMode"')
    idx_trim = html.index('id="rlLevelTrimBox"')
    assert idx_hero < idx_start < idx_trim, "Hero status & Start RL CTA must appear ABOVE #rlLevelTrimBox!"

    # 2. `#rlLevelTrimBox` must be collapsed by default (no `open` attribute on `<details id="rlLevelTrimBox"...>`)
    trim_tag = re.search(r'<details[^>]*id="rlLevelTrimBox"[^>]*>', html)
    assert trim_tag is not None
    assert "open" not in trim_tag.group(0), "#rlLevelTrimBox must be collapsed by default!"

    # 3. Physical operator-front roll D-pad polarity (`dpad-left` sign="1", `dpad-right` sign="-1")
    left_btn = re.search(r'<button[^>]*class="[^"]*dpad-left[^"]*"[^>]*>', html)
    right_btn = re.search(r'<button[^>]*class="[^"]*dpad-right[^"]*"[^>]*>', html)
    assert left_btn is not None and 'data-trim-sign="1"' in left_btn.group(0)
    assert right_btn is not None and 'data-trim-sign="-1"' in right_btn.group(0)

    # 4. New 1-click actions, safety gate pills, and HOLD ball alert banner exist & are wired
    for elem_id in (
        "holdBallAlertBanner",
        "btnSaveAndStartRl",
        "btnAutoLevelBallRoll",
        "prepGripGuardPill",
        "prepOptFovPill",
        "rlGripGuardPill",
        "rlOptFovPill",
    ):
        assert f'id="{elem_id}"' in html, f"Missing #{elem_id} in index.html"

    assert '"save_and_start_rl"' in main_js
    assert '"auto_level_ball_roll"' in main_js
    assert "arm_block_reason" in sv_js
    assert "hold_ball_alert" in sv_js
    assert ".rl-hero.armed" in css and ".rl-hero.hold-paused" in css and ".btn-pulse-urgent" in css

    # 5. Zero duplicate keys inside zh / en sections of i18n.js
    assert i18n.count("btnSaveAndStartRl:") == 2
    assert i18n.count("btnAutoLevelBallRoll:") == 2
