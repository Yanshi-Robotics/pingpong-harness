"""Unit & integrated MuJoCo SIM tests for Smooth 2-DoF KF+PD Balancer, vis_seq dedup,
hand-clearance arming guard, grip_scale_warning, and soft wrist STS3215 register profiles."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "real2sim") not in sys.path:
    sys.path.insert(0, str(REPO / "real2sim"))

import mujoco
import numpy as np

from gripper_guard import (
    ALL_JOINTS,
    ARM_JOINTS,
    WRIST_JOINTS,
    apply_sram_acceleration_profile,
    configure_safe_follower_registers,
)
from rl_v2.env_cn2 import BLADE_RADIUS_M, CN2DirectGraspEnv, point_on_cn2_blade_mm
from rl_v2.harness.config import ARM_JOINT_LIMITS_DEG, HarnessConfig
from rl_v2.harness.smooth_balance import (
    SmoothBalanceConfig,
    SmoothWristPDController,
    evaluate_grip_scale_warning,
)
from rl_v2.harness.state_machine import BalanceHarnessFSM, HarnessMode, StepInput


def _make_step_input(
    t: float,
    q_deg: np.ndarray,
    *,
    ball_uv: tuple[float, float] = (0.0, 0.0),
    ball_vis: bool = True,
    blade_vis: bool = True,
    q_cmd_prev: np.ndarray | None = None,
    vis_seq: int | None = None,
    dt_s: float = 1.0 / 30.0,
) -> StepInput:
    q = np.asarray(q_deg, dtype=np.float64)
    return StepInput(
        now_s=t,
        dt_s=dt_s,
        q_meas_deg=q.copy(),
        qd_meas_deg_s=np.zeros(5, dtype=np.float64),
        grip_meas_pct=15.0,
        q_cmd_prev_deg=q.copy() if q_cmd_prev is None else np.asarray(q_cmd_prev, dtype=np.float64).copy(),
        ball_uv_norm=np.asarray(ball_uv, dtype=np.float64),
        ball_visible=bool(ball_vis),
        blade_visible=bool(blade_vis),
        voltage_v=np.full(6, 5.0, dtype=np.float64),
        current_ma=np.full(6, 150.0, dtype=np.float64),
        load_pct=np.full(6, 20.0, dtype=np.float64),
        temp_c=np.full(6, 32.0, dtype=np.float64),
        vis_seq=vis_seq,
    )


def test_smooth_wrist_pd_freezes_heavy_joints_signs_and_rate_clamps() -> None:
    """Verify q[0:3] stay bit-exact frozen, tilt signs oppose ball offset, and slew-rate/tilt clamps hold."""
    cfg = SmoothBalanceConfig(
        kp_rad_per_m=1.5,
        kd_rad_per_mps=0.95,
        ki_rad_per_ms=0.30,
        max_tilt_deg=10.0,
        max_int_deg=2.5,
        lpf_alpha=0.35,
        max_rate_deg_s=45.0,
    )
    ctrl = SmoothWristPDController(cfg)
    q_home = np.array([0.0, -67.0, 42.0, 68.0, -84.0], dtype=np.float64)
    q_sag = np.array([0.2, -1.3, -4.0, -1.6, 0.1], dtype=np.float64)
    q_anchor = q_home + q_sag
    ctrl.reset(q_home, q_anchor, init_ball_uv_norm=np.array([0.0, 0.0]), vis_seq=1)

    # 1. Ball offset toward +w (far tip, +40 mm) and +u (left, +40 mm):
    #    To roll ball back toward center, blade must tilt tip UP (-wrist_flex) and left UP (-wrist_roll)!
    prev_q = q_anchor.copy()
    dt = 1.0 / 30.0
    max_step_deg = cfg.max_rate_deg_s * dt + 1e-6
    for k in range(2, 35):
        q_tgt, act_eq, b4 = ctrl.step(
            q_meas_deg=q_home,
            ball_uv_norm=np.array([0.040 / BLADE_RADIUS_M, 0.040 / BLADE_RADIUS_M]),
            ball_visible=True,
            dt_s=dt,
            vis_seq=k,
        )
        # Heavy joints q[0:3] MUST remain bit-exact frozen at anchor (including gravity-sag FF!)
        assert np.array_equal(q_tgt[:3], q_anchor[:3])
        assert np.allclose(act_eq[:3], 0.0)
        # Slew-rate limit strictly honored every single tick
        assert float(np.max(np.abs(q_tgt - prev_q))) <= max_step_deg
        assert np.all(np.isfinite(b4))
        prev_q = q_tgt.copy()

    # After settling on (+u, +w) > 0, both wrist_flex and wrist_roll must move NEGATIVE from anchor
    assert prev_q[3] < q_anchor[3] - 2.0, f"Expected negative wrist_flex tilt-up, got {prev_q[3]:.2f} vs {q_anchor[3]:.2f}"
    assert prev_q[4] < q_anchor[4] - 2.0, f"Expected negative wrist_roll left-up, got {prev_q[4]:.2f} vs {q_anchor[4]:.2f}"
    # Integral trim strictly bounded by max_int_deg
    assert float(np.max(np.abs(np.rad2deg(ctrl.int_uw_rad)))) <= cfg.max_int_deg + 1e-6
    # Tilt magnitude bounded by max_tilt_deg (wrist_roll amplified by 1 / cos_grip_pitch)
    assert abs(prev_q[3] - q_anchor[3]) <= cfg.max_tilt_deg + 1e-4
    assert abs(prev_q[4] - q_anchor[4]) <= (cfg.max_tilt_deg / ctrl.cos_grip_pitch) + 1e-4


def test_duplicate_vis_seq_invariance_in_fsm_and_smooth_kf() -> None:
    """Duplicate vis_seq packets MUST NOT halve FdVelV2 velocity or double-count arming ticks."""
    cfg = HarnessConfig(
        mode="sim",
        sag_cal_s=0.05,
        arm_consec_frames=2,
        balance_controller_mode="ppo",
    )
    fsm = BalanceHarnessFSM(cfg, policy_fn=lambda _obs: np.zeros(5, dtype=np.float32), act_hist=4)
    q0 = np.array([0.0, -66.0, 40.0, 68.0, -84.0], dtype=np.float64)
    assert fsm.enter_hold(q0, 15.0)[0]
    assert fsm.start_rl(q0, now_s=1.0)[0]
    t = 1.0
    for s_id in range(1, 5):
        t += 1.0 / 30.0
        fsm.step(_make_step_input(t, q0, ball_vis=False, vis_seq=s_id), wall_s=t)

    # Same vis_seq=10 repeated 4 times in RL_ARMED MUST count as ONLY 1 arming frame (never fires RL_ACTIVE!)
    for _ in range(4):
        t += 1.0 / 30.0
        out = fsm.step(_make_step_input(t, q0, ball_uv=(0.05, 0.0), ball_vis=True, vis_seq=10), wall_s=t)
        assert out.mode == HarnessMode.RL_ARMED
        assert out.arm_consec_count == 1

    # Fresh vis_seq=11 -> arms RL_ACTIVE immediately on frame 2
    t += 1.0 / 30.0
    out_start = fsm.step(_make_step_input(t, q0, ball_uv=(0.05, 0.0), ball_vis=True, vis_seq=11), wall_s=t)
    assert out_start.mode == HarnessMode.RL_ACTIVE

    # Fresh vis_seq=12 with real ball motion -> positive vu velocity
    t += 1.0 / 30.0
    out_move = fsm.step(_make_step_input(t, q0, ball_uv=(0.20, 0.0), ball_vis=True, vis_seq=12), wall_s=t)
    vu_fresh = float(out_move.ball_obs_4d[2])
    assert vu_fresh > 0.2

    # Duplicate vis_seq=12 on next tick -> FdVelV2 MUST NOT be called with dp=0 (vu remains identical, NOT halved!)
    t += 1.0 / 30.0
    out_dup = fsm.step(_make_step_input(t, q0, ball_uv=(0.20, 0.0), ball_vis=True), wall_s=t, vis_seq=12)
    assert abs(float(out_dup.ball_obs_4d[2]) - vu_fresh) < 1e-9

    # Also verify SmoothWristPDController ignores duplicate vis_seq innovations cleanly
    ctrl = SmoothWristPDController(SmoothBalanceConfig(vis_lag_steps=0))
    ctrl.reset(q0, q0, init_ball_uv_norm=np.array([0.0, 0.0]), vis_seq=100)
    _, _, b_mv = ctrl.step(q_meas_deg=q0, ball_uv_norm=np.array([0.20, 0.0]), ball_visible=True, vis_seq=101)
    assert float(b_mv[2]) > 0.05
    # Duplicate vis_seq=101 with same pos does pure physics prediction (velocity stays steady instead of dropping sharply)
    _, _, b_dp = ctrl.step(q_meas_deg=q0, ball_uv_norm=np.array([0.20, 0.0]), ball_visible=True, vis_seq=101)
    assert abs(float(b_dp[2]) - float(b_mv[2])) < 1e-3


def test_hand_clearance_arming_guard_and_grip_scale_warning() -> None:
    """Verify real-mode hand-clearance guard blocks premature mid-placement arming & grip_scale_warning."""
    # 1. Grip scale warning helper
    w_ok = evaluate_grip_scale_warning(1.18, warn_ratio=1.32)
    assert w_ok["active"] is False and w_ok["message_zh"] == ""
    w_hi = evaluate_grip_scale_warning(1.52, warn_ratio=1.32)
    assert w_hi["active"] is True and "1.52x" in w_hi["message_zh"]

    # 2. Hand-clearance guard auto-enabled in mode="real"
    cfg = HarnessConfig(
        mode="real",
        sag_cal_s=0.05,
        arm_consec_frames=2,
        real_arm_consec_frames=4,
        arm_settle_max_step_mm=12.0,
        arm_max_radius_mm=65.0,
    )
    fsm = BalanceHarnessFSM(cfg, policy_fn=lambda _obs: np.zeros(5, dtype=np.float32))
    assert fsm.effective_arm_consec_target() == 4
    q0 = np.array([0.0, -67.0, 42.0, 68.0, -84.0], dtype=np.float64)
    fsm.enter_hold(q0, 15.0)
    fsm.start_rl(q0, now_s=0.0)
    t = 0.0
    seq = 1
    for _ in range(4):
        t += 1.0 / 30.0
        seq += 1
        fsm.step(_make_step_input(t, q0, ball_vis=False, vis_seq=seq), wall_s=t)

    # Moving hand / jumping ball (> 12 mm per frame) across 6 frames MUST NOT fire RL_ACTIVE!
    for u_mm in (-30.0, -10.0, 10.0, 30.0, 10.0, -10.0):
        t += 1.0 / 30.0
        seq += 1
        out = fsm.step(
            _make_step_input(t, q0, ball_uv=(u_mm / 74.0, 0.0), ball_vis=True, vis_seq=seq),
            wall_s=t,
        )
        assert out.mode == HarnessMode.RL_ARMED
        assert out.arm_consec_count == 1

    # Now hand withdraws and ball settles cleanly (<= 3 mm per frame): 3 more fresh frames (total 4) -> RL_ACTIVE!
    for k, u_mm in enumerate((-9.0, -8.0, -7.0)):
        t += 1.0 / 30.0
        seq += 1
        out = fsm.step(
            _make_step_input(t, q0, ball_uv=(u_mm / 74.0, 0.0), ball_vis=True, vis_seq=seq),
            wall_s=t,
        )
        if k < 2:
            assert out.mode == HarnessMode.RL_ARMED
        else:
            assert out.mode == HarnessMode.RL_ACTIVE and out.run_started == 1


def test_fsm_smooth_2dof_kf_dispatch_and_safety_guardrails() -> None:
    """Verify smooth_2dof_kf runs inside BalanceHarnessFSM with all safety guardrails active."""
    cfg = HarnessConfig(
        mode="sim",
        sag_cal_s=0.05,
        arm_consec_frames=2,
        lost_drop_frames=3,
        catch_window_s=0.0,
    )
    fsm = BalanceHarnessFSM(cfg, policy_fn=lambda _obs: np.ones(5, dtype=np.float32))
    q0 = np.array([0.0, -67.0, 42.0, 68.0, -84.0], dtype=np.float64)
    fsm.enter_hold(q0, 15.0)
    ok, _ = fsm.set_balance_controller_mode("smooth_2dof_kf")
    assert ok and fsm.balance_controller_mode == "smooth_2dof_kf"
    assert not fsm.set_balance_controller_mode("invalid_mode")[0]

    fsm.start_rl(q0, now_s=0.0)
    t = 0.0
    for _ in range(4):
        t += 1.0 / 30.0
        fsm.step(_make_step_input(t, q0, ball_vis=False), wall_s=t)
    for k in range(2):
        t += 1.0 / 30.0
        out = fsm.step(_make_step_input(t, q0, ball_uv=(0.25, 0.25), ball_vis=True, vis_seq=10 + k), wall_s=t)
    assert out.mode == HarnessMode.RL_ACTIVE
    # Switching controller while RL_ACTIVE must be refused
    assert not fsm.set_balance_controller_mode("ppo")[0]
    # Heavy joints q[0:3] remain frozen, all 5 joints inside limits
    for k in range(10):
        t += 1.0 / 30.0
        out = fsm.step(_make_step_input(t, q0, ball_uv=(0.30, -0.25), ball_vis=True, vis_seq=20 + k), wall_s=t)
        assert out.mode == HarnessMode.RL_ACTIVE
        assert np.allclose(out.q_target_deg[:3], q0[:3], atol=1e-6)
        for j, (lo, hi) in enumerate(ARM_JOINT_LIMITS_DEG):
            assert lo - 1e-6 <= out.q_target_deg[j] <= hi + 1e-6

    # Losing ball for 3 ticks still trips DROP -> HOLD immediately!
    ended = None
    for k in range(3):
        t += 1.0 / 30.0
        out = fsm.step(_make_step_input(t, q0, ball_vis=False, vis_seq=50 + k), wall_s=t)
        if out.run_ended is not None:
            ended = out.run_ended
    assert fsm.mode == HarnessMode.HOLD and ended is not None and ended.outcome == "DROP"


def test_gripper_guard_soft_wrist_pid_and_sram_acceleration() -> None:
    """Verify backward-compatible wrist_kp/wrist_kd/arm_acc/wrist_acc and safe SRAM acceleration helper."""

    class _MockSTSBus:
        def __init__(self) -> None:
            self.protocol_version = 0
            self.events: list[tuple[str, str, int]] = []
            self.regs: dict[str, dict[str, int]] = {}
            for m in ALL_JOINTS:
                is_g = m == "gripper"
                self.regs[m] = {
                    "Return_Delay_Time": 0,
                    "Operating_Mode": 0,
                    "Phase": 0,
                    "P_Coefficient": 16 if is_g else 32,
                    "I_Coefficient": 0,
                    "D_Coefficient": 32,
                    "Max_Torque_Limit": 450 if is_g else 1000,
                    "Torque_Limit": 300 if is_g else 1000,
                    "Protection_Current": 220 if is_g else 500,
                    "Overload_Torque": 25 if is_g else 90,
                    "Maximum_Acceleration": 254,
                    "Acceleration": 254,
                    "Torque_Enable": 0,
                    "Lock": 1,
                }

        def read(self, reg: str, motor: str, *, normalize: bool = False, num_retry: int = 0) -> int:
            return self.regs[motor][reg]

        def write(self, reg: str, motor: str, value: int, *, normalize: bool = False, num_retry: int = 0) -> None:
            self.events.append(("write", f"{motor}.{reg}", int(value)))
            self.regs[motor][reg] = int(value)

    bus = _MockSTSBus()
    applied = configure_safe_follower_registers(
        bus,
        arm_kp=24,
        arm_kd=32,
        wrist_kp=20,
        wrist_kd=24,
        arm_acc=80,
        wrist_acc=60,
        eeprom_settle_s=0.0,
    )
    for m in ("shoulder_pan", "shoulder_lift", "elbow_flex"):
        assert bus.regs[m]["P_Coefficient"] == 24
        assert bus.regs[m]["D_Coefficient"] == 32
        assert bus.regs[m]["Acceleration"] == 80
        assert applied[m]["Acceleration"] == 80
    for m in WRIST_JOINTS:
        assert bus.regs[m]["P_Coefficient"] == 20
        assert bus.regs[m]["D_Coefficient"] == 24
        assert bus.regs[m]["Acceleration"] == 60
        assert applied[m]["Acceleration"] == 60
    # Gripper protection remains 100% untouched!
    assert bus.regs["gripper"]["P_Coefficient"] == 16
    assert bus.regs["gripper"]["Torque_Limit"] == 300
    assert bus.regs["gripper"]["Acceleration"] == 254
    assert all(bus.regs[m]["Torque_Enable"] == 0 for m in ALL_JOINTS)

    # On-the-fly SRAM acceleration update while torque is ON: zero EEPROM Lock/Torque writes, clamps 0 -> 1!
    for m in ALL_JOINTS:
        bus.regs[m]["Torque_Enable"] = 1
    bus.events.clear()
    written = apply_sram_acceleration_profile(bus, arm_acc=0, wrist_acc=90)
    assert written["shoulder_lift"] == 1  # Never writes 0 (which means infinite accel on STS3215!)
    assert written["wrist_flex"] == 90
    assert not any(".Lock" in ev[1] or ".Torque_Enable" in ev[1] for ev in bus.events)


def test_integrated_mujoco_real_matched_sim_smooth_balance() -> None:
    """Integrated closed-loop MuJoCo SIM gate under real-measured SO-101 impairments:
    actL=2, visL=2, +18 deg grasp pitch, 0.5 deg backlash deadband, +-2.0 deg uncalibrated tilt error, 2.5 mm noise.
    Must achieve >= 90% 10-second SR and silky qd_rms < 10.0 deg/s with q[0:3] strictly frozen!"""
    n_eps = 16
    act_delay = 2
    vis_delay = 2
    vis_noise_mm = 2.5
    env = CN2DirectGraspEnv(
        obs_mode="controller",
        max_steps=300,
        domain_rand=False,
        min_latency=act_delay,
        max_latency=act_delay,
        ball_noise=0.0,
        drop_prob=0.0,
        fixed_drop_height_m=0.003,
        fixed_grasp_pitch_deg=18.0,
        v3_edge_sim2real=True,
        v3_quiet_5v=True,
        light_model=True,
        seed=4000,
    )
    rng = np.random.default_rng(20261221)
    succ = 0
    qd_rms_all: list[float] = []
    try:
        for ep in range(n_eps):
            env.reset(seed=4000 + ep)
            # Inject realistic +-2.0 deg uncalibrated static tilt residual on wrist_flex & wrist_roll
            tilt_err = np.deg2rad(rng.uniform(-2.0, 2.0, size=2))
            env.ep_home_q[3] = float(np.clip(env.ep_home_q[3] + tilt_err[0], env.q_lo[3] + 0.05, env.q_hi[3] - 0.05))
            env.ep_home_q[4] = float(np.clip(env.ep_home_q[4] + tilt_err[1], env.q_lo[4] + 0.05, env.q_hi[4] - 0.05))
            env.d.qpos[env.q_adr] = env.ep_home_q.copy()
            mujoco.mj_forward(env.m, env.d)
            kp_c = np.maximum(env.m.actuator_gainprm[env.act_ids, 0], 1.0)
            q_init_tgt_rad = np.clip(
                env.ep_home_q + np.clip(env.d.qfrc_bias[env.v_adr] / kp_c, -0.22, 0.22),
                env.q_lo,
                env.q_hi,
            )
            env._q_target = q_init_tgt_rad.copy()
            env._q_cmd_applied = q_init_tgt_rad.copy()
            env.d.ctrl[env.act_ids] = q_init_tgt_rad
            c, n_ax, u_ax, w_ax = env.blade_frame()
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = 0.028 * math.sqrt(float(rng.uniform()))
            env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = (
                c + n_ax * 0.023 + u_ax * (rad * math.cos(ang)) + w_ax * (rad * math.sin(ang))
            )
            env.d.qvel[env.ball_vadr : env.ball_vadr + 6] = 0.0
            mujoco.mj_forward(env.m, env.d)
            env._deadband_rad = math.radians(0.5)

            # Wire through real BalanceHarnessFSM (mode="smooth_2dof_kf")!
            cfg = HarnessConfig(
                mode="sim",
                sag_cal_s=0.01,
                arm_consec_frames=1,
                balance_controller_mode="smooth_2dof_kf",
                smooth_vis_lag_steps=vis_delay,
                smooth_tau_pred_s=0.11,
                smooth_max_tilt_deg=10.0,
                smooth_max_int_deg=2.5,
                smooth_lpf_alpha=0.35,
                smooth_max_rate_deg_s=45.0,
            )
            fsm = BalanceHarnessFSM(cfg, policy_fn=lambda _o: np.zeros(5, dtype=np.float32))
            q_home_deg = np.rad2deg(env.ep_home_q)
            q_init_tgt_deg = np.rad2deg(q_init_tgt_rad)
            fsm.enter_hold(q_home_deg, 15.0)
            fsm.start_rl(q_home_deg, now_s=0.0)
            # Single sag sample matching calibrated static sag bias
            fsm.step(_make_step_input(0.005, q_home_deg, ball_vis=False, q_cmd_prev=q_init_tgt_deg), wall_s=0.005)
            u0, w0, _, _ = env.ball_in_blade()
            p0_norm = np.array([u0 / BLADE_RADIUS_M, w0 / BLADE_RADIUS_M], dtype=np.float64)
            vis_q = [p0_norm.copy() for _ in range(vis_delay + 1)]
            tgt_buf = [q_init_tgt_rad.copy() for _ in range(act_delay)]
            q_prev = env.d.qpos[env.q_adr].copy()
            ep_qds: list[np.ndarray] = []

            t = 0.05
            seq = 1
            p_seen = p0_norm.copy()
            survived = True
            for _ in range(300):
                t += 1.0 / 30.0
                seq += 1
                q_cur_rad = env.d.qpos[env.q_adr].copy()
                qd_rad = (q_cur_rad - q_prev) * 30.0
                q_prev = q_cur_rad.copy()
                out = fsm.step(
                    _make_step_input(
                        t,
                        np.rad2deg(q_cur_rad),
                        ball_uv=(float(p_seen[0]), float(p_seen[1])),
                        ball_vis=True,
                        q_cmd_prev=q_init_tgt_deg,
                        vis_seq=seq,
                    ),
                    wall_s=t,
                )
                assert out.mode == HarnessMode.RL_ACTIVE
                assert np.allclose(out.q_target_deg[:3], q_init_tgt_deg[:3], atol=1e-4)

                tgt_buf.append(np.deg2rad(out.q_target_deg))
                q_app = tgt_buf.pop(0)
                diff = q_app - env._q_cmd_applied
                moved = np.abs(diff) >= env._deadband_rad
                env._q_cmd_applied = np.where(
                    moved, q_app - np.sign(diff) * (0.5 * env._deadband_rad), env._q_cmd_applied
                )
                env.d.ctrl[env.act_ids] = env._q_cmd_applied
                env.d.ctrl[env.grip_act] = 0.18
                for _ in range(env.n_substeps):
                    mujoco.mj_step(env.m, env.d)

                u_m, w_m, h_m, _ = env.ball_in_blade()
                ep_qds.append(np.rad2deg(qd_rad))
                if (not point_on_cn2_blade_mm(u_m * 1000.0, w_m * 1000.0, margin_mm=2.0)) or h_m < -0.010 or h_m > 0.22:
                    survived = False
                    break
                p_noisy = (
                    np.array([u_m, w_m], dtype=np.float64) + rng.normal(0.0, vis_noise_mm * 1e-3, size=2)
                ) / BLADE_RADIUS_M
                vis_q.append(p_noisy)
                p_seen = vis_q.pop(0)

            if survived:
                succ += 1
            qd_rms_all.append(float(np.sqrt(np.mean(np.asarray(ep_qds) ** 2))))
    finally:
        env.close()

    sr = succ / n_eps
    mean_qd_rms = float(np.mean(qd_rms_all))
    assert sr >= 0.90, f"Real-matched SIM SR too low: {succ}/{n_eps} ({100*sr:.1f}%)"
    assert mean_qd_rms < 10.0, f"Expected silky qd_rms < 10.0 deg/s, got {mean_qd_rms:.2f} deg/s"


def test_stage3_brutal_hard_gate_5deg_uncal_tilt_15hz_async_backlash() -> None:
    """v0.8.0 Closed-Loop Robustness Gate:
    +-5.0 deg uncalibrated static tilt + actL=3, visL=2 + 15 Hz async camera frame hold
    + 0.7 deg gear backlash + 5V Back-EMF (4.4 rad/s) + 2.5 mm noise across 32 episodes.
    Must achieve SR >= 90%, q[0:3] displacement == 0.00 deg, and wrist flips/s < 2.0!"""
    n_eps = 32
    act_delay = 3
    vis_delay = 2
    vis_noise_mm = 2.5
    backlash_deg = 0.7

    env = CN2DirectGraspEnv(
        obs_mode="controller",
        max_steps=300,
        domain_rand=False,
        ball_noise=0.0,
        drop_prob=0.0,
        v3_edge_sim2real=True,
        v3_quiet_5v=True,
        back_emf_omega_nl_rad_s=4.4,
        light_model=True,
        seed=5000,
    )
    base_q = np.deg2rad(np.array([0.0, -68.0, 38.0, 58.0, -86.0], dtype=np.float64))
    succ = 0
    max_base_drift_deg = 0.0
    flips_per_s_all: list[float] = []

    try:
        for ep in range(n_eps):
            ep_rng = np.random.default_rng(20261221 + ep * 1009)
            env.reset(seed=5000 + ep)
            q_believed = base_q.copy()
            env.d.qpos[env.q_adr] = q_believed
            env.d.qpos[env.grip_qadr] = 0.18
            mujoco.mj_forward(env.m, env.d)
            for _ in range(3):
                _, n_b, u_b, w_b = env.blade_frame()
                q_believed[3] += math.atan2(float(w_b[2]), float(n_b[2]))
                q_believed[4] += math.atan2(float(u_b[2]), float(n_b[2]))
                env.d.qpos[env.q_adr] = q_believed
                mujoco.mj_forward(env.m, env.d)

            # Inject up to 5.0 deg uncalibrated static 3D blade tilt across 360-deg azimuths (unknown to controller!)
            from rl_v2.control_contract import BladeOperationalSpaceMapper

            m_tmp = BladeOperationalSpaceMapper()
            m_tmp.calibrate_from_mujoco(
                env.m,
                env.d,
                blade_site=env.blade_site,
                q_adr=env.q_adr,
                v_adr=env.v_adr,
                q_ctrl0_rad=q_believed,
                q_meas0_rad=q_believed,
            )
            t_mag_rad = math.radians(float(ep_rng.uniform(0.0, 5.0)))
            t_az = float(ep_rng.uniform(0.0, 2.0 * math.pi))
            tilt_uncal = m_tmp.map_tilt_to_wrist_dq(t_mag_rad * math.cos(t_az), t_mag_rad * math.sin(t_az))
            q_true = q_believed.copy()
            q_true[3:5] = np.clip(q_believed[3:5] + tilt_uncal, env.q_lo[3:5] + 0.04, env.q_hi[3:5] - 0.04)
            uncal_off = q_true - q_believed

            env.d.qpos[env.q_adr] = q_true
            mujoco.mj_forward(env.m, env.d)
            kp_c = np.maximum(env.m.actuator_gainprm[env.act_ids, 0], 1.0)
            q_ctrl_true = np.clip(q_true + env.d.qfrc_bias[env.v_adr] / kp_c, env.q_lo, env.q_hi)
            env.d.ctrl[env.act_ids] = q_ctrl_true
            env.d.ctrl[env.grip_act] = 0.18
            for _ in range(15 * env.n_substeps):
                mujoco.mj_step(env.m, env.d)

            q_meas0_true = env.d.qpos[env.q_adr].copy()
            q_meas0_bel_deg = np.rad2deg(q_meas0_true - uncal_off)
            q_ctrl0_bel_deg = np.rad2deg(q_ctrl_true - uncal_off)

            c, n_ax, u_ax, w_ax = env.blade_frame()
            ang = float(ep_rng.uniform(0.0, 2.0 * math.pi))
            rad = 0.014 * math.sqrt(float(ep_rng.uniform()))
            env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = (
                c + n_ax * 0.0205 + u_ax * (rad * math.cos(ang)) + w_ax * (rad * math.sin(ang))
            )
            env.d.qvel[env.ball_vadr : env.ball_vadr + 6] = 0.0
            mujoco.mj_forward(env.m, env.d)

            cfg = HarnessConfig(
                mode="sim",
                sag_cal_s=0.01,
                arm_consec_frames=1,
                balance_controller_mode="smooth_2dof_kf",
                smooth_vis_lag_steps=vis_delay,
                smooth_act_lag_steps=act_delay,
            )
            fsm = BalanceHarnessFSM(cfg, policy_fn=lambda _o: np.zeros(5, dtype=np.float32))
            fsm.enter_hold(q_meas0_bel_deg, 15.0)
            fsm.start_rl(q_meas0_bel_deg, now_s=0.0)
            fsm.step(
                _make_step_input(0.005, q_meas0_bel_deg, ball_vis=False, q_cmd_prev=q_ctrl0_bel_deg, vis_seq=0),
                wall_s=0.005,
            )

            u0, w0, _, _ = env.ball_in_blade()
            p0_norm = (np.array([u0, w0]) + ep_rng.normal(0.0, vis_noise_mm * 1e-3, 2)) / BLADE_RADIUS_M
            vis_q = [(p0_norm.copy(), 1) for _ in range(vis_delay)]
            tgt_buf = [q_ctrl_true.copy() for _ in range(act_delay)]
            q_cmd_applied = q_ctrl_true.copy()
            half_db = 0.5 * math.radians(backlash_deg)

            seq_c = 1
            last_cap = (p0_norm.copy(), 1)
            t_sim = 0.05
            q_prev_tgt: np.ndarray | None = None
            q_anchor_base: np.ndarray | None = None
            dq_hist: list[np.ndarray] = []
            survived = True

            for k in range(300):
                t_sim += 1.0 / 30.0
                p_seen, s_id = vis_q.pop(0)
                qm_bel_deg = np.rad2deg(env.d.qpos[env.q_adr] - uncal_off)
                out = fsm.step(
                    _make_step_input(
                        t_sim,
                        qm_bel_deg,
                        ball_uv=(float(p_seen[0]), float(p_seen[1])),
                        ball_vis=True,
                        q_cmd_prev=q_ctrl0_bel_deg if q_prev_tgt is None else q_prev_tgt,
                        vis_seq=s_id,
                    ),
                    wall_s=t_sim,
                )
                if out.mode != HarnessMode.RL_ACTIVE:
                    survived = False
                    break
                if q_anchor_base is None:
                    q_anchor_base = out.q_target_deg[:3].copy()
                max_base_drift_deg = max(max_base_drift_deg, float(np.max(np.abs(out.q_target_deg[:3] - q_anchor_base))))
                if q_prev_tgt is not None:
                    dq_hist.append(out.q_target_deg[3:5] - q_prev_tgt[3:5])
                q_prev_tgt = out.q_target_deg.copy()

                q_true_cmd = np.clip(np.deg2rad(out.q_target_deg) + uncal_off, env.q_lo, env.q_hi)
                tgt_buf.append(q_true_cmd)
                q_app = tgt_buf.pop(0)
                diff = q_app - q_cmd_applied
                q_cmd_applied = np.where(np.abs(diff) > half_db, q_app - np.sign(diff) * half_db, q_cmd_applied)
                env.d.ctrl[env.act_ids] = q_cmd_applied

                for _ in range(env.n_substeps):
                    qd_sub = env.d.qvel[env.v_adr]
                    aid_s = np.clip(1.0 - np.abs(qd_sub) / 4.4, 0.08, 1.0)
                    cap = env._torque_cap_nm
                    env.m.actuator_forcerange[env.act_ids, 0] = np.where(qd_sub < -1e-4, -cap * aid_s, -cap)
                    env.m.actuator_forcerange[env.act_ids, 1] = np.where(qd_sub > 1e-4, cap * aid_s, cap)
                    mujoco.mj_step(env.m, env.d)

                um, wm, hm, _ = env.ball_in_blade()
                if (not point_on_cn2_blade_mm(um * 1000.0, wm * 1000.0, margin_mm=2.0)) or hm < -0.010 or hm > 0.22:
                    survived = False
                    break
                if k % 2 == 0:
                    seq_c += 1
                    last_cap = ((np.array([um, wm]) + ep_rng.normal(0.0, vis_noise_mm * 1e-3, 2)) / BLADE_RADIUS_M, seq_c)
                vis_q.append(last_cap)

            if survived:
                succ += 1
            if dq_hist:
                dqs = np.asarray(dq_hist)
                flips = 0
                for j in range(2):
                    nz = [float(x) for x in dqs[:, j] if abs(float(x)) > 0.10]
                    for idx in range(1, len(nz)):
                        if nz[idx] * nz[idx - 1] < 0:
                            flips += 1
                flips_per_s_all.append(flips / max(0.1, len(dqs) / 30.0) / 2.0)
    finally:
        env.close()

    sr = succ / n_eps
    mean_flips = float(np.mean(flips_per_s_all))
    assert max_base_drift_deg == 0.0, f"Expected bit-exact 0.00 deg q[0:3] displacement, got {max_base_drift_deg}"
    assert sr >= 0.90, f"Stage 3 Hard Gate SR {succ}/{n_eps} ({100*sr:.1f}%) < 90%"
    assert mean_flips < 2.0, f"Stage 3 Hard Gate wrist flips/s {mean_flips:.2f} >= 2.0"


def test_fdvel_variable_dt_15hz_and_stage2_reacquire_hysteresis_sag_cal() -> None:
    """Verify FdVelV2 variable-dt (15 Hz exact 1.0x speed), 175722/run_005 reacquire snap, 0.82/0.58 hysteresis, and active SAG_CAL."""
    from rl_v2.env_cn2 import FdVelV2

    # 1. FdVelV2 variable-dt: 0.20 m/s steady ball roll sampled at 30 Hz vs 15 Hz (dt=2/30) MUST yield identical velocity!
    fd30 = FdVelV2(blade_radius=BLADE_RADIUS_M, dt=1.0 / 30.0, alpha=1.0)
    fd15 = FdVelV2(blade_radius=BLADE_RADIUS_M, dt=1.0 / 30.0, alpha=1.0)
    v_phys = 0.20  # m/s
    fd30.update(np.array([0.0, 0.0]), visible=True, dt=1.0 / 30.0)
    out30 = fd30.update(np.array([(v_phys * (1.0 / 30.0)) / BLADE_RADIUS_M, 0.0]), visible=True, dt=1.0 / 30.0)
    fd15.update(np.array([0.0, 0.0]), visible=True, dt=2.0 / 30.0)
    out15 = fd15.update(np.array([(v_phys * (2.0 / 30.0)) / BLADE_RADIUS_M, 0.0]), visible=True, dt=2.0 / 30.0)
    assert math.isclose(float(out30[2]), v_phys / 0.5, rel_tol=1e-6)
    assert math.isclose(float(out15[2]), float(out30[2]), rel_tol=1e-6), f"15 Hz velocity doubled/drifted: {out15[2]} vs {out30[2]}"

    # 2. Passive zero-jump 0.45 s SAG_CAL (+/-13.5 deg) + dual-threshold 0.82/0.58 hysteresis + gap-scaled reacquire unlock
    cfg = HarnessConfig(
        mode="real",
        sag_cal_s=0.45,
        real_arm_consec_frames=2,
        cnn_ball_thresh_arm=0.82,
        cnn_ball_thresh_track=0.58,
        catch_window_s=1.2,
        catch_max_pos_jump_norm=0.22,
    )
    fsm = BalanceHarnessFSM(cfg, policy_fn=lambda _o: np.zeros(5, dtype=np.float32))
    q_hold_cmd = np.array([0.0, -68.0, 38.0, 62.0, -85.0], dtype=np.float64)
    fsm.enter_hold(q_hold_cmd, 15.0)
    fsm.start_rl(q_hold_cmd, now_s=0.0)

    # Simulate physical 5V gravity droop (-11.5 deg on elbow_flex, beyond old 10 deg clip, within +-13.5 deg):
    # Motor target MUST remain motionless at q_hold_cmd (zero double-sag tilt corruption!) while q_sag_bias_deg captures +11.5 deg.
    q_meas = q_hold_cmd.copy()
    q_meas[2] -= 11.5
    q_cmd_prev = q_hold_cmd.copy()
    t = 0.0
    seq = 1
    for _ in range(13):
        t += 1.0 / 30.0
        seq += 1
        out = fsm.step(_make_step_input(t, q_meas, ball_vis=False, q_cmd_prev=q_cmd_prev, vis_seq=seq), wall_s=t)
        assert out.mode == HarnessMode.RL_ARMED
        assert "校准重力下垂" in out.arm_block_reason
        assert np.allclose(out.q_target_deg, q_hold_cmd, atol=1e-6), "SAG_CAL must not shift already-leveled HOLD command!"
    assert math.isclose(float(fsm.q_sag_bias_deg[2]), 11.5, abs_tol=1e-4)

    # Advance past 0.45 s SAG_CAL: p_ball=0.74 (< 0.82) MUST be blocked with diagnostic arm_block_reason and zero motion!
    for _ in range(3):
        t += 1.0 / 30.0
        seq += 1
        s_low = _make_step_input(t, q_meas, ball_uv=(0.05, 0.0), ball_vis=True, q_cmd_prev=q_cmd_prev, vis_seq=seq)
        s_low.p_ball = 0.74
        out_low = fsm.step(s_low, wall_s=t)
        assert out_low.mode == HarnessMode.RL_ARMED
        assert "置信度偏低" in out_low.arm_block_reason
        assert np.allclose(out_low.q_target_deg, q_hold_cmd, atol=1e-6)

    # Two settled frames with p_ball=0.86 (>= 0.82) arm RL_ACTIVE cleanly with zero q_home + q_sag_bias jump (== q_hold_cmd)!
    for k in range(2):
        t += 1.0 / 30.0
        seq += 1
        s_hi = _make_step_input(t, q_meas, ball_uv=(0.0, 0.0), ball_vis=True, q_cmd_prev=q_cmd_prev, vis_seq=seq)
        s_hi.p_ball = 0.86
        out_hi = fsm.step(s_hi, wall_s=t)
    assert out_hi.mode == HarnessMode.RL_ACTIVE
    assert np.allclose(out_hi.q_target_deg, q_hold_cmd, atol=1e-4)

    # In RL_ACTIVE, p_ball=0.62 (between 0.58 and 0.82) retains tracking (lost_consec_count == 0)
    t += 1.0 / 30.0
    seq += 1
    s_mid = _make_step_input(t, q_meas, ball_uv=(0.06, 0.0), ball_vis=True, q_cmd_prev=q_cmd_prev, vis_seq=seq)
    s_mid.p_ball = 0.62
    out_mid = fsm.step(s_mid, wall_s=t)
    assert out_mid.mode == HarnessMode.RL_ACTIVE and out_mid.lost_consec_count == 0

    # Lose ball for 2 ticks (p_ball=0.35 < 0.58), then re-acquire at +0.80 norm (~59 mm jump during catch_window_s!):
    # Gap-scaled unlock MUST snap immediately to 0.80 (fixing 175722/run_005 0.22 clamp deadlock)!
    for _ in range(2):
        t += 1.0 / 30.0
        seq += 1
        s_drop = _make_step_input(t, q_meas, ball_uv=(0.0, 0.0), ball_vis=True, q_cmd_prev=q_cmd_prev, vis_seq=seq)
        s_drop.p_ball = 0.35
        out_drop = fsm.step(s_drop, wall_s=t)
    assert out_drop.lost_consec_count == 2

    t += 1.0 / 30.0
    seq += 1
    s_reacq = _make_step_input(t, q_meas, ball_uv=(0.80, 0.0), ball_vis=True, q_cmd_prev=q_cmd_prev, vis_seq=seq)
    s_reacq.p_ball = 0.78
    out_reacq = fsm.step(s_reacq, wall_s=t)
    assert out_reacq.lost_consec_count == 0
    assert math.isclose(float(out_reacq.ball_obs_4d[0]), 0.80, abs_tol=1e-6), (
        f"Re-acquisition remained clamp-locked instead of snapping: got {out_reacq.ball_obs_4d[0]}"
    )
    assert math.isclose(float(out_reacq.ball_obs_4d[2]), 0.0, abs_tol=1e-6)
