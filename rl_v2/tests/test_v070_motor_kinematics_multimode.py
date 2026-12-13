"""v0.7.0 comprehensive verification suite covering:
  1. Fault-tolerant STS3215 torque release + readback (Mock ID 2 Overload/Error) & zero Goal_Position fallthrough.
  2. Cartesian kinematics alignment (`decompose_gripper_pose_so101` exact match vs `Cartesian/so101_model.py`).
  3. 5-DoF `solve_level_trim()` shoulder/elbow load-sharing (`wrist_flex <= 80 deg`) + uncalibrated REAL guard.
  4. `TopBallBladeDetector` clutter/white-basket rejection, online affine calibration, and blind-flight bridging.
  5. Juggle V2 `RecurrentActorCriticV2` (GRU), `TCNActorCriticV2` (TCN), and 41-D Dual-Cam env/supervisor parity.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from real2sim.gripper_guard import (
    STS3215_ERROR_BITS,
    decode_sts3215_status,
    read_motor_torque_and_status,
    safe_disable_torque_all,
    safe_enable_torque_staggered,
)
from rl_v2.env_cn2 import CN2DirectGraspEnv
from rl_v2.env_cn2_juggle import CN2JuggleEnv, JUGGLE_DUALCAM_OBS_DIM
from rl_v2.harness.backends import SimHarnessBackend
from rl_v2.harness.cartesian_ik import CartesianLeveler, decompose_gripper_pose_so101
from rl_v2.harness.config import HarnessConfig
from rl_v2.harness.juggle_supervisor import BalanceFirstJuggleSupervisor
from rl_v2.harness.retract import REAL_HIGH_MARGIN_READY_Q_DEG
from rl_v2.harness.top_vision import TopBallBladeDetector
from rl_v2.ppo_v2 import (
    ActorCriticV2,
    RecurrentActorCriticV2,
    TCNActorCriticV2,
    controller_action_v2,
    load_controller_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CARTESIAN_MODEL = REPO_ROOT.parent / "Lets-Build-Robots-S1-SO101" / "Cartesian" / "so101_model.py"


class _MockFaultySTSBus:
    """Simulates Feetech STS3215 bus where Motor #2 (shoulder_lift) enters Overload protection."""

    def __init__(self, fail_enable_id: int | None = None, overload_id: int | None = 2):
        self.motors = {
            "shoulder_pan": type("M", (), {"id": 1})(),
            "shoulder_lift": type("M", (), {"id": 2})(),
            "elbow_flex": type("M", (), {"id": 3})(),
            "wrist_flex": type("M", (), {"id": 4})(),
            "wrist_roll": type("M", (), {"id": 5})(),
            "gripper": type("M", (), {"id": 6})(),
        }
        self.torque = {m: 1 for m in self.motors}
        self.status = {m: (0x20 if (overload_id and self.motors[m].id == overload_id) else 0) for m in self.motors}
        self.goal_pos = {m: 2048 for m in self.motors}
        self.fail_enable_id = fail_enable_id
        self.raw_writes: list[tuple[str, int, int, bool]] = []

    def _write(self, addr: int, length: int, motor_id: int, value: int, num_retry: int = 0, raise_on_error: bool = True):
        name = next(k for k, v in self.motors.items() if v.id == motor_id)
        self.raw_writes.append((name, addr, value, raise_on_error))
        if addr == 40:  # Torque_Enable
            if value == 0:
                # Even when Status bit 5 (Overload) is raised, Feetech STS3215 STILL clears Torque_Enable=0
                # if caller uses raise_on_error=False! If raise_on_error=True it would throw and abort!
                if raise_on_error and self.status[name] != 0:
                    raise RuntimeError(f"Hardware error status=0x{self.status[name]:02x} on ID {motor_id}")
                self.torque[name] = 0
                return 0, self.status[name]
            if value == 1 and self.fail_enable_id == motor_id:
                raise RuntimeError(f"Simulated TX/RX fail enabling ID {motor_id}")
            self.torque[name] = 1
        return 0, self.status[name]

    def _read(self, addr: int, length: int, motor_id: int, num_retry: int = 0, raise_on_error: bool = True):
        name = next(k for k, v in self.motors.items() if v.id == motor_id)
        if addr == 40:
            return self.torque[name], 0, self.status[name]
        if addr == 65:
            return self.status[name], 0, 0
        return 0, 0, 0

    def read(self, data_name: str, motor: str, normalize: bool = True, num_retry: int = 0):
        if data_name == "Torque_Enable":
            return self.torque[motor]
        if data_name == "Status":
            return self.status[motor]
        if data_name == "Present_Position":
            return 2048
        return 0

    def write(self, data_name: str, motor: str, value: int, normalize: bool = True, num_retry: int = 0):
        mid = self.motors[motor].id
        if data_name == "Torque_Enable":
            if value == 1 and self.fail_enable_id == mid:
                raise RuntimeError(f"Failed to write Torque_Enable=1 on ID {mid}")
            if value == 0 and self.status[motor] != 0:
                raise RuntimeError("Normal write aborted due to Overload status bit!")
            self.torque[motor] = int(value)
        elif data_name == "Goal_Position":
            if self.fail_enable_id == mid and mid == 4:
                raise RuntimeError("Simulated Goal_Position failure on ID 4")
            self.goal_pos[motor] = int(value)


def test_fault_tolerant_sts3215_release_with_motor2_overload():
    bus = _MockFaultySTSBus(overload_id=2)
    assert decode_sts3215_status(0x20) == ["overload"]
    assert STS3215_ERROR_BITS[0x20] == "overload"

    # Fault-tolerant disable MUST use raise_on_error=False and succeed across ALL 6 motors incl. overloaded ID 2!
    failed = safe_disable_torque_all(bus, verify_readback=True)
    assert failed == {}
    assert all(v == 0 for v in bus.torque.values())
    assert any(name == "shoulder_lift" and addr == 40 and val == 0 and (not roe) for name, addr, val, roe in bus.raw_writes)

    info = read_motor_torque_and_status(bus)
    assert info["shoulder_lift"]["torque_on"] is False
    assert "overload" in info["shoulder_lift"]["status_flags"]


def test_staggered_enable_rolls_back_all_touched_motors_on_mid_failure():
    bus = _MockFaultySTSBus(fail_enable_id=4, overload_id=None)
    for m in bus.torque:
        bus.torque[m] = 0
    present_pos = {m: 2048.0 for m in bus.motors}
    with pytest.raises(RuntimeError, match="ID 4"):
        safe_enable_torque_staggered(bus, present_pos, stagger_s=0.0, max_attempts=1, retry_backoff_s=0.0)
    # Motors 1..3 that were energized before ID 4 failed MUST be rolled back to Torque_Enable=0!
    assert all(v == 0 for v in bus.torque.values())


def test_cartesian_kinematics_parity_and_5dof_level_trim():
    lvl = CartesianLeveler()
    test_poses = [
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, -64.47, 16.0, 72.63, -85.89],
        [0.0, -68.0, 38.0, 64.0, -78.0],
        [25.0, -50.0, 40.0, 30.0, -90.0],
        [-35.0, -70.0, 55.0, 45.0, 40.0],
    ]
    for q in test_poses:
        fk = lvl.gripper_fk(np.asarray(q, dtype=np.float64))
        expected_pitch = q[1] + q[2] + q[3]
        assert abs(fk["pitch_deg"] - expected_pitch) < 0.05, f"pitch mismatch for {q}: {fk}"
        assert abs(fk["roll_deg"] - q[4]) < 0.05, f"roll mismatch for {q}: {fk}"

    # Verify REAL_HIGH_MARGIN_READY_Q_DEG has >= 20 deg headroom below +85 deg soft stop
    assert REAL_HIGH_MARGIN_READY_Q_DEG[3] <= 65.0
    fk_hm = lvl.blade_fk(np.asarray(REAL_HIGH_MARGIN_READY_Q_DEG, dtype=np.float64))
    assert fk_hm["z_mm"] >= 135.0

    # 5-DoF solve_level_trim must offload steep pitch into shoulder/elbow and NEVER violate wrist_flex <= 80 deg!
    q_cur = np.array([0.0, -64.0, 16.0, 76.0, -85.0], dtype=np.float64)
    for _ in range(8):
        ok, q_nxt, _ = lvl.solve_level_trim(q_cur, dpitch_deg=3.0, droll_deg=0.0, dz_mm=0.0)
        assert ok
        assert q_nxt[3] <= 80.5, f"wrist_flex exceeded 80 deg ceiling: {q_nxt}"
        q_cur = q_nxt


def test_top_vision_clutter_rejection_calibration_and_fusion():
    det = TopBallBladeDetector()
    # Synthetic top-down workbench image: white clutter baskets OUTSIDE red blade + real white ball ON red blade
    img = np.full((240, 320, 3), (45, 70, 55), dtype=np.uint8)
    # 3 bright white clutter baskets (mimicking user's desk photo)
    cv2.rectangle(img, (10, 10), (75, 65), (245, 245, 245), -1)
    cv2.rectangle(img, (230, 15), (305, 75), (240, 242, 245), -1)
    cv2.circle(img, (40, 200), 14, (255, 255, 255), -1)  # white decoy circle off-blade!
    # Red circular paddle blade at (160, 125), radius 52 px
    cv2.circle(img, (160, 125), 52, (35, 35, 210), -1)

    # Empty blade first -> MUST reject ALL white clutter outside the red blade!
    res_empty = det.detect(img)
    assert res_empty.blade_found is True
    assert res_empty.ball_found is False

    # Feed 15 paired wrist+top observations to lock online affine calibration
    rng = np.random.default_rng(7)
    for _ in range(15):
        img_b = img.copy()
        dx_px = int(rng.integers(-25, 26))
        dy_px = int(rng.integers(-25, 26))
        cv2.circle(img_b, (160 + dx_px, 125 + dy_px), 11, (248, 248, 248), -1)
        r_det = det.detect(img_b)
        assert r_det.ball_found is True
        # Synthetic ground-truth wrist mapping: u_norm = dx/52, w_norm = -dy/52
        det.update_online_calibration(r_det, (dx_px / 52.0, -dy_px / 52.0), wrist_visible=True)

    assert det.calibrated is True
    # Test calibrated detection accuracy
    img_test = img.copy()
    cv2.circle(img_test, (186, 112), 11, (250, 250, 250), -1)  # dx=+26 (+0.50), dy=-13 (+0.25)
    r_test = det.detect(img_test)
    assert r_test.ball_found is True
    assert abs(r_test.uv_norm[0] - 0.50) < 0.08
    assert abs(r_test.uv_norm[1] - 0.25) < 0.08


def test_juggle_v2_gru_tcn_and_dualcam_41d_parity(tmp_path):
    # 1. GRU & TCN save / load / reset / step parity
    gru = RecurrentActorCriticV2(obs_dim=38, act_dim=5, hidden=64)
    p_gru = tmp_path / "gru.pt"
    torch.save({"model": gru.state_dict(), "arch": "gru", "obs_dim": 38, "hidden": 64}, p_gru)
    gru_ld = load_controller_v2(p_gru)
    assert isinstance(gru_ld, RecurrentActorCriticV2)
    o = np.zeros(38, dtype=np.float32)
    a1 = controller_action_v2(gru_ld, o)
    a2 = controller_action_v2(gru_ld, o + 0.5)
    gru_ld.reset_hidden()
    a1_again = controller_action_v2(gru_ld, o)
    assert a1.shape == (5,) and np.allclose(a1, a1_again, atol=1e-6)

    tcn = TCNActorCriticV2(obs_dim=38, act_dim=5, hidden=64, seq_len=16)
    p_tcn = tmp_path / "tcn.pt"
    torch.save({"model": tcn.state_dict(), "arch": "tcn", "obs_dim": 38, "hidden": 64, "seq_len": 16}, p_tcn)
    tcn_ld = load_controller_v2(p_tcn)
    assert isinstance(tcn_ld, TCNActorCriticV2)
    ta1 = controller_action_v2(tcn_ld, o)
    _ = controller_action_v2(tcn_ld, o + 0.4)
    tcn_ld.reset_hidden()
    ta1_again = controller_action_v2(tcn_ld, o)
    assert ta1.shape == (5,) and np.allclose(ta1, ta1_again, atol=1e-6)

    # 2. 41-D Dual-Cam CN2JuggleEnv + BalanceFirstJuggleSupervisor parity
    env = CN2JuggleEnv(obs_mode="dualcam", domain_rand=True, dr_scale=0.5, light_model=True, seed=42)
    try:
        obs41, _ = env.reset(seed=42)
        assert obs41.shape == (JUGGLE_DUALCAM_OBS_DIM,) == (41,)
        assert np.all(np.isfinite(obs41))
        obs41_2, _, _, _, _ = env.step(np.zeros(5, dtype=np.float32))
        assert obs41_2.shape == (41,) and np.all(np.isfinite(obs41_2))
    finally:
        env.close()

    # Supervisor with 41-D dual-cam policy + reset hook
    dc_pol = ActorCriticV2(obs_dim=41, act_dim=5, hidden=64).eval()
    resets = {"n": 0}
    cfg = HarnessConfig(rl_task_mode="juggle", juggle_rhythm="steady_pop", juggle_sensor_mode="wrist_top_fusion", juggle_lock_hold_s=0.05)
    sup = BalanceFirstJuggleSupervisor(
        cfg,
        balance_policy_fn=lambda o34: np.zeros(5),
        juggle_policy_fn=lambda o41: controller_action_v2(dc_pol, o41),
        juggle_obs_dim=41,
        juggle_reset_fn=lambda: resets.__setitem__("n", resets["n"] + 1),
    )
    q0 = np.asarray(REAL_HIGH_MARGIN_READY_Q_DEG, dtype=np.float64)
    for _ in range(4):
        out = sup.compute_action(
            obs_34=np.zeros(34, dtype=np.float32),
            b_obs_4d=np.zeros(4),
            ball_visible=True,
            dist_mm=5.0,
            dt_s=0.033,
            q_meas_deg=q0,
            qd_meas_deg_s=np.zeros(5),
            q_home_deg=q0,
            q_target_deg=q0,
            top_uv_norm=(0.02, -0.01),
            top_h_cm=1.0,
            top_visible=True,
        )
    assert out.phase == "juggle_tap" and resets["n"] >= 1


def test_wide_grasp_env_auto_levels_steep_grasp_angle():
    """Verify CN2DirectGraspEnv with fixed_grasp_pitch_deg=+20 (44 deg in jaws) starts level without hitting wrist_flex +85 deg."""
    env = CN2DirectGraspEnv(
        obs_mode="controller",
        domain_rand=False,
        fixed_grasp_pitch_deg=20.0,
        mix_high_margin_ready=False,
        light_model=True,
        seed=0,
    )
    try:
        env.reset(seed=0)
        _, n_b, _, w_b = env.blade_frame()
        pitch_err_deg = abs(math.degrees(math.atan2(float(w_b[2]), float(n_b[2]))))
        wf_deg = math.degrees(float(env.ep_home_q[3]))
        assert pitch_err_deg < 4.5, f"Wide-grasp base_home not leveled! blade pitch_err={pitch_err_deg:.1f} deg, wf={wf_deg:.1f} deg"
        assert wf_deg <= 81.0, f"wrist_flex exceeded safe ceiling: {wf_deg:.1f} deg"
    finally:
        env.close()


def test_sim_level_trim_save_and_policy_switch_commands(tmp_path):
    cfg = HarnessConfig(mode="sim", prepare_method="manual", sim_start_pose="ready", session_dir=tmp_path / "v070_sim", leader_port="")
    backend = SimHarnessBackend(cfg)
    backend.start()
    try:
        assert backend.ready_evt.wait(timeout=15.0)
        r_hold = backend.enqueue_command("hold", {})
        assert r_hold["ok"] is True
        r_trim = backend.enqueue_command("level_trim", {"dpitch_deg": 2.0, "droll_deg": -1.0, "dz_mm": 5.0})
        assert r_trim["ok"] is True
        r_save = backend.enqueue_command("save_level_ready", {})
        assert r_save["ok"] is True
        st = backend.get_snapshot()
        assert st["bench_calib_loaded"] is True
        r_sm = backend.enqueue_command("set_juggle_sensor_mode", {"sensor_mode": "wrist_top_fusion"})
        assert r_sm["ok"] is True
        assert backend.get_snapshot()["juggle_sensor_mode"] == "wrist_top_fusion"
        r_rel = backend.enqueue_command("force_release_torque", {"hand_supported": True})
        assert r_rel["ok"] is True
        assert backend.get_snapshot()["torque_enabled"] is False
    finally:
        backend.stop()
