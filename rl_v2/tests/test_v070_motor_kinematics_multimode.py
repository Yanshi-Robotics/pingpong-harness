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


def test_runtime_v3_auto_preference_and_oss_fallback(tmp_path, monkeypatch):
    """CLI startup auto-prefers local V3 Quiet-5V + VisionNet V3 when present, and falls back cleanly to bundled V2.1 + poly2."""
    from rl_v2.harness.app import build_arg_parser
    from rl_v2.harness.config import (
        resolve_default_weights_dir,
        resolve_runtime_mapper_type,
        resolve_runtime_weights_dir,
    )

    monkeypatch.delenv("SO101_WEIGHTS_DIR", raising=False)

    # 1. Pure OSS checkout (no gitignored rl_v2/outputs/) -> bundled V2.1 + poly2
    oss_root = tmp_path / "oss_repo"
    oss_w = oss_root / "rl_v2" / "weights"
    oss_w.mkdir(parents=True)
    (oss_w / "controller_v2.pt").write_bytes(b"v2")
    (oss_w / "poly2_mapper.json").write_text("{}", encoding="utf-8")
    assert resolve_runtime_weights_dir(None, repo_root=oss_root) == resolve_default_weights_dir()
    assert resolve_runtime_mapper_type("auto", weights_dir=oss_w, repo_root=oss_root) == "poly2"

    # 2. Local repo with V3 Quiet-5V + VisionNet V3 -> auto-selects weights_v3 + cnn_v3
    v3_dir = oss_root / "rl_v2" / "outputs" / "v3_20261209" / "weights_v3"
    v3_dir.mkdir(parents=True)
    (v3_dir / "controller_v2.pt").write_bytes(b"v3")
    (v3_dir / "vision_net_v3.pt").write_bytes(b"cnn")
    assert resolve_runtime_weights_dir(None, repo_root=oss_root) == v3_dir
    assert resolve_runtime_mapper_type("auto", weights_dir=v3_dir, repo_root=oss_root) == "cnn_v3"

    # 3. Explicit CLI overrides always win
    custom = tmp_path / "custom_w"
    custom.mkdir()
    assert resolve_runtime_weights_dir(custom, repo_root=oss_root) == custom
    assert resolve_runtime_mapper_type("poly2", weights_dir=v3_dir, repo_root=oss_root) == "poly2"

    # 4. Parser defaults to auto-resolution
    args = build_arg_parser().parse_args([])
    assert args.weights_dir is None
    assert args.mapper == "auto"


def test_real_cnn_v3_blade_visibility_triggers_rl_when_hsv_misses(tmp_path):
    """P0 regression: when VisionNet V3 detects blade+ball on a frame where HSV det.blade_found=False,
    RealHarnessBackend must still propagate blade_visible=True to snapshot, capabilities, and FSM so RL_ACTIVE triggers."""
    import time
    from rl_v2.env_cn2 import ARM_JOINTS
    from rl_v2.harness.backends import RealHarnessBackend
    from rl_v2.harness.retract import CALIBRATED_READY_Q_DEG
    from rl_v2.vision_net_v3 import VisionV3Prediction

    # Gray frame with ZERO red pixels -> traditional HSV detect_white_ball_on_blade returns blade_found=False
    gray_frame = np.full((480, 640, 3), 120, dtype=np.uint8)

    class _MockBus:
        is_calibrated = True

        def __init__(self) -> None:
            self._pos = {j: float(CALIBRATED_READY_Q_DEG[i]) for i, j in enumerate(ARM_JOINTS)}
            self._pos["gripper"] = 14.0
            self._torque = {m: 0 for m in (*ARM_JOINTS, "gripper")}

        def connect(self) -> None:
            return

        def disconnect(self, disable_torque: bool = False) -> None:
            return

        def read(self, reg: str, motor: str, *, normalize: bool = True, num_retry: int = 0) -> int:
            if reg == "Torque_Enable":
                return self._torque.get(motor, 0)
            if reg == "Status":
                return 0
            if reg == "Lock":
                return 1
            return 32

        def write(self, reg: str, motor: str, val: float | int, *, normalize: bool = True, num_retry: int = 0) -> None:
            if reg == "Torque_Enable":
                self._torque[motor] = int(val)

        def sync_write(self, reg: str, mapping: dict) -> None:
            if reg == "Goal_Position":
                for k, v in mapping.items():
                    self._pos[k] = float(v)

        def sync_read(self, reg: str, normalize: bool = True) -> dict:
            if reg == "Present_Position":
                return dict(self._pos)
            if reg == "Present_Load":
                return {m: 120 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Current":
                return {m: 30 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Voltage":
                return {m: 50 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Temperature":
                return {m: 34 for m in (*ARM_JOINTS, "gripper")}
            return {}

    class _MockFollower:
        def __init__(self) -> None:
            self.bus = _MockBus()

    class _MockCam:
        def read_latest_status(self, stale_timeout_s: float = 0.55):
            return gray_frame.copy(), time.perf_counter(), 0.01, True

        def close(self) -> None:
            return

    class _StubVisionNetV3:
        def reset(self) -> None:
            return

        def predict(self, _bgr, is_bgr: bool = True):
            return VisionV3Prediction(
                blade_found=True,
                ball_found=True,
                uv_norm=np.array([0.05, -0.04], dtype=np.float64),
                p_ball=0.98,
                p_blade=0.99,
                blade_center_norm=(0.5, 0.5),
            )

    cfg = HarnessConfig(
        mode="real",
        dry_run=False,
        prepare_method="manual",
        mapper_type="poly2",
        session_dir=tmp_path / "real_cnn_v3_blade_test",
        leader_port="",
        sag_cal_s=0.1,
        arm_consec_frames=2,
        rl_min_blade_consec_frames=2,
    )
    backend = RealHarnessBackend(
        cfg,
        follower_factory=lambda _c: _MockFollower(),
        leader_factory=lambda _c: (None, "no leader"),
        cams_factory=lambda _c: {"wrist": _MockCam()},
        enable_twin=False,
    )
    # Inject deterministic VisionNet V3 stub (works identically in CI without local vision_net_v3.pt)
    backend.cnn_v3_runner = _StubVisionNetV3()
    backend.cfg.mapper_type = "cnn_v3"
    backend.start()
    try:
        assert backend.ready_evt.wait(timeout=5.0)
        assert backend.startup_error is None

        # Wait until VisionNet V3 marks blade_visible=True despite gray_frame failing HSV
        deadline = time.time() + 3.0
        while time.time() < deadline:
            st = backend.get_snapshot()
            if st.get("blade_visible") is True and int(st.get("blade_visible_consec", 0)) >= 2:
                break
            time.sleep(0.03)
        st0 = backend.get_snapshot()
        assert st0["blade_visible"] is True, f"Expected cnn_v3 blade_visible=True on HSV-miss frame: {st0}"
        assert int(st0["blade_visible_consec"]) >= 2

        # Power on to HOLD and start RL -> must arm and trigger RL_ACTIVE despite HSV blade_found=False!
        r_hold = backend.enqueue_command("hold", {})
        assert r_hold["ok"] is True, r_hold
        r_rl = backend.enqueue_command("run_rl", {})
        assert r_rl["ok"] is True, r_rl

        deadline = time.time() + 3.0
        reached_active = False
        while time.time() < deadline:
            st = backend.get_snapshot()
            if st.get("mode") == "RL_ACTIVE":
                reached_active = True
                break
            time.sleep(0.03)
        assert reached_active, f"RL_ACTIVE never triggered under cnn_v3 when HSV missed blade! last={backend.get_snapshot().get('mode')}"
    finally:
        backend.stop()


def test_preflight_option_a_median_and_id6_warning_vs_rail_block(monkeypatch, tmp_path):
    """Option A preflight regression: median rejects single-frame 3.9V glitch; ID 6 [3.6, 4.5) warns
    without blocking; ID 1-5 < 4.5V or ID 6 < 3.6V hard-blocks with full 6-servo voltage printout;
    and Dry-Run remains independently available when serial port + wrist cam are readable."""
    from rl_v2.harness import preflight as pf_mod

    def _mk_samples(v_map: dict[int, list[float]]) -> dict[int, dict]:
        return {
            mid: {
                "ok_cnt": len(v_map[mid]),
                "voltages_v": list(v_map[mid]),
                "temps_c": [26] * len(v_map[mid]),
                "last_err": 0,
                "torque_enable": 0,
            }
            for mid in range(1, 7)
        }

    # 1. Single-frame 3.9V glitch on ID 6 filtered by 3-sample median -> PASS with no warning
    s_glitch = {i: [5.2, 5.2, 5.2] for i in range(1, 6)}
    s_glitch[6] = [3.9, 5.2, 5.2]
    r1 = pf_mod.evaluate_servo_bus_samples(
        _mk_samples(s_glitch),
        rounds=3,
        min_voltage_v=4.5,
        gripper_hard_min_voltage_v=3.6,
    )
    assert r1["ok"] is True, r1
    assert r1["per_servo_voltage_v"][6] == 5.2
    assert "⚠️" not in r1["current_value"]

    # 2. Persistent ID 6 droop in [3.6V, 4.5V) with healthy ID 1-5 -> Option A PASS + amber warning
    s_id6_warn = {i: [5.2, 5.2, 5.2] for i in range(1, 6)}
    s_id6_warn[6] = [3.9, 3.9, 4.0]
    r2 = pf_mod.evaluate_servo_bus_samples(
        _mk_samples(s_id6_warn),
        rounds=3,
        min_voltage_v=4.5,
        gripper_hard_min_voltage_v=3.6,
    )
    assert r2["ok"] is True, r2
    assert r2["per_servo_voltage_v"][6] == 3.9
    assert "⚠️" in r2["current_value"] and "ID 6" in r2["current_value"]
    assert "3.9V" in r2["current_value"]

    # 3. ID 2 load-bearing rail < 4.5V -> hard block + full 6-servo voltage printout
    s_rail_low = {i: [5.2, 5.2, 5.2] for i in range(1, 7)}
    s_rail_low[2] = [4.1, 4.1, 4.1]
    r3 = pf_mod.evaluate_servo_bus_samples(
        _mk_samples(s_rail_low),
        rounds=3,
        min_voltage_v=4.5,
        gripper_hard_min_voltage_v=3.6,
    )
    assert r3["ok"] is False
    for sid in range(1, 7):
        assert f"ID{sid}=" in r3["current_value"]

    # 4. ID 6 < 3.6V hard floor -> hard block
    s_id6_dead = {i: [5.2, 5.2, 5.2] for i in range(1, 6)}
    s_id6_dead[6] = [3.4, 3.4, 3.4]
    r4 = pf_mod.evaluate_servo_bus_samples(
        _mk_samples(s_id6_dead),
        rounds=3,
        min_voltage_v=4.5,
        gripper_hard_min_voltage_v=3.6,
    )
    assert r4["ok"] is False
    assert "ID 6" in r4["current_value"]

    # 5. Independent can_enter_dry_run when 5V bus fails (not port-locked) but serial port & wrist cam are ready
    fake_port = tmp_path / "ttyACM0"
    fake_port.write_text("", encoding="utf-8")
    fake_cam = tmp_path / "video4"
    fake_cam.write_text("", encoding="utf-8")
    fake_cams = tmp_path / "cameras.json"
    fake_cams.write_text(f'{{"wrist": {{"index_or_path": "{fake_cam}"}}}}', encoding="utf-8")
    cal_dir = tmp_path / "cal"
    cal_dir.mkdir()
    (cal_dir / "so101-follower.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(pf_mod, "validate_calibration_json", lambda _p: (True, "6 关节标定档完整", ""))
    monkeypatch.setattr(pf_mod, "discover_serial_ports", lambda: [{"path": str(fake_port), "label": "fake"}])
    monkeypatch.setattr(
        pf_mod,
        "probe_so101_servo_bus",
        lambda *a, **k: {
            "ok": False,
            "port_locked": False,
            "current_value": "总线供电电压过低：ID 2 (4.1V) (< 4.5V)",
            "fix_hint_zh": "请检查 5V 供电。",
            "online_ids": [1, 2, 3, 4, 5, 6],
            "min_voltage_v": 4.1,
            "max_temp_c": 26,
        },
    )
    monkeypatch.setattr(
        pf_mod,
        "probe_v4l2_camera_live",
        lambda dev, _name: {"ok": True, "current_value": f"{dev} -> 640x480", "fix_hint_zh": ""},
    )

    cfg = HarnessConfig(
        mode="real",
        follower_port=str(fake_port),
        leader_port="",
        follower_calibration_dir=cal_dir,
        cameras_json=fake_cams,
    )
    rep = pf_mod.run_real_hardware_preflight(cfg, deep_probe=True)
    assert rep["can_enter_real"] is False
    assert rep["can_enter_dry_run"] is True


def test_fsm_brownout_option_a_debounce_and_hard_stop():
    """Option A runtime FSM brownout protection: 1-tick 4.0V glitch and ID 6 3.9V do NOT false-kill
    RL_ACTIVE; ID 1-5 sustained >= 18 ticks < 4.2V triggers SAFETY_STOP; ID 1-5 < 3.8V stops in 1 tick."""
    from rl_v2.harness.state_machine import BalanceHarnessFSM, HarnessMode, StepInput

    cfg = HarnessConfig(
        sag_cal_s=0.01,
        arm_consec_frames=2,
        volt_stop_v=4.2,
        volt_hard_stop_v=3.8,
        volt_stop_consec_ticks=18,
        gripper_min_voltage_v=3.6,
    )
    fsm = BalanceHarnessFSM(cfg, policy_fn=lambda obs: np.zeros(5, dtype=np.float32))
    q0 = np.array([0.0, -64.0, 16.0, 72.0, -85.0])

    def _mk_in(t_s: float, v6: np.ndarray) -> StepInput:
        return StepInput(
            now_s=t_s,
            dt_s=1.0 / 30.0,
            q_meas_deg=q0.copy(),
            qd_meas_deg_s=np.zeros(5),
            grip_meas_pct=15.0,
            q_cmd_prev_deg=q0.copy(),
            ball_uv_norm=np.array([0.02, -0.01]),
            ball_visible=True,
            blade_visible=True,
            voltage_v=v6,
            current_ma=np.full(6, 120.0),
            load_pct=np.full(6, 20.0),
            temp_c=np.full(6, 32.0),
        )

    def _arm_to_active(t_start: float) -> float:
        fsm.enter_hold(q0, 15.0, now_s=t_start, wall_s=t_start)
        fsm.start_rl(q0, now_s=t_start)
        t = t_start + 0.05
        for _ in range(4):
            t += 1.0 / 30.0
            fsm.step(_mk_in(t, np.full(6, 5.0)), wall_s=t)
        assert fsm.mode == HarnessMode.RL_ACTIVE
        return t

    t = _arm_to_active(0.0)

    # 1. Single-tick 4.0V sag glitch on ID 1-5 then recovery -> must STAY RL_ACTIVE
    t += 1.0 / 30.0
    out_g = fsm.step(_mk_in(t, np.full(6, 4.0)), wall_s=t)
    assert out_g.mode == HarnessMode.RL_ACTIVE
    t += 1.0 / 30.0
    out_r = fsm.step(_mk_in(t, np.full(6, 5.0)), wall_s=t)
    assert out_r.mode == HarnessMode.RL_ACTIVE

    # 2. Persistent ID 6 at 3.9V (>= 3.6V) with healthy ID 1-5 at 5.0V -> Option A stays RL_ACTIVE
    v_id6_low = np.array([5.0, 5.0, 5.0, 5.0, 5.0, 3.9])
    for _ in range(25):
        t += 1.0 / 30.0
        out_6 = fsm.step(_mk_in(t, v_id6_low), wall_s=t)
        assert out_6.mode == HarnessMode.RL_ACTIVE

    # 3. Sustained ID 1-5 at 4.0V for 17 ticks stays active, 18th tick triggers SAFETY_STOP -> HOLD
    v_sag = np.array([5.0, 4.0, 5.0, 5.0, 5.0, 5.0])
    for _ in range(17):
        t += 1.0 / 30.0
        out_s = fsm.step(_mk_in(t, v_sag), wall_s=t)
        assert out_s.mode == HarnessMode.RL_ACTIVE
    t += 1.0 / 30.0
    out_stop = fsm.step(_mk_in(t, v_sag), wall_s=t)
    assert out_stop.mode == HarnessMode.HOLD
    assert out_stop.run_ended is not None and out_stop.run_ended.outcome == "SAFETY_STOP"

    # 4. Hard brownout < 3.8V on ID 1-5 -> immediate 1-tick SAFETY_STOP -> HOLD
    t = _arm_to_active(t + 1.0)
    t += 1.0 / 30.0
    out_hard = fsm.step(_mk_in(t, np.array([5.0, 3.7, 5.0, 5.0, 5.0, 5.0])), wall_s=t)
    assert out_hard.mode == HarnessMode.HOLD
    assert out_hard.run_ended is not None and out_hard.run_ended.outcome == "SAFETY_STOP"


def test_real_runtime_exception_holds_in_place_and_allows_return_to_rest(tmp_path):
    """Alice-style zero-crash fault containment: a RuntimeError inside RL policy forward must NOT crash
    or exit RealHarnessBackend or drop torque; it freezes in HOLD, raises fault_alert(can_return_to_rest=True),
    and accepts return_to_rest to smoothly fold to REST and disable torque."""
    import time
    from rl_v2.env_cn2 import ARM_JOINTS
    from rl_v2.harness.backends import RealHarnessBackend
    from rl_v2.harness.retract import CALIBRATED_READY_Q_DEG
    from rl_v2.vision_net_v3 import VisionV3Prediction

    gray_frame = np.full((480, 640, 3), 120, dtype=np.uint8)

    class _MockBus:
        is_calibrated = True

        def __init__(self) -> None:
            self._pos = {j: float(CALIBRATED_READY_Q_DEG[i]) for i, j in enumerate(ARM_JOINTS)}
            self._pos["gripper"] = 18.0
            self._torque = {m: 0 for m in (*ARM_JOINTS, "gripper")}

        def connect(self) -> None:
            return

        def disconnect(self, disable_torque: bool = False) -> None:
            return

        def read(self, reg: str, motor: str, *, normalize: bool = True, num_retry: int = 0) -> int:
            if reg == "Torque_Enable":
                return self._torque.get(motor, 0)
            if reg == "Status":
                return 0
            if reg == "Lock":
                return 1
            return 32

        def write(self, reg: str, motor: str, val: float | int, *, normalize: bool = True, num_retry: int = 0) -> None:
            if reg == "Torque_Enable":
                self._torque[motor] = int(val)

        def sync_write(self, reg: str, mapping: dict) -> None:
            if reg == "Goal_Position":
                for k, v in mapping.items():
                    self._pos[k] = float(v)

        def sync_read(self, reg: str, normalize: bool = True) -> dict:
            if reg == "Present_Position":
                return dict(self._pos)
            if reg == "Present_Load":
                return {m: 100 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Current":
                return {m: 30 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Voltage":
                return {m: 51 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Temperature":
                return {m: 32 for m in (*ARM_JOINTS, "gripper")}
            return {}

    class _MockFollower:
        def __init__(self) -> None:
            self.bus = _MockBus()

    class _MockCam:
        def read_latest_status(self, stale_timeout_s: float = 0.55):
            return gray_frame.copy(), time.perf_counter(), 0.01, True

        def close(self) -> None:
            return

    class _StubVisionNetV3:
        def reset(self) -> None:
            return

        def predict(self, _bgr, is_bgr: bool = True):
            return VisionV3Prediction(
                blade_found=True,
                ball_found=True,
                uv_norm=np.array([0.02, -0.02], dtype=np.float64),
                p_ball=0.98,
                p_blade=0.99,
                blade_center_norm=(0.5, 0.5),
            )

    cfg = HarnessConfig(
        mode="real",
        dry_run=False,
        prepare_method="manual",
        mapper_type="poly2",
        session_dir=tmp_path / "real_fault_hold_test",
        leader_port="",
        sag_cal_s=0.05,
        arm_consec_frames=2,
        rl_min_blade_consec_frames=2,
    )
    backend = RealHarnessBackend(
        cfg,
        follower_factory=lambda _c: _MockFollower(),
        leader_factory=lambda _c: (None, "no leader"),
        cams_factory=lambda _c: {"wrist": _MockCam()},
        enable_twin=False,
    )
    backend.cnn_v3_runner = _StubVisionNetV3()
    backend.cfg.mapper_type = "cnn_v3"

    def _boom_policy(_obs):
        raise RuntimeError("simulated policy NaN crash")

    backend.fsm.policy_fn = _boom_policy
    backend.start()
    try:
        assert backend.ready_evt.wait(timeout=5.0)
        assert backend.startup_error is None

        # Wait for blade visibility
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if int(backend.get_snapshot().get("blade_visible_consec", 0)) >= 2:
                break
            time.sleep(0.03)

        assert backend.enqueue_command("hold", {})["ok"] is True
        assert backend.enqueue_command("run_rl", {})["ok"] is True

        # Wait for policy RuntimeError to trigger fault-hold containment (NOT crash!)
        deadline = time.time() + 4.0
        st_fault = {}
        while time.time() < deadline:
            st_fault = backend.get_snapshot()
            fa = st_fault.get("fault_alert") or {}
            if fa.get("active"):
                break
            time.sleep(0.03)

        assert backend._ctrl_thread is not None and backend._ctrl_thread.is_alive()
        assert st_fault["hw_health"]["hw_fault"] is False
        assert st_fault["mode"] == "HOLD"
        assert st_fault["torque_enabled"] is True
        fa = st_fault["fault_alert"]
        assert fa["active"] is True
        assert fa["code"] == "RUNTIME_EXCEPTION"
        assert fa["can_return_to_rest"] is True
        assert "simulated policy NaN crash" in fa["detail"]

        # Clicking Return to REST directly from the fault-hold modal must succeed and fold smoothly to REST!
        r_rest = backend.enqueue_command("return_to_rest", {"paddle_removed": True, "torque_off_on_done": True})
        assert r_rest["ok"] is True, r_rest

        deadline = time.time() + 12.0
        reached_idle = False
        while time.time() < deadline:
            st_end = backend.get_snapshot()
            if st_end["mode"] == "IDLE" and not st_end["torque_enabled"] and not st_end["retract_state"]["active"]:
                reached_idle = True
                break
            time.sleep(0.05)
        assert reached_idle, f"return_to_rest after fault-hold did not complete cleanly: {backend.get_snapshot()}"
        assert backend.get_snapshot()["fault_alert"]["active"] is False
    finally:
        backend.stop()


def test_real_grip_52pct_allowed_and_start_rl_blockers_exposed():
    """CN-2 CS handle in [7%, 55%] is accepted, while >55% (or <7% empty claw) marks NO_PADDLE and exposes
    clear rl_launch_blockers so clicking Start RL Mode enters PREPARING ('策略未激活，准备中') instead of activating."""
    from rl_v2.harness.capabilities import CapabilityInput, evaluate_capabilities
    from rl_v2.harness.state_machine import HarnessMode

    cfg = HarnessConfig(mode="real")
    base_kw = dict(
        backend="real",
        mode=HarnessMode.HOLD,
        torque_enabled=True,
        dry_run=False,
        hw_fault=False,
        wrist_cam_ok=True,
        blade_visible=True,
        blade_visible_consec=10,
        blade_fk={"x_mm": 220.0, "y_mm": 0.0, "z_mm": 190.0, "pitch_deg": 0.5, "roll_deg": 0.2, "total_tilt_deg": 0.5},
        wrist_flex_deg=64.0,
        min_voltage_v=5.1,
        max_temp_c=34.0,
        workflow_stage="rl",
        estop_active=False,
        retract_active=False,
        lift_active=False,
        rl_policy_enabled=False,
    )

    cap_ok = evaluate_capabilities(CapabilityInput(grip_pct=52.0, **base_kw), cfg)
    assert cap_ok.gripper_holding is True
    assert cap_ok.paddle_grasp_state == "GRASPED"
    assert cap_ok.can_start_rl_mode is True
    assert cap_ok.rl_launch_ready is True
    assert cap_ok.rl_launch_blockers == []

    cap_open = evaluate_capabilities(CapabilityInput(grip_pct=65.0, **base_kw), cfg)
    assert cap_open.gripper_holding is False
    assert cap_open.paddle_grasp_state == "NO_PADDLE"
    assert cap_open.can_start_rl_mode is True  # button stays clickable -> enters preparing_wait with clear reason
    assert cap_open.rl_launch_ready is False
    assert len(cap_open.rl_launch_blockers) >= 1
    assert "夹爪" in " ".join(cap_open.rl_launch_blockers)

    cap_empty = evaluate_capabilities(CapabilityInput(grip_pct=1.0, **base_kw), cfg)
    assert cap_empty.gripper_holding is False
    assert cap_empty.paddle_grasp_state == "NO_PADDLE"
    assert cap_empty.rl_launch_ready is False
    assert "空爪" in " ".join(cap_empty.rl_launch_blockers) or "夹爪" in " ".join(cap_empty.rl_launch_blockers)


def test_fault_hold_modal_and_estop_return_rest_dom_contracts():
    """Static DOM & JS contract audit for #faultHoldModal, #estopModal Return-to-REST, Dry-Run unlock,
    and start_rl_mode_blockers UI rendering."""
    static_dir = REPO_ROOT / "rl_v2" / "harness" / "static"
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    main_js = (static_dir / "js" / "main.js").read_text(encoding="utf-8")
    state_js = (static_dir / "js" / "state_view.js").read_text(encoding="utf-8")
    pf_js = (static_dir / "js" / "preflight_ui.js").read_text(encoding="utf-8")

    for dom_id in (
        'id="faultHoldModal"',
        'id="faultModalTitle"',
        'id="faultModalDesc"',
        'id="faultModalTelem"',
        'id="chkFaultPaddleRemoved"',
        'id="chkFaultHandSupport"',
        'id="btnFaultReturnRest"',
        'id="btnFaultKeepHold"',
        'id="btnFaultDisconnectOff"',
        'id="chkEstopPaddleRemoved"',
        'id="btnEstopReturnRest"',
        'id="faultBannerPrep"',
        'id="faultBannerRl"',
    ):
        assert dom_id in html, f"Missing DOM element {dom_id} in index.html"

    assert "openFaultHoldModal" in main_js
    assert "ack_fault_alert" in main_js
    assert "btnFaultReturnRest" in main_js
    assert "btnEstopReturnRest" in main_js
    # Ensure Escape closeAllModals never silently closes faultHoldModal or estopModal
    close_block = main_js.split("function closeAllModals()")[1].split("}")[0]
    assert "faultHoldModal" not in close_block
    assert "estopModal" not in close_block

    assert "can_enter_dry_run" in pf_js
    assert "start_rl_mode_blockers" in state_js
    assert "gripper_voltage_warn" in state_js
    assert "fault_alert" in state_js


def _make_mock_real_harness_for_v4(
    tmp_path,
    *,
    init_q_deg: np.ndarray,
    init_grip_pct: float = 22.0,
    blade_found: bool = True,
    ball_found: bool = False,
):
    """Helper constructing an isolated mock RealHarnessBackend with Follower + Leader + Wrist Cam + VisionNet V3."""
    import time
    from rl_v2.env_cn2 import ARM_JOINTS
    from rl_v2.harness.backends import RealHarnessBackend
    from rl_v2.vision_net_v3 import VisionV3Prediction

    gray_frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    state_box = {"blade_found": bool(blade_found), "ball_found": bool(ball_found)}

    class _MockBus:
        is_calibrated = True

        def __init__(self, q5: np.ndarray, grip: float) -> None:
            self._pos = {j: float(q5[i]) for i, j in enumerate(ARM_JOINTS)}
            self._pos["gripper"] = float(grip)
            self._torque = {m: 0 for m in (*ARM_JOINTS, "gripper")}

        def connect(self) -> None:
            return

        def disconnect(self, disable_torque: bool = False) -> None:
            return

        def read(self, reg: str, motor: str, *, normalize: bool = True, num_retry: int = 0) -> int:
            if reg == "Torque_Enable":
                return self._torque.get(motor, 0)
            if reg == "Status":
                return 0
            if reg == "Lock":
                return 1
            return 32

        def write(self, reg: str, motor: str, val: float | int, *, normalize: bool = True, num_retry: int = 0) -> None:
            if reg == "Torque_Enable":
                self._torque[motor] = int(val)

        def sync_write(self, reg: str, mapping: dict) -> None:
            if reg == "Goal_Position":
                for k, v in mapping.items():
                    self._pos[k] = float(v)

        def sync_read(self, reg: str, normalize: bool = True) -> dict:
            if reg == "Present_Position":
                return dict(self._pos)
            if reg == "Present_Load":
                return {m: 80 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Current":
                return {m: 25 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Voltage":
                return {m: 51 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Temperature":
                return {m: 30 for m in (*ARM_JOINTS, "gripper")}
            return {}

    class _MockArm:
        def __init__(self, bus: _MockBus) -> None:
            self.bus = bus

    class _MockCam:
        def read_latest_status(self, stale_timeout_s: float = 0.55):
            return gray_frame.copy(), time.perf_counter(), 0.01, True

        def close(self) -> None:
            return

    class _StubV3:
        def reset(self) -> None:
            return

        def predict(self, _bgr, is_bgr: bool = True):
            return VisionV3Prediction(
                blade_found=state_box["blade_found"],
                ball_found=state_box["ball_found"],
                uv_norm=np.array([0.0, 0.0], dtype=np.float64),
                p_ball=0.95 if state_box["ball_found"] else 0.01,
                p_blade=0.99 if state_box["blade_found"] else 0.01,
                blade_center_norm=(0.5, 0.5),
            )

    f_bus = _MockBus(init_q_deg, init_grip_pct)
    l_bus = _MockBus(init_q_deg, init_grip_pct)
    cfg = HarnessConfig(
        mode="real",
        dry_run=False,
        prepare_method="teleop",
        mapper_type="poly2",
        session_dir=tmp_path / "real_v4_session",
        leader_port="/dev/ttyACM_MOCK_LEADER",
        sag_cal_s=0.06,
        arm_consec_frames=2,
        rl_min_blade_consec_frames=2,
    )
    backend = RealHarnessBackend(
        cfg,
        follower_factory=lambda _c: _MockArm(f_bus),
        leader_factory=lambda _c: (_MockArm(l_bus), "主臂在线 (mock)"),
        cams_factory=lambda _c: {"wrist": _MockCam()},
        enable_twin=False,
    )
    backend.cnn_v3_runner = _StubV3()
    backend.cfg.mapper_type = "cnn_v3"
    backend.fsm.policy_fn = lambda _obs: np.zeros(5, dtype=np.float32)
    return backend, f_bus, l_bus, state_box


def test_empty_closed_gripper_1pct_shows_no_paddle_and_preparing_wait(tmp_path):
    """Exact reproduction of live F6=1% empty closed claw hovering over desk paddle (v0.8.0):
    1. State tree shows NO_PADDLE (NOT GRASPED).
    2. Finish Preparation succeeds without heavy blockers and freezes in HOLD.
    3. Clicking Start RL Mode with empty 1% claw rejects immediately with explicit blocker
       (eliminating silent 'preparing_wait' stall; rl_policy_enabled stays False and button stays clickable!).
    4. Returning to Prepare -> gripping handle at 22% -> Finish -> Start RL Mode transitions to ACTIVE."""
    import time
    from rl_v2.harness.retract import REAL_HIGH_MARGIN_READY_Q_DEG

    q_ready = np.array(REAL_HIGH_MARGIN_READY_Q_DEG, dtype=np.float64)
    backend, f_bus, l_bus, _ = _make_mock_real_harness_for_v4(
        tmp_path, init_q_deg=q_ready, init_grip_pct=1.0, blade_found=True, ball_found=False
    )
    backend.start()
    try:
        assert backend.ready_evt.wait(timeout=5.0)
        time.sleep(0.15)
        st0 = backend.get_snapshot()
        assert st0["torque_enabled"] is False
        assert st0["mode"] == "IDLE"
        assert st0["paddle_grasp_state"] == "NO_PADDLE"
        assert st0["gripper_holding"] is False
        assert st0["paddle_grasped"] is False
        assert st0["policy_activation_state"] == "INACTIVE"

        # Step c: Click Prepare (teleop) -> GRASPING while empty claw
        assert backend.enqueue_command("teleop", {})["ok"] is True
        deadline_tel = time.time() + 2.0
        st_tel = backend.get_snapshot()
        while time.time() < deadline_tel:
            st_tel = backend.get_snapshot()
            if st_tel.get("mode") == "TELEOP" and st_tel.get("paddle_grasp_state") == "GRASPING":
                break
            time.sleep(0.03)
        assert st_tel["mode"] == "TELEOP"
        assert st_tel["paddle_grasp_state"] == "GRASPING"

        # Step d: Click Finish Preparation -> zero heavy blockers, freezes immediately in HOLD
        assert backend.enqueue_command("complete_prepare", {})["ok"] is True
        time.sleep(0.15)
        st_fin = backend.get_snapshot()
        assert st_fin["workflow_stage"] == "rl"
        assert st_fin["mode"] == "HOLD"
        assert st_fin["paddle_grasp_state"] == "NO_PADDLE"
        assert st_fin["policy_activation_state"] == "INACTIVE"

        # Step e: Click Start RL Mode with empty 1% claw -> MUST reject cleanly (no silent preparing_wait stall!)
        r_rl = backend.enqueue_command("start_rl_mode", {})
        assert r_rl["ok"] is False
        assert any(("空爪" in b or "夹爪" in b) for b in r_rl.get("blockers", []))
        time.sleep(0.10)
        st_wait = backend.get_snapshot()
        assert st_wait["mode"] == "HOLD"
        assert st_wait["rl_policy_enabled"] is False
        assert st_wait["rl_substate"] == "paused"
        assert st_wait["policy_activation_state"] == "INACTIVE"
        assert st_wait["can_start_rl_mode"] is True
        assert any(("空爪" in b or "夹爪" in b) for b in st_wait["rl_launch_blockers"])

        # Realistic human recovery: 1-click Return to Prepare -> Teleop -> Leader grips handle at 22% -> Finish -> Start RL!
        assert backend.enqueue_command("return_to_prepare", {})["ok"] is True
        assert backend.enqueue_command("teleop", {})["ok"] is True
        l_bus._pos["gripper"] = 22.0
        deadline_g = time.time() + 3.0
        while time.time() < deadline_g:
            if backend.get_snapshot().get("paddle_grasp_state") == "GRASPED":
                break
            time.sleep(0.05)
        assert backend.get_snapshot()["paddle_grasp_state"] == "GRASPED"

        assert backend.enqueue_command("complete_prepare", {})["ok"] is True
        assert backend.enqueue_command("start_rl_mode", {})["ok"] is True
        deadline = time.time() + 5.0
        st_act = {}
        while time.time() < deadline:
            st_act = backend.get_snapshot()
            if st_act.get("policy_activation_state") == "ACTIVE":
                break
            time.sleep(0.05)
        assert st_act["mode"] == "RL_ARMED"
        assert st_act["paddle_grasp_state"] == "GRASPED"
        assert st_act["policy_activation_state"] == "ACTIVE"
        assert st_act["policy_activation_label_zh"] == "策略激活"
    finally:
        backend.stop()


def test_start_rl_mode_moves_to_ready_pose_then_activates_policy(tmp_path):
    """v0.8.0 Order-Independent FSM & Preserve Prepare Pose:
    Part A: Finish Preparation adopts operator's Teleop pose directly as session q_ready; Start RL Mode
            preserves q_off without silently launching _lift_for_start_rl!
    Part B: Explicit `move_to_saved_preset` smoothly moves to canonical/saved Ready -> sag_cal -> RL_ARMED.
    Part C: `level_trim -> start_rl_mode` and `start_rl_mode -> level_trim` arrive at identical trimmed pose & ACTIVE."""
    import time
    from rl_v2.harness.retract import REAL_HIGH_MARGIN_READY_Q_DEG

    q_ready = np.array(REAL_HIGH_MARGIN_READY_Q_DEG, dtype=np.float64)
    q_off = q_ready + np.array([14.0, -16.0, 18.0, -10.0, 0.0], dtype=np.float64)
    backend, f_bus, l_bus, _ = _make_mock_real_harness_for_v4(
        tmp_path, init_q_deg=q_off, init_grip_pct=22.0, blade_found=True, ball_found=False
    )
    backend._bench_calib_loaded = False
    backend._bench_calib_data = None
    backend.start()
    try:
        assert backend.ready_evt.wait(timeout=5.0)
        assert backend.enqueue_command("teleop", {})["ok"] is True
        time.sleep(0.15)
        assert backend.enqueue_command("complete_prepare", {})["ok"] is True
        time.sleep(0.15)

        st_hold = backend.get_snapshot()
        assert st_hold["workflow_stage"] == "rl" and st_hold["mode"] == "HOLD"
        assert st_hold["paddle_grasp_state"] == "GRASPED"
        assert st_hold["policy_activation_state"] == "INACTIVE"

        # Part A: Start RL Mode preserves operator's Prepare pose directly (never silently overwrites via moving_to_ready!)
        r_start = backend.enqueue_command("start_rl_mode", {})
        assert r_start["ok"] is True
        st_sub = backend.get_snapshot()
        assert st_sub["rl_substate"] != "moving_to_ready"
        assert st_sub["lift_state"]["active"] is False

        deadline = time.time() + 4.0
        st_act = {}
        while time.time() < deadline:
            st_act = backend.get_snapshot()
            if st_act.get("policy_activation_state") == "ACTIVE":
                break
            time.sleep(0.04)
        assert st_act["mode"] == "RL_ARMED"
        assert st_act["policy_activation_state"] == "ACTIVE"
        assert float(np.max(np.abs(np.array(st_act["q_deg"], dtype=np.float64) - q_off))) <= 1.5
        assert 18.0 <= float(st_act["grip_pct"]) <= 26.0

        # Part B: Explicit move_to_saved_preset moves smoothly via moving_to_ready to canonical Ready -> ACTIVE!
        assert backend.enqueue_command("cancel_rl_mode", {})["ok"] is True
        r_preset = backend.enqueue_command("move_to_saved_preset", {"auto_arm": True})
        assert r_preset["ok"] is True
        st_mov = backend.get_snapshot()
        assert st_mov["rl_substate"] == "moving_to_ready"
        assert st_mov["lift_state"]["active"] is True
        deadline_p = time.time() + 10.0
        st_p = {}
        while time.time() < deadline_p:
            st_p = backend.get_snapshot()
            if st_p.get("policy_activation_state") == "ACTIVE":
                break
            time.sleep(0.05)
        assert st_p["mode"] == "RL_ARMED"
        assert float(np.max(np.abs(np.array(st_p["q_deg"], dtype=np.float64) - q_ready))) <= 2.5

        # Part C: Order-independence between (trim -> start_rl_mode) and (start_rl_mode -> trim)
        assert backend.enqueue_command("cancel_rl_mode", {})["ok"] is True
        time.sleep(0.08)
        # Order 1: trim -> immediately start_rl_mode (even while trim ramp is still draining!)
        assert backend.enqueue_command("level_trim", {"dpitch_deg": 2.0})["ok"] is True
        assert backend.enqueue_command("start_rl_mode", {})["ok"] is True
        deadline_o1 = time.time() + 4.0
        st_o1 = {}
        while time.time() < deadline_o1:
            st_o1 = backend.get_snapshot()
            if st_o1.get("policy_activation_state") == "ACTIVE" and st_o1.get("mode") == "RL_ARMED":
                break
            time.sleep(0.04)
        assert st_o1["mode"] == "RL_ARMED" and st_o1["policy_activation_state"] == "ACTIVE"
        q_order1 = np.array(st_o1["q_deg"], dtype=np.float64)

        # Reset back by -2.0 deg, arm first, then Order 2: start_rl_mode -> level_trim(+2.0 deg)
        assert backend.enqueue_command("cancel_rl_mode", {})["ok"] is True
        assert backend.enqueue_command("level_trim", {"dpitch_deg": -2.0})["ok"] is True
        time.sleep(0.45)
        assert backend.enqueue_command("start_rl_mode", {})["ok"] is True
        time.sleep(0.15)
        assert backend.enqueue_command("level_trim", {"dpitch_deg": 2.0})["ok"] is True
        deadline_o2 = time.time() + 4.0
        st_o2 = {}
        while time.time() < deadline_o2:
            st_o2 = backend.get_snapshot()
            if st_o2.get("policy_activation_state") == "ACTIVE" and st_o2.get("mode") == "RL_ARMED":
                break
            time.sleep(0.04)
        assert st_o2["mode"] == "RL_ARMED" and st_o2["policy_activation_state"] == "ACTIVE"
        q_order2 = np.array(st_o2["q_deg"], dtype=np.float64)
        assert float(np.max(np.abs(q_order1 - q_order2))) <= 0.15
    finally:
        backend.stop()


def test_paddle_grasp_state_tree_five_transitions_and_occluded_guard():
    """Unit test covering all 5 paddle_grasp_state transitions + GRASPED_OCCLUDED safety guard +
    orthogonal policy_activation_state mapping."""
    from rl_v2.harness.capabilities import CapabilityInput, evaluate_capabilities
    from rl_v2.harness.state_machine import HarnessMode

    cfg = HarnessConfig(mode="real")
    base = dict(
        backend="real",
        torque_enabled=True,
        dry_run=False,
        hw_fault=False,
        wrist_cam_ok=True,
        min_voltage_v=5.1,
        max_temp_c=31.0,
        workflow_stage="prepare",
    )

    # 1. NO_PADDLE (empty closed claw 1% even if desk paddle visible)
    c1 = evaluate_capabilities(
        CapabilityInput(mode=HarnessMode.IDLE, grip_pct=1.0, blade_visible=True, had_grasped_paddle=False, **base), cfg
    )
    assert c1.paddle_grasp_state == "NO_PADDLE"
    assert c1.gripper_holding is False and c1.paddle_grasped is False
    assert c1.policy_activation_state == "INACTIVE"

    # 2. GRASPING (active TELEOP before handle firmly gripped)
    c2 = evaluate_capabilities(
        CapabilityInput(mode=HarnessMode.TELEOP, grip_pct=65.0, blade_visible=True, had_grasped_paddle=False, **base), cfg
    )
    assert c2.paddle_grasp_state == "GRASPING"
    assert c2.policy_activation_state == "INACTIVE"

    # 3. GRASPED (jaws in [7%, 55%] + blade visible stably)
    c3 = evaluate_capabilities(
        CapabilityInput(
            mode=HarnessMode.HOLD,
            grip_pct=24.0,
            blade_visible=True,
            blade_visible_consec=5,
            had_grasped_paddle=True,
            **base,
        ),
        cfg,
    )
    assert c3.paddle_grasp_state == "GRASPED"
    assert c3.gripper_holding is True and c3.paddle_grasped is True

    # 4. GRASPED_OCCLUDED (was grasped, hand blocks camera -> gripper_holding stays True for REST guard,
    #    paddle_grasped False, and RL launch blocked cleanly!)
    c4 = evaluate_capabilities(
        CapabilityInput(
            mode=HarnessMode.HOLD,
            grip_pct=24.0,
            blade_visible=False,
            had_grasped_paddle=True,
            rl_substate="preparing_wait",
            rl_policy_enabled=True,
            **{**base, "workflow_stage": "rl"},
        ),
        cfg,
    )
    assert c4.paddle_grasp_state == "GRASPED_OCCLUDED"
    assert c4.gripper_holding is True
    assert c4.paddle_grasped is False
    assert c4.rl_launch_ready is False
    assert any("红胶皮" in b for b in c4.rl_launch_blockers)
    assert c4.policy_activation_state == "PREPARING"
    assert c4.policy_activation_label_zh == "策略未激活，准备中"

    # 5. Back to NO_PADDLE when jaws open (>55%) + ACTIVE policy check
    c5 = evaluate_capabilities(
        CapabilityInput(mode=HarnessMode.HOLD, grip_pct=70.0, blade_visible=False, had_grasped_paddle=False, **base), cfg
    )
    assert c5.paddle_grasp_state == "NO_PADDLE" and c5.gripper_holding is False

    c_act = evaluate_capabilities(
        CapabilityInput(
            mode=HarnessMode.RL_ARMED,
            grip_pct=24.0,
            blade_visible=True,
            had_grasped_paddle=True,
            rl_policy_enabled=True,
            rl_substate="armed",
            **{**base, "workflow_stage": "rl"},
        ),
        cfg,
    )
    assert c_act.policy_activation_state == "ACTIVE"
    assert c_act.policy_activation_label_zh == "策略激活"


def test_rl_return_to_prepare_and_cancel_during_move_to_ready(tmp_path):
    """Cancel RL Mode preempts explicit `move_to_saved_preset` (`moving_to_ready`) immediately without dropping torque;
    return_to_prepare switches back to Prepare Stage keeping HOLD energized so Teleop can resume immediately."""
    import time
    from rl_v2.harness.retract import REAL_HIGH_MARGIN_READY_Q_DEG

    q_ready = np.array(REAL_HIGH_MARGIN_READY_Q_DEG, dtype=np.float64)
    q_off = q_ready + np.array([20.0, -18.0, 20.0, -12.0, 0.0], dtype=np.float64)
    backend, _, _, _ = _make_mock_real_harness_for_v4(
        tmp_path, init_q_deg=q_off, init_grip_pct=22.0, blade_found=True, ball_found=False
    )
    backend._bench_calib_loaded = False
    backend._bench_calib_data = None
    backend.start()
    try:
        assert backend.ready_evt.wait(timeout=5.0)
        assert backend.enqueue_command("teleop", {})["ok"] is True
        time.sleep(0.1)
        assert backend.enqueue_command("complete_prepare", {})["ok"] is True
        time.sleep(0.1)
        assert backend.enqueue_command("move_to_saved_preset", {"auto_arm": True})["ok"] is True

        st_mov = backend.get_snapshot()
        assert st_mov["rl_substate"] == "moving_to_ready"
        assert st_mov["lift_state"]["active"] is True

        # Preempt moving_to_ready via cancel_rl_mode
        r_can = backend.enqueue_command("cancel_rl_mode", {})
        assert r_can["ok"] is True
        time.sleep(0.1)
        st_can = backend.get_snapshot()
        assert st_can["workflow_stage"] == "rl"
        assert st_can["mode"] == "HOLD"
        assert st_can["torque_enabled"] is True
        assert st_can["lift_state"]["active"] is False
        assert st_can["policy_activation_state"] == "INACTIVE"
        assert st_can["can_return_to_prepare"] is True

        # 1-click return_to_prepare without dropping torque
        r_ret = backend.enqueue_command("return_to_prepare", {})
        assert r_ret["ok"] is True
        time.sleep(0.1)
        st_prep = backend.get_snapshot()
        assert st_prep["workflow_stage"] == "prepare"
        assert st_prep["mode"] == "HOLD"
        assert st_prep["torque_enabled"] is True
        assert st_prep["policy_activation_state"] == "INACTIVE"

        # Immediately able to click Prepare (teleop) again
        assert backend.enqueue_command("teleop", {})["ok"] is True
        time.sleep(0.1)
        assert backend.get_snapshot()["mode"] == "TELEOP"
    finally:
        backend.stop()


def test_real_preflight_requires_leader_and_ui_state_tree_dom_contracts(tmp_path, monkeypatch):
    """REAL preflight marks leader_arm required=True (blocking REAL connect if missing while keeping Dry-Run open),
    and Web UI exposes orthogonal state tree DOM elements + streamlined Prepare/RL wiring."""
    import json
    from rl_v2.harness import preflight as pf_mod

    fake_f_port = tmp_path / "ttyACM0"
    fake_f_port.write_text("", encoding="utf-8")
    fake_cam = tmp_path / "video4"
    fake_cam.write_text("", encoding="utf-8")
    cal_dir = tmp_path / "cal_f"
    cal_dir.mkdir()
    (cal_dir / "so101-follower.json").write_text(
        json.dumps({"shoulder_pan": {"id": 1, "homing_offset": 0}}), encoding="utf-8"
    )
    fake_cams = tmp_path / "cameras.json"
    fake_cams.write_text(json.dumps({"wrist": {"index_or_path": str(fake_cam)}}), encoding="utf-8")

    monkeypatch.setattr(pf_mod, "validate_calibration_json", lambda _p: (True, "6 关节标定档完整", ""))
    monkeypatch.setattr(pf_mod, "discover_serial_ports", lambda: [{"path": str(fake_f_port), "label": "fake"}])
    monkeypatch.setattr(
        pf_mod,
        "probe_so101_servo_bus",
        lambda *a, **k: {
            "ok": True,
            "port_locked": False,
            "current_value": "6/6 · 5.2V · 28°C",
            "fix_hint_zh": "",
            "online_ids": [1, 2, 3, 4, 5, 6],
            "min_voltage_v": 5.2,
            "max_temp_c": 28,
            "homing_offsets": {1: 0},
        },
    )
    monkeypatch.setattr(
        pf_mod,
        "probe_lerobot_calibration_match",
        lambda *a, **k: {"ok": True, "current_value": "EEPROM 匹配", "fix_hint_zh": ""},
    )
    monkeypatch.setattr(
        pf_mod,
        "probe_v4l2_camera_live",
        lambda dev, _name: {"ok": True, "current_value": f"{dev} -> 640x480", "fix_hint_zh": ""},
    )

    cfg = HarnessConfig(
        mode="real",
        follower_port=str(fake_f_port),
        leader_port="",
        follower_calibration_dir=cal_dir,
        cameras_json=fake_cams,
    )
    rep = pf_mod.run_real_hardware_preflight(cfg, deep_probe=True)
    leader_chk = next(c for c in rep["items"] if c["key"] == "leader_arm")
    assert leader_chk["required"] is True
    assert leader_chk["ok"] is False
    assert rep["can_enter_real"] is False
    assert rep["can_enter_dry_run"] is True

    static_dir = REPO_ROOT / "rl_v2" / "harness" / "static"
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    main_js = (static_dir / "js" / "main.js").read_text(encoding="utf-8")
    state_js = (static_dir / "js" / "state_view.js").read_text(encoding="utf-8")

    for dom_id in (
        'id="topGraspPill"',
        'id="stateTreeBar"',
        'id="stGraspPill"',
        'id="stPolicyPill"',
        'id="btnReturnToPrepare"',
        'id="chkOptionalTape"',
    ):
        assert dom_id in html, f"Missing v4 DOM element {dom_id}"
    assert 'id="btnPrepManual"' not in html
    assert 'id="btnLockLiftReady"' not in html

    assert "return_to_prepare" in main_js
    assert "chkOptionalTape" in main_js
    for token in ("paddle_grasp_state", "policy_activation_state", "preparing_wait", "moving_to_ready", "策略未激活，准备中", "策略激活"):
        assert token in state_js, f"Missing v4 token {token} in state_view.js"


def test_real_teleop_gripper_close_and_reopen_stays_synced_and_writes_session_log(tmp_path):
    """End-to-end reproduction of real Prepare teleop gripper bug:
    With realistic STS3215 closing PWM load (-280 raw = -28%) and realistic motor travel speed,
    closing Leader from 50% -> 1% must NOT false-lock Follower open, and re-opening 1% -> 65% must track 1:1.
    Also verifies session_events.jsonl diagnostic log is created in session_dir."""
    import json
    import time
    from rl_v2.env_cn2 import ARM_JOINTS
    from rl_v2.harness.backends import RealHarnessBackend
    from rl_v2.harness.retract import REAL_HIGH_MARGIN_READY_Q_DEG
    from rl_v2.vision_net_v3 import VisionV3Prediction

    q_init = np.array(REAL_HIGH_MARGIN_READY_Q_DEG, dtype=np.float64)
    gray_frame = np.full((480, 640, 3), 120, dtype=np.uint8)

    class _RealisticGripperBus:
        is_calibrated = True

        def __init__(self, grip_init: float) -> None:
            self._pos = {j: float(q_init[i]) for i, j in enumerate(ARM_JOINTS)}
            self._pos["gripper"] = float(grip_init)
            self._goal = dict(self._pos)
            self._torque = {m: 0 for m in (*ARM_JOINTS, "gripper")}

        def connect(self) -> None:
            return

        def disconnect(self, disable_torque: bool = False) -> None:
            return

        def read(self, reg: str, motor: str, *, normalize: bool = True, num_retry: int = 0) -> int:
            if reg == "Torque_Enable":
                return self._torque.get(motor, 0)
            if reg == "Status":
                return 0
            if reg == "Lock":
                return 1
            return 32

        def write(self, reg: str, motor: str, val: float | int, *, normalize: bool = True, num_retry: int = 0) -> None:
            if reg == "Torque_Enable":
                self._torque[motor] = int(val)
            elif reg == "Goal_Position":
                self._goal[motor] = float(val)

        def sync_write(self, reg: str, mapping: dict) -> None:
            if reg == "Goal_Position":
                for k, v in mapping.items():
                    self._goal[k] = float(v)
                    if k == "gripper":
                        # Simulate finite STS3215 jaw speed (~6%/tick) rather than instant teleport
                        err = float(v) - self._pos[k]
                        self._pos[k] += float(np.clip(err, -6.0, 6.0))
                    else:
                        self._pos[k] = float(v)

        def sync_read(self, reg: str, normalize: bool = True) -> dict:
            if reg == "Present_Position":
                return dict(self._pos)
            if reg == "Present_Load":
                # Realistic STS3215 PWM duty: -280 (-28%) whenever closing in air!
                g_err = self._goal["gripper"] - self._pos["gripper"]
                g_load = -280 if g_err < -0.5 else (240 if g_err > 0.5 else 0)
                return {**{j: 60 for j in ARM_JOINTS}, "gripper": g_load}
            if reg == "Present_Current":
                return {m: 25 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Voltage":
                return {m: 52 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Temperature":
                return {m: 28 for m in (*ARM_JOINTS, "gripper")}
            return {}

    class _Arm:
        def __init__(self, bus):
            self.bus = bus

    class _Cam:
        def read_latest_status(self, stale_timeout_s: float = 0.55):
            return gray_frame.copy(), time.perf_counter(), 0.01, True

        def close(self) -> None:
            return

    class _V3:
        def reset(self) -> None:
            return

        def predict(self, _bgr, is_bgr: bool = True):
            return VisionV3Prediction(True, False, np.zeros(2), 0.01, 0.99, (0.5, 0.5))

    f_bus = _RealisticGripperBus(grip_init=50.0)
    l_bus = _RealisticGripperBus(grip_init=50.0)
    sess_dir = tmp_path / "real_teleop_grip_sync"
    cfg = HarnessConfig(
        mode="real",
        dry_run=False,
        prepare_method="teleop",
        mapper_type="poly2",
        session_dir=sess_dir,
        leader_port="/dev/ttyACM_MOCK_LEADER",
    )
    backend = RealHarnessBackend(
        cfg,
        follower_factory=lambda _c: _Arm(f_bus),
        leader_factory=lambda _c: (_Arm(l_bus), "主臂在线 (mock)"),
        cams_factory=lambda _c: {"wrist": _Cam()},
        enable_twin=False,
    )
    backend.cnn_v3_runner = _V3()
    backend.cfg.mapper_type = "cnn_v3"
    backend.start()
    try:
        assert backend.ready_evt.wait(timeout=5.0)
        assert backend.enqueue_command("teleop", {})["ok"] is True
        # Wait for staggered enable to finish
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if backend.get_snapshot().get("torque_enabled"):
                break
            time.sleep(0.03)
        assert backend.get_snapshot()["torque_enabled"] is True

        # 1. Squeeze Leader all the way shut: 50% -> 1%
        l_bus._pos["gripper"] = 1.0
        deadline = time.time() + 2.5
        while time.time() < deadline:
            st_c = backend.get_snapshot()
            if float(st_c["grip_pct"]) <= 3.0:
                break
            time.sleep(0.03)
        st_closed = backend.get_snapshot()
        assert float(st_closed["grip_pct"]) <= 3.0, f"Follower stuck open while Leader closed: {st_closed['grip_pct']}%"
        assert st_closed["gripper_locked"] is False

        # 2. Re-open Leader: 1% -> 65% -> Follower must track cleanly in sync!
        l_bus._pos["gripper"] = 65.0
        deadline = time.time() + 2.5
        while time.time() < deadline:
            st_o = backend.get_snapshot()
            if abs(float(st_o["grip_pct"]) - 65.0) <= 3.0:
                break
            time.sleep(0.03)
        st_open = backend.get_snapshot()
        assert abs(float(st_open["grip_pct"]) - 65.0) <= 3.0, f"Follower desynced on reopen: {st_open['grip_pct']}%"
        assert st_open["gripper_locked"] is False

        # 3. Verify session_events.jsonl forensic log was written
        log_file = sess_dir / "session_events.jsonl"
        assert log_file.exists(), "Expected session_events.jsonl to be written"
        kinds = [json.loads(ln)["kind"] for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert "session_start" in kinds and "command" in kinds and "torque_enabled" in kinds
    finally:
        backend.stop()


def test_teleop_offset_decay_catchup_never_traps_moving_leader():
    """Offset-decay catch-up must prevent tick-0 snap while converging in finite time even when Leader moves fast."""
    from rl_v2.harness.state_machine import BalanceHarnessFSM, HarnessMode, StepInput

    cfg = HarnessConfig(teleop_soft_catchup_deg_per_tick=3.0)  # 90 deg/s at 30 Hz ref (dt-scaled at 60 Hz)
    fsm = BalanceHarnessFSM(cfg, policy_fn=lambda _obs: np.zeros(5, dtype=np.float64))
    q_fol0 = np.array([0.0, -40.0, 50.0, 20.0, -80.0], dtype=np.float64)
    q_ldr = q_fol0 + np.array([24.0, -12.0, 6.0, 0.0, 0.0], dtype=np.float64)

    ok, _ = fsm.enter_teleop(q_fol0, 15.0, leader_deg=q_ldr, allow_align_bypass=True)
    assert ok is True
    assert fsm.mode == HarnessMode.TELEOP
    assert fsm._teleop_catchup_active is True

    dt = 1.0 / 60.0
    q_cur = q_fol0.copy()
    prev_cmd = q_fol0.copy()
    for step_idx in range(30):  # 0.5 s at 60 Hz while Leader moves continuously at 120 deg/s!
        q_ldr = q_ldr + np.array([2.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        out = fsm.step(
            StepInput(
                now_s=step_idx * dt,
                dt_s=dt,
                q_meas_deg=q_cur,
                qd_meas_deg_s=np.zeros(5),
                grip_meas_pct=15.0,
                q_cmd_prev_deg=prev_cmd,
                ball_uv_norm=np.zeros(2),
                ball_visible=False,
                blade_visible=False,
                voltage_v=np.full(6, 5.2),
                current_ma=np.zeros(6),
                load_pct=np.zeros(6),
                temp_c=np.full(6, 30.0),
                leader_deg=q_ldr,
                leader_grip_pct=45.0,
                grip_cmd_prev_pct=15.0,
            ),
            wall_s=1000.0 + step_idx * dt,
        )
        if step_idx == 0:
            # Zero-snap guarantee: first tick jumps by ~1.5 deg offset decay + 2.0 deg leader motion (NOT 24 deg!)
            assert float(np.max(np.abs(out.q_target_deg - q_fol0))) < 5.0
        prev_cmd = out.q_target_deg.copy()
        q_cur = out.q_target_deg.copy()

    # Must have finished catch-up well before 0.5 s and reached exact 1:1 tracking even while Leader kept moving!
    assert fsm._teleop_catchup_active is False
    assert fsm._teleop_grip_catchup_active is False
    assert float(np.max(np.abs(prev_cmd - q_ldr))) < 1e-6


def test_real_teleop_decoupled_60hz_unaffected_by_slow_vision_and_staggered_bus(tmp_path):
    """Architectural decoupling test: a 150 ms slow VisionNet V3 must NOT stall 60 Hz TELEOP motor control,
    secondary telemetry must be staggered with num_retry=0, and hw_status must NOT fire during TELEOP."""
    import json
    import time
    from rl_v2.env_cn2 import ARM_JOINTS
    from rl_v2.harness.backends import RealHarnessBackend
    from rl_v2.harness.retract import REAL_HIGH_MARGIN_READY_Q_DEG
    from rl_v2.vision_net_v3 import VisionV3Prediction

    q_init = np.array(REAL_HIGH_MARGIN_READY_Q_DEG, dtype=np.float64)
    gray_frame = np.full((480, 640, 3), 120, dtype=np.uint8)

    class _CountingBus:
        is_calibrated = True

        def __init__(self, *, fail_secondary: bool = False) -> None:
            self._pos = {j: float(q_init[i]) for i, j in enumerate(ARM_JOINTS)}
            self._pos["gripper"] = 30.0
            self._torque = {m: 0 for m in (*ARM_JOINTS, "gripper")}
            self.fail_secondary = fail_secondary
            self.counts: dict[str, int] = {}
            self.retries_seen: dict[str, list[int]] = {}
            self.status_reads_in_teleop = 0
            self.recording_teleop = False

        def connect(self) -> None:
            return

        def disconnect(self, disable_torque: bool = False) -> None:
            return

        def read(self, reg: str, motor: str, *, normalize: bool = True, num_retry: int = 0) -> int:
            if self.recording_teleop and reg in ("Status", "Torque_Enable"):
                self.status_reads_in_teleop += 1
            if reg == "Torque_Enable":
                return self._torque.get(motor, 0)
            if reg == "Status":
                return 0
            if reg == "Lock":
                return 1
            return 32

        def write(self, reg: str, motor: str, val: float | int, *, normalize: bool = True, num_retry: int = 0) -> None:
            if reg == "Torque_Enable":
                self._torque[motor] = int(val)

        def sync_write(self, reg: str, mapping: dict, *, normalize: bool = True, num_retry: int = 0) -> None:
            if self.recording_teleop:
                self.counts[f"W:{reg}"] = self.counts.get(f"W:{reg}", 0) + 1
            if reg == "Goal_Position":
                for k, v in mapping.items():
                    self._pos[k] = float(v)

        def sync_read(self, reg: str, *, normalize: bool = True, num_retry: int = 0) -> dict:
            if self.recording_teleop:
                self.counts[reg] = self.counts.get(reg, 0) + 1
                self.retries_seen.setdefault(reg, []).append(int(num_retry))
            if self.fail_secondary and self.recording_teleop and reg in (
                "Present_Load",
                "Present_Current",
                "Present_Voltage",
                "Present_Temperature",
            ):
                raise ConnectionError(f"Simulated transient {reg} drop")
            if reg == "Present_Position":
                return dict(self._pos)
            if reg == "Present_Load":
                return {m: 40 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Current":
                return {m: 20 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Voltage":
                return {m: 52 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Temperature":
                return {m: 28 for m in (*ARM_JOINTS, "gripper")}
            return {}

    class _Arm:
        def __init__(self, bus):
            self.bus = bus

    class _Cam:
        def read_latest_status(self, stale_timeout_s: float = 0.55):
            return gray_frame.copy(), time.perf_counter(), 0.01, True

        def close(self) -> None:
            return

    class _VerySlowVisionNetV3:
        """Simulates a pathological 150 ms vision/CNN stall that used to drop motor control to 6 Hz."""

        def reset(self) -> None:
            return

        def predict(self, _bgr, is_bgr: bool = True):
            time.sleep(0.15)
            return VisionV3Prediction(True, False, np.zeros(2), 0.01, 0.99, (0.5, 0.5))

    f_bus = _CountingBus(fail_secondary=True)
    l_bus = _CountingBus(fail_secondary=False)
    sess_dir = tmp_path / "real_decoupled_60hz"
    cfg = HarnessConfig(
        mode="real",
        dry_run=False,
        prepare_method="teleop",
        mapper_type="poly2",
        session_dir=sess_dir,
        leader_port="/dev/ttyACM_MOCK_LEADER",
        teleop_fps=60.0,
    )
    backend = RealHarnessBackend(
        cfg,
        follower_factory=lambda _c: _Arm(f_bus),
        leader_factory=lambda _c: (_Arm(l_bus), "主臂在线 (mock)"),
        cams_factory=lambda _c: {"wrist": _Cam()},
        enable_twin=False,
    )
    backend.cnn_v3_runner = _VerySlowVisionNetV3()
    backend.cfg.mapper_type = "cnn_v3"
    backend.start()
    try:
        assert backend.ready_evt.wait(timeout=5.0)
        assert backend.enqueue_command("teleop", {})["ok"] is True
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if backend.get_snapshot().get("torque_enabled"):
                break
            time.sleep(0.02)
        assert backend.get_snapshot()["torque_enabled"] is True

        # Reset counters once steady-state TELEOP is active and run for 1.0 s with 150 ms vision & failing secondary telemetry!
        f_bus.counts.clear()
        f_bus.retries_seen.clear()
        f_bus.status_reads_in_teleop = 0
        f_bus.recording_teleop = True
        l_bus._pos["shoulder_pan"] += 15.0
        time.sleep(1.0)
        f_bus.recording_teleop = False

        snap = backend.get_snapshot()
        pos_reads = f_bus.counts.get("Present_Position", 0)
        writes = f_bus.counts.get("W:Goal_Position", 0)
        load_reads = f_bus.counts.get("Present_Load", 0)
        cur_reads = f_bus.counts.get("Present_Current", 0)
        volt_reads = f_bus.counts.get("Present_Voltage", 0)

        # Despite 150 ms vision frames (6.6 Hz vision!) & failing secondary telemetry, motor bus must stay >= 45 Hz!
        assert pos_reads >= 45, f"Motor loop stalled by slow vision: only {pos_reads} Present_Position reads in 1.0 s!"
        assert writes >= 45, f"Goal_Position write rate too low: {writes}/s"
        assert float(snap["loop_hz"]) >= 45.0, f"Reported loop_hz too low in TELEOP: {snap['loop_hz']}"
        assert snap["hw_health"]["hw_fault"] is False
        # Secondary telemetry must be staggered & non-blocking (num_retry=0), and ZERO 12-read hw_status bursts in TELEOP!
        assert load_reads <= pos_reads // 2 + 2
        assert cur_reads <= pos_reads // 6 + 2
        assert volt_reads <= pos_reads // 6 + 2
        assert f_bus.status_reads_in_teleop == 0, f"Unexpected hw_status reads during TELEOP: {f_bus.status_reads_in_teleop}"
        for sec_reg in ("Present_Load", "Present_Current", "Present_Voltage"):
            if sec_reg in f_bus.retries_seen:
                assert all(r == 0 for r in f_bus.retries_seen[sec_reg]), f"{sec_reg} must use num_retry=0!"
        # Leader tracking converged crisply
        assert abs(float(snap["q_deg"][0]) - float(l_bus._pos["shoulder_pan"])) <= 1.0

        # Verify rich timing telemetry in session_events.jsonl
        log_file = sess_dir / "session_events.jsonl"
        recs = [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        t_ticks = [r for r in recs if r.get("kind") == "teleop_tick"]
        assert len(t_ticks) >= 1
        assert "loop_hz" in t_ticks[-1] and "serial_ms" in t_ticks[-1] and "telem_err_cnt" in t_ticks[-1]
        assert int(t_ticks[-1]["telem_err_cnt"]) > 0
    finally:
        backend.stop()


def test_level_trim_damped_jacobian_preserves_wrist_headroom_and_desk_floor():
    """Kinematics regression: damped MuJoCo dz/dq offload must preserve >=10 deg RL wrist
    headroom (wf <= 75 deg), avoid the old -0.35/+1.35 desk-drop dive, and block downward moves below z=75 mm."""
    from rl_v2.harness.cartesian_ik import CartesianLeveler

    lvl = CartesianLeveler()
    # Exact live Photo-2 real hardware pose where paddle tip was tilted ~+15 deg upward
    q_cur = np.array([0.0, -66.9, 39.4, 66.7, -78.1], dtype=np.float64)
    fk0 = lvl.blade_fk(q_cur)
    g0 = lvl.gripper_fk(q_cur)
    assert g0["z_mm"] > 120.0

    # Click Pitch Down (-5 deg) three times (-15 deg total to level a +15 deg nose-up blade)
    for step_idx in range(3):
        ok, q_next, msg = lvl.solve_level_trim(q_cur, dpitch_deg=-5.0, wrist_soft_cap_deg=75.0)
        assert ok is True, f"Step {step_idx} unexpectedly rejected: {msg}"
        assert q_next[3] <= 75.0 + 1e-6, f"Wrist flex exceeded 75 deg RL headroom cap: {q_next[3]:.2f}"
        # Smooth joint increments (no singularity jump in shoulder_lift / elbow_flex)
        assert abs(q_next[1] - q_cur[1]) < 15.0
        assert abs(q_next[2] - q_cur[2]) < 15.0
        q_cur = q_next

    fk3 = lvl.blade_fk(q_cur)
    g3 = lvl.gripper_fk(q_cur)
    # Pitch changed smoothly by ~-15 deg while gripper stays safely above the 75 mm desk floor
    assert -17.0 <= (fk3["pitch_deg"] - fk0["pitch_deg"]) <= -13.0
    assert g3["z_mm"] >= 75.0, f"Gripper dropped below 75 mm desk floor after -15 deg trim: {g3['z_mm']:.1f} mm"

    # Continuing downward past the physical desk-clearance floor must be cleanly rejected!
    hit_floor = False
    last_msg = ""
    for _ in range(8):
        ok, q_next, msg = lvl.solve_level_trim(q_cur, dpitch_deg=-5.0, wrist_soft_cap_deg=75.0)
        if not ok:
            hit_floor = True
            last_msg = msg
            break
        q_cur = q_next
    assert hit_floor is True, "Expected desk-clearance floor stop on repeated downward trim"
    assert "防撞桌底线" in last_msg, f"Unexpected rejection message: {last_msg}"

    # Upward recovery (+5 mm Z) must still work cleanly from the low posture
    ok_up, q_up, msg_up = lvl.solve_level_trim(q_cur, dz_mm=5.0, wrist_soft_cap_deg=75.0)
    assert ok_up is True, f"Upward Z recovery failed near desk floor: {msg_up}"
    assert lvl.gripper_fk(q_up)["z_mm"] > lvl.gripper_fk(q_cur)["z_mm"]


def _build_mock_real_backend_for_trim(tmp_path, *, name: str, ball_flag: list[bool]):
    """Lightweight deterministic mock RealHarnessBackend (zero hardware I/O) for RL_ARMED/RL_ACTIVE tests."""
    import time
    from rl_v2.env_cn2 import ARM_JOINTS
    from rl_v2.harness.backends import RealHarnessBackend
    from rl_v2.harness.retract import REAL_HIGH_MARGIN_READY_Q_DEG
    from rl_v2.vision_net_v3 import VisionV3Prediction

    q_init = np.array(REAL_HIGH_MARGIN_READY_Q_DEG, dtype=np.float64)
    gray_frame = np.full((480, 640, 3), 120, dtype=np.uint8)

    class _FastMockBus:
        is_calibrated = True

        def __init__(self) -> None:
            self._pos = {j: float(q_init[i]) for i, j in enumerate(ARM_JOINTS)}
            self._pos["gripper"] = 28.0  # Firmly grasping paddle (inside 7..55% grasp band)
            self._torque = {m: 0 for m in (*ARM_JOINTS, "gripper")}

        def connect(self) -> None:
            return

        def disconnect(self, disable_torque: bool = False) -> None:
            return

        def read(self, reg: str, motor: str, *, normalize: bool = True, num_retry: int = 0) -> int:
            if reg == "Torque_Enable":
                return self._torque.get(motor, 0)
            if reg == "Status":
                return 0
            if reg == "Lock":
                return 1
            return 32

        def write(self, reg: str, motor: str, val: float | int, *, normalize: bool = True, num_retry: int = 0) -> None:
            if reg == "Torque_Enable":
                self._torque[motor] = int(val)

        def sync_write(self, reg: str, mapping: dict, *, normalize: bool = True, num_retry: int = 0) -> None:
            if reg == "Goal_Position":
                for k, v in mapping.items():
                    self._pos[k] = float(v)

        def sync_read(self, reg: str, *, normalize: bool = True, num_retry: int = 0) -> dict:
            if reg == "Present_Position":
                return dict(self._pos)
            if reg == "Present_Load":
                return {m: 40 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Current":
                return {m: 20 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Voltage":
                return {m: 52 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Temperature":
                return {m: 28 for m in (*ARM_JOINTS, "gripper")}
            return {}

    class _Arm:
        def __init__(self, bus):
            self.bus = bus

    class _Cam:
        def read_latest_status(self, stale_timeout_s: float = 0.55):
            return gray_frame.copy(), time.perf_counter(), 0.01, True

        def close(self) -> None:
            return

    class _ToggleVisionNetV3:
        def reset(self) -> None:
            return

        def predict(self, _bgr, is_bgr: bool = True):
            has_ball = bool(ball_flag[0])
            return VisionV3Prediction(
                blade_found=True,
                ball_found=has_ball,
                uv_norm=np.zeros(2, dtype=np.float64),
                p_ball=0.98 if has_ball else 0.01,
                p_blade=0.99,
                blade_center_norm=(0.5, 0.5),
            )

    f_bus = _FastMockBus()
    l_bus = _FastMockBus()
    calib_path = tmp_path / f"{name}_bench_level_calib.json"
    cfg = HarnessConfig(
        mode="real",
        dry_run=False,
        prepare_method="teleop",
        mapper_type="poly2",
        session_dir=tmp_path / name,
        bench_calib_path=calib_path,
        leader_port="/dev/ttyACM_MOCK_LEADER",
        sag_cal_s=0.25,
        rl_auto_rearm_cooldown_s=0.15,
        prepare_auto_level_on_complete=False,
    )
    backend = RealHarnessBackend(
        cfg,
        follower_factory=lambda _c: _Arm(f_bus),
        leader_factory=lambda _c: (_Arm(l_bus), "主臂在线 (mock)"),
        cams_factory=lambda _c: {"wrist": _Cam()},
        enable_twin=False,
    )
    backend.cnn_v3_runner = _ToggleVisionNetV3()
    backend.cfg.mapper_type = "cnn_v3"
    return backend, calib_path


def test_level_trim_in_rl_armed_recalibrates_sag_and_rearms_cleanly(tmp_path):
    """RL_ARMED live trim regression: chained level_trim clicks in RL_ARMED must smoothly
    ramp without Cancel RL Mode, invalidate sag_cal, auto re-calibrate sag, restore RL_ARMED, and
    allow save_level_ready directly in RL_ARMED."""
    import time

    ball_flag = [False]
    backend, calib_path = _build_mock_real_backend_for_trim(tmp_path, name="rl_armed_trim", ball_flag=ball_flag)
    backend.start()
    try:
        assert backend.ready_evt.wait(timeout=5.0)
        assert backend.enqueue_command("teleop", {})["ok"] is True
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if backend.get_snapshot().get("torque_enabled"):
                break
            time.sleep(0.02)
        assert backend.enqueue_command("complete_prepare", {})["ok"] is True
        assert backend.enqueue_command("start_rl_mode", {})["ok"] is True

        # Wait until fully armed (RL_ARMED + sag_cal complete -> rl_substate == "armed")
        deadline = time.time() + 6.0
        snap = backend.get_snapshot()
        while time.time() < deadline:
            snap = backend.get_snapshot()
            if snap.get("mode") == "RL_ARMED" and snap.get("rl_substate") == "armed":
                break
            time.sleep(0.03)
        assert snap["mode"] == "RL_ARMED" and snap["rl_substate"] == "armed", f"Failed to arm: {snap.get('mode')}/{snap.get('rl_substate')}"
        assert snap["can_level_trim"] is True
        assert snap["level_trim_visible"] is True
        assert snap["level_trim_envelope"]["status"] in ("ok", "warn")
        assert float(snap["level_trim_envelope"]["wrist_headroom_deg"]) > 0.0

        q_before = np.asarray(snap["q_deg"], dtype=np.float64)

        # Send two rapid chained trims directly in RL_ARMED (without clicking Cancel RL Mode!)
        r1 = backend.enqueue_command("level_trim", {"dpitch_deg": -3.0})
        assert r1["ok"] is True, f"First RL_ARMED level_trim failed: {r1}"
        r2 = backend.enqueue_command("level_trim", {"dpitch_deg": -3.0, "droll_deg": 2.0})
        assert r2["ok"] is True, f"Chained level_trim failed: {r2}"
        assert backend._sag_cal_done_for_prepare is False

        # Must smoothly ramp, run fresh sag_cal, and automatically re-arm back to RL_ARMED ("armed")!
        deadline = time.time() + 6.0
        saw_recal = False
        while time.time() < deadline:
            snap = backend.get_snapshot()
            if snap.get("rl_substate") in ("returning_prepare", "sag_cal"):
                saw_recal = True
            if snap.get("mode") == "RL_ARMED" and snap.get("rl_substate") == "armed" and backend._sag_cal_done_for_prepare:
                break
            time.sleep(0.03)
        assert saw_recal is True
        assert snap["mode"] == "RL_ARMED" and snap["rl_substate"] == "armed"
        assert snap["policy_activation_state"] == "ACTIVE"
        q_after = np.asarray(snap["q_deg"], dtype=np.float64)
        # Verify both pitch (-6 deg total) and roll (+2 deg) took effect cumulatively via MuJoCo blade_fk
        fk_before = backend.leveler.blade_fk(q_before)
        fk_after = backend.leveler.blade_fk(q_after)
        assert -7.0 <= float(fk_after["pitch_deg"] - fk_before["pitch_deg"]) <= -5.0
        assert 1.0 <= float(fk_after["roll_deg"] - fk_before["roll_deg"]) <= 3.0
        assert q_after[4] < q_before[4] - 1.5  # droll_deg > 0 decreases wrist_roll by dr / cos(pitch_grip)

        # Saving horizontal zero directly from RL_ARMED must succeed and persist bench_level_calib.json!
        r_save = backend.enqueue_command("save_level_ready", {})
        assert r_save["ok"] is True, f"save_level_ready in RL_ARMED failed: {r_save}"
        assert calib_path.is_file()
        snap_saved = backend.get_snapshot()
        assert snap_saved["bench_calib_loaded"] is True
        assert snap_saved["mode"] == "RL_ARMED"
    finally:
        backend.stop()


def test_level_trim_strictly_blocked_during_rl_active(tmp_path):
    """Safety regression: during 30 Hz RL_ACTIVE ball balancing, level_trim and
    save_level_ready MUST be strictly rejected while UI box stays visible & locked."""
    import time

    ball_flag = [False]
    backend, _ = _build_mock_real_backend_for_trim(tmp_path, name="rl_active_block", ball_flag=ball_flag)
    backend.start()
    try:
        assert backend.ready_evt.wait(timeout=5.0)
        assert backend.enqueue_command("teleop", {})["ok"] is True
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if backend.get_snapshot().get("torque_enabled"):
                break
            time.sleep(0.02)
        assert backend.enqueue_command("complete_prepare", {})["ok"] is True
        assert backend.enqueue_command("start_rl_mode", {})["ok"] is True

        deadline = time.time() + 6.0
        while time.time() < deadline:
            snap = backend.get_snapshot()
            if snap.get("mode") == "RL_ARMED" and snap.get("rl_substate") == "armed":
                break
            time.sleep(0.03)
        assert backend.get_snapshot()["rl_substate"] == "armed"

        # Place white ball on paddle -> trigger RL_ACTIVE
        ball_flag[0] = True
        deadline = time.time() + 4.0
        snap = backend.get_snapshot()
        while time.time() < deadline:
            snap = backend.get_snapshot()
            if snap.get("mode") == "RL_ACTIVE":
                break
            time.sleep(0.03)
        assert snap["mode"] == "RL_ACTIVE"
        assert snap["can_level_trim"] is False
        assert snap["level_trim_visible"] is True
        assert snap["level_trim_envelope"]["status"] == "locked"

        r_trim = backend.enqueue_command("level_trim", {"dpitch_deg": -2.0})
        assert r_trim["ok"] is False
        assert "控球中" in r_trim["msg"]

        r_save = backend.enqueue_command("save_level_ready", {})
        assert r_save["ok"] is False
        assert "控球中" in r_save["msg"]
    finally:
        backend.stop()


def test_real_vision_publishes_packet_before_jpeg_and_records_full_wrist_mp4_and_forensics(tmp_path):
    """Forensics & video regression: RL_ACTIVE must record full multi-frame (480x640) wrist.mp4
    (never 1-frame OpenCV size-mismatch truncation), populate all diagnostic NPZ fields, and log
    rl_run_start / rl_run_end auto-diagnostics into session_events.jsonl."""
    import json
    import time
    import cv2

    ball_flag = [False]
    backend, _ = _build_mock_real_backend_for_trim(tmp_path, name="rl_forensics_v6", ball_flag=ball_flag)
    backend.start()
    try:
        assert backend.ready_evt.wait(timeout=5.0)
        assert backend.enqueue_command("teleop", {})["ok"] is True
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if backend.get_snapshot().get("torque_enabled"):
                break
            time.sleep(0.02)
        assert backend.enqueue_command("complete_prepare", {})["ok"] is True
        assert backend.enqueue_command("start_rl_mode", {})["ok"] is True

        deadline = time.time() + 6.0
        while time.time() < deadline:
            snap = backend.get_snapshot()
            if snap.get("mode") == "RL_ARMED" and snap.get("rl_substate") == "armed":
                break
            time.sleep(0.03)
        assert backend.get_snapshot()["rl_substate"] == "armed"

        # Place ball -> trigger RL_ACTIVE and keep alive for ~0.55 s (~16 ticks), then remove ball to end run cleanly
        ball_flag[0] = True
        deadline = time.time() + 4.0
        while time.time() < deadline:
            if backend.get_snapshot().get("mode") == "RL_ACTIVE":
                break
            time.sleep(0.02)
        assert backend.get_snapshot()["mode"] == "RL_ACTIVE"
        time.sleep(0.55)
        ball_flag[0] = False
        deadline = time.time() + 4.0
        while time.time() < deadline:
            if backend.get_snapshot().get("mode") != "RL_ACTIVE":
                break
            time.sleep(0.02)
        assert backend.get_snapshot()["mode"] != "RL_ACTIVE"
    finally:
        backend.stop()

    sess_dir = tmp_path / "rl_forensics_v6"
    npz_path = sess_dir / "run_001.npz"
    mp4_path = sess_dir / "run_001_wrist.mp4"
    idx_path = sess_dir / "runs_index.jsonl"
    log_path = sess_dir / "session_events.jsonl"
    assert npz_path.is_file(), "run_001.npz missing"
    assert mp4_path.is_file(), "run_001_wrist.mp4 missing"
    assert idx_path.is_file(), "runs_index.jsonl missing"

    # 1. Verify zero-drop full-length wrist video at fixed (480, 640)
    cap = cv2.VideoCapture(str(mp4_path))
    vframes = 0
    vshape = None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        vframes += 1
        vshape = fr.shape
    cap.release()
    assert vframes >= 10, f"Expected full multi-frame wrist video (>=10 frames), got {vframes} (1-frame truncation regression!)"
    assert vshape == (480, 640, 3), f"Expected fixed (480, 640, 3) wrist video, got {vshape}"

    # 2. Verify all mandatory forensic keys in run_001.npz
    z = np.load(npz_path, allow_pickle=True)
    for req_k in (
        "t_s",
        "q_deg",
        "qd_deg_s",
        "q_target_deg",
        "q_cmd_raw_deg",
        "action_rl",
        "ball_obs",
        "ball_visible",
        "p_ball",
        "p_blade",
        "raw_ball_uv_mm",
        "wrist_age_ms",
        "vis_consume_age_ms",
        "blade_scale_ratio",
        "q_home_deg",
        "q_sag_bias_deg",
    ):
        assert req_k in z.files, f"Missing forensic key '{req_k}' in run_001.npz (got {z.files})"

    # 3. Verify runs_index.jsonl & session_events.jsonl contain rl_run_start / rl_run_end diagnostics
    idx_rows = [json.loads(ln) for ln in idx_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(idx_rows) >= 1
    assert int(idx_rows[0]["wrist_frames_written"]) >= 10
    assert idx_rows[0].get("policy_key")

    evts = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    starts = [e for e in evts if e.get("kind") == "rl_run_start"]
    ends = [e for e in evts if e.get("kind") == "rl_run_end"]
    assert len(starts) >= 1 and len(ends) >= 1
    assert "q_home_deg" in starts[0] and "q_sag_bias_deg" in starts[0] and "policy_key" in starts[0]
    for k in ("act_abs_mean", "act_sign_flips_per_s", "track_err_rms_deg", "vis_age_p50_ms", "policy_key"):
        assert k in ends[0], f"Missing diagnostic '{k}' in rl_run_end event"


def test_hsv_detector_handles_close_grasp_oversized_ball_area():
    """Vision scale regression: a 1.44x close-grasp white ball (r~96 px, area~29,000 px^2)
    must be reliably detected instead of silently rejected by the legacy 18,000 px^2 cap."""
    import cv2
    from vision_white_ball import detect_white_ball_on_blade

    img = np.full((480, 640, 3), (48, 52, 56), dtype=np.uint8)
    # Close-grasp red rubber blade (~520x250 px)
    cv2.ellipse(img, (320, 165), (255, 130), 0.0, 0.0, 360.0, (25, 22, 225), -1)
    # Oversized 40 mm white ping-pong ball (r=94 px -> area ~27,759 px^2 > old 18,000 cap)
    cv2.circle(img, (320, 145), 94, (246, 246, 246), -1)

    det = detect_white_ball_on_blade(img)
    assert det.blade_found is True
    assert det.ball_found is True, "Oversized close-grasp white ball was falsely rejected by max_area cap!"
    assert 80.0 <= float(det.ball_radius_px) <= 108.0


def test_default_balance_policy_prefers_v4_wide_when_present(tmp_path):
    """Policy selection regression: when local V4 Wide-Angle checkpoint is present on disk,
    harness defaults to v4_wide_grasp (2.2x stronger under real latency) while keeping v3_quiet selectable."""
    from rl_v2.harness.backends import BaseHarnessController
    from rl_v2.harness.config import REPO_ROOT

    v4_ckpt = REPO_ROOT / "rl_v2" / "outputs" / "v070_models_20261211" / "weights_v070" / "controller_balance_v4_widegrasp.pt"
    if not v4_ckpt.is_file():
        pytest.skip("Local V4 Wide-Angle checkpoint not present in this checkout")

    cfg = HarnessConfig(mode="sim", session_dir=tmp_path / "v4_default_check")
    ctrl = BaseHarnessController(cfg)
    try:
        assert ctrl._active_balance_key == "v4_wide_grasp"
        keys = [x["key"] for x in ctrl._balance_catalog]
        assert keys[0] == "v4_wide_grasp"
        assert "v3_quiet" in keys
    finally:
        ctrl.recorder.close()


def test_unified_p32_d32_register_readback_and_stale_eeprom_restore(tmp_path):
    """Stage 0 hardware servo audit: connecting RealHarnessBackend (even in default smooth_2dof_kf mode!)
    must restore any stale P=20/24 EEPROM registers back to unified P=32, D=32, Acc=254 across all 5 arm joints
    and log verified readback registers in session_start, rl_run_start, and /api/state."""
    import json
    import time
    from rl_v2.env_cn2 import ARM_JOINTS
    from rl_v2.harness.backends import RealHarnessBackend
    from rl_v2.harness.retract import REAL_HIGH_MARGIN_READY_Q_DEG
    from rl_v2.vision_net_v3 import VisionV3Prediction

    q_ready = np.array(REAL_HIGH_MARGIN_READY_Q_DEG, dtype=np.float64)
    gray_frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    state_box = {"ball": False}

    class _RegisterTrackingBus:
        is_calibrated = True

        def __init__(self) -> None:
            self._pos = {j: float(q_ready[i]) for i, j in enumerate(ARM_JOINTS)}
            self._pos["gripper"] = 24.0
            # Seed stale soft P=24 / P=20 / D=24 / Acc=80 registers from legacy profile!
            self._regs: dict[tuple[str, str], int] = {}
            for idx, m in enumerate((*ARM_JOINTS, "gripper")):
                self._regs[("Torque_Enable", m)] = 0
                self._regs[("Status", m)] = 0
                self._regs[("Lock", m)] = 1
                self._regs[("P_Coefficient", m)] = 20 if idx in (3, 4) else (16 if idx == 5 else 24)
                self._regs[("D_Coefficient", m)] = 24 if idx in (3, 4) else 32
                self._regs[("I_Coefficient", m)] = 0
                self._regs[("Acceleration", m)] = 80
                self._regs[("Torque_Limit", m)] = 300 if idx == 5 else 1000

        def connect(self) -> None:
            return

        def disconnect(self, disable_torque: bool = False) -> None:
            return

        def read(self, reg: str, motor: str, *, normalize: bool = True, num_retry: int = 0) -> int:
            return int(self._regs.get((reg, motor), 0))

        def write(self, reg: str, motor: str, val: float | int, *, normalize: bool = True, num_retry: int = 0) -> None:
            self._regs[(reg, motor)] = int(val)

        def sync_write(self, reg: str, mapping: dict) -> None:
            if reg == "Goal_Position":
                for k, v in mapping.items():
                    self._pos[k] = float(v)

        def sync_read(self, reg: str, normalize: bool = True) -> dict:
            if reg == "Present_Position":
                return dict(self._pos)
            if reg == "Present_Load":
                return {m: 70 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Current":
                return {m: 20 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Voltage":
                return {m: 51 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Temperature":
                return {m: 30 for m in (*ARM_JOINTS, "gripper")}
            return {}

    class _MockCam:
        def read_latest_status(self, stale_timeout_s: float = 0.55):
            return gray_frame.copy(), time.perf_counter(), 0.01, True

        def close(self) -> None:
            return

    class _StubV3:
        def reset(self) -> None:
            return

        def predict(self, _bgr, is_bgr: bool = True):
            return VisionV3Prediction(
                blade_found=True,
                ball_found=state_box["ball"],
                uv_norm=np.array([0.05, -0.05], dtype=np.float64),
                p_ball=0.96 if state_box["ball"] else 0.01,
                p_blade=0.99,
                blade_center_norm=(0.0, 0.0),
            )

    f_bus = _RegisterTrackingBus()
    l_bus = _RegisterTrackingBus()
    sess_dir = tmp_path / "p32_d32_session"
    cfg = HarnessConfig(
        mode="real",
        dry_run=False,
        prepare_method="teleop",
        mapper_type="poly2",
        session_dir=sess_dir,
        leader_port="/dev/ttyACM_MOCK_LEADER",
        sag_cal_s=0.05,
        arm_consec_frames=2,
        real_arm_consec_frames=2,
        rl_min_blade_consec_frames=2,
    )
    backend = RealHarnessBackend(
        cfg,
        follower_factory=lambda _c: type("_F", (), {"bus": f_bus})(),
        leader_factory=lambda _c: (type("_L", (), {"bus": l_bus})(), "mock leader"),
        cams_factory=lambda _c: {"wrist": _MockCam()},
        enable_twin=False,
    )
    backend.cnn_v3_runner = _StubV3()
    backend.cfg.mapper_type = "cnn_v3"
    backend.start()
    try:
        assert backend.ready_evt.wait(timeout=5.0)
        st = backend.get_snapshot()
        assert st["balance_controller_mode"] == "smooth_2dof_kf"
        regs = st["servo_registers"]
        assert regs["unified_p32_d32"] is True
        assert regs["arm_kp"] == [32, 32, 32, 32, 32]
        assert regs["arm_kd"] == [32, 32, 32, 32, 32]
        assert regs["arm_acc"] == [254, 254, 254, 254, 254]
        assert regs["gripper_kp"] == 16
        assert regs["gripper_torque_limit"] == 300

        # Arm & trigger RL_ACTIVE to confirm rl_run_start also records servo_registers
        assert backend.enqueue_command("teleop", {})["ok"] is True
        time.sleep(0.10)
        assert backend.enqueue_command("complete_prepare", {})["ok"] is True
        assert backend.enqueue_command("start_rl_mode", {})["ok"] is True
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if backend.get_snapshot().get("policy_activation_state") == "ACTIVE":
                break
            time.sleep(0.03)
        state_box["ball"] = True
        deadline_act = time.time() + 3.0
        while time.time() < deadline_act:
            if backend.get_snapshot().get("mode") == "RL_ACTIVE":
                break
            time.sleep(0.03)
        assert backend.get_snapshot()["mode"] == "RL_ACTIVE"
    finally:
        backend.stop()

    evts = [
        json.loads(ln)
        for ln in (sess_dir / "session_events.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    s_evt = next(e for e in evts if e["kind"] == "session_start")
    r_evt = next(e for e in evts if e["kind"] == "rl_run_start")
    assert s_evt["servo_registers"]["unified_p32_d32"] is True
    assert r_evt["servo_registers"]["arm_kp"] == [32, 32, 32, 32, 32]
    assert r_evt["servo_registers"]["arm_kd"] == [32, 32, 32, 32, 32]


def test_stage4_960hz_condim6_contact_thermodynamics_and_cli(tmp_path):
    """Stage 4 Contact Thermodynamics & CLI Gate:
    1. Both scene_cn2_direct_grasp.xml and scene_sim_interactive.xml run at 960 Hz (32 substeps/tick @ 30 Hz)
       with condim=6 rolling friction on paddle_blade & ball_geom, and include <camera name='side'/>.
    2. Across drop heights h = [2, 5, 10, 15, 20] cm, N_contact >= 8 and 0.65 <= e_sim <= 0.82 < 1.0 strictly
       (zero 1.611 super-elastic energy injection!).
    3. Standalone CLI `real2sim/collect_stage4_sysid_and_restitution.py` passes `--help` and `--dry-run --fit-check`."""
    import json
    import os
    import subprocess
    import sys
    import mujoco
    from rl_v2.harness.config import DEFAULT_SCENE_XML, DEFAULT_SIM_SCENE_XML, REPO_ROOT
    from real2sim.collect_stage4_sysid_and_restitution import measure_sim_drop_restitution

    for xml_p in (DEFAULT_SCENE_XML, DEFAULT_SIM_SCENE_XML):
        m = mujoco.MjModel.from_xml_path(str(xml_p))
        assert abs(float(m.opt.timestep) - (1.0 / 960.0)) < 1e-6
        assert int(round((1.0 / 30.0) / float(m.opt.timestep))) == 32
        ball_gid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom"))
        blade_gid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "paddle_blade"))
        side_cid = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "side"))
        assert ball_gid >= 0 and blade_gid >= 0 and side_cid >= 0
        assert int(m.geom_condim[ball_gid]) == 6
        assert int(m.geom_condim[blade_gid]) == 6

    for xml_p in (DEFAULT_SCENE_XML, DEFAULT_SIM_SCENE_XML):
        audit = measure_sim_drop_restitution(xml_p, drop_heights_cm=(2.0, 5.0, 10.0, 15.0, 20.0))
        assert audit["all_pass"] is True
        for row in audit["drops"]:
            assert int(row["contact_steps"]) >= 8
            assert 0.65 <= float(row["e_sim"]) <= 0.82 < 1.0

    cli_path = REPO_ROOT / "real2sim" / "collect_stage4_sysid_and_restitution.py"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    r_help = subprocess.run([sys.executable, str(cli_path), "--help"], capture_output=True, text=True, env=env, timeout=15)
    assert r_help.returncode == 0
    assert "--dry-run" in r_help.stdout and "--execute-hardware" in r_help.stdout

    out_dir = tmp_path / "stage4_dry_run"
    r_dry = subprocess.run(
        [sys.executable, str(cli_path), "--dry-run", "--fit-check", "--out-dir", str(out_dir)],
        capture_output=True,
        text=True,
        env=env,
        timeout=45,
    )
    assert r_dry.returncode == 0, f"Stage 4 dry-run failed: {r_dry.stderr}\n{r_dry.stdout}"
    summary = json.loads((out_dir / "stage4_summary.json").read_text(encoding="utf-8"))
    assert summary["restitution_audit"]["all_pass"] is True
    assert summary["sysid_fit_check"] is not None
    assert int(summary["sysid_fit_check"]["command_delay_steps"]) == 2
