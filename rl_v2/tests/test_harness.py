"""Comprehensive unit & integration tests for rl_v2.harness (FSM, Cartesian IK, Recorder, SimBackend & HTTP API)."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "real2sim") not in sys.path:
    sys.path.insert(0, str(REPO / "real2sim"))

from rl_v2.env_cn2 import ARM_JOINTS, load_nominal_ready_q_rad
from rl_v2.harness.app import build_arg_parser
from rl_v2.harness.backends import BaseHarnessController, RealHarnessBackend, SimHarnessBackend, _BALL_PARK_POS
from rl_v2.harness.capabilities import CapabilityInput, evaluate_capabilities
from rl_v2.harness.cartesian_ik import CartesianLeveler
from rl_v2.harness.config import SIM_REST_Q_DEG, HarnessConfig, resolve_default_weights_dir
from rl_v2.harness.manager import HarnessSessionManager
from rl_v2.harness.preflight import run_real_hardware_preflight, run_sim_preflight
from rl_v2.harness.server import HarnessHTTPServer
from rl_v2.harness.state_machine import BalanceHarnessFSM, HarnessMode, StepInput
from rl_v2.harness.vision_diag import compute_wrist_vision_diag
from vision_white_ball import detect_white_ball_on_blade


def _dummy_input(
    t: float,
    q_deg: np.ndarray,
    ball_vis: bool,
    ball_uv: tuple[float, float] = (0.0, 0.0),
    temp_c: float = 35.0,
    volt_v: float = 5.0,
) -> StepInput:
    return StepInput(
        now_s=t,
        dt_s=1.0 / 30.0,
        q_meas_deg=q_deg.copy(),
        qd_meas_deg_s=np.zeros(5),
        grip_meas_pct=15.0,
        q_cmd_prev_deg=q_deg.copy(),
        ball_uv_norm=np.array(ball_uv, dtype=np.float64),
        ball_visible=ball_vis,
        blade_visible=True,
        voltage_v=np.full(6, volt_v),
        current_ma=np.full(6, 250.0),
        load_pct=np.full(6, 30.0),
        temp_c=np.full(6, temp_c),
        leader_deg=q_deg.copy(),
        leader_grip_pct=15.0,
    )


def test_fsm_teleop_hold_rl_drop_freezes_without_auto_restart():
    """Verify exact workflow: IDLE -> TELEOP -> HOLD -> RL_ARMED -> RL_ACTIVE -> DROP -> HOLD (NO auto-restart!)."""
    cfg = HarnessConfig(sag_cal_s=0.1, arm_consec_frames=5, lost_drop_frames=4, catch_window_s=0.0, max_rl_s=30.0)
    fsm = BalanceHarnessFSM(cfg, policy_fn=lambda obs: np.zeros(5, dtype=np.float32), act_hist=4)
    q0 = np.array([0.0, -64.0, 16.0, 72.0, -85.0])

    assert fsm.mode == HarnessMode.IDLE
    # Cannot start RL directly from IDLE
    ok, _ = fsm.start_rl(q0, now_s=0.0)
    assert not ok

    # Refuses torque-on teleop when Leader differs > 15 deg from Follower
    ok, _ = fsm.enter_teleop(q0, 15.0, leader_deg=q0 + np.array([0.0, 22.0, 0.0, 0.0, 0.0]))
    assert not ok

    # Aligned teleop succeeds -> then lock in HOLD
    ok, _ = fsm.enter_teleop(q0, 15.0, leader_deg=q0 + 2.0)
    assert ok and fsm.mode == HarnessMode.TELEOP
    ok, _ = fsm.enter_hold(q0, 15.0)
    assert ok and fsm.mode == HarnessMode.HOLD

    # Torque-off refused without hand_supported=True
    ok, _ = fsm.request_torque_off(hand_supported=False)
    assert not ok and fsm.torque_enabled

    # Start RL -> RL_ARMED -> calibrate sag (0.1s = 4 ticks) -> 5 consecutive ball frames -> RL_ACTIVE
    ok, _ = fsm.start_rl(q0, now_s=1.0)
    assert ok and fsm.mode == HarnessMode.RL_ARMED
    t = 1.0
    for _ in range(5):
        t += 1.0 / 30.0
        out = fsm.step(_dummy_input(t, q0, ball_vis=False), wall_s=1000.0 + t)
        assert out.mode == HarnessMode.RL_ARMED

    started_id = None
    for k in range(5):
        t += 1.0 / 30.0
        out = fsm.step(_dummy_input(t, q0, ball_vis=True, ball_uv=(0.05, -0.05)), wall_s=1000.0 + t)
        if out.run_started is not None:
            started_id = out.run_started
    assert started_id == 1
    assert fsm.mode == HarnessMode.RL_ACTIVE

    # Run 10 active frames with ball present
    for _ in range(10):
        t += 1.0 / 30.0
        out = fsm.step(_dummy_input(t, q0, ball_vis=True, ball_uv=(0.02, 0.02)), wall_s=1000.0 + t)
        assert out.mode == HarnessMode.RL_ACTIVE

    # Simulate ball drop (4 lost frames) -> must transition IMMEDIATELY to HOLD & emit RunSummary!
    ended = None
    for _ in range(4):
        t += 1.0 / 30.0
        out = fsm.step(_dummy_input(t, q0, ball_vis=False), wall_s=1000.0 + t)
        if out.run_ended is not None:
            ended = out.run_ended
    assert fsm.mode == HarnessMode.HOLD
    assert ended is not None and ended.outcome == "DROP" and ended.run_id == 1

    # CRITICAL REQUIREMENT #3: Even if a new ball appears for 20 frames in HOLD, RL MUST NOT auto-restart!
    for _ in range(20):
        t += 1.0 / 30.0
        out = fsm.step(_dummy_input(t, q0, ball_vis=True, ball_uv=(0.0, 0.0)), wall_s=1000.0 + t)
        assert out.mode == HarnessMode.HOLD and out.run_started is None

    # Hand-supported torque-off succeeds cleanly
    ok, _ = fsm.request_torque_off(hand_supported=True)
    assert ok and fsm.mode == HarnessMode.IDLE and not fsm.torque_enabled


def test_fsm_thermal_stop_freezes_to_hold():
    cfg = HarnessConfig(sag_cal_s=0.01, arm_consec_frames=2, temp_stop_c=58.0)
    fsm = BalanceHarnessFSM(cfg, policy_fn=lambda obs: np.zeros(5, dtype=np.float32))
    q0 = np.array([0.0, -64.0, 16.0, 72.0, -85.0])
    fsm.enter_hold(q0, 15.0)
    fsm.start_rl(q0, now_s=0.0)
    t = 0.05
    for _ in range(3):
        t += 1.0 / 30.0
        fsm.step(_dummy_input(t, q0, ball_vis=True), wall_s=t)
    assert fsm.mode == HarnessMode.RL_ACTIVE
    t += 1.0 / 30.0
    out = fsm.step(_dummy_input(t, q0, ball_vis=True, temp_c=59.0), wall_s=t)
    assert out.mode == HarnessMode.HOLD
    assert out.run_ended is not None and out.run_ended.outcome == "SAFETY_STOP"


def test_cartesian_ik_nudge_and_speed_capped_cosine_ramp():
    lvl = CartesianLeveler()
    q_nom = np.rad2deg(load_nominal_ready_q_rad())
    fk0 = lvl.blade_fk(q_nom)
    assert fk0["total_tilt_deg"] < 1.0

    # Nudge +8 mm upward in Z and +2 deg pitch -> verify FK moves in right direction and respects wrist_flex <= 85 deg
    ok, q1, _ = lvl.solve_nudge(q_nom, dz_m=0.008, dpitch_deg=2.0)
    assert ok
    assert q1[3] <= 85.0 + 1e-4
    fk1 = lvl.blade_fk(q1)
    assert fk1["z_mm"] - fk0["z_mm"] > 4.0
    assert fk1["pitch_deg"] - fk0["pitch_deg"] > 1.0

    # Verify cosine ramp respects max_speed_rad_s <= 0.35 rad/s
    ramp = lvl.cosine_ramp(q_nom, q1, fps=30.0, max_speed_rad_s=0.35)
    assert len(ramp) >= 4
    prev = q_nom
    for pt in ramp:
        step_speed_rad_s = float(np.max(np.abs(np.deg2rad(pt - prev)))) * 30.0
        assert step_speed_rad_s <= 0.42  # small discrete discretization slack
        prev = pt

    # Verify ungrasped gripper_fk & 3-DoF XYZ gripper nudge (non-underground Z in REST/READY)
    gfk0 = lvl.gripper_fk(q_nom)
    assert gfk0["z_mm"] > 150.0
    ok_g, q_g1, _ = lvl.solve_gripper_nudge(q_nom, dz_m=0.008)
    assert ok_g and q_g1[3] <= 85.0 + 1e-4
    gfk1 = lvl.gripper_fk(q_g1)
    assert gfk1["z_mm"] - gfk0["z_mm"] > 5.0


def test_sim_backend_and_http_api_end_to_end():
    """Spin up SimHarnessBackend + HarnessHTTPServer on ephemeral port, execute full drop-to-HOLD run, verify CSV/NPZ/MP4."""
    wdir = resolve_default_weights_dir()
    if not (wdir / "controller_v2.pt").exists():
        pytest.skip("Frozen controller_v2.pt not present")

    with tempfile.TemporaryDirectory() as tmp:
        sess = Path(tmp) / "sim_test"
        cfg = HarnessConfig(
            mode="sim",
            host="127.0.0.1",
            port=0,
            weights_dir=wdir,
            session_dir=sess,
            leader_port="",  # Keep unit test hardware-free even when physical Leader is plugged in
            sim_start_pose="ready",
            sag_cal_s=0.25,
            arm_consec_frames=4,
            lost_drop_frames=5,
            sim_dr_scale=0.0,
        )
        backend = SimHarnessBackend(cfg)
        backend.start()
        srv = HarnessHTTPServer(("127.0.0.1", 0), backend)
        port = srv.server_address[1]
        t_http = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t_http.start()

        def _get(path: str) -> bytes:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3.0) as resp:
                assert resp.status == 200
                return resp.read()

        def _post(path: str, payload: dict) -> dict:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            # Wait until sim loop is live & wrist JPEG rendered
            deadline = time.time() + 6.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if st["mode"] == "HOLD":
                    break
                time.sleep(0.1)
            assert st["mode"] == "HOLD"
            assert b"pingpong-harness" in _get("/")
            assert b":root" in _get("/static/css/studio.css")
            assert b"bootstrap" in _get("/static/js/main.js")
            # Static path traversal must be strictly rejected
            with pytest.raises(urllib.error.HTTPError) as exc_trav:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/static/../config.py", timeout=3.0)
            assert exc_trav.value.code in (403, 404)
            assert len(_get("/snap/wrist")) > 2000
            assert len(_get("/snap/mujoco")) > 2000

            # 1. Cartesian nudge in HOLD & wait until 5 consecutive red-rubber frames unlock can_run_rl
            assert _post("/api/cmd", {"cmd": "cartesian_nudge", "dz_mm": 5.0})["ok"]
            deadline = time.time() + 3.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if st.get("can_run_rl") is True:
                    break
                time.sleep(0.06)
            assert st["can_run_rl"] is True, f"Expected can_run_rl=True, blockers={st.get('rl_blockers')}"
            assert st["fk_frame"] == "blade" and st["blade_fk"] is not None
            assert "vision_diag" in st and st["vision_diag"]["red_mask_pct"] > 5.0

            # 2. Click RUN RL -> RL_ARMED -> wait sag cal -> Drag/drop virtual ball with height_mm -> RL_ACTIVE
            assert _post("/api/cmd", {"cmd": "run_rl"})["ok"]
            time.sleep(0.40)
            assert _post("/api/cmd", {"cmd": "sim_drop_ball", "u_mm": 5.0, "w_mm": -5.0, "height_mm": 12.0})["ok"]

            # Wait for RL_ACTIVE
            deadline = time.time() + 4.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if st["mode"] == "RL_ACTIVE":
                    break
                time.sleep(0.08)
            assert st["mode"] == "RL_ACTIVE", f"Expected RL_ACTIVE, got {st['mode']}"
            assert "sim_ball_gt_uw_mm" in st and len(st["sim_ball_gt_uw_mm"]) == 2
            assert _post("/api/cmd", {"cmd": "sim_nudge_ball", "dv_u_mps": 0.04, "dv_w_mps": -0.03})["ok"]
            assert _post("/api/cmd", {"cmd": "sim_camera_orbit", "d_azimuth": 15.0, "d_elevation": -4.0})["ok"]
            assert _post("/api/cmd", {"cmd": "sim_camera_orbit", "reset": True})["ok"]
            time.sleep(0.4)

            # 3. Remove virtual ball -> must auto-transition IMMEDIATELY to HOLD & record Run #1!
            assert _post("/api/cmd", {"cmd": "sim_remove_ball"})["ok"]
            deadline = time.time() + 4.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                runs = json.loads(_get("/api/runs"))["runs"]
                if st["mode"] == "HOLD" and len(runs) == 1:
                    break
                time.sleep(0.1)
            assert st["mode"] == "HOLD"
            assert len(runs) == 1 and runs[0]["outcome"] == "DROP"

            # Verify note update + CSV + NPZ + MP4 artifacts + Run Replay telemetry & HTTP 206 Range video!
            assert _post("/api/runs/note", {"run_id": 1, "note": "smoke-ok"})["ok"]
            assert b"smoke-ok" in _get("/api/runs/csv")
            assert (sess / "run_001.npz").exists()
            assert (sess / "run_001_wrist.mp4").exists()
            assert (sess / "runs_summary.csv").exists()

            telem = json.loads(_get("/api/runs/1/telemetry"))
            assert telem["run_id"] == 1 and telem["has_wrist_mp4"] is True
            assert len(telem["series"]["t_s"]) > 0
            assert len(telem["series"]["dist_mm"]) == len(telem["series"]["t_s"])
            assert len(telem["series"]["min_voltage_v"]) == len(telem["series"]["t_s"])
            assert len(telem["series"]["elbow_load_pct"]) == len(telem["series"]["t_s"])
            assert len(telem["series"]["max_temp_c"]) == len(telem["series"]["t_s"])

            # Verify full 200 and HTTP 206 Partial Content Range streaming for browser video seeking
            full_mp4 = _get("/api/runs/1/video/wrist")
            assert len(full_mp4) > 500
            req_range = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/runs/1/video/wrist",
                headers={"Range": "bytes=0-255"},
            )
            with urllib.request.urlopen(req_range, timeout=3.0) as resp_r:
                assert resp_r.status == 206
                assert resp_r.headers.get("Accept-Ranges") == "bytes"
                assert resp_r.headers.get("Content-Range", "").startswith("bytes 0-255/")
                chunk = resp_r.read()
                assert len(chunk) == 256 and chunk == full_mp4[:256]

            if shutil.which("ffmpeg"):
                assert runs[0].get("video_codec") == "h264"
                if shutil.which("ffprobe"):
                    codec_out = subprocess.check_output(
                        [
                            "ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=codec_name", "-of", "csv=p=0",
                            str(sess / "run_001_wrist.mp4"),
                        ],
                        text=True,
                    ).strip()
                    assert codec_out == "h264"
        finally:
            srv.shutdown()
            srv.server_close()
            t_http.join(timeout=2.0)
            backend.stop()


def test_fsm_refuses_teleop_from_hold_when_leader_misaligned_or_missing():
    """Verify strict workflow rules:
    1) Coming from HOLD (torque already ON!), TELEOP MUST still be refused when Leader is missing or > 15 deg away.
    2) Cartesian set_hold_target MUST be refused in TELEOP and allowed ONLY in HOLD.
    """
    cfg = HarnessConfig(teleop_max_align_deg=15.0)
    fsm = BalanceHarnessFSM(cfg, policy_fn=lambda obs: np.zeros(5, dtype=np.float32))
    q0 = np.array([0.0, -64.0, 16.0, 72.0, -85.0])

    ok, _ = fsm.enter_hold(q0, 15.0)
    assert ok and fsm.mode == HarnessMode.HOLD and fsm.torque_enabled

    # Leader missing -> refused, stays in HOLD
    ok, msg = fsm.enter_teleop(q0, 15.0, leader_deg=None)
    assert not ok and fsm.mode == HarnessMode.HOLD and "主臂" in msg

    # Leader > 15 deg away EVEN WHILE torque_enabled=True in HOLD -> refused, stays in HOLD!
    ok, msg = fsm.enter_teleop(q0, 15.0, leader_deg=q0 + np.array([0.0, 0.0, 22.0, 0.0, 0.0]))
    assert not ok and fsm.mode == HarnessMode.HOLD and "22.0" in msg and "elbow_flex" in msg

    # Aligned Leader (<= 15 deg) -> TELEOP succeeds
    ok, _ = fsm.enter_teleop(q0, 15.0, leader_deg=q0 + np.array([2.0, -3.0, 4.0, 1.0, -2.0]))
    assert ok and fsm.mode == HarnessMode.TELEOP

    # Cartesian update refused in TELEOP!
    ok, _ = fsm.set_hold_target(q0 + 1.0)
    assert not ok

    # Returning to HOLD re-enables Cartesian target updates
    ok, _ = fsm.enter_hold(q0, 15.0)
    assert ok and fsm.mode == HarnessMode.HOLD
    ok, _ = fsm.set_hold_target(q0 + 1.0)
    assert ok


def test_preflight_and_session_manager_sim_real_switching():
    """Verify default STANDBY startup, SIM/REAL system check gating, and strict disconnect-first switching (zero hardware touched)."""
    wdir = resolve_default_weights_dir()
    if not (wdir / "controller_v2.pt").exists():
        pytest.skip("Frozen controller_v2.pt not present")

    # Verify bare CLI defaults to standby mode!
    assert build_arg_parser().parse_args([]).mode == "standby"

    class _MockRealBackend(BaseHarnessController):
        """Synthetic Real backend that starts straight into HOLD without touching serial buses."""

        def start(self) -> None:
            q0 = np.array([0.0, -64.0, 16.0, 72.0, -85.0])
            self.fsm.enter_hold(q0, 15.0, reason="Mock real connected in HOLD")
            with self._state_lock:
                self._snapshot.update(
                    {
                        "mode": HarnessMode.HOLD.value,
                        "backend": "real",
                        "dry_run": self.cfg.dry_run,
                        "torque_enabled": not self.cfg.dry_run,
                        "can_cartesian": not self.cfg.dry_run,
                        "cartesian_allowed": not self.cfg.dry_run,
                        "leader_connected": True,
                        "leader_aligned": True,
                        "leader_max_diff_deg": 0.0,
                    }
                )
            self.ready_evt.set()

        def stop(self) -> None:
            self._stop_evt.set()
            self.recorder.close()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        # 1. Start in STANDBY with broken real paths -> SIM preflight PASS, REAL preflight SHALL_NOT_PASS
        standby_cfg = HarnessConfig(
            mode="standby",
            weights_dir=wdir,
            session_dir=tmp_p / "sess_standby",
            follower_port=str(tmp_p / "missing_ttyACM0"),
            leader_port=str(tmp_p / "missing_ttyACM1"),
            follower_calibration_dir=tmp_p / "missing_cal_f",
            leader_calibration_dir=tmp_p / "missing_cal_l",
            cameras_json=tmp_p / "missing_cams.json",
            sim_dr_scale=0.0,
        )
        pf_bad = run_real_hardware_preflight(standby_cfg, deep_probe=True)
        assert pf_bad["verdict"] == "SHALL_NOT_PASS" and not pf_bad["can_enter_real"]
        pf_sim = run_sim_preflight(standby_cfg)
        assert pf_sim["verdict"] == "PASS" and pf_sim["can_connect"] is True

        # 2. Synthetic temp nodes + valid calibration JSON + cameras.json -> REAL PASS (zero physical bus access)
        fake_f_port = tmp_p / "fake_follower_tty"
        fake_l_port = tmp_p / "fake_leader_tty"
        fake_w_cam = tmp_p / "fake_wrist_cam"
        fake_f_port.write_text("", encoding="utf-8")
        fake_l_port.write_text("", encoding="utf-8")
        fake_w_cam.write_text("", encoding="utf-8")
        cal_payload = json.dumps({j: {"id": i + 1, "homing_offset": 0} for i, j in enumerate(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"])})
        cal_f_dir = tmp_p / "cal_f"
        cal_l_dir = tmp_p / "cal_l"
        cal_f_dir.mkdir()
        cal_l_dir.mkdir()
        (cal_f_dir / "so101-follower.json").write_text(cal_payload, encoding="utf-8")
        (cal_l_dir / "so101-leader.json").write_text(cal_payload, encoding="utf-8")
        cams_json = tmp_p / "cams.json"
        cams_json.write_text(json.dumps({"wrist": {"index_or_path": str(fake_w_cam)}}), encoding="utf-8")

        good_cfg = HarnessConfig(
            mode="standby",
            weights_dir=wdir,
            session_dir=tmp_p / "sess_good",
            follower_port=str(fake_f_port),
            leader_port=str(fake_l_port),
            follower_calibration_dir=cal_f_dir,
            leader_calibration_dir=cal_l_dir,
            cameras_json=cams_json,
            sim_dr_scale=0.0,
        )
        pf_good = run_real_hardware_preflight(good_cfg, deep_probe=True)
        if any(it["key"] == "lerobot_runtime" and not it["ok"] for it in pf_good["items"]):
            # Inside balance/.venv (without lerobot), mock preflight PASS for SessionManager test
            def _pf_fn(cfg_in, **kw):
                ok = Path(cfg_in.follower_port).exists()
                return {
                    "target": "real",
                    "verdict": "PASS" if ok else "SHALL_NOT_PASS",
                    "can_enter_real": ok,
                    "can_connect": ok,
                    "summary": "mock",
                    "items": [],
                }
        else:
            assert pf_good["verdict"] == "PASS" and pf_good["can_enter_real"]
            _pf_fn = run_real_hardware_preflight

        mgr = HarnessSessionManager(standby_cfg, real_factory=_MockRealBackend, preflight_fn=_pf_fn)
        mgr.start()
        srv = HarnessHTTPServer(("127.0.0.1", 0), mgr)
        port = srv.server_address[1]
        t_http = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t_http.start()

        def _post(path: str, payload: dict) -> tuple[int, dict]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                return err.code, json.loads(err.read().decode("utf-8"))

        def _get(path: str) -> dict:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3.0) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            # 1. Starts in STANDBY: all control buttons & /api/cmd strictly locked (HTTP 400),
            #    and Select Mode serves crisp pre-rendered studio preview thumbnails!
            st0 = _get("/api/state")
            assert st0["backend"] == "standby" and st0["mode"] == "STANDBY"
            assert st0["connected"] is False and st0["can_select_mode"] is True and st0["can_disconnect"] is False
            assert not st0["can_teleop"] and not st0["can_cartesian"] and not st0["can_level"] and not st0["can_run_rl"]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/snap/mujoco", timeout=3.0) as r_m:
                mb = r_m.read()
                m_thumb = cv2.imdecode(np.frombuffer(mb, np.uint8), cv2.IMREAD_COLOR)
                assert len(mb) > 15000 and m_thumb is not None and m_thumb.shape[:2] == (720, 960)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/snap/wrist", timeout=3.0) as r_w:
                wb = r_w.read()
                w_thumb = cv2.imdecode(np.frombuffer(wb, np.uint8), cv2.IMREAD_COLOR)
                assert len(wb) > 15000 and w_thumb is not None and w_thumb.shape[:2] == (480, 640)
            code, res = _post("/api/cmd", {"cmd": "hold"})
            assert code == 400 and not res["ok"] and "待机" in res["msg"]
            code, res = _post("/api/cmd", {"cmd": "run_rl"})
            assert code == 400 and not res["ok"]

            # 2. Run SIM system check -> PASS -> Connect SIM!
            code, pf_res = _post("/api/preflight", {"target": "sim", "deep_probe": True})
            assert code == 200 and pf_res["verdict"] == "PASS" and pf_res["can_connect"] is True
            code, res = _post("/api/connect", {"mode": "sim"})
            assert code == 200 and res["ok"]

            st = _get("/api/state")
            assert st["backend"] == "sim" and st["connected"] is True and st["mode"] == "HOLD"
            assert st["can_select_mode"] is False and st["can_disconnect"] is True and st["cartesian_allowed"] is True
            assert st["can_prepare"] is True and st["prepare_started"] is False and st["can_complete_prepare"] is False

            # 3. Verify smooth soft-catchup TELEOP (no 15 deg refusal deadlock) & HOLD-only Cartesian gates inside SIM
            assert _post("/api/cmd", {"cmd": "sim_offset_leader", "offset_deg": 24.0})[1]["ok"]
            code, res = _post("/api/cmd", {"cmd": "teleop"})
            assert code == 200 and res["ok"]
            st_tel = _get("/api/state")
            assert st_tel["mode"] == "TELEOP" and st_tel["prepare_started"] is True
            assert st_tel["cartesian_allowed"] is False
            code, res = _post("/api/cmd", {"cmd": "cartesian_nudge", "dz_mm": 5.0})
            assert code == 400 and not res["ok"]
            assert _post("/api/cmd", {"cmd": "hold"})[1]["ok"]
            assert _get("/api/state")["cartesian_allowed"] is True

            # 4. Direct SIM -> REAL switch while connected MUST BE REFUSED (even with valid config!)
            valid_real_cfg = {
                "follower_port": str(fake_f_port),
                "leader_port": str(fake_l_port),
                "follower_calibration_dir": str(cal_f_dir),
                "leader_calibration_dir": str(cal_l_dir),
                "cameras_json": str(cams_json),
            }
            code, res = _post("/api/connect", {"mode": "real", "config": valid_real_cfg})
            assert code == 400 and not res["ok"] and "断开" in res["msg"]
            assert _get("/api/state")["backend"] == "sim"

            # 5. Explicitly disconnect SIM -> back to STANDBY!
            code, res = _post("/api/disconnect", {})
            assert code == 200 and res["ok"]
            st_sb = _get("/api/state")
            assert st_sb["backend"] == "standby" and st_sb["connected"] is False and st_sb["can_select_mode"] is True

            # 6. In STANDBY, broken REAL paths fail preflight -> stays in STANDBY!
            code, res = _post("/api/connect", {"mode": "real", "config": {"follower_port": str(tmp_p / "missing_ttyACM0")}})
            assert code == 400 and not res["ok"]
            assert _get("/api/state")["backend"] == "standby"

            # 7. Valid REAL paths pass preflight -> connect REAL directly into HOLD!
            code, res = _post("/api/connect", {"mode": "real", "config": valid_real_cfg})
            assert code == 200 and res["ok"]
            st_real = _get("/api/state")
            assert st_real["backend"] == "real" and st_real["connected"] is True and st_real["mode"] == "HOLD"
            assert st_real["can_select_mode"] is False and st_real["can_disconnect"] is True

            # 8. Direct REAL -> SIM while connected MUST BE REFUSED!
            code, res = _post("/api/connect", {"mode": "sim"})
            assert code == 400 and not res["ok"] and "断开" in res["msg"]
            assert _get("/api/state")["backend"] == "real"

            # 9. Disconnect REAL -> STANDBY -> Connect SIM cleanly!
            code, res = _post("/api/disconnect", {})
            assert code == 200 and res["ok"]
            assert _get("/api/state")["backend"] == "standby"
            code, res = _post("/api/connect", {"mode": "sim"})
            assert code == 200 and res["ok"]
            assert _get("/api/state")["backend"] == "sim" and _get("/api/state")["mode"] == "HOLD"
        finally:
            srv.shutdown()
            srv.server_close()
            t_http.join(timeout=2.0)
            mgr.stop()


def test_sim_rest_startup_and_leader_paddle_grasp_flow():
    """Verify default Sim REST startup, HD 640x480 + 960x720 streams, Leader TELEOP grasping free paddle, RL balance, and release."""
    wdir = resolve_default_weights_dir()
    if not (wdir / "controller_v2.pt").exists():
        pytest.skip("Frozen controller_v2.pt not present")

    with tempfile.TemporaryDirectory() as tmp:
        cfg = HarnessConfig(
            mode="sim",
            host="127.0.0.1",
            port=0,
            weights_dir=wdir,
            session_dir=Path(tmp) / "sim_grasp_test",
            leader_port="",  # Keep unit test hardware-free
            sag_cal_s=0.20,
            arm_consec_frames=4,
            lost_drop_frames=5,
            sim_dr_scale=0.0,
        )
        assert cfg.sim_start_pose == "rest"
        backend = SimHarnessBackend(cfg)
        backend.start()
        srv = HarnessHTTPServer(("127.0.0.1", 0), backend)
        port = srv.server_address[1]
        t_http = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t_http.start()

        def _get(path: str) -> bytes:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3.0) as resp:
                assert resp.status == 200
                return resp.read()

        def _post(path: str, payload: dict) -> dict:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                return json.loads(resp.read().decode("utf-8"))

        def _post_status(path: str, payload: dict) -> tuple[int, dict]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                return err.code, json.loads(err.read().decode("utf-8"))

        try:
            deadline = time.time() + 6.0
            st = {}
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if st["mode"] == "HOLD":
                    break
                time.sleep(0.08)

            # 1. Default startup is calibrated REST pose: ungrasped gripper FK (NOT underground fake blade!),
            #    and strict backend HTTP 400 gating on RUN RL, level_paddle, tilt nudge, and sim_drop_ball!
            assert st["mode"] == "HOLD"
            assert st["sim_paddle_grasped"] is False
            assert st["fk_frame"] == "gripper"
            assert st["blade_fk"] is None
            assert float(st["gripper_fk"]["z_mm"]) >= 0.0
            assert st["can_cartesian"] is True
            assert st["can_level"] is False and len(st["level_blockers"]) >= 1
            assert st["can_run_rl"] is False and len(st["rl_blockers"]) >= 1
            assert float(st["sim_handle_dist_mm"]) > 50.0
            q_init = np.array(st["q_deg"], dtype=np.float64)
            assert float(np.max(np.abs(q_init - np.array(SIM_REST_Q_DEG)))) < 6.0

            code, res = _post_status("/api/cmd", {"cmd": "run_rl"})
            assert code == 400 and not res["ok"] and "持拍" in res["msg"]
            code, res = _post_status("/api/cmd", {"cmd": "level_paddle"})
            assert code == 400 and not res["ok"] and "未持拍" in res["msg"]
            code, res = _post_status("/api/cmd", {"cmd": "cartesian_nudge", "dpitch_deg": 1.0})
            assert code == 400 and not res["ok"]
            code, res = _post_status("/api/cmd", {"cmd": "sim_drop_ball", "u_mm": 0.0, "w_mm": 0.0})
            assert code == 400 and not res["ok"]
            # XYZ nudge on ungrasped gripperframe still works cleanly in HOLD
            code, res = _post_status("/api/cmd", {"cmd": "cartesian_nudge", "dz_mm": 5.0})
            assert code == 200 and res["ok"]
            assert _post("/api/cmd", {"cmd": "sim_reset_rest"})["ok"]

            # 2. Verify HD viewport resolutions (640x480 wrist + 960x720 3D Twin)
            time.sleep(0.15)
            w_img = cv2.imdecode(np.frombuffer(_get("/snap/wrist"), np.uint8), cv2.IMREAD_COLOR)
            m_img = cv2.imdecode(np.frombuffer(_get("/snap/mujoco"), np.uint8), cv2.IMREAD_COLOR)
            assert w_img is not None and w_img.shape[:2] == (480, 640)
            assert m_img is not None and m_img.shape[:2] == (720, 960)

            # 3a. Approach with REVERSED wrist_roll (+85 deg) & close jaw -> MUST REFUSE weld (no silent 180 flip!)
            assert _post("/api/cmd", {"cmd": "teleop"})["ok"]
            q_pick_rev = [2.0, -29.5, 45.9, 45.6, +85.0]
            assert _post("/api/cmd", {"cmd": "sim_teleop_pose", "q_deg": q_pick_rev, "grip_pct": 70.0})["ok"]
            deadline = time.time() + 6.0
            while time.time() < deadline:
                st_rev = json.loads(_get("/api/state"))
                if float(np.max(np.abs(np.array(st_rev["q_deg"], dtype=np.float64) - np.array(q_pick_rev)))) < 4.0:
                    break
                time.sleep(0.08)
            assert _post("/api/cmd", {"cmd": "sim_teleop_pose", "q_deg": q_pick_rev, "grip_pct": 12.0})["ok"]
            deadline = time.time() + 4.0
            while time.time() < deadline:
                st_rev = json.loads(_get("/api/state"))
                assert st_rev["sim_paddle_grasped"] is False
                if st_rev["sim_grasp_state"]["status"] == "reversed":
                    break
                time.sleep(0.08)
            assert st_rev["sim_paddle_grasped"] is False
            assert st_rev["sim_grasp_state"]["status"] == "reversed"
            assert "反" in st_rev["sim_grasp_state"]["hint_zh"]

            # 3b. Rotate to valid wrist_roll (-85 deg), open then close jaw -> smooth physical grasp!
            q_pick = [2.0, -29.5, 45.9, 45.6, -85.0]
            assert _post("/api/cmd", {"cmd": "sim_teleop_pose", "q_deg": q_pick, "grip_pct": 70.0})["ok"]
            deadline = time.time() + 6.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if float(np.max(np.abs(np.array(st["q_deg"], dtype=np.float64) - np.array(q_pick)))) < 4.0:
                    break
                time.sleep(0.08)
            assert _post("/api/cmd", {"cmd": "sim_teleop_pose", "q_deg": q_pick, "grip_pct": 12.0})["ok"]

            deadline = time.time() + 8.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if st["sim_paddle_grasped"]:
                    break
                time.sleep(0.08)
            assert st["sim_paddle_grasped"] is True, f"Paddle not grasped (dist={st.get('sim_handle_dist_mm')} mm)"

            # 4. Lift grasped paddle to Ready, lock HOLD, level, wait for 5-frame red-rubber lock -> RUN RL -> RL_ACTIVE!
            q_rdy = np.rad2deg(load_nominal_ready_q_rad()).tolist()
            assert _post("/api/cmd", {"cmd": "sim_teleop_pose", "q_deg": q_rdy, "grip_pct": 12.0})["ok"]
            deadline = time.time() + 8.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if float(np.max(np.abs(np.array(st["q_deg"], dtype=np.float64) - np.array(q_rdy)))) < 4.0:
                    break
                time.sleep(0.08)
            assert _post("/api/cmd", {"cmd": "hold"})["ok"]
            assert _post("/api/cmd", {"cmd": "level_paddle"})["ok"]
            deadline = time.time() + 10.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if st.get("can_run_rl") is True:
                    break
                time.sleep(0.08)
            assert st["can_run_rl"] is True, f"can_run_rl still blocked: {st.get('rl_blockers')}"
            assert _post("/api/cmd", {"cmd": "run_rl"})["ok"]
            deadline = time.time() + 8.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if st["mode"] == "RL_ARMED":
                    break
                time.sleep(0.08)
            assert _post("/api/cmd", {"cmd": "sim_drop_ball", "u_mm": 0.0, "w_mm": 0.0, "height_mm": 8.0})["ok"]

            deadline = time.time() + 8.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if st["mode"] == "RL_ACTIVE":
                    break
                time.sleep(0.08)
            assert st["mode"] == "RL_ACTIVE", f"Expected RL_ACTIVE after manual grasp & drop, got {st['mode']}"

            # 5. In RL Mode, pose adjustments (TELEOP / Cartesian) are strictly locked (HTTP 400);
            #    exiting via Stop & Finish -> Return to REST smoothly places paddle on desk and retracts!
            code_tel, res_tel = _post_status("/api/cmd", {"cmd": "teleop"})
            assert code_tel == 400 and not res_tel["ok"]
            code_cart, res_cart = _post_status("/api/cmd", {"cmd": "cartesian_nudge", "dz_mm": 5.0})
            assert code_cart == 400 and not res_cart["ok"]

            assert _post("/api/cmd", {"cmd": "return_to_rest"})["ok"]
            deadline = time.time() + 180.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if (not st["retract_state"]["active"]) and (not st["sim_paddle_grasped"]) and st["workflow_stage"] == "prepare":
                    break
                time.sleep(0.10)
            assert st["retract_state"]["active"] is False, (
                f"retract still active after timeout: {st['retract_state']} mode={st['mode']} q={st['q_deg']}"
            )
            assert st["sim_paddle_grasped"] is False
            assert st["workflow_stage"] == "prepare" and st["mode"] == "HOLD"
            q_end = np.array(st["q_deg"], dtype=np.float64)
            assert float(np.max(np.abs(q_end - np.array(SIM_REST_Q_DEG)))) < 8.0
        finally:
            srv.shutdown()
            srv.server_close()
            t_http.join(timeout=2.0)
            backend.stop()


def test_capability_gating_single_source_of_truth():
    """Verify every P0-1 & P0-2 rule in `evaluate_capabilities()` for both SIM and REAL backends."""
    cfg = HarnessConfig()
    good_fk = {"x_mm": 325.0, "y_mm": 0.0, "z_mm": 240.0, "pitch_deg": 1.0, "roll_deg": -0.5, "total_tilt_deg": 1.2}

    # Baseline PASS in REAL
    base = CapabilityInput(
        backend="real",
        mode=HarnessMode.HOLD,
        torque_enabled=True,
        dry_run=False,
        leader_connected=True,
        leader_aligned=True,
        leader_max_diff_deg=3.0,
        gripper_locked=True,
        grip_pct=18.0,
        blade_visible=True,
        blade_visible_consec=5,
        wrist_cam_ok=True,
        blade_fk=good_fk,
        wrist_flex_deg=72.0,
        min_voltage_v=4.9,
        max_temp_c=38.0,
    )
    rep = evaluate_capabilities(base, cfg)
    assert rep.can_run_rl and rep.can_level and rep.can_cartesian and rep.can_teleop
    assert rep.paddle_grasped and len(rep.rl_blockers) == 0 and len(rep.rl_readiness_checks) == 5

    # 1. Dry-run blocks everything
    r = evaluate_capabilities(CapabilityInput(**{**base.__dict__, "dry_run": True}), cfg)
    assert not r.can_run_rl and not r.can_teleop and not r.can_cartesian and not r.can_level

    # 2. Ungrasped in REAL (grip > 45% and not locked) blocks RL & level, keeps XYZ cartesian
    r = evaluate_capabilities(CapabilityInput(**{**base.__dict__, "gripper_locked": False, "grip_pct": 65.0}), cfg)
    assert not r.can_run_rl and not r.can_level and r.can_cartesian

    # 3. Blade visible < 5 consecutive frames blocks RL & Real level
    r = evaluate_capabilities(CapabilityInput(**{**base.__dict__, "blade_visible_consec": 4}), cfg)
    assert not r.can_run_rl and any("4/5" in b for b in r.rl_blockers)

    # 4. Tilt > 15 deg blocks RL
    tilted_fk = {**good_fk, "total_tilt_deg": 16.5}
    r = evaluate_capabilities(CapabilityInput(**{**base.__dict__, "blade_fk": tilted_fk}), cfg)
    assert not r.can_run_rl and any("倾角" in b for b in r.rl_blockers)

    # 5. Height < 120 mm blocks RL
    low_fk = {**good_fk, "z_mm": 105.0}
    r = evaluate_capabilities(CapabilityInput(**{**base.__dict__, "blade_fk": low_fk}), cfg)
    assert not r.can_run_rl and any("高度" in b for b in r.rl_blockers)

    # 6. wrist_flex > 85 deg blocks RL
    r = evaluate_capabilities(CapabilityInput(**{**base.__dict__, "wrist_flex_deg": 87.0}), cfg)
    assert not r.can_run_rl and any("wrist_flex" in b for b in r.rl_blockers)

    # 7. Low 5V voltage <= 4.4V blocks RL
    r = evaluate_capabilities(CapabilityInput(**{**base.__dict__, "min_voltage_v": 4.4}), cfg)
    assert not r.can_run_rl and any("电压" in b for b in r.rl_blockers)

    # 8. High temp >= 55C blocks RL
    r = evaluate_capabilities(CapabilityInput(**{**base.__dict__, "max_temp_c": 55.0}), cfg)
    assert not r.can_run_rl and any("温度" in b for b in r.rl_blockers)

    # 9. Hardware fault blocks everything
    r = evaluate_capabilities(CapabilityInput(**{**base.__dict__, "hw_fault": True, "hw_fault_msg": "USB断连"}), cfg)
    assert not r.can_run_rl and not r.can_teleop and not r.can_cartesian and not r.can_level


def test_ball_park_out_of_3d_camera_fov():
    """Verify parked ball sits strictly outside the default 3D Studio camera frustum."""
    lookat = np.array([0.21, 0.0, 0.13])
    az, el, dist = math.radians(132.0), math.radians(-24.0), 0.62
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    cam_pos = lookat - dist * fwd
    v = _BALL_PARK_POS - cam_pos
    depth = float(v @ fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    cam_up = np.cross(right, fwd)
    in_fov = (
        depth > 0.02
        and abs(float(v @ right) / depth) < 0.56
        and abs(float(v @ cam_up) / depth) < 0.42
    )
    assert not in_fov, f"_BALL_PARK_POS={_BALL_PARK_POS} unexpectedly inside 3D FOV!"


def test_vision_diagnostics_exposure_and_hsv():
    """Verify real-time wrist vision diagnostics detect red mask %, white ball HSV, overexposure, and underexposure."""
    # 1. Clean synthetic red blade + white ball on neutral dark background
    img = np.full((480, 640, 3), (40, 42, 48), dtype=np.uint8)
    cv2.ellipse(img, (320, 210), (190, 115), 0, 0, 360, (25, 25, 220), -1)  # BGR bright red
    cv2.circle(img, (320, 200), 28, (242, 244, 246), -1)  # BGR white ball
    det = detect_white_ball_on_blade(img)
    assert det.blade_found and det.ball_found
    vd = compute_wrist_vision_diag(img, det, blade_visible_consec=7)
    assert vd["red_mask_pct"] > 10.0
    assert vd["ball_radius_px"] > 15.0
    assert vd["ball_hsv_mean"] is not None and vd["ball_hsv_mean"][2] > 200.0
    assert vd["exposure_status"] == "ok"

    # 2. Severely overexposed frame -> triggers overexposed alert
    bright = np.full((480, 640, 3), (255, 255, 255), dtype=np.uint8)
    det_b = detect_white_ball_on_blade(bright)
    vd_b = compute_wrist_vision_diag(bright, det_b, blade_visible_consec=0)
    assert vd_b["exposure_status"] == "overexposed" and vd_b["overexposed_pct"] > 90.0

    # 3. Very dark frame -> triggers underexposed alert
    dark = np.full((480, 640, 3), (12, 12, 12), dtype=np.uint8)
    det_d = detect_white_ball_on_blade(dark)
    vd_d = compute_wrist_vision_diag(dark, det_d, blade_visible_consec=0)
    assert vd_d["exposure_status"] == "underexposed"


def test_real_backend_usb_hot_unplug_and_cam_stall_resilience():
    """Verify RealHarnessBackend handles wrist camera USB unplug and follower serial unplug safely without deadlocking."""
    wdir = resolve_default_weights_dir()
    if not (wdir / "controller_v2.pt").exists():
        pytest.skip("Frozen controller_v2.pt not present")

    q_ready = np.rad2deg(load_nominal_ready_q_rad())
    red_frame = np.full((480, 640, 3), (45, 48, 52), dtype=np.uint8)
    cv2.ellipse(red_frame, (320, 210), (190, 115), 0, 0, 360, (25, 25, 220), -1)

    class _MockBus:
        def __init__(self) -> None:
            self.is_calibrated = True
            self.fail_reads = False
            self.disconnected = False
            self._pos = {j: float(q_ready[i]) for i, j in enumerate(ARM_JOINTS)}
            self._pos["gripper"] = 18.0

        def connect(self) -> None:
            return

        def disconnect(self, disable_torque: bool = False) -> None:
            self.disconnected = True

        def enable_torque(self) -> None:
            return

        def disable_torque(self) -> None:
            return

        def torque_disabled(self):
            bus = self

            class _Ctx:
                def __enter__(self_inner):
                    bus.disable_torque()
                    return None

                def __exit__(self_inner, *a):
                    bus.enable_torque()
                    return False

            return _Ctx()

        def write(self, reg: str, motor: str, val: float | int, *, normalize: bool = True, num_retry: int = 0) -> None:
            return

        def sync_write(self, reg: str, mapping: dict) -> None:
            if self.fail_reads:
                raise OSError("Mock USB follower unplugged during write")

        def sync_read(self, reg: str, normalize: bool = True) -> dict:
            if self.fail_reads:
                raise OSError("Mock USB follower unplugged during read")
            if reg == "Present_Position":
                return dict(self._pos)
            if reg == "Present_Load":
                return {m: 150 for m in (*ARM_JOINTS, "gripper")}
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
        def __init__(self) -> None:
            self.stalled = False
            self.closed = False

        def read_latest_status(self, stale_timeout_s: float = 0.55):
            if self.stalled:
                return None, 0.0, 1.25, False
            return red_frame.copy(), time.perf_counter(), 0.01, True

        def close(self) -> None:
            self.closed = True

    mock_follower = _MockFollower()
    mock_cam = _MockCam()

    with tempfile.TemporaryDirectory() as tmp:
        cfg = HarnessConfig(
            mode="real",
            dry_run=False,
            weights_dir=wdir,
            session_dir=Path(tmp) / "real_fault_test",
            leader_port="",
            sag_cal_s=0.15,
            arm_consec_frames=4,
        )
        backend = RealHarnessBackend(
            cfg,
            follower_factory=lambda _c: mock_follower,
            leader_factory=lambda _c: (None, "mock no leader"),
            cams_factory=lambda _c: {"wrist": mock_cam},
            enable_twin=False,
        )
        backend.start()
        try:
            assert backend.ready_evt.wait(timeout=5.0)
            assert backend.startup_error is None
            # v0.4.0: REAL connect stays strictly unpowered (Torque OFF) until explicit power-on passes gate!
            assert backend.get_snapshot()["torque_enabled"] is False
            res_hold = backend.enqueue_command("hold", {})
            assert res_hold["ok"] is True

            # Wait until 5 consecutive red-rubber frames unlock can_run_rl
            deadline = time.time() + 3.0
            st = {}
            while time.time() < deadline:
                st = backend.get_snapshot()
                if st.get("can_run_rl") is True:
                    break
                time.sleep(0.05)
            assert st["can_run_rl"] is True and st["paddle_grasped"] is True and st["fk_frame"] == "blade"

            # Enter RL_ARMED, then stall wrist camera -> must immediately fall back to HOLD!
            assert backend.enqueue_command("run_rl")["ok"]
            time.sleep(0.1)
            assert backend.get_snapshot()["mode"] == "RL_ARMED"
            mock_cam.stalled = True
            deadline = time.time() + 2.0
            while time.time() < deadline:
                st = backend.get_snapshot()
                if st["mode"] == "HOLD" and st["hw_health"]["wrist_cam_ok"] is False:
                    break
                time.sleep(0.05)
            assert st["mode"] == "HOLD"
            assert st["hw_health"]["wrist_cam_ok"] is False
            assert st["can_run_rl"] is False

            # Now simulate follower USB cable unplug -> must enter hw_fault cleanly without deadlocking enqueue_command!
            mock_follower.bus.fail_reads = True
            deadline = time.time() + 2.0
            while time.time() < deadline:
                st = backend.get_snapshot()
                if st["hw_health"]["hw_fault"] is True:
                    break
                time.sleep(0.05)
            assert st["hw_health"]["hw_fault"] is True
            assert st["can_run_rl"] is False and st["can_cartesian"] is False and st["can_teleop"] is False
            # Commands must return immediately with ok=False (NOT time out waiting on dead thread!)
            res_fault = backend.enqueue_command("hold")
            assert res_fault["ok"] is False and "串口" in res_fault["msg"]
        finally:
            backend.stop()
            assert mock_cam.closed is True


def test_weights_resolution_and_manifest_integrity(monkeypatch) -> None:
    """Bundled rl_v2/weights passes SHA-256 MANIFEST verification and respects SO101_WEIGHTS_DIR."""
    from rl_v2.weights_cli import DEFAULT_WEIGHTS_DIR, verify_weights_dir

    monkeypatch.delenv("SO101_WEIGHTS_DIR", raising=False)
    resolved = resolve_default_weights_dir()
    assert resolved == DEFAULT_WEIGHTS_DIR
    ok, errs = verify_weights_dir(resolved)
    assert ok is True, f"Bundled weights verification failed: {errs}"

    with tempfile.TemporaryDirectory() as tmp:
        custom = Path(tmp) / "custom_weights"
        custom.mkdir()
        monkeypatch.setenv("SO101_WEIGHTS_DIR", str(custom))
        assert resolve_default_weights_dir() == custom
        ok_bad, errs_bad = verify_weights_dir(custom)
        assert ok_bad is False and errs_bad


def test_cross_platform_preflight_without_unix_modules(monkeypatch) -> None:
    """Simulated Windows environment (fcntl=None, termios=None) imports cleanly and passes SIM preflight."""
    from rl_v2.harness import preflight as pf

    monkeypatch.setattr(pf, "fcntl", None)
    monkeypatch.setattr(pf, "termios", None)

    assert pf._query_v4l2_capture_capable("/dev/video0") is True
    rep = pf.run_sim_preflight(HarnessConfig(leader_port=""))
    assert rep["verdict"] == "PASS"
    assert rep["can_connect"] is True

    # Simulate probe on a character-like stat failing gracefully when termios is unavailable
    with tempfile.TemporaryDirectory() as tmp:
        fake_dev = Path(tmp) / "COM3"
        fake_dev.write_text("synthetic", encoding="utf-8")
        res = pf.probe_so101_servo_bus(str(fake_dev))
        assert res["ok"] is True


def test_sim_camera_presets_and_i18n_static_assets() -> None:
    """SIM backend supports sim_camera_preset and HTTP server serves i18n.js & UI v2 assets cleanly."""
    from rl_v2.harness.backends import SimHarnessBackend
    from rl_v2.harness.server import HarnessHTTPServer

    wdir = resolve_default_weights_dir()
    with tempfile.TemporaryDirectory() as tmp:
        cfg = HarnessConfig(
            mode="sim",
            weights_dir=wdir,
            session_dir=Path(tmp) / "ui_v2_test",
            leader_port="",
            sim_start_pose="rest",
        )
        backend = SimHarnessBackend(cfg)
        backend.start()
        srv = HarnessHTTPServer(("127.0.0.1", 0), backend)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        try:
            assert backend.ready_evt.wait(timeout=5.0)
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(f"{base}/static/js/i18n.js", timeout=3.0) as r:
                assert r.status == 200
                js_txt = r.read().decode("utf-8")
                assert "toggleLang" in js_txt and "applyStaticTranslations" in js_txt

            with urllib.request.urlopen(f"{base}/", timeout=3.0) as r:
                html = r.read().decode("utf-8")
                assert (
                    "camPresetBar" in html
                    and "workflowRail" in html
                    and "helpModal" in html
                    and "motorDashCard" in html
                    and "btnStartTeleop" in html
                    and "btnPrepareComplete" in html
                    and "btnStartRlMode" in html
                    and "btnCancelRlMode" in html
                    and "btnEstopFooter" in html
                    and "btnStopEndFooter" in html
                )

            for preset in ("top", "side", "front", "default"):
                req = urllib.request.Request(
                    f"{base}/api/cmd",
                    data=json.dumps({"cmd": "sim_camera_preset", "preset": preset}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.0) as r:
                    res = json.loads(r.read().decode("utf-8"))
                    assert res["ok"] is True and preset in res["msg"]
        finally:
            srv.shutdown()
            srv.server_close()
            backend.stop()


def test_launcher_python_discovery_priority() -> None:
    """Universal Python launcher resolves HARNESS_PYTHON -> VIRTUAL_ENV -> CONDA_PREFIX -> repo .venv."""
    import importlib.util

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "launch_balance_harness.py"
    spec = importlib.util.spec_from_file_location("launch_balance_harness", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "repo"
        (root / ".venv" / "bin").mkdir(parents=True)
        repo_py = root / ".venv" / "bin" / "python"
        repo_py.write_text("#!/bin/sh\n", encoding="utf-8")

        venv_dir = Path(tmp) / "active_venv"
        (venv_dir / "bin").mkdir(parents=True)
        venv_py = venv_dir / "bin" / "python"
        venv_py.write_text("#!/bin/sh\n", encoding="utf-8")

        explicit_py = Path(tmp) / "explicit_python"
        explicit_py.write_text("#!/bin/sh\n", encoding="utf-8")

        assert mod.discover_python_executable(root, env={"HARNESS_PYTHON": str(explicit_py), "VIRTUAL_ENV": str(venv_dir)}) == str(explicit_py)
        assert mod.discover_python_executable(root, env={"VIRTUAL_ENV": str(venv_dir)}) == str(venv_py)
        assert mod.discover_python_executable(root, env={}) == str(repo_py)
        # Non-Linux platforms must leave MUJOCO_GL unset unless explicitly passed
        assert mod.detect_mujoco_gl(str(repo_py), platform="darwin", env={}) is None
        assert mod.detect_mujoco_gl(str(repo_py), platform="win32", env={}) is None
        assert mod.detect_mujoco_gl(str(repo_py), platform="darwin", env={"MUJOCO_GL": "glfw"}) == "glfw"


def test_sim_skybox_high_angle_white_ball_detection() -> None:
    """Bug #3 regression guard: dark slate skybox eliminates white-ball/sky fusion even at elevated/tilted angles."""
    from rl_v2.harness.backends import _InteractiveSimWorld

    cfg = HarnessConfig(mode="sim")
    world = _InteractiveSimWorld(cfg.sim_scene_xml, cfg.cn2_config, seed=42)
    try:
        world.reset_to_ready_grasped()
        # Replicate elevated forward-tilted user pose where sky fills upper wrist viewport behind the ball
        q_high = np.array([-8.0, -32.0, 26.0, 22.0, -85.0], dtype=np.float64)
        world.snap_arm_to_deg(q_high, 12.0)
        world.spawn_ball_on_blade(u_mm=0.0, w_mm=20.0, height_mm=4.0, speed_mps=0.0)
        bgr = world.render_wrist_bgr()
        det = detect_white_ball_on_blade(bgr)
        assert det.blade_found is True, "Red blade not detected at elevated angle"
        assert det.ball_found is True, f"White ball fused with skybox! (score={det.ball_score})"
        assert det.ball_score >= 0.35
    finally:
        world.close()


def test_manual_prepare_complete_and_two_button_rl_return_to_pose() -> None:
    """Verify Phase 4 flow:
    1) Prepare Mode NEVER auto-jumps to RL; requires Start Teleop -> manual Prepare Complete;
    2) Prepare Complete locks `q_prepare_deg` and enters RL Mode stationary (`paused`, ignores balls);
    3) `start_rl_mode` enables RL -> ball triggers `RL_ACTIVE` -> ball removal archives Run #1,
       smoothly returns arm back to `q_prepare_deg`, and auto-rearms `RL_ARMED` for Run #2;
    4) `cancel_rl_mode` freezes back to `paused` (`HOLD`) and ignores subsequent balls.
    """
    wdir = resolve_default_weights_dir()
    if not (wdir / "controller_v2.pt").exists():
        pytest.skip("Frozen controller_v2.pt not present")

    with tempfile.TemporaryDirectory() as tmp:
        cfg = HarnessConfig(
            mode="sim",
            weights_dir=wdir,
            session_dir=Path(tmp) / "phase4_rl_test",
            leader_port="",
            sim_start_pose="rest",
            sag_cal_s=0.15,
            arm_consec_frames=3,
            lost_drop_frames=4,
            rl_auto_rearm_cooldown_s=0.30,
            sim_dr_scale=0.0,
        )
        backend = SimHarnessBackend(cfg)
        backend.start()
        try:
            assert backend.ready_evt.wait(timeout=6.0)
            st = backend.get_snapshot()
            assert st["workflow_stage"] == "prepare"
            assert st["can_prepare"] is True
            assert st["prepare_started"] is False
            assert st["can_complete_prepare"] is False

            # Prepare Complete MUST be refused before Start Teleop!
            assert backend.enqueue_command("complete_prepare")["ok"] is False

            # Start Teleop + position paddle -> wait 0.9s and confirm NO auto-jump to RL!
            assert backend.enqueue_command("teleop")["ok"]
            assert backend.enqueue_command("sim_quick_grasp_ready")["ok"]
            deadline = time.time() + 3.0
            while time.time() < deadline:
                st = backend.get_snapshot()
                if st["can_complete_prepare"] is True:
                    break
                time.sleep(0.06)
            assert st["can_complete_prepare"] is True
            time.sleep(0.90)
            st_still_prep = backend.get_snapshot()
            assert st_still_prep["workflow_stage"] == "prepare", "Prepare Mode must NOT auto-jump to RL!"

            # Click Prepare Complete -> enters RL Mode stationary (`paused`, rl_policy_enabled=False)!
            assert backend.enqueue_command("complete_prepare")["ok"]
            st_rl0 = backend.get_snapshot()
            assert st_rl0["workflow_stage"] == "rl"
            assert st_rl0["mode"] == "HOLD"
            assert st_rl0["rl_policy_enabled"] is False
            assert st_rl0["rl_substate"] == "paused"
            assert st_rl0["can_start_rl_mode"] is True and st_rl0["can_cancel_rl_mode"] is False
            q_prep = np.array(st_rl0["q_prepare_deg"], dtype=np.float64)
            assert q_prep.shape == (5,)

            # Pose adjustment commands strictly blocked inside RL Mode!
            assert backend.enqueue_command("teleop")["ok"] is False
            assert backend.enqueue_command("cartesian_nudge", {"dz_mm": 5.0})["ok"] is False
            assert backend.enqueue_command("sim_reset_rest")["ok"] is False

            # Dropping a ball while RL is paused MUST NOT activate RL!
            assert backend.enqueue_command("sim_drop_ball", {"u_mm": 0.0, "w_mm": 0.0, "height_mm": 6.0})["ok"]
            time.sleep(0.35)
            assert backend.get_snapshot()["mode"] == "HOLD"
            assert backend.enqueue_command("sim_remove_ball")["ok"]
            time.sleep(0.15)

            # Click Start RL Mode -> sag_cal -> RL_ARMED!
            assert backend.enqueue_command("start_rl_mode")["ok"]
            deadline = time.time() + 8.0
            while time.time() < deadline:
                st = backend.get_snapshot()
                if st["mode"] == "RL_ARMED" and st["rl_substate"] == "armed":
                    break
                time.sleep(0.05)
            assert st["mode"] == "RL_ARMED" and st["rl_policy_enabled"] is True
            assert st["can_start_rl_mode"] is False and st["can_cancel_rl_mode"] is True

            # Drop ball -> RL_ACTIVE -> Remove ball -> archives Run #1, returns smoothly to q_prepare_deg, and auto-rearms!
            assert backend.enqueue_command("sim_drop_ball", {"u_mm": 6.0, "w_mm": -4.0, "height_mm": 6.0})["ok"]
            deadline = time.time() + 8.0
            while time.time() < deadline:
                st = backend.get_snapshot()
                if st["mode"] == "RL_ACTIVE":
                    break
                time.sleep(0.05)
            assert st["mode"] == "RL_ACTIVE"
            time.sleep(0.30)

            assert backend.enqueue_command("sim_remove_ball")["ok"]
            deadline = time.time() + 15.0
            while time.time() < deadline:
                st = backend.get_snapshot()
                q_back = np.array(st["q_deg"], dtype=np.float64)
                if (
                    len(backend.list_runs()) == 1
                    and st["mode"] == "RL_ARMED"
                    and st["rl_substate"] == "armed"
                    and float(np.max(np.abs(q_back - q_prep))) < 3.5
                ):
                    break
                time.sleep(0.06)
            assert len(backend.list_runs()) == 1
            assert st["mode"] == "RL_ARMED" and st["rl_substate"] == "armed"
            q_back = np.array(st["q_deg"], dtype=np.float64)
            assert float(np.max(np.abs(q_back - q_prep))) < 3.5, f"Did not return to q_prepare_deg: {q_back} vs {q_prep}"

            # Second ball immediately triggers Run #2!
            assert backend.enqueue_command("sim_drop_ball", {"u_mm": -4.0, "w_mm": 4.0, "height_mm": 6.0})["ok"]
            deadline = time.time() + 8.0
            while time.time() < deadline:
                st = backend.get_snapshot()
                if st["mode"] == "RL_ACTIVE":
                    break
                time.sleep(0.05)
            assert st["mode"] == "RL_ACTIVE"

            # Click Cancel RL Mode -> immediately freezes stationary in HOLD (`paused`) and ignores balls!
            assert backend.enqueue_command("cancel_rl_mode")["ok"]
            st_c = backend.get_snapshot()
            assert st_c["workflow_stage"] == "rl" and st_c["mode"] == "HOLD"
            assert st_c["rl_policy_enabled"] is False and st_c["rl_substate"] == "paused"
            assert st_c["can_start_rl_mode"] is True and st_c["can_cancel_rl_mode"] is False
            time.sleep(0.30)
            assert backend.get_snapshot()["mode"] == "HOLD"
        finally:
            backend.stop()


def test_3d_raycast_ball_drag_and_vision_only_separation() -> None:
    """Verify exact MuJoCo 3D raycast drag/drop onto paddle center and off-paddle removal."""
    from rl_v2.harness.backends import _InteractiveSimWorld

    cfg = HarnessConfig(mode="sim")
    world = _InteractiveSimWorld(cfg.sim_scene_xml, cfg.cn2_config, seed=77)
    try:
        world.reset_to_ready_grasped()
        world.render_3d_bgr()
        c, _, _, _ = world.blade_frame()
        # Landing-surface raycast: aiming directly at blade center `c` hits (u≈0, w≈0) with zero parallax!
        px = world.project_world_to_pixel(c)
        assert px is not None
        nx = px[0] / float(world.ren_3d.width)
        ny = px[1] / float(world.ren_3d.height)

        hit = world.raycast_to_blade_plane(nx, ny, hover_height_mm=16.0)
        assert hit["hit"] is True and hit["on_blade"] is True
        assert abs(hit["u_mm"]) < 2.5 and abs(hit["w_mm"]) < 2.5
        assert abs((float(hit["world_pos"][2]) - float(hit["land_pos"][2])) - (world.ball_radius + 0.016)) < 0.003

        # Spawn ball at projected center -> verify 3D pick ray hits ball & wrist vision detects it!
        world.spawn_ball_on_blade(u_mm=hit["u_mm"], w_mm=hit["w_mm"], height_mm=4.0, speed_mps=0.0)
        world.render_3d_bgr()
        px_b = world.project_world_to_pixel(world.d.qpos[world.ball_qadr : world.ball_qadr + 3])
        assert px_b is not None
        assert world.raycast_hit_ball(px_b[0] / float(world.ren_3d.width), px_b[1] / float(world.ren_3d.height)) is True
        det = detect_white_ball_on_blade(world.render_wrist_bgr())
        assert det.blade_found and det.ball_found

        # Corner ray misses blade cleanly
        miss = world.raycast_to_blade_plane(0.02, 0.02, hover_height_mm=16.0)
        assert miss["on_blade"] is False
    finally:
        world.close()


def test_fsm_bounce_tolerant_arming_and_catch_window() -> None:
    """Verify Phase 5 bounce-tolerant leaky arming rejects single-frame glare while catching bouncy drops."""
    cfg = HarnessConfig(
        sag_cal_s=0.1,
        arm_consec_frames=3,
        lost_drop_frames=6,
        catch_window_s=1.0,
        catch_lost_drop_frames=12,
        max_rl_s=30.0,
    )
    fsm = BalanceHarnessFSM(cfg, policy_fn=lambda obs: np.zeros(5, dtype=np.float32), act_hist=4)
    q0 = np.array([0.0, -64.0, 16.0, 72.0, -85.0])
    assert fsm.enter_hold(q0, 15.0)[0]
    assert fsm.start_rl(q0, now_s=1.0)[0]
    t = 1.0
    for _ in range(5):
        t += 1.0 / 30.0
        fsm.step(_dummy_input(t, q0, ball_vis=False), wall_s=t)

    # 1. Isolated 1-frame glare flashes (1->0->1->0) MUST NEVER arm RL!
    for _ in range(6):
        t += 1.0 / 30.0
        assert fsm.step(_dummy_input(t, q0, ball_vis=True, ball_uv=(0.0, 0.0)), wall_s=t).mode == HarnessMode.RL_ARMED
        t += 1.0 / 30.0
        assert fsm.step(_dummy_input(t, q0, ball_vis=False), wall_s=t).mode == HarnessMode.RL_ARMED

    # 2. Real bouncy drop (2 hits -> 1-frame apex miss decays 2->1 -> 2 hits -> arms at 3!)
    for vis in (True, True, False, True, True):
        t += 1.0 / 30.0
        out = fsm.step(_dummy_input(t, q0, ball_vis=vis, ball_uv=(0.05, 0.05)), wall_s=t)
    assert out.mode == HarnessMode.RL_ACTIVE

    # 3. During catch window (<1.0s), a 7-frame vertical bounce occlusion MUST NOT falsely abort!
    for _ in range(7):
        t += 1.0 / 30.0
        out = fsm.step(_dummy_input(t, q0, ball_vis=False), wall_s=t)
        assert out.mode == HarnessMode.RL_ACTIVE
    # Ball returns -> counter resets cleanly
    t += 1.0 / 30.0
    assert fsm.step(_dummy_input(t, q0, ball_vis=True, ball_uv=(0.02, -0.02)), wall_s=t).mode == HarnessMode.RL_ACTIVE
    # Removing ball completely (>= 12 frames) still freezes cleanly to HOLD!
    for _ in range(12):
        t += 1.0 / 30.0
        out = fsm.step(_dummy_input(t, q0, ball_vis=False), wall_s=t)
    assert out.mode == HarnessMode.HOLD and out.run_ended is not None and out.run_ended.outcome == "DROP"


def test_true_rigid_body_3d_ball_drop_paddle_and_desk() -> None:
    """Verify Phase 5 true rigid-body 3D drag release: falls under gravity onto blade with realistic bounce,
    and releasing outside the blade lets the physical ball fall onto the desk instead of deleting it!"""
    import mujoco
    from rl_v2.harness.backends import _InteractiveSimWorld

    cfg = HarnessConfig(mode="sim")
    world = _InteractiveSimWorld(cfg.sim_scene_xml, cfg.cn2_config, seed=88)
    try:
        q_rdy, _ = world.reset_to_ready_grasped()
        world.render_3d_bgr()
        c, _, _, _ = world.blade_frame()

        # 1. Aim directly at blade center `c` with 60 mm drop height -> hovers 60 mm above rubber, falls & bounces!
        px = world.project_world_to_pixel(c)
        assert px is not None
        nx, ny = px[0] / float(world.ren_3d.width), px[1] / float(world.ren_3d.height)
        hit = world.raycast_to_blade_plane(nx, ny, hover_height_mm=60.0)
        assert hit["hit"] and hit["on_blade"]
        assert abs(hit["u_mm"]) < 2.5 and abs(hit["w_mm"]) < 2.5
        world.set_ball_preview_3d(
            np.asarray(hit["world_pos"]),
            on_blade=True,
            u_mm=hit["u_mm"],
            w_mm=hit["w_mm"],
            land_pos=np.asarray(hit["land_pos"]),
            drop_gap_mm=hit["drop_gap_mm"],
        )
        on_b, _, _, gap0 = world.release_ball_drag_physically()
        assert on_b is True and gap0 > 45.0
        # Confirm ball truly starts ~60 mm above rubber (NOT teleported down!)
        _, _, h_start, _ = world.ball_in_blade()
        assert h_start * 1000.0 > 45.0

        # Step physics for 0.8 s: ball falls, contacts red rubber, bounces passively (5 < bounce < 55 mm)!
        touched = False
        peak_bounce_mm = 0.0
        for _ in range(24):
            world.d.ctrl[world.act_ids] = np.deg2rad(q_rdy)
            for _ in range(world.n_substeps):
                mujoco.mj_step(world.m, world.d)
                _, _, h_cur, _ = world.ball_in_blade()
                if h_cur * 1000.0 < 2.0:
                    touched = True
                elif touched and h_cur * 1000.0 > peak_bounce_mm:
                    peak_bounce_mm = h_cur * 1000.0
        assert touched is True
        assert 5.0 < peak_bounce_mm < 55.0, f"Unexpected bounce physics: {peak_bounce_mm:.1f} mm"

        # 2. Release OUTSIDE blade -> ball falls under real gravity onto desk (z ~ 0.02 m) and stays live in scene!
        miss = world.raycast_to_blade_plane(0.08, 0.12, hover_height_mm=50.0)
        assert miss["hit"] and miss["on_blade"] is False
        world.set_ball_preview_3d(
            np.asarray(miss["world_pos"]),
            on_blade=False,
            u_mm=miss["u_mm"],
            w_mm=miss["w_mm"],
            land_pos=np.asarray(miss["land_pos"]),
            drop_gap_mm=miss["drop_gap_mm"],
        )
        on_b2, _, _, _ = world.release_ball_drag_physically()
        assert on_b2 is False
        assert world.ball_is_in_scene() is True
        z_start = float(world.d.qpos[world.ball_qadr + 2])
        # Desk landing-surface raycast places ball cleanly at ball_radius + hover_height_mm above desk (no blade-height teleport!)
        assert 0.055 < z_start < 0.085, f"Expected desk hover ~0.070 m, got {z_start:.3f} m"
        z_min = z_start
        for _ in range(30):
            world.d.ctrl[world.act_ids] = np.deg2rad(q_rdy)
            for _ in range(world.n_substeps):
                mujoco.mj_step(world.m, world.d)
                z_min = min(z_min, float(world.d.qpos[world.ball_qadr + 2]))
        assert z_min < 0.030, f"Off-paddle ball did not fall to desk! z_min={z_min:.3f}m"
        assert world.ball_is_in_scene() is True
    finally:
        world.close()


def test_estop_resume_and_system0_return_to_rest_retract() -> None:
    """Verify Alice System 0 3-waypoint anti-scrape retract invariants + E-Stop/Resume + disconnect_torque_off."""
    from rl_v2.harness.retract import RetractConfig, System0RetractPlanner

    # 1. Pure unit test of System0RetractPlanner waypoints, <=1.2 deg/tick cap, and shoulder-lag abort
    planner = System0RetractPlanner(RetractConfig())
    q_cur = np.array([25.0, -25.0, 40.0, 55.0, -85.0], dtype=np.float64)
    planner.start(q_cur, 15.0, is_sim_holding_paddle=False, open_gripper_first=True)
    q_sim = q_cur.copy()
    g_sim = 15.0
    reached = False
    for _ in range(400):
        rt = planner.step(q_sim, g_sim)
        assert float(np.max(np.abs(rt.q_target_deg - q_sim))) <= 1.25
        q_sim = rt.q_target_deg.copy()
        g_sim = rt.grip_target_pct
        if rt.done:
            reached = rt.reached_rest
            break
    assert reached is True
    assert "s1_lift" in planner._phases_executed
    assert "s3_hover_rest" in planner._phases_executed
    assert "s4_touchdown" in planner._phases_executed
    assert float(np.max(np.abs(q_sim - np.array(SIM_REST_Q_DEG)))) < 2.0

    # Shoulder lag safety barrier aborts instead of scraping desk
    planner_lag = System0RetractPlanner(RetractConfig(settle_max_ticks=5))
    planner_lag.start(np.array([0.0, -30.0, 35.0, 50.0, -85.0]), 70.0)
    aborted = False
    for _ in range(300):
        # Simulate stuck shoulder at -70 deg (> -101 + 6 deg) while commanding hover
        rt = planner_lag.step(np.array([0.0, -70.0, 96.0, 25.0, -85.0]), 70.0)
        if rt.aborted:
            aborted = True
            assert rt.reason == "shoulder_lag_hold"
            break
    assert aborted is True

    # 2. Live SessionManager E-Stop -> Resume -> Disconnect & Torque OFF -> Select Mode
    wdir = resolve_default_weights_dir()
    if not (wdir / "controller_v2.pt").exists():
        pytest.skip("Frozen controller_v2.pt not present")
    with tempfile.TemporaryDirectory() as tmp:
        cfg = HarnessConfig(
            mode="standby",
            weights_dir=wdir,
            session_dir=Path(tmp) / "estop_sess",
            leader_port="",
            prepare_auto_rl_hold_s=0.30,
            rl_auto_rearm_cooldown_s=0.40,
            sim_dr_scale=0.0,
        )
        mgr = HarnessSessionManager(cfg)
        mgr.start()
        try:
            assert mgr.get_snapshot()["workflow_stage"] == "select_mode"
            assert mgr.connect_mode("sim")["ok"]
            assert mgr.enqueue_command("sim_quick_grasp_ready")["ok"]

            # Wait for red rubber visible, then manually click Prepare Complete -> Start RL Mode
            deadline = time.time() + 4.0
            while time.time() < deadline:
                st = mgr.get_snapshot()
                if st["can_complete_prepare"] is True:
                    break
                time.sleep(0.05)
            assert mgr.enqueue_command("complete_prepare")["ok"]
            assert mgr.get_snapshot()["workflow_stage"] == "rl"
            assert mgr.enqueue_command("start_rl_mode")["ok"]

            # Trigger E-Stop -> locks estop_active & HOLD -> Resume returns safely to RL paused (`HOLD`)!
            assert mgr.enqueue_command("estop")["ok"]
            st_e = mgr.get_snapshot()
            assert st_e["estop_active"] is True and st_e["mode"] == "HOLD"
            assert mgr.enqueue_command("estop_resume")["ok"]
            st_r = mgr.get_snapshot()
            assert st_r["estop_active"] is False and st_r["workflow_stage"] == "rl"
            assert st_r["rl_substate"] == "paused" and st_r["rl_policy_enabled"] is False

            # Disconnect & Torque OFF returns cleanly to Select Mode
            res_off = mgr.disconnect_and_torque_off(hand_supported=True)
            assert res_off["ok"] is True
            assert mgr.get_snapshot()["workflow_stage"] == "select_mode"
            assert mgr.get_snapshot()["connected"] is False
        finally:
            mgr.stop()


def test_real_backend_p0_startup_ordering_retry_rollback_bite_and_version() -> None:
    """End-to-end regression suite for all v0.3.0 REAL P0/P1 safety & versioning invariants."""
    import importlib.util
    import rl_v2
    from rl_v2.harness.app import build_arg_parser

    wdir = resolve_default_weights_dir()
    if not (wdir / "controller_v2.pt").exists():
        pytest.skip("Frozen controller_v2.pt not present")

    # 1. Unified version consistency across package, pyproject, CITATION, and CLI --version
    assert rl_v2.__version__ == "0.8.0"
    repo_root = Path(__file__).resolve().parents[2]
    assert f'version = "{rl_v2.__version__}"' in (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{rl_v2.__version__}"' in (repo_root / "real2sim" / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version: "{rl_v2.__version__}"' in (repo_root / "CITATION.cff").read_text(encoding="utf-8")
    with pytest.raises(SystemExit) as se:
        build_arg_parser().parse_args(["--version"])
    assert se.value.code == 0

    q_ready = np.rad2deg(load_nominal_ready_q_rad())
    red_frame = np.full((480, 640, 3), (45, 48, 52), dtype=np.uint8)
    cv2.ellipse(red_frame, (320, 210), (190, 115), 0, 0, 360, (25, 25, 220), -1)
    blank_frame = np.full((480, 640, 3), (45, 48, 52), dtype=np.uint8)

    class _FaithfulRealBus:
        def __init__(self, *, fail_id3_count: int = 0) -> None:
            self.is_calibrated = True
            self.protocol_version = 0
            self.fail_id3_count = fail_id3_count
            self.events: list[tuple[str, str, object]] = []
            self.last_goal_write: dict[str, float] = {}
            self.torque_state = {m: 0 for m in (*ARM_JOINTS, "gripper")}
            self.rx_flushes = 0
            self._pos = {j: float(q_ready[i]) for i, j in enumerate(ARM_JOINTS)}
            self._pos["gripper"] = 18.0

            class _Ser:
                def __init__(self_s, parent) -> None:
                    self_s._p = parent

                def reset_input_buffer(self_s) -> None:
                    self_s._p.rx_flushes += 1

                def reset_output_buffer(self_s) -> None:
                    pass

            class _PH:
                def __init__(self_ph, parent) -> None:
                    self_ph.ser = _Ser(parent)
                    self_ph.is_using = False

            self.port_handler = _PH(self)
            self.regs: dict[str, dict[str, int]] = {}
            for m in (*ARM_JOINTS, "gripper"):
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

        def connect(self) -> None:
            return

        def disconnect(self, disable_torque: bool = False) -> None:
            if disable_torque:
                for m in self.torque_state:
                    self.torque_state[m] = 0

        def read(self, reg: str, motor: str, *, normalize: bool = False, num_retry: int = 0) -> int:
            return self.regs[motor][reg]

        def write(self, reg: str, motor: str, val: float | int, *, normalize: bool = True, num_retry: int = 0) -> None:
            self.events.append(("write", f"{motor}.{reg}", val))
            if reg in self.regs[motor]:
                self.regs[motor][reg] = int(val)

        def enable_torque(self, motors=None, num_retry: int = 0) -> None:
            mlist = list((*ARM_JOINTS, "gripper")) if motors is None else ([motors] if isinstance(motors, str) else list(motors))
            for m in mlist:
                if m == "elbow_flex" and self.fail_id3_count > 0:
                    self.fail_id3_count -= 1
                    raise ConnectionError(
                        "Failed to write 'Torque_Enable' on id_=3 with '1' after 1 tries. [TxRxResult] There is no status packet!"
                    )
                self.events.append(("enable_torque", m, 1))
                self.torque_state[m] = 1
                self.regs[m]["Torque_Enable"] = 1

        def disable_torque(self, motors=None, num_retry: int = 0) -> None:
            mlist = list((*ARM_JOINTS, "gripper")) if motors is None else ([motors] if isinstance(motors, str) else list(motors))
            for m in mlist:
                self.events.append(("disable_torque", m, 0))
                self.torque_state[m] = 0
                self.regs[m]["Torque_Enable"] = 0

        def torque_disabled(self, motors=None):
            bus = self

            class _Ctx:
                def __enter__(self_c):
                    bus.disable_torque(motors)

                def __exit__(self_c, *a):
                    bus.enable_torque(motors)
                    return False

            return _Ctx()

        def sync_write(self, reg: str, mapping: dict, *, normalize: bool = True, num_retry: int = 0) -> None:
            if reg == "Goal_Position":
                self.last_goal_write = {k: float(v) for k, v in mapping.items()}

        def sync_read(self, reg: str, *, normalize: bool = True, num_retry: int = 0) -> dict:
            if reg == "Present_Position":
                return dict(self._pos)
            if reg == "Present_Load":
                # Already-signed LeRobot negative noise (-1 == -0.1%): must NOT become -102.3%!
                return {m: -1 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Current":
                # Bit-15 negative current (-100 * 6.5 = -650 mA): must NOT overflow to 213,000 mA!
                return {m: (0x8000 | 100) for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Voltage":
                return {m: 52 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Temperature":
                return {m: 28 for m in (*ARM_JOINTS, "gripper")}
            return {}

    class _MockLeaderBus:
        def __init__(self) -> None:
            self._pos = {j: float(q_ready[i]) for i, j in enumerate(ARM_JOINTS)}
            self._pos["gripper"] = 10.0  # squeezing paddle handle below 18% -> triggers bite lock at 16.5%!

        def disconnect(self, disable_torque: bool = False) -> None:
            return

        def sync_read(self, reg: str, *, normalize: bool = True, num_retry: int = 0) -> dict:
            return dict(self._pos)

    class _SwitchableCam:
        def __init__(self) -> None:
            self.show_red = True

        def read_latest_status(self, stale_timeout_s: float = 0.55):
            fr = red_frame if self.show_red else blank_frame
            return fr.copy(), time.perf_counter(), 0.01, True

        def close(self) -> None:
            return

    # 2A. Transient id_=3 drop recovers, Goal_Position ACKed before Torque_Enable=1, bite preserved, Return-to-Rest safe!
    bus_ok = _FaithfulRealBus(fail_id3_count=1)
    cam = _SwitchableCam()
    follower_obj = type("_F", (), {"bus": bus_ok})()
    leader_obj = type("_L", (), {"bus": _MockLeaderBus()})()

    with tempfile.TemporaryDirectory() as tmp:
        cfg = HarnessConfig(
            mode="standby",
            weights_dir=wdir,
            session_dir=Path(tmp) / "real_p0_ok",
            leader_port="",
            sag_cal_s=0.1,
        )
        mgr = HarnessSessionManager(
            cfg,
            real_factory=lambda c: RealHarnessBackend(
                c,
                follower_factory=lambda _c: follower_obj,
                leader_factory=lambda _c: (leader_obj, "mock leader online"),
                cams_factory=lambda _c: {"wrist": cam},
                enable_twin=False,
            ),
            preflight_fn=lambda _c, **_kw: {"verdict": "PASS", "can_enter_real": True, "can_connect": True, "target": "real"},
        )
        mgr.start()
        try:
            assert mgr.get_snapshot()["app_version"] == rl_v2.__version__
            res_conn = mgr.connect_mode("real", skip_preflight=True)
            assert res_conn["ok"] is True, res_conn
            # v0.4.0: REAL connect stays strictly unpowered (Torque OFF) until explicit power-on passes gate!
            assert mgr.get_snapshot()["torque_enabled"] is False
            assert all(v == 0 for v in bus_ok.torque_state.values())

            time.sleep(0.15)
            st0 = mgr.get_snapshot()
            assert st0["app_version"] == rl_v2.__version__
            # P0-2 check: -1 load decoded as -0.1% (NOT -102.3%), current decoded as -650 mA (NOT 213,000 mA!)
            assert all(abs(x - (-0.1)) < 0.2 for x in st0["load_pct"])
            assert all(abs(x - (-650.0)) < 1.0 for x in st0["current_ma"])
            assert st0["gripper_locked"] is False  # NO false mid-air lock!

            # Start Teleop passes Pre-Power-On Gate -> Goal-Before-Torque staggered energize -> Leader squeezes to 10%
            assert mgr.enqueue_command("teleop")["ok"] is True
            deadline = time.time() + 2.0
            while time.time() < deadline:
                if mgr.get_snapshot().get("gripper_locked") is True and mgr.get_snapshot().get("can_complete_prepare") is True:
                    break
                time.sleep(0.05)
            assert bus_ok.rx_flushes >= 1
            goal_idx = [i for i, e in enumerate(bus_ok.events) if e[0] == "write" and e[1].endswith(".Goal_Position")]
            en_idx = [i for i, e in enumerate(bus_ok.events) if e[0] == "enable_torque"]
            assert len(goal_idx) == 6 and len(en_idx) == 6 and max(goal_idx) < min(en_idx)
            assert mgr.get_snapshot()["gripper_locked"] is True

            # P0-3 check: Prepare Complete MUST preserve 16.5% squeezing target (NOT slacken to 18.0%!)
            assert mgr.enqueue_command("complete_prepare")["ok"] is True
            time.sleep(0.12)
            assert bus_ok.last_goal_write["gripper"] <= 16.6

            # P0-4 check: Cover wrist camera (red rubber disappears -> paddle_grasped=False, gripper_holding=True)
            # Return-to-Rest WITHOUT paddle_removed=True MUST STILL BE REFUSED!
            cam.show_red = False
            time.sleep(0.15)
            st_cov = mgr.get_snapshot()
            assert st_cov["paddle_grasped"] is False and st_cov["gripper_holding"] is True
            res_rr = mgr.enqueue_command("return_to_rest", {"paddle_removed": False})
            assert res_rr["ok"] is False

            # P1-1 check: disconnect_and_torque_off waits for real hardware disable_torque confirmation!
            res_off = mgr.disconnect_and_torque_off(hand_supported=True)
            assert res_off["ok"] is True
            assert all(v == 0 for v in bus_ok.torque_state.values())
        finally:
            mgr.stop()

    # 2B. Permanent id_=3 failure rolls back already-enabled IDs 1..2 (zero half-energized leak!) + Chinese hint
    bus_dead = _FaithfulRealBus(fail_id3_count=99)
    follower_dead = type("_F", (), {"bus": bus_dead})()
    with tempfile.TemporaryDirectory() as tmp:
        cfg = HarnessConfig(mode="real", weights_dir=wdir, session_dir=Path(tmp) / "real_p0_fail", leader_port="")
        backend = RealHarnessBackend(
            cfg,
            follower_factory=lambda _c: follower_dead,
            leader_factory=lambda _c: (None, "no leader"),
            cams_factory=lambda _c: {"wrist": cam},
            enable_twin=False,
        )
        backend.start()
        try:
            assert backend.ready_evt.wait(timeout=5.0)
            # v0.4.0: REAL connects unpowered; triggering power-on (`hold`) fails on ID 3 and atomically rolls back IDs 1..2!
            assert backend.get_snapshot()["torque_enabled"] is False
            backend.enqueue_command("hold", {})
            deadline = time.time() + 3.0
            ev_msg = ""
            while time.time() < deadline:
                ev_msg = backend.get_snapshot().get("event_msg", "")
                if "ID 3 (elbow_flex / 肘部弯曲)" in ev_msg:
                    break
                time.sleep(0.05)
            assert "ID 3 (elbow_flex / 肘部弯曲)" in ev_msg
            assert all(v == 0 for v in bus_dead.torque_state.values())
            assert backend.get_snapshot()["torque_enabled"] is False
        finally:
            backend.stop()

    # 2C. Launcher skips empty bare .venv when verify_imports=True and discovers real2sim/.venv
    launcher_path = repo_root / "scripts" / "launch_balance_harness.py"
    spec = importlib.util.spec_from_file_location("launch_balance_harness_v030", launcher_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    py_found = mod.discover_python_executable(repo_root, env={}, verify_imports=True)
    assert mod._has_core_deps(py_found) is True


def test_multicam_recorder_three_streams_equal_frames_and_parallel_h264(tmp_path):
    """Verify AsyncRunRecorder writes exact equal frame counts for wrist/top/side MP4s via zero-copy path & parallel H.264."""
    from rl_v2.harness.recorder import AsyncRunRecorder
    from rl_v2.harness.state_machine import RunSummary

    rec = AsyncRunRecorder(tmp_path / "sess_3cam", fps=30.0)
    try:
        n_frames = 20
        for rid in (1, 2):
            rec.start_run(rid, meta={"cameras_attached": ["side", "top", "wrist"], "policy_key": "test"})
            for k in range(n_frames):
                fw = np.full((480, 640, 3), (30, 40 + k * 4, 210), dtype=np.uint8)
                ft = np.full((480, 640, 3), (40 + k * 4, 180, 50), dtype=np.uint8)
                fs = np.full((480, 640, 3), (200, 60 + k * 4, 40), dtype=np.uint8)
                rec.push_tick(
                    {
                        "t_s": k / 30.0,
                        "q_deg": np.zeros(5),
                        "qd_deg_s": np.zeros(5),
                        "q_target_deg": np.zeros(5),
                        "action_rl": np.zeros(5),
                        "ball_obs": np.zeros(4),
                        "dist_mm": 5.0,
                        "wrist_age_ms": 8.0,
                        "top_age_ms": 12.0,
                        "side_age_ms": 14.0,
                        "voltage_v": np.full(6, 5.1),
                        "current_ma": np.full(6, 200.0),
                        "load_pct": np.full(6, 20.0),
                        "temp_c": np.full(6, 30.0),
                    },
                    wrist_bgr=fw,
                    top_bgr=ft,
                    side_bgr=fs,
                    copy_frames=False,
                )
            rec.end_run(
                RunSummary(
                    run_id=rid,
                    started_at_wall=time.time() - 1.0,
                    ended_at_wall=time.time(),
                    mode="real",
                    mapper_type="cnn_v3",
                    armed_wait_s=0.5,
                    balance_s=n_frames / 30.0,
                    passed_10s=False,
                    outcome="DROP",
                    reason="test",
                    final_dist_mm=5.0,
                    min_voltage_v=5.1,
                    peak_current_ma=200.0,
                    peak_elbow_load_pct=20.0,
                    max_temp_c=30.0,
                    frames=n_frames,
                )
            )
    finally:
        rec.close()

    runs = rec.list_runs()
    assert len(runs) == 2
    for rid in (1, 2):
        row = next(r for r in runs if r["run_id"] == rid)
        assert row["has_wrist_mp4"] is True
        assert row["has_top_mp4"] is True
        assert row["has_side_mp4"] is True
        assert row["wrist_frames_written"] == n_frames
        assert row["top_frames_written"] == n_frames
        assert row["side_frames_written"] == n_frames
        telem = rec.load_run_telemetry(rid)
        assert telem is not None
        assert telem["has_wrist_mp4"] is True and telem["has_top_mp4"] is True and telem["has_side_mp4"] is True
        with np.load(tmp_path / "sess_3cam" / f"run_{rid:03d}.npz") as npz:
            assert len(npz["t_s"]) == n_frames
            assert len(npz["top_age_ms"]) == n_frames
            assert len(npz["side_age_ms"]) == n_frames
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            assert row["video_codec"] == "h264"
            for stream in ("wrist", "top", "side"):
                p_mp4 = rec.get_run_video_path(rid, stream)
                assert p_mp4 is not None and p_mp4.is_file()
                out = subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=codec_name,nb_frames",
                        "-of",
                        "default=noprint_wrappers=1:nokey=1",
                        str(p_mp4),
                    ],
                    text=True,
                ).strip().splitlines()
                assert out[0] == "h264" and int(out[1]) == n_frames


def test_multicam_preflight_load_camera_specs_aliases_and_optional_side_probe(tmp_path):
    """Verify load_camera_specs handles flat 3-cam, nested alice-sorting-factory format + main->side alias, and optional preflight."""
    from rl_v2.harness.preflight import load_camera_specs

    # 1. Nested alice-sorting-factory schema with `main` alias and `browser` user entry
    nested_p = tmp_path / "cameras_nested.json"
    nested_p.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "cameras": {
                    "wrist": {"index_or_path": "/dev/video4", "rotation": 180},
                    "top": {"index_or_path": "/dev/video6", "rotation": 0},
                    "main": {"index_or_path": "/dev/video0", "rotation": 0},
                    "user": {"index_or_path": "browser"},
                },
            }
        ),
        encoding="utf-8",
    )
    specs, err = load_camera_specs(nested_p)
    assert err == ""
    assert set(specs.keys()) == {"wrist", "top", "side"}
    assert specs["side"]["index_or_path"] == "/dev/video0"

    # 2. Preflight reports `side_camera` as optional (non-blocking when missing, ok=True when valid synthetic node)
    wdir = resolve_default_weights_dir()
    fake_f = tmp_path / "tty_f"
    fake_l = tmp_path / "tty_l"
    fake_w = tmp_path / "cam_w"
    fake_t = tmp_path / "cam_t"
    fake_s = tmp_path / "cam_s"
    for p in (fake_f, fake_l, fake_w, fake_t, fake_s):
        p.write_text("", encoding="utf-8")
    cal_payload = json.dumps(
        {j: {"id": i + 1, "homing_offset": 0} for i, j in enumerate(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"])}
    )
    cal_f = tmp_path / "cal_f"
    cal_l = tmp_path / "cal_l"
    cal_f.mkdir()
    cal_l.mkdir()
    (cal_f / "so101-follower.json").write_text(cal_payload, encoding="utf-8")
    (cal_l / "so101-leader.json").write_text(cal_payload, encoding="utf-8")

    cams_3 = tmp_path / "cams3.json"
    cams_3.write_text(
        json.dumps(
            {
                "wrist": {"index_or_path": str(fake_w)},
                "top": {"index_or_path": str(fake_t)},
                "side": {"index_or_path": str(fake_s)},
            }
        ),
        encoding="utf-8",
    )
    cfg3 = HarnessConfig(
        mode="real",
        weights_dir=wdir,
        follower_port=str(fake_f),
        leader_port=str(fake_l),
        follower_calibration_dir=cal_f,
        leader_calibration_dir=cal_l,
        cameras_json=cams_3,
    )
    pf3 = run_real_hardware_preflight(cfg3, deep_probe=True)
    by_key = {it["key"]: it for it in pf3["items"]}
    assert "side_camera" in by_key
    assert by_key["side_camera"]["required"] is False
    assert by_key["side_camera"]["ok"] is True


def test_multicam_real_backend_and_http_side_stream_and_206_range(tmp_path):
    """Verify RealHarnessBackend decoupled 3-cam capture, /stream/side, /snap/side, and HTTP 206 /api/runs/1/video/side."""
    from rl_v2.harness.retract import CALIBRATED_READY_Q_DEG
    from rl_v2.vision_net_v3 import VisionV3Prediction

    wdir = resolve_default_weights_dir()
    if not (wdir / "controller_v2.pt").exists():
        pytest.skip("Frozen controller_v2.pt not present")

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
                return {m: 80 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Current":
                return {m: 25 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Voltage":
                return {m: 51 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Temperature":
                return {m: 31 for m in (*ARM_JOINTS, "gripper")}
            return {}

    class _ZeroCopyMockCam:
        def __init__(self, bgr_color: tuple[int, int, int]) -> None:
            self._img = np.full((480, 640, 3), bgr_color, dtype=np.uint8)
            self.ref_reads = 0

        def read_latest_ref(self, stale_timeout_s: float = 0.80):
            self.ref_reads += 1
            return self._img, time.perf_counter(), 0.005, True

        def read_latest_status(self, stale_timeout_s: float = 0.55):
            return self._img.copy(), time.perf_counter(), 0.005, True

        def close(self) -> None:
            return

    class _StubVision:
        def __init__(self) -> None:
            self.ball_present = True

        def reset(self) -> None:
            return

        def predict(self, _bgr, is_bgr: bool = True):
            return VisionV3Prediction(
                blade_found=True,
                ball_found=self.ball_present,
                uv_norm=np.array([0.02, -0.02], dtype=np.float64),
                p_ball=0.98 if self.ball_present else 0.01,
                p_blade=0.99,
                blade_center_norm=(0.5, 0.5),
            )

    cam_w = _ZeroCopyMockCam((35, 35, 220))
    cam_t = _ZeroCopyMockCam((40, 180, 40))
    cam_s = _ZeroCopyMockCam((210, 80, 40))
    stub_vis = _StubVision()
    sess = tmp_path / "real_3cam_http"
    cfg = HarnessConfig(
        mode="real",
        dry_run=False,
        prepare_method="manual",
        mapper_type="poly2",
        weights_dir=wdir,
        session_dir=sess,
        leader_port="",
        sag_cal_s=0.05,
        arm_consec_frames=2,
        lost_drop_frames=3,
        catch_window_s=0.0,
        rl_min_blade_consec_frames=2,
    )
    backend = RealHarnessBackend(
        cfg,
        follower_factory=lambda _c: type("_F", (), {"bus": _MockBus()})(),
        leader_factory=lambda _c: (None, "no leader"),
        cams_factory=lambda _c: {"wrist": cam_w, "top": cam_t, "side": cam_s},
        enable_twin=False,
    )
    backend.cnn_v3_runner = stub_vis
    backend.cfg.mapper_type = "cnn_v3"
    backend.start()
    srv = HarnessHTTPServer(("127.0.0.1", 0), backend)
    port = srv.server_address[1]
    t_http = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t_http.start()
    try:
        assert backend.ready_evt.wait(timeout=5.0)
        assert backend.startup_error is None

        # Wait for all 3 cameras & blade visibility
        deadline = time.time() + 3.0
        st = {}
        while time.time() < deadline:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=3.0) as r:
                st = json.loads(r.read().decode("utf-8"))
            if st.get("side_cam_available") and st.get("top_cam_available") and st.get("blade_visible"):
                break
            time.sleep(0.05)
        assert st["top_cam_available"] is True
        assert st["side_cam_available"] is True
        assert st["hw_health"]["side_cam_ok"] is True
        assert st["active_balance_policy"] == "smooth_2dof_kf"
        assert st["balance_controller_mode"] == "smooth_2dof_kf"
        assert st["balance_policies"][0]["key"] == "smooth_2dof_kf"

        # Verify /snap/side returns valid JPEG and /stream/side delivers MJPEG boundary
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/snap/side", timeout=3.0) as r_snap:
            s_jpg = r_snap.read()
            assert len(s_jpg) > 1000
            dec = cv2.imdecode(np.frombuffer(s_jpg, np.uint8), cv2.IMREAD_COLOR)
            assert dec is not None and dec.shape[:2] == (480, 640)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/stream/side", timeout=3.0) as r_mjpg:
            chunk = r_mjpg.read(512)
            assert b"--frame" in chunk and b"image/jpeg" in chunk

        # Trigger RL_ACTIVE -> record 3-cam run -> drop ball -> verify all 3 MP4s & HTTP 206 /video/side
        assert backend.enqueue_command("hold", {})["ok"] is True
        assert backend.enqueue_command("run_rl", {})["ok"] is True
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if backend.get_snapshot().get("mode") == "RL_ACTIVE":
                break
            time.sleep(0.03)
        assert backend.get_snapshot().get("mode") == "RL_ACTIVE"
        time.sleep(0.35)
        stub_vis.ball_present = False

        deadline = time.time() + 4.0
        runs = []
        while time.time() < deadline:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs", timeout=3.0) as r:
                runs = json.loads(r.read().decode("utf-8"))["runs"]
            if len(runs) == 1:
                break
            time.sleep(0.08)
        assert len(runs) == 1
        row = runs[0]
        assert row["has_wrist_mp4"] is True and row["has_top_mp4"] is True and row["has_side_mp4"] is True
        assert row["wrist_frames_written"] == row["top_frames_written"] == row["side_frames_written"] > 0
        assert cam_s.ref_reads > 0

        # HTTP 200 & HTTP 206 Range verification on /api/runs/1/video/side
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs/1/video/side", timeout=3.0) as r200:
            full_side = r200.read()
            assert len(full_side) > 400
        req_206 = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/runs/1/video/side",
            headers={"Range": "bytes=0-255"},
        )
        with urllib.request.urlopen(req_206, timeout=3.0) as r206:
            assert r206.status == 206
            assert r206.headers.get("Content-Range", "").startswith("bytes 0-255/")
            assert r206.read() == full_side[:256]
    finally:
        srv.shutdown()
        srv.server_close()
        t_http.join(timeout=2.0)
        backend.stop()


def test_save_and_start_rl_atomic_and_hold_ball_alert(tmp_path):
    """v0.8.0 Real-Backend Forensics Guard:
    1. Ball resting on paddle in RL Stage HOLD (`rl_policy_enabled=False`) triggers `hold_ball_alert=True` after > 1.2 s.
    2. `save_and_start_rl` atomically persists `bench_level_calib.json`, clears `hold_ball_alert`, and enters `sag_cal -> RL_ARMED`."""
    from rl_v2.env_cn2 import ARM_JOINTS
    from rl_v2.harness.backends import RealHarnessBackend
    from rl_v2.harness.retract import REAL_HIGH_MARGIN_READY_Q_DEG
    from rl_v2.vision_net_v3 import VisionV3Prediction

    q_ready = np.array(REAL_HIGH_MARGIN_READY_Q_DEG, dtype=np.float64)
    gray_frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    vis_box = {"ball": True}

    class _MockBus:
        is_calibrated = True

        def __init__(self) -> None:
            self._pos = {j: float(q_ready[i]) for i, j in enumerate(ARM_JOINTS)}
            self._pos["gripper"] = 24.0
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
                return {m: 60 for m in (*ARM_JOINTS, "gripper")}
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
                ball_found=vis_box["ball"],
                uv_norm=np.array([0.02, -0.02], dtype=np.float64),
                p_ball=0.96 if vis_box["ball"] else 0.01,
                p_blade=0.99,
                blade_center_norm=(0.0, 0.0),
            )

    bench_path = tmp_path / "bench_level_calib_test.json"
    cfg = HarnessConfig(
        mode="real",
        dry_run=False,
        prepare_method="teleop",
        mapper_type="poly2",
        session_dir=tmp_path / "save_and_start_sess",
        bench_calib_path=bench_path,
        leader_port="/dev/ttyACM_MOCK_L",
        sag_cal_s=0.06,
        arm_consec_frames=2,
        real_arm_consec_frames=2,
        rl_min_blade_consec_frames=2,
    )
    f_bus = _MockBus()
    l_bus = _MockBus()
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
        assert backend.enqueue_command("teleop", {})["ok"] is True
        time.sleep(0.10)
        assert backend.enqueue_command("complete_prepare", {})["ok"] is True
        time.sleep(0.25)
        st_early = backend.get_snapshot()
        assert st_early["workflow_stage"] == "rl" and st_early["mode"] == "HOLD"
        assert st_early["hold_ball_alert"] is False

        # Wait > 1.2 s with ball visible in RL Stage HOLD -> hold_ball_alert MUST become True!
        deadline_alert = time.time() + 2.5
        st_alert = {}
        while time.time() < deadline_alert:
            st_alert = backend.get_snapshot()
            if st_alert.get("hold_ball_alert") is True:
                break
            time.sleep(0.05)
        assert st_alert["hold_ball_alert"] is True
        assert st_alert["hold_ball_visible_s"] >= 1.20

        # Clear ball, click atomic `save_and_start_rl` -> saves bench_level_calib.json & arms RL!
        vis_box["ball"] = False
        time.sleep(0.10)
        r_ss = backend.enqueue_command("save_and_start_rl", {})
        assert r_ss["ok"] is True
        assert bench_path.is_file()
        deadline_arm = time.time() + 3.0
        st_arm = {}
        while time.time() < deadline_arm:
            st_arm = backend.get_snapshot()
            if st_arm.get("policy_activation_state") == "ACTIVE":
                break
            time.sleep(0.04)
        assert st_arm["bench_calib_loaded"] is True
        assert st_arm["hold_ball_alert"] is False
        assert st_arm["mode"] == "RL_ARMED"
        assert st_arm["policy_activation_state"] == "ACTIVE"
    finally:
        backend.stop()


def test_real_vision_loop_true_cam_seq_timeout_and_offpath_hsv_and_usb_preflight(tmp_path, monkeypatch):
    """Stage 0 Vision & USB Topology Gate:
    1. When `_CamGrabber.wait_next_frame` times out without advancing `cam_seq`, `RealVisionLoop`
       does NOT re-run CNN and does NOT increment `_RealVisionPacket.seq`.
    2. In `cnn_v3` mode, `detect_white_ball_on_blade()` is NEVER executed on `RealVisionLoop` (only `RealHudRender`).
    3. `run_001.npz` records `cam_seq`, `fresh_frame_ratio`, and `blade_top_clipped`.
    4. `detect_wrist_usb_hub_sharing` warns when `wrist` shares a USB root port/hub with `top`/`ttyACM0`."""
    import rl_v2.harness.backends as bk_mod
    from rl_v2.env_cn2 import ARM_JOINTS
    from rl_v2.harness.backends import RealHarnessBackend
    from rl_v2.harness.preflight import detect_wrist_usb_hub_sharing
    from rl_v2.harness.retract import REAL_HIGH_MARGIN_READY_Q_DEG
    from rl_v2.vision_net_v3 import VisionV3Prediction

    # Part A: Read-only USB hub topology detector (using synthetic platform-xhci by-path strings)
    shared = detect_wrist_usb_hub_sharing(
        "platform-xhci-hcd.0-usb-0:2.1:1.0-video-index0",
        {
            "top": "platform-xhci-hcd.0-usb-0:2.3:1.0-video-index0",
            "follower": "platform-xhci-hcd.0-usb-0:2.4:1.0-port0",
        },
    )
    assert shared["checked"] is True and shared["shared"] is True and len(shared["shared_peers"]) == 2
    isolated = detect_wrist_usb_hub_sharing(
        "platform-xhci-hcd.0-usb-0:4:1.0-video-index0",
        {
            "top": "platform-xhci-hcd.0-usb-0:2.3:1.0-video-index0",
            "follower": "platform-xhci-hcd.0-usb-0:2.4:1.0-port0",
        },
    )
    assert isolated["checked"] is True and isolated["shared"] is False and isolated["shared_peers"] == []

    # Part B: True cam_seq timeout deduplication & zero on-path HSV in cnn_v3
    orig_hsv = bk_mod.detect_white_ball_on_blade
    hsv_threads: list[str] = []

    def _spy_hsv(*args, **kwargs):
        hsv_threads.append(threading.current_thread().name)
        return orig_hsv(*args, **kwargs)

    monkeypatch.setattr(bk_mod, "detect_white_ball_on_blade", _spy_hsv)

    q_ready = np.array(REAL_HIGH_MARGIN_READY_Q_DEG, dtype=np.float64)
    img = np.full((480, 640, 3), 60, dtype=np.uint8)
    cv2.ellipse(img, (320, 180), (175, 95), 0.0, 0.0, 360.0, (25, 22, 225), -1)

    class _ControlledSeqCam:
        def __init__(self) -> None:
            self.seq = 1
            self.auto_advance = True
            self._ts = time.perf_counter()

        def read_latest_ref_with_seq(self, stale_timeout_s: float = 0.80):
            if self.auto_advance:
                self.seq += 1
                self._ts = time.perf_counter()
            return img, self._ts, max(0.0, time.perf_counter() - self._ts), True, self.seq

        def wait_next_frame(self, last_seq: int, *, timeout_s: float = 0.04, stale_timeout_s: float = 0.55):
            if self.auto_advance:
                time.sleep(0.012)
                self.seq += 1
                self._ts = time.perf_counter()
            else:
                time.sleep(min(0.015, timeout_s))
            return img.copy(), self._ts, max(0.0, time.perf_counter() - self._ts), True, self.seq

        def close(self) -> None:
            return

    class _MockBus:
        is_calibrated = True

        def __init__(self) -> None:
            self._pos = {j: float(q_ready[i]) for i, j in enumerate(ARM_JOINTS)}
            self._pos["gripper"] = 24.0
            self._torque = {m: 0 for m in (*ARM_JOINTS, "gripper")}

        def connect(self) -> None:
            return

        def disconnect(self, disable_torque: bool = False) -> None:
            return

        def read(self, reg: str, motor: str, *, normalize: bool = True, num_retry: int = 0) -> int:
            return self._torque.get(motor, 0) if reg == "Torque_Enable" else (0 if reg == "Status" else 32)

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
            if reg in ("Present_Load", "Present_Current"):
                return {m: 30 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Voltage":
                return {m: 51 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Temperature":
                return {m: 30 for m in (*ARM_JOINTS, "gripper")}
            return {}

    class _CountingStubV3:
        def __init__(self) -> None:
            self.calls = 0
            self.ball_on = False

        def reset(self) -> None:
            return

        def predict(self, _bgr, is_bgr: bool = True):
            self.calls += 1
            return VisionV3Prediction(
                blade_found=True,
                ball_found=self.ball_on,
                uv_norm=np.array([0.0, 0.0], dtype=np.float64),
                p_ball=0.95 if self.ball_on else 0.01,
                p_blade=0.99,
                blade_center_norm=(0.0, 0.0),
            )

    cam = _ControlledSeqCam()
    stub = _CountingStubV3()
    sess_dir = tmp_path / "cam_seq_sess"
    cfg = HarnessConfig(
        mode="real",
        dry_run=False,
        prepare_method="teleop",
        mapper_type="poly2",
        session_dir=sess_dir,
        leader_port="/dev/ttyACM_MOCK_L",
        sag_cal_s=0.05,
        arm_consec_frames=2,
        real_arm_consec_frames=2,
        rl_min_blade_consec_frames=2,
    )
    backend = RealHarnessBackend(
        cfg,
        follower_factory=lambda _c: type("_F", (), {"bus": _MockBus()})(),
        leader_factory=lambda _c: (type("_L", (), {"bus": _MockBus()})(), "mock leader"),
        cams_factory=lambda _c: {"wrist": cam},
        enable_twin=False,
    )
    backend.cnn_v3_runner = stub
    backend.cfg.mapper_type = "cnn_v3"
    backend.start()
    try:
        assert backend.ready_evt.wait(timeout=5.0)
        assert backend.enqueue_command("teleop", {})["ok"] is True
        time.sleep(0.08)
        assert backend.enqueue_command("complete_prepare", {})["ok"] is True
        assert backend.enqueue_command("start_rl_mode", {})["ok"] is True
        deadline = time.time() + 3.0
        while time.time() < deadline:
            if backend.get_snapshot().get("mode") == "RL_ARMED":
                break
            time.sleep(0.03)

        # Freeze camera sequence (`wait_next_frame` times out without new frame): CNN calls & vp.seq MUST NOT advance!
        cam.auto_advance = False
        time.sleep(0.06)
        calls_frozen_0 = stub.calls
        seq_frozen_0 = backend._vision_pkt.seq
        time.sleep(0.12)
        assert stub.calls == calls_frozen_0
        assert backend._vision_pkt.seq == seq_frozen_0

        # Resume camera frames & trigger RL_ACTIVE run -> drop ball -> check NPZ forensic keys
        cam.auto_advance = True
        stub.ball_on = True
        deadline_rl = time.time() + 3.0
        while time.time() < deadline_rl:
            if backend.get_snapshot().get("mode") == "RL_ACTIVE":
                break
            time.sleep(0.03)
        time.sleep(0.22)
        stub.ball_on = False
        deadline_end = time.time() + 3.0
        while time.time() < deadline_end:
            if len(backend.list_runs()) >= 1:
                break
            time.sleep(0.05)
        assert "RealVisionLoop" not in hsv_threads
        assert "RealHudRender" in hsv_threads
        runs_recorded = backend.list_runs()
        assert len(runs_recorded) >= 1
        assert "fresh_frame_ratio" in runs_recorded[0]
        assert "blade_top_clipped" in runs_recorded[0]
    finally:
        backend.stop()

    npz_p = sess_dir / "run_001.npz"
    assert npz_p.is_file()
    z = np.load(npz_p, allow_pickle=True)
    for k in ("cam_seq", "fresh_frame_ratio", "blade_top_clipped"):
        assert k in z.files, f"Missing {k} in run_001.npz"
    assert 0.2 <= float(z["fresh_frame_ratio"]) <= 1.0
