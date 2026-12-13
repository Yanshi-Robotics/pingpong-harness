"""Unified Sim (MuJoCo Sandbox) & Real (5 V SO-101 LeRobot) backends for the RL Balancing Harness.

Safety & Threading Guarantees:
  - RealBackend owns `follower.bus` / `leader.bus` exclusively inside one 30 Hz thread (`_control_loop`).
  - Heavy MuJoCo 3D digital-twin rendering runs on its own dedicated thread (`_twin_render_loop`)
    so OpenGL/EGL contexts stay thread-affine and NEVER block the 30 Hz motor heartbeat.
  - MP4 & NPZ disk writes run asynchronously inside `AsyncRunRecorder`.
  - Teardown NEVER disables torque mid-air if the arm is elevated; torque-off requires explicit
    hand-supported confirmation (`confirm_torque_off(hand_supported=True)`).
"""
from __future__ import annotations

import json
import math
import os
import stat
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "real2sim") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "real2sim"))

from gripper_guard import (
    ALL_JOINTS,
    ARM_JOINTS as GUARD_ARM_JOINTS,
    ArmSafetyConfig,
    ArmSafetyGuard,
    GripperGuardConfig,
    SafetyStatus,
    bus_sync_read_with_retry,
    bus_sync_write_safe,
    configure_safe_follower_registers,
    configure_safe_leader_registers,
    decode_present_current_ma,
    decode_present_load_pct,
    flush_bus_buffers,
    format_so101_bus_error,
    read_motor_torque_and_status,
    safe_disable_torque_all,
    safe_enable_torque_staggered,
)
from vision_white_ball import (
    BladeAnchor,
    DetectionResult,
    capture_blade_anchor,
    detect_white_ball_on_blade,
    draw_detection_overlay,
)
from rl_v2 import __version__ as APP_VERSION
from rl_v2.env_cn2 import (
    ARM_JOINTS,
    BLADE_RADIUS_M,
    CN2DirectGraspEnv,
    GRIPPER_CLAMPED_RAD,
    cn2_blade_half_u_mm,
    point_on_cn2_blade_mm,
    load_nominal_ready_q_rad,
)
from rl_v2.estimator_v2 import EstV2Runner, Poly2Mapper, extract_vis_feature, load_estimator_v2
from rl_v2.harness.capabilities import (
    CapabilityInput,
    CapabilityReport,
    evaluate_capabilities,
    evaluate_power_on_gate,
)
from rl_v2.harness.cartesian_ik import CartesianLeveler, decompose_gripper_pose_so101
from rl_v2.harness.config import ARM_JOINT_LIMITS_DEG, HarnessConfig, SIM_REST_GRIP_PCT, SIM_REST_Q_DEG
from rl_v2.harness.juggle_supervisor import BalanceFirstJuggleSupervisor
from rl_v2.harness.preflight import SerialPortLock, auto_discover_calibration_dir, auto_discover_cameras_json
from rl_v2.harness.recorder import AsyncRunRecorder
from rl_v2.harness.retract import (
    CALIBRATED_READY_Q_DEG,
    REAL_HIGH_MARGIN_READY_Q_DEG,
    SIM_SAG_COMP_READY_Q_DEG,
    LiftToReadyConfig,
    System0LiftToReadyPlanner,
    System0RetractPlanner,
)
from rl_v2.harness.state_machine import (
    ARM_JOINT_LABELS_ZH,
    BalanceHarnessFSM,
    HarnessMode,
    StepInput,
    clip_arm_joints_deg,
    compute_leader_alignment,
)
from rl_v2.harness.top_vision import TopBallBladeDetector, TopVisionResult
from rl_v2.harness.vision_diag import compute_wrist_vision_diag, empty_vision_diag
from rl_v2.vision_net_v3 import VisionNetV3Runner, load_vision_net_v3
from rl_v2.visual_backgrounds import SIM_BACKGROUND_PRESETS, apply_background_preset
from rl_v2.ppo_v2 import controller_action_v2, load_controller_v2


def _decode_signed_10bit(raw: int) -> float:
    """Backwards-compatible alias delegating to LeRobot-safe `Present_Load` decoder (raw units)."""
    return decode_present_load_pct(raw) * 10.0


def _encode_jpg(bgr: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return bytes(buf) if ok else b""


def _placeholder_jpg(title: str, subtitle: str = "", w: int = 480, h: int = 360) -> bytes:
    img = np.full((h, w, 3), (244, 246, 249), dtype=np.uint8)
    cv2.putText(img, title, (28, h // 2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (42, 48, 58), 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(img, subtitle, (28, h // 2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 120, 136), 1, cv2.LINE_AA)
    return _encode_jpg(img, quality=80)


def evaluate_posture_warnings(
    q_deg: np.ndarray,
    blade_fk: dict[str, float] | None,
    paddle_grasped: bool,
    cfg: HarnessConfig,
) -> dict[str, Any]:
    """Compute non-blocking live Prepare/RL posture warnings (blade tilt > 5 deg or joint margin < 8 deg)."""
    warnings: list[str] = []
    q = np.asarray(q_deg, dtype=np.float64)
    margin_min = 999.0
    worst_joint = ""
    for idx in (1, 2, 3):
        lo, hi = ARM_JOINT_LIMITS_DEG[idx]
        m = min(float(q[idx]) - lo, hi - float(q[idx]))
        if m < margin_min:
            margin_min = m
            worst_joint = ARM_JOINT_LABELS_ZH[idx]
        if paddle_grasped and m < float(cfg.posture_warn_joint_margin_deg):
            warnings.append(
                f"{ARM_JOINT_LABELS_ZH[idx]} 接近限位（{q[idx]:+.1f}°，余量 {m:.1f}° < {cfg.posture_warn_joint_margin_deg:.0f}°）"
            )
    if paddle_grasped and blade_fk is not None:
        tilt = float(blade_fk.get("total_tilt_deg", 0.0))
        if tilt > float(cfg.posture_warn_tilt_deg):
            warnings.append(
                f"拍面倾角 {tilt:.1f}° > {cfg.posture_warn_tilt_deg:.0f}°（P {float(blade_fk.get('pitch_deg', 0.0)):+.1f}° / R {float(blade_fk.get('roll_deg', 0.0)):+.1f}°，建议调平）"
            )
    return {
        "posture_warnings": warnings,
        "posture_ok": len(warnings) == 0,
        "joint_margin_min_deg": round(float(margin_min), 1) if margin_min < 900.0 else None,
        "joint_margin_worst": worst_joint or None,
    }


def _blade_fk_vec(fk: dict[str, float] | None) -> np.ndarray | None:
    if fk is None:
        return None
    return np.array(
        [
            float(fk.get("x_mm", 0.0)),
            float(fk.get("y_mm", 0.0)),
            float(fk.get("z_mm", 0.0)),
            float(fk.get("pitch_deg", 0.0)),
            float(fk.get("roll_deg", 0.0)),
            float(fk.get("total_tilt_deg", 0.0)),
        ],
        dtype=np.float64,
    )


class _CamGrabber:
    """Non-blocking background OpenCV camera grabber with monotonic timestamps."""

    def __init__(self, spec: dict) -> None:
        src = spec["index_or_path"]
        src = int(src) if str(src).isdigit() else str(src)
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(src)
        fourcc = spec.get("fourcc", "MJPG")
        if fourcc:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(spec.get("width", 640)))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(spec.get("height", 480)))
        self.cap.set(cv2.CAP_PROP_FPS, int(spec.get("fps", 30)))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera: {src}")
        self.rotation = int(spec.get("rotation", 0))
        self._stop = False
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ts: float = 0.0
        self._opened_at: float = time.perf_counter()
        self._consec_fail: int = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _rotate(self, frame: np.ndarray) -> np.ndarray:
        if self.rotation == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        if self.rotation == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if self.rotation == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def _loop(self) -> None:
        while not self._stop:
            try:
                ok, f = self.cap.read()
            except Exception:
                ok, f = False, None
            ts = time.perf_counter()
            if ok and f is not None and f.size > 0:
                rf = self._rotate(f)
                with self._lock:
                    self._frame = rf
                    self._ts = ts
                    self._consec_fail = 0
            else:
                with self._lock:
                    self._consec_fail += 1
                # Avoid 100% CPU busy-spin when USB camera is unplugged
                time.sleep(0.02)

    def read_latest(self) -> tuple[np.ndarray | None, float]:
        with self._lock:
            return (None if self._frame is None else self._frame.copy()), self._ts

    def read_latest_status(self, stale_timeout_s: float = 0.55) -> tuple[np.ndarray | None, float, float, bool]:
        """Return `(frame_copy, ts, age_s, healthy)` with USB hot-unplug / stale-frame detection."""
        now = time.perf_counter()
        with self._lock:
            has_frame = self._frame is not None and self._ts > 0.0
            if has_frame:
                age_s = max(0.0, now - self._ts)
                healthy = age_s <= float(stale_timeout_s)
                frame = self._frame.copy() if healthy else None
                return frame, self._ts, age_s, healthy
            age_s = max(0.0, now - self._opened_at)
            return None, 0.0, age_s, False

    def close(self) -> None:
        self._stop = True
        self._thread.join(timeout=1.2)
        try:
            self.cap.release()
        except Exception:
            pass


class BaseHarnessController:
    """Shared controller orchestration for both SimBackend and RealBackend."""

    def __init__(self, cfg: HarnessConfig) -> None:
        self.cfg = cfg
        self.session_dir = cfg.ensure_session_dir()
        self.ctrl = load_controller_v2(cfg.controller_path)
        self.ctrl_juggle = None
        if cfg.juggle_controller_path.is_file():
            try:
                self.ctrl_juggle = load_controller_v2(cfg.juggle_controller_path)
            except Exception:
                self.ctrl_juggle = None
        self.poly2 = Poly2Mapper.load(cfg.poly2_path) if cfg.poly2_path.exists() else None
        self.est_model = load_estimator_v2(cfg.mlp_path) if cfg.mlp_path.exists() else None
        self.est_runner = EstV2Runner(self.est_model) if self.est_model is not None else None
        self.cnn_v3_runner: VisionNetV3Runner | None = None
        self._last_cnn_pred = None
        if cfg.vision_net_v3_path.is_file():
            try:
                v3_m, v3_ck = load_vision_net_v3(cfg.vision_net_v3_path, device="cpu")
                self.cnn_v3_runner = VisionNetV3Runner(
                    v3_m,
                    ball_thresh=float(cfg.cnn_ball_thresh),
                    blade_thresh=float(v3_ck.get("blade_thresh", 0.50)),
                    device="cpu",
                )
            except Exception:
                self.cnn_v3_runner = None
        if cfg.mapper_type == "cnn_v3" and self.cnn_v3_runner is None:
            cfg.mapper_type = "poly2" if self.poly2 is not None else "mlp"
        elif cfg.mapper_type == "poly2" and self.poly2 is None and self.est_runner is not None:
            cfg.mapper_type = "mlp"

        self.leveler = CartesianLeveler(
            cfg.scene_xml,
            calibration_json=(
                (cfg.follower_calibration_dir / f"{cfg.follower_id}.json")
                if cfg.follower_calibration_dir is not None
                else None
            ),
        )
        self._bench_calib: dict[str, Any] = {}
        self._bench_calib_loaded: bool = False
        self._vision_zero_offset_mm: np.ndarray = np.zeros(2, dtype=np.float64)
        self._last_raw_ball_uv_mm: np.ndarray = np.zeros(2, dtype=np.float64)
        self._last_raw_ball_vis: bool = False
        self._load_bench_level_calib()
        self.recorder = AsyncRunRecorder(self.session_dir, fps=cfg.fps)
        self.top_detector = TopBallBladeDetector()
        self._last_top_res = TopVisionResult()
        self._balance_catalog: list[dict[str, Any]] = []
        self._juggle_catalog: list[dict[str, Any]] = []
        self._active_balance_key: str = "default"
        self._active_juggle_key: str = "none"
        self._discover_policy_catalogs()

        self.juggle_supervisor = BalanceFirstJuggleSupervisor(
            cfg=cfg,
            balance_policy_fn=lambda obs34: controller_action_v2(self.ctrl, obs34),
            juggle_policy_fn=(
                (lambda obs_j: controller_action_v2(self.ctrl_juggle, obs_j))
                if self.ctrl_juggle is not None
                else None
            ),
            juggle_obs_dim=(int(getattr(self.ctrl_juggle, "obs_dim", 38)) if self.ctrl_juggle is not None else 38),
            juggle_reset_fn=(self.ctrl_juggle.reset_hidden if self.ctrl_juggle is not None else None),
        )
        self.fsm = BalanceHarnessFSM(
            cfg=cfg,
            policy_fn=lambda obs34: controller_action_v2(self.ctrl, obs34),
            act_hist=self.ctrl.act_hist,
            juggle_supervisor=self.juggle_supervisor,
        )

        self._lock = threading.Lock()
        self._cmd_queue: deque[tuple[str, dict[str, Any]]] = deque()
        self._ramp_queue: deque[np.ndarray] = deque()
        self._stop_evt = threading.Event()
        self.ready_evt = threading.Event()
        self.startup_error: str | None = None

        # Latest encoded JPEG streams (read by HTTP MJPEG endpoints without blocking 30 Hz loop)
        self._jpg_lock = threading.Lock()
        self._jpg_wrist = _placeholder_jpg("Wrist Camera", "Starting stream...")
        self._jpg_mujoco = _placeholder_jpg("MuJoCo 3D Digital Twin", "Starting renderer...")
        self._jpg_top = _placeholder_jpg("Top Camera / Radar", "No top camera attached")

        # Live telemetry snapshot exposed by /api/state
        self._state_lock = threading.Lock()
        self._trail_mm: deque[list[float]] = deque(maxlen=90)
        self._torque_on_since: float | None = None
        self._blade_visible_consec: int = 0
        self._blade_anchor: BladeAnchor | None = None
        self._hw_fault: bool = False
        self._hw_fault_msg: str = ""
        self._last_vision_diag: dict[str, Any] = empty_vision_diag()

        # Phase 3/4: 3-step workflow supervisor, explicit Prepare Complete, 2-button RL Mode, E-Stop & System0 Retract
        self._workflow_stage: str = "prepare"  # "prepare" | "rl"
        self._rl_substate: str = ""  # "" | "leveling_prepare" | "paused" | "sag_cal" | "armed" | "active" | "returning_prepare" | "safety_locked"
        self._prepare_started: bool = False
        self._rl_policy_enabled: bool = False
        self._q_prepare_deg: np.ndarray | None = None
        self._grip_prepare_pct: float = 15.0
        self._sag_cal_done_for_prepare: bool = False
        self._returning_to_prepare: bool = False
        self._auto_leveling_prepare: bool = False
        self._auto_level_total_ticks: int = 0
        self._auto_level_pending_trim: bool = False
        self._auto_level_trim_passes: int = 0
        self._auto_level_settle_s: float = 0.0
        self._auto_level_base_q_deg: np.ndarray | None = None
        self._prepare_stable_s: float = 0.0
        self._rl_rearm_clear_s: float = 0.0
        self._rl_safety_locked: bool = False
        self._low_v_consec: int = 0
        self._estop_active: bool = False
        self._estop_return_stage: str = "prepare"
        self._retract = System0RetractPlanner()
        self._lift = System0LiftToReadyPlanner(
            LiftToReadyConfig(max_step_deg_per_tick=float(cfg.lift_max_step_deg_per_tick))
        )
        self._prepare_method: str = str(cfg.prepare_method).lower() if str(cfg.prepare_method).lower() in ("manual", "teleop") else "manual"
        self._juggle_tape_confirmed: bool = False
        self._retract_torque_off_on_done: bool = False
        self._torque_hw_off_evt = threading.Event()
        self._torque_hw_off_evt.set()
        self._torque_off_error: str = ""
        self._force_torque_release_pending: bool = False

        self._snapshot: dict[str, Any] = {
            "app_version": APP_VERSION,
            "mode": HarnessMode.IDLE.value,
            "backend": cfg.mode,
            "workflow_stage": "prepare",
            "rl_substate": "",
            "prepare_started": False,
            "rl_policy_enabled": False,
            "can_prepare": False,
            "prepare_blockers": ["系统初始化中"],
            "can_complete_prepare": False,
            "complete_prepare_blockers": ["请先点击 Start Teleop"],
            "can_start_rl_mode": False,
            "can_cancel_rl_mode": False,
            "q_prepare_deg": None,
            "auto_level_progress": 0.0,
            "prepare_auto_rl_progress": 0.0,
            "prepare_auto_rl_hold_s": float(cfg.prepare_auto_rl_hold_s),
            "rl_rearm_progress": 0.0,
            "rl_rearm_cooldown_s": float(cfg.rl_auto_rearm_cooldown_s),
            "estop_active": False,
            "estop_return_stage": "prepare",
            "retract_state": self._retract.status_dict(),
            "lift_state": self._lift.status_dict(),
            "prepare_method": self._prepare_method,
            "rl_task_mode": self.cfg.rl_task_mode,
            "juggle_rhythm": self.cfg.juggle_rhythm,
            "juggle_policy_available": self.ctrl_juggle is not None,
            "juggle_tape_confirmed": self._juggle_tape_confirmed,
            "juggle_status": self.juggle_supervisor.status_dict(),
            "can_power_on": False,
            "power_on_blockers": ["系统初始化中"],
            "power_on_checks": [],
            "can_lock_and_lift": False,
            "lock_and_lift_blockers": ["系统初始化中"],
            "can_start_juggle": False,
            "juggle_blockers": [],
            "motor_torque_on": [False] * 6,
            "motor_status_flags": [[] for _ in range(6)],
            "bench_calib_loaded": bool(self._bench_calib_loaded),
            "bench_calib": dict(self._bench_calib),
            "vision_zero_offset_mm": [round(float(x), 1) for x in self._vision_zero_offset_mm],
            "can_level_trim": False,
            "juggle_sensor_mode": str(self.cfg.juggle_sensor_mode),
            "balance_policies": [{"key": x["key"], "label": x["label"]} for x in self._balance_catalog],
            "active_balance_policy": self._active_balance_key,
            "juggle_policies": [{"key": x["key"], "label": x["label"], "arch": x["arch"], "obs_dim": x["obs_dim"]} for x in self._juggle_catalog],
            "active_juggle_policy": self._active_juggle_key,
            "top_cam_available": False,
            "top_vision": self.top_detector.status_dict(self._last_top_res),
            "sim_dragging_ball_3d": False,
            "sim_drag_seq_floor": 0,
            "connected": True,
            "can_disconnect": False,
            "can_select_mode": False,
            "dry_run": cfg.dry_run,
            "mapper_type": cfg.mapper_type,
            "cnn_v3_available": self.cnn_v3_runner is not None,
            "auto_stop_at_10s": cfg.auto_stop_at_10s,
            "torque_enabled": False,
            # Single-source-of-truth capability gating flags & blockers
            "gripper_holding": False,
            "paddle_grasped": False,
            "blade_visible_consec": 0,
            "can_teleop": False,
            "teleop_blockers": ["系统初始化中"],
            "can_cartesian": False,
            "cartesian_allowed": False,
            "cartesian_blockers": ["系统初始化中"],
            "can_level": False,
            "level_blockers": ["系统初始化中"],
            "can_run_rl": False,
            "rl_blockers": ["系统初始化中"],
            "rl_readiness_checks": [],
            "leader_connected": False,
            "leader_source": "virtual",  # "physical" | "virtual"
            "phys_leader_connected": False,
            "phys_leader_port": "",
            "phys_leader_msg": "未连接实体主臂",
            "leader_deg": None,
            "leader_max_diff_deg": None,
            "leader_worst_joint": None,
            "leader_joint_diffs_deg": [],
            "leader_aligned": False,
            "teleop_align_limit_deg": float(cfg.teleop_max_align_deg),
            "leader_status_msg": "未连接主臂",
            "session_dir": str(self.session_dir),
            "event_msg": "Initializing...",
            "q_deg": [0.0] * 5,
            "q_target_deg": [0.0] * 5,
            "grip_pct": 15.0,
            "gripper_locked": False,
            "fk_frame": "gripper",  # "blade" when holding paddle | "gripper" when ungrasped
            "blade_fk": None,
            "gripper_fk": {"x_mm": 0.0, "y_mm": 0.0, "z_mm": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0},
            "ball_visible": False,
            "blade_visible": False,
            "ball_uw_mm": [0.0, 0.0],
            "ball_vel_mm_s": [0.0, 0.0],
            "dist_mm": 0.0,
            "trail_mm": [],
            "balance_s": 0.0,
            "armed_wait_s": 0.0,
            "sag_cal_progress": 0.0,
            "arm_consec_count": 0,
            "arm_consec_target": cfg.arm_consec_frames,
            "lost_consec_count": 0,
            "lost_drop_target": cfg.lost_drop_frames,
            "passed_10s_live": False,
            "voltage_v": [5.0] * 6,
            "current_ma": [0.0] * 6,
            "load_pct": [0.0] * 6,
            "temp_c": [28.0] * 6,
            "min_voltage_v": 5.0,
            "max_temp_c": 28.0,
            "loop_hz": 30.0,
            "torque_duty_s": 0.0,
            "cooldown_warn": False,
            "safety_alerts": [],
            "posture_warnings": [],
            "posture_ok": True,
            "joint_margin_min_deg": None,
            "joint_margin_worst": None,
            "vision_diag": empty_vision_diag(),
            "hw_health": {
                "hw_fault": False,
                "fault_msg": "",
                "follower_ok": True,
                "wrist_cam_ok": True,
                "wrist_cam_age_ms": 0.0,
                "top_cam_ok": False,
            },
            "sim_has_ball": False,
            "sim_ball_gt_uw_mm": [0.0, 0.0],
            "sim_paddle_grasped": False,
            "sim_handle_dist_mm": 999.0,
            "sim_grasp_hint": "请切 TELEOP 用主臂移动夹爪到桌面球拍木柄处，合拢夹爪即可抓起球拍",
            "sim_grasp_state": {
                "grasped": False,
                "handle_dist_mm": 999.0,
                "roll_err_deg": 0.0,
                "yaw_err_deg": 0.0,
                "n_dot": 0.0,
                "w_dot": 0.0,
                "wrist_roll_deg": 0.0,
                "orientation_ok": False,
                "status": "far",
                "hint_zh": "请切 TELEOP 用主臂移动夹爪到桌面球拍木柄处，合拢夹爪即可抓起球拍",
            },
            "sim_grasp_tilt_deg": 0.0,
            "sim_torque_cap_nm": 1.348,
        }

    # ---- Thread-Safe Public API for HTTP Server & Tests ----

    def enqueue_command(self, cmd: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Queue an operator command and wait briefly (<= 1.5 s) for control-thread acknowledgement."""
        res_holder: dict[str, Any] = {}
        done_evt = threading.Event()
        self._cmd_queue.append((cmd, {"payload": payload or {}, "res": res_holder, "evt": done_evt}))
        if not done_evt.wait(timeout=1.5):
            return {"ok": False, "msg": f"Command '{cmd}' timed out waiting for control loop."}
        return res_holder

    def get_snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            return dict(self._snapshot)

    def get_jpeg(self, stream: str) -> bytes:
        with self._jpg_lock:
            if stream == "wrist":
                return self._jpg_wrist
            if stream == "mujoco":
                return self._jpg_mujoco
            return self._jpg_top

    def list_runs(self) -> list[dict[str, Any]]:
        return self.recorder.list_runs()

    def update_run_note(self, run_id: int, note: str) -> bool:
        return self.recorder.update_note(run_id, note)

    def get_run_telemetry(self, run_id: int) -> dict[str, Any] | None:
        return self.recorder.load_run_telemetry(run_id)

    def get_run_video_path(self, run_id: int, stream: str) -> Path | None:
        return self.recorder.get_run_video_path(run_id, stream)

    def _discover_policy_catalogs(self) -> None:
        """Auto-discover all local Balance & Juggle checkpoints for 1-click hot-swapping in HOLD."""
        v3_dir = REPO_ROOT / "rl_v2" / "outputs" / "v3_20261209" / "weights_v3"
        v070_dir = REPO_ROOT / "rl_v2" / "outputs" / "v070_models_20261211" / "weights_v070"
        jug1_dir = REPO_ROOT / "rl_v2" / "outputs" / "juggle_v1_20261210" / "weights_juggle"
        v2_dir = REPO_ROOT / "rl_v2" / "weights"

        bal_cands = [
            ("v3_quiet", "V3 Quiet-5V 静音平衡", v3_dir / "controller_v2.pt"),
            ("v4_wide_grasp", "V4 宽夹角(16-48°)+弹跳接球", v070_dir / "controller_balance_v4_widegrasp.pt"),
            ("v4_high_margin", "V4 高裕度屈肘+抗延迟重DR", v070_dir / "controller_balance_v4_highmargin.pt"),
            ("v3_agile", "V3 Agile 快速响应平衡", v3_dir / "controller_v3_agile_seed0.pt"),
            ("v2_1_baseline", "V2.1 冻结基线平衡", v2_dir / "controller_v2.pt"),
        ]
        self._balance_catalog = []
        seen_p: set[Path] = set()
        cur_p = self.cfg.controller_path.resolve() if self.cfg.controller_path.exists() else self.cfg.controller_path
        for key, label, p in bal_cands:
            if p.is_file():
                rp = p.resolve()
                seen_p.add(rp)
                self._balance_catalog.append({"key": key, "label": label, "path": rp})
                if rp == cur_p:
                    self._active_balance_key = key
        if cur_p.is_file() and cur_p not in seen_p:
            self._balance_catalog.insert(0, {"key": "custom", "label": f"Custom ({cur_p.name})", "path": cur_p})
            self._active_balance_key = "custom"
        elif self._active_balance_key == "default" and self._balance_catalog:
            self._active_balance_key = self._balance_catalog[0]["key"]

        jug_cands = [
            ("juggle_v2_gru", "Juggle V2 · 单腕摄时序记忆 GRU (38-D)", v070_dir / "controller_juggle_v2_gru.pt", "gru", 38),
            ("juggle_v2_dualcam_gru", "Juggle V2 · 腕+顶双摄 GRU (41-D)", v070_dir / "controller_juggle_v2_dualcam_gru.pt", "gru", 41),
            ("juggle_v2_dualcam", "Juggle V2 · 腕+顶双摄融合 (41-D)", v070_dir / "controller_juggle_v2_dualcam.pt", "mlp", 41),
            ("juggle_v2_tcn", "Juggle V2 · 单腕摄 16帧 TCN (38-D)", v070_dir / "controller_juggle_v2_tcn.pt", "tcn", 38),
            ("juggle_v1_mlp", "Juggle V1 · 单腕摄 MLP (38-D)", jug1_dir / "controller_juggle_v1.pt", "mlp", 38),
        ]
        self._juggle_catalog = []
        seen_j: set[Path] = set()
        cur_jp = self.cfg.juggle_controller_path.resolve() if self.cfg.juggle_controller_path.is_file() else None
        for key, label, p, arch, odim in jug_cands:
            if p.is_file():
                rp = p.resolve()
                seen_j.add(rp)
                self._juggle_catalog.append({"key": key, "label": label, "path": rp, "arch": arch, "obs_dim": odim})
                if cur_jp is not None and rp == cur_jp:
                    self._active_juggle_key = key
        if cur_jp is not None and cur_jp not in seen_j:
            self._juggle_catalog.insert(
                0,
                {
                    "key": "custom",
                    "label": f"Custom ({cur_jp.name})",
                    "path": cur_jp,
                    "arch": str(getattr(self.ctrl_juggle, "arch", "mlp")),
                    "obs_dim": int(getattr(self.ctrl_juggle, "obs_dim", 38)),
                },
            )
            self._active_juggle_key = "custom"
        elif self._active_juggle_key == "none" and self._juggle_catalog:
            # Auto-select strongest discovered juggle policy if default wasn't loaded
            first = self._juggle_catalog[0]
            try:
                self.ctrl_juggle = load_controller_v2(first["path"])
                self._active_juggle_key = first["key"]
            except Exception:
                pass

    def _load_bench_level_calib(self) -> None:
        """Load persistent bench level calibration (REAL mode ready pose, tool pitch/roll offsets, vision zero)."""
        self._bench_calib = {}
        self._bench_calib_loaded = False
        self._vision_zero_offset_mm[:] = 0.0
        self.leveler.set_tool_calibration(0.0, 0.0)
        if self.cfg.mode != "real":
            return
        p = Path(self.cfg.bench_calib_path)
        if not p.is_file():
            return
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            rq = data.get("ready_q_deg")
            if isinstance(rq, list) and len(rq) == 5:
                self._bench_calib = dict(data)
                self._bench_calib_loaded = True
                gp_off = float(data.get("grasp_pitch_offset_deg", 0.0))
                gr_off = float(data.get("grasp_roll_offset_deg", 0.0))
                self.leveler.set_tool_calibration(gp_off, gr_off)
                voff = data.get("vision_zero_offset_mm")
                if isinstance(voff, list) and len(voff) == 2:
                    self._vision_zero_offset_mm = np.clip(np.asarray(voff, dtype=np.float64), -20.0, 20.0)
        except Exception:
            self._bench_calib = {}
            self._bench_calib_loaded = False

    def _save_bench_level_calib(self, q_level_deg: np.ndarray) -> dict[str, Any]:
        """Persist verified physical level Ready pose & inferred grasp tool calibration."""
        q5 = np.asarray(q_level_deg, dtype=np.float64)[:5]
        # Infer physical grasp pitch & roll relative to nominal XML (+24.17 deg pitch, -85.89 deg wrist_roll)
        grasp_pitch_in_jaws = float(q5[1] + q5[2] + q5[3])
        grasp_pitch_offset = grasp_pitch_in_jaws - 24.17
        grasp_roll_offset = float(q5[4]) - (-85.89)
        self.leveler.set_tool_calibration(grasp_pitch_offset, grasp_roll_offset)
        payload = {
            "ready_q_deg": [round(float(x), 2) for x in q5],
            "grasp_pitch_in_jaws_deg": round(grasp_pitch_in_jaws, 2),
            "grasp_pitch_offset_deg": round(grasp_pitch_offset, 2),
            "wrist_roll_level_deg": round(float(q5[4]), 2),
            "grasp_roll_offset_deg": round(grasp_roll_offset, 2),
            "vision_zero_offset_mm": [round(float(x), 1) for x in self._vision_zero_offset_mm],
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self._bench_calib = payload
        self._bench_calib_loaded = True
        if self.cfg.mode == "real":
            p = Path(self.cfg.bench_calib_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return payload

    def _effective_lift_ready_q_deg(self) -> np.ndarray:
        """Return target Ready pose for Lock & Lift: saved bench calib -> REAL high-margin -> SIM sag-comp level."""
        if self._bench_calib_loaded and isinstance(self._bench_calib.get("ready_q_deg"), list):
            return np.asarray(self._bench_calib["ready_q_deg"], dtype=np.float64)[:5]
        if self.cfg.mode == "real":
            return np.asarray(REAL_HIGH_MARGIN_READY_Q_DEG, dtype=np.float64)
        return np.asarray(SIM_SAG_COMP_READY_Q_DEG, dtype=np.float64)

    def _predict_ball(self, det: DetectionResult, bgr: np.ndarray | None = None) -> tuple[np.ndarray, bool]:
        if self.cfg.mapper_type == "cnn_v3" and self.cnn_v3_runner is not None and bgr is not None:
            pred = self.cnn_v3_runner.predict(bgr, is_bgr=True)
            self._last_cnn_pred = pred
            uv_raw, found = np.asarray(pred.uv_norm, dtype=np.float64), bool(pred.ball_found)
        else:
            self._last_cnn_pred = None
            f5 = extract_vis_feature(det)
            if self.cfg.mapper_type == "poly2" and self.poly2 is not None:
                uv_raw, found = self.poly2.predict_one(f5)
            elif self.est_runner is not None:
                uv_raw, found = self.est_runner.update(f5)
            else:
                uv_raw, found = np.zeros(2, dtype=np.float64), False
            uv_raw = np.asarray(uv_raw, dtype=np.float64)
        self._last_raw_ball_vis = bool(found)
        if found:
            self._last_raw_ball_uv_mm = uv_raw * (BLADE_RADIUS_M * 1000.0)
            uv_adj = uv_raw - (self._vision_zero_offset_mm / (BLADE_RADIUS_M * 1000.0))
            return np.clip(uv_adj, -1.35, 1.35), True
        return uv_raw, False

    def _draw_cnn_v3_badge(self, img: np.ndarray | None) -> np.ndarray | None:
        if img is None or self.cfg.mapper_type != "cnn_v3" or self._last_cnn_pred is None:
            return img
        pred = self._last_cnn_pred
        u_mm = float(pred.uv_norm[0] * BLADE_RADIUS_M * 1000.0)
        w_mm = float(pred.uv_norm[1] * BLADE_RADIUS_M * 1000.0)
        if pred.ball_found:
            txt = f"CNN V3 LOCK p={pred.p_ball:.2f} ({u_mm:+.0f},{w_mm:+.0f})mm"
            bg_col = (14, 74, 52)
            fg_col = (140, 255, 196)
        else:
            txt = f"CNN V3 EMPTY p={pred.p_ball:.2f}"
            bg_col = (30, 34, 42)
            fg_col = (195, 205, 220)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        x0, y0 = 10, 10
        cv2.rectangle(img, (x0, y0), (x0 + tw + 14, y0 + th + 12), bg_col, -1)
        cv2.rectangle(img, (x0, y0), (x0 + tw + 14, y0 + th + 12), fg_col, 1)
        cv2.putText(img, txt, (x0 + 7, y0 + th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.46, fg_col, 1, cv2.LINE_AA)
        return img

    def _draw_manual_guide_overlay(self, img: np.ndarray | None) -> np.ndarray | None:
        """Draw subtle red-rubber alignment guide when in unpowered Manual Prepare mode."""
        if (
            img is None
            or self._workflow_stage != "prepare"
            or self._prepare_method != "manual"
            or self.fsm.torque_enabled
        ):
            return img
        h, w = img.shape[:2]
        cx, cy = int(w * 0.50), int(h * 0.19)
        ax, ay = int(w * 0.25), int(h * 0.14)
        for deg in range(0, 360, 18):
            cv2.ellipse(img, (cx, cy), (ax, ay), 0.0, float(deg), float(deg + 10), (90, 235, 255), 1, cv2.LINE_AA)
        guide_txt = "MANUAL (TORQUE OFF): Align red blade inside guide"
        (tw, th), _ = cv2.getTextSize(guide_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        gx0, gy0 = max(8, (w - tw) // 2 - 6), h - th - 16
        cv2.rectangle(img, (gx0, gy0 - 4), (gx0 + tw + 12, gy0 + th + 6), (18, 26, 36), -1)
        cv2.putText(img, guide_txt, (gx0 + 6, gy0 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (140, 240, 255), 1, cv2.LINE_AA)
        return img

    def _clear_blade_anchor(self) -> None:
        self._blade_anchor = None

    def _clear_auto_level_state(self) -> None:
        self._auto_leveling_prepare = False
        self._auto_level_total_ticks = 0
        self._auto_level_pending_trim = False
        self._auto_level_trim_passes = 0
        self._auto_level_settle_s = 0.0
        self._auto_level_base_q_deg = None

    def _maybe_enqueue_auto_level_trim(
        self,
        *,
        dt: float,
        q_meas_deg: np.ndarray,
        qd_meas_deg: np.ndarray,
        q_hold_ref_deg: np.ndarray,
        blade_fk_eval: dict[str, float] | None,
    ) -> str:
        """Closed-loop settle + bounded wrist-only residual trim after auto-level ramp.

        Compensates 5 V gravity sag (shoulder/elbow/wrist droop once teleop motion stops) and STS3215 static
        friction deadband without moving shoulder/elbow (`q[0:3]` strictly frozen) and capped at <= 2 trims.
        Returns `"settling"`, `"trimming"`, or `"done"`.
        """
        if not self._auto_level_pending_trim:
            return "done"
        if len(self._ramp_queue) > 0:
            self._auto_level_settle_s = 0.0
            return "trimming"

        self._auto_level_settle_s += max(0.0, float(dt))
        qd_max = float(np.max(np.abs(np.asarray(qd_meas_deg, dtype=np.float64))))
        settled = (self._auto_level_settle_s >= 0.15 and qd_max < 8.0) or (self._auto_level_settle_s >= 0.45)
        if not settled:
            return "settling"

        if blade_fk_eval is None or self._auto_level_trim_passes >= 2:
            self._auto_level_pending_trim = False
            self._auto_level_settle_s = 0.0
            return "done"

        tilt_now = float(blade_fk_eval.get("total_tilt_deg", 0.0))
        if tilt_now <= 1.5:
            self._auto_level_pending_trim = False
            self._auto_level_settle_s = 0.0
            return "done"

        q_cmd_now = (
            self._q_prepare_deg.copy()
            if self._q_prepare_deg is not None
            else np.asarray(q_hold_ref_deg, dtype=np.float64).copy()
        )
        max_w_delta = float(self.cfg.prepare_auto_level_max_wrist_delta_deg)
        lvl_status, q_trim, _ = self.leveler.solve_wrist_level(
            q_meas_deg,
            q_cmd_deg=q_cmd_now,
            live_blade_fk=blade_fk_eval,
            deadband_deg=1.2,
            max_tilt_deg=float(self.cfg.prepare_auto_level_max_tilt_deg),
            min_z_mm=float(self.cfg.prepare_auto_level_min_z_mm),
            max_wrist_delta_deg=max_w_delta,
            target_max_tilt_deg=float(self.cfg.posture_warn_tilt_deg),
        )
        if lvl_status != "leveled":
            self._auto_level_pending_trim = False
            self._auto_level_settle_s = 0.0
            return "done"

        # Strictly freeze shoulder/elbow and bound total cumulative wrist travel from initial Prepare Complete pose
        q_trim[:3] = q_cmd_now[:3]
        if self._auto_level_base_q_deg is not None:
            q_trim[3:5] = np.clip(
                q_trim[3:5],
                self._auto_level_base_q_deg[3:5] - max_w_delta,
                self._auto_level_base_q_deg[3:5] + max_w_delta,
            )
        q_trim[3] = float(np.clip(q_trim[3], -85.0, 85.0))
        q_trim[4] = float(np.clip(q_trim[4], -170.0, 170.0))

        if float(np.max(np.abs(q_trim[3:5] - q_cmd_now[3:5]))) < 0.35:
            self._auto_level_pending_trim = False
            self._auto_level_settle_s = 0.0
            return "done"

        pts = self.leveler.cosine_ramp(
            q_cmd_now,
            q_trim,
            fps=self.cfg.fps,
            max_speed_rad_s=float(self.cfg.prepare_auto_level_max_speed_rad_s),
        )
        for pt in pts:
            self._ramp_queue.append(pt)
        self._q_prepare_deg = q_trim.copy()
        self._auto_level_trim_passes += 1
        self._auto_level_settle_s = 0.0
        if self._auto_leveling_prepare:
            self._auto_level_total_ticks += len(pts)
        return "trimming"

    def _maybe_update_blade_anchor(
        self,
        wrist_bgr: np.ndarray | None,
        det: DetectionResult,
        *,
        can_capture: bool,
        in_sag_cal: bool = False,
    ) -> None:
        """Cache clean empty-blade silhouette during Prepare / HOLD / sag_cal (wrist cam is rigidly mounted)."""
        if (
            (not can_capture)
            or self._auto_leveling_prepare
            or self._auto_level_pending_trim
            or wrist_bgr is None
            or (not det.blade_found)
            or det.ball_found
        ):
            return
        need_capture = (
            self._blade_anchor is None
            or in_sag_cal
            or (det.blade_area_px > float(self._blade_anchor.info.get("area_px", 0.0)) * 1.03)
        )
        if not need_capture:
            return
        anc = capture_blade_anchor(wrist_bgr)
        if anc is None:
            return
        if self._blade_anchor is None or anc.info["area_px"] >= float(self._blade_anchor.info["area_px"]) * 0.96:
            self._blade_anchor = anc

    def wait_for_torque_off(self, timeout: float = 1.5) -> tuple[bool, str]:
        """Wait until physical hardware confirms all servos are disabled (instant in SIM / Dry-Run)."""
        deadline = time.perf_counter() + max(0.05, float(timeout))
        while time.perf_counter() < deadline:
            if self._torque_off_error:
                return False, self._torque_off_error
            if self._torque_hw_off_evt.wait(timeout=0.05):
                if self._torque_off_error:
                    return False, self._torque_off_error
                return True, ""
            if self._hw_fault:
                return False, self._hw_fault_msg or "串口故障导致无法确认舵机已卸力。"
        return False, self._torque_off_error or "等待硬件舵机卸力确认超时，请确认已手托稳球拍并检查串口状态。"

    def _apply_common_command(
        self,
        cmd: str,
        payload: dict[str, Any],
        q_cur_deg: np.ndarray,
        grip_cur_pct: float,
        leader_deg: np.ndarray | None,
        caps: CapabilityReport,
        now_s: float,
        wall_s: float,
    ) -> tuple[bool, str, list[str]]:
        # Preserve commanded bite margin on HOLD transitions so F6 clamping torque NEVER slackens!
        grip_hold_ref = (
            min(float(grip_cur_pct), float(payload["_grip_hold_ref_pct"]))
            if "_grip_hold_ref_pct" in payload
            else float(grip_cur_pct)
        )
        if cmd == "estop":
            self._retract.cancel("紧急停止已触发，中止回 REST 并原地定住")
            self._lift.cancel("紧急停止已触发，中止 Lock & Lift 抬升")
            self._retract_torque_off_on_done = False
            self._ramp_queue.clear()
            self._clear_auto_level_state()
            if not self._estop_active:
                self._estop_return_stage = self._workflow_stage
            self._estop_active = True
            self._prepare_stable_s = 0.0
            self._rl_rearm_clear_s = 0.0
            if (not self.cfg.dry_run) and (not self._hw_fault) and self.fsm.torque_enabled:
                q_lock = np.asarray(payload.get("_q_hold_ref_deg", q_cur_deg), dtype=np.float64)
                self.fsm.enter_hold(
                    q_lock,
                    grip_hold_ref,
                    now_s=now_s,
                    wall_s=wall_s,
                    reason="🛑 紧急停止 (E-Stop) · 已原地定住",
                    outcome_if_rl="MANUAL_STOP",
                )
            msg = "🛑 已触发紧急停止：机械臂已原地定住，请选择「恢复运行」或「断开并卸力」。"
            with self._state_lock:
                self._snapshot["estop_active"] = True
                self._snapshot["estop_return_stage"] = self._estop_return_stage
                self._snapshot["mode"] = self.fsm.mode.value
                self._snapshot["retract_state"] = self._retract.status_dict()
                self._snapshot["can_teleop"] = False
                self._snapshot["can_cartesian"] = False
                self._snapshot["cartesian_allowed"] = False
                self._snapshot["can_level"] = False
                self._snapshot["can_run_rl"] = False
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "estop_resume":
            if not self._estop_active:
                return True, "当前未处于紧急停止状态。", []
            if self._hw_fault:
                m = f"硬件通信异常（{self._hw_fault_msg or '串口断连'}），无法恢复运行，请先断开检查硬件。"
                return False, m, [m]
            self._estop_active = False
            self._rl_safety_locked = False
            self._prepare_stable_s = 0.0
            self._rl_rearm_clear_s = 0.0
            checks_by_key = {c.key: c.ok for c in caps.rl_readiness_checks}
            can_resume_rl = (
                self._estop_return_stage == "rl"
                and (not self.cfg.dry_run)
                and self.fsm.mode == HarnessMode.HOLD
                and self.fsm.torque_enabled
                and checks_by_key.get("paddle_grasped", False)
                and checks_by_key.get("blade_visible", False)
                and checks_by_key.get("safe_pose", False)
                and checks_by_key.get("power_thermal", False)
            )
            if can_resume_rl:
                self._workflow_stage = "rl"
                self._rl_policy_enabled = False
                self._returning_to_prepare = False
                self._rl_substate = "paused"
                msg = "▶ 已解除急停并回到 RL 模式（定住不动），可点击「Start RL Mode」重新启动策略。"
            else:
                self._workflow_stage = "prepare"
                self._rl_policy_enabled = False
                self._returning_to_prepare = False
                self._rl_substate = ""
                if self._estop_return_stage == "rl":
                    msg = "▶ 已解除急停：已安全返回 Prepare 模式（HOLD）。"
                else:
                    msg = "▶ 已解除急停，恢复至 Prepare 模式（HOLD）。"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["estop_active"] = False
                self._snapshot["workflow_stage"] = self._workflow_stage
                self._snapshot["rl_policy_enabled"] = self._rl_policy_enabled
                self._snapshot["rl_substate"] = self._rl_substate
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "return_to_rest":
            if self.cfg.dry_run:
                m = "当前为只读体检模式 (Dry-Run)，禁止驱动电机回 REST。"
                return False, m, [m]
            if self._hw_fault:
                m = f"硬件通信异常（{self._hw_fault_msg or '串口断连'}），禁止执行回 REST。"
                return False, m, [m]
            is_sim = self.cfg.mode == "sim"
            # Gate strictly on physical jaw holding state (caps.gripper_holding), NOT wrist camera
            # red-rubber visibility (caps.paddle_grasped), so covering the camera never opens jaws mid-air!
            if (not is_sim) and caps.gripper_holding and (not bool(payload.get("paddle_removed", False))):
                m = "真机当前夹爪处于闭合并可能持拍！请先单手取下球拍并勾选「我已取下球拍」后再执行回 REST。"
                return False, m, [m]
            self._ramp_queue.clear()
            if self._lift.active:
                self._lift.cancel("已中止抬升并开始回 REST")
            self._clear_blade_anchor()
            self._clear_auto_level_state()
            self._estop_active = False
            self._rl_safety_locked = False
            self._prepare_started = False
            self._rl_policy_enabled = False
            self._returning_to_prepare = False
            self._q_prepare_deg = None
            self._sag_cal_done_for_prepare = False
            self._prepare_stable_s = 0.0
            self._rl_rearm_clear_s = 0.0
            q_lock = np.asarray(payload.get("_q_hold_ref_deg", q_cur_deg), dtype=np.float64)
            self.fsm.enter_hold(
                q_lock,
                grip_hold_ref,
                now_s=now_s,
                wall_s=wall_s,
                reason="正在执行防刮桌 3 航点平滑回 REST...",
                outcome_if_rl="MANUAL_STOP",
            )
            self._workflow_stage = "prepare"
            self._rl_substate = ""
            is_sim_holding = bool(payload.get("_sim_paddle_grasped", False)) if is_sim else False
            keep_closed = bool(self._prepare_method == "manual" or self._juggle_tape_confirmed)
            self._retract.start(
                q_cur_deg,
                grip_cur_pct,
                is_sim_holding_paddle=is_sim_holding,
                open_gripper_first=(not is_sim) and (not keep_closed),
                keep_gripper_closed=keep_closed,
            )
            self._retract_torque_off_on_done = (not is_sim) and bool(payload.get("torque_off_on_done", True))
            msg = "🏠 已启动防刮桌 3 航点平滑回 REST 位姿（可随时按紧急停止中止）..."
            with self._state_lock:
                self._snapshot["workflow_stage"] = "prepare"
                self._snapshot["prepare_started"] = False
                self._snapshot["rl_policy_enabled"] = False
                self._snapshot["rl_substate"] = ""
                self._snapshot["q_prepare_deg"] = None
                self._snapshot["estop_active"] = False
                self._snapshot["retract_state"] = self._retract.status_dict()
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "complete_prepare":
            if not caps.can_complete_prepare:
                return (
                    False,
                    "无法完成 Prepare：" + "；".join(caps.complete_prepare_blockers),
                    list(caps.complete_prepare_blockers),
                )
            self._ramp_queue.clear()
            self._clear_blade_anchor()
            self._clear_auto_level_state()
            q_lock = np.asarray(payload.get("_q_hold_ref_deg", q_cur_deg), dtype=np.float64)
            self.fsm.enter_hold(
                q_lock,
                grip_hold_ref,
                now_s=now_s,
                wall_s=wall_s,
                reason="Prepare Complete · 已锁定当前姿态并进入 RL Mode",
            )
            if self._torque_on_since is None:
                self._torque_on_since = now_s

            q_prepare_tgt = q_lock.copy()
            substate = "paused"
            msg = "✓ Prepare 已完成！已锁定当前姿态进入 RL Mode（定住不动），点击「Start RL Mode」启动策略。"

            # CRITICAL REAL-ROBOT FIX (v0.7.0):
            # Never auto-level a real paddle against the uncalibrated static +24.17 deg XML!
            # Only run automatic wrist leveling on SIM (where _live_blade_fk is exact) OR when REAL
            # has an explicit saved bench_level_calib.json!
            allow_auto_level = (
                self.cfg.prepare_auto_level_on_complete
                and (not bool(payload.get("skip_auto_level", False)))
                and (self.cfg.mode == "sim" or self._bench_calib_loaded)
            )
            if allow_auto_level:
                lvl_status, q_leveled, lvl_meta = self.leveler.solve_wrist_level(
                    q_cur_deg,
                    q_cmd_deg=q_lock,
                    live_blade_fk=payload.get("_live_blade_fk"),
                    deadband_deg=float(self.cfg.prepare_auto_level_deadband_deg),
                    max_tilt_deg=float(self.cfg.prepare_auto_level_max_tilt_deg),
                    min_z_mm=float(self.cfg.prepare_auto_level_min_z_mm),
                    max_wrist_delta_deg=float(self.cfg.prepare_auto_level_max_wrist_delta_deg),
                    target_max_tilt_deg=float(self.cfg.posture_warn_tilt_deg),
                )
                if lvl_status == "leveled":
                    pts = self.leveler.cosine_ramp(
                        q_lock,
                        q_leveled,
                        fps=self.cfg.fps,
                        max_speed_rad_s=float(self.cfg.prepare_auto_level_max_speed_rad_s),
                    )
                    for pt in pts:
                        self._ramp_queue.append(pt)
                    q_prepare_tgt = q_leveled.copy()
                    self._auto_leveling_prepare = True
                    self._auto_level_total_ticks = len(pts)
                    self._auto_level_pending_trim = True
                    self._auto_level_trim_passes = 0
                    self._auto_level_settle_s = 0.0
                    self._auto_level_base_q_deg = q_lock.copy()
                    substate = "leveling_prepare"
                    msg = (
                        f"✓ Prepare 已完成！正在仅动腕部平滑调平拍面（{float(lvl_meta['before_tilt_deg']):.1f}° → "
                        f"{float(lvl_meta['after_tilt_deg']):.1f}°），到位后点击「Start RL Mode」启动策略。"
                    )
                elif lvl_status == "skipped":
                    reason = str(lvl_meta.get("reason") or "不满足自动调平安全条件")
                    msg = f"✓ Prepare 已完成（{reason}）。机械臂已原地定住，如需重摆可点底部「停止并结束」。"

            self._q_prepare_deg = q_prepare_tgt.copy()
            self._grip_prepare_pct = float(grip_hold_ref)
            self._sag_cal_done_for_prepare = False
            self._workflow_stage = "rl"
            self._rl_policy_enabled = False
            self._returning_to_prepare = False
            self._rl_safety_locked = False
            self._rl_substate = substate
            self._rl_rearm_clear_s = 0.0
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["workflow_stage"] = "rl"
                self._snapshot["rl_policy_enabled"] = False
                self._snapshot["rl_substate"] = substate
                self._snapshot["auto_level_progress"] = 0.0
                self._snapshot["q_prepare_deg"] = [round(float(x), 2) for x in self._q_prepare_deg]
                self._snapshot["mode"] = self.fsm.mode.value
                self._snapshot["can_teleop"] = False
                self._snapshot["can_cartesian"] = False
                self._snapshot["cartesian_allowed"] = False
                self._snapshot["can_level"] = False
                self._snapshot["can_start_rl_mode"] = True
                self._snapshot["can_cancel_rl_mode"] = False
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "start_rl_mode":
            if self._workflow_stage != "rl":
                m = "当前不在 RL Mode，请先在 Prepare Mode 点击「Prepare Complete」。"
                return False, m, [m]
            if self._rl_policy_enabled:
                return True, "RL 策略已在运行中（有球即动，无球恢复 Prepare 姿态）。", []
            if not caps.can_start_rl_mode:
                m = "当前硬件/供电/视觉状态不满足启动 RL 策略条件，请检查安全状态。"
                return False, m, [m]
            was_auto_leveling = bool(
                self._auto_leveling_prepare and (len(self._ramp_queue) > 0 or self._auto_level_pending_trim)
            )
            keep_pending_trim = bool(self._auto_level_pending_trim)
            keep_trim_passes = int(self._auto_level_trim_passes)
            keep_base_q = self._auto_level_base_q_deg.copy() if self._auto_level_base_q_deg is not None else None
            self._clear_auto_level_state()
            self._ramp_queue.clear()
            if self.est_runner is not None:
                self.est_runner.reset()
            self._trail_mm.clear()
            self._rl_policy_enabled = True
            self._rl_safety_locked = False
            self._low_v_consec = 0
            self._rl_rearm_clear_s = 0.0
            q_prep = self._q_prepare_deg.copy() if self._q_prepare_deg is not None else self.fsm.q_hold_deg.copy()
            self._q_prepare_deg = q_prep.copy()
            diff_prep = float(np.max(np.abs(self.fsm.q_hold_deg - q_prep)))
            if was_auto_leveling or diff_prep > 2.0:
                if diff_prep > 0.35:
                    for pt in self.leveler.cosine_ramp(
                        self.fsm.q_hold_deg,
                        q_prep,
                        fps=self.cfg.fps,
                        max_speed_rad_s=float(self.cfg.prepare_auto_level_max_speed_rad_s),
                    ):
                        self._ramp_queue.append(pt)
                if was_auto_leveling and keep_pending_trim:
                    self._auto_level_pending_trim = True
                    self._auto_level_trim_passes = keep_trim_passes
                    self._auto_level_settle_s = 0.0
                    self._auto_level_base_q_deg = keep_base_q
                self._returning_to_prepare = True
                self._rl_substate = "returning_prepare"
                msg = (
                    "▶ 已启动 RL Mode：正在完成腕部平滑调平，到位后自动校准并待球就绪！"
                    if was_auto_leveling
                    else "▶ 已启动 RL Mode：正在平滑回到 Prepare 姿态，到位后放球即动！"
                )
                self.fsm._last_event = msg
            else:
                self._returning_to_prepare = False
                if self._sag_cal_done_for_prepare:
                    ok, msg = self.fsm.rearm_rl_fast(q_prep, now_s=now_s)
                    self._rl_substate = "armed" if ok else "paused"
                else:
                    ok, msg = self.fsm.start_rl(q_prep, now_s=now_s)
                    self._rl_substate = "sag_cal" if ok else "paused"
                if not ok:
                    self._rl_policy_enabled = False
                    return False, msg, [msg]
                msg = "▶ 已启动 RL Mode：拍面识别到白球即刻平衡，无球时自动恢复 Prepare 姿态！"
                self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["rl_policy_enabled"] = True
                self._snapshot["rl_substate"] = self._rl_substate
                self._snapshot["auto_level_progress"] = 0.0
                self._snapshot["mode"] = self.fsm.mode.value
                self._snapshot["can_start_rl_mode"] = False
                self._snapshot["can_cancel_rl_mode"] = True
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "cancel_rl_mode":
            if self._workflow_stage != "rl":
                m = "当前不在 RL Mode。"
                return False, m, [m]
            if self._estop_active or self._retract.active:
                m = "当前处于急停或回位状态。"
                return False, m, [m]
            self._ramp_queue.clear()
            self._clear_auto_level_state()
            self._rl_policy_enabled = False
            self._returning_to_prepare = False
            self._rl_rearm_clear_s = 0.0
            q_lock = np.asarray(payload.get("_q_hold_ref_deg", q_cur_deg), dtype=np.float64)
            self.fsm.enter_hold(
                q_lock,
                grip_hold_ref,
                now_s=now_s,
                wall_s=wall_s,
                reason="Cancel RL Mode · 恢复定住不动",
                outcome_if_rl="MANUAL_STOP",
            )
            self._rl_substate = "paused"
            msg = "⏹ 已取消 RL Mode：机械臂已原地定住不动（HOLD）。"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["rl_policy_enabled"] = False
                self._snapshot["rl_substate"] = "paused"
                self._snapshot["mode"] = self.fsm.mode.value
                self._snapshot["can_start_rl_mode"] = True
                self._snapshot["can_cancel_rl_mode"] = False
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "rl_rearm":
            if self._workflow_stage != "rl" or self._estop_active or self._retract.active:
                m = "当前不在可重新待球的 RL 模式。"
                return False, m, [m]
            if self.fsm.mode in (HarnessMode.RL_ARMED, HarnessMode.RL_ACTIVE):
                return True, "当前已处于 RL 待球/平衡状态。", []
            if self.est_runner is not None:
                self.est_runner.reset()
            self._trail_mm.clear()
            q_prep = self._q_prepare_deg.copy() if self._q_prepare_deg is not None else self.fsm.q_hold_deg.copy()
            ok, msg = self.fsm.rearm_rl_fast(q_prep, now_s=now_s)
            if ok:
                self._rl_policy_enabled = True
                self._rl_safety_locked = False
                self._returning_to_prepare = False
                self._rl_substate = "armed"
                self._rl_rearm_clear_s = 0.0
            return ok, msg, ([] if ok else [msg])

        if cmd == "set_prepare_method":
            method = str(payload.get("method", "")).strip().lower()
            if method == "vla":
                m = "VLA 自动抓拍模式暂未开放，敬请期待。"
                return False, m, [m]
            if method not in ("manual", "teleop"):
                m = f"不支持的 Prepare 方式：{method}"
                return False, m, [m]
            if self._workflow_stage != "prepare" or self._retract.active or self._lift.active:
                m = "仅可在静止 Prepare Mode 阶段切换装拍方式。"
                return False, m, [m]
            is_sim = self.cfg.mode == "sim"
            if method == "manual":
                # Manual mode is strictly unpowered (Torque OFF)!
                # On real hardware, if already powered on mid-air, require explicit hand_supported=True before dropping torque.
                if (not is_sim) and self.fsm.torque_enabled and (not bool(payload.get("hand_supported", False))):
                    m = "真机当前处于上电状态！切回 Manual（未上电卸力）前请先单手托稳机械臂与球拍并确认。"
                    return False, m, [m]
                self._ramp_queue.clear()
                self._clear_auto_level_state()
                self._prepare_started = False
                self._prepare_method = "manual"
                self.cfg.prepare_method = "manual"
                self.fsm.request_torque_off(hand_supported=True)
                self._torque_on_since = None
                if not is_sim:
                    self._force_torque_release_pending = True
                    self._torque_hw_off_evt.clear()
                msg = "🖐️ 已切至 Manual 模式（未上电 Torque OFF）：正在硬件核验 6 颗舵机全部卸力，请手工装拍/贴胶带后点「Lock & Lift to Ready」。"
            else:
                self._prepare_method = "teleop"
                self.cfg.prepare_method = "teleop"
                msg = "🕹️ 已切至 Teleop 主臂遥操模式（上电前仍须通过安全检测，点击「Start Teleop」启动）。"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["prepare_method"] = self._prepare_method
                self._snapshot["mode"] = self.fsm.mode.value
                self._snapshot["torque_enabled"] = self.fsm.torque_enabled
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "lock_and_lift_to_ready":
            if self._workflow_stage != "prepare":
                m = "当前不在 Prepare Mode。"
                return False, m, [m]
            if not caps.can_lock_and_lift:
                return (
                    False,
                    "上电前安全检测未通过，禁止上电：" + "；".join(caps.lock_and_lift_blockers),
                    list(caps.lock_and_lift_blockers),
                )
            self._ramp_queue.clear()
            self._clear_blade_anchor()
            self._clear_auto_level_state()
            self._prepare_started = True
            self._prepare_method = "manual"
            self.cfg.prepare_method = "manual"
            # Zero-jump lock at exact current encoder angle, then launch 4-stage anti-scrape lift to calibrated Ready!
            self.fsm.enter_hold(
                q_cur_deg,
                grip_cur_pct,
                now_s=now_s,
                wall_s=wall_s,
                reason="上电体检通过 · 原地零跳变锁稳并平滑抬升至 Ready",
            )
            if self._torque_on_since is None:
                self._torque_on_since = now_s
            q_lift_tgt = self._effective_lift_ready_q_deg()
            self._lift.start(q_cur_deg, grip_cur_pct, ready_q_deg=q_lift_tgt)
            cal_note = "（已加载本机水平零位标定）" if self._bench_calib_loaded else ("（真机高裕度屈肘位）" if self.cfg.mode == "real" else "")
            msg = f"🔒 上电体检全部通过！已原地零跳变上电锁稳，正在防刮桌平滑抬升至 Ready 位姿{cal_note}..."
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["mode"] = self.fsm.mode.value
                self._snapshot["torque_enabled"] = True
                self._snapshot["prepare_started"] = True
                self._snapshot["lift_state"] = self._lift.status_dict()
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "level_trim":
            can_trim = (
                self.fsm.mode == HarnessMode.HOLD
                and self.fsm.torque_enabled
                and (not self.cfg.dry_run)
                and (not self._estop_active)
                and (not self._retract.active)
                and (not self._lift.active)
                and (not self._rl_policy_enabled)
            )
            if not can_trim:
                m = "仅可在已上电定住（HOLD / RL 暂停态）且未运行策略时执行水平微调。"
                return False, m, [m]
            dp = float(payload.get("dpitch_deg", 0.0))
            dr = float(payload.get("droll_deg", 0.0))
            dz = float(payload.get("dz_mm", 0.0))
            q_base = self._ramp_queue[-1].copy() if self._ramp_queue else self.fsm.q_hold_deg.copy()
            ok, q_tgt, msg = self.leveler.solve_level_trim(q_base, dpitch_deg=dp, droll_deg=dr, dz_mm=dz)
            if not ok:
                return False, msg, [msg]
            pts = self.leveler.cosine_ramp(q_base, q_tgt, fps=self.cfg.fps, max_speed_rad_s=0.35)
            self._ramp_queue.clear()
            for pt in pts:
                self._ramp_queue.append(pt)
            self._q_prepare_deg = q_tgt.copy()
            self._sag_cal_done_for_prepare = False
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["q_prepare_deg"] = [round(float(x), 2) for x in self._q_prepare_deg]
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "save_level_ready":
            can_save = (
                self.fsm.mode == HarnessMode.HOLD
                and self.fsm.torque_enabled
                and (not self.cfg.dry_run)
                and (not self._estop_active)
                and (not self._retract.active)
                and (not self._lift.active)
            )
            if not can_save:
                m = "请先让机械臂上电定住并微调至肉眼水平后再保存水平零位。"
                return False, m, [m]
            q_ref = self._ramp_queue[-1].copy() if self._ramp_queue else np.asarray(q_cur_deg, dtype=np.float64)[:5]
            cal = self._save_bench_level_calib(q_ref)
            self._q_prepare_deg = q_ref.copy()
            self.fsm.q_hold_deg = q_ref.copy()
            self.fsm.q_home_deg = q_ref.copy()
            self._sag_cal_done_for_prepare = False
            msg = (
                f"✓ 已保存当前姿态为本机水平零位（夹拍角≈{cal['grasp_pitch_in_jaws_deg']:.1f}°, "
                f"腕滚={cal['wrist_roll_level_deg']:.1f}°，后续 Lock & Lift 与 RL 将直接以此水平位为基准）。"
            )
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["bench_calib_loaded"] = True
                self._snapshot["bench_calib"] = dict(cal)
                self._snapshot["q_prepare_deg"] = [round(float(x), 2) for x in self._q_prepare_deg]
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "reset_level_ready":
            if self.cfg.mode == "real":
                p = Path(self.cfg.bench_calib_path)
                if p.is_file():
                    try:
                        p.unlink()
                    except Exception:
                        pass
            self._bench_calib = {}
            self._bench_calib_loaded = False
            self._vision_zero_offset_mm[:] = 0.0
            self.leveler.set_tool_calibration(0.0, 0.0)
            msg = "已恢复默认 Ready 姿态与零位标定。"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["bench_calib_loaded"] = False
                self._snapshot["bench_calib"] = {}
                self._snapshot["vision_zero_offset_mm"] = [0.0, 0.0]
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "calibrate_vision_center":
            if bool(payload.get("reset", False)):
                self._vision_zero_offset_mm[:] = 0.0
                msg = "已清零视觉中心微偏 (0.0, 0.0) mm。"
            else:
                if not self._last_raw_ball_vis:
                    m = "未在拍面检测到白球，请将白球静止放于拍面正中心后再点击视觉校零。"
                    return False, m, [m]
                off = np.clip(self._last_raw_ball_uv_mm.copy(), -20.0, 20.0)
                self._vision_zero_offset_mm = off
                if self._bench_calib_loaded:
                    self._bench_calib["vision_zero_offset_mm"] = [round(float(x), 1) for x in off]
                    if self.cfg.mode == "real":
                        p = Path(self.cfg.bench_calib_path)
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(json.dumps(self._bench_calib, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                msg = f"✓ 已将当前球位 ({off[0]:+.1f}, {off[1]:+.1f}) mm 设为视觉中心零点。"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["vision_zero_offset_mm"] = [round(float(x), 1) for x in self._vision_zero_offset_mm]
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "set_rl_task_mode":
            task = str(payload.get("task_mode", "balance")).strip().lower()
            if task not in ("balance", "juggle"):
                m = f"不支持的 RL 任务模式：{task}"
                return False, m, [m]
            if self.fsm.mode in (HarnessMode.RL_ACTIVE, HarnessMode.RL_ARMED):
                m = "请先点击「Cancel RL Mode」停止当前运行后再切换 Balance / 击球模式。"
                return False, m, [m]
            self.cfg.rl_task_mode = task
            self.juggle_supervisor.reset()
            msg = (
                "⚖️ 已切换为 RL Mode · Balance（平衡模式 · 无需胶带 · V3 Quiet-5V 策略）。"
                if task == "balance"
                else "🏓 已切换为 RL Mode · 击球/颠球模式（5–15 cm 原地轻颠 · 需胶带加固握柄）。"
            )
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["rl_task_mode"] = task
                self._snapshot["juggle_status"] = self.juggle_supervisor.status_dict()
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "set_juggle_sensor_mode":
            sm = str(payload.get("sensor_mode", "wrist_only")).strip().lower()
            if sm not in ("wrist_only", "wrist_top_fusion"):
                m = f"不支持的感知融合模式：{sm}"
                return False, m, [m]
            self.cfg.juggle_sensor_mode = sm
            self.juggle_supervisor.reset()
            msg = (
                "👁️ 颠球感知已切为：单腕摄模式（Wrist Only）"
                if sm == "wrist_only"
                else "👁️+📷 颠球感知已切为：腕摄 + 顶部俯视双摄融合（高空自动桥接盲区）"
            )
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["juggle_sensor_mode"] = sm
                self._snapshot["juggle_status"] = self.juggle_supervisor.status_dict()
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "select_balance_policy":
            if self.fsm.mode in (HarnessMode.RL_ACTIVE, HarnessMode.RL_ARMED):
                m = "请先停止当前 RL 运行后再切换平衡策略。"
                return False, m, [m]
            key = str(payload.get("key", "")).strip()
            hit = next((x for x in self._balance_catalog if x["key"] == key), None)
            if hit is None:
                m = f"未找到平衡策略：{key}"
                return False, m, [m]
            try:
                self.ctrl = load_controller_v2(hit["path"])
                self._active_balance_key = key
                self.juggle_supervisor.balance_policy_fn = lambda obs34: controller_action_v2(self.ctrl, obs34)
                self.fsm.policy_fn = lambda obs34: controller_action_v2(self.ctrl, obs34)
            except Exception as exc:
                m = f"加载平衡策略失败：{exc}"
                return False, m, [m]
            msg = f"⚖️ 已切换平衡策略：{hit['label']}"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["active_balance_policy"] = self._active_balance_key
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "select_juggle_policy":
            if self.fsm.mode in (HarnessMode.RL_ACTIVE, HarnessMode.RL_ARMED):
                m = "请先停止当前 RL 运行后再切换颠球策略。"
                return False, m, [m]
            key = str(payload.get("key", "")).strip()
            hit = next((x for x in self._juggle_catalog if x["key"] == key), None)
            if hit is None:
                m = f"未找到颠球策略：{key}"
                return False, m, [m]
            try:
                self.ctrl_juggle = load_controller_v2(hit["path"])
                self._active_juggle_key = key
                odim = int(getattr(self.ctrl_juggle, "obs_dim", 38))
                self.juggle_supervisor.set_juggle_policy(
                    lambda obs_j: controller_action_v2(self.ctrl_juggle, obs_j),
                    obs_dim=odim,
                    reset_fn=self.ctrl_juggle.reset_hidden,
                )
                if odim == 41:
                    self.cfg.juggle_sensor_mode = "wrist_top_fusion"
            except Exception as exc:
                m = f"加载颠球策略失败：{exc}"
                return False, m, [m]
            msg = f"🏓 已切换颠球策略：{hit['label']}"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["active_juggle_policy"] = self._active_juggle_key
                self._snapshot["juggle_policy_available"] = True
                self._snapshot["juggle_sensor_mode"] = str(self.cfg.juggle_sensor_mode)
                self._snapshot["juggle_status"] = self.juggle_supervisor.status_dict()
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "set_juggle_rhythm":
            rhy = str(payload.get("rhythm", "steady_pop")).strip().lower()
            if rhy not in ("steady_pop", "rhythm_juggle"):
                m = f"不支持的颠球节奏：{rhy}"
                return False, m, [m]
            self.cfg.juggle_rhythm = rhy
            msg = (
                "已切换颠球节奏：稳-拍-接-稳循环（Steady Pop · 单腕摄最稳）"
                if rhy == "steady_pop"
                else "已切换颠球节奏：先稳后连颠 + 偏心自动切平衡救球（Rhythm Juggle）"
            )
            with self._state_lock:
                self._snapshot["juggle_rhythm"] = rhy
                self._snapshot["juggle_status"] = self.juggle_supervisor.status_dict()
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "confirm_juggle_tape":
            self._juggle_tape_confirmed = bool(payload.get("confirmed", False))
            msg = (
                "✓ 已确认球拍握柄已加绕静电/防滑胶带保护。"
                if self._juggle_tape_confirmed
                else "已取消颠球胶带加固确认。"
            )
            with self._state_lock:
                self._snapshot["juggle_tape_confirmed"] = self._juggle_tape_confirmed
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "teleop":
            if not caps.can_teleop:
                return False, "无法启动遥操 (Start Teleop)：" + "；".join(caps.teleop_blockers), list(caps.teleop_blockers)
            if not self.fsm.torque_enabled:
                # Universal Pre-Power-On Gate before energizing motors for Teleop!
                if not caps.can_power_on:
                    return (
                        False,
                        "上电前安全检测未通过，无法上电启动遥操：" + "；".join(caps.power_on_blockers),
                        list(caps.power_on_blockers),
                    )
            self._prepare_method = "teleop"
            self.cfg.prepare_method = "teleop"
            self._ramp_queue.clear()
            self._clear_blade_anchor()
            self._prepare_stable_s = 0.0
            # Soft-catchup teleop (<= 36 deg/s) replaces the old 15-deg alignment wall so Prepare never deadlocks!
            ok, msg = self.fsm.enter_teleop(
                q_cur_deg,
                grip_cur_pct,
                leader_deg=leader_deg,
                allow_align_bypass=True,
            )
            if ok:
                self._prepare_started = True
                if self._torque_on_since is None:
                    self._torque_on_since = now_s
                with self._state_lock:
                    self._snapshot["mode"] = self.fsm.mode.value
                    self._snapshot["prepare_started"] = True
                    self._snapshot["can_cartesian"] = False
                    self._snapshot["cartesian_allowed"] = False
                    self._snapshot["can_level"] = False
                    self._snapshot["can_run_rl"] = False
                    self._snapshot["event_msg"] = msg
            return ok, msg, ([] if ok else [msg])

        if cmd == "hold":
            if self.cfg.dry_run:
                m = "当前为只读体检模式 (Dry-Run)，禁止上电定住电机。"
                return False, m, [m]
            if self._hw_fault:
                m = f"硬件通信异常（{self._hw_fault_msg or '串口断连'}），已停止电机写入，请检查硬件后重连或切回 SIM。"
                return False, m, [m]
            if (not self.fsm.torque_enabled) and (not caps.can_power_on):
                # Allow hold only when hardware voltage/temp/encoder/safety checks pass!
                hard_blockers = [b for b in caps.power_on_blockers if ("红胶皮" not in b and "主臂" not in b)]
                if hard_blockers:
                    return False, "上电前安全检测未通过，禁止上电：" + "；".join(hard_blockers), hard_blockers
            if self._retract.active:
                self._retract.cancel("已中止回 REST 并原地定住 (HOLD)")
                self._retract_torque_off_on_done = False
            if self._lift.active:
                self._lift.cancel("已中止 Lock & Lift 抬升并原地定住 (HOLD)")
            self._ramp_queue.clear()
            self._clear_auto_level_state()
            self._prepare_stable_s = 0.0
            if self._workflow_stage == "rl":
                self._rl_policy_enabled = False
                self._returning_to_prepare = False
                self._rl_substate = "paused"
            # Keep last commanded Goal_Position & gripper bite when torque was already ON -> ZERO sag/slip!
            q_lock = np.asarray(payload.get("_q_hold_ref_deg", q_cur_deg), dtype=np.float64)
            ok, msg = self.fsm.enter_hold(q_lock, grip_hold_ref, now_s=now_s, wall_s=wall_s, reason="Operator HOLD")
            if ok:
                if self._torque_on_since is None:
                    self._torque_on_since = now_s
                with self._state_lock:
                    self._snapshot["mode"] = self.fsm.mode.value
                    self._snapshot["can_cartesian"] = (not self.cfg.dry_run) and (self._workflow_stage != "rl") and (not self._estop_active)
                    self._snapshot["cartesian_allowed"] = self._snapshot["can_cartesian"]
                    self._snapshot["event_msg"] = msg
            return ok, msg, ([] if ok else [msg])

        if cmd == "run_rl":
            if self._workflow_stage == "rl" and self.fsm.mode in (HarnessMode.RL_ARMED, HarnessMode.RL_ACTIVE):
                return True, "已处于 RL 平衡模式。", []
            if not caps.can_run_rl:
                return False, "无法开启 RL 平衡：" + "；".join(caps.rl_blockers), list(caps.rl_blockers)
            self._ramp_queue.clear()
            self._clear_blade_anchor()
            if self.est_runner is not None:
                self.est_runner.reset()
            self._trail_mm.clear()
            # Preserve exact q_hold_deg (which already includes gravity-sag feed-forward!) during RL_ARMED!
            ok, msg = self.fsm.start_rl(self.fsm.q_hold_deg, now_s=now_s, gate_blockers=caps.rl_blockers)
            if ok:
                self._q_prepare_deg = self.fsm.q_hold_deg.copy()
                self._grip_prepare_pct = float(grip_cur_pct)
                self._sag_cal_done_for_prepare = False
                self._workflow_stage = "rl"
                self._rl_policy_enabled = True
                self._returning_to_prepare = False
                self._rl_substate = "sag_cal"
                self._rl_safety_locked = False
                self._prepare_stable_s = 0.0
                self._rl_rearm_clear_s = 0.0
                with self._state_lock:
                    self._snapshot["workflow_stage"] = "rl"
                    self._snapshot["rl_policy_enabled"] = True
                    self._snapshot["rl_substate"] = "sag_cal"
                    self._snapshot["q_prepare_deg"] = [round(float(x), 2) for x in self._q_prepare_deg]
                    self._snapshot["mode"] = self.fsm.mode.value
                    self._snapshot["can_teleop"] = False
                    self._snapshot["can_cartesian"] = False
                    self._snapshot["cartesian_allowed"] = False
                    self._snapshot["can_level"] = False
                    self._snapshot["can_run_rl"] = False
                    self._snapshot["event_msg"] = msg
            return ok, msg, ([] if ok else [msg])

        if cmd in ("torque_off", "force_release_torque"):
            if self.cfg.dry_run:
                m = "当前为只读体检模式 (Dry-Run)，舵机未上电。"
                return False, m, [m]
            is_force = cmd == "force_release_torque"
            self._retract.cancel("已卸载力矩")
            self._retract_torque_off_on_done = False
            self._lift.cancel("已卸载力矩")
            self._ramp_queue.clear()
            self._clear_blade_anchor()
            self._clear_auto_level_state()
            hand_ok = bool(payload.get("hand_supported", False))
            if is_force and self.cfg.mode == "real" and self.fsm.torque_enabled and (not hand_ok):
                m = "安全拦截：当前处于上电态，请先用手托稳机械臂与球拍并勾选确认后再执行强制全臂卸力！"
                return False, m, [m]
            ok, msg = self.fsm.request_torque_off(hand_supported=(hand_ok or (is_force and not self.fsm.torque_enabled)))
            if ok:
                self._torque_on_since = None
                self._workflow_stage = "prepare"
                self._rl_substate = ""
                self._estop_active = False
                self._prepare_stable_s = 0.0
                self._torque_off_error = ""
                if self.cfg.mode == "real":
                    # Always force a hardware sweep + readback regardless of cached torque_hw_on!
                    self._force_torque_release_pending = True
                    self._torque_hw_off_evt.clear()
                    msg = "⚡ 正在对 ID 1–6 执行容错硬件卸力并读回确认..." if is_force else msg
                with self._state_lock:
                    self._snapshot["workflow_stage"] = "prepare"
                    self._snapshot["rl_substate"] = ""
                    self._snapshot["estop_active"] = False
                    self._snapshot["mode"] = self.fsm.mode.value
                    self._snapshot["can_cartesian"] = False
                    self._snapshot["cartesian_allowed"] = False
                    self._snapshot["can_level"] = False
                    self._snapshot["can_run_rl"] = False
                    # In REAL mode, wait until physical safe_disable_torque_all() confirms torque OFF!
                    if self.cfg.mode != "real":
                        self._snapshot["torque_enabled"] = False
                        self._snapshot["motor_torque_on"] = [False] * 6
                        self._torque_hw_off_evt.set()
                    self._snapshot["event_msg"] = msg
            return ok, msg, ([] if ok else [msg])

        if cmd == "cartesian_nudge":
            if not caps.can_cartesian:
                return False, "无法笛卡尔微调：" + "；".join(caps.cartesian_blockers), list(caps.cartesian_blockers)
            dpitch = float(payload.get("dpitch_deg", 0.0))
            droll = float(payload.get("droll_deg", 0.0))
            has_tilt = abs(dpitch) > 1e-6 or abs(droll) > 1e-6
            if has_tilt and not caps.can_level:
                return False, "无法调整拍面倾角：" + "；".join(caps.level_blockers), list(caps.level_blockers)
            q_start = self._ramp_queue[-1] if self._ramp_queue else self.fsm.q_hold_deg.copy()
            if caps.paddle_grasped:
                ok, q_end, msg = self.leveler.solve_nudge(
                    q_start,
                    dx_m=float(payload.get("dx_mm", 0.0)) * 1e-3,
                    dy_m=float(payload.get("dy_mm", 0.0)) * 1e-3,
                    dz_m=float(payload.get("dz_mm", 0.0)) * 1e-3,
                    dpitch_deg=dpitch,
                    droll_deg=droll,
                )
            else:
                ok, q_end, msg = self.leveler.solve_gripper_nudge(
                    q_start,
                    dx_m=float(payload.get("dx_mm", 0.0)) * 1e-3,
                    dy_m=float(payload.get("dy_mm", 0.0)) * 1e-3,
                    dz_m=float(payload.get("dz_mm", 0.0)) * 1e-3,
                )
            if ok:
                self._prepare_stable_s = 0.0
                for pt in self.leveler.cosine_ramp(q_start, q_end, fps=self.cfg.fps, max_speed_rad_s=0.35):
                    self._ramp_queue.append(pt)
            return ok, msg, ([] if ok else [msg])

        if cmd == "level_paddle":
            if not caps.can_level:
                return False, "无法一键调平：" + "；".join(caps.level_blockers), list(caps.level_blockers)
            q_start = self._ramp_queue[-1] if self._ramp_queue else self.fsm.q_hold_deg.copy()
            # Use ACTUAL measured blade orientation (captures 5V gravity sag + grasp skew!)
            fk = payload.get("_live_blade_fk") or self.leveler.blade_fk(q_cur_deg)
            ok, q_end, msg = self.leveler.solve_nudge(
                q_start,
                dpitch_deg=-float(fk["pitch_deg"]),
                droll_deg=-float(fk["roll_deg"]),
            )
            if not ok:
                # Fallback to safe wrist-only leveling when large tilt exceeds 5-DoF 15-deg IK cap
                w_st, q_w_end, w_meta = self.leveler.solve_wrist_level(
                    q_cur_deg,
                    q_cmd_deg=q_start,
                    live_blade_fk=payload.get("_live_blade_fk"),
                    deadband_deg=0.5,
                    max_tilt_deg=float(self.cfg.prepare_auto_level_max_tilt_deg),
                    min_z_mm=float(self.cfg.prepare_auto_level_min_z_mm),
                    max_wrist_delta_deg=float(self.cfg.prepare_auto_level_max_wrist_delta_deg),
                )
                if w_st in ("leveled", "already_level"):
                    ok, q_end = True, q_w_end
                    msg = str(w_meta.get("reason") or "仅动腕部平滑调平完成")
            if ok:
                self._prepare_stable_s = 0.0
                for pt in self.leveler.cosine_ramp(q_start, q_end, fps=self.cfg.fps, max_speed_rad_s=0.35):
                    self._ramp_queue.append(pt)
                return True, f"正在平滑调平拍面 (Pitch {-float(fk['pitch_deg']):+.1f}°, Roll {-float(fk['roll_deg']):+.1f}°)。", []
            return False, msg, [msg]

        if cmd == "set_mapper":
            mt = str(payload.get("mapper_type", "poly2")).lower()
            if mt not in ("poly2", "mlp", "cnn_v3"):
                return False, f"Unsupported mapper_type: {mt}", []
            if mt == "poly2" and self.poly2 is None:
                return False, "poly2_mapper.json not found.", []
            if mt == "mlp" and self.est_runner is None:
                return False, "estimator_v2.pt not found.", []
            if mt == "cnn_v3" and self.cnn_v3_runner is None:
                return False, "vision_net_v3.pt not found.", []
            self.cfg.mapper_type = mt
            if self.est_runner is not None:
                self.est_runner.reset()
            if self.cnn_v3_runner is not None:
                self.cnn_v3_runner.reset()
            return True, f"Switched vision mapper to {mt.upper()}.", []

        if cmd == "set_options":
            if "auto_stop_at_10s" in payload:
                self.cfg.auto_stop_at_10s = bool(payload["auto_stop_at_10s"])
            if "max_rl_s" in payload:
                self.cfg.max_rl_s = float(np.clip(float(payload["max_rl_s"]), 5.0, 60.0))
            return True, f"Options updated (auto_stop_10s={self.cfg.auto_stop_at_10s}, max_rl_s={self.cfg.max_rl_s:.0f}s).", []

        return False, f"Unknown command: {cmd}", []

    def _step_workflow_supervisor(
        self,
        *,
        dt: float,
        now_s: float,
        wall_s: float,
        q_meas_deg: np.ndarray,
        qd_meas_deg: np.ndarray,
        grip_meas_pct: float,
        q_hold_ref_deg: np.ndarray,
        blade_fk_eval: dict[str, float] | None,
        caps: CapabilityReport,
        out: Any,
        vis_ok: bool,
        blade_found: bool,
        wrist_cam_ok: bool,
        min_v: float,
        max_t: float,
        dragging_3d: bool = False,
    ) -> None:
        """Explicit 3-step workflow supervisor:
        - Prepare Mode: NEVER auto-switches to RL; operator clicks `Start Teleop` -> `Prepare Complete`.
        - RL Mode:
          * `rl_policy_enabled == False` -> stays strictly stationary (`paused` / HOLD).
          * `rl_policy_enabled == True` -> ball present -> `RL_ACTIVE`; ball leaves -> smoothly returns
            to saved `q_prepare_deg`, settles briefly on clean blade, then automatically re-arms `RL_ARMED`.
        """
        if self._estop_active or self._retract.active or self.cfg.dry_run or self._hw_fault:
            self._prepare_stable_s = 0.0
            self._rl_rearm_clear_s = 0.0
            return

        # ---- Stage A: Prepare Mode (strictly manual Prepare Complete; zero auto-RL jump!) ----
        if self._workflow_stage == "prepare":
            self._rl_substate = ""
            self._rl_policy_enabled = False
            self._returning_to_prepare = False
            self._prepare_stable_s = 0.0
            self._rl_rearm_clear_s = 0.0
            return

        # ---- Stage B: RL Mode (2-button Start RL Mode / Cancel RL Mode) ----
        if self._workflow_stage == "rl":
            self._prepare_stable_s = 0.0
            if not self._rl_policy_enabled:
                if self._auto_leveling_prepare:
                    if len(self._ramp_queue) > 0:
                        self._rl_substate = "leveling_prepare"
                    else:
                        trim_state = self._maybe_enqueue_auto_level_trim(
                            dt=dt,
                            q_meas_deg=q_meas_deg,
                            qd_meas_deg=qd_meas_deg,
                            q_hold_ref_deg=q_hold_ref_deg,
                            blade_fk_eval=blade_fk_eval,
                        )
                        if trim_state in ("settling", "trimming"):
                            self._rl_substate = "leveling_prepare"
                        else:
                            self._clear_auto_level_state()
                            if self._q_prepare_deg is not None:
                                self.fsm.q_hold_deg = self._q_prepare_deg.copy()
                            self._clear_blade_anchor()
                            self._rl_substate = "paused"
                            tilt_now = (
                                f"（当前倾角 {float(blade_fk_eval['total_tilt_deg']):.1f}°）"
                                if blade_fk_eval is not None
                                else ""
                            )
                            self.fsm._last_event = f"✓ 拍面已平滑调平到位{tilt_now}，点击「Start RL Mode」启动策略！"
                else:
                    self._rl_substate = "safety_locked" if self._rl_safety_locked else "paused"
                self._returning_to_prepare = False
                self._rl_rearm_clear_s = 0.0
                return

            if out.mode == HarnessMode.RL_ACTIVE:
                self._sag_cal_done_for_prepare = True
                self._rl_substate = "active"
                self._returning_to_prepare = False
                self._rl_rearm_clear_s = 0.0
            elif out.mode == HarnessMode.RL_ARMED:
                if out.sag_cal_progress >= 1.0:
                    self._sag_cal_done_for_prepare = True
                self._rl_substate = "sag_cal" if out.sag_cal_progress < 1.0 else "armed"
                self._returning_to_prepare = False
                self._rl_rearm_clear_s = 0.0
            elif out.mode == HarnessMode.HOLD:
                if min_v <= float(self.cfg.rl_min_voltage_v):
                    self._low_v_consec += 1
                else:
                    self._low_v_consec = 0
                safety_tripped = (
                    (out.run_ended is not None and out.run_ended.outcome == "SAFETY_STOP")
                    or (not wrist_cam_ok)
                    or (self._low_v_consec >= 10)
                    or (max_t >= float(self.cfg.rl_max_temp_c))
                )
                if safety_tripped:
                    self._rl_safety_locked = True
                    self._rl_policy_enabled = False
                    self._returning_to_prepare = False
                    self._rl_substate = "safety_locked"
                    self._rl_rearm_clear_s = 0.0
                    return

                q_prep = self._q_prepare_deg.copy() if self._q_prepare_deg is not None else self.fsm.q_hold_deg.copy()
                if not self._returning_to_prepare:
                    # Smoothly return from drop posture back to exact Prepare Complete posture!
                    self._ramp_queue.clear()
                    diff_prep = float(np.max(np.abs(self.fsm.q_hold_deg - q_prep)))
                    if diff_prep > 1.2:
                        for pt in self.leveler.cosine_ramp(self.fsm.q_hold_deg, q_prep, fps=self.cfg.fps, max_speed_rad_s=0.35):
                            self._ramp_queue.append(pt)
                    else:
                        self.fsm.q_hold_deg = q_prep.copy()
                    self._returning_to_prepare = True
                    self._rl_substate = "returning_prepare"
                    self._rl_rearm_clear_s = 0.0
                    self.fsm._last_event = "拍面无球 · 正在平滑恢复至 Prepare 姿态..."
                    return

                self._rl_substate = "returning_prepare"
                if len(self._ramp_queue) > 0:
                    self._rl_rearm_clear_s = 0.0
                    return

                if self._auto_level_pending_trim:
                    trim_state = self._maybe_enqueue_auto_level_trim(
                        dt=dt,
                        q_meas_deg=q_meas_deg,
                        qd_meas_deg=qd_meas_deg,
                        q_hold_ref_deg=q_hold_ref_deg,
                        blade_fk_eval=blade_fk_eval,
                    )
                    if trim_state in ("settling", "trimming"):
                        self._rl_rearm_clear_s = 0.0
                        return
                    self._clear_blade_anchor()
                    q_prep = self._q_prepare_deg.copy() if self._q_prepare_deg is not None else q_prep

                # Arrived at q_prepare_deg -> brief clean empty-blade settle, then back to RL_ARMED!
                self.fsm.q_hold_deg = q_prep.copy()
                clean_empty_blade = (not vis_ok) and blade_found and (not dragging_3d)
                if clean_empty_blade:
                    self._rl_rearm_clear_s += dt
                    if self._rl_rearm_clear_s >= max(0.15, float(self.cfg.rl_auto_rearm_cooldown_s)):
                        if self.est_runner is not None:
                            self.est_runner.reset()
                        self._trail_mm.clear()
                        self._returning_to_prepare = False
                        if self._sag_cal_done_for_prepare:
                            ok_ra, _ = self.fsm.rearm_rl_fast(q_prep, now_s=now_s)
                            next_sub = "armed"
                        else:
                            ok_ra, _ = self.fsm.start_rl(q_prep, now_s=now_s)
                            next_sub = "sag_cal"
                        if ok_ra:
                            self._rl_substate = next_sub
                            self._rl_rearm_clear_s = 0.0
                            self.fsm._last_event = "✓ 已恢复至 Prepare 姿态 · RL 待球就绪，放球即动！"
                else:
                    self._rl_rearm_clear_s = 0.0
            else:
                self._rl_policy_enabled = False
                self._rl_substate = "paused"
                self._rl_rearm_clear_s = 0.0

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError


_CAMERA_PRESETS: dict[str, tuple[float, float, float]] = {
    "default": (132.0, -24.0, 0.62),
    "top": (90.0, -76.0, 0.68),
    "side": (180.0, -14.0, 0.60),
    "front": (90.0, -18.0, 0.58),
}
_DEFAULT_CAMERA_LOOKAT = np.array([0.21, 0.0, 0.13], dtype=np.float64)
_CAMERA_LOOKAT_MIN = np.array([-0.35, -0.45, 0.00], dtype=np.float64)
_CAMERA_LOOKAT_MAX = np.array([0.75, 0.45, 0.55], dtype=np.float64)


def _resolve_camera_preset(name: str) -> tuple[float, float, float]:
    return _CAMERA_PRESETS.get(str(name or "default").strip().lower(), _CAMERA_PRESETS["default"])


def _finite_float(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return float(default)
    return v if math.isfinite(v) else float(default)


def _apply_camera_pan(
    lookat: np.ndarray,
    az_deg: float,
    el_deg: float,
    dist: float,
    d_pan_x: float,
    d_pan_y: float,
) -> np.ndarray:
    """Translate MjvCamera `lookat` along exact analytical camera right/up basis (clamped to safe workspace box)."""
    az = math.radians(_finite_float(az_deg))
    el = math.radians(_finite_float(el_deg))
    px = _finite_float(d_pan_x)
    py = _finite_float(d_pan_y)
    d = _finite_float(dist, 0.62)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
    right = np.array([math.sin(az), -math.cos(az), 0.0], dtype=np.float64)
    up = np.cross(right, fwd)
    delta = (-px * right + py * up) * d
    return np.clip(np.asarray(lookat, dtype=np.float64) + delta, _CAMERA_LOOKAT_MIN, _CAMERA_LOOKAT_MAX)


_NOMINAL_PADDLE_REL_POS = np.array([0.00559, -0.01637, -0.05197], dtype=np.float64)
_NOMINAL_PADDLE_REL_QUAT = np.array([0.595448, -0.376558, 0.391882, 0.591671], dtype=np.float64)
_PADDLE_DESK_POS = np.array([0.195, 0.0, 0.057], dtype=np.float64)
_PADDLE_DESK_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
# Parked on the extended desk plane well outside default/orbit 3D, wrist, and top camera FOVs
_BALL_PARK_POS = np.array([1.60, -1.60, 0.021], dtype=np.float64)


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    a = a / max(1e-12, float(np.linalg.norm(a)))
    b = b / max(1e-12, float(np.linalg.norm(b)))
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        out = a + float(alpha) * (b - a)
        return out / max(1e-12, float(np.linalg.norm(out)))
    theta_0 = math.acos(dot)
    sin_0 = math.sin(theta_0)
    theta = theta_0 * float(alpha)
    return (math.sin(theta_0 - theta) / sin_0) * a + (math.sin(theta) / sin_0) * b


def _grip_pct_to_rad(pct: float) -> float:
    return float(np.clip(np.interp(float(pct), [0.0, 100.0], [-0.08, 1.55]), -0.15, 2.0))


def _grip_rad_to_pct(rad: float) -> float:
    return float(np.clip(np.interp(float(rad), [-0.08, 1.55], [0.0, 100.0]), 0.0, 100.0))


class _InteractiveSimWorld:
    """HD Studio MuJoCo world with REST startup, free-body paddle cradle, hybrid physical Leader grasp, and 4x MSAA."""

    def __init__(self, xml_path: Path, cn2_config: Path, seed: int = 777001) -> None:
        self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.d = mujoco.MjData(self.m)
        self.cn2_config = cn2_config
        self.rng = np.random.default_rng(seed)
        self.n_substeps = 16  # 16 * (1/480 s) = 1/30 s exact 30 Hz control rate
        self.ball_radius = 0.020

        self.q_adr = np.array([self.m.joint(j).qposadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.v_adr = np.array([self.m.joint(j).dofadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.act_ids = np.array([self.m.actuator(j).id for j in ARM_JOINTS], dtype=np.int32)
        self.grip_qadr = int(self.m.joint("gripper").qposadr[0])
        self.grip_vadr = int(self.m.joint("gripper").dofadr[0])
        self.grip_act = int(self.m.actuator("gripper").id)
        self.paddle_qadr = int(self.m.joint("paddle_free").qposadr[0])
        self.paddle_vadr = int(self.m.joint("paddle_free").dofadr[0])
        self.ball_qadr = int(self.m.joint("ball_joint").qposadr[0])
        self.ball_vadr = int(self.m.joint("ball_joint").dofadr[0])

        self.gripper_bid = int(self.m.body("gripper").id)
        self.paddle_bid = int(self.m.body("paddle").id)
        self.gripperframe_sid = int(self.m.site("gripperframe").id)
        self.blade_sid = int(self.m.site("blade_center").id)
        self.handle_sid = int(self.m.site("handle_grasp_center").id)
        self.grasp_eq_id = int(self.m.equality("grasp_weld").id)
        self.ball_gid = int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom"))
        self.blade_gid = int(mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, "paddle_blade"))
        self._nom_timestep = float(self.m.opt.timestep)
        self._nom_n_substeps = int(self.n_substeps)
        self._nom_ball_solref = self.m.geom_solref[self.ball_gid].copy() if self.ball_gid >= 0 else None
        self._nom_ball_solimp = self.m.geom_solimp[self.ball_gid].copy() if self.ball_gid >= 0 else None
        self._nom_blade_solref = self.m.geom_solref[self.blade_gid].copy() if self.blade_gid >= 0 else None
        self._nom_blade_solimp = self.m.geom_solimp[self.blade_gid].copy() if self.blade_gid >= 0 else None
        self._bounce_physics_enabled = False
        # Capture zero-pose gripperframe orientation matching Cartesian/so101_model.py R_ref
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.q_adr] = 0.0
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(self.m, self.d)
        self._R_grip_ref = self.d.site_xmat[self.gripperframe_sid].reshape(3, 3).copy()

        self._nom_R_rel = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(self._nom_R_rel, _NOMINAL_PADDLE_REL_QUAT)
        self._nom_R_rel = self._nom_R_rel.reshape(3, 3)

        self.paddle_grasped: bool = False
        self.grasp_tilt_deg: float = 0.0
        self.torque_cap_nm: float = 1.348
        self._cur_rel_pos = _NOMINAL_PADDLE_REL_POS.copy()
        self._cur_rel_quat = _NOMINAL_PADDLE_REL_QUAT.copy()
        self._weld_blend_tick: int = 0
        self._weld_blend_total: int = 8
        self._weld_start_pos = _NOMINAL_PADDLE_REL_POS.copy()
        self._weld_target_pos = _NOMINAL_PADDLE_REL_POS.copy()
        self._weld_start_quat = _NOMINAL_PADDLE_REL_QUAT.copy()
        self._weld_target_quat = _NOMINAL_PADDLE_REL_QUAT.copy()

        # HD Offscreen Renderers (640x480 native wrist + 960x720 4x MSAA 3D Studio Twin)
        self.ren_wrist = mujoco.Renderer(self.m, height=480, width=640)
        self.ren_3d = mujoco.Renderer(self.m, height=720, width=960)
        self.cam3d = mujoco.MjvCamera()
        self.bg_preset: str = "studio_clean"
        self.bg_info: dict[str, Any] = {"preset": "studio_clean"}
        self.ball_dragging: bool = False
        self._drag_preview_pos: np.ndarray | None = None
        self._drag_on_blade: bool = False
        self._drag_uw_mm: tuple[float, float] = (0.0, 0.0)
        self._cam_scene_ready: bool = False
        self.reset_camera()

    def set_bounce_physics(self, enabled: bool) -> None:
        """Toggle calibrated strictly-passive bounce physics for Juggle mode (dt=1ms, e_eff~0.68) vs Balance XML."""
        flag = bool(enabled)
        if flag == self._bounce_physics_enabled:
            return
        self._bounce_physics_enabled = flag
        if flag:
            self.m.opt.timestep = 0.001
            self.n_substeps = 33
            if self.ball_gid >= 0:
                self.m.geom_solref[self.ball_gid] = [0.008, 0.14]
                self.m.geom_solimp[self.ball_gid] = [0.95, 0.99, 0.0005, 0.5, 2.0]
            if self.blade_gid >= 0:
                self.m.geom_solref[self.blade_gid] = [0.008, 0.14]
                self.m.geom_solimp[self.blade_gid] = [0.95, 0.99, 0.0005, 0.5, 2.0]
        else:
            self.m.opt.timestep = self._nom_timestep
            self.n_substeps = self._nom_n_substeps
            if self.ball_gid >= 0 and self._nom_ball_solref is not None and self._nom_ball_solimp is not None:
                self.m.geom_solref[self.ball_gid] = self._nom_ball_solref
                self.m.geom_solimp[self.ball_gid] = self._nom_ball_solimp
            if self.blade_gid >= 0 and self._nom_blade_solref is not None and self._nom_blade_solimp is not None:
                self.m.geom_solref[self.blade_gid] = self._nom_blade_solref
                self.m.geom_solimp[self.blade_gid] = self._nom_blade_solimp

    def apply_background(self, preset: str, *, seed: int | None = None) -> dict[str, Any]:
        """Hot-switch SIM workbench background & lighting (zero physics change, live 3D + wrist sync)."""
        rng = np.random.default_rng(seed) if seed is not None else self.rng
        info = apply_background_preset(
            self.m,
            preset,
            renderers=(self.ren_wrist, self.ren_3d),
            rng=rng,
            include_hand_prob=0.0,
        )
        mujoco.mj_forward(self.m, self.d)
        self.bg_preset = str(info.get("preset", "studio_clean"))
        self.bg_info = info
        return info

    def reset_camera(self) -> None:
        self.apply_camera_preset("default")

    def apply_camera_preset(self, preset: str) -> None:
        az, el, dist = _resolve_camera_preset(preset)
        self.cam3d.lookat[:] = _DEFAULT_CAMERA_LOOKAT
        self.cam3d.distance = dist
        self.cam3d.azimuth = az
        self.cam3d.elevation = el
        self._cam_scene_ready = False

    def orbit_camera(
        self,
        *,
        d_azimuth: float = 0.0,
        d_elevation: float = 0.0,
        d_distance: float = 0.0,
        d_pan_x: float = 0.0,
        d_pan_y: float = 0.0,
        reset: bool = False,
    ) -> None:
        if reset:
            self.reset_camera()
            return
        d_az = _finite_float(d_azimuth)
        d_el = _finite_float(d_elevation)
        d_dist = _finite_float(d_distance)
        d_px = _finite_float(d_pan_x)
        d_py = _finite_float(d_pan_y)
        self.cam3d.azimuth = float((self.cam3d.azimuth + d_az) % 360.0)
        self.cam3d.elevation = float(np.clip(self.cam3d.elevation + d_el, -80.0, -5.0))
        self.cam3d.distance = float(np.clip(self.cam3d.distance + d_dist, 0.30, 1.15))
        if abs(d_px) > 1e-9 or abs(d_py) > 1e-9:
            self.cam3d.lookat[:] = _apply_camera_pan(
                self.cam3d.lookat,
                self.cam3d.azimuth,
                self.cam3d.elevation,
                self.cam3d.distance,
                d_px,
                d_py,
            )
        self._cam_scene_ready = False

    def close(self) -> None:
        self.ren_wrist.close()
        self.ren_3d.close()

    def _set_paddle_weld_relpose(self, rel_pos: np.ndarray, rel_quat: np.ndarray) -> None:
        self._cur_rel_pos = np.asarray(rel_pos, dtype=np.float64).copy()
        q = np.asarray(rel_quat, dtype=np.float64).copy()
        q /= max(1e-12, float(np.linalg.norm(q)))
        self._cur_rel_quat = q
        self.m.eq_data[self.grasp_eq_id, 3:6] = self._cur_rel_pos
        self.m.eq_data[self.grasp_eq_id, 6:10] = self._cur_rel_quat

    def _place_paddle_in_gripper(self) -> None:
        """Place free-body paddle rigidly at current weld relpose inside gripper (zero impulse)."""
        mujoco.mj_forward(self.m, self.d)
        g_pos = self.d.xpos[self.gripper_bid].copy()
        g_mat = self.d.xmat[self.gripper_bid].reshape(3, 3).copy()
        R_rel = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_rel, self._cur_rel_quat)
        R_world = g_mat @ R_rel.reshape(3, 3)
        q_world = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q_world, R_world.ravel())
        p_world = g_pos + g_mat @ self._cur_rel_pos
        self.d.qpos[self.paddle_qadr : self.paddle_qadr + 3] = p_world
        self.d.qpos[self.paddle_qadr + 3 : self.paddle_qadr + 7] = q_world
        self.d.qvel[self.paddle_vadr : self.paddle_vadr + 6] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def park_ball(self) -> None:
        self.d.qpos[self.ball_qadr : self.ball_qadr + 3] = _BALL_PARK_POS
        self.d.qpos[self.ball_qadr + 3 : self.ball_qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.d.qvel[self.ball_vadr : self.ball_vadr + 6] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def spawn_ball_on_blade(self, u_mm: float = 0.0, w_mm: float = 0.0, height_mm: float = 6.0, speed_mps: float = 0.015) -> None:
        c, n_ax, u_ax, w_ax = self.blade_frame()
        h_m = float(np.clip(height_mm, 2.0, 180.0)) * 1e-3
        w_clamped_mm = float(np.clip(w_mm, -70.5, 70.5))
        max_u_mm = max(12.0, cn2_blade_half_u_mm(w_clamped_mm, margin_mm=-0.5))
        u_clamped_mm = float(np.clip(u_mm, -max_u_mm, max_u_mm))
        u_clamped = u_clamped_mm * 1e-3
        w_clamped = w_clamped_mm * 1e-3
        pos = c + n_ax * (self.ball_radius + h_m) + u_ax * u_clamped + w_ax * w_clamped
        self.d.qpos[self.ball_qadr : self.ball_qadr + 3] = pos
        self.d.qpos[self.ball_qadr + 3 : self.ball_qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self.d.qvel[self.ball_vadr : self.ball_vadr + 3] = speed_mps * (math.cos(ang) * u_ax + math.sin(ang) * w_ax)
        self.d.qvel[self.ball_vadr + 3 : self.ball_vadr + 6] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def reset_to_rest(self) -> tuple[np.ndarray, float]:
        """Start arm in calibrated SO-101 REST pose (matches resting desk Leader) with free paddle on desk cradle."""
        mujoco.mj_resetData(self.m, self.d)
        self.m.actuator_forcerange[self.act_ids, 0] = -1.348
        self.m.actuator_forcerange[self.act_ids, 1] = 1.348
        self.torque_cap_nm = 1.348
        self.grasp_tilt_deg = 0.0
        self._weld_blend_tick = 0
        self._set_paddle_weld_relpose(_NOMINAL_PADDLE_REL_POS, _NOMINAL_PADDLE_REL_QUAT)
        self.d.eq_active[self.grasp_eq_id] = 0
        self.paddle_grasped = False

        q_rest_rad = np.deg2rad(np.array(SIM_REST_Q_DEG, dtype=np.float64))
        g_open_rad = _grip_pct_to_rad(SIM_REST_GRIP_PCT)
        self.d.qpos[self.q_adr] = q_rest_rad
        self.d.qpos[self.grip_qadr] = g_open_rad
        self.d.ctrl[self.act_ids] = q_rest_rad
        self.d.ctrl[self.grip_act] = g_open_rad
        self.d.qpos[self.paddle_qadr : self.paddle_qadr + 3] = _PADDLE_DESK_POS
        self.d.qpos[self.paddle_qadr + 3 : self.paddle_qadr + 7] = _PADDLE_DESK_QUAT
        self.park_ball()
        for _ in range(48):
            mujoco.mj_step(self.m, self.d)
        return np.rad2deg(self.d.ctrl[self.act_ids]), SIM_REST_GRIP_PCT

    def mount_paddle_manual_in_jaws(self) -> float:
        """SIM Manual Prepare helper: mount CN-2 paddle straight into jaws at the current arm pose without teleporting arm."""
        self.grasp_tilt_deg = 0.0
        self._weld_blend_tick = 0
        self._set_paddle_weld_relpose(_NOMINAL_PADDLE_REL_POS.copy(), _NOMINAL_PADDLE_REL_QUAT.copy())
        self.d.eq_active[self.grasp_eq_id] = 1
        self.paddle_grasped = True
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        self.d.ctrl[self.grip_act] = GRIPPER_CLAMPED_RAD
        self._place_paddle_in_gripper()
        mujoco.mj_forward(self.m, self.d)
        return _grip_rad_to_pct(GRIPPER_CLAMPED_RAD)

    def reset_to_ready_grasped(self, *, dr_seed: int | None = None) -> tuple[np.ndarray, float]:
        """Shortcut: place arm at level READY pose already clamping the paddle (gravity-sag compensated)."""
        mujoco.mj_resetData(self.m, self.d)
        rel_pos = _NOMINAL_PADDLE_REL_POS.copy()
        rel_quat = _NOMINAL_PADDLE_REL_QUAT.copy()
        self.grasp_tilt_deg = 0.0
        self._weld_blend_tick = 0
        self.torque_cap_nm = 1.348
        if dr_seed is not None:
            r = np.random.default_rng(dr_seed)
            depth_off = float(r.uniform(-0.012, 0.012))
            rel_pos = _NOMINAL_PADDLE_REL_POS - depth_off * self._nom_R_rel[:, 0]
            pitch_d = float(r.uniform(-5.0, 5.0))
            roll_d = float(r.uniform(-4.0, 4.0))
            self.grasp_tilt_deg = float(math.hypot(pitch_d, roll_d))
            q_pert = np.zeros(4, dtype=np.float64)
            mujoco.mju_euler2Quat(q_pert, np.deg2rad([roll_d, pitch_d, 0.0]), "xyz")
            q_out = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(q_out, _NOMINAL_PADDLE_REL_QUAT, q_pert)
            rel_quat = q_out
            self.torque_cap_nm = float(r.uniform(1.05, 1.35))
        self.m.actuator_forcerange[self.act_ids, 0] = -self.torque_cap_nm
        self.m.actuator_forcerange[self.act_ids, 1] = self.torque_cap_nm
        self._set_paddle_weld_relpose(rel_pos, rel_quat)
        self.d.eq_active[self.grasp_eq_id] = 1
        self.paddle_grasped = True

        q_ready = load_nominal_ready_q_rad(self.cn2_config)
        self.d.qpos[self.q_adr] = q_ready
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        self.d.ctrl[self.act_ids] = q_ready
        self.d.ctrl[self.grip_act] = GRIPPER_CLAMPED_RAD
        self._place_paddle_in_gripper()
        self.park_ball()

        # Analytical static gravity-sag seed + 3-pass closed settle so paddle hovers dead-level (<0.3 deg) in HOLD
        lo = self.m.actuator_ctrlrange[self.act_ids, 0]
        hi = self.m.actuator_ctrlrange[self.act_ids, 1]
        kp_cur = np.maximum(self.m.actuator_gainprm[self.act_ids, 0], 1.0)
        sag_ff = np.clip(self.d.qfrc_bias[self.v_adr] / kp_cur, -0.18, 0.18)
        self.d.ctrl[self.act_ids] = np.clip(q_ready + sag_ff, lo, hi)
        for _ in range(3):
            for _ in range(220):
                mujoco.mj_step(self.m, self.d)
            err = q_ready - self.d.qpos[self.q_adr]
            self.d.ctrl[self.act_ids] = np.clip(self.d.ctrl[self.act_ids] + err, lo, hi)
        for _ in range(160):
            mujoco.mj_step(self.m, self.d)
        return np.rad2deg(self.d.ctrl[self.act_ids]), _grip_rad_to_pct(GRIPPER_CLAMPED_RAD)

    def snap_arm_to_deg(self, q_target_deg: np.ndarray, grip_pct: float) -> np.ndarray:
        q_c = np.asarray(q_target_deg, dtype=np.float64).copy()
        q_c[3] = float(np.clip(q_c[3], -90.0, 85.0))
        lo = self.m.actuator_ctrlrange[self.act_ids, 0]
        hi = self.m.actuator_ctrlrange[self.act_ids, 1]
        q_rad = np.clip(np.deg2rad(q_c), lo, hi)
        q_c = np.rad2deg(q_rad)
        g_rad = GRIPPER_CLAMPED_RAD if self.paddle_grasped else _grip_pct_to_rad(grip_pct)
        self.d.qpos[self.q_adr] = q_rad
        self.d.qvel[self.v_adr] = 0.0
        self.d.qpos[self.grip_qadr] = g_rad
        self.d.qvel[self.grip_vadr] = 0.0
        self.d.ctrl[self.act_ids] = q_rad
        self.d.ctrl[self.grip_act] = g_rad
        if self.paddle_grasped:
            self._place_paddle_in_gripper()
        else:
            mujoco.mj_forward(self.m, self.d)
        return q_c

    def blade_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c = self.d.site_xpos[self.blade_sid].copy()
        R = self.d.site_xmat[self.blade_sid].reshape(3, 3)
        return c, R[:, 2].copy(), R[:, 1].copy(), R[:, 0].copy()

    def live_blade_fk(self) -> dict[str, float]:
        c, n_ax, u_ax, w_ax = self.blade_frame()
        # Same blade-frame convention as CartesianLeveler.blade_fk: tip-up (+) pitch, left-up (+) roll
        pitch_deg = math.degrees(math.asin(float(np.clip(w_ax[2], -1.0, 1.0))))
        roll_deg = math.degrees(math.asin(float(np.clip(u_ax[2], -1.0, 1.0))))
        tilt_deg = math.degrees(math.acos(float(np.clip(n_ax[2], -1.0, 1.0))))
        return {
            "x_mm": round(float(c[0] * 1000.0), 1),
            "y_mm": round(float(c[1] * 1000.0), 1),
            "z_mm": round(float(c[2] * 1000.0), 1),
            "pitch_deg": round(pitch_deg, 2),
            "roll_deg": round(roll_deg, 2),
            "total_tilt_deg": round(tilt_deg, 2),
        }

    def live_gripper_fk(self) -> dict[str, float]:
        pos = self.d.site_xpos[self.gripperframe_sid]
        R = self.d.site_xmat[self.gripperframe_sid].reshape(3, 3)
        yaw_rad = -float(self.d.qpos[self.q_adr[0]])
        yaw_deg, pitch_deg, roll_deg = decompose_gripper_pose_so101(R, self._R_grip_ref, yaw_rad=yaw_rad)
        return {
            "x_mm": round(float(pos[0] * 1000.0), 1),
            "y_mm": round(float(pos[1] * 1000.0), 1),
            "z_mm": round(float(pos[2] * 1000.0), 1),
            "yaw_deg": round(yaw_deg, 2),
            "pitch_deg": round(pitch_deg, 2),
            "roll_deg": round(roll_deg, 2),
        }

    def ball_in_blade(self) -> tuple[float, float, float, float]:
        c, n_ax, u_ax, w_ax = self.blade_frame()
        rel = self.d.qpos[self.ball_qadr : self.ball_qadr + 3] - c
        u = float(rel @ u_ax)
        w = float(rel @ w_ax)
        h = float(rel @ n_ax) - self.ball_radius
        return u, w, h, float(math.hypot(u, w))

    def handle_proximity(self) -> tuple[float, float]:
        """Compute distance (mm) from jaw clamp center (`gripperframe`) to wooden handle segment `x in [0.015, 0.080]`."""
        p_jaw = self.d.site_xpos[self.gripperframe_sid]
        p_pad = self.d.xpos[self.paddle_bid]
        R_pad = self.d.xmat[self.paddle_bid].reshape(3, 3)
        rel_p = R_pad.T @ (p_jaw - p_pad)
        proj_x = float(np.clip(rel_p[0], 0.015, 0.080))
        closest_local = np.array([proj_x, 0.0, 0.0], dtype=np.float64)
        dist_m = float(np.linalg.norm(rel_p - closest_local))
        return dist_m * 1000.0, proj_x

    def handle_alignment(self, q_meas_deg: np.ndarray) -> dict[str, Any]:
        """Decompose gripper-to-handle proximity & orientation to prevent silent 180-deg flip welds."""
        dist_mm, proj_x = self.handle_proximity()
        R_g = self.d.xmat[self.gripper_bid].reshape(3, 3)
        R_p = self.d.xmat[self.paddle_bid].reshape(3, 3)
        n_exp_in_p = R_p.T @ (R_g @ self._nom_R_rel[:, 2])
        u_exp_in_p = R_p.T @ (R_g @ self._nom_R_rel[:, 1])
        w_exp_in_p = R_p.T @ (R_g @ self._nom_R_rel[:, 0])

        roll_err_deg = math.degrees(math.atan2(float(u_exp_in_p[2]), float(u_exp_in_p[1])))
        yaw_err_deg = math.degrees(math.atan2(float(w_exp_in_p[1]), float(w_exp_in_p[0])))
        n_dot = float(n_exp_in_p[2])
        w_dot = float(w_exp_in_p[0])
        wr_deg = float(q_meas_deg[4])

        is_reversed = (abs(roll_err_deg) > 115.0) or (n_dot < 0.25)
        is_crooked = (not is_reversed) and ((abs(roll_err_deg) > 35.0) or (n_dot < 0.50) or (w_dot < 0.50))
        orientation_ok = (not is_reversed) and (not is_crooked)

        if self.paddle_grasped:
            status = "grasped"
            hint = "✓ 已夹紧乒乓球拍！抬起调平后切「原地定住 HOLD」→「开启 RL」→ 鼠标拖白球上拍（TELEOP 张大夹爪 >62% 可松拍）"
        elif dist_mm <= 42.0:
            if is_reversed:
                status = "reversed"
                hint = (
                    f"⚠️ 腕转方向反了（wrist_roll {wr_deg:+.0f}° · 滚转偏差 {abs(roll_err_deg):.0f}°）："
                    "请将腕转调至约 -85° 使腕部相机朝向红胶皮上方后再合爪！"
                )
            elif is_crooked:
                status = "crooked"
                hint = (
                    f"⚠️ 夹爪偏歪 {abs(roll_err_deg):.0f}°（wrist_roll {wr_deg:+.0f}°）："
                    "请把腕转微调至 -125°~-45° 对齐木柄方向再合拢夹爪！"
                )
            else:
                status = "ready"
                hint = f"✨ 夹爪已对准木柄 ({dist_mm:.0f} mm · 偏差 {abs(roll_err_deg):.0f}°)！合拢夹爪 (<34%) 即可平稳抓起球拍！"
        elif dist_mm <= 75.0:
            if is_reversed:
                status = "reversed"
                hint = (
                    f"靠近木柄 ({dist_mm:.0f} mm)，但腕转方向反了（wrist_roll {wr_deg:+.0f}°），"
                    "请先反向转到约 -85° 再继续靠近抓取！"
                )
            elif is_crooked:
                status = "crooked"
                hint = f"靠近木柄 ({dist_mm:.0f} mm)，建议先将腕转 wrist_roll ({wr_deg:+.0f}°) 调至约 -85° 对齐木柄"
            else:
                status = "far"
                hint = f"继续靠近木柄（当前 {dist_mm:.0f} mm，腕转方向正确），到位后合拢夹爪即可抓起"
        else:
            status = "far"
            hint = f"桌面自由球拍待抓取：请切 TELEOP 用主臂移动夹爪靠近木柄（当前距木柄 {dist_mm:.0f} mm，也可点「🏓 快捷持拍」）"

        return {
            "grasped": bool(self.paddle_grasped),
            "handle_dist_mm": round(float(dist_mm), 1),
            "proj_x": float(proj_x),
            "roll_err_deg": round(float(roll_err_deg), 1),
            "yaw_err_deg": round(float(yaw_err_deg), 1),
            "n_dot": round(float(n_dot), 2),
            "w_dot": round(float(w_dot), 2),
            "wrist_roll_deg": round(wr_deg, 1),
            "orientation_ok": bool(orientation_ok),
            "is_reversed": bool(is_reversed),
            "is_crooked": bool(is_crooked),
            "status": status,
            "hint_zh": hint,
        }

    def advance_weld_blend(self) -> None:
        """Smoothly interpolate grasp_weld relpose over ~8 ticks so engagement has zero snap impulse."""
        if not self.paddle_grasped or self._weld_blend_tick <= 0:
            return
        self._weld_blend_tick -= 1
        progress = 1.0 - (self._weld_blend_tick / max(1, self._weld_blend_total))
        alpha = 0.5 * (1.0 - math.cos(math.pi * progress))
        pos = (1.0 - alpha) * self._weld_start_pos + alpha * self._weld_target_pos
        quat = _quat_slerp(self._weld_start_quat, self._weld_target_quat, alpha)
        self._set_paddle_weld_relpose(pos, quat)

    def update_grasp(
        self,
        grip_pct: float,
        in_teleop: bool,
        q_meas_deg: np.ndarray,
    ) -> tuple[str | None, dict[str, Any]]:
        """Orientation-gated smooth physical grasp: refuses crooked/reversed grasps instead of silent flip."""
        info = self.handle_alignment(q_meas_deg)
        if not in_teleop:
            return None, info

        if (not self.paddle_grasped) and info["handle_dist_mm"] <= 42.0 and grip_pct <= 34.0:
            if not info["orientation_ok"]:
                if info["is_reversed"]:
                    msg = (
                        f"⛔ 拒绝抓取：腕转方向反了（wrist_roll={info['wrist_roll_deg']:+.0f}°），"
                        "请反向转至约 -85°（使腕摄朝向红胶皮上方）再合爪，已阻止静默翻转！"
                    )
                else:
                    msg = (
                        f"⛔ 拒绝抓取：夹爪偏歪 {abs(info['roll_err_deg']):.0f}°（wrist_roll={info['wrist_roll_deg']:+.0f}°），"
                        "请将腕转调至 -125°~-45° 对齐木柄后再合爪！"
                    )
                return msg, info

            # Valid orientation: compute smooth current->clamped relpose so engagement never teleports!
            g_pos = self.d.xpos[self.gripper_bid].copy()
            g_mat = self.d.xmat[self.gripper_bid].reshape(3, 3).copy()
            p_pos = self.d.xpos[self.paddle_bid].copy()
            p_mat = self.d.xmat[self.paddle_bid].reshape(3, 3).copy()

            cur_rel_pos = g_mat.T @ (p_pos - g_pos)
            cur_rel_quat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(cur_rel_quat, (g_mat.T @ p_mat).ravel())

            # Bias manual teleop grasp depth smoothly inside env_cn2.py +-15 mm DR ([0.038, 0.062] m)
            # so butt-end approaches never clamp outside training DR and shrink the wrist-cam blade silhouette.
            s_m = float(np.clip(0.55 * float(info["proj_x"]) + 0.45 * 0.0488, 0.038, 0.062))
            tgt_rel_pos = _NOMINAL_PADDLE_REL_POS - (s_m - 0.0488) * self._nom_R_rel[:, 0]
            # Preserve realistic small grasp tilt within V2 RL DR envelope (+-5 deg)
            roll_skew = float(np.clip(info["roll_err_deg"] * 0.25, -5.0, 5.0))
            yaw_skew = float(np.clip(info["yaw_err_deg"] * 0.25, -5.0, 5.0))
            q_pert = np.zeros(4, dtype=np.float64)
            mujoco.mju_euler2Quat(q_pert, np.deg2rad([roll_skew, 0.0, yaw_skew]), "xyz")
            tgt_rel_quat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(tgt_rel_quat, _NOMINAL_PADDLE_REL_QUAT, q_pert)

            self.grasp_tilt_deg = round(float(math.hypot(roll_skew, yaw_skew)), 2)
            self._weld_start_pos = cur_rel_pos
            self._weld_target_pos = tgt_rel_pos
            self._weld_start_quat = cur_rel_quat
            self._weld_target_quat = tgt_rel_quat
            self._weld_blend_tick = self._weld_blend_total
            self._set_paddle_weld_relpose(cur_rel_pos, cur_rel_quat)
            self.d.qvel[self.paddle_vadr : self.paddle_vadr + 6] = 0.0
            self.d.eq_active[self.grasp_eq_id] = 1
            self.paddle_grasped = True
            info = self.handle_alignment(q_meas_deg)
            return "✓ 已平稳夹紧乒乓球拍！请抬起至安全高度并调平，点「原地定住 HOLD」→「开启 RL」后拖放白球！", info

        if self.paddle_grasped and grip_pct >= 62.0:
            self.d.eq_active[self.grasp_eq_id] = 0
            self.paddle_grasped = False
            self._weld_blend_tick = 0
            info = self.handle_alignment(q_meas_deg)
            return "已张开夹爪，球拍已物理释放回桌面。", info

        return None, info

    def force_release_paddle_onto_cradle(self) -> None:
        """Cleanly release the SIM paddle weld so the paddle settles gently onto the desk cradle."""
        self.d.eq_active[self.grasp_eq_id] = 0
        self.paddle_grasped = False
        self._weld_blend_tick = 0
        self.d.qvel[self.paddle_vadr : self.paddle_vadr + 6] = 0.0

    def _ensure_3d_scene(self) -> None:
        if not self._cam_scene_ready:
            self.ren_3d.update_scene(self.d, camera=self.cam3d)
            self._cam_scene_ready = True

    def _cam3d_basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        self._ensure_3d_scene()
        # Use mjv_averageCamera (center mono eye) instead of scene.camera[0] (left stereo eye, -34 mm shifted!)
        cam = mujoco.mjv_averageCamera(self.ren_3d.scene.camera[0], self.ren_3d.scene.camera[1])
        eye = np.asarray(cam.pos, dtype=np.float64)
        fwd = np.asarray(cam.forward, dtype=np.float64)
        fwd = fwd / max(1e-12, float(np.linalg.norm(fwd)))
        up = np.asarray(cam.up, dtype=np.float64)
        up = up / max(1e-12, float(np.linalg.norm(up)))
        right = np.cross(fwd, up)
        right = right / max(1e-12, float(np.linalg.norm(right)))
        up = np.cross(right, fwd)
        half_h = 0.5 * (float(cam.frustum_top) - float(cam.frustum_bottom))
        aspect = float(self.ren_3d.width) / max(1.0, float(self.ren_3d.height))
        half_w = half_h * aspect
        near = float(cam.frustum_near)
        return eye, fwd, right, up, half_w, half_h, near

    def screen_ray(self, nx: float, ny: float) -> tuple[np.ndarray, np.ndarray]:
        """Cast exact perspective ray from mono center MuJoCo camera at normalized viewport coords (nx, ny) in [0,1]."""
        eye, fwd, right, up, half_w, half_h, near = self._cam3d_basis()
        ndc_x = (float(np.clip(nx, 0.0, 1.0)) - 0.5) * 2.0
        ndc_y = (0.5 - float(np.clip(ny, 0.0, 1.0))) * 2.0
        ray_dir = fwd * near + right * (ndc_x * half_w) + up * (ndc_y * half_h)
        ray_dir = ray_dir / max(1e-12, float(np.linalg.norm(ray_dir)))
        return eye, ray_dir

    def _project_world_to_norm(self, world_pos: np.ndarray) -> tuple[float, float] | None:
        eye, fwd, right, up, half_w, half_h, near = self._cam3d_basis()
        v = np.asarray(world_pos, dtype=np.float64) - eye
        depth = float(v @ fwd)
        if depth <= 1e-4:
            return None
        ndc_x = (float(v @ right) * near) / (depth * max(1e-9, half_w))
        ndc_y = (float(v @ up) * near) / (depth * max(1e-9, half_h))
        return float(ndc_x * 0.5 + 0.5), float(0.5 - ndc_y * 0.5)

    def project_world_to_pixel(self, world_pos: np.ndarray) -> tuple[int, int] | None:
        norm = self._project_world_to_norm(world_pos)
        if norm is None:
            return None
        px = int(round(norm[0] * self.ren_3d.width))
        py = int(round(norm[1] * self.ren_3d.height))
        if -100 <= px <= self.ren_3d.width + 100 and -100 <= py <= self.ren_3d.height + 100:
            return px, py
        return None

    def raycast_to_blade_plane(self, nx: float, ny: float, hover_height_mm: float = 25.0) -> dict[str, Any]:
        """Intersect 3D viewport cursor ray with the actual landing surface (tilted blade plane, else desk z=0).

        Elevates the held physical ball along +Z by `ball_radius + h_m` directly above the landing point so
        the green/blue drop reticle tracks the cursor with zero parallax offset across default/top/side/panned
        views, and releasing lets true MuJoCo gravity & rigid-body collisions take over naturally.
        """
        eye, fwd, _, _, _, _, _ = self._cam3d_basis()
        _, ray_dir = self.screen_ray(nx, ny)
        c, n_ax, u_ax, w_ax = self.blade_frame()
        h_m = float(np.clip(hover_height_mm, 4.0, 180.0)) * 1e-3
        z_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        blade_up = float(n_ax[2]) > 0.25

        def _make_blade_hit(p_b: np.ndarray, u_mm: float, w_mm: float, dist_mm: float) -> dict[str, Any]:
            nz = max(0.25, float(n_ax[2]))
            dz = max(self.ball_radius + h_m, (self.ball_radius + 0.003) / nz)
            world_pos = p_b + z_up * dz
            land_pos = p_b + n_ax * 0.002
            drop_gap_mm = max(3.0, (dz * nz - self.ball_radius) * 1000.0)
            return {
                "hit": True,
                "on_blade": True,
                "u_mm": round(float(u_mm), 1),
                "w_mm": round(float(w_mm), 1),
                "dist_mm": round(float(dist_mm), 1),
                "drop_gap_mm": round(float(drop_gap_mm), 1),
                "world_pos": world_pos.tolist(),
                "land_pos": land_pos.tolist(),
            }

        def _make_desk_hit(xy: np.ndarray) -> dict[str, Any]:
            pxy = np.asarray(xy, dtype=np.float64).copy()
            rel_xy = pxy - c[:2]
            r_xy = float(np.linalg.norm(rel_xy))
            if r_xy > 0.36:
                pxy = c[:2] + rel_xy * (0.36 / r_xy)
            land_pos = np.array([pxy[0], pxy[1], 0.002], dtype=np.float64)
            world_pos = np.array([pxy[0], pxy[1], self.ball_radius + h_m], dtype=np.float64)
            return {
                "hit": True,
                "on_blade": False,
                "u_mm": 0.0,
                "w_mm": 0.0,
                "dist_mm": 999.0,
                "drop_gap_mm": round(h_m * 1000.0, 1),
                "world_pos": world_pos.tolist(),
                "land_pos": land_pos.tolist(),
            }

        # 1. Intersect directly with the tilted blade landing plane (c, n_ax)
        denom_b = float(np.dot(ray_dir, n_ax))
        if blade_up and abs(denom_b) > 0.03:
            t_b = float(np.dot(c - eye, n_ax) / denom_b)
            if t_b > 0.02:
                p_b = eye + t_b * ray_dir
                rel_b = p_b - c
                u_mm = float(rel_b @ u_ax) * 1000.0
                w_mm = float(rel_b @ w_ax) * 1000.0
                dist_mm = float(math.hypot(u_mm, w_mm))
                if point_on_cn2_blade_mm(u_mm, w_mm, margin_mm=1.5):
                    return _make_blade_hit(p_b, u_mm, w_mm, dist_mm)

        # 2. Grazing-angle blade check via camera-parallel plane through blade center (e.g. edge-on side view)
        if blade_up and abs(denom_b) <= 0.03:
            denom_f = float(np.dot(ray_dir, fwd))
            if abs(denom_f) > 1e-5:
                t_f = float(np.dot(c - eye, fwd) / denom_f)
                if t_f > 0.02:
                    p_f = eye + t_f * ray_dir
                    t_v = float(np.dot(p_f - c, n_ax) / float(n_ax[2]))
                    p_b = p_f - t_v * z_up
                    rel_b = p_b - c
                    u_mm = float(rel_b @ u_ax) * 1000.0
                    w_mm = float(rel_b @ w_ax) * 1000.0
                    dist_mm = float(math.hypot(u_mm, w_mm))
                    if point_on_cn2_blade_mm(u_mm, w_mm, margin_mm=1.5) and abs(float(p_f[2] - p_b[2])) <= 0.15:
                        return _make_blade_hit(p_b, u_mm, w_mm, dist_mm)

        # 3. Desk landing plane z = 0.0
        if float(ray_dir[2]) < -0.04:
            t_d = float((0.0 - eye[2]) / float(ray_dir[2]))
            if t_d > 0.02:
                p_d = eye + t_d * ray_dir
                return _make_desk_hit(p_d[:2])

        # 4. Above-horizon / grazing fallback: camera-parallel plane through blade center clamped to workspace halo
        denom_f = float(np.dot(ray_dir, fwd))
        if abs(denom_f) > 1e-5:
            t_f = max(0.05, float(np.dot(c - eye, fwd) / denom_f))
            p_f = eye + t_f * ray_dir
            if blade_up:
                t_v = float(np.dot(p_f - c, n_ax) / float(n_ax[2]))
                p_b = p_f - t_v * z_up
                rel_b = p_b - c
                u_mm = float(rel_b @ u_ax) * 1000.0
                w_mm = float(rel_b @ w_ax) * 1000.0
                dist_mm = float(math.hypot(u_mm, w_mm))
                if point_on_cn2_blade_mm(u_mm, w_mm, margin_mm=1.5):
                    return _make_blade_hit(p_b, u_mm, w_mm, dist_mm)
            return _make_desk_hit(p_f[:2])

        return _make_desk_hit(c[:2])

    def pin_ball_at_current_pos(self) -> dict[str, Any]:
        """Pin a live physical ball right at its current 3D position on pick (zero teleport on click!)."""
        ball_pos = self.d.qpos[self.ball_qadr : self.ball_qadr + 3].copy()
        c, n_ax, u_ax, w_ax = self.blade_frame()
        z_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        on_blade = False
        u_mm, w_mm, dist_mm = 0.0, 0.0, 999.0
        surf_pt = np.array([ball_pos[0], ball_pos[1], 0.0], dtype=np.float64)
        land_pos = np.array([ball_pos[0], ball_pos[1], 0.002], dtype=np.float64)
        drop_gap_mm = max(0.0, (float(ball_pos[2]) - self.ball_radius) * 1000.0)
        if float(n_ax[2]) > 0.25:
            t_b = float(np.dot(ball_pos - c, n_ax) / float(n_ax[2]))
            p_b = ball_pos - t_b * z_up
            rel_b = p_b - c
            u_cand = float(rel_b @ u_ax) * 1000.0
            w_cand = float(rel_b @ w_ax) * 1000.0
            d_cand = float(math.hypot(u_cand, w_cand))
            if t_b >= -0.015 and point_on_cn2_blade_mm(u_cand, w_cand, margin_mm=1.5):
                on_blade = True
                u_mm, w_mm, dist_mm = u_cand, w_cand, d_cand
                surf_pt = p_b.copy()
                land_pos = p_b + n_ax * 0.002
                drop_gap_mm = max(0.0, (t_b * float(n_ax[2]) - self.ball_radius) * 1000.0)
        self._drag_surf_pt = surf_pt
        self.set_ball_preview_3d(
            ball_pos,
            on_blade=on_blade,
            u_mm=u_mm,
            w_mm=w_mm,
            land_pos=land_pos,
            drop_gap_mm=drop_gap_mm,
        )
        return {
            "on_blade": on_blade,
            "u_mm": round(u_mm, 1),
            "w_mm": round(w_mm, 1),
            "dist_mm": round(dist_mm, 1),
            "drop_gap_mm": round(drop_gap_mm, 1),
        }

    def compute_pick_ray_offset(self, pick_nx: float, pick_ny: float) -> tuple[float, float]:
        """Screen-normalized offset from cursor click on the 3D sphere center to its landing footprint directly below.

        Applying this offset to subsequent `move`/`drop` rays for a picked 3D ball prevents the 20 mm ball-radius
        elevation from causing a 90..360 mm sideways jump off the blade/desk the instant the user picks the ball!
        """
        surf_pt = getattr(self, "_drag_surf_pt", None)
        if surf_pt is None:
            return 0.0, 0.0
        norm = self._project_world_to_norm(surf_pt)
        if norm is None:
            return 0.0, 0.0
        off_x = float(np.clip(norm[0] - float(pick_nx), -0.14, 0.14))
        off_y = float(np.clip(norm[1] - float(pick_ny), -0.10, 0.20))
        return off_x, off_y

    def ball_is_in_scene(self) -> bool:
        ball_pos = self.d.qpos[self.ball_qadr : self.ball_qadr + 3]
        return float(np.linalg.norm(ball_pos - _BALL_PARK_POS)) >= 0.10

    def raycast_hit_ball(self, nx: float, ny: float, pad_m: float = 0.028) -> bool:
        """Return True if the 3D cursor ray hits the live white ping-pong ball (on paddle OR desk)."""
        if not self.ball_is_in_scene():
            return False
        ball_pos = self.d.qpos[self.ball_qadr : self.ball_qadr + 3]
        eye, ray_dir = self.screen_ray(nx, ny)
        v = ball_pos - eye
        t = float(np.dot(v, ray_dir))
        if t <= 0.02:
            return False
        perp = float(np.linalg.norm(v - t * ray_dir))
        return perp <= (self.ball_radius + float(pad_m))

    def set_ball_preview_3d(
        self,
        world_pos: np.ndarray,
        *,
        on_blade: bool,
        u_mm: float,
        w_mm: float,
        land_pos: np.ndarray | None = None,
        drop_gap_mm: float = 50.0,
    ) -> None:
        self.ball_dragging = True
        self._drag_preview_pos = np.asarray(world_pos, dtype=np.float64).copy()
        self._drag_on_blade = bool(on_blade)
        self._drag_uw_mm = (float(u_mm), float(w_mm))
        self._drag_land_pos = (
            np.asarray(land_pos, dtype=np.float64).copy()
            if land_pos is not None
            else np.array([float(world_pos[0]), float(world_pos[1]), 0.002], dtype=np.float64)
        )
        self._drag_gap_mm = float(drop_gap_mm)
        self.apply_ball_drag_pin()
        mujoco.mj_forward(self.m, self.d)

    def release_ball_drag_physically(self) -> tuple[bool, float, float, float]:
        """Unpin the 3D rigid-body ball right where held so real MuJoCo gravity & collisions take over!"""
        pos = (
            self._drag_preview_pos.copy()
            if self._drag_preview_pos is not None
            else self.d.qpos[self.ball_qadr : self.ball_qadr + 3].copy()
        )
        on_blade = bool(self._drag_on_blade)
        u_mm, w_mm = self._drag_uw_mm
        gap_mm = float(getattr(self, "_drag_gap_mm", 50.0))
        self.ball_dragging = False
        self._drag_preview_pos = None
        self._drag_on_blade = False
        self.d.qpos[self.ball_qadr : self.ball_qadr + 3] = pos
        self.d.qpos[self.ball_qadr + 3 : self.ball_qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.d.qvel[self.ball_vadr : self.ball_vadr + 6] = 0.0
        mujoco.mj_forward(self.m, self.d)
        return on_blade, u_mm, w_mm, gap_mm

    def apply_ball_drag_pin(self) -> None:
        if self.ball_dragging and self._drag_preview_pos is not None:
            self.d.qpos[self.ball_qadr : self.ball_qadr + 3] = self._drag_preview_pos
            self.d.qpos[self.ball_qadr + 3 : self.ball_qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            self.d.qvel[self.ball_vadr : self.ball_vadr + 6] = 0.0

    def cancel_ball_drag(self, *, park: bool = False) -> None:
        self.ball_dragging = False
        self._drag_preview_pos = None
        self._drag_on_blade = False
        if park:
            self.park_ball()

    def render_wrist_bgr(self) -> np.ndarray:
        self.ren_wrist.update_scene(self.d, camera="wrist")
        return cv2.cvtColor(self.ren_wrist.render(), cv2.COLOR_RGB2BGR)

    def render_top_bgr(self) -> np.ndarray:
        self.ren_wrist.update_scene(self.d, camera="top")
        return cv2.cvtColor(self.ren_wrist.render(), cv2.COLOR_RGB2BGR)

    def render_3d_bgr(self) -> np.ndarray:
        self.ren_3d.update_scene(self.d, camera=self.cam3d)
        self._cam_scene_ready = True
        bgr = cv2.cvtColor(self.ren_3d.render(), cv2.COLOR_RGB2BGR)
        if self.ball_dragging and self._drag_preview_pos is not None:
            surf_pt = getattr(self, "_drag_land_pos", None)
            if surf_pt is None:
                surf_pt = np.array([self._drag_preview_pos[0], self._drag_preview_pos[1], 0.002], dtype=np.float64)
            p_ball = self.project_world_to_pixel(self._drag_preview_pos)
            p_surf = self.project_world_to_pixel(surf_pt)
            col = (72, 215, 110) if self._drag_on_blade else (40, 175, 250)
            gap_mm = float(getattr(self, "_drag_gap_mm", 50.0))
            if p_ball is not None and p_surf is not None:
                cv2.line(bgr, p_ball, p_surf, col, 2, cv2.LINE_AA)
                cv2.circle(bgr, p_surf, 16, col, 2, cv2.LINE_AA)
                cv2.circle(bgr, p_surf, 4, col, -1, cv2.LINE_AA)
                lbl = (
                    f"FREE DROP h={gap_mm:.0f}mm ({self._drag_uw_mm[0]:+.0f},{self._drag_uw_mm[1]:+.0f})"
                    if self._drag_on_blade
                    else f"FREE DROP -> DESK (h={gap_mm:.0f}mm)"
                )
                cv2.putText(bgr, lbl, (max(12, p_surf[0] - 110), max(28, p_surf[1] - 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.54, col, 2, cv2.LINE_AA)
        return bgr


class SimHarnessBackend(BaseHarnessController):
    """HD Interactive 30 Hz MuJoCo Sandbox Backend (REST startup + Physical Leader paddle grasp + Drag-and-Drop ball)."""

    def __init__(self, cfg: HarnessConfig) -> None:
        super().__init__(cfg)
        self._thread: threading.Thread | None = None
        self._virtual_leader_deg = np.array(SIM_REST_Q_DEG, dtype=np.float64)
        self._virtual_grip_pct = SIM_REST_GRIP_PCT
        self._sim_has_ball = False
        self._active_drag_seq: int = 0
        self._closed_drag_seq: int = 0
        self._drag_pick_offset: tuple[float, float] = (0.0, 0.0)
        self._drag_pick_seq: int | None = None

    def start(self) -> None:
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="SimHarnessLoop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self.recorder.close()

    def _loop(self) -> None:
        # All MuJoCo EGL rendering stays strictly inside this single thread!
        world = _InteractiveSimWorld(
            xml_path=self.cfg.sim_scene_xml,
            cn2_config=self.cfg.cn2_config,
            seed=self.cfg.sim_seed,
        )
        if self.cfg.sim_start_pose == "ready":
            q_init_cmd_deg, grip_init_pct = world.reset_to_ready_grasped()
            init_reason = "仿真就绪 · 已持拍水平定住 (HOLD)"
        else:
            q_init_cmd_deg, grip_init_pct = world.reset_to_rest()
            init_reason = "仿真已按 REST 姿态定住 (HOLD) · 切 TELEOP 可直接用主臂夹起桌面球拍"

        self._virtual_leader_deg = q_init_cmd_deg.copy()
        self._virtual_grip_pct = float(grip_init_pct)
        self._sim_has_ball = False
        if self._prepare_method == "manual" and self.cfg.sim_start_pose == "rest":
            self.fsm.mode = HarnessMode.IDLE
            self.fsm.torque_enabled = False
            self.fsm._last_event = "🖐️ SIM Manual 模式（未上电 Torque OFF）：体检通过后点「Lock & Lift to Ready」模拟装拍并防刮桌平滑抬平"
            self._torque_on_since = None
        else:
            self.fsm.enter_hold(q_init_cmd_deg, self._virtual_grip_pct, reason=init_reason)
            self._torque_on_since = time.perf_counter()

        # Optionally attach real physical SO101Leader (strictly read-only, torque OFF!) just like Cartesian Control
        phys_leader = None
        phys_leader_lock: SerialPortLock | None = None
        phys_leader_port = ""
        phys_leader_msg = "未接入实体主臂，使用网页虚拟滑块"
        phys_leader_consec_err = 0
        leader_source = "virtual"

        def _release_phys_leader_lock() -> None:
            nonlocal phys_leader_lock
            if phys_leader_lock is not None:
                phys_leader_lock.release()
                phys_leader_lock = None

        def _try_connect_phys_leader() -> tuple[Any, str, str]:
            nonlocal phys_leader_lock
            port = (self.cfg.leader_port or "").strip()
            if not port or not os.path.exists(port):
                return None, "", f"未检测到实体主臂串口 ({port or '未配置'})，当前使用虚拟滑块"
            try:
                real_p = os.path.realpath(port)
                if not stat.S_ISCHR(os.stat(real_p).st_mode):
                    return None, "", "测试虚拟节点，使用网页虚拟滑块"
            except OSError as exc:
                return None, "", f"实体主臂串口不可访问 ({exc})"
            l_cal_dir = self.cfg.leader_calibration_dir or auto_discover_calibration_dir("leader", self.cfg.leader_id)
            if l_cal_dir is None or not (l_cal_dir / f"{self.cfg.leader_id}.json").is_file():
                return None, "", f"缺少主臂标定档 {self.cfg.leader_id}.json，使用网页虚拟滑块"
            _release_phys_leader_lock()
            lock = SerialPortLock(real_p)
            lock_ok, lock_msg = lock.acquire()
            if not lock_ok:
                return None, "", lock_msg
            try:
                from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig
                from lerobot.teleoperators.so_leader.so_leader import SO101Leader

                ld = SO101Leader(
                    SO101LeaderConfig(
                        port=port,
                        id=self.cfg.leader_id,
                        calibration_dir=l_cal_dir,
                        use_degrees=True,
                    )
                )
                ld.bus.connect()
                if not ld.bus.is_calibrated:
                    ld.bus.disconnect(disable_torque=False)
                    lock.release()
                    return None, "", f"串口 {os.path.basename(real_p)} 与 {self.cfg.leader_id}.json 标定不匹配（可能主从接反）"
                configure_safe_leader_registers(ld.bus, num_retry=3)
                phys_leader_lock = lock
                return ld, real_p, f"实体主臂在线 ({os.path.basename(real_p)} · 零力矩只读)"
            except Exception as exc:
                lock.release()
                return None, "", f"实体主臂未连接 ({format_so101_bus_error(exc)})"

        phys_leader, phys_leader_port, phys_leader_msg = _try_connect_phys_leader()
        if phys_leader is not None:
            leader_source = "physical"
            self.fsm._last_event = f"{init_reason} · {phys_leader_msg}"

        # Seed initial wrist frame, vision diagnostics, FK, and capabilities before ready_evt
        q_init_meas = np.rad2deg(world.d.qpos[world.q_adr])
        g_init_meas = _grip_rad_to_pct(float(world.d.qpos[world.grip_qadr]))
        init_wrist = world.render_wrist_bgr()
        init_det = detect_white_ball_on_blade(init_wrist)
        self._blade_visible_consec = 1 if init_det.blade_found else 0
        self._last_vision_diag = compute_wrist_vision_diag(init_wrist, init_det, self._blade_visible_consec)
        init_blade_fk = world.live_blade_fk() if world.paddle_grasped else self.leveler.blade_fk(q_init_meas)
        init_grip_fk = world.live_gripper_fk()
        init_grasp_state = world.handle_alignment(q_init_meas)
        init_caps = evaluate_capabilities(
            CapabilityInput(
                backend="sim",
                mode=self.fsm.mode,
                torque_enabled=self.fsm.torque_enabled,
                dry_run=False,
                leader_connected=True,
                leader_aligned=(phys_leader is None),
                leader_max_diff_deg=0.0 if phys_leader is None else None,
                sim_paddle_grasped=world.paddle_grasped,
                gripper_locked=world.paddle_grasped,
                grip_pct=g_init_meas,
                blade_visible=init_det.blade_found,
                blade_visible_consec=self._blade_visible_consec,
                wrist_cam_ok=True,
                blade_fk=init_blade_fk,
                wrist_flex_deg=float(q_init_meas[3]),
                min_voltage_v=5.0,
                max_temp_c=33.5,
                prepare_method=self._prepare_method,
                rl_task_mode=self.cfg.rl_task_mode,
                juggle_policy_available=self.ctrl_juggle is not None,
                juggle_tape_confirmed=self._juggle_tape_confirmed,
                q_deg=tuple(float(x) for x in q_init_meas),
            ),
            self.cfg,
        )
        with self._state_lock:
            self._snapshot.update(init_caps.to_state_dict())
            self._snapshot.update(
                {
                    "mode": self.fsm.mode.value,
                    "torque_enabled": self.fsm.torque_enabled,
                    "leader_connected": True,
                    "leader_source": leader_source,
                    "phys_leader_connected": phys_leader is not None,
                    "phys_leader_port": phys_leader_port,
                    "phys_leader_msg": phys_leader_msg,
                    "leader_aligned": phys_leader is None,
                    "leader_max_diff_deg": 0.0 if phys_leader is None else None,
                    "q_deg": [round(float(x), 2) for x in q_init_meas],
                    "q_target_deg": [round(float(x), 2) for x in q_init_cmd_deg],
                    "grip_pct": round(g_init_meas, 1),
                    "fk_frame": "blade" if world.paddle_grasped else "gripper",
                    "blade_fk": init_blade_fk if world.paddle_grasped else None,
                    "gripper_fk": init_grip_fk,
                    "vision_diag": self._last_vision_diag,
                    "sim_paddle_grasped": world.paddle_grasped,
                    "sim_handle_dist_mm": init_grasp_state["handle_dist_mm"],
                    "sim_grasp_hint": init_grasp_state["hint_zh"],
                    "sim_grasp_state": init_grasp_state,
                    "event_msg": self.fsm._last_event,
                }
            )
        self.ready_evt.set()

        dt_target = 1.0 / self.cfg.fps
        t_prev = time.perf_counter()
        q_cmd_prev_deg = np.rad2deg(world.d.ctrl[world.act_ids])
        delay_q: deque[np.ndarray] = deque([q_cmd_prev_deg.copy()] * max(1, self.cfg.sim_latency + 1))
        tick = 0
        hz_ema = self.cfg.fps
        last_volt_6 = np.full(6, 5.0, dtype=np.float64)
        last_temp_6 = np.full(6, 33.5, dtype=np.float64)
        last_blade_found = bool(init_det.blade_found)
        sim_pending_manual_mount = False

        def _reset_delay_to(q_deg: np.ndarray) -> None:
            nonlocal q_cmd_prev_deg
            q_cmd_prev_deg = q_deg.copy()
            delay_q.clear()
            for _ in range(max(1, self.cfg.sim_latency + 1)):
                delay_q.append(q_deg.copy())
            self._ramp_queue.clear()

        def _compute_sim_caps(
            q_cur: np.ndarray,
            g_cur: float,
            leader_now: np.ndarray,
            volt_now: np.ndarray,
            temp_now: np.ndarray,
        ) -> tuple[CapabilityReport, bool, float | None, str | None, list[float], dict[str, float]]:
            l_al, l_md, l_ws, l_df = compute_leader_alignment(
                q_cur, leader_now, max_align_deg=self.cfg.teleop_max_align_deg
            )
            bfk = world.live_blade_fk() if world.paddle_grasped else self.leveler.blade_fk(q_cur)
            c = evaluate_capabilities(
                CapabilityInput(
                    backend="sim",
                    mode=self.fsm.mode,
                    torque_enabled=self.fsm.torque_enabled,
                    dry_run=False,
                    leader_connected=True,
                    leader_aligned=bool(l_al),
                    leader_max_diff_deg=l_md,
                    leader_worst_joint=l_ws,
                    sim_paddle_grasped=world.paddle_grasped,
                    gripper_locked=world.paddle_grasped,
                    grip_pct=g_cur,
                    blade_visible=last_blade_found,
                    blade_visible_consec=self._blade_visible_consec,
                    wrist_cam_ok=True,
                    blade_fk=bfk,
                    wrist_flex_deg=float(q_cur[3]),
                    min_voltage_v=float(np.min(volt_now)),
                    max_temp_c=float(np.max(temp_now)),
                    workflow_stage=self._workflow_stage,
                    estop_active=self._estop_active,
                    retract_active=self._retract.active,
                    lift_active=self._lift.active,
                    prepare_started=self._prepare_started,
                    rl_policy_enabled=self._rl_policy_enabled,
                    prepare_method=self._prepare_method,
                    rl_task_mode=self.cfg.rl_task_mode,
                    juggle_policy_available=self.ctrl_juggle is not None,
                    juggle_tape_confirmed=self._juggle_tape_confirmed,
                    q_deg=tuple(float(x) for x in q_cur),
                ),
                self.cfg,
            )
            return c, l_al, l_md, l_ws, l_df, bfk

        try:
            while not self._stop_evt.is_set():
                t0 = time.perf_counter()
                wall_s = time.time()
                dt = max(1e-3, t0 - t_prev)
                t_prev = t0
                hz_ema = 0.9 * hz_ema + 0.1 * (1.0 / dt)

                q_meas_deg = np.rad2deg(world.d.qpos[world.q_adr])
                qd_meas_deg = np.rad2deg(world.d.qvel[world.v_adr])
                grip_meas_pct = _grip_rad_to_pct(float(world.d.qpos[world.grip_qadr]))

                # Read live physical Leader arm angles + gripper trigger at 30 Hz (zero torque, passive!)
                phys_leader_deg: np.ndarray | None = None
                phys_leader_grip: float | None = None
                if phys_leader is not None:
                    try:
                        l_dict = bus_sync_read_with_retry(phys_leader.bus, "Present_Position", num_retry=2)
                        phys_leader_deg = np.array([float(l_dict[j]) for j in ARM_JOINTS], dtype=np.float64)
                        phys_leader_grip = float(l_dict["gripper"])
                        phys_leader_consec_err = 0
                    except Exception as exc:
                        phys_leader_consec_err += 1
                        flush_bus_buffers(phys_leader.bus)
                        if phys_leader_consec_err >= 5:
                            phys_leader_msg = f"实体主臂通信中断（已切回虚拟滑块）：{format_so101_bus_error(exc)}"
                            try:
                                phys_leader.bus.disconnect(disable_torque=False)
                            except Exception:
                                pass
                            _release_phys_leader_lock()
                            phys_leader = None
                            phys_leader_port = ""
                            phys_leader_consec_err = 0
                            leader_source = "virtual"
                            if self.fsm.mode == HarnessMode.TELEOP:
                                self.fsm.enter_hold(q_cmd_prev_deg, grip_meas_pct, reason="实体主臂断开 · 自动定住 (HOLD)")

                active_leader_deg = (
                    phys_leader_deg if (leader_source == "physical" and phys_leader_deg is not None) else self._virtual_leader_deg
                )
                active_leader_grip = (
                    phys_leader_grip if (leader_source == "physical" and phys_leader_grip is not None) else self._virtual_grip_pct
                )

                # Drain queued operator commands with live Single-Source-of-Truth capability enforcement
                while self._cmd_queue:
                    cmd, item = self._cmd_queue.popleft()
                    pl = item["payload"]
                    blockers: list[str] = []
                    extra_res: dict[str, Any] = {}
                    pose_locked = (self._workflow_stage == "rl") or self._estop_active or self._retract.active
                    pose_lock_msg = (
                        "紧急停止已激活，禁止调整姿态（请先点击「恢复」）。"
                        if self._estop_active
                        else (
                            "正在平滑回 REST 位姿中，暂不可调整姿态。"
                            if self._retract.active
                            else "当前处于 RL 模式，姿态已锁定不可调整（如需重新定位请点「停止并结束」）。"
                        )
                    )
                    if cmd == "check_leader":
                        if phys_leader is not None:
                            leader_source = "physical"
                            ok, msg = True, f"{phys_leader_msg}（已选为当前主臂输入）"
                        else:
                            phys_leader, phys_leader_port, phys_leader_msg = _try_connect_phys_leader()
                            if phys_leader is not None:
                                leader_source = "physical"
                                ok, msg = True, f"实体主臂连接成功：{phys_leader_msg}"
                            else:
                                ok, msg = False, phys_leader_msg
                    elif cmd == "set_sim_leader_source":
                        if pose_locked:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        else:
                            want = str(pl.get("source", "virtual")).strip().lower()
                            if want == "physical":
                                if phys_leader is None:
                                    phys_leader, phys_leader_port, phys_leader_msg = _try_connect_phys_leader()
                                if phys_leader is not None:
                                    leader_source = "physical"
                                    if self.fsm.mode == HarnessMode.TELEOP:
                                        self.fsm.enter_hold(q_cmd_prev_deg, grip_meas_pct, reason="切换实体主臂 · 先定住 (HOLD)")
                                    ok, msg = True, f"已切换为实体主臂控制：{phys_leader_msg}"
                                else:
                                    ok, msg = False, phys_leader_msg
                            else:
                                leader_source = "virtual"
                                self._virtual_leader_deg = q_meas_deg.copy()
                                self._virtual_grip_pct = grip_meas_pct
                                ok, msg = True, "已切换为网页虚拟主臂滑块（已同步当前仿真姿态）。"
                    elif cmd == "sim_snap_to_leader":
                        if pose_locked or self.fsm.mode == HarnessMode.RL_ACTIVE:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        else:
                            self._prepare_stable_s = 0.0
                            q_c = world.snap_arm_to_deg(active_leader_deg, active_leader_grip)
                            _reset_delay_to(q_c)
                            self.fsm.enter_hold(q_c, active_leader_grip, reason="仿真臂已同步到主臂当前姿态（偏差 0.0°）")
                            q_meas_deg = np.rad2deg(world.d.qpos[world.q_adr])
                            grip_meas_pct = _grip_rad_to_pct(float(world.d.qpos[world.grip_qadr]))
                            ok, msg = True, "仿真臂已同步到主臂当前姿态（偏差 0.0°），现在点击「切换遥操 TELEOP」即可带动仿真！"
                    elif cmd == "sim_reset_rest":
                        if pose_locked or self.fsm.mode == HarnessMode.RL_ACTIVE:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        else:
                            self._prepare_stable_s = 0.0
                            self._prepare_started = False
                            self._closed_drag_seq = max(self._closed_drag_seq, self._active_drag_seq)
                            world.cancel_ball_drag(park=False)
                            self._clear_blade_anchor()
                            q_rest, g_rest = world.reset_to_rest()
                            self._sim_has_ball = False
                            self._blade_visible_consec = 0
                            last_blade_found = False
                            self._trail_mm.clear()
                            self._virtual_leader_deg = q_rest.copy()
                            self._virtual_grip_pct = g_rest
                            _reset_delay_to(q_rest)
                            self.fsm.enter_hold(q_rest, g_rest, reason="仿真已重置为 REST 姿态 · 球拍归位桌面支架")
                            q_meas_deg = np.rad2deg(world.d.qpos[world.q_adr])
                            grip_meas_pct = _grip_rad_to_pct(float(world.d.qpos[world.grip_qadr]))
                            ok, msg = True, "仿真已重置为 REST 休息姿态，自由球拍已放回桌面支架。"
                    elif cmd in ("sim_reset_ready", "sim_quick_grasp_ready"):
                        if pose_locked or self.fsm.mode == HarnessMode.RL_ACTIVE:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        else:
                            self._prepare_stable_s = 0.0
                            self._closed_drag_seq = max(self._closed_drag_seq, self._active_drag_seq)
                            world.cancel_ball_drag(park=False)
                            self._clear_blade_anchor()
                            q_rdy, g_rdy = world.reset_to_ready_grasped()
                            self._sim_has_ball = False
                            self._blade_visible_consec = 0
                            self._trail_mm.clear()
                            self._virtual_leader_deg = q_rdy.copy()
                            self._virtual_grip_pct = g_rdy
                            _reset_delay_to(q_rdy)
                            leader_source = "virtual"
                            self._prepare_started = True
                            self.fsm.enter_hold(q_rdy, g_rdy, reason="已快捷持拍就绪 · 请点击「Prepare Complete」进入 RL Mode")
                            q_meas_deg = np.rad2deg(world.d.qpos[world.q_adr])
                            grip_meas_pct = _grip_rad_to_pct(float(world.d.qpos[world.grip_qadr]))
                            ok, msg = True, "已快捷持拍到 Ready 姿态，现在请点击「Prepare Complete」进入 RL Mode！"
                    elif cmd == "sim_teleop_pose":
                        if pose_locked:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        else:
                            self._prepare_stable_s = 0.0
                            if "q_deg" in pl and len(pl["q_deg"]) == 5:
                                self._virtual_leader_deg = np.asarray(pl["q_deg"], dtype=np.float64)
                                leader_source = "virtual"
                            if "grip_pct" in pl:
                                self._virtual_grip_pct = float(np.clip(float(pl["grip_pct"]), 0.0, 100.0))
                                leader_source = "virtual"
                            if pl.get("preset") == "ready":
                                q_rdy, g_rdy = world.reset_to_ready_grasped()
                                self._blade_visible_consec = 0
                                self._virtual_leader_deg = q_rdy.copy()
                                self._virtual_grip_pct = g_rdy
                                _reset_delay_to(q_rdy)
                                self.fsm.enter_hold(q_rdy, g_rdy, reason="已快捷持拍到水平 Ready 姿态 (HOLD)")
                            ok, msg = True, "主臂目标姿态已更新。"
                    elif cmd == "sim_align_leader":
                        if pose_locked:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        elif leader_source == "physical" and phys_leader_deg is not None:
                            q_c = world.snap_arm_to_deg(phys_leader_deg, phys_leader_grip or grip_meas_pct)
                            _reset_delay_to(q_c)
                            self.fsm.enter_hold(q_c, grip_meas_pct, reason="仿真臂已同步对齐实体主臂姿态（偏差 0.0°）")
                            q_meas_deg = np.rad2deg(world.d.qpos[world.q_adr])
                            ok, msg = True, "已将仿真臂同步对齐到实体主臂当前姿态（偏差 0.0°），可直接切换 TELEOP！"
                        else:
                            self._virtual_leader_deg = q_meas_deg.copy()
                            ok, msg = True, "已将虚拟主臂对齐到从臂当前姿态（偏差 0.0°），可随时切入 TELEOP。"
                    elif cmd == "sim_offset_leader":
                        if pose_locked:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        else:
                            leader_source = "virtual"
                            off = float(pl.get("offset_deg", 24.0))
                            signed_off = -abs(off) if (q_meas_deg[2] + abs(off) > 90.0) else abs(off)
                            self._virtual_leader_deg = q_meas_deg.copy()
                            self._virtual_leader_deg[2] = float(np.clip(q_meas_deg[2] + signed_off, -90.0, 90.0))
                            ok, msg = True, f"已将虚拟主臂肘关节偏移 {signed_off:+.0f}°（点击 Start Teleop 将自动平滑软追随对齐）。"
                    elif cmd == "sim_pick_ball_3d":
                        nx = _finite_float(pl.get("nx", 0.5), 0.5)
                        ny = _finite_float(pl.get("ny", 0.5), 0.5)
                        raw_seq = pl.get("drag_seq")
                        seq_i = int(raw_seq) if raw_seq is not None else None
                        if seq_i is not None and seq_i <= self._closed_drag_seq:
                            extra_res.update({"hit": False, "stale": True})
                            ok, msg = True, "已忽略过期拖球抓取请求"
                        else:
                            hit = world.raycast_hit_ball(nx, ny)
                            extra_res["hit"] = bool(hit)
                            if hit:
                                if seq_i is not None:
                                    self._active_drag_seq = max(self._active_drag_seq, seq_i)
                                pin_info = world.pin_ball_at_current_pos()
                                self._drag_pick_offset = world.compute_pick_ray_offset(nx, ny)
                                self._drag_pick_seq = seq_i if seq_i is not None else -1
                                extra_res.update(pin_info)
                            ok, msg = True, ("已抓住 3D 物理白球，松手自由落体" if hit else "未命中 3D 白球")
                    elif cmd == "sim_drag_ball_3d":
                        action = str(pl.get("action", "move")).strip().lower()
                        nx = _finite_float(pl.get("nx", 0.5), 0.5)
                        ny = _finite_float(pl.get("ny", 0.5), 0.5)
                        hover_mm = _finite_float(pl.get("height_mm", pl.get("drop_height_mm", 25.0)), 25.0)
                        raw_seq = pl.get("drag_seq")
                        seq_i = int(raw_seq) if raw_seq is not None else None
                        stale_seq = seq_i is not None and (seq_i <= self._closed_drag_seq or seq_i < self._active_drag_seq)
                        if stale_seq:
                            extra_res["stale"] = True
                            ok, msg = True, "已忽略过期 3D 拖球包"
                        elif action == "cancel":
                            if seq_i is not None:
                                self._closed_drag_seq = max(self._closed_drag_seq, seq_i)
                            self._drag_pick_offset = (0.0, 0.0)
                            self._drag_pick_seq = None
                            park_ball = bool(pl.get("park", True))
                            world.cancel_ball_drag(park=park_ball)
                            if park_ball:
                                self._sim_has_ball = False
                            ok, msg = True, "已取消 3D 拖球。"
                        else:
                            if seq_i is not None and action == "move":
                                self._active_drag_seq = max(self._active_drag_seq, seq_i)
                            use_pick_off = (
                                world.ball_dragging
                                and self._drag_pick_seq is not None
                                and (
                                    (seq_i is None and self._drag_pick_seq == -1)
                                    or (seq_i is not None and seq_i == self._drag_pick_seq)
                                )
                            )
                            if use_pick_off:
                                eff_nx = float(np.clip(nx + self._drag_pick_offset[0], 0.0, 1.0))
                                eff_ny = float(np.clip(ny + self._drag_pick_offset[1], 0.0, 1.0))
                            else:
                                self._drag_pick_offset = (0.0, 0.0)
                                self._drag_pick_seq = None
                                eff_nx, eff_ny = nx, ny
                            hit = world.raycast_to_blade_plane(eff_nx, eff_ny, hover_height_mm=hover_mm)
                            extra_res.update(
                                {
                                    "hit": hit["hit"],
                                    "on_blade": hit["on_blade"],
                                    "u_mm": hit["u_mm"],
                                    "w_mm": hit["w_mm"],
                                    "dist_mm": hit["dist_mm"],
                                    "drop_gap_mm": hit["drop_gap_mm"],
                                }
                            )
                            if action == "move":
                                if hit["hit"]:
                                    world.set_ball_preview_3d(
                                        np.asarray(hit["world_pos"], dtype=np.float64),
                                        on_blade=hit["on_blade"],
                                        u_mm=hit["u_mm"],
                                        w_mm=hit["w_mm"],
                                        land_pos=np.asarray(hit["land_pos"], dtype=np.float64),
                                        drop_gap_mm=hit["drop_gap_mm"],
                                    )
                                    self._sim_has_ball = True
                                ok, msg = True, f"3D 悬停落高 {hit['drop_gap_mm']:.0f} mm"
                            elif action == "drop":
                                if seq_i is not None:
                                    self._closed_drag_seq = max(self._closed_drag_seq, seq_i)
                                self._drag_pick_offset = (0.0, 0.0)
                                self._drag_pick_seq = None
                                if hit["hit"]:
                                    world.set_ball_preview_3d(
                                        np.asarray(hit["world_pos"], dtype=np.float64),
                                        on_blade=hit["on_blade"],
                                        u_mm=hit["u_mm"],
                                        w_mm=hit["w_mm"],
                                        land_pos=np.asarray(hit["land_pos"], dtype=np.float64),
                                        drop_gap_mm=hit["drop_gap_mm"],
                                    )
                                on_blade_rel, u_rel, w_rel, gap_rel = world.release_ball_drag_physically()
                                self._sim_has_ball = True
                                if on_blade_rel:
                                    ok, msg = (
                                        True,
                                        f"松手自由落体！白球从拍面上方 {gap_rel:.0f} mm 处垂直落下 ({u_rel:+.0f}, {w_rel:+.0f}) mm",
                                    )
                                else:
                                    self._trail_mm.clear()
                                    ok, msg = (
                                        True,
                                        f"松手自由落体！白球在拍面外自然掉落桌面（h={gap_rel:.0f} mm），可在 3D 视图抓起或从右侧重拖。",
                                    )
                            else:
                                ok, msg = False, f"不支持的 3D 拖球动作: {action}"
                    elif cmd == "sim_drop_ball":
                        if not world.paddle_grasped:
                            ok, msg = False, "尚未持拍，请先抓取桌面球拍（或点击「🏓 快捷持拍」）后再放白球到拍面。"
                            blockers = [msg]
                        else:
                            self._closed_drag_seq = max(self._closed_drag_seq, self._active_drag_seq)
                            world.cancel_ball_drag(park=False)
                            u_mm = float(pl.get("u_mm", world.rng.uniform(-16.0, 16.0)))
                            w_mm = float(pl.get("w_mm", world.rng.uniform(-16.0, 16.0)))
                            height_mm = float(pl.get("height_mm", 6.0))
                            speed_mps = float(pl.get("speed_mps", 0.015))
                            world.spawn_ball_on_blade(u_mm=u_mm, w_mm=w_mm, height_mm=height_mm, speed_mps=speed_mps)
                            self._sim_has_ball = True
                            ok, msg = True, f"已将白球放至拍面 ({u_mm:+.0f}, {w_mm:+.0f}) mm（落高 {height_mm:.0f} mm）"
                    elif cmd == "sim_nudge_ball":
                        if self._sim_has_ball:
                            _, _, u_ax, w_ax = world.blade_frame()
                            if "dv_u_mps" in pl or "dv_w_mps" in pl:
                                dv_u = float(np.clip(float(pl.get("dv_u_mps", 0.0)), -0.35, 0.35))
                                dv_w = float(np.clip(float(pl.get("dv_w_mps", 0.0)), -0.35, 0.35))
                                world.d.qvel[world.ball_vadr : world.ball_vadr + 3] += dv_u * u_ax + dv_w * w_ax
                                ok, msg = True, f"已对白球施加定向弹拨 ({dv_u:+.2f}, {dv_w:+.2f}) m/s"
                            else:
                                ang = float(world.rng.uniform(0.0, 2.0 * math.pi))
                                dv = float(pl.get("dv_mps", 0.14))
                                world.d.qvel[world.ball_vadr : world.ball_vadr + 3] += dv * (math.cos(ang) * u_ax + math.sin(ang) * w_ax)
                                ok, msg = True, f"已对白球施加 {dv:.2f} m/s 随机扰动"
                        else:
                            ok, msg = False, "拍面上还没有白球，请在左侧 MuJoCo 3D 视图中拖放白球到拍面。"
                    elif cmd == "sim_camera_orbit":
                        world.orbit_camera(
                            d_azimuth=_finite_float(pl.get("d_azimuth", 0.0)),
                            d_elevation=_finite_float(pl.get("d_elevation", 0.0)),
                            d_distance=_finite_float(pl.get("d_distance", 0.0)),
                            d_pan_x=_finite_float(pl.get("d_pan_x", 0.0)),
                            d_pan_y=_finite_float(pl.get("d_pan_y", 0.0)),
                            reset=bool(pl.get("reset", False)),
                        )
                        extra_res["lookat"] = [round(float(x), 4) for x in world.cam3d.lookat]
                        ok, msg = True, "3D camera updated."
                    elif cmd == "sim_camera_preset":
                        preset = str(pl.get("preset", "default")).strip().lower()
                        world.apply_camera_preset(preset)
                        extra_res["lookat"] = [round(float(x), 4) for x in world.cam3d.lookat]
                        ok, msg = True, f"3D camera preset: {preset}"
                    elif cmd == "sim_set_background":
                        bg_preset = str(pl.get("preset", "studio_clean")).strip().lower()
                        bg_seed = pl.get("seed")
                        info = world.apply_background(
                            bg_preset,
                            seed=(int(bg_seed) if bg_seed is not None else None),
                        )
                        if self.fsm.mode != HarnessMode.RL_ACTIVE:
                            self._clear_blade_anchor()
                        label_zh = next(
                            (p["label_zh"] for p in SIM_BACKGROUND_PRESETS if p["id"] == info["preset"]),
                            info["preset"],
                        )
                        extra_res["sim_background"] = info["preset"]
                        extra_res["bg_info"] = info
                        ok, msg = True, f"已切换 SIM 背景：{label_zh}（3D 与腕摄已实时同步）"
                    elif cmd == "sim_remove_ball":
                        self._closed_drag_seq = max(self._closed_drag_seq, self._active_drag_seq)
                        world.cancel_ball_drag(park=True)
                        self._sim_has_ball = False
                        self._trail_mm.clear()
                        ok, msg = True, "已移走白球（验证落球立刻定住）"
                    elif cmd == "lock_and_lift_to_ready":
                        cmd_caps, _, _, _, _, _ = _compute_sim_caps(
                            q_meas_deg, grip_meas_pct, active_leader_deg, last_volt_6, last_temp_6
                        )
                        if not cmd_caps.can_lock_and_lift:
                            ok, msg, blockers = (
                                False,
                                "上电前安全检测未通过，禁止上电：" + "；".join(cmd_caps.lock_and_lift_blockers),
                                list(cmd_caps.lock_and_lift_blockers),
                            )
                        else:
                            # SIM Manual Prepare: mount paddle cleanly in mid-air once clear of desk (zero ground-penetration impulse!)
                            if not world.paddle_grasped:
                                if float(world.live_gripper_fk()["z_mm"]) >= 115.0:
                                    grip_meas_pct = world.mount_paddle_manual_in_jaws()
                                    self._virtual_grip_pct = grip_meas_pct
                                    sim_pending_manual_mount = False
                                else:
                                    sim_pending_manual_mount = True
                                    grip_meas_pct = _grip_rad_to_pct(GRIPPER_CLAMPED_RAD)
                                    self._virtual_grip_pct = grip_meas_pct
                            ok, msg, blockers = self._apply_common_command(
                                cmd, pl, q_meas_deg, grip_meas_pct, active_leader_deg, cmd_caps, t0, wall_s
                            )
                            if ok:
                                _reset_delay_to(q_meas_deg)
                            else:
                                sim_pending_manual_mount = False
                    elif cmd == "sim_randomize_grasp":
                        if pose_locked or self.fsm.mode == HarnessMode.RL_ACTIVE:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        else:
                            self._prepare_stable_s = 0.0
                            self._closed_drag_seq = max(self._closed_drag_seq, self._active_drag_seq)
                            world.cancel_ball_drag(park=False)
                            self._clear_blade_anchor()
                            new_seed = int(pl.get("seed", world.rng.integers(1, 999_999)))
                            q_rdy, g_rdy = world.reset_to_ready_grasped(dr_seed=new_seed)
                            self._sim_has_ball = False
                            self._blade_visible_consec = 0
                            self._trail_mm.clear()
                            self._virtual_leader_deg = q_rdy.copy()
                            self._virtual_grip_pct = g_rdy
                            _reset_delay_to(q_rdy)
                            self.fsm.enter_hold(q_rdy, g_rdy, reason=f"随机夹紧抓姿 seed={new_seed}")
                            ok, msg = True, f"已随机物理夹紧抓姿（抓歪 {world.grasp_tilt_deg:.1f}° · 5V限幅 {world.torque_cap_nm:.2f} Nm）。"
                    else:
                        if cmd in ("hold", "estop", "return_to_rest", "complete_prepare", "cancel_rl_mode") and self.fsm.torque_enabled:
                            pl = {**pl, "_q_hold_ref_deg": q_cmd_prev_deg}
                        if cmd in ("level_paddle", "complete_prepare") and world.paddle_grasped:
                            pl = {**pl, "_live_blade_fk": world.live_blade_fk()}
                        if cmd == "return_to_rest":
                            self._closed_drag_seq = max(self._closed_drag_seq, self._active_drag_seq)
                            world.cancel_ball_drag(park=True)
                            self._sim_has_ball = False
                            pl = {**pl, "_sim_paddle_grasped": world.paddle_grasped}
                        if cmd == "estop":
                            self._closed_drag_seq = max(self._closed_drag_seq, self._active_drag_seq)
                            world.cancel_ball_drag(park=False)
                        cur_l = phys_leader_deg if (leader_source == "physical" and phys_leader_deg is not None) else self._virtual_leader_deg
                        cmd_caps, _, _, _, _, _ = _compute_sim_caps(q_meas_deg, grip_meas_pct, cur_l, last_volt_6, last_temp_6)
                        ok, msg, blockers = self._apply_common_command(
                            cmd, pl, q_meas_deg, grip_meas_pct, cur_l, cmd_caps, t0, wall_s
                        )
                    item["res"]["ok"] = ok
                    item["res"]["msg"] = msg
                    if extra_res:
                        item["res"].update(extra_res)
                    if blockers:
                        item["res"]["blockers"] = blockers
                    item["evt"].set()

                # Re-sync active_leader_deg in case command switched leader_source or updated virtual leader
                active_leader_deg = (
                    phys_leader_deg if (leader_source == "physical" and phys_leader_deg is not None) else self._virtual_leader_deg
                )
                active_leader_grip = (
                    phys_leader_grip if (leader_source == "physical" and phys_leader_grip is not None) else self._virtual_grip_pct
                )

                # Step Alice System 0 3-waypoint Return-to-Rest or Lock & Lift to Ready trajectory if active; else pop Cartesian ramp
                if self._retract.active and self.fsm.mode == HarnessMode.HOLD:
                    rt = self._retract.step(q_meas_deg, grip_meas_pct)
                    self.fsm.q_hold_deg = rt.q_target_deg.copy()
                    self.fsm.grip_hold_pct = float(rt.grip_target_pct)
                    self.fsm._last_event = self._retract._last_msg
                    if rt.release_sim_paddle_now and world.paddle_grasped:
                        world.force_release_paddle_onto_cradle()
                        world.park_ball()
                        self._sim_has_ball = False
                        self._trail_mm.clear()
                    if rt.done:
                        self._virtual_leader_deg = q_meas_deg.copy()
                        self._virtual_grip_pct = grip_meas_pct
                        self._retract_torque_off_on_done = False
                        self._workflow_stage = "prepare"
                        if self._prepare_method == "manual":
                            self.fsm.request_torque_off(hand_supported=True)
                            self._torque_on_since = None
                elif self._lift.active and self.fsm.mode == HarnessMode.HOLD:
                    lt = self._lift.step(q_meas_deg, grip_meas_pct)
                    self.fsm.q_hold_deg = lt.q_target_deg.copy()
                    self.fsm.grip_hold_pct = float(lt.grip_target_pct)
                    self.fsm._last_event = self._lift._last_msg
                    if sim_pending_manual_mount and (not world.paddle_grasped):
                        if float(world.live_gripper_fk()["z_mm"]) >= 115.0 or (lt.done and lt.reached_ready):
                            grip_clamped_pct = world.mount_paddle_manual_in_jaws()
                            self._virtual_grip_pct = grip_clamped_pct
                            self.fsm.grip_hold_pct = float(grip_clamped_pct)
                            sim_pending_manual_mount = False
                    if lt.done and lt.reached_ready:
                        sim_pending_manual_mount = False
                        self._q_prepare_deg = self.fsm.q_hold_deg.copy()
                        self._grip_prepare_pct = float(self.fsm.grip_hold_pct)
                        self._sag_cal_done_for_prepare = False
                        self._workflow_stage = "rl"
                        self._rl_policy_enabled = False
                        self._returning_to_prepare = False
                        self._rl_safety_locked = False
                        self._rl_substate = "paused"
                        self._rl_rearm_clear_s = 0.0
                        self.fsm._last_event = "✓ Lock & Lift 到位！已锁定水平 Ready 姿态进入 RL Mode（定住不动），请选择模式并点「Start RL Mode」。"
                elif self.fsm.mode == HarnessMode.HOLD and self._ramp_queue:
                    self.fsm.set_hold_target(self._ramp_queue.popleft())

                # Render HD 640x480 wrist RGB -> run exact real white-ball detector (with empty-blade anchor) + Poly2/MLP mapper
                if (not world.paddle_grasped) or self.fsm.mode == HarnessMode.TELEOP:
                    self._clear_blade_anchor()
                wrist_bgr = world.render_wrist_bgr()
                det = detect_white_ball_on_blade(wrist_bgr, anchor=self._blade_anchor)
                p_est, vis_ok = self._predict_ball(det, bgr=wrist_bgr)
                # Render optional overhead Top camera: 30 Hz in wrist_top_fusion, 7.5 Hz preview in wrist_only (aligned with tick%2 JPEG)
                need_top_now = (self.cfg.juggle_sensor_mode == "wrist_top_fusion") or (tick % 4 == 0)
                if need_top_now:
                    top_bgr = world.render_top_bgr()
                    if self.fsm.mode == HarnessMode.RL_ARMED and not vis_ok and (not world.ball_dragging):
                        self.top_detector.capture_empty_background(top_bgr)
                    top_res = self.top_detector.detect(
                        top_bgr,
                        wrist_uv_norm=p_est,
                        wrist_visible=bool(vis_ok and not world.ball_dragging),
                    )
                    self._last_top_res = top_res
                else:
                    top_bgr = None
                    top_res = self._last_top_res
                cnn_blade_ok = bool(self.cfg.mapper_type == "cnn_v3" and self._last_cnn_pred is not None and self._last_cnn_pred.blade_found)
                last_blade_found = bool(det.blade_found or cnn_blade_ok)
                self._blade_visible_consec = (self._blade_visible_consec + 1) if last_blade_found else 0
                if tick % 2 == 0:
                    self._last_vision_diag = compute_wrist_vision_diag(wrist_bgr, det, self._blade_visible_consec)

                # Simulated 5 V telemetry derived directly from MuJoCo actuator forces (with 5 V rail RC smoothing)
                frc_nm = np.abs(world.d.actuator_force[world.act_ids])
                load_5 = np.clip(frc_nm / max(0.2, world.torque_cap_nm) * 100.0, 0.0, 100.0)
                g_load = 22.0 if world.paddle_grasped else 6.0
                load_6 = np.r_[load_5, g_load]
                cur_6 = load_6 * 8.5
                v_raw = max(4.35, 5.05 - 0.00022 * float(np.sum(cur_6)))
                v_sag = 0.80 * float(last_volt_6[0]) + 0.20 * v_raw
                volt_6 = np.full(6, v_sag, dtype=np.float64)
                temp_6 = np.full(6, 33.5 + 0.05 * float(load_6[2]), dtype=np.float64)
                last_volt_6 = volt_6
                last_temp_6 = temp_6

                # Keep sim_has_ball True whenever the physical ball is active in the workspace (paddle OR desk)
                if self._sim_has_ball:
                    bpos = world.d.qpos[world.ball_qadr : world.ball_qadr + 3]
                    if (not world.ball_is_in_scene()) or math.hypot(float(bpos[0]), float(bpos[1])) > 1.5:
                        self._sim_has_ball = False

                # Suppress ball_visible to FSM while user is actively 3D-dragging the ball so RL_ACTIVE never fires mid-drag!
                step_in = StepInput(
                    now_s=t0,
                    dt_s=dt,
                    q_meas_deg=q_meas_deg,
                    qd_meas_deg_s=qd_meas_deg,
                    grip_meas_pct=grip_meas_pct,
                    q_cmd_prev_deg=q_cmd_prev_deg,
                    ball_uv_norm=p_est,
                    ball_visible=bool(vis_ok and not world.ball_dragging),
                    blade_visible=det.blade_found,
                    voltage_v=volt_6,
                    current_ma=cur_6,
                    load_pct=load_6,
                    temp_c=temp_6,
                    leader_deg=active_leader_deg,
                    leader_grip_pct=active_leader_grip,
                    top_uv_norm=np.asarray(top_res.uv_norm, dtype=np.float64),
                    top_h_cm=float(top_res.est_height_cm),
                    top_visible=bool(top_res.ball_found and not world.ball_dragging),
                )
                out = self.fsm.step(step_in, wall_s=wall_s)

                # Cache/refresh clean empty-blade anchor during HOLD & RL_ARMED (sag_cal / waiting for ball)
                self._maybe_update_blade_anchor(
                    wrist_bgr,
                    det,
                    can_capture=(
                        world.paddle_grasped
                        and (not world.ball_dragging)
                        and (not self._retract.active)
                        and out.mode in (HarnessMode.HOLD, HarnessMode.RL_ARMED)
                    ),
                    in_sag_cal=(out.mode == HarnessMode.RL_ARMED and out.sag_cal_progress < 1.0),
                )

                # Orientation-gated smooth physical grasp engage / release controlled by Leader gripper trigger in TELEOP!
                grasp_evt, grasp_state = world.update_grasp(
                    out.grip_target_pct,
                    in_teleop=(out.mode == HarnessMode.TELEOP),
                    q_meas_deg=q_meas_deg,
                )
                if grasp_evt:
                    self.fsm._last_event = grasp_evt
                world.advance_weld_blend()

                # Apply delayed command in MuJoCo physics (clip all 5 joints so q_cmd_prev never winds past stops)
                q_cmd_now_deg = clip_arm_joints_deg(out.q_target_deg)
                if out.mode == HarnessMode.RL_ACTIVE:
                    delay_q.append(q_cmd_now_deg)
                    q_applied_deg = delay_q.popleft()
                else:
                    delay_q.clear()
                    for _ in range(max(1, self.cfg.sim_latency)):
                        delay_q.append(q_cmd_now_deg.copy())
                    q_applied_deg = q_cmd_now_deg

                if out.torque_enabled:
                    world.d.ctrl[world.act_ids] = np.deg2rad(q_applied_deg)
                    if world.paddle_grasped:
                        # Lock jaw cleanly on handle in HOLD/RL; allow opening in TELEOP to release
                        g_cmd = GRIPPER_CLAMPED_RAD if out.mode != HarnessMode.TELEOP else max(GRIPPER_CLAMPED_RAD, _grip_pct_to_rad(out.grip_target_pct))
                        world.d.ctrl[world.grip_act] = g_cmd
                    else:
                        world.d.ctrl[world.grip_act] = _grip_pct_to_rad(out.grip_target_pct)
                else:
                    world.d.ctrl[world.act_ids] = world.d.qpos[world.q_adr]
                    world.d.ctrl[world.grip_act] = world.d.qpos[world.grip_qadr]
                q_cmd_prev_deg = q_cmd_now_deg

                world.set_bounce_physics(self.cfg.rl_task_mode == "juggle")
                for _ in range(world.n_substeps):
                    if world.ball_dragging:
                        world.apply_ball_drag_pin()
                    mujoco.mj_step(world.m, world.d)
                if world.ball_dragging:
                    world.apply_ball_drag_pin()
                    mujoco.mj_forward(world.m, world.d)

                # Clean HD frames for Web UI; keep HUD banner on archived MP4
                wrist_clean = self._draw_manual_guide_overlay(
                    self._draw_cnn_v3_badge(
                        draw_detection_overlay(wrist_bgr, det, label="", banner_above=False, anchor=self._blade_anchor)
                    )
                )
                wrist_hud = self._draw_cnn_v3_badge(
                    draw_detection_overlay(
                        wrist_bgr,
                        det,
                        f"SIM WRIST [{out.mode.value}] | dist={out.dist_est_mm:.1f}mm | t={out.balance_s:.1f}s",
                        banner_above=True,
                        anchor=self._blade_anchor,
                    )
                )

                # Recorder hooks (include live_blade_fk metadata & per-tick blade FK for rollout forensics)
                live_fk_now = world.live_blade_fk() if world.paddle_grasped else self.leveler.blade_fk(q_meas_deg)
                if out.run_started is not None:
                    self.recorder.start_run(
                        out.run_started,
                        meta={
                            "initial_blade_fk": live_fk_now,
                            "q_prepare_deg": (
                                [round(float(x), 2) for x in self._q_prepare_deg]
                                if self._q_prepare_deg is not None
                                else [round(float(x), 2) for x in q_meas_deg]
                            ),
                            "grasp_tilt_deg": round(float(world.grasp_tilt_deg), 2),
                        },
                    )
                if out.mode == HarnessMode.RL_ACTIVE:
                    self.recorder.push_tick(
                        {
                            "t_s": out.balance_s,
                            "q_deg": q_meas_deg.copy(),
                            "q_target_deg": q_cmd_now_deg.copy(),
                            "action_rl": out.action_rl.copy(),
                            "ball_obs": out.ball_obs_4d.copy(),
                            "dist_mm": out.dist_est_mm,
                            "voltage_v": volt_6.copy(),
                            "current_ma": cur_6.copy(),
                            "load_pct": load_6.copy(),
                            "temp_c": temp_6.copy(),
                            "blade_fk": _blade_fk_vec(live_fk_now),
                        },
                        wrist_bgr=wrist_hud,
                    )
                if out.run_ended is not None:
                    self.recorder.end_run(out.run_ended)

                # Encode crisp HD MJPEG frames (15 Hz: 640x480 wrist Q90 + 960x720 4xMSAA 3D Twin Q92 + Top Cam Q82)
                if tick % 2 == 0:
                    arm_bgr = world.render_3d_bgr()
                    top_ov = (
                        self.top_detector.draw_overlay(
                            top_bgr,
                            top_res,
                            bridging_blind=bool(self.juggle_supervisor._top_bridge_active),
                        )
                        if top_bgr is not None
                        else None
                    )
                    j_w = _encode_jpg(wrist_clean, 90)
                    j_m = _encode_jpg(arm_bgr, 92)
                    j_t = _encode_jpg(top_ov, 82) if top_ov is not None else b""
                    with self._jpg_lock:
                        self._jpg_wrist = j_w
                        self._jpg_mujoco = j_m
                        if j_t:
                            self._jpg_top = j_t

                # Live telemetry, FK (blade when grasped, gripper when ungrasped), & unified capabilities
                grip_fk = world.live_gripper_fk()
                u_gt_m, w_gt_m, _, _ = world.ball_in_blade()
                radar_uv = p_est if (world.ball_dragging and vis_ok) else out.ball_obs_4d[:2]
                uw_mm = [round(float(radar_uv[0] * BLADE_RADIUS_M * 1000.0), 1), round(float(radar_uv[1] * BLADE_RADIUS_M * 1000.0), 1)]
                live_dist_mm = float(math.hypot(uw_mm[0], uw_mm[1])) if (world.ball_dragging and vis_ok) else float(out.dist_est_mm)
                if vis_ok and not world.ball_dragging:
                    self._trail_mm.append(uw_mm)
                duty_s = (t0 - self._torque_on_since) if self._torque_on_since is not None else 0.0
                # Synchronize post-step joints with post-step world.live_blade_fk() so FK & q_deg share exact timestamp
                q_post_deg = np.rad2deg(world.d.qpos[world.q_adr])
                qd_post_deg = np.rad2deg(world.d.qvel[world.v_adr])
                grip_post_pct = _grip_rad_to_pct(float(world.d.qpos[world.grip_qadr]))
                active_leader_now = (
                    phys_leader_deg if (leader_source == "physical" and phys_leader_deg is not None) else self._virtual_leader_deg
                )
                caps, l_aligned, l_max_diff, l_worst, l_diffs, blade_fk_eval = _compute_sim_caps(
                    q_post_deg, grip_post_pct, active_leader_now, volt_6, temp_6
                )
                self._step_workflow_supervisor(
                    dt=dt,
                    now_s=t0,
                    wall_s=wall_s,
                    q_meas_deg=q_post_deg,
                    qd_meas_deg=qd_post_deg,
                    grip_meas_pct=grip_post_pct,
                    q_hold_ref_deg=q_cmd_prev_deg,
                    blade_fk_eval=blade_fk_eval,
                    caps=caps,
                    out=out,
                    vis_ok=bool(vis_ok),
                    blade_found=bool(det.blade_found),
                    wrist_cam_ok=True,
                    min_v=float(np.min(volt_6)),
                    max_t=float(np.max(temp_6)),
                    dragging_3d=bool(world.ball_dragging),
                )
                # Refresh capabilities immediately if workflow supervisor just auto-entered RL or re-armed
                if self.fsm.mode != out.mode:
                    caps, l_aligned, l_max_diff, l_worst, l_diffs, blade_fk_eval = _compute_sim_caps(
                        q_post_deg, grip_post_pct, active_leader_now, volt_6, temp_6
                    )
                src_label = "实体主臂" if leader_source == "physical" else "虚拟主臂"
                grasp_pub = {k: v for k, v in grasp_state.items() if k != "proj_x"}
                prep_prog = min(1.0, self._prepare_stable_s / max(0.05, float(self.cfg.prepare_auto_rl_hold_s)))
                rearm_prog = min(1.0, self._rl_rearm_clear_s / max(0.2, float(self.cfg.rl_auto_rearm_cooldown_s)))
                posture_info = evaluate_posture_warnings(
                    q_post_deg,
                    blade_fk_eval if world.paddle_grasped else None,
                    bool(world.paddle_grasped),
                    self.cfg,
                )

                with self._state_lock:
                    self._snapshot.update(caps.to_state_dict())
                    self._snapshot.update(posture_info)
                    self._snapshot.update(
                        {
                            "mode": self.fsm.mode.value,
                            "workflow_stage": self._workflow_stage,
                            "rl_substate": self._rl_substate,
                            "prepare_started": bool(self._prepare_started),
                            "rl_policy_enabled": bool(self._rl_policy_enabled),
                            "q_prepare_deg": (
                                [round(float(x), 2) for x in self._q_prepare_deg]
                                if self._q_prepare_deg is not None
                                else None
                            ),
                            "auto_level_progress": (
                                round(
                                    min(
                                        1.0,
                                        max(0, self._auto_level_total_ticks - len(self._ramp_queue))
                                        / float(max(1, self._auto_level_total_ticks)),
                                    ),
                                    2,
                                )
                                if self._auto_leveling_prepare
                                else 0.0
                            ),
                            "prepare_auto_rl_progress": round(float(prep_prog), 2),
                            "prepare_auto_rl_hold_s": float(self.cfg.prepare_auto_rl_hold_s),
                            "rl_rearm_progress": round(float(rearm_prog), 2),
                            "rl_rearm_cooldown_s": float(self.cfg.rl_auto_rearm_cooldown_s),
                            "estop_active": bool(self._estop_active),
                            "estop_return_stage": self._estop_return_stage,
                            "retract_state": self._retract.status_dict(),
                            "lift_state": self._lift.status_dict(),
                            "prepare_method": self._prepare_method,
                            "rl_task_mode": self.cfg.rl_task_mode,
                            "juggle_rhythm": self.cfg.juggle_rhythm,
                            "juggle_policy_available": self.ctrl_juggle is not None,
                            "juggle_tape_confirmed": self._juggle_tape_confirmed,
                            "juggle_status": self.juggle_supervisor.status_dict(),
                            "sim_dragging_ball_3d": bool(world.ball_dragging),
                            "sim_drag_seq_floor": int(max(self._active_drag_seq, self._closed_drag_seq)),
                            "mapper_type": self.cfg.mapper_type,
                            "cnn_v3_available": self.cnn_v3_runner is not None,
                            "auto_stop_at_10s": self.cfg.auto_stop_at_10s,
                            "torque_enabled": out.torque_enabled,
                            "motor_torque_on": [bool(out.torque_enabled)] * 6,
                            "motor_status_flags": [[] for _ in range(6)],
                            "bench_calib_loaded": bool(self._bench_calib_loaded),
                            "bench_calib": dict(self._bench_calib),
                            "vision_zero_offset_mm": [round(float(x), 1) for x in self._vision_zero_offset_mm],
                            "can_level_trim": bool(
                                self.fsm.mode == HarnessMode.HOLD
                                and out.torque_enabled
                                and (not self._estop_active)
                                and (not self._retract.active)
                                and (not self._lift.active)
                                and (not self._rl_policy_enabled)
                            ),
                            "juggle_sensor_mode": str(self.cfg.juggle_sensor_mode),
                            "balance_policies": [{"key": x["key"], "label": x["label"]} for x in self._balance_catalog],
                            "active_balance_policy": self._active_balance_key,
                            "juggle_policies": [{"key": x["key"], "label": x["label"], "arch": x["arch"], "obs_dim": x["obs_dim"]} for x in self._juggle_catalog],
                            "active_juggle_policy": self._active_juggle_key,
                            "top_cam_available": True,
                            "top_vision": self.top_detector.status_dict(top_res),
                            "leader_connected": True,
                            "leader_source": leader_source,
                            "phys_leader_connected": phys_leader is not None,
                            "phys_leader_port": phys_leader_port,
                            "phys_leader_msg": phys_leader_msg,
                            "leader_deg": [round(float(x), 2) for x in active_leader_now],
                            "leader_max_diff_deg": l_max_diff,
                            "leader_worst_joint": l_worst,
                            "leader_joint_diffs_deg": l_diffs,
                            "leader_aligned": bool(l_aligned),
                            "teleop_align_limit_deg": float(self.cfg.teleop_max_align_deg),
                            "leader_status_msg": (
                                f"{src_label}已对齐 (最大差 {l_max_diff:.1f}°)"
                                if l_aligned
                                else f"{src_label}偏差 {l_max_diff:.1f}°（{l_worst}）：点击 Start Teleop 将自动平滑软追随对齐"
                            ),
                            "event_msg": self.fsm._last_event,
                            "q_deg": [round(float(x), 2) for x in q_post_deg],
                            "q_target_deg": [round(float(x), 2) for x in q_cmd_now_deg],
                            "grip_pct": round(grip_post_pct, 1),
                            "gripper_locked": bool(world.paddle_grasped),
                            "fk_frame": "blade" if world.paddle_grasped else "gripper",
                            "blade_fk": blade_fk_eval if world.paddle_grasped else None,
                            "gripper_fk": grip_fk,
                            "ball_visible": bool(vis_ok),
                            "blade_visible": bool(det.blade_found),
                            "ball_uw_mm": uw_mm,
                            "ball_vel_mm_s": [round(float(out.ball_obs_4d[2] * 500.0), 1), round(float(out.ball_obs_4d[3] * 500.0), 1)],
                            "dist_mm": round(live_dist_mm, 1),
                            "trail_mm": list(self._trail_mm),
                            "balance_s": round(float(out.balance_s), 2),
                            "armed_wait_s": round(float(out.armed_wait_s), 2),
                            "sag_cal_progress": round(float(out.sag_cal_progress), 2),
                            "arm_consec_count": int(out.arm_consec_count),
                            "lost_consec_count": int(out.lost_consec_count),
                            "passed_10s_live": bool(out.passed_10s_live),
                            "voltage_v": [round(float(x), 2) for x in volt_6],
                            "current_ma": [round(float(x), 1) for x in cur_6],
                            "load_pct": [round(float(x), 1) for x in load_6],
                            "temp_c": [round(float(x), 1) for x in temp_6],
                            "min_voltage_v": round(float(np.min(volt_6)), 2),
                            "max_temp_c": round(float(np.max(temp_6)), 1),
                            "loop_hz": round(float(hz_ema), 1),
                            "torque_duty_s": round(float(duty_s), 1),
                            "cooldown_warn": duty_s >= self.cfg.cooldown_warn_s,
                            "safety_alerts": [],
                            "vision_diag": self._last_vision_diag,
                            "hw_health": {
                                "hw_fault": False,
                                "fault_msg": "",
                                "follower_ok": True,
                                "wrist_cam_ok": True,
                                "wrist_cam_age_ms": 0.0,
                                "top_cam_ok": False,
                            },
                            "sim_has_ball": self._sim_has_ball,
                            "sim_ball_gt_uw_mm": [round(float(u_gt_m * 1000.0), 1), round(float(w_gt_m * 1000.0), 1)],
                            "sim_paddle_grasped": bool(world.paddle_grasped),
                            "sim_handle_dist_mm": grasp_state["handle_dist_mm"],
                            "sim_grasp_hint": grasp_state["hint_zh"],
                            "sim_grasp_state": grasp_pub,
                            "sim_grasp_tilt_deg": round(float(world.grasp_tilt_deg), 2),
                            "sim_torque_cap_nm": round(float(world.torque_cap_nm), 2),
                            "sim_background": str(world.bg_preset),
                            "sim_background_presets": list(SIM_BACKGROUND_PRESETS),
                        }
                    )

                tick += 1
                sleep_s = dt_target - (time.perf_counter() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        finally:
            if phys_leader is not None:
                try:
                    phys_leader.bus.disconnect(disable_torque=False)
                except Exception:
                    pass
            _release_phys_leader_lock()
            world.close()


class RealHarnessBackend(BaseHarnessController):
    """Real 5 V SO-101 Hardware Backend: dedicated 30 Hz bus thread + decoupled 15 Hz MuJoCo 3D twin."""

    def __init__(
        self,
        cfg: HarnessConfig,
        *,
        follower_factory: Any = None,
        leader_factory: Any = None,
        cams_factory: Any = None,
        enable_twin: bool = True,
    ) -> None:
        super().__init__(cfg)
        self.guard = ArmSafetyGuard(
            ArmSafetyConfig(
                temp_warn_c=cfg.temp_warn_c,
                temp_stop_c=cfg.temp_stop_c,
                voltage_warn_v=cfg.volt_warn_v,
            ),
            GripperGuardConfig(),
        )
        self._follower_factory = follower_factory
        self._leader_factory = leader_factory
        self._cams_factory = cams_factory
        self._enable_twin = bool(enable_twin)
        self._ctrl_thread: threading.Thread | None = None
        self._twin_thread: threading.Thread | None = None
        self._q_mirror_lock = threading.Lock()
        self._q_mirror_deg = np.rad2deg(load_nominal_ready_q_rad(cfg.cn2_config))
        self._grip_mirror_pct = 70.0
        self._paddle_grasped_mirror = False
        self._ball_mirror_uw: tuple[float, float] | None = None
        az0, el0, dist0 = _resolve_camera_preset("default")
        self._twin_cam_az = az0
        self._twin_cam_el = el0
        self._twin_cam_dist = dist0
        self._twin_cam_lookat = _DEFAULT_CAMERA_LOOKAT.copy()

    def _update_twin_camera_orbit(self, pl: dict[str, Any]) -> list[float]:
        with self._q_mirror_lock:
            if pl.get("reset"):
                az0, el0, dist0 = _resolve_camera_preset("default")
                self._twin_cam_az = az0
                self._twin_cam_el = el0
                self._twin_cam_dist = dist0
                self._twin_cam_lookat = _DEFAULT_CAMERA_LOOKAT.copy()
            else:
                self._twin_cam_az = float((self._twin_cam_az + _finite_float(pl.get("d_azimuth", 0.0))) % 360.0)
                self._twin_cam_el = float(np.clip(self._twin_cam_el + _finite_float(pl.get("d_elevation", 0.0)), -80.0, -5.0))
                self._twin_cam_dist = float(np.clip(self._twin_cam_dist + _finite_float(pl.get("d_distance", 0.0)), 0.30, 1.15))
                d_pan_x = _finite_float(pl.get("d_pan_x", 0.0))
                d_pan_y = _finite_float(pl.get("d_pan_y", 0.0))
                if abs(d_pan_x) > 1e-9 or abs(d_pan_y) > 1e-9:
                    self._twin_cam_lookat = _apply_camera_pan(
                        self._twin_cam_lookat,
                        self._twin_cam_az,
                        self._twin_cam_el,
                        self._twin_cam_dist,
                        d_pan_x,
                        d_pan_y,
                    )
            return [round(float(x), 4) for x in self._twin_cam_lookat]

    def _apply_twin_camera_preset(self, preset: str) -> list[float]:
        az, el, dist = _resolve_camera_preset(preset)
        with self._q_mirror_lock:
            self._twin_cam_az, self._twin_cam_el, self._twin_cam_dist = az, el, dist
            self._twin_cam_lookat = _DEFAULT_CAMERA_LOOKAT.copy()
            return [round(float(x), 4) for x in self._twin_cam_lookat]

    def start(self) -> None:
        self._stop_evt.clear()
        self._ctrl_thread = threading.Thread(target=self._control_loop, name="RealMotor30Hz", daemon=True)
        self._ctrl_thread.start()
        if self._enable_twin:
            self._twin_thread = threading.Thread(target=self._twin_render_loop, name="RealTwinRender", daemon=True)
            self._twin_thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._ctrl_thread is not None:
            self._ctrl_thread.join(timeout=4.0)
        if self._twin_thread is not None:
            self._twin_thread.join(timeout=3.0)
        self.recorder.close()

    def _twin_render_loop(self) -> None:
        """Separate thread owning its own HD MuJoCo EGL context (960x720 4x MSAA) to mirror real robot joints in 3D."""
        ren = None
        try:
            m = mujoco.MjModel.from_xml_path(str(self.cfg.sim_scene_xml))
            d = mujoco.MjData(m)
            q_adr = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS], dtype=np.int32)
            grip_qadr = int(m.joint("gripper").qposadr[0])
            paddle_qadr = int(m.joint("paddle_free").qposadr[0])
            ball_qadr = int(m.joint("ball_joint").qposadr[0])
            gripper_bid = int(m.body("gripper").id)
            blade_site = int(m.site("blade_center").id)
            R_rel = np.zeros(9, dtype=np.float64)
            mujoco.mju_quat2Mat(R_rel, _NOMINAL_PADDLE_REL_QUAT)
            R_rel = R_rel.reshape(3, 3)
            ren = mujoco.Renderer(m, height=720, width=960)
            cam = mujoco.MjvCamera()
            cam.lookat[:] = _DEFAULT_CAMERA_LOOKAT
            az0, el0, dist0 = _resolve_camera_preset("default")
            cam.distance = dist0
            cam.azimuth = az0
            cam.elevation = el0
            while not self._stop_evt.is_set():
                t0 = time.perf_counter()
                with self._q_mirror_lock:
                    q_deg = self._q_mirror_deg.copy()
                    g_pct = self._grip_mirror_pct
                    p_grasped = self._paddle_grasped_mirror
                    b_uw = self._ball_mirror_uw
                    cam.azimuth = self._twin_cam_az
                    cam.elevation = self._twin_cam_el
                    cam.distance = self._twin_cam_dist
                    cam.lookat[:] = self._twin_cam_lookat
                mujoco.mj_resetData(m, d)
                d.qpos[q_adr] = np.deg2rad(q_deg)
                d.qpos[grip_qadr] = _grip_pct_to_rad(g_pct)
                mujoco.mj_forward(m, d)
                if p_grasped:
                    g_pos = d.xpos[gripper_bid]
                    g_mat = d.xmat[gripper_bid].reshape(3, 3)
                    q_w = np.zeros(4, dtype=np.float64)
                    mujoco.mju_mat2Quat(q_w, (g_mat @ R_rel).ravel())
                    d.qpos[paddle_qadr : paddle_qadr + 3] = g_pos + g_mat @ _NOMINAL_PADDLE_REL_POS
                    d.qpos[paddle_qadr + 3 : paddle_qadr + 7] = q_w
                else:
                    d.qpos[paddle_qadr : paddle_qadr + 3] = _PADDLE_DESK_POS
                    d.qpos[paddle_qadr + 3 : paddle_qadr + 7] = _PADDLE_DESK_QUAT
                mujoco.mj_forward(m, d)
                if b_uw is not None and p_grasped:
                    c = d.site_xpos[blade_site]
                    R = d.site_xmat[blade_site].reshape(3, 3)
                    d.qpos[ball_qadr : ball_qadr + 3] = c + R[:, 2] * 0.020 + R[:, 1] * (b_uw[0] * 1e-3) + R[:, 0] * (b_uw[1] * 1e-3)
                else:
                    d.qpos[ball_qadr : ball_qadr + 3] = _BALL_PARK_POS
                mujoco.mj_forward(m, d)
                ren.update_scene(d, camera=cam)
                arm_bgr = cv2.cvtColor(ren.render(), cv2.COLOR_RGB2BGR)
                jpg = _encode_jpg(arm_bgr, 90)
                with self._jpg_lock:
                    self._jpg_mujoco = jpg
                sleep_s = (1.0 / 15.0) - (time.perf_counter() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        except Exception as exc:
            with self._jpg_lock:
                self._jpg_mujoco = _placeholder_jpg("3D TWIN UNAVAILABLE", str(exc)[:64], w=960, h=720)
        finally:
            if ren is not None:
                try:
                    ren.close()
                except Exception:
                    pass

    def _control_loop(self) -> None:
        cams: dict[str, Any] = {}
        follower = None
        leader = None
        follower_lock: SerialPortLock | None = None
        leader_lock: SerialPortLock | None = None
        leader_status_msg = "未配置主臂端口"
        torque_hw_on = False
        startup_complete = False
        self._torque_off_error = ""
        self._torque_hw_off_evt.set()

        def _release_leader_lock() -> None:
            nonlocal leader_lock
            if leader_lock is not None:
                leader_lock.release()
                leader_lock = None

        try:
            if self._cams_factory is not None:
                cams = dict(self._cams_factory(self.cfg))
            else:
                cam_path = self.cfg.cameras_json or auto_discover_cameras_json()
                if cam_path and cam_path.exists():
                    cam_specs = json.loads(cam_path.read_text(encoding="utf-8"))
                    for cname in ("wrist", "top"):
                        if cname in cam_specs and cam_specs[cname].get("index_or_path"):
                            try:
                                cams[cname] = _CamGrabber(cam_specs[cname])
                            except Exception as exc:
                                if cname == "wrist":
                                    raise RuntimeError(f"无法打开腕部摄像头 (wrist): {exc}") from exc
            if "wrist" not in cams:
                raise RuntimeError("真机模式需要有效的腕部摄像头 (wrist)，请检查 cameras.json。")

            # Wait briefly (<= 1.0 s) for first live wrist frame on real USB cameras so tick 0 never races V4L2 warmup
            if self._cams_factory is None:
                cam_deadline = time.perf_counter() + 1.0
                while time.perf_counter() < cam_deadline and not self._stop_evt.is_set():
                    fr_w, _, _, ok_w = cams["wrist"].read_latest_status(stale_timeout_s=1.0)
                    if ok_w and fr_w is not None:
                        break
                    time.sleep(0.05)

            f_cal_dir = self.cfg.follower_calibration_dir or auto_discover_calibration_dir("follower", self.cfg.follower_id)
            l_cal_dir = self.cfg.leader_calibration_dir or auto_discover_calibration_dir("leader", self.cfg.leader_id)

            if self._follower_factory is not None:
                follower = self._follower_factory(self.cfg)
            else:
                follower_lock = SerialPortLock(self.cfg.follower_port)
                f_lock_ok, f_lock_msg = follower_lock.acquire()
                if not f_lock_ok:
                    raise RuntimeError(f_lock_msg)
                # Lazy import so `--mode sim` and unit tests never require LeRobot hardware packages
                from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
                from lerobot.robots.so_follower.so_follower import SO101Follower

                follower = SO101Follower(
                    SO101FollowerConfig(
                        port=self.cfg.follower_port,
                        id=self.cfg.follower_id,
                        calibration_dir=f_cal_dir,
                        use_degrees=True,
                        disable_torque_on_disconnect=False,
                        position_p_coefficient=self.cfg.arm_kp,
                        position_d_coefficient=self.cfg.arm_kd,
                    )
                )

            # Resilient follower bus handshake: tolerate 1 transient status-packet drop after preflight handoff
            for conn_try in range(2):
                try:
                    follower.bus.connect()
                    if not follower.bus.is_calibrated:
                        raise RuntimeError(
                            f"从臂 {self.cfg.follower_port} 的舵机 EEPROM 与标定档 {self.cfg.follower_id}.json 不一致（可能主从臂串口接反）。"
                        )
                    f_pos = bus_sync_read_with_retry(follower.bus, "Present_Position", num_retry=3)
                    break
                except Exception as exc:
                    low = str(exc).lower()
                    if conn_try == 0 and ("no status packet" in low or "timeout" in low):
                        flush_bus_buffers(follower.bus)
                        try:
                            follower.bus.disconnect(disable_torque=False)
                        except Exception:
                            pass
                        time.sleep(0.25)
                        continue
                    raise RuntimeError(format_so101_bus_error(exc)) from exc

            def _try_connect_leader() -> tuple[Any, str]:
                nonlocal leader_lock
                if self._leader_factory is not None:
                    return self._leader_factory(self.cfg)
                if not (self.cfg.leader_port or "").strip():
                    return None, "未配置主臂端口（HOLD / 笛卡尔 / RL 仍可用）"
                _release_leader_lock()
                l_lock = SerialPortLock(self.cfg.leader_port)
                l_ok, l_msg_lock = l_lock.acquire()
                if not l_ok:
                    return None, l_msg_lock
                try:
                    from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig
                    from lerobot.teleoperators.so_leader.so_leader import SO101Leader

                    ld = SO101Leader(
                        SO101LeaderConfig(
                            port=self.cfg.leader_port,
                            id=self.cfg.leader_id,
                            calibration_dir=l_cal_dir,
                            use_degrees=True,
                        )
                    )
                    ld.bus.connect()
                    if not ld.bus.is_calibrated:
                        ld.bus.disconnect(disable_torque=False)
                        l_lock.release()
                        return None, f"主臂 {self.cfg.leader_port} 标定不匹配（可能串口接反）"
                    configure_safe_leader_registers(ld.bus, num_retry=3)
                    leader_lock = l_lock
                    return ld, "主臂已连接（点击 Start Teleop 自动平滑软追随）"
                except Exception as exc:
                    l_lock.release()
                    return None, f"主臂未就绪：{format_so101_bus_error(exc)}"

            leader, leader_status_msg = _try_connect_leader()

            dt_target = 1.0 / self.cfg.fps
            q_prev_deg = np.array([float(f_pos[j]) for j in ARM_JOINTS], dtype=np.float64)
            grip_init_pct = float(f_pos["gripper"])
            q_cmd_prev_deg = q_prev_deg.copy()
            grip_cmd_prev_pct = grip_init_pct

            # Seed real voltage & temperature telemetry BEFORE energizing motors (no fake 5.0V/30C defaults!)
            last_v = np.full(6, 5.0, dtype=np.float64)
            last_temp = np.full(6, 30.0, dtype=np.float64)
            try:
                vt0 = bus_sync_read_with_retry(follower.bus, "Present_Voltage", normalize=False, num_retry=2)
                if all(m in vt0 for m in ALL_JOINTS):
                    last_v = np.array([float(vt0[m]) * 0.1 for m in ALL_JOINTS], dtype=np.float64)
            except Exception:
                pass
            try:
                tp0 = bus_sync_read_with_retry(follower.bus, "Present_Temperature", normalize=False, num_retry=2)
                if all(m in tp0 for m in ALL_JOINTS):
                    last_temp = np.array([float(tp0[m]) for m in ALL_JOINTS], dtype=np.float64)
            except Exception:
                pass

            # v0.7.0 Strict Hardware-Truth Safety Rule:
            # Never assume Torque_Enable == 0 from Python cache! After read-before-write EEPROM sync,
            # read real Torque_Enable (40) & Status (65) across IDs 1..6; if ANY servo is still energized
            # (e.g. left locked by prior session or ID 2 Overload), actively run fault-tolerant
            # safe_disable_torque_all() and re-verify readback!
            last_motor_torque_on = [False] * 6
            last_motor_status_flags: list[list[str]] = [[] for _ in range(6)]

            def _refresh_motor_hw_status() -> tuple[list[bool], list[list[str]]]:
                nonlocal last_motor_torque_on, last_motor_status_flags
                try:
                    st_map = read_motor_torque_and_status(follower.bus, ALL_JOINTS, num_retry=2)
                    last_motor_torque_on = [bool(st_map[j].get("torque_on")) for j in ALL_JOINTS]
                    last_motor_status_flags = [list(st_map[j].get("status_flags") or []) for j in ALL_JOINTS]
                except Exception:
                    pass
                return last_motor_torque_on, last_motor_status_flags

            if not self.cfg.dry_run:
                configure_safe_follower_registers(
                    follower.bus,
                    arm_kp=self.cfg.arm_kp,
                    arm_kd=self.cfg.arm_kd,
                    gripper_kp=self.cfg.gripper_kp,
                    gripper_kd=self.cfg.arm_kd,
                    gripper_torque_limit=self.cfg.gripper_torque_limit,
                    enable_torque_on_exit=False,
                    num_retry=3,
                )
                m_on, m_flags = _refresh_motor_hw_status()
                failed_init_off: dict[str, str] = {}
                if any(m_on) or self._prepare_method == "manual":
                    failed_init_off = safe_disable_torque_all(
                        follower.bus, ALL_JOINTS, num_retry=3, verify_readback=True
                    )
                    m_on, m_flags = _refresh_motor_hw_status()
                self._force_torque_release_pending = False
                if any(m_on) or failed_init_off:
                    locked_desc = [
                        f"ID {idx + 1}({j}{':' + '/'.join(m_flags[idx]) if m_flags[idx] else ''})"
                        for idx, j in enumerate(ALL_JOINTS)
                        if m_on[idx] or j in failed_init_off
                    ]
                    torque_hw_on = True
                    self._torque_hw_off_evt.clear()
                    self._torque_off_error = f"连接初始化未能确认卸力：{', '.join(locked_desc)}"
                    self.fsm.mode = HarnessMode.IDLE
                    self.fsm.torque_enabled = False
                    self._torque_on_since = None
                    self.fsm._last_event = (
                        f"⚠️ 警告：以下舵机仍处于硬件上电/报警态（{', '.join(locked_desc)}）！"
                        "请先手托稳球拍点击「强制容错全臂卸力」，或断电重启 5V 电源后再手工装拍。"
                    )
                else:
                    torque_hw_on = False
                    self._torque_off_error = ""
                    self._torque_hw_off_evt.set()
                    self.fsm.mode = HarnessMode.IDLE
                    self.fsm.torque_enabled = False
                    self._torque_on_since = None
                    self.fsm._last_event = (
                        "🖐️ 真机体检通过 · 硬件读回确认 6/6 舵机全部已卸力 (Torque OFF)："
                        "请先在 Manual 模式下装拍/贴胶带，全部上电检测通过后点击「Lock & Lift to Ready」或切 Teleop。"
                    )
            else:
                _refresh_motor_hw_status()
                self._torque_hw_off_evt.set()
                self.fsm._last_event = "真机只读体检模式 (Dry-Run)：零力矩写入，仅读取姿态与双摄画面。"

            last_load_6 = np.zeros(6, dtype=np.float64)
            last_cur_6 = np.zeros(6, dtype=np.float64)
            last_grip_pct = grip_init_pct
            last_blade_found = False
            last_wrist_cam_ok = True
            last_wrist_age_ms = 0.0
            last_top_cam_ok = "top" in cams
            follower_read_consec_err = 0
            follower_write_consec_err = 0
            torque_off_consec_err = 0
            leader_consec_err = 0
            cam_lost_jpg = _placeholder_jpg("WRIST CAM LOST", "USB camera stalled or unplugged")

            def _compute_real_caps(
                q_cur: np.ndarray,
                g_cur: float,
                l_deg: np.ndarray | None,
                v_now: np.ndarray,
                t_now: np.ndarray,
                w_cam_ok: bool,
            ) -> tuple[CapabilityReport, bool, float | None, str | None, list[float], dict[str, float]]:
                l_al, l_md, l_ws, l_df = compute_leader_alignment(
                    q_cur, l_deg, max_align_deg=self.cfg.teleop_max_align_deg
                )
                bfk = self.leveler.blade_fk(q_cur)
                c = evaluate_capabilities(
                    CapabilityInput(
                        backend="real",
                        mode=self.fsm.mode,
                        torque_enabled=self.fsm.torque_enabled and (not self.cfg.dry_run),
                        dry_run=bool(self.cfg.dry_run),
                        hw_fault=self._hw_fault,
                        hw_fault_msg=self._hw_fault_msg,
                        leader_connected=(l_deg is not None),
                        leader_aligned=bool(l_al),
                        leader_max_diff_deg=l_md,
                        leader_worst_joint=l_ws,
                        sim_paddle_grasped=False,
                        gripper_locked=bool(self.guard.gripper_guard.locked),
                        grip_pct=g_cur,
                        blade_visible=last_blade_found,
                        blade_visible_consec=self._blade_visible_consec,
                        wrist_cam_ok=w_cam_ok,
                        blade_fk=bfk,
                        wrist_flex_deg=float(q_cur[3]),
                        min_voltage_v=float(np.min(v_now)),
                        max_temp_c=float(np.max(t_now)),
                        workflow_stage=self._workflow_stage,
                        estop_active=self._estop_active,
                        retract_active=self._retract.active,
                        lift_active=self._lift.active,
                        prepare_started=self._prepare_started,
                        rl_policy_enabled=self._rl_policy_enabled,
                        prepare_method=self._prepare_method,
                        rl_task_mode=self.cfg.rl_task_mode,
                        juggle_policy_available=self.ctrl_juggle is not None,
                        juggle_tape_confirmed=self._juggle_tape_confirmed,
                        q_deg=tuple(float(x) for x in q_cur),
                    ),
                    self.cfg,
                )
                return c, l_al, l_md, l_ws, l_df, bfk

            init_caps, _, _, _, _, _ = _compute_real_caps(q_prev_deg, grip_init_pct, None, last_v, last_temp, True)
            with self._state_lock:
                self._snapshot.update(init_caps.to_state_dict())
                self._snapshot.update(
                    {
                        "app_version": APP_VERSION,
                        "mode": self.fsm.mode.value,
                        "torque_enabled": torque_hw_on and (not self.cfg.dry_run),
                        "voltage_v": [round(float(x), 2) for x in last_v],
                        "temp_c": [round(float(x), 1) for x in last_temp],
                        "min_voltage_v": round(float(np.min(last_v)), 2),
                        "max_temp_c": round(float(np.max(last_temp)), 1),
                        "fk_frame": "gripper",
                        "blade_fk": None,
                        "gripper_fk": self.leveler.gripper_fk(q_prev_deg),
                        "event_msg": self.fsm._last_event,
                    }
                )
            startup_complete = True
            self.ready_evt.set()

            t_prev = time.perf_counter()
            hz_ema = self.cfg.fps
            tick = 0

            def _enter_hw_fault(reason: str, now_s: float, wall_s: float) -> None:
                nonlocal follower, torque_hw_on
                if self._hw_fault:
                    return
                self._hw_fault = True
                self._hw_fault_msg = reason
                if self.fsm.mode in (HarnessMode.RL_ACTIVE, HarnessMode.RL_ARMED, HarnessMode.TELEOP):
                    self.fsm.enter_hold(
                        q_cmd_prev_deg,
                        min(last_grip_pct, grip_cmd_prev_pct),
                        now_s=now_s,
                        wall_s=wall_s,
                        reason=reason,
                        outcome_if_rl="SAFETY_STOP",
                    )
                    if self.fsm._pending_run_end is not None:
                        self.recorder.end_run(self.fsm._pending_run_end)
                        self.fsm._pending_run_end = None
                self.fsm._last_event = f"⛔ {reason}（已停止电机写入，安全降级为只读故障态，请检查供电/USB后重连或切回 SIM）"
                torque_hw_on = False
                if follower is not None:
                    try:
                        follower.bus.disconnect(False)
                    except Exception:
                        pass
                    follower = None

            while not self._stop_evt.is_set():
                t0 = time.perf_counter()
                wall_s = time.time()
                dt = max(1e-3, t0 - t_prev)
                t_prev = t0
                hz_ema = 0.9 * hz_ema + 0.1 * (1.0 / dt)

                # If follower serial bus previously died, keep thread alive at 5 Hz draining commands cleanly!
                if self._hw_fault or follower is None:
                    while self._cmd_queue:
                        cmd, item = self._cmd_queue.popleft()
                        pl = item["payload"]
                        if cmd == "sim_camera_orbit":
                            item["res"]["lookat"] = self._update_twin_camera_orbit(pl)
                            item["res"]["ok"], item["res"]["msg"] = True, "3D digital-twin camera updated."
                        elif cmd == "sim_camera_preset":
                            preset = str(pl.get("preset", "default")).strip().lower()
                            item["res"]["lookat"] = self._apply_twin_camera_preset(preset)
                            item["res"]["ok"], item["res"]["msg"] = True, f"3D digital-twin camera preset: {preset}"
                        else:
                            msg = f"从臂串口通信中断（{self._hw_fault_msg}），已禁止硬件写入，请切回 SIM 或检查供电/USB后重连。"
                            item["res"]["ok"], item["res"]["msg"], item["res"]["blockers"] = False, msg, [msg]
                        item["evt"].set()
                    fault_caps, _, _, _, _, _ = _compute_real_caps(
                        q_prev_deg, last_grip_pct, None, last_v, last_temp, False
                    )
                    with self._state_lock:
                        self._snapshot.update(fault_caps.to_state_dict())
                        self._snapshot.update(
                            {
                                "mode": self.fsm.mode.value,
                                "torque_enabled": False,
                                "event_msg": self.fsm._last_event,
                                "loop_hz": 5.0,
                                "safety_alerts": [self._hw_fault_msg],
                                "hw_health": {
                                    "hw_fault": True,
                                    "fault_msg": self._hw_fault_msg,
                                    "follower_ok": False,
                                    "wrist_cam_ok": False,
                                    "wrist_cam_age_ms": last_wrist_age_ms,
                                    "top_cam_ok": False,
                                },
                            }
                        )
                    time.sleep(0.2)
                    continue

                # Resilient 30 Hz follower bus reads: separate read vs write counters; secondary telemetry non-fatal!
                try:
                    f_dict = bus_sync_read_with_retry(follower.bus, "Present_Position", num_retry=2)
                    follower_read_consec_err = 0
                except Exception as exc:
                    follower_read_consec_err += 1
                    flush_bus_buffers(follower.bus)
                    # NEVER starve E-Stop or torque_off commands during a transient bus hiccup!
                    while self._cmd_queue:
                        cmd, item = self._cmd_queue.popleft()
                        pl = item["payload"]
                        if cmd == "estop":
                            self._estop_active = True
                            self.fsm.enter_hold(
                                q_cmd_prev_deg,
                                min(last_grip_pct, grip_cmd_prev_pct),
                                now_s=t0,
                                wall_s=wall_s,
                                reason="🛑 紧急停止 (E-Stop · 串口瞬断期间触发)",
                                outcome_if_rl="MANUAL_STOP",
                            )
                            item["res"]["ok"], item["res"]["msg"] = True, "🛑 已触发紧急停止（等待串口恢复定住）。"
                        elif cmd in ("torque_off", "force_release_torque") and (
                            bool(pl.get("hand_supported", False)) or (cmd == "force_release_torque" and not self.fsm.torque_enabled)
                        ):
                            self.fsm.request_torque_off(hand_supported=True)
                            self._force_torque_release_pending = True
                            self._torque_hw_off_evt.clear()
                            item["res"]["ok"], item["res"]["msg"] = True, "已排入容错硬件卸力指令。"
                        else:
                            msg = "从臂串口短暂丢包，正在自动重试..."
                            item["res"]["ok"], item["res"]["msg"], item["res"]["blockers"] = False, msg, [msg]
                        item["evt"].set()
                    if follower_read_consec_err >= 3:
                        _enter_hw_fault(f"从臂 USB 串口通信中断：{format_so101_bus_error(exc)}", t0, wall_s)
                    else:
                        time.sleep(0.01)
                    continue

                # Secondary telemetry reads: non-fatal on single glitch & staggered to lighten 5V half-duplex bus
                load_6 = last_load_6
                cur_6 = last_cur_6
                try:
                    ld_raw = bus_sync_read_with_retry(follower.bus, "Present_Load", normalize=False, num_retry=1)
                    if all(m in ld_raw for m in ALL_JOINTS):
                        load_6 = np.array([decode_present_load_pct(ld_raw[m]) for m in ALL_JOINTS], dtype=np.float64)
                        last_load_6 = load_6
                except Exception:
                    pass
                try:
                    cur_raw = bus_sync_read_with_retry(follower.bus, "Present_Current", normalize=False, num_retry=1)
                    if all(m in cur_raw for m in ALL_JOINTS):
                        cur_6 = np.array([decode_present_current_ma(cur_raw[m]) for m in ALL_JOINTS], dtype=np.float64)
                        last_cur_6 = cur_6
                except Exception:
                    pass
                if tick % 6 == 0:
                    try:
                        vt = bus_sync_read_with_retry(follower.bus, "Present_Voltage", normalize=False, num_retry=1)
                        if all(m in vt for m in ALL_JOINTS):
                            last_v = np.array([float(vt[m]) * 0.1 for m in ALL_JOINTS], dtype=np.float64)
                    except Exception:
                        pass
                elif tick % 6 == 3:
                    try:
                        tp = bus_sync_read_with_retry(follower.bus, "Present_Temperature", normalize=False, num_retry=1)
                        if all(m in tp for m in ALL_JOINTS):
                            last_temp = np.array([float(tp[m]) for m in ALL_JOINTS], dtype=np.float64)
                    except Exception:
                        pass
                if tick % 30 == 15:
                    _refresh_motor_hw_status()

                q_meas_deg = np.array([float(f_dict[j]) for j in ARM_JOINTS], dtype=np.float64)
                grip_meas_pct = float(f_dict["gripper"])
                last_grip_pct = grip_meas_pct
                qd_meas_deg = (q_meas_deg - q_prev_deg) / dt
                q_prev_deg = q_meas_deg.copy()

                l_dict = None
                if leader is not None:
                    try:
                        l_dict = bus_sync_read_with_retry(leader.bus, "Present_Position", num_retry=2)
                        leader_consec_err = 0
                    except Exception as exc:
                        leader_consec_err += 1
                        flush_bus_buffers(leader.bus)
                        if leader_consec_err >= 5:
                            leader_status_msg = f"主臂通信中断：{format_so101_bus_error(exc)}"
                            try:
                                leader.bus.disconnect(disable_torque=False)
                            except Exception:
                                pass
                            _release_leader_lock()
                            leader = None
                            leader_consec_err = 0
                            if self.fsm.mode == HarnessMode.TELEOP:
                                self.fsm.enter_hold(
                                    q_cmd_prev_deg,
                                    min(grip_meas_pct, grip_cmd_prev_pct),
                                    reason="主臂断开 · 自动原地定住 (HOLD)",
                                )
                leader_deg = np.array([float(l_dict[j]) for j in ARM_JOINTS], dtype=np.float64) if l_dict else None
                leader_grip = float(l_dict["gripper"]) if l_dict else None

                # Read wrist & optional top camera with USB unplug / stale-frame detection
                wrist_bgr, _, w_age_s, wrist_cam_ok = cams["wrist"].read_latest_status(stale_timeout_s=0.55)
                last_wrist_cam_ok = bool(wrist_cam_ok)
                last_wrist_age_ms = round(float(w_age_s * 1000.0), 1)
                if "top" in cams:
                    top_bgr, _, _, top_cam_ok = cams["top"].read_latest_status(stale_timeout_s=0.80)
                    last_top_cam_ok = bool(top_cam_ok)
                else:
                    top_bgr, last_top_cam_ok = None, False

                extra_alerts: list[str] = []
                if self.fsm.mode == HarnessMode.TELEOP:
                    self._clear_blade_anchor()
                if wrist_cam_ok and wrist_bgr is not None:
                    det = detect_white_ball_on_blade(wrist_bgr, anchor=self._blade_anchor)
                    p_est, vis_ok = self._predict_ball(det, bgr=wrist_bgr)
                    cnn_blade_ok = bool(self.cfg.mapper_type == "cnn_v3" and self._last_cnn_pred is not None and self._last_cnn_pred.blade_found)
                    last_blade_found = bool(det.blade_found or cnn_blade_ok)
                    self._blade_visible_consec = (self._blade_visible_consec + 1) if last_blade_found else 0
                    if tick % 2 == 0:
                        self._last_vision_diag = compute_wrist_vision_diag(wrist_bgr, det, self._blade_visible_consec)
                else:
                    self._clear_blade_anchor()
                    det = DetectionResult(False, (0, 0), (0, 0), 0, 0, False, False, (0, 0), 0, (0, 0), 0)
                    p_est, vis_ok = np.zeros(2, dtype=np.float64), False
                    last_blade_found = False
                    self._blade_visible_consec = 0
                    if w_age_s > 0.55:
                        extra_alerts.append(f"腕部摄像头断流超时 ({last_wrist_age_ms:.0f} ms)，已停止视觉追踪")
                        self._last_vision_diag = empty_vision_diag(f"腕部摄像头断流超时 ({last_wrist_age_ms:.0f} ms)，请检查 USB 线")
                        with self._jpg_lock:
                            self._jpg_wrist = cam_lost_jpg
                        if self.fsm.mode in (HarnessMode.RL_ARMED, HarnessMode.RL_ACTIVE):
                            self.fsm.enter_hold(
                                q_cmd_prev_deg,
                                min(grip_meas_pct, grip_cmd_prev_pct),
                                now_s=t0,
                                wall_s=wall_s,
                                reason="腕部摄像头断流超时 · 自动安全定住 (HOLD)",
                                outcome_if_rl="SAFETY_STOP",
                            )
                # Run optional overhead Top-camera ball & red-blade detector (clutter-filtered + online affine calibration!)
                if last_top_cam_ok and top_bgr is not None:
                    if self.fsm.mode == HarnessMode.RL_ARMED and not vis_ok:
                        self.top_detector.capture_empty_background(top_bgr)
                    top_res = self.top_detector.detect(
                        top_bgr,
                        wrist_uv_norm=p_est,
                        wrist_visible=bool(vis_ok and wrist_cam_ok),
                    )
                else:
                    top_res = TopVisionResult()
                self._last_top_res = top_res

                # Drain queued operator commands with live Single-Source-of-Truth capability enforcement
                while self._cmd_queue:
                    cmd, item = self._cmd_queue.popleft()
                    pl = item["payload"]
                    blockers: list[str] = []
                    if cmd == "sim_camera_orbit":
                        item["res"]["lookat"] = self._update_twin_camera_orbit(pl)
                        ok, msg = True, "3D digital-twin camera updated."
                    elif cmd == "sim_camera_preset":
                        preset = str(pl.get("preset", "default")).strip().lower()
                        item["res"]["lookat"] = self._apply_twin_camera_preset(preset)
                        ok, msg = True, f"3D digital-twin camera preset: {preset}"
                    elif cmd == "check_leader":
                        if leader is not None:
                            ok, msg = True, "主臂已在线，可随时检查偏差并切入遥操。"
                        else:
                            leader, leader_status_msg = _try_connect_leader()
                            ok, msg = (leader is not None), leader_status_msg
                    elif cmd in ("sim_drop_ball", "sim_drag_ball_3d", "sim_pick_ball_3d", "sim_nudge_ball", "sim_remove_ball"):
                        ok, msg = False, "真机模式下不支持模拟放球，请直接将实体乒乓球轻放至真机红胶皮拍面上。"
                        blockers = [msg]
                    else:
                        if cmd in ("hold", "estop", "return_to_rest", "complete_prepare", "cancel_rl_mode") and self.fsm.torque_enabled:
                            pl = {**pl, "_q_hold_ref_deg": q_cmd_prev_deg, "_grip_hold_ref_pct": grip_cmd_prev_pct}
                        cmd_caps, _, _, _, _, _ = _compute_real_caps(
                            q_meas_deg, grip_meas_pct, leader_deg, last_v, last_temp, wrist_cam_ok
                        )
                        ok, msg, blockers = self._apply_common_command(
                            cmd, pl, q_meas_deg, grip_meas_pct, leader_deg, cmd_caps, t0, wall_s
                        )
                        if cmd == "return_to_rest" and ok:
                            self.guard.gripper_guard.reset()
                    item["res"]["ok"] = ok
                    item["res"]["msg"] = msg
                    if blockers:
                        item["res"]["blockers"] = blockers
                    item["evt"].set()

                if self._retract.active and self.fsm.mode == HarnessMode.HOLD:
                    rt = self._retract.step(q_meas_deg, grip_meas_pct)
                    self.fsm.q_hold_deg = rt.q_target_deg.copy()
                    self.fsm.grip_hold_pct = float(rt.grip_target_pct)
                    self.fsm._last_event = self._retract._last_msg
                    if rt.done:
                        self._workflow_stage = "prepare"
                        if rt.reached_rest and (self._retract_torque_off_on_done or self._prepare_method == "manual"):
                            self.fsm.request_torque_off(hand_supported=True)
                            self._torque_on_since = None
                            self.fsm._last_event = "✓ 已安全回到 REST 位姿并完成卸力（可安心断开或重新开始）。"
                        self._retract_torque_off_on_done = False
                elif self._lift.active and self.fsm.mode == HarnessMode.HOLD:
                    lt = self._lift.step(q_meas_deg, grip_meas_pct)
                    self.fsm.q_hold_deg = lt.q_target_deg.copy()
                    self.fsm.grip_hold_pct = float(lt.grip_target_pct)
                    self.fsm._last_event = self._lift._last_msg
                    if lt.done and lt.reached_ready:
                        self._q_prepare_deg = self.fsm.q_hold_deg.copy()
                        self._grip_prepare_pct = float(self.fsm.grip_hold_pct)
                        self._sag_cal_done_for_prepare = False
                        self._workflow_stage = "rl"
                        self._rl_policy_enabled = False
                        self._returning_to_prepare = False
                        self._rl_safety_locked = False
                        self._rl_substate = "paused"
                        self._rl_rearm_clear_s = 0.0
                        self.fsm._last_event = "✓ Lock & Lift 到位！已锁定水平 Ready 姿态进入 RL Mode（定住不动），请选择模式并点「Start RL Mode」。"
                elif self.fsm.mode == HarnessMode.HOLD and self._ramp_queue:
                    self.fsm.set_hold_target(self._ramp_queue.popleft())

                step_in = StepInput(
                    now_s=t0,
                    dt_s=dt,
                    q_meas_deg=q_meas_deg,
                    qd_meas_deg_s=qd_meas_deg,
                    grip_meas_pct=grip_meas_pct,
                    q_cmd_prev_deg=q_cmd_prev_deg,
                    ball_uv_norm=p_est,
                    ball_visible=vis_ok,
                    blade_visible=det.blade_found,
                    voltage_v=last_v,
                    current_ma=cur_6,
                    load_pct=load_6,
                    temp_c=last_temp,
                    leader_deg=leader_deg,
                    leader_grip_pct=leader_grip,
                    grip_cmd_prev_pct=grip_cmd_prev_pct,
                    top_uv_norm=np.asarray(top_res.uv_norm, dtype=np.float64),
                    top_h_cm=float(top_res.est_height_cm),
                    top_visible=bool(top_res.ball_found and last_top_cam_ok),
                )
                out = self.fsm.step(step_in, wall_s=wall_s)

                # Four-layer ArmSafetyGuard filtering before ANY hardware write (skipped in read-only --dry-run!)
                raw_cmd_dict = {j: float(out.q_target_deg[i]) for i, j in enumerate(GUARD_ARM_JOINTS)}
                raw_cmd_dict["gripper"] = float(out.grip_target_pct)
                if self.cfg.dry_run:
                    safe_cmd = dict(raw_cmd_dict)
                    safety_st = SafetyStatus()
                else:
                    safe_cmd, safety_st = self.guard.filter_action(
                        cmd=raw_cmd_dict,
                        state=f_dict,
                        dt_s=dt,
                        gripper_load_pct=float(load_6[5]),
                        temps_c={m: float(last_temp[i]) for i, m in enumerate(ALL_JOINTS)},
                        voltages_v={m: float(last_v[i]) for i, m in enumerate(ALL_JOINTS)},
                    )
                q_safe_deg = np.array([float(safe_cmd[j]) for j in GUARD_ARM_JOINTS], dtype=np.float64)

                # Hardware torque transitions & writes (STRICTLY SKIPPED in --dry-run!)
                if not self.cfg.dry_run:
                    try:
                        if out.torque_enabled and not torque_hw_on:
                            # Unbypassable hardware defense-in-depth Pre-Power-On Gate before writing Torque_Enable=1!
                            pwr_ok_hw, pwr_blk_hw, _ = evaluate_power_on_gate(
                                CapabilityInput(
                                    backend="real",
                                    mode=self.fsm.mode,
                                    torque_enabled=False,
                                    dry_run=bool(self.cfg.dry_run),
                                    hw_fault=self._hw_fault,
                                    hw_fault_msg=self._hw_fault_msg,
                                    wrist_cam_ok=wrist_cam_ok,
                                    min_voltage_v=float(np.min(last_v)),
                                    max_temp_c=float(np.max(last_temp)),
                                    estop_active=self._estop_active,
                                    retract_active=False,
                                    lift_active=False,
                                    q_deg=tuple(float(x) for x in q_meas_deg),
                                ),
                                self.cfg,
                                purpose="generic",
                            )
                            if not pwr_ok_hw:
                                self._lift.cancel("上电前底层安全门禁拦截")
                                self.fsm.request_torque_off(hand_supported=True)
                                self._torque_on_since = None
                                self.fsm._last_event = "🚫 底层上电前安全门禁拦截（禁止上电）：" + "；".join(pwr_blk_hw)
                                continue
                            try:
                                configure_safe_follower_registers(
                                    follower.bus,
                                    arm_kp=self.cfg.arm_kp,
                                    arm_kd=self.cfg.arm_kd,
                                    gripper_kp=self.cfg.gripper_kp,
                                    gripper_kd=self.cfg.arm_kd,
                                    gripper_torque_limit=self.cfg.gripper_torque_limit,
                                    enable_torque_on_exit=False,
                                    allow_disable_for_eeprom=False,
                                    num_retry=3,
                                )
                                safe_enable_torque_staggered(
                                    follower.bus,
                                    f_dict,
                                    gripper_torque_limit=self.cfg.gripper_torque_limit,
                                    stagger_s=0.015,
                                    max_attempts=3,
                                )
                            except Exception as en_exc:
                                self._lift.cancel("上电失败，已原子回滚卸力")
                                self.fsm.request_torque_off(hand_supported=True)
                                self._torque_on_since = None
                                err_zh = format_so101_bus_error(en_exc)
                                self.fsm._last_event = f"⛔ 上电失败并已回滚全臂卸力：{err_zh}"
                                with self._state_lock:
                                    self._snapshot["torque_enabled"] = False
                                    self._snapshot["mode"] = self.fsm.mode.value
                                    self._snapshot["event_msg"] = self.fsm._last_event
                                continue
                            torque_hw_on = True
                            self._force_torque_release_pending = False
                            self._torque_off_error = ""
                            self._torque_hw_off_evt.clear()
                            follower_write_consec_err = 0
                            torque_off_consec_err = 0
                            _refresh_motor_hw_status()
                        elif ((not out.torque_enabled) and torque_hw_on) or self._force_torque_release_pending:
                            failed_off = safe_disable_torque_all(
                                follower.bus, ALL_JOINTS, num_retry=3, verify_readback=True
                            )
                            m_on, m_flags = _refresh_motor_hw_status()
                            self._force_torque_release_pending = False
                            if failed_off or any(m_on):
                                locked_list = list(failed_off.keys()) + [
                                    j for idx, j in enumerate(ALL_JOINTS) if m_on[idx] and j not in failed_off
                                ]
                                self._torque_off_error = (
                                    f"部分舵机未能确认卸力：{failed_off or locked_list}"
                                )
                                torque_hw_on = True
                                self._torque_hw_off_evt.clear()
                                torque_off_consec_err += 1
                                self.fsm._last_event = f"⛔ {self._torque_off_error}"
                                with self._state_lock:
                                    self._snapshot["torque_enabled"] = True
                                    self._snapshot["motor_torque_on"] = list(m_on)
                                    self._snapshot["motor_status_flags"] = [list(x) for x in m_flags]
                                    self._snapshot["event_msg"] = self.fsm._last_event
                                if torque_off_consec_err >= 3:
                                    _enter_hw_fault(self._torque_off_error, t0, wall_s)
                                # CRITICAL SAFETY GUARD: NEVER fall through to Goal_Position write
                                # (which would firmware-re-enable STS3215 torque and clear errors)!
                                continue
                            else:
                                self.guard.reset()
                                torque_hw_on = False
                                self._torque_off_error = ""
                                self._torque_hw_off_evt.set()
                                follower_write_consec_err = 0
                                torque_off_consec_err = 0
                                with self._state_lock:
                                    self._snapshot["torque_enabled"] = False
                                    self._snapshot["motor_torque_on"] = [False] * 6
                                    self._snapshot["motor_status_flags"] = [list(x) for x in m_flags]

                        if out.torque_enabled and torque_hw_on and (not self._force_torque_release_pending):
                            bus_sync_write_safe(follower.bus, "Goal_Position", safe_cmd, num_retry=1)
                            follower_write_consec_err = 0
                    except Exception as exc:
                        follower_write_consec_err += 1
                        flush_bus_buffers(follower.bus)
                        if follower_write_consec_err >= 3:
                            _enter_hw_fault(
                                f"从臂 USB 串口写入中断：{format_so101_bus_error(exc)}", t0, wall_s
                            )
                            continue
                q_cmd_prev_deg = q_safe_deg
                grip_cmd_prev_pct = float(safe_cmd["gripper"])

                # Compute unified capabilities & FK (only claim blade_fk when paddle_grasped!)
                caps, l_aligned, l_max_diff, l_worst, l_diffs, blade_fk_eval = _compute_real_caps(
                    q_meas_deg, grip_meas_pct, leader_deg, last_v, last_temp, wrist_cam_ok
                )
                self._step_workflow_supervisor(
                    dt=dt,
                    now_s=t0,
                    wall_s=wall_s,
                    q_meas_deg=q_meas_deg,
                    qd_meas_deg=qd_meas_deg,
                    grip_meas_pct=grip_meas_pct,
                    q_hold_ref_deg=q_cmd_prev_deg,
                    blade_fk_eval=blade_fk_eval,
                    caps=caps,
                    out=out,
                    vis_ok=bool(vis_ok),
                    blade_found=bool(det.blade_found),
                    wrist_cam_ok=bool(wrist_cam_ok),
                    min_v=float(np.min(last_v)),
                    max_t=float(np.max(last_temp)),
                    dragging_3d=False,
                )
                if self.fsm.mode != out.mode:
                    caps, l_aligned, l_max_diff, l_worst, l_diffs, blade_fk_eval = _compute_real_caps(
                        q_meas_deg, grip_meas_pct, leader_deg, last_v, last_temp, wrist_cam_ok
                    )
                if not caps.paddle_grasped:
                    self._clear_blade_anchor()
                else:
                    self._maybe_update_blade_anchor(
                        wrist_bgr,
                        det,
                        can_capture=(
                            wrist_cam_ok
                            and (not self._retract.active)
                            and self.fsm.mode in (HarnessMode.HOLD, HarnessMode.RL_ARMED)
                        ),
                        in_sag_cal=(out.mode == HarnessMode.RL_ARMED and out.sag_cal_progress < 1.0),
                    )
                grip_fk = self.leveler.gripper_fk(q_meas_deg)

                # Publish joints to 3D digital-twin render thread
                uw_mm = [round(float(out.ball_obs_4d[0] * BLADE_RADIUS_M * 1000.0), 1), round(float(out.ball_obs_4d[1] * BLADE_RADIUS_M * 1000.0), 1)]
                with self._q_mirror_lock:
                    self._q_mirror_deg = q_meas_deg.copy()
                    self._grip_mirror_pct = grip_meas_pct
                    self._paddle_grasped_mirror = bool(caps.paddle_grasped)
                    self._ball_mirror_uw = (uw_mm[0], uw_mm[1]) if vis_ok else None

                # Annotated frames & async recording
                wrist_clean = (
                    self._draw_manual_guide_overlay(
                        self._draw_cnn_v3_badge(
                            draw_detection_overlay(wrist_bgr, det, label="", banner_above=False, anchor=self._blade_anchor)
                        )
                    )
                    if wrist_bgr is not None
                    else None
                )
                wrist_hud = (
                    self._draw_cnn_v3_badge(
                        draw_detection_overlay(
                            wrist_bgr,
                            det,
                            f"REAL WRIST [{out.mode.value}{'|DRY' if self.cfg.dry_run else ''}] | dist={out.dist_est_mm:.1f}mm | t={out.balance_s:.1f}s",
                            banner_above=True,
                            anchor=self._blade_anchor,
                        )
                    )
                    if wrist_bgr is not None
                    else None
                )
                if out.run_started is not None:
                    self.recorder.start_run(
                        out.run_started,
                        meta={
                            "initial_blade_fk": blade_fk_eval,
                            "q_prepare_deg": (
                                [round(float(x), 2) for x in self._q_prepare_deg]
                                if self._q_prepare_deg is not None
                                else [round(float(x), 2) for x in q_meas_deg]
                            ),
                        },
                    )
                if out.mode == HarnessMode.RL_ACTIVE:
                    self.recorder.push_tick(
                        {
                            "t_s": out.balance_s,
                            "q_deg": q_meas_deg.copy(),
                            "q_target_deg": q_safe_deg.copy(),
                            "action_rl": out.action_rl.copy(),
                            "ball_obs": out.ball_obs_4d.copy(),
                            "dist_mm": out.dist_est_mm,
                            "voltage_v": last_v.copy(),
                            "current_ma": cur_6.copy(),
                            "load_pct": load_6.copy(),
                            "temp_c": last_temp.copy(),
                            "blade_fk": _blade_fk_vec(blade_fk_eval),
                        },
                        wrist_bgr=wrist_hud,
                        top_bgr=top_bgr,
                    )
                if out.run_ended is not None:
                    self.recorder.end_run(out.run_ended)

                if tick % 2 == 0:
                    j_w = _encode_jpg(wrist_clean, 80) if wrist_clean is not None else None
                    top_ov = (
                        self.top_detector.draw_overlay(
                            top_bgr,
                            top_res,
                            bridging_blind=bool(self.juggle_supervisor._top_bridge_active),
                        )
                        if top_bgr is not None
                        else None
                    )
                    j_t = _encode_jpg(top_ov, 78) if top_ov is not None else None
                    with self._jpg_lock:
                        if j_w:
                            self._jpg_wrist = j_w
                        if j_t:
                            self._jpg_top = j_t

                if vis_ok:
                    self._trail_mm.append(uw_mm)
                duty_s = (t0 - self._torque_on_since) if self._torque_on_since is not None else 0.0
                l_msg = leader_status_msg
                if leader_deg is not None and l_max_diff is not None:
                    l_msg = (
                        f"主从已对齐（最大差 {l_max_diff:.1f}° ≤ {self.cfg.teleop_max_align_deg:.0f}°），可切入 TELEOP"
                        if l_aligned
                        else f"主从偏差 {l_max_diff:.1f}°（{l_worst}）：点击 Start Teleop 将自动平滑软追随对齐"
                    )
                all_alerts = list(safety_st.messages) + extra_alerts
                prep_prog = min(1.0, self._prepare_stable_s / max(0.05, float(self.cfg.prepare_auto_rl_hold_s)))
                rearm_prog = min(1.0, self._rl_rearm_clear_s / max(0.2, float(self.cfg.rl_auto_rearm_cooldown_s)))
                posture_info = evaluate_posture_warnings(
                    q_meas_deg,
                    blade_fk_eval if caps.paddle_grasped else None,
                    bool(caps.paddle_grasped),
                    self.cfg,
                )
                with self._state_lock:
                    self._snapshot.update(caps.to_state_dict())
                    self._snapshot.update(posture_info)
                    self._snapshot.update(
                        {
                            "mode": self.fsm.mode.value,
                            "workflow_stage": self._workflow_stage,
                            "rl_substate": self._rl_substate,
                            "prepare_started": bool(self._prepare_started),
                            "rl_policy_enabled": bool(self._rl_policy_enabled),
                            "q_prepare_deg": (
                                [round(float(x), 2) for x in self._q_prepare_deg]
                                if self._q_prepare_deg is not None
                                else None
                            ),
                            "auto_level_progress": (
                                round(
                                    min(
                                        1.0,
                                        max(0, self._auto_level_total_ticks - len(self._ramp_queue))
                                        / float(max(1, self._auto_level_total_ticks)),
                                    ),
                                    2,
                                )
                                if self._auto_leveling_prepare
                                else 0.0
                            ),
                            "prepare_auto_rl_progress": round(float(prep_prog), 2),
                            "prepare_auto_rl_hold_s": float(self.cfg.prepare_auto_rl_hold_s),
                            "rl_rearm_progress": round(float(rearm_prog), 2),
                            "rl_rearm_cooldown_s": float(self.cfg.rl_auto_rearm_cooldown_s),
                            "estop_active": bool(self._estop_active),
                            "estop_return_stage": self._estop_return_stage,
                            "retract_state": self._retract.status_dict(),
                            "lift_state": self._lift.status_dict(),
                            "prepare_method": self._prepare_method,
                            "rl_task_mode": self.cfg.rl_task_mode,
                            "juggle_rhythm": self.cfg.juggle_rhythm,
                            "juggle_policy_available": self.ctrl_juggle is not None,
                            "juggle_tape_confirmed": self._juggle_tape_confirmed,
                            "juggle_status": self.juggle_supervisor.status_dict(),
                            "sim_dragging_ball_3d": False,
                            "mapper_type": self.cfg.mapper_type,
                            "cnn_v3_available": self.cnn_v3_runner is not None,
                            "auto_stop_at_10s": self.cfg.auto_stop_at_10s,
                            "torque_enabled": bool((torque_hw_on or any(last_motor_torque_on)) and (not self.cfg.dry_run)),
                            "motor_torque_on": list(last_motor_torque_on),
                            "motor_status_flags": [list(x) for x in last_motor_status_flags],
                            "bench_calib_loaded": bool(self._bench_calib_loaded),
                            "bench_calib": dict(self._bench_calib),
                            "vision_zero_offset_mm": [round(float(x), 1) for x in self._vision_zero_offset_mm],
                            "can_level_trim": bool(
                                self.fsm.mode == HarnessMode.HOLD
                                and torque_hw_on
                                and (not self.cfg.dry_run)
                                and (not self._estop_active)
                                and (not self._retract.active)
                                and (not self._lift.active)
                                and (not self._rl_policy_enabled)
                            ),
                            "juggle_sensor_mode": str(self.cfg.juggle_sensor_mode),
                            "balance_policies": [{"key": x["key"], "label": x["label"]} for x in self._balance_catalog],
                            "active_balance_policy": self._active_balance_key,
                            "juggle_policies": [{"key": x["key"], "label": x["label"], "arch": x["arch"], "obs_dim": x["obs_dim"]} for x in self._juggle_catalog],
                            "active_juggle_policy": self._active_juggle_key,
                            "top_cam_available": bool(last_top_cam_ok),
                            "top_vision": self.top_detector.status_dict(top_res),
                            "leader_connected": leader_deg is not None,
                            "leader_source": "physical",
                            "phys_leader_connected": leader_deg is not None,
                            "phys_leader_port": self.cfg.leader_port if leader_deg is not None else "",
                            "phys_leader_msg": leader_status_msg,
                            "leader_deg": [round(float(x), 2) for x in leader_deg] if leader_deg is not None else None,
                            "leader_max_diff_deg": l_max_diff,
                            "leader_worst_joint": l_worst,
                            "leader_joint_diffs_deg": l_diffs,
                            "leader_aligned": bool(l_aligned),
                            "teleop_align_limit_deg": float(self.cfg.teleop_max_align_deg),
                            "leader_status_msg": l_msg,
                            "event_msg": self.fsm._last_event,
                            "q_deg": [round(float(x), 2) for x in q_meas_deg],
                            "q_target_deg": [round(float(x), 2) for x in q_safe_deg],
                            "grip_pct": round(grip_meas_pct, 1),
                            "gripper_locked": bool(safety_st.gripper_locked),
                            "fk_frame": "blade" if caps.paddle_grasped else "gripper",
                            "blade_fk": blade_fk_eval if caps.paddle_grasped else None,
                            "gripper_fk": grip_fk,
                            "ball_visible": bool(vis_ok),
                            "blade_visible": bool(det.blade_found),
                            "ball_uw_mm": uw_mm,
                            "ball_vel_mm_s": [round(float(out.ball_obs_4d[2] * 500.0), 1), round(float(out.ball_obs_4d[3] * 500.0), 1)],
                            "dist_mm": round(float(out.dist_est_mm), 1),
                            "trail_mm": list(self._trail_mm),
                            "balance_s": round(float(out.balance_s), 2),
                            "armed_wait_s": round(float(out.armed_wait_s), 2),
                            "sag_cal_progress": round(float(out.sag_cal_progress), 2),
                            "arm_consec_count": int(out.arm_consec_count),
                            "lost_consec_count": int(out.lost_consec_count),
                            "passed_10s_live": bool(out.passed_10s_live),
                            "voltage_v": [round(float(x), 2) for x in last_v],
                            "current_ma": [round(float(x), 1) for x in cur_6],
                            "load_pct": [round(float(x), 1) for x in load_6],
                            "temp_c": [round(float(x), 1) for x in last_temp],
                            "min_voltage_v": round(float(np.min(last_v)), 2),
                            "max_temp_c": round(float(np.max(last_temp)), 1),
                            "loop_hz": round(float(hz_ema), 1),
                            "torque_duty_s": round(float(duty_s), 1),
                            "cooldown_warn": duty_s >= self.cfg.cooldown_warn_s,
                            "safety_alerts": all_alerts,
                            "vision_diag": self._last_vision_diag,
                            "hw_health": {
                                "hw_fault": False,
                                "fault_msg": "",
                                "follower_ok": True,
                                "wrist_cam_ok": last_wrist_cam_ok,
                                "wrist_cam_age_ms": last_wrist_age_ms,
                                "top_cam_ok": last_top_cam_ok,
                            },
                        }
                    )

                tick += 1
                sleep_s = dt_target - (time.perf_counter() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        except Exception as exc:
            err_fmt = format_so101_bus_error(exc)
            if not startup_complete:
                self.startup_error = err_fmt
                with self._state_lock:
                    self._snapshot["event_msg"] = f"真机启动失败：{err_fmt}"
                self.ready_evt.set()
            else:
                # Never silently kill _ctrl_thread while manager._active still references it:
                # enter hw_fault and stay alive draining commands safely until user disconnects!
                self._hw_fault = True
                self._hw_fault_msg = f"真机控制环异常：{err_fmt}"
                self.fsm._last_event = f"⛔ {self._hw_fault_msg}（已安全降级为只读故障态）"
                with self._state_lock:
                    self._snapshot["torque_enabled"] = False
                    self._snapshot["event_msg"] = self.fsm._last_event
                    self._snapshot["safety_alerts"] = [self._hw_fault_msg]
                    self._snapshot["hw_health"] = {
                        "hw_fault": True,
                        "fault_msg": self._hw_fault_msg,
                        "follower_ok": False,
                        "wrist_cam_ok": False,
                        "wrist_cam_age_ms": 0.0,
                        "top_cam_ok": False,
                    }
                while not self._stop_evt.is_set():
                    while self._cmd_queue:
                        _cmd, item = self._cmd_queue.popleft()
                        msg = f"真机控制环异常（{self._hw_fault_msg}），请断开连接并检查硬件。"
                        item["res"]["ok"], item["res"]["msg"], item["res"]["blockers"] = False, msg, [msg]
                        item["evt"].set()
                    time.sleep(0.15)
        finally:
            self.ready_evt.set()
            for g in cams.values():
                try:
                    g.close()
                except Exception:
                    pass
            if leader is not None:
                try:
                    leader.bus.disconnect(disable_torque=False)
                except Exception:
                    pass
            _release_leader_lock()
            if follower is not None:
                try:
                    if not startup_complete:
                        # Failed BEFORE entering live HOLD/RL -> release any half-energized motors!
                        if torque_hw_on:
                            safe_disable_torque_all(follower.bus, num_retry=2)
                    elif torque_hw_on:
                        # DROP-PROOF TEARDOWN: once live in HOLD/RL, never disable torque mid-air!
                        print(
                            "\n[SAFETY NOTICE] Exiting while torque is ON in HOLD — leaving servo torque enabled so paddle does NOT drop! "
                            "Support paddle firmly by hand before switching off 5 V power.",
                            flush=True,
                        )
                    follower.bus.disconnect(False)
                except Exception:
                    pass
            if follower_lock is not None:
                follower_lock.release()
