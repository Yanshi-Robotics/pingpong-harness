"""Unified Sim (MuJoCo Sandbox) & Real (5 V SO-101 LeRobot) backends for the RL Balancing Harness.

Safety & Threading Guarantees:
  - RealBackend owns `follower.bus` / `leader.bus` exclusively inside one hard real-time thread
    (`_control_loop`: 60 Hz in TELEOP, 30 Hz in IDLE/HOLD/RL) with ZERO OpenCV/PyTorch/JPEG work.
  - Camera perception (HSV + VisionNet V3 CNN + Top detector + HUD overlays + JPEG encoding) runs
    on its own dedicated thread (`_vision_render_loop`) so heavy CV/CNN spikes NEVER stall teleop.
  - Heavy MuJoCo 3D digital-twin rendering runs on its own dedicated thread (`_twin_render_loop`)
    so OpenGL/EGL contexts stay thread-affine and NEVER block the motor heartbeat.
  - MP4 & NPZ disk writes run asynchronously inside `AsyncRunRecorder`.
  - Teardown NEVER disables torque mid-air if the arm is elevated; torque-off requires explicit
    hand-supported confirmation (`confirm_torque_off(hand_supported=True)`).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
import stat
import subprocess
import sys
import threading
import time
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
    apply_sram_acceleration_profile,
    bus_sync_read_with_retry,
    bus_sync_write_safe,
    configure_safe_follower_registers,
    configure_safe_leader_registers,
    decode_present_current_ma,
    decode_present_load_pct,
    flush_bus_buffers,
    format_so101_bus_error,
    read_follower_register_summary,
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
from rl_v2.control_contract import (
    BladeOperationalSpaceMapper,
    BladeTaskCommand,
    HOLLOW_BALL_G_EFF_MPS2,
    ema_joint_vel,
    normalize_uv_to_meters,
)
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
from rl_v2.harness.config import (
    ARM_JOINT_LIMITS_DEG,
    HarnessConfig,
    SIM_REST_GRIP_PCT,
    SIM_REST_Q_DEG,
    effective_rail_min_voltage,
)
import rl_v2.harness.juggle_supervisor as _juggle_sup_mod
from rl_v2.harness.juggle_supervisor import (
    BalanceFirstJuggleSupervisor,
    JUGGLE_ACTION_SCALE_RAD,
    UnifiedOperationalJuggleController,
)
from rl_v2.harness.preflight import (
    SerialPortLock,
    auto_discover_calibration_dir,
    auto_discover_cameras_json,
    load_camera_specs,
)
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
    SmoothBalanceConfig,
    StepInput,
    StepOutput,
    clip_arm_joints_deg,
    compute_leader_alignment,
    evaluate_grip_scale_warning,
)
from rl_v2.harness.top_vision import (
    PinholeCameraModel,
    SideBallBladeDetector,
    SideVisionResult,
    Stereo3DResult,
    StereoBallTriangulator3D,
    TopBallBladeDetector,
    TopVisionResult,
)
from rl_v2.harness.vision_diag import compute_wrist_vision_diag, empty_vision_diag
from rl_v2.vision_net_v3 import (
    VisionNetV3Runner,
    VisionNetV4Runner,
    load_vision_net_v3,
    load_vision_net_v4,
)
from rl_v2.visual_backgrounds import SIM_BACKGROUND_PRESETS, apply_background_preset
from rl_v2.ppo_v2 import controller_action_v2, load_controller_v2


def _make_capability_input(**kwargs: Any) -> CapabilityInput:
    """Construct `CapabilityInput` passing all supported dataclass fields (incl. Stage 1 optical gates)."""
    allowed = CapabilityInput.__dataclass_fields__
    return CapabilityInput(**{k: v for k, v in kwargs.items() if k in allowed})


def _make_step_input(**kwargs: Any) -> StepInput:
    """Construct `StepInput` passing all supported dataclass fields."""
    allowed = StepInput.__dataclass_fields__
    return StepInput(**{k: v for k, v in kwargs.items() if k in allowed})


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


def _decode_fourcc_int(val: float) -> str:
    iv = int(round(val))
    return "".join(chr((iv >> (8 * i)) & 0xFF) for i in range(4))


def _cam_read_ref(cam: Any, stale_timeout_s: float = 0.80) -> tuple[np.ndarray | None, float, float, bool]:
    """Zero-copy read helper compatible with both `_CamGrabber.read_latest_ref` and test mock cameras."""
    if hasattr(cam, "read_latest_ref"):
        return cam.read_latest_ref(stale_timeout_s=stale_timeout_s)
    return cam.read_latest_status(stale_timeout_s=stale_timeout_s)


def _cam_read_ref_with_seq(
    cam: Any,
    prev_seq: int,
    stale_timeout_s: float = 0.80,
) -> tuple[np.ndarray | None, float, float, bool, int]:
    """Zero-copy read returning `(frame, ts, age_s, healthy, frame_seq)` across real and mock cameras."""
    if hasattr(cam, "read_latest_ref_with_seq"):
        return cam.read_latest_ref_with_seq(stale_timeout_s=stale_timeout_s)
    frame, ts, age_s, healthy = _cam_read_ref(cam, stale_timeout_s=stale_timeout_s)
    if hasattr(cam, "_frame_seq"):
        return frame, ts, age_s, healthy, int(getattr(cam, "_frame_seq", prev_seq))
    next_seq = max(1, int(prev_seq) + 1) if (healthy and frame is not None) else max(0, int(prev_seq))
    return frame, ts, age_s, healthy, next_seq


def _resolve_v4l2_device_path(src: int | str) -> str | None:
    """Resolve a real Linux V4L2 character-device path without opening or touching unknown files."""
    if not sys.platform.startswith("linux"):
        return None
    cand = f"/dev/video{src}" if isinstance(src, int) else str(src)
    try:
        rp = os.path.realpath(cand)
        st = os.stat(rp)
        if stat.S_ISCHR(st.st_mode):
            return rp
    except OSError:
        return None
    return None


class _CamGrabber:
    """Non-blocking background OpenCV camera grabber with V4L2 manual short-exposure, monotonic timestamps, and zero-copy ref reads."""

    def __init__(self, spec: dict) -> None:
        src = spec["index_or_path"]
        src = int(src) if str(src).isdigit() else str(src)
        self.src = src
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera: {src}")
        fourcc = str(spec.get("fourcc", "MJPG") or "MJPG").strip().upper()
        req_w = int(spec.get("width", 640))
        req_h = int(spec.get("height", 480))
        req_fps = int(spec.get("fps", 30))
        # V4L2 order: set FOURCC first so USB bandwidth negotiation picks MJPG before W/H/FPS
        if len(fourcc) == 4:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
        self.cap.set(cv2.CAP_PROP_FPS, req_fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        actual_fourcc = _decode_fourcc_int(self.cap.get(cv2.CAP_PROP_FOURCC))
        if len(fourcc) == 4 and actual_fourcc.upper() != fourcc:
            # Some UVC drivers reset FOURCC when resolution changes; re-apply once
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)
            self.cap.set(cv2.CAP_PROP_FPS, req_fps)
            actual_fourcc = _decode_fourcc_int(self.cap.get(cv2.CAP_PROP_FOURCC))

        # Stage 0 V4L2 Manual Short-Exposure (~4.2 ms default = 42 in 0.1 ms UVC units)
        # Prevents indoor auto-exposure from stretching integration to 33-66 ms (halving frame rate & smearing ball).
        manual_exp_enabled = bool(spec.get("manual_exposure", True))
        req_auto_exp = int(spec.get("auto_exposure", 1))  # V4L2 1 = Manual Mode (3 = Aperture Priority Auto)
        req_exp_abs = float(spec.get("exposure_abs", spec.get("cam_exposure_abs", 42)))
        self.requested_exposure_abs: float = req_exp_abs
        if manual_exp_enabled:
            try:
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, float(req_auto_exp))
                self.cap.set(cv2.CAP_PROP_EXPOSURE, float(req_exp_abs))
            except Exception:
                pass
            v4l2_dev = _resolve_v4l2_device_path(src)
            if v4l2_dev is not None:
                try:
                    subprocess.run(
                        [
                            "v4l2-ctl",
                            "-d",
                            v4l2_dev,
                            "-c",
                            f"auto_exposure={req_auto_exp},exposure_dynamic_framerate=0,exposure_time_absolute={int(round(req_exp_abs))}",
                        ],
                        timeout=0.6,
                        capture_output=True,
                        check=False,
                    )
                except Exception:
                    pass

        self.actual_fourcc: str = actual_fourcc
        self.actual_width: int = int(round(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        self.actual_height: int = int(round(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.actual_fps: float = float(self.cap.get(cv2.CAP_PROP_FPS))
        try:
            self.actual_auto_exposure: float = float(self.cap.get(cv2.CAP_PROP_AUTO_EXPOSURE))
        except Exception:
            self.actual_auto_exposure = -1.0
        try:
            self.actual_exposure: float = float(self.cap.get(cv2.CAP_PROP_EXPOSURE))
        except Exception:
            self.actual_exposure = -1.0
        if fourcc == "MJPG" and self.actual_fourcc.upper() != "MJPG":
            print(
                f"[WARN] Camera {src} negotiated FOURCC='{self.actual_fourcc}' instead of MJPG "
                f"({self.actual_width}x{self.actual_height}@{self.actual_fps:.0f}fps) — check USB 2.0 bandwidth!",
                file=sys.stderr,
                flush=True,
            )
        self.rotation = int(spec.get("rotation", 0))
        self._stop = False
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frame: np.ndarray | None = None
        self._ts: float = 0.0
        self._frame_seq: int = 0
        self._opened_at: float = time.perf_counter()
        self._consec_fail: int = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def camera_readback_dict(self) -> dict[str, Any]:
        return {
            "src": str(self.src),
            "fourcc": self.actual_fourcc,
            "width": int(self.actual_width),
            "height": int(self.actual_height),
            "fps": round(float(self.actual_fps), 1),
            "auto_exposure": round(float(self.actual_auto_exposure), 2),
            "exposure": round(float(self.actual_exposure), 2),
            "requested_exposure_abs": round(float(self.requested_exposure_abs), 2),
        }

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
                with self._cond:
                    self._frame = rf
                    self._ts = ts
                    self._frame_seq += 1
                    self._consec_fail = 0
                    self._cond.notify_all()
            else:
                with self._cond:
                    self._consec_fail += 1
                # Avoid 100% CPU busy-spin when USB camera is unplugged
                time.sleep(0.02)

    def read_latest(self) -> tuple[np.ndarray | None, float]:
        with self._lock:
            return (None if self._frame is None else self._frame.copy()), self._ts

    def read_latest_ref(self, stale_timeout_s: float = 0.80) -> tuple[np.ndarray | None, float, float, bool]:
        """Zero-copy read returning `(immutable_frame_ref, ts, age_s, healthy)`.

        Safe for read-only consumers (MP4 VideoWriter, JPEG encoder) because `_loop`
        replaces `self._frame` with a newly allocated array on every capture.
        """
        frame, ts, age_s, healthy, _ = self.read_latest_ref_with_seq(stale_timeout_s=stale_timeout_s)
        return frame, ts, age_s, healthy

    def read_latest_ref_with_seq(
        self,
        stale_timeout_s: float = 0.80,
    ) -> tuple[np.ndarray | None, float, float, bool, int]:
        """Zero-copy read returning `(immutable_frame_ref, ts, age_s, healthy, frame_seq)`."""
        now = time.perf_counter()
        with self._lock:
            seq = int(self._frame_seq)
            has_frame = self._frame is not None and self._ts > 0.0
            if has_frame:
                age_s = max(0.0, now - self._ts)
                healthy = age_s <= float(stale_timeout_s)
                frame = self._frame if healthy else None
                return frame, self._ts, age_s, healthy, seq
            age_s = max(0.0, now - self._opened_at)
            return None, 0.0, age_s, False, seq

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

    def wait_next_frame(
        self,
        last_seq: int,
        *,
        timeout_s: float = 0.04,
        stale_timeout_s: float = 0.55,
    ) -> tuple[np.ndarray | None, float, float, bool, int]:
        """Event-driven wake on fresh USB frame arrival (eliminates polling phase-drift lag in RL)."""
        with self._cond:
            if self._frame_seq == last_seq and (not self._stop):
                self._cond.wait(timeout=max(0.002, float(timeout_s)))
            now = time.perf_counter()
            seq = self._frame_seq
            has_frame = self._frame is not None and self._ts > 0.0
            if has_frame:
                age_s = max(0.0, now - self._ts)
                healthy = age_s <= float(stale_timeout_s)
                frame = self._frame.copy() if healthy else None
                return frame, self._ts, age_s, healthy, seq
            age_s = max(0.0, now - self._opened_at)
            return None, 0.0, age_s, False, seq

    def close(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=1.2)
        try:
            self.cap.release()
        except Exception:
            pass


class _Operational5PhaseJuggleAdapter:
    """5-Phase Operational-Space 5V Juggle Controller (`smooth_task_juggle`) backed by `BladeOperationalSpaceMapper`.

    Executes the 5-phase operational-space cycle:
      1. `prepare_crouch`: smooth -14 mm vertical preload while centering (`freeze_arm=False`).
      2. `zero_cross_pop`: zero-crossing upward stroke (`dz_m` through 0 at peak `vz_mps`, `wf_boost_rad=0` at impact).
      3. `blind_flight_track`: tracks horizontal drift from wrist/top/stereo during airborne phase while returning to neutral height.
      4. `cushion_catch`: compliant downward velocity absorption on recapture.
      5. `recenter_hold`: 2-DoF wrist PD centering before the next pop (or handing back in `steady_pop` rhythm).

    Automatically delegates to `UnifiedOperationalJuggleController` in `rl_v2.harness.juggle_supervisor`
    if present, while providing a deterministic self-contained `obs_38/obs_41 -> action_5` policy callable.
    """

    def __init__(self, leveler: CartesianLeveler, cfg: HarnessConfig) -> None:
        self.leveler = leveler
        self.cfg = cfg
        self.mapper = BladeOperationalSpaceMapper()
        self._peer_ctrl: Any = None
        peer_cls = getattr(_juggle_sup_mod, "UnifiedOperationalJuggleController", None)
        if peer_cls is not None:
            try:
                self._peer_ctrl = peer_cls(cfg)
            except Exception:
                try:
                    self._peer_ctrl = peer_cls()
                except Exception:
                    self._peer_ctrl = None
        self._tick: int = 0
        self._calibrated_home: np.ndarray | None = None
        self.phase_5: str = "prepare_crouch"

    def reset(self) -> None:
        self._tick = 0
        self._calibrated_home = None
        self.phase_5 = "prepare_crouch"
        if self._peer_ctrl is not None and hasattr(self._peer_ctrl, "reset"):
            try:
                self._peer_ctrl.reset()
            except Exception:
                pass

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self._peer_ctrl is not None and callable(self._peer_ctrl):
            try:
                return np.clip(np.asarray(self._peer_ctrl(obs), dtype=np.float32), -1.0, 1.0)
            except Exception:
                pass
        v = np.asarray(obs, dtype=np.float64).ravel()
        u_m = float(v[0]) * BLADE_RADIUS_M
        w_m = float(v[1]) * BLADE_RADIUS_M
        vu_mps = float(v[2]) * 0.5
        vw_mps = float(v[3]) * 0.5
        vis = bool(v[4] >= 0.5)
        q_off_rad = v[8:13] * 0.25
        qd_rad_s = v[13:18] * 10.0
        q_err_rad = v[18:23] * 0.25

        q_home_rad = np.deg2rad(np.asarray(SIM_SAG_COMP_READY_Q_DEG, dtype=np.float64))
        if self._calibrated_home is None:
            self.mapper.calibrate_from_mujoco(
                self.leveler.m,
                self.leveler.d,
                blade_site=self.leveler.blade_site,
                q_adr=self.leveler.q_adr,
                v_adr=self.leveler.v_adr,
                q_ctrl0_rad=q_home_rad,
                R_tool_cal=self.leveler._R_tool_cal,
            )
            self._calibrated_home = q_home_rad.copy()

        # 2-DoF centering tilt command (positive theta_u tilts +u up -> pushes ball -u)
        kp_tilt = 1.15
        kd_tilt = 0.26
        max_tilt = math.radians(8.5)
        theta_u = float(np.clip(kp_tilt * u_m + kd_tilt * vu_mps, -max_tilt, max_tilt))
        theta_w = float(np.clip(kp_tilt * w_m + kd_tilt * vw_mps, -max_tilt, max_tilt))

        # 12-tick (~0.40 s @ 30 Hz) 5-phase operational-space stroke
        cyc = self._tick % 12
        self._tick += 1
        stroke_m = 0.016
        omega = 2.0 * math.pi / 0.40
        if not vis:
            self.phase_5 = "blind_flight_track"
            dz_m = 0.0
            vz_mps = 0.0
            wf_boost = 0.0
            freeze_arm = False
        elif cyc < 3:
            self.phase_5 = "prepare_crouch"
            tau = (cyc + 1) / 3.0
            dz_m = -stroke_m * math.sin(0.5 * math.pi * tau)
            vz_mps = -0.10
            wf_boost = -0.025 * tau
            freeze_arm = False
        elif cyc < 6:
            self.phase_5 = "zero_cross_pop"
            # tau=0.5 at cyc=4.5 -> dz_m crosses 0 with peak upward velocity & wf_boost=0 at impact!
            tau = (cyc - 3) / 3.0
            dz_m = -stroke_m * math.cos(math.pi * tau)
            vz_mps = stroke_m * omega * math.sin(math.pi * tau)
            wf_boost = 0.045 * math.sin(2.0 * math.pi * (tau - 0.5)) * (1.0 - abs(2.0 * tau - 1.0))
            freeze_arm = False
        elif cyc < 9:
            self.phase_5 = "cushion_catch"
            tau = (cyc - 6) / 3.0
            dz_m = stroke_m * (1.0 - tau) * 0.35
            vz_mps = -0.06 * (1.0 - tau)
            wf_boost = 0.0
            freeze_arm = False
        else:
            self.phase_5 = "recenter_hold"
            dz_m = 0.0
            vz_mps = 0.0
            wf_boost = 0.0
            freeze_arm = True

        cmd = BladeTaskCommand(
            dz_m=dz_m,
            vz_mps=vz_mps,
            theta_u_rad=theta_u,
            theta_w_rad=theta_w,
            freeze_arm=freeze_arm,
            wf_boost_rad=wf_boost,
        )
        q_meas_rad = q_home_rad + q_off_rad
        q_cur_target_rad = q_home_rad + q_err_rad
        q_des_rad = self.mapper.map_command(cmd, q_meas_rad, qd_meas_rad_s=qd_rad_s)
        dq_step = (q_des_rad - q_cur_target_rad) / max(1e-4, float(JUGGLE_ACTION_SCALE_RAD))
        return np.clip(dq_step, -1.0, 1.0).astype(np.float32)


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
        self.cnn_v4_runner: VisionNetV4Runner | None = None
        self._last_cnn_pred: Any = None
        v4_cands = [
            cfg.weights_dir / "vision_net_v4.pt",
            REPO_ROOT / "rl_v2" / "outputs" / "v5_20261221" / "weights_v5" / "vision_net_v4.pt",
            REPO_ROOT / "rl_v2" / "weights" / "vision_net_v4.pt",
        ]
        v4_path = next((p for p in v4_cands if p.is_file()), None)
        if v4_path is not None:
            try:
                import torch

                if torch.get_num_threads() > 2:
                    torch.set_num_threads(2)
                v4_m, v4_ck = load_vision_net_v4(v4_path, device="cpu")
                self.cnn_v4_runner = VisionNetV4Runner(
                    v4_m,
                    ball_thresh=float(v4_ck.get("ball_thresh", 0.82)),
                    ball_thresh_track=float(v4_ck.get("ball_thresh_track", 0.58)),
                    blade_thresh=float(v4_ck.get("blade_thresh", 0.50)),
                    device="cpu",
                )
            except Exception:
                self.cnn_v4_runner = None
        if cfg.vision_net_v3_path.is_file():
            try:
                import torch

                # Cap CPU intra-op threads to <= 2 to prevent 8-thread OpenMP barrier contention & 100+ ms wakeup spikes
                if torch.get_num_threads() > 2:
                    torch.set_num_threads(2)
                v3_m, v3_ck = load_vision_net_v3(cfg.vision_net_v3_path, device="cpu")
                self.cnn_v3_runner = VisionNetV3Runner(
                    v3_m,
                    ball_thresh=float(cfg.cnn_ball_thresh),
                    blade_thresh=float(v3_ck.get("blade_thresh", 0.50)),
                    device="cpu",
                )
            except Exception:
                self.cnn_v3_runner = None
        if cfg.mapper_type == "auto":
            if self.cnn_v4_runner is not None:
                cfg.mapper_type = "cnn_v4"
            elif self.cnn_v3_runner is not None:
                cfg.mapper_type = "cnn_v3"
            elif self.poly2 is not None:
                cfg.mapper_type = "poly2"
            else:
                cfg.mapper_type = "mlp"
        elif cfg.mapper_type == "cnn_v4" and self.cnn_v4_runner is None:
            cfg.mapper_type = "cnn_v3" if self.cnn_v3_runner is not None else ("poly2" if self.poly2 is not None else "mlp")
        elif cfg.mapper_type == "cnn_v3" and self.cnn_v3_runner is None:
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
        self.side_detector = SideBallBladeDetector()
        self.stereo_3d = StereoBallTriangulator3D()
        self._last_top_res = TopVisionResult()
        self._last_side_res = SideVisionResult()
        self._last_stereo_res = Stereo3DResult()
        self._op_juggle_adapter = _Operational5PhaseJuggleAdapter(self.leveler, cfg=cfg)
        self._balance_catalog: list[dict[str, Any]] = []
        self._juggle_catalog: list[dict[str, Any]] = []
        self._active_balance_key: str = "default"
        self._active_juggle_key: str = "none"
        self._discover_policy_catalogs()

        self._default_ppo_policy_fn = lambda obs34: controller_action_v2(self.ctrl, obs34)
        self._pending_servo_profile_sync: bool = False
        init_juggle_fn, init_juggle_dim, init_juggle_reset = self._resolve_active_juggle_callable()
        self._unified_juggle_ctrl = UnifiedOperationalJuggleController(harness_cfg=cfg)
        self._legacy_juggle_sup = BalanceFirstJuggleSupervisor(
            cfg=cfg,
            balance_policy_fn=self._default_ppo_policy_fn,
            juggle_policy_fn=init_juggle_fn,
            juggle_obs_dim=init_juggle_dim,
            juggle_reset_fn=init_juggle_reset,
        )
        self.juggle_supervisor: Any = (
            self._unified_juggle_ctrl
            if self._active_juggle_key == "smooth_task_juggle"
            else self._legacy_juggle_sup
        )
        self.fsm = BalanceHarnessFSM(
            cfg=cfg,
            policy_fn=self._default_ppo_policy_fn,
            act_hist=self.ctrl.act_hist,
            juggle_supervisor=self.juggle_supervisor,
            unified_juggle_controller=self._unified_juggle_ctrl,
        )
        if self._active_balance_key == "smooth_2dof_kf":
            self.fsm.set_balance_controller_mode("smooth_2dof_kf", smooth_cfg=self._make_smooth_balance_cfg())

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
        self._jpg_side = _placeholder_jpg("Side Desk Camera", "No side camera attached")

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
        self._lift_for_start_rl: bool = False
        self._had_grasped_paddle: bool = False
        self._user_level_trimmed: bool = False
        self._session_ready_q_deg: np.ndarray | None = None
        self._trim_rearm_pending: bool = False
        self._hold_ball_visible_s: float = 0.0
        self._ball_roll_wizard_active: bool = False
        self._ball_roll_wizard_target_s: float = 0.40
        self._ball_roll_wizard_trim_gain: float = 1.00
        self._ball_roll_started_s: float = 0.0
        self._ball_roll_last_seq: int = -1
        self._ball_roll_samples: list[tuple[float, float, float]] = []
        self._ball_roll_status: dict[str, Any] = {
            "active": False,
            "done": False,
            "samples": 0,
            "est_pitch_deg": 0.0,
            "est_roll_deg": 0.0,
            "est_tilt_deg": 0.0,
            "dpitch_deg": 0.0,
            "droll_deg": 0.0,
            "residual_est_deg": 0.0,
            "msg": "",
        }
        self._servo_registers_summary: dict[str, Any] = {
            "unified_p32_d32": True,
            "arm_kp": [int(cfg.arm_kp)] * 5,
            "arm_kd": [int(cfg.arm_kd)] * 5,
            "arm_acc": [254] * 5,
            "gripper_kp": int(cfg.gripper_kp),
            "gripper_torque_limit": int(cfg.gripper_torque_limit),
            "per_motor": {},
        }
        self._camera_readback: dict[str, Any] = {}
        self._prepare_method: str = str(cfg.prepare_method).lower() if str(cfg.prepare_method).lower() in ("manual", "teleop") else "teleop"
        self._juggle_tape_confirmed: bool = False
        self._retract_torque_off_on_done: bool = False
        self._torque_hw_off_evt = threading.Event()
        self._torque_hw_off_evt.set()
        self._torque_off_error: str = ""
        self._force_torque_release_pending: bool = False
        self._fault_seq: int = 0
        self._fault_alert: dict[str, Any] = {
            "active": False,
            "seq": 0,
            "code": "",
            "title": "",
            "detail": "",
            "can_return_to_rest": True,
            "ts": "",
        }
        self._gripper_voltage_warn: str = ""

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
            "start_rl_mode_blockers": ["系统初始化中"],
            "can_cancel_rl_mode": False,
            "can_return_to_prepare": False,
            "rl_launch_ready": False,
            "rl_launch_blockers": ["系统初始化中"],
            "paddle_grasp_state": "NO_PADDLE",
            "paddle_grasp_label_zh": "未持拍 (空爪)",
            "policy_activation_state": "INACTIVE",
            "policy_activation_label_zh": "策略未激活",
            "fault_alert": dict(self._fault_alert),
            "gripper_voltage_warn": "",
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
            "juggle_policy_available": self._is_juggle_policy_available(),
            "juggle_tape_confirmed": self._juggle_tape_confirmed,
            "juggle_status": self.juggle_supervisor.status_dict(),
            "hold_ball_alert": False,
            "hold_ball_visible_s": 0.0,
            "arm_block_reason": "",
            "blade_scale_ratio": 0.0,
            "blade_top_clipped": False,
            "blade_y_min_px": 0.0,
            "blade_center_px": [320.0, 240.0],
            "blade_center_y_px": 240.0,
            "servo_registers": dict(self._servo_registers_summary),
            "camera_readback": dict(self._camera_readback),
            "auto_level_ball_roll": dict(self._ball_roll_status),
            "side_vision": self.side_detector.status_dict(self._last_side_res),
            "stereo_3d": self.stereo_3d.status_dict(self._last_stereo_res),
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
            "level_trim_visible": False,
            "level_trim_envelope": {
                "wrist_flex_deg": 0.0,
                "wrist_headroom_deg": 85.0,
                "grasp_sum_deg": 0.0,
                "status": "ok",
                "hint_zh": "进入 RL Mode 后可随时微调拍面水平",
            },
            "juggle_sensor_mode": str(self.cfg.juggle_sensor_mode),
            "balance_policies": [{"key": x["key"], "label": x["label"]} for x in self._balance_catalog],
            "active_balance_policy": self._active_balance_key,
            "balance_controller_mode": str(self.fsm.balance_controller_mode),
            "juggle_policies": [{"key": x["key"], "label": x["label"], "arch": x["arch"], "obs_dim": x["obs_dim"]} for x in self._juggle_catalog],
            "active_juggle_policy": self._active_juggle_key,
            "top_cam_available": False,
            "side_cam_available": False,
            "obs_cams": {
                "top": {"available": False, "age_ms": 0.0},
                "side": {"available": False, "age_ms": 0.0},
            },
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
            "grip_scale_warning": "",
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
                "side_cam_ok": False,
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
            if stream == "side":
                return self._jpg_side
            return self._jpg_top

    def list_runs(self) -> list[dict[str, Any]]:
        return self.recorder.list_runs()

    def update_run_note(self, run_id: int, note: str) -> bool:
        return self.recorder.update_note(run_id, note)

    def get_run_telemetry(self, run_id: int) -> dict[str, Any] | None:
        return self.recorder.load_run_telemetry(run_id)

    def get_run_video_path(self, run_id: int, stream: str) -> Path | None:
        return self.recorder.get_run_video_path(run_id, stream)

    def _make_smooth_balance_cfg(self) -> SmoothBalanceConfig:
        """Build SmoothBalanceConfig from HarnessConfig fields."""
        return SmoothBalanceConfig(
            vis_lag_steps=int(getattr(self.cfg, "smooth_vis_lag_steps", 2)),
            act_lag_steps=int(getattr(self.cfg, "smooth_act_lag_steps", 3)),
            tau_pred_s=float(getattr(self.cfg, "smooth_tau_pred_s", 0.11)),
            max_tilt_deg=float(getattr(self.cfg, "smooth_max_tilt_deg", 10.0)),
            max_int_deg=float(getattr(self.cfg, "smooth_max_int_deg", 2.5)),
            lpf_alpha=float(getattr(self.cfg, "smooth_lpf_alpha", 0.35)),
            max_rate_deg_s=float(getattr(self.cfg, "smooth_max_rate_deg_s", 45.0)),
            action_scale_rad=float(getattr(self.cfg, "action_scale_rad", 0.04)),
        )

    def _discover_policy_catalogs(self) -> None:
        """Auto-discover all local Balance & Juggle checkpoints plus classical Smooth 2-DoF KF+PD controller."""
        v3_dir = REPO_ROOT / "rl_v2" / "outputs" / "v3_20261209" / "weights_v3"
        v070_dir = REPO_ROOT / "rl_v2" / "outputs" / "v070_models_20261211" / "weights_v070"
        jug1_dir = REPO_ROOT / "rl_v2" / "outputs" / "juggle_v1_20261210" / "weights_juggle"
        v2_dir = REPO_ROOT / "rl_v2" / "weights"

        smooth_entry = {
            "key": "smooth_2dof_kf",
            "label": "Smooth 2-DoF KF+PD · 丝滑低延迟平衡（经典控制·推荐实机）",
            "path": None,
            "controller_mode": "smooth_2dof_kf",
        }

        bal_cands = [
            ("v4_wide_grasp", "PPO RL · V4 宽夹角(16-48°) 抗延迟", v070_dir / "controller_balance_v4_widegrasp.pt"),
            ("v3_quiet", "PPO RL · V3 Quiet-5V 静音平衡", v3_dir / "controller_v2.pt"),
            ("v4_high_margin", "PPO RL · V4 高裕度屈肘+抗延迟重DR", v070_dir / "controller_balance_v4_highmargin.pt"),
            ("v3_agile", "PPO RL · V3 Agile 快速响应平衡", v3_dir / "controller_v3_agile_seed0.pt"),
            ("v2_1_baseline", "PPO RL · V2.1 冻结基线平衡", v2_dir / "controller_v2.pt"),
        ]
        self._balance_catalog = []
        seen_p: set[Path] = set()
        cur_p = self.cfg.controller_path.resolve() if self.cfg.controller_path.exists() else self.cfg.controller_path
        for key, label, p in bal_cands:
            if p.is_file():
                rp = p.resolve()
                seen_p.add(rp)
                self._balance_catalog.append({"key": key, "label": label, "path": rp, "controller_mode": "ppo"})
                if rp == cur_p:
                    self._active_balance_key = key
        is_custom_ckpt = False
        if cur_p.is_file() and cur_p not in seen_p:
            self._balance_catalog.insert(
                0,
                {"key": "custom", "label": f"PPO RL · Custom ({cur_p.name})", "path": cur_p, "controller_mode": "ppo"},
            )
            self._active_balance_key = "custom"
            is_custom_ckpt = True
        else:
            # Prefer local V4 Wide-Angle as the active PPO checkpoint (and default in SIM)
            v4_entry = next((x for x in self._balance_catalog if x["key"] == "v4_wide_grasp"), None)
            if v4_entry is not None and self._active_balance_key in ("default", "v3_quiet", "v2_1_baseline"):
                try:
                    self.ctrl = load_controller_v2(v4_entry["path"])
                    self._active_balance_key = "v4_wide_grasp"
                except Exception:
                    pass
            elif self._active_balance_key == "default" and self._balance_catalog:
                self._active_balance_key = self._balance_catalog[0]["key"]

        # Default REAL hardware to Smooth 2-DoF KF+PD (classical low-latency controller) while keeping
        # all PPO RL checkpoints clearly labeled and hot-swappable (and preserving SIM v4_wide_grasp default).
        prefer_smooth = bool(
            (str(getattr(self.cfg, "balance_controller_mode", "ppo")).strip().lower() == "smooth_2dof_kf")
            or (self.cfg.mode == "real" and not is_custom_ckpt)
        )
        if prefer_smooth:
            self._balance_catalog.insert(0, smooth_entry)
            self._active_balance_key = "smooth_2dof_kf"
        else:
            ins_idx = 1 if self._balance_catalog else 0
            self._balance_catalog.insert(ins_idx, smooth_entry)

        op_juggle_entry = {
            "key": "smooth_task_juggle",
            "label": "Operational 5-Phase Juggle · 5V 任务空间稳拍连颠（推荐实机）",
            "path": None,
            "arch": "operational_5phase",
            "obs_dim": 38,
        }
        jug_cands = [
            ("juggle_v2_gru", "Juggle V2 · 单腕摄时序记忆 GRU (38-D)", v070_dir / "controller_juggle_v2_gru.pt", "gru", 38),
            ("juggle_v2_dualcam_gru", "Juggle V2 · 腕+顶双摄 GRU (41-D)", v070_dir / "controller_juggle_v2_dualcam_gru.pt", "gru", 41),
            ("juggle_v2_dualcam", "Juggle V2 · 腕+顶双摄融合 (41-D)", v070_dir / "controller_juggle_v2_dualcam.pt", "mlp", 41),
            ("juggle_v2_tcn", "Juggle V2 · 单腕摄 16帧 TCN (38-D)", v070_dir / "controller_juggle_v2_tcn.pt", "tcn", 38),
            ("juggle_v1_mlp", "Juggle V1 · 单腕摄 MLP (38-D)", jug1_dir / "controller_juggle_v1.pt", "mlp", 38),
        ]
        self._juggle_catalog = [op_juggle_entry]
        seen_j: set[Path] = set()
        cur_jp = self.cfg.juggle_controller_path.resolve() if self.cfg.juggle_controller_path.is_file() else None
        for key, label, p, arch, odim in jug_cands:
            if p.is_file():
                rp = p.resolve()
                seen_j.add(rp)
                self._juggle_catalog.append({"key": key, "label": label, "path": rp, "arch": arch, "obs_dim": odim})
        if self.cfg.juggle_weights_dir is not None and cur_jp is not None:
            if cur_jp not in seen_j:
                self._juggle_catalog.insert(
                    1,
                    {
                        "key": "custom",
                        "label": f"Custom ({cur_jp.name})",
                        "path": cur_jp,
                        "arch": str(getattr(self.ctrl_juggle, "arch", "mlp")),
                        "obs_dim": int(getattr(self.ctrl_juggle, "obs_dim", 38)),
                    },
                )
                self._active_juggle_key = "custom"
            else:
                hit_custom = next((x for x in self._juggle_catalog if x["path"] == cur_jp), None)
                self._active_juggle_key = hit_custom["key"] if hit_custom is not None else "smooth_task_juggle"
        else:
            # Default recommended 5V juggle controller: 5-phase operational-space juggle (`smooth_task_juggle`),
            # while keeping `controller_juggle_v2_gru.pt` and all `.pt` checkpoints selectable in the UI!
            self._active_juggle_key = "smooth_task_juggle"

    def _is_juggle_policy_available(self) -> bool:
        return bool(self._active_juggle_key == "smooth_task_juggle" or self.ctrl_juggle is not None)

    def _resolve_active_juggle_callable(self) -> tuple[Any, int, Any]:
        if self._active_juggle_key == "smooth_task_juggle":
            return self._op_juggle_adapter, 38, self._op_juggle_adapter.reset
        if self.ctrl_juggle is not None:
            return (
                (lambda obs_j: controller_action_v2(self.ctrl_juggle, obs_j)),
                int(getattr(self.ctrl_juggle, "obs_dim", 38)),
                self.ctrl_juggle.reset_hidden,
            )
        return self._op_juggle_adapter, 38, self._op_juggle_adapter.reset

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
        if self.cfg.mapper_type == "cnn_v4" and self.cnn_v4_runner is not None and bgr is not None:
            pred = self.cnn_v4_runner.predict(
                bgr,
                is_bgr=True,
                tracking_active=(self.fsm.mode == HarnessMode.RL_ACTIVE),
            )
            self._last_cnn_pred = pred
            uv_raw, found = np.asarray(pred.uv_norm, dtype=np.float64), bool(pred.ball_found)
        elif self.cfg.mapper_type == "cnn_v3" and self.cnn_v3_runner is not None and bgr is not None:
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
        if img is None or self.cfg.mapper_type not in ("cnn_v3", "cnn_v4") or self._last_cnn_pred is None:
            return img
        pred = self._last_cnn_pred
        tag = "CNN V4" if self.cfg.mapper_type == "cnn_v4" else "CNN V3"
        u_mm = float(pred.uv_norm[0] * BLADE_RADIUS_M * 1000.0)
        w_mm = float(pred.uv_norm[1] * BLADE_RADIUS_M * 1000.0)
        if pred.ball_found:
            txt = f"{tag} LOCK p={pred.p_ball:.2f} ({u_mm:+.0f},{w_mm:+.0f})mm"
            bg_col = (14, 74, 52)
            fg_col = (140, 255, 196)
        else:
            txt = f"{tag} EMPTY p={pred.p_ball:.2f}"
            bg_col = (30, 34, 42)
            fg_col = (195, 205, 220)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        x0, y0 = 10, 10
        cv2.rectangle(img, (x0, y0), (x0 + tw + 14, y0 + th + 12), bg_col, -1)
        cv2.rectangle(img, (x0, y0), (x0 + tw + 14, y0 + th + 12), fg_col, 1)
        cv2.putText(img, txt, (x0 + 7, y0 + th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.46, fg_col, 1, cv2.LINE_AA)
        return img

    def _draw_manual_guide_overlay(
        self,
        img: np.ndarray | None,
        *,
        blade_scale_ratio: float = 0.0,
    ) -> np.ndarray | None:
        """Draw calibrated M3 paddle-silhouette guide (1203_ep1: lower-handle grasp) in non-RL_ACTIVE preview."""
        if img is None or self.fsm.mode == HarnessMode.RL_ACTIVE:
            return img
        show_guide = (
            (self.cfg.mode == "real" and self.fsm.mode in (HarnessMode.IDLE, HarnessMode.TELEOP, HarnessMode.HOLD, HarnessMode.RL_ARMED))
            or (self._workflow_stage == "prepare" and self._prepare_method == "manual" and not self.fsm.torque_enabled)
        )
        if not show_guide:
            return img
        h, w = img.shape[:2]
        # Calibrated M3 reference silhouette (m3_latency_and_grasp.json 1203_ep1: center=(341,95), axes=(180,95) @ 640x480)
        cx, cy = int(w * 0.533), int(h * 0.198)
        ax, ay = int(w * 0.281), int(h * 0.198)
        too_close = blade_scale_ratio > 1.25
        guide_col = (40, 185, 255) if too_close else (110, 238, 255)
        for deg in range(0, 360, 18):
            cv2.ellipse(img, (cx, cy), (ax, ay), 0.0, float(deg), float(deg + 10), guide_col, 1, cv2.LINE_AA)
        if too_close:
            guide_txt = f"SCALE {blade_scale_ratio:.2f}x (TOO CLOSE): GRIP LOWER ON HANDLE"
            bg_c, fg_c = (18, 42, 86), (90, 205, 255)
        elif blade_scale_ratio >= 0.70:
            guide_txt = f"GRASP SCALE {blade_scale_ratio:.2f}x OK (Target 0.85-1.20x)"
            bg_c, fg_c = (16, 60, 40), (140, 255, 196)
        else:
            guide_txt = "Align red blade with cyan dashed guide (grip lower handle)"
            bg_c, fg_c = (18, 26, 36), (140, 240, 255)
        (tw, th), _ = cv2.getTextSize(guide_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        gx0, gy0 = max(8, (w - tw) // 2 - 6), h - th - 14
        cv2.rectangle(img, (gx0, gy0 - 4), (gx0 + tw + 12, gy0 + th + 6), bg_c, -1)
        cv2.putText(img, guide_txt, (gx0 + 6, gy0 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.44, fg_c, 1, cv2.LINE_AA)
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
        cur_anc = self._blade_anchor
        need_capture = (
            cur_anc is None
            or in_sag_cal
            or (det.blade_area_px > float(cur_anc.info.get("area_px", 0.0)) * 1.03)
        )
        if not need_capture:
            return
        anc = capture_blade_anchor(wrist_bgr)
        if anc is None:
            return
        cur_anc2 = self._blade_anchor
        if cur_anc2 is None or anc.info["area_px"] >= float(cur_anc2.info["area_px"]) * 0.96:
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

    def _clear_fault_alert(self) -> None:
        self._fault_alert = {
            "active": False,
            "seq": self._fault_seq,
            "code": "",
            "title": "",
            "detail": "",
            "can_return_to_rest": True,
            "ts": "",
        }
        with self._state_lock:
            self._snapshot["fault_alert"] = dict(self._fault_alert)

    def _latch_fault_hold(
        self,
        code: str,
        title: str,
        detail: str,
        *,
        q_hold_deg: np.ndarray,
        grip_hold_pct: float,
        now_s: float,
        wall_s: float,
        can_return_to_rest: bool = True,
    ) -> None:
        """Alice-Harness style zero-crash fault containment: freeze immediately in HOLD and raise UI warning modal."""
        self._ramp_queue.clear()
        self._clear_auto_level_state()
        if self._lift.active:
            self._lift.cancel(f"异常中止抬升并原地定住 ({title})")
            self._lift_for_start_rl = False
        if self._retract.active and code != "RETRACT_ABORT":
            self._retract.cancel(f"异常中止回 REST 并原地定住 ({title})")
        self._rl_policy_enabled = False
        self._returning_to_prepare = False
        self._rl_safety_locked = True
        self._rl_rearm_clear_s = 0.0
        if self._workflow_stage == "rl":
            self._rl_substate = "safety_locked"

        if (not self.cfg.dry_run) and (not self._hw_fault) and (self.fsm.torque_enabled or self.fsm.mode != HarnessMode.IDLE):
            self.fsm.enter_hold(
                q_hold_deg,
                grip_hold_pct,
                now_s=now_s,
                wall_s=wall_s,
                reason=f"{title}: {detail}",
                outcome_if_rl="SAFETY_STOP",
            )
            if self.fsm._pending_run_end is not None:
                try:
                    self.recorder.end_run(self.fsm._pending_run_end)
                except Exception:
                    pass
                self.fsm._pending_run_end = None

        same_active = bool(self._fault_alert.get("active")) and self._fault_alert.get("code") == code
        if not same_active:
            self._fault_seq += 1
        self._fault_alert = {
            "active": True,
            "seq": self._fault_seq,
            "code": str(code),
            "title": str(title),
            "detail": str(detail),
            "can_return_to_rest": bool(can_return_to_rest and (not self.cfg.dry_run) and (not self._hw_fault)),
            "ts": time.strftime("%H:%M:%S"),
        }
        msg = f"⚠️ {title}：{detail}（已原地定住，可点击弹窗「回到 REST 位」安全收回）"
        self.fsm._last_event = msg
        with self._state_lock:
            self._snapshot["mode"] = self.fsm.mode.value
            self._snapshot["rl_policy_enabled"] = False
            self._snapshot["rl_substate"] = self._rl_substate
            self._snapshot["fault_alert"] = dict(self._fault_alert)
            self._snapshot["event_msg"] = msg

    def _make_hold_fallback_output(self, q_hold_deg: np.ndarray, grip_hold_pct: float) -> StepOutput:
        """Build a zero-motion HOLD StepOutput after catching a single-tick runtime exception."""
        return StepOutput(
            mode=self.fsm.mode,
            torque_enabled=bool(self.fsm.torque_enabled),
            q_target_deg=np.asarray(q_hold_deg, dtype=np.float64)[:5].copy(),
            grip_target_pct=float(grip_hold_pct),
            action_rl=np.zeros(5, dtype=np.float64),
            ball_obs_4d=np.zeros(4, dtype=np.float64),
            dist_est_mm=0.0,
            balance_s=0.0,
            armed_wait_s=0.0,
            sag_cal_progress=0.0,
            arm_consec_count=0,
            lost_consec_count=0,
            passed_10s_live=False,
            event_msg=str(self.fsm._last_event),
        )

    def _latch_safety_stop_if_needed(
        self,
        *,
        prev_mode: HarnessMode,
        out: StepOutput,
        q_hold_deg: np.ndarray,
        grip_hold_pct: float,
        now_s: float,
        wall_s: float,
    ) -> None:
        """Promote any FSM SAFETY_STOP (brownout / thermal) to a UI fault-hold warning modal."""
        is_run_safety = out.run_ended is not None and out.run_ended.outcome == "SAFETY_STOP"
        ev_low = str(out.event_msg or self.fsm._last_event or "").lower()
        is_non_rl_safety = (
            prev_mode != HarnessMode.HOLD
            and out.mode == HarnessMode.HOLD
            and ("brownout" in ev_low or "thermal stop" in ev_low)
        )
        if not (is_run_safety or is_non_rl_safety):
            return
        reason = str(out.run_ended.reason if (out.run_ended is not None and out.run_ended.reason) else out.event_msg or "安全保护停机")
        r_low = reason.lower()
        if "brownout" in r_low or "电压" in reason:
            code, title = "BROWNOUT_STOP", "5V 供电欠压保护 · 已原地定住"
        elif "thermal" in r_low or "温" in reason:
            code, title = "THERMAL_STOP", "舵机过温保护 · 已原地定住"
        else:
            code, title = "SAFETY_STOP", "运行安全保护触发 · 已原地定住"
        self._latch_fault_hold(
            code,
            title,
            f"{reason}。机械臂已安全原地定住（未掉力矩），可排查现场或点击「回到 REST 位」平滑收回。",
            q_hold_deg=q_hold_deg,
            grip_hold_pct=grip_hold_pct,
            now_s=now_s,
            wall_s=wall_s,
            can_return_to_rest=True,
        )

    def _should_move_to_ready_for_start_rl(
        self,
        q_cur_deg: np.ndarray,
        *,
        was_auto_leveling: bool = False,
        explicit_preset: bool = False,
    ) -> tuple[bool, np.ndarray]:
        """Preserve operator's Prepare / trimmed posture on `start_rl_mode` unless explicitly requested (`move_to_saved_preset`)."""
        if not explicit_preset:
            q_keep = (
                self._q_prepare_deg.copy()
                if self._q_prepare_deg is not None
                else (
                    self._session_ready_q_deg.copy()
                    if self._session_ready_q_deg is not None
                    else np.asarray(q_cur_deg, dtype=np.float64)[:5].copy()
                )
            )
            return False, q_keep
        q_ready = self._effective_lift_ready_q_deg()
        dist = float(np.max(np.abs(np.asarray(q_cur_deg, dtype=np.float64)[:5] - q_ready)))
        if dist > float(self.cfg.start_rl_ready_skip_tol_deg) and (not was_auto_leveling):
            return True, q_ready
        return False, q_ready.copy()

    def _update_hold_ball_alert(
        self,
        dt: float,
        *,
        ball_visible: bool,
        dragging_3d: bool = False,
    ) -> bool:
        """Return True when arm sits stationary in RL Stage HOLD (`rl_policy_enabled=False`) with a visible ball > 1.2 s."""
        if (
            self.fsm.mode == HarnessMode.HOLD
            and self._workflow_stage == "rl"
            and (not self._rl_policy_enabled)
            and (not self._ball_roll_wizard_active)
            and (not self._retract.active)
            and (not self._lift.active)
            and bool(ball_visible)
            and (not dragging_3d)
        ):
            self._hold_ball_visible_s += max(0.0, float(dt))
        else:
            self._hold_ball_visible_s = 0.0
        return bool(self._hold_ball_visible_s > 1.20)

    def _compute_arm_block_reason(self, out: StepOutput, *, vis_ok: bool, blade_found: bool) -> str:
        """Expose peer FSM `arm_block_reason` or deterministic human-readable arming wait reason."""
        peer_reason = str(getattr(out, "arm_block_reason", "") or getattr(self.fsm, "arm_block_reason", "") or "").strip()
        if peer_reason:
            return peer_reason
        if self.fsm.mode != HarnessMode.RL_ARMED:
            return ""
        if float(out.sag_cal_progress) < 1.0:
            return "正在执行静态重力下垂校准 (sag_cal)..."
        if not blade_found:
            return "等待腕摄锁定红胶皮拍面..."
        if not vis_ok:
            return "待球就绪：请将白球放入拍面有效区域"
        target_n = int(self.fsm.effective_arm_consec_target())
        if int(out.arm_consec_count) < target_n:
            return f"白球入镜稳定确认中 ({int(out.arm_consec_count)}/{target_n} 帧)..."
        return ""

    def _cancel_ball_roll_wizard(self, reason: str = "") -> None:
        self._ball_roll_wizard_active = False
        self._ball_roll_samples.clear()
        self._ball_roll_last_seq = -1
        if reason:
            self._ball_roll_status = {
                **self._ball_roll_status,
                "active": False,
                "done": False,
                "msg": reason,
            }
        else:
            self._ball_roll_status["active"] = False

    def _step_ball_roll_level_wizard(
        self,
        *,
        now_s: float,
        ball_visible: bool,
        p_est_uv: np.ndarray,
        blade_scale_ratio: float,
        vis_seq: int,
        stereo_res: Stereo3DResult | None = None,
    ) -> None:
        """Collect 0.35-0.45 s ball trajectory in HOLD, fit quadratic acceleration, and apply smooth level trim."""
        if not self._ball_roll_wizard_active:
            return
        if (
            self.fsm.mode != HarnessMode.HOLD
            or (not self.fsm.torque_enabled)
            or self._estop_active
            or self._retract.active
            or self._lift.active
        ):
            self._cancel_ball_roll_wizard("滚球调平已中止（机械臂离开静止 HOLD 状态）。")
            return

        is_fresh = int(vis_seq) != int(self._ball_roll_last_seq)
        u_m = 0.0
        w_m = 0.0
        has_metric = False
        if is_fresh and ball_visible:
            self._ball_roll_last_seq = int(vis_seq)
            if stereo_res is not None and stereo_res.triangulated:
                u_m = float(stereo_res.pos_blade_m[0])
                w_m = float(stereo_res.pos_blade_m[1])
                has_metric = True
            else:
                apply_sc = self.cfg.mapper_type not in ("cnn_v3", "cnn_v4")
                p_m = normalize_uv_to_meters(
                    p_est_uv,
                    blade_radius_m=BLADE_RADIUS_M,
                    blade_scale_ratio=float(blade_scale_ratio) if float(blade_scale_ratio) > 0.25 else 1.0,
                    apply_scale_correction=apply_sc,
                )
                u_m = float(p_m[0])
                w_m = float(p_m[1])
                has_metric = True

            if has_metric and math.hypot(u_m, w_m) <= 0.066:
                self._ball_roll_samples.append((float(now_s), u_m, w_m))

        n_s = len(self._ball_roll_samples)
        span_s = (self._ball_roll_samples[-1][0] - self._ball_roll_samples[0][0]) if n_s >= 2 else 0.0
        elapsed_wall = max(0.0, float(now_s) - float(self._ball_roll_started_s))
        rim_exit = n_s >= 6 and ((not ball_visible) or (has_metric and math.hypot(u_m, w_m) >= 0.062))
        ready_fit = (n_s >= 5 and span_s >= self._ball_roll_wizard_target_s - 0.015) or rim_exit

        if not ready_fit:
            if elapsed_wall > max(1.2, self._ball_roll_wizard_target_s + 0.65):
                msg_fail = f"滚球调平采集超时（仅采到 {n_s} 帧有效球迹），请将白球轻放于拍面中心重试。"
                self._cancel_ball_roll_wizard(msg_fail)
                self.fsm._last_event = msg_fail
            else:
                self._ball_roll_status = {
                    **self._ball_roll_status,
                    "active": True,
                    "done": False,
                    "samples": int(n_s),
                    "msg": f"正在采集白球滚动轨迹 ({n_s} 帧 · {span_s:.2f}/{self._ball_roll_wizard_target_s:.2f}s)...",
                }
            return

        t0_s = self._ball_roll_samples[0][0]
        ts = np.array([s[0] - t0_s for s in self._ball_roll_samples], dtype=np.float64)
        us = np.array([s[1] for s in self._ball_roll_samples], dtype=np.float64)
        ws = np.array([s[2] for s in self._ball_roll_samples], dtype=np.float64)
        cu = np.polyfit(ts, us, 2)
        cw = np.polyfit(ts, ws, 2)
        a_u = 2.0 * float(cu[0])
        a_w = 2.0 * float(cw[0])

        # Hollow ping-pong sphere rolling dynamics: ddw = -5.886 * sin(pitch_up), ddu = -5.886 * sin(roll_left_up)
        est_pitch_deg = -math.degrees(math.asin(float(np.clip(a_w / HOLLOW_BALL_G_EFF_MPS2, -0.5, 0.5))))
        est_roll_deg = -math.degrees(math.asin(float(np.clip(a_u / HOLLOW_BALL_G_EFF_MPS2, -0.5, 0.5))))
        est_tilt_deg = float(math.hypot(est_pitch_deg, est_roll_deg))
        dp_cmd = float(-est_pitch_deg * self._ball_roll_wizard_trim_gain)
        dr_cmd = float(-est_roll_deg * self._ball_roll_wizard_trim_gain)

        # Estimate quadratic fit residual uncertainty in degrees from trajectory RMS residual
        u_res_rms = float(np.sqrt(np.mean((us - np.polyval(cu, ts)) ** 2)))
        w_res_rms = float(np.sqrt(np.mean((ws - np.polyval(cw, ts)) ** 2)))
        acc_sigma = 4.0 * math.hypot(u_res_rms, w_res_rms) / max(0.08, span_s * span_s)
        residual_est_deg = round(min(0.95, math.degrees(acc_sigma / HOLLOW_BALL_G_EFF_MPS2) * 0.25), 2)

        self._ball_roll_wizard_active = False
        self._ball_roll_samples.clear()
        self._ball_roll_last_seq = -1

        q_base = self._ramp_queue[-1].copy() if self._ramp_queue else self.fsm.q_hold_deg.copy()
        ok, q_tgt, trim_msg = self.leveler.solve_level_trim(
            q_base,
            dpitch_deg=dp_cmd,
            droll_deg=dr_cmd,
            dz_mm=0.0,
            wrist_soft_cap_deg=75.0,
        )
        if not ok:
            msg_err = f"滚球调平计算完成（估计倾角 {est_tilt_deg:.2f}°），但逆解受限：{trim_msg}"
            self._ball_roll_status = {
                "active": False,
                "done": False,
                "samples": int(n_s),
                "est_pitch_deg": round(est_pitch_deg, 2),
                "est_roll_deg": round(est_roll_deg, 2),
                "est_tilt_deg": round(est_tilt_deg, 2),
                "dpitch_deg": round(dp_cmd, 2),
                "droll_deg": round(dr_cmd, 2),
                "residual_est_deg": residual_est_deg,
                "msg": msg_err,
            }
            self.fsm._last_event = msg_err
            return

        pts = self.leveler.cosine_ramp(self.fsm.q_hold_deg.copy(), q_tgt, fps=self.cfg.fps, max_speed_rad_s=0.35)
        self._ramp_queue.clear()
        for pt in pts:
            self._ramp_queue.append(pt)
        self._clear_blade_anchor()
        self._q_prepare_deg = q_tgt.copy()
        self._session_ready_q_deg = q_tgt.copy()
        self._sag_cal_done_for_prepare = False
        self._user_level_trimmed = True
        msg_ok = (
            f"✓ 0.4s 滚球一键调平完成：实测重力倾角 (P={est_pitch_deg:+.2f}°, R={est_roll_deg:+.2f}°) → "
            f"已平滑微调 (ΔP={dp_cmd:+.2f}°, ΔR={dr_cmd:+.2f}°，预计残余倾角 ≈ {residual_est_deg:.2f}° < 1.0°)。"
        )
        self._ball_roll_status = {
            "active": False,
            "done": True,
            "samples": int(n_s),
            "est_pitch_deg": round(est_pitch_deg, 2),
            "est_roll_deg": round(est_roll_deg, 2),
            "est_tilt_deg": round(est_tilt_deg, 2),
            "dpitch_deg": round(dp_cmd, 2),
            "droll_deg": round(dr_cmd, 2),
            "residual_est_deg": residual_est_deg,
            "msg": msg_ok,
        }
        self.fsm._last_event = msg_ok

    def _compute_level_trim_state(
        self,
        q_deg: np.ndarray,
        *,
        torque_on: bool,
        blade_scale_ratio: float = 0.0,
    ) -> tuple[bool, bool, dict[str, Any]]:
        """Single-source-of-truth RL Mode tilt-trim availability, visibility, and plain-language RL posture envelope."""
        q5 = np.asarray(q_deg, dtype=np.float64)[:5]
        wf = float(q5[3])
        headroom = float(85.0 - wf)
        grasp_sum = float(q5[1] + q5[2] + q5[3])

        base_safe = bool(
            torque_on
            and (not self.cfg.dry_run)
            and (not self._hw_fault)
            and (not self._estop_active)
            and (not self._retract.active)
            and (not self._lift.active)
        )
        # Allow live tilt trimming in BOTH HOLD (paused / returning_prepare) AND RL_ARMED (waiting for ball);
        # strictly block during RL_ACTIVE (ball balancing), TELEOP, and IDLE!
        can_trim = bool(base_safe and self.fsm.mode in (HarnessMode.HOLD, HarnessMode.RL_ARMED))
        # Keep the card visible throughout Stage 3 (RL Mode) so UI never jumps when toggling Start/Cancel or balancing
        visible = bool(self._workflow_stage == "rl" and base_safe)

        if self.fsm.mode == HarnessMode.RL_ACTIVE:
            status = "locked"
            hint_zh = "🔒 正在控球中，拍面微调已暂时锁定（球离拍归位后自动解锁）"
        elif blade_scale_ratio > 1.25:
            status = "warn"
            hint_zh = (
                f"⚠️ 拍面离腕部镜头过近（放大 {blade_scale_ratio:.2f}×），建议回 Prepare 往下握木柄（露出 YINHE 标志），否则视觉会误判球位"
            )
        elif headroom < 10.0:
            status = "warn"
            hint_zh = f"⚠️ 手腕接近限位（剩余 {headroom:.0f}°），继续压低拍尖将自动由肩肘分担；如需更大调幅可回 Prepare 重夹"
        elif grasp_sum > 42.0:
            status = "warn"
            hint_zh = f"⚠️ 拍柄夹角偏斜（约 {grasp_sum:.0f}°），建议上方选「V4 宽夹角」，或回 Prepare 把木柄夹平一点"
        elif grasp_sum < 14.0:
            status = "warn"
            hint_zh = f"💡 拍柄夹角偏平（约 {grasp_sum:.0f}°），若调平受限可回 Prepare 略微调整夹持姿势"
        else:
            status = "ok"
            hint_zh = "✓ 拍面姿态处于 RL 最佳稳球区间（待球态也可直接微调，到位自动重校准）"

        env_info = {
            "wrist_flex_deg": round(wf, 1),
            "wrist_headroom_deg": round(headroom, 1),
            "grasp_sum_deg": round(grasp_sum, 1),
            "blade_scale_ratio": round(float(blade_scale_ratio), 2),
            "status": status,
            "hint_zh": hint_zh,
        }
        return can_trim, visible, env_info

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
        if cmd == "ack_fault_alert":
            self._clear_fault_alert()
            msg = "已确认故障告警，机械臂维持原地定住（HOLD），可继续检查现场或点击回 REST。"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "estop":
            self._retract.cancel("紧急停止已触发，中止回 REST 并原地定住")
            self._lift.cancel("紧急停止已触发，中止 Lock & Lift 抬升")
            self._lift_for_start_rl = False
            self._trim_rearm_pending = False
            self._hold_ball_visible_s = 0.0
            self._cancel_ball_roll_wizard("紧急停止已触发，已中止滚球调平。")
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
            self._lift_for_start_rl = False
            self._user_level_trimmed = False
            self._session_ready_q_deg = None
            self._trim_rearm_pending = False
            self._hold_ball_visible_s = 0.0
            self._cancel_ball_roll_wizard()
            self._clear_blade_anchor()
            self._clear_auto_level_state()
            self._estop_active = False
            self._rl_safety_locked = False
            self._clear_fault_alert()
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
                    reason = str(lvl_meta.get("reason") or "维持当前手摆姿态")
                    msg = f"✓ Prepare 已完成（{reason}）。已锁定当前姿态进入 RL Mode（定住不动），点击「Start RL Mode」激活控球，或使用下方水平微调。"

            self._q_prepare_deg = q_prepare_tgt.copy()
            self._session_ready_q_deg = q_prepare_tgt.copy()
            self._grip_prepare_pct = float(grip_hold_ref)
            self._sag_cal_done_for_prepare = False
            self._user_level_trimmed = False
            self._lift_for_start_rl = False
            self._trim_rearm_pending = False
            self._hold_ball_visible_s = 0.0
            self._cancel_ball_roll_wizard()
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
                self._snapshot["policy_activation_state"] = "INACTIVE"
                self._snapshot["policy_activation_label_zh"] = "策略未激活"
                self._snapshot["auto_level_progress"] = 0.0
                self._snapshot["q_prepare_deg"] = [round(float(x), 2) for x in self._q_prepare_deg]
                self._snapshot["mode"] = self.fsm.mode.value
                self._snapshot["can_teleop"] = False
                self._snapshot["can_cartesian"] = False
                self._snapshot["cartesian_allowed"] = False
                self._snapshot["can_level"] = False
                self._snapshot["can_start_rl_mode"] = True
                self._snapshot["can_cancel_rl_mode"] = False
                self._snapshot["can_return_to_prepare"] = True
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "return_to_prepare":
            if self._workflow_stage != "rl":
                return True, "当前已处于 Prepare 阶段。", []
            if not caps.can_return_to_prepare:
                m = "当前状态不可返回 Prepare（请先取消活跃 RL 或解除急停/回位）。"
                return False, m, [m]
            if self._lift.active:
                self._lift.cancel("已中止移位并返回 Prepare 阶段")
            self._lift_for_start_rl = False
            self._trim_rearm_pending = False
            self._hold_ball_visible_s = 0.0
            self._cancel_ball_roll_wizard()
            self._ramp_queue.clear()
            self._clear_auto_level_state()
            self._rl_policy_enabled = False
            self._returning_to_prepare = False
            self._rl_safety_locked = False
            self._rl_substate = ""
            self._rl_rearm_clear_s = 0.0
            self._user_level_trimmed = False
            self._workflow_stage = "prepare"
            self._prepare_method = "teleop"
            self.cfg.prepare_method = "teleop"
            q_lock = np.asarray(payload.get("_q_hold_ref_deg", q_cur_deg), dtype=np.float64)
            if self.fsm.torque_enabled and (not self.cfg.dry_run):
                self.fsm.enter_hold(
                    q_lock,
                    grip_hold_ref,
                    now_s=now_s,
                    wall_s=wall_s,
                    reason="已不断电返回 Prepare（HOLD 定住），可立即点「Prepare」用主臂调整抓拍",
                    outcome_if_rl="MANUAL_STOP",
                )
            msg = "↩ 已不断电返回 Prepare（原地定住 HOLD），点击「Prepare（主臂遥操）」即可继续用主臂调整球拍。"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["workflow_stage"] = "prepare"
                self._snapshot["prepare_method"] = "teleop"
                self._snapshot["rl_policy_enabled"] = False
                self._snapshot["rl_substate"] = ""
                self._snapshot["policy_activation_state"] = "INACTIVE"
                self._snapshot["policy_activation_label_zh"] = "策略未激活"
                self._snapshot["mode"] = self.fsm.mode.value
                self._snapshot["can_return_to_prepare"] = False
                self._snapshot["lift_state"] = self._lift.status_dict()
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "start_rl_mode":
            if self._workflow_stage != "rl":
                m = "当前不在 RL Mode，请先在 Prepare 阶段点击「Finish Preparation」定住。"
                return False, m, [m]
            if self._rl_policy_enabled:
                return True, "RL 模式已开启（正在准备或策略已激活）。", []
            if not caps.can_start_rl_mode:
                reason_txt = "；".join(caps.start_rl_mode_blockers) if caps.start_rl_mode_blockers else "当前状态不满足启动 RL 条件"
                return False, reason_txt, list(caps.start_rl_mode_blockers)

            # Hard launch gate (eliminates silent "preparing_wait" stall: reject immediately with explicit blockers!)
            if not caps.rl_launch_ready:
                self._rl_policy_enabled = False
                self._returning_to_prepare = False
                self._lift_for_start_rl = False
                self._trim_rearm_pending = False
                self._rl_substate = "paused"
                reason_str = "；".join(caps.rl_launch_blockers)
                msg = f"无法启动 RL：{reason_str}"
                self.fsm._last_event = msg
                with self._state_lock:
                    self._snapshot["rl_policy_enabled"] = False
                    self._snapshot["rl_substate"] = "paused"
                    self._snapshot["policy_activation_state"] = "INACTIVE"
                    self._snapshot["policy_activation_label_zh"] = "策略未激活"
                    self._snapshot["mode"] = self.fsm.mode.value
                    self._snapshot["can_start_rl_mode"] = True
                    self._snapshot["can_cancel_rl_mode"] = False
                    self._snapshot["event_msg"] = msg
                return False, msg, list(caps.rl_launch_blockers)

            self._cancel_ball_roll_wizard()
            self._hold_ball_visible_s = 0.0
            was_auto_leveling = bool(
                self._auto_leveling_prepare and (len(self._ramp_queue) > 0 or self._auto_level_pending_trim)
            )
            had_active_trim_ramp = (not was_auto_leveling) and (len(self._ramp_queue) > 0)
            keep_pending_trim = bool(self._auto_level_pending_trim)
            keep_trim_passes = int(self._auto_level_trim_passes)
            keep_base_q = self._auto_level_base_q_deg.copy() if self._auto_level_base_q_deg is not None else None
            self._clear_auto_level_state()
            if not had_active_trim_ramp:
                self._ramp_queue.clear()
            if self.est_runner is not None:
                self.est_runner.reset()
            if self.cnn_v3_runner is not None:
                self.cnn_v3_runner.reset()
            if self.cnn_v4_runner is not None:
                self.cnn_v4_runner.reset()
            self._trail_mm.clear()
            self._rl_policy_enabled = True
            self._rl_safety_locked = False
            self._clear_fault_alert()
            self._low_v_consec = 0
            self._rl_rearm_clear_s = 0.0

            q_cur_ref = self.fsm.q_hold_deg.copy() if self.fsm.mode == HarnessMode.HOLD else np.asarray(q_cur_deg, dtype=np.float64)[:5].copy()
            need_move_ready, q_ready_tgt = self._should_move_to_ready_for_start_rl(
                q_cur_ref,
                was_auto_leveling=was_auto_leveling,
                explicit_preset=bool(payload.get("move_to_preset", False)),
            )
            if need_move_ready:
                self._ramp_queue.clear()
                self._returning_to_prepare = False
                self._trim_rearm_pending = False
                self._lift_for_start_rl = True
                self._sag_cal_done_for_prepare = False
                self._q_prepare_deg = q_ready_tgt.copy()
                self._session_ready_q_deg = q_ready_tgt.copy()
                self._lift.start(q_cur_ref, grip_hold_ref, ready_q_deg=q_ready_tgt)
                self._rl_substate = "moving_to_ready"
                msg = "⏳ 策略未激活，准备中：正在防刮桌平滑移至预设 Ready 位姿..."
                self.fsm._last_event = msg
                with self._state_lock:
                    self._snapshot["rl_policy_enabled"] = True
                    self._snapshot["rl_substate"] = "moving_to_ready"
                    self._snapshot["policy_activation_state"] = "PREPARING"
                    self._snapshot["policy_activation_label_zh"] = "策略未激活，准备中"
                    self._snapshot["q_prepare_deg"] = [round(float(x), 2) for x in self._q_prepare_deg]
                    self._snapshot["lift_state"] = self._lift.status_dict()
                    self._snapshot["mode"] = self.fsm.mode.value
                    self._snapshot["can_start_rl_mode"] = False
                    self._snapshot["can_cancel_rl_mode"] = True
                    self._snapshot["event_msg"] = msg
                return True, msg, []

            q_prep = self._q_prepare_deg.copy() if self._q_prepare_deg is not None else q_cur_ref.copy()
            self._q_prepare_deg = q_prep.copy()
            self._session_ready_q_deg = q_prep.copy()
            diff_prep = float(np.max(np.abs(self.fsm.q_hold_deg - q_prep)))
            if had_active_trim_ramp or was_auto_leveling or diff_prep > 2.0:
                if (not had_active_trim_ramp) and diff_prep > 0.35:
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
                self._trim_rearm_pending = True
                self._returning_to_prepare = True
                self._rl_substate = "returning_prepare"
                msg = (
                    "⏳ 策略未激活，准备中：正在完成腕部平滑调平，到位后自动进入重力校准并激活策略..."
                    if (was_auto_leveling or had_active_trim_ramp)
                    else "⏳ 策略未激活，准备中：正在平滑归位至当前锁定姿态，到位后自动激活策略..."
                )
                self.fsm._last_event = msg
            else:
                self._trim_rearm_pending = False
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
                msg = (
                    "🟢 策略激活：待球就绪，轻放白球即刻 30 Hz 控球！"
                    if self._rl_substate == "armed"
                    else "⏳ 策略未激活，准备中：正在执行静态重力校准，完成后自动切换为「策略激活」..."
                )
                self.fsm._last_event = msg
            pol_st = "ACTIVE" if self._rl_substate == "armed" else "PREPARING"
            pol_zh = "策略激活" if pol_st == "ACTIVE" else "策略未激活，准备中"
            with self._state_lock:
                self._snapshot["rl_policy_enabled"] = True
                self._snapshot["rl_substate"] = self._rl_substate
                self._snapshot["policy_activation_state"] = pol_st
                self._snapshot["policy_activation_label_zh"] = pol_zh
                self._snapshot["auto_level_progress"] = 0.0
                self._snapshot["mode"] = self.fsm.mode.value
                self._snapshot["can_start_rl_mode"] = False
                self._snapshot["can_cancel_rl_mode"] = True
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "move_to_saved_preset":
            if self._workflow_stage != "rl":
                m = "请先点击「Finish Preparation」进入 RL Mode 后再移至预设位姿。"
                return False, m, [m]
            if self.fsm.mode == HarnessMode.RL_ACTIVE:
                m = "正在 30 Hz RL 控球中，禁止移位（请先点击 Cancel RL Mode）。"
                return False, m, [m]
            if self.cfg.dry_run or self._hw_fault or self._estop_active or self._retract.active or self._lift.active:
                m = "当前处于只读/急停/运动中，无法执行预设位姿移动。"
                return False, m, [m]
            if not self.fsm.torque_enabled:
                m = "舵机尚未上电，无法移至预设位姿。"
                return False, m, [m]
            self._cancel_ball_roll_wizard()
            self._ramp_queue.clear()
            self._clear_auto_level_state()
            self._trim_rearm_pending = False
            was_enabled = bool(self._rl_policy_enabled or payload.get("auto_arm", False))
            if self.fsm.mode == HarnessMode.RL_ARMED:
                q_lock = np.asarray(payload.get("_q_hold_ref_deg", self.fsm.q_hold_deg), dtype=np.float64)
                self.fsm.enter_hold(
                    q_lock,
                    grip_hold_ref,
                    now_s=now_s,
                    wall_s=wall_s,
                    reason="正在防刮桌平滑移至预设 Ready 位姿...",
                )
            q_cur_ref = self.fsm.q_hold_deg.copy()
            q_ready_tgt = self._effective_lift_ready_q_deg()
            self._q_prepare_deg = q_ready_tgt.copy()
            self._session_ready_q_deg = q_ready_tgt.copy()
            self._sag_cal_done_for_prepare = False
            self._lift.start(q_cur_ref, grip_hold_ref, ready_q_deg=q_ready_tgt)
            if was_enabled:
                self._rl_policy_enabled = True
                self._lift_for_start_rl = True
                self._rl_substate = "moving_to_ready"
                pol_st, pol_zh = "PREPARING", "策略未激活，准备中"
                msg = "⏳ 正在防刮桌平滑移至已保存预设位姿，到位后自动进入重力校准并激活策略..."
            else:
                self._rl_policy_enabled = False
                self._lift_for_start_rl = False
                self._rl_substate = "paused"
                pol_st, pol_zh = "INACTIVE", "策略未激活"
                msg = "🔒 正在防刮桌平滑移至已保存预设位姿..."
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["rl_policy_enabled"] = self._rl_policy_enabled
                self._snapshot["rl_substate"] = self._rl_substate
                self._snapshot["policy_activation_state"] = pol_st
                self._snapshot["policy_activation_label_zh"] = pol_zh
                self._snapshot["q_prepare_deg"] = [round(float(x), 2) for x in self._q_prepare_deg]
                self._snapshot["lift_state"] = self._lift.status_dict()
                self._snapshot["mode"] = self.fsm.mode.value
                self._snapshot["can_start_rl_mode"] = not self._rl_policy_enabled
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
            if self._lift.active:
                self._lift.cancel("已中止移至规定位姿并原地定住 (HOLD)")
            self._lift_for_start_rl = False
            self._trim_rearm_pending = False
            self._cancel_ball_roll_wizard()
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
            msg = "⏹ 已取消 RL Mode：机械臂已原地定住不动（HOLD · 策略未激活）。"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["rl_policy_enabled"] = False
                self._snapshot["rl_substate"] = "paused"
                self._snapshot["policy_activation_state"] = "INACTIVE"
                self._snapshot["policy_activation_label_zh"] = "策略未激活"
                self._snapshot["lift_state"] = self._lift.status_dict()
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
            if self.fsm.mode == HarnessMode.RL_ACTIVE:
                m = "正在 30 Hz RL 控球中，禁止微调拍面（请等球离拍或点击 Cancel RL Mode 后再调）。"
                return False, m, [m]
            can_trim = (
                self.fsm.mode in (HarnessMode.HOLD, HarnessMode.RL_ARMED)
                and self.fsm.torque_enabled
                and (not self.cfg.dry_run)
                and (not self._hw_fault)
                and (not self._estop_active)
                and (not self._retract.active)
                and (not self._lift.active)
            )
            if not can_trim:
                m = "仅可在已上电定住（HOLD）或 RL 待球态（RL_ARMED）下执行拍面水平微调。"
                return False, m, [m]
            dp = float(payload.get("dpitch_deg", 0.0))
            dr = float(payload.get("droll_deg", 0.0))
            dz = float(payload.get("dz_mm", 0.0))
            q_base = self._ramp_queue[-1].copy() if self._ramp_queue else self.fsm.q_hold_deg.copy()
            ok, q_tgt, msg = self.leveler.solve_level_trim(
                q_base, dpitch_deg=dp, droll_deg=dr, dz_mm=dz, wrist_soft_cap_deg=75.0
            )
            if not ok:
                return False, msg, [msg]
            was_rl_enabled = bool(self._rl_policy_enabled)
            q_ramp_start = self.fsm.q_hold_deg.copy()
            if self.fsm.mode == HarnessMode.RL_ARMED:
                q_lock = (
                    np.asarray(payload["_q_hold_ref_deg"], dtype=np.float64)
                    if "_q_hold_ref_deg" in payload
                    else self.fsm.q_hold_deg.copy()
                )
                self.fsm.enter_hold(
                    q_lock,
                    grip_hold_ref,
                    now_s=now_s,
                    wall_s=wall_s,
                    reason="拍面水平微调中 · 到位后自动重新校准重力并恢复策略激活",
                )
                q_ramp_start = self.fsm.q_hold_deg.copy()
            self._cancel_ball_roll_wizard()
            pts = self.leveler.cosine_ramp(q_ramp_start, q_tgt, fps=self.cfg.fps, max_speed_rad_s=0.35)
            self._ramp_queue.clear()
            for pt in pts:
                self._ramp_queue.append(pt)
            self._clear_blade_anchor()
            self._q_prepare_deg = q_tgt.copy()
            self._session_ready_q_deg = q_tgt.copy()
            self._sag_cal_done_for_prepare = False
            self._user_level_trimmed = True
            if was_rl_enabled:
                self._trim_rearm_pending = True
                self._returning_to_prepare = True
                self._rl_substate = "returning_prepare"
                self._rl_rearm_clear_s = 0.0
                msg = f"{msg}（到位后自动重跑 0.8s 重力校准并恢复策略激活）"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["q_prepare_deg"] = [round(float(x), 2) for x in self._q_prepare_deg]
                if was_rl_enabled:
                    self._snapshot["mode"] = self.fsm.mode.value
                    self._snapshot["rl_substate"] = "returning_prepare"
                    self._snapshot["policy_activation_state"] = "PREPARING"
                    self._snapshot["policy_activation_label_zh"] = "策略未激活，准备中"
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "save_and_start_rl":
            if self._workflow_stage != "rl":
                m = "当前不在 RL Mode，请先在 Prepare 阶段点击「Finish Preparation」定住后再保存并启动。"
                return False, m, [m]
            if self.fsm.mode == HarnessMode.RL_ACTIVE:
                m = "正在 30 Hz RL 控球中，禁止保存零位。"
                return False, m, [m]
            can_save_start = (
                self.fsm.mode in (HarnessMode.HOLD, HarnessMode.RL_ARMED)
                and self.fsm.torque_enabled
                and (not self.cfg.dry_run)
                and (not self._hw_fault)
                and (not self._estop_active)
                and (not self._retract.active)
                and (not self._lift.active)
            )
            if not can_save_start:
                m = "请先让机械臂上电定住（HOLD / RL_ARMED）后再执行保存并启动 RL。"
                return False, m, [m]
            if (not self._rl_policy_enabled) and (not caps.can_start_rl_mode):
                reason_txt = "；".join(caps.start_rl_mode_blockers) if caps.start_rl_mode_blockers else "当前状态不满足启动 RL 条件"
                return False, reason_txt, list(caps.start_rl_mode_blockers)
            if not caps.rl_launch_ready:
                reason_str = "；".join(caps.rl_launch_blockers)
                m = f"无法保存并启动 RL：{reason_str}"
                return False, m, list(caps.rl_launch_blockers)

            self._cancel_ball_roll_wizard()
            q_ref = self._ramp_queue[-1].copy() if self._ramp_queue else self.fsm.q_hold_deg.copy()
            cal = self._save_bench_level_calib(q_ref)
            self._q_prepare_deg = q_ref.copy()
            self._session_ready_q_deg = q_ref.copy()
            self._user_level_trimmed = True
            self._sag_cal_done_for_prepare = False
            with self._state_lock:
                self._snapshot["bench_calib_loaded"] = True
                self._snapshot["bench_calib"] = dict(cal)
                self._snapshot["q_prepare_deg"] = [round(float(x), 2) for x in self._q_prepare_deg]

            if self._rl_policy_enabled:
                if self.fsm.mode == HarnessMode.RL_ARMED:
                    self.fsm.enter_hold(
                        q_ref,
                        grip_hold_ref,
                        now_s=now_s,
                        wall_s=wall_s,
                        reason="已保存水平零位并重跑静态重力校准",
                    )
                if len(self._ramp_queue) > 0:
                    self._trim_rearm_pending = True
                    self._returning_to_prepare = True
                    self._rl_substate = "returning_prepare"
                    msg = f"✓ 已保存本机水平零位（夹拍角≈{cal['grasp_pitch_in_jaws_deg']:.1f}°），微调到位后即刻进入重力校准并激活策略..."
                else:
                    ok_s, msg_s = self.fsm.start_rl(q_ref, now_s=now_s)
                    if not ok_s:
                        self._rl_policy_enabled = False
                        return False, msg_s, [msg_s]
                    self._trim_rearm_pending = False
                    self._returning_to_prepare = False
                    self._rl_substate = "sag_cal"
                    msg = f"✓ 已保存本机水平零位并启动重力校准（夹拍角≈{cal['grasp_pitch_in_jaws_deg']:.1f}°），完成后即刻控球！"
                self.fsm._last_event = msg
                with self._state_lock:
                    self._snapshot["mode"] = self.fsm.mode.value
                    self._snapshot["rl_substate"] = self._rl_substate
                    self._snapshot["policy_activation_state"] = "PREPARING"
                    self._snapshot["policy_activation_label_zh"] = "策略未激活，准备中"
                    self._snapshot["event_msg"] = msg
                return True, msg, []

            ok_start, msg_start, blk_start = self._apply_common_command(
                "start_rl_mode", payload, q_cur_deg, grip_cur_pct, leader_deg, caps, now_s, wall_s
            )
            if ok_start:
                msg_combined = f"✓ 已保存本机水平零位并启动 RL（夹拍角≈{cal['grasp_pitch_in_jaws_deg']:.1f}°）：{msg_start}"
                self.fsm._last_event = msg_combined
                with self._state_lock:
                    self._snapshot["event_msg"] = msg_combined
                return True, msg_combined, []
            return ok_start, msg_start, blk_start

        if cmd == "auto_level_ball_roll":
            if bool(payload.get("cancel", False)):
                self._cancel_ball_roll_wizard("已取消 0.4s 滚球自动调平。")
                msg = "已取消 0.4s 滚球自动调平。"
                self.fsm._last_event = msg
                with self._state_lock:
                    self._snapshot["auto_level_ball_roll"] = dict(self._ball_roll_status)
                    self._snapshot["event_msg"] = msg
                return True, msg, []
            if self.fsm.mode != HarnessMode.HOLD or (not self.fsm.torque_enabled):
                m = "滚球一键调平仅在已上电静止（HOLD）态可用（若已开启 RL 请先点 Cancel RL Mode）。"
                return False, m, [m]
            if self.cfg.dry_run or self._hw_fault or self._estop_active or self._retract.active or self._lift.active:
                m = "当前处于只读/急停/运动中，禁止启动滚球自动调平。"
                return False, m, [m]
            if not (caps.paddle_grasped or (caps.gripper_holding and caps.paddle_grasp_state in ("GRASPED", "GRASPED_OCCLUDED"))):
                m = "尚未检测到已持拍，请先夹紧球拍并让红胶皮进入腕摄视野。"
                return False, m, [m]
            if len(self._ramp_queue) > 0:
                m = "拍面正在执行微调过渡中，请稍候 0.3 秒待静止后再点击滚球调平。"
                return False, m, [m]
            ball_vis_now = bool(payload.get("_ball_visible_now", self._last_raw_ball_vis))
            if (not ball_vis_now) and (not bool(payload.get("wait_for_ball", False))):
                m = "未在拍面检测到白球：请先将白球轻放于静止（HOLD）拍面上，再点击「滚球 0.4s 一键调平」。"
                return False, m, [m]

            dur_s = float(np.clip(float(payload.get("duration_s", 0.40)), 0.20, 1.00))
            gain = float(np.clip(float(payload.get("trim_gain", 1.00)), 0.50, 1.15))
            self._ball_roll_wizard_active = True
            self._ball_roll_wizard_target_s = dur_s
            self._ball_roll_wizard_trim_gain = gain
            self._ball_roll_started_s = float(now_s)
            self._ball_roll_last_seq = -1
            self._ball_roll_samples.clear()
            self._hold_ball_visible_s = 0.0
            msg = f"🎯 已启动 {dur_s:.2f}s 滚球重力调平采样：保持机械臂静止定住，正在拟合白球滚动加速度..."
            self._ball_roll_status = {
                "active": True,
                "done": False,
                "samples": 0,
                "est_pitch_deg": 0.0,
                "est_roll_deg": 0.0,
                "est_tilt_deg": 0.0,
                "dpitch_deg": 0.0,
                "droll_deg": 0.0,
                "residual_est_deg": 0.0,
                "msg": msg,
            }
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["auto_level_ball_roll"] = dict(self._ball_roll_status)
                self._snapshot["hold_ball_alert"] = False
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "save_level_ready":
            if self.fsm.mode == HarnessMode.RL_ACTIVE:
                m = "正在 30 Hz RL 控球中，禁止保存零位（请等球离拍待球态或暂停态再保存）。"
                return False, m, [m]
            can_save = (
                self.fsm.mode in (HarnessMode.HOLD, HarnessMode.RL_ARMED)
                and self.fsm.torque_enabled
                and (not self.cfg.dry_run)
                and (not self._hw_fault)
                and (not self._estop_active)
                and (not self._retract.active)
                and (not self._lift.active)
            )
            if not can_save:
                m = "请先让机械臂上电定住或处于待球态并微调至肉眼水平后再保存水平零位。"
                return False, m, [m]
            q_ref = self._ramp_queue[-1].copy() if self._ramp_queue else self.fsm.q_hold_deg.copy()
            cal = self._save_bench_level_calib(q_ref)
            self._q_prepare_deg = q_ref.copy()
            if self.fsm.mode == HarnessMode.HOLD:
                self.fsm.q_hold_deg = q_ref.copy()
                self.fsm.q_home_deg = q_ref.copy()
                self._sag_cal_done_for_prepare = False
            self._user_level_trimmed = True
            msg = (
                f"✓ 已保存当前姿态为本机水平零位（夹拍角≈{cal['grasp_pitch_in_jaws_deg']:.1f}°, "
                f"腕滚={cal['wrist_roll_level_deg']:.1f}°，后续 Start RL Mode 自动归位将直接复用此水平零位）。"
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
            self._pending_servo_profile_sync = True
            self.juggle_supervisor.reset()
            active_bal_lbl = next(
                (x["label"] for x in self._balance_catalog if x["key"] == self._active_balance_key),
                self._active_balance_key,
            )
            msg = (
                f"⚖️ 已切换为 RL Mode · Balance（平衡模式 · 无需胶带 · {active_bal_lbl}）。"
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
                if hit.get("controller_mode") == "smooth_2dof_kf" or key == "smooth_2dof_kf":
                    ok_m, msg_m = self.fsm.set_balance_controller_mode(
                        "smooth_2dof_kf",
                        smooth_cfg=self._make_smooth_balance_cfg(),
                    )
                    if not ok_m:
                        return False, msg_m, [msg_m]
                    self._active_balance_key = "smooth_2dof_kf"
                    self._pending_servo_profile_sync = True
                else:
                    self.ctrl = load_controller_v2(hit["path"])
                    self._active_balance_key = key
                    self._default_ppo_policy_fn = lambda obs34: controller_action_v2(self.ctrl, obs34)
                    self._legacy_juggle_sup.balance_policy_fn = self._default_ppo_policy_fn
                    self.fsm.policy_fn = self._default_ppo_policy_fn
                    self.fsm.set_balance_controller_mode("ppo")
                    self._pending_servo_profile_sync = True
            except Exception as exc:
                m = f"加载平衡策略失败：{exc}"
                return False, m, [m]
            msg = f"⚖️ 已切换平衡策略：{hit['label']}"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["active_balance_policy"] = self._active_balance_key
                self._snapshot["balance_controller_mode"] = str(self.fsm.balance_controller_mode)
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
                if key == "smooth_task_juggle" or hit.get("path") is None:
                    self._active_juggle_key = "smooth_task_juggle"
                    self.cfg.juggle_controller_mode = "smooth_task_juggle"
                    self._unified_juggle_ctrl.reset()
                    self.juggle_supervisor = self._unified_juggle_ctrl
                    self.fsm.juggle_supervisor = self._unified_juggle_ctrl
                else:
                    self.ctrl_juggle = load_controller_v2(hit["path"])
                    self._active_juggle_key = key
                    self.cfg.juggle_controller_mode = "ppo_juggle"
                    odim = int(getattr(self.ctrl_juggle, "obs_dim", 38))
                    self._legacy_juggle_sup.set_juggle_policy(
                        lambda obs_j: controller_action_v2(self.ctrl_juggle, obs_j),
                        obs_dim=odim,
                        reset_fn=self.ctrl_juggle.reset_hidden,
                    )
                    self.juggle_supervisor = self._legacy_juggle_sup
                    self.fsm.juggle_supervisor = self._legacy_juggle_sup
                    if odim == 41:
                        self.cfg.juggle_sensor_mode = "wrist_top_fusion"
            except Exception as exc:
                m = f"加载颠球策略失败：{exc}"
                return False, m, [m]
            msg = f"🏓 已切换颠球策略：{hit['label']}"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["active_juggle_policy"] = self._active_juggle_key
                self._snapshot["juggle_policy_available"] = self._is_juggle_policy_available()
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
                next_grasp_st = caps.paddle_grasp_state if caps.paddle_grasp_state == "GRASPED" else "GRASPING"
                next_grasp_zh = "已抓握球拍" if next_grasp_st == "GRASPED" else "主臂抓拍中"
                with self._state_lock:
                    self._snapshot["mode"] = self.fsm.mode.value
                    self._snapshot["prepare_started"] = True
                    self._snapshot["paddle_grasp_state"] = next_grasp_st
                    self._snapshot["paddle_grasp_label_zh"] = next_grasp_zh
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
            self._lift_for_start_rl = False
            self._user_level_trimmed = False
            self._had_grasped_paddle = False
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
                self._clear_fault_alert()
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
            if mt not in ("poly2", "mlp", "cnn_v3", "cnn_v4"):
                return False, f"Unsupported mapper_type: {mt}", []
            if mt == "poly2" and self.poly2 is None:
                return False, "poly2_mapper.json not found.", []
            if mt == "mlp" and self.est_runner is None:
                return False, "estimator_v2.pt not found.", []
            if mt == "cnn_v3" and self.cnn_v3_runner is None:
                return False, "vision_net_v3.pt not found.", []
            if mt == "cnn_v4" and self.cnn_v4_runner is None:
                return False, "vision_net_v4.pt not found.", []
            self.cfg.mapper_type = mt
            if self.est_runner is not None:
                self.est_runner.reset()
            if self.cnn_v3_runner is not None:
                self.cnn_v3_runner.reset()
            if self.cnn_v4_runner is not None:
                self.cnn_v4_runner.reset()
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
                            self._user_level_trimmed = True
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
                # Phase e2: smoothly moving to canonical Ready pose -> keep PREPARING state without interrupting lift!
                if self._lift.active and self._lift_for_start_rl:
                    self._rl_substate = "moving_to_ready"
                    self._returning_to_prepare = False
                    self._rl_rearm_clear_s = 0.0
                    return

                # Phase e1: if any legacy path or preset move entered preparing_wait, resolve immediately without silent stall
                if self._rl_substate == "preparing_wait":
                    if not caps.rl_launch_ready:
                        self._rl_policy_enabled = False
                        self._returning_to_prepare = False
                        self._trim_rearm_pending = False
                        self._rl_substate = "paused"
                        self._rl_rearm_clear_s = 0.0
                        self.fsm._last_event = "无法激活 RL：" + "；".join(caps.rl_launch_blockers)
                        return
                    q_prep = self._q_prepare_deg.copy() if self._q_prepare_deg is not None else q_hold_ref_deg.copy()
                    self._q_prepare_deg = q_prep.copy()
                    self._session_ready_q_deg = q_prep.copy()
                    if self.est_runner is not None:
                        self.est_runner.reset()
                    self._trail_mm.clear()
                    if self._sag_cal_done_for_prepare:
                        ok_s, _ = self.fsm.rearm_rl_fast(q_prep, now_s=now_s)
                        next_sub = "armed"
                    else:
                        ok_s, _ = self.fsm.start_rl(q_prep, now_s=now_s)
                        next_sub = "sag_cal"
                    if ok_s:
                        self._rl_substate = next_sub
                        self._returning_to_prepare = False
                        self._trim_rearm_pending = False
                        self._rl_rearm_clear_s = 0.0
                        self.fsm._last_event = (
                            "🟢 策略激活：待球就绪，轻放白球即动！"
                            if next_sub == "armed"
                            else "⏳ 策略未激活，准备中：已到位，正在静态重力校准..."
                        )
                    return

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
                    if not self._fault_alert.get("active"):
                        if not wrist_cam_ok:
                            f_code, f_title, f_det = (
                                "WRIST_CAM_STALL",
                                "腕部摄像头断流 · 已原地定住",
                                "腕部摄像头断流超时，已停止 RL 自动待球并原地定住，请检查 USB 线或点击回 REST。",
                            )
                        elif max_t >= float(self.cfg.rl_max_temp_c):
                            f_code, f_title, f_det = (
                                "THERMAL_STOP",
                                "舵机温度超限 · 已原地定住",
                                f"当前最高舵机温度 {max_t:.1f}°C ≥ {float(self.cfg.rl_max_temp_c):.0f}°C，已锁定并原地定住，请先回 REST 散热。",
                            )
                        elif self._low_v_consec >= 10 or min_v <= float(self.cfg.rl_min_voltage_v):
                            f_code, f_title, f_det = (
                                "BROWNOUT_STOP",
                                "5V 主轨供电偏低 · 已原地定住",
                                f"主轨电压持续偏低 ({min_v:.2f}V ≤ {float(self.cfg.rl_min_voltage_v):.1f}V)，已停止 RL 并原地定住，建议检查 5V 供电或回 REST。",
                            )
                        else:
                            f_code, f_title, f_det = (
                                "SAFETY_STOP",
                                "安全保护触发 · 已原地定住",
                                str(self.fsm._last_event or "触发运行期安全保护，已原地定住。"),
                            )
                        self._latch_fault_hold(
                            f_code,
                            f_title,
                            f_det,
                            q_hold_deg=q_hold_ref_deg,
                            grip_hold_pct=float(self.fsm.grip_hold_pct if self.fsm.mode == HarnessMode.HOLD else grip_meas_pct),
                            now_s=now_s,
                            wall_s=wall_s,
                            can_return_to_rest=True,
                        )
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

                # Arrived at q_prepare_deg!
                self.fsm.q_hold_deg = q_prep.copy()
                # Order-independent trim -> start_rl_mode AND start_rl_mode -> trim parity:
                # Immediately enter SAG_CAL -> RL_ARMED upon trim completion without waiting for empty-blade drop cooldown!
                if self._trim_rearm_pending:
                    self._trim_rearm_pending = False
                    if self.est_runner is not None:
                        self.est_runner.reset()
                    if self.cnn_v3_runner is not None:
                        self.cnn_v3_runner.reset()
                    if self.cnn_v4_runner is not None:
                        self.cnn_v4_runner.reset()
                    self._trail_mm.clear()
                    self._returning_to_prepare = False
                    if self._sag_cal_done_for_prepare:
                        ok_tr, _ = self.fsm.rearm_rl_fast(q_prep, now_s=now_s)
                        next_sub = "armed"
                    else:
                        ok_tr, _ = self.fsm.start_rl(q_prep, now_s=now_s)
                        next_sub = "sag_cal"
                    if ok_tr:
                        self._rl_substate = next_sub
                        self._rl_rearm_clear_s = 0.0
                        self.fsm._last_event = (
                            "🟢 策略激活：待球就绪，轻放白球即刻 30 Hz 控球！"
                            if next_sub == "armed"
                            else "⏳ 拍面微调到位 · 正在执行静态重力校准，完成后自动切换为「策略激活」..."
                        )
                    return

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
                            self.fsm._last_event = (
                                "✓ 已恢复至 Prepare 姿态 · RL 待球就绪，放球即动！"
                                if next_sub == "armed"
                                else "⏳ 拍面微调到位 · 正在重跑 0.8s 重力校准，完成后自动恢复策略激活..."
                            )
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

    def __init__(self, xml_path: Path, cn2_config: Path, seed: int = 777001, fps: float = 30.0) -> None:
        self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.d = mujoco.MjData(self.m)
        self.cn2_config = cn2_config
        self.rng = np.random.default_rng(seed)
        self._fps = max(1.0, float(fps))
        self.n_substeps = max(1, int(round((1.0 / self._fps) / float(self.m.opt.timestep))))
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
        """Preserve calibrated 960 Hz (32 substeps/tick, condim=6, e_sim ~ 0.71-0.75 < 1.0) contact thermodynamics."""
        flag = bool(enabled)
        self._bounce_physics_enabled = flag
        self.m.opt.timestep = self._nom_timestep
        self.n_substeps = max(1, int(round((1.0 / self._fps) / float(self.m.opt.timestep))))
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

    def render_side_bgr(self) -> np.ndarray:
        self.ren_wrist.update_scene(self.d, camera="side")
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
            fps=self.cfg.fps,
        )
        try:
            self.stereo_3d.top_cam = PinholeCameraModel.from_mujoco(world.m, world.d, "top", width=640, height=480)
            self.stereo_3d.side_cam = PinholeCameraModel.from_mujoco(world.m, world.d, "side", width=640, height=480)
            self.stereo_3d.reset()
        except Exception:
            pass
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
            _make_capability_input(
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
                juggle_policy_available=self._is_juggle_policy_available(),
                juggle_tape_confirmed=self._juggle_tape_confirmed,
                q_deg=tuple(float(x) for x in q_init_meas),
                blade_scale_ratio=float(getattr(init_det, "blade_scale_ratio", 0.0)),
                blade_top_clipped=bool(getattr(init_det, "blade_top_clipped", False)),
                blade_center_y_px=float(init_det.blade_center_px[1]) if init_det.blade_found else 240.0,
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
                    "stereo_3d": self.stereo_3d.status_dict(self._last_stereo_res),
                    "side_vision": self.side_detector.status_dict(self._last_side_res),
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
        last_sim_det = init_det
        sim_qd_ema_deg: np.ndarray | None = np.zeros(5, dtype=np.float64)
        sim_prev_loop_mode = self.fsm.mode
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
                _make_capability_input(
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
                    juggle_policy_available=self._is_juggle_policy_available(),
                    juggle_tape_confirmed=self._juggle_tape_confirmed,
                    q_deg=tuple(float(x) for x in q_cur),
                    had_grasped_paddle=bool(world.paddle_grasped),
                    rl_substate=self._rl_substate,
                    blade_scale_ratio=float(getattr(last_sim_det, "blade_scale_ratio", 0.0)),
                    blade_top_clipped=bool(getattr(last_sim_det, "blade_top_clipped", False)),
                    blade_center_y_px=float(last_sim_det.blade_center_px[1]) if last_sim_det.blade_found else 240.0,
                ),
                self.cfg,
            )
            return c, l_al, l_md, l_ws, l_df, bfk

        try:
            while not self._stop_evt.is_set():
                t0 = time.perf_counter()
                wall_s = time.time()
                dt_raw = max(1e-3, t0 - t_prev)
                # Clamp control/guard dt so staggered torque-on or bus hiccups never fake a multi-tick stall
                dt = min(0.10, dt_raw)
                t_prev = t0
                hz_ema = 0.9 * hz_ema + 0.1 * (1.0 / dt_raw)

                q_meas_deg = np.rad2deg(world.d.qpos[world.q_adr])
                raw_qd_sim_deg = np.rad2deg(world.d.qvel[world.v_adr])
                if self.fsm.mode != sim_prev_loop_mode:
                    sim_qd_ema_deg = np.zeros(5, dtype=np.float64)
                    sim_prev_loop_mode = self.fsm.mode
                else:
                    sim_qd_ema_deg = ema_joint_vel(sim_qd_ema_deg, raw_qd_sim_deg, alpha=0.30)
                qd_meas_deg = sim_qd_ema_deg.copy()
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
                        if cmd in (
                            "hold",
                            "estop",
                            "return_to_rest",
                            "complete_prepare",
                            "cancel_rl_mode",
                            "return_to_prepare",
                            "start_rl_mode",
                            "move_to_saved_preset",
                            "save_and_start_rl",
                            "auto_level_ball_roll",
                            "level_trim",
                            "save_level_ready",
                        ) and self.fsm.torque_enabled:
                            pl = {**pl, "_q_hold_ref_deg": q_cmd_prev_deg}
                        if cmd == "auto_level_ball_roll":
                            pl = {**pl, "_ball_visible_now": bool(self._last_raw_ball_vis or self._sim_has_ball)}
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
                    if rt.aborted:
                        self._retract_torque_off_on_done = False
                        self._latch_fault_hold(
                            "RETRACT_ABORT",
                            "回 REST 遇阻中止 · 已原地定住",
                            rt.reason or self._retract._last_msg or "回 REST 过程中肩肘跟踪滞后超限，已原地定住。",
                            q_hold_deg=rt.q_target_deg,
                            grip_hold_pct=float(rt.grip_target_pct),
                            now_s=t0,
                            wall_s=wall_s,
                            can_return_to_rest=True,
                        )
                    elif rt.done:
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
                        self._returning_to_prepare = False
                        self._rl_safety_locked = False
                        self._rl_rearm_clear_s = 0.0
                        if self._lift_for_start_rl:
                            self._lift_for_start_rl = False
                            self._user_level_trimmed = True
                            ok_l, _ = self.fsm.start_rl(self._q_prepare_deg, now_s=t0)
                            if ok_l:
                                self._rl_policy_enabled = True
                                self._rl_substate = "sag_cal"
                                self.fsm._last_event = "⏳ 已移至预设 Ready 位姿，正在执行静态重力校准..."
                            else:
                                self._rl_policy_enabled = False
                                self._rl_substate = "paused"
                                self.fsm._last_event = "✓ 已移至预设 Ready 位姿（定住不动）。"
                        else:
                            self._rl_policy_enabled = False
                            self._rl_substate = "paused"
                            self.fsm._last_event = "✓ Lock & Lift 到位！已锁定水平 Ready 姿态进入 RL Mode（定住不动），请选择模式并点「Start RL Mode」。"
                elif self.fsm.mode == HarnessMode.HOLD and self._ramp_queue:
                    self.fsm.set_hold_target(self._ramp_queue.popleft())

                # Render HD 640x480 wrist RGB -> run exact real white-ball detector (with empty-blade anchor) + Poly2/MLP mapper
                if (not world.paddle_grasped) or self.fsm.mode == HarnessMode.TELEOP:
                    self._clear_blade_anchor()
                wrist_bgr = None
                top_bgr = None
                side_bgr = None
                side_res = self._last_side_res
                stereo_res = self._last_stereo_res
                try:
                    wrist_bgr = world.render_wrist_bgr()
                    det = detect_white_ball_on_blade(wrist_bgr, anchor=self._blade_anchor)
                    last_sim_det = det
                    p_est, vis_ok = self._predict_ball(det, bgr=wrist_bgr)
                    # Render overhead Top + Side cameras: 30 Hz in wrist_top_fusion, ball-roll wizard, or RL_ACTIVE; 7.5 Hz preview otherwise
                    need_top_now = (
                        (self.cfg.juggle_sensor_mode == "wrist_top_fusion")
                        or self._ball_roll_wizard_active
                        or (self.fsm.mode == HarnessMode.RL_ACTIVE)
                        or (tick % 4 == 0)
                    )
                    if need_top_now:
                        top_bgr = world.render_top_bgr()
                        side_bgr = world.render_side_bgr()
                        if (self.fsm.mode in (HarnessMode.HOLD, HarnessMode.RL_ARMED)) and (not vis_ok) and (not world.ball_dragging) and (not self._sim_has_ball):
                            self.top_detector.capture_empty_background(top_bgr)
                            self.side_detector.capture_empty_background(side_bgr)
                        run_multicam = (
                            self._ball_roll_wizard_active
                            or (self.cfg.rl_task_mode == "juggle" and self.cfg.juggle_sensor_mode == "wrist_top_fusion")
                            or (self.fsm.mode == HarnessMode.RL_ACTIVE)
                            or (tick % 4 == 0)
                        )
                        if run_multicam:
                            top_res = self.top_detector.detect(
                                top_bgr,
                                wrist_uv_norm=p_est,
                                wrist_visible=bool(vis_ok and not world.ball_dragging),
                                shoulder_pan_rad=math.radians(float(q_meas_deg[0])),
                                auto_calibrate_blade=True,
                            )
                            side_res = self.side_detector.detect(side_bgr)
                            self._last_top_res = top_res
                            self._last_side_res = side_res
                            if world.paddle_grasped and self.stereo_3d.calibrated:
                                c_b, n_b, u_b, w_b = world.blade_frame()
                                stereo_res = self.stereo_3d.update(
                                    top_uv_px=(top_res.ball_center_px if top_res.ball_found else None),
                                    side_uv_px=(side_res.ball_center_px if side_res.ball_found else None),
                                    dt_s=dt,
                                    blade_center_world_m=c_b,
                                    blade_axes_world=(n_b, u_b, w_b),
                                    use_kalman=(not self._ball_roll_wizard_active),
                                )
                                self._last_stereo_res = stereo_res
                        else:
                            top_res = self._last_top_res
                            side_res = self._last_side_res
                            stereo_res = self._last_stereo_res
                    else:
                        top_bgr = None
                        side_bgr = None
                        top_res = self._last_top_res
                        side_res = self._last_side_res
                        stereo_res = self._last_stereo_res
                    cnn_blade_ok = bool(self.cfg.mapper_type in ("cnn_v3", "cnn_v4") and self._last_cnn_pred is not None and self._last_cnn_pred.blade_found)
                    last_blade_found = bool(det.blade_found or cnn_blade_ok)
                    self._blade_visible_consec = (self._blade_visible_consec + 1) if last_blade_found else 0
                    if tick % 2 == 0:
                        self._last_vision_diag = compute_wrist_vision_diag(wrist_bgr, det, self._blade_visible_consec)
                except Exception as vis_exc:
                    det = DetectionResult(False, (0, 0), (0, 0), 0, 0, False, False, (0, 0), 0, (0, 0), 0)
                    last_sim_det = det
                    p_est, vis_ok = np.zeros(2, dtype=np.float64), False
                    top_res = TopVisionResult()
                    side_res = SideVisionResult()
                    stereo_res = Stereo3DResult()
                    last_blade_found = False
                    self._blade_visible_consec = 0
                    self._latch_fault_hold(
                        "RUNTIME_EXCEPTION",
                        "仿真视觉处理异常 · 已原地定住",
                        f"单帧视觉检测异常 ({type(vis_exc).__name__}: {vis_exc})，已安全原地定住，可点击「回到 REST 位」。",
                        q_hold_deg=q_cmd_prev_deg,
                        grip_hold_pct=grip_meas_pct,
                        now_s=t0,
                        wall_s=wall_s,
                        can_return_to_rest=True,
                    )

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

                # 0.4s Ball-Roll One-Click Level Wizard tick (non-moving HOLD trajectory fit -> smooth level trim)
                self._step_ball_roll_level_wizard(
                    now_s=t0,
                    ball_visible=bool((vis_ok or stereo_res.triangulated) and not world.ball_dragging),
                    p_est_uv=p_est,
                    blade_scale_ratio=float(getattr(det, "blade_scale_ratio", 0.0)),
                    vis_seq=int(tick + 1),
                    stereo_res=stereo_res,
                )

                # Suppress ball_visible to FSM while user is actively 3D-dragging the ball so RL_ACTIVE never fires mid-drag!
                step_in = _make_step_input(
                    now_s=t0,
                    dt_s=dt,
                    q_meas_deg=q_meas_deg,
                    qd_meas_deg_s=qd_meas_deg,
                    grip_meas_pct=grip_meas_pct,
                    q_cmd_prev_deg=q_cmd_prev_deg,
                    ball_uv_norm=p_est,
                    ball_visible=bool(vis_ok and not world.ball_dragging),
                    blade_visible=last_blade_found,
                    voltage_v=volt_6,
                    current_ma=cur_6,
                    load_pct=load_6,
                    temp_c=temp_6,
                    leader_deg=active_leader_deg,
                    leader_grip_pct=active_leader_grip,
                    top_uv_norm=np.asarray(top_res.uv_norm, dtype=np.float64),
                    top_h_cm=float(
                        stereo_res.pos_blade_m[2] * 100.0
                        if stereo_res.triangulated
                        else top_res.est_height_cm
                    ),
                    top_visible=bool((top_res.ball_found or stereo_res.triangulated) and not world.ball_dragging),
                    vis_seq=int(tick + 1),
                    blade_scale_ratio=float(getattr(det, "blade_scale_ratio", 0.0)),
                    ball_3d_pos_m=np.asarray(stereo_res.pos_blade_m, dtype=np.float64) if stereo_res.valid else None,
                    ball_3d_vel_mps=np.asarray(stereo_res.vel_blade_mps, dtype=np.float64) if stereo_res.valid else None,
                )
                prev_fsm_mode = self.fsm.mode
                try:
                    out = self.fsm.step(step_in, wall_s=wall_s)
                    self._latch_safety_stop_if_needed(
                        prev_mode=prev_fsm_mode,
                        out=out,
                        q_hold_deg=q_cmd_prev_deg,
                        grip_hold_pct=grip_meas_pct,
                        now_s=t0,
                        wall_s=wall_s,
                    )
                except Exception as step_exc:
                    self._latch_fault_hold(
                        "RUNTIME_EXCEPTION",
                        "策略或控制计算异常 · 已原地定住",
                        f"30 Hz 仿真控制单帧异常 ({type(step_exc).__name__}: {step_exc})，已原地定住，可点击「回到 REST 位」。",
                        q_hold_deg=q_cmd_prev_deg,
                        grip_hold_pct=grip_meas_pct,
                        now_s=t0,
                        wall_s=wall_s,
                        can_return_to_rest=True,
                    )
                    out = self._make_hold_fallback_output(self.fsm.q_hold_deg, self.fsm.grip_hold_pct)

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
                try:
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
                                f"SIM WRIST [{out.mode.value}] | dist={out.dist_est_mm:.1f}mm | t={out.balance_s:.1f}s",
                                banner_above=True,
                                anchor=self._blade_anchor,
                            )
                        )
                        if wrist_bgr is not None
                        else None
                    )

                    # Render 3D view before recorder push on even ticks (or first RL frame) so SIM logs all 3 angles!
                    arm_bgr = world.render_3d_bgr() if (tick % 2 == 0 or (out.mode == HarnessMode.RL_ACTIVE and getattr(self, "_sim_last_side_bgr", None) is None)) else None
                    if arm_bgr is not None:
                        self._sim_last_side_bgr = arm_bgr
                    if top_bgr is not None:
                        self._sim_last_top_bgr = top_bgr

                    # Recorder hooks (include live_blade_fk metadata & per-tick 3-angle video for rollout forensics)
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
                                "cameras_attached": ["wrist", "top", "side"],
                            },
                        )
                    if out.mode == HarnessMode.RL_ACTIVE:
                        sim_top_rec = top_bgr if top_bgr is not None else getattr(self, "_sim_last_top_bgr", None)
                        sim_side_rec = arm_bgr if arm_bgr is not None else getattr(self, "_sim_last_side_bgr", None)
                        self.recorder.push_tick(
                            {
                                "t_s": out.balance_s,
                                "q_deg": q_meas_deg.copy(),
                                "qd_deg_s": qd_meas_deg.copy(),
                                "q_target_deg": q_cmd_now_deg.copy(),
                                "action_rl": out.action_rl.copy(),
                                "ball_obs": out.ball_obs_4d.copy(),
                                "ball_visible": int(bool(vis_ok)),
                                "dist_mm": out.dist_est_mm,
                                "cam_seq": int(tick + 1),
                                "is_fresh_frame": 1,
                                "blade_scale_ratio": float(getattr(det, "blade_scale_ratio", 0.0)),
                                "blade_top_clipped": int(bool(getattr(det, "blade_top_clipped", False))),
                                "blade_y_min_px": float(getattr(det, "blade_y_min_px", 0.0)),
                                "blade_center_px": np.asarray(det.blade_center_px, dtype=np.float32),
                                "ball_3d_pos_m": np.asarray(stereo_res.pos_blade_m, dtype=np.float32),
                                "ball_3d_vel_mps": np.asarray(stereo_res.vel_blade_mps, dtype=np.float32),
                                "voltage_v": volt_6.copy(),
                                "current_ma": cur_6.copy(),
                                "load_pct": load_6.copy(),
                                "temp_c": temp_6.copy(),
                                "blade_fk": _blade_fk_vec(live_fk_now),
                            },
                            wrist_bgr=wrist_hud,
                            top_bgr=sim_top_rec,
                            side_bgr=sim_side_rec,
                            copy_frames=False,
                        )
                    if out.run_ended is not None:
                        self.recorder.end_run(out.run_ended)

                    # Encode crisp HD MJPEG frames (15 Hz: 640x480 wrist Q90 + 960x720 4xMSAA 3D Twin Q92 + Top/Side Obs Q80)
                    if tick % 2 == 0 and arm_bgr is not None:
                        top_ov = (
                            self.top_detector.draw_overlay(
                                top_bgr,
                                top_res,
                                bridging_blind=bool(getattr(self.juggle_supervisor, "_top_bridge_active", False)),
                            )
                            if (top_bgr is not None and self.cfg.rl_task_mode == "juggle" and self.cfg.juggle_sensor_mode == "wrist_top_fusion")
                            else top_bgr
                        )
                        j_w = _encode_jpg(wrist_clean, 90) if wrist_clean is not None else b""
                        j_m = _encode_jpg(arm_bgr, 92)
                        j_t = _encode_jpg(top_ov, 80) if top_ov is not None else b""
                        with self._jpg_lock:
                            if j_w:
                                self._jpg_wrist = j_w
                            self._jpg_mujoco = j_m
                            self._jpg_side = j_m
                            if j_t:
                                self._jpg_top = j_t
                except Exception as io_exc:
                    self._latch_fault_hold(
                        "RUNTIME_EXCEPTION",
                        "画面渲染或录屏异常 · 已原地定住",
                        f"仿真画面/录屏异常 ({type(io_exc).__name__}: {io_exc})，机械臂已安全原地定住。",
                        q_hold_deg=q_cmd_prev_deg,
                        grip_hold_pct=grip_meas_pct,
                        now_s=t0,
                        wall_s=wall_s,
                        can_return_to_rest=True,
                    )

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
                prev_rl_sub_sim = self._rl_substate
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
                    blade_found=bool(last_blade_found),
                    wrist_cam_ok=True,
                    min_v=float(np.min(volt_6)),
                    max_t=float(np.max(temp_6)),
                    dragging_3d=bool(world.ball_dragging),
                )
                # Refresh capabilities immediately if workflow supervisor just changed mode or RL substate
                if self.fsm.mode != out.mode or self._rl_substate != prev_rl_sub_sim:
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

                hold_ball_alert_sim = self._update_hold_ball_alert(
                    dt,
                    ball_visible=bool(vis_ok),
                    dragging_3d=bool(world.ball_dragging),
                )
                arm_block_reason_sim = self._compute_arm_block_reason(
                    out,
                    vis_ok=bool(vis_ok and not world.ball_dragging),
                    blade_found=bool(last_blade_found),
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
                            "juggle_policy_available": self._is_juggle_policy_available(),
                            "juggle_tape_confirmed": self._juggle_tape_confirmed,
                            "juggle_status": self.juggle_supervisor.status_dict(),
                            "hold_ball_alert": hold_ball_alert_sim,
                            "hold_ball_visible_s": round(float(self._hold_ball_visible_s), 2),
                            "arm_block_reason": arm_block_reason_sim,
                            "blade_scale_ratio": round(float(getattr(det, "blade_scale_ratio", 0.0)), 2),
                            "blade_top_clipped": bool(getattr(det, "blade_top_clipped", False)),
                            "blade_y_min_px": round(float(getattr(det, "blade_y_min_px", 0.0)), 1),
                            "blade_center_px": [round(float(det.blade_center_px[0]), 1), round(float(det.blade_center_px[1]), 1)],
                            "blade_center_y_px": round(float(det.blade_center_px[1]) if det.blade_found else 240.0, 1),
                            "servo_registers": dict(self._servo_registers_summary),
                            "camera_readback": dict(self._camera_readback),
                            "auto_level_ball_roll": dict(self._ball_roll_status),
                            "side_vision": self.side_detector.status_dict(side_res),
                            "stereo_3d": self.stereo_3d.status_dict(stereo_res),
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
                            **(lambda _lt: {
                                "can_level_trim": _lt[0],
                                "level_trim_visible": _lt[1],
                                "level_trim_envelope": _lt[2],
                            })(self._compute_level_trim_state(q_meas_deg, torque_on=bool(out.torque_enabled))),
                            "juggle_sensor_mode": str(self.cfg.juggle_sensor_mode),
                            "balance_policies": [{"key": x["key"], "label": x["label"]} for x in self._balance_catalog],
                            "active_balance_policy": self._active_balance_key,
                            "balance_controller_mode": str(self.fsm.balance_controller_mode),
                            "arm_consec_target": int(self.fsm.effective_arm_consec_target()),
                            "grip_scale_warning": "",
                            "juggle_policies": [{"key": x["key"], "label": x["label"], "arch": x["arch"], "obs_dim": x["obs_dim"]} for x in self._juggle_catalog],
                            "active_juggle_policy": self._active_juggle_key,
                            "top_cam_available": True,
                            "side_cam_available": True,
                            "obs_cams": {
                                "top": {"available": True, "age_ms": 0.0},
                                "side": {"available": True, "age_ms": 0.0},
                            },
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
                            "blade_visible": bool(last_blade_found),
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
                            "fault_alert": dict(self._fault_alert),
                            "gripper_voltage_warn": self._gripper_voltage_warn,
                            "vision_diag": self._last_vision_diag,
                            "hw_health": {
                                "hw_fault": False,
                                "fault_msg": "",
                                "follower_ok": True,
                                "wrist_cam_ok": True,
                                "wrist_cam_age_ms": 0.0,
                                "top_cam_ok": True,
                                "side_cam_ok": True,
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


@dataclass
class _RealVisionPacket:
    """Atomic 30 Hz wrist-only perception snapshot published by RealVisionLoop for RealMotorLoop."""

    det: DetectionResult = field(
        default_factory=lambda: DetectionResult(False, (0, 0), (0, 0), 0, 0, False, False, (0, 0), 0, (0, 0), 0)
    )
    p_est: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    vis_ok: bool = False
    blade_found: bool = False
    blade_visible_consec: int = 0
    wrist_cam_ok: bool = True
    wrist_age_ms: float = 0.0
    wrist_raw: np.ndarray | None = None
    p_ball: float = 0.0
    p_blade: float = 0.0
    raw_uv_mm: tuple[float, float] = (0.0, 0.0)
    cam_ts: float = 0.0
    infer_ms: float = 0.0
    blade_scale_ratio: float = 0.0
    blade_top_clipped: bool = False
    blade_y_min_px: float = 0.0
    blade_center_px: tuple[float, float] = (320.0, 240.0)
    vision_ms: float = 0.0
    cam_seq: int = 0
    is_fresh_frame: bool = True
    seq: int = 0
    err_seq: int = 0
    err_msg: str = ""
    ts: float = 0.0


@dataclass
class _RealHudPacket:
    """Off-critical-path wrist HUD/diagnostics snapshot published by RealHudRenderLoop."""

    wrist_clean: np.ndarray | None = None
    wrist_hud: np.ndarray | None = None
    vision_diag: dict[str, Any] = field(default_factory=empty_vision_diag)
    det_diag: DetectionResult | None = None
    blade_scale_ratio: float = 0.0
    blade_top_clipped: bool = False
    blade_y_min_px: float = 0.0
    blade_center_px: tuple[float, float] = (320.0, 240.0)
    seq: int = 0


@dataclass
class _RealObsPacket:
    """Off-critical-path desktop observation camera snapshot (top + side) published by RealObsCamLoop."""

    top_cam_ok: bool = False
    top_age_ms: float = 0.0
    side_cam_ok: bool = False
    side_age_ms: float = 0.0
    top_res: TopVisionResult = field(default_factory=TopVisionResult)
    side_res: SideVisionResult = field(default_factory=SideVisionResult)
    stereo_res: Stereo3DResult = field(default_factory=Stereo3DResult)


class RealHarnessBackend(BaseHarnessController):
    """Real 5 V SO-101 Hardware Backend: decoupled 60 Hz TELEOP / 30 Hz RL motor bus + 30 Hz Wrist Vision + off-path HUD/Obs/Twin."""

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
            GripperGuardConfig(
                handle_min_open_pct=float(cfg.real_grip_hold_min_pct),
                handle_max_open_pct=float(cfg.real_grip_hold_max_pct),
            ),
        )
        self._follower_factory = follower_factory
        self._leader_factory = leader_factory
        self._cams_factory = cams_factory
        self._enable_twin = bool(enable_twin)
        default_bench_p = (REPO_ROOT / "runs_local" / "bench_level_calib.json").resolve()
        if self._follower_factory is not None and Path(cfg.bench_calib_path).resolve() == default_bench_p:
            # Isolate mock-follower tests from the live workstation's saved runs_local/bench_level_calib.json
            self._bench_calib = {}
            self._bench_calib_loaded = False
            self._vision_zero_offset_mm[:] = 0.0
            self.leveler.set_tool_calibration(0.0, 0.0)
            with self._state_lock:
                self._snapshot["bench_calib_loaded"] = False
                self._snapshot["bench_calib"] = {}
                self._snapshot["vision_zero_offset_mm"] = [0.0, 0.0]
        self._ctrl_thread: threading.Thread | None = None
        self._vision_thread: threading.Thread | None = None
        self._hud_thread: threading.Thread | None = None
        self._obs_thread: threading.Thread | None = None
        self._twin_thread: threading.Thread | None = None
        self._vision_stop_evt = threading.Event()
        self._vision_lock = threading.Lock()
        self._vision_pkt = _RealVisionPacket()
        self._hud_lock = threading.Lock()
        self._hud_cond = threading.Condition(self._hud_lock)
        self._hud_pkt = _RealHudPacket()
        self._obs_lock = threading.Lock()
        self._obs_pkt = _RealObsPacket()
        self._vision_hint_lock = threading.Lock()
        self._vision_hint: dict[str, Any] = {
            "mode": HarnessMode.IDLE.value,
            "dry_run": bool(cfg.dry_run),
            "paddle_grasped": False,
            "retract_active": False,
            "in_sag_cal": False,
            "dist_est_mm": 0.0,
            "balance_s": 0.0,
            "bridging_blind": False,
        }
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
        self._vision_stop_evt.clear()
        self._ctrl_thread = threading.Thread(target=self._control_loop, name="RealMotorLoop", daemon=True)
        self._ctrl_thread.start()
        if self._enable_twin:
            self._twin_thread = threading.Thread(target=self._twin_render_loop, name="RealTwinRender", daemon=True)
            self._twin_thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        self._vision_stop_evt.set()
        with self._hud_cond:
            self._hud_cond.notify_all()
        if self._ctrl_thread is not None:
            self._ctrl_thread.join(timeout=4.0)
        if self._vision_thread is not None:
            self._vision_thread.join(timeout=2.0)
        if self._hud_thread is not None:
            self._hud_thread.join(timeout=2.0)
        if self._obs_thread is not None:
            self._obs_thread.join(timeout=2.0)
        if self._twin_thread is not None:
            self._twin_thread.join(timeout=3.0)
        self.recorder.close()

    def _vision_render_loop(self, cams: dict[str, Any], cam_lost_jpg: bytes) -> None:
        """STRICT 30.0 Hz WRIST-ONLY perception critical path (ZERO top/side cam, ZERO HUD, ZERO JPEG, ZERO HSV in CNN modes).

        Stage 0 invariants:
          1. Tracks true `_CamGrabber` frame counter `cam_seq`; when `wait_next_frame` times out without a new frame
             (`new_cam_seq == last_cam_seq`), NEVER re-runs CNN and NEVER increments `_RealVisionPacket.seq`!
          2. In `cnn_v3` / `cnn_v4` modes, NEVER runs `detect_white_ball_on_blade()` on `RealVisionLoop` — contour
             & optical-clip diagnostics (`blade_y_min_px`, `blade_top_clipped`, `blade_center_px`, `blade_scale_ratio`)
             are computed strictly off-path in `RealHudRender`.
        """
        vis_tick = 0
        blade_consec = 0
        err_seq = 0
        last_cam_seq = 0
        empty_det = DetectionResult(False, (0, 0), (0, 0), 0, 0, False, False, (0, 0), 0, (0, 0), 0)
        last_blade_scale = 0.0
        last_top_clipped = False
        last_y_min_px = 0.0
        last_center_px: tuple[float, float] = (320.0, 240.0)

        while not (self._stop_evt.is_set() or self._vision_stop_evt.is_set()):
            with self._vision_hint_lock:
                hint = dict(self._vision_hint)
            mode_val = str(hint.get("mode", HarnessMode.IDLE.value))
            in_teleop = mode_val == HarnessMode.TELEOP.value
            in_rl_active = mode_val == HarnessMode.RL_ACTIVE.value
            in_rl_armed = mode_val == HarnessMode.RL_ARMED.value
            paddle_grasped = bool(hint.get("paddle_grasped", False))

            dt_vis_target = (1.0 / 15.0) if in_teleop else (1.0 / max(1.0, float(self.cfg.fps)))
            used_event_wait = False
            wrist_bgr = None
            wrist_cam_ts = 0.0
            wrist_cam_ok = False
            wrist_age_ms = 0.0
            w_age_s = 0.0
            new_cam_seq = last_cam_seq
            det = empty_det
            p_est = np.zeros(2, dtype=np.float64)
            vis_ok = False
            blade_found = False
            p_ball_val = 0.0
            p_blade_val = 0.0
            raw_uv_val = (0.0, 0.0)
            infer_ms = 0.0
            err_msg = ""

            # Event-driven wake on fresh USB frame in RL_ARMED/RL_ACTIVE (eliminates blind sleep phase drift)
            w_cam = cams["wrist"]
            if (in_rl_armed or in_rl_active) and hasattr(w_cam, "wait_next_frame"):
                try:
                    wrist_bgr, wrist_cam_ts, w_age_s, wrist_cam_ok, new_cam_seq = w_cam.wait_next_frame(
                        last_cam_seq, timeout_s=dt_vis_target, stale_timeout_s=0.55
                    )
                    used_event_wait = True
                except Exception:
                    wrist_bgr, wrist_cam_ts, w_age_s, wrist_cam_ok, new_cam_seq = None, 0.0, 1.0, False, last_cam_seq
            vt0 = time.perf_counter()

            try:
                if not used_event_wait:
                    wrist_bgr, wrist_cam_ts, w_age_s, wrist_cam_ok, new_cam_seq = _cam_read_ref_with_seq(
                        w_cam, last_cam_seq, stale_timeout_s=0.55
                    )
                wrist_cam_ok = bool(wrist_cam_ok)
                wrist_age_ms = round(float(w_age_s * 1000.0), 1)
                is_fresh_cam = bool(
                    wrist_cam_ok
                    and (wrist_bgr is not None)
                    and int(new_cam_seq) > 0
                    and int(new_cam_seq) != int(last_cam_seq)
                )

                # Timeout / duplicate camera frame: NEVER re-run CNN and NEVER increment _RealVisionPacket.seq!
                if wrist_cam_ok and (wrist_bgr is not None) and (not is_fresh_cam) and vis_tick >= 1:
                    with self._vision_lock:
                        prev_vp = self._vision_pkt
                        self._vision_pkt = _RealVisionPacket(
                            det=prev_vp.det,
                            p_est=prev_vp.p_est,
                            vis_ok=prev_vp.vis_ok,
                            blade_found=prev_vp.blade_found,
                            blade_visible_consec=prev_vp.blade_visible_consec,
                            wrist_cam_ok=wrist_cam_ok,
                            wrist_age_ms=wrist_age_ms,
                            wrist_raw=prev_vp.wrist_raw,
                            p_ball=prev_vp.p_ball,
                            p_blade=prev_vp.p_blade,
                            raw_uv_mm=prev_vp.raw_uv_mm,
                            cam_ts=prev_vp.cam_ts,
                            infer_ms=0.0,
                            blade_scale_ratio=prev_vp.blade_scale_ratio,
                            blade_top_clipped=prev_vp.blade_top_clipped,
                            blade_y_min_px=prev_vp.blade_y_min_px,
                            blade_center_px=prev_vp.blade_center_px,
                            vision_ms=round((time.perf_counter() - vt0) * 1000.0, 2),
                            cam_seq=int(new_cam_seq),
                            is_fresh_frame=False,
                            seq=int(vis_tick),
                            err_seq=err_seq,
                            err_msg="",
                            ts=time.perf_counter(),
                        )
                    if not used_event_wait:
                        time.sleep(min(0.005, max(0.001, dt_vis_target * 0.25)))
                    continue

                if in_teleop or (not paddle_grasped):
                    self._clear_blade_anchor()

                if wrist_cam_ok and wrist_bgr is not None:
                    last_cam_seq = int(new_cam_seq)
                    use_cnn = (
                        (self.cfg.mapper_type == "cnn_v4" and self.cnn_v4_runner is not None)
                        or (self.cfg.mapper_type == "cnn_v3" and self.cnn_v3_runner is not None)
                    )
                    if use_cnn:
                        # ZERO HSV on RealVisionLoop critical path! Pull contour/clip metrics from off-path RealHudRender.
                        with self._hud_lock:
                            hp_diag = self._hud_pkt
                        det = hp_diag.det_diag if hp_diag.det_diag is not None else empty_det
                        p_est, vis_ok = self._predict_ball(empty_det, bgr=wrist_bgr)
                        cnn_pred = self._last_cnn_pred
                        cnn_blade_ok = bool(cnn_pred is not None and cnn_pred.blade_found)
                        if cnn_pred is not None:
                            p_ball_val = float(cnn_pred.p_ball)
                            p_blade_val = float(cnn_pred.p_blade)
                        if hp_diag.det_diag is not None and hp_diag.det_diag.blade_found:
                            last_blade_scale = float(hp_diag.blade_scale_ratio)
                            last_top_clipped = bool(hp_diag.blade_top_clipped)
                            last_y_min_px = float(hp_diag.blade_y_min_px)
                            last_center_px = hp_diag.blade_center_px
                        elif cnn_pred is not None and hasattr(cnn_pred, "blade_scale_ratio") and cnn_blade_ok:
                            last_blade_scale = float(getattr(cnn_pred, "blade_scale_ratio", 0.0))
                            last_top_clipped = bool(getattr(cnn_pred, "blade_top_clipped", False))
                            last_y_min_px = float(getattr(cnn_pred, "est_blade_y_min_px", 48.0))
                            bc_n = getattr(cnn_pred, "blade_center_norm", (0.0, 0.0))
                            h_px, w_px = wrist_bgr.shape[:2]
                            last_center_px = (0.5 * (float(bc_n[0]) + 1.0) * w_px, 0.5 * (float(bc_n[1]) + 1.0) * h_px)
                        blade_found = bool(cnn_blade_ok or (hp_diag.det_diag is not None and hp_diag.det_diag.blade_found))
                    else:
                        det = detect_white_ball_on_blade(wrist_bgr, anchor=self._blade_anchor)
                        if det.blade_found:
                            last_blade_scale = float(getattr(det, "blade_scale_ratio", 0.0)) or (
                                float(det.blade_axes_px[0]) / 180.0 if float(det.blade_axes_px[0]) > 1.0 else 0.0
                            )
                            last_top_clipped = bool(getattr(det, "blade_top_clipped", False))
                            last_y_min_px = float(getattr(det, "blade_y_min_px", 0.0))
                            last_center_px = (float(det.blade_center_px[0]), float(det.blade_center_px[1]))
                        p_est, vis_ok = self._predict_ball(det, bgr=wrist_bgr)
                        p_ball_val = float(det.ball_score) if det.ball_found else 0.0
                        p_blade_val = 1.0 if det.blade_found else 0.0
                        blade_found = bool(det.blade_found)

                    raw_uv_val = (
                        round(float(self._last_raw_ball_uv_mm[0]), 2),
                        round(float(self._last_raw_ball_uv_mm[1]), 2),
                    )
                    blade_consec = (blade_consec + 1) if blade_found else 0
                    vis_tick += 1
                else:
                    self._clear_blade_anchor()
                    det = empty_det
                    last_blade_scale = 0.0
                    last_top_clipped = False
                    last_y_min_px = 0.0
                    last_center_px = (320.0, 240.0)
                    p_est = np.zeros(2, dtype=np.float64)
                    vis_ok = False
                    blade_found = False
                    blade_consec = 0
                    if vis_tick == 0:
                        vis_tick = 1
                    if w_age_s > 0.55:
                        with self._jpg_lock:
                            self._jpg_wrist = cam_lost_jpg

                infer_ms = (time.perf_counter() - vt0) * 1000.0
            except Exception as vis_exc:
                det = empty_det
                p_est = np.zeros(2, dtype=np.float64)
                vis_ok = False
                blade_found = False
                blade_consec = 0
                err_seq += 1
                err_msg = f"{type(vis_exc).__name__}: {vis_exc}"
                vis_tick += 1

            vis_ms = (time.perf_counter() - vt0) * 1000.0
            with self._vision_lock:
                self._vision_pkt = _RealVisionPacket(
                    det=det,
                    p_est=p_est,
                    vis_ok=vis_ok,
                    blade_found=blade_found,
                    blade_visible_consec=blade_consec,
                    wrist_cam_ok=wrist_cam_ok,
                    wrist_age_ms=wrist_age_ms,
                    wrist_raw=wrist_bgr,
                    p_ball=round(p_ball_val, 3),
                    p_blade=round(p_blade_val, 3),
                    raw_uv_mm=raw_uv_val,
                    cam_ts=float(wrist_cam_ts),
                    infer_ms=round(infer_ms, 2),
                    blade_scale_ratio=round(last_blade_scale, 2),
                    blade_top_clipped=bool(last_top_clipped),
                    blade_y_min_px=round(float(last_y_min_px), 1),
                    blade_center_px=(round(float(last_center_px[0]), 1), round(float(last_center_px[1]), 1)),
                    vision_ms=round(vis_ms, 2),
                    cam_seq=int(last_cam_seq),
                    is_fresh_frame=bool(wrist_cam_ok and wrist_bgr is not None),
                    seq=vis_tick,
                    err_seq=err_seq,
                    err_msg=err_msg,
                    ts=time.perf_counter(),
                )
            with self._hud_cond:
                self._hud_cond.notify_all()

            if not used_event_wait:
                rem = dt_vis_target - (time.perf_counter() - vt0)
                if rem > 0:
                    time.sleep(rem)

    def _hud_render_loop(self, cam_lost_jpg: bytes) -> None:
        """Off-critical-path wrist contour/optical-clip diagnostics, blade anchor refresh, HUD overlay & 15 Hz wrist JPEG."""
        last_seq = -1
        last_diag: dict[str, Any] = empty_vision_diag()
        last_det_diag: DetectionResult | None = None
        last_hud_scale = 0.0
        last_hud_clipped = False
        last_hud_ymin = 0.0
        last_hud_center: tuple[float, float] = (320.0, 240.0)
        while not (self._stop_evt.is_set() or self._vision_stop_evt.is_set()):
            with self._hud_cond:
                with self._vision_lock:
                    cur_seq = self._vision_pkt.seq
                if cur_seq == last_seq and not (self._stop_evt.is_set() or self._vision_stop_evt.is_set()):
                    self._hud_cond.wait(timeout=0.08)
            if self._stop_evt.is_set() or self._vision_stop_evt.is_set():
                break
            with self._vision_lock:
                vp = self._vision_pkt
            if vp.seq == last_seq:
                continue
            last_seq = vp.seq

            with self._vision_hint_lock:
                hint = dict(self._vision_hint)
            mode_val = str(hint.get("mode", HarnessMode.IDLE.value))
            in_teleop = mode_val == HarnessMode.TELEOP.value
            in_rl_active = mode_val == HarnessMode.RL_ACTIVE.value
            paddle_grasped = bool(hint.get("paddle_grasped", False))
            retract_active = bool(hint.get("retract_active", False))
            in_sag_cal = bool(hint.get("in_sag_cal", False))
            dry_run = bool(hint.get("dry_run", self.cfg.dry_run))
            dist_est_mm = float(hint.get("dist_est_mm", 0.0))
            balance_s = float(hint.get("balance_s", 0.0))

            wrist_bgr = vp.wrist_raw
            wrist_clean: np.ndarray | None = None
            wrist_hud: np.ndarray | None = None
            det_use = vp.det
            try:
                if vp.wrist_cam_ok and wrist_bgr is not None:
                    use_cnn = self.cfg.mapper_type in ("cnn_v3", "cnn_v4")
                    if use_cnn and ((not in_rl_active) or (vp.seq % 2 == 0) or last_det_diag is None):
                        det_use = detect_white_ball_on_blade(wrist_bgr, anchor=self._blade_anchor)
                        last_det_diag = det_use
                    elif use_cnn and last_det_diag is not None:
                        det_use = last_det_diag
                    else:
                        last_det_diag = det_use

                    if det_use.blade_found:
                        last_hud_scale = float(getattr(det_use, "blade_scale_ratio", 0.0)) or (
                            float(det_use.blade_axes_px[0]) / 180.0 if float(det_use.blade_axes_px[0]) > 1.0 else 0.0
                        )
                        last_hud_clipped = bool(getattr(det_use, "blade_top_clipped", False))
                        last_hud_ymin = float(getattr(det_use, "blade_y_min_px", 0.0))
                        last_hud_center = (float(det_use.blade_center_px[0]), float(det_use.blade_center_px[1]))
                    else:
                        last_hud_scale = 0.0
                        last_hud_clipped = False
                        last_hud_ymin = 0.0

                    if vp.seq % 2 == 0:
                        last_diag = compute_wrist_vision_diag(wrist_bgr, det_use, vp.blade_visible_consec)
                    if paddle_grasped and (not in_rl_active):
                        self._maybe_update_blade_anchor(
                            wrist_bgr,
                            det_use,
                            can_capture=(
                                vp.wrist_cam_ok
                                and (not retract_active)
                                and mode_val in (HarnessMode.HOLD.value, HarnessMode.RL_ARMED.value)
                            ),
                            in_sag_cal=in_sag_cal,
                        )
                elif vp.wrist_age_ms > 550.0:
                    last_diag = empty_vision_diag(f"腕部摄像头断流超时 ({vp.wrist_age_ms:.0f} ms)，请检查 USB 线")
                    with self._jpg_lock:
                        self._jpg_wrist = cam_lost_jpg

                eff_scale = last_hud_scale if last_hud_scale > 0.0 else float(vp.blade_scale_ratio)
                encode_now = in_teleop or (vp.seq % 2 == 0)
                if (encode_now or in_rl_active) and wrist_bgr is not None:
                    wrist_clean = self._draw_manual_guide_overlay(
                        self._draw_cnn_v3_badge(
                            draw_detection_overlay(
                                wrist_bgr, det_use, label="", banner_above=False, anchor=self._blade_anchor
                            )
                        ),
                        blade_scale_ratio=eff_scale,
                    )
                if in_rl_active and wrist_bgr is not None:
                    hud_img = self._draw_cnn_v3_badge(
                        draw_detection_overlay(
                            wrist_bgr,
                            det_use,
                            label="",
                            banner_above=False,
                            anchor=self._blade_anchor,
                        )
                    )
                    if hud_img is not None:
                        hw_w = hud_img.shape[1]
                        hud_txt = f"REAL [{mode_val}{'|DRY' if dry_run else ''}] dist={dist_est_mm:.1f}mm t={balance_s:.1f}s"
                        (tw_h, th_h), _ = cv2.getTextSize(hud_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
                        bx0 = max(10, hw_w - tw_h - 20)
                        cv2.rectangle(hud_img, (bx0, 8), (hw_w - 8, 8 + th_h + 10), (16, 20, 28), -1)
                        cv2.putText(
                            hud_img,
                            hud_txt,
                            (bx0 + 6, 8 + th_h + 4),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.44,
                            (235, 240, 248),
                            1,
                            cv2.LINE_AA,
                        )
                    wrist_hud = hud_img
                if encode_now and wrist_clean is not None:
                    j_w = _encode_jpg(wrist_clean, 80)
                    if j_w:
                        with self._jpg_lock:
                            self._jpg_wrist = j_w
            except Exception:
                pass

            with self._hud_lock:
                self._hud_pkt = _RealHudPacket(
                    wrist_clean=wrist_clean if wrist_clean is not None else self._hud_pkt.wrist_clean,
                    wrist_hud=wrist_hud if in_rl_active else None,
                    vision_diag=last_diag,
                    det_diag=last_det_diag,
                    blade_scale_ratio=round(float(last_hud_scale), 2),
                    blade_top_clipped=bool(last_hud_clipped),
                    blade_y_min_px=round(float(last_hud_ymin), 1),
                    blade_center_px=last_hud_center,
                    seq=vp.seq,
                )

    def _obs_cam_loop(self, cams: dict[str, Any]) -> None:
        """Off-critical-path desktop observation & 3D stereo loop (`top` + `side`) — zero load on wrist RL path."""
        obs_tick = 0
        last_top_res = TopVisionResult()
        last_side_res = SideVisionResult()
        last_stereo_res = Stereo3DResult()
        top_lost_jpg = _placeholder_jpg("Top Camera Offline", "No signal from top camera")
        side_lost_jpg = _placeholder_jpg("Side Desk Camera Offline", "No signal from side camera")

        while not (self._stop_evt.is_set() or self._vision_stop_evt.is_set()):
            ot0 = time.perf_counter()
            need_multicam_30hz = bool(
                self._ball_roll_wizard_active
                or (
                    self.cfg.rl_task_mode == "juggle"
                    and (self.cfg.juggle_sensor_mode == "wrist_top_fusion" or ("top" in cams and "side" in cams))
                )
            )
            dt_obs_target = (1.0 / 30.0) if need_multicam_30hz else (1.0 / 12.0)
            encode_now = (not need_multicam_30hz) or (obs_tick % 3 == 0)

            top_ok = False
            top_age_ms = 0.0
            side_ok = False
            side_age_ms = 0.0
            top_bgr = None
            side_bgr = None

            try:
                if "top" in cams:
                    top_bgr, _, t_age_s, t_ok = _cam_read_ref(cams["top"], stale_timeout_s=0.80)
                    top_ok = bool(t_ok and top_bgr is not None)
                    top_age_ms = round(float(t_age_s * 1000.0), 1)
                if "side" in cams:
                    side_bgr, _, s_age_s, s_ok = _cam_read_ref(cams["side"], stale_timeout_s=0.80)
                    side_ok = bool(s_ok and side_bgr is not None)
                    side_age_ms = round(float(s_age_s * 1000.0), 1)

                with self._vision_lock:
                    vp_now = self._vision_pkt
                with self._vision_hint_lock:
                    hint_now = dict(self._vision_hint)
                with self._q_mirror_lock:
                    q_mir = self._q_mirror_deg.copy()

                run_top_det = top_ok and top_bgr is not None and (need_multicam_30hz or (obs_tick % 3 == 0))
                run_side_det = side_ok and side_bgr is not None and (need_multicam_30hz or (obs_tick % 3 == 0))

                if run_top_det:
                    if hint_now.get("mode") == HarnessMode.RL_ARMED.value and (not vp_now.vis_ok):
                        self.top_detector.capture_empty_background(top_bgr)
                    top_res = self.top_detector.detect(
                        top_bgr,
                        wrist_uv_norm=vp_now.p_est,
                        wrist_visible=bool(vp_now.vis_ok and vp_now.wrist_cam_ok),
                        shoulder_pan_rad=math.radians(float(q_mir[0])),
                        auto_calibrate_blade=True,
                    )
                    last_top_res = top_res
                elif not top_ok:
                    top_res = TopVisionResult()
                    last_top_res = top_res
                else:
                    top_res = last_top_res

                if run_side_det:
                    if hint_now.get("mode") == HarnessMode.RL_ARMED.value and (not vp_now.vis_ok):
                        self.side_detector.capture_empty_background(side_bgr)
                    side_res = self.side_detector.detect(side_bgr)
                    last_side_res = side_res
                elif not side_ok:
                    side_res = SideVisionResult()
                    last_side_res = side_res
                else:
                    side_res = last_side_res

                if (run_top_det or run_side_det) and self.stereo_3d.calibrated and (top_ok and side_ok):
                    stereo_res = self.stereo_3d.update(
                        top_uv_px=(top_res.ball_center_px if top_res.ball_found else None),
                        side_uv_px=(side_res.ball_center_px if side_res.ball_found else None),
                        dt_s=dt_obs_target,
                        use_kalman=(not self._ball_roll_wizard_active),
                    )
                    last_stereo_res = stereo_res
                elif not (top_ok and side_ok):
                    stereo_res = Stereo3DResult()
                    last_stereo_res = stereo_res
                else:
                    stereo_res = last_stereo_res

                bridging = bool(hint_now.get("bridging_blind", False))
                if encode_now:
                    j_t = None
                    j_s = None
                    if top_ok and top_bgr is not None:
                        top_frame_for_jpg = (
                            self.top_detector.draw_overlay(top_bgr, top_res, bridging_blind=bridging)
                            if need_multicam_30hz
                            else top_bgr
                        )
                        j_t = _encode_jpg(top_frame_for_jpg, 76)
                    elif "top" in cams and top_age_ms > 800.0:
                        j_t = top_lost_jpg
                    if side_ok and side_bgr is not None:
                        side_frame_for_jpg = (
                            self.side_detector.draw_overlay(side_bgr, side_res)
                            if need_multicam_30hz
                            else side_bgr
                        )
                        j_s = _encode_jpg(side_frame_for_jpg, 76)
                    elif "side" in cams and side_age_ms > 800.0:
                        j_s = side_lost_jpg
                    if j_t or j_s:
                        with self._jpg_lock:
                            if j_t:
                                self._jpg_top = j_t
                            if j_s:
                                self._jpg_side = j_s
            except Exception:
                pass

            with self._obs_lock:
                self._obs_pkt = _RealObsPacket(
                    top_cam_ok=top_ok,
                    top_age_ms=top_age_ms,
                    side_cam_ok=side_ok,
                    side_age_ms=side_age_ms,
                    top_res=last_top_res,
                    side_res=last_side_res,
                    stereo_res=last_stereo_res,
                )
            obs_tick += 1
            rem = dt_obs_target - (time.perf_counter() - ot0)
            if rem > 0:
                time.sleep(rem)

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
        prev_scservo_latency_timer: float | None = None
        scservo_port_mod: Any = None

        def _release_leader_lock() -> None:
            nonlocal leader_lock
            if leader_lock is not None:
                leader_lock.release()
                leader_lock = None

        try:
            # Lower scservo_sdk legacy FTDI 16 ms latency timer on real Linux cdc_acm buses so a single dropped
            # status packet stalls for ~12 ms instead of 34 ms of 100%-CPU GIL spinning.
            if self._follower_factory is None:
                try:
                    from scservo_sdk import port_handler as _sc_ph

                    prev_scservo_latency_timer = getattr(_sc_ph, "LATENCY_TIMER", None)
                    if prev_scservo_latency_timer is not None:
                        _sc_ph.LATENCY_TIMER = float(
                            np.clip(float(self.cfg.real_bus_latency_timer_ms), 3.0, 16.0)
                        )
                        scservo_port_mod = _sc_ph
                except Exception:
                    scservo_port_mod = None

            if self._cams_factory is not None:
                cams = dict(self._cams_factory(self.cfg))
            else:
                cam_path = self.cfg.cameras_json or auto_discover_cameras_json()
                cam_specs, _ = load_camera_specs(cam_path)
                for cname in ("wrist", "top", "side"):
                    if cname in cam_specs and cam_specs[cname].get("index_or_path") is not None:
                        try:
                            cams[cname] = _CamGrabber(cam_specs[cname])
                        except Exception as exc:
                            if cname == "wrist":
                                raise RuntimeError(f"无法打开腕部摄像头 (wrist): {exc}") from exc
            if "wrist" not in cams:
                raise RuntimeError("真机模式需要有效的腕部摄像头 (wrist)，请检查 cameras.json。")
            self._camera_readback = {
                cname: (cobj.camera_readback_dict() if hasattr(cobj, "camera_readback_dict") else {})
                for cname, cobj in cams.items()
            }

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
            qd_ema_deg = np.zeros(5, dtype=np.float64)
            prev_loop_mode = self.fsm.mode
            grip_init_pct = float(f_pos["gripper"])
            q_cmd_prev_deg = q_prev_deg.copy()
            grip_cmd_prev_pct = grip_init_pct

            # Seed real voltage & temperature telemetry BEFORE energizing motors (no fake 5.0V/30C defaults!)
            last_v = np.full(6, 5.0, dtype=np.float64)
            last_temp = np.full(6, 30.0, dtype=np.float64)
            try:
                vt0 = bus_sync_read_with_retry(follower.bus, "Present_Voltage", normalize=False, num_retry=2)
                if all(m in vt0 for m in ALL_JOINTS):
                    v0 = np.array([float(vt0[m]) * 0.1 for m in ALL_JOINTS], dtype=np.float64)
                    if float(np.max(v0)) > 0.5:
                        last_v = v0
            except Exception:
                pass
            volt_hist: deque[np.ndarray] = deque([last_v.copy()], maxlen=3)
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

            def _active_servo_reg_kwargs() -> dict[str, Any]:
                """Stage 0 unified servo register profile: lock P=32, D=32, Acc=254 across all 5 arm joints in all modes."""
                kp_u = int(self.cfg.arm_kp)
                kd_u = int(self.cfg.arm_kd)
                return {
                    "arm_kp": kp_u,
                    "arm_kd": kd_u,
                    "wrist_kp": kp_u,
                    "wrist_kd": kd_u,
                    "arm_acc": 254,
                    "wrist_acc": 254,
                }

            def _refresh_servo_register_summary() -> dict[str, Any]:
                try:
                    self._servo_registers_summary = read_follower_register_summary(
                        follower.bus, ALL_JOINTS, num_retry=2
                    )
                except Exception:
                    pass
                return self._servo_registers_summary

            if not self.cfg.dry_run:
                reg_kw = _active_servo_reg_kwargs()
                configure_safe_follower_registers(
                    follower.bus,
                    arm_kp=reg_kw["arm_kp"],
                    arm_kd=reg_kw["arm_kd"],
                    wrist_kp=reg_kw["wrist_kp"],
                    wrist_kd=reg_kw["wrist_kd"],
                    arm_acc=reg_kw["arm_acc"],
                    wrist_acc=reg_kw["wrist_acc"],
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
                _refresh_servo_register_summary()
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
                _refresh_servo_register_summary()
                self._torque_hw_off_evt.set()
                self.fsm._last_event = "真机只读体检模式 (Dry-Run)：零力矩写入，仅读取姿态与双摄画面。"

            last_load_6 = np.zeros(6, dtype=np.float64)
            last_cur_6 = np.zeros(6, dtype=np.float64)
            last_grip_pct = grip_init_pct
            last_leader_deg: np.ndarray | None = None
            last_leader_grip: float | None = None
            last_blade_found = False
            last_wrist_cam_ok = True
            last_wrist_age_ms = 0.0
            last_top_cam_ok = "top" in cams
            last_top_age_ms = 0.0
            last_side_cam_ok = "side" in cams
            last_side_age_ms = 0.0
            last_handled_vis_err_seq = 0
            follower_read_consec_err = 0
            follower_write_consec_err = 0
            torque_off_consec_err = 0
            leader_consec_err = 0
            bus_err_total = 0
            telem_err_total = 0
            cam_lost_jpg = _placeholder_jpg("WRIST CAM LOST", "USB camera stalled or unplugged")

            # Launch dedicated decoupled threads:
            #   1. RealVisionLoop  (30.0 Hz strict wrist-only CNN/HSV hot path)
            #   2. RealHudRender   (off-path wrist diagnostics, anchor, HUD overlay & 15 Hz JPEG)
            #   3. RealObsCamLoop  (off-path 10-12 Hz desktop top+side preview JPEGs & health)
            self._vision_stop_evt.clear()
            with self._vision_lock:
                self._vision_pkt = _RealVisionPacket(wrist_cam_ok=True)
            with self._hud_lock:
                self._hud_pkt = _RealHudPacket()
            with self._obs_lock:
                self._obs_pkt = _RealObsPacket(
                    top_cam_ok=("top" in cams),
                    side_cam_ok=("side" in cams),
                )
            with self._vision_hint_lock:
                self._vision_hint.update(
                    {
                        "mode": self.fsm.mode.value,
                        "dry_run": bool(self.cfg.dry_run),
                        "paddle_grasped": False,
                        "retract_active": False,
                        "in_sag_cal": False,
                        "dist_est_mm": 0.0,
                        "balance_s": 0.0,
                        "bridging_blind": False,
                    }
                )
            self._vision_thread = threading.Thread(
                target=self._vision_render_loop,
                args=(cams, cam_lost_jpg),
                name="RealVisionLoop",
                daemon=True,
            )
            self._vision_thread.start()
            self._hud_thread = threading.Thread(
                target=self._hud_render_loop,
                args=(cam_lost_jpg,),
                name="RealHudRender",
                daemon=True,
            )
            self._hud_thread.start()
            if ("top" in cams) or ("side" in cams):
                self._obs_thread = threading.Thread(
                    target=self._obs_cam_loop,
                    args=(cams,),
                    name="RealObsCamLoop",
                    daemon=True,
                )
                self._obs_thread.start()
            else:
                self._obs_thread = None
            vis_wait_dl = time.perf_counter() + 0.35
            while time.perf_counter() < vis_wait_dl and not self._stop_evt.is_set():
                with self._vision_lock:
                    if self._vision_pkt.seq >= 1:
                        break
                time.sleep(0.01)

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
                with self._vision_lock:
                    vp_cap = self._vision_pkt
                c = evaluate_capabilities(
                    _make_capability_input(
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
                        min_voltage_v=effective_rail_min_voltage(v_now, self.cfg),
                        max_temp_c=float(np.max(t_now)),
                        workflow_stage=self._workflow_stage,
                        estop_active=self._estop_active,
                        retract_active=self._retract.active,
                        lift_active=self._lift.active,
                        prepare_started=self._prepare_started,
                        rl_policy_enabled=self._rl_policy_enabled,
                        prepare_method=self._prepare_method,
                        rl_task_mode=self.cfg.rl_task_mode,
                        juggle_policy_available=self._is_juggle_policy_available(),
                        juggle_tape_confirmed=self._juggle_tape_confirmed,
                        q_deg=tuple(float(x) for x in q_cur),
                        had_grasped_paddle=self._had_grasped_paddle,
                        rl_substate=self._rl_substate,
                        blade_scale_ratio=float(vp_cap.blade_scale_ratio),
                        blade_top_clipped=bool(vp_cap.blade_top_clipped),
                        blade_center_y_px=float(vp_cap.blade_center_px[1]) if vp_cap.blade_found else 240.0,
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
                        "min_voltage_v": round(effective_rail_min_voltage(last_v, self.cfg), 2),
                        "max_temp_c": round(float(np.max(last_temp)), 1),
                        "fk_frame": "gripper",
                        "blade_fk": None,
                        "gripper_fk": self.leveler.gripper_fk(q_prev_deg),
                        "servo_registers": dict(self._servo_registers_summary),
                        "camera_readback": dict(self._camera_readback),
                        "event_msg": self.fsm._last_event,
                    }
                )
            startup_complete = True
            self.ready_evt.set()

            t_prev = time.perf_counter()
            hz_ema = self.cfg.fps
            serial_ms_ema = 2.0
            tick = 0
            teleop_ticks = 0
            last_slow_log_s = 0.0
            prev_log_mode = self.fsm.mode.value
            prev_log_grip_locked = False
            rl_diag_acts: list[np.ndarray] = []
            rl_diag_track_errs: list[np.ndarray] = []
            rl_diag_vis_ages: list[float] = []
            rl_diag_scales: list[float] = []
            prev_rec_cam_seq: int = -1
            session_log_path = self.cfg.session_dir / "session_events.jsonl"
            try:
                self.cfg.session_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass

            def _log_session_event(kind: str, data: dict[str, Any]) -> None:
                try:
                    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "t_wall": round(time.time(), 3), "kind": kind, **data}
                    with session_log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                except Exception:
                    pass

            _log_session_event(
                "session_start",
                {
                    "mode": self.fsm.mode.value,
                    "dry_run": bool(self.cfg.dry_run),
                    "follower_port": self.cfg.follower_port,
                    "leader_port": self.cfg.leader_port,
                    "grip_init_pct": round(float(grip_init_pct), 2),
                    "fps": float(self.cfg.fps),
                    "teleop_fps": float(self.cfg.teleop_fps),
                    "bus_latency_timer_ms": float(self.cfg.real_bus_latency_timer_ms),
                    "servo_registers": dict(self._servo_registers_summary),
                    "camera_readback": dict(self._camera_readback),
                },
            )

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
                self._fault_seq += 1
                self._fault_alert = {
                    "active": True,
                    "seq": self._fault_seq,
                    "code": "SERIAL_BUS_LOST",
                    "title": "从臂串口通信中断 · 已禁止硬件写入",
                    "detail": f"{reason}。机械臂无法再接收指令，请先单手托稳球拍后再断开/断电检查 USB 线与 5V 供电。",
                    "can_return_to_rest": False,
                    "ts": time.strftime("%H:%M:%S"),
                }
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
                dt_raw = max(1e-3, t0 - t_prev)
                # Clamp control/guard dt so staggered torque-on or bus hiccups never fake a multi-tick stall
                dt = min(0.10, dt_raw)
                t_prev = t0
                hz_ema = 0.85 * hz_ema + 0.15 * min(200.0, 1.0 / dt_raw)
                cur_mode_pre = self.fsm.mode
                in_teleop_now = cur_mode_pre == HarnessMode.TELEOP
                in_rl_now = cur_mode_pre in (HarnessMode.RL_ARMED, HarnessMode.RL_ACTIVE)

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
                        elif cmd == "ack_fault_alert":
                            self._clear_fault_alert()
                            item["res"]["ok"], item["res"]["msg"] = True, "已关闭故障提示（请先单手托稳后再断开检查 USB/供电）。"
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
                                "fault_alert": dict(self._fault_alert),
                                "gripper_voltage_warn": self._gripper_voltage_warn,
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

                # Hard real-time follower Present_Position read (num_retry=1 cuts stall duration while tolerating 1 glitch)
                t_sf0 = time.perf_counter()
                try:
                    f_dict = bus_sync_read_with_retry(follower.bus, "Present_Position", num_retry=1)
                    follower_read_consec_err = 0
                except Exception as exc:
                    follower_read_consec_err += 1
                    bus_err_total += 1
                    flush_bus_buffers(follower.bus)
                    # NEVER starve E-Stop or torque_off commands during a transient bus hiccup!
                    while self._cmd_queue:
                        cmd, item = self._cmd_queue.popleft()
                        pl = item["payload"]
                        if cmd == "ack_fault_alert":
                            self._clear_fault_alert()
                            item["res"]["ok"], item["res"]["msg"] = True, "已确认故障告警（串口重试中）。"
                        elif cmd == "estop":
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
                    if follower_read_consec_err >= 5:
                        _enter_hw_fault(f"从臂 USB 串口通信中断：{format_so101_bus_error(exc)}", t0, wall_s)
                    else:
                        time.sleep(0.005)
                    continue
                serial_f_ms = (time.perf_counter() - t_sf0) * 1000.0

                # Staggered, non-blocking secondary telemetry (num_retry=0 so a glitch NEVER stalls 60 Hz teleop!)
                t_st0 = time.perf_counter()
                load_6 = last_load_6
                cur_6 = last_cur_6
                if in_teleop_now:
                    # 60 Hz TELEOP: at most ONE secondary register per tick, zero 12-read hw_status bursts!
                    slot = tick % 12
                    if slot in (0, 4, 8):  # 15 Hz Present_Load for AdaptiveGripperGuard
                        try:
                            ld_raw = bus_sync_read_with_retry(follower.bus, "Present_Load", normalize=False, num_retry=0)
                            if all(m in ld_raw for m in ALL_JOINTS):
                                load_6 = np.array([decode_present_load_pct(ld_raw[m]) for m in ALL_JOINTS], dtype=np.float64)
                                last_load_6 = load_6
                        except Exception:
                            telem_err_total += 1
                    elif slot == 2:  # 5 Hz Present_Voltage
                        try:
                            vt = bus_sync_read_with_retry(follower.bus, "Present_Voltage", normalize=False, num_retry=0)
                            if all(m in vt for m in ALL_JOINTS):
                                v_sample = np.array([float(vt[m]) * 0.1 for m in ALL_JOINTS], dtype=np.float64)
                                if float(np.max(v_sample)) > 0.5:
                                    volt_hist.append(v_sample)
                                    last_v = np.median(np.stack(list(volt_hist), axis=0), axis=0)
                        except Exception:
                            telem_err_total += 1
                    elif slot == 6:  # 5 Hz Present_Current
                        try:
                            cur_raw = bus_sync_read_with_retry(follower.bus, "Present_Current", normalize=False, num_retry=0)
                            if all(m in cur_raw for m in ALL_JOINTS):
                                cur_6 = np.array([decode_present_current_ma(cur_raw[m]) for m in ALL_JOINTS], dtype=np.float64)
                                last_cur_6 = cur_6
                        except Exception:
                            telem_err_total += 1
                    elif tick % 30 == 10:  # 2 Hz Present_Temperature
                        try:
                            tp = bus_sync_read_with_retry(follower.bus, "Present_Temperature", normalize=False, num_retry=0)
                            if all(m in tp for m in ALL_JOINTS):
                                last_temp = np.array([float(tp[m]) for m in ALL_JOINTS], dtype=np.float64)
                        except Exception:
                            telem_err_total += 1
                else:
                    # 30 Hz IDLE / HOLD / RL_ARMED / RL_ACTIVE: staggered telemetry (5 Hz voltage preserves Option A 0.6s debounce)
                    if tick % 3 == 0:  # 10 Hz Present_Load
                        try:
                            ld_raw = bus_sync_read_with_retry(follower.bus, "Present_Load", normalize=False, num_retry=0)
                            if all(m in ld_raw for m in ALL_JOINTS):
                                load_6 = np.array([decode_present_load_pct(ld_raw[m]) for m in ALL_JOINTS], dtype=np.float64)
                                last_load_6 = load_6
                        except Exception:
                            telem_err_total += 1
                    if (tick % 3 == 1) if in_rl_now else (tick % 6 == 1):  # 10 Hz in RL, 5 Hz in IDLE/HOLD
                        try:
                            cur_raw = bus_sync_read_with_retry(follower.bus, "Present_Current", normalize=False, num_retry=0)
                            if all(m in cur_raw for m in ALL_JOINTS):
                                cur_6 = np.array([decode_present_current_ma(cur_raw[m]) for m in ALL_JOINTS], dtype=np.float64)
                                last_cur_6 = cur_6
                        except Exception:
                            telem_err_total += 1
                    if tick % 6 == 0:  # 5 Hz Present_Voltage (3 polls = 18 ticks = 0.6 s Option A debounce)
                        try:
                            vt = bus_sync_read_with_retry(follower.bus, "Present_Voltage", normalize=False, num_retry=0)
                            if all(m in vt for m in ALL_JOINTS):
                                v_sample = np.array([float(vt[m]) * 0.1 for m in ALL_JOINTS], dtype=np.float64)
                                if float(np.max(v_sample)) > 0.5:
                                    volt_hist.append(v_sample)
                                    last_v = np.median(np.stack(list(volt_hist), axis=0), axis=0)
                        except Exception:
                            telem_err_total += 1
                    elif tick % 15 == 3:  # 2 Hz Present_Temperature
                        try:
                            tp = bus_sync_read_with_retry(follower.bus, "Present_Temperature", normalize=False, num_retry=0)
                            if all(m in tp for m in ALL_JOINTS):
                                last_temp = np.array([float(tp[m]) for m in ALL_JOINTS], dtype=np.float64)
                        except Exception:
                            telem_err_total += 1
                    # Never run 12 single-motor status reads during RL_ACTIVE; refresh every 2 s in IDLE/HOLD only
                    if (not in_rl_now) and (tick % 60 == 15):
                        _refresh_motor_hw_status()
                serial_telem_ms = (time.perf_counter() - t_st0) * 1000.0

                q_meas_deg = np.array([float(f_dict[j]) for j in ARM_JOINTS], dtype=np.float64)
                grip_meas_pct = float(f_dict["gripper"])
                last_grip_pct = grip_meas_pct
                raw_qd_deg = (q_meas_deg - q_prev_deg) / dt
                if self.fsm.mode != prev_loop_mode:
                    qd_ema_deg[:] = 0.0
                    prev_loop_mode = self.fsm.mode
                else:
                    qd_ema_deg = ema_joint_vel(qd_ema_deg, raw_qd_deg, alpha=0.30)
                qd_meas_deg = qd_ema_deg.copy()
                q_prev_deg = q_meas_deg.copy()

                # Leader bus read: 60 Hz every tick in TELEOP, 15 Hz in IDLE/HOLD, skipped during RL_ARMED/RL_ACTIVE!
                t_sl0 = time.perf_counter()
                if leader is None:
                    last_leader_deg = None
                    last_leader_grip = None
                elif in_teleop_now or ((not in_rl_now) and (tick % 2 == 0 or last_leader_deg is None)):
                    try:
                        l_dict = bus_sync_read_with_retry(leader.bus, "Present_Position", num_retry=1)
                        leader_consec_err = 0
                        last_leader_deg = np.array([float(l_dict[j]) for j in ARM_JOINTS], dtype=np.float64)
                        last_leader_grip = float(l_dict["gripper"])
                    except Exception as exc:
                        leader_consec_err += 1
                        bus_err_total += 1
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
                            last_leader_deg = None
                            last_leader_grip = None
                            if self.fsm.mode == HarnessMode.TELEOP:
                                self.fsm.enter_hold(
                                    q_cmd_prev_deg,
                                    min(grip_meas_pct, grip_cmd_prev_pct),
                                    reason="主臂断开 · 自动原地定住 (HOLD)",
                                )
                serial_l_ms = (time.perf_counter() - t_sl0) * 1000.0
                leader_deg = last_leader_deg
                leader_grip = last_leader_grip

                # Consume latest perception result atomically from RealVisionLoop + off-path HUD/Obs (< 0.01 ms!)
                extra_alerts: list[str] = []
                with self._vision_lock:
                    vp = self._vision_pkt
                with self._hud_lock:
                    hp = self._hud_pkt
                with self._obs_lock:
                    op = self._obs_pkt
                det = vp.det
                p_est = vp.p_est
                vis_ok = bool(vp.vis_ok)
                last_blade_found = bool(vp.blade_found)
                self._blade_visible_consec = int(vp.blade_visible_consec)
                wrist_cam_ok = bool(vp.wrist_cam_ok)
                last_wrist_cam_ok = wrist_cam_ok
                last_wrist_age_ms = float(vp.wrist_age_ms)
                last_top_cam_ok = bool(op.top_cam_ok)
                last_top_age_ms = float(op.top_age_ms)
                last_side_cam_ok = bool(op.side_cam_ok)
                last_side_age_ms = float(op.side_age_ms)
                top_res = op.top_res
                side_res = op.side_res
                stereo_res = op.stereo_res
                self._last_top_res = top_res
                self._last_side_res = side_res
                self._last_stereo_res = stereo_res
                self._last_vision_diag = hp.vision_diag
                if vp.err_seq != last_handled_vis_err_seq:
                    last_handled_vis_err_seq = vp.err_seq
                    extra_alerts.append(f"单帧视觉处理异常 ({vp.err_msg[:60]})")
                    self._latch_fault_hold(
                        "RUNTIME_EXCEPTION",
                        "视觉处理异常 · 已原地定住",
                        f"单帧视觉识别发生异常 ({vp.err_msg})，机械臂已立即原地定住（未掉力矩），可点击「回到 REST 位」。",
                        q_hold_deg=q_cmd_prev_deg,
                        grip_hold_pct=min(grip_meas_pct, grip_cmd_prev_pct),
                        now_s=t0,
                        wall_s=wall_s,
                        can_return_to_rest=True,
                    )
                if (not wrist_cam_ok) and last_wrist_age_ms > 550.0:
                    extra_alerts.append(f"腕部摄像头断流超时 ({last_wrist_age_ms:.0f} ms)，已停止视觉追踪")
                    if self.fsm.mode in (HarnessMode.RL_ARMED, HarnessMode.RL_ACTIVE):
                        self._latch_fault_hold(
                            "WRIST_CAM_STALL",
                            "腕部摄像头断流 · 已原地定住",
                            f"腕部摄像头断流超时 ({last_wrist_age_ms:.0f} ms)，已停止 RL 并保持原地定住。请检查 USB 线或点击「回到 REST 位」。",
                            q_hold_deg=q_cmd_prev_deg,
                            grip_hold_pct=min(grip_meas_pct, grip_cmd_prev_pct),
                            now_s=t0,
                            wall_s=wall_s,
                            can_return_to_rest=True,
                        )

                # Drain queued operator commands with live Single-Source-of-Truth capability enforcement
                had_cmd = bool(self._cmd_queue)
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
                        if cmd in (
                            "hold",
                            "estop",
                            "return_to_rest",
                            "complete_prepare",
                            "cancel_rl_mode",
                            "return_to_prepare",
                            "start_rl_mode",
                            "move_to_saved_preset",
                            "save_and_start_rl",
                            "auto_level_ball_roll",
                            "level_trim",
                            "save_level_ready",
                        ) and self.fsm.torque_enabled:
                            pl = {**pl, "_q_hold_ref_deg": q_cmd_prev_deg, "_grip_hold_ref_pct": grip_cmd_prev_pct}
                        if cmd == "auto_level_ball_roll":
                            pl = {**pl, "_ball_visible_now": bool(vis_ok or stereo_res.triangulated)}
                        cmd_caps, _, _, _, _, _ = _compute_real_caps(
                            q_meas_deg, grip_meas_pct, leader_deg, last_v, last_temp, wrist_cam_ok
                        )
                        ok, msg, blockers = self._apply_common_command(
                            cmd, pl, q_meas_deg, grip_meas_pct, leader_deg, cmd_caps, t0, wall_s
                        )
                        if cmd in ("return_to_rest", "teleop", "return_to_prepare") and ok:
                            self.guard.gripper_guard.reset()
                        _log_session_event(
                            "command",
                            {
                                "cmd": cmd,
                                "ok": bool(ok),
                                "mode": self.fsm.mode.value,
                                "grip_meas_pct": round(float(grip_meas_pct), 2),
                                "leader_grip_pct": round(float(leader_grip), 2) if leader_grip is not None else None,
                                "msg": str(msg)[:180],
                            },
                        )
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
                    if rt.aborted:
                        self._retract_torque_off_on_done = False
                        self._latch_fault_hold(
                            "RETRACT_ABORT",
                            "回 REST 遇阻中止 · 已原地定住",
                            rt.reason or self._retract._last_msg or "回 REST 过程中肩肘跟踪滞后超限，已原地定住，请检查阻力后重试回 REST。",
                            q_hold_deg=rt.q_target_deg,
                            grip_hold_pct=float(rt.grip_target_pct),
                            now_s=t0,
                            wall_s=wall_s,
                            can_return_to_rest=True,
                        )
                    elif rt.done:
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
                        self._returning_to_prepare = False
                        self._rl_safety_locked = False
                        self._rl_rearm_clear_s = 0.0
                        if self._lift_for_start_rl:
                            self._lift_for_start_rl = False
                            self._user_level_trimmed = True
                            ok_l, _ = self.fsm.start_rl(self._q_prepare_deg, now_s=t0)
                            if ok_l:
                                self._rl_policy_enabled = True
                                self._rl_substate = "sag_cal"
                                self.fsm._last_event = "⏳ 已移至预设 Ready 位姿，正在执行静态重力校准..."
                            else:
                                self._rl_policy_enabled = False
                                self._rl_substate = "paused"
                                self.fsm._last_event = "✓ 已移至预设 Ready 位姿（定住不动）。"
                        else:
                            self._rl_policy_enabled = False
                            self._rl_substate = "paused"
                            self.fsm._last_event = "✓ Lock & Lift 到位！已锁定水平 Ready 姿态进入 RL Mode（定住不动），请选择模式并点「Start RL Mode」。"
                elif self.fsm.mode == HarnessMode.HOLD and self._ramp_queue:
                    self.fsm.set_hold_target(self._ramp_queue.popleft())

                # Honor direct external/test `fsm.policy_fn` monkeypatching cleanly
                if (
                    self.fsm.balance_controller_mode == "smooth_2dof_kf"
                    and self.fsm.policy_fn is not self._default_ppo_policy_fn
                ):
                    self.fsm.set_balance_controller_mode("ppo")

                # Sync servo softness profile immediately if operator switched between smooth_2dof_kf and PPO
                if self._pending_servo_profile_sync and (not self.cfg.dry_run):
                    self._pending_servo_profile_sync = False
                    reg_kw_sync = _active_servo_reg_kwargs()
                    try:
                        if torque_hw_on:
                            apply_sram_acceleration_profile(
                                follower.bus,
                                arm_acc=reg_kw_sync["arm_acc"],
                                wrist_acc=reg_kw_sync["wrist_acc"],
                                num_retry=2,
                            )
                        else:
                            configure_safe_follower_registers(
                                follower.bus,
                                arm_kp=reg_kw_sync["arm_kp"],
                                arm_kd=reg_kw_sync["arm_kd"],
                                wrist_kp=reg_kw_sync["wrist_kp"],
                                wrist_kd=reg_kw_sync["wrist_kd"],
                                arm_acc=reg_kw_sync["arm_acc"],
                                wrist_acc=reg_kw_sync["wrist_acc"],
                                gripper_kp=self.cfg.gripper_kp,
                                gripper_kd=self.cfg.arm_kd,
                                gripper_torque_limit=self.cfg.gripper_torque_limit,
                                enable_torque_on_exit=False,
                                allow_disable_for_eeprom=True,
                                num_retry=2,
                            )
                        _refresh_servo_register_summary()
                    except Exception:
                        pass

                # 0.4s Ball-Roll One-Click Level Wizard tick (non-moving HOLD trajectory fit -> smooth level trim)
                self._step_ball_roll_level_wizard(
                    now_s=t0,
                    ball_visible=bool(vis_ok or stereo_res.triangulated),
                    p_est_uv=p_est,
                    blade_scale_ratio=float(vp.blade_scale_ratio),
                    vis_seq=int(vp.seq),
                    stereo_res=stereo_res,
                )

                step_in = _make_step_input(
                    now_s=t0,
                    dt_s=dt,
                    q_meas_deg=q_meas_deg,
                    qd_meas_deg_s=qd_meas_deg,
                    grip_meas_pct=grip_meas_pct,
                    q_cmd_prev_deg=q_cmd_prev_deg,
                    ball_uv_norm=p_est,
                    ball_visible=vis_ok,
                    blade_visible=last_blade_found,
                    voltage_v=last_v,
                    current_ma=cur_6,
                    load_pct=load_6,
                    temp_c=last_temp,
                    leader_deg=leader_deg,
                    leader_grip_pct=leader_grip,
                    grip_cmd_prev_pct=grip_cmd_prev_pct,
                    top_uv_norm=np.asarray(top_res.uv_norm, dtype=np.float64),
                    top_h_cm=float(
                        stereo_res.pos_blade_m[2] * 100.0
                        if stereo_res.triangulated
                        else top_res.est_height_cm
                    ),
                    top_visible=bool((top_res.ball_found and last_top_cam_ok) or stereo_res.triangulated),
                    vis_seq=int(vp.seq),
                    blade_scale_ratio=float(vp.blade_scale_ratio),
                    ball_3d_pos_m=np.asarray(stereo_res.pos_blade_m, dtype=np.float64) if stereo_res.valid else None,
                    ball_3d_vel_mps=np.asarray(stereo_res.vel_blade_mps, dtype=np.float64) if stereo_res.valid else None,
                )
                prev_fsm_mode = self.fsm.mode
                hold_grip_ref = min(grip_meas_pct, grip_cmd_prev_pct)
                try:
                    out = self.fsm.step(step_in, wall_s=wall_s)
                    self._latch_safety_stop_if_needed(
                        prev_mode=prev_fsm_mode,
                        out=out,
                        q_hold_deg=q_cmd_prev_deg,
                        grip_hold_pct=hold_grip_ref,
                        now_s=t0,
                        wall_s=wall_s,
                    )
                    # Four-layer ArmSafetyGuard filtering before ANY hardware write (skipped in Dry-Run or while Torque OFF!)
                    raw_cmd_dict = {j: float(out.q_target_deg[i]) for i, j in enumerate(GUARD_ARM_JOINTS)}
                    raw_cmd_dict["gripper"] = float(out.grip_target_pct)
                    if self.cfg.dry_run or (not out.torque_enabled) or (not torque_hw_on):
                        if not (out.torque_enabled and torque_hw_on):
                            self.guard.gripper_guard.reset()
                        safe_cmd = dict(raw_cmd_dict)
                        safety_st = SafetyStatus()
                    else:
                        guard_voltages = {
                            m: float(last_v[i])
                            for i, m in enumerate(ALL_JOINTS)
                            if (i < 5 or float(last_v[i]) < float(self.cfg.gripper_min_voltage_v))
                        }
                        safe_cmd, safety_st = self.guard.filter_action(
                            cmd=raw_cmd_dict,
                            state=f_dict,
                            dt_s=dt,
                            gripper_load_pct=float(load_6[5]),
                            temps_c={m: float(last_temp[i]) for i, m in enumerate(ALL_JOINTS)},
                            voltages_v=guard_voltages,
                            teleop_mode=(out.mode == HarnessMode.TELEOP),
                        )
                except Exception as step_exc:
                    self._latch_fault_hold(
                        "RUNTIME_EXCEPTION",
                        "策略或控制计算异常 · 已原地定住",
                        f"30 Hz 真机控制单帧异常 ({type(step_exc).__name__}: {step_exc})，机械臂已原地定住（未掉力矩），可点击「回到 REST 位」安全收回。",
                        q_hold_deg=q_cmd_prev_deg,
                        grip_hold_pct=hold_grip_ref,
                        now_s=t0,
                        wall_s=wall_s,
                        can_return_to_rest=True,
                    )
                    out = self._make_hold_fallback_output(self.fsm.q_hold_deg, self.fsm.grip_hold_pct)
                    safe_cmd = {j: float(self.fsm.q_hold_deg[i]) for i, j in enumerate(GUARD_ARM_JOINTS)}
                    safe_cmd["gripper"] = float(self.fsm.grip_hold_pct)
                    safety_st = SafetyStatus(messages=[f"单帧运行异常已原地定住: {type(step_exc).__name__}"])
                q_safe_deg = np.array([float(safe_cmd[j]) for j in GUARD_ARM_JOINTS], dtype=np.float64)

                # Hardware torque transitions & writes (STRICTLY SKIPPED in --dry-run!)
                just_energized = False
                just_deenergized = False
                serial_w_ms = 0.0
                if not self.cfg.dry_run:
                    t_sw0 = time.perf_counter()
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
                                    min_voltage_v=effective_rail_min_voltage(last_v, self.cfg),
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
                                reg_kw_en = _active_servo_reg_kwargs()
                                configure_safe_follower_registers(
                                    follower.bus,
                                    arm_kp=reg_kw_en["arm_kp"],
                                    arm_kd=reg_kw_en["arm_kd"],
                                    wrist_kp=reg_kw_en["wrist_kp"],
                                    wrist_kd=reg_kw_en["wrist_kd"],
                                    arm_acc=reg_kw_en["arm_acc"],
                                    wrist_acc=reg_kw_en["wrist_acc"],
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
                            just_energized = True
                            self.guard.gripper_guard.reset()
                            t_prev = time.perf_counter()
                            self._force_torque_release_pending = False
                            self._torque_off_error = ""
                            self._torque_hw_off_evt.clear()
                            follower_write_consec_err = 0
                            torque_off_consec_err = 0
                            _refresh_motor_hw_status()
                            _refresh_servo_register_summary()
                            _log_session_event(
                                "torque_enabled",
                                {
                                    "mode": self.fsm.mode.value,
                                    "grip_meas_pct": round(float(grip_meas_pct), 2),
                                    "leader_grip_pct": round(float(leader_grip), 2) if leader_grip is not None else None,
                                    "servo_registers": dict(self._servo_registers_summary),
                                },
                            )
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
                                just_deenergized = True
                                self._torque_off_error = ""
                                self._torque_hw_off_evt.set()
                                follower_write_consec_err = 0
                                torque_off_consec_err = 0
                                with self._state_lock:
                                    self._snapshot["torque_enabled"] = False
                                    self._snapshot["motor_torque_on"] = [False] * 6
                                    self._snapshot["motor_status_flags"] = [list(x) for x in m_flags]

                        if out.torque_enabled and torque_hw_on and (not just_energized) and (not self._force_torque_release_pending):
                            bus_sync_write_safe(follower.bus, "Goal_Position", safe_cmd, num_retry=0)
                            follower_write_consec_err = 0
                    except Exception as exc:
                        follower_write_consec_err += 1
                        bus_err_total += 1
                        flush_bus_buffers(follower.bus)
                        if follower_write_consec_err >= 5:
                            _enter_hw_fault(
                                f"从臂 USB 串口写入中断：{format_so101_bus_error(exc)}", t0, wall_s
                            )
                            continue
                    serial_w_ms = (time.perf_counter() - t_sw0) * 1000.0
                if just_energized:
                    q_cmd_prev_deg = q_meas_deg.copy()
                    grip_cmd_prev_pct = float(grip_meas_pct)
                else:
                    q_cmd_prev_deg = q_safe_deg
                    grip_cmd_prev_pct = float(safe_cmd["gripper"])

                serial_total_ms = serial_f_ms + serial_telem_ms + serial_l_ms + (
                    0.0 if (just_energized or just_deenergized) else serial_w_ms
                )
                serial_ms_ema = 0.85 * serial_ms_ema + 0.15 * serial_total_ms

                # Log mode/gripper-guard transitions + 2 Hz teleop timing & tracking trace for post-mortem audit
                cur_log_mode = self.fsm.mode.value
                cur_log_grip_locked = bool(self.guard.gripper_guard.locked)
                mode_changed = cur_log_mode != prev_log_mode
                if mode_changed:
                    _log_session_event(
                        "mode_change",
                        {
                            "from": prev_log_mode,
                            "to": cur_log_mode,
                            "loop_hz": round(float(hz_ema), 1),
                            "grip_meas_pct": round(float(grip_meas_pct), 2),
                            "leader_grip_pct": round(float(leader_grip), 2) if leader_grip is not None else None,
                            "gripper_locked": cur_log_grip_locked,
                        },
                    )
                    if cur_log_mode == HarnessMode.TELEOP.value:
                        teleop_ticks = 0
                    prev_log_mode = cur_log_mode
                if cur_log_grip_locked != prev_log_grip_locked:
                    _log_session_event(
                        "gripper_guard_lock" if cur_log_grip_locked else "gripper_guard_unlock",
                        {
                            "mode": cur_log_mode,
                            "leader_grip_pct": round(float(leader_grip), 2) if leader_grip is not None else None,
                            "raw_cmd_pct": round(float(raw_cmd_dict["gripper"]), 2),
                            "safe_cmd_pct": round(float(safe_cmd["gripper"]), 2),
                            "grip_meas_pct": round(float(grip_meas_pct), 2),
                            "vel_pct_s": round(float(self.guard.gripper_guard.last_vel_pct_s), 2),
                            "load_pct": round(float(load_6[5]), 1),
                            "bite_state_pct": (
                                round(float(self.guard.gripper_guard.bite_state_pct), 2)
                                if self.guard.gripper_guard.bite_state_pct is not None
                                else None
                            ),
                        },
                    )
                    prev_log_grip_locked = cur_log_grip_locked
                if cur_log_mode == HarnessMode.TELEOP.value:
                    teleop_ticks += 1
                    if teleop_ticks == 1 or (teleop_ticks % 30 == 0):
                        arm_diff = (
                            round(float(np.max(np.abs(leader_deg - q_meas_deg))), 2)
                            if leader_deg is not None
                            else None
                        )
                        _log_session_event(
                            "teleop_tick",
                            {
                                "tick": tick,
                                "teleop_tick": teleop_ticks,
                                "loop_hz": round(float(hz_ema), 1),
                                "serial_ms": round(float(serial_total_ms), 2),
                                "vision_ms": float(vp.vision_ms),
                                "bus_err_cnt": int(bus_err_total),
                                "telem_err_cnt": int(telem_err_total),
                                "arm_max_diff_deg": arm_diff,
                                "catchup_arm": bool(self.fsm._teleop_catchup_active),
                                "catchup_grip": bool(self.fsm._teleop_grip_catchup_active),
                                "leader_grip_pct": round(float(leader_grip), 2) if leader_grip is not None else None,
                                "raw_grip_cmd_pct": round(float(raw_cmd_dict["gripper"]), 2),
                                "safe_grip_cmd_pct": round(float(safe_cmd["gripper"]), 2),
                                "grip_meas_pct": round(float(grip_meas_pct), 2),
                                "grip_load_pct": round(float(load_6[5]), 1),
                                "gripper_locked": cur_log_grip_locked,
                            },
                        )

                # Compute unified capabilities & FK (only claim blade_fk when paddle_grasped!)
                rail_min_v = effective_rail_min_voltage(last_v, self.cfg)
                if float(self.cfg.gripper_min_voltage_v) <= float(last_v[5]) < float(self.cfg.volt_warn_v):
                    self._gripper_voltage_warn = (
                        f"ID 6 末端夹爪供电偏低 ({float(last_v[5]):.1f}V < {float(self.cfg.volt_warn_v):.1f}V)，"
                        f"主轨 ID 1-5 正常 ({float(np.min(last_v[:5])):.1f}V)，建议检查腕-爪 3-pin 排线"
                    )
                else:
                    self._gripper_voltage_warn = ""
                # Update physical grasp memory for orthogonal paddle_grasp_state (NO_PADDLE vs GRASPED_OCCLUDED)
                real_in_band = (
                    float(self.cfg.real_grip_hold_min_pct) <= grip_meas_pct <= float(self.cfg.real_grip_hold_max_pct)
                )
                real_holding_now = bool(
                    real_in_band
                    or (self.guard.gripper_guard.locked and grip_meas_pct >= float(self.cfg.real_grip_hold_min_pct))
                )
                if not real_holding_now:
                    self._had_grasped_paddle = False
                elif last_blade_found and wrist_cam_ok:
                    self._had_grasped_paddle = True

                in_teleop_post = self.fsm.mode == HarnessMode.TELEOP
                update_snap_now = (not in_teleop_post) or (tick % 2 == 0) or had_cmd or mode_changed or (tick == 0)

                if update_snap_now:
                    caps, l_aligned, l_max_diff, l_worst, l_diffs, blade_fk_eval = _compute_real_caps(
                        q_meas_deg, grip_meas_pct, leader_deg, last_v, last_temp, wrist_cam_ok
                    )
                    prev_rl_sub_real = self._rl_substate
                    try:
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
                            blade_found=bool(last_blade_found),
                            wrist_cam_ok=bool(wrist_cam_ok),
                            min_v=rail_min_v,
                            max_t=float(np.max(last_temp)),
                            dragging_3d=False,
                        )
                    except Exception as sup_exc:
                        self._latch_fault_hold(
                            "RUNTIME_EXCEPTION",
                            "状态监督器异常 · 已原地定住",
                            f"工作流监督器单帧异常 ({type(sup_exc).__name__}: {sup_exc})，机械臂已原地定住，可点击「回到 REST 位」。",
                            q_hold_deg=q_cmd_prev_deg,
                            grip_hold_pct=min(grip_meas_pct, grip_cmd_prev_pct),
                            now_s=t0,
                            wall_s=wall_s,
                            can_return_to_rest=True,
                        )
                    if self.fsm.mode != out.mode or self._rl_substate != prev_rl_sub_real:
                        caps, l_aligned, l_max_diff, l_worst, l_diffs, blade_fk_eval = _compute_real_caps(
                            q_meas_deg, grip_meas_pct, leader_deg, last_v, last_temp, wrist_cam_ok
                        )
                    paddle_grasped_now = bool(caps.paddle_grasped)
                    paddle_mirror_now = bool(caps.paddle_grasp_state in ("GRASPED", "GRASPED_OCCLUDED"))
                else:
                    paddle_grasped_now = bool(self._had_grasped_paddle and real_holding_now)
                    paddle_mirror_now = bool(real_holding_now and (last_blade_found or self._had_grasped_paddle))

                # Publish joints to 3D digital-twin & mode hints to async RealVisionLoop (< 0.02 ms)
                uw_mm = [round(float(out.ball_obs_4d[0] * BLADE_RADIUS_M * 1000.0), 1), round(float(out.ball_obs_4d[1] * BLADE_RADIUS_M * 1000.0), 1)]
                with self._q_mirror_lock:
                    self._q_mirror_deg = q_meas_deg.copy()
                    self._grip_mirror_pct = grip_meas_pct
                    self._paddle_grasped_mirror = paddle_mirror_now
                    self._ball_mirror_uw = (uw_mm[0], uw_mm[1]) if vis_ok else None
                with self._vision_hint_lock:
                    self._vision_hint["mode"] = self.fsm.mode.value
                    self._vision_hint["dry_run"] = bool(self.cfg.dry_run)
                    self._vision_hint["paddle_grasped"] = paddle_grasped_now
                    self._vision_hint["retract_active"] = bool(self._retract.active)
                    self._vision_hint["in_sag_cal"] = bool(out.mode == HarnessMode.RL_ARMED and out.sag_cal_progress < 1.0)
                    self._vision_hint["dist_est_mm"] = float(out.dist_est_mm)
                    self._vision_hint["balance_s"] = float(out.balance_s)
                    self._vision_hint["bridging_blind"] = bool(getattr(self.juggle_supervisor, "_top_bridge_active", False))

                # Async RL recording & mandatory per-run forensic diagnostics (zero-drop video + full NPZ/JSONL!)
                try:
                    vis_consume_age_ms = (
                        round(max(0.0, (t0 - float(vp.cam_ts)) * 1000.0), 1)
                        if float(vp.cam_ts) > 0.0
                        else float(vp.wrist_age_ms)
                    )
                    if out.run_started is not None:
                        prev_rec_cam_seq = -1
                        rl_diag_acts.clear()
                        rl_diag_track_errs.clear()
                        rl_diag_vis_ages.clear()
                        rl_diag_scales.clear()
                        reg_kw_run = _active_servo_reg_kwargs()
                        run_meta = {
                            "policy_key": self._active_balance_key,
                            "balance_controller_mode": str(self.fsm.balance_controller_mode),
                            "mapper_type": self.cfg.mapper_type,
                            "arm_kp": int(reg_kw_run["arm_kp"]),
                            "arm_kd": int(reg_kw_run["arm_kd"]),
                            "wrist_kp": reg_kw_run["wrist_kp"],
                            "wrist_kd": reg_kw_run["wrist_kd"],
                            "arm_acc": int(reg_kw_run["arm_acc"]),
                            "servo_registers": dict(self._servo_registers_summary),
                            "camera_readback": dict(self._camera_readback),
                            "cameras_attached": sorted(cams.keys()),
                            "q_home_deg": [round(float(x), 2) for x in self.fsm.q_home_deg],
                            "q_sag_bias_deg": [round(float(x), 2) for x in self.fsm.q_sag_bias_deg],
                            "blade_scale_ratio": round(float(vp.blade_scale_ratio), 2),
                            "blade_top_clipped": bool(vp.blade_top_clipped),
                            "initial_blade_fk": blade_fk_eval if update_snap_now else None,
                            "q_prepare_deg": (
                                [round(float(x), 2) for x in self._q_prepare_deg]
                                if self._q_prepare_deg is not None
                                else [round(float(x), 2) for x in q_meas_deg]
                            ),
                        }
                        self.recorder.start_run(out.run_started, meta=run_meta)
                        _log_session_event(
                            "rl_run_start",
                            {
                                "run_id": int(out.run_started),
                                "policy_key": self._active_balance_key,
                                "mapper_type": self.cfg.mapper_type,
                                "arm_kp": int(self.cfg.arm_kp),
                                "arm_kd": int(self.cfg.arm_kd),
                                "servo_registers": dict(self._servo_registers_summary),
                                "cameras_attached": run_meta["cameras_attached"],
                                "q_home_deg": run_meta["q_home_deg"],
                                "q_sag_bias_deg": run_meta["q_sag_bias_deg"],
                                "grasp_sum_deg": round(float(np.sum(self.fsm.q_home_deg[1:4])), 1),
                                "blade_scale_ratio": run_meta["blade_scale_ratio"],
                                "blade_top_clipped": run_meta["blade_top_clipped"],
                                "infer_ms": float(vp.infer_ms),
                                "vis_consume_age_ms": vis_consume_age_ms,
                            },
                        )
                    if out.mode == HarnessMode.RL_ACTIVE:
                        # Zero-copy 1:1 3-camera recording: guaranteed non-None wrist frame from tick 1 + pointer refs for top & side
                        rec_wrist = (
                            hp.wrist_hud
                            if hp.wrist_hud is not None
                            else (hp.wrist_clean if hp.wrist_clean is not None else vp.wrist_raw)
                        )
                        if rec_wrist is None and "wrist" in cams:
                            rec_wrist, _, _, _ = _cam_read_ref(cams["wrist"], stale_timeout_s=0.80)
                        rec_top = None
                        rec_top_age_ms = last_top_age_ms
                        if "top" in cams:
                            rec_top, _, t_age_rec, _ = _cam_read_ref(cams["top"], stale_timeout_s=0.80)
                            rec_top_age_ms = round(float(t_age_rec * 1000.0), 1)
                        rec_side = None
                        rec_side_age_ms = last_side_age_ms
                        if "side" in cams:
                            rec_side, _, s_age_rec, _ = _cam_read_ref(cams["side"], stale_timeout_s=0.80)
                            rec_side_age_ms = round(float(s_age_rec * 1000.0), 1)
                        rl_diag_acts.append(out.action_rl.copy())
                        rl_diag_track_errs.append(q_safe_deg - q_meas_deg)
                        rl_diag_vis_ages.append(float(vis_consume_age_ms))
                        if float(vp.blade_scale_ratio) > 0.0:
                            rl_diag_scales.append(float(vp.blade_scale_ratio))
                        is_fresh_rec = int(bool(vp.is_fresh_frame and int(vp.cam_seq) != prev_rec_cam_seq))
                        prev_rec_cam_seq = int(vp.cam_seq)
                        self.recorder.push_tick(
                            {
                                "t_s": out.balance_s,
                                "q_deg": q_meas_deg.copy(),
                                "qd_deg_s": qd_meas_deg.copy(),
                                "q_target_deg": q_safe_deg.copy(),
                                "q_cmd_raw_deg": out.q_target_deg.copy(),
                                "action_rl": out.action_rl.copy(),
                                "ball_obs": out.ball_obs_4d.copy(),
                                "ball_visible": int(bool(vis_ok)),
                                "p_ball": float(vp.p_ball),
                                "p_blade": float(vp.p_blade),
                                "raw_ball_uv_mm": np.asarray(vp.raw_uv_mm, dtype=np.float64),
                                "dist_mm": out.dist_est_mm,
                                "cam_seq": int(vp.cam_seq),
                                "is_fresh_frame": is_fresh_rec,
                                "wrist_age_ms": float(vp.wrist_age_ms),
                                "top_age_ms": float(rec_top_age_ms),
                                "side_age_ms": float(rec_side_age_ms),
                                "vis_consume_age_ms": float(vis_consume_age_ms),
                                "blade_scale_ratio": float(vp.blade_scale_ratio),
                                "blade_top_clipped": int(bool(vp.blade_top_clipped)),
                                "blade_y_min_px": float(vp.blade_y_min_px),
                                "blade_center_px": np.asarray(vp.blade_center_px, dtype=np.float32),
                                "ball_3d_pos_m": np.asarray(stereo_res.pos_blade_m, dtype=np.float32),
                                "ball_3d_vel_mps": np.asarray(stereo_res.vel_blade_mps, dtype=np.float32),
                                "voltage_v": last_v.copy(),
                                "current_ma": cur_6.copy(),
                                "load_pct": load_6.copy(),
                                "temp_c": last_temp.copy(),
                                "blade_fk": _blade_fk_vec(blade_fk_eval) if update_snap_now else None,
                            },
                            wrist_bgr=rec_wrist,
                            top_bgr=rec_top,
                            side_bgr=rec_side,
                            copy_frames=False,
                        )
                    if out.run_ended is not None:
                        self.recorder.end_run(out.run_ended)
                        act_arr = np.asarray(rl_diag_acts, dtype=np.float64) if rl_diag_acts else np.zeros((1, 5))
                        err_arr = np.asarray(rl_diag_track_errs, dtype=np.float64) if rl_diag_track_errs else np.zeros((1, 5))
                        flips_s = (
                            np.sum(np.diff(np.sign(act_arr), axis=0) != 0, axis=0) / max(1, len(act_arr)) * float(self.cfg.fps)
                            if len(act_arr) >= 2
                            else np.zeros(5)
                        )
                        _log_session_event(
                            "rl_run_end",
                            {
                                "run_id": int(out.run_ended.run_id),
                                "policy_key": self._active_balance_key,
                                "mapper_type": self.cfg.mapper_type,
                                "outcome": str(out.run_ended.outcome),
                                "reason": str(out.run_ended.reason),
                                "balance_s": float(out.run_ended.balance_s),
                                "frames": int(out.run_ended.frames),
                                "act_abs_mean": [round(float(x), 2) for x in np.mean(np.abs(act_arr), axis=0)],
                                "act_sign_flips_per_s": [round(float(x), 1) for x in flips_s],
                                "track_err_rms_deg": [round(float(x), 2) for x in np.sqrt(np.mean(err_arr ** 2, axis=0))],
                                "vis_age_p50_ms": round(float(np.median(rl_diag_vis_ages)), 1) if rl_diag_vis_ages else 0.0,
                                "blade_scale_ratio": round(float(np.median(rl_diag_scales)), 2) if rl_diag_scales else round(float(vp.blade_scale_ratio), 2),
                                "min_voltage_v": float(out.run_ended.min_voltage_v),
                                "peak_current_ma": float(out.run_ended.peak_current_ma),
                            },
                        )
                        rl_diag_acts.clear()
                        rl_diag_track_errs.clear()
                        rl_diag_vis_ages.clear()
                        rl_diag_scales.clear()
                except Exception as io_exc:
                    extra_alerts.append(f"录屏写入异常 ({type(io_exc).__name__})")
                    if not self._fault_alert.get("active"):
                        self._latch_fault_hold(
                            "RUNTIME_EXCEPTION",
                            "录屏写入异常 · 已原地定住",
                            f"异步录屏写入异常 ({type(io_exc).__name__}: {io_exc})，机械臂已安全原地定住，可点击「回到 REST 位」。",
                            q_hold_deg=q_cmd_prev_deg,
                            grip_hold_pct=min(grip_meas_pct, grip_cmd_prev_pct),
                            now_s=t0,
                            wall_s=wall_s,
                            can_return_to_rest=True,
                        )

                hold_ball_alert_real = self._update_hold_ball_alert(
                    dt,
                    ball_visible=bool(vis_ok),
                    dragging_3d=False,
                )
                arm_block_reason_real = self._compute_arm_block_reason(
                    out,
                    vis_ok=bool(vis_ok),
                    blade_found=bool(last_blade_found),
                )
                if vis_ok:
                    self._trail_mm.append(uw_mm)
                if update_snap_now:
                    grip_fk = self.leveler.gripper_fk(q_meas_deg)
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
                    grip_scale_eval = evaluate_grip_scale_warning(
                        float(vp.blade_scale_ratio),
                        warn_ratio=float(getattr(self.cfg, "grip_scale_warn_ratio", 1.32)),
                    )
                    grip_scale_warn_msg = (
                        str(grip_scale_eval["message_zh"])
                        if (caps.paddle_grasped and grip_scale_eval.get("active"))
                        else ""
                    )
                    with self._state_lock:
                        self._snapshot.update(caps.to_state_dict())
                        self._snapshot.update(posture_info)
                        self._snapshot["grip_scale_warning"] = grip_scale_warn_msg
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
                                "juggle_policy_available": self._is_juggle_policy_available(),
                                "juggle_tape_confirmed": self._juggle_tape_confirmed,
                                "juggle_status": self.juggle_supervisor.status_dict(),
                                "hold_ball_alert": hold_ball_alert_real,
                                "hold_ball_visible_s": round(float(self._hold_ball_visible_s), 2),
                                "arm_block_reason": arm_block_reason_real,
                                "blade_scale_ratio": round(float(vp.blade_scale_ratio), 2),
                                "blade_top_clipped": bool(vp.blade_top_clipped),
                                "blade_y_min_px": round(float(vp.blade_y_min_px), 1),
                                "blade_center_px": [round(float(vp.blade_center_px[0]), 1), round(float(vp.blade_center_px[1]), 1)],
                                "blade_center_y_px": round(float(vp.blade_center_px[1]) if vp.blade_found else 240.0, 1),
                                "servo_registers": dict(self._servo_registers_summary),
                                "camera_readback": dict(self._camera_readback),
                                "auto_level_ball_roll": dict(self._ball_roll_status),
                                "side_vision": self.side_detector.status_dict(side_res),
                                "stereo_3d": self.stereo_3d.status_dict(stereo_res),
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
                                **(lambda _lt: {
                                    "can_level_trim": _lt[0],
                                    "level_trim_visible": _lt[1],
                                    "level_trim_envelope": _lt[2],
                                })(self._compute_level_trim_state(q_meas_deg, torque_on=bool(torque_hw_on), blade_scale_ratio=float(vp.blade_scale_ratio))),
                                "juggle_sensor_mode": str(self.cfg.juggle_sensor_mode),
                                "balance_policies": [{"key": x["key"], "label": x["label"]} for x in self._balance_catalog],
                                "active_balance_policy": self._active_balance_key,
                                "balance_controller_mode": str(self.fsm.balance_controller_mode),
                                "arm_consec_target": int(self.fsm.effective_arm_consec_target()),
                                "juggle_policies": [{"key": x["key"], "label": x["label"], "arch": x["arch"], "obs_dim": x["obs_dim"]} for x in self._juggle_catalog],
                                "active_juggle_policy": self._active_juggle_key,
                                "top_cam_available": bool(last_top_cam_ok),
                                "side_cam_available": bool(last_side_cam_ok),
                                "obs_cams": {
                                    "top": {"available": bool(last_top_cam_ok), "age_ms": float(last_top_age_ms)},
                                    "side": {"available": bool(last_side_cam_ok), "age_ms": float(last_side_age_ms)},
                                },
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
                                "gripper_locked": bool(self.guard.gripper_guard.locked or safety_st.gripper_locked),
                                "fk_frame": "blade" if caps.paddle_grasped else "gripper",
                                "blade_fk": blade_fk_eval if caps.paddle_grasped else None,
                                "gripper_fk": grip_fk,
                                "ball_visible": bool(vis_ok),
                                "blade_visible": bool(last_blade_found),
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
                                "min_voltage_v": round(rail_min_v, 2),
                                "max_temp_c": round(float(np.max(last_temp)), 1),
                                "loop_hz": round(float(hz_ema), 1),
                                "serial_ms": round(float(serial_ms_ema), 2),
                                "vision_ms": float(vp.vision_ms),
                                "torque_duty_s": round(float(duty_s), 1),
                                "cooldown_warn": duty_s >= self.cfg.cooldown_warn_s,
                                "safety_alerts": all_alerts,
                                "fault_alert": dict(self._fault_alert),
                                "gripper_voltage_warn": self._gripper_voltage_warn,
                                "vision_diag": self._last_vision_diag,
                                "hw_health": {
                                    "hw_fault": False,
                                    "fault_msg": "",
                                    "follower_ok": True,
                                    "wrist_cam_ok": last_wrist_cam_ok,
                                    "wrist_cam_age_ms": last_wrist_age_ms,
                                    "top_cam_ok": last_top_cam_ok,
                                    "side_cam_ok": last_side_cam_ok,
                                },
                            }
                        )

                tick_work_ms = (time.perf_counter() - t0) * 1000.0
                if (
                    (not just_energized)
                    and (not just_deenergized)
                    and tick_work_ms > 50.0
                    and (t0 - last_slow_log_s) >= 0.5
                ):
                    last_slow_log_s = t0
                    _log_session_event(
                        "slow_tick",
                        {
                            "tick": tick,
                            "mode": self.fsm.mode.value,
                            "total_ms": round(float(tick_work_ms), 2),
                            "serial_f_ms": round(float(serial_f_ms), 2),
                            "serial_telem_ms": round(float(serial_telem_ms), 2),
                            "serial_l_ms": round(float(serial_l_ms), 2),
                            "serial_w_ms": round(float(serial_w_ms), 2),
                            "vision_ms": float(vp.vision_ms),
                            "bus_err_cnt": int(bus_err_total),
                            "telem_err_cnt": int(telem_err_total),
                        },
                    )

                tick += 1
                dt_target_now = (
                    (1.0 / max(30.0, float(self.cfg.teleop_fps)))
                    if self.fsm.mode == HarnessMode.TELEOP
                    else dt_target
                )
                sleep_s = dt_target_now - (time.perf_counter() - t0)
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
                self._fault_seq += 1
                self._fault_alert = {
                    "active": True,
                    "seq": self._fault_seq,
                    "code": "SERIAL_BUS_LOST",
                    "title": "真机控制环异常 · 已进入保护态",
                    "detail": f"{self._hw_fault_msg}。请先单手托稳球拍后再断开连接检查硬件。",
                    "can_return_to_rest": False,
                    "ts": time.strftime("%H:%M:%S"),
                }
                self.fsm._last_event = f"⛔ {self._hw_fault_msg}（已安全降级为只读故障态）"
                with self._state_lock:
                    self._snapshot["torque_enabled"] = False
                    self._snapshot["event_msg"] = self.fsm._last_event
                    self._snapshot["safety_alerts"] = [self._hw_fault_msg]
                    self._snapshot["fault_alert"] = dict(self._fault_alert)
                    self._snapshot["hw_health"] = {
                        "hw_fault": True,
                        "fault_msg": self._hw_fault_msg,
                        "follower_ok": False,
                        "wrist_cam_ok": False,
                        "wrist_cam_age_ms": 0.0,
                        "top_cam_ok": False,
                        "side_cam_ok": False,
                    }
                while not self._stop_evt.is_set():
                    while self._cmd_queue:
                        _cmd, item = self._cmd_queue.popleft()
                        if _cmd == "ack_fault_alert":
                            self._clear_fault_alert()
                            item["res"]["ok"], item["res"]["msg"] = True, "已确认故障告警，请托稳球拍后断开连接。"
                        else:
                            msg = f"真机控制环异常（{self._hw_fault_msg}），请断开连接并检查硬件。"
                            item["res"]["ok"], item["res"]["msg"], item["res"]["blockers"] = False, msg, [msg]
                        item["evt"].set()
                    time.sleep(0.15)
        finally:
            self.ready_evt.set()
            self._vision_stop_evt.set()
            with self._hud_cond:
                self._hud_cond.notify_all()
            if self._vision_thread is not None and self._vision_thread.is_alive():
                self._vision_thread.join(timeout=2.0)
            if self._hud_thread is not None and self._hud_thread.is_alive():
                self._hud_thread.join(timeout=2.0)
            if self._obs_thread is not None and self._obs_thread.is_alive():
                self._obs_thread.join(timeout=2.0)
            for g in cams.values():
                try:
                    g.close()
                except Exception:
                    pass
            if scservo_port_mod is not None and prev_scservo_latency_timer is not None:
                try:
                    scservo_port_mod.LATENCY_TIMER = prev_scservo_latency_timer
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
