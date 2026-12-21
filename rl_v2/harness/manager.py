"""Live STANDBY <-> SIM / REAL session orchestrator with mandatory preflight and disconnect-first switching."""
from __future__ import annotations

import copy
import threading
import time
from pathlib import Path
from typing import Any, Callable

from rl_v2 import __version__ as APP_VERSION
from rl_v2.harness.backends import (
    BaseHarnessController,
    RealHarnessBackend,
    SimHarnessBackend,
    _placeholder_jpg,
)
from rl_v2.harness.config import HarnessConfig, resolve_default_session_dir
from rl_v2.harness.preflight import (
    auto_discover_calibration_dir,
    auto_discover_cameras_json,
    discover_serial_ports,
    run_real_hardware_preflight,
    run_sim_preflight,
)
from rl_v2.harness.vision_diag import empty_vision_diag
from rl_v2.visual_backgrounds import SIM_BACKGROUND_PRESETS


class HarnessSessionManager:
    """Thread-safe runtime manager enforcing STANDBY -> Preflight PASS -> Connect -> Disconnect -> Switch.

    Guarantees:
      - Starting with `cfg.mode == "standby"` opens ZERO serial ports, ZERO cameras, and ZERO MuJoCo loops;
        all operational commands are strictly refused (HTTP 400) until the user chooses SIM or REAL, passes
        system preflight, and explicitly connects.
      - Direct SIM <-> REAL switching while connected is strictly forbidden: the operator MUST explicitly
        disconnect (`disconnect()`) back to STANDBY first to release serial/camera/EGL resources cleanly.
      - Disconnecting from REAL while elevated preserves physical servo torque so the paddle NEVER drops.
    """

    def __init__(
        self,
        cfg: HarnessConfig,
        *,
        sim_factory: Callable[[HarnessConfig], BaseHarnessController] = SimHarnessBackend,
        real_factory: Callable[[HarnessConfig], BaseHarnessController] = RealHarnessBackend,
        preflight_fn: Callable[..., dict[str, Any]] = run_real_hardware_preflight,
        sim_preflight_fn: Callable[..., dict[str, Any]] = run_sim_preflight,
    ) -> None:
        self.base_cfg = copy.deepcopy(cfg)
        self._sim_factory = sim_factory
        self._real_factory = real_factory
        self._preflight_fn = preflight_fn
        self._sim_preflight_fn = sim_preflight_fn
        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._active: BaseHarnessController | None = None
        self._connecting: bool = False
        self._last_preflight: dict[str, Any] | None = None
        self._last_status_msg: str = "系统待机中 — 请先在右侧选择 SIM 仿真或 REAL 真机，通过系统检测后点击连接。"

        # High-craft offline MuJoCo studio preview thumbnails for Select Mode (zero EGL/camera usage while in standby)
        static_img_dir = Path(__file__).resolve().parent / "static" / "img"
        mj_thumb = static_img_dir / "standby_mujoco_thumb.jpg"
        wr_thumb = static_img_dir / "standby_wrist_thumb.jpg"
        self._standby_jpg_wrist = (
            wr_thumb.read_bytes()
            if wr_thumb.is_file()
            else _placeholder_jpg("Wrist Camera [STANDBY]", "Select SIM or REAL on the right panel", w=640, h=480)
        )
        self._standby_jpg_mujoco = (
            mj_thumb.read_bytes()
            if mj_thumb.is_file()
            else _placeholder_jpg("MuJoCo 3D Twin [STANDBY]", "Select SIM or REAL on the right panel", w=960, h=720)
        )
        self._standby_jpg_top = _placeholder_jpg(
            "Top Camera [STANDBY]",
            "Waiting for connection...",
            w=640,
            h=480,
        )
        self._standby_jpg_side = _placeholder_jpg(
            "Side Desk Camera [STANDBY]",
            "Waiting for connection...",
            w=640,
            h=480,
        )

    @property
    def active_backend(self) -> BaseHarnessController | None:
        with self._lock:
            return self._active

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._active is not None

    @property
    def session_dir(self) -> Path:
        with self._lock:
            if self._active is not None:
                return self._active.session_dir
            if self.base_cfg.session_dir is not None:
                return self.base_cfg.session_dir
            return resolve_default_session_dir("sim")

    def _make_cfg(self, mode: str, *, dry_run: bool = False) -> HarnessConfig:
        c = copy.deepcopy(self.base_cfg)
        c.mode = mode
        c.dry_run = bool(dry_run) if mode == "real" else False
        if self.base_cfg.session_dir is None:
            c.session_dir = resolve_default_session_dir(mode)
        return c

    def start(self) -> None:
        with self._lock:
            self._stop_evt.clear()
            init_mode = str(self.base_cfg.mode or "standby").strip().lower()
            if init_mode == "standby":
                self._active = None
                self._last_status_msg = "系统已就绪（待机状态，零串口/相机占用）— 请在右侧选择 SIM 或 REAL 并完成系统检测。"
                return
            c = self._make_cfg(init_mode, dry_run=self.base_cfg.dry_run)
            backend = self._real_factory(c) if c.mode == "real" else self._sim_factory(c)
            backend.start()
            backend.ready_evt.wait(timeout=8.0)
            if backend.startup_error:
                err = backend.startup_error
                backend.stop()
                raise RuntimeError(f"Initial {c.mode} backend startup failed: {err}")
            self._active = backend

    def stop(self) -> None:
        with self._lock:
            self._stop_evt.set()
            if self._active is not None:
                self._active.stop()
                self._active = None

    # ---- Hardware Config & System Preflight (Both SIM & REAL) ----

    def get_hardware_config(self) -> dict[str, Any]:
        with self._lock:
            f_cal = self.base_cfg.follower_calibration_dir or auto_discover_calibration_dir("follower", self.base_cfg.follower_id)
            l_cal = self.base_cfg.leader_calibration_dir or auto_discover_calibration_dir("leader", self.base_cfg.leader_id)
            cams = self.base_cfg.cameras_json or auto_discover_cameras_json()
            return {
                "follower_port": self.base_cfg.follower_port,
                "leader_port": self.base_cfg.leader_port,
                "follower_id": self.base_cfg.follower_id,
                "leader_id": self.base_cfg.leader_id,
                "follower_calibration_dir": str(f_cal) if f_cal else "",
                "leader_calibration_dir": str(l_cal) if l_cal else "",
                "cameras_json": str(cams) if cams else "",
                "teleop_max_align_deg": float(self.base_cfg.teleop_max_align_deg),
                "discovered_ports": discover_serial_ports(),
            }

    def update_hardware_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "follower_port" in updates:
                self.base_cfg.follower_port = str(updates["follower_port"]).strip()
            if "leader_port" in updates:
                self.base_cfg.leader_port = str(updates["leader_port"]).strip()
            if "follower_id" in updates and str(updates["follower_id"]).strip():
                self.base_cfg.follower_id = str(updates["follower_id"]).strip()
            if "leader_id" in updates and str(updates["leader_id"]).strip():
                self.base_cfg.leader_id = str(updates["leader_id"]).strip()
            if "follower_calibration_dir" in updates:
                val = str(updates["follower_calibration_dir"]).strip()
                self.base_cfg.follower_calibration_dir = Path(val) if val else None
            if "leader_calibration_dir" in updates:
                val = str(updates["leader_calibration_dir"]).strip()
                self.base_cfg.leader_calibration_dir = Path(val) if val else None
            if "cameras_json" in updates:
                val = str(updates["cameras_json"]).strip()
                self.base_cfg.cameras_json = Path(val) if val else None
            return {"ok": True, "config": self.get_hardware_config()}

    def _verified_sim_leader_port(self) -> str | None:
        if self._active is None or self._active.cfg.mode != "sim":
            return None
        snap = self._active.get_snapshot()
        if snap.get("phys_leader_connected") and snap.get("phys_leader_port"):
            return str(snap["phys_leader_port"])
        return None

    def run_preflight(
        self,
        *,
        target: str = "real",
        deep_probe: bool = True,
        updates: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tgt = str(target or "real").strip().lower()
        with self._lock:
            if updates:
                self.update_hardware_config(updates)
            real_live = bool(self._active is not None and self._active.cfg.mode == "real")
            sim_l_port = self._verified_sim_leader_port()
            cfg_copy = copy.deepcopy(self.base_cfg)

        if tgt == "sim":
            res = self._sim_preflight_fn(cfg_copy, deep_probe=deep_probe)
        else:
            kwargs: dict[str, Any] = {"deep_probe": deep_probe, "real_currently_active": real_live}
            if sim_l_port:
                kwargs["leader_already_verified_port"] = sim_l_port
            res = self._preflight_fn(cfg_copy, **kwargs)
            res.setdefault("target", "real")
            res.setdefault("can_connect", bool(res.get("can_enter_real")))

        with self._lock:
            self._last_preflight = res
        return res

    # ---- Strict Connect / Disconnect Lifecycle (Disconnect-First Mode Switching!) ----

    def disconnect(self) -> dict[str, Any]:
        """Safely stop the active SIM/REAL backend, release serial/camera resources, and return to STANDBY."""
        with self._lock:
            if self._connecting:
                return {"ok": False, "mode": "standby", "msg": "当前正在建立连接，请等待连接完成或超时后再操作。"}
            cur = self._active
            if cur is None:
                return {"ok": True, "mode": "standby", "msg": "当前已处于待机状态。"}
            cur_mode = cur.cfg.mode
            cur_snap = cur.get_snapshot()
            was_real_torque = bool(cur_mode == "real" and cur_snap.get("torque_enabled"))
            held_serial = bool(cur_mode == "real" or cur_snap.get("phys_leader_connected"))
            self._active = None
            self._last_preflight = None

        # Stop threads & wait for Linux cdc_acm serial release OUTSIDE self._lock so /api/state never stalls
        cur.stop()
        if held_serial:
            time.sleep(0.15)
        if cur_mode == "real":
            msg = (
                "已断开 REAL 真机控制环并回到待机态（注：退出时保持舵机当前上电定住以防球拍坠落；如需断电请先手托稳球拍）。现在可重新选择 SIM 或 REAL。"
                if was_real_torque
                else "已断开 REAL 只读体检并释放串口/相机资源，返回待机态。现在可重新选择 SIM 或 REAL。"
            )
        else:
            msg = "已断开 SIM 仿真并释放全部资源，返回待机态。现在可重新选择 SIM 或 REAL。"
        with self._lock:
            self._last_status_msg = msg
        return {"ok": True, "mode": "standby", "msg": msg}

    def disconnect_and_torque_off(self, *, hand_supported: bool = False) -> dict[str, Any]:
        """Safely disable servo torque (with mandatory hand-support & hardware ACK in REAL) then disconnect."""
        with self._lock:
            cur = self._active
            if cur is None:
                return {"ok": True, "mode": "standby", "msg": "当前已处于 Select Mode 待机状态。"}
            cur_mode = cur.cfg.mode
            cur_snap = cur.get_snapshot()
            is_real_live = bool(cur_mode == "real" and (not cur_snap.get("dry_run")))
            real_torque_on = bool(
                is_real_live
                and (
                    cur_snap.get("torque_enabled")
                    or any(bool(x) for x in (cur_snap.get("motor_torque_on") or []))
                )
            )
            if real_torque_on and not hand_supported:
                return {
                    "ok": False,
                    "mode": cur_mode,
                    "msg": "真机舵机当前上电中！请先用手托稳机械臂与球拍，勾选确认后再点击「断开并卸力」。",
                }

        # Always sweep hardware torque-off on live REAL disconnect (even if cached torque_enabled was False!)
        if is_real_live:
            res_off = cur.enqueue_command("force_release_torque", {"hand_supported": True})
            if not res_off.get("ok"):
                return res_off
            wait_fn = getattr(cur, "wait_for_torque_off", None)
            if callable(wait_fn):
                ok_off, off_err = wait_fn(timeout=2.0)
                if not ok_off:
                    return {
                        "ok": False,
                        "mode": cur_mode,
                        "msg": f"未能确认硬件舵机完成卸力：{off_err}（为安全起见未强制断开，请手托稳球拍后重试或断电）",
                    }
            else:
                time.sleep(0.15)
        res_disc = self.disconnect()
        if res_disc.get("ok"):
            msg = "⚡ 已完成安全卸力并断开连接，回到 Select Mode 待机状态。"
            with self._lock:
                self._last_status_msg = msg
            return {"ok": True, "mode": "standby", "msg": msg}
        return res_disc

    def connect_mode(
        self,
        target_mode: str,
        *,
        dry_run: bool = False,
        updates: dict[str, Any] | None = None,
        skip_preflight: bool = False,
    ) -> dict[str, Any]:
        """Connect from STANDBY into SIM or REAL after mandatory read-only preflight PASS.

        Releases `self._lock` during slow preflight, cdc_acm settle, and hardware bring-up so
        `/api/state` and MJPEG endpoints never starve while connecting.
        """
        mode = str(target_mode).strip().lower()
        if mode not in ("sim", "real"):
            return {"ok": False, "msg": f"不支持的模式：{target_mode}"}

        with self._lock:
            if self._connecting:
                return {"ok": False, "mode": "standby", "msg": "正在连接中，请稍候完成后再操作。"}
            if updates:
                self.update_hardware_config(updates)
            if self._active is not None:
                cur_m = self._active.cfg.mode.upper()
                if self._active.cfg.mode == mode and bool(self._active.cfg.dry_run) == bool(dry_run if mode == "real" else False):
                    return {"ok": True, "mode": mode, "dry_run": bool(self._active.cfg.dry_run), "msg": f"当前已处于 {cur_m} 连接状态。"}
                return {
                    "ok": False,
                    "mode": self._active.cfg.mode,
                    "msg": f"当前已连接 {cur_m} 模式，不可直接切换至 {mode.upper()}。请先点击「断开连接」回到待机态后再切换！",
                }
            self._connecting = True
            cfg_copy = copy.deepcopy(self.base_cfg)

        try:
            preflight_report: dict[str, Any] | None = None
            if not skip_preflight:
                if mode == "sim":
                    preflight_report = self._sim_preflight_fn(cfg_copy, deep_probe=True)
                    can_go = bool(preflight_report.get("can_connect", preflight_report.get("can_enter_sim")))
                else:
                    preflight_report = self._preflight_fn(cfg_copy, deep_probe=True, real_currently_active=False)
                    preflight_report.setdefault("target", "real")
                    can_go_real = bool(preflight_report.get("can_enter_real"))
                    can_go_dry = bool(preflight_report.get("can_enter_dry_run", can_go_real))
                    can_go = can_go_dry if dry_run else can_go_real
                    preflight_report.setdefault("can_connect", can_go_real)
                    preflight_report.setdefault("can_enter_dry_run", can_go_dry)
                with self._lock:
                    self._last_preflight = preflight_report
                if not can_go:
                    return {
                        "ok": False,
                        "mode": "standby",
                        "msg": preflight_report.get("summary", f"{mode.upper()} 系统检测未通过，拒绝连接。"),
                        "preflight": preflight_report,
                    }
                if mode == "real":
                    # Give Linux cdc_acm serial driver 150 ms to settle after read-only preflight closes /dev/ttyACM*
                    time.sleep(0.15)

            with self._lock:
                next_cfg = self._make_cfg(mode, dry_run=dry_run)
            nxt = self._real_factory(next_cfg) if mode == "real" else self._sim_factory(next_cfg)
            nxt.start()
            nxt.ready_evt.wait(timeout=12.0)

            if nxt.startup_error or not nxt.ready_evt.is_set():
                err_msg = nxt.startup_error or "后端启动超时（12 s）"
                nxt.stop()
                fail_msg = f"连接 {mode.upper()} 失败（已留在待机态）：{err_msg}"
                with self._lock:
                    self._active = None
                    self._last_status_msg = fail_msg
                return {
                    "ok": False,
                    "mode": "standby",
                    "msg": fail_msg,
                    "preflight": preflight_report,
                }

            if mode == "real":
                msg = (
                    "系统检测通过！已进入 REAL 只读体检模式 (Dry-Run)：零力矩写入，仅监测双摄、视觉与 5V 遥测。"
                    if dry_run
                    else "系统检测通过！已连接真机并立即进入原地定住 (HOLD)，后续控制已点亮。"
                )
            else:
                msg = "系统检测通过！已连接 SIM 仿真沙盒，后续控制已点亮（如需切换 REAL 请先断开连接）。"
            with self._lock:
                self._active = nxt
                self._last_status_msg = msg
            return {
                "ok": True,
                "mode": mode,
                "dry_run": bool(dry_run) if mode == "real" else False,
                "msg": msg,
                "preflight": preflight_report,
            }
        finally:
            with self._lock:
                self._connecting = False

    def switch_mode(
        self,
        target_mode: str,
        *,
        dry_run: bool = False,
        updates: dict[str, Any] | None = None,
        skip_preflight: bool = False,
    ) -> dict[str, Any]:
        """Unified mode endpoint: `standby` disconnects; `sim`/`real` only connects from STANDBY."""
        mode = str(target_mode).strip().lower()
        if mode == "standby":
            return self.disconnect()
        return self.connect_mode(mode, dry_run=dry_run, updates=updates, skip_preflight=skip_preflight)

    # ---- Standby Snapshot & Delegated Controller API ----

    def _standby_snapshot(self, pf: dict[str, Any] | None) -> dict[str, Any]:
        blocker = "系统处于待机状态：请先在右侧选择 SIM 或 REAL 并完成系统检测后点击连接"
        return {
            "app_version": APP_VERSION,
            "backend": "standby",
            "workflow_stage": "select_mode",
            "rl_substate": "",
            "rl_policy_enabled": False,
            "prepare_started": False,
            "can_prepare": False,
            "prepare_blockers": [blocker],
            "can_complete_prepare": False,
            "complete_prepare_blockers": [blocker],
            "can_start_rl_mode": False,
            "start_rl_mode_blockers": [blocker],
            "can_cancel_rl_mode": False,
            "fault_alert": {
                "active": False,
                "seq": 0,
                "code": "",
                "title": "",
                "detail": "",
                "can_return_to_rest": False,
                "ts": "",
            },
            "gripper_voltage_warn": "",
            "q_prepare_deg": None,
            "auto_level_progress": 0.0,
            "prepare_auto_rl_progress": 0.0,
            "prepare_auto_rl_hold_s": float(self.base_cfg.prepare_auto_rl_hold_s),
            "rl_rearm_progress": 0.0,
            "rl_rearm_cooldown_s": float(self.base_cfg.rl_auto_rearm_cooldown_s),
            "estop_active": False,
            "estop_return_stage": "select_mode",
            "retract_state": {"active": False, "phase": "", "progress": 0.0, "msg": "", "phases_executed": [], "max_step_deg": 0.0},
            "sim_dragging_ball_3d": False,
            "sim_drag_seq_floor": 0,
            "connected": False,
            "can_disconnect": False,
            "can_select_mode": True,
            "supports_mode_switch": True,
            "mode": "STANDBY",
            "dry_run": False,
            "mapper_type": (
                ("cnn_v3" if self.base_cfg.vision_net_v3_path.is_file() else "poly2")
                if self.base_cfg.mapper_type == "auto"
                else self.base_cfg.mapper_type
            ),
            "cnn_v3_available": self.base_cfg.vision_net_v3_path.is_file(),
            "prepare_method": self.base_cfg.prepare_method,
            "rl_task_mode": self.base_cfg.rl_task_mode,
            "juggle_rhythm": self.base_cfg.juggle_rhythm,
            "juggle_policy_available": self.base_cfg.juggle_controller_path.is_file(),
            "juggle_tape_confirmed": False,
            "lift_state": {"active": False, "phase": "", "progress": 0.0, "msg": "", "phases_executed": [], "max_step_deg": 0.0},
            "juggle_status": {"phase": "lock_center", "phase_zh": "先平衡定中", "rhythm": self.base_cfg.juggle_rhythm, "lock_progress": 0.0, "tap_count": 0, "last_est_apex_cm": 0.0, "peak_est_apex_cm": 0.0, "t_blind_ms": 0.0},
            "can_power_on": False,
            "power_on_blockers": [blocker],
            "power_on_checks": [],
            "can_lock_and_lift": False,
            "lock_and_lift_blockers": [blocker],
            "can_start_juggle": False,
            "juggle_blockers": [blocker],
            "can_return_to_prepare": False,
            "can_level_trim": False,
            "level_trim_visible": False,
            "level_trim_envelope": {
                "wrist_flex_deg": 0.0,
                "wrist_headroom_deg": 85.0,
                "grasp_sum_deg": 0.0,
                "status": "ok",
                "hint_zh": "进入 RL Mode 后可随时微调拍面水平",
            },
            "rl_launch_ready": False,
            "rl_launch_blockers": [blocker],
            "paddle_grasp_state": "NO_PADDLE",
            "paddle_grasp_label_zh": "未持拍 (待机)",
            "policy_activation_state": "INACTIVE",
            "policy_activation_label_zh": "策略未激活",
            "auto_stop_at_10s": self.base_cfg.auto_stop_at_10s,
            "torque_enabled": False,
            "gripper_holding": False,
            "paddle_grasped": False,
            "blade_visible_consec": 0,
            "can_teleop": False,
            "teleop_blockers": [blocker],
            "can_cartesian": False,
            "cartesian_allowed": False,
            "cartesian_blockers": [blocker],
            "can_level": False,
            "level_blockers": [blocker],
            "can_run_rl": False,
            "rl_blockers": [blocker],
            "rl_readiness_checks": [
                {"key": "hold_mode", "label": "定住上电", "ok": False, "detail": "待机未连接"},
                {"key": "paddle_grasped", "label": "已持拍", "ok": False, "detail": "待机未连接"},
                {"key": "blade_visible", "label": "红胶皮入镜", "ok": False, "detail": "0/5 帧"},
                {"key": "safe_pose", "label": "安全位姿", "ok": False, "detail": "待机未连接"},
                {"key": "power_thermal", "label": "5V 供电/温控", "ok": False, "detail": "待机未连接"},
            ],
            "leader_connected": False,
            "leader_source": "virtual",
            "phys_leader_connected": False,
            "phys_leader_port": "",
            "phys_leader_msg": "待机未连接（零串口占用）",
            "leader_deg": None,
            "leader_max_diff_deg": None,
            "leader_worst_joint": None,
            "leader_joint_diffs_deg": [],
            "leader_aligned": False,
            "teleop_align_limit_deg": float(self.base_cfg.teleop_max_align_deg),
            "leader_status_msg": "系统待机中（未打开任何串口）",
            "session_dir": "",
            "event_msg": self._last_status_msg,
            "q_deg": [0.0] * 5,
            "q_target_deg": [0.0] * 5,
            "grip_pct": 0.0,
            "gripper_locked": False,
            "fk_frame": "gripper",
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
            "arm_consec_target": self.base_cfg.arm_consec_frames,
            "lost_consec_count": 0,
            "lost_drop_target": self.base_cfg.lost_drop_frames,
            "passed_10s_live": False,
            "voltage_v": [0.0] * 6,
            "current_ma": [0.0] * 6,
            "load_pct": [0.0] * 6,
            "temp_c": [0.0] * 6,
            "min_voltage_v": 0.0,
            "max_temp_c": 0.0,
            "loop_hz": 0.0,
            "torque_duty_s": 0.0,
            "cooldown_warn": False,
            "safety_alerts": [],
            "posture_warnings": [],
            "posture_ok": True,
            "grip_scale_warning": "",
            "joint_margin_min_deg": None,
            "joint_margin_worst": None,
            "top_cam_available": False,
            "side_cam_available": False,
            "obs_cams": {
                "top": {"available": False, "age_ms": 0.0},
                "side": {"available": False, "age_ms": 0.0},
            },
            "vision_diag": empty_vision_diag("系统待机中 — 连接 SIM 或 REAL 后开启实时视觉体检"),
            "hw_health": {
                "hw_fault": False,
                "fault_msg": "",
                "follower_ok": False,
                "wrist_cam_ok": False,
                "wrist_cam_age_ms": 0.0,
                "top_cam_ok": False,
                "side_cam_ok": False,
            },
            "sim_has_ball": False,
            "sim_ball_gt_uw_mm": [0.0, 0.0],
            "sim_paddle_grasped": False,
            "sim_handle_dist_mm": 999.0,
            "sim_grasp_hint": "",
            "sim_grasp_state": {"status": "standby", "hint_zh": ""},
            "sim_grasp_tilt_deg": 0.0,
            "sim_torque_cap_nm": 1.348,
            "sim_background": "studio_clean",
            "sim_background_presets": list(SIM_BACKGROUND_PRESETS),
            "last_preflight_verdict": pf.get("verdict") if pf else None,
            "last_preflight_target": pf.get("target") if pf else None,
        }

    def enqueue_command(self, cmd: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            b = self._active
        if b is None:
            msg = "系统处于待机状态：请先在右侧选择 SIM 或 REAL 并通过系统检测点击连接后再操作。"
            return {"ok": False, "msg": msg, "blockers": [msg]}
        return b.enqueue_command(cmd, payload)

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            b = self._active
            pf = self._last_preflight
        if b is None:
            return self._standby_snapshot(pf)
        snap = b.get_snapshot()
        snap["app_version"] = APP_VERSION
        snap["connected"] = True
        snap["can_disconnect"] = True
        snap["can_select_mode"] = False
        snap["supports_mode_switch"] = True
        snap["last_preflight_verdict"] = pf.get("verdict") if pf else None
        snap["last_preflight_target"] = pf.get("target") if pf else snap.get("backend")
        return snap

    def get_jpeg(self, stream: str) -> bytes:
        with self._lock:
            b = self._active
        if b is not None:
            return b.get_jpeg(stream)
        if stream == "wrist":
            return self._standby_jpg_wrist
        if stream == "mujoco":
            return self._standby_jpg_mujoco
        if stream == "side":
            return self._standby_jpg_side
        return self._standby_jpg_top

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            b = self._active
        return b.list_runs() if b is not None else []

    def update_run_note(self, run_id: int, note: str) -> bool:
        with self._lock:
            b = self._active
        return b.update_run_note(run_id, note) if b is not None else False

    def get_run_telemetry(self, run_id: int) -> dict[str, Any] | None:
        with self._lock:
            b = self._active
        return b.get_run_telemetry(run_id) if b is not None else None

    def get_run_video_path(self, run_id: int, stream: str) -> Path | None:
        with self._lock:
            b = self._active
        return b.get_run_video_path(run_id, stream) if b is not None else None
