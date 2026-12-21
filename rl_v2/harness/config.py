"""Configuration and path discovery for the SO-101 5 V RL Balancing Harness."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLED_WEIGHTS_DIR = REPO_ROOT / "rl_v2" / "weights"
DEFAULT_RUNS_ROOT = REPO_ROOT / "runs_local"
DEFAULT_SCENE_XML = REPO_ROOT / "real2sim" / "assets" / "scene_cn2_direct_grasp.xml"
DEFAULT_SIM_SCENE_XML = REPO_ROOT / "real2sim" / "assets" / "scene_sim_interactive.xml"
DEFAULT_CN2_CONFIG = REPO_ROOT / "configs" / "cn2_paddle_default.json"
# Calibrated SO-101 REST pose matching physical Leader arm resting on desk (all 5 joints within <=10 deg!)
SIM_REST_Q_DEG: tuple[float, float, float, float, float] = (0.9, -100.5, 94.0, 74.0, 6.0)
SIM_REST_GRIP_PCT: float = 70.0
# Calibrated SO-101 physical/software joint limits (deg) matching scene_cn2_direct_grasp.xml & gripper_guard.py
ARM_JOINT_LIMITS_DEG: tuple[tuple[float, float], ...] = (
    (-113.6, 113.6),  # shoulder_pan  (+-1.983154 rad)
    (-101.0, 101.0),  # shoulder_lift (+-1.763742 rad)
    (-96.8, 96.8),    # elbow_flex    (+-1.690000 rad)
    (-90.0, 85.0),    # wrist_flex    (software soft stop matching env_cn2 & gripper_guard)
    (-175.0, 175.0),  # wrist_roll    (STS3215 Position Mode non-wrapping seam guard)
)


def default_follower_port() -> str:
    if sys.platform.startswith("linux"):
        return "/dev/ttyACM0"
    if sys.platform == "win32":
        return "COM3"
    return ""


def default_leader_port() -> str:
    if sys.platform.startswith("linux"):
        return "/dev/ttyACM1"
    if sys.platform == "win32":
        return "COM4"
    return ""


def resolve_default_weights_dir() -> Path:
    env_dir = os.environ.get("SO101_WEIGHTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    if (DEFAULT_BUNDLED_WEIGHTS_DIR / "controller_v2.pt").is_file():
        return DEFAULT_BUNDLED_WEIGHTS_DIR
    cwd_weights = Path.cwd() / "rl_v2" / "weights"
    if (cwd_weights / "controller_v2.pt").is_file():
        return cwd_weights
    return DEFAULT_BUNDLED_WEIGHTS_DIR


def resolve_local_v3_weights_dir(repo_root: Path = REPO_ROOT) -> Path | None:
    """Return local V3 Quiet-5V weights directory if trained artifacts exist on disk (gitignored)."""
    cand = repo_root / "rl_v2" / "outputs" / "v3_20261209" / "weights_v3"
    if (cand / "controller_v2.pt").is_file():
        return cand
    return None


def resolve_runtime_weights_dir(explicit_dir: Path | None = None, repo_root: Path = REPO_ROOT) -> Path:
    """Resolve CLI startup weights dir: explicit arg > SO101_WEIGHTS_DIR > local V3 Quiet-5V > bundled V2.1."""
    if explicit_dir is not None:
        return Path(explicit_dir).expanduser()
    env_dir = os.environ.get("SO101_WEIGHTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    v3_dir = resolve_local_v3_weights_dir(repo_root=repo_root)
    if v3_dir is not None:
        return v3_dir
    return resolve_default_weights_dir()


def resolve_vision_net_v3_path(weights_dir: Path, repo_root: Path = REPO_ROOT) -> Path:
    """Locate VisionNet V3 weights across the active weights dir and local V3 training outputs."""
    for cand in (
        weights_dir / "vision_net_v3.pt",
        repo_root / "rl_v2" / "outputs" / "v3_20261209" / "weights_v3" / "vision_net_v3.pt",
        repo_root / "rl_v2" / "outputs" / "v3_20261209" / "state_backup" / "artifacts" / "vision_models" / "vision_net_v3.pt",
        repo_root / "rl_v2" / "outputs" / "v3_20261209" / "vision_models" / "vision_net_v3.pt",
    ):
        if cand.is_file():
            return cand
    return weights_dir / "vision_net_v3.pt"


def resolve_runtime_mapper_type(
    requested: str,
    *,
    weights_dir: Path,
    repo_root: Path = REPO_ROOT,
) -> str:
    """Resolve `auto` mapper to `cnn_v3` when VisionNet V3 is available locally, else `poly2` / `mlp`."""
    req = str(requested or "auto").strip().lower()
    if req in ("poly2", "mlp", "cnn_v3", "cnn_v4"):
        return req
    if resolve_vision_net_v3_path(weights_dir, repo_root=repo_root).is_file():
        return "cnn_v3"
    if (weights_dir / "poly2_mapper.json").is_file():
        return "poly2"
    return "mlp"


def resolve_default_session_dir(mode: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "real" if mode == "real" else "sim"
    env_runs = os.environ.get("SO101_RUNS_DIR", "").strip()
    root = Path(env_runs).expanduser() if env_runs else DEFAULT_RUNS_ROOT
    return root / f"{prefix}_{stamp}"


@dataclass
class HarnessConfig:
    mode: str = "sim"  # "sim" | "real"
    dry_run: bool = False  # Real mode only: read-only, torque untouched, zero motor writes
    host: str = "127.0.0.1"
    port: int = 8180
    fps: float = 30.0
    teleop_fps: float = 60.0  # Dedicated fast 60 Hz motor loop in TELEOP (matches lerobot-teleoperate; RL/HOLD remain 30 Hz)
    real_bus_latency_timer_ms: float = 5.0  # Cuts scservo_sdk busy-spin packet timeout from 34 ms -> 12 ms on Linux cdc_acm

    # Frozen RL + Vision artifacts
    weights_dir: Path = field(default_factory=resolve_default_weights_dir)
    juggle_weights_dir: Path | None = None  # Optional isolated V1 juggling policy directory
    mapper_type: str = "poly2"  # "poly2" | "mlp" | "cnn_v3" | "cnn_v4"
    cnn_ball_thresh: float = 0.85  # Legacy single VisionNet V3 threshold (CLI compat)
    cnn_ball_thresh_arm: float = 0.82  # Stage 2 hysteresis arming threshold in RL_ARMED
    cnn_ball_thresh_track: float = 0.58  # Stage 2 hysteresis tracking retention threshold in RL_ACTIVE
    cam_exposure_abs: int = 42  # Stage 0 V4L2 manual short exposure (~4.2 ms, eliminates motion blur)
    prepare_method: str = "teleop"  # "manual" (unpowered mounting, Web UI / app default) | "teleop" (legacy default)
    rl_task_mode: str = "balance"  # "balance" (V3 quiet-5V, no tape) | "juggle" (5-15 cm balance-first tapping, tape required)
    juggle_rhythm: str = "steady_pop"  # "steady_pop" (balance->pop->catch->rebalance) | "rhythm_juggle" (continuous + auto-balance rescue)
    juggle_sensor_mode: str = "wrist_only"  # "wrist_only" | "wrist_top_fusion"
    juggle_controller_mode: str = "smooth_task_juggle"  # "smooth_task_juggle" (5-phase operational-space) | "ppo_juggle"
    bench_calib_path: Path = field(default_factory=lambda: REPO_ROOT / "runs_local" / "bench_level_calib.json")
    scene_xml: Path = DEFAULT_SCENE_XML
    sim_scene_xml: Path = DEFAULT_SIM_SCENE_XML
    cn2_config: Path = DEFAULT_CN2_CONFIG
    session_dir: Path | None = None

    # Real hardware arguments (used when mode == "real")
    follower_port: str = field(default_factory=default_follower_port)
    leader_port: str = field(default_factory=default_leader_port)
    follower_id: str = "so101-follower"
    leader_id: str = "so101-leader"
    follower_calibration_dir: Path | None = None
    leader_calibration_dir: Path | None = None
    cameras_json: Path | None = None
    # Unified STS3215 servo register profile (P=32, D=32 across all 5 arm joints in all modes)
    arm_kp: int = 32
    arm_kd: int = 32
    gripper_kp: int = 16
    gripper_torque_limit: int = 300
    smooth_arm_kp: int = 32
    smooth_arm_kd: int = 32
    smooth_wrist_kp: int = 32
    smooth_wrist_kd: int = 32
    smooth_arm_acc: int = 80
    smooth_wrist_acc: int = 80

    # Balance controller selection & Smooth 2-DoF 3-State EKF + Smith Predictor tuning
    balance_controller_mode: str = "ppo"  # "ppo" | "smooth_2dof_kf" | "wrist_2dof_residual"
    residual_gain: float = 1.0  # Stage 5 residual-RL ramp scale in [0.0, 1.0] (0.0 = pure SmoothWristPD base)
    smooth_vis_lag_steps: int = 2
    smooth_act_lag_steps: int = 3
    smooth_tau_pred_s: float = 0.068
    smooth_max_tilt_deg: float = 17.0
    smooth_max_int_deg: float = 8.5
    smooth_lpf_alpha: float = 1.0  # Post-lead heavy LPF removed (1.0 = zero extra phase lag)
    smooth_max_rate_deg_s: float = 180.0

    # RL Trigger & Safety Guardrails
    teleop_max_align_deg: float = 15.0  # Pure FSM default; interactive Start Teleop uses smooth soft-catchup
    teleop_soft_catchup_deg_per_tick: float = 3.0  # 90 deg/s offset-decay catch-up at 30 Hz ref (dt-scaled at 60 Hz; zero lag trap)
    action_scale_rad: float = 0.04
    sag_cal_s: float = 0.45  # Active 0.45 s closed-loop Pre-RL gravity-sag nulling inside RL_ARMED
    arm_consec_frames: int = 2  # Bounce-tolerant leaky trigger (2 detections reject 1-frame glare, fast catch on drops)
    # Real-hardware hand-clearance arming guard (prevents RL firing while fingers are still placing the ball):
    # None -> auto-enabled in mode=="real", disabled in mode=="sim" (preserves all SIM drop-catch tests!)
    arm_hand_clearance_enabled: bool | None = None
    real_arm_consec_frames: int = 3  # Require 3 settled fresh frames (~100 ms) with dual-threshold hysteresis
    arm_settle_max_step_mm: float = 18.0  # Max per-frame ball jump during arming stability window
    arm_max_radius_mm: float = 68.0  # Safe inner blade radius for hand-clearance arming
    grip_scale_warn_ratio: float = 1.32  # Non-blocking advisory threshold when clamped too near blade neck
    lost_drop_frames: int = 8  # Steady-state missed frames (0.27 s) -> immediate HOLD
    catch_window_s: float = 1.2  # Initial post-drop bounce-catching window
    catch_lost_drop_frames: int = 12  # Bounce occlusion grace (0.40 s) during initial catch window
    catch_max_pos_jump_norm: float = 0.22  # Rate-limits single-frame monocular bounce parallax jumps
    max_ball_dist_mm: float = 84.0  # True CN-2 blade contour + lower-shoulder ceiling (replaces legacy 68 mm circle)
    max_dev_deg: float = 35.0  # Max gravity-bearing joint excursion from q_hold (all 5 joints hard-clamped to ARM_JOINT_LIMITS_DEG)
    max_pan_dev_deg: float = 60.0  # Wider lateral shoulder_pan excursion (zero gravity torque) for horizontal ball recovery
    posture_warn_tilt_deg: float = 5.0  # Non-blocking Prepare advisory blade-tilt threshold
    posture_warn_joint_margin_deg: float = 8.0  # Non-blocking Prepare advisory hard-stop margin threshold
    # Prepare Complete automatic smooth wrist-only leveling (zero extra UI buttons, zero shoulder motion)
    prepare_auto_level_on_complete: bool = True
    prepare_auto_level_deadband_deg: float = 2.0  # <= 2 deg already level -> skip ramp (0 ms)
    prepare_auto_level_max_tilt_deg: float = 25.0  # > 25 deg extreme tilt -> skip & warn
    prepare_auto_level_min_z_mm: float = 115.0  # Desk clearance floor required before AND after leveling
    prepare_auto_level_max_wrist_delta_deg: float = 25.0
    prepare_auto_level_max_speed_rad_s: float = 0.35  # <= 20 deg/s smooth cosine ramp
    max_rl_s: float = 30.0  # Thermal safety cap per continuous balance run
    max_juggle_s: float = 20.0  # Stricter 5V thermal safety cap per continuous juggling run
    lift_max_step_deg_per_tick: float = 0.8  # <= 24 deg/s smooth anti-scrape Lock & Lift to Ready
    juggle_lock_dist_mm: float = 22.0  # Max center radius before balance-first juggling launches a tap
    juggle_lock_vel_mps: float = 0.08  # Max horizontal ball speed before launching a tap
    juggle_lock_hold_s: float = 0.20  # Continuous calm center hold before handing off (prevents arm drift!)
    juggle_rescue_dist_mm: float = 55.0  # Rhythm-juggle settled-on-rubber drift threshold triggering V3 Balance rescue
    juggle_flight_grace_frames: int = 22  # 0.73 s blind-flight grace (covers <= 15 cm bounce flight above wrist FOV)
    auto_stop_at_10s: bool = False  # If True, stop automatically upon reaching 10.0 s PASS
    temp_warn_c: float = 52.0
    temp_stop_c: float = 58.0
    volt_warn_v: float = 4.5
    volt_stop_v: float = 4.2
    volt_hard_stop_v: float = 3.8  # Immediate 1-tick brownout stop on true rail collapse (< 3.8 V)
    volt_stop_consec_ticks: int = 18  # ~0.6 s debounce (3 voltage polls @ 5 Hz) for [3.8, 4.2) V transient dips
    gripper_min_voltage_v: float = 3.6  # Option A: daisy-chain-tip ID 6 (current-limited gripper) hard floor
    cooldown_warn_s: float = 240.0  # 4-min elevated-torque duty-cycle warning

    # Prepare & RL Safety Guardrails (Single Source of Truth)
    rl_min_blade_consec_frames: int = 5
    rl_max_tilt_deg: float = 6.0  # Advisory / legacy run_rl tilt bound
    rl_min_blade_z_mm: float = 140.0
    rl_max_wrist_flex_deg: float = 85.0
    rl_min_voltage_v: float = 4.4
    rl_max_temp_c: float = 55.0
    real_grip_hold_min_pct: float = 7.0  # Rejects empty closed jaws (0-6%, e.g. F6=1%); matches GripperGuardConfig
    real_grip_hold_max_pct: float = 55.0  # Covers bare & tape-wrapped CN-2 CS handles while well below 70% open jaws
    start_rl_ready_skip_tol_deg: float = 6.0  # Skip redundant move-to-ready when already within <=6 deg of target
    prepare_auto_rl_hold_s: float = 0.8  # Retained for config compatibility (Prepare -> RL is now explicit via Prepare Complete)
    prepare_max_joint_vel_deg_s: float = 8.0
    rl_auto_rearm_cooldown_s: float = 0.6  # Clean empty-blade settle after smoothly returning to q_prepare_deg

    # Sim sandbox defaults
    sim_start_pose: str = "rest"  # "rest" (default: matches resting physical Leader + free paddle on desk) | "ready"
    sim_dr_scale: float = 0.0
    sim_latency: int = 2
    sim_seed: int = 777001

    @property
    def controller_path(self) -> Path:
        return self.weights_dir / "controller_v2.pt"

    @property
    def poly2_path(self) -> Path:
        return self.weights_dir / "poly2_mapper.json"

    @property
    def mlp_path(self) -> Path:
        return self.weights_dir / "estimator_v2.pt"

    @property
    def vision_net_v3_path(self) -> Path:
        return resolve_vision_net_v3_path(self.weights_dir, repo_root=REPO_ROOT)

    @property
    def juggle_controller_path(self) -> Path:
        cands: list[Path] = []
        if self.juggle_weights_dir is not None:
            cands.append(self.juggle_weights_dir / "controller_juggle_v2_gru.pt")
            cands.append(self.juggle_weights_dir / "controller_juggle_v1.pt")
            cands.append(self.juggle_weights_dir / "best.pt")
        cands.extend(
            [
                REPO_ROOT / "rl_v2" / "outputs" / "v070_models_20261211" / "weights_v070" / "controller_juggle_v2_gru.pt",
                self.weights_dir / "controller_juggle_v1.pt",
                REPO_ROOT / "rl_v2" / "outputs" / "juggle_v1_20261210" / "weights_juggle" / "controller_juggle_v1.pt",
                REPO_ROOT / "rl_v2" / "outputs" / "juggle_v1_20261210" / "state_backup" / "artifacts" / "juggle_ppo" / "cn2_juggle_v1" / "best.pt",
            ]
        )
        for cand in cands:
            if cand.is_file():
                return cand
        return REPO_ROOT / "rl_v2" / "outputs" / "juggle_v1_20261210" / "weights_juggle" / "controller_juggle_v1.pt"

    def ensure_session_dir(self) -> Path:
        if self.session_dir is None:
            self.session_dir = resolve_default_session_dir(self.mode)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        return self.session_dir


def effective_rail_min_voltage(voltage_v: Any, cfg: HarnessConfig) -> float:
    """Option A single-source rail voltage evaluator.

    Tracks the minimum across load-bearing arm joints (IDs 1..5). Only folds in
    daisy-chain-tip gripper ID 6 when it drops below `cfg.gripper_min_voltage_v`
    (3.6 V), preventing transient end-of-chain cable drop on the current-limited
    gripper from tripping false brownouts while the 5V arm rail sits at 5.2 V.
    """
    vals = [float(x) for x in voltage_v] if voltage_v is not None else []
    if not vals:
        return 0.0
    arm_vals = [v for v in vals[:5] if v > 0.5]
    arm_min = min(arm_vals) if arm_vals else min(vals)
    if len(vals) >= 6 and vals[5] > 0.5 and vals[5] < float(cfg.gripper_min_voltage_v):
        return min(arm_min, vals[5])
    return arm_min
