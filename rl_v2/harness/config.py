"""Configuration and path discovery for the SO-101 5 V RL Balancing Harness."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
import sys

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

    # Frozen RL + Vision artifacts
    weights_dir: Path = field(default_factory=resolve_default_weights_dir)
    juggle_weights_dir: Path | None = None  # Optional isolated V1 juggling policy directory
    mapper_type: str = "poly2"  # "poly2" | "mlp" | "cnn_v3"
    cnn_ball_thresh: float = 0.85  # Real-video calibrated VisionNet V3 threshold (0% FSM false-arm on 474 glare frames, 100% SIM 6-bg recall)
    prepare_method: str = "teleop"  # "manual" (unpowered mounting, Web UI / app default) | "teleop" (legacy default)
    rl_task_mode: str = "balance"  # "balance" (V3 quiet-5V, no tape) | "juggle" (5-15 cm balance-first tapping, tape required)
    juggle_rhythm: str = "steady_pop"  # "steady_pop" (balance->pop->catch->rebalance) | "rhythm_juggle" (continuous + auto-balance rescue)
    juggle_sensor_mode: str = "wrist_only"  # "wrist_only" | "wrist_top_fusion"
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
    arm_kp: int = 32
    arm_kd: int = 32
    gripper_kp: int = 16
    gripper_torque_limit: int = 300

    # RL Trigger & Safety Guardrails
    teleop_max_align_deg: float = 15.0  # Pure FSM default; interactive Start Teleop uses smooth soft-catchup
    teleop_soft_catchup_deg_per_tick: float = 1.2  # <= 36 deg/s smooth leader catch-up (zero snap, zero alignment deadlock)
    action_scale_rad: float = 0.04
    sag_cal_s: float = 0.8  # Static gravity-sag feed-forward calibration inside RL_ARMED
    arm_consec_frames: int = 2  # Bounce-tolerant leaky trigger (2 detections reject 1-frame glare, fast catch on drops)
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
    cooldown_warn_s: float = 240.0  # 4-min elevated-torque duty-cycle warning

    # Prepare & RL Safety Guardrails (Single Source of Truth)
    rl_min_blade_consec_frames: int = 5
    rl_max_tilt_deg: float = 6.0  # Advisory / legacy run_rl tilt bound
    rl_min_blade_z_mm: float = 140.0
    rl_max_wrist_flex_deg: float = 85.0
    rl_min_voltage_v: float = 4.4
    rl_max_temp_c: float = 55.0
    real_grip_hold_max_pct: float = 45.0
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
        for cand in (
            self.weights_dir / "vision_net_v3.pt",
            REPO_ROOT / "rl_v2" / "outputs" / "v3_20261209" / "weights_v3" / "vision_net_v3.pt",
            REPO_ROOT / "rl_v2" / "outputs" / "v3_20261209" / "state_backup" / "artifacts" / "vision_models" / "vision_net_v3.pt",
            REPO_ROOT / "rl_v2" / "outputs" / "v3_20261209" / "vision_models" / "vision_net_v3.pt",
        ):
            if cand.is_file():
                return cand
        return self.weights_dir / "vision_net_v3.pt"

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
