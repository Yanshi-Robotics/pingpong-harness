"""Single-source-of-truth capability & admission gating for SO-101 5 V RL Harness.

Zero hardware or GUI imports: 100% deterministic & unit-testable.
Both `/api/state` (UI rendering) and `POST /api/cmd` (HTTP 400 enforcement) consume
`evaluate_capabilities()` so frontend and backend can never drift out of sync.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any

from rl_v2.harness.config import ARM_JOINT_LIMITS_DEG, HarnessConfig
from rl_v2.harness.state_machine import HarnessMode


@dataclass
class CapabilityInput:
    backend: str  # "sim" | "real"
    mode: HarnessMode
    torque_enabled: bool
    dry_run: bool
    hw_fault: bool = False
    hw_fault_msg: str = ""
    leader_connected: bool = False
    leader_aligned: bool = False
    leader_max_diff_deg: float | None = None
    leader_worst_joint: str | None = None
    # Grasp & vision
    sim_paddle_grasped: bool = False
    gripper_locked: bool = False
    grip_pct: float = 70.0
    blade_visible: bool = False
    blade_visible_consec: int = 0
    wrist_cam_ok: bool = True
    # Kinematics (always evaluated for blade_center when checking safe RL pose)
    blade_fk: dict[str, float] | None = None
    wrist_flex_deg: float = 0.0
    # 5 V Power & thermal
    min_voltage_v: float = 5.0
    max_temp_c: float = 30.0
    # 3-Step Workflow & Safety Locks (Phase 3 / Phase 4 / v0.4.0)
    workflow_stage: str = "prepare"  # "select_mode" | "prepare" | "rl"
    estop_active: bool = False
    retract_active: bool = False
    lift_active: bool = False
    prepare_started: bool = False
    rl_policy_enabled: bool = False
    # v0.4.0 Prepare 3-Entry + Universal Power-On Gate + Dual RL Mode
    prepare_method: str = "teleop"  # "teleop" (Leader-assisted canonical flow) | legacy "manual"
    rl_task_mode: str = "balance"  # "balance" | "juggle"
    juggle_policy_available: bool = False
    juggle_tape_confirmed: bool = False
    q_deg: tuple[float, ...] | None = None  # Measured 5-joint encoder angles for pre-power-on envelope check
    # Orthogonal State Tree inputs (paddle grasp & RL policy activation)
    had_grasped_paddle: bool = False
    rl_substate: str = ""
    # Stage 1 Pre-Arming Optical FOV Hard Gate (0.0 / False defaults preserve backward compat for mock tests)
    blade_scale_ratio: float = 0.0
    blade_top_clipped: bool = False
    blade_center_y_px: float = 240.0
    juggle_sensor_mode: str = "wrist_only"


@dataclass
class ReadinessCheck:
    key: str
    label: str
    ok: bool
    detail: str


@dataclass
class CapabilityReport:
    gripper_holding: bool
    paddle_grasped: bool
    blade_visible_consec: int
    can_prepare: bool
    prepare_blockers: list[str]
    can_complete_prepare: bool
    complete_prepare_blockers: list[str]
    can_start_rl_mode: bool
    can_cancel_rl_mode: bool
    can_teleop: bool
    teleop_blockers: list[str]
    can_cartesian: bool
    cartesian_blockers: list[str]
    can_level: bool
    level_blockers: list[str]
    can_run_rl: bool
    rl_blockers: list[str]
    rl_readiness_checks: list[ReadinessCheck]
    # v0.4.0 Universal Pre-Power-On Gate & Dual-Mode Admissions
    can_power_on: bool = True
    power_on_blockers: list[str] = field(default_factory=list)
    power_on_checks: list[ReadinessCheck] = field(default_factory=list)
    can_lock_and_lift: bool = False
    lock_and_lift_blockers: list[str] = field(default_factory=list)
    can_start_juggle: bool = False
    juggle_blockers: list[str] = field(default_factory=list)
    start_rl_mode_blockers: list[str] = field(default_factory=list)
    # Orthogonal State Tree outputs (v0.7.0+ unified Teleop flow)
    paddle_grasp_state: str = "NO_PADDLE"  # "NO_PADDLE" | "GRASPING" | "GRASPED" | "GRASPED_OCCLUDED"
    paddle_grasp_label_zh: str = "未持拍 (空爪)"
    policy_activation_state: str = "INACTIVE"  # "INACTIVE" | "PREPARING" | "ACTIVE"
    policy_activation_label_zh: str = "策略未激活"
    rl_launch_ready: bool = False
    rl_launch_blockers: list[str] = field(default_factory=list)
    can_return_to_prepare: bool = False
    optical_fov_ok: bool = True
    optical_fov_blocker: str = ""

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "gripper_holding": self.gripper_holding,
            "paddle_grasped": self.paddle_grasped,
            "paddle_grasp_state": self.paddle_grasp_state,
            "paddle_grasp_label_zh": self.paddle_grasp_label_zh,
            "policy_activation_state": self.policy_activation_state,
            "policy_activation_label_zh": self.policy_activation_label_zh,
            "rl_launch_ready": self.rl_launch_ready,
            "rl_launch_blockers": list(self.rl_launch_blockers),
            "can_return_to_prepare": self.can_return_to_prepare,
            "optical_fov_ok": self.optical_fov_ok,
            "optical_fov_blocker": self.optical_fov_blocker,
            "blade_visible_consec": self.blade_visible_consec,
            "can_prepare": self.can_prepare,
            "prepare_blockers": list(self.prepare_blockers),
            "can_complete_prepare": self.can_complete_prepare,
            "complete_prepare_blockers": list(self.complete_prepare_blockers),
            "can_start_rl_mode": self.can_start_rl_mode,
            "start_rl_mode_blockers": list(self.start_rl_mode_blockers),
            "can_cancel_rl_mode": self.can_cancel_rl_mode,
            "can_teleop": self.can_teleop,
            "teleop_blockers": list(self.teleop_blockers),
            "can_cartesian": self.can_cartesian,
            "cartesian_allowed": self.can_cartesian,  # backwards-compatible alias
            "cartesian_blockers": list(self.cartesian_blockers),
            "can_level": self.can_level,
            "level_blockers": list(self.level_blockers),
            "can_run_rl": self.can_run_rl,
            "rl_blockers": list(self.rl_blockers),
            "rl_readiness_checks": [asdict(c) for c in self.rl_readiness_checks],
            "can_power_on": self.can_power_on,
            "power_on_blockers": list(self.power_on_blockers),
            "power_on_checks": [asdict(c) for c in self.power_on_checks],
            "can_lock_and_lift": self.can_lock_and_lift,
            "lock_and_lift_blockers": list(self.lock_and_lift_blockers),
            "can_start_juggle": self.can_start_juggle,
            "juggle_blockers": list(self.juggle_blockers),
        }


def evaluate_power_on_gate(
    inp: CapabilityInput,
    cfg: HarnessConfig,
    *,
    purpose: str = "auto",  # "auto" | "manual_lift" | "teleop" | "generic"
) -> tuple[bool, list[str], list[ReadinessCheck]]:
    """Universal pre-power-on safety gate checked before ANY motor Torque_Enable=1 command.

    Returns (can_power_on, blockers, checks). If ANY mandatory check fails, torque MUST stay OFF.
    """
    is_sim = str(inp.backend).lower() == "sim"
    eff_purpose = purpose
    if eff_purpose == "auto":
        eff_purpose = "manual_lift" if str(inp.prepare_method).lower() == "manual" else "teleop"

    checks: list[ReadinessCheck] = []
    blockers: list[str] = []

    # 1. Bus & 6/6 Servo Communication Health
    bus_ok = (not inp.hw_fault) and (not inp.dry_run)
    if inp.dry_run:
        bus_detail = "只读体检 (Dry-Run) 禁止上电"
        blockers.append("当前为只读体检模式 (Dry-Run)，严禁舵机上电")
    elif inp.hw_fault:
        bus_detail = f"总线异常: {inp.hw_fault_msg or '串口断连'}"
        blockers.append(f"硬件通信异常（{inp.hw_fault_msg or '串口断连'}），禁止上电")
    else:
        bus_detail = "SIM 虚拟总线正常" if is_sim else "6/6 舵机在线 · 0 故障"
    checks.append(ReadinessCheck("bus_health", "总线与舵机", bus_ok, bus_detail))

    # 2. 5V Rail Voltage & Servo Temperature
    min_v = float(inp.min_voltage_v)
    max_t = float(inp.max_temp_c)
    volt_ok = min_v > float(cfg.rl_min_voltage_v)
    temp_ok = max_t < float(cfg.rl_max_temp_c)
    pwr_ok = volt_ok and temp_ok
    if not volt_ok:
        blockers.append(f"5V 供电电压过低（{min_v:.2f} V ≤ {cfg.rl_min_voltage_v:.1f} V），无法上电")
    if not temp_ok:
        blockers.append(f"舵机温度过高（{max_t:.1f} °C ≥ {cfg.rl_max_temp_c:.0f} °C），无法上电")
    checks.append(ReadinessCheck("power_thermal", "5V 电压/温控", pwr_ok, f"{min_v:.2f} V · {max_t:.1f} °C"))

    # 3. Encoder & Joint Mechanical Envelope Check (allows desk REST wrist_flex up to +112 deg)
    enc_ok = True
    enc_detail = "编码器与限位正常"
    if inp.q_deg is not None:
        if len(inp.q_deg) < 5 or any(not math.isfinite(float(x)) for x in inp.q_deg[:5]):
            enc_ok = False
            enc_detail = "编码器读数异常 (NaN/缺失)"
            blockers.append("舵机编码器读数异常（NaN/缺失），禁止上电")
        else:
            bad: list[str] = []
            names = ("F1肩转", "F2肩抬", "F3肘屈", "F4腕俯", "F5腕转")
            for idx in range(5):
                lo, hi = ARM_JOINT_LIMITS_DEG[idx]
                # Allow resting-on-desk posture tolerance (+28 deg on wrist_flex, +8 deg elsewhere)
                tol_hi = 28.0 if idx == 3 else 8.0
                tol_lo = 8.0
                val = float(inp.q_deg[idx])
                if val < lo - tol_lo or val > hi + tol_hi:
                    bad.append(f"{names[idx]}={val:+.1f}°")
            if bad:
                enc_ok = False
                enc_detail = "越界: " + ", ".join(bad)
                blockers.append(f"关节角度超出安全上电包络（{', '.join(bad)}），请先手动复位")
    checks.append(ReadinessCheck("encoder_bounds", "编码器/限位", enc_ok, enc_detail))

    # 4. E-Stop / Active Motion Lock Check
    state_ok = (not inp.estop_active) and (not inp.retract_active) and (not inp.lift_active)
    if inp.estop_active:
        st_detail = "急停锁存中"
        blockers.append("紧急停止已激活，请先点击「恢复」")
    elif inp.retract_active:
        st_detail = "正在回 REST"
        blockers.append("正在平滑回 REST 位姿中，暂不可上电操作")
    elif inp.lift_active:
        st_detail = "正在平滑抬升中"
        blockers.append("正在执行 Lock & Lift 抬升中")
    else:
        st_detail = "状态就绪 · 无急停"
    checks.append(ReadinessCheck("safety_state", "急停/锁存态", state_ok, st_detail))

    # 5. Wrist Camera Alive
    cam_ok = bool(inp.wrist_cam_ok)
    if not cam_ok:
        blockers.append("腕部摄像头未就绪或断流，无法确认安全视野")
    checks.append(ReadinessCheck("wrist_cam", "腕部摄像头", cam_ok, "画面正常" if cam_ok else "断流/未就绪"))

    # 6. Path-specific Pre-Power-On Prerequisite
    if eff_purpose == "manual_lift":
        # In REAL Manual mode, verify paddle is actually mounted in front of wrist cam (or SIM ready to auto-mount)
        if is_sim:
            mount_ok = True
            mount_detail = "SIM 仿真就绪（点击后自动装拍并慢速抬平）"
        else:
            min_f = max(1, int(cfg.rl_min_blade_consec_frames))
            mount_ok = bool(inp.wrist_cam_ok and int(inp.blade_visible_consec) >= min_f)
            mount_detail = (
                f"红胶皮已入镜 ({min(int(inp.blade_visible_consec), 99)}/{min_f} 帧)"
                if mount_ok
                else f"未检测到红胶皮 ({int(inp.blade_visible_consec)}/{min_f} 帧)"
            )
            if not mount_ok:
                blockers.append("请先在未上电状态下将球拍装入夹爪并使红胶皮进入腕摄画面后再上电抬平")
        checks.append(ReadinessCheck("manual_mount", "装拍入镜确认", mount_ok, mount_detail))
    elif eff_purpose == "teleop":
        ldr_ok = bool(inp.leader_connected)
        checks.append(ReadinessCheck("leader_ready", "主臂遥操链路", ldr_ok, "主臂在线" if ldr_ok else "未接入主臂"))
        if not ldr_ok:
            blockers.append("未检测到主臂 (Leader Arm)，无法启动 Teleop 上电")

    return len(blockers) == 0, blockers, checks


def evaluate_capabilities(inp: CapabilityInput, cfg: HarnessConfig) -> CapabilityReport:
    """Compute unified capability flags, blocker messages, and RL readiness checklist."""
    is_sim = str(inp.backend).lower() == "sim"
    min_blade_frames = max(1, int(cfg.rl_min_blade_consec_frames))
    blade_consec = max(0, int(inp.blade_visible_consec))
    blade_stable = bool(inp.wrist_cam_ok and blade_consec >= min_blade_frames)

    grip_pct_f = float(inp.grip_pct)
    blade_seen = bool(inp.wrist_cam_ok and (inp.blade_visible or blade_stable))
    if is_sim:
        gripper_holding = bool(inp.sim_paddle_grasped)
        paddle_grasped = bool(inp.sim_paddle_grasped)
        if inp.sim_paddle_grasped:
            paddle_grasp_state = "GRASPED" if inp.wrist_cam_ok else "GRASPED_OCCLUDED"
        elif inp.mode == HarnessMode.TELEOP:
            paddle_grasp_state = "GRASPING"
        else:
            paddle_grasp_state = "NO_PADDLE"
    else:
        grip_in_band = float(cfg.real_grip_hold_min_pct) <= grip_pct_f <= float(cfg.real_grip_hold_max_pct)
        gripper_holding = bool(
            grip_in_band or (inp.gripper_locked and grip_pct_f >= float(cfg.real_grip_hold_min_pct))
        )
        paddle_grasped = bool(gripper_holding and blade_stable)
        if gripper_holding and blade_seen:
            paddle_grasp_state = "GRASPED"
        elif gripper_holding and (inp.had_grasped_paddle or inp.gripper_locked or inp.workflow_stage == "rl"):
            paddle_grasp_state = "GRASPED_OCCLUDED"
        elif inp.mode == HarnessMode.TELEOP:
            paddle_grasp_state = "GRASPING"
        else:
            paddle_grasp_state = "NO_PADDLE"

    paddle_grasp_label_zh = {
        "NO_PADDLE": "未持拍 (空爪)",
        "GRASPING": "主臂抓拍中",
        "GRASPED": "已抓握球拍",
        "GRASPED_OCCLUDED": "已持拍 · 视觉遮挡",
    }[paddle_grasp_state]

    rl_sub = str(inp.rl_substate or "").strip().lower()
    if inp.rl_policy_enabled and (rl_sub in ("armed", "active") or inp.mode == HarnessMode.RL_ACTIVE):
        policy_activation_state = "ACTIVE"
        policy_activation_label_zh = "策略激活"
    elif inp.rl_policy_enabled or rl_sub in ("preparing_wait", "moving_to_ready", "sag_cal", "returning_prepare"):
        policy_activation_state = "PREPARING"
        policy_activation_label_zh = "策略未激活，准备中"
    else:
        policy_activation_state = "INACTIVE"
        policy_activation_label_zh = "策略未激活"

    min_v = float(inp.min_voltage_v)
    max_t = float(inp.max_temp_c)
    volt_ok = min_v > float(cfg.rl_min_voltage_v)
    temp_ok = max_t < float(cfg.rl_max_temp_c)
    pwr_ok = volt_ok and temp_ok

    # ---- 0. Universal Pre-Power-On Gate & Can-Prepare Gate ----
    is_manual_prep = str(inp.prepare_method).lower() == "manual"
    can_power_on, power_on_blockers, power_on_checks = evaluate_power_on_gate(inp, cfg, purpose="auto")

    prepare_blockers: list[str] = []
    if inp.workflow_stage != "prepare":
        prepare_blockers.append("当前不在 Prepare Mode")
    if inp.estop_active:
        prepare_blockers.append("紧急停止已激活，请先点击「恢复」")
    if inp.retract_active:
        prepare_blockers.append("正在平滑回 REST 位姿中")
    if inp.lift_active:
        prepare_blockers.append("正在执行 Lock & Lift 抬升中")
    if inp.dry_run:
        prepare_blockers.append("当前为只读体检模式 (Dry-Run)，禁止驱动电机 Prepare")
    if inp.hw_fault:
        prepare_blockers.append(f"硬件通信异常（{inp.hw_fault_msg or '串口断连'}）")
    if not inp.wrist_cam_ok:
        prepare_blockers.append("腕部摄像头未就绪或断流")
    if not volt_ok:
        prepare_blockers.append(f"5V 供电电压过低（{min_v:.2f} V ≤ {cfg.rl_min_voltage_v:.1f} V）")
    if not temp_ok:
        prepare_blockers.append(f"舵机温度过高（{max_t:.1f} °C ≥ {cfg.rl_max_temp_c:.0f} °C）")
    if (not is_manual_prep) and (not inp.leader_connected):
        prepare_blockers.append("未检测到主臂 (Leader Arm)，请接入主臂后重试（或切换 Manual 未上电装拍模式）")
    can_prepare = len(prepare_blockers) == 0

    # Manual -> Lock & Lift to Ready Gate (strictly gated by Universal Pre-Power-On Gate!)
    can_lift_pwr, lift_pwr_blockers, _ = evaluate_power_on_gate(inp, cfg, purpose="manual_lift")
    lock_and_lift_blockers: list[str] = []
    if inp.workflow_stage != "prepare":
        lock_and_lift_blockers.append("当前不在 Prepare Mode")
    if not can_lift_pwr:
        lock_and_lift_blockers.extend(lift_pwr_blockers)
    can_lock_and_lift = len(lock_and_lift_blockers) == 0

    # ---- 1. TELEOP Gate (strictly gated by Universal Pre-Power-On Gate when unpowered!) ----
    teleop_blockers: list[str] = []
    if inp.estop_active:
        teleop_blockers.append("紧急停止已激活，请先点击「恢复」解除急停")
    if inp.retract_active:
        teleop_blockers.append("正在平滑回 REST 位姿中，暂不可切换遥操")
    if inp.lift_active:
        teleop_blockers.append("正在执行 Lock & Lift 抬升中，暂不可切换遥操")
    if inp.workflow_stage == "rl":
        teleop_blockers.append("当前处于 RL 模式，姿态已锁定不可调整（如需重新定位请点「停止并结束」）")
    if inp.dry_run:
        teleop_blockers.append("当前为只读体检模式 (Dry-Run)，禁止驱动电机遥操")
    if inp.hw_fault:
        teleop_blockers.append(f"硬件通信异常（{inp.hw_fault_msg or '串口断连'}），禁止切入遥操")
    if inp.mode == HarnessMode.RL_ACTIVE:
        teleop_blockers.append("当前正在 RL 平衡运行中，请先停止 RL 再切换遥操")
    if not volt_ok:
        teleop_blockers.append(f"5V 供电电压过低（{min_v:.2f} V ≤ {cfg.rl_min_voltage_v:.1f} V），无法上电遥操")
    if not temp_ok:
        teleop_blockers.append(f"舵机温度过高（{max_t:.1f} °C ≥ {cfg.rl_max_temp_c:.0f} °C），无法上电遥操")
    if not inp.leader_connected:
        teleop_blockers.append("未检测到主臂 (Leader Arm)，请先接入主臂并点击重新检测")
    can_teleop = len(teleop_blockers) == 0

    # ---- 1b. Lightweight Finish Preparation Gate (zero heavy tilt/vision wall -> instant HOLD so operator can release Leader!) ----
    complete_prepare_blockers: list[str] = []
    if inp.workflow_stage != "prepare":
        complete_prepare_blockers.append("当前不在 Prepare 阶段")
    if inp.estop_active:
        complete_prepare_blockers.append("紧急停止已激活，请先点击「恢复」")
    if inp.retract_active:
        complete_prepare_blockers.append("正在平滑回 REST 位姿中")
    if inp.dry_run:
        complete_prepare_blockers.append("只读体检模式 (Dry-Run) 不可进入 RL Mode")
    if inp.hw_fault:
        complete_prepare_blockers.append(f"硬件通信异常（{inp.hw_fault_msg or '串口断连'}）")
    if not inp.prepare_started:
        complete_prepare_blockers.append("请先点击「Prepare（主臂遥操）」开始抓拍准备")
    can_complete_prepare = len(complete_prepare_blockers) == 0

    # ---- 1c. RL Mode 2-Button Gates + Lightweight 4-Item Launch Check (Start RL Mode -> Preparing vs Policy Active) ----
    rl_launch_blockers: list[str] = []
    if inp.estop_active:
        rl_launch_blockers.append("紧急停止已激活，请先恢复或回 REST")
    if inp.retract_active:
        rl_launch_blockers.append("正在平滑回 REST 位姿中")
    if inp.dry_run:
        rl_launch_blockers.append("当前为只读体检模式 (Dry-Run)，禁止启动 RL")
    if inp.hw_fault:
        rl_launch_blockers.append(f"硬件通信异常（{inp.hw_fault_msg or '串口断连'}）")
    if not volt_ok:
        rl_launch_blockers.append(f"5V 主轨供电电压过低（{min_v:.2f} V ≤ {cfg.rl_min_voltage_v:.1f} V）")
    if not temp_ok:
        rl_launch_blockers.append(f"舵机温度过高（{max_t:.1f} °C ≥ {cfg.rl_max_temp_c:.0f} °C），请先冷却")
    if not inp.wrist_cam_ok:
        rl_launch_blockers.append("腕部摄像头未就绪或断流")
    if is_sim:
        if not inp.sim_paddle_grasped:
            rl_launch_blockers.append("尚未抓握球拍（请点「返回 Prepare」用主臂夹住球拍）")
        elif not inp.blade_visible:
            rl_launch_blockers.append("腕摄未检测到红胶皮，请调整拍面使其入镜")
    else:
        if not gripper_holding:
            if grip_pct_f < float(cfg.real_grip_hold_min_pct):
                rl_launch_blockers.append(
                    f"检测到空爪闭合（F6={grip_pct_f:.0f}% < {cfg.real_grip_hold_min_pct:.0f}%），请点「返回 Prepare」用主臂夹住球拍"
                )
            else:
                rl_launch_blockers.append(
                    f"夹爪未夹紧球拍（F6={grip_pct_f:.0f}% > {cfg.real_grip_hold_max_pct:.0f}%），请点「返回 Prepare」用主臂夹住球拍"
                )
        if inp.wrist_cam_ok and (not blade_seen):
            rl_launch_blockers.append("腕部摄像头未看到红胶皮，请确认红胶皮面朝向腕摄")

    # Stage 1 Pre-Arming Optical FOV Hard Gate (REAL wrist-only mode when contour metrics are present)
    optical_fov_ok = True
    optical_fov_blocker = ""
    scale_r = float(inp.blade_scale_ratio) if math.isfinite(float(inp.blade_scale_ratio)) else 0.0
    is_wrist_only_mode = (
        str(inp.rl_task_mode).lower() != "juggle"
        or str(getattr(inp, "juggle_sensor_mode", "wrist_only")).lower() == "wrist_only"
    )
    has_optical_metrics = (scale_r > 0.0) or bool(inp.blade_top_clipped)
    if (not is_sim) and is_wrist_only_mode and has_optical_metrics:
        if bool(inp.blade_top_clipped) or (scale_r > 0.0 and (scale_r > 1.24 or scale_r < 0.78)):
            optical_fov_ok = False
            optical_fov_blocker = "拍面过近或远端出画，请回 Prepare 按木柄低位标线重握"
            rl_launch_blockers.append(optical_fov_blocker)

    rl_launch_ready = len(rl_launch_blockers) == 0

    # Keep Start RL Mode button clickable in RL HOLD so clicking immediately runs the lightweight check
    # and reports "策略未激活，准备中" (PREPARING) if not yet ready, rather than silently disabling!
    start_rl_mode_blockers: list[str] = []
    if inp.workflow_stage != "rl":
        start_rl_mode_blockers.append("请先完成 Prepare 并定住进入 RL Mode")
    if inp.estop_active:
        start_rl_mode_blockers.append("紧急停止已激活，请先恢复或回 REST")
    if inp.retract_active:
        start_rl_mode_blockers.append("正在平滑回 REST 位姿中")
    if inp.dry_run:
        start_rl_mode_blockers.append("当前为只读体检模式 (Dry-Run)，禁止启动 RL")
    if inp.hw_fault:
        start_rl_mode_blockers.append(f"硬件通信异常（{inp.hw_fault_msg or '串口断连'}）")
    if not optical_fov_ok and optical_fov_blocker:
        start_rl_mode_blockers.append(optical_fov_blocker)

    juggle_blockers: list[str] = []
    if not inp.juggle_policy_available:
        juggle_blockers.append("颠球专用模型（controller_juggle_v1.pt）尚未加载")
    if not inp.juggle_tape_confirmed:
        juggle_blockers.append("请先勾选确认：已使用静电/防滑胶带加固球拍握柄")
    can_start_juggle = bool(len(start_rl_mode_blockers) == 0 and (not inp.rl_policy_enabled) and len(juggle_blockers) == 0)

    is_juggle_task = str(inp.rl_task_mode).lower() == "juggle"
    if is_juggle_task and juggle_blockers:
        start_rl_mode_blockers = start_rl_mode_blockers + list(juggle_blockers)
    can_start_rl_mode = can_start_juggle if is_juggle_task else bool(len(start_rl_mode_blockers) == 0 and (not inp.rl_policy_enabled))
    can_cancel_rl_mode = bool(
        inp.workflow_stage == "rl"
        and (not inp.estop_active)
        and (not inp.retract_active)
        and (inp.rl_policy_enabled or inp.lift_active)
    )
    can_return_to_prepare = bool(
        inp.workflow_stage == "rl"
        and (not inp.dry_run)
        and (not inp.hw_fault)
        and (not inp.estop_active)
        and (not inp.retract_active)
        and inp.mode != HarnessMode.RL_ACTIVE
    )

    # ---- 2. Cartesian Micro-Nudge Gate (HOLD-only in Prepare Mode) ----
    cartesian_blockers: list[str] = []
    if inp.estop_active:
        cartesian_blockers.append("紧急停止已激活，请先点击「恢复」解除急停")
    if inp.retract_active:
        cartesian_blockers.append("正在平滑回 REST 位姿中，暂不可笛卡尔微调")
    if inp.workflow_stage == "rl":
        cartesian_blockers.append("当前处于 RL 模式，姿态已锁定不可调整（如需重新定位请点「停止并结束」）")
    if inp.dry_run:
        cartesian_blockers.append("当前为只读体检模式 (Dry-Run)，禁止笛卡尔运动")
    if inp.hw_fault:
        cartesian_blockers.append(f"硬件通信异常（{inp.hw_fault_msg or '串口断连'}），禁止笛卡尔运动")
    if inp.mode != HarnessMode.HOLD:
        cartesian_blockers.append(f"笛卡尔微调仅在原地定住 (HOLD) 态可用（当前为 {inp.mode.value}）")
    elif not inp.torque_enabled:
        cartesian_blockers.append("舵机尚未上电定住，请先点击「原地定住 HOLD」")
    can_cartesian = len(cartesian_blockers) == 0

    # ---- 3. Paddle Leveling / Blade Tilt Gate (HOLD + Grasped!) ----
    level_blockers: list[str] = list(cartesian_blockers)
    if not paddle_grasped:
        if is_sim:
            level_blockers.append("未持拍：请先用主臂抓取桌面球拍（或点击「🏓 快捷持拍」）后再调平拍面")
        elif not gripper_holding:
            level_blockers.append(
                f"未持拍：夹爪未锁紧且开度 {inp.grip_pct:.0f}% > {cfg.real_grip_hold_max_pct:.0f}%，请先夹紧球拍"
            )
        elif not inp.wrist_cam_ok:
            level_blockers.append("腕部摄像头断流，无法确认已持拍")
        else:
            level_blockers.append(
                f"红胶皮尚未稳定入镜（{blade_consec}/{min_blade_frames} 帧），请确认已夹紧球拍并让红胶皮入镜"
            )
    can_level = len(level_blockers) == 0

    # ---- 4. Strict RUN RL Admission Gate (5 Mandatory Checks) ----
    rl_blockers: list[str] = []
    checks: list[ReadinessCheck] = []

    # Check 4.1: HOLD + Torque + Non-dry-run + No HW fault + Not E-Stopped/Retracting
    hold_ok = (
        (not inp.dry_run)
        and (not inp.hw_fault)
        and (not inp.estop_active)
        and (not inp.retract_active)
        and (inp.mode == HarnessMode.HOLD)
        and bool(inp.torque_enabled)
    )
    if hold_ok:
        hold_detail = "HOLD 定住 · 力矩已上电"
    elif inp.estop_active:
        hold_detail = "急停锁存中"
        rl_blockers.append("紧急停止已激活，请先点击「恢复」")
    elif inp.retract_active:
        hold_detail = "正在回 REST"
        rl_blockers.append("正在平滑回 REST 位姿中")
    elif inp.dry_run:
        hold_detail = "只读体检 (Dry-Run) 禁止 RL"
        rl_blockers.append("当前为只读体检模式 (Dry-Run)，禁止启动 RL")
    elif inp.hw_fault:
        hold_detail = "硬件通信故障"
        rl_blockers.append(f"硬件通信异常（{inp.hw_fault_msg or '串口断连'}），禁止启动 RL")
    elif inp.mode != HarnessMode.HOLD:
        hold_detail = f"当前为 {inp.mode.value}，须先切 HOLD"
        rl_blockers.append(f"必须先处于原地定住 (HOLD) 态才可开启 RL（当前为 {inp.mode.value}）")
    else:
        hold_detail = "力矩未上电"
        rl_blockers.append("舵机力矩未上电，请先点击「原地定住 HOLD」")
    checks.append(ReadinessCheck("hold_mode", "定住上电", hold_ok, hold_detail))

    # Check 4.2: Paddle grasped (Sim: sim_paddle_grasped; Real: GripperGuard locked or grip <= 45%)
    if is_sim:
        grasp_ok = bool(inp.sim_paddle_grasped)
        grasp_detail = "已物理夹紧球拍" if grasp_ok else "未持拍（请抓起球拍或点「🏓 快捷持拍」）"
        if not grasp_ok:
            rl_blockers.append("尚未持拍：请先通过遥操夹起球拍（或点击「🏓 快捷持拍」）")
    else:
        grasp_ok = gripper_holding
        if inp.gripper_locked and grip_pct_f >= float(cfg.real_grip_hold_min_pct):
            grasp_detail = f"F6 咬合锁定 ({inp.grip_pct:.0f}%)"
        elif grasp_ok:
            grasp_detail = f"夹爪已夹持 ({inp.grip_pct:.0f}% ∈ [{cfg.real_grip_hold_min_pct:.0f}%, {cfg.real_grip_hold_max_pct:.0f}%])"
        elif grip_pct_f < float(cfg.real_grip_hold_min_pct):
            grasp_detail = f"空爪闭合 ({inp.grip_pct:.0f}% < {cfg.real_grip_hold_min_pct:.0f}%)"
            rl_blockers.append(
                f"尚未持拍：空爪闭合（F6={inp.grip_pct:.0f}% < {cfg.real_grip_hold_min_pct:.0f}%）"
            )
        else:
            grasp_detail = f"未夹紧 ({inp.grip_pct:.0f}% > {cfg.real_grip_hold_max_pct:.0f}%)"
            rl_blockers.append(
                f"尚未持拍：夹爪未锁紧且开度 {inp.grip_pct:.0f}% > {cfg.real_grip_hold_max_pct:.0f}%"
            )
    checks.append(ReadinessCheck("paddle_grasped", "已持拍", grasp_ok, grasp_detail))

    # Check 4.3: Red rubber visible >= 5 consecutive frames (& live wrist camera)
    if not inp.wrist_cam_ok:
        vis_ok = False
        vis_detail = "腕摄断流"
        rl_blockers.append("腕部摄像头断流，无法检测红胶皮")
    elif blade_stable:
        vis_ok = True
        vis_detail = f"已稳定锁定 ({min(blade_consec, 99)}/{min_blade_frames} 帧)"
    else:
        vis_ok = False
        vis_detail = f"红胶皮 {blade_consec}/{min_blade_frames} 帧"
        rl_blockers.append(f"红胶皮未连续稳定入镜（当前 {blade_consec}/{min_blade_frames} 帧）")
    checks.append(ReadinessCheck("blade_visible", "红胶皮入镜", vis_ok, vis_detail))

    # Check 4.4: Safe working pose (tilt <= 15 deg, z >= 120 mm, wrist_flex <= 85 deg)
    wf = float(inp.wrist_flex_deg)
    if not grasp_ok or inp.blade_fk is None:
        pose_ok = False
        pose_detail = f"需持拍抬高 ≥{cfg.rl_min_blade_z_mm:.0f}mm · 倾角 ≤{cfg.rl_max_tilt_deg:.0f}°"
        if wf > cfg.rl_max_wrist_flex_deg:
            rl_blockers.append(f"腕俯角超限 (wrist_flex {wf:.1f}° > {cfg.rl_max_wrist_flex_deg:.0f}°)")
        else:
            rl_blockers.append(
                f"未处于安全持拍工作位姿（须持拍抬高 ≥ {cfg.rl_min_blade_z_mm:.0f} mm 且拍面倾角 ≤ {cfg.rl_max_tilt_deg:.0f}°）"
            )
    else:
        tilt = float(inp.blade_fk.get("total_tilt_deg", 999.0))
        z_mm = float(inp.blade_fk.get("z_mm", -999.0))
        pose_issues: list[str] = []
        if tilt > cfg.rl_max_tilt_deg:
            pose_issues.append(f"倾角 {tilt:.1f}° > {cfg.rl_max_tilt_deg:.0f}°")
            rl_blockers.append(f"拍面倾角过大（{tilt:.1f}° > {cfg.rl_max_tilt_deg:.0f}°，请先调平拍面）")
        if z_mm < cfg.rl_min_blade_z_mm:
            pose_issues.append(f"高度 {z_mm:.0f}mm < {cfg.rl_min_blade_z_mm:.0f}mm")
            rl_blockers.append(f"拍面高度过低（z = {z_mm:.0f} mm < {cfg.rl_min_blade_z_mm:.0f} mm，请抬离桌面）")
        if wf > cfg.rl_max_wrist_flex_deg:
            pose_issues.append(f"腕俯 {wf:.1f}° > {cfg.rl_max_wrist_flex_deg:.0f}°")
            rl_blockers.append(f"腕俯角超限（wrist_flex = {wf:.1f}° > {cfg.rl_max_wrist_flex_deg:.0f}°）")
        pose_ok = len(pose_issues) == 0
        pose_detail = (
            f"倾角 {tilt:.1f}° · 高度 {z_mm:.0f}mm · 腕俯 {wf:.0f}°"
            if pose_ok
            else " · ".join(pose_issues)
        )
    checks.append(ReadinessCheck("safe_pose", "安全位姿", pose_ok, pose_detail))

    # Check 4.5: 5V power & thermal health (min_v > 4.4V, max_temp < 55C)
    min_v = float(inp.min_voltage_v)
    max_t = float(inp.max_temp_c)
    volt_ok = min_v > float(cfg.rl_min_voltage_v)
    temp_ok = max_t < float(cfg.rl_max_temp_c)
    pwr_ok = volt_ok and temp_ok
    if not volt_ok:
        rl_blockers.append(f"5V 供电电压过低（{min_v:.2f} V ≤ {cfg.rl_min_voltage_v:.1f} V）")
    if not temp_ok:
        rl_blockers.append(f"舵机温度过高（{max_t:.1f} °C ≥ {cfg.rl_max_temp_c:.0f} °C，请先冷却）")
    pwr_detail = f"{min_v:.2f} V · {max_t:.1f} °C"
    checks.append(ReadinessCheck("power_thermal", "5V 供电/温控", pwr_ok, pwr_detail))

    if has_optical_metrics and (not is_sim) and is_wrist_only_mode:
        opt_detail = (
            f"比例 {scale_r:.2f}x · 完整入画"
            if optical_fov_ok
            else f"比例 {scale_r:.2f}x" + (" · 远端出画" if inp.blade_top_clipped else " · 超出 [0.78, 1.24]")
        )
        checks.append(ReadinessCheck("optical_fov", "拍面光学视野", optical_fov_ok, opt_detail))
        if not optical_fov_ok and optical_fov_blocker:
            rl_blockers.append(optical_fov_blocker)

    can_run_rl = len(rl_blockers) == 0

    return CapabilityReport(
        gripper_holding=gripper_holding,
        paddle_grasped=paddle_grasped,
        blade_visible_consec=blade_consec,
        can_prepare=can_prepare,
        prepare_blockers=prepare_blockers,
        can_complete_prepare=can_complete_prepare,
        complete_prepare_blockers=complete_prepare_blockers,
        can_start_rl_mode=can_start_rl_mode,
        can_cancel_rl_mode=can_cancel_rl_mode,
        can_teleop=can_teleop,
        teleop_blockers=teleop_blockers,
        can_cartesian=can_cartesian,
        cartesian_blockers=cartesian_blockers,
        can_level=can_level,
        level_blockers=level_blockers,
        can_run_rl=can_run_rl,
        rl_blockers=rl_blockers,
        rl_readiness_checks=checks,
        can_power_on=can_power_on,
        power_on_blockers=power_on_blockers,
        power_on_checks=power_on_checks,
        can_lock_and_lift=can_lock_and_lift,
        lock_and_lift_blockers=lock_and_lift_blockers,
        can_start_juggle=can_start_juggle,
        juggle_blockers=juggle_blockers,
        start_rl_mode_blockers=start_rl_mode_blockers,
        paddle_grasp_state=paddle_grasp_state,
        paddle_grasp_label_zh=paddle_grasp_label_zh,
        policy_activation_state=policy_activation_state,
        policy_activation_label_zh=policy_activation_label_zh,
        rl_launch_ready=rl_launch_ready,
        rl_launch_blockers=rl_launch_blockers,
        can_return_to_prepare=can_return_to_prepare,
        optical_fov_ok=optical_fov_ok,
        optical_fov_blocker=optical_fov_blocker,
    )
