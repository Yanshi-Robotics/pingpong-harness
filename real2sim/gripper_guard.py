"""Four-layer motor protection and reliable STS3215 bus helpers for SO-101 5 V hardware.

Reusable across:
  1. Real2Sim calibration teleoperation (record_calibration_teleop.py)
  2. VLA tabletop paddle picking inference
  3. 5 V RL ping-pong balancing deployment (rl_v2/harness)

Layers:
  1. Hardware register protection: read-before-write EEPROM sync (zero redundant flash
     writes, explicit Lock=0/1 handling, never auto-enabling torque before Goal_Position
     is ACK-latched), F1-F5 crisp P=32/D=32, F6 derated P=16/Torque_Limit=300, and
     staggered per-motor torque-on with RX+TX buffer flush, retries, and atomic rollback.
  2. Software AdaptiveGripperGuard: detects physical stall against the paddle handle
     (cmd < state - trigger_gap & |vel| < max_stall_vel for >= hold_s, or decoded load)
     across the full handle seating band [7%, 45%] and clamps to (state - bite_margin),
     eliminating sustained overload stall while requiring explicit open hysteresis to release.
  3. ArmSafetyGuard: non-wrapping Position-Mode wrist_roll bounds [-175, +175] deg
     (prevents 357-deg reverse whip across +-180 deg), rest-aware wrist_flex soft stop
     [-90, +85] deg (never slams a resting arm at 86..105 deg), and per-step delta cap.
  4. Thermal & 5 V brownout watchdog (>= 52 C warning, >= 58 C safe-stop; < 4.5 V warning).
"""
from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Any, Mapping, Sequence

ARM_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ALL_JOINTS = (*ARM_JOINTS, "gripper")

SO101_ID_TO_JOINT_ZH: dict[int, tuple[str, str]] = {
    1: ("shoulder_pan", "肩部旋转"),
    2: ("shoulder_lift", "肩部抬升"),
    3: ("elbow_flex", "肘部弯曲"),
    4: ("wrist_flex", "腕部俯仰"),
    5: ("wrist_roll", "腕部旋转"),
    6: ("gripper", "夹爪"),
}
SO101_JOINT_TO_ID: dict[str, int] = {name: mid for mid, (name, _) in SO101_ID_TO_JOINT_ZH.items()}


def decode_present_load_pct(raw: int | float) -> float:
    """Convert LeRobot `sync_read('Present_Load', normalize=False)` to signed percent [-102.3, +102.3].

    LeRobot 0.6.1 ALREADY runs sign-magnitude decoding (bit 10) for `Present_Load` even when
    `normalize=False`, returning a signed Python `int` in `[-1023, +1023]`. Applying a 10-bit
    bitmask a second time turns `-1` (`-0.1%`) into `-102.3%`! We accept already-signed values
    directly and only apply bit-10 decoding if a raw unsigned register value (`>= 1024`) is passed.
    """
    val = int(raw)
    if val >= 1024:
        mag = val & 0x3FF
        return (-float(mag) if (val & 0x400) else float(mag)) * 0.1
    return float(val) * 0.1


def decode_present_velocity_raw(raw: int | float) -> float:
    """Convert LeRobot `sync_read('Present_Velocity', normalize=False)` to signed STS3215 ticks/s."""
    val = int(raw)
    if val >= 0x8000:
        mag = val & 0x7FFF
        return -float(mag) if (val & 0x8000) else float(mag)
    return float(val)


def decode_present_current_ma(raw: int | float) -> float:
    """Convert STS3215 `Present_Current` (6.5 mA/unit, bit-15 sign-magnitude) to signed mA.

    Unlike `Present_Load`, `Present_Current` is NOT in LeRobot's `STS_SMS_SERIES_ENCODINGS_TABLE`,
    so negative current arrives with bit 15 (`0x8000`) set.
    """
    val = int(raw)
    if val < 0:
        return float(val) * 6.5
    mag = val & 0x7FFF
    signed = -mag if (val & 0x8000) else mag
    return float(signed) * 6.5


def format_so101_bus_error(exc: BaseException | str, motor_hint: str | None = None) -> str:
    """Enrich raw Feetech/LeRobot serial exceptions with Chinese joint identity and 5V hints."""
    raw = str(exc)
    mid: int | None = None
    m = re.search(r"id_?=(\d+)", raw)
    if m:
        mid = int(m.group(1))
    elif motor_hint and motor_hint in SO101_JOINT_TO_ID:
        mid = SO101_JOINT_TO_ID[motor_hint]
    else:
        for jname, jid in SO101_JOINT_TO_ID.items():
            if jname in raw:
                mid = jid
                break

    prefix = ""
    if mid is not None and mid in SO101_ID_TO_JOINT_ZH:
        jname, zh = SO101_ID_TO_JOINT_ZH[mid]
        prefix = f"舵机 ID {mid} ({jname} / {zh}) 通信失败："

    hint = ""
    low = raw.lower()
    if "no status packet" in low or "timeout" in low or "comm" in low:
        cable_hint = f"ID {mid - 1}↔ID {mid} " if (mid is not None and mid >= 2) else ""
        hint = (
            f" 请检查：{cable_hint}三线排线是否插紧、从臂 5V 独立电源是否充足（建议 5V ≥ 4–5A，勿仅靠 USB 供电），"
            "以及确认无其他脚本占用串口。"
        )
    elif "overload" in low:
        hint = " 检测到舵机过载保护位，请解除机械卡阻并冷却后重试。"

    if prefix and prefix not in raw:
        return f"{prefix}{raw}{hint}"
    return f"{raw}{hint}" if hint and hint not in raw else raw


def flush_bus_buffers(bus: Any) -> None:
    """Flush BOTH RX and TX serial buffers and clear `port_handler.is_using` after a bus glitch.

    NOTE: `scservo_sdk.PortHandler.clearPort()` only calls `ser.flush()` (TX-only!), leaving stale
    delayed status bytes in the OS RX buffer that corrupt the next retry packet.
    """
    ph = getattr(bus, "port_handler", None)
    if ph is None:
        return
    try:
        ser = getattr(ph, "ser", None)
        if ser is not None:
            if hasattr(ser, "reset_input_buffer"):
                ser.reset_input_buffer()
            if hasattr(ser, "reset_output_buffer"):
                ser.reset_output_buffer()
        elif hasattr(ph, "clearPort"):
            ph.clearPort()
    except Exception:
        pass
    try:
        if hasattr(ph, "is_using"):
            ph.is_using = False
    except Exception:
        pass


def bus_read_with_retry(
    bus: Any,
    reg: str,
    motor: str,
    *,
    normalize: bool = False,
    num_retry: int = 3,
    retry_backoff_s: float = 0.02,
) -> Any:
    """Read a single register with RX+TX buffer flush and backoff on transient status-packet drops."""
    attempts = max(1, int(num_retry))
    last_exc: Exception | None = None
    for idx in range(attempts):
        try:
            try:
                return bus.read(reg, motor, normalize=normalize, num_retry=1)
            except TypeError:
                try:
                    return bus.read(reg, motor, normalize=normalize)
                except TypeError:
                    return bus.read(reg, motor)
        except Exception as exc:
            last_exc = exc
            if idx + 1 < attempts:
                flush_bus_buffers(bus)
                if retry_backoff_s > 0:
                    time.sleep(retry_backoff_s)
    assert last_exc is not None
    raise last_exc


def bus_write_with_retry(
    bus: Any,
    reg: str,
    motor: str,
    value: Any,
    *,
    normalize: bool = False,
    num_retry: int = 3,
    retry_backoff_s: float = 0.02,
) -> None:
    """ACK-verified single-motor register write (`writeTxRx`) with RX+TX flush and retry."""
    attempts = max(1, int(num_retry))
    last_exc: Exception | None = None
    for idx in range(attempts):
        try:
            try:
                bus.write(reg, motor, value, normalize=normalize, num_retry=1)
            except TypeError:
                try:
                    bus.write(reg, motor, value, normalize=normalize)
                except TypeError:
                    bus.write(reg, motor, value)
            return
        except Exception as exc:
            last_exc = exc
            if idx + 1 < attempts:
                flush_bus_buffers(bus)
                if retry_backoff_s > 0:
                    time.sleep(retry_backoff_s)
    assert last_exc is not None
    raise last_exc


def bus_sync_read_with_retry(
    bus: Any,
    reg: str,
    *,
    normalize: bool = True,
    num_retry: int = 2,
) -> dict[str, Any]:
    """Call `bus.sync_read` passing `num_retry` when supported, staying compatible with simple mocks."""
    try:
        return bus.sync_read(reg, normalize=normalize, num_retry=int(num_retry))
    except TypeError:
        try:
            return bus.sync_read(reg, normalize=normalize)
        except TypeError:
            return bus.sync_read(reg)


def bus_sync_write_safe(
    bus: Any,
    reg: str,
    mapping: Mapping[str, Any],
    *,
    normalize: bool = True,
    num_retry: int = 1,
) -> None:
    """Call `bus.sync_write` passing `num_retry` when supported, staying compatible with simple mocks."""
    vals = dict(mapping)
    try:
        bus.sync_write(reg, vals, normalize=normalize, num_retry=int(num_retry))
    except TypeError:
        try:
            bus.sync_write(reg, vals, normalize=normalize)
        except TypeError:
            bus.sync_write(reg, vals)


@dataclass
class GripperGuardConfig:
    trigger_gap_pct: float = 3.0
    max_stall_vel_pct_s: float = 2.0
    engage_hold_s: float = 0.25
    # Even with high STS3215 Present_Load (which is PWM drive output, NOT contact force!),
    # require genuine zero-velocity physical blockage sustained for >= load_engage_hold_s so
    # fast free-air closing NEVER false-locks the jaw open in mid-air!
    load_engage_hold_s: float = 0.15
    bite_margin_pct: float = 1.5
    release_gap_pct: float = 2.5
    release_hold_s: float = 0.06
    handle_min_open_pct: float = 7.0
    # Aligned with HarnessConfig.real_grip_hold_max_pct (55.0%) so wider paddle handle grips
    # are protected from sustained overload stall without false-locking in air.
    handle_max_open_pct: float = 55.0
    load_lock_threshold_pct: float = 20.0


class AdaptiveGripperGuard:
    """Position-lag + zero-velocity bite-and-hold guard with responsive teleop release."""

    def __init__(self, cfg: GripperGuardConfig | None = None) -> None:
        self.cfg = cfg or GripperGuardConfig()
        self.locked: bool = False
        self.bite_state_pct: float | None = None
        self.last_vel_pct_s: float = 0.0
        self._stall_accum_s: float = 0.0
        self._release_accum_s: float = 0.0
        self._prev_state_pct: float | None = None

    def reset(self) -> None:
        self.locked = False
        self.bite_state_pct = None
        self.last_vel_pct_s = 0.0
        self._stall_accum_s = 0.0
        self._release_accum_s = 0.0
        self._prev_state_pct = None

    def filter_command(
        self,
        cmd_pct: float,
        state_pct: float,
        dt_s: float,
        present_load_pct: float | None = None,
        *,
        teleop_mode: bool = False,
    ) -> float:
        """Return safe gripper command (in LeRobot 0..100% range)."""
        c = self.cfg
        # Cap dt so a single staggered torque-on or OS jitter tick can never trip engage_hold_s in 1 frame
        dt = min(max(float(dt_s), 1e-4), 0.08)
        state_f = float(state_pct)
        cmd_f = float(cmd_pct)

        # First sample after init/reset establishes velocity baseline; never infer stall before observing motion
        if self._prev_state_pct is None:
            self._prev_state_pct = state_f
            self.last_vel_pct_s = 0.0
            return cmd_f

        vel_pct_s = (state_f - self._prev_state_pct) / dt
        self.last_vel_pct_s = vel_pct_s
        self._prev_state_pct = state_f

        in_handle_band = c.handle_min_open_pct <= state_f <= c.handle_max_open_pct
        is_stopped = abs(vel_pct_s) <= c.max_stall_vel_pct_s
        closing_gap = (state_f - cmd_f) >= c.trigger_gap_pct

        if not self.locked:
            # Physical stall requires BOTH a closing gap AND the jaw actually stopped moving!
            # STS3215 Present_Load is PWM duty (easily 20-30% during normal free-air closing), so high load
            # ONLY accelerates lock confirmation when the jaw is genuinely blocked (is_stopped=True).
            if in_handle_band and closing_gap and is_stopped:
                self._stall_accum_s += dt
                high_load = (
                    present_load_pct is not None
                    and abs(float(present_load_pct)) >= c.load_lock_threshold_pct
                )
                req_hold_s = c.load_engage_hold_s if high_load else c.engage_hold_s
                if self._stall_accum_s >= req_hold_s:
                    self.locked = True
                    self.bite_state_pct = state_f
                    self._stall_accum_s = 0.0
                    self._release_accum_s = 0.0
            else:
                self._stall_accum_s = 0.0

        if self.locked:
            assert self.bite_state_pct is not None
            # If the jaw actually closed well past the recorded bite point (e.g. paddle slipped out), unlock
            if state_f < self.bite_state_pct - 4.0:
                self.locked = False
                self.bite_state_pct = None
                self._release_accum_s = 0.0
                return cmd_f
            # In TELEOP, unlock IMMEDIATELY on tick 1 as soon as operator opens Leader past the jaw
            # so Leader/Follower opening NEVER lags or desyncs! In HOLD/RL, keep brief hysteresis.
            open_ref = min(state_f, self.bite_state_pct) if teleop_mode else state_f
            if cmd_f > open_ref + c.release_gap_pct:
                if teleop_mode:
                    self.locked = False
                    self.bite_state_pct = None
                    self._release_accum_s = 0.0
                    return cmd_f
                self._release_accum_s += dt
                if self._release_accum_s >= c.release_hold_s:
                    self.locked = False
                    self.bite_state_pct = None
                    self._release_accum_s = 0.0
                    return cmd_f
            else:
                self._release_accum_s = 0.0
            # Keep firm safe bite without driving deep into overload stall
            safe_floor = max(0.0, self.bite_state_pct - c.bite_margin_pct)
            return float(max(cmd_f, safe_floor))

        return cmd_f


@dataclass
class ArmSafetyConfig:
    wrist_flex_min_deg: float = -90.0
    wrist_flex_max_deg: float = 85.0
    # Resting desk pose on calibrated SO-101 may sit at 86..105 deg before lifting; hold smoothly
    # instead of snapping downward at 300 deg/s while forbidding deeper excursion.
    wrist_flex_rest_ceiling_deg: float = 105.0
    # STS3215 Position Mode [0, 4095] maps to [-180, +180] deg non-wrapping; stay clear of seam!
    wrist_roll_min_deg: float = -175.0
    wrist_roll_max_deg: float = 175.0
    max_step_deg: float = 10.0
    temp_warn_c: float = 52.0
    temp_stop_c: float = 58.0
    voltage_warn_v: float = 4.5
    max_align_diff_deg: float = 15.0


@dataclass
class SafetyStatus:
    clamped_wrist: bool = False
    clamped_step_joints: tuple[str, ...] = ()
    gripper_locked: bool = False
    thermal_warning: bool = False
    thermal_stop: bool = False
    voltage_warning: bool = False
    messages: tuple[str, ...] = ()


class ArmSafetyGuard:
    """Combines soft joint limits, per-step delta cap, gripper bite guard, and thermal watchdog."""

    def __init__(
        self,
        arm_cfg: ArmSafetyConfig | None = None,
        gripper_cfg: GripperGuardConfig | None = None,
    ) -> None:
        self.arm_cfg = arm_cfg or ArmSafetyConfig()
        self.gripper_guard = AdaptiveGripperGuard(gripper_cfg)

    def reset(self) -> None:
        self.gripper_guard.reset()

    def check_pre_torque_alignment(
        self,
        leader_deg: Mapping[str, float],
        follower_deg: Mapping[str, float],
    ) -> tuple[bool, dict[str, float]]:
        """Refuse instant torque-on jump if Leader and Follower differ > max_align_diff_deg.

        All 5 joints (including Position-Mode `wrist_roll`) use linear difference so crossing
        `+-180 deg` can never be treated as aligned and cause a 357-deg reverse whip.
        """
        diffs = {}
        ok = True
        for j in ARM_JOINTS:
            d = float(leader_deg[j]) - float(follower_deg[j])
            diffs[j] = round(d, 2)
            if abs(d) > self.arm_cfg.max_align_diff_deg:
                ok = False
        return ok, diffs

    def filter_action(
        self,
        cmd: Mapping[str, float],
        state: Mapping[str, float],
        dt_s: float,
        gripper_load_pct: float | None = None,
        temps_c: Mapping[str, float] | None = None,
        voltages_v: Mapping[str, float] | None = None,
        *,
        teleop_mode: bool = False,
    ) -> tuple[dict[str, float], SafetyStatus]:
        """Filter full 6-DOF command dict (`joint` or `joint.pos` keys supported)."""
        use_suffix = any(k.endswith(".pos") for k in cmd)
        key = lambda j: f"{j}.pos" if use_suffix else j

        out: dict[str, float] = {}
        clamped_wrist = False
        step_clamped: list[str] = []
        msgs: list[str] = []

        for j in ARM_JOINTS:
            raw_c = float(cmd[key(j)])
            cur_s = float(state[key(j)])
            if j == "wrist_flex":
                # If already resting > 85 deg on desk at connect time, hold safely without slamming
                # into the desk, forbidding any deeper downward push and ratcheting back to <= 85 deg.
                eff_max = (
                    min(cur_s, self.arm_cfg.wrist_flex_rest_ceiling_deg)
                    if cur_s > self.arm_cfg.wrist_flex_max_deg
                    else self.arm_cfg.wrist_flex_max_deg
                )
                clipped = min(max(raw_c, self.arm_cfg.wrist_flex_min_deg), eff_max)
                if clipped != raw_c:
                    clamped_wrist = True
                    msgs.append(f"wrist_flex clamped {raw_c:.1f} -> {clipped:.1f} deg")
                raw_c = clipped
            elif j == "wrist_roll":
                # STS3215 Position Mode [0..4095] cannot wrap across +-180 deg; stay strictly inside seam.
                clipped = min(max(raw_c, self.arm_cfg.wrist_roll_min_deg), self.arm_cfg.wrist_roll_max_deg)
                if clipped != raw_c:
                    msgs.append(f"wrist_roll clamped {raw_c:.1f} -> {clipped:.1f} deg")
                raw_c = clipped
            # Strictly linear step delta (NEVER modulo-wrap wrist_roll in Position Mode!)
            delta = raw_c - cur_s
            if abs(delta) > self.arm_cfg.max_step_deg:
                step_clamped.append(j)
                raw_c = cur_s + (self.arm_cfg.max_step_deg if delta > 0 else -self.arm_cfg.max_step_deg)
            out[key(j)] = float(raw_c)

        g_safe = self.gripper_guard.filter_command(
            cmd_pct=float(cmd[key("gripper")]),
            state_pct=float(state[key("gripper")]),
            dt_s=dt_s,
            present_load_pct=gripper_load_pct,
            teleop_mode=teleop_mode,
        )
        out[key("gripper")] = g_safe

        t_warn = t_stop = v_warn = False
        if temps_c:
            max_t = max(float(v) for v in temps_c.values())
            if max_t >= self.arm_cfg.temp_stop_c:
                t_stop = True
                t_warn = True
                msgs.append(f"THERMAL STOP: max motor temp {max_t:.1f} C >= {self.arm_cfg.temp_stop_c} C")
            elif max_t >= self.arm_cfg.temp_warn_c:
                t_warn = True
                msgs.append(f"THERMAL WARN: max motor temp {max_t:.1f} C >= {self.arm_cfg.temp_warn_c} C")
        if voltages_v:
            min_v = min(float(v) for v in voltages_v.values())
            if min_v < self.arm_cfg.voltage_warn_v:
                v_warn = True
                msgs.append(f"5V BROWNOUT WARN: min bus voltage {min_v:.2f} V < {self.arm_cfg.voltage_warn_v} V")

        return out, SafetyStatus(
            clamped_wrist=clamped_wrist,
            clamped_step_joints=tuple(step_clamped),
            gripper_locked=self.gripper_guard.locked,
            thermal_warning=t_warn,
            thermal_stop=t_stop,
            voltage_warning=v_warn,
            messages=tuple(msgs),
        )


STS3215_ERROR_BITS: dict[int, str] = {
    1: "voltage",
    2: "angle_sensor",
    4: "overheat",
    8: "overcurrent",
    32: "overload",
}


def decode_sts3215_status(status_byte: int) -> list[str]:
    """Decode STS3215 hardware Status (0x41 / packet byte 4) bitmask into human-readable fault names."""
    code = int(status_byte) & 0xFF
    if code == 0:
        return []
    flags = [name for bit, name in STS3215_ERROR_BITS.items() if code & bit]
    known_mask = 0
    for bit in STS3215_ERROR_BITS:
        known_mask |= bit
    unknown = code & ~known_mask
    if unknown:
        flags.append(f"err_0x{unknown:02x}")
    return flags


def _lookup_bus_reg(bus: Any, motor: str, reg: str, fallback: tuple[int, int]) -> tuple[int, int, int | None]:
    """Return `(motor_id, addr, length)` for a LeRobot FeetechMotorsBus, or `(None, ...)` for mock buses."""
    motors_map = getattr(bus, "motors", None)
    if not isinstance(motors_map, Mapping) or motor not in motors_map:
        return -1, fallback[0], fallback[1]
    m_obj = motors_map[motor]
    mid = int(getattr(m_obj, "id", -1))
    model = getattr(m_obj, "model", None)
    ct = getattr(bus, "model_ctrl_table", None)
    if isinstance(ct, Mapping) and model in ct and reg in ct[model]:
        addr, length = ct[model][reg]
        return mid, int(addr), int(length)
    return mid, fallback[0], fallback[1]


def _extract_raw_read(res: Any) -> tuple[int | None, int | None]:
    """Parse LeRobot `_read()` return `(val, comm, err)` or `(val, comm)` safely."""
    if isinstance(res, tuple):
        val = int(res[0]) if len(res) >= 1 and res[0] is not None else None
        comm = int(res[1]) if len(res) >= 2 and res[1] is not None else 0
        return (val if comm == 0 else None), comm
    if res is None:
        return None, -1
    return int(res), 0


def read_motor_torque_and_status(
    bus: Any,
    motors: Sequence[str] = ALL_JOINTS,
    *,
    num_retry: int = 2,
) -> dict[str, dict[str, Any]]:
    """Fault-tolerantly read real STS3215 `Torque_Enable (40)` & `Status (65)` without raising on error bits."""
    out: dict[str, dict[str, Any]] = {}
    has_raw = hasattr(bus, "_read") and isinstance(getattr(bus, "motors", None), Mapping)
    for motor in motors:
        te_val: int | None = None
        st_val: int | None = None
        if has_raw:
            mid, te_addr, te_len = _lookup_bus_reg(bus, motor, "Torque_Enable", (40, 1))
            _, st_addr, st_len = _lookup_bus_reg(bus, motor, "Status", (65, 1))
            if mid >= 0:
                try:
                    te_val, _ = _extract_raw_read(
                        bus._read(te_addr, te_len, mid, num_retry=num_retry, raise_on_error=False)
                    )
                except Exception:
                    te_val = None
                try:
                    st_val, _ = _extract_raw_read(
                        bus._read(st_addr, st_len, mid, num_retry=num_retry, raise_on_error=False)
                    )
                except Exception:
                    st_val = None
        else:
            te_val = _read_optional_int(bus, "Torque_Enable", motor, num_retry=num_retry)
            st_val = _read_optional_int(bus, "Status", motor, num_retry=num_retry)
        flags = decode_sts3215_status(st_val) if st_val is not None else []
        out[motor] = {
            "torque_enable": te_val,
            "torque_on": (bool(te_val != 0) if te_val is not None else None),
            "status_raw": st_val,
            "status_flags": flags,
        }
    return out


def safe_disable_torque_all(
    bus: Any,
    motors: Sequence[str] = ALL_JOINTS,
    *,
    num_retry: int = 3,
    retry_backoff_s: float = 0.02,
    verify_readback: bool = True,
) -> dict[str, str]:
    """Fault-tolerantly disable torque on every servo (tolerating STS3215 Overload/status error bits).

    Mirrors the proven `Bringup/so101_release_torque.py` protocol on real `FeetechMotorsBus`:
      1. Writes ONLY `Torque_Enable (40) = 0` via `bus._write(..., raise_on_error=False)` (never touching `Lock`,
         and never aborting when an overloaded servo returns a status error byte such as ID 2 `Overload 0x20`).
      2. Sweeps up to `max(1, num_retry)` rounds and reads back `Torque_Enable` to verify hardware release.
      3. Falls back cleanly to `bus.disable_torque(motor)` / `bus.write("Torque_Enable", ...)` on mock buses.

    Returns `{motor_name: error_message}` (empty dict means every requested motor confirmed torque OFF).
    """
    failed: dict[str, str] = {}
    attempts = max(1, int(num_retry))
    has_raw = hasattr(bus, "_write") and isinstance(getattr(bus, "motors", None), Mapping)

    if has_raw:
        remaining = list(motors)
        last_errs: dict[str, str] = {}
        for sweep in range(attempts):
            next_remaining: list[str] = []
            for motor in remaining:
                mid, te_addr, te_len = _lookup_bus_reg(bus, motor, "Torque_Enable", (40, 1))
                if mid < 0:
                    continue
                try:
                    w_res = bus._write(te_addr, te_len, mid, 0, num_retry=max(2, attempts), raise_on_error=False)
                    w_comm = int(w_res[0]) if isinstance(w_res, tuple) and len(w_res) >= 1 else 0
                except Exception as exc:
                    w_comm = -1
                    last_errs[motor] = format_so101_bus_error(exc, motor_hint=motor)
                if not verify_readback and w_comm == 0:
                    continue
                # Read back Torque_Enable (40) & Status (65) with raise_on_error=False
                info = read_motor_torque_and_status(bus, [motor], num_retry=2).get(motor, {})
                te_val = info.get("torque_enable")
                flags = info.get("status_flags") or []
                if te_val == 0:
                    continue
                next_remaining.append(motor)
                flag_txt = f" [Status: {','.join(flags)}]" if flags else ""
                if te_val is None:
                    last_errs[motor] = (
                        last_errs.get(motor)
                        or f"{format_so101_bus_error(RuntimeError('Torque_Enable 读回无响应'), motor_hint=motor)}{flag_txt}"
                    )
                else:
                    last_errs[motor] = f"{motor} 硬件 Torque_Enable 仍为 {te_val}{flag_txt}"
            remaining = next_remaining
            if not remaining:
                break
            flush_bus_buffers(bus)
            if retry_backoff_s > 0 and sweep + 1 < attempts:
                time.sleep(retry_backoff_s)
        for m in remaining:
            failed[m] = last_errs.get(m, f"{m} 未确认卸力")
        return failed

    for motor in motors:
        ok = False
        last_exc: Exception | None = None
        for idx in range(attempts):
            try:
                if hasattr(bus, "disable_torque"):
                    try:
                        bus.disable_torque(motor, num_retry=1)
                    except TypeError:
                        try:
                            bus.disable_torque([motor])
                        except TypeError:
                            bus.disable_torque()
                else:
                    bus_write_with_retry(bus, "Torque_Enable", motor, 0, normalize=False, num_retry=1)
                if verify_readback and hasattr(bus, "read"):
                    te_rb = _read_optional_int(bus, "Torque_Enable", motor, num_retry=1)
                    if te_rb is not None and te_rb != 0:
                        raise RuntimeError(f"Torque_Enable readback remained {te_rb} on {motor}")
                ok = True
                break
            except Exception as exc:
                last_exc = exc
                if idx + 1 < attempts:
                    flush_bus_buffers(bus)
                    if retry_backoff_s > 0:
                        time.sleep(retry_backoff_s)
        if not ok and last_exc is not None:
            failed[motor] = format_so101_bus_error(last_exc, motor_hint=motor)
    return failed


def _read_optional_int(bus: Any, reg: str, motor: str, *, num_retry: int) -> int | None:
    if not hasattr(bus, "read"):
        return None
    try:
        val = bus_read_with_retry(bus, reg, motor, normalize=False, num_retry=num_retry)
        return int(val)
    except KeyError:
        return None
    except Exception:
        return None


def _sync_eeprom_read_before_write(
    bus: Any,
    desired_eeprom: Mapping[str, Mapping[str, int]],
    *,
    num_retry: int = 3,
    eeprom_settle_s: float = 0.015,
    allow_disable_for_eeprom: bool = True,
) -> dict[str, dict[str, int]]:
    """Compare desired EEPROM registers against live values; unlock & write ONLY mismatched registers.

    Crucially, this NEVER uses `with bus.torque_disabled():` (which silently calls `enable_torque()`
    on exit BEFORE `Goal_Position` is latched!). When a motor already matches every target EEPROM
    value, ZERO flash writes occur and torque state is untouched.
    """
    written: dict[str, dict[str, int]] = {}
    has_reader = hasattr(bus, "read")

    for motor, regs in desired_eeprom.items():
        dirty: dict[str, int] = {}
        if has_reader:
            for reg, target in regs.items():
                cur = _read_optional_int(bus, reg, motor, num_retry=num_retry)
                if cur is None or cur != int(target):
                    dirty[reg] = int(target)
            # Clear STS3215 Phase bit 4 (0x10) so position feedback stays in [0, 4095]
            phase_cur = _read_optional_int(bus, "Phase", motor, num_retry=num_retry)
            if phase_cur is not None and (phase_cur & 0x10):
                dirty["Phase"] = int(phase_cur & ~0x10)
        else:
            dirty = {reg: int(target) for reg, target in regs.items()}

        if not dirty:
            continue

        # Refuse to drop torque mid-air if caller forbade disabling an already-energized motor!
        if has_reader and (not allow_disable_for_eeprom):
            te_cur = _read_optional_int(bus, "Torque_Enable", motor, num_retry=num_retry)
            if te_cur == 1:
                continue

        # STS3215 requires Torque_Enable=0 and Lock=0 before EEPROM writes take effect!
        bus_write_with_retry(bus, "Torque_Enable", motor, 0, normalize=False, num_retry=num_retry)
        bus_write_with_retry(bus, "Lock", motor, 0, normalize=False, num_retry=num_retry)
        for reg, target in dirty.items():
            bus_write_with_retry(bus, reg, motor, int(target), normalize=False, num_retry=num_retry)
        if eeprom_settle_s > 0:
            time.sleep(eeprom_settle_s)
        bus_write_with_retry(bus, "Lock", motor, 1, normalize=False, num_retry=num_retry)
        written[motor] = dirty

    return written


WRIST_JOINTS = ("wrist_flex", "wrist_roll")


def _clamp_sts3215_acc(acc: int) -> int:
    """Clamp STS3215 Acceleration register to [1, 254] (0 means UNLIMITED acceleration on STS3215!)."""
    return int(max(1, min(254, int(acc))))


def _sync_sram_acceleration(
    bus: Any,
    motors: Sequence[str],
    *,
    num_retry: int = 3,
    acc_by_motor: Mapping[str, int] | None = None,
    default_acc: int = 254,
) -> dict[str, int]:
    """Keep STS3215 SRAM acceleration registers matched to target profile (read-before-write)."""
    written: dict[str, int] = {}
    if not hasattr(bus, "read"):
        return written
    use_max_acc = getattr(bus, "protocol_version", 0) == 0
    for motor in motors:
        target_acc = _clamp_sts3215_acc(
            acc_by_motor[motor] if (acc_by_motor is not None and motor in acc_by_motor) else default_acc
        )
        if use_max_acc:
            cur_ma = _read_optional_int(bus, "Maximum_Acceleration", motor, num_retry=num_retry)
            if cur_ma is not None and cur_ma != target_acc:
                bus_write_with_retry(bus, "Maximum_Acceleration", motor, target_acc, normalize=False, num_retry=num_retry)
                written[motor] = target_acc
        cur_acc = _read_optional_int(bus, "Acceleration", motor, num_retry=num_retry)
        if cur_acc is not None and cur_acc != target_acc:
            bus_write_with_retry(bus, "Acceleration", motor, target_acc, normalize=False, num_retry=num_retry)
            written[motor] = target_acc
    return written


def read_follower_register_summary(
    bus: Any,
    motors: Sequence[str] = ALL_JOINTS,
    *,
    num_retry: int = 2,
) -> dict[str, Any]:
    """Read actual STS3215 PID (`P/I/D_Coefficient`) & SRAM `Acceleration` / `Torque_Limit` across IDs 1..6.

    Verifies unified `P=32, D=32` across all 5 arm joints (`shoulder_pan..wrist_roll`) so session
    logs and `/api/state` always report hardware-truth servo gains rather than assumed config values.
    """
    per_motor: dict[str, dict[str, Any]] = {}
    for idx, motor in enumerate(motors):
        mid = SO101_JOINT_TO_ID.get(motor, idx + 1)
        kp_v = _read_optional_int(bus, "P_Coefficient", motor, num_retry=num_retry)
        kd_v = _read_optional_int(bus, "D_Coefficient", motor, num_retry=num_retry)
        ki_v = _read_optional_int(bus, "I_Coefficient", motor, num_retry=num_retry)
        acc_v = _read_optional_int(bus, "Acceleration", motor, num_retry=num_retry)
        te_v = _read_optional_int(bus, "Torque_Enable", motor, num_retry=num_retry)
        entry: dict[str, Any] = {
            "id": int(mid),
            "kp": kp_v,
            "kd": kd_v,
            "ki": ki_v,
            "acc": acc_v,
            "torque_on": (bool(te_v != 0) if te_v is not None else None),
        }
        if motor == "gripper":
            entry["torque_limit"] = _read_optional_int(bus, "Torque_Limit", motor, num_retry=num_retry)
        per_motor[motor] = entry

    arm_present = [m for m in ARM_JOINTS if m in per_motor]
    arm_kp_list = [per_motor[m]["kp"] for m in arm_present]
    arm_kd_list = [per_motor[m]["kd"] for m in arm_present]
    arm_acc_list = [per_motor[m]["acc"] for m in arm_present]
    unified_p32_d32 = bool(
        arm_present
        and all(per_motor[m]["kp"] == 32 and per_motor[m]["kd"] == 32 for m in arm_present)
    )
    return {
        "per_motor": per_motor,
        "arm_kp": arm_kp_list,
        "arm_kd": arm_kd_list,
        "arm_acc": arm_acc_list,
        "gripper_kp": per_motor.get("gripper", {}).get("kp"),
        "gripper_torque_limit": per_motor.get("gripper", {}).get("torque_limit"),
        "unified_p32_d32": unified_p32_d32,
    }


def apply_sram_acceleration_profile(
    bus: Any,
    *,
    arm_acc: int = 80,
    wrist_acc: int | None = None,
    num_retry: int = 2,
) -> dict[str, int]:
    """Safely update arm SRAM Acceleration registers on the fly (zero EEPROM writes, safe while torque is ON)."""
    w_acc = _clamp_sts3215_acc(arm_acc if wrist_acc is None else wrist_acc)
    a_acc = _clamp_sts3215_acc(arm_acc)
    acc_map = {m: (w_acc if m in WRIST_JOINTS else a_acc) for m in ARM_JOINTS}
    return _sync_sram_acceleration(bus, ARM_JOINTS, num_retry=num_retry, acc_by_motor=acc_map, default_acc=a_acc)


def configure_safe_follower_registers(
    bus: Any,
    arm_kp: int = 32,
    arm_kd: int = 32,
    gripper_kp: int = 16,
    gripper_kd: int = 32,
    gripper_torque_limit: int = 300,
    gripper_max_torque_limit: int = 450,
    gripper_protection_current: int = 220,
    gripper_overload_torque: int = 25,
    *,
    wrist_kp: int | None = None,
    wrist_kd: int | None = None,
    arm_acc: int = 254,
    wrist_acc: int | None = None,
    enable_torque_on_exit: bool = False,
    num_retry: int = 3,
    eeprom_settle_s: float = 0.015,
    allow_disable_for_eeprom: bool = True,
) -> dict[str, dict[str, int]]:
    """Read-before-write Follower register setup: F1-F5 PID/Acc (with optional softer wrist profile), F6 anti-stall.

    Leaves torque DISABLED by default (`enable_torque_on_exit=False`) so the caller MUST
    explicitly latch `Goal_Position = Present_Position` BEFORE enabling torque via
    `safe_enable_torque_staggered()`.
    """
    applied: dict[str, dict[str, int]] = {}
    desired_eeprom: dict[str, dict[str, int]] = {}
    check_comm = hasattr(bus, "read")
    eff_w_kp = int(arm_kp if wrist_kp is None else wrist_kp)
    eff_w_kd = int(arm_kd if wrist_kd is None else wrist_kd)
    eff_a_acc = _clamp_sts3215_acc(arm_acc)
    eff_w_acc = _clamp_sts3215_acc(arm_acc if wrist_acc is None else wrist_acc)

    for motor in ARM_JOINTS:
        is_wrist = motor in WRIST_JOINTS
        kp_val = eff_w_kp if is_wrist else int(arm_kp)
        kd_val = eff_w_kd if is_wrist else int(arm_kd)
        acc_val = eff_w_acc if is_wrist else eff_a_acc
        regs = {
            "P_Coefficient": kp_val,
            "I_Coefficient": 0,
            "D_Coefficient": kd_val,
        }
        if check_comm:
            regs["Return_Delay_Time"] = 0
            regs["Operating_Mode"] = 0
        desired_eeprom[motor] = regs
        applied[motor] = {
            "P_Coefficient": kp_val,
            "I_Coefficient": 0,
            "D_Coefficient": kd_val,
            "Acceleration": acc_val,
        }

    g_regs = {
        "P_Coefficient": int(gripper_kp),
        "I_Coefficient": 0,
        "D_Coefficient": int(gripper_kd),
        "Max_Torque_Limit": int(gripper_max_torque_limit),
        "Protection_Current": int(gripper_protection_current),
        "Overload_Torque": int(gripper_overload_torque),
    }
    if check_comm:
        g_regs["Return_Delay_Time"] = 0
        g_regs["Operating_Mode"] = 0
    desired_eeprom["gripper"] = g_regs
    applied["gripper"] = {
        "P_Coefficient": int(gripper_kp),
        "I_Coefficient": 0,
        "D_Coefficient": int(gripper_kd),
        "Max_Torque_Limit": int(gripper_max_torque_limit),
        "Torque_Limit": int(gripper_torque_limit),
        "Protection_Current": int(gripper_protection_current),
        "Overload_Torque": int(gripper_overload_torque),
    }

    _sync_eeprom_read_before_write(
        bus,
        desired_eeprom,
        num_retry=num_retry,
        eeprom_settle_s=eeprom_settle_s,
        allow_disable_for_eeprom=allow_disable_for_eeprom,
    )
    acc_by_motor = {m: (eff_w_acc if m in WRIST_JOINTS else eff_a_acc) for m in ARM_JOINTS}
    acc_by_motor["gripper"] = 254
    _sync_sram_acceleration(bus, ALL_JOINTS, num_retry=num_retry, acc_by_motor=acc_by_motor, default_acc=254)

    # SRAM Torque_Limit (addr 48) resets to Max_Torque_Limit on every power cycle; always enforce.
    cur_tl = _read_optional_int(bus, "Torque_Limit", "gripper", num_retry=num_retry)
    if cur_tl is None or cur_tl != int(gripper_torque_limit):
        bus_write_with_retry(
            bus, "Torque_Limit", "gripper", int(gripper_torque_limit), normalize=False, num_retry=num_retry
        )

    if enable_torque_on_exit:
        bus.enable_torque()

    return applied


def configure_safe_leader_registers(
    bus: Any,
    *,
    num_retry: int = 3,
    eeprom_settle_s: float = 0.015,
) -> dict[str, dict[str, int]]:
    """Read-before-write Leader setup: zero unnecessary EEPROM wear, guarantees torque OFF."""
    desired_eeprom: dict[str, dict[str, int]] = {
        motor: {"Return_Delay_Time": 0, "Operating_Mode": 0} for motor in ALL_JOINTS
    }
    written = _sync_eeprom_read_before_write(
        bus,
        desired_eeprom,
        num_retry=num_retry,
        eeprom_settle_s=eeprom_settle_s,
        allow_disable_for_eeprom=True,
    )
    _sync_sram_acceleration(bus, ALL_JOINTS, num_retry=num_retry)
    failed = safe_disable_torque_all(bus, ALL_JOINTS, num_retry=num_retry)
    if failed:
        raise RuntimeError(f"主臂卸力失败：{failed}")
    return written


def safe_enable_torque_staggered(
    bus: Any,
    present_pos: Mapping[str, float],
    *,
    motors: Sequence[str] = ALL_JOINTS,
    gripper_torque_limit: int | None = 300,
    stagger_s: float = 0.015,
    max_attempts: int = 3,
    retry_backoff_s: float = 0.025,
) -> list[str]:
    """Latch Goal_Position with per-motor ACK, then energize IDs 1..6 staggered with atomic rollback.

    Guarantees:
      1. `Goal_Position = Present_Position` is written via ACK-verified per-motor `writeTxRx`
         (NOT fire-and-forget broadcast `sync_write`) strictly BEFORE any `Torque_Enable = 1`.
      2. Gripper SRAM `Torque_Limit` is enforced before energizing F6.
      3. Servos energize sequentially with `stagger_s` spacing to avoid simultaneous 5 V inrush dip.
      4. If any servo fails after `max_attempts` (with full RX+TX flush + backoff), every already-
         enabled servo is immediately disabled (no half-energized desk hazard) and a clear Chinese
         joint-ID diagnostic `RuntimeError` is raised.
    """
    attempts = max(1, int(max_attempts))

    # 1. ACK-verified per-motor Goal_Position latch BEFORE enabling any torque!
    # Note: on STS3215 firmware, writing Goal_Position automatically sets Torque_Enable=1;
    # therefore track every touched motor from Step 1 onward and roll back ALL touched motors on any error.
    touched: list[str] = []
    for motor in motors:
        val = float(present_pos[motor])
        touched.append(motor)
        try:
            bus_write_with_retry(
                bus,
                "Goal_Position",
                motor,
                val,
                normalize=True,
                num_retry=attempts,
                retry_backoff_s=retry_backoff_s,
            )
        except Exception as exc:
            safe_disable_torque_all(bus, motors=touched, num_retry=attempts, retry_backoff_s=retry_backoff_s)
            raise RuntimeError(format_so101_bus_error(exc, motor_hint=motor)) from exc
        if stagger_s > 0:
            time.sleep(min(0.01, stagger_s))

    # 2. Enforce gripper SRAM Torque_Limit right before energizing
    if gripper_torque_limit is not None and "gripper" in motors:
        try:
            cur_tl = _read_optional_int(bus, "Torque_Limit", "gripper", num_retry=attempts)
            if cur_tl is None or cur_tl != int(gripper_torque_limit):
                bus_write_with_retry(
                    bus,
                    "Torque_Limit",
                    "gripper",
                    int(gripper_torque_limit),
                    normalize=False,
                    num_retry=attempts,
                    retry_backoff_s=retry_backoff_s,
                )
        except Exception as exc:
            safe_disable_torque_all(bus, motors=touched, num_retry=attempts, retry_backoff_s=retry_backoff_s)
            raise RuntimeError(format_so101_bus_error(exc, motor_hint="gripper")) from exc

    if stagger_s > 0:
        time.sleep(min(0.01, stagger_s))

    # 3. Staggered per-motor torque-on with atomic rollback on unrecoverable failure
    enabled: list[str] = []
    for motor in motors:
        last_exc: Exception | None = None
        ok = False
        for idx in range(attempts):
            try:
                if hasattr(bus, "enable_torque"):
                    try:
                        bus.enable_torque(motor, num_retry=1)
                    except TypeError:
                        try:
                            bus.enable_torque([motor])
                        except TypeError:
                            bus_write_with_retry(bus, "Torque_Enable", motor, 1, normalize=False, num_retry=1)
                            bus_write_with_retry(bus, "Lock", motor, 1, normalize=False, num_retry=1)
                else:
                    bus_write_with_retry(bus, "Torque_Enable", motor, 1, normalize=False, num_retry=1)
                    bus_write_with_retry(bus, "Lock", motor, 1, normalize=False, num_retry=1)
                ok = True
                break
            except Exception as exc:
                last_exc = exc
                if idx + 1 < attempts:
                    flush_bus_buffers(bus)
                    if retry_backoff_s > 0:
                        time.sleep(retry_backoff_s)
        if not ok:
            rollback_list = list(dict.fromkeys([*touched, *enabled, motor]))
            safe_disable_torque_all(bus, motors=rollback_list, num_retry=attempts, retry_backoff_s=retry_backoff_s)
            assert last_exc is not None
            raise RuntimeError(format_so101_bus_error(last_exc, motor_hint=motor)) from last_exc
        enabled.append(motor)
        if stagger_s > 0:
            time.sleep(stagger_s)

    return enabled
