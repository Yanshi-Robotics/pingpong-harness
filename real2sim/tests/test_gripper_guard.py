"""Unit tests for four-layer motor protection (gripper_guard.py)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gripper_guard import (
    ALL_JOINTS,
    AdaptiveGripperGuard,
    ArmSafetyGuard,
    GripperGuardConfig,
    configure_safe_follower_registers,
    configure_safe_leader_registers,
    decode_present_current_ma,
    decode_present_load_pct,
    decode_present_velocity_raw,
    safe_disable_torque_all,
    safe_enable_torque_staggered,
)


def test_gripper_bites_on_handle_stall_and_clamps_deep_command() -> None:
    guard = AdaptiveGripperGuard(GripperGuardConfig())
    dt = 1.0 / 30.0
    # Closing freely from 35% down to 13%: must pass through unchanged
    for pos in [35.0, 28.0, 21.0, 15.0]:
        out = guard.filter_command(cmd_pct=pos - 5.0, state_pct=pos, dt_s=dt)
        assert not guard.locked
        assert out == pos - 5.0

    # Paddle handle stops jaw at 12.0% while user squeezes Leader to 0.5% (-11.5% gap)
    out = 0.5
    for _ in range(6):  # 200 ms > 150 ms engage hold
        out = guard.filter_command(cmd_pct=0.5, state_pct=12.0, dt_s=dt)
    assert guard.locked
    # Clamped safely to 12.0 - 1.5 = 10.5% instead of 0.5% stall!
    assert abs(out - 10.5) < 1e-6


def test_gripper_hysteresis_rejects_vibration_and_releases_on_explicit_open() -> None:
    guard = AdaptiveGripperGuard(GripperGuardConfig())
    dt = 1.0 / 30.0
    for _ in range(6):
        guard.filter_command(cmd_pct=2.0, state_pct=12.0, dt_s=dt)
    assert guard.locked

    # Handling vibration (+/-1.5% jitter) and brief +3% command must NOT release
    for cmd_j, st_j in [(13.0, 11.8), (15.0, 12.2), (11.0, 12.1), (14.5, 11.9)]:
        out = guard.filter_command(cmd_pct=cmd_j, state_pct=st_j, dt_s=dt)
        assert guard.locked
        assert out >= 10.5

    # Explicit open command (cmd > state + 4.0%) held for >= 100 ms (4 frames) releases cleanly
    out = 0.0
    for _ in range(4):
        out = guard.filter_command(cmd_pct=25.0, state_pct=12.0, dt_s=dt)
    assert not guard.locked
    assert out == 25.0


def test_gripper_load_trigger_locks_immediately() -> None:
    guard = AdaptiveGripperGuard(GripperGuardConfig(load_lock_threshold_pct=15.0))
    out = guard.filter_command(cmd_pct=5.0, state_pct=12.5, dt_s=1.0 / 30.0, present_load_pct=-18.0)
    assert guard.locked
    assert abs(out - 11.0) < 1e-6


def test_arm_safety_clamps_wrist_flex_step_and_flags_thermal_brownout() -> None:
    guard = ArmSafetyGuard()
    state = {
        "shoulder_pan.pos": 0.0,
        "shoulder_lift.pos": -60.0,
        "elbow_flex.pos": 45.0,
        "wrist_flex.pos": 80.0,
        "wrist_roll.pos": -83.0,
        "gripper.pos": 12.0,
    }
    cmd = {
        "shoulder_pan.pos": 25.0,   # > 10 deg step -> clamped to +10.0
        "shoulder_lift.pos": -62.0,
        "elbow_flex.pos": 46.0,
        "wrist_flex.pos": 102.7,    # > 85 deg soft limit -> clamped to 85.0
        "wrist_roll.pos": -84.0,
        "gripper.pos": 2.0,
    }
    filtered, status = guard.filter_action(
        cmd=cmd,
        state=state,
        dt_s=1.0 / 30.0,
        temps_c={"shoulder_lift": 59.0, "elbow_flex": 49.0},
        voltages_v={"shoulder_lift": 4.4, "elbow_flex": 4.9},
    )
    assert filtered["wrist_flex.pos"] == 85.0
    assert filtered["shoulder_pan.pos"] == 10.0
    assert status.clamped_wrist
    assert "shoulder_pan" in status.clamped_step_joints
    assert status.thermal_warning and status.thermal_stop
    assert status.voltage_warning


def test_pre_torque_alignment_rejects_large_mismatch() -> None:
    guard = ArmSafetyGuard()
    follower = {j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")}
    leader_bad = dict(follower, shoulder_lift=25.0)
    ok, diffs = guard.check_pre_torque_alignment(leader_bad, follower)
    assert not ok
    assert diffs["shoulder_lift"] == 25.0


def test_decode_present_load_velocity_and_current_sign_safety() -> None:
    """P0-2: LeRobot already sign-decodes Present_Load/Velocity; Present_Current uses raw bit-15."""
    assert abs(decode_present_load_pct(-1) - (-0.1)) < 1e-6  # previously corrupted to -102.3%!
    assert abs(decode_present_load_pct(-180) - (-18.0)) < 1e-6
    assert abs(decode_present_load_pct(250) - 25.0) < 1e-6
    assert abs(decode_present_load_pct(0x400 | 1) - (-0.1)) < 1e-6
    assert decode_present_velocity_raw(-42) == -42.0
    assert decode_present_velocity_raw(0x8000 | 42) == -42.0
    assert abs(decode_present_current_ma(0x8000 | 100) - (-650.0)) < 1e-6  # previously 213,642 mA!
    assert abs(decode_present_current_ma(100) - 650.0) < 1e-6


def test_wrist_roll_no_wrap_whip_rest_wrist_flex_and_wide_handle_band() -> None:
    """P0-5, P0-6, P1-5: non-wrapping wrist_roll, rest-aware wrist_flex, wide [7%, 45%] handle guard."""
    guard = ArmSafetyGuard()
    # 1. Position-mode wrist_roll near +178 deg receiving -179 deg must NEVER wrap and whip 357 deg!
    state = {
        "shoulder_pan": 0.0,
        "shoulder_lift": -60.0,
        "elbow_flex": 45.0,
        "wrist_flex": 96.0,  # resting on desk > 85 deg
        "wrist_roll": 174.0,
        "gripper": 32.0,     # wider handle seating (25%..45%)
    }
    cmd = {
        "shoulder_pan": 0.0,
        "shoulder_lift": -60.0,
        "elbow_flex": 45.0,
        "wrist_flex": 96.0,   # HOLD at desk rest angle -> must NOT snap downward at 10 deg/tick!
        "wrist_roll": -174.0, # across +-180 seam -> must step linearly by -10 deg, NOT jump to -174!
        "gripper": 10.0,
    }
    out, st = guard.filter_action(cmd=cmd, state=state, dt_s=1.0 / 30.0, gripper_load_pct=-18.0)
    assert abs(out["wrist_flex"] - 96.0) < 1e-6 and not st.clamped_wrist
    assert abs(out["wrist_roll"] - 164.0) < 1e-6 and "wrist_roll" in st.clamped_step_joints
    assert st.gripper_locked is True and abs(out["gripper"] - 30.5) < 1e-6

    # Pushing deeper past resting 96.0 deg must still be blocked
    out2, st2 = guard.filter_action(cmd={**cmd, "wrist_flex": 101.0}, state=state, dt_s=1.0 / 30.0)
    assert abs(out2["wrist_flex"] - 96.0) < 1e-6 and st2.clamped_wrist is True

    # Pre-torque alignment must reject +175 vs -175 deg as 350 deg mismatch (not 10 deg!)
    ok_al, diffs = guard.check_pre_torque_alignment(
        {**state, "wrist_roll": -175.0},
        {**state, "wrist_roll": 175.0},
    )
    assert not ok_al and abs(diffs["wrist_roll"]) == 350.0


class _FaithfulSTSBus:
    """Faithful mock of LeRobot FeetechMotorsBus (including auto-enable on torque_disabled exit)."""

    def __init__(self, *, fail_enable_counts: dict[str, int] | None = None) -> None:
        self.protocol_version = 0
        self.events: list[tuple[str, str, object]] = []
        self.fail_enable_counts = dict(fail_enable_counts or {})
        self.rx_flushes = 0
        self.tx_flushes = 0

        class _Ser:
            def __init__(self_s, parent: "_FaithfulSTSBus") -> None:
                self_s._p = parent

            def reset_input_buffer(self_s) -> None:
                self_s._p.rx_flushes += 1

            def reset_output_buffer(self_s) -> None:
                self_s._p.tx_flushes += 1

        class _PH:
            def __init__(self_ph, parent: "_FaithfulSTSBus") -> None:
                self_ph.ser = _Ser(parent)
                self_ph.is_using = True

        self.port_handler = _PH(self)
        self.regs: dict[str, dict[str, int | float]] = {}
        for m in ALL_JOINTS:
            is_g = m == "gripper"
            self.regs[m] = {
                "Return_Delay_Time": 0,
                "Operating_Mode": 0,
                "Phase": 0,
                "P_Coefficient": 16 if is_g else 32,
                "I_Coefficient": 0,
                "D_Coefficient": 32,
                "Max_Torque_Limit": 450 if is_g else 1000,
                "Torque_Limit": 450 if is_g else 1000,  # power-on SRAM default
                "Protection_Current": 220 if is_g else 500,
                "Overload_Torque": 25 if is_g else 90,
                "Maximum_Acceleration": 254,
                "Acceleration": 254,
                "Torque_Enable": 0,
                "Lock": 1,
                "Goal_Position": 999.0,  # stale power-on goal!
            }

    def read(self, reg: str, motor: str, *, normalize: bool = False, num_retry: int = 0) -> int | float:
        return self.regs[motor][reg]

    def write(self, reg: str, motor: str, value: int | float, *, normalize: bool = True, num_retry: int = 0) -> None:
        self.events.append(("write", f"{motor}.{reg}", value))
        self.regs[motor][reg] = value

    def enable_torque(self, motors=None, num_retry: int = 0) -> None:
        mlist = list(ALL_JOINTS) if motors is None else ([motors] if isinstance(motors, str) else list(motors))
        for m in mlist:
            rem = self.fail_enable_counts.get(m, 0)
            if rem > 0:
                self.fail_enable_counts[m] = rem - 1
                self.port_handler.is_using = True
                raise ConnectionError(
                    "Failed to write 'Torque_Enable' on id_=3 with '1' after 1 tries. [TxRxResult] There is no status packet!"
                )
            self.events.append(("enable_torque", m, 1))
            self.regs[m]["Torque_Enable"] = 1
            self.regs[m]["Lock"] = 1

    def disable_torque(self, motors=None, num_retry: int = 0) -> None:
        mlist = list(ALL_JOINTS) if motors is None else ([motors] if isinstance(motors, str) else list(motors))
        for m in mlist:
            self.events.append(("disable_torque", m, 0))
            self.regs[m]["Torque_Enable"] = 0
            self.regs[m]["Lock"] = 0

    def torque_disabled(self, motors=None):
        bus = self

        class _Ctx:
            def __enter__(self_c):
                bus.disable_torque(motors)

            def __exit__(self_c, *a):
                bus.enable_torque(motors)
                return False

        return _Ctx()


def test_configure_safe_follower_read_before_write_skips_clean_eeprom_and_keeps_torque_off() -> None:
    """P0-1: zero EEPROM flash writes when already matched; explicit Lock=0/1 only on dirty motors; torque stays OFF."""
    bus = _FaithfulSTSBus()
    configure_safe_follower_registers(bus, eeprom_settle_s=0.0)
    # Only SRAM Torque_Limit=300 on gripper should have been written; ZERO EEPROM or enable_torque calls!
    assert bus.events == [("write", "gripper.Torque_Limit", 300)]
    assert all(bus.regs[m]["Torque_Enable"] == 0 for m in ALL_JOINTS)

    # Now dirty elbow_flex P_Coefficient and Phase bit 4 -> ONLY elbow_flex unlocked & written
    bus.events.clear()
    bus.regs["elbow_flex"]["P_Coefficient"] = 16
    bus.regs["elbow_flex"]["Phase"] = 0x10
    configure_safe_follower_registers(bus, eeprom_settle_s=0.0)
    assert ("write", "elbow_flex.Torque_Enable", 0) in bus.events
    assert ("write", "elbow_flex.Lock", 0) in bus.events
    assert ("write", "elbow_flex.P_Coefficient", 32) in bus.events
    assert ("write", "elbow_flex.Phase", 0) in bus.events
    assert ("write", "elbow_flex.Lock", 1) in bus.events
    assert not any(ev[0] == "enable_torque" for ev in bus.events)
    assert all(bus.regs[m]["Torque_Enable"] == 0 for m in ALL_JOINTS)

    # Leader read-before-write also keeps torque OFF with zero redundant EEPROM writes
    lbus = _FaithfulSTSBus()
    written = configure_safe_leader_registers(lbus, eeprom_settle_s=0.0)
    assert written == {}
    assert all(lbus.regs[m]["Torque_Enable"] == 0 for m in ALL_JOINTS)


def test_safe_enable_torque_staggered_goal_first_transient_retry_and_atomic_rollback() -> None:
    """P0-1: ACK Goal_Position strictly precedes Torque_Enable=1; transient id_=3 recovers; permanent rolls back."""
    present = {j: float(i * 5.0) for i, j in enumerate(ALL_JOINTS)}

    # Case A: 1 transient status-packet drop on elbow_flex (ID 3) -> flushes RX+TX and succeeds!
    bus_ok = _FaithfulSTSBus(fail_enable_counts={"elbow_flex": 1})
    enabled = safe_enable_torque_staggered(bus_ok, present, stagger_s=0.0, max_attempts=3, retry_backoff_s=0.0)
    assert enabled == list(ALL_JOINTS)
    assert bus_ok.rx_flushes >= 1 and bus_ok.tx_flushes >= 1 and bus_ok.port_handler.is_using is False
    goal_indices = [i for i, ev in enumerate(bus_ok.events) if ev[0] == "write" and ev[1].endswith(".Goal_Position")]
    en_indices = [i for i, ev in enumerate(bus_ok.events) if ev[0] == "enable_torque"]
    assert len(goal_indices) == 6 and len(en_indices) == 6
    assert max(goal_indices) < min(en_indices)  # EVERY Goal_Position ACKed BEFORE ANY Torque_Enable=1!

    # Case B: permanent failure on elbow_flex (ID 3) -> rolls back IDs 1..2 cleanly + Chinese joint hint!
    bus_fail = _FaithfulSTSBus(fail_enable_counts={"elbow_flex": 99})
    try:
        safe_enable_torque_staggered(bus_fail, present, stagger_s=0.0, max_attempts=2, retry_backoff_s=0.0)
        raise AssertionError("Expected RuntimeError on permanent id_=3 failure")
    except RuntimeError as exc:
        msg = str(exc)
        assert "ID 3 (elbow_flex / 肘部弯曲)" in msg
        assert "5V" in msg
    # No half-energized motors left behind!
    assert all(bus_fail.regs[m]["Torque_Enable"] == 0 for m in ALL_JOINTS)

    # safe_disable_torque_all tolerates single overloaded servo without blocking other 5
    bus_ov = _FaithfulSTSBus()
    for m in ALL_JOINTS:
        bus_ov.regs[m]["Torque_Enable"] = 1
    orig_dis = bus_ov.disable_torque

    def _flaky_dis(motors=None, num_retry=0):
        mlist = [motors] if isinstance(motors, str) else list(motors or ALL_JOINTS)
        if "gripper" in mlist:
            raise RuntimeError("[RxPacketError] Overload error on id_=6!")
        return orig_dis(motors, num_retry=num_retry)

    bus_ov.disable_torque = _flaky_dis  # type: ignore[method-assign]
    failed = safe_disable_torque_all(bus_ov, num_retry=1, retry_backoff_s=0.0)
    assert "gripper" in failed and len(failed) == 1
    assert all(bus_ov.regs[m]["Torque_Enable"] == 0 for m in ALL_JOINTS if m != "gripper")
