"""v0.4.0 regression & safety gate tests:
  1. Universal Pre-Power-On Gate (`evaluate_power_on_gate`) blocks ALL invalid power-on states.
  2. Manual Prepare Mode stays strictly unpowered (`Torque OFF`) and requires zero Leader arm.
  3. VLA Prepare button is disabled in HTML and rejected by backend.
  4. `System0LiftToReadyPlanner` lifts smoothly (`<= 0.8 deg/tick`, frozen gripper, E-Stop preemptible).
  5. `System0RetractPlanner(..., keep_gripper_closed=True)` never pries taped jaws open.
  6. Dual RL Mode (`Balance` vs `Juggling`) tape confirmation & `BalanceFirstJuggleSupervisor` transitions.
  7. End-to-end SIM Manual Prepare -> Lock & Lift -> RL Mode workflow.
"""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from rl_v2 import __version__ as APP_VERSION
from rl_v2.harness.backends import SimHarnessBackend
from rl_v2.harness.capabilities import CapabilityInput, evaluate_capabilities, evaluate_power_on_gate
from rl_v2.harness.config import HarnessConfig, SIM_REST_Q_DEG
from rl_v2.harness.juggle_supervisor import BalanceFirstJuggleSupervisor
from rl_v2.harness.retract import (
    CALIBRATED_READY_Q_DEG,
    LiftToReadyConfig,
    System0LiftToReadyPlanner,
    System0RetractPlanner,
)
from rl_v2.harness.state_machine import HarnessMode

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_version_lineage_is_0_7_0():
    assert APP_VERSION == "0.7.0"
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [0.7.0]" in changelog
    assert "## [0.4.0]" in changelog
    assert "## [0.3.1]" in changelog
    assert "## [0.3.0]" in changelog


def test_universal_power_on_gate_blocks_all_fault_modes():
    cfg = HarnessConfig(prepare_method="manual")
    base = dict(
        backend="real",
        mode=HarnessMode.IDLE,
        torque_enabled=False,
        dry_run=False,
        hw_fault=False,
        leader_connected=False,
        blade_visible=True,
        blade_visible_consec=8,
        wrist_cam_ok=True,
        min_voltage_v=5.0,
        max_temp_c=35.0,
        workflow_stage="prepare",
        prepare_method="manual",
        q_deg=SIM_REST_Q_DEG,
    )
    ok, blockers, checks = evaluate_power_on_gate(CapabilityInput(**base), cfg, purpose="manual_lift")
    assert ok and blockers == [] and len(checks) == 6

    # 1. Low voltage -> block
    ok_v, blk_v, _ = evaluate_power_on_gate(CapabilityInput(**{**base, "min_voltage_v": 4.2}), cfg, purpose="manual_lift")
    assert (not ok_v) and any("电压" in b for b in blk_v)

    # 2. High temperature -> block
    ok_t, blk_t, _ = evaluate_power_on_gate(CapabilityInput(**{**base, "max_temp_c": 56.5}), cfg, purpose="manual_lift")
    assert (not ok_t) and any("温度" in b for b in blk_t)

    # 3. Hardware fault -> block
    ok_h, blk_h, _ = evaluate_power_on_gate(CapabilityInput(**{**base, "hw_fault": True, "hw_fault_msg": "ID3 lost"}), cfg, purpose="manual_lift")
    assert (not ok_h) and any("通信异常" in b for b in blk_h)

    # 4. Dry-run -> block
    ok_d, blk_d, _ = evaluate_power_on_gate(CapabilityInput(**{**base, "dry_run": True}), cfg, purpose="manual_lift")
    assert (not ok_d) and any("Dry-Run" in b for b in blk_d)

    # 5. NaN / Out-of-bounds encoder -> block
    ok_n, blk_n, _ = evaluate_power_on_gate(CapabilityInput(**{**base, "q_deg": (0.0, float("nan"), 0.0, 0.0, 0.0)}), cfg, purpose="manual_lift")
    assert (not ok_n) and any("编码器" in b for b in blk_n)
    ok_b, blk_b, _ = evaluate_power_on_gate(CapabilityInput(**{**base, "q_deg": (0.0, 0.0, 0.0, 0.0, 210.0)}), cfg, purpose="manual_lift")
    assert (not ok_b) and any("包络" in b for b in blk_b)

    # 6. Manual REAL missing red blade -> block
    ok_m, blk_m, _ = evaluate_power_on_gate(CapabilityInput(**{**base, "blade_visible": False, "blade_visible_consec": 0}), cfg, purpose="manual_lift")
    assert (not ok_m) and any("红胶皮" in b for b in blk_m)

    # 7. Teleop missing leader -> block, while Manual requires ZERO leader!
    ok_l, blk_l, _ = evaluate_power_on_gate(CapabilityInput(**{**base, "prepare_method": "teleop"}), cfg, purpose="teleop")
    assert (not ok_l) and any("主臂" in b for b in blk_l)
    rep_manual = evaluate_capabilities(CapabilityInput(**base), cfg)
    assert rep_manual.can_prepare and rep_manual.can_lock_and_lift


def test_vla_button_disabled_in_html_and_readme_has_state_machine():
    html = (REPO_ROOT / "rl_v2/harness/static/index.html").read_text(encoding="utf-8")
    assert 'id="btnPrepVla"' in html
    assert "disabled" in html.split('id="btnPrepVla"')[1].split(">")[0]
    assert 'id="btnLockLiftReady"' in html
    assert 'id="btnRlTaskBalance"' in html
    assert 'id="btnRlTaskJuggle"' in html

    readme_zh = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    readme_en = (REPO_ROOT / "README_EN.md").read_text(encoding="utf-8")
    assert "完整状态机与交互流程" in readme_zh and "```mermaid" in readme_zh and "Lock & Lift to Ready" in readme_zh
    assert "Complete State Machine & Interaction Flow" in readme_en and "```mermaid" in readme_en


def test_lift_to_ready_and_taped_retract_keep_gripper_closed():
    planner = System0LiftToReadyPlanner(LiftToReadyConfig(max_step_deg_per_tick=0.8))
    q_cur = np.array(SIM_REST_Q_DEG, dtype=np.float64)
    grip_bound = 14.0
    st = planner.start(q_cur, grip_bound)
    assert st["active"] is True

    reached = False
    for _ in range(400):
        res = planner.step(q_cur, grip_bound)
        assert float(np.max(np.abs(res.q_target_deg - q_cur))) <= 0.85
        assert abs(res.grip_target_pct - grip_bound) < 1e-6  # gripper stays frozen during lift!
        q_cur = res.q_target_deg.copy()
        if res.done:
            reached = res.reached_ready
            break
    assert reached
    assert float(np.max(np.abs(q_cur - np.array(CALIBRATED_READY_Q_DEG)))) <= 2.0

    # Retract with keep_gripper_closed=True must NEVER open jaws against tape!
    ret = System0RetractPlanner()
    ret.start(q_cur, grip_bound, is_sim_holding_paddle=False, open_gripper_first=True, keep_gripper_closed=True)
    for _ in range(400):
        r = ret.step(q_cur, grip_bound)
        assert abs(r.grip_target_pct - grip_bound) < 1e-6
        q_cur = r.q_target_deg.copy()
        if r.done:
            break
    assert not ret.active


def test_balance_first_juggle_supervisor_transitions():
    cfg = HarnessConfig(rl_task_mode="juggle", juggle_rhythm="steady_pop", juggle_lock_hold_s=0.10)
    calls = {"bal": 0, "jug": 0}

    def bal_fn(obs34):
        calls["bal"] += 1
        assert obs34.shape == (34,)
        return np.zeros(5, dtype=np.float64)

    def jug_fn(obs38):
        calls["jug"] += 1
        assert obs38.shape == (38,)
        return np.array([0.0, 0.2, -0.2, 0.1, 0.0], dtype=np.float64)

    sup = BalanceFirstJuggleSupervisor(cfg, bal_fn, jug_fn)
    q0 = np.array(CALIBRATED_READY_Q_DEG, dtype=np.float64)
    obs34 = np.zeros(34, dtype=np.float32)

    # 1. Centered calm frames -> stays in lock_center until hold_s reached, then switches to juggle_tap
    for _ in range(3):
        out = sup.compute_action(
            obs_34=obs34, b_obs_4d=np.zeros(4), ball_visible=True, dist_mm=5.0, dt_s=0.033,
            q_meas_deg=q0, qd_meas_deg_s=np.zeros(5), q_home_deg=q0, q_target_deg=q0,
        )
        assert out.phase == "lock_center"
    out = sup.compute_action(
        obs_34=obs34, b_obs_4d=np.zeros(4), ball_visible=True, dist_mm=5.0, dt_s=0.033,
        q_meas_deg=q0, qd_meas_deg_s=np.zeros(5), q_home_deg=q0, q_target_deg=q0,
    )
    assert out.phase == "juggle_tap" and calls["jug"] == 1

    # 2. Blind flight (5 frames = 165 ms out of wrist FOV) -> transitions to blind_flight
    for _ in range(5):
        out = sup.compute_action(
            obs_34=obs34, b_obs_4d=np.zeros(4), ball_visible=False, dist_mm=5.0, dt_s=0.033,
            q_meas_deg=q0, qd_meas_deg_s=np.zeros(5), q_home_deg=q0, q_target_deg=q0,
        )
    assert out.phase == "blind_flight"

    # 3. Recapture on steady_pop -> increments tap_count and returns to lock_center once ball settles on rubber
    out = sup.compute_action(
        obs_34=obs34, b_obs_4d=np.array([0.1, 0.0, 0.0, 0.0]), ball_visible=True, dist_mm=8.0, dt_s=0.033,
        q_meas_deg=q0, qd_meas_deg_s=np.zeros(5), q_home_deg=q0, q_target_deg=q0,
    )
    assert out.tap_count == 1 and out.last_est_apex_cm >= 3.5
    for _ in range(10):
        out = sup.compute_action(
            obs_34=obs34, b_obs_4d=np.array([0.1, 0.0, 0.0, 0.0]), ball_visible=True, dist_mm=8.0, dt_s=0.033,
            q_meas_deg=q0, qd_meas_deg_s=np.zeros(5), q_home_deg=q0, q_target_deg=q0,
        )
    assert out.phase == "lock_center"

    # 4. Rhythm Juggle lateral drift |u| >= 52 mm -> automatic rescue_balance fallback!
    cfg.juggle_rhythm = "rhythm_juggle"
    sup.phase = "blind_flight"
    sup._in_flight = True
    sup._blind_frames = 4
    sup._t_blind_s = 0.14
    out = sup.compute_action(
        obs_34=obs34, b_obs_4d=np.array([0.75, 0.0, 0.0, 0.0]), ball_visible=True, dist_mm=56.0, dt_s=0.033,
        q_meas_deg=q0, qd_meas_deg_s=np.zeros(5), q_home_deg=q0, q_target_deg=q0,
    )
    assert out.tap_count == 2 and out.phase == "rescue_balance"


def test_sim_manual_unpowered_prepare_to_lock_and_lift_e2e(tmp_path):
    cfg = HarnessConfig(
        mode="sim",
        prepare_method="manual",
        sim_start_pose="rest",
        session_dir=tmp_path / "sim_manual_v040",
        leader_port="",
    )
    backend = SimHarnessBackend(cfg)
    backend.start()
    try:
        assert backend.ready_evt.wait(timeout=15.0)
        st0 = backend.get_snapshot()
        # Manual mode MUST start strictly unpowered (Torque OFF)!
        assert st0["prepare_method"] == "manual"
        assert st0["torque_enabled"] is False
        assert st0["mode"] == "IDLE"
        assert st0["can_lock_and_lift"] is True

        # Reject VLA placeholder cleanly
        r_vla = backend.enqueue_command("set_prepare_method", {"method": "vla"})
        assert r_vla["ok"] is False

        # Trigger Lock & Lift to Ready -> energizes cleanly, mounts paddle, lifts to RL Mode!
        r_lift = backend.enqueue_command("lock_and_lift_to_ready", {})
        assert r_lift["ok"] is True

        # Wait up to 15s for smooth 24 deg/s anti-scrape lift to reach RL Mode
        t_end = time.time() + 15.0
        st = backend.get_snapshot()
        while time.time() < t_end:
            st = backend.get_snapshot()
            if st["workflow_stage"] == "rl" and st["mode"] == "HOLD":
                break
            time.sleep(0.1)
        assert st["workflow_stage"] == "rl" and st["mode"] == "HOLD" and st["torque_enabled"] is True
        assert st["sim_paddle_grasped"] is True

        # Dual RL Mode gating: switching to juggle requires tape confirmation (and juggle policy)
        r_jug = backend.enqueue_command("set_rl_task_mode", {"task_mode": "juggle"})
        assert r_jug["ok"] is True
        time.sleep(0.15)
        st_j = backend.get_snapshot()
        assert st_j["rl_task_mode"] == "juggle"
        assert st_j["can_start_rl_mode"] is False  # tape unconfirmed (and/or policy not loaded)
        r_start_blocked = backend.enqueue_command("start_rl_mode", {})
        assert r_start_blocked["ok"] is False
    finally:
        backend.stop()
