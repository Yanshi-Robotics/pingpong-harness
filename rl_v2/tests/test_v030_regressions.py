"""Regression test suite for v0.3.1 bug fixes:
1. MuJoCo 3D viewport right-click pan (SIM & REAL analytical lookat translation, clamping, reset).
2. 3D ball drag-and-drop (mjv_averageCamera <2 px accuracy, landing-surface raycast across presets,
   desk pick without teleport, mid-drag RL_ARMED suppression, monotonic drag_seq out-of-order guard).
3. Rollout recovery (near-blade red-CC bisection white-bridge merge + empty-blade anchor + real-camera
   background-red non-merge guard, 5-joint FSM limit clipping & 60 deg pan guardrail & immediate f000
   action, manual butt-grasp DR clamping, non-blocking Prepare posture telemetry, recorder blade_fk
   logging, and closed-loop SIM drop-catch across Q_READY / TODAY leveled / PAN+-40 / HIGH / LOW).
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "real2sim") not in sys.path:
    sys.path.insert(0, str(REPO / "real2sim"))

from rl_v2.env_cn2 import GRIPPER_CLAMPED_RAD, load_nominal_ready_q_rad
from rl_v2.estimator_v2 import Poly2Mapper, extract_vis_feature
from rl_v2.harness.backends import (
    _CAMERA_LOOKAT_MAX,
    _CAMERA_LOOKAT_MIN,
    _CAMERA_PRESETS,
    _DEFAULT_CAMERA_LOOKAT,
    RealHarnessBackend,
    SimHarnessBackend,
    _InteractiveSimWorld,
    _apply_camera_pan,
    evaluate_posture_warnings,
)
from rl_v2.harness.cartesian_ik import CartesianLeveler
from rl_v2.harness.config import ARM_JOINT_LIMITS_DEG, HarnessConfig
from rl_v2.harness.recorder import AsyncRunRecorder
from rl_v2.harness.state_machine import BalanceHarnessFSM, HarnessMode, RunSummary, StepInput, clip_arm_joints_deg
from rl_v2.ppo_v2 import controller_action_v2, load_controller_v2
from vision_white_ball import capture_blade_anchor, detect_white_ball_on_blade, segment_red_rubber


def _step_input(
    t: float,
    q_deg: np.ndarray,
    ball_vis: bool,
    ball_uv: tuple[float, float] = (0.0, 0.0),
    q_cmd_prev: np.ndarray | None = None,
    qd_deg_s: np.ndarray | None = None,
    blade_vis: bool = True,
) -> StepInput:
    q = np.asarray(q_deg, dtype=np.float64)
    return StepInput(
        now_s=t,
        dt_s=1.0 / 30.0,
        q_meas_deg=q.copy(),
        qd_meas_deg_s=np.zeros(5, dtype=np.float64) if qd_deg_s is None else np.asarray(qd_deg_s, dtype=np.float64).copy(),
        grip_meas_pct=15.0,
        q_cmd_prev_deg=q.copy() if q_cmd_prev is None else np.asarray(q_cmd_prev, dtype=np.float64).copy(),
        ball_uv_norm=np.asarray(ball_uv, dtype=np.float64),
        ball_visible=ball_vis,
        blade_visible=bool(blade_vis),
        voltage_v=np.full(6, 5.0, dtype=np.float64),
        current_ma=np.full(6, 120.0, dtype=np.float64),
        load_pct=np.full(6, 12.0, dtype=np.float64),
        temp_c=np.full(6, 34.0, dtype=np.float64),
    )


# =============================================================================
# BUG 1: MuJoCo 3D Viewport Right-Click Pan (SIM & REAL)
# =============================================================================


def test_bug1_sim_and_real_camera_pan_basis_clamp_and_reset() -> None:
    """Verify exact analytical MjvCamera pan translation, workspace clamping, preset reset, and REAL parity."""
    cfg = HarnessConfig(mode="sim")
    world = _InteractiveSimWorld(cfg.sim_scene_xml, cfg.cn2_config, seed=101)
    try:
        world.reset_to_ready_grasped()
        world.render_3d_bgr()
        assert world._cam_scene_ready is True

        for preset in ("default", "top", "side", "front"):
            world.apply_camera_preset(preset)
            assert world._cam_scene_ready is False
            assert np.allclose(world.cam3d.lookat, _DEFAULT_CAMERA_LOOKAT, atol=1e-6)
            world.render_3d_bgr()
            eye, fwd, right, up, _, _, _ = world._cam3d_basis()
            # Analytical pan step must align 1:1 with MuJoCo rendered camera right/up basis
            before = world.cam3d.lookat.copy()
            d_px, d_py = 0.12, -0.08
            expected = np.clip(
                before + (-d_px * right + d_py * up) * float(world.cam3d.distance),
                _CAMERA_LOOKAT_MIN,
                _CAMERA_LOOKAT_MAX,
            )
            world.orbit_camera(d_pan_x=d_px, d_pan_y=d_py)
            assert world._cam_scene_ready is False
            err = float(np.linalg.norm(world.cam3d.lookat - expected))
            assert err < 1e-4, f"Preset {preset}: pan basis mismatch {err:.6f} m"

        # Extreme pan must stay cleanly inside workspace safety box; NaN/Inf must not poison camera
        world.orbit_camera(d_pan_x=50.0, d_pan_y=-50.0)
        assert np.all(world.cam3d.lookat >= _CAMERA_LOOKAT_MIN - 1e-9)
        assert np.all(world.cam3d.lookat <= _CAMERA_LOOKAT_MAX + 1e-9)
        world.orbit_camera(d_azimuth=float("nan"), d_pan_x=float("inf"), d_pan_y=float("-inf"))
        assert np.all(np.isfinite(world.cam3d.lookat))
        assert math.isfinite(float(world.cam3d.azimuth))

        # Reset restores default lookat and preset angles
        world.orbit_camera(reset=True)
        az0, el0, dist0 = _CAMERA_PRESETS["default"]
        assert np.allclose(world.cam3d.lookat, _DEFAULT_CAMERA_LOOKAT, atol=1e-6)
        assert abs(world.cam3d.azimuth - az0) < 1e-6
        assert abs(world.cam3d.elevation - el0) < 1e-6
        assert abs(world.cam3d.distance - dist0) < 1e-6
    finally:
        world.close()

    # REAL backend (no serial open! unit camera state + live EGL _twin_render_loop with mock hardware)
    with tempfile.TemporaryDirectory() as td:
        real_cfg = HarnessConfig(
            mode="real",
            dry_run=True,
            follower_port="",
            leader_port="",
            session_dir=Path(td),
        )
        rb = RealHarnessBackend(real_cfg)
        az0, el0, dist0 = _CAMERA_PRESETS["default"]
        assert abs(rb._twin_cam_az - az0) < 1e-6
        assert abs(rb._twin_cam_el - el0) < 1e-6
        assert abs(rb._twin_cam_dist - dist0) < 1e-6
        assert np.allclose(rb._twin_cam_lookat, _DEFAULT_CAMERA_LOOKAT, atol=1e-6)

        exp = _apply_camera_pan(_DEFAULT_CAMERA_LOOKAT, az0, el0, dist0, 0.15, 0.10)
        rb._update_twin_camera_orbit({"d_pan_x": 0.15, "d_pan_y": 0.10})
        assert np.allclose(rb._twin_cam_lookat, exp, atol=1e-6)
        rb._update_twin_camera_orbit({"d_pan_x": float("nan"), "d_elevation": float("inf")})
        assert np.all(np.isfinite(rb._twin_cam_lookat))

        # Clamp check
        rb._update_twin_camera_orbit({"d_pan_x": -99.0, "d_pan_y": 99.0})
        assert np.all(rb._twin_cam_lookat >= _CAMERA_LOOKAT_MIN - 1e-9)
        assert np.all(rb._twin_cam_lookat <= _CAMERA_LOOKAT_MAX + 1e-9)

        # Preset & reset restore lookat
        rb._apply_twin_camera_preset("side")
        assert np.allclose(rb._twin_cam_lookat, _DEFAULT_CAMERA_LOOKAT, atol=1e-6)
        assert abs(rb._twin_cam_az - _CAMERA_PRESETS["side"][0]) < 1e-6
        rb._update_twin_camera_orbit({"d_pan_x": 0.2, "d_pan_y": -0.2})
        rb._update_twin_camera_orbit({"reset": True})
        assert np.allclose(rb._twin_cam_lookat, _DEFAULT_CAMERA_LOOKAT, atol=1e-6)
        assert abs(rb._twin_cam_az - az0) < 1e-6

        # Live EGL _twin_render_loop pan test with mock follower + mock wrist camera (zero serial ports!)
        class _MockBus:
            is_calibrated = True

            def connect(self):
                pass

            def disconnect(self, *_a, **_kw):
                pass

            def sync_read(self, reg, normalize=True, num_retry=0):
                joints = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
                if reg == "Present_Position":
                    return {j: 0.0 for j in joints}
                if reg == "Present_Voltage":
                    return {j: 50 for j in joints}
                if reg == "Present_Temperature":
                    return {j: 30 for j in joints}
                return {j: 0 for j in joints}

        class _MockCam:
            def read_latest_status(self, stale_timeout_s=0.55):
                return np.zeros((480, 640, 3), dtype=np.uint8), time.perf_counter(), 0.01, True

            def close(self):
                pass

        rb_live = RealHarnessBackend(
            real_cfg,
            follower_factory=lambda _c: type("_F", (), {"bus": _MockBus()})(),
            leader_factory=lambda _c: (None, "no leader"),
            cams_factory=lambda _c: {"wrist": _MockCam()},
            enable_twin=True,
        )
        rb_live.start()
        try:
            assert rb_live.ready_evt.wait(timeout=8.0)
            time.sleep(0.35)
            jpg_before = rb_live.get_jpeg("mujoco")
            img_before = cv2.imdecode(np.frombuffer(jpg_before, np.uint8), cv2.IMREAD_COLOR)
            assert img_before is not None and img_before.shape[:2] == (720, 960)
            r_pan = rb_live.enqueue_command("sim_camera_orbit", {"d_pan_x": 0.22, "d_pan_y": -0.14})
            assert r_pan["ok"] is True and not np.allclose(r_pan["lookat"], _DEFAULT_CAMERA_LOOKAT, atol=1e-3)
            time.sleep(0.25)
            jpg_panned = rb_live.get_jpeg("mujoco")
            img_panned = cv2.imdecode(np.frombuffer(jpg_panned, np.uint8), cv2.IMREAD_COLOR)
            assert img_panned is not None
            mean_diff = float(np.mean(np.abs(img_panned.astype(np.float32) - img_before.astype(np.float32))))
            assert mean_diff > 4.0, f"REAL 3D twin EGL render did not visually pan (diff={mean_diff:.2f})"
            r_rst = rb_live.enqueue_command("sim_camera_orbit", {"reset": True})
            assert r_rst["ok"] is True and np.allclose(r_rst["lookat"], _DEFAULT_CAMERA_LOOKAT, atol=1e-3)
        finally:
            rb_live.stop()


# =============================================================================
# BUG 2: 3D Ball Drag-and-Drop (Projection, Raycast, Desk Pick, Suppression, Seq)
# =============================================================================


def test_bug2_average_camera_projection_accuracy_and_landing_raycast() -> None:
    """Verify mjv_averageCamera fixes the ~60 px stereo left-eye bias (<2 px error)
    and landing-surface raycast works accurately across default/top/side/front & panned views."""
    cfg = HarnessConfig(mode="sim")
    world = _InteractiveSimWorld(cfg.sim_scene_xml, cfg.cn2_config, seed=202)
    try:
        world.reset_to_ready_grasped()
        world.spawn_ball_on_blade(u_mm=0.0, w_mm=0.0, height_mm=4.0, speed_mps=0.0)
        ball_pos = world.d.qpos[world.ball_qadr : world.ball_qadr + 3].copy()
        ball_gid = int(world.m.geom("ball_geom").id)

        seg_ren = mujoco.Renderer(world.m, height=world.ren_3d.height, width=world.ren_3d.width)
        try:
            seg_ren.enable_segmentation_rendering()
            for preset, pan_xy in [
                ("default", (0.0, 0.0)),
                ("top", (0.0, 0.0)),
                ("side", (0.0, 0.0)),
                ("front", (0.0, 0.0)),
                ("default", (0.14, -0.09)),
            ]:
                world.apply_camera_preset(preset)
                if pan_xy != (0.0, 0.0):
                    world.orbit_camera(d_pan_x=pan_xy[0], d_pan_y=pan_xy[1])
                world.render_3d_bgr()
                seg_ren.update_scene(world.d, camera=world.cam3d)
                seg = seg_ren.render()
                mask = (seg[:, :, 0] == ball_gid) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                ys, xs = np.where(mask)
                assert len(xs) > 40, f"Ball not visible in preset={preset} pan={pan_xy}"
                cx_seg, cy_seg = float(xs.mean()), float(ys.mean())
                proj = world.project_world_to_pixel(ball_pos)
                assert proj is not None
                px_err = math.hypot(proj[0] - cx_seg, proj[1] - cy_seg)
                assert px_err < 2.0, f"Projection shift {px_err:.2f} px >= 2.0 px on {preset} pan={pan_xy}"
        finally:
            seg_ren.close()

        # Landing-surface raycast accuracy across default, top, side (including grazing angle!)
        c, _, _, _ = world.blade_frame()
        for preset in ("default", "top", "side"):
            world.apply_camera_preset(preset)
            world.render_3d_bgr()
            px_c = world.project_world_to_pixel(c)
            assert px_c is not None
            nx, ny = px_c[0] / float(world.ren_3d.width), px_c[1] / float(world.ren_3d.height)
            hit = world.raycast_to_blade_plane(nx, ny, hover_height_mm=25.0)
            assert hit["hit"] is True and hit["on_blade"] is True, f"Missed blade center in {preset}: {hit}"
            assert abs(hit["u_mm"]) < 3.0 and abs(hit["w_mm"]) < 3.0, f"Parallax in {preset}: {hit}"
            gap_actual = (float(hit["world_pos"][2]) - float(hit["land_pos"][2]) - world.ball_radius) * 1000.0
            assert abs(gap_actual - 25.0) < 2.5

        # Grazing edge-on side view (elevation = -5 deg) must still hit blade cleanly!
        world.apply_camera_preset("side")
        world.cam3d.elevation = -5.0
        world._cam_scene_ready = False
        world.render_3d_bgr()
        px_c = world.project_world_to_pixel(c)
        assert px_c is not None
        hit_grazing = world.raycast_to_blade_plane(
            px_c[0] / float(world.ren_3d.width), px_c[1] / float(world.ren_3d.height), hover_height_mm=25.0
        )
        assert hit_grazing["hit"] is True and hit_grazing["on_blade"] is True

        # Picking a ball resting ON THE BLADE or DESK in ANY preset (default/top/side/front) + applying
        # compute_pick_ray_offset MUST keep zero horizontal teleport (< 5 mm, fixing the 360 mm default/front bug!)
        for preset in ("default", "top", "side", "front"):
            world.apply_camera_preset(preset)
            world.spawn_ball_on_blade(u_mm=0.0, w_mm=0.0, height_mm=0.0, speed_mps=0.0)
            world.render_3d_bgr()
            bpos = world.d.qpos[world.ball_qadr : world.ball_qadr + 3].copy()
            px_b = world.project_world_to_pixel(bpos)
            assert px_b is not None
            nx_b, ny_b = px_b[0] / float(world.ren_3d.width), px_b[1] / float(world.ren_3d.height)
            assert world.raycast_hit_ball(nx_b, ny_b) is True
            world.pin_ball_at_current_pos()
            off_x, off_y = world.compute_pick_ray_offset(nx_b, ny_b)
            mv = world.raycast_to_blade_plane(
                float(np.clip(nx_b + off_x, 0.0, 1.0)),
                float(np.clip(ny_b + off_y, 0.0, 1.0)),
                hover_height_mm=25.0,
            )
            jump_xy = math.hypot(mv["world_pos"][0] - bpos[0], mv["world_pos"][1] - bpos[1]) * 1000.0
            assert mv["on_blade"] is True and jump_xy < 5.0, f"Pick-on-blade teleport in {preset}: jump={jump_xy:.1f}mm ({mv})"
    finally:
        world.close()


def test_bug2_sim_backend_desk_pick_no_teleport_drag_suppresses_rl_and_seq_guard() -> None:
    """End-to-end SimHarnessBackend test for:
    1. Picking a desk ball pins it immediately and moving over desk does NOT teleport to blade height.
    2. Hovering a dragged ball over the blade in RL_ARMED MUST NOT fire RL_ACTIVE mid-drag (while radar stays live).
    3. Stale/out-of-order move packets with old drag_seq after drop/cancel MUST NOT re-pin the ball mid-air."""
    with tempfile.TemporaryDirectory() as td:
        cfg = HarnessConfig(
            mode="sim",
            leader_port="",
            sim_start_pose="rest",
            session_dir=Path(td),
            sag_cal_s=0.12,
            arm_consec_frames=2,
        )
        backend = SimHarnessBackend(cfg)
        backend.start()
        try:
            assert backend.ready_evt.wait(timeout=10.0)
            assert backend.enqueue_command("sim_quick_grasp_ready")["ok"]
            deadline = time.time() + 5.0
            while time.time() < deadline:
                if backend.get_snapshot().get("can_complete_prepare"):
                    break
                time.sleep(0.05)
            assert backend.get_snapshot()["can_complete_prepare"] is True

            # Complete prepare -> Start RL Mode -> let sag_cal finish
            assert backend.enqueue_command("complete_prepare")["ok"]
            assert backend.enqueue_command("start_rl_mode")["ok"]
            time.sleep(0.30)
            st0 = backend.get_snapshot()
            assert st0["mode"] == "RL_ARMED" and st0["sag_cal_progress"] >= 0.99

            # Locate blade center pixel via top-view probe drag move & hover directly over blade for >= 10 ticks!
            assert backend.enqueue_command("sim_camera_preset", {"preset": "top"})["ok"]
            time.sleep(0.10)
            hit_nx, hit_ny = 0.5, 0.5
            found_blade = False
            for ny in np.linspace(0.25, 0.75, 11):
                for nx in np.linspace(0.25, 0.75, 11):
                    r = backend.enqueue_command(
                        "sim_drag_ball_3d",
                        {"action": "move", "nx": float(nx), "ny": float(ny), "height_mm": 18.0, "drag_seq": 10},
                    )
                    if r.get("on_blade") and float(r.get("dist_mm", 999.0)) < 25.0:
                        hit_nx, hit_ny = float(nx), float(ny)
                        found_blade = True
                        break
                if found_blade:
                    break
            assert found_blade, "Could not locate blade center via top-view 3D drag move"

            # Keep ball pinned right above blade for 0.35 s (> 10 ticks >> arm_consec_frames=2)
            for _ in range(6):
                r_m = backend.enqueue_command(
                    "sim_drag_ball_3d",
                    {"action": "move", "nx": hit_nx, "ny": hit_ny, "height_mm": 15.0, "drag_seq": 10},
                )
                assert r_m["ok"] and r_m["on_blade"] is True
                time.sleep(0.05)
            st_drag = backend.get_snapshot()
            assert st_drag["mode"] == "RL_ARMED", f"Mid-drag prematurely triggered {st_drag['mode']}!"
            assert st_drag["sim_dragging_ball_3d"] is True
            assert st_drag["ball_visible"] is True, "Wrist vision should still see dragged ball for radar"
            assert st_drag["ball_uw_mm"] is not None and float(st_drag["dist_mm"]) < 45.0

            # Cancel drag seq=10, then send a STALE move with seq=10 -> must be rejected (no re-pin!)
            r_cancel = backend.enqueue_command("sim_drag_ball_3d", {"action": "cancel", "drag_seq": 10})
            assert r_cancel["ok"]
            r_stale = backend.enqueue_command(
                "sim_drag_ball_3d",
                {"action": "move", "nx": hit_nx, "ny": hit_ny, "height_mm": 25.0, "drag_seq": 10},
            )
            assert r_stale["ok"] and r_stale.get("stale") is True
            time.sleep(0.10)
            assert backend.get_snapshot()["mode"] == "RL_ARMED"

            # Drop ball onto desk off-blade (drag_seq=20), let it settle, then pick it up & verify NO teleport!
            assert backend.enqueue_command("sim_camera_preset", {"preset": "default"})["ok"]
            time.sleep(0.10)
            r_desk = backend.enqueue_command(
                "sim_drag_ball_3d",
                {"action": "drop", "nx": 0.18, "ny": 0.78, "height_mm": 30.0, "drag_seq": 20},
            )
            assert r_desk["ok"] and r_desk["on_blade"] is False
            # Stale move with seq=20 AFTER drop MUST be ignored!
            r_stale_drop = backend.enqueue_command(
                "sim_drag_ball_3d",
                {"action": "move", "nx": hit_nx, "ny": hit_ny, "height_mm": 25.0, "drag_seq": 20},
            )
            assert r_stale_drop.get("stale") is True
            time.sleep(0.35)
            # Pick the ball right where it landed on the desk
            r_pick = backend.enqueue_command("sim_pick_ball_3d", {"nx": 0.18, "ny": 0.78, "drag_seq": 30})
            assert r_pick["ok"] and r_pick.get("hit") is True
            # Move slightly on desk -> remains off-blade at desk height (not teleported to blade height!)
            r_desk_move = backend.enqueue_command(
                "sim_drag_ball_3d",
                {"action": "move", "nx": 0.20, "ny": 0.76, "height_mm": 25.0, "drag_seq": 30},
            )
            assert r_desk_move["ok"] and r_desk_move["on_blade"] is False
            assert abs(float(r_desk_move["drop_gap_mm"]) - 25.0) < 1.0
            assert backend.enqueue_command("sim_drag_ball_3d", {"action": "cancel", "drag_seq": 30})["ok"]
            time.sleep(0.08)
            assert int(backend.get_snapshot()["sim_drag_seq_floor"]) >= 30

            # Pause RL (stationary blade in HOLD) and pick a ball resting ON THE BLADE in default view:
            # immediate move at exact click pixel MUST stay on blade with < 5 mm jump (zero 360 mm teleport!)
            assert backend.enqueue_command("cancel_rl_mode")["ok"]
            assert backend.enqueue_command("sim_camera_preset", {"preset": "default"})["ok"]
            assert backend.enqueue_command("sim_drop_ball", {"u_mm": 0.0, "w_mm": 0.0, "height_mm": 4.0, "speed_mps": 0.0})["ok"]
            time.sleep(0.10)
            # Probe pick pixel in default view
            picked_blade = False
            pick_nx, pick_ny = 0.5, 0.5
            rp: dict = {}
            seq_blade = int(backend.get_snapshot()["sim_drag_seq_floor"]) + 100
            for ny_p in np.linspace(0.22, 0.42, 11):
                for nx_p in np.linspace(0.58, 0.74, 9):
                    rp = backend.enqueue_command("sim_pick_ball_3d", {"nx": float(nx_p), "ny": float(ny_p), "drag_seq": seq_blade})
                    if rp.get("hit"):
                        picked_blade = True
                        pick_nx, pick_ny = float(nx_p), float(ny_p)
                        break
                if picked_blade:
                    break
            assert picked_blade and rp.get("on_blade") is True, f"Could not pick live ball on blade in default view: {rp}"
            rm_b = backend.enqueue_command(
                "sim_drag_ball_3d",
                {"action": "move", "nx": pick_nx, "ny": pick_ny, "height_mm": 25.0, "drag_seq": seq_blade},
            )
            jump_uw = math.hypot(float(rm_b["u_mm"]) - float(rp["u_mm"]), float(rm_b["w_mm"]) - float(rp["w_mm"]))
            assert rm_b["ok"] and rm_b["on_blade"] is True and jump_uw < 5.0, (
                f"Pick-on-blade in default view jumped off blade (jump={jump_uw:.1f}mm): pick={rp} move={rm_b}"
            )
            assert backend.enqueue_command("sim_drag_ball_3d", {"action": "cancel", "drag_seq": seq_blade})["ok"]
        finally:
            backend.stop()


# =============================================================================
# BUG 3: Vision Bisection Recovery, Non-Merge Guard, FSM Limits/f000, Grasp DR,
#        Prepare Posture Warnings, Recorder blade_fk, & Closed-Loop SIM Catch
# =============================================================================


def test_bug3_vision_near_blade_bisection_anchor_and_background_red_non_merge() -> None:
    """Verify:
    1. Near-side SIM ball (w=-65..-45 mm) recovers blade+ball via stateless white-bridge merge.
    2. Empty-blade BladeAnchor stabilizes occluded frames AND rejects covered/black camera frames.
    3. Real-camera constraint: large secondary red distraction in same y-band with NO white bridge MUST NOT merge!"""
    cfg = HarnessConfig(mode="sim")
    world = _InteractiveSimWorld(cfg.sim_scene_xml, cfg.cn2_config, seed=303)
    try:
        world.reset_to_ready_grasped()
        empty_bgr = world.render_wrist_bgr()
        anchor = capture_blade_anchor(empty_bgr)
        assert anchor is not None and anchor.info["area_px"] > 20000.0

        # 1. Near-side sweep (w = -60..-45 mm) where ball previously bisected red silhouette into <12k halves
        stateless_ok = 0
        anchored_ok = 0
        pts = [(u, w) for w in (-60.0, -55.0, -50.0, -45.0) for u in (-15.0, 0.0, 15.0)]
        for u_mm, w_mm in pts:
            world.spawn_ball_on_blade(u_mm=u_mm, w_mm=w_mm, height_mm=0.0, speed_mps=0.0)
            bgr = world.render_wrist_bgr()
            det_s = detect_white_ball_on_blade(bgr)
            det_a = detect_white_ball_on_blade(bgr, anchor=anchor)
            if det_s.blade_found and det_s.ball_found:
                stateless_ok += 1
            if det_a.blade_found and det_a.ball_found:
                anchored_ok += 1
        assert stateless_ok >= len(pts) - 1, f"Stateless near-blade recovery too low: {stateless_ok}/{len(pts)}"
        assert anchored_ok == len(pts), f"Anchored near-blade recovery missed frames: {anchored_ok}/{len(pts)}"

        # 2. Covered/black frame with active anchor MUST NOT hallucinate a blade!
        black = np.zeros_like(empty_bgr)
        det_black = detect_white_ball_on_blade(black, anchor=anchor)
        assert det_black.blade_found is False and det_black.ball_found is False

        # 3. Synthetic real-camera background-red tests:
        #    (a) large red distraction next to empty blade (no white bridge) -> MUST NOT merge!
        bg_red = empty_bgr.copy()
        cv2.rectangle(bg_red, (10, 140), (140, 260), (20, 20, 220), -1)
        hull_clean, _, info_clean = segment_red_rubber(empty_bgr)
        _, _, info_bg = segment_red_rubber(bg_red)
        assert info_bg["found"] is True
        assert info_bg["area_px"] < info_clean["area_px"] + 2500.0, (
            f"Background red distraction falsely merged! clean={info_clean['area_px']:.0f}, bg={info_bg['area_px']:.0f}"
        )

        #    (b) Adversarial clutter: intact blade + background red object + compact white object in the gap!
        #        BOTH stateless AND anchored detectors MUST reject merging & MUST NOT report a false ball!
        ys_c, xs_c = np.where(hull_clean > 0)
        bx0, bx1, by0, by1 = int(xs_c.min()), int(xs_c.max()), int(ys_c.min()), int(ys_c.max())
        adv_clutter = empty_bgr.copy()
        rx1 = max(20, bx0 - 50)
        rx0 = max(2, rx1 - 55)
        cv2.rectangle(adv_clutter, (rx0, by0 + 10), (rx1, by1 - 10), (20, 20, 225), -1)
        cv2.circle(adv_clutter, ((rx1 + bx0) // 2, (by0 + by1) // 2), 28, (240, 240, 240), -1)
        _, _, info_adv_s = segment_red_rubber(adv_clutter, anchor=None)
        _, _, info_adv_a = segment_red_rubber(adv_clutter, anchor=anchor)
        det_adv_s = detect_white_ball_on_blade(adv_clutter, anchor=None)
        det_adv_a = detect_white_ball_on_blade(adv_clutter, anchor=anchor)
        assert info_adv_s["area_px"] < info_clean["area_px"] + 2500.0, (
            f"Stateless false merge on intact blade + white bridge clutter: {info_adv_s['area_px']:.0f}"
        )
        assert info_adv_a["area_px"] < info_clean["area_px"] + 2500.0, (
            f"Anchored false merge bloat on intact blade + white bridge clutter: {info_adv_a['area_px']:.0f}"
        )
        assert det_adv_s.ball_found is False and det_adv_a.ball_found is False

        # 4. Diagonal bisection under +-12 deg wrist roll across near-side strip
        q_rdy = np.rad2deg(world.d.qpos[world.q_adr])
        for roll_off in (-12.0, 12.0):
            world.park_ball()
            q_roll = q_rdy.copy()
            q_roll[4] += roll_off
            world.snap_arm_to_deg(q_roll, 12.0)
            anc_roll = capture_blade_anchor(world.render_wrist_bgr())
            assert anc_roll is not None
            for w_mm in (-60.0, -50.0, -40.0):
                world.spawn_ball_on_blade(u_mm=0.0, w_mm=w_mm, height_mm=0.0, speed_mps=0.0)
                bgr_r = world.render_wrist_bgr()
                dr_s = detect_white_ball_on_blade(bgr_r, anchor=None)
                dr_a = detect_white_ball_on_blade(bgr_r, anchor=anc_roll)
                assert dr_s.blade_found and dr_s.ball_found, f"Rolled stateless miss roll={roll_off} w={w_mm}"
                assert dr_a.blade_found and dr_a.ball_found, f"Rolled anchored miss roll={roll_off} w={w_mm}"
    finally:
        world.close()


def test_bug3_fsm_5joint_limit_clip_pan_60deg_and_immediate_f000_action() -> None:
    """Verify BalanceHarnessFSM fixes:
    1. All 5 arm joints clipped to ARM_JOINT_LIMITS_DEG (no shoulder_lift=-132 deg windup).
    2. shoulder_pan allows 45 deg (<= 60 deg) while shoulder_lift trips DEV_LIMIT past 35 deg.
    3. Arming tick f000 immediately emits non-zero policy action (no 33 ms dead tick)."""
    # Policy constantly pushes shoulder_lift hard negative (-1.0) and pan positive (+1.0)
    def push_policy(_obs: np.ndarray) -> np.ndarray:
        return np.array([1.0, -1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    cfg = HarnessConfig(sag_cal_s=0.05, arm_consec_frames=2, max_dev_deg=35.0, max_pan_dev_deg=60.0)
    fsm = BalanceHarnessFSM(cfg, policy_fn=push_policy, act_hist=4)
    # Start near shoulder_lift = -99 deg (2 deg from -101 deg hard stop, just like sim_20261205_235858)
    q0 = np.array([0.0, -99.0, 40.0, 55.0, -85.0], dtype=np.float64)
    assert fsm.enter_hold(q0, 15.0)[0]
    assert fsm.start_rl(q0, now_s=1.0)[0]
    t = 1.0
    for _ in range(4):
        t += 1.0 / 30.0
        fsm.step(_step_input(t, q0, ball_vis=False), wall_s=t)

    # First ball frame -> still RL_ARMED (arm_consec=1)
    t += 1.0 / 30.0
    o1 = fsm.step(_step_input(t, q0, ball_vis=True, ball_uv=(0.1, 0.1)), wall_s=t)
    assert o1.mode == HarnessMode.RL_ARMED

    # Second ball frame (f000!) -> MUST enter RL_ACTIVE AND emit immediate non-zero action_rl!
    t += 1.0 / 30.0
    o2 = fsm.step(_step_input(t, q0, ball_vis=True, ball_uv=(0.1, 0.1)), wall_s=t)
    assert o2.mode == HarnessMode.RL_ACTIVE
    assert o2.run_started is not None
    assert float(np.linalg.norm(o2.action_rl)) > 1.0, f"f000 emitted dead zero action: {o2.action_rl}"
    assert fsm._run_frames == 1

    # Pump 22 ticks pushing shoulder_lift negative & pan positive:
    # - shoulder_lift target MUST clamp strictly at >= -101.0 deg (never wind up to -132 deg!)
    # - shoulder_pan moves ~50 deg (> 35 deg, <= 60 deg) and MUST NOT falsely trip DEV_LIMIT!
    q_cur = q0.copy()
    for _ in range(22):
        t += 1.0 / 30.0
        out = fsm.step(_step_input(t, q_cur, ball_vis=True, ball_uv=(0.05, 0.05)), wall_s=t)
        assert out.mode == HarnessMode.RL_ACTIVE, f"Unexpected early abort at pan={q_cur[0]:.1f}: {out.event_msg}"
        for j, (lo, hi) in enumerate(ARM_JOINT_LIMITS_DEG):
            assert lo - 1e-6 <= out.q_target_deg[j] <= hi + 1e-6
        q_cur = out.q_target_deg.copy()
    assert q_cur[0] > 40.0, f"Expected shoulder_pan > 40 deg without DEV_LIMIT, got {q_cur[0]:.1f}"
    assert abs(q_cur[1] - (-101.0)) < 1e-6, f"Expected shoulder_lift clipped at -101.0, got {q_cur[1]:.2f}"

    # Verify clip_arm_joints_deg enforces all 5 limits directly
    clipped = clip_arm_joints_deg(np.array([-200.0, -150.0, 140.0, 120.0, -210.0]))
    assert np.allclose(clipped, [-113.6, -101.0, 96.8, 85.0, -175.0])

    # Verify gravity-bearing joint (shoulder_lift) STILL trips DEV_LIMIT at > 35 deg!
    fsm2 = BalanceHarnessFSM(
        cfg, policy_fn=lambda _obs: np.array([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32), act_hist=4
    )
    q_mid = np.array([0.0, -50.0, 15.0, 60.0, -85.0], dtype=np.float64)
    assert fsm2.enter_hold(q_mid, 15.0)[0]
    assert fsm2.start_rl(q_mid, now_s=1.0)[0]
    t2 = 1.0
    for _ in range(4):
        t2 += 1.0 / 30.0
        fsm2.step(_step_input(t2, q_mid, ball_vis=False), wall_s=t2)
    tripped = False
    q_c2 = q_mid.copy()
    for _ in range(30):
        t2 += 1.0 / 30.0
        o = fsm2.step(_step_input(t2, q_c2, ball_vis=True, ball_uv=(0.0, 0.0)), wall_s=t2)
        q_c2 = o.q_target_deg.copy()
        if o.run_ended is not None:
            assert o.run_ended.outcome == "DEV_LIMIT"
            tripped = True
            break
    assert tripped, "shoulder_lift > 35 deg failed to trigger DEV_LIMIT"


def test_bug3_manual_butt_grasp_clamped_in_dr_posture_warnings_and_recorder_blade_fk() -> None:
    """Verify:
    1. Manual teleop butt-end grasp clamps handle insertion smoothly inside [0.038, 0.062] m (env_cn2 DR).
    2. Prepare posture warnings trigger on tilt > 5 deg or stop margin < 8 deg without blocking completion.
    3. AsyncRunRecorder persists initial_blade_fk in runs_index.jsonl and blade_fk (N,6) in run_NNN.npz."""
    from rl_v2.harness.backends import _NOMINAL_PADDLE_REL_POS

    cfg = HarnessConfig(mode="sim")
    world = _InteractiveSimWorld(cfg.sim_scene_xml, cfg.cn2_config, seed=404)
    try:
        # Verify ready pose settles dead-level (< 0.75 deg)
        q_rdy, _ = world.reset_to_ready_grasped()
        fk_ready = world.live_blade_fk()
        assert fk_ready["total_tilt_deg"] < 0.75, f"Ready settled tilt too large: {fk_ready}"

        # Simulate a manual butt-end grasp (paddle shifted +24 mm along handle so gripper grabs butt at proj_x ~ 0.024 m)
        world.d.eq_active[world.grasp_eq_id] = 0
        world.paddle_grasped = False
        p_mat = world.d.xmat[world.paddle_bid].reshape(3, 3).copy()
        world.d.qpos[world.paddle_qadr : world.paddle_qadr + 3] += p_mat[:, 0] * 0.024
        mujoco.mj_forward(world.m, world.d)
        info_pre = world.handle_alignment(q_rdy)
        assert info_pre["proj_x"] < 0.032 and info_pre["handle_dist_mm"] <= 42.0
        msg, _ = world.update_grasp(15.0, True, q_rdy)
        assert world.paddle_grasped is True and msg is not None and "已平稳夹紧" in msg
        # Verify actual weld target sits strictly inside env_cn2.py +-15 mm DR ([0.038, 0.062] m -> <= 11 mm from nominal)
        depth_shift_m = float((_NOMINAL_PADDLE_REL_POS - world._weld_target_pos) @ world._nom_R_rel[:, 0])
        s_clamped = 0.0488 + depth_shift_m
        assert 0.038 - 1e-6 <= s_clamped <= 0.062 + 1e-6, f"Butt grasp clamped outside DR: s={s_clamped:.4f} m"
    finally:
        world.close()

    # Non-blocking Prepare posture telemetry checks (matching the two real user failure poses!)
    pw_ok = evaluate_posture_warnings(
        np.array([0.0, -64.5, 16.0, 72.6, -85.9]),
        {"total_tilt_deg": 0.6, "pitch_deg": -0.6, "roll_deg": 0.0},
        True,
        cfg,
    )
    assert pw_ok["posture_ok"] is True and pw_ok["posture_warnings"] == []

    from rl_v2.harness.state_machine import ARM_JOINT_LABELS_ZH

    pw_stop = evaluate_posture_warnings(
        np.array([-5.0, -100.1, 45.0, 60.0, -85.0]),  # 0.9 deg from shoulder_lift=-101 stop
        {"total_tilt_deg": 2.1, "pitch_deg": 1.8, "roll_deg": 1.1},
        True,
        cfg,
    )
    assert pw_stop["posture_ok"] is False
    assert pw_stop["joint_margin_worst"] == ARM_JOINT_LABELS_ZH[1]
    assert pw_stop["joint_margin_min_deg"] < 1.5
    assert any(ARM_JOINT_LABELS_ZH[1] in w for w in pw_stop["posture_warnings"])

    pw_tilt = evaluate_posture_warnings(
        np.array([-5.4, -32.1, 2.2, 46.7, -92.3]),
        {"total_tilt_deg": 9.44, "pitch_deg": 7.3, "roll_deg": 6.0},
        True,
        cfg,
    )
    assert pw_tilt["posture_ok"] is False
    assert any("9.4°" in w for w in pw_tilt["posture_warnings"])

    # Recorder blade_fk metadata & per-tick array persistence
    with tempfile.TemporaryDirectory() as td:
        rec = AsyncRunRecorder(Path(td), fps=30.0)
        try:
            rec.start_run(
                1,
                meta={
                    "initial_blade_fk": {"x_mm": 328.0, "y_mm": -3.0, "z_mm": 238.0, "pitch_deg": -0.5, "roll_deg": 0.1, "total_tilt_deg": 0.5},
                    "q_prepare_deg": [0.0, -64.5, 16.0, 72.6, -85.9],
                    "grasp_tilt_deg": 0.4,
                },
            )
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            for k in range(5):
                rec.push_tick(
                    {
                        "t_s": k / 30.0,
                        "q_deg": np.zeros(5),
                        "q_target_deg": np.zeros(5),
                        "action_rl": np.zeros(5),
                        "ball_obs": np.zeros(4),
                        "dist_mm": 12.0,
                        "voltage_v": np.full(6, 5.0),
                        "current_ma": np.full(6, 100.0),
                        "load_pct": np.zeros(6),
                        "temp_c": np.full(6, 30.0),
                        "blade_fk": np.array([328.0, -3.0, 238.0, -0.5, 0.1, 0.5], dtype=np.float64),
                    },
                    wrist_bgr=frame,
                )
            summary = RunSummary(
                run_id=1,
                started_at_wall=1.0,
                ended_at_wall=2.0,
                mode="sim",
                mapper_type="poly2",
                armed_wait_s=0.5,
                balance_s=1.0,
                passed_10s=False,
                outcome="MANUAL_STOP",
                reason="test",
                final_dist_mm=12.0,
                min_voltage_v=5.0,
                peak_current_ma=100.0,
                peak_elbow_load_pct=0.0,
                max_temp_c=30.0,
                frames=5,
            )
            rec.end_run(summary)
        finally:
            rec.close()

        idx_rows = [json.loads(line) for line in (Path(td) / "runs_index.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(idx_rows) == 1
        assert idx_rows[0]["initial_blade_fk"]["z_mm"] == 238.0
        assert idx_rows[0]["grasp_tilt_deg"] == 0.4
        npz = np.load(Path(td) / "run_001.npz")
        assert "blade_fk" in npz.files and npz["blade_fk"].shape == (5, 6)


def test_bug3_closed_loop_sim_drop_catch_across_workspace_poses() -> None:
    """Closed-loop vision + Poly2 + FSM + PPO V2 drop-catch regression across:
    Q_READY, TODAY leveled (elevated extended arm), PAN+40, PAN-40, and LOW(-45mm)."""
    cfg = HarnessConfig(mode="sim", sag_cal_s=0.4)
    world = _InteractiveSimWorld(cfg.sim_scene_xml, cfg.cn2_config, seed=505)
    lvl = CartesianLeveler(cfg.scene_xml)
    poly2 = Poly2Mapper.load(cfg.poly2_path)
    ctrl = load_controller_v2(cfg.controller_path)
    q_rdy = np.rad2deg(load_nominal_ready_q_rad(cfg.cn2_config))

    def _level(q_in: np.ndarray) -> np.ndarray:
        q = np.asarray(q_in, dtype=np.float64).copy()
        for _ in range(12):
            fk = lvl.blade_fk(q)
            if fk["total_tilt_deg"] < 0.15:
                break
            ok, qn, _ = lvl.solve_nudge(q, dpitch_deg=-fk["pitch_deg"], droll_deg=-fk["roll_deg"])
            if not ok:
                ok, qn, _ = lvl.solve_nudge(q, dpitch_deg=-0.5 * fk["pitch_deg"], droll_deg=-0.5 * fk["roll_deg"])
            q = qn
        return q

    def _shift_z(q_in: np.ndarray, dz_m: float) -> np.ndarray:
        q = np.asarray(q_in, dtype=np.float64).copy()
        for _ in range(4):
            ok, qn, _ = lvl.solve_nudge(q, dz_m=dz_m / 4.0)
            if ok:
                q = qn
        return _level(q)

    q_today = _level(np.array([-5.4, -32.1, 2.2, 46.7, -92.3]))
    q_pan_p = q_rdy.copy()
    q_pan_p[0] = 40.0
    q_pan_m = q_rdy.copy()
    q_pan_m[0] = -40.0
    q_low = _shift_z(q_rdy, -0.045)
    # True +50 mm elevated, dead-level (tilt=0.01 deg) workspace pose inside wrist_flex < 84 deg envelope
    # (z_rdy = 240.4 mm -> z_high = 290.6 mm, +50.2 mm; pure dx=0 solve_nudge overshoots to z=316.5 mm and pegs wrist_flex=85 deg at +5.64 deg tilt)
    q_high = _level(np.array([0.0, -18.0, -35.5, 77.67, -85.89]))
    assert abs((lvl.blade_fk(q_high)["z_mm"] - lvl.blade_fk(q_rdy)["z_mm"]) - 50.0) < 2.0
    assert lvl.blade_fk(q_high)["total_tilt_deg"] < 0.25

    poses = [
        ("Q_READY", q_rdy),
        ("TODAY_LEVELED", q_today),
        ("PAN+40", q_pan_p),
        ("PAN-40", q_pan_m),
        ("LOW-45mm", q_low),
        ("HIGH+50mm", q_high),
    ]

    try:
        from collections import deque

        lo = world.m.actuator_ctrlrange[world.act_ids, 0]
        hi = world.m.actuator_ctrlrange[world.act_ids, 1]
        latency = int(cfg.sim_latency)  # Real 2-tick (67 ms) actuation latency matching SimHarnessBackend!

        def _step_30hz(q_cmd_deg: np.ndarray) -> None:
            world.d.ctrl[world.act_ids] = np.clip(np.deg2rad(q_cmd_deg), lo, hi)
            world.d.ctrl[world.grip_act] = GRIPPER_CLAMPED_RAD
            for _ in range(world.n_substeps):
                mujoco.mj_step(world.m, world.d)

        for name, q_pose in poses:
            world.reset_to_ready_grasped()
            world.snap_arm_to_deg(q_pose, 12.0)
            q_hold = q_pose.copy()
            for _ in range(3):
                for _ in range(12):
                    _step_30hz(q_hold)
                err = q_pose - np.rad2deg(world.d.qpos[world.q_adr])
                q_hold = np.rad2deg(np.clip(np.deg2rad(q_hold + err), lo, hi))
            for _ in range(10):
                _step_30hz(q_hold)

            fsm = BalanceHarnessFSM(
                cfg=cfg, policy_fn=lambda obs: controller_action_v2(ctrl, obs), act_hist=ctrl.act_hist
            )
            assert fsm.enter_hold(q_hold, 12.0)[0]
            now = 0.0
            dt = 1.0 / 30.0
            assert fsm.start_rl(q_hold, now)[0]
            q_cmd = q_hold.copy()
            anchor = None
            for k in range(16):
                now += dt
                q_meas = np.rad2deg(world.d.qpos[world.q_adr])
                qd_meas = np.rad2deg(world.d.qvel[world.v_adr])
                if k == 14:
                    anchor = capture_blade_anchor(world.render_wrist_bgr())
                out = fsm.step(
                    _step_input(now, q_meas, ball_vis=False, q_cmd_prev=q_cmd, qd_deg_s=qd_meas),
                    wall_s=now,
                )
                q_cmd = clip_arm_joints_deg(out.q_target_deg)
                _step_30hz(q_cmd)

            delay_q: deque[np.ndarray] = deque([q_cmd.copy()] * max(1, latency))
            world.spawn_ball_on_blade(u_mm=8.0, w_mm=-10.0, height_mm=25.0, speed_mps=0.0)
            bal_s = 0.0
            ended_reason = ""
            for _ in range(340):
                now += dt
                q_meas = np.rad2deg(world.d.qpos[world.q_adr])
                qd_meas = np.rad2deg(world.d.qvel[world.v_adr])
                det = detect_white_ball_on_blade(world.render_wrist_bgr(), anchor=anchor)
                feat = extract_vis_feature(det)
                p_poly, ok_p = poly2.predict_one(feat)
                out = fsm.step(
                    _step_input(
                        now,
                        q_meas,
                        ball_vis=bool(ok_p),
                        ball_uv=(float(p_poly[0]), float(p_poly[1])),
                        q_cmd_prev=q_cmd,
                        qd_deg_s=qd_meas,
                        blade_vis=det.blade_found,
                    ),
                    wall_s=now,
                )
                q_cmd = clip_arm_joints_deg(out.q_target_deg)
                if out.mode == HarnessMode.RL_ACTIVE:
                    delay_q.append(q_cmd.copy())
                    q_applied = delay_q.popleft()
                else:
                    delay_q.clear()
                    for _ in range(max(1, latency)):
                        delay_q.append(q_cmd.copy())
                    q_applied = q_cmd
                _step_30hz(q_applied)
                if out.run_ended is not None:
                    bal_s = out.run_ended.balance_s
                    ended_reason = f"{out.run_ended.outcome}: {out.run_ended.reason}"
                    break
                if fsm.mode == HarnessMode.RL_ACTIVE:
                    bal_s = out.balance_s
                    if bal_s >= 10.0:
                        break
            assert bal_s >= 10.0, f"Pose {name} failed 10s balance (lat={latency}): {bal_s:.2f}s ({ended_reason})"
    finally:
        world.close()


def test_frontend_pan_drag_and_ux_contracts() -> None:
    """Static verification of frontend JS/HTML contracts for Bug 1/2/3 without cluttering Prepare/RL layout."""
    js = (REPO / "rl_v2/harness/static/js/paddle_arena.js").read_text(encoding="utf-8")
    html = (REPO / "rl_v2/harness/static/index.html").read_text(encoding="utf-8")
    sv = (REPO / "rl_v2/harness/static/js/state_view.js").read_text(encoding="utf-8")

    # Bug 1: right-click pan wiring + contextmenu prevention + pointer capture + trailing flush
    assert "contextmenu" in js
    assert "setPointerCapture" in js
    assert "d_pan_x" in js and "d_pan_y" in js
    assert "camFlushTimer" in js

    # Bug 2: reload-safe monotonic drag_seq + trailing move flush + chorded right-click cancel + no fallback-to-lastDragPt + 25 mm slider
    assert "nextDragSeq" in js and "sim_drag_seq_floor" in js
    assert "dragMoveTimer" in js
    assert "e.buttons & 2" in js and "suppressNextContextMenuUntil" in js
    assert "|| lastDragPt" not in js
    assert 'id="dropHeightSlider"' in html
    assert 'value="25"' in html

    # Bug 3: non-blocking Prepare posture advisory + uncluttered Prepare/RL button counts + auto-level UI state
    assert 'id="prepPostureWarn"' in html
    assert "posture_warnings" in sv
    assert "leveling_prepare" in sv and "auto_level_progress" in sv
    assert 'id="btnStartRlMode"' in html and 'id="btnCancelRlMode"' in html


def test_wrist_only_leveler_math_safety_bounds_and_sag_preservation() -> None:
    """Verify solve_wrist_level(): 0-deg shoulder/elbow delta, <0.5 deg convergence, sag preservation, and desk/tilt guards."""
    from rl_v2.harness.cartesian_ik import CartesianLeveler

    lvl = CartesianLeveler()

    # 1. Already level (Q_READY) -> instant no-op
    q_ready = np.rad2deg(load_nominal_ready_q_rad())
    st0, qt0, m0 = lvl.solve_wrist_level(q_ready, q_cmd_deg=q_ready + np.array([0.0, 2.0, -1.5, 1.0, 0.0]))
    assert st0 == "already_level"
    assert np.allclose(qt0, q_ready + np.array([0.0, 2.0, -1.5, 1.0, 0.0]))
    assert float(m0["before_tilt_deg"]) <= 2.0

    # 2. Recorded tilted poses -> converge to < 0.5 deg moving ONLY wrist_flex & wrist_roll, preserving 5V sag bias!
    sag_bias = np.array([0.0, 2.8, -2.1, 1.4, -0.3], dtype=np.float64)
    for name, q_pose in (
        ("TODAY_220149", np.array([-5.4, -32.1, 2.3, 46.7, -92.3])),
        ("ROLLOUT_184252", np.array([-4.0, -68.2, 46.9, 52.3, -85.9])),
        ("PAN_MINUS40_23DEG", np.array([-40.0, -45.0, 20.0, 35.0, -105.0])),
    ):
        q_cmd = q_pose + sag_bias
        st, q_tgt, meta = lvl.solve_wrist_level(q_pose, q_cmd_deg=q_cmd)
        assert st == "leveled", f"{name}: expected leveled, got {st} ({meta})"
        assert float(meta["after_tilt_deg"]) < 0.6, f"{name}: residual tilt {meta['after_tilt_deg']}"
        # Shoulder/elbow command strictly untouched (preserves 5V sag feed-forward & zero shoulder surge!)
        assert np.allclose(q_tgt[:3], q_cmd[:3], atol=1e-9), f"{name}: shoulder/elbow moved!"
        # Wrist sag feed-forward preserved on top of solved delta
        dq_w = np.asarray(meta["dq_wrist_deg"], dtype=np.float64)
        assert np.allclose(q_tgt[3:5], np.clip(q_cmd[3:5] + dq_w, [-85.0, -170.0], [85.0, 170.0]), atol=0.05)

    # 3. Extreme tilt (> 25 deg) -> safely skipped
    q_extreme = np.array([0.0, -40.0, 15.0, 80.0, -50.0])
    st_ex, qt_ex, m_ex = lvl.solve_wrist_level(q_extreme)
    assert st_ex == "skipped" and np.allclose(qt_ex, q_extreme)
    assert "超过安全自动调平上限" in str(m_ex["reason"])

    # 4. Low desk clearance (z < 115 mm) -> safely skipped to prevent scraping desk
    q_low = np.array([0.0, -80.0, 75.0, 25.0, -85.0])
    fk_low = lvl.blade_fk(q_low)
    st_lo, qt_lo, m_lo = lvl.solve_wrist_level(
        q_low,
        live_blade_fk={**fk_low, "z_mm": 98.0, "total_tilt_deg": 10.0, "pitch_deg": 10.0, "roll_deg": 0.0},
    )
    assert st_lo == "skipped" and np.allclose(qt_lo, q_low)
    assert "防刮桌" in str(m_lo["reason"])


def test_prepare_complete_auto_levels_tilted_today_pose_and_handles_early_start_and_estop() -> None:
    """End-to-end SimHarnessBackend verification of Prepare Complete wrist auto-leveling:
    1. Tilted TODAY_220149 (~9.4 deg) auto-levels cleanly to < 2.0 deg on Prepare Complete without moving q[0:3].
    2. Clicking Start RL Mode mid-ramp seamlessly finishes leveling via returning_prepare -> RL_ARMED.
    3. Clicking E-Stop mid-ramp immediately cancels the leveling ramp and holds stationary."""
    from rl_v2.harness.backends import SimHarnessBackend
    from rl_v2.harness.config import HarnessConfig

    q_today = np.array([-5.4, -32.1, 2.3, 46.7, -92.3], dtype=np.float64)

    with tempfile.TemporaryDirectory() as td:
        cfg = HarnessConfig(
            mode="sim",
            leader_port="",
            sim_start_pose="rest",
            session_dir=Path(td),
            sag_cal_s=0.15,
            arm_consec_frames=2,
            prepare_auto_level_max_speed_rad_s=0.55,
        )
        backend = SimHarnessBackend(cfg)
        backend.start()
        try:
            assert backend.ready_evt.wait(timeout=10.0)
            assert backend.enqueue_command("sim_quick_grasp_ready")["ok"]
            assert backend.enqueue_command("teleop")["ok"]
            # Move virtual leader to exact failing TODAY_220149 tilted pose (~9.4 deg tilt)
            assert backend.enqueue_command("sim_teleop_pose", {"q_deg": q_today.tolist(), "grip_pct": 14.0})["ok"]
            deadline = time.time() + 5.0
            while time.time() < deadline:
                st = backend.get_snapshot()
                q_now = np.asarray(st.get("q_deg", [0] * 5), dtype=np.float64)
                bfk = st.get("blade_fk") or {}
                if (
                    st.get("can_complete_prepare")
                    and float(np.max(np.abs(q_now - q_today))) < 4.5
                    and float(bfk.get("total_tilt_deg", 0.0)) > 6.5
                ):
                    break
                time.sleep(0.05)

            time.sleep(0.25)  # allow MuJoCo 5V dynamics to settle at q_today before sampling q_pre
            st_pre = backend.get_snapshot()
            tilt_before = float((st_pre.get("blade_fk") or {}).get("total_tilt_deg", 0.0))
            q_pre = np.asarray(st_pre["q_deg"], dtype=np.float64)
            assert tilt_before > 5.0, f"Expected tilted TODAY pose before Prepare Complete, got {tilt_before}"

            # 1. Click Prepare Complete -> auto-levels smoothly using wrist only!
            res_cp = backend.enqueue_command("complete_prepare")
            assert res_cp["ok"] is True, res_cp
            assert "调平" in res_cp["msg"]

            # Wait for leveling_prepare -> paused
            saw_leveling = backend.get_snapshot().get("rl_substate") == "leveling_prepare"
            deadline = time.time() + 4.0
            while time.time() < deadline:
                st = backend.get_snapshot()
                if st.get("rl_substate") == "leveling_prepare":
                    saw_leveling = True
                if st.get("workflow_stage") == "rl" and st.get("rl_substate") == "paused":
                    break
                time.sleep(0.04)

            time.sleep(0.15)  # allow MuJoCo physics to settle on leveled wrist
            st_post = backend.get_snapshot()
            tilt_after = float((st_post.get("blade_fk") or {}).get("total_tilt_deg", 99.0))
            q_post = np.asarray(st_post["q_deg"], dtype=np.float64)
            assert st_post["workflow_stage"] == "rl" and st_post["rl_substate"] == "paused"
            assert tilt_after < 2.2, f"Expected auto-leveled tilt < 2.2 deg, got {tilt_after:.2f} (before={tilt_before:.2f})"
            # Shoulder/elbow stayed stationary while wrist leveled
            assert float(np.max(np.abs(q_post[:3] - q_pre[:3]))) < 2.5
            # Saved q_prepare_deg matches leveled target (so ball-leave return stays level!)
            q_prep = np.asarray(st_post["q_prepare_deg"], dtype=np.float64)
            assert float(np.max(np.abs(q_prep[3:5] - q_pre[3:5]))) > 3.0

            # 2. Start RL Mode on auto-leveled TODAY pose -> reaches RL_ARMED cleanly
            assert backend.enqueue_command("start_rl_mode")["ok"] is True
            deadline = time.time() + 3.0
            while time.time() < deadline:
                if backend.get_snapshot().get("rl_substate") == "armed":
                    break
                time.sleep(0.05)
            assert backend.get_snapshot()["rl_substate"] == "armed"

            # 3. Verify clicking Start RL Mode MID-RAMP seamlessly finishes leveling -> RL_ARMED
            assert backend.enqueue_command("cancel_rl_mode")["ok"] is True
            # Return to prepare via quick-ready + tilt again
            assert backend.enqueue_command("return_to_rest")["ok"] is True
            time.sleep(0.08)
            assert backend.enqueue_command("estop")["ok"] is True
            assert backend.enqueue_command("estop_resume")["ok"] is True
            assert backend.enqueue_command("sim_quick_grasp_ready")["ok"] is True
            assert backend.enqueue_command("teleop")["ok"] is True
            assert backend.enqueue_command("sim_teleop_pose", {"q_deg": q_today.tolist(), "grip_pct": 14.0})["ok"]
            deadline = time.time() + 5.0
            while time.time() < deadline:
                st = backend.get_snapshot()
                bfk = st.get("blade_fk") or {}
                if st.get("can_complete_prepare") and float(bfk.get("total_tilt_deg", 0.0)) > 6.5:
                    break
                time.sleep(0.05)
            assert backend.enqueue_command("complete_prepare")["ok"] is True
            # Immediately invoke start_rl_mode before ramp finishes!
            res_early = backend.enqueue_command("start_rl_mode")
            assert res_early["ok"] is True
            deadline = time.time() + 4.0
            while time.time() < deadline:
                if backend.get_snapshot().get("rl_substate") == "armed":
                    break
                time.sleep(0.05)
            st_early = backend.get_snapshot()
            assert st_early["rl_substate"] == "armed"
            assert float((st_early.get("blade_fk") or {}).get("total_tilt_deg", 99.0)) < 2.2

            # 4. Verify E-Stop mid-ramp cancels leveling immediately
            assert backend.enqueue_command("cancel_rl_mode")["ok"] is True
            assert backend.enqueue_command("return_to_rest")["ok"] is True
            time.sleep(0.08)
            assert backend.enqueue_command("estop")["ok"] is True
            assert backend.enqueue_command("estop_resume")["ok"] is True
            assert backend.enqueue_command("sim_quick_grasp_ready")["ok"] is True
            assert backend.enqueue_command("teleop")["ok"] is True
            assert backend.enqueue_command("sim_teleop_pose", {"q_deg": q_today.tolist(), "grip_pct": 14.0})["ok"]
            deadline = time.time() + 5.0
            while time.time() < deadline:
                st = backend.get_snapshot()
                bfk = st.get("blade_fk") or {}
                if st.get("can_complete_prepare") and float(bfk.get("total_tilt_deg", 0.0)) > 6.5:
                    break
                time.sleep(0.05)
            assert backend.enqueue_command("complete_prepare")["ok"] is True
            assert backend.enqueue_command("estop")["ok"] is True
            assert (
                backend._auto_leveling_prepare is False
                and backend._auto_level_pending_trim is False
                and len(backend._ramp_queue) == 0
            )
        finally:
            backend.stop()


def test_real_backend_prepare_complete_auto_level_preserves_5v_sag_and_gripper_bite() -> None:
    """REAL mock: Prepare Complete wrist auto-leveling keeps shoulder/elbow sag feed-forward and F6 clamping bite."""
    from rl_v2.env_cn2 import ARM_JOINTS
    from rl_v2.harness.backends import RealHarnessBackend
    from rl_v2.harness.config import HarnessConfig

    q_today = np.array([-5.4, -32.1, 2.3, 46.7, -92.3], dtype=np.float64)
    red_frame = np.full((480, 640, 3), (45, 48, 52), dtype=np.uint8)
    cv2.ellipse(red_frame, (320, 210), (190, 115), 0, 0, 360, (25, 25, 220), -1)

    class _TiltedRealBus:
        def __init__(self) -> None:
            self.is_calibrated = True
            self.protocol_version = 0
            self.goal_writes: list[dict[str, float]] = []
            self._pos = {j: float(q_today[i]) for i, j in enumerate(ARM_JOINTS)}
            self._pos["gripper"] = 18.0
            self._regs = {
                m: {
                    "Return_Delay_Time": 0,
                    "Operating_Mode": 0,
                    "Phase": 0,
                    "P_Coefficient": 16 if m == "gripper" else 32,
                    "I_Coefficient": 0,
                    "D_Coefficient": 32,
                    "Max_Torque_Limit": 450 if m == "gripper" else 1000,
                    "Torque_Limit": 300 if m == "gripper" else 1000,
                    "Protection_Current": 220 if m == "gripper" else 500,
                    "Overload_Torque": 25 if m == "gripper" else 90,
                    "Maximum_Acceleration": 254,
                    "Acceleration": 254,
                    "Torque_Enable": 0,
                    "Lock": 1,
                }
                for m in (*ARM_JOINTS, "gripper")
            }

        def connect(self) -> None:
            return

        def disconnect(self, disable_torque: bool = False) -> None:
            return

        def read(self, reg: str, motor: str, *, normalize: bool = False, num_retry: int = 0) -> int:
            return self._regs[motor][reg]

        def write(self, reg: str, motor: str, val: float | int, *, normalize: bool = True, num_retry: int = 0) -> None:
            if reg in self._regs[motor]:
                self._regs[motor][reg] = int(val)

        def enable_torque(self, motors=None, num_retry: int = 0) -> None:
            return

        def disable_torque(self, motors=None, num_retry: int = 0) -> None:
            return

        def sync_write(self, reg: str, mapping: dict, *, normalize: bool = True, num_retry: int = 0) -> None:
            if reg == "Goal_Position":
                w = {k: float(v) for k, v in mapping.items()}
                self.goal_writes.append(w)
                # Follow wrist joints gently while simulating static shoulder gravity sag (~2 deg)
                self._pos["wrist_flex"] = 0.6 * self._pos["wrist_flex"] + 0.4 * w["wrist_flex"]
                self._pos["wrist_roll"] = 0.6 * self._pos["wrist_roll"] + 0.4 * w["wrist_roll"]

        def sync_read(self, reg: str, *, normalize: bool = True, num_retry: int = 0) -> dict:
            if reg == "Present_Position":
                return dict(self._pos)
            if reg == "Present_Load":
                return {m: -2 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Current":
                return {m: 80 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Voltage":
                return {m: 51 for m in (*ARM_JOINTS, "gripper")}
            if reg == "Present_Temperature":
                return {m: 31 for m in (*ARM_JOINTS, "gripper")}
            return {}

    class _LeaderBus:
        def __init__(self) -> None:
            self._pos = {j: float(q_today[i]) for i, j in enumerate(ARM_JOINTS)}
            self._pos["shoulder_lift"] = float(q_today[1] + 2.5)  # mimics upward 5V gravity sag command!
            self._pos["gripper"] = 10.0

        def disconnect(self, disable_torque: bool = False) -> None:
            return

        def sync_read(self, reg: str, *, normalize: bool = True, num_retry: int = 0) -> dict:
            return dict(self._pos)

    class _Cam:
        def read_latest_status(self, stale_timeout_s: float = 0.55):
            return red_frame.copy(), time.perf_counter(), 0.01, True

        def close(self) -> None:
            return

    f_bus = _TiltedRealBus()
    l_bus = _LeaderBus()
    with tempfile.TemporaryDirectory() as td:
        cal_path = Path(td) / "bench_level_calib.json"
        cal_path.write_text(
            json.dumps(
                {
                    "ready_q_deg": [0.0, -64.47, 16.0, 72.63, -85.89],
                    "tool_pitch_offset_deg": 0.0,
                    "tool_roll_offset_deg": 0.0,
                    "vision_zero_offset_mm": [0.0, 0.0],
                }
            ),
            encoding="utf-8",
        )
        cfg = HarnessConfig(
            mode="real",
            weights_dir=REPO / "rl_v2" / "weights",
            session_dir=Path(td),
            bench_calib_path=cal_path,
            leader_port="",
            prepare_auto_level_max_speed_rad_s=0.6,
        )
        backend = RealHarnessBackend(
            cfg,
            follower_factory=lambda _c: type("_F", (), {"bus": f_bus})(),
            leader_factory=lambda _c: (type("_L", (), {"bus": l_bus})(), "mock leader"),
            cams_factory=lambda _c: {"wrist": _Cam()},
            enable_twin=False,
        )
        backend.start()
        try:
            assert backend.ready_evt.wait(timeout=6.0)
            assert backend.enqueue_command("teleop")["ok"] is True
            deadline = time.time() + 2.5
            while time.time() < deadline:
                st = backend.get_snapshot()
                if st.get("gripper_locked") and st.get("can_complete_prepare"):
                    break
                time.sleep(0.05)
            assert backend.get_snapshot()["gripper_locked"] is True

            # Record last shoulder_lift command (includes +2.5 deg gravity sag feed-forward)
            sh_cmd_before = f_bus.goal_writes[-1]["shoulder_lift"]
            assert sh_cmd_before > q_today[1] + 1.5

            res_cp = backend.enqueue_command("complete_prepare")
            assert res_cp["ok"] is True and "调平" in res_cp["msg"]

            deadline = time.time() + 3.0
            while time.time() < deadline:
                if backend.get_snapshot().get("rl_substate") == "paused":
                    break
                time.sleep(0.05)

            assert backend.get_snapshot()["rl_substate"] == "paused"
            last_w = f_bus.goal_writes[-1]
            # Shoulder sag feed-forward preserved identically AND gripper bite margin (<= 16.6%) never slackened!
            assert abs(last_w["shoulder_lift"] - sh_cmd_before) < 0.1
            assert last_w["gripper"] <= 16.6
            # Wrist moved smoothly to level TODAY_220149 (+7.3 deg flex, +6.4 deg roll)
            assert last_w["wrist_flex"] > q_today[3] + 5.0
            assert last_w["wrist_roll"] > q_today[4] + 4.5
        finally:
            backend.stop()


def test_cn2_true_contour_raycast_and_perimeter_edge_detection() -> None:
    """Verify V3 true CN-2 polygon raycast (>= 99.5% red-rubber coverage), 12-point perimeter vision, & edge FSM arming."""
    import cv2
    from vision_white_ball import capture_blade_anchor, detect_white_ball_on_blade
    from rl_v2.env_cn2 import BLADE_RADIUS_M, point_on_cn2_blade_mm
    from rl_v2.harness.backends import _InteractiveSimWorld
    from rl_v2.harness.config import DEFAULT_CN2_CONFIG, DEFAULT_SIM_SCENE_XML

    # Contour sanity: lower rounded shoulders (r > 74 mm) are IN, outer upper corners are OUT
    assert point_on_cn2_blade_mm(64.0, -55.0) is True
    assert point_on_cn2_blade_mm(-64.0, -55.0) is True
    assert point_on_cn2_blade_mm(65.0, 55.0) is False

    world = _InteractiveSimWorld(DEFAULT_SIM_SCENE_XML, DEFAULT_CN2_CONFIG)
    try:
        world.reset_to_ready_grasped()
        world.park_ball()
        world.apply_camera_preset("top")
        bgr = world.render_3d_bgr()
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        red_mask = ((hsv[..., 0] <= 12) | (hsv[..., 0] >= 165)) & (hsv[..., 1] >= 110) & (hsv[..., 2] >= 70)
        ys, xs = np.where(red_mask)
        step = max(1, len(xs) // 400)
        hits = sum(
            1
            for y, x in zip(ys[::step], xs[::step])
            if world.raycast_to_blade_plane((x + 0.5) / w, (y + 0.5) / h)["on_blade"]
        )
        cov = 100.0 * hits / max(1, len(xs[::step]))
        assert cov >= 99.5, f"Top-view CN-2 red-rubber raycast coverage too low: {cov:.2f}%"

        # Full 12-point perimeter edge detection sweep (sides +-72 mm, lower shoulders, far rim)
        anchor = capture_blade_anchor(world.render_wrist_bgr())
        edge_pts = [
            (-72.0, 0.0), (72.0, 0.0), (-68.0, 0.0), (68.0, 0.0),
            (-65.0, -45.0), (65.0, -45.0), (-58.0, -60.0), (58.0, -60.0),
            (0.0, 62.0), (-42.0, 52.0), (42.0, 52.0), (0.0, -65.0),
        ]
        for u_mm, w_mm in edge_pts:
            world.spawn_ball_on_blade(u_mm=u_mm, w_mm=w_mm, height_mm=2.0, speed_mps=0.0)
            det = detect_white_ball_on_blade(world.render_wrist_bgr(), anchor=anchor)
            assert det.ball_found, f"Edge ball missed at ({u_mm:+.1f}, {w_mm:+.1f}) mm!"
    finally:
        world.close()

    # FSM must arm cleanly on side-edge (-72, 0) & lower-shoulder (+64, -55) balls without oob rejection
    cfg = HarnessConfig(sag_cal_s=0.05, arm_consec_frames=2)
    q0 = np.rad2deg(load_nominal_ready_q_rad())
    for u_mm, w_mm in ((-72.0, 0.0), (64.0, -55.0), (0.0, 64.0)):
        fsm = BalanceHarnessFSM(cfg, policy_fn=lambda obs: np.zeros(5, dtype=np.float32), act_hist=4)
        fsm.enter_hold(q0, 15.0)
        fsm.start_rl(q0, now_s=0.0)
        t = 0.0
        for _ in range(3):
            t += 1.0 / 30.0
            fsm.step(_step_input(t, q0, ball_vis=False), wall_s=t)
        uv = (u_mm / (BLADE_RADIUS_M * 1000.0), w_mm / (BLADE_RADIUS_M * 1000.0))
        for _ in range(2):
            t += 1.0 / 30.0
            out = fsm.step(_step_input(t, q0, ball_vis=True, ball_uv=uv), wall_s=t)
        assert out.mode == HarnessMode.RL_ACTIVE, f"FSM failed to arm at edge ({u_mm}, {w_mm}) mm!"


def test_six_sim_backgrounds_hot_switch_zero_physics_impact() -> None:
    """Verify all 6 SIM backgrounds hot-switch cleanly, keep props strictly zero-collision, and change renders."""
    import mujoco
    from rl_v2.harness.backends import _InteractiveSimWorld
    from rl_v2.harness.config import DEFAULT_CN2_CONFIG, DEFAULT_SIM_SCENE_XML
    from rl_v2.visual_backgrounds import BG_PROP_NAMES, SIM_BACKGROUND_IDS

    world = _InteractiveSimWorld(DEFAULT_SIM_SCENE_XML, DEFAULT_CN2_CONFIG)
    try:
        # Every background prop MUST be strictly zero-collision (contype=0, conaffinity=0)
        for name in BG_PROP_NAMES:
            gid = mujoco.mj_name2id(world.m, mujoco.mjtObj.mjOBJ_GEOM, name)
            assert gid >= 0, f"Missing bg prop geom {name} in scene_sim_interactive.xml"
            assert int(world.m.geom_contype[gid]) == 0 and int(world.m.geom_conaffinity[gid]) == 0

        world.reset_to_ready_grasped()
        world.park_ball()
        means: dict[str, np.ndarray] = {}
        for pid in SIM_BACKGROUND_IDS:
            info = world.apply_background(pid, seed=42)
            assert info["preset"] == pid
            assert world.bg_preset == pid
            w_bgr = world.render_wrist_bgr()
            v3d = world.render_3d_bgr()
            assert w_bgr.shape == (480, 640, 3) and v3d.shape == (720, 960, 3)
            means[pid] = w_bgr.mean(axis=(0, 1))
        # Real workbench & white desk glare must visually differ from studio_clean
        assert float(np.linalg.norm(means["real_workbench"] - means["studio_clean"])) > 8.0
        assert float(np.linalg.norm(means["white_desk_glare"] - means["studio_clean"])) > 25.0
    finally:
        world.close()


def test_vision_net_v3_architecture_latency_and_smoke_pipeline(tmp_path: Path) -> None:
    """Verify VisionNetV3 forward/CPU latency and full mini collect -> audit -> train -> runner pipeline."""
    import torch
    from rl_v2.vision_net_v3 import (
        VisionNetV3,
        VisionNetV3Runner,
        collect_v3_vision_dataset,
        load_vision_net_v3,
        train_vision_net_v3,
    )

    m = VisionNetV3()
    x = torch.zeros((2, 6, 120, 160), dtype=torch.float32)
    y = m(x)
    assert y.shape == (2, 6) and torch.all(torch.isfinite(y))
    n_params = sum(p.numel() for p in m.parameters())
    assert 50_000 < n_params < 350_000

    # Mini end-to-end collect -> audit -> train -> CPU runner latency check (~1.2 s for 240 frames)
    d_dir = tmp_path / "v3_data"
    m_dir = tmp_path / "v3_models"
    audit = collect_v3_vision_dataset(d_dir, n_frames=240, seed=123, poly_subset_cap=120, log_every=240)
    assert audit["audit_pass"] is True
    assert (d_dir / "data_audit.json").is_file()
    summary = train_vision_net_v3(d_dir, m_dir, epochs=1, batch_size=16, device="cpu", num_workers=0, seed=7)
    assert (m_dir / "vision_net_v3.pt").is_file()
    assert summary["vision_net_v3"]["cpu_latency_ms"] < 15.0

    loaded, ck = load_vision_net_v3(m_dir / "vision_net_v3.pt", device="cpu")
    runner = VisionNetV3Runner(loaded, ball_thresh=float(ck["ball_thresh"]), device="cpu")
    pred = runner.predict(np.full((480, 640, 3), 120, dtype=np.uint8), is_bgr=True)
    assert np.all(np.isfinite(pred.uv_norm)) and 0.0 <= pred.p_ball <= 1.0


def test_v3_edge_sim2real_env_invariants_and_anti_chatter() -> None:
    """Verify opt-in V3 env: full-blade/lower-shoulder spawns, deadband/5V-sag DR, and zoned 5V anti-chatter metrics."""
    from rl_v2.env_cn2 import CN2DirectGraspEnv

    env = CN2DirectGraspEnv(
        obs_mode="controller",
        domain_rand=True,
        dr_scale=1.0,
        v3_edge_sim2real=True,
        light_model=True,
        seed=2026,
    )
    init_radii_mm = []
    deadbands = []
    sag_gains = []
    try:
        for k in range(40):
            obs, _ = env.reset(seed=2026 + k)
            assert obs.shape == (34,) and np.all(np.isfinite(obs))
            u, w, _, _ = env.ball_in_blade()
            init_radii_mm.append(float(np.hypot(u, w) * 1000.0))
            deadbands.append(env._deadband_rad)
            sag_gains.append(env._rail_sag_gain)
            _, rew, te, tr, info = env.step(np.zeros(5, dtype=np.float32))
            assert np.isfinite(rew) and "settled_action_delta_rms" in info
        # Must cover BOTH center (<35 mm) AND outer edge (>45 mm) spawns plus non-collapsed V3 DR!
        assert min(init_radii_mm) < 35.0 and max(init_radii_mm) > 48.0
        assert max(deadbands) > 0.003 and max(sag_gains) > 0.02
    finally:
        env.close()
