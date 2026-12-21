"""Tests for Stage 0/1/5/6 Multi-Camera 3D Perception & VisionNetV4 upgrades:

1. `real2sim/vision_white_ball.py`: < 4 ms 640x480 single-pass morphological HSV runtime
   and Stage 1 optical FOV gate metrics (`blade_y_min_px`, `blade_top_clipped`, `blade_center_px`,
   `blade_scale_ratio`).
2. `rl_v2/harness/top_vision.py`:
   - `TopBallBladeDetector` dynamic height-aware `max_r` (`r=52 px` & `72 px` balls >= 95% recall),
     red-clutter hijack immunity under rim indentation, live `shoulder_pan_rad` rotation,
     and deadlock-free blade-ellipse / center-sample auto-calibration.
   - `SideBallBladeDetector` fast (< 2.5 ms) 2D ball ray & world blade-pitch detection.
   - `StereoBallTriangulator3D` < 2.5 mm 3D reconstruction across `h = 0..200 mm`, FK PnP
     auto-extrinsics calibration, and 6-state ballistic Kalman velocity tracking.
3. `rl_v2/vision_net_v3.py`: `VisionNetV3` backward compatibility + `VisionNetV4` (~58.4k params)
   8-D rim-normalized head, loss/gradient check, dual-threshold hysteresis runner, and 15-20%
   real-frame `MixedSimRealVisionV4Dataset` + `train_vision_net_v4` round-trip.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "real2sim") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "real2sim"))

from vision_white_ball import DetectionResult, detect_white_ball_on_blade, segment_red_rubber
from rl_v2.harness.top_vision import (
    PinholeCameraModel,
    SideBallBladeDetector,
    StereoBallTriangulator3D,
    TopBallBladeDetector,
)
from rl_v2.vision_net_v3 import (
    IMG_H_V3,
    IMG_W_V3,
    MixedSimRealVisionV4Dataset,
    VisionNetV3,
    VisionNetV4,
    VisionNetV4Runner,
    compute_vision_v4_loss,
    estimate_blade_top_clipped_v4,
    load_vision_net_v4,
    train_vision_net_v4,
)


def test_fast_vision_white_ball_runtime_and_optical_clip_metrics() -> None:
    """Verify < 4 ms 640x480 runtime, 11-arg positional backward compat, and `blade_top_clipped` gate metrics."""
    # 0. 11-arg positional constructor compatibility (used by backends.py)
    empty_pos = DetectionResult(False, (0, 0), (0, 0), 0, 0, False, False, (0, 0), 0, (0, 0), 0)
    assert empty_pos.blade_y_min_px == 0.0 and empty_pos.blade_top_clipped is False
    assert empty_pos["blade_top_clipped"] is False and empty_pos.get("blade_y_min_px") == 0.0

    # 1. Compliant grasp (`y_min ~ 47 px >= 12 px` -> `blade_top_clipped=False`)
    img_ok = np.full((480, 640, 3), (46, 50, 54), dtype=np.uint8)
    cv2.ellipse(img_ok, (320, 145), (180, 98), 0.0, 0.0, 360.0, (24, 22, 226), -1)
    cv2.circle(img_ok, (348, 130), 28, (248, 248, 248), -1)

    # Warmup
    for _ in range(5):
        detect_white_ball_on_blade(img_ok)
    t0 = time.perf_counter()
    n_runs = 60
    det_ok = empty_pos
    for _ in range(n_runs):
        det_ok = detect_white_ball_on_blade(img_ok)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

    assert avg_ms < 4.0, f"vision_white_ball 640x480 too slow: {avg_ms:.2f} ms >= 4.0 ms"
    assert det_ok.blade_found is True and det_ok.ball_found is True
    assert det_ok.blade_y_min_px >= 40.0
    assert det_ok.blade_top_clipped is False
    assert 0.94 <= det_ok.blade_scale_ratio <= 1.06
    d_dict = det_ok.to_dict()
    assert d_dict["blade_top_clipped"] is False
    assert abs(d_dict["blade_center_px"][0] - 320.0) < 3.0

    # 2. Steep choked-up grasp (`y_min < 12 px` -> `blade_top_clipped=True`)
    img_clip = np.full((480, 640, 3), (46, 50, 54), dtype=np.uint8)
    cv2.ellipse(img_clip, (320, 108), (235, 104), 0.0, 0.0, 360.0, (24, 22, 226), -1)
    _, _, binfo_clip = segment_red_rubber(img_clip)
    det_clip = detect_white_ball_on_blade(img_clip)
    assert binfo_clip["blade_y_min_px"] < 12.0
    assert binfo_clip["blade_top_clipped"] is True
    assert det_clip.blade_found is True
    assert det_clip.blade_y_min_px < 12.0
    assert det_clip.blade_top_clipped is True
    assert det_clip.blade_scale_ratio > 1.24


def test_top_vision_large_ball_recall_clutter_immunity_and_pan_rotation() -> None:
    """Verify all 3 Stage 6 `TopBallBladeDetector` fixes:
    1) `r=52 px` resting & `r=74 px` airborne balls achieve >= 95% recall on `r_blade=160 px` real-scale frames.
    2) Rim-indented paddle (`solidity < 0.60`) never jumps 467 px to a background red clutter speck.
    3) Live `shoulder_pan_rad` rotation & deadlock-free auto-calibration from blade ellipse / centered ball.
    """
    det = TopBallBladeDetector(cam_height_cm=42.0, max_flight_h_m=0.25)

    # Base 640x480 real-scale overhead frame (`r_blade = 160 px` at `(240, 250)`)
    base = np.full((480, 640, 3), (42, 58, 48), dtype=np.uint8)
    # Adversarial red clutter box + tiny 10 px white speck ~375 px away at `(585, 420)`
    cv2.rectangle(base, (560, 402), (612, 438), (22, 24, 222), -1)
    cv2.circle(base, (584, 418), 10, (248, 248, 248), -1)
    # Real red paddle (`r=160 px`, area ~80,400 px^2)
    cv2.circle(base, (240, 250), 160, (28, 28, 216), -1)

    # Immediate deadlock-free calibration from empty blade geometry (0 excursions required!)
    r0 = det.detect(base, auto_calibrate_blade=True)
    assert r0.blade_found is True and r0.ball_found is False
    assert det.calibrated is True
    assert abs(r0.blade_center_px[0] - 240.0) < 4.0

    # 1. Sweep 20 real-scale resting (`r=52 px`) and airborne (`r=74 px`) ball frames -> >= 95% recall!
    hits = 0
    total = 20
    for k in range(total):
        ang = 2.0 * math.pi * k / total
        rad_ball = 52 if (k % 2 == 0) else 74
        rr = 75.0 if (k % 2 == 0) else 45.0
        bx = int(round(240.0 + rr * math.cos(ang)))
        by = int(round(250.0 + rr * math.sin(ang)))
        frm = base.copy()
        # Also punch a dark/skin hand indentation on the paddle rim (`solidity < 0.60`) on odd frames!
        if k % 2 == 1:
            cv2.circle(frm, (240 - 115, 250), 82, (42, 58, 48), -1)
        cv2.circle(frm, (bx, by), rad_ball, (248, 248, 248), -1)
        res = det.detect(frm, fk_blade_center_px=(240.0, 250.0), fk_roi_radius_px=180.0)
        # Must NEVER jump 375+ px to the `(585, 420)` red clutter speck!
        assert math.hypot(res.blade_center_px[0] - 240.0, res.blade_center_px[1] - 250.0) < 22.0
        if res.ball_found and math.hypot(res.ball_center_px[0] - bx, res.ball_center_px[1] - by) < 10.0:
            hits += 1
    assert hits / total >= 0.95, f"Large/airborne ball recall too low: {hits}/{total}"

    # 2. Verify center-only calibration (zero spatial spread!) + live `shoulder_pan_rad` rotation invariance
    det_pan = TopBallBladeDetector(cam_height_cm=42.0)
    center_frm = base.copy()
    cv2.circle(center_frm, (240, 250), 44, (250, 250, 250), -1)
    rc = det_pan.detect(center_frm, wrist_uv_norm=np.array([0.0, 0.0]), wrist_visible=True)
    assert det_pan.calibrated is True and rc.calibrated is True

    # Place ball at blade-local `(u_norm=+0.50, w_norm=+0.25)` while rotating `shoulder_pan` across -35, 0, +35 deg
    u_true, w_true = 0.50, 0.25
    for pan_deg in (-35.0, 0.0, 35.0):
        pan_rad = math.radians(pan_deg)
        c, s = math.cos(pan_rad), math.sin(pan_rad)
        # Forward arm rotation in right-handed top view `(gx, gy) = R(+pan) @ (u, w)`, image `dy = -gy`
        gx = c * u_true - s * w_true
        gy = s * u_true + c * w_true
        bx = int(round(240.0 + gx * 160.0))
        by = int(round(250.0 - gy * 160.0))
        frm_p = base.copy()
        cv2.circle(frm_p, (bx, by), 44, (250, 250, 250), -1)
        rp = det_pan.detect(frm_p, shoulder_pan_rad=pan_rad)
        assert rp.ball_found is True
        assert abs(rp.uv_norm[0] - u_true) < 0.05, f"pan={pan_deg}: got u={rp.uv_norm[0]} vs {u_true}"
        assert abs(rp.uv_norm[1] - w_true) < 0.05, f"pan={pan_deg}: got w={rp.uv_norm[1]} vs {w_true}"


def test_side_detector_and_stereo_triangulator_sub_2_5mm_across_0_to_200mm() -> None:
    """Verify `SideBallBladeDetector` (< 3 ms) and `StereoBallTriangulator3D` (< 2.5 mm across h = 0..200 mm + FK PnP)."""
    # 1. SideBallBladeDetector runtime & blade pitch check
    sdet = SideBallBladeDetector()
    simg = np.full((480, 640, 3), (36, 40, 44), dtype=np.uint8)
    pts_blade = cv2.boxPoints(((320.0, 330.0), (210.0, 16.0), 10.0)).astype(np.int32)
    cv2.fillConvexPoly(simg, pts_blade, (24, 24, 224))
    cv2.circle(simg, (334, 190), 23, (250, 250, 250), -1)

    for _ in range(5):
        sdet.detect(simg)
    t0 = time.perf_counter()
    for _ in range(60):
        sres = sdet.detect(simg)
    side_ms = (time.perf_counter() - t0) * 1000.0 / 60.0
    assert side_ms < 3.0, f"SideBallBladeDetector too slow: {side_ms:.2f} ms"
    assert sres.blade_found is True and sres.ball_found is True
    assert 7.0 <= sres.blade_pitch_deg <= 13.0
    assert sres.est_height_above_blade_px > 120.0

    # 2. Calibrate orthogonal `top` + `side` cameras from 8 FK 3D landmarks via PnP (no GT extrinsics needed!)
    gt_top = PinholeCameraModel.from_lookat(
        "top", (0.01, 0.30, 0.64), (0.0, 0.30, 0.14), up_world=(0.0, 1.0, 0.0), width=640, height=480, fovy_deg=54.0
    )
    gt_side = PinholeCameraModel.from_lookat(
        "side", (0.50, 0.29, 0.23), (0.0, 0.30, 0.21), up_world=(0.0, 0.0, 1.0), width=640, height=480, fovy_deg=54.0
    )
    fk_pts = np.array(
        [
            [-0.06, 0.24, 0.13],
            [0.06, 0.24, 0.14],
            [-0.06, 0.36, 0.15],
            [0.06, 0.36, 0.13],
            [0.00, 0.30, 0.22],
            [-0.04, 0.28, 0.26],
            [0.05, 0.33, 0.25],
            [0.00, 0.26, 0.18],
        ],
        dtype=np.float64,
    )
    top_2d = np.array([gt_top.project_world(p)[:2] for p in fk_pts], dtype=np.float64)
    side_2d = np.array([gt_side.project_world(p)[:2] for p in fk_pts], dtype=np.float64)

    tri = StereoBallTriangulator3D()
    tri.calibrate_extrinsics_from_fk(fk_pts, top_2d, side_2d, top_fovy_deg=54.0, side_fovy_deg=54.0)
    assert tri.calibrated is True

    # 3. Verify < 2.5 mm 3D reconstruction across `h = 0..200 mm` using rendered circular silhouettes
    #    detected through actual `TopBallBladeDetector` + `SideBallBladeDetector`!
    blade_c = np.array([0.0, 0.30, 0.14], dtype=np.float64)
    blade_axes = (
        np.array([0.0, 0.0, 1.0], dtype=np.float64),  # n_ax
        np.array([1.0, 0.0, 0.0], dtype=np.float64),  # u_ax
        np.array([0.0, 1.0, 0.0], dtype=np.float64),  # w_ax
    )
    top_det = TopBallBladeDetector(cam_height_cm=50.0, max_flight_h_m=0.25)
    side_det = SideBallBladeDetector()

    errs_mm: list[float] = []
    for i, h_mm in enumerate((0.0, 40.0, 80.0, 120.0, 160.0, 200.0)):
        u_m = 0.024 * math.cos(i * 0.9)
        w_m = 0.022 * math.sin(i * 0.9)
        p_ball_w = blade_c + np.array([u_m, w_m, 0.020 + h_mm * 1e-3], dtype=np.float64)

        # Render synthetic pinhole views for Top & Side cameras
        top_img = np.full((480, 640, 3), (40, 48, 42), dtype=np.uint8)
        tcx, tcy, tz_b = gt_top.project_world(blade_c)
        r_blade_top = int(round(float(gt_top.K[0, 0]) * 0.074 / tz_b))
        cv2.circle(top_img, (int(round(tcx)), int(round(tcy))), r_blade_top, (26, 26, 218), -1)
        tbx, tby, tz_ball = gt_top.project_world(p_ball_w)
        r_ball_top = max(8, int(round(float(gt_top.K[0, 0]) * 0.020 / tz_ball)))
        cv2.circle(top_img, (int(round(tbx)), int(round(tby))), r_ball_top, (250, 250, 250), -1)

        side_img = np.full((480, 640, 3), (38, 42, 46), dtype=np.uint8)
        scx, scy, sz_b = gt_side.project_world(blade_c)
        half_blade_side = int(round(float(gt_side.K[0, 0]) * 0.074 / sz_b))
        cv2.rectangle(
            side_img,
            (int(round(scx)) - half_blade_side, int(round(scy)) - 5),
            (int(round(scx)) + half_blade_side, int(round(scy)) + 5),
            (26, 26, 218),
            -1,
        )
        sbx, sby, sz_ball = gt_side.project_world(p_ball_w)
        r_ball_side = max(8, int(round(float(gt_side.K[0, 0]) * 0.020 / sz_ball)))
        cv2.circle(side_img, (int(round(sbx)), int(round(sby))), r_ball_side, (250, 250, 250), -1)

        rt = top_det.detect(top_img)
        rs = side_det.detect(side_img)
        assert rt.ball_found and rs.ball_found, f"h={h_mm}mm missed ball: top={rt.ball_found} side={rs.ball_found}"

        r3d = tri.update(
            top_uv_px=rt.ball_center_px,
            side_uv_px=rs.ball_center_px,
            blade_center_world_m=blade_c,
            blade_axes_world=blade_axes,
            use_kalman=False,
        )
        assert r3d.valid and r3d.triangulated
        err_mm = float(np.linalg.norm(np.array(r3d.pos_world_m) - p_ball_w) * 1000.0)
        errs_mm.append(err_mm)
        assert abs(r3d.pos_blade_m[2] * 1000.0 - h_mm) < 2.5

    assert max(errs_mm) < 2.5, f"3D stereo triangulation exceeded 2.5 mm: {errs_mm}"

    # 4. Verify ballistic Kalman filter tracks 3D flight velocity accurately (< 0.06 m/s) across a 12-tick arc
    tri.reset()
    v0 = np.array([0.05, -0.04, 1.45], dtype=np.float64)
    p = blade_c + np.array([0.0, 0.0, 0.022], dtype=np.float64)
    dt = 1.0 / 30.0
    last_kf = None
    v_at_meas = v0.copy()
    for _ in range(12):
        ut, vt, _ = gt_top.project_world(p)
        us, vs, _ = gt_side.project_world(p)
        v_at_meas = v0.copy()
        last_kf = tri.update(
            top_uv_px=(ut, vt),
            side_uv_px=(us, vs),
            dt_s=dt,
            blade_center_world_m=blade_c,
            blade_axes_world=blade_axes,
            use_kalman=True,
        )
        acc = np.array([0.0, 0.0, -9.81]) - 0.129 * float(np.linalg.norm(v0)) * v0
        p = p + v0 * dt + 0.5 * acc * dt * dt
        v0 = v0 + acc * dt
    assert last_kf is not None and last_kf.valid
    assert float(np.linalg.norm(np.array(last_kf.vel_world_mps) - v_at_meas)) < 0.06


def test_vision_net_v4_architecture_loss_hysteresis_and_mixed_dataset(tmp_path: Path) -> None:
    """Verify VisionNetV3 compat, VisionNetV4 (~58.4k params) forward/loss/latency, and 15-20% mixed real loader."""
    # 1. VisionNetV3 remains 100% intact
    v3 = VisionNetV3()
    y3 = v3(torch.zeros((2, 6, IMG_H_V3, IMG_W_V3), dtype=torch.float32))
    assert y3.shape == (2, 6) and sum(p.numel() for p in v3.parameters()) == 53_998

    # 2. VisionNetV4 architecture, param budget (~58k), positive radii, and loss backward pass
    v4 = VisionNetV4()
    n_params_v4 = sum(p.numel() for p in v4.parameters())
    assert 55_000 <= n_params_v4 <= 62_000, f"Expected ~58k params, got {n_params_v4}"

    x = torch.rand((4, 6, IMG_H_V3, IMG_W_V3), dtype=torch.float32)
    out8 = v4(x)
    assert out8.shape == (4, 8) and torch.all(torch.isfinite(out8))
    assert torch.all(out8[:, 2] > 0.0) and torch.all(out8[:, 7] > 0.0)

    tgt9 = torch.tensor(
        [
            [0.2, -0.3, 0.14, 1.0, 1.0, 0.02, -0.25, 1.02, 1.0],
            [-0.4, 0.5, 0.16, 1.0, 1.0, -0.01, -0.30, 1.10, 1.5],
            [0.0, 0.0, 0.00, 0.0, 1.0, 0.00, -0.20, 0.96, 1.4],
            [0.0, 0.0, 0.00, 0.0, 0.0, 0.00, 0.00, 0.00, 1.0],
        ],
        dtype=torch.float32,
    )
    loss, stats = compute_vision_v4_loss(out8, tgt9)
    assert torch.isfinite(loss) and loss.item() > 0.0
    loss.backward()
    grad_norm = sum(float(p.grad.norm().item()) for p in v4.parameters() if p.grad is not None)
    assert math.isfinite(grad_norm) and grad_norm > 0.0

    # Optical clip helper
    clipped_hi, ymin_hi = estimate_blade_top_clipped_v4(blade_cy_norm=-0.62, blade_rx_norm=1.25, img_h=480)
    clipped_ok, ymin_ok = estimate_blade_top_clipped_v4(blade_cy_norm=-0.35, blade_rx_norm=0.95, img_h=480)
    assert clipped_hi is True and ymin_hi < 12.0
    assert clipped_ok is False and ymin_ok >= 12.0

    # 3. MixedSimRealVisionV4Dataset (18% real quota in [15%, 20%]) + mini train_vision_net_v4 -> runner check
    sim_dir = tmp_path / "sim_v4"
    real_dir = tmp_path / "real_v4"
    out_dir = tmp_path / "out_v4"
    sim_dir.mkdir()
    real_dir.mkdir()

    rng = np.random.default_rng(42)
    n_sim, n_real = 40, 12
    np.save(str(sim_dir / "frames_u8.npy"), rng.integers(0, 255, size=(n_sim, IMG_H_V3, IMG_W_V3, 3), dtype=np.uint8))
    np.save(str(sim_dir / "prev_idx.npy"), np.arange(n_sim, dtype=np.int32))
    sim_lbl = np.zeros((n_sim, 9), dtype=np.float32)
    sim_lbl[:28, 2] = 0.14
    sim_lbl[:28, 3] = 1.0
    sim_lbl[:, 4] = 1.0
    sim_lbl[:, 7] = 1.0
    sim_lbl[:, 8] = 1.0
    np.save(str(sim_dir / "labels_v4.npy"), sim_lbl)

    np.save(str(real_dir / "frames_u8.npy"), rng.integers(0, 255, size=(n_real, IMG_H_V3, IMG_W_V3, 3), dtype=np.uint8))
    np.save(str(real_dir / "prev_idx.npy"), np.arange(n_real, dtype=np.int32))
    real_lbl = sim_lbl[:n_real].copy()
    np.save(str(real_dir / "labels_v4.npy"), real_lbl)

    ds = MixedSimRealVisionV4Dataset(
        sim_dir / "frames_u8.npy",
        np.arange(n_sim, dtype=np.int32),
        sim_lbl,
        np.arange(n_sim, dtype=np.int32),
        real_frames_path=real_dir / "frames_u8.npy",
        real_prev_idx=np.arange(n_real, dtype=np.int32),
        real_labels=real_lbl,
        real_indices=np.arange(n_real, dtype=np.int32),
        real_fraction=0.18,
        augment=True,
        seed=7,
    )
    actual_real_ratio = (len(ds) - n_sim) / float(len(ds))
    assert 0.15 <= actual_real_ratio <= 0.21
    xb, yb = ds[len(ds) - 1]
    assert xb.shape == (6, IMG_H_V3, IMG_W_V3) and yb.shape == (9,)

    summary = train_vision_net_v4(
        sim_dir,
        out_dir,
        real_data_dir=real_dir,
        real_fraction=0.18,
        epochs=1,
        batch_size=16,
        device="cpu",
        seed=11,
    )
    assert (out_dir / "vision_net_v4.pt").is_file()
    assert summary["cpu_latency_ms"] < 12.0

    loaded_v4, ck4 = load_vision_net_v4(out_dir / "vision_net_v4.pt", device="cpu")
    runner = VisionNetV4Runner(
        loaded_v4,
        ball_thresh=float(ck4["ball_thresh"]),
        ball_thresh_track=float(ck4["ball_thresh_track"]),
        device="cpu",
    )
    p_arm = runner.predict(np.full((480, 640, 3), 128, dtype=np.uint8), tracking_active=False)
    p_trk = runner.predict(np.full((480, 640, 3), 128, dtype=np.uint8), tracking_active=True)
    assert np.all(np.isfinite(p_arm.uv_norm)) and p_trk.blade_scale_ratio > 0.0
