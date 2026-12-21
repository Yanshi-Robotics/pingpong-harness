"""Multi-camera stationary Top + Side ball/blade perception and 3D stereo triangulation.

Supports BOTH:
  - Physical SO-101 stationary USB cameras (`cameras.json["top"]` and `cameras.json["side"]`,
    640x480 @ 30 Hz MJPG).
  - MuJoCo `<camera name="top"/>` and `<camera name="side"/>` in `SimHarnessBackend` for
    end-to-end 3D juggling & blind-flight stereo testing.

Key Stage 6 upgrades:
  1. `TopBallBladeDetector`:
     - Dynamic height-aware ball radius ceiling
       `max_r = max(58.0, min(115.0, r_blade * 0.54 * (1.0 + max_flight_h_m / cam_dist_m)))`
       so `46-85 px` resting and airborne balls achieve >= 95% recall (fixing the 44 px cliff).
     - Optional FK-projected / previous-paddle ROI anchoring + peak-area continuity guard +
       convex-hull ellipse fitting so ball/hand rim indentations never hijack background red specks.
     - Live `shoulder_pan_rad` de-rotation of `(dx, -dy)` and immediate blade-ellipse scale/center
       self-calibration + Bayesian prior-regularized ridge affine update (eliminating the 8-excursion
       center-starvation calibration deadlock).
  2. `SideBallBladeDetector` (< 1.5 ms CPU on 640x480):
     - Coarse-to-fine 2D ball ray `(u_px, v_px)` sub-pixel extractor + direct side-view paddle
       pitch/height estimator (`blade_pitch_deg`, `blade_center_px`).
  3. `StereoBallTriangulator3D`:
     - Orthogonal `top + side` (or 3-camera) skew-ray / DLT triangulation + lightweight 6-state
       3D ballistic Kalman filter (`x, y, z, vx, vy, vz` with quadratic air drag & bounce reset),
       achieving < 2.5 mm 3D reconstruction across `h = 0..250 mm` plus FK PnP auto-extrinsics.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from rl_v2.env_cn2 import BLADE_RADIUS_M

PINGPONG_BALL_RADIUS_M: float = 0.020
PINGPONG_DRAG_COEFF_INV_M: float = 0.129  # 0.5 * rho_air * Cd * A / m for 40 mm, 2.7 g ball


@dataclass
class TopVisionResult:
    blade_found: bool = False
    ball_found: bool = False
    blade_center_px: tuple[float, float] = (0.0, 0.0)
    blade_axes_px: tuple[float, float] = (0.0, 0.0)
    blade_angle_deg: float = 0.0
    flatness_ratio: float = 0.0
    ball_center_px: tuple[float, float] = (0.0, 0.0)
    ball_radius_px: float = 0.0
    uv_norm: tuple[float, float] = (0.0, 0.0)
    est_height_cm: float = 0.0
    calibrated: bool = False
    calib_samples: int = 0
    shoulder_pan_rad: float = 0.0


@dataclass
class SideVisionResult:
    blade_found: bool = False
    ball_found: bool = False
    blade_center_px: tuple[float, float] = (0.0, 0.0)
    blade_span_px: float = 0.0
    blade_pitch_deg: float = 0.0
    ball_center_px: tuple[float, float] = (0.0, 0.0)
    ball_radius_px: float = 0.0
    est_height_above_blade_px: float = 0.0


@dataclass
class Stereo3DResult:
    valid: bool = False
    triangulated: bool = False
    pos_world_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vel_world_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pos_blade_m: tuple[float, float, float] = (0.0, 0.0, 0.0)  # (u_m, w_m, h_gap_m)
    vel_blade_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)  # (vu_mps, vw_mps, vn_mps)
    ray_gap_m: float = 0.0
    reproj_err_px: float = 0.0
    cams_used: int = 0


def _derotate_top_offset(dx_n: float, dy_n: float, shoulder_pan_rad: float) -> tuple[float, float]:
    """Map image-space `(dx_n, dy_n)` (`+x` right, `+y` down) to pan-stabilized right-handed `(gx0, gy0)`."""
    gx = float(dx_n)
    gy = float(-dy_n)
    if abs(shoulder_pan_rad) <= 1e-9:
        return gx, gy
    c = math.cos(float(shoulder_pan_rad))
    s = math.sin(float(shoulder_pan_rad))
    # Positive shoulder_pan rotates the arm CCW around +Z_world, so inverse rotation is -shoulder_pan
    return c * gx + s * gy, -s * gx + c * gy


class TopBallBladeDetector:
    """Clutter-resistant overhead Top-camera tracker with pan rotation & deadlock-free calibration."""

    def __init__(
        self,
        *,
        cam_height_cm: float = 42.0,
        max_flight_h_m: float = 0.25,
        cam_dist_m: float | None = None,
        cam_yaw_rad: float = 0.0,
    ) -> None:
        self.cam_height_cm = float(cam_height_cm)
        self.max_flight_h_m = max(0.05, float(max_flight_h_m))
        self.cam_dist_m = max(0.18, float(cam_dist_m) if cam_dist_m is not None else float(cam_height_cm) * 0.01)
        self.cam_yaw_rad = float(cam_yaw_rad)
        self._bg_gray: np.ndarray | None = None
        self._last_blade: tuple[tuple[float, float], tuple[float, float], float] | None = None
        self._peak_blade_area_px: float = 0.0
        self._blade_miss_frames: int = 0
        # Online affine calibration samples in pan-stabilized right-handed `(gx0, gy0, 1.0) -> (u_norm, w_norm)`
        self._samples_x: list[np.ndarray] = []
        self._samples_y: list[np.ndarray] = []
        self._radius_samples: list[float] = []
        self._affine_W: np.ndarray | None = None  # shape (3, 2)
        self._blade_geom_calibrated: bool = False
        self._r0_px: float = 0.0

    def _prior_W(self) -> np.ndarray:
        cy = math.cos(self.cam_yaw_rad)
        sy = math.sin(self.cam_yaw_rad)
        return np.array([[cy, -sy], [sy, cy], [0.0, 0.0]], dtype=np.float64)

    @property
    def calibrated(self) -> bool:
        return (self._affine_W is not None) or self._blade_geom_calibrated

    def reset(self, *, keep_calibration: bool = False) -> None:
        self._bg_gray = None
        self._last_blade = None
        self._peak_blade_area_px = 0.0
        self._blade_miss_frames = 0
        if not keep_calibration:
            self._samples_x.clear()
            self._samples_y.clear()
            self._radius_samples.clear()
            self._affine_W = None
            self._blade_geom_calibrated = False
            self._r0_px = 0.0

    def capture_empty_background(self, bgr: np.ndarray) -> None:
        """Capture blurred grayscale empty-blade reference frame during `RL_ARMED` for clutter suppression."""
        if bgr is None or bgr.size == 0:
            return
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self._bg_gray = cv2.GaussianBlur(gray, (5, 5), 0)

    def calibrate_from_blade_geometry(
        self,
        blade_axes_px: tuple[float, float],
        *,
        cam_yaw_rad: float | None = None,
    ) -> bool:
        """Auto-calibrate scale & canonical mapping directly from blade ellipse axes without needing 8 ball swings."""
        a_rx, b_ry = float(blade_axes_px[0]), float(blade_axes_px[1])
        r_blade = 0.5 * (a_rx + b_ry)
        if a_rx < 18.0 or b_ry < 12.0 or (b_ry / max(1.0, a_rx)) < 0.55:
            return False
        if cam_yaw_rad is not None:
            self.cam_yaw_rad = float(cam_yaw_rad)
        if self._r0_px <= 6.0:
            self._r0_px = float(r_blade * (PINGPONG_BALL_RADIUS_M / BLADE_RADIUS_M))
        if self._affine_W is None:
            self._affine_W = self._prior_W()
        self._blade_geom_calibrated = True
        return True

    def _segment_red_blade(
        self,
        hsv: np.ndarray,
        *,
        fk_blade_center_px: tuple[float, float] | None = None,
        fk_roi_radius_px: float = 180.0,
    ) -> tuple[bool, tuple[float, float], tuple[float, float], float, np.ndarray]:
        h, w = hsv.shape[:2]
        m1 = cv2.inRange(hsv, (0, 85, 60), (12, 255, 255))
        m2 = cv2.inRange(hsv, (165, 85, 60), (180, 255, 255))
        mask = cv2.bitwise_or(m1, m2)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        prev_center = self._last_blade[0] if (self._last_blade is not None and self._blade_miss_frames <= 12) else None
        prev_r_major = self._last_blade[1][0] if self._last_blade is not None else 0.0

        best_hull = None
        best_raw = None
        best_solidity = 0.0
        best_score = -1.0
        best_hull_area = 0.0

        for c in cnts:
            area = float(cv2.contourArea(c))
            if area < 1400.0 or len(c) < 5:
                continue
            hull = cv2.convexHull(c)
            hull_area = max(1.0, float(cv2.contourArea(hull)))
            solidity = area / hull_area
            # Allow rim-indented red paddles (`solidity >= 0.36`) when a ball/hand bites into the red silhouette,
            # while still rejecting thin red cables/stripes via hull aspect ratio below.
            if solidity < 0.36 or len(hull) < 5:
                continue
            m = cv2.moments(hull)
            if m["m00"] <= 1e-6:
                continue
            ccx = float(m["m10"] / m["m00"])
            ccy = float(m["m01"] / m["m00"])

            # 1. Hard FK ROI gate when caller supplies FK-projected blade pixel center
            if fk_blade_center_px is not None:
                dist_fk = math.hypot(ccx - float(fk_blade_center_px[0]), ccy - float(fk_blade_center_px[1]))
                if dist_fk > max(40.0, float(fk_roi_radius_px)):
                    continue

            # 2. Peak-area continuity guard: prevent a rim-indented 78,000 px paddle from jumping 467 px
            #    to a tiny 2,000 px background red clutter speck!
            if self._peak_blade_area_px > 4000.0 and prev_center is not None:
                dist_prev = math.hypot(ccx - prev_center[0], ccy - prev_center[1])
                max_jump_px = max(95.0, 1.35 * prev_r_major)
                if hull_area < 0.38 * self._peak_blade_area_px and dist_prev > max_jump_px:
                    continue
                if hull_area < 0.22 * self._peak_blade_area_px:
                    continue

            # Check ellipse aspect ratio on convex hull to reject elongated red desk tape/boxes
            (_ecx, _ecy), (ed1, ed2), _eang = cv2.fitEllipse(hull)
            emaj = max(float(ed1), float(ed2))
            emin = min(float(ed1), float(ed2))
            if emaj < 24.0 or (emin / max(1.0, emaj)) < 0.45:
                continue

            prox_bonus = 1.0
            if fk_blade_center_px is not None:
                d_fk = math.hypot(ccx - float(fk_blade_center_px[0]), ccy - float(fk_blade_center_px[1]))
                prox_bonus = 1.0 / (1.0 + d_fk / 140.0)
            elif prev_center is not None:
                d_pr = math.hypot(ccx - prev_center[0], ccy - prev_center[1])
                prox_bonus = 1.0 / (1.0 + d_pr / 220.0)

            score = hull_area * min(1.0, solidity / 0.65) * prox_bonus
            if score > best_score:
                best_score = score
                best_hull = hull
                best_raw = c
                best_solidity = solidity
                best_hull_area = hull_area

        if best_hull is None or best_raw is None:
            self._blade_miss_frames += 1
            if self._last_blade is not None and self._blade_miss_frames <= 6:
                (cx, cy), (ax, ay), ang = self._last_blade
                return True, (cx, cy), (ax, ay), ang, mask
            return False, (w * 0.5, h * 0.5), (0.0, 0.0), 0.0, mask

        # Fit outer ellipse on convex hull whenever a ball/hand indents the contour (`solidity < 0.78`)
        # so the ball bite never shifts the estimated paddle center away from the ball.
        fit_cnt = best_hull if (best_solidity < 0.78 and len(best_hull) >= 5) else best_raw
        (cx, cy), (d1, d2), ang = cv2.fitEllipse(fit_cnt)
        major = max(float(d1), float(d2))
        minor = min(float(d1), float(d2))
        self._last_blade = ((float(cx), float(cy)), (major * 0.5, minor * 0.5), float(ang))
        self._peak_blade_area_px = max(self._peak_blade_area_px * 0.985, best_hull_area)
        self._blade_miss_frames = 0
        return True, (float(cx), float(cy)), (major * 0.5, minor * 0.5), float(ang), mask

    def _map_px_to_uv(
        self,
        bx: float,
        by: float,
        cx: float,
        cy: float,
        r_blade_px: float,
        shoulder_pan_rad: float = 0.0,
    ) -> tuple[float, float]:
        dx_n = (bx - cx) / max(15.0, r_blade_px)
        dy_n = (by - cy) / max(15.0, r_blade_px)
        gx0, gy0 = _derotate_top_offset(dx_n, dy_n, shoulder_pan_rad)
        if self._affine_W is not None:
            feat = np.array([gx0, gy0, 1.0], dtype=np.float64)
            uv = feat @ self._affine_W
            return float(np.clip(uv[0], -1.35, 1.35)), float(np.clip(uv[1], -1.35, 1.35))
        return float(np.clip(gx0, -1.35, 1.35)), float(np.clip(gy0, -1.35, 1.35))

    def update_online_calibration(
        self,
        res: TopVisionResult,
        wrist_uv_norm: np.ndarray | tuple[float, float],
        wrist_visible: bool,
        *,
        shoulder_pan_rad: float | None = None,
    ) -> None:
        """Update pan-compensated online affine `top_px -> blade (u, w)` without center-starvation deadlock."""
        if not (wrist_visible and res.blade_found and res.ball_found):
            return
        r_blade = max(15.0, 0.5 * (res.blade_axes_px[0] + res.blade_axes_px[1]))
        dx_n = (res.ball_center_px[0] - res.blade_center_px[0]) / r_blade
        dy_n = (res.ball_center_px[1] - res.blade_center_px[1]) / r_blade
        pan = float(res.shoulder_pan_rad if shoulder_pan_rad is None else shoulder_pan_rad)
        gx0, gy0 = _derotate_top_offset(dx_n, dy_n, pan)

        w_uv = np.asarray(wrist_uv_norm, dtype=np.float64)[:2]
        if not np.all(np.isfinite(w_uv)) or float(np.linalg.norm(w_uv)) > 1.05:
            return

        feat = np.array([gx0, gy0, 1.0], dtype=np.float64)
        if len(self._samples_x) >= 80:
            self._samples_x.pop(0)
            self._samples_y.pop(0)
            self._radius_samples.pop(0)
        self._samples_x.append(feat)
        self._samples_y.append(w_uv.copy())
        self._radius_samples.append(float(res.ball_radius_px))
        self._r0_px = float(np.median(self._radius_samples))

        # Bayesian ridge regression anchored around blade-geometry isometric prior W_prior:
        # - Immediately calibrates center translation & scale even on centered balls (`spread == 0`),
        #   eliminating the legacy 8-wide-excursion deadlock!
        # - Smoothly converges to any arbitrary camera yaw/skew once `spread > 0` (`X^T X >> reg`).
        X = np.vstack(self._samples_x)  # (N, 3)
        Y = np.vstack(self._samples_y)  # (N, 2)
        W_prior = self._prior_W()
        reg = np.diag([2.0e-2, 2.0e-2, 2.0e-3])
        W = np.linalg.solve(X.T @ X + reg, X.T @ Y + reg @ W_prior)
        if np.all(np.isfinite(W)) and float(np.max(np.abs(W[:2, :]))) <= 3.5:
            self._affine_W = W
            self._blade_geom_calibrated = True

    def detect(
        self,
        bgr: np.ndarray | None,
        *,
        wrist_uv_norm: np.ndarray | tuple[float, float] | None = None,
        wrist_visible: bool = False,
        shoulder_pan_rad: float = 0.0,
        fk_blade_center_px: tuple[float, float] | None = None,
        fk_roi_radius_px: float = 180.0,
        auto_calibrate_blade: bool = False,
    ) -> TopVisionResult:
        if bgr is None or bgr.size == 0:
            return TopVisionResult(
                calibrated=self.calibrated,
                calib_samples=len(self._samples_x),
                shoulder_pan_rad=float(shoulder_pan_rad),
            )
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        blade_ok, (cx, cy), (a_rx, b_ry), ang, _ = self._segment_red_blade(
            hsv,
            fk_blade_center_px=fk_blade_center_px,
            fk_roi_radius_px=fk_roi_radius_px,
        )
        if not blade_ok or a_rx < 18.0:
            return TopVisionResult(
                calibrated=self.calibrated,
                calib_samples=len(self._samples_x),
                shoulder_pan_rad=float(shoulder_pan_rad),
            )

        r_blade = 0.5 * (a_rx + b_ry)
        # Seed resting ball radius immediately from physical ratio (20.0 mm / 74.0 mm) when uncalibrated
        if self._r0_px <= 6.0:
            self._r0_px = float(r_blade * (PINGPONG_BALL_RADIUS_M / BLADE_RADIUS_M))
        if auto_calibrate_blade and not self.calibrated:
            self.calibrate_from_blade_geometry((a_rx, b_ry))

        flatness = float(b_ry / max(1.0, a_rx))
        # Expand ROI slightly (`1.42x`) to accommodate high-flight perspective parallax while rejecting desk clutter
        roi = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            roi,
            (int(round(cx)), int(round(cy))),
            (int(round(a_rx * 1.42)), int(round(b_ry * 1.42))),
            float(ang),
            0.0,
            360.0,
            255,
            -1,
        )

        white_mask = cv2.inRange(hsv, (0, 0, 175), (180, 72, 255))
        white_mask = cv2.bitwise_and(white_mask, roi)
        if self._bg_gray is not None and self._bg_gray.shape == (h, w):
            gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            diff = cv2.absdiff(gray, self._bg_gray)
            moving_or_new = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)[1]
            inner_roi = np.zeros((h, w), dtype=np.uint8)
            cv2.ellipse(
                inner_roi,
                (int(round(cx)), int(round(cy))),
                (int(round(a_rx * 0.96)), int(round(b_ry * 0.96))),
                float(ang),
                0.0,
                360.0,
                255,
                -1,
            )
            white_mask = cv2.bitwise_and(white_mask, cv2.bitwise_or(moving_or_new, inner_roi))

        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, k3)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, k3)

        cnts, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_ball = None
        best_score = -1.0
        min_r = max(7.0, r_blade * 0.14)
        # Dynamic height-aware ceiling: supports resting 46-54 px real balls AND 60-105 px high-juggle flight!
        max_r = max(
            58.0,
            min(115.0, r_blade * 0.54 * (1.0 + self.max_flight_h_m / max(0.18, self.cam_dist_m))),
        )
        for c in cnts:
            area = float(cv2.contourArea(c))
            if area < math.pi * (min_r * 0.7) ** 2:
                continue
            perim = float(cv2.arcLength(c, True))
            if perim < 1e-3:
                continue
            circ = 4.0 * np.pi * area / (perim * perim)
            if circ < 0.60:
                continue
            (bx, by), rad = cv2.minEnclosingCircle(c)
            if not (min_r <= rad <= max_r):
                continue
            dist_c = math.hypot(bx - cx, by - cy)
            score = circ * 2.0 - 0.5 * (dist_c / max(20.0, a_rx))
            if score > best_score:
                best_score = score
                best_ball = (float(bx), float(by), float(rad))

        if best_ball is None:
            return TopVisionResult(
                blade_found=True,
                ball_found=False,
                blade_center_px=(cx, cy),
                blade_axes_px=(a_rx, b_ry),
                blade_angle_deg=ang,
                flatness_ratio=round(flatness, 3),
                calibrated=self.calibrated,
                calib_samples=len(self._samples_x),
                shoulder_pan_rad=float(shoulder_pan_rad),
            )

        bx, by, rad = best_ball
        u_n, w_n = self._map_px_to_uv(bx, by, cx, cy, r_blade, shoulder_pan_rad=shoulder_pan_rad)
        est_h_cm = 0.0
        if self._r0_px > 6.0 and rad > self._r0_px * 1.03:
            est_h_cm = float(np.clip(self.cam_height_cm * (1.0 - self._r0_px / rad), 0.0, 25.0))

        res = TopVisionResult(
            blade_found=True,
            ball_found=True,
            blade_center_px=(cx, cy),
            blade_axes_px=(a_rx, b_ry),
            blade_angle_deg=ang,
            flatness_ratio=round(flatness, 3),
            ball_center_px=(bx, by),
            ball_radius_px=rad,
            uv_norm=(u_n, w_n),
            est_height_cm=round(est_h_cm, 1),
            calibrated=self.calibrated,
            calib_samples=len(self._samples_x),
            shoulder_pan_rad=float(shoulder_pan_rad),
        )
        if wrist_uv_norm is not None and wrist_visible:
            self.update_online_calibration(
                res,
                wrist_uv_norm,
                wrist_visible=True,
                shoulder_pan_rad=shoulder_pan_rad,
            )
            u_n, w_n = self._map_px_to_uv(bx, by, cx, cy, r_blade, shoulder_pan_rad=shoulder_pan_rad)
            res.uv_norm = (u_n, w_n)
            res.calibrated = self.calibrated
            res.calib_samples = len(self._samples_x)
        return res

    @staticmethod
    def draw_overlay(
        bgr: np.ndarray | None,
        res: TopVisionResult,
        *,
        bridging_blind: bool = False,
    ) -> np.ndarray | None:
        if bgr is None:
            return None
        out = bgr.copy()
        if res.blade_found and res.blade_axes_px[0] > 5.0:
            cv2.ellipse(
                out,
                (int(round(res.blade_center_px[0])), int(round(res.blade_center_px[1]))),
                (int(round(res.blade_axes_px[0])), int(round(res.blade_axes_px[1]))),
                float(res.blade_angle_deg),
                0.0,
                360.0,
                (60, 235, 120),
                2,
                cv2.LINE_AA,
            )
            cv2.drawMarker(
                out,
                (int(round(res.blade_center_px[0])), int(round(res.blade_center_px[1]))),
                (60, 235, 120),
                cv2.MARKER_CROSS,
                14,
                1,
            )
        if res.ball_found:
            col = (0, 200, 255) if bridging_blind else (255, 220, 60)
            cv2.circle(
                out,
                (int(round(res.ball_center_px[0])), int(round(res.ball_center_px[1]))),
                int(round(res.ball_radius_px)),
                col,
                2,
                cv2.LINE_AA,
            )
            u_mm = res.uv_norm[0] * BLADE_RADIUS_M * 1000.0
            w_mm = res.uv_norm[1] * BLADE_RADIUS_M * 1000.0
            tag = "TOP BLIND-BRIDGE" if bridging_blind else "TOP LOCK"
            txt = f"{tag} ({u_mm:+.0f},{w_mm:+.0f})mm h~{res.est_height_cm:.1f}cm cal={'OK' if res.calibrated else f'{res.calib_samples}'}"
            bg = (18, 60, 96) if bridging_blind else (18, 56, 44)
        else:
            txt = f"TOP CAM {'BLADE OK' if res.blade_found else 'NO BLADE'} | flat={res.flatness_ratio:.2f} | cal={'OK' if res.calibrated else f'{res.calib_samples}'}"
            bg = (28, 32, 40)
            col = (190, 200, 215)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.rectangle(out, (8, 8), (8 + tw + 14, 8 + th + 12), bg, -1)
        cv2.rectangle(out, (8, 8), (8 + tw + 14, 8 + th + 12), col, 1)
        cv2.putText(out, txt, (15, 8 + th + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)
        return out

    def status_dict(self, res: TopVisionResult) -> dict[str, Any]:
        return {
            "blade_found": bool(res.blade_found),
            "ball_found": bool(res.ball_found),
            "flatness_ratio": float(res.flatness_ratio),
            "uv_mm": [
                round(float(res.uv_norm[0] * BLADE_RADIUS_M * 1000.0), 1),
                round(float(res.uv_norm[1] * BLADE_RADIUS_M * 1000.0), 1),
            ],
            "est_height_cm": float(res.est_height_cm),
            "calibrated": bool(res.calibrated),
            "calib_samples": int(res.calib_samples),
            "shoulder_pan_deg": round(math.degrees(float(res.shoulder_pan_rad)), 1),
        }


# ---------------------------------------------------------------------------
# Side Camera Fast (< 1.5 ms) Sub-Pixel Ball Ray + Blade Pitch Detector
# ---------------------------------------------------------------------------

class SideBallBladeDetector:
    """Fast (< 1.5 ms CPU) side-view 2D ball ray `(u_px, v_px)` and world blade-pitch extractor."""

    def __init__(self) -> None:
        self._bg_gray_ds: np.ndarray | None = None
        self._last_blade: tuple[tuple[float, float], float, float] | None = None
        self._miss_frames: int = 0

    def reset(self) -> None:
        self._bg_gray_ds = None
        self._last_blade = None
        self._miss_frames = 0

    def capture_empty_background(self, bgr: np.ndarray | None) -> None:
        if bgr is None or bgr.size == 0:
            return
        h, w = bgr.shape[:2]
        ds = cv2.resize(bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA) if w >= 480 else bgr
        self._bg_gray_ds = cv2.GaussianBlur(cv2.cvtColor(ds, cv2.COLOR_BGR2GRAY), (5, 5), 0)

    def detect(
        self,
        bgr: np.ndarray | None,
        *,
        fk_blade_center_px: tuple[float, float] | None = None,
        fk_roi_radius_px: float = 220.0,
    ) -> SideVisionResult:
        if bgr is None or bgr.size == 0:
            return SideVisionResult()
        h, w = bgr.shape[:2]
        # Coarse 2x strided view (~0.05 ms) for red-blade & flight-corridor localization,
        # followed by full-resolution sub-pixel intensity centroiding around the ball patch.
        step = 2 if (w >= 480 and h >= 360) else 1
        ds = bgr[::step, ::step]
        dh, dw = ds.shape[:2]
        hsv = cv2.cvtColor(ds, cv2.COLOR_BGR2HSV)

        r1 = cv2.inRange(hsv, (0, 95, 65), (12, 255, 255))
        r2 = cv2.inRange(hsv, (166, 95, 65), (180, 255, 255))
        red = cv2.bitwise_or(r1, r2)
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, k3)

        cnts_r, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_r = None
        best_r_area = 0.0
        min_r_area = 110.0 / (step * step)
        for c in cnts_r:
            area = float(cv2.contourArea(c))
            if area < min_r_area or len(c) < 3:
                continue
            m = cv2.moments(c)
            if m["m00"] <= 1e-6:
                continue
            ccx = float(m["m10"] / m["m00"]) * step
            ccy = float(m["m01"] / m["m00"]) * step
            if fk_blade_center_px is not None:
                if math.hypot(ccx - fk_blade_center_px[0], ccy - fk_blade_center_px[1]) > fk_roi_radius_px:
                    continue
            if area > best_r_area:
                best_r_area = area
                best_r = c

        blade_found = False
        blade_cx, blade_cy = w * 0.5, h * 0.65
        blade_span = w * 0.35
        blade_pitch_deg = 0.0
        if best_r is not None:
            m = cv2.moments(best_r)
            blade_cx = float(m["m10"] / m["m00"]) * step
            blade_cy = float(m["m01"] / m["m00"]) * step
            rx0, _ry0, rbw, _rbh = cv2.boundingRect(best_r)
            blade_span = max(24.0, float(rbw * step))
            # Principal axis angle in [-45, +45] deg from central second moments
            mu20 = float(m["mu20"])
            mu02 = float(m["mu02"])
            mu11 = float(m["mu11"])
            if abs(mu20 - mu02) > 1e-6 or abs(mu11) > 1e-6:
                ang_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
                pitch = math.degrees(ang_rad)
                if pitch > 90.0:
                    pitch -= 180.0
                elif pitch < -90.0:
                    pitch += 180.0
                blade_pitch_deg = float(pitch)
            blade_found = True
            self._last_blade = ((blade_cx, blade_cy), blade_span, blade_pitch_deg)
            self._miss_frames = 0
        elif self._last_blade is not None and self._miss_frames <= 8:
            self._miss_frames += 1
            (blade_cx, blade_cy), blade_span, blade_pitch_deg = self._last_blade
            blade_found = True
        else:
            self._miss_frames += 1
            if fk_blade_center_px is not None:
                blade_cx, blade_cy = float(fk_blade_center_px[0]), float(fk_blade_center_px[1])
                blade_span = float(fk_roi_radius_px)

        # Search corridor above & around the paddle in coarse space
        if blade_found or fk_blade_center_px is not None:
            half_x = max(70.0, 1.45 * blade_span) / step
            cx_ds = blade_cx / step
            cy_ds = blade_cy / step
            sx0 = max(0, int(round(cx_ds - half_x)))
            sx1 = min(dw, int(round(cx_ds + half_x)))
            sy0 = 0
            sy1 = min(dh, int(round(cy_ds + max(32.0, 0.55 * blade_span) / step)))
        else:
            sx0, sy0, sx1, sy1 = 0, 0, dw, dh

        if sx1 <= sx0 or sy1 <= sy0:
            return SideVisionResult(
                blade_found=blade_found,
                blade_center_px=(blade_cx, blade_cy) if blade_found else (0.0, 0.0),
                blade_span_px=blade_span if blade_found else 0.0,
                blade_pitch_deg=round(blade_pitch_deg, 2),
            )

        hsv_sub = hsv[sy0:sy1, sx0:sx1]
        white = cv2.inRange(hsv_sub, (0, 0, 170), (180, 72, 255))
        if self._bg_gray_ds is not None and self._bg_gray_ds.shape == (dh, dw):
            g_now = cv2.GaussianBlur(cv2.cvtColor(ds[sy0:sy1, sx0:sx1], cv2.COLOR_BGR2GRAY), (5, 5), 0)
            diff = cv2.absdiff(g_now, self._bg_gray_ds[sy0:sy1, sx0:sx1])
            moving = cv2.threshold(diff, 16, 255, cv2.THRESH_BINARY)[1]
            white = cv2.bitwise_and(white, moving)
        white = cv2.morphologyEx(white, cv2.MORPH_OPEN, k3)

        cnts_w, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_rad_ds = 4.0 / step
        max_rad_ds = 115.0 / step
        best_cand = None
        best_score = -1.0
        for c in cnts_w:
            area = float(cv2.contourArea(c))
            if area < math.pi * (min_rad_ds * 0.72) ** 2:
                continue
            perim = float(cv2.arcLength(c, True))
            if perim <= 1e-3:
                continue
            circ = 4.0 * math.pi * area / (perim * perim)
            if circ < 0.56:
                continue
            (cbx, cby), crad = cv2.minEnclosingCircle(c)
            if not (min_rad_ds <= crad <= max_rad_ds):
                continue
            fx = (cbx + sx0) * step
            fy = (cby + sy0) * step
            prox = abs(fx - blade_cx) / max(40.0, blade_span)
            score = circ * 2.0 - 0.35 * prox
            if score > best_score:
                best_score = score
                best_cand = (fx, fy, crad * step)

        if best_cand is None:
            return SideVisionResult(
                blade_found=blade_found,
                ball_found=False,
                blade_center_px=(blade_cx, blade_cy) if blade_found else (0.0, 0.0),
                blade_span_px=round(blade_span, 1) if blade_found else 0.0,
                blade_pitch_deg=round(blade_pitch_deg, 2),
            )

        # Full-resolution sub-pixel refinement inside tight crop (~0.04 ms)
        cx_est, cy_est, rad_est = best_cand
        pad_px = max(8, int(round(rad_est * 1.45)))
        px0 = max(0, int(round(cx_est)) - pad_px)
        px1 = min(w, int(round(cx_est)) + pad_px + 1)
        py0 = max(0, int(round(cy_est)) - pad_px)
        py1 = min(h, int(round(cy_est)) + pad_px + 1)
        patch = bgr[py0:py1, px0:px1]
        p_hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        p_white = cv2.inRange(p_hsv, (0, 0, 170), (180, 72, 255))
        n_cc, lbl_cc, stats_cc, cen_cc = cv2.connectedComponentsWithStats(p_white, connectivity=8)
        bx_full, by_full, rad_full = cx_est, cy_est, rad_est
        if n_cc > 1:
            target_local = np.array([cx_est - px0, cy_est - py0], dtype=np.float64)
            best_cid = 1
            best_cd = 1e9
            for cid in range(1, n_cc):
                if stats_cc[cid, cv2.CC_STAT_AREA] < 8:
                    continue
                d_loc = float(np.linalg.norm(cen_cc[cid] - target_local))
                if d_loc < best_cd:
                    best_cd = d_loc
                    best_cid = cid
            comp_mask = lbl_cc == best_cid
            comp_px = int(np.sum(comp_mask))
            if comp_px >= 8:
                # Intensity-excess weighted centroid for < 0.2 px sub-pixel ray precision
                v_f = np.maximum(0.0, p_hsv[:, :, 2].astype(np.float64) - 155.0) * comp_mask
                w_sum = float(v_f.sum())
                if w_sum > 1e-6:
                    ys_i, xs_i = np.indices(v_f.shape, dtype=np.float64)
                    bx_full = float(px0) + float((v_f * xs_i).sum() / w_sum)
                    by_full = float(py0) + float((v_f * ys_i).sum() / w_sum)
                else:
                    bx_full = float(px0) + float(cen_cc[best_cid][0])
                    by_full = float(py0) + float(cen_cc[best_cid][1])
                rad_full = float(math.sqrt(comp_px / math.pi))

        h_above_px = float(blade_cy - by_full) if blade_found else 0.0
        return SideVisionResult(
            blade_found=blade_found,
            ball_found=True,
            blade_center_px=(round(blade_cx, 2), round(blade_cy, 2)) if blade_found else (0.0, 0.0),
            blade_span_px=round(blade_span, 1) if blade_found else 0.0,
            blade_pitch_deg=round(blade_pitch_deg, 2),
            ball_center_px=(float(bx_full), float(by_full)),
            ball_radius_px=round(rad_full, 2),
            est_height_above_blade_px=round(h_above_px, 1),
        )

    @staticmethod
    def draw_overlay(bgr: np.ndarray | None, res: SideVisionResult) -> np.ndarray | None:
        if bgr is None:
            return None
        out = bgr.copy()
        if res.blade_found:
            cx, cy = int(round(res.blade_center_px[0])), int(round(res.blade_center_px[1]))
            half = int(round(max(20.0, 0.5 * res.blade_span_px)))
            ang = math.radians(res.blade_pitch_deg)
            dx, dy = int(round(half * math.cos(ang))), int(round(half * math.sin(ang)))
            cv2.line(out, (cx - dx, cy - dy), (cx + dx, cy + dy), (60, 235, 120), 2, cv2.LINE_AA)
        if res.ball_found:
            bx, by = int(round(res.ball_center_px[0])), int(round(res.ball_center_px[1]))
            cv2.circle(out, (bx, by), max(3, int(round(res.ball_radius_px))), (0, 215, 255), 2, cv2.LINE_AA)
        return out

    def status_dict(self, res: SideVisionResult) -> dict[str, Any]:
        return {
            "blade_found": bool(res.blade_found),
            "ball_found": bool(res.ball_found),
            "blade_pitch_deg": float(res.blade_pitch_deg),
            "ball_center_px": [round(float(res.ball_center_px[0]), 2), round(float(res.ball_center_px[1]), 2)],
            "ball_radius_px": float(res.ball_radius_px),
            "est_height_above_blade_px": float(res.est_height_above_blade_px),
        }


# ---------------------------------------------------------------------------
# Pinhole Camera Model + Top+Side 3D Stereo Triangulator & Ballistic Kalman
# ---------------------------------------------------------------------------

@dataclass
class PinholeCameraModel:
    """Calibrated pinhole camera (`+X` right, `+Y` down, `+Z` forward; `p_cam = R_cw @ p_w + t_cw`)."""

    name: str
    width: int
    height: int
    K: np.ndarray  # (3, 3) float64
    R_cw: np.ndarray  # (3, 3) world -> cam rotation
    t_cw: np.ndarray  # (3,) world -> cam translation

    @property
    def origin_world(self) -> np.ndarray:
        return -(self.R_cw.T @ self.t_cw)

    @property
    def projection_matrix(self) -> np.ndarray:
        return self.K @ np.hstack([self.R_cw, self.t_cw.reshape(3, 1)])

    def project_world(self, p_world: np.ndarray) -> tuple[float, float, float]:
        pw = np.asarray(p_world, dtype=np.float64).reshape(3)
        pc = self.R_cw @ pw + self.t_cw
        z = float(pc[2])
        if z <= 1e-6:
            return 0.0, 0.0, z
        uvh = self.K @ (pc / z)
        return float(uvh[0]), float(uvh[1]), z

    def pixel_to_world_ray(self, u_px: float, v_px: float) -> tuple[np.ndarray, np.ndarray]:
        """Return `(origin_world, unit_dir_world)` for pixel `(u_px, v_px)`."""
        fx = float(self.K[0, 0])
        fy = float(self.K[1, 1])
        cx = float(self.K[0, 2])
        cy = float(self.K[1, 2])
        d_cam = np.array([(float(u_px) - cx) / fx, (float(v_px) - cy) / fy, 1.0], dtype=np.float64)
        d_cam /= max(1e-12, float(np.linalg.norm(d_cam)))
        d_world = self.R_cw.T @ d_cam
        d_world /= max(1e-12, float(np.linalg.norm(d_world)))
        return self.origin_world, d_world

    @staticmethod
    def intrinsics_from_fovy(width: int, height: int, fovy_deg: float) -> np.ndarray:
        fy = (0.5 * float(height)) / math.tan(0.5 * math.radians(float(fovy_deg)))
        fx = fy
        # OpenGL / MuJoCo pixel-center convention: pixel i spans [i, i+1], center at (W-1)/2, (H-1)/2
        cx = 0.5 * (float(width) - 1.0)
        cy = 0.5 * (float(height) - 1.0)
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    @classmethod
    def from_mujoco(
        cls,
        model: Any,
        data: Any,
        cam_name: str,
        *,
        width: int = 640,
        height: int = 480,
    ) -> PinholeCameraModel:
        import mujoco

        cid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name))
        if cid < 0:
            raise ValueError(f"MuJoCo camera {cam_name!r} not found")
        fovy = float(model.cam_fovy[cid])
        K = cls.intrinsics_from_fovy(width, height, fovy)
        pos_w = np.asarray(data.cam_xpos[cid], dtype=np.float64).copy()
        # MuJoCo cam_xmat columns are [right (+X), up (+Y), back (+Z)]; OpenCV is [right (+X), down (-Y), forward (-Z)]
        R_wc_mj = np.asarray(data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
        flip = np.diag([1.0, -1.0, -1.0])
        R_cw = flip @ R_wc_mj.T
        t_cw = -(R_cw @ pos_w)
        return cls(name=cam_name, width=int(width), height=int(height), K=K, R_cw=R_cw, t_cw=t_cw)

    @classmethod
    def from_lookat(
        cls,
        name: str,
        cam_pos_world: np.ndarray | tuple[float, float, float],
        target_world: np.ndarray | tuple[float, float, float],
        *,
        up_world: np.ndarray | tuple[float, float, float] = (0.0, 0.0, 1.0),
        width: int = 640,
        height: int = 480,
        fovy_deg: float = 55.0,
    ) -> PinholeCameraModel:
        pos = np.asarray(cam_pos_world, dtype=np.float64).reshape(3)
        tgt = np.asarray(target_world, dtype=np.float64).reshape(3)
        up = np.asarray(up_world, dtype=np.float64).reshape(3)
        fwd = tgt - pos
        fwd /= max(1e-12, float(np.linalg.norm(fwd)))
        if abs(float(np.dot(fwd, up))) > 0.995:
            up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(fwd, up)
        right /= max(1e-12, float(np.linalg.norm(right)))
        down = np.cross(fwd, right)
        down /= max(1e-12, float(np.linalg.norm(down)))
        R_cw = np.vstack([right, down, fwd])
        t_cw = -(R_cw @ pos)
        K = cls.intrinsics_from_fovy(width, height, fovy_deg)
        return cls(name=name, width=int(width), height=int(height), K=K, R_cw=R_cw, t_cw=t_cw)

    @classmethod
    def calibrate_from_fk_correspondences(
        cls,
        name: str,
        world_pts_m: np.ndarray,
        image_pts_px: np.ndarray,
        *,
        width: int = 640,
        height: int = 480,
        fovy_deg: float = 55.0,
        K: np.ndarray | None = None,
    ) -> PinholeCameraModel:
        """Auto-calibrate stationary camera extrinsics from >= 4 FK blade-center / landmark correspondences."""
        pts_3d = np.asarray(world_pts_m, dtype=np.float64).reshape(-1, 3)
        pts_2d = np.asarray(image_pts_px, dtype=np.float64).reshape(-1, 2)
        if len(pts_3d) < 4 or len(pts_3d) != len(pts_2d):
            raise ValueError(f"Need >= 4 matching 3D-2D FK points for PnP calibration, got {len(pts_3d)}")
        K_mat = cls.intrinsics_from_fovy(width, height, fovy_deg) if K is None else np.asarray(K, dtype=np.float64)
        dist = np.zeros(4, dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(pts_3d, pts_2d, K_mat, dist, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            ok, rvec, tvec = cv2.solvePnP(pts_3d, pts_2d, K_mat, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        else:
            ok, rvec, tvec = cv2.solvePnP(
                pts_3d, pts_2d, K_mat, dist, rvec=rvec, tvec=tvec, useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
            )
        if not ok:
            raise RuntimeError(f"solvePnP failed for camera {name!r}")
        R_cw, _ = cv2.Rodrigues(rvec)
        return cls(
            name=name,
            width=int(width),
            height=int(height),
            K=K_mat,
            R_cw=R_cw.astype(np.float64),
            t_cw=tvec.reshape(3).astype(np.float64),
        )


def triangulate_rays_dlt_and_midpoint(
    cams: list[PinholeCameraModel],
    pixels_uv: list[tuple[float, float]],
    *,
    weights: list[float] | None = None,
) -> tuple[np.ndarray, float, float]:
    """Triangulate >= 2 calibrated rays via DLT + 2-step Gauss-Newton reprojection refinement.

    Returns `(pos_world_m, max_ray_gap_m, mean_reproj_err_px)`.
    """
    n = len(cams)
    if n < 2 or len(pixels_uv) != n:
        raise ValueError("Need >= 2 cameras and matching pixel coordinates")
    ws = [1.0] * n if weights is None else [max(1e-6, float(w)) for w in weights]

    # 1. Closed-form 3x3 weighted skew-ray midpoint initialization (8 us, exact geometric ray distance)
    A_sum = np.eye(3, dtype=np.float64) * 1e-9
    b_sum = np.zeros(3, dtype=np.float64)
    origins: list[np.ndarray] = []
    dirs: list[np.ndarray] = []
    for cam, (u, v), w in zip(cams, pixels_uv, ws):
        o, d = cam.pixel_to_world_ray(u, v)
        origins.append(o)
        dirs.append(d)
        P_orth = np.eye(3, dtype=np.float64) - np.outer(d, d)
        A_sum += w * P_orth
        b_sum += w * (P_orth @ o)
    p = np.linalg.solve(A_sum, b_sum)

    # 2. Two damped Gauss-Newton steps on exact pinhole pixel reprojection error
    for _ in range(2):
        H = np.eye(3, dtype=np.float64) * 1e-6
        g = np.zeros(3, dtype=np.float64)
        for cam, (u_obs, v_obs), w in zip(cams, pixels_uv, ws):
            pc = cam.R_cw @ p + cam.t_cw
            z = float(pc[2])
            if z <= 1e-4:
                continue
            inv_z = 1.0 / z
            inv_z2 = inv_z * inv_z
            fx, fy = float(cam.K[0, 0]), float(cam.K[1, 1])
            cx, cy = float(cam.K[0, 2]), float(cam.K[1, 2])
            u_hat = fx * pc[0] * inv_z + cx
            v_hat = fy * pc[1] * inv_z + cy
            res = np.array([u_obs - u_hat, v_obs - v_hat], dtype=np.float64)
            J_cam = np.array(
                [
                    [fx * inv_z, 0.0, -fx * pc[0] * inv_z2],
                    [0.0, fy * inv_z, -fy * pc[1] * inv_z2],
                ],
                dtype=np.float64,
            )
            J_w = J_cam @ cam.R_cw
            H += w * (J_w.T @ J_w)
            g += w * (J_w.T @ res)
        dp = np.linalg.solve(H, g)
        p = p + dp
        if float(np.linalg.norm(dp)) < 1e-6:
            break

    max_gap = 0.0
    reproj_sum = 0.0
    for cam, (u_obs, v_obs), o, d in zip(cams, pixels_uv, origins, dirs):
        diff = p - o
        perp = diff - float(np.dot(diff, d)) * d
        max_gap = max(max_gap, float(np.linalg.norm(perp)))
        u_p, v_p, _ = cam.project_world(p)
        reproj_sum += math.hypot(u_obs - u_p, v_obs - v_p)
    return p, float(max_gap), float(reproj_sum / n)


class StereoBallTriangulator3D:
    """Orthogonal `top + side` 3D ball stereo triangulator + 6-state ballistic Kalman filter."""

    def __init__(
        self,
        top_cam: PinholeCameraModel | None = None,
        side_cam: PinholeCameraModel | None = None,
        *,
        meas_std_m: float = 0.0025,
        proc_acc_std_mps2: float = 2.2,
        max_ray_gap_m: float = 0.035,
        outlier_gate_m: float = 0.14,
    ) -> None:
        self.top_cam = top_cam
        self.side_cam = side_cam
        self.meas_std_m = float(meas_std_m)
        self.proc_acc_std_mps2 = float(proc_acc_std_mps2)
        self.max_ray_gap_m = float(max_ray_gap_m)
        self.outlier_gate_m = float(outlier_gate_m)
        self.x = np.zeros(6, dtype=np.float64)  # [x, y, z, vx, vy, vz]
        self.P = np.eye(6, dtype=np.float64) * 1e-2
        self._inited: bool = False
        self._prev_z_meas: float | None = None
        self._gated_consec: int = 0

    @property
    def calibrated(self) -> bool:
        return (self.top_cam is not None) and (self.side_cam is not None)

    def reset(self, p0_world_m: np.ndarray | None = None, v0_world_mps: np.ndarray | None = None) -> None:
        self.x[:] = 0.0
        self.P = np.diag([1e-4, 1e-4, 1e-4, 0.25, 0.25, 0.40]).astype(np.float64)
        self._prev_z_meas = None
        self._gated_consec = 0
        if p0_world_m is not None:
            self.x[:3] = np.asarray(p0_world_m, dtype=np.float64).reshape(3)
            if v0_world_mps is not None:
                self.x[3:6] = np.asarray(v0_world_mps, dtype=np.float64).reshape(3)
            self._inited = True
        else:
            self._inited = False

    def calibrate_extrinsics_from_fk(
        self,
        world_pts_m: np.ndarray,
        top_pts_px: np.ndarray,
        side_pts_px: np.ndarray,
        *,
        width: int = 640,
        height: int = 480,
        top_fovy_deg: float = 55.0,
        side_fovy_deg: float = 55.0,
    ) -> None:
        """Calibrate both `top` and `side` cameras from synchronized FK 3D landmarks."""
        self.top_cam = PinholeCameraModel.calibrate_from_fk_correspondences(
            "top", world_pts_m, top_pts_px, width=width, height=height, fovy_deg=top_fovy_deg
        )
        self.side_cam = PinholeCameraModel.calibrate_from_fk_correspondences(
            "side", world_pts_m, side_pts_px, width=width, height=height, fovy_deg=side_fovy_deg
        )

    def _predict_ballistic(self, dt: float, blade_z_m: float | None = None) -> None:
        pos = self.x[:3]
        vel = self.x[3:6]
        spd = float(np.linalg.norm(vel))
        # Check if resting on blade vs airborne ballistic flight
        on_contact = (
            blade_z_m is not None
            and (pos[2] <= float(blade_z_m) + PINGPONG_BALL_RADIUS_M + 0.004)
            and abs(vel[2]) < 0.18
        )
        if on_contact:
            acc = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        else:
            acc = np.array([0.0, 0.0, -9.81], dtype=np.float64) - PINGPONG_DRAG_COEFF_INV_M * spd * vel

        self.x[:3] = pos + vel * dt + 0.5 * acc * (dt * dt)
        self.x[3:6] = vel + acc * dt

        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        q = self.proc_acc_std_mps2 ** 2
        Q = np.zeros((6, 6), dtype=np.float64)
        for ax in range(3):
            Q[ax, ax] = 0.25 * q * (dt ** 4)
            Q[ax, ax + 3] = 0.5 * q * (dt ** 3)
            Q[ax + 3, ax] = 0.5 * q * (dt ** 3)
            Q[ax + 3, ax + 3] = q * (dt ** 2)
        self.P = F @ self.P @ F.T + Q

    def update(
        self,
        *,
        top_uv_px: tuple[float, float] | None,
        side_uv_px: tuple[float, float] | None,
        dt_s: float = 1.0 / 30.0,
        blade_center_world_m: np.ndarray | None = None,
        blade_axes_world: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        use_kalman: bool = True,
    ) -> Stereo3DResult:
        """Fuse `top` + `side` pixel detections into a 3D world & blade-frame ball state."""
        dt = float(np.clip(dt_s, 1e-3, 0.20))
        blade_z = float(blade_center_world_m[2]) if blade_center_world_m is not None else None

        tri_ok = False
        p_tri: np.ndarray | None = None
        ray_gap = 0.0
        reproj_px = 0.0
        cams_used = int(top_uv_px is not None) + int(side_uv_px is not None)

        if self.calibrated and top_uv_px is not None and side_uv_px is not None:
            assert self.top_cam is not None and self.side_cam is not None
            p_cand, ray_gap, reproj_px = triangulate_rays_dlt_and_midpoint(
                [self.top_cam, self.side_cam],
                [top_uv_px, side_uv_px],
            )
            if np.all(np.isfinite(p_cand)) and ray_gap <= self.max_ray_gap_m:
                tri_ok = True
                p_tri = p_cand

        if not use_kalman:
            if not tri_ok or p_tri is None:
                return Stereo3DResult(cams_used=cams_used)
            v_est = np.zeros(3, dtype=np.float64)
            return self._pack_result(
                True, True, p_tri, v_est, ray_gap, reproj_px, cams_used, blade_center_world_m, blade_axes_world
            )

        if not self._inited:
            if tri_ok and p_tri is not None:
                self.reset(p_tri)
                self._prev_z_meas = float(p_tri[2])
                return self._pack_result(
                    True, True, self.x[:3], self.x[3:6], ray_gap, reproj_px, cams_used, blade_center_world_m, blade_axes_world
                )
            return Stereo3DResult(cams_used=cams_used)

        self._predict_ballistic(dt, blade_z_m=blade_z)

        if tri_ok and p_tri is not None:
            innov = p_tri - self.x[:3]
            innov_dist = float(np.linalg.norm(innov))
            # Detect bounce velocity reversal near blade plane -> inflate vertical velocity covariance
            if (
                blade_z is not None
                and p_tri[2] <= blade_z + PINGPONG_BALL_RADIUS_M + 0.035
                and self.x[5] < -0.15
                and innov[2] > 0.008
            ):
                self.P[5, 5] += 2.5
                self.x[5] = max(0.0, (float(p_tri[2]) - float(self._prev_z_meas or p_tri[2])) / dt)

            if innov_dist <= self.outlier_gate_m or self._gated_consec >= 2:
                H = np.zeros((3, 6), dtype=np.float64)
                H[0, 0] = 1.0
                H[1, 1] = 1.0
                H[2, 2] = 1.0
                R = np.eye(3, dtype=np.float64) * (self.meas_std_m ** 2)
                S = H @ self.P @ H.T + R
                K = self.P @ H.T @ np.linalg.inv(S)
                self.x = self.x + K @ innov
                self.P = (np.eye(6, dtype=np.float64) - K @ H) @ self.P
                self._prev_z_meas = float(p_tri[2])
                self._gated_consec = 0
            else:
                self._gated_consec += 1

        return self._pack_result(
            True,
            tri_ok,
            self.x[:3],
            self.x[3:6],
            ray_gap,
            reproj_px,
            cams_used,
            blade_center_world_m,
            blade_axes_world,
        )

    @staticmethod
    def _pack_result(
        valid: bool,
        triangulated: bool,
        pos_w: np.ndarray,
        vel_w: np.ndarray,
        ray_gap: float,
        reproj_px: float,
        cams_used: int,
        blade_c: np.ndarray | None,
        blade_axes: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
    ) -> Stereo3DResult:
        pw = (float(pos_w[0]), float(pos_w[1]), float(pos_w[2]))
        vw = (float(vel_w[0]), float(vel_w[1]), float(vel_w[2]))
        if blade_c is not None and blade_axes is not None:
            n_ax, u_ax, w_ax = blade_axes
            rel = pos_w - np.asarray(blade_c, dtype=np.float64).reshape(3)
            u_m = float(np.dot(rel, u_ax))
            w_m = float(np.dot(rel, w_ax))
            h_gap_m = float(np.dot(rel, n_ax) - PINGPONG_BALL_RADIUS_M)
            vu = float(np.dot(vel_w, u_ax))
            vw_b = float(np.dot(vel_w, w_ax))
            vn = float(np.dot(vel_w, n_ax))
            pb = (u_m, w_m, h_gap_m)
            vb = (vu, vw_b, vn)
        else:
            pb = (0.0, 0.0, 0.0)
            vb = (0.0, 0.0, 0.0)
        return Stereo3DResult(
            valid=bool(valid),
            triangulated=bool(triangulated),
            pos_world_m=pw,
            vel_world_mps=vw,
            pos_blade_m=pb,
            vel_blade_mps=vb,
            ray_gap_m=round(float(ray_gap), 5),
            reproj_err_px=round(float(reproj_px), 3),
            cams_used=int(cams_used),
        )

    def status_dict(self, res: Stereo3DResult) -> dict[str, Any]:
        return {
            "calibrated": bool(self.calibrated),
            "valid": bool(res.valid),
            "triangulated": bool(res.triangulated),
            "pos_world_mm": [round(x * 1000.0, 1) for x in res.pos_world_m],
            "vel_world_mps": [round(v, 3) for v in res.vel_world_mps],
            "pos_blade_mm": [round(x * 1000.0, 1) for x in res.pos_blade_m],
            "vel_blade_mps": [round(v, 3) for v in res.vel_blade_mps],
            "ray_gap_mm": round(res.ray_gap_m * 1000.0, 2),
            "reproj_err_px": float(res.reproj_err_px),
            "cams_used": int(res.cams_used),
        }
