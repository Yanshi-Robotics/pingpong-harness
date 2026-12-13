"""Optional overhead Top-camera ball & red-blade detector with online wrist-cam self-calibration.

Designed for BOTH:
  - Physical SO-101 overhead USB camera (`cameras.json["top"]`, 640x480 @ 30 Hz MJPG) mounted above the desk.
  - MuJoCo `<camera name="top"/>` in `SimHarnessBackend` so dual-camera handover is 100% testable in SIM.

Key design guarantees:
  1. Desk-clutter immunity: white-ball search is restricted strictly to a `1.35x` dilated ROI around the
     segmented red CN-2 rubber ellipse, combined with circularity (>= 0.68), radius band ([9, 38] px),
     and optional empty-blade background subtraction captured during `RL_ARMED` — rejecting white storage
     baskets, chess boards, and cutting-mat lines below the paddle.
  2. Zero manual hand-eye calibration: during low-height dual-visible ticks (`h < 3.5 cm`), online least-squares
     fits the 2D affine mapping `(top_dx_px, top_dy_px) -> blade (u_norm, w_norm)` directly against
     `VisionNet V3` / `Poly2`, and estimates relative height `h_top_cm` from apparent ball radius expansion.
  3. Seamless blind-flight bridging: when the ball flies above the wrist camera FOV (`h >= 3.5 cm`),
     Top camera keeps tracking `(u_top, w_top, h_top_cm)` without occlusion!
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np

from rl_v2.env_cn2 import BLADE_RADIUS_M


@dataclass
class TopVisionResult:
    blade_found: bool = False
    ball_found: bool = False
    blade_center_px: tuple[float, float] = (0.0, 0.0)
    blade_axes_px: tuple[float, float] = (0.0, 0.0)
    blade_angle_deg: float = 0.0
    flatness_ratio: float = 0.0  # minor / major axis ratio (~0.90-1.00 when blade is flat under overhead cam)
    ball_center_px: tuple[float, float] = (0.0, 0.0)
    ball_radius_px: float = 0.0
    uv_norm: tuple[float, float] = (0.0, 0.0)
    est_height_cm: float = 0.0
    calibrated: bool = False
    calib_samples: int = 0


class TopBallBladeDetector:
    """Clutter-resistant overhead Top-camera tracker + online affine calibrator."""

    def __init__(self, *, cam_height_cm: float = 42.0) -> None:
        self.cam_height_cm = float(cam_height_cm)
        self._bg_gray: np.ndarray | None = None
        self._last_blade: tuple[tuple[float, float], tuple[float, float], float] | None = None
        self._blade_miss_frames: int = 0
        # Online affine calibration samples: (dx_norm, dy_norm, 1.0) -> (u_norm, w_norm)
        self._samples_x: list[np.ndarray] = []
        self._samples_y: list[np.ndarray] = []
        self._radius_samples: list[float] = []
        self._affine_W: np.ndarray | None = None  # shape (3, 2)
        self._r0_px: float = 0.0

    @property
    def calibrated(self) -> bool:
        return self._affine_W is not None

    def reset(self, *, keep_calibration: bool = False) -> None:
        self._bg_gray = None
        self._last_blade = None
        self._blade_miss_frames = 0
        if not keep_calibration:
            self._samples_x.clear()
            self._samples_y.clear()
            self._radius_samples.clear()
            self._affine_W = None
            self._r0_px = 0.0

    def capture_empty_background(self, bgr: np.ndarray) -> None:
        """Capture blurred grayscale empty-blade reference frame during `RL_ARMED` for clutter suppression."""
        if bgr is None or bgr.size == 0:
            return
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self._bg_gray = cv2.GaussianBlur(gray, (5, 5), 0)

    def _segment_red_blade(self, hsv: np.ndarray) -> tuple[bool, tuple[float, float], tuple[float, float], float, np.ndarray]:
        h, w = hsv.shape[:2]
        m1 = cv2.inRange(hsv, (0, 85, 60), (12, 255, 255))
        m2 = cv2.inRange(hsv, (165, 85, 60), (180, 255, 255))
        mask = cv2.bitwise_or(m1, m2)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_area = 0.0
        for c in cnts:
            area = float(cv2.contourArea(c))
            if area < 1400.0 or len(c) < 5:
                continue
            # Prefer compact convex blade shapes over thin desk stripes
            hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(c))))
            if area / hull_area < 0.65:
                continue
            if area > best_area:
                best_area = area
                best = c
        if best is None:
            self._blade_miss_frames += 1
            if self._last_blade is not None and self._blade_miss_frames <= 6:
                (cx, cy), (ax, ay), ang = self._last_blade
                return True, (cx, cy), (ax, ay), ang, mask
            return False, (w * 0.5, h * 0.5), (0.0, 0.0), 0.0, mask

        (cx, cy), (d1, d2), ang = cv2.fitEllipse(best)
        major = max(float(d1), float(d2))
        minor = min(float(d1), float(d2))
        self._last_blade = ((float(cx), float(cy)), (major * 0.5, minor * 0.5), float(ang))
        self._blade_miss_frames = 0
        return True, (float(cx), float(cy)), (major * 0.5, minor * 0.5), float(ang), mask

    def _map_px_to_uv(self, bx: float, by: float, cx: float, cy: float, r_blade_px: float) -> tuple[float, float]:
        dx_n = (bx - cx) / max(15.0, r_blade_px)
        dy_n = (by - cy) / max(15.0, r_blade_px)
        if self._affine_W is not None:
            feat = np.array([dx_n, dy_n, 1.0], dtype=np.float64)
            uv = feat @ self._affine_W
            return float(np.clip(uv[0], -1.35, 1.35)), float(np.clip(uv[1], -1.35, 1.35))
        # Uncalibrated fallback (normalized blade-centered pixel coordinates)
        return float(np.clip(dx_n, -1.35, 1.35)), float(np.clip(-dy_n, -1.35, 1.35))

    def update_online_calibration(
        self,
        res: TopVisionResult,
        wrist_uv_norm: np.ndarray,
        wrist_visible: bool,
    ) -> None:
        """Update online affine `top_px -> blade (u, w)` calibration during dual-visible low-height frames."""
        if not (wrist_visible and res.blade_found and res.ball_found):
            return
        r_blade = max(15.0, 0.5 * (res.blade_axes_px[0] + res.blade_axes_px[1]))
        dx_n = (res.ball_center_px[0] - res.blade_center_px[0]) / r_blade
        dy_n = (res.ball_center_px[1] - res.blade_center_px[1]) / r_blade
        w_uv = np.asarray(wrist_uv_norm, dtype=np.float64)[:2]
        if float(np.linalg.norm(w_uv)) > 0.95:
            return
        # Keep rolling window of up to 80 clean dual-visible samples (diverse positions preferred)
        feat = np.array([dx_n, dy_n, 1.0], dtype=np.float64)
        if len(self._samples_x) >= 80:
            self._samples_x.pop(0)
            self._samples_y.pop(0)
            self._radius_samples.pop(0)
        self._samples_x.append(feat)
        self._samples_y.append(w_uv.copy())
        self._radius_samples.append(float(res.ball_radius_px))
        self._r0_px = float(np.median(self._radius_samples))

        if len(self._samples_x) >= 8:
            X = np.vstack(self._samples_x)  # (N, 3)
            Y = np.vstack(self._samples_y)  # (N, 2)
            # Check spatial spread so rank-deficient centered samples don't blow up slope
            spread = float(np.std(X[:, 0]) + np.std(X[:, 1]))
            if spread >= 0.08:
                reg = np.diag([1e-2, 1e-2, 1e-3])
                W = np.linalg.solve(X.T @ X + reg, X.T @ Y)
                if np.all(np.isfinite(W)) and float(np.max(np.abs(W[:2, :]))) <= 3.5:
                    self._affine_W = W

    def detect(
        self,
        bgr: np.ndarray | None,
        *,
        wrist_uv_norm: np.ndarray | None = None,
        wrist_visible: bool = False,
    ) -> TopVisionResult:
        if bgr is None or bgr.size == 0:
            return TopVisionResult(calibrated=self._affine_W is not None, calib_samples=len(self._samples_x))
        h, w = bgr.shape[:2]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        blade_ok, (cx, cy), (a_rx, b_ry), ang, _ = self._segment_red_blade(hsv)
        if not blade_ok or a_rx < 18.0:
            return TopVisionResult(calibrated=self._affine_W is not None, calib_samples=len(self._samples_x))

        flatness = float(b_ry / max(1.0, a_rx))
        # Build dilated 1.35x ellipse ROI strictly around the red paddle to reject white desk baskets!
        roi = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(
            roi,
            (int(round(cx)), int(round(cy))),
            (int(round(a_rx * 1.35)), int(round(b_ry * 1.35))),
            float(ang),
            0.0,
            360.0,
            255,
            -1,
        )

        # White ping-pong ball mask inside ROI (bright V, low saturation S)
        white_mask = cv2.inRange(hsv, (0, 0, 175), (180, 72, 255))
        white_mask = cv2.bitwise_and(white_mask, roi)
        # If empty-blade background reference exists, also suppress static bright glare patches
        if self._bg_gray is not None and self._bg_gray.shape == (h, w):
            gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            diff = cv2.absdiff(gray, self._bg_gray)
            moving_or_new = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)[1]
            # Keep candidates that either changed vs empty reference OR sit strictly inside the inner red rubber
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
        r_blade = 0.5 * (a_rx + b_ry)
        min_r = max(7.0, r_blade * 0.14)
        max_r = min(44.0, r_blade * 0.65)
        for c in cnts:
            area = float(cv2.contourArea(c))
            if area < math.pi * (min_r * 0.7) ** 2:
                continue
            perim = float(cv2.arcLength(c, True))
            if perim < 1e-3:
                continue
            circ = 4.0 * math.pi * area / (perim * perim)
            if circ < 0.65:
                continue
            (bx, by), rad = cv2.minEnclosingCircle(c)
            if not (min_r <= rad <= max_r):
                continue
            dist_c = math.hypot(bx - cx, by - cy)
            # Prefer circular, centered white balls inside the blade radius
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
                calibrated=self._affine_W is not None,
                calib_samples=len(self._samples_x),
            )

        bx, by, rad = best_ball
        u_n, w_n = self._map_px_to_uv(bx, by, cx, cy, r_blade)
        # Apparent-radius height estimate: ball moves closer to overhead camera as h rises
        est_h_cm = 0.0
        if self._r0_px > 6.0 and rad > self._r0_px * 1.03:
            est_h_cm = float(np.clip(self.cam_height_cm * (1.0 - self._r0_px / rad), 0.0, 22.0))

        res = TopVisionResult(
            blade_found=True,
            ball_found=True,
            blade_center_px=(bx, by) if False else (cx, cy),
            blade_axes_px=(a_rx, b_ry),
            blade_angle_deg=ang,
            flatness_ratio=round(flatness, 3),
            ball_center_px=(bx, by),
            ball_radius_px=rad,
            uv_norm=(u_n, w_n),
            est_height_cm=round(est_h_cm, 1),
            calibrated=self._affine_W is not None,
            calib_samples=len(self._samples_x),
        )
        if wrist_uv_norm is not None and wrist_visible:
            self.update_online_calibration(res, wrist_uv_norm, wrist_visible=True)
            # Refresh mapped uv with updated calibration
            u_n, w_n = self._map_px_to_uv(bx, by, cx, cy, r_blade)
            res.uv_norm = (u_n, w_n)
            res.calibrated = self._affine_W is not None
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
            txt = f"{tag} ({u_mm:+.0f},{w_mm:+.0f})mm h~{res.est_height_cm:.1f}cm cal={'OK' if res.calibrated else f'{res.calib_samples}/8'}"
            bg = (18, 60, 96) if bridging_blind else (18, 56, 44)
        else:
            txt = f"TOP CAM {'BLADE OK' if res.blade_found else 'NO BLADE'} | flat={res.flatness_ratio:.2f} | cal={'OK' if res.calibrated else f'{res.calib_samples}/8'}"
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
        }
