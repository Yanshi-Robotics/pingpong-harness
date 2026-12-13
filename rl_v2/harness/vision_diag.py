"""Lightweight real-time wrist-camera vision diagnostics for lighting & placement calibration.

Strictly diagnostic: NEVER modifies the frozen white-ball detector or Poly2/MLP vision weights.
Designed to run in < 1 ms per sampled frame so the 30 Hz control loop is never perturbed.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from vision_white_ball import DetectionResult


def empty_vision_diag(reason: str = "等待腕部摄像头画面...") -> dict[str, Any]:
    return {
        "red_mask_px": 0,
        "red_mask_pct": 0.0,
        "blade_area_px": 0.0,
        "blade_top_clipped": False,
        "blade_top_margin_px": None,
        "blade_visible_consec": 0,
        "ball_radius_px": 0.0,
        "ball_score": 0.0,
        "ball_hsv_mean": None,
        "frame_brightness_mean": 0.0,
        "overexposed_pct": 0.0,
        "underexposed_pct": 0.0,
        "blade_glare_pct": 0.0,
        "exposure_status": "offline",
        "exposure_hint_zh": reason,
    }


def compute_wrist_vision_diag(
    bgr: np.ndarray | None,
    det: DetectionResult,
    blade_visible_consec: int,
) -> dict[str, Any]:
    """Compute real-time red-rubber mask ratio, white-ball HSV stats, and lighting/exposure warnings."""
    if bgr is None or bgr.size == 0:
        return empty_vision_diag("未收到腕部摄像头有效画面")

    h, w = bgr.shape[:2]
    # Downsample to <= 320 px wide for fast global HSV histogram stats (< 0.5 ms)
    if w > 320:
        ds = cv2.resize(bgr, (320, max(1, int(round(h * 320.0 / w)))), interpolation=cv2.INTER_AREA)
    else:
        ds = bgr
    dh, dw = ds.shape[:2]
    hsv_ds = cv2.cvtColor(ds, cv2.COLOR_BGR2HSV)
    s_ch = hsv_ds[:, :, 1]
    v_ch = hsv_ds[:, :, 2]

    # Exact red-rubber HSV bands matching real2sim/vision_white_ball.py
    r1 = cv2.inRange(hsv_ds, np.array([0, 130, 135], np.uint8), np.array([10, 255, 255], np.uint8))
    r2 = cv2.inRange(hsv_ds, np.array([168, 130, 135], np.uint8), np.array([180, 255, 255], np.uint8))
    red_ds = cv2.bitwise_or(r1, r2)
    red_ratio = float(np.mean(red_ds > 0))
    red_mask_px = int(round(red_ratio * (h * w)))
    red_mask_pct = round(red_ratio * 100.0, 2)

    mean_v = float(np.mean(v_ch))
    overexposed_pct = round(float(np.mean((v_ch >= 248) & (s_ch <= 20))) * 100.0, 2)
    underexposed_pct = round(float(np.mean(v_ch <= 40)) * 100.0, 2)

    # Check glare concentration & top FOV margin inside detected red-rubber ellipse
    blade_glare_pct = 0.0
    blade_top_margin_px: float | None = None
    if det.blade_found:
        blade_top_margin_px = round(max(0.0, float(det.blade_center_px[1]) - float(det.blade_axes_px[1])), 1)
        sx = dw / max(1.0, float(w))
        sy = dh / max(1.0, float(h))
        cx = int(round(det.blade_center_px[0] * sx))
        cy = int(round(det.blade_center_px[1] * sy))
        ax = max(1, int(round(det.blade_axes_px[0] * sx * 0.90)))
        ay = max(1, int(round(det.blade_axes_px[1] * sy * 0.90)))
        bmask = np.zeros((dh, dw), dtype=np.uint8)
        cv2.ellipse(bmask, (cx, cy), (ax, ay), 0.0, 0.0, 360.0, 255, thickness=-1)
        b_px = int(np.sum(bmask > 0))
        if b_px > 0:
            glare = (bmask > 0) & (v_ch >= 240) & (s_ch <= 35)
            blade_glare_pct = round(float(np.sum(glare)) / b_px * 100.0, 2)

    # Sample full-resolution HSV mean inside the detected white ball (inner 70% disc)
    ball_hsv_mean: list[float] | None = None
    if det.ball_found and det.ball_radius_px >= 2.0:
        bx, by = int(round(det.ball_center_px[0])), int(round(det.ball_center_px[1]))
        r_in = max(2, int(round(det.ball_radius_px * 0.70)))
        x0, x1 = max(0, bx - r_in), min(w, bx + r_in + 1)
        y0, y1 = max(0, by - r_in), min(h, by + r_in + 1)
        if x1 > x0 and y1 > y0:
            patch_hsv = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
            cmask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            cv2.circle(cmask, (bx - x0, by - y0), r_in, 255, thickness=-1)
            sel = cmask > 0
            if np.any(sel):
                ball_hsv_mean = [
                    round(float(patch_hsv[:, :, 0][sel].mean()), 1),
                    round(float(patch_hsv[:, :, 1][sel].mean()), 1),
                    round(float(patch_hsv[:, :, 2][sel].mean()), 1),
                ]

    # Actionable Chinese lighting & framing guidance
    if overexposed_pct >= 12.0:
        exposure_status = "overexposed"
        exposure_hint = (
            f"画面过曝占比偏高 ({overexposed_pct:.1f}%)，强反光易造成白球误检或红胶皮发白，建议调暗顶灯或降低相机曝光增益。"
        )
    elif (not det.ball_found) and det.blade_found and blade_glare_pct >= 8.0:
        exposure_status = "glare_risk"
        exposure_hint = (
            f"红胶皮表面存在高光反光 ({blade_glare_pct:.1f}%)，建议微调光源角度避免镜面眩光干扰白球分割。"
        )
    elif mean_v < 65.0 or underexposed_pct >= 55.0:
        exposure_status = "underexposed"
        exposure_hint = (
            f"画面整体偏暗（均亮 {mean_v:.0f} · 暗部 {underexposed_pct:.0f}%），红胶皮易漏检，建议开启柔光补光。"
        )
    elif not det.blade_found:
        exposure_status = "no_blade"
        exposure_hint = (
            f"未锁定红胶皮（红像素占比 {red_mask_pct:.1f}% · 均亮 {mean_v:.0f}），请确认已持拍且红胶皮进入腕摄视野上方。"
        )
    else:
        if blade_top_margin_px is not None and blade_top_margin_px < 28.0:
            clip_note = f"（注意：拍尖距画面顶边仅 {blade_top_margin_px:.0f}px < 28px，Sim2Real 建议略抬腕或微调支架留足顶部余量）"
        elif det.blade_top_clipped:
            clip_note = "（拍尖轻微裁切，仍在自适应补偿范围内）"
        else:
            clip_note = ""
        exposure_status = "ok"
        exposure_hint = (
            f"光照与红胶皮对比度良好（红胶皮占比 {red_mask_pct:.1f}% · 均亮 {mean_v:.0f} · 过曝 {overexposed_pct:.1f}%）{clip_note}"
        )

    return {
        "red_mask_px": red_mask_px,
        "red_mask_pct": red_mask_pct,
        "blade_area_px": round(float(det.blade_area_px), 0),
        "blade_top_clipped": bool(det.blade_top_clipped),
        "blade_top_margin_px": blade_top_margin_px,
        "blade_visible_consec": int(blade_visible_consec),
        "ball_radius_px": round(float(det.ball_radius_px), 1),
        "ball_score": round(float(det.ball_score), 3),
        "ball_hsv_mean": ball_hsv_mean,
        "frame_brightness_mean": round(mean_v, 1),
        "overexposed_pct": overexposed_pct,
        "underexposed_pct": underexposed_pct,
        "blade_glare_pct": blade_glare_pct,
        "exposure_status": exposure_status,
        "exposure_hint_zh": exposure_hint,
    }
