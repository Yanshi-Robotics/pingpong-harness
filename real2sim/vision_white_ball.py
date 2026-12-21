"""Adaptive red-rubber + white ping-pong ball detector for V2 direct-grasp wrist camera.

Designed for 640x480 RGB/BGR wrist frames (automatically scales area thresholds for
other resolutions) where the YINHE CN-2 CS red rubber fills the upper-central region
of the frame and a 40 mm white ping-pong ball rolls on top.

Key properties:
  - Builds a paddle-centric coordinate frame directly from the detected red-rubber
    convex hull/ellipse, automatically absorbing grasp-depth (+/-15 mm) and grasp-tilt
    (+/-8 deg) variation across desktop re-grasps.
  - Exposes Stage 1 optical FOV gate metrics (`blade_y_min_px`, `blade_top_clipped`
    when `blade_y_min_px < 12`, `blade_center_px`, `blade_scale_ratio`).
  - Uses single-pass OpenCV vertical morphological dilation and candidate-ROI ring
    evaluation (< 2 ms CPU on 640x480 frames).
  - Rejects overhead specular glare via HSV saturation/value bounds, area bounds,
    fill ratio, aspect ratio, and circularity checks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

OPTICAL_TOP_CLIP_MARGIN_PX: float = 12.0
NOMINAL_BLADE_RX_PX_640: float = 180.0


@dataclass
class DetectionResult:
    blade_found: bool
    blade_center_px: tuple[float, float]
    blade_axes_px: tuple[float, float]  # (semi_x, semi_y)
    blade_angle_deg: float
    blade_area_px: float
    blade_top_clipped: bool
    ball_found: bool
    ball_center_px: tuple[float, float]
    ball_radius_px: float
    ball_norm_uv: tuple[float, float]  # normalized to blade center & semi-axes, (-1..1)
    ball_score: float
    blade_y_min_px: float = 0.0
    blade_scale_ratio: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "blade_found": bool(self.blade_found),
            "blade_center_px": (float(self.blade_center_px[0]), float(self.blade_center_px[1])),
            "blade_axes_px": (float(self.blade_axes_px[0]), float(self.blade_axes_px[1])),
            "blade_angle_deg": float(self.blade_angle_deg),
            "blade_area_px": float(self.blade_area_px),
            "blade_y_min_px": float(self.blade_y_min_px),
            "blade_top_clipped": bool(self.blade_top_clipped),
            "blade_scale_ratio": float(self.blade_scale_ratio),
            "ball_found": bool(self.ball_found),
            "ball_center_px": (float(self.ball_center_px[0]), float(self.ball_center_px[1])),
            "ball_radius_px": float(self.ball_radius_px),
            "ball_norm_uv": (float(self.ball_norm_uv[0]), float(self.ball_norm_uv[1])),
            "ball_score": float(self.ball_score),
        }

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]


@dataclass
class BladeAnchor:
    """Cached clean empty-blade silhouette for the rigidly mounted wrist camera."""

    hull_mask: np.ndarray  # (H, W) uint8 0/255
    hull: np.ndarray  # (N, 1, 2) int32 contour
    info: dict[str, Any]
    mask_px: int


_KERNEL_CACHE: dict[tuple[str, int, int], np.ndarray] = {}


def _get_kernel(shape: str, kh: int, kw: int) -> np.ndarray:
    key = (shape, int(kh), int(kw))
    ker = _KERNEL_CACHE.get(key)
    if ker is None:
        if shape == "ellipse":
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(kw), int(kh)))
        else:
            ker = np.ones((int(kh), int(kw)), dtype=np.uint8)
        _KERNEL_CACHE[key] = ker
    return ker


def _empty_blade_info() -> dict[str, Any]:
    return {
        "found": False,
        "center": (0.0, 0.0),
        "blade_center_px": (0.0, 0.0),
        "axes": (1.0, 1.0),
        "angle_deg": 0.0,
        "area_px": 0.0,
        "blade_y_min_px": 0.0,
        "top_clipped": False,
        "blade_top_clipped": False,
        "blade_scale_ratio": 0.0,
        "bbox": (0, 0, 0, 0),
    }


def _red_mask_from_hsv(hsv: np.ndarray) -> np.ndarray:
    """Isolate bright CN-2 red rubber in OpenCV HSV (wraps around H=0/180)."""
    r1 = cv2.inRange(hsv, np.array([0, 130, 135], np.uint8), np.array([10, 255, 255], np.uint8))
    r2 = cv2.inRange(hsv, np.array([168, 130, 135], np.uint8), np.array([180, 255, 255], np.uint8))
    return cv2.bitwise_or(r1, r2)


def _find_white_ball_bridges(
    hsv: np.ndarray,
    h: int,
    w: int,
    scale: float,
) -> list[tuple[float, float, float, int, int, int, int]]:
    """Find compact bright achromatic white-ball candidates that can legitimately bridge a bisected blade.

    Strict shape + HSV checks prevent room background red objects (e.g., clutter boxes in real
    workspace frames) from ever being merged with the paddle blade on empty-blade frames.
    """
    lin_s = float(np.sqrt(scale))
    white = cv2.inRange(hsv, np.array([0, 0, 175], np.uint8), np.array([180, 62, 255], np.uint8))
    k_m = max(3, int(round(5 * lin_s)) | 1)
    ker_m = _get_kernel("ellipse", k_m, k_m)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, ker_m)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, ker_m)
    cnts, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bridges: list[tuple[float, float, float, int, int, int, int]] = []
    min_a = 900.0 * scale
    max_a = 48000.0 * scale
    for cnt in cnts:
        area = float(cv2.contourArea(cnt))
        if area < min_a or area > max_a:
            continue
        bx0, by0, bw, bh = cv2.boundingRect(cnt)
        perim = float(cv2.arcLength(cnt, True))
        if perim <= 1e-3:
            continue
        circ = 4.0 * np.pi * area / (perim * perim)
        aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
        fill = area / max(1.0, float(bw * bh))
        if circ < 0.45 or aspect > 1.85 or fill < 0.48:
            continue
        m = cv2.moments(cnt)
        if m["m00"] <= 1e-6:
            continue
        bcx = float(m["m10"] / m["m00"])
        bcy = float(m["m01"] / m["m00"])
        if bcy >= 0.80 * h:
            continue
        cm = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(cm, [cnt], -1, 255, thickness=cv2.FILLED, offset=(-bx0, -by0))
        hsv_patch = hsv[by0 : by0 + bh, bx0 : bx0 + bw]
        sel = cm > 0
        mean_s = float(hsv_patch[:, :, 1][sel].mean())
        mean_v = float(hsv_patch[:, :, 2][sel].mean())
        if mean_s > 46.0 or mean_v < 195.0:
            continue
        br = float(np.sqrt(area / np.pi))
        bridges.append((bcx, bcy, br, bx0, by0, bx0 + bw, by0 + bh))
    return bridges


def _hull_info_from_mask(blade_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    h, w = blade_mask.shape[:2]
    scale = (h * w) / (480.0 * 640.0)
    lin_s = float(np.sqrt(scale))
    cnts, _ = cv2.findContours(blade_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros((h, w), dtype=np.uint8), None, _empty_blade_info()
    pts = cnts[0] if len(cnts) == 1 else np.vstack(cnts)
    if len(pts) < 5:
        return np.zeros((h, w), dtype=np.uint8), None, _empty_blade_info()

    hull = cv2.convexHull(pts)
    hx, hy, hw, hh = cv2.boundingRect(hull)
    if hw <= 0 or hh <= 0:
        return np.zeros((h, w), dtype=np.uint8), None, _empty_blade_info()

    hull_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(hull_mask, [hull], -1, 255, thickness=cv2.FILLED)

    x_min = float(hx)
    x_max = float(hx + hw - 1)
    y_min = float(hy)
    y_max = float(hy + hh - 1)

    blade_y_min_px = float(y_min)
    # Stage 1 optical FOV gate metric: top clipped when far red rim enters y < 12 px
    blade_top_clipped = bool(blade_y_min_px < OPTICAL_TOP_CLIP_MARGIN_PX)
    hard_border_sliced = bool(blade_y_min_px <= 2.5)

    rx = max(1.0, 0.5 * (x_max - x_min))
    ry = max(1.0, 0.5 * (y_max - y_min))
    cx = 0.5 * (x_max + x_min)
    cy = 0.5 * (y_max + y_min)
    ang = float(cv2.fitEllipse(hull)[2]) if len(hull) >= 5 else 0.0

    # Perspective foreshortening at ~31 deg wrist tilt gives natural ry/rx ~ 0.55;
    # only extrapolate hidden far tip when the top image border physically slices the contour.
    if hard_border_sliced and ry < 0.48 * rx:
        cy = float(y_max) - 0.52 * rx
        ry = 0.52 * rx

    center_pt = (float(cx), float(cy))
    scale_ratio = float(rx / max(1.0, NOMINAL_BLADE_RX_PX_640 * lin_s))
    info: dict[str, Any] = {
        "found": True,
        "center": center_pt,
        "blade_center_px": center_pt,
        "axes": (max(1.0, float(rx)), max(1.0, float(ry))),
        "angle_deg": float(ang),
        "area_px": float(cv2.contourArea(hull)),
        "blade_y_min_px": blade_y_min_px,
        "top_clipped": blade_top_clipped,
        "blade_top_clipped": blade_top_clipped,
        "blade_scale_ratio": round(scale_ratio, 4),
        "bbox": (int(hx), int(hy), int(hx + hw - 1), int(hy + hh - 1)),
    }
    return hull_mask, hull, info


def _segment_red_rubber_from_hsv(
    hsv: np.ndarray,
    raw_red: np.ndarray,
    *,
    anchor: BladeAnchor | None = None,
    allow_white_bridge: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    h, w = hsv.shape[:2]
    scale = (h * w) / (480.0 * 640.0)
    lin_s = float(np.sqrt(scale))

    k_open = max(3, int(round(5 * lin_s)) | 1)
    k_close = max(5, int(round(7 * lin_s)) | 1)
    red = cv2.morphologyEx(raw_red, cv2.MORPH_OPEN, _get_kernel("ellipse", k_open, k_open))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, _get_kernel("ellipse", k_close, k_close))

    n_cc, labels, stats, cen = cv2.connectedComponentsWithStats(red, connectivity=8)
    min_blade_area = 12000.0 * scale
    min_wing_area = 900.0 * scale

    cands: list[dict[str, Any]] = []
    for cid in range(1, n_cc):
        area = float(stats[cid, cv2.CC_STAT_AREA])
        cy = float(cen[cid][1])
        # Blade sits in upper 82% of the wrist frame; handle red stripe is small & near bottom
        if area >= min_wing_area and cy < 0.82 * h:
            x0 = int(stats[cid, cv2.CC_STAT_LEFT])
            y0 = int(stats[cid, cv2.CC_STAT_TOP])
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            cands.append(
                {
                    "id": cid,
                    "area": area,
                    "cx": float(cen[cid][0]),
                    "cy": cy,
                    "x0": x0,
                    "y0": y0,
                    "x1": x0 + bw,
                    "y1": y0 + bh,
                    "w": bw,
                    "h": bh,
                }
            )
    cands.sort(key=lambda c: c["area"], reverse=True)

    best_pair: tuple[int, int] | None = None
    if allow_white_bridge and len(cands) >= 2:
        wballs = _find_white_ball_bridges(hsv, h, w, scale)
        if wballs:
            best_pair_area = 0.0
            n_check = min(len(cands), 6)
            for i in range(n_check):
                for j in range(i + 1, n_check):
                    a, b = cands[i], cands[j]
                    comb_area = a["area"] + b["area"]
                    if comb_area < min_blade_area or comb_area <= best_pair_area:
                        continue
                    left_cc, right_cc = (a, b) if a["cx"] <= b["cx"] else (b, a)
                    gap_x = right_cc["x0"] - left_cc["x1"]
                    if gap_x < -55.0 * lin_s or gap_x > 140.0 * lin_s:
                        continue
                    y_ov = min(left_cc["y1"], right_cc["y1"]) - max(left_cc["y0"], right_cc["y0"])
                    if y_ov < 0.40 * max(1.0, float(min(left_cc["h"], right_cc["h"]))):
                        continue
                    if abs(left_cc["y1"] - right_cc["y1"]) > 55.0 * lin_s:
                        continue
                    comb_x0 = min(left_cc["x0"], right_cc["x0"])
                    comb_x1 = max(left_cc["x1"], right_cc["x1"])
                    comb_w = comb_x1 - comb_x0
                    comb_h = max(left_cc["y1"], right_cc["y1"]) - min(left_cc["y0"], right_cc["y0"])
                    if comb_w > 0.78 * w or comb_h > 0.52 * h:
                        continue
                    comb_cx = 0.5 * float(comb_x0 + comb_x1)
                    if abs(comb_cx - 0.5 * w) > 0.16 * w:
                        continue
                    if a["area"] >= min_blade_area:
                        if abs(comb_cx - 0.5 * w) + 0.01 * w >= abs(a["cx"] - 0.5 * w):
                            continue
                    bridged = False
                    for bcx, _bcy, _br, wx0, wy0, wx1, wy1 in wballs:
                        if not (left_cc["cx"] < bcx < right_cc["cx"]):
                            continue
                        if wx0 <= left_cc["x1"] + 26.0 * lin_s and wx1 >= right_cc["x0"] - 26.0 * lin_s:
                            if (
                                wy0 <= min(left_cc["y1"], right_cc["y1"]) + 18.0 * lin_s
                                and wy1 >= max(left_cc["y0"], right_cc["y0"]) - 18.0 * lin_s
                            ):
                                bridged = True
                                break
                    if bridged:
                        best_pair_area = comb_area
                        best_pair = (left_cc["id"], right_cc["id"])

    blade_mask: np.ndarray | None = None
    if best_pair is not None:
        m0 = cv2.compare(labels, int(best_pair[0]), cv2.CMP_EQ)
        m1 = cv2.compare(labels, int(best_pair[1]), cv2.CMP_EQ)
        blade_mask = cv2.bitwise_or(m0, m1)
    elif cands and cands[0]["area"] >= min_blade_area:
        blade_mask = cv2.compare(labels, int(cands[0]["id"]), cv2.CMP_EQ)

    if blade_mask is not None:
        hull_mask, hull, info = _hull_info_from_mask(blade_mask)
    else:
        hull_mask, hull, info = np.zeros((h, w), dtype=np.uint8), None, _empty_blade_info()

    if anchor is not None and anchor.hull_mask.shape == (h, w):
        anc_red_px = int(cv2.countNonZero(cv2.bitwise_and(raw_red, anchor.hull_mask)))
        anc_red_ratio = float(anc_red_px) / max(1, int(anchor.mask_px))
        if anc_red_ratio >= 0.30 and anc_red_px >= 6000.0 * scale:
            anc_area = float(anchor.info["area_px"])
            live_area = float(info.get("area_px", 0.0))
            live_hull_px = int(cv2.countNonZero(hull_mask)) if info["found"] else 0
            live_in_anc = (
                float(cv2.countNonZero(cv2.bitwise_and(hull_mask, anchor.hull_mask))) / max(1, live_hull_px)
                if live_hull_px > 0
                else 0.0
            )
            if (
                (not info["found"])
                or (live_area < 0.88 * anc_area)
                or (live_area > 1.12 * anc_area)
                or (live_in_anc < 0.85)
            ):
                anc_info = dict(anchor.info)
                if "blade_y_min_px" not in anc_info:
                    hx, hy, hw, hh = cv2.boundingRect(anchor.hull)
                    ym = float(hy)
                    anc_info["blade_y_min_px"] = ym
                    anc_info["blade_top_clipped"] = bool(ym < OPTICAL_TOP_CLIP_MARGIN_PX)
                    anc_info["top_clipped"] = bool(ym < OPTICAL_TOP_CLIP_MARGIN_PX)
                    anc_info["blade_center_px"] = tuple(anc_info.get("center", (0.0, 0.0)))
                    anc_info["bbox"] = (int(hx), int(hy), int(hx + hw - 1), int(hy + hh - 1))
                return anchor.hull_mask.copy(), anchor.hull.copy(), anc_info

    return hull_mask, hull, info


def segment_red_rubber(
    bgr: np.ndarray,
    *,
    anchor: BladeAnchor | None = None,
    allow_white_bridge: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Segment the red-rubber blade region with white-bridge bisection recovery and optional empty-blade anchor."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    raw_red = _red_mask_from_hsv(hsv)
    return _segment_red_rubber_from_hsv(hsv, raw_red, anchor=anchor, allow_white_bridge=allow_white_bridge)


def capture_blade_anchor(bgr: np.ndarray) -> BladeAnchor | None:
    """Capture a clean empty-blade anchor from an unoccluded frame (returns None if ball present or no blade)."""
    h, w = bgr.shape[:2]
    scale = (h * w) / (480.0 * 640.0)
    hull_mask, hull, binfo = segment_red_rubber(bgr, anchor=None, allow_white_bridge=False)
    if (not binfo.get("found")) or hull is None or float(binfo.get("area_px", 0.0)) < 14000.0 * scale:
        return None
    det = detect_white_ball_on_blade(bgr, anchor=None)
    if (not det.blade_found) or det.ball_found:
        return None
    mask_px = int(cv2.countNonZero(hull_mask))
    if mask_px < int(14000.0 * scale):
        return None
    return BladeAnchor(hull_mask=hull_mask, hull=hull, info=dict(binfo), mask_px=mask_px)


def detect_white_ball_on_blade(
    bgr: np.ndarray,
    *,
    anchor: BladeAnchor | None = None,
) -> DetectionResult:
    """Detect red rubber blade + 40 mm white ball inside it in < 2 ms CPU on 640x480 frames."""
    h, w = bgr.shape[:2]
    scale = (h * w) / (480.0 * 640.0)
    lin_s = float(np.sqrt(scale))

    # Single-pass HSV + red rubber threshold shared across blade & ball stages
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    raw_red = _red_mask_from_hsv(hsv)
    hull_mask, hull, binfo = _segment_red_rubber_from_hsv(hsv, raw_red, anchor=anchor)
    if not binfo["found"]:
        return DetectionResult(
            False,
            (0.0, 0.0),
            (1.0, 1.0),
            0.0,
            0.0,
            False,
            False,
            (0.0, 0.0),
            0.0,
            (0.0, 0.0),
            0.0,
            0.0,
            0.0,
        )

    bbox = binfo.get("bbox")
    if bbox is not None and bbox[2] > bbox[0]:
        x_left, _y_top, x_right, y_bot = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    elif hull is not None:
        hx, hy, hw, hh = cv2.boundingRect(hull)
        x_left, _y_top, x_right, y_bot = int(hx), int(hy), int(hx + hw - 1), int(hy + hh - 1)
    else:
        ys_h, xs_h = np.where(hull_mask > 0)
        x_left, x_right, y_bot = int(xs_h.min()), int(xs_h.max()), int(ys_h.max())
    blade_span_x = max(1.0, float(x_right - x_left))
    blade_y_min_px = float(binfo.get("blade_y_min_px", 0.0))
    blade_top_clipped = bool(binfo.get("blade_top_clipped", blade_y_min_px < OPTICAL_TOP_CLIP_MARGIN_PX))
    blade_scale_ratio = float(binfo.get("blade_scale_ratio", float(binfo["axes"][0]) / max(1.0, NOMINAL_BLADE_RX_PX_640 * lin_s)))

    # Single-pass OpenCV vertical morphological dilation replaces the 33-iteration Python bitwise_or shift loop:
    # anchor=(0, 0) on a (U + 1, 1) column kernel computes dst(x, y) = max_{dy in 0..U} src(x, y + dy),
    # shifting the red hull upward by 0..U pixels in one SIMD pass (< 0.12 ms).
    up_ext_seed = max(1, int(round(64 * lin_s)))
    up_ext_search = max(up_ext_seed, int(round(68 * lin_s)))
    k_search_lat = max(9, int(round(61 * lin_s)) | 1)
    y_floor = min(h, y_bot + max(6, int(round(12 * lin_s))))

    # Restrict ROI morphology & white thresholding to the vertical corridor [0 : y_floor, roi_x0 : roi_x1]
    lat_pad = (k_search_lat // 2) + 4
    roi_x0 = max(0, x_left - lat_pad)
    roi_x1 = min(w, x_right + 1 + lat_pad)
    hull_sub = hull_mask[:y_floor, roi_x0:roi_x1]

    seed_sub = cv2.dilate(hull_sub, _get_kernel("rect", up_ext_seed + 1, 1), anchor=(0, 0))
    if up_ext_search > up_ext_seed:
        search_v = cv2.dilate(seed_sub, _get_kernel("rect", (up_ext_search - up_ext_seed) + 1, 1), anchor=(0, 0))
    else:
        search_v = seed_sub
    search_sub = cv2.dilate(search_v, _get_kernel("rect", 1, k_search_lat))

    # True white ping-pong ball: bright (V >= 175) and truly achromatic low saturation (S <= 62)
    hsv_sub = hsv[:y_floor, roi_x0:roi_x1]
    white_sub = cv2.inRange(hsv_sub, np.array([0, 0, 175], np.uint8), np.array([180, 62, 255], np.uint8))
    cand_sub = cv2.bitwise_and(white_sub, search_sub)
    k_m = max(3, int(round(5 * lin_s)) | 1)
    ker_m = _get_kernel("ellipse", k_m, k_m)
    cand_sub = cv2.morphologyEx(cand_sub, cv2.MORPH_OPEN, ker_m)
    cand_sub = cv2.morphologyEx(cand_sub, cv2.MORPH_CLOSE, ker_m)

    min_area = 900.0 * scale
    max_area = 48000.0 * scale
    cnts, _ = cv2.findContours(cand_sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_score = 0.0
    best_ball = None
    cx_b, cy_b = binfo["center"]
    rx_b, ry_b = binfo["axes"]
    k_ring = max(9, int(round(37 * lin_s)) | 1)
    k_inner = max(3, int(round(7 * lin_s)) | 1)
    ring_kernel = _get_kernel("ellipse", k_ring, k_ring)
    inner_kernel = _get_kernel("ellipse", k_inner, k_inner)
    ring_pad = (k_ring // 2) + 2

    for cnt in cnts:
        area = float(cv2.contourArea(cnt))
        sx, sy, bw, bh = cv2.boundingRect(cnt)
        x = sx + roi_x0
        y = sy
        # Allow top-of-frame cropping (y <= 4*lin_s) when a ball rolls near the far rim
        top_touch = y <= max(2, int(round(4 * lin_s)))
        eff_min_area = (0.24 * min_area) if top_touch else min_area
        if area < eff_min_area or area > max_area:
            continue
        perim = float(cv2.arcLength(cnt, True))
        if perim <= 1e-3:
            continue
        circularity = 4.0 * np.pi * area / (perim * perim)
        aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
        fill = area / max(1.0, float(bw * bh))
        if top_touch:
            if bw < 28.0 * lin_s or bh < 7.0 * lin_s or circularity < 0.30 or aspect > 4.6 or fill < 0.50:
                continue
        else:
            if circularity < 0.52 or aspect > 1.70 or fill < 0.52:
                continue
        m = cv2.moments(cnt)
        if m["m00"] <= 1e-6:
            continue
        bx = float(m["m10"] / m["m00"]) + float(roi_x0)
        by = float(m["m01"] / m["m00"])
        if bx < x_left or bx > x_right:
            continue
        if by > y_bot + 10.0 * lin_s:
            continue

        # Local bounding-box evaluation (mathematically bit-identical to full-frame morphology, ~40x faster)
        py0 = max(0, y - ring_pad)
        py1 = min(h, y + bh + ring_pad)
        px0 = max(0, x - ring_pad)
        px1 = min(w, x + bw + ring_pad)
        c_patch = np.zeros((py1 - py0, px1 - px0), dtype=np.uint8)
        cv2.drawContours(c_patch, [cnt], -1, 255, thickness=cv2.FILLED, offset=(roi_x0 - px0, -py0))
        c_px = max(1, int(cv2.countNonZero(c_patch)))

        sy1_seed = min(y_floor, py1)
        if sy1_seed <= py0:
            continue
        seed_patch = seed_sub[py0:sy1_seed, max(0, px0 - roi_x0) : max(0, px1 - roi_x0)]
        c_for_seed = c_patch[: sy1_seed - py0, : seed_patch.shape[1]]
        seed_overlap_px = int(cv2.countNonZero(cv2.bitwise_and(c_for_seed, seed_patch)))
        if float(seed_overlap_px) / float(c_px) < 0.40:
            continue

        hsv_patch = hsv[py0:py1, px0:px1]
        c_sel = c_patch > 0
        mean_s = float(hsv_patch[:, :, 1][c_sel].mean())
        mean_v = float(hsv_patch[:, :, 2][c_sel].mean())
        if mean_s > (34.0 if top_touch else 46.0) or mean_v < (205.0 if top_touch else 195.0):
            continue

        # Multi-zone red-contact verification inside padded patch
        ring = cv2.subtract(cv2.dilate(c_patch, ring_kernel), cv2.dilate(c_patch, inner_kernel))
        raw_red_patch = raw_red[py0:py1, px0:px1]
        ring_px = int(cv2.countNonZero(ring))
        red_in_ring = cv2.bitwise_and(ring, raw_red_patch)
        red_ring_ratio = float(cv2.countNonZero(red_in_ring)) / max(1, ring_px)

        by_local = int(np.clip(int(round(by)) - py0, 0, ring.shape[0]))
        lower_ring = ring[by_local:, :]
        lower_red = red_in_ring[by_local:, :]
        lower_px = int(cv2.countNonZero(lower_ring))
        lower_red_ratio = float(cv2.countNonZero(lower_red)) / max(1, lower_px)

        y_strip0 = min(h - 1, y + bh + max(1, int(round(2 * lin_s))))
        y_strip1 = min(h, y + bh + max(18, int(round(48 * lin_s))))
        x_strip0 = max(0, x + int(round(0.15 * bw)))
        x_strip1 = min(w, x + bw - int(round(0.15 * bw)))
        strip = raw_red[y_strip0:y_strip1, x_strip0:x_strip1]
        below_red_ratio = float(cv2.countNonZero(strip)) / float(strip.size) if strip.size > 0 else 0.0

        near_side_rim = (bx < x_left + 0.12 * blade_span_x) or (bx > x_right - 0.12 * blade_span_x)
        if near_side_rim:
            if bx < cx_b:
                xs_in0 = max(0, x + int(round(0.45 * bw)))
                xs_in1 = min(w, x + bw)
            else:
                xs_in0 = max(0, x)
                xs_in1 = min(w, x + int(round(0.55 * bw)))
            inner_strip = raw_red[y_strip0:y_strip1, xs_in0:xs_in1]
            inner_below_red = (
                float(cv2.countNonZero(inner_strip)) / float(inner_strip.size) if inner_strip.size > 0 else 0.0
            )
            below_red_eff = max(below_red_ratio, inner_below_red)
        else:
            below_red_eff = below_red_ratio

        r_est = float(np.sqrt(area / np.pi))
        cy_contact = min(h - 1, int(round(y + bh + 6 * lin_s)))
        cx_contact = int(np.clip(round(bx), 0, w - 1))
        pad = max(6, int(round(18 * lin_s)))
        by_i = int(round(by))
        contact_on_hull = bool(
            cv2.countNonZero(
                hull_mask[max(0, cy_contact - pad) : min(h, cy_contact + pad + 1), max(0, cx_contact - pad) : min(w, cx_contact + pad + 1)]
            )
            > 0
            or cv2.countNonZero(
                hull_mask[max(0, by_i - pad) : min(h, by_i + pad + 1), max(0, cx_contact - pad) : min(w, cx_contact + pad + 1)]
            )
            > 0
        )
        if not contact_on_hull:
            continue
        if top_touch:
            min_below_top = 0.50 if area < 0.45 * min_area else 0.24
            if below_red_eff < min_below_top:
                continue
        elif near_side_rim:
            clean_side_sphere = circularity >= 0.62 and fill >= 0.58 and below_red_eff >= 0.45
            if (not clean_side_sphere) and (max(red_ring_ratio, lower_red_ratio) < 0.28):
                continue
        else:
            clean_far_sphere = circularity >= 0.65 and fill >= 0.62 and below_red_eff >= 0.45
            if (not clean_far_sphere) and (
                max(red_ring_ratio, lower_red_ratio) < 0.22 or (red_ring_ratio < 0.14 and below_red_eff < 0.30)
            ):
                continue

        red_support = max(red_ring_ratio, lower_red_ratio, below_red_eff)
        score = circularity * fill * red_support * (1.0 - mean_s / 100.0)
        if score > best_score:
            best_score = score
            best_ball = (bx, by, r_est, score)

    if best_ball is None:
        return DetectionResult(
            True,
            binfo["center"],
            binfo["axes"],
            binfo["angle_deg"],
            binfo["area_px"],
            blade_top_clipped,
            False,
            (0.0, 0.0),
            0.0,
            (0.0, 0.0),
            0.0,
            blade_y_min_px,
            blade_scale_ratio,
        )

    bx, by, br, score = best_ball
    u_norm = (bx - cx_b) / rx_b
    v_norm = (by - cy_b) / ry_b
    return DetectionResult(
        True,
        binfo["center"],
        binfo["axes"],
        binfo["angle_deg"],
        binfo["area_px"],
        blade_top_clipped,
        True,
        (bx, by),
        br,
        (float(u_norm), float(v_norm)),
        float(score),
        blade_y_min_px,
        blade_scale_ratio,
    )


def draw_detection_overlay(
    bgr: np.ndarray,
    res: DetectionResult,
    label: str = "",
    banner_above: bool = False,
    *,
    anchor: BladeAnchor | None = None,
) -> np.ndarray:
    """Render crisp red-rubber hull contour, crosshair, and detected white ball on a copy of bgr."""
    vis = bgr.copy()
    if res.blade_found:
        _, hull, _ = segment_red_rubber(bgr, anchor=anchor)
        if hull is not None:
            cv2.drawContours(vis, [hull], -1, (0, 255, 120), 2)
        cx, cy = int(round(res.blade_center_px[0])), int(round(res.blade_center_px[1]))
        cv2.line(vis, (cx - 12, cy), (cx + 12, cy), (0, 255, 255), 2)
        cv2.line(vis, (cx, cy - 12), (cx, cy + 12), (0, 255, 255), 2)
    if res.ball_found:
        bx, by = int(round(res.ball_center_px[0])), int(round(res.ball_center_px[1]))
        br = int(round(res.ball_radius_px))
        cv2.circle(vis, (bx, by), br, (255, 220, 0), 2)
        cv2.circle(vis, (bx, by), 3, (0, 120, 255), -1)
        txt = f"BALL u={res.ball_norm_uv[0]:+.2f} v={res.ball_norm_uv[1]:+.2f} r={res.ball_radius_px:.0f}px"
        txt_y = min(vis.shape[0] - 10, by + br + 18) if (by - br < 28) else max(22, by - br - 8)
        txt_x = min(max(8, bx - 95), max(8, vis.shape[1] - 235))
        cv2.putText(vis, txt, (txt_x, txt_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 230, 60), 2, cv2.LINE_AA)
    if label:
        if banner_above:
            banner = np.full((26, vis.shape[1], 3), (18, 22, 30), dtype=np.uint8)
            cv2.putText(banner, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 248, 255), 1, cv2.LINE_AA)
            vis = np.vstack([banner, vis])
        else:
            cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (18, 22, 30), -1)
            cv2.putText(vis, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 248, 255), 1, cv2.LINE_AA)
    return vis
