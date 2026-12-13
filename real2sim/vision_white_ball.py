"""Adaptive red-rubber + white ping-pong ball detector for V2 direct-grasp wrist camera.

Designed for 640x480 RGB/BGR wrist frames (automatically scales area thresholds for
other resolutions) where the YINHE CN-2 CS red rubber fills the upper-central region
of the frame and a 40 mm white ping-pong ball rolls on top.

Key properties:
  - Builds a paddle-centric coordinate frame directly from the detected red-rubber
    convex hull/ellipse, automatically absorbing grasp-depth (+/-15 mm) and grasp-tilt
    (+/-8 deg) variation across desktop re-grasps.
  - Handles mild top-edge clipping (~8-10% when gripped close to the blade shoulder).
  - Rejects overhead specular glare via HSV saturation/value bounds, area bounds,
    fill ratio, aspect ratio, and circularity checks.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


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


@dataclass
class BladeAnchor:
    """Cached clean empty-blade silhouette for the rigidly mounted wrist camera."""

    hull_mask: np.ndarray  # (H, W) uint8 0/255
    hull: np.ndarray  # (N, 1, 2) int32 contour
    info: dict
    mask_px: int


def _red_mask_from_hsv(hsv: np.ndarray) -> np.ndarray:
    """Isolate bright CN-2 red rubber in OpenCV HSV (wraps around H=0/180)."""
    r1 = cv2.inRange(hsv, np.array([0, 130, 135], np.uint8), np.array([10, 255, 255], np.uint8))
    r2 = cv2.inRange(hsv, np.array([168, 130, 135], np.uint8), np.array([180, 255, 255], np.uint8))
    return cv2.bitwise_or(r1, r2)


def _find_white_ball_bridges(hsv: np.ndarray, h: int, w: int, scale: float) -> list[tuple[float, float, float, int, int, int, int]]:
    """Find compact bright achromatic white-ball candidates that can legitimately bridge a bisected blade.

    Strict shape + HSV checks prevent room background red objects (e.g., clutter boxes in real
    workspace frames) from ever being merged with the paddle blade on empty-blade frames.
    """
    lin_s = float(np.sqrt(scale))
    white = cv2.inRange(hsv, np.array([0, 0, 175], np.uint8), np.array([180, 62, 255], np.uint8))
    k_m = max(3, int(round(5 * lin_s)) | 1)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_m, k_m)))
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_m, k_m)))
    cnts, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bridges: list[tuple[float, float, float, int, int, int, int]] = []
    min_a = 900.0 * scale
    max_a = 18000.0 * scale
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
        cm = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(cm, [cnt], -1, 255, thickness=cv2.FILLED)
        mean_s = float(hsv[:, :, 1][cm > 0].mean())
        mean_v = float(hsv[:, :, 2][cm > 0].mean())
        if mean_s > 46.0 or mean_v < 195.0:
            continue
        br = float(np.sqrt(area / np.pi))
        bridges.append((bcx, bcy, br, bx0, by0, bx0 + bw, by0 + bh))
    return bridges


def _hull_info_from_mask(blade_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, dict]:
    h, w = blade_mask.shape[:2]
    pts = cv2.findNonZero(blade_mask)
    if pts is None or len(pts) < 5:
        return np.zeros((h, w), dtype=np.uint8), None, {"found": False}
    hull = cv2.convexHull(pts)
    hull_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(hull_mask, [hull], -1, 255, thickness=cv2.FILLED)

    top_clipped = bool(np.any(blade_mask[0:3, :] > 0))
    ys_h, xs_h = np.where(hull_mask > 0)
    if ys_h.size == 0:
        return np.zeros((h, w), dtype=np.uint8), None, {"found": False}
    rx = max(1.0, 0.5 * float(xs_h.max() - xs_h.min()))
    ry = max(1.0, 0.5 * float(ys_h.max() - ys_h.min()))
    cx = 0.5 * float(xs_h.max() + xs_h.min())
    cy = 0.5 * float(ys_h.max() + ys_h.min())
    ang = float(cv2.fitEllipse(hull)[2]) if len(hull) >= 5 else 0.0

    # Perspective foreshortening at ~31 deg wrist tilt gives natural ry/rx ~ 0.55;
    # only compensate when the far tip is genuinely clipped below that ratio.
    if top_clipped and ry < 0.48 * rx:
        cy = float(ys_h.max()) - 0.52 * rx
        ry = 0.52 * rx

    info = {
        "found": True,
        "center": (float(cx), float(cy)),
        "axes": (max(1.0, float(rx)), max(1.0, float(ry))),
        "angle_deg": float(ang),
        "area_px": float(cv2.contourArea(hull)),
        "top_clipped": top_clipped,
    }
    return hull_mask, hull, info


def segment_red_rubber(
    bgr: np.ndarray,
    *,
    anchor: BladeAnchor | None = None,
    allow_white_bridge: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Segment the red-rubber blade region with white-bridge bisection recovery and optional empty-blade anchor.

    - Handles near-side white-ball self-occlusion that splits the red rubber silhouette into two CCs
      by ONLY merging a pair of red CCs when a compact white-ball candidate physically bridges them
      inside physical CN-2 blade dimensions (never merging unrelated red room clutter!).
    - When a cached empty-blade `anchor` is supplied and live red pixels still confirm the paddle is
      present (>= 30% of anchor mask area), restores the unoccluded blade silhouette & axes whenever
      a ball occludes/splits the live red mask.
    """
    h, w = bgr.shape[:2]
    scale = (h * w) / (480.0 * 640.0)
    lin_s = float(np.sqrt(scale))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    raw_red = _red_mask_from_hsv(hsv)

    k_open = max(3, int(round(5 * lin_s)) | 1)
    k_close = max(5, int(round(7 * lin_s)) | 1)
    red = cv2.morphologyEx(raw_red, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))

    n_cc, labels, stats, cen = cv2.connectedComponentsWithStats(red, connectivity=8)
    min_blade_area = 12000.0 * scale
    min_wing_area = 900.0 * scale

    cands: list[dict] = []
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
                    # Wrist camera is rigidly centered above the gripper handle: a true bisected blade
                    # re-centers around x=0.5*W, whereas merging an already-intact centered blade with
                    # side background red clutter pulls comb_cx AWAY from center.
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
        blade_mask = ((labels == best_pair[0]) | (labels == best_pair[1])).astype(np.uint8) * 255
    elif cands and cands[0]["area"] >= min_blade_area:
        blade_mask = (labels == cands[0]["id"]).astype(np.uint8) * 255

    if blade_mask is not None:
        hull_mask, hull, info = _hull_info_from_mask(blade_mask)
    else:
        hull_mask, hull, info = np.zeros((h, w), dtype=np.uint8), None, {"found": False}

    # Stabilize or recover bisected/occluded blade with cached empty-blade anchor ONLY when live
    # red pixels inside the anchor mask still prove the paddle is physically present in frame.
    # Also rejects false merge bloat (>1.15x anchor) or sideways drift (<85% inside anchor).
    if anchor is not None and anchor.hull_mask.shape == (h, w):
        anc_red_px = int(np.sum((raw_red > 0) & (anchor.hull_mask > 0)))
        anc_red_ratio = float(anc_red_px) / max(1, int(anchor.mask_px))
        if anc_red_ratio >= 0.30 and anc_red_px >= 6000.0 * scale:
            anc_area = float(anchor.info["area_px"])
            live_area = float(info.get("area_px", 0.0))
            live_hull_px = int(np.sum(hull_mask > 0)) if info["found"] else 0
            live_in_anc = (
                float(np.sum((hull_mask > 0) & (anchor.hull_mask > 0))) / max(1, live_hull_px)
                if live_hull_px > 0
                else 0.0
            )
            if (
                (not info["found"])
                or (live_area < 0.88 * anc_area)
                or (live_area > 1.12 * anc_area)
                or (live_in_anc < 0.85)
            ):
                return anchor.hull_mask.copy(), anchor.hull.copy(), dict(anchor.info)

    return hull_mask, hull, info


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
    mask_px = int(np.sum(hull_mask > 0))
    if mask_px < int(14000.0 * scale):
        return None
    return BladeAnchor(hull_mask=hull_mask, hull=hull, info=dict(binfo), mask_px=mask_px)


def detect_white_ball_on_blade(
    bgr: np.ndarray,
    *,
    anchor: BladeAnchor | None = None,
) -> DetectionResult:
    """Detect red rubber blade + 40 mm white ball inside it with strict red-collar glare rejection."""
    h, w = bgr.shape[:2]
    scale = (h * w) / (480.0 * 640.0)
    hull_mask, _, binfo = segment_red_rubber(bgr, anchor=anchor)
    if not binfo["found"]:
        return DetectionResult(False, (0.0, 0.0), (1.0, 1.0), 0.0, 0.0, False, False, (0.0, 0.0), 0.0, (0.0, 0.0), 0.0)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    raw_red = _red_mask_from_hsv(hsv)

    # Two-stage seed-and-unclipped-component ROI:
    # A 40 mm ball sits +20 mm above the red rubber; at ~28 deg oblique wrist view, a ball on the far half
    # protrudes UPWARD (-y), and a ball on the left/right side rim (|u| = 60..75 mm) protrudes LATERALLY
    # (+-15..34 px) outside the red silhouette. Clipping directly by a tight ROI slices side-rim balls into
    # thin crescents that fail shape/red-ring checks, whereas naive wide lateral dilation would absorb
    # nearby white storage baskets in real cluttered desk backgrounds!
    # Solution:
    #   1) `seed_roi`: red hull shifted upward (+64 px) + narrow +-10 px lateral touch band.
    #   2) `search_roi`: red hull shifted upward (+68 px) + +-34 px lateral padding (clamped above y_bot+10).
    #   3) Extract unclipped white contours inside `search_roi` and keep ONLY blobs intersecting `seed_roi`
    #      plus verified red-rubber landing contact directly beneath them.
    lin_s = np.sqrt(scale)
    ys_h, xs_h = np.where(hull_mask > 0)
    y_bot = int(ys_h.max())
    x_left, x_right = int(xs_h.min()), int(xs_h.max())
    blade_span_x = max(1.0, float(x_right - x_left))

    seed_roi = hull_mask.copy()
    up_ext_seed = int(round(64 * lin_s))
    for shift in range(4, up_ext_seed + 1, 4):
        seed_roi[:-shift, :] = cv2.bitwise_or(seed_roi[:-shift, :], hull_mask[shift:, :])

    search_roi = hull_mask.copy()
    up_ext_search = int(round(68 * lin_s))
    for shift in range(4, up_ext_search + 1, 4):
        search_roi[:-shift, :] = cv2.bitwise_or(search_roi[:-shift, :], hull_mask[shift:, :])
    k_search_lat = max(9, int(round(61 * lin_s)) | 1)  # ~+-30 px unclipped side-hemisphere room
    search_roi = cv2.dilate(search_roi, np.ones((1, k_search_lat), dtype=np.uint8))
    y_floor = min(h, y_bot + max(6, int(round(12 * lin_s))))
    seed_roi[y_floor:, :] = 0
    search_roi[y_floor:, :] = 0

    # True white ping-pong ball: bright (V >= 175) and truly achromatic low saturation (S <= 62)
    white = cv2.inRange(hsv, np.array([0, 0, 175], np.uint8), np.array([180, 62, 255], np.uint8))
    cand = cv2.bitwise_and(white, search_roi)
    k_m = max(3, int(round(5 * lin_s)) | 1)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_m, k_m)))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_m, k_m)))

    min_area = 900.0 * scale
    max_area = 18000.0 * scale
    cnts, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_score = 0.0
    best_ball = None
    cx_b, cy_b = binfo["center"]
    rx_b, ry_b = binfo["axes"]
    k_ring = max(9, int(round(37 * lin_s)) | 1)
    k_inner = max(3, int(round(7 * lin_s)) | 1)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ring, k_ring))
    inner_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_inner, k_inner))

    for cnt in cnts:
        area = float(cv2.contourArea(cnt))
        x, y, bw, bh = cv2.boundingRect(cnt)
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
            # A real 40 mm ball clipped at the top edge is a wide horizontal cap (>= 28 px wide),
            # rejecting tiny r~9 px ceiling specular spots along y=0.
            if bw < 28.0 * lin_s or bh < 7.0 * lin_s or circularity < 0.30 or aspect > 4.6 or fill < 0.50:
                continue
        else:
            if circularity < 0.52 or aspect > 1.70 or fill < 0.52:
                continue
        m = cv2.moments(cnt)
        if m["m00"] <= 1e-6:
            continue
        bx = float(m["m10"] / m["m00"])
        by = float(m["m01"] / m["m00"])
        # Horizontal center must lie inside the red-rubber span (rejects white baskets/desk objects outside rim)
        if bx < x_left or bx > x_right:
            continue
        if by > y_bot + 10.0 * lin_s:
            continue

        c_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(c_mask, [cnt], -1, 255, thickness=cv2.FILLED)
        c_px = max(1, int(np.sum(c_mask > 0)))
        seed_overlap_px = int(np.sum((c_mask > 0) & (seed_roi > 0)))
        seed_overlap_ratio = float(seed_overlap_px) / float(c_px)
        # Reject detached background white baskets / desk clutter whose majority sits outside the red blade corridor
        if seed_overlap_ratio < 0.40:
            continue

        mean_s = float(hsv[:, :, 1][c_mask > 0].mean())
        mean_v = float(hsv[:, :, 2][c_mask > 0].mean())
        # Reject tan wood, human skin, and dim glare spots
        if mean_s > (34.0 if top_touch else 46.0) or mean_v < (205.0 if top_touch else 195.0):
            continue

        # Multi-zone red-contact verification:
        # 1) Annular collar (bridges the ~6-10 px under-ball self-shadow) -> catches center & bottom-border balls
        # 2) Lower-arc collar (y >= by) -> catches balls near top/side edges
        # 3) Direct-below contact strip (y in [y+bh+2 .. y+bh+48]) -> catches far-rim & side-rim balls above red edge
        ring = cv2.subtract(cv2.dilate(c_mask, ring_kernel), cv2.dilate(c_mask, inner_kernel))
        ring_px = int(np.sum(ring > 0))
        red_ring_ratio = float(np.sum((ring > 0) & (raw_red > 0))) / max(1, ring_px)
        lower_ring = ring.copy()
        lower_ring[: int(round(by)), :] = 0
        lower_px = int(np.sum(lower_ring > 0))
        lower_red_ratio = float(np.sum((lower_ring > 0) & (raw_red > 0))) / max(1, lower_px)

        y_strip0 = min(h - 1, y + bh + max(1, int(round(2 * lin_s))))
        y_strip1 = min(h, y + bh + max(18, int(round(48 * lin_s))))
        x_strip0 = max(0, x + int(round(0.15 * bw)))
        x_strip1 = min(w, x + bw - int(round(0.15 * bw)))
        strip = raw_red[y_strip0:y_strip1, x_strip0:x_strip1]
        below_red_ratio = float(np.mean(strip > 0)) if strip.size > 0 else 0.0

        # For side-rim balls whose outer hemisphere extends past x_left/x_right, measure the inner-half below strip
        near_side_rim = (bx < x_left + 0.12 * blade_span_x) or (bx > x_right - 0.12 * blade_span_x)
        if near_side_rim:
            if bx < cx_b:
                xs_in0 = max(0, x + int(round(0.45 * bw)))
                xs_in1 = min(w, x + bw)
            else:
                xs_in0 = max(0, x)
                xs_in1 = min(w, x + int(round(0.55 * bw)))
            inner_strip = raw_red[y_strip0:y_strip1, xs_in0:xs_in1]
            inner_below_red = float(np.mean(inner_strip > 0)) if inner_strip.size > 0 else 0.0
            below_red_eff = max(below_red_ratio, inner_below_red)
        else:
            below_red_eff = below_red_ratio

        # Require the ball's lower landing footprint to connect to the red-rubber hull
        r_est = float(np.sqrt(area / np.pi))
        cy_contact = min(h - 1, int(round(y + bh + 6 * lin_s)))
        cx_contact = int(np.clip(round(bx), 0, w - 1))
        pad = max(6, int(round(18 * lin_s)))
        contact_on_hull = bool(
            np.any(hull_mask[max(0, cy_contact - pad) : min(h, cy_contact + pad + 1), max(0, cx_contact - pad) : min(w, cx_contact + pad + 1)] > 0)
            or np.any(hull_mask[max(0, int(round(by)) - pad) : min(h, int(round(by)) + pad + 1), max(0, cx_contact - pad) : min(w, cx_contact + pad + 1)] > 0)
        )
        if not contact_on_hull:
            continue
        if top_touch:
            # Tiny top-clipped slivers (< 405 px) must have strong solid red support directly below (rejects ceiling glare);
            # note far-rim balls sit +20 mm above the red edge creating a 12-25 px perspective gap, so check below_red_eff (48 px strip)!
            min_below_top = 0.50 if area < 0.45 * min_area else 0.24
            if below_red_eff < min_below_top:
                continue
        elif near_side_rim:
            # Side-rim balls protrude laterally over cluttered backgrounds -> require clean sphere + solid inner red below
            clean_side_sphere = (
                circularity >= 0.62
                and fill >= 0.58
                and below_red_eff >= 0.45
            )
            if (not clean_side_sphere) and (max(red_ring_ratio, lower_red_ratio) < 0.28):
                continue
        else:
            clean_far_sphere = (circularity >= 0.65 and fill >= 0.62 and below_red_eff >= 0.45)
            if (not clean_far_sphere) and (max(red_ring_ratio, lower_red_ratio) < 0.22 or (red_ring_ratio < 0.14 and below_red_eff < 0.30)):
                continue

        red_support = max(red_ring_ratio, lower_red_ratio, below_red_eff)
        score = circularity * fill * red_support * (1.0 - mean_s / 100.0)
        if score > best_score:
            best_score = score
            radius = r_est
            best_ball = (bx, by, radius, score)

    if best_ball is None:
        return DetectionResult(
            True,
            binfo["center"],
            binfo["axes"],
            binfo["angle_deg"],
            binfo["area_px"],
            binfo["top_clipped"],
            False,
            (0.0, 0.0),
            0.0,
            (0.0, 0.0),
            0.0,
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
        binfo["top_clipped"],
        True,
        (bx, by),
        br,
        (float(u_norm), float(v_norm)),
        float(score),
    )


def draw_detection_overlay(
    bgr: np.ndarray,
    res: DetectionResult,
    label: str = "",
    banner_above: bool = False,
    *,
    anchor: BladeAnchor | None = None,
) -> np.ndarray:
    """Render crisp red-rubber hull contour, crosshair, and detected white ball on a copy of bgr.

    When `banner_above=True`, stacks the 26 px HUD banner above the frame so top-edge balls
    (y in 0..26) are never visually occluded.
    """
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
        # Place caption below ball when ball touches top edge so text never clips or obscures ball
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
