"""VisionNet V3 (2-frame CoordConv + 2D Spatial-Softmax CNN) + 5-Layer Cluttered Background Data Pipeline.

Solves the real-world cluttered-desk failure mode where pure HSV white thresholding merges a 40 mm
white ping-pong ball with bright white storage baskets / white desk glare / stray desk balls behind
the CN-2 red paddle, and simultaneously refits Track A (`poly2_mapper_v3.json`) and Track B
(`estimator_v3.pt`) across the full 0-76 mm CN-2 blade contour (including lower rounded shoulders).

Architecture:
  - Input: `[B, 8, 120, 160]` = `[curr_rgb (3), prev_rgb (3), x_coord (1), y_coord (1)]` in `[0, 1]` / `[-1, 1]`
  - Backbone: Lightweight Depthwise-Separable ConvNet (~170k params, < 2.5 ms single-frame CPU)
  - Spatial Head: 2D Spatial-Softmax over 16 learned feature maps (32-D exact sub-pixel keypoints)
    fused with Global Average Pooling (96-D) -> MLP -> `(u_norm, w_norm, ball_logit, blade_logit, blade_cx, blade_cy)`
  - Visibility ground truth during SIM EGL collection uses MuJoCo's exact pixel-level segmentation
    mask (`ball_px >= 45` => visible, `ball_px == 0` => not visible), eliminating heuristic label noise.
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "real2sim") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "real2sim"))

from rl_v2.env_cn2 import (
    BLADE_RADIUS_M,
    CN2DirectGraspEnv,
    cn2_blade_half_u_mm,
    point_on_cn2_blade_mm,
)
from rl_v2.estimator_v2 import (
    EstimatorV2,
    Poly2Mapper,
    _poly2_design,
    extract_vis_feature,
)
from rl_v2.visual_backgrounds import (
    SIM_BACKGROUND_IDS,
    apply_background_preset,
    apply_uvc_optical_dr,
    composite_real_background,
    get_foreground_geom_ids,
)
from vision_white_ball import detect_white_ball_on_blade

IMG_H_V3 = 120
IMG_W_V3 = 160


# ---------------------------------------------------------------------------
# Lightweight 2-Frame CoordConv + 2D Spatial-Softmax Architecture
# ---------------------------------------------------------------------------

class _DWConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.use_res = (stride == 1 and in_ch == out_ch)
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.dw(x)))
        h = self.bn2(self.pw(h))
        if self.use_res:
            h = h + x
        return self.act(h)


class SpatialSoftmax2D(nn.Module):
    """Differentiable 2D spatial expectation pooling: [B, K, H, W] -> [B, 2*K] in [-1, 1]."""

    def __init__(self, height: int = 15, width: int = 20):
        super().__init__()
        xs = torch.linspace(-1.0, 1.0, width)
        ys = torch.linspace(-1.0, 1.0, height)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("grid_x", grid_x.reshape(1, 1, height * width), persistent=False)
        self.register_buffer("grid_y", grid_y.reshape(1, 1, height * width), persistent=False)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, k, h, w = feat.shape
        if self.grid_x.shape[-1] != h * w:
            xs = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype)
            ys = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            grid_x = gx.reshape(1, 1, h * w)
            grid_y = gy.reshape(1, 1, h * w)
        else:
            grid_x = self.grid_x.to(dtype=feat.dtype)
            grid_y = self.grid_y.to(dtype=feat.dtype)
        probs = F.softmax(feat.reshape(b, k, h * w), dim=-1)
        ex = (probs * grid_x).sum(dim=-1)
        ey = (probs * grid_y).sum(dim=-1)
        return torch.cat([ex, ey], dim=-1)


class VisionNetV3(nn.Module):
    """2-frame CoordConv + 2D Spatial-Softmax ball & blade localizer (< 2.5 ms CPU)."""

    def __init__(self, in_h: int = IMG_H_V3, in_w: int = IMG_W_V3, n_kp: int = 16):
        super().__init__()
        self.in_h = int(in_h)
        self.in_w = int(in_w)
        self.n_kp = int(n_kp)
        # Precomputed CoordConv channels in [-1, 1]
        xs = torch.linspace(-1.0, 1.0, self.in_w)
        ys = torch.linspace(-1.0, 1.0, self.in_h)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([gx, gy], dim=0).unsqueeze(0), persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(8, 24, kernel_size=3, stride=2, padding=1, bias=False),  # 60x80
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _DWConvBlock(24, 32, stride=1),
            _DWConvBlock(32, 48, stride=2),  # 30x40
            _DWConvBlock(48, 48, stride=1),
            _DWConvBlock(48, 64, stride=1),
            _DWConvBlock(64, 96, stride=2),  # 15x20
            _DWConvBlock(96, 96, stride=1),
            _DWConvBlock(96, 96, stride=1),
        )
        self.kp_proj = nn.Conv2d(96, self.n_kp, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax2D(self.in_h // 8, self.in_w // 8)
        self.head = nn.Sequential(
            nn.Linear(96 + 2 * self.n_kp, 96),
            nn.SiLU(inplace=True),
            nn.Linear(96, 6),  # [u_norm, w_norm, ball_logit, blade_logit, blade_cx, blade_cy]
        )

    def forward(self, x_6ch: torch.Tensor) -> torch.Tensor:
        """x_6ch: [B, 6, H, W] float32 in [0, 1] -> [B, 6] raw outputs."""
        b = x_6ch.shape[0]
        coords = self.coord_grid.expand(b, -1, -1, -1).to(dtype=x_6ch.dtype)
        x = torch.cat([x_6ch, coords], dim=1)
        f = self.blocks(self.stem(x))
        kp = self.spatial_softmax(self.kp_proj(f))
        gap = f.mean(dim=(2, 3))
        return self.head(torch.cat([gap, kp], dim=-1))


@dataclass
class VisionV3Prediction:
    blade_found: bool
    ball_found: bool
    uv_norm: np.ndarray  # shape (2,), normalized by BLADE_RADIUS_M
    p_ball: float
    p_blade: float
    blade_center_norm: tuple[float, float]


def load_vision_net_v3(
    ckpt_path: Path,
    device: str = "cpu",
) -> tuple[VisionNetV3, dict[str, Any]]:
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    in_h = int(ck.get("in_h", IMG_H_V3))
    in_w = int(ck.get("in_w", IMG_W_V3))
    n_kp = int(ck.get("n_kp", 16))
    model = VisionNetV3(in_h=in_h, in_w=in_w, n_kp=n_kp).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


class VisionNetV3Runner:
    """Real-time stateful 2-frame inference runner for VisionNetV3 (CPU < 2.5 ms/frame)."""

    def __init__(
        self,
        model: VisionNetV3,
        *,
        ball_thresh: float = 0.65,
        blade_thresh: float = 0.50,
        device: str = "cpu",
    ):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.in_h = int(model.in_h)
        self.in_w = int(model.in_w)
        self.ball_thresh = float(ball_thresh)
        self.blade_thresh = float(blade_thresh)
        self._prev_rgb: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_rgb = None

    def _prep_rgb(self, img_rgb_or_bgr: np.ndarray, *, is_bgr: bool = True) -> np.ndarray:
        if is_bgr:
            rgb = cv2.cvtColor(img_rgb_or_bgr, cv2.COLOR_BGR2RGB)
        else:
            rgb = img_rgb_or_bgr
        if rgb.shape[0] != self.in_h or rgb.shape[1] != self.in_w:
            rgb = cv2.resize(rgb, (self.in_w, self.in_h), interpolation=cv2.INTER_AREA)
        return rgb

    @torch.inference_mode()
    def predict(self, img: np.ndarray, *, is_bgr: bool = True) -> VisionV3Prediction:
        cur = self._prep_rgb(img, is_bgr=is_bgr)
        prev = cur if self._prev_rgb is None else self._prev_rgb
        self._prev_rgb = cur

        # [6, H, W] float32 in [0, 1]
        arr = np.concatenate([cur, prev], axis=2).transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
        x = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        out = self.model(x)[0].detach().cpu().numpy()
        u_norm = float(np.clip(out[0], -1.35, 1.35))
        w_norm = float(np.clip(out[1], -1.35, 1.35))
        p_ball = float(1.0 / (1.0 + math.exp(-float(np.clip(out[2], -20.0, 20.0)))))
        p_blade = float(1.0 / (1.0 + math.exp(-float(np.clip(out[3], -20.0, 20.0)))))
        blade_ok = p_blade >= self.blade_thresh
        ball_ok = blade_ok and (p_ball >= self.ball_thresh)
        uv = np.array([u_norm, w_norm], dtype=np.float64) if ball_ok else np.zeros(2, dtype=np.float64)
        return VisionV3Prediction(
            blade_found=blade_ok,
            ball_found=ball_ok,
            uv_norm=uv,
            p_ball=p_ball,
            p_blade=p_blade,
            blade_center_norm=(float(out[4]), float(out[5])),
        )


# ---------------------------------------------------------------------------
# 5-Layer Cluttered Background EGL Dataset Collector + Mandatory Audit Gate
# ---------------------------------------------------------------------------

def _load_real_images(folder: Path | None) -> list[np.ndarray]:
    if folder is None or not folder.is_dir():
        return []
    out: list[np.ndarray] = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        for p in sorted(folder.glob(ext)):
            bgr = cv2.imread(str(p))
            if bgr is not None and bgr.shape[0] >= 64 and bgr.shape[1] >= 64:
                out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return out


def _sample_cn2_point_mm(rng: np.random.Generator, zone: str) -> tuple[float, float]:
    """Sample a physical (u_mm, w_mm) point on the true CN-2 red-rubber blade."""
    if zone == "center":
        r = float(math.sqrt(rng.uniform(0.0, 1.0)) * 38.0)
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        return r * math.cos(ang), r * math.sin(ang)
    if zone == "edge":
        # Heavy emphasis on outer rim [38..74 mm] including lower rounded shoulders!
        for _ in range(40):
            w_mm = float(rng.uniform(-70.5, 69.0))
            hu = cn2_blade_half_u_mm(w_mm, margin_mm=-0.5)
            if hu <= 4.0:
                continue
            u_mm = float(rng.uniform(-hu, hu))
            if math.hypot(u_mm, w_mm) >= 38.0 or abs(u_mm) >= hu - 16.0 or w_mm <= -48.0 or w_mm >= 46.0:
                return u_mm, w_mm
        return float(rng.choice([-66.0, 66.0])), float(rng.uniform(-45.0, 25.0))
    # "drop": full-blade landing zone [0..64 mm]
    for _ in range(30):
        w_mm = float(rng.uniform(-62.0, 60.0))
        hu = cn2_blade_half_u_mm(w_mm, margin_mm=-6.0)
        if hu <= 4.0:
            continue
        u_mm = float(rng.uniform(-hu, hu))
        if math.hypot(u_mm, w_mm) <= 66.0:
            return u_mm, w_mm
    return 0.0, 0.0


def collect_v3_vision_dataset(
    out_dir: Path,
    *,
    n_frames: int = 125_000,
    seed: int = 20261209,
    real_bg_dir: Path | None = None,
    real_neg_dir: Path | None = None,
    poly_subset_cap: int = 32_000,
    log_every: int = 10_000,
) -> dict[str, Any]:
    """Collect 5-layer cluttered-background 2-frame EGL dataset + Track A/B full-blade table + audit gate.

    Saves compact memmap arrays in `out_dir`:
      - `frames_u8.npy`: `(N, 120, 160, 3)` uint8 RGB (paired consecutively within episodes -> `2*N` with H-flip!)
      - `prev_idx.npy`: `(N,)` int32 index of previous frame (self-index on episode start or static-pair samples)
      - `labels.npy`: `(N, 7)` float32 `[u_norm, w_norm, ball_vis, blade_vis, blade_cx, blade_cy, sample_weight]`
      - `meta_bg.npy`: `(N,)` int8 background category index (for balanced audit)
      - `poly_data.npz`: full-blade Track A/B features + targets (for refitting Poly2 V3 & MLP V3)
      - `data_audit.json` + `vision_v3_data_samples.jpg`: mandatory pre-training audit gate (INC-1126/27).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    real_bg_imgs = _load_real_images(real_bg_dir)
    real_neg_imgs = _load_real_images(real_neg_dir)
    print(
        f"[VisionV3-Collect] Target={n_frames} frames | real_bg_crops={len(real_bg_imgs)} | "
        f"real_empty_negs={len(real_neg_imgs)} | out={out_dir}",
        flush=True,
    )

    env = CN2DirectGraspEnv(
        obs_mode="image",
        image_hw=(240, 320),
        domain_rand=True,
        dr_scale=1.0,
        ready_pose_rand_deg=12.0,
        light_model=False,
        seed=seed,
    )
    fg_geom_ids = get_foreground_geom_ids(env.m)
    ball_gid = int(mujoco.mj_name2id(env.m, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom"))
    rubber_gid = int(mujoco.mj_name2id(env.m, mujoco.mjtObj.mjOBJ_GEOM, "paddle_vis_rubber"))
    wrist_cam_id = int(mujoco.mj_name2id(env.m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist"))
    nom_cam_pos = env.m.cam_pos[wrist_cam_id].copy()
    nom_cam_quat = env.m.cam_quat[wrist_cam_id].copy()
    nom_cam_fovy = float(env.m.cam_fovy[wrist_cam_id])

    # Pre-allocate compact memmap files so RAM stays tiny even for 125k+ frames
    total_cap = int(n_frames) + len(real_neg_imgs) * 6
    frames_mm = np.lib.format.open_memmap(
        str(out_dir / "frames_u8.npy"), mode="w+", dtype=np.uint8, shape=(total_cap, IMG_H_V3, IMG_W_V3, 3)
    )
    prev_idx = np.zeros(total_cap, dtype=np.int32)
    labels = np.zeros((total_cap, 7), dtype=np.float32)
    meta_bg = np.zeros(total_cap, dtype=np.int8)

    # Full-blade Track A / Track B refit buffers
    poly_feats: list[np.ndarray] = []
    poly_targets: list[np.ndarray] = []
    poly_weights: list[float] = []

    bg_choices = ["real_workbench", "white_desk_glare", "warm_wood_home", "red_clutter_hard", "random_dr", "studio_clean"]
    bg_probs = np.array([0.22, 0.14, 0.10, 0.14, 0.34, 0.06], dtype=np.float64)
    bg_probs /= bg_probs.sum()

    # Dedicated renderers (RGB + segmentation) on same GL context
    if env._renderer is None:
        env._renderer = mujoco.Renderer(env.m, height=240, width=320)
    ren = env._renderer
    ren_seg = mujoco.Renderer(env.m, height=240, width=320)
    ren_seg.enable_segmentation_rendering()

    idx = 0
    ep = 0
    t0 = time.time()
    audit_tiles: list[np.ndarray] = []
    n_real_comp = 0
    n_empty_sim = 0
    n_edge = 0
    n_drop = 0
    n_center = 0
    n_skipped_ambig = 0

    try:
        while idx < n_frames:
            ep += 1
            env.reset(seed=int(rng.integers(1, 2_000_000_000)))
            # Camera mount & FOV DR (+-4 mm, +-3 deg, +-5 deg FOV)
            env.m.cam_pos[wrist_cam_id] = nom_cam_pos + rng.uniform(-0.004, 0.004, size=3)
            env.m.cam_fovy[wrist_cam_id] = float(np.clip(nom_cam_fovy + rng.uniform(-5.0, 5.0), 65.0, 82.0))
            d_ang = np.deg2rad(rng.uniform(-3.0, 3.0, size=3))
            dq = np.array([1.0, 0.5 * d_ang[0], 0.5 * d_ang[1], 0.5 * d_ang[2]], dtype=np.float64)
            dq /= np.linalg.norm(dq)
            w1, x1, y1, z1 = nom_cam_quat
            w2, x2, y2, z2 = dq
            env.m.cam_quat[wrist_cam_id] = np.array([
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ])

            # Pick background preset & whether to apply Layer-3 real-photo segmentation compositing
            bg_i = int(rng.choice(len(bg_choices), p=bg_probs))
            bg_name = bg_choices[bg_i]
            apply_background_preset(
                env.m,
                bg_name,
                renderers=(ren,),
                rng=rng,
                include_hand_prob=(0.24 if bg_name != "studio_clean" else 0.0),
            )
            use_real_comp = bool(real_bg_imgs and rng.random() < 0.35)
            # Pick episode sampling zone (22% empty hard neg, 27% center, 35% edge/shoulder, 16% drop/bounce)
            u_zone = float(rng.random())
            if u_zone < 0.22:
                zone = "empty"
            elif u_zone < 0.49:
                zone = "center"
            elif u_zone < 0.84:
                zone = "edge"
            else:
                zone = "drop"

            ep_len = int(rng.integers(12, 26))
            ep_start_idx = idx
            c, n_ax, u_ax, w_ax = env.blade_frame()
            if zone == "empty":
                env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = np.array([1.6, -1.6, 0.021])
                env.d.qvel[env.ball_vadr : env.ball_vadr + 6] = 0.0
                mujoco.mj_forward(env.m, env.d)
            else:
                u0_mm, w0_mm = _sample_cn2_point_mm(rng, zone)
                h0_m = float(rng.uniform(0.012, 0.115)) if zone == "drop" else float(rng.uniform(0.001, 0.006))
                pos = c + n_ax * (0.020 + h0_m) + u_ax * (u0_mm * 1e-3) + w_ax * (w0_mm * 1e-3)
                env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = pos
                env.d.qpos[env.ball_qadr + 3 : env.ball_qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
                spd = float(rng.uniform(0.0, 0.16)) if zone == "edge" else float(rng.uniform(0.0, 0.10))
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                env.d.qvel[env.ball_vadr : env.ball_vadr + 3] = spd * (math.cos(ang) * u_ax + math.sin(ang) * w_ax)
                env.d.qvel[env.ball_vadr + 3 : env.ball_vadr + 6] = 0.0
                mujoco.mj_forward(env.m, env.d)

            # Mild smooth arm motion during episode so prev->curr frame pairs carry realistic camera motion
            q_drift_vel = rng.uniform(-0.18, 0.18, size=5)
            for step_k in range(ep_len):
                if idx >= n_frames:
                    break
                if step_k > 0:
                    # Step physics smoothly
                    a = np.clip(q_drift_vel + rng.normal(0.0, 0.08, size=5), -0.45, 0.45)
                    env._q_target = np.clip(
                        env._q_target + a * 0.025,
                        env.m.actuator_ctrlrange[env.act_ids, 0],
                        env.m.actuator_ctrlrange[env.act_ids, 1],
                    )
                    env.d.ctrl[env.act_ids] = env._q_target
                    for _ in range(env.n_substeps):
                        mujoco.mj_step(env.m, env.d)
                    if zone == "empty":
                        env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = np.array([1.6, -1.6, 0.021])
                        env.d.qvel[env.ball_vadr : env.ball_vadr + 6] = 0.0
                        mujoco.mj_forward(env.m, env.d)

                # Render RGB + exact pixel-level segmentation mask
                ren.update_scene(env.d, camera="wrist")
                rgb = ren.render().copy()
                ren_seg.update_scene(env.d, camera="wrist")
                seg = ren_seg.render().copy()

                geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
                is_geom = seg[..., 1] == geom_type
                rubber_mask = is_geom & (seg[..., 0] == rubber_gid)
                ball_mask = is_geom & (seg[..., 0] == ball_gid)
                rubber_px = int(np.sum(rubber_mask))
                ball_px = int(np.sum(ball_mask))

                # Ground-truth visibility strictly from exact rendered pixels
                blade_vis = 1.0 if rubber_px >= 900 else 0.0
                u_m, w_m, h_m, _ = env.ball_in_blade()
                u_mm, w_mm = u_m * 1000.0, w_m * 1000.0
                on_blade_gt = point_on_cn2_blade_mm(u_mm, w_mm, margin_mm=12.0) and (h_m >= -0.006) and (h_m <= 0.160)

                if zone == "empty":
                    ball_vis = 0.0
                elif ball_px >= 45 and on_blade_gt and blade_vis > 0.5:
                    ball_vis = 1.0
                elif ball_px == 0:
                    ball_vis = 0.0
                else:
                    # Ambiguous tiny sliver (<45 px) or ball falling off past blade rim -> skip cleanly
                    n_skipped_ambig += 1
                    continue

                # Layer 3: Segmentation foreground compositing onto sanitized real desk photo (35%)
                if use_real_comp:
                    rgb = composite_real_background(rgb, seg, fg_geom_ids, real_bg_imgs, rng)
                    n_real_comp += 1

                # Track A / Track B full-blade sample collection (on clean/light-DR before heavy optical blur)
                if (
                    ball_vis > 0.5
                    and len(poly_feats) < poly_subset_cap
                    and (bg_name in ("studio_clean", "warm_wood_home", "real_workbench") or rng.random() < 0.25)
                ):
                    bgr_full = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    det_a = detect_white_ball_on_blade(bgr_full)
                    if det_a.blade_found and det_a.ball_found:
                        poly_feats.append(extract_vis_feature(det_a))
                        poly_targets.append(np.array([u_m / BLADE_RADIUS_M, w_m / BLADE_RADIUS_M], dtype=np.float32))
                        r_mm = math.hypot(u_mm, w_mm)
                        poly_weights.append(1.8 if r_mm >= 42.0 else 1.0)

                # Layer 4: Mild collection-time UVC DR (training adds further live per-epoch optical DR!)
                if rng.random() < 0.55:
                    rgb = apply_uvc_optical_dr(rgb, rng, strength=float(rng.uniform(0.35, 0.85)))

                # Blade center normalized to [-1, 1] from exact segmentation mask
                if rubber_px > 0:
                    ys_r, xs_r = np.where(rubber_mask)
                    bcx = float(xs_r.mean()) / 160.0 - 1.0  # 320 px -> [-1, 1]
                    bcy = float(ys_r.mean()) / 120.0 - 1.0  # 240 px -> [-1, 1]
                else:
                    bcx, bcy = 0.0, 0.0

                rgb_small = cv2.resize(rgb, (IMG_W_V3, IMG_H_V3), interpolation=cv2.INTER_AREA)
                frames_mm[idx] = rgb_small
                # 20% static-pair probability (prev == curr) so static settled balls & first-frame starts work cleanly!
                if idx == ep_start_idx or rng.random() < 0.20:
                    prev_idx[idx] = idx
                else:
                    prev_idx[idx] = idx - 1

                r_mm = math.hypot(u_mm, w_mm)
                if ball_vis > 0.5:
                    u_norm = float(np.clip(u_m / BLADE_RADIUS_M, -1.30, 1.30))
                    w_norm = float(np.clip(w_m / BLADE_RADIUS_M, -1.30, 1.30))
                    wt = 1.8 if (r_mm >= 42.0 or h_m >= 0.015) else 1.0
                    if zone == "edge" or r_mm >= 42.0:
                        n_edge += 1
                    elif zone == "drop":
                        n_drop += 1
                    else:
                        n_center += 1
                else:
                    u_norm, w_norm = 0.0, 0.0
                    wt = 1.8 if bg_name in ("real_workbench", "white_desk_glare", "red_clutter_hard") else 1.2
                    n_empty_sim += 1

                labels[idx] = np.array([u_norm, w_norm, ball_vis, blade_vis, bcx, bcy, wt], dtype=np.float32)
                meta_bg[idx] = int(6 if use_real_comp else bg_i)

                if len(audit_tiles) < 16 and idx % max(1, n_frames // 20) == 0:
                    tile = cv2.resize(cv2.cvtColor(rgb_small, cv2.COLOR_RGB2BGR), (240, 180))
                    tag = f"{'REALBG' if use_real_comp else bg_name[:8]} v={int(ball_vis)} ({u_mm:+.0f},{w_mm:+.0f})"
                    cv2.putText(tile, tag, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 0) if ball_vis > 0.5 else (0, 180, 255), 1)
                    audit_tiles.append(tile)

                idx += 1
                if idx % log_every == 0:
                    fps = idx / max(1e-3, time.time() - t0)
                    print(
                        f"  [VisionV3-Collect] {idx}/{n_frames} ({fps:.1f} fps) | pos={n_center+n_edge+n_drop} "
                        f"empty={n_empty_sim} edge={n_edge} drop={n_drop} real_comp={n_real_comp} poly={len(poly_feats)}",
                        flush=True,
                    )

        # Append real empty-blade hard negatives (from non-held-out training time windows + desk crops)
        n_real_neg_added = 0
        for neg_rgb in real_neg_imgs:
            for rep_k in range(6):
                if idx >= total_cap:
                    break
                aug = apply_uvc_optical_dr(neg_rgb, rng, strength=0.45) if rep_k > 0 else neg_rgb
                # Detect if blade is actually present in the real negative frame
                det_neg = detect_white_ball_on_blade(cv2.cvtColor(neg_rgb, cv2.COLOR_RGB2BGR))
                b_vis = 1.0 if det_neg.blade_found else 0.0
                bcx = (det_neg.blade_center_px[0] / max(1.0, neg_rgb.shape[1] * 0.5) - 1.0) if det_neg.blade_found else 0.0
                bcy = (det_neg.blade_center_px[1] / max(1.0, neg_rgb.shape[0] * 0.5) - 1.0) if det_neg.blade_found else 0.0
                frames_mm[idx] = cv2.resize(aug, (IMG_W_V3, IMG_H_V3), interpolation=cv2.INTER_AREA)
                prev_idx[idx] = idx if rep_k == 0 else idx - 1
                # Heavy 3.0x weight on real empty-blade negatives -> crushes real-world empty-blade FP!
                labels[idx] = np.array([0.0, 0.0, 0.0, b_vis, bcx, bcy, 3.0], dtype=np.float32)
                meta_bg[idx] = 7
                idx += 1
                n_real_neg_added += 1

    finally:
        ren_seg.close()
        env.close()

    # Flush memmap & save compact metadata arrays sliced to exact `idx`
    frames_mm.flush()
    del frames_mm
    np.save(str(out_dir / "prev_idx.npy"), prev_idx[:idx])
    np.save(str(out_dir / "labels.npy"), labels[:idx])
    np.save(str(out_dir / "meta_bg.npy"), meta_bg[:idx])
    if poly_feats:
        np.savez_compressed(
            str(out_dir / "poly_data.npz"),
            X=np.stack(poly_feats, axis=0).astype(np.float32),
            Y=np.stack(poly_targets, axis=0).astype(np.float32),
            W=np.asarray(poly_weights, dtype=np.float32),
        )

    # Mandatory pre-training data audit (INC-1126/27: zero silent collapse!)
    lbl = labels[:idx]
    bg_arr = meta_bg[:idx]
    pos_mask = lbl[:, 2] > 0.5
    u_pos = lbl[pos_mask, 0] * BLADE_RADIUS_M * 1000.0
    w_pos = lbl[pos_mask, 1] * BLADE_RADIUS_M * 1000.0
    r_pos = np.hypot(u_pos, w_pos)
    q1 = int(np.sum((u_pos >= 0) & (w_pos >= 0)))
    q2 = int(np.sum((u_pos < 0) & (w_pos >= 0)))
    q3 = int(np.sum((u_pos < 0) & (w_pos < 0)))
    q4 = int(np.sum((u_pos >= 0) & (w_pos < 0)))
    lower_shoulder_n = int(np.sum((w_pos <= -35.0) & (np.abs(u_pos) >= 38.0)))
    outer_rim_frac = float(np.mean(r_pos >= 42.0)) if len(r_pos) else 0.0
    bg_hist = {str(k): int(np.sum(bg_arr == k)) for k in range(8)}
    has_nan = bool(not np.all(np.isfinite(lbl)))

    audit = {
        "n_total": int(idx),
        "n_sim_collected": int(idx - n_real_neg_added),
        "n_real_neg_added": int(n_real_neg_added),
        "n_positive": int(np.sum(pos_mask)),
        "n_negative": int(np.sum(~pos_mask)),
        "pos_fraction": round(float(np.mean(pos_mask)), 4),
        "outer_rim_r42_fraction": round(outer_rim_frac, 4),
        "lower_shoulder_samples": lower_shoulder_n,
        "quadrant_counts_q1_q4": [q1, q2, q3, q4],
        "r_mm_p50": round(float(np.percentile(r_pos, 50)), 2) if len(r_pos) else 0.0,
        "r_mm_p90": round(float(np.percentile(r_pos, 90)), 2) if len(r_pos) else 0.0,
        "r_mm_max": round(float(np.max(r_pos)), 2) if len(r_pos) else 0.0,
        "bg_category_counts": bg_hist,
        "poly_samples": int(len(poly_feats)),
        "n_skipped_ambig": int(n_skipped_ambig),
        "has_nan_or_inf": has_nan,
        "elapsed_s": round(time.time() - t0, 1),
    }
    audit_pass = (
        (not has_nan)
        and audit["n_positive"] >= max(20, int(0.40 * n_frames))
        and audit["n_negative"] >= max(10, int(0.12 * n_frames))
        and outer_rim_frac >= 0.25
        and min(q1, q2, q3, q4) >= max(3, int(0.05 * audit["n_positive"]))
        and len([v for v in bg_hist.values() if v > 0]) >= 4
    )
    audit["audit_pass"] = bool(audit_pass)
    (out_dir / "data_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    if len(audit_tiles) >= 4:
        while len(audit_tiles) < 16:
            audit_tiles.append(np.zeros_like(audit_tiles[0]))
        rows = [np.hstack(audit_tiles[r * 4 : (r + 1) * 4]) for r in range(4)]
        cv2.imwrite(str(out_dir / "vision_v3_data_samples.jpg"), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    print(f"[VisionV3-Audit] PASS={audit_pass} | {json.dumps(audit)}", flush=True)
    if not audit_pass:
        raise RuntimeError(f"VisionV3 data audit FAILED (INC-1126/27 anti-collapse gate): {audit}")
    return audit


# ---------------------------------------------------------------------------
# Training: VisionNet V3 + Refitted Poly2 V3 & EstimatorV2 (MLP V3)
# ---------------------------------------------------------------------------

class _VisionV3Dataset(torch.utils.data.Dataset):
    def __init__(
        self,
        frames_path: Path,
        prev_idx: np.ndarray,
        labels: np.ndarray,
        indices: np.ndarray,
        *,
        augment: bool = True,
        seed: int = 0,
    ):
        self.frames_path = str(frames_path)
        self._frames = None
        self.prev_idx = prev_idx
        self.labels = labels
        self.indices = indices
        self.augment = bool(augment)
        self.base_seed = int(seed)

    def _get_frames(self) -> np.ndarray:
        if self._frames is None:
            self._frames = np.load(self.frames_path, mmap_mode="r")
        return self._frames

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        idx = int(self.indices[i])
        pidx = int(self.prev_idx[idx])
        frames = self._get_frames()
        cur = np.array(frames[idx], dtype=np.uint8, copy=True)
        prev = np.array(frames[pidx], dtype=np.uint8, copy=True)
        lbl = self.labels[idx].copy()

        if self.augment:
            rng = np.random.default_rng((self.base_seed + i * 1315423911 + np.random.randint(0, 1_000_000)) & 0x7FFFFFFF)
            # Exact physical horizontal flip symmetry: mirrors wrist X -> flips lateral u & blade_cx!
            if rng.random() < 0.5:
                cur = cur[:, ::-1, :].copy()
                prev = prev[:, ::-1, :].copy()
                lbl[0] = -lbl[0]
                lbl[4] = -lbl[4]
            # Correlated brightness/WB/glare jitter shared across the 2-frame pair
            if rng.random() < 0.70:
                gain = float(rng.uniform(0.80, 1.22))
                bias = float(rng.uniform(-15.0, 15.0))
                wb = rng.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
                cur = np.clip(cur.astype(np.float32) * wb * gain + bias, 0, 255).astype(np.uint8)
                prev = np.clip(prev.astype(np.float32) * wb * gain + bias, 0, 255).astype(np.uint8)
            if rng.random() < 0.25:
                cur = apply_uvc_optical_dr(cur, rng, strength=0.55)
            # 10% static pair injection (prev = cur)
            if rng.random() < 0.10:
                prev = cur.copy()

        arr = np.concatenate([cur, prev], axis=2).transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
        return torch.from_numpy(arr), torch.from_numpy(lbl)


def fit_poly2_and_mlp_v3(
    poly_npz: Path,
    out_dir: Path,
    *,
    device: str = "cpu",
    mlp_epochs: int = 30,
    seed: int = 42,
) -> dict[str, Any]:
    """Refit Track A (`poly2_mapper_v3.json`) & Track B (`estimator_v3.pt`) on full-blade 0-76 mm data."""
    if not poly_npz.is_file():
        return {"skipped": True, "reason": "poly_data.npz missing"}
    d = np.load(str(poly_npz))
    X = d["X"].astype(np.float64)
    Y = d["Y"].astype(np.float64)
    W = d["W"].astype(np.float64) if "W" in d else np.ones(len(X), dtype=np.float64)
    if len(X) < 100:
        return {"skipped": True, "reason": f"too few poly samples ({len(X)})"}

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    n_val = max(20, int(0.15 * len(X)))
    tr, va = perm[n_val:], perm[:n_val]

    # 1. Fit weighted quadratic Poly2Mapper V3 (exact _poly2_design(feat5) contract)
    Phi_tr = _poly2_design(X[tr])
    sw = np.sqrt(W[tr])[:, None]
    reg = 1e-3 * np.eye(Phi_tr.shape[1], dtype=np.float64)
    reg[0, 0] = 0.0
    A = (Phi_tr * sw).T @ (Phi_tr * sw) + reg
    B = (Phi_tr * sw).T @ (Y[tr] * sw)
    coef = np.linalg.solve(A, B)
    mapper = Poly2Mapper(coef_u=coef[:, 0], coef_w=coef[:, 1])
    mapper.save(out_dir / "poly2_mapper_v3.json")

    pred_va = _poly2_design(X[va]) @ coef
    err_poly_mm = np.abs(pred_va - Y[va]) * BLADE_RADIUS_M * 1000.0
    r_va_mm = np.hypot(Y[va, 0], Y[va, 1]) * BLADE_RADIUS_M * 1000.0
    edge_m = r_va_mm >= 45.0

    # 2. Fit EstimatorV2 (3-frame 15 -> 192 -> 192 -> 4 MLP, 100% compatible with load_estimator_v2 / EstV2Runner)
    torch.manual_seed(seed)
    dev = torch.device(device)

    def _make_3frame(idx_arr: np.ndarray, add_jitter: bool) -> tuple[np.ndarray, np.ndarray]:
        cur = X[idx_arr].astype(np.float32)
        if add_jitter:
            # Synthesize realistic 3-frame sliding velocity history around each full-blade sample
            dv = rng.normal(0.0, 0.025, size=(len(idx_arr), 2)).astype(np.float32)
            p1 = cur.copy()
            p1[:, :2] -= dv
            p2 = cur.copy()
            p2[:, :2] -= 2.0 * dv
            x3 = np.concatenate([p2, p1, cur], axis=1)
        else:
            x3 = np.concatenate([cur, cur, cur], axis=1)
        y4 = np.zeros((len(idx_arr), 4), dtype=np.float32)
        y4[:, :2] = Y[idx_arr].astype(np.float32)
        return x3, y4

    Xtr3, Ytr4 = _make_3frame(tr, add_jitter=True)
    Xva3, Yva4 = _make_3frame(va, add_jitter=False)
    Xtr_t = torch.from_numpy(Xtr3).to(dev)
    Ytr_t = torch.from_numpy(Ytr4).to(dev)
    Wtr_t = torch.from_numpy(W[tr].astype(np.float32)).to(dev)
    Xva_t = torch.from_numpy(Xva3).to(dev)
    Yva_t = torch.from_numpy(Yva4).to(dev)

    mlp = EstimatorV2(in_dim=15, hidden=192).to(dev)
    opt = torch.optim.AdamW(mlp.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, mlp_epochs))
    best_val = 1e9
    best_sd = None
    bs = 256
    for _ in range(mlp_epochs):
        mlp.train()
        idx_p = torch.randperm(len(Xtr_t), device=dev)
        for s0 in range(0, len(Xtr_t), bs):
            b = idx_p[s0 : s0 + bs]
            pred = mlp(Xtr_t[b])
            loss = (F.smooth_l1_loss(pred[:, :2], Ytr_t[b, :2], beta=0.05, reduction="none").mean(dim=1) * Wtr_t[b]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        mlp.eval()
        with torch.inference_mode():
            v_err = float(torch.abs(mlp(Xva_t)[:, :2] - Yva_t[:, :2]).mean().item())
            if v_err < best_val:
                best_val = v_err
                best_sd = {k: v.detach().cpu() for k, v in mlp.state_dict().items()}

    if best_sd is not None:
        mlp.load_state_dict(best_sd)
    mlp.eval()
    with torch.inference_mode():
        pred_mlp = mlp(Xva_t)[:, :2].detach().cpu().numpy()
    err_mlp_mm = np.abs(pred_mlp - Y[va]) * BLADE_RADIUS_M * 1000.0
    torch.save(
        {
            "model": best_sd or {k: v.detach().cpu() for k, v in mlp.state_dict().items()},
            "arch": {"in_dim": 15, "hidden": 192},
        },
        str(out_dir / "estimator_v3.pt"),
    )

    metrics = {
        "n_samples": int(len(X)),
        "poly2_v3_mae_u_mm": round(float(err_poly_mm[:, 0].mean()), 2),
        "poly2_v3_mae_w_mm": round(float(err_poly_mm[:, 1].mean()), 2),
        "poly2_v3_edge45_mae_mm": round(float(err_poly_mm[edge_m].mean()), 2) if np.any(edge_m) else 0.0,
        "mlp_v3_mae_u_mm": round(float(err_mlp_mm[:, 0].mean()), 2),
        "mlp_v3_mae_w_mm": round(float(err_mlp_mm[:, 1].mean()), 2),
        "mlp_v3_edge45_mae_mm": round(float(err_mlp_mm[edge_m].mean()), 2) if np.any(edge_m) else 0.0,
    }
    print(f"[Poly2/MLP V3] {json.dumps(metrics)}", flush=True)
    return metrics


def train_vision_net_v3(
    data_dir: Path,
    out_dir: Path,
    *,
    epochs: int = 24,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    num_workers: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Train VisionNetV3 end-to-end on the audited 5-layer dataset with bf16/amp acceleration."""
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = data_dir / "data_audit.json"
    if audit_path.is_file():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        if not audit.get("audit_pass", False):
            raise RuntimeError(f"Refusing to train on failed data_audit.json: {audit}")

    prev_idx = np.load(str(data_dir / "prev_idx.npy"))
    labels = np.load(str(data_dir / "labels.npy"))
    n_total = len(labels)
    rng = np.random.default_rng(seed)

    # Split by contiguous blocks (approx episode-level split -> zero prev/curr leakage across train & val!)
    block = 32
    n_blocks = max(2, n_total // block)
    b_perm = rng.permutation(n_blocks)
    n_val_blocks = max(1, int(0.12 * n_blocks))
    val_b = set(int(x) for x in b_perm[:n_val_blocks])
    tr_idx = np.array([i for i in range(n_total) if (i // block) not in val_b], dtype=np.int32)
    va_idx = np.array([i for i in range(n_total) if (i // block) in val_b], dtype=np.int32)

    ds_tr = _VisionV3Dataset(data_dir / "frames_u8.npy", prev_idx, labels, tr_idx, augment=True, seed=seed)
    ds_va = _VisionV3Dataset(data_dir / "frames_u8.npy", prev_idx, labels, va_idx, augment=False, seed=seed + 1)

    nw = int(num_workers) if n_total >= 2000 else 0
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=nw, pin_memory=(device != "cpu"), drop_last=(len(ds_tr) > batch_size))
    dl_va = torch.utils.data.DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=nw, pin_memory=(device != "cpu"))

    torch.manual_seed(seed)
    dev = torch.device(device)
    model = VisionNetV3(in_h=IMG_H_V3, in_w=IMG_W_V3, n_kp=16).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[VisionNetV3-Train] params={n_params:,} | train={len(tr_idx)} val={len(va_idx)} | dev={dev} | epochs={epochs}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    best_score = 1e9
    best_metrics: dict[str, Any] = {}
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_acc = 0.0
        n_batches = 0
        for x, y in dl_tr:
            x = x.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            uv_gt = y[:, 0:2]
            b_vis = y[:, 2]
            bl_vis = y[:, 3]
            bc_gt = y[:, 4:6]
            sw = y[:, 6]

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out = model(x)
                uv_p = out[:, 0:2]
                b_logit = out[:, 2]
                bl_logit = out[:, 3]
                bc_p = out[:, 4:6]

                # Weighted BCE with extra focus on empty-blade negatives (reduces FP rate!)
                neg_boost = torch.where(b_vis < 0.5, sw * 1.4, sw)
                loss_ball_cls = (F.binary_cross_entropy_with_logits(b_logit, b_vis, reduction="none") * neg_boost).mean()
                loss_blade_cls = F.binary_cross_entropy_with_logits(bl_logit, bl_vis)
                pos_w = b_vis * sw
                denom = pos_w.sum().clamp_min(1.0)
                loss_uv = (F.smooth_l1_loss(uv_p, uv_gt, beta=0.05, reduction="none").mean(dim=1) * pos_w).sum() / denom
                bl_denom = bl_vis.sum().clamp_min(1.0)
                loss_bc = (F.smooth_l1_loss(bc_p, bc_gt, beta=0.05, reduction="none").mean(dim=1) * bl_vis).sum() / bl_denom
                loss = 2.5 * loss_uv + 1.0 * loss_ball_cls + 0.35 * loss_blade_cls + 0.25 * loss_bc

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                opt.step()
            tr_loss_acc += float(loss.item())
            n_batches += 1
        sched.step()

        # Validation pass
        model.eval()
        all_uv_err: list[np.ndarray] = []
        all_r_gt: list[np.ndarray] = []
        all_p_ball: list[np.ndarray] = []
        all_y_ball: list[np.ndarray] = []
        with torch.inference_mode():
            for x, y in dl_va:
                x = x.to(dev, non_blocking=True)
                out = model(x).float().cpu().numpy()
                y_np = y.numpy()
                p_b = 1.0 / (1.0 + np.exp(-np.clip(out[:, 2], -20.0, 20.0)))
                all_p_ball.append(p_b)
                all_y_ball.append(y_np[:, 2])
                m = y_np[:, 2] > 0.5
                if np.any(m):
                    err_mm = np.abs(out[m, 0:2] - y_np[m, 0:2]) * BLADE_RADIUS_M * 1000.0
                    all_uv_err.append(err_mm)
                    all_r_gt.append(np.hypot(y_np[m, 0], y_np[m, 1]) * BLADE_RADIUS_M * 1000.0)

        p_all = np.concatenate(all_p_ball)
        y_all = np.concatenate(all_y_ball) > 0.5
        err_cat = np.concatenate(all_uv_err, axis=0) if all_uv_err else np.zeros((1, 2))
        r_cat = np.concatenate(all_r_gt, axis=0) if all_r_gt else np.zeros(1)
        center_m = r_cat < 42.0
        edge_m = r_cat >= 42.0
        mae_all = float(err_cat.mean())
        mae_center = float(err_cat[center_m].mean()) if np.any(center_m) else mae_all
        mae_edge = float(err_cat[edge_m].mean()) if np.any(edge_m) else mae_all

        # Sweep probability threshold to pick best low-FP / high-recall operating point
        best_th, best_fp, best_rec = 0.65, 1.0, 0.0
        for th in (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
            pred_b = p_all >= th
            fp = float(np.mean(pred_b[~y_all])) if np.any(~y_all) else 0.0
            rec = float(np.mean(pred_b[y_all])) if np.any(y_all) else 1.0
            if fp <= 0.005 and rec >= best_rec:
                best_th, best_fp, best_rec = th, fp, rec
        if best_rec == 0.0:
            best_th = 0.65
            pred_b = p_all >= best_th
            best_fp = float(np.mean(pred_b[~y_all])) if np.any(~y_all) else 0.0
            best_rec = float(np.mean(pred_b[y_all])) if np.any(y_all) else 1.0

        score = mae_all + 80.0 * best_fp + 25.0 * (1.0 - best_rec)
        if score < best_score:
            best_score = score
            best_metrics = {
                "epoch": ep,
                "n_params": int(n_params),
                "val_mae_all_mm": round(mae_all, 2),
                "val_mae_center_mm": round(mae_center, 2),
                "val_mae_edge42_mm": round(mae_edge, 2),
                "val_recall_pct": round(100.0 * best_rec, 2),
                "val_fp_pct": round(100.0 * best_fp, 3),
                "recommended_ball_thresh": float(best_th),
                "elapsed_s": round(time.time() - t0, 1),
            }
            torch.save(
                {
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "in_h": IMG_H_V3,
                    "in_w": IMG_W_V3,
                    "n_kp": 16,
                    "ball_thresh": float(best_th),
                    "blade_thresh": 0.50,
                    "metrics": best_metrics,
                },
                str(out_dir / "vision_net_v3.pt"),
            )

        if ep == 1 or ep % 3 == 0 or ep == epochs:
            print(
                f"  [VisionNetV3 ep {ep:02d}/{epochs}] loss={tr_loss_acc/max(1,n_batches):.4f} "
                f"mae={mae_all:.2f}mm (ctr={mae_center:.2f} edge={mae_edge:.2f}) "
                f"rec={100*best_rec:.2f}% fp={100*best_fp:.3f}% th={best_th:.2f}",
                flush=True,
            )

    # Benchmark CPU single-frame inference latency
    cpu_model, ck = load_vision_net_v3(out_dir / "vision_net_v3.pt", device="cpu")
    runner = VisionNetV3Runner(cpu_model, ball_thresh=float(ck.get("ball_thresh", 0.65)), device="cpu")
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(10):
        runner.predict(dummy)
    t_lat = time.perf_counter()
    for _ in range(100):
        runner.predict(dummy)
    cpu_ms = (time.perf_counter() - t_lat) * 1000.0 / 100.0
    best_metrics["cpu_latency_ms"] = round(cpu_ms, 2)

    # Also refit Poly2 V3 + MLP V3 on the collected full-blade table
    poly_metrics = fit_poly2_and_mlp_v3(data_dir / "poly_data.npz", out_dir, device=str(dev), seed=seed)
    summary = {"vision_net_v3": best_metrics, "poly2_mlp_v3": poly_metrics}
    (out_dir / "vision_v3_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[VisionNetV3-Done] CPU={cpu_ms:.2f} ms/frame | {json.dumps(best_metrics)}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 5: VisionNet V4 (~58k params, < 3 ms CPU) — 8-D Rim-Normalized Head
# + Compliant Grasp Domain (14-42 deg, scale 0.85-1.28x) + 15-20% Real Mix
# ---------------------------------------------------------------------------

VISION_V4_OUT_DIM = 8
VISION_V4_LABEL_DIM = 9  # [u_norm, w_norm, r_app_norm, ball_vis, blade_vis, blade_cx, blade_cy, blade_rx_norm, weight]


def estimate_blade_top_clipped_v4(
    blade_cy_norm: float,
    blade_rx_norm: float,
    *,
    img_h: int = 480,
    margin_px: float = 12.0,
    foreshorten_ratio: float = 0.54,
) -> tuple[bool, float]:
    """Estimate `(blade_top_clipped, est_blade_y_min_px)` from V4 rim-normalized blade outputs."""
    cy_px = (float(blade_cy_norm) + 1.0) * 0.5 * float(img_h)
    rx_px = max(1.0, float(blade_rx_norm)) * (180.0 * float(img_h) / 480.0)
    ry_px = float(foreshorten_ratio) * rx_px
    y_min_px = max(0.0, cy_px - ry_px)
    return bool(y_min_px < float(margin_px)), float(y_min_px)


class VisionNetV4(nn.Module):
    """Rim-normalized 2-frame CoordConv + 20-kp Spatial-Softmax + top-border strip localizer (~58.4k params).

    Outputs 8 channels:
      `[u_norm, w_norm, r_app_norm, ball_logit, blade_logit, blade_cx_norm, blade_cy_norm, blade_rx_norm]`
    where `r_app_norm / blade_rx_norm` resolves the monocular `(handle_dz, bounce_height_h)` scale-height ambiguity.
    """

    def __init__(self, in_h: int = IMG_H_V3, in_w: int = IMG_W_V3, n_kp: int = 20):
        super().__init__()
        self.version = "v4"
        self.in_h = int(in_h)
        self.in_w = int(in_w)
        self.n_kp = int(n_kp)

        xs = torch.linspace(-1.0, 1.0, self.in_w)
        ys = torch.linspace(-1.0, 1.0, self.in_h)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("coord_grid", torch.stack([gx, gy], dim=0).unsqueeze(0), persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(8, 24, kernel_size=3, stride=2, padding=1, bias=False),  # 60x80
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _DWConvBlock(24, 32, stride=1),
            _DWConvBlock(32, 48, stride=2),  # 30x40
            _DWConvBlock(48, 48, stride=1),
            _DWConvBlock(48, 64, stride=1),
            _DWConvBlock(64, 96, stride=2),  # 15x20
            _DWConvBlock(96, 96, stride=1),
            _DWConvBlock(96, 96, stride=1),
        )
        self.kp_proj = nn.Conv2d(96, self.n_kp, kernel_size=1)
        self.spatial_softmax = SpatialSoftmax2D(self.in_h // 8, self.in_w // 8)
        # 96 (GAP) + 2*20 (SpatialSoftmax keypoints) + 32 (row-0 top-border clipping strip) = 168
        self.head = nn.Sequential(
            nn.Linear(96 + 2 * self.n_kp + 32, 96),
            nn.SiLU(inplace=True),
            nn.Linear(96, VISION_V4_OUT_DIM),
        )

    def forward(self, x_6ch: torch.Tensor) -> torch.Tensor:
        """x_6ch: `[B, 6, H, W]` float32 in `[0, 1]` -> `[B, 8]` outputs."""
        b = x_6ch.shape[0]
        coords = self.coord_grid.expand(b, -1, -1, -1).to(dtype=x_6ch.dtype)
        x = torch.cat([x_6ch, coords], dim=1)
        f = self.blocks(self.stem(x))
        kp = self.spatial_softmax(self.kp_proj(f))
        gap = f.mean(dim=(2, 3))
        top_strip = f[:, :32, 0, :].mean(dim=-1)
        raw = self.head(torch.cat([gap, kp, top_strip], dim=-1))
        # Ensure physical radii (`r_app_norm` col 2, `blade_rx_norm` col 7) are strictly positive
        r_app = F.softplus(raw[:, 2:3])
        blade_rx = F.softplus(raw[:, 7:8] + 0.55)
        return torch.cat([raw[:, 0:2], r_app, raw[:, 3:7], blade_rx], dim=-1)


@dataclass
class VisionV4Prediction:
    blade_found: bool
    ball_found: bool
    uv_norm: np.ndarray  # shape (2,), normalized by BLADE_RADIUS_M
    p_ball: float
    p_blade: float
    blade_center_norm: tuple[float, float]
    r_app_norm: float = 0.0
    blade_rx_norm: float = 1.0
    blade_scale_ratio: float = 1.0
    est_blade_y_min_px: float = 48.0
    blade_top_clipped: bool = False


def compute_vision_v4_loss(
    out_8d: torch.Tensor,
    y_9d: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute multi-task rim-normalized V4 loss on `(B, 8)` predictions and `(B, 9)` targets."""
    uv_gt = y_9d[:, 0:2]
    r_app_gt = y_9d[:, 2]
    b_vis = y_9d[:, 3]
    bl_vis = y_9d[:, 4]
    bc_gt = y_9d[:, 5:7]
    brx_gt = y_9d[:, 7]
    sw = y_9d[:, 8].clamp_min(0.1)

    uv_p = out_8d[:, 0:2]
    r_app_p = out_8d[:, 2]
    b_logit = out_8d[:, 3]
    bl_logit = out_8d[:, 4]
    bc_p = out_8d[:, 5:7]
    brx_p = out_8d[:, 7]

    neg_boost = torch.where(b_vis < 0.5, sw * 1.4, sw)
    loss_ball_cls = (F.binary_cross_entropy_with_logits(b_logit, b_vis, reduction="none") * neg_boost).mean()
    loss_blade_cls = F.binary_cross_entropy_with_logits(bl_logit, bl_vis)

    pos_w = b_vis * sw
    pos_denom = pos_w.sum().clamp_min(1.0)
    loss_uv = (F.smooth_l1_loss(uv_p, uv_gt, beta=0.04, reduction="none").mean(dim=1) * pos_w).sum() / pos_denom
    loss_r_app = (F.smooth_l1_loss(r_app_p, r_app_gt, beta=0.02, reduction="none") * pos_w).sum() / pos_denom

    bl_w = bl_vis * sw
    bl_denom = bl_w.sum().clamp_min(1.0)
    loss_bc = (F.smooth_l1_loss(bc_p, bc_gt, beta=0.04, reduction="none").mean(dim=1) * bl_w).sum() / bl_denom
    loss_brx = (F.smooth_l1_loss(brx_p, brx_gt, beta=0.04, reduction="none") * bl_w).sum() / bl_denom

    total = (
        2.5 * loss_uv
        + 0.45 * loss_r_app
        + 1.0 * loss_ball_cls
        + 0.35 * loss_blade_cls
        + 0.25 * loss_bc
        + 0.35 * loss_brx
    )
    stats = {
        "loss": float(total.detach().item()),
        "loss_uv": float(loss_uv.detach().item()),
        "loss_r_app": float(loss_r_app.detach().item()),
        "loss_ball_cls": float(loss_ball_cls.detach().item()),
        "loss_blade_rx": float(loss_brx.detach().item()),
    }
    return total, stats


def load_vision_net_v4(
    ckpt_path: Path,
    device: str = "cpu",
) -> tuple[VisionNetV4, dict[str, Any]]:
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    in_h = int(ck.get("in_h", IMG_H_V3))
    in_w = int(ck.get("in_w", IMG_W_V3))
    n_kp = int(ck.get("n_kp", 20))
    model = VisionNetV4(in_h=in_h, in_w=in_w, n_kp=n_kp).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck


class VisionNetV4Runner:
    """Real-time stateful 2-frame inference runner for VisionNetV4 (< 3 ms CPU, dual-threshold hysteresis)."""

    def __init__(
        self,
        model: VisionNetV4,
        *,
        ball_thresh: float = 0.82,
        ball_thresh_track: float = 0.58,
        blade_thresh: float = 0.50,
        device: str = "cpu",
    ):
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.in_h = int(model.in_h)
        self.in_w = int(model.in_w)
        self.ball_thresh = float(ball_thresh)
        self.ball_thresh_track = float(ball_thresh_track)
        self.blade_thresh = float(blade_thresh)
        self._prev_rgb: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_rgb = None

    def _prep_rgb(self, img_rgb_or_bgr: np.ndarray, *, is_bgr: bool = True) -> np.ndarray:
        rgb = cv2.cvtColor(img_rgb_or_bgr, cv2.COLOR_BGR2RGB) if is_bgr else img_rgb_or_bgr
        if rgb.shape[0] != self.in_h or rgb.shape[1] != self.in_w:
            rgb = cv2.resize(rgb, (self.in_w, self.in_h), interpolation=cv2.INTER_AREA)
        return rgb

    @torch.inference_mode()
    def predict(
        self,
        img: np.ndarray,
        *,
        is_bgr: bool = True,
        tracking_active: bool = False,
    ) -> VisionV4Prediction:
        src_h = int(img.shape[0]) if img.ndim >= 2 else 480
        cur = self._prep_rgb(img, is_bgr=is_bgr)
        prev = cur if self._prev_rgb is None else self._prev_rgb
        self._prev_rgb = cur

        arr = np.concatenate([cur, prev], axis=2).transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
        x = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        out = self.model(x)[0].detach().cpu().numpy()

        u_norm = float(np.clip(out[0], -1.35, 1.35))
        w_norm = float(np.clip(out[1], -1.35, 1.35))
        r_app_norm = float(max(0.0, out[2]))
        p_ball = float(1.0 / (1.0 + math.exp(-float(np.clip(out[3], -20.0, 20.0)))))
        p_blade = float(1.0 / (1.0 + math.exp(-float(np.clip(out[4], -20.0, 20.0)))))
        bcx = float(np.clip(out[5], -1.5, 1.5))
        bcy = float(np.clip(out[6], -1.5, 1.5))
        brx = float(np.clip(out[7], 0.25, 2.20))

        eff_ball_th = self.ball_thresh_track if tracking_active else self.ball_thresh
        blade_ok = p_blade >= self.blade_thresh
        ball_ok = blade_ok and (p_ball >= eff_ball_th)
        uv = np.array([u_norm, w_norm], dtype=np.float64) if ball_ok else np.zeros(2, dtype=np.float64)
        top_clipped, est_y_min = estimate_blade_top_clipped_v4(bcy, brx, img_h=src_h)

        return VisionV4Prediction(
            blade_found=blade_ok,
            ball_found=ball_ok,
            uv_norm=uv,
            p_ball=p_ball,
            p_blade=p_blade,
            blade_center_norm=(bcx, bcy),
            r_app_norm=r_app_norm,
            blade_rx_norm=brx,
            blade_scale_ratio=brx,
            est_blade_y_min_px=est_y_min,
            blade_top_clipped=(top_clipped if blade_ok else False),
        )


class MixedSimRealVisionV4Dataset(torch.utils.data.Dataset):
    """Mixed Sim + Real (15-20% real-frame quota) 2-frame dataset for Stage 5 VisionNetV4 training.

    Supports:
      - Sim memmap (`sim_frames_u8.npy`, `sim_prev_idx.npy`, `sim_labels_9d.npy` or legacy 7-D labels auto-upgraded).
      - Optional real frames memmap/array (`real_frames_u8.npy`, `real_prev_idx.npy`, `real_labels_9d.npy`) sampled
        at exact target `real_fraction` (clamped to `[0.15, 0.20]` by default when real samples are present).
    """

    def __init__(
        self,
        sim_frames_path: Path,
        sim_prev_idx: np.ndarray,
        sim_labels: np.ndarray,
        sim_indices: np.ndarray,
        *,
        real_frames_path: Path | None = None,
        real_prev_idx: np.ndarray | None = None,
        real_labels: np.ndarray | None = None,
        real_indices: np.ndarray | None = None,
        real_fraction: float = 0.18,
        augment: bool = True,
        seed: int = 0,
    ):
        self.sim_frames_path = str(sim_frames_path)
        self._sim_frames: np.ndarray | None = None
        self.sim_prev_idx = np.asarray(sim_prev_idx, dtype=np.int32)
        self.sim_labels = self._ensure_9d_labels(sim_labels)
        self.sim_indices = np.asarray(sim_indices, dtype=np.int32)

        self.has_real = (
            real_frames_path is not None
            and Path(real_frames_path).is_file()
            and real_prev_idx is not None
            and real_labels is not None
            and real_indices is not None
            and len(real_indices) > 0
        )
        self.real_frames_path = str(real_frames_path) if self.has_real else ""
        self._real_frames: np.ndarray | None = None
        self.real_prev_idx = np.asarray(real_prev_idx, dtype=np.int32) if self.has_real else np.zeros(0, dtype=np.int32)
        self.real_labels = (
            self._ensure_9d_labels(real_labels) if (self.has_real and real_labels is not None) else np.zeros((0, 9), dtype=np.float32)
        )
        self.real_indices = np.asarray(real_indices, dtype=np.int32) if self.has_real else np.zeros(0, dtype=np.int32)
        self.real_fraction = float(np.clip(real_fraction, 0.15, 0.20)) if self.has_real else 0.0
        self.augment = bool(augment)
        self.base_seed = int(seed)

        # Build deterministic epoch schedule achieving exact `real_fraction` (15-20%) real frames
        n_sim = len(self.sim_indices)
        if self.has_real and n_sim > 0:
            n_real_draw = max(1, int(round(n_sim * self.real_fraction / max(1e-6, 1.0 - self.real_fraction))))
            self._total_len = n_sim + n_real_draw
            self._n_sim = n_sim
        else:
            self._total_len = n_sim
            self._n_sim = n_sim

    @staticmethod
    def _ensure_9d_labels(lbl: np.ndarray) -> np.ndarray:
        arr = np.asarray(lbl, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D label array, got shape {arr.shape}")
        if arr.shape[1] == VISION_V4_LABEL_DIM:
            return arr
        if arr.shape[1] == 7:
            # Upgrade V3 `[u, w, ball_vis, blade_vis, bcx, bcy, weight]` -> V4 9-D with nominal r_app=0.14, brx=1.0
            out = np.zeros((len(arr), VISION_V4_LABEL_DIM), dtype=np.float32)
            out[:, 0:2] = arr[:, 0:2]
            out[:, 2] = np.where(arr[:, 2] > 0.5, 0.14, 0.0)
            out[:, 3:7] = arr[:, 2:6]
            out[:, 7] = np.where(arr[:, 3] > 0.5, 1.0, 0.0)
            out[:, 8] = arr[:, 6]
            return out
        raise ValueError(f"Unsupported label width {arr.shape[1]} (expected 7 or 9)")

    def _get_sim_frames(self) -> np.ndarray:
        if self._sim_frames is None:
            self._sim_frames = np.load(self.sim_frames_path, mmap_mode="r")
        return self._sim_frames

    def _get_real_frames(self) -> np.ndarray:
        if self._real_frames is None:
            self._real_frames = np.load(self.real_frames_path, mmap_mode="r")
        return self._real_frames

    def __len__(self) -> int:
        return self._total_len

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        if i < self._n_sim:
            idx = int(self.sim_indices[i])
            pidx = int(self.sim_prev_idx[idx])
            frames = self._get_sim_frames()
            cur = np.array(frames[idx], dtype=np.uint8, copy=True)
            prev = np.array(frames[pidx], dtype=np.uint8, copy=True)
            lbl = self.sim_labels[idx].copy()
        else:
            r_slot = (i - self._n_sim) % len(self.real_indices)
            idx = int(self.real_indices[r_slot])
            pidx = int(self.real_prev_idx[idx])
            frames = self._get_real_frames()
            cur = np.array(frames[idx], dtype=np.uint8, copy=True)
            prev = np.array(frames[pidx], dtype=np.uint8, copy=True)
            lbl = self.real_labels[idx].copy()

        if self.augment:
            rng = np.random.default_rng((self.base_seed + i * 2654435761) & 0x7FFFFFFF)
            if rng.random() < 0.5:
                cur = cur[:, ::-1, :].copy()
                prev = prev[:, ::-1, :].copy()
                lbl[0] = -lbl[0]  # u_norm
                lbl[5] = -lbl[5]  # blade_cx_norm
            if rng.random() < 0.70:
                gain = float(rng.uniform(0.80, 1.22))
                bias = float(rng.uniform(-15.0, 15.0))
                wb = rng.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
                cur = np.clip(cur.astype(np.float32) * wb * gain + bias, 0, 255).astype(np.uint8)
                prev = np.clip(prev.astype(np.float32) * wb * gain + bias, 0, 255).astype(np.uint8)
            if rng.random() < 0.25:
                cur = apply_uvc_optical_dr(cur, rng, strength=0.55)
            if rng.random() < 0.10:
                prev = cur.copy()

        arr = np.concatenate([cur, prev], axis=2).transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
        return torch.from_numpy(arr), torch.from_numpy(lbl)


def collect_v4_compliant_sim_dataset(
    out_dir: Path,
    *,
    n_frames: int = 80_000,
    grasp_pitch_deg_range: tuple[float, float] = (14.0, 42.0),
    blade_scale_range: tuple[float, float] = (0.85, 1.28),
    seed: int = 20261221,
    real_bg_dir: Path | None = None,
    log_every: int = 10_000,
) -> dict[str, Any]:
    """Collect Stage 5 VisionNetV4 compliant-domain (`14-42 deg`, `0.85-1.28x`) 9-D labeled dataset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    real_bg_imgs = _load_real_images(real_bg_dir)
    # Nominal M3 grasp pitch in CN2DirectGraspEnv is ~24.17 deg -> relative range [-10.2, +17.8] deg
    nom_pitch_deg = 24.17
    rel_pitch_range = (
        float(grasp_pitch_deg_range[0]) - nom_pitch_deg,
        float(grasp_pitch_deg_range[1]) - nom_pitch_deg,
    )
    env = CN2DirectGraspEnv(
        obs_mode="image",
        image_hw=(240, 320),
        domain_rand=True,
        dr_scale=1.0,
        ready_pose_rand_deg=10.0,
        grasp_pitch_range_deg=rel_pitch_range,
        light_model=False,
        seed=seed,
    )
    fg_geom_ids = get_foreground_geom_ids(env.m)
    ball_gid = int(mujoco.mj_name2id(env.m, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom"))
    rubber_gid = int(mujoco.mj_name2id(env.m, mujoco.mjtObj.mjOBJ_GEOM, "paddle_vis_rubber"))

    frames_mm = np.lib.format.open_memmap(
        str(out_dir / "frames_u8.npy"), mode="w+", dtype=np.uint8, shape=(int(n_frames), IMG_H_V3, IMG_W_V3, 3)
    )
    prev_idx = np.zeros(int(n_frames), dtype=np.int32)
    labels = np.zeros((int(n_frames), VISION_V4_LABEL_DIM), dtype=np.float32)

    if env._renderer is None:
        env._renderer = mujoco.Renderer(env.m, height=240, width=320)
    ren = env._renderer
    ren_seg = mujoco.Renderer(env.m, height=240, width=320)
    ren_seg.enable_segmentation_rendering()

    bg_choices = ["real_workbench", "white_desk_glare", "warm_wood_home", "red_clutter_hard", "random_dr", "studio_clean"]
    idx = 0
    n_pos = 0
    n_neg = 0
    t0 = time.time()
    try:
        while idx < n_frames:
            env.reset(seed=int(rng.integers(1, 2_000_000_000)))
            bg_name = bg_choices[int(rng.integers(0, len(bg_choices)))]
            apply_background_preset(env.m, bg_name, renderers=(ren,), rng=rng, include_hand_prob=0.22)
            use_real_comp = bool(real_bg_imgs and rng.random() < 0.35)
            zone = "empty" if rng.random() < 0.22 else ("drop" if rng.random() < 0.24 else "edge" if rng.random() < 0.55 else "center")

            c, n_ax, u_ax, w_ax = env.blade_frame()
            if zone == "empty":
                env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = np.array([1.6, -1.6, 0.021])
                env.d.qvel[env.ball_vadr : env.ball_vadr + 6] = 0.0
            else:
                u0_mm, w0_mm = _sample_cn2_point_mm(rng, zone)
                h0_m = float(rng.uniform(0.010, 0.085)) if zone == "drop" else float(rng.uniform(0.001, 0.006))
                env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = (
                    c + n_ax * (0.020 + h0_m) + u_ax * (u0_mm * 1e-3) + w_ax * (w0_mm * 1e-3)
                )
                env.d.qvel[env.ball_vadr : env.ball_vadr + 6] = 0.0
            mujoco.mj_forward(env.m, env.d)

            ren.update_scene(env.d, camera="wrist")
            rgb = ren.render().copy()
            ren_seg.update_scene(env.d, camera="wrist")
            seg = ren_seg.render().copy()

            is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
            rubber_mask = is_geom & (seg[..., 0] == rubber_gid)
            ball_mask = is_geom & (seg[..., 0] == ball_gid)
            rubber_px = int(np.sum(rubber_mask))
            ball_px = int(np.sum(ball_mask))

            if rubber_px >= 600:
                ys_r, xs_r = np.where(rubber_mask)
                rx_320 = 0.5 * float(xs_r.max() - xs_r.min())
                scale_ratio = rx_320 / 90.0  # 180 px @ 640x480 == 90 px @ 320x240
                if not (blade_scale_range[0] <= scale_ratio <= blade_scale_range[1]):
                    continue
                blade_vis = 1.0
                bcx = float(xs_r.mean()) / 160.0 - 1.0
                bcy = float(ys_r.mean()) / 120.0 - 1.0
            else:
                blade_vis = 0.0
                bcx, bcy, scale_ratio = 0.0, 0.0, 0.0

            u_m, w_m, h_m, _ = env.ball_in_blade()
            on_blade = point_on_cn2_blade_mm(u_m * 1000.0, w_m * 1000.0, margin_mm=14.0) and (-0.006 <= h_m <= 0.12)
            # Include border-clipped balls (`ball_px >= 18`) so partial top-rim balls train smoothly
            if zone == "empty" or ball_px == 0:
                ball_vis = 0.0
                r_app_norm = 0.0
                u_n, w_n = 0.0, 0.0
                n_neg += 1
            elif ball_px >= 18 and on_blade and blade_vis > 0.5:
                ball_vis = 1.0
                r_app_norm = float(math.sqrt(ball_px / math.pi) / 160.0)
                u_n = float(np.clip(u_m / BLADE_RADIUS_M, -1.30, 1.30))
                w_n = float(np.clip(w_m / BLADE_RADIUS_M, -1.30, 1.30))
                n_pos += 1
            else:
                continue

            if use_real_comp:
                rgb = composite_real_background(rgb, seg, fg_geom_ids, real_bg_imgs, rng)
            if rng.random() < 0.55:
                rgb = apply_uvc_optical_dr(rgb, rng, strength=float(rng.uniform(0.35, 0.85)))

            frames_mm[idx] = cv2.resize(rgb, (IMG_W_V3, IMG_H_V3), interpolation=cv2.INTER_AREA)
            prev_idx[idx] = idx if (idx == 0 or rng.random() < 0.30) else idx - 1
            wt = 1.6 if (ball_vis > 0.5 and math.hypot(u_m, w_m) >= 0.042) else 1.0
            labels[idx] = np.array(
                [u_n, w_n, r_app_norm, ball_vis, blade_vis, bcx, bcy, float(scale_ratio), wt],
                dtype=np.float32,
            )
            idx += 1
            if idx % log_every == 0:
                print(f"  [VisionV4-Collect] {idx}/{n_frames} ({idx/max(1e-3,time.time()-t0):.1f} fps)", flush=True)
    finally:
        ren_seg.close()
        env.close()

    frames_mm.flush()
    del frames_mm
    np.save(str(out_dir / "prev_idx.npy"), prev_idx)
    np.save(str(out_dir / "labels_v4.npy"), labels)
    audit = {
        "version": "v4",
        "n_total": int(n_frames),
        "n_positive": int(n_pos),
        "n_negative": int(n_neg),
        "grasp_pitch_deg_range": list(grasp_pitch_deg_range),
        "blade_scale_range": list(blade_scale_range),
        "has_nan_or_inf": bool(not np.all(np.isfinite(labels))),
        "audit_pass": bool(n_pos >= max(1, int(0.35 * n_frames)) and n_neg >= max(1, int(0.10 * n_frames))),
    }
    (out_dir / "data_audit_v4.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def train_vision_net_v4(
    sim_data_dir: Path,
    out_dir: Path,
    *,
    real_data_dir: Path | None = None,
    real_fraction: float = 0.18,
    epochs: int = 24,
    batch_size: int = 256,
    lr: float = 2.5e-3,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    num_workers: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Train VisionNetV4 on compliant Sim + 15-20% Real mixed dataset."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lbl_file = sim_data_dir / "labels_v4.npy"
    if not lbl_file.is_file():
        lbl_file = sim_data_dir / "labels.npy"
    sim_labels = np.load(str(lbl_file))
    sim_prev = np.load(str(sim_data_dir / "prev_idx.npy"))
    n_sim = len(sim_labels)
    rng = np.random.default_rng(seed)

    perm = rng.permutation(n_sim)
    n_val = max(1, int(0.15 * n_sim))
    va_idx = perm[:n_val].astype(np.int32)
    tr_idx = perm[n_val:].astype(np.int32) if n_sim > n_val else perm.astype(np.int32)

    r_frames_p: Path | None = None
    r_prev: np.ndarray | None = None
    r_lbl: np.ndarray | None = None
    r_tr_idx: np.ndarray | None = None
    if real_data_dir is not None and (real_data_dir / "frames_u8.npy").is_file():
        r_frames_p = real_data_dir / "frames_u8.npy"
        r_prev = np.load(str(real_data_dir / "prev_idx.npy"))
        rl_p = real_data_dir / "labels_v4.npy"
        r_lbl = np.load(str(rl_p if rl_p.is_file() else (real_data_dir / "labels.npy")))
        r_tr_idx = np.arange(len(r_lbl), dtype=np.int32)

    ds_tr = MixedSimRealVisionV4Dataset(
        sim_data_dir / "frames_u8.npy",
        sim_prev,
        sim_labels,
        tr_idx,
        real_frames_path=r_frames_p,
        real_prev_idx=r_prev,
        real_labels=r_lbl,
        real_indices=r_tr_idx,
        real_fraction=real_fraction,
        augment=True,
        seed=seed,
    )
    ds_va = MixedSimRealVisionV4Dataset(
        sim_data_dir / "frames_u8.npy",
        sim_prev,
        sim_labels,
        va_idx,
        augment=False,
        seed=seed + 1,
    )
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    dl_va = torch.utils.data.DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    torch.manual_seed(seed)
    dev = torch.device(device)
    model = VisionNetV4(in_h=IMG_H_V3, in_w=IMG_W_V3, n_kp=20).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_mae = 1e9
    best_metrics: dict[str, Any] = {}
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in dl_tr:
            x = x.to(dev)
            y = y.to(dev)
            opt.zero_grad(set_to_none=True)
            loss, _ = compute_vision_v4_loss(model(x), y)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        errs: list[np.ndarray] = []
        with torch.inference_mode():
            for x, y in dl_va:
                out = model(x.to(dev)).cpu().numpy()
                yn = y.numpy()
                m = yn[:, 3] > 0.5
                if np.any(m):
                    errs.append(np.abs(out[m, 0:2] - yn[m, 0:2]) * BLADE_RADIUS_M * 1000.0)
        mae = float(np.concatenate(errs, axis=0).mean()) if errs else 0.0
        if mae <= best_mae:
            best_mae = mae
            best_metrics = {
                "version": "v4",
                "epoch": ep,
                "n_params": int(n_params),
                "val_mae_all_mm": round(mae, 2),
                "real_fraction": round(float(ds_tr.real_fraction), 3),
            }
            torch.save(
                {
                    "version": "v4",
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "in_h": IMG_H_V3,
                    "in_w": IMG_W_V3,
                    "n_kp": 20,
                    "ball_thresh": 0.82,
                    "ball_thresh_track": 0.58,
                    "blade_thresh": 0.50,
                    "metrics": best_metrics,
                },
                str(out_dir / "vision_net_v4.pt"),
            )

    cpu_model, ck = load_vision_net_v4(out_dir / "vision_net_v4.pt", device="cpu")
    runner = VisionNetV4Runner(cpu_model, device="cpu")
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(5):
        runner.predict(dummy)
    t_lat = time.perf_counter()
    for _ in range(40):
        runner.predict(dummy)
    best_metrics["cpu_latency_ms"] = round((time.perf_counter() - t_lat) * 1000.0 / 40.0, 2)
    (out_dir / "vision_v4_train_summary.json").write_text(json.dumps(best_metrics, indent=2), encoding="utf-8")
    return best_metrics
