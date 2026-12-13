"""Rich switchable SIM backgrounds & 5-layer real-camera-informed visual Domain Randomization.

Supports two synchronized paths sharing ONE single source of truth:
  1. Live interactive SIM Workbench (`scene_sim_interactive.xml`):
     Zero-restart runtime hot-switching across 6 presets (including `real_workbench`, a 1:1 studio
     replica of the physical SO-101 desk: green hexagonal cutting mat, 3 blown-out white storage
     baskets with snack packets, a stray desk white ping-pong ball + yellow pickleball, matte black
     pegboard/red-pink packaging on the left, warm wood tabletop on the right, and strong front-left
     LED desk-lamp glare).
  2. Cloud/local Phase 2 Vision V3 training & cluttered-background closed-loop benchmarking
     (`scene_cn2_direct_grasp.xml` with `light_model=False`):
     - Layer 1: 8 procedural 512x512 RGB textures (hot-uploaded via `mjr_uploadTexture`).
     - Layer 2: 16 zero-collision (`contype="0" conaffinity="0"`) 3D clutter props + skin hand capsule.
     - Layer 3: MuJoCo pixel-exact segmentation compositing onto sanitized desk-only real photos.
     - Layer 4: UVC webcam optical damage DR (directional LED glare wash, motion blur, MJPG Q55-92,
       WB/gamma/gain jitter, ISO sensor noise).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import cv2
import mujoco
import numpy as np

SIM_BACKGROUND_PRESETS: tuple[dict[str, str], ...] = (
    {
        "id": "studio_clean",
        "label_zh": "标准工位",
        "label_en": "Studio Clean",
        "desc_zh": "干净灰蓝哑光垫板 + 均匀双光源（基准对照）",
    },
    {
        "id": "real_workbench",
        "label_zh": "实机桌面复刻",
        "label_en": "Real Workbench",
        "desc_zh": "1:1 复刻墨绿六边形切割垫 + 三只过曝白收纳篮 + 桌面散落假白球 + 左前强 LED 眩光",
    },
    {
        "id": "white_desk_glare",
        "label_zh": "白桌强反光",
        "label_en": "White Glare Desk",
        "desc_zh": "纯白高光桌面 + 浅色背景 + 红胶皮强斜射泛白",
    },
    {
        "id": "warm_wood_home",
        "label_zh": "暖光原木书桌",
        "label_en": "Warm Wood Home",
        "desc_zh": "3000K 暖色温橡木桌 + 纸本与浅色水杯",
    },
    {
        "id": "red_clutter_hard",
        "label_zh": "红橙杂物考场",
        "label_en": "Red Clutter Hard",
        "desc_zh": "紧贴拍缘红橙包装/文件夹/肤色积木（极限抗红轮廓拉爆）",
    },
    {
        "id": "random_dr",
        "label_zh": "花样随机背景",
        "label_en": "Random DR",
        "desc_zh": "与云端训练同源：每次切换随机组合 8 类花样纹理 + 杂物 + 眩光",
    },
)

SIM_BACKGROUND_IDS: tuple[str, ...] = tuple(p["id"] for p in SIM_BACKGROUND_PRESETS)

PROCEDURAL_TEXTURE_STYLES: tuple[str, ...] = (
    "cutting_mat_real",
    "studio_grid",
    "white_glare_desk",
    "warm_wood",
    "marble_terrazzo",
    "high_freq_pattern",
    "colorful_clutter",
    "dark_carbon",
)

# 16 zero-collision visual prop slots declared in both scene_sim_interactive.xml & scene_cn2_direct_grasp.xml
BG_PROP_NAMES: tuple[str, ...] = (
    "bg_desk_right_wood",
    "bg_basket_1",
    "bg_basket_2",
    "bg_basket_3",
    "bg_snack_1",
    "bg_snack_2",
    "bg_stray_white_ball",
    "bg_stray_yellow_ball",
    "bg_pegboard_left",
    "bg_red_box_left",
    "bg_tripod_post",
    "bg_clutter_box_a",
    "bg_clutter_box_b",
    "bg_clutter_cyl_a",
    "bg_clutter_panel_far",
    "bg_hand_capsule",
)


def _quat_z(deg: float) -> np.ndarray:
    a = math.radians(float(deg)) * 0.5
    return np.array([math.cos(a), 0.0, 0.0, math.sin(a)], dtype=np.float64)


def _quat_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg]) * 0.5
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array(
        [
            cx * cy * cz - sx * sy * sz,
            sx * cy * cz + cx * sy * sz,
            cx * sy * cz - sx * cy * sz,
            cx * cy * sz + sx * sy * cz,
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Layer 1: 8 Procedural 512x512 RGB Textures
# ---------------------------------------------------------------------------

def make_procedural_texture(style: str, size: int = 512, rng: np.random.Generator | None = None) -> np.ndarray:
    """Synthesize a crisp RGB uint8 texture of shape (size, size, 3)."""
    if rng is None:
        rng = np.random.default_rng(42)
    s = int(size)
    img = np.zeros((s, s, 3), dtype=np.uint8)

    if style == "cutting_mat_real":
        # Dark green metric cutting mat with dense white cm grid, concentric hexagons, protractor arcs, oval legends
        base = np.array([28, 72, 54], dtype=np.float32) + rng.uniform(-6, 6, 3)
        img[:] = np.clip(base, 14, 96).astype(np.uint8)
        # Subtle micro-grain
        noise = rng.normal(0.0, 2.2, (s, s, 3))
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        # Fine white metric grid + bold 5-cm major grid
        step = max(8, s // 24)
        for i in range(0, s, step):
            thick = 2 if (i // step) % 5 == 0 else 1
            col = (224, 236, 228) if thick == 2 else (142, 176, 158)
            cv2.line(img, (i, 0), (i, s - 1), col, thick, cv2.LINE_AA)
            cv2.line(img, (0, i), (s - 1, i), col, thick, cv2.LINE_AA)
        # Concentric calibration hexagons (10/20/40/60/80/100) matching real cutting mat
        cx, cy = s // 2, s // 2
        for rad in (int(s * 0.08), int(s * 0.14), int(s * 0.22), int(s * 0.30), int(s * 0.38)):
            pts = np.array(
                [
                    [int(cx + rad * math.cos(k * math.pi / 3.0)), int(cy + rad * math.sin(k * math.pi / 3.0))]
                    for k in range(6)
                ],
                dtype=np.int32,
            )
            cv2.polylines(img, [pts], True, (226, 238, 230), 1, cv2.LINE_AA)
        # Protractor arc & angle rays + small oval calibration stamps
        cv2.ellipse(img, (cx, int(s * 0.78)), (int(s * 0.24), int(s * 0.14)), 0, 180, 360, (218, 232, 222), 1, cv2.LINE_AA)
        for deg in (30, 45, 60, 120, 135, 150):
            ang = math.radians(deg)
            x2 = int(cx + math.cos(ang) * s * 0.44)
            y2 = int(cy - math.sin(ang) * s * 0.44)
            cv2.line(img, (cx, cy), (x2, y2), (175, 204, 188), 1, cv2.LINE_AA)
        for ox, oy in ((int(s * 0.16), int(s * 0.18)), (int(s * 0.84), int(s * 0.82))):
            cv2.ellipse(img, (ox, oy), (int(s * 0.06), int(s * 0.03)), 0, 0, 360, (220, 234, 226), 1, cv2.LINE_AA)
        # Border double frame
        m = max(6, s // 40)
        cv2.rectangle(img, (m, m), (s - m, s - m), (235, 244, 238), 2)
        return img

    if style == "studio_grid":
        c1 = np.array([116, 126, 142], dtype=np.uint8)
        c2 = np.array([108, 118, 134], dtype=np.uint8)
        img[:] = c1
        tile = max(16, s // 16)
        for r in range(0, s, tile):
            for c in range(0, s, tile):
                if ((r // tile) + (c // tile)) % 2 == 1:
                    img[r : r + tile, c : c + tile] = c2
        for i in range(0, s, tile):
            cv2.line(img, (i, 0), (i, s - 1), (134, 144, 160), 1)
            cv2.line(img, (0, i), (s - 1, i), (134, 144, 160), 1)
        return img

    if style == "white_glare_desk":
        base = float(rng.uniform(228, 246))
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float32) / float(s)
        # Front-left blown-out glare gradient
        glare = 22.0 * np.exp(-(((xx - 0.25) ** 2) / 0.18 + ((yy - 0.35) ** 2) / 0.22))
        tint = rng.uniform(-5, 5, 3).astype(np.float32)
        arr = base + glare[..., None] + tint[None, None, :] + rng.normal(0.0, 2.0, (s, s, 3))
        img = np.clip(arr, 195, 255).astype(np.uint8)
        # Faint desk seam lines
        cv2.line(img, (0, s // 2), (s - 1, s // 2), (212, 214, 218), 1)
        return img

    if style == "warm_wood":
        # Warm oak / walnut horizontal planks with organic wood grain
        base = np.array([164, 124, 84], dtype=np.float32) + rng.uniform(-18, 18, 3)
        yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
        freq = float(rng.uniform(0.05, 0.12))
        warp = 8.0 * np.sin(xx * 0.015 + float(rng.uniform(0, 6.28))) + 4.0 * np.sin(xx * 0.042)
        grain = np.sin((yy + warp) * freq) * 14.0 + np.sin((yy + warp * 0.5) * freq * 2.7) * 6.0
        arr = base[None, None, :] + grain[..., None] * np.array([1.0, 0.82, 0.62], dtype=np.float32)
        arr += rng.normal(0.0, 2.5, (s, s, 3))
        img = np.clip(arr, 45, 235).astype(np.uint8)
        n_planks = int(rng.integers(4, 8))
        for k in range(1, n_planks):
            py = int(k * s / n_planks)
            cv2.line(img, (0, py), (s - 1, py), (72, 48, 28), 2)
        return img

    if style == "marble_terrazzo":
        base = np.array([218, 215, 208], dtype=np.float32) + rng.uniform(-16, 16, 3)
        img[:] = np.clip(base, 170, 242).astype(np.uint8)
        # Terrazzo stone chips (dark charcoal, warm ochre, soft slate, white quartz)
        palette = [
            (72, 74, 78),
            (156, 134, 108),
            (116, 126, 136),
            (242, 240, 236),
            (182, 118, 96),
            (92, 112, 104),
        ]
        for _ in range(260):
            cx_c = int(rng.integers(0, s))
            cy_c = int(rng.integers(0, s))
            n_v = int(rng.integers(3, 7))
            r_c = float(rng.uniform(3, 14))
            angs = np.sort(rng.uniform(0, 2 * math.pi, n_v))
            pts = np.array([[int(cx_c + r_c * math.cos(a)), int(cy_c + r_c * math.sin(a))] for a in angs], np.int32)
            col = palette[int(rng.integers(0, len(palette)))]
            cv2.fillPoly(img, [pts], col, cv2.LINE_AA)
        img = cv2.GaussianBlur(img, (3, 3), 0.6)
        return img

    if style == "high_freq_pattern":
        mode = int(rng.integers(0, 3))
        c1 = tuple(int(x) for x in rng.integers(150, 245, 3))
        c2 = tuple(int(x) for x in rng.integers(30, 120, 3))
        img[:] = c1
        if mode == 0:
            # Diagonal stripes
            pitch = int(rng.integers(14, 34))
            yy, xx = np.mgrid[0:s, 0:s]
            mask = ((xx + yy) // pitch) % 2 == 0
            img[mask] = c2
        elif mode == 1:
            # Polka dots (including bright white/light circles to stress-test ball discrimination!)
            pitch = int(rng.integers(24, 48))
            rad = max(5, int(pitch * rng.uniform(0.22, 0.36)))
            for y in range(pitch // 2, s, pitch):
                for x in range(pitch // 2, s, pitch):
                    cv2.circle(img, (x, y), rad, c2, -1, cv2.LINE_AA)
        else:
            # High-freq checkerboard
            pitch = int(rng.integers(10, 26))
            yy, xx = np.mgrid[0:s, 0:s]
            mask = ((xx // pitch) + (yy // pitch)) % 2 == 0
            img[mask] = c2
        return img

    if style == "colorful_clutter":
        # Multi-colored tablecloth / technical blueprint / packaging graphics (includes orange/red/white patches)
        bg = rng.integers(60, 210, 3).astype(np.uint8)
        img[:] = bg
        for _ in range(42):
            x0 = int(rng.integers(-30, s))
            y0 = int(rng.integers(-30, s))
            w0 = int(rng.integers(24, 140))
            h0 = int(rng.integers(20, 120))
            col = tuple(int(x) for x in rng.integers(20, 250, 3))
            cv2.rectangle(img, (x0, y0), (x0 + w0, y0 + h0), col, -1)
        for _ in range(18):
            cx_c = int(rng.integers(0, s))
            cy_c = int(rng.integers(0, s))
            rad = int(rng.integers(8, 36))
            col = tuple(int(x) for x in rng.integers(160, 255, 3))
            cv2.circle(img, (cx_c, cy_c), rad, col, -1, cv2.LINE_AA)
        return img

    # "dark_carbon" (default fallback)
    img[:] = (26, 28, 32)
    yy, xx = np.mgrid[0:s, 0:s]
    weave = (((xx // 6) + (yy // 6)) % 2 == 0).astype(np.uint8)
    img[weave > 0] = (40, 44, 50)
    img[((xx % 6) == 0) | ((yy % 6) == 0)] = (18, 20, 24)
    return img


def _upload_tex_to_model(
    model: mujoco.MjModel,
    tex_name: str,
    rgb_img: np.ndarray,
    renderers: Sequence[mujoco.Renderer] = (),
) -> None:
    """Write RGB uint8 image into model.tex_data and hot-upload to all live MuJoCo Renderers."""
    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, tex_name)
    if tid < 0:
        return
    h = int(model.tex_height[tid])
    w = int(model.tex_width[tid])
    nch = int(model.tex_nchannel[tid])
    adr = int(model.tex_adr[tid])
    if h <= 0 or w <= 0 or nch < 3:
        return
    # Skyboxes store 6 stacked faces (h == 6*w); tile or resize appropriately
    resized = cv2.resize(rgb_img, (w, h), interpolation=cv2.INTER_AREA)
    if nch == 4:
        alpha = np.full((h, w, 1), 255, dtype=np.uint8)
        resized = np.concatenate([resized, alpha], axis=2)
    flat = np.ascontiguousarray(resized[..., :nch], dtype=np.uint8).ravel()
    model.tex_data[adr : adr + flat.size] = flat
    for ren in renderers:
        if ren is None:
            continue
        try:
            if hasattr(ren, "_gl_context") and ren._gl_context is not None:
                ren._gl_context.make_current()
            if hasattr(ren, "_mjr_context") and ren._mjr_context is not None:
                mujoco.mjr_uploadTexture(model, ren._mjr_context, tid)
        except Exception:
            pass


def _upload_skybox_gradient(
    model: mujoco.MjModel,
    rgb_top: tuple[float, float, float],
    rgb_bot: tuple[float, float, float],
    renderers: Sequence[mujoco.Renderer] = (),
) -> None:
    tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "skybox")
    if tid < 0:
        return
    h = int(model.tex_height[tid])
    w = int(model.tex_width[tid])
    # Each skybox face is w x w stacked vertically (6 faces -> h = 6*w) or 1 face
    n_faces = max(1, h // max(1, w))
    face_h = h // n_faces
    t = np.linspace(0.0, 1.0, face_h, dtype=np.float32)[:, None, None]
    c_top = np.array(rgb_top, dtype=np.float32)[None, None, :]
    c_bot = np.array(rgb_bot, dtype=np.float32)[None, None, :]
    face = np.clip((c_top * (1.0 - t) + c_bot * t) * 255.0, 0, 255).astype(np.uint8)
    face = np.broadcast_to(face, (face_h, w, 3)).copy()
    full = np.vstack([face] * n_faces)
    if full.shape[0] != h:
        full = cv2.resize(full, (w, h), interpolation=cv2.INTER_LINEAR)
    _upload_tex_to_model(model, "skybox", full, renderers=renderers)


def _set_geom(
    model: mujoco.MjModel,
    name: str,
    *,
    pos: Sequence[float] | None = None,
    size: Sequence[float] | None = None,
    rgba: Sequence[float] | None = None,
    quat: Sequence[float] | None = None,
    visible: bool = True,
) -> None:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if gid < 0:
        return
    if not visible:
        model.geom_pos[gid] = np.array([0.0, 0.0, -5.0], dtype=np.float64)
        model.geom_rgba[gid] = np.array([0.5, 0.5, 0.5, 0.0], dtype=np.float32)
        return
    if pos is not None:
        model.geom_pos[gid] = np.asarray(pos, dtype=np.float64)
    if size is not None:
        sz = np.asarray(size, dtype=np.float64)
        model.geom_size[gid, : len(sz)] = sz
    if quat is not None:
        q = np.asarray(quat, dtype=np.float64)
        n = float(np.linalg.norm(q))
        model.geom_quat[gid] = q / max(1e-9, n)
    if rgba is not None:
        model.geom_rgba[gid] = np.asarray(rgba, dtype=np.float32)


def _set_light(
    model: mujoco.MjModel,
    name: str,
    *,
    pos: Sequence[float],
    direction: Sequence[float],
    diffuse: Sequence[float],
    specular: Sequence[float],
    active: bool = True,
) -> None:
    lid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, name)
    if lid < 0:
        return
    model.light_pos[lid] = np.asarray(pos, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    model.light_dir[lid] = d / max(1e-9, float(np.linalg.norm(d)))
    if active:
        model.light_diffuse[lid] = np.asarray(diffuse, dtype=np.float32)
        model.light_specular[lid] = np.asarray(specular, dtype=np.float32)
    else:
        model.light_diffuse[lid] = np.zeros(3, dtype=np.float32)
        model.light_specular[lid] = np.zeros(3, dtype=np.float32)


def _set_mat_style(
    model: mujoco.MjModel,
    mat_name: str,
    *,
    rgba: Sequence[float] | None = None,
    roughness: float | None = None,
    specular: float | None = None,
    reflectance: float | None = None,
    texrepeat: tuple[float, float] | None = None,
) -> None:
    mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_name)
    if mid < 0:
        return
    if rgba is not None:
        model.mat_rgba[mid] = np.asarray(rgba, dtype=np.float32)
    if roughness is not None:
        model.mat_roughness[mid] = float(roughness)
    if specular is not None:
        model.mat_specular[mid] = float(specular)
    if reflectance is not None:
        model.mat_reflectance[mid] = float(reflectance)
    if texrepeat is not None:
        model.mat_texrepeat[mid] = np.asarray(texrepeat, dtype=np.float32)


def _hide_all_bg_props(model: mujoco.MjModel) -> None:
    for name in BG_PROP_NAMES:
        _set_geom(model, name, visible=False)


def _set_work_pad(model: mujoco.MjModel, *, visible: bool, pos=(0.26, 0.0, 0.0010), size=(0.32, 0.22, 0.0010)) -> None:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "work_pad")
    if gid >= 0:
        if visible:
            model.geom_pos[gid] = np.asarray(pos, dtype=np.float64)
            model.geom_size[gid] = np.asarray(size, dtype=np.float64)
        else:
            model.geom_pos[gid] = np.array([0.0, 0.0, -5.0], dtype=np.float64)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "work_pad_border")
    if bid >= 0:
        if visible:
            model.geom_pos[bid] = np.array([pos[0], pos[1], 0.0004], dtype=np.float64)
            model.geom_size[bid] = np.array([size[0] + 0.005, size[1] + 0.005, 0.0004], dtype=np.float64)
        else:
            model.geom_pos[bid] = np.array([0.0, 0.0, -5.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Layer 2: 6 Live Switchable SIM Presets + Random DR Engine
# ---------------------------------------------------------------------------

def apply_background_preset(
    model: mujoco.MjModel,
    preset: str = "studio_clean",
    *,
    renderers: Sequence[mujoco.Renderer] = (),
    rng: np.random.Generator | None = None,
    include_hand_prob: float = 0.0,
) -> dict[str, Any]:
    """Apply a named background preset or procedural DR scene directly to a live MuJoCo model.

    All 16 background props have `contype="0" conaffinity="0"`, so switching backgrounds at runtime
    has ZERO effect on MuJoCo contact dynamics, ball physics, or servo control!
    """
    if rng is None:
        rng = np.random.default_rng()
    pid = str(preset or "studio_clean").strip().lower()
    if pid not in SIM_BACKGROUND_IDS:
        pid = "studio_clean"

    _hide_all_bg_props(model)

    # Identify desk & pad texture names across both scene_sim_interactive.xml and scene_cn2_direct_grasp.xml
    desk_tex = "studio_grid" if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, "studio_grid") >= 0 else "desk_grid"
    desk_mat = "studio_mat" if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, "studio_mat") >= 0 else "desk_mat"
    pad_tex = "bg_pad_tex"
    pad_mat = "pad_mat"

    if pid == "studio_clean":
        _upload_tex_to_model(model, desk_tex, make_procedural_texture("studio_grid", 512, np.random.default_rng(1)), renderers)
        _set_mat_style(model, desk_mat, rgba=(1.0, 1.0, 1.0, 1.0), roughness=0.86, specular=0.05, reflectance=0.03, texrepeat=(24, 24))
        pad_rgb = np.full((256, 256, 3), (64, 76, 92), dtype=np.uint8)
        _upload_tex_to_model(model, pad_tex, pad_rgb, renderers)
        _set_mat_style(model, pad_mat, rgba=(1.0, 1.0, 1.0, 1.0), roughness=0.90, specular=0.04, texrepeat=(1, 1))
        _set_work_pad(model, visible=True, pos=(0.23, 0.0, 0.0008), size=(0.31, 0.22, 0.0008))
        _upload_skybox_gradient(model, (0.24, 0.28, 0.34), (0.14, 0.17, 0.22), renderers)
        _set_light(model, "key_light", pos=(0.50, -0.55, 1.40), direction=(-0.25, 0.35, -0.90), diffuse=(0.62, 0.61, 0.59), specular=(0.22, 0.22, 0.22), active=True)
        _set_light(model, "fill_light", pos=(-0.55, 0.65, 1.15), direction=(0.38, -0.45, -0.80), diffuse=(0.22, 0.25, 0.30), specular=(0.06, 0.06, 0.08), active=True)
        _set_light(model, "glare_light", pos=(0.45, 0.35, 0.60), direction=(-0.2, -0.3, -0.9), diffuse=(0.0, 0.0, 0.0), specular=(0.0, 0.0, 0.0), active=False)
        _set_mat_style(model, "cn2_rubber_mat", rgba=(0.86, 0.11, 0.10, 1.0), roughness=0.40, specular=0.24)
        return {"preset": pid, "desk_style": "studio_grid", "pad_style": "slate_clean", "n_props": 0}

    if pid == "real_workbench":
        # 1:1 studio replica of user's real desk observed on /dev/video4 (wrist) & /dev/video6 (top):
        #  - Dark green metric cutting mat with dense white grid + concentric hexagons
        #  - Exposed warm wood tabletop on right, dark carbon/pegboard on left
        #  - 3 bright white perforated storage baskets directly along far (+x) mat rim with beige/orange snack packets
        #  - Real stray 40 mm white ping-pong ball sitting on desk right between white baskets + yellow pickleball behind
        #  - Dark red/pink box + black tripod/boom stand on left
        #  - Strong front-left linear LED desk lamp washing left half of mat & baskets into blown-out white glare!
        rng_fix = np.random.default_rng(20261209)
        _upload_tex_to_model(model, desk_tex, make_procedural_texture("warm_wood", 512, rng_fix), renderers)
        _set_mat_style(model, desk_mat, rgba=(0.95, 0.90, 0.84, 1.0), roughness=0.72, specular=0.14, reflectance=0.04, texrepeat=(14, 14))
        _upload_tex_to_model(model, pad_tex, make_procedural_texture("cutting_mat_real", 512, rng_fix), renderers)
        _set_mat_style(model, pad_mat, rgba=(1.0, 1.0, 1.0, 1.0), roughness=0.58, specular=0.32, texrepeat=(1, 1))
        _set_work_pad(model, visible=True, pos=(0.24, 0.02, 0.0012), size=(0.30, 0.23, 0.0012))
        _upload_skybox_gradient(model, (0.34, 0.35, 0.37), (0.18, 0.19, 0.21), renderers)

        # Exposed warm oak strip & translucent organizer on the right (-y)
        _set_geom(model, "bg_desk_right_wood", pos=(0.26, -0.38, 0.0015), size=(0.34, 0.16, 0.0015), rgba=(0.76, 0.60, 0.42, 1.0), quat=_quat_z(0))
        # Three bright white perforated storage baskets lined along far (+x) edge of cutting mat
        _set_geom(model, "bg_basket_1", pos=(0.61, -0.19, 0.068), size=(0.072, 0.088, 0.068), rgba=(0.97, 0.97, 0.96, 1.0), quat=_quat_z(-4))
        _set_geom(model, "bg_basket_2", pos=(0.62, 0.01, 0.070), size=(0.075, 0.090, 0.070), rgba=(0.98, 0.98, 0.97, 1.0), quat=_quat_z(2))
        _set_geom(model, "bg_basket_3", pos=(0.60, 0.21, 0.068), size=(0.072, 0.088, 0.068), rgba=(0.99, 0.99, 0.98, 1.0), quat=_quat_z(6))
        # Glossy beige & orange snack packets peeking out of the white baskets
        _set_geom(model, "bg_snack_1", pos=(0.61, 0.02, 0.145), size=(0.048, 0.065, 0.028), rgba=(0.92, 0.52, 0.20, 1.0), quat=_quat_xyz(8, -12, 15))
        _set_geom(model, "bg_snack_2", pos=(0.60, 0.20, 0.140), size=(0.052, 0.060, 0.024), rgba=(0.92, 0.85, 0.72, 1.0), quat=_quat_xyz(-6, 10, -10))
        # Real stray white ping-pong ball resting between baskets 1 & 2 + yellow pickleball behind!
        _set_geom(model, "bg_stray_white_ball", pos=(0.515, -0.095, 0.020), size=(0.020, 0.020, 0.020), rgba=(0.98, 0.98, 0.97, 1.0))
        _set_geom(model, "bg_stray_yellow_ball", pos=(0.68, -0.09, 0.036), size=(0.036, 0.036, 0.036), rgba=(0.95, 0.86, 0.16, 1.0))
        # Left (+y) matte black pegboard, dark red/pink glossy packaging, and black tripod boom arm
        _set_geom(model, "bg_pegboard_left", pos=(0.30, 0.42, 0.20), size=(0.36, 0.012, 0.20), rgba=(0.11, 0.11, 0.13, 1.0), quat=_quat_z(0))
        _set_geom(model, "bg_red_box_left", pos=(0.32, 0.29, 0.042), size=(0.065, 0.048, 0.042), rgba=(0.68, 0.14, 0.24, 1.0), quat=_quat_z(12))
        _set_geom(model, "bg_tripod_post", pos=(0.48, 0.30, 0.15), size=(0.014, 0.15, 0.014), rgba=(0.12, 0.12, 0.14, 1.0), quat=_quat_xyz(12, -8, 0))
        # Right (-y) translucent organizer & blue/white pack
        _set_geom(model, "bg_clutter_box_a", pos=(0.44, -0.34, 0.045), size=(0.065, 0.055, 0.045), rgba=(0.86, 0.88, 0.90, 0.92), quat=_quat_z(-10))
        _set_geom(model, "bg_clutter_box_b", pos=(0.30, -0.33, 0.030), size=(0.055, 0.040, 0.030), rgba=(0.24, 0.48, 0.78, 1.0), quat=_quat_z(18))

        # Strong front-left linear LED desk lamp creating realistic glare gradient (bright left, warm shadow right)
        _set_light(model, "key_light", pos=(0.42, 0.44, 0.82), direction=(-0.18, -0.42, -0.88), diffuse=(0.76, 0.76, 0.78), specular=(0.42, 0.42, 0.45), active=True)
        _set_light(model, "fill_light", pos=(0.15, -0.55, 1.05), direction=(0.10, 0.45, -0.88), diffuse=(0.22, 0.20, 0.18), specular=(0.06, 0.06, 0.06), active=True)
        _set_light(model, "glare_light", pos=(0.48, 0.30, 0.56), direction=(-0.22, -0.38, -0.90), diffuse=(0.48, 0.49, 0.52), specular=(0.58, 0.58, 0.60), active=True)
        _set_mat_style(model, "cn2_rubber_mat", rgba=(0.86, 0.11, 0.10, 1.0), roughness=0.34, specular=0.36)
        return {"preset": pid, "desk_style": "warm_wood", "pad_style": "cutting_mat_real", "n_props": 12}

    if pid == "white_desk_glare":
        rng_fix = np.random.default_rng(20261210)
        _upload_tex_to_model(model, desk_tex, make_procedural_texture("white_glare_desk", 512, rng_fix), renderers)
        _set_mat_style(model, desk_mat, rgba=(1.0, 1.0, 1.0, 1.0), roughness=0.45, specular=0.45, reflectance=0.10, texrepeat=(8, 8))
        _set_work_pad(model, visible=False)
        _upload_skybox_gradient(model, (0.86, 0.88, 0.90), (0.72, 0.74, 0.78), renderers)
        # Bright white wall & white boxes + stray desk white ball right behind blade
        _set_geom(model, "bg_clutter_panel_far", pos=(0.78, 0.0, 0.26), size=(0.015, 0.65, 0.28), rgba=(0.96, 0.96, 0.97, 1.0), quat=_quat_z(0))
        _set_geom(model, "bg_basket_1", pos=(0.56, -0.14, 0.060), size=(0.065, 0.080, 0.060), rgba=(0.98, 0.98, 0.99, 1.0), quat=_quat_z(5))
        _set_geom(model, "bg_basket_2", pos=(0.58, 0.16, 0.065), size=(0.070, 0.085, 0.065), rgba=(0.97, 0.98, 0.99, 1.0), quat=_quat_z(-6))
        _set_geom(model, "bg_stray_white_ball", pos=(0.52, 0.02, 0.020), size=(0.020, 0.020, 0.020), rgba=(0.99, 0.99, 0.99, 1.0))
        _set_geom(model, "bg_clutter_cyl_a", pos=(0.44, 0.24, 0.055), size=(0.038, 0.055, 0.038), rgba=(0.96, 0.96, 0.95, 1.0))
        # Harsh overhead + oblique glare
        _set_light(model, "key_light", pos=(0.32, 0.15, 0.95), direction=(-0.08, -0.10, -0.98), diffuse=(0.86, 0.86, 0.88), specular=(0.62, 0.62, 0.65), active=True)
        _set_light(model, "fill_light", pos=(-0.30, -0.40, 1.00), direction=(0.25, 0.30, -0.90), diffuse=(0.42, 0.43, 0.46), specular=(0.25, 0.25, 0.25), active=True)
        _set_light(model, "glare_light", pos=(0.46, -0.10, 0.52), direction=(-0.22, 0.05, -0.96), diffuse=(0.55, 0.55, 0.58), specular=(0.75, 0.75, 0.78), active=True)
        _set_mat_style(model, "cn2_rubber_mat", rgba=(0.86, 0.14, 0.13, 1.0), roughness=0.22, specular=0.58)
        return {"preset": pid, "desk_style": "white_glare_desk", "pad_style": "none", "n_props": 5}

    if pid == "warm_wood_home":
        rng_fix = np.random.default_rng(20261211)
        _upload_tex_to_model(model, desk_tex, make_procedural_texture("warm_wood", 512, rng_fix), renderers)
        _set_mat_style(model, desk_mat, rgba=(1.0, 0.95, 0.88, 1.0), roughness=0.68, specular=0.16, reflectance=0.04, texrepeat=(10, 10))
        _set_work_pad(model, visible=False)
        _upload_skybox_gradient(model, (0.48, 0.40, 0.32), (0.26, 0.20, 0.15), renderers)
        # Notebook, ceramic mug, warm bookshelf wall
        _set_geom(model, "bg_clutter_box_a", pos=(0.50, -0.18, 0.012), size=(0.095, 0.125, 0.012), rgba=(0.94, 0.91, 0.83, 1.0), quat=_quat_z(16))
        _set_geom(model, "bg_clutter_cyl_a", pos=(0.48, 0.22, 0.052), size=(0.040, 0.052, 0.040), rgba=(0.92, 0.88, 0.80, 1.0))
        _set_geom(model, "bg_clutter_box_b", pos=(0.62, 0.06, 0.055), size=(0.065, 0.110, 0.055), rgba=(0.56, 0.40, 0.26, 1.0), quat=_quat_z(-8))
        _set_geom(model, "bg_clutter_panel_far", pos=(0.82, 0.0, 0.24), size=(0.018, 0.70, 0.25), rgba=(0.76, 0.68, 0.56, 1.0), quat=_quat_z(0))
        # Warm 3000K indoor lighting
        _set_light(model, "key_light", pos=(0.52, -0.45, 1.05), direction=(-0.28, 0.32, -0.90), diffuse=(0.78, 0.64, 0.46), specular=(0.24, 0.20, 0.16), active=True)
        _set_light(model, "fill_light", pos=(-0.40, 0.55, 1.10), direction=(0.30, -0.40, -0.85), diffuse=(0.30, 0.24, 0.18), specular=(0.08, 0.06, 0.05), active=True)
        _set_light(model, "glare_light", pos=(0.40, 0.30, 0.65), direction=(-0.15, -0.25, -0.95), diffuse=(0.18, 0.14, 0.10), specular=(0.16, 0.14, 0.10), active=True)
        _set_mat_style(model, "cn2_rubber_mat", rgba=(0.86, 0.11, 0.10, 1.0), roughness=0.40, specular=0.24)
        return {"preset": pid, "desk_style": "warm_wood", "pad_style": "none", "n_props": 4}

    if pid == "red_clutter_hard":
        rng_fix = np.random.default_rng(20261212)
        _upload_tex_to_model(model, desk_tex, make_procedural_texture("colorful_clutter", 512, rng_fix), renderers)
        _set_mat_style(model, desk_mat, rgba=(1.0, 1.0, 1.0, 1.0), roughness=0.76, specular=0.14, reflectance=0.03, texrepeat=(12, 12))
        _set_work_pad(model, visible=False)
        _upload_skybox_gradient(model, (0.45, 0.24, 0.24), (0.24, 0.14, 0.15), renderers)
        # Adversarial red/orange/skin-tone objects right around the blade silhouette + white stray ball!
        _set_geom(model, "bg_red_box_left", pos=(0.45, 0.20, 0.055), size=(0.085, 0.065, 0.055), rgba=(0.86, 0.14, 0.14, 1.0), quat=_quat_z(14))
        _set_geom(model, "bg_clutter_box_a", pos=(0.46, -0.20, 0.050), size=(0.080, 0.065, 0.050), rgba=(0.90, 0.34, 0.12, 1.0), quat=_quat_z(-12))
        _set_geom(model, "bg_clutter_box_b", pos=(0.56, 0.00, 0.065), size=(0.075, 0.120, 0.065), rgba=(0.82, 0.16, 0.22, 1.0), quat=_quat_z(4))
        _set_geom(model, "bg_clutter_cyl_a", pos=(0.38, -0.25, 0.065), size=(0.042, 0.065, 0.042), rgba=(0.88, 0.62, 0.48, 1.0))
        _set_geom(model, "bg_basket_1", pos=(0.58, -0.22, 0.065), size=(0.065, 0.075, 0.065), rgba=(0.97, 0.96, 0.95, 1.0), quat=_quat_z(-8))
        _set_geom(model, "bg_stray_white_ball", pos=(0.50, -0.14, 0.020), size=(0.020, 0.020, 0.020), rgba=(0.98, 0.98, 0.98, 1.0))
        _set_geom(model, "bg_clutter_panel_far", pos=(0.76, 0.0, 0.24), size=(0.015, 0.65, 0.26), rgba=(0.78, 0.24, 0.20, 1.0), quat=_quat_z(0))
        _set_light(model, "key_light", pos=(0.48, -0.35, 1.10), direction=(-0.22, 0.25, -0.92), diffuse=(0.74, 0.70, 0.68), specular=(0.30, 0.28, 0.28), active=True)
        _set_light(model, "fill_light", pos=(-0.45, 0.50, 1.05), direction=(0.35, -0.35, -0.85), diffuse=(0.28, 0.26, 0.28), specular=(0.10, 0.10, 0.10), active=True)
        _set_light(model, "glare_light", pos=(0.45, 0.25, 0.60), direction=(-0.20, -0.25, -0.92), diffuse=(0.32, 0.30, 0.30), specular=(0.35, 0.35, 0.35), active=True)
        _set_mat_style(model, "cn2_rubber_mat", rgba=(0.86, 0.11, 0.10, 1.0), roughness=0.38, specular=0.28)
        return {"preset": pid, "desk_style": "colorful_clutter", "pad_style": "none", "n_props": 7}

    # "random_dr": Full 5-layer flower-pattern background DR (identical to cloud Vision V3 training!)
    desk_style = str(PROCEDURAL_TEXTURE_STYLES[int(rng.integers(0, len(PROCEDURAL_TEXTURE_STYLES)))])
    _upload_tex_to_model(model, desk_tex, make_procedural_texture(desk_style, 512, rng), renderers)
    rep = float(rng.uniform(6.0, 26.0))
    _set_mat_style(
        model,
        desk_mat,
        rgba=tuple(float(x) for x in rng.uniform(0.84, 1.0, 3)) + (1.0,),
        roughness=float(rng.uniform(0.35, 0.92)),
        specular=float(rng.uniform(0.04, 0.45)),
        reflectance=float(rng.uniform(0.01, 0.10)),
        texrepeat=(rep, rep),
    )

    use_pad = bool(rng.random() < 0.60)
    pad_style = "none"
    if use_pad:
        pad_style = str(PROCEDURAL_TEXTURE_STYLES[int(rng.integers(0, len(PROCEDURAL_TEXTURE_STYLES)))])
        _upload_tex_to_model(model, pad_tex, make_procedural_texture(pad_style, 512, rng), renderers)
        _set_mat_style(
            model,
            pad_mat,
            rgba=(1.0, 1.0, 1.0, 1.0),
            roughness=float(rng.uniform(0.45, 0.90)),
            specular=float(rng.uniform(0.05, 0.38)),
            texrepeat=(1, 1),
        )
        _set_work_pad(
            model,
            visible=True,
            pos=(float(rng.uniform(0.20, 0.28)), float(rng.uniform(-0.04, 0.04)), 0.0011),
            size=(float(rng.uniform(0.26, 0.34)), float(rng.uniform(0.18, 0.25)), 0.0011),
        )
    else:
        _set_work_pad(model, visible=False)

    # Randomized skybox (dark studio -> bright office -> warm room)
    sky_v = float(rng.uniform(0.16, 0.84))
    sky_top = tuple(float(np.clip(sky_v + rng.uniform(-0.08, 0.08), 0.08, 0.94)) for _ in range(3))
    sky_bot = tuple(float(np.clip(sky_v * 0.65 + rng.uniform(-0.06, 0.06), 0.05, 0.82)) for _ in range(3))
    _upload_skybox_gradient(model, sky_top, sky_bot, renderers)

    n_props = 0
    # 1. White storage baskets cluster (65% prob)
    if rng.random() < 0.65:
        for i, bname in enumerate(("bg_basket_1", "bg_basket_2", "bg_basket_3")):
            if rng.random() < 0.78:
                bx = float(rng.uniform(0.54, 0.68))
                by = float(-0.20 + i * 0.20 + rng.uniform(-0.05, 0.05))
                bh = float(rng.uniform(0.045, 0.090))
                w_tone = float(rng.uniform(0.88, 0.99))
                _set_geom(
                    model,
                    bname,
                    pos=(bx, by, bh),
                    size=(float(rng.uniform(0.055, 0.085)), float(rng.uniform(0.065, 0.098)), bh),
                    rgba=(w_tone, w_tone, float(np.clip(w_tone + rng.uniform(-0.03, 0.02), 0.80, 1.0)), 1.0),
                    quat=_quat_z(float(rng.uniform(-22, 22))),
                )
                n_props += 1
        if rng.random() < 0.65:
            _set_geom(
                model,
                "bg_snack_1",
                pos=(float(rng.uniform(0.55, 0.66)), float(rng.uniform(-0.18, 0.18)), float(rng.uniform(0.12, 0.16))),
                size=(0.045, 0.060, 0.025),
                rgba=tuple(float(x) for x in rng.uniform(0.2, 0.96, 3)) + (1.0,),
                quat=_quat_xyz(float(rng.uniform(-15, 15)), float(rng.uniform(-15, 15)), float(rng.uniform(-35, 35))),
            )
            n_props += 1

    # 2. Stray desk white ping-pong ball (55% prob — hard negative trap!) & yellow ball (40%)
    if rng.random() < 0.55:
        _set_geom(
            model,
            "bg_stray_white_ball",
            pos=(float(rng.uniform(0.46, 0.62)), float(rng.uniform(-0.24, 0.24)), 0.020),
            size=(0.020, 0.020, 0.020),
            rgba=(float(rng.uniform(0.92, 0.99)), float(rng.uniform(0.92, 0.99)), float(rng.uniform(0.90, 0.99)), 1.0),
        )
        n_props += 1
    if rng.random() < 0.40:
        _set_geom(
            model,
            "bg_stray_yellow_ball",
            pos=(float(rng.uniform(0.52, 0.72)), float(rng.uniform(-0.26, 0.26)), 0.034),
            size=(0.034, 0.034, 0.034),
            rgba=(0.95, float(rng.uniform(0.76, 0.90)), float(rng.uniform(0.10, 0.25)), 1.0),
        )
        n_props += 1

    # 3. Red/orange/colorful clutter boxes & vertical poles
    if rng.random() < 0.55:
        _set_geom(
            model,
            "bg_red_box_left",
            pos=(float(rng.uniform(0.28, 0.55)), float(rng.choice([-1, 1]) * rng.uniform(0.22, 0.36)), 0.045),
            size=(float(rng.uniform(0.05, 0.09)), float(rng.uniform(0.04, 0.08)), float(rng.uniform(0.03, 0.07))),
            rgba=(float(rng.uniform(0.60, 0.92)), float(rng.uniform(0.08, 0.32)), float(rng.uniform(0.08, 0.30)), 1.0),
            quat=_quat_z(float(rng.uniform(-35, 35))),
        )
        n_props += 1
    for cname in ("bg_clutter_box_a", "bg_clutter_box_b"):
        if rng.random() < 0.60:
            ch = float(rng.uniform(0.025, 0.080))
            _set_geom(
                model,
                cname,
                pos=(float(rng.uniform(0.32, 0.68)), float(rng.uniform(-0.36, 0.36)), ch),
                size=(float(rng.uniform(0.04, 0.10)), float(rng.uniform(0.04, 0.10)), ch),
                rgba=tuple(float(x) for x in rng.uniform(0.10, 0.96, 3)) + (1.0,),
                quat=_quat_z(float(rng.uniform(-45, 45))),
            )
            n_props += 1
    if rng.random() < 0.50:
        _set_geom(
            model,
            "bg_clutter_cyl_a",
            pos=(float(rng.uniform(0.38, 0.62)), float(rng.choice([-1, 1]) * rng.uniform(0.20, 0.34)), 0.055),
            size=(float(rng.uniform(0.025, 0.050)), float(rng.uniform(0.040, 0.080)), 0.035),
            rgba=tuple(float(x) for x in rng.uniform(0.15, 0.96, 3)) + (1.0,),
        )
        n_props += 1
    if rng.random() < 0.50:
        _set_geom(
            model,
            "bg_pegboard_left",
            pos=(0.32, float(rng.choice([-1, 1]) * rng.uniform(0.38, 0.52)), 0.20),
            size=(0.38, 0.015, 0.22),
            rgba=tuple(float(x) for x in rng.uniform(0.08, 0.90, 3)) + (1.0,),
            quat=_quat_z(float(rng.uniform(-8, 8))),
        )
        n_props += 1
    if rng.random() < 0.45:
        _set_geom(
            model,
            "bg_clutter_panel_far",
            pos=(float(rng.uniform(0.72, 0.92)), 0.0, 0.24),
            size=(0.015, 0.68, 0.28),
            rgba=tuple(float(x) for x in rng.uniform(0.12, 0.95, 3)) + (1.0,),
            quat=_quat_z(float(rng.uniform(-10, 10))),
        )
        n_props += 1

    # 4. Optional skin-toned human dropper hand capsule near blade rim (training DR only!)
    if include_hand_prob > 0.0 and rng.random() < include_hand_prob:
        side = float(rng.choice([-1.0, 1.0]))
        skin = (float(rng.uniform(0.72, 0.92)), float(rng.uniform(0.52, 0.72)), float(rng.uniform(0.40, 0.60)), 1.0)
        _set_geom(
            model,
            "bg_hand_capsule",
            pos=(float(rng.uniform(0.28, 0.46)), side * float(rng.uniform(0.08, 0.20)), float(rng.uniform(0.24, 0.36))),
            size=(float(rng.uniform(0.022, 0.036)), float(rng.uniform(0.06, 0.11)), 0.025),
            rgba=skin,
            quat=_quat_xyz(float(rng.uniform(-50, 50)), float(rng.uniform(35, 80)), float(rng.uniform(-30, 30))),
        )
        n_props += 1

    # Randomized lighting (cool LED, 3000K warm lamp, strong directional glare, dim evening)
    temp = float(rng.uniform(-0.18, 0.20))  # >0 warm, <0 cool
    k_int = float(rng.uniform(0.42, 0.92))
    k_diff = (
        float(np.clip(k_int * (1.0 + 0.4 * max(0.0, temp)), 0.2, 1.1)),
        float(np.clip(k_int * (1.0 - 0.1 * abs(temp)), 0.2, 1.05)),
        float(np.clip(k_int * (1.0 - 0.5 * temp), 0.18, 1.1)),
    )
    _set_light(
        model,
        "key_light",
        pos=(float(rng.uniform(0.15, 0.65)), float(rng.uniform(-0.60, 0.60)), float(rng.uniform(0.75, 1.45))),
        direction=(float(rng.uniform(-0.35, 0.20)), float(rng.uniform(-0.45, 0.45)), -0.90),
        diffuse=k_diff,
        specular=tuple(float(x * rng.uniform(0.25, 0.75)) for x in k_diff),
        active=True,
    )
    _set_light(
        model,
        "fill_light",
        pos=(float(rng.uniform(-0.55, 0.20)), float(rng.uniform(-0.60, 0.60)), float(rng.uniform(0.80, 1.35))),
        direction=(0.25, float(rng.uniform(-0.35, 0.35)), -0.85),
        diffuse=tuple(float(rng.uniform(0.14, 0.42)) for _ in range(3)),
        specular=(0.08, 0.08, 0.08),
        active=True,
    )
    glare_on = bool(rng.random() < 0.65)
    g_int = float(rng.uniform(0.30, 0.72)) if glare_on else 0.0
    _set_light(
        model,
        "glare_light",
        pos=(float(rng.uniform(0.30, 0.60)), float(rng.uniform(-0.40, 0.40)), float(rng.uniform(0.45, 0.75))),
        direction=(float(rng.uniform(-0.3, 0.1)), float(rng.uniform(-0.4, 0.4)), -0.92),
        diffuse=(g_int, g_int, g_int * 1.03),
        specular=(g_int * 1.1, g_int * 1.1, g_int * 1.1),
        active=glare_on,
    )
    # Mild red-rubber specular/color DR (matching real rubber wear & lighting)
    _set_mat_style(
        model,
        "cn2_rubber_mat",
        rgba=(
            float(rng.uniform(0.76, 0.94)),
            float(rng.uniform(0.08, 0.17)),
            float(rng.uniform(0.07, 0.16)),
            1.0,
        ),
        roughness=float(rng.uniform(0.20, 0.56)),
        specular=float(rng.uniform(0.14, 0.55)),
    )
    return {"preset": pid, "desk_style": desk_style, "pad_style": pad_style, "n_props": n_props}


# ---------------------------------------------------------------------------
# Layer 3: MuJoCo Segmentation Foreground Compositing onto Sanitized Real Photos
# ---------------------------------------------------------------------------

def get_foreground_geom_ids(model: mujoco.MjModel) -> set[int]:
    """Return geom IDs belonging to SO-101 robot, CN-2 paddle, and the active ping-pong ball."""
    fg: set[int] = set()
    bg_set = set(BG_PROP_NAMES) | {"desk", "work_pad", "work_pad_border", "cradle_base", "cradle_rail_l", "cradle_rail_r", "cradle_lip_l", "cradle_lip_r", "cradle_stop"}
    for gid in range(int(model.ngeom)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if name in bg_set:
            continue
        bid = int(model.geom_bodyid[gid])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if bname in ("world", "paddle_cradle"):
            continue
        fg.add(gid)
    return fg


def composite_real_background(
    rgb: np.ndarray,
    seg: np.ndarray,
    fg_geom_ids: set[int],
    bg_images: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Alpha-composite MuJoCo foreground (robot + CN-2 paddle + ball) onto a sanitized real desk photo."""
    if not bg_images:
        return rgb
    h, w = rgb.shape[:2]
    src = bg_images[int(rng.integers(0, len(bg_images)))]
    sh, sw = src.shape[:2]
    # Random crop + flip + slight exposure/color jitter of real desk background
    scale = float(rng.uniform(0.65, 1.0))
    ch = max(32, int(round(sh * scale)))
    cw = max(32, int(round(sw * scale)))
    y0 = int(rng.integers(0, max(1, sh - ch + 1)))
    x0 = int(rng.integers(0, max(1, sw - cw + 1)))
    crop = src[y0 : y0 + ch, x0 : x0 + cw]
    if rng.random() < 0.5:
        crop = cv2.flip(crop, 1)
    bg = cv2.resize(crop, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    # Match slight exposure jitter
    gain = float(rng.uniform(0.75, 1.25))
    bias = float(rng.uniform(-16.0, 16.0))
    bg = np.clip(bg * gain + bias, 0.0, 255.0)

    # MuJoCo segmentation channel 0 = obj_id, channel 1 = obj_type (5 == mjOBJ_GEOM)
    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)
    is_geom = seg[..., 1] == geom_type
    fg_mask = np.zeros((h, w), dtype=np.float32)
    if fg_geom_ids:
        fg_arr = np.fromiter(fg_geom_ids, dtype=np.int32)
        fg_mask[is_geom & np.isin(seg[..., 0], fg_arr)] = 1.0
    # 1-px soft edge feathering to remove staircase aliasing
    alpha = cv2.GaussianBlur(fg_mask, (3, 3), 0.65)[..., None]
    out = rgb.astype(np.float32) * alpha + bg * (1.0 - alpha)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Layer 4: Real USB UVC Webcam Optical Damage DR
# ---------------------------------------------------------------------------

def apply_uvc_optical_dr(rgb: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Apply realistic USB UVC wrist-camera degradations (LED glare wash, blur, MJPG Q55-92, WB/ISO noise)."""
    s = float(np.clip(strength, 0.0, 1.5))
    if s <= 1e-3:
        return rgb
    h, w = rgb.shape[:2]
    img = rgb.astype(np.float32)

    # 1. White-balance channel gains + gamma + brightness/contrast drift
    if rng.random() < 0.85 * min(1.0, s):
        wb = rng.uniform(1.0 - 0.14 * s, 1.0 + 0.14 * s, size=(1, 1, 3)).astype(np.float32)
        gain = float(rng.uniform(1.0 - 0.22 * s, 1.0 + 0.22 * s))
        bias = float(rng.uniform(-18.0 * s, 18.0 * s))
        img = np.clip(img * wb * gain + bias, 0.0, 255.0)
        gamma = float(rng.uniform(1.0 - 0.22 * s, 1.0 + 0.25 * s))
        if abs(gamma - 1.0) > 0.02:
            img = np.power(np.clip(img / 255.0, 0.0, 1.0), gamma) * 255.0

    # 2. Directional linear LED desk-lamp glare wash (matches real front-left overexposure!)
    if rng.random() < 0.55 * min(1.0, s):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx = float(rng.uniform(0.05, 0.95)) * w
        cy = float(rng.uniform(0.0, 0.65)) * h
        sx = float(rng.uniform(0.18, 0.55)) * w
        sy = float(rng.uniform(0.12, 0.45)) * h
        amp = float(rng.uniform(22.0, 78.0)) * s
        glare = amp * np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        tint = np.array([1.0, 0.98, 0.96], dtype=np.float32) if rng.random() < 0.5 else np.array([0.96, 0.98, 1.02], dtype=np.float32)
        img = np.clip(img + glare[..., None] * tint[None, None, :], 0.0, 255.0)

    out = np.clip(img, 0.0, 255.0).astype(np.uint8)

    # 3. Mild motion / defocus blur (rolling ball + fast wrist tilt)
    if rng.random() < 0.35 * min(1.0, s):
        k = int(rng.choice([3, 5]))
        if rng.random() < 0.5:
            # Directional motion kernel
            ker = np.zeros((k, k), dtype=np.float32)
            if rng.random() < 0.5:
                ker[k // 2, :] = 1.0 / k
            else:
                ker[:, k // 2] = 1.0 / k
            out = cv2.filter2D(out, -1, ker)
        else:
            out = cv2.GaussianBlur(out, (k, k), float(rng.uniform(0.5, 1.3)))

    # 4. ISO sensor noise
    if rng.random() < 0.70 * min(1.0, s):
        sigma = float(rng.uniform(1.5, 7.5)) * s
        noisy = out.astype(np.float32) + rng.normal(0.0, sigma, out.shape).astype(np.float32)
        out = np.clip(noisy, 0.0, 255.0).astype(np.uint8)

    # 5. MJPG USB webcam compression artifacts (Q55..92)
    if rng.random() < 0.50 * min(1.0, s):
        q = int(rng.integers(55, 93))
        ok, enc = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
            if dec is not None:
                out = cv2.cvtColor(dec, cv2.COLOR_BGR2RGB)

    return out
