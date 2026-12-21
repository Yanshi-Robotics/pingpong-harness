"""Pure-CPU 5V verification of YINHE CN-2 CS Children's Short-Handle Penhold Paddle (118.0 g single-sided rubber).

Leaves all 50 vendored upstream files in `balance/` 100% untouched (`MANIFEST.json` intact).
Evaluates:
1. Posture rescue on `CN-2 CS (118.0 g)`:
   - Extended `HOME_Q` (r = 0.356 m) at 5V 0.876 N·m -> severe elbow saturation collapse
   - Over-deep `Q_OPT` (r = 0.170 m, wrist = 90.1 deg) under +6 deg thermal sag -> ±95 deg URDF wrist limit cliff
   - Retracted `Q_SAFE_RET` (r = 0.24 m, z = 0.32 m, >= 26.8 deg margin) at 5V 1.348 & 0.876 N·m (nominal & +6 deg sag)
2. 120-episode pure-CPU (`Mesa llvmpipe`) wrist-camera closed-loop (`latency=0,2,4`, `--servo-rand`)
   at `Q_SAFE_RET` across BOTH faces of `CN-2 CS` (`grip_rot = -90 deg` fixed, physical 180 deg flip in jaws):
   - Red Sponge Rubber Face UP (`r_corr = 1.02` in sim / `~1.22-1.25` on real lens)
   - 5-Ply Pure Wood Back Face UP (same geometry, crisp contact)
3. Writes `balance/evidence/eval_cn2_5v.json` and `balance/evidence/eval_cn2_cam.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

BALANCE_ROOT = Path(__file__).resolve().parent.parent
RL_ROOT = BALANCE_ROOT.parent
sys.path.insert(0, str(BALANCE_ROOT))

# YINHE CN-2 CS (Children's Wood Penhold Short-Handle + Single-Sided Pimples-In Sponge Rubber):
# User measured total mass = 118.0 g (~75 g 5-ply children's wood blade + ~43 g single-sided rubber + PU overgrip).
# Short CS handle (~81.5 mm) seats to z_butt ≈ -38 mm in SO-101 jaws, placing blade center at z_c = -198.0 mm
# (17 mm closer to wrist than standard 215 mm adult paddle -> extra lever-arm reduction!).
DEFAULT_CN2_CONFIG = RL_ROOT / "configs" / "cn2_paddle_default.json"


def load_cn2_spec(config_path: Path | None = None) -> dict:
    """Load CN-2 CS Real2Sim calibration JSON and map to simulation units."""
    p = config_path or DEFAULT_CN2_CONFIG
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {
        "model": raw["model"],
        "mass_kg": round(float(raw["mass_g"]) / 1000.0, 6),
        "diameter_mm": float(raw["blade_width_mm"]),
        "blade_total_thickness_mm": float(raw.get("blade_total_thickness_mm", 6.0)),
        "blade_z_m": round(float(raw["clamped_blade_center_z_mm"]) / 1000.0, 6),
        "com_gripper_mm": [float(x) for x in raw["com_gripper_mm"]],
        "inertia_diag_kg_m2": [float(x) for x in raw["inertia_diag_kg_m2"]],
    }


CN2_CS_SPEC = load_cn2_spec()

# Exact horizontal-blade IK solutions in scene_balance.xml (with grip_rot_deg = -90 deg -> home_q[4] = +0.04868 rad):
POSES_SIM_RAD = {
    "HOME_Q_EXTENDED": np.array([0.0, -0.65, 0.15, 0.50, -1.52212], dtype=np.float64),  # r ≈ 0.356 m
    "Q_SAFE_RET": np.array([0.0, -1.1484, -0.0419, 1.1903, -1.52212], dtype=np.float64),  # r = 0.24 m, z = 0.32 m, wrist=68.2°
    "Q_OVERDEEP_OPT": np.array([0.0, -1.5200, -0.0525, 1.5725, -1.52212], dtype=np.float64),  # r = 0.17 m, wrist=90.1° (4.9° to 95° limit!)
}

URDF_WRIST_FLEX_MAX_RAD = math.radians(95.0)
_G: dict = {}


def _apply_cn2_overrides(env, cfg: dict) -> None:
    """Apply YINHE CN-2 CS 118g mass/CoM/geometry, home pose override, URDF ±95° wrist limit, and 5V force cap."""
    m = env.m
    pid = m.body("paddle").id
    gid = m.geom("paddle_blade").id

    # Set home_q override BEFORE grip_rot compensation (grip_rot = -90 deg adds +pi/2 to wrist_roll)
    base_q = POSES_SIM_RAD[cfg["pose_key"]].copy()
    base_q[4] -= np.deg2rad(env.grip_rot_deg)
    env.home_q = base_q.copy()
    env._q_target = base_q.copy()

    # Enforce real SO-101 URDF ±95.0 deg wrist_flex mechanical/register travel limit.
    # Under real 5V gravity sag (`run_real.py:210-217`), `bias = +sag_bias_deg` is added to `Goal_Position`,
    # reducing remaining upper wrist_flex travel before hitting +95.0 deg to `(95.0 - sag_bias_deg)` deg!
    if cfg.get("strict_urdf_wrist_limit", True):
        sag_rad = math.radians(float(cfg.get("sag_bias_deg", 0.0)))
        wf_id = m.joint("wrist_flex").id
        m.jnt_range[wf_id] = np.array([-URDF_WRIST_FLEX_MAX_RAD, URDF_WRIST_FLEX_MAX_RAD - sag_rad], dtype=np.float64)
        jids = [m.joint(j).id for j in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]]
        env.q_lo, env.q_hi = m.jnt_range[jids, 0].copy(), m.jnt_range[jids, 1].copy()

    com_g_m = np.array(cfg["com_gripper_mm"], dtype=np.float64) / 1000.0
    m.body_mass[pid] = float(cfg["mass_kg"])
    m.body_ipos[pid] = np.array([-com_g_m[1], com_g_m[0], com_g_m[2]], dtype=np.float64)
    m.body_inertia[pid] = np.array(cfg["inertia_diag_kg_m2"], dtype=np.float64)

    radius_m = float(cfg["diameter_mm"]) / 2000.0
    half_thick_m = float(cfg.get("blade_total_thickness_mm", 6.0)) / 2000.0
    m.geom_size[gid][0] = radius_m
    m.geom_size[gid][1] = half_thick_m
    # Differential PU overgrip levels blade plane at y_xml = +0.013 m on both rubber-up and flipped wood-up faces
    m.geom_pos[gid] = np.array([0.0, 0.0130 - half_thick_m, float(cfg["blade_z_m"])], dtype=np.float64)

    # Surface contact & visual appearance (Red Rubber Face vs Flipped 5-Ply Wood Back Face)
    face = cfg.get("face", "rubber_red")
    if face == "wood_back":
        m.geom_friction[gid] = np.array([0.45, 0.005, 0.0001], dtype=np.float64)
        env._nominal["blade_fric"] = m.geom_friction[gid].copy()
        rgba = np.array([0.84, 0.72, 0.52, 1.0])
    else:
        m.geom_friction[gid] = np.array([0.85, 0.008, 0.0002], dtype=np.float64)
        env._nominal["blade_fric"] = m.geom_friction[gid].copy()
        rgba = np.array([0.74, 0.14, 0.14, 1.0])

    for vname in ("paddle_visual_body", "paddle_visual_red", "paddle_visual_blue"):
        try:
            vid = m.geom(vname).id
            m.geom_rgba[vid, 3] = 0.0
        except KeyError:
            pass
    if cfg.get("render_blade"):
        m.geom_group[gid] = 0
        m.geom_rgba[gid] = rgba

    frc = float(cfg["forcerange_nm"])
    arr = np.tile(np.array([-frc, frc], dtype=np.float64), (len(env.act_ids), 1))
    m.actuator_forcerange[env.act_ids] = arr
    env._nominal["frc"] = arr.copy()


def _init_state(cfg: dict) -> None:
    import torch
    from sim.env import BalanceEnv
    from sim.policies import load_controller

    torch.set_num_threads(1)
    _G["cfg"] = cfg
    ac = _G["controller"] = load_controller(str(BALANCE_ROOT / "weights/controller.pt"))
    ta = ac.train_args
    env = BalanceEnv(
        obs_mode="controller",
        domain_rand=True,
        light_model=True,
        grip_rot_deg=-90.0,
        act_hist=ac.act_hist,
        max_latency=cfg["max_lat"],
        servo_rand=ta.get("servo_rand", True),
        ball_noise=ta.get("ball_noise", 1.0),
    )
    _apply_cn2_overrides(env, cfg)
    _G["env"] = env


def _episode_state(job: tuple[int, int]) -> dict:
    from sim.policies import controller_action

    lat, seed = job
    cfg, env = _G["cfg"], _G["env"]
    env.reset(seed=seed)
    if cfg.get("fixed_forcerange"):
        frc = float(cfg["forcerange_nm"])
        env.m.actuator_forcerange[env.act_ids] = np.array([-frc, frc], dtype=np.float64)
    # Preserve exact initial ball offset on blade while clamping initial qpos to strict URDF joint limits
    du0, dw0, dh0, _ = env.ball_in_blade()
    q_clamped = np.clip(env.d.qpos[env.q_adr], env.q_lo, env.q_hi)
    env.d.qpos[env.q_adr] = q_clamped
    mujoco.mj_forward(env.m, env.d)
    c0, n0, u0, w0 = env.blade_frame()
    env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = c0 + n0 * dh0 + u0 * du0 + w0 * dw0
    mujoco.mj_forward(env.m, env.d)

    env._action_delay = lat
    env._delay_buf = [np.zeros(5)] * lat

    frc_cap = float(np.max(np.abs(env.m.actuator_forcerange[env.act_ids])))
    peak_force = np.zeros(5, dtype=np.float64)
    sat_steps = 0
    wrist_clip_steps = 0

    for t in range(env.max_steps):
        a = controller_action(_G["controller"], env.controller_obs())
        _, _, te, tr, info = env.step(a)
        f = np.abs(env.d.actuator_force[env.act_ids])
        peak_force = np.maximum(peak_force, f)
        if np.any(f >= 0.99 * frc_cap):
            sat_steps += 1
        if env.d.qpos[env.q_adr[3]] >= env.q_hi[3] - 1e-3:
            wrist_clip_steps += 1
        if te or tr:
            break

    return dict(
        lat=lat,
        seed=seed,
        success=bool(info["is_success"]),
        length=t + 1,
        dist_mm=float(info["dist"] * 1000.0),
        max_force_nm=float(np.max(peak_force)),
        elbow_peak_nm=float(peak_force[2]),
        wrist_peak_nm=float(peak_force[3]),
        sat_frac=sat_steps / max(t + 1, 1),
        wrist_clip_frac=wrist_clip_steps / max(t + 1, 1),
    )


def run_state_condition(name: str, cfg: dict, latencies: list[int], episodes: int = 40, workers: int = 6) -> dict:
    t0 = time.time()
    jobs = [(lat, 10_000 + i) for lat in latencies for i in range(episodes)]
    full_cfg = {**cfg, "max_lat": max(latencies)}
    with mp.get_context("spawn").Pool(workers, _init_state, (full_cfg,)) as pool:
        res = pool.map(_episode_state, jobs, chunksize=4)
    tot_succ = sum(r["success"] for r in res)
    out = {
        "name": name,
        "pose_key": cfg["pose_key"],
        "face": cfg.get("face", "rubber_red"),
        "mass_g": round(cfg["mass_kg"] * 1000.0, 2),
        "diameter_mm": cfg["diameter_mm"],
        "blade_z_mm": round(cfg["blade_z_m"] * 1000.0, 1),
        "forcerange_nm": cfg["forcerange_nm"],
        "sag_bias_deg": cfg.get("sag_bias_deg", 0.0),
        "total_episodes": len(res),
        "total_success": tot_succ,
        "success_rate": round(tot_succ / len(res), 4),
        "mean_len": round(float(np.mean([r["length"] for r in res])), 1),
        "mean_elbow_peak_nm": round(float(np.mean([r["elbow_peak_nm"] for r in res])), 3),
        "mean_wrist_peak_nm": round(float(np.mean([r["wrist_peak_nm"] for r in res])), 3),
        "mean_sat_frac": round(float(np.mean([r["sat_frac"] for r in res])), 4),
        "mean_wrist_clip_frac": round(float(np.mean([r["wrist_clip_frac"] for r in res])), 4),
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(
        f"[CN2-STATE] {name:34s}: {tot_succ:3d}/{len(res)} ({out['success_rate']*100:5.1f}%) | "
        f"elbow={out['mean_elbow_peak_nm']:.3f} wrist={out['mean_wrist_peak_nm']:.3f} | "
        f"sat={out['mean_sat_frac']*100:5.1f}% | wclip={out['mean_wrist_clip_frac']*100:5.1f}% ({out['elapsed_s']:.1f}s)",
        flush=True,
    )
    return out


def _init_cam(cfg: dict) -> None:
    import torch
    from perception.estimator import EstRunner, load_est
    from sim.env import BalanceEnv, FdVel
    from sim.policies import load_controller

    torch.set_num_threads(1)
    _G["cfg"] = cfg
    ac = _G["controller"] = load_controller(str(BALANCE_ROOT / "weights/controller.pt"))
    _G["est"] = EstRunner(load_est(str(BALANCE_ROOT / "weights/estimator.pt")))
    _G["fd"] = FdVel()
    env = BalanceEnv(
        obs_mode="image",
        domain_rand=True,
        light_model=False,
        grip_rot_deg=-90.0,  # NEVER flip to +90 even on wood_back!
        act_hist=ac.act_hist,
        max_latency=cfg["max_lat"],
        servo_rand=True,
        cam_rand=0.3,
    )
    _apply_cn2_overrides(env, {**cfg, "render_blade": True})
    _G["env"] = env


def _episode_cam(job: tuple[int, int]) -> dict:
    from perception.detector import detect
    from sim.policies import controller_action

    lat, seed = job
    cfg, env, est, fd = _G["cfg"], _G["env"], _G["est"], _G["fd"]
    obs, _ = env.reset(seed=seed)
    if cfg.get("fixed_forcerange"):
        frc = float(cfg["forcerange_nm"])
        env.m.actuator_forcerange[env.act_ids] = np.array([-frc, frc], dtype=np.float64)
    env._action_delay = lat
    env._delay_buf = [np.zeros(5)] * lat
    est.reset()
    fd.reset()

    r_corr = float(cfg.get("r_corr", 1.08))
    frc_cap = float(np.max(np.abs(env.m.actuator_forcerange[env.act_ids])))
    sat_steps = 0
    errs = []

    for t in range(env.max_steps):
        det = detect(obs["image"])
        if det[3] > 0:
            det[2] /= r_corr
        b_est = est.update(det)
        b_obs = fd.update(b_est[:2])
        tobs = env.controller_obs()
        errs.append(float(np.linalg.norm((b_obs[:2] - tobs[:2]) * 80.0)))  # mm
        tobs[:4] = b_obs
        a = controller_action(_G["controller"], tobs)
        obs, _, te, tr, info = env.step(a)
        f = np.abs(env.d.actuator_force[env.act_ids])
        if np.any(f >= 0.99 * frc_cap):
            sat_steps += 1
        if te or tr:
            break

    return dict(
        lat=lat,
        seed=seed,
        success=bool(info["is_success"]),
        length=t + 1,
        pos_mae_mm=float(np.mean(errs)) if errs else 0.0,
        sat_frac=sat_steps / max(t + 1, 1),
    )


def run_cam_condition(name: str, cfg: dict, latencies: list[int], episodes: int = 40, workers: int = 6) -> dict:
    t0 = time.time()
    jobs = [(lat, 20_000 + i) for lat in latencies for i in range(episodes)]
    full_cfg = {**cfg, "max_lat": max(latencies)}
    with mp.get_context("spawn").Pool(workers, _init_cam, (full_cfg,)) as pool:
        res = pool.map(_episode_cam, jobs, chunksize=2)
    tot_succ = sum(r["success"] for r in res)
    out = {
        "name": name,
        "pose_key": cfg["pose_key"],
        "face": cfg.get("face", "rubber_red"),
        "r_corr_sim": cfg.get("r_corr", 1.08),
        "total_episodes": len(res),
        "total_success": tot_succ,
        "success_rate": round(tot_succ / len(res), 4),
        "mean_pos_mae_mm": round(float(np.mean([r["pos_mae_mm"] for r in res])), 2),
        "mean_sat_frac": round(float(np.mean([r["sat_frac"] for r in res])), 4),
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(
        f"[CN2-CAM]   {name:34s}: {tot_succ:3d}/{len(res)} ({out['success_rate']*100:5.1f}%) | "
        f"pos_mae={out['mean_pos_mae_mm']:.2f}mm | sat={out['mean_sat_frac']*100:5.1f}% ({out['elapsed_s']:.1f}s)",
        flush=True,
    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate YINHE CN-2 CS 5V balance & camera loop from JSON config.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CN2_CONFIG, help="Path to cn2_paddle_default.json")
    args = ap.parse_args()
    spec = load_cn2_spec(args.config)
    lats = [0, 1, 2, 3, 4]
    base = {**spec, "fixed_forcerange": True}

    state_results = {
        "cn2_extended_home_5v_0876": run_state_condition(
            "CN2 118g @ Extended HOME (0.876)",
            {**base, "pose_key": "HOME_Q_EXTENDED", "forcerange_nm": 0.876},
            lats,
        ),
        "cn2_overdeep_opt_sag6_5v_0876": run_state_condition(
            "CN2 118g @ Overdeep Q_OPT +6deg",
            {**base, "pose_key": "Q_OVERDEEP_OPT", "forcerange_nm": 0.876, "sag_bias_deg": 6.0},
            lats,
        ),
        "cn2_safe_ret_5v_1348": run_state_condition(
            "CN2 118g @ Q_SAFE_RET (1.348)",
            {**base, "pose_key": "Q_SAFE_RET", "forcerange_nm": 1.348},
            lats,
        ),
        "cn2_safe_ret_5v_0876": run_state_condition(
            "CN2 118g @ Q_SAFE_RET (0.876)",
            {**base, "pose_key": "Q_SAFE_RET", "forcerange_nm": 0.876},
            lats,
        ),
        "cn2_safe_ret_sag6_5v_0876": run_state_condition(
            "CN2 118g @ Q_SAFE_RET +6deg (0.876)",
            {**base, "pose_key": "Q_SAFE_RET", "forcerange_nm": 0.876, "sag_bias_deg": 6.0},
            lats,
        ),
    }

    ev_dir = BALANCE_ROOT / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / "eval_cn2_5v.json").write_text(
        json.dumps({"paddle": spec, "results": state_results}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 120-episode pure-CPU wrist camera closed-loop at Q_SAFE_RET (z_c = -198 mm vs -215 mm -> ball ~8.6% closer -> r_corr_sim = 1.086)
    cam_lats = [0, 2, 4]
    cam_results = {
        "cn2_safe_ret_cam_rubber_0876": run_cam_condition(
            "CN2 Rubber UP @ Q_SAFE_RET (0.876)",
            {**base, "pose_key": "Q_SAFE_RET", "forcerange_nm": 0.876, "face": "rubber_red", "r_corr": 1.086},
            cam_lats,
            episodes=40,
        ),
        "cn2_safe_ret_cam_wood_0876": run_cam_condition(
            "CN2 Wood Back UP @ Q_SAFE_RET (0.876)",
            {**base, "pose_key": "Q_SAFE_RET", "forcerange_nm": 0.876, "face": "wood_back", "r_corr": 1.086},
            cam_lats,
            episodes=40,
        ),
    }
    (ev_dir / "eval_cn2_cam.json").write_text(
        json.dumps({"paddle": spec, "results": cam_results}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("Saved eval_cn2_5v.json and eval_cn2_cam.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
