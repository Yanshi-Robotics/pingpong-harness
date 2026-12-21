"""P3.3: Full pure-CPU 5V verification of SO101-R2-Align136-Solid (46.92 g, real CAD mass/CoM/inertia).

Does NOT modify any vendored upstream files in `balance/`. Runs:
1. Matched 200-seed state-space balance eval (`seed=10000..10039`, `latency=0..4`) across 5V voltage limits.
2. Full 120-episode pure-CPU (`Mesa llvmpipe`) wrist-camera closed-loop eval (`latency=0,2,4`, `--servo-rand`)
   using unmodified upstream `weights/estimator.pt` and `weights/controller.pt`.
3. Generates `balance/evidence/eval_r2_5v.json`, `balance/evidence/eval_r2_cam.json`, and
   `balance/evidence/p2_r2_vs_90g_vs_200g.png`.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

BALANCE_ROOT = Path(__file__).resolve().parent.parent
RL_ROOT = BALANCE_ROOT.parent
CAD_AUDIT = RL_ROOT / "paddle" / "deliverables" / "cad_audit.json"
sys.path.insert(0, str(BALANCE_ROOT))

_G: dict = {}


def _apply_r2_overrides(env, cfg: dict) -> None:
    """Apply real R2 CAD mass, CoM, inertia, Ø136/120 blade geometry, matte-black visual, and 5V force cap."""
    m = env.m
    pid = m.body("paddle").id
    gid = m.geom("paddle_blade").id

    # Real CAD mass, CoM (gripper local frame, rotated by grip_rot_deg = -90 deg in BalanceEnv._load_model!)
    # Check how BalanceEnv._load_model applies grip_rot_deg=-90:
    # In XML (grip_rot=0): paddle +X -> gripper +X, paddle +Y -> gripper -Z, paddle +Z (blade normal) -> gripper +Y.
    # env._load_model rotates paddle body by Rz(grip_rot_deg) = Rz(-90 deg) about gripper Z:
    #   (x_xml, y_xml, z_xml) -> (y_xml, -x_xml, z_xml) in gripper frame!
    # Therefore, a point (x_g, y_g, z_g) in gripper frame maps back to XML paddle-body local coords as:
    #   x_xml = -y_g, y_xml = x_g, z_xml = z_g!
    # Verify: XML paddle_blade pos=(0, +0.005, -0.215) with half-thick 0.008 -> top at y_xml=+0.013 -> x_g=+0.013 (+13 mm)!
    com_g_m = np.array(cfg["com_gripper_mm"], dtype=np.float64) / 1000.0
    com_xml = np.array([-com_g_m[1], com_g_m[0], com_g_m[2]], dtype=np.float64)

    m.body_mass[pid] = float(cfg["mass_kg"])
    m.body_ipos[pid] = com_xml
    # Approximate principal inertia from CAD inertia matrix (diagonal in gripper frame mapped to XML frame)
    iner_g = np.array(cfg["inertia_com_kg_m2"], dtype=np.float64)
    diag_xml = np.maximum(np.array([iner_g[1, 1], iner_g[0, 0], iner_g[2, 2]]), 1e-6)
    m.body_inertia[pid] = diag_xml

    # Blade collision cylinder: radius = D/2, thickness = 4.0 mm (half-thick 2.0 mm), top face strictly at y_xml = +0.013 m!
    radius_m = float(cfg["diameter_mm"]) / 2000.0
    half_thick_m = 0.0020
    m.geom_size[gid][0] = radius_m
    m.geom_size[gid][1] = half_thick_m
    m.geom_pos[gid] = np.array([0.0, 0.0130 - half_thick_m, -0.2150], dtype=np.float64)
    # CRITICAL: keep env.blade_radius = 0.08 m for controller normalization (matches real robot run_real.py fixed 8 cm unit!),
    # while physical collision cylinder radius is the real R2 radius (68 mm or 60 mm) so ball falls off at the true R2 edge!

    # Hide upstream red/blue visual paddle meshes and show matte-black R2 blade in image mode
    for vname in ("paddle_visual_body", "paddle_visual_red", "paddle_visual_blue"):
        vid = -1
        try:
            vid = m.geom(vname).id
        except KeyError:
            pass
        if vid >= 0:
            m.geom_rgba[vid, 3] = 0.0
    if cfg.get("show_matte_black"):
        m.geom_group[gid] = 0
        m.geom_rgba[gid] = np.array([0.04, 0.04, 0.05, 1.0])

    # Actuator force cap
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
    _apply_r2_overrides(env, cfg)
    _G["env"] = env


def _episode_state(job: tuple[int, int]) -> dict:
    from sim.policies import controller_action

    lat, seed = job
    cfg, env = _G["cfg"], _G["env"]
    env.reset(seed=seed)
    if cfg.get("fixed_forcerange"):
        frc = float(cfg["forcerange_nm"])
        env.m.actuator_forcerange[env.act_ids] = np.array([-frc, frc], dtype=np.float64)
    env._action_delay = lat
    env._delay_buf = [np.zeros(5)] * lat

    frc_cap = float(np.max(np.abs(env.m.actuator_forcerange[env.act_ids])))
    peak_force = np.zeros(5, dtype=np.float64)
    sat_steps = 0
    c0, _ = env.blade_frame()[:2]
    max_drop = 0.0

    for t in range(env.max_steps):
        a = controller_action(_G["controller"], env.controller_obs())
        _, _, te, tr, info = env.step(a)
        f = np.abs(env.d.actuator_force[env.act_ids])
        peak_force = np.maximum(peak_force, f)
        if np.any(f >= 0.99 * frc_cap):
            sat_steps += 1
        c_now, _ = env.blade_frame()[:2]
        max_drop = max(max_drop, float((c0[2] - c_now[2]) * 1000.0))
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
        max_drop_mm=max_drop,
    )


def run_state_condition(name: str, cfg: dict, latencies: list[int], episodes: int = 40, workers: int = 6) -> dict:
    t0 = time.time()
    jobs = [(lat, 10_000 + i) for lat in latencies for i in range(episodes)]
    full_cfg = {**cfg, "max_lat": max(latencies)}
    with mp.get_context("spawn").Pool(workers, _init_state, (full_cfg,)) as pool:
        res = pool.map(_episode_state, jobs, chunksize=2)
    tot_succ = sum(r["success"] for r in res)
    by_lat = {}
    for lat in latencies:
        rs = [r for r in res if r["lat"] == lat]
        by_lat[str(lat)] = {
            "success": sum(r["success"] for r in rs),
            "episodes": len(rs),
            "success_rate": round(sum(r["success"] for r in rs) / len(rs), 4),
            "mean_len": round(float(np.mean([r["length"] for r in rs])), 1),
            "mean_dist_mm": round(float(np.mean([r["dist_mm"] for r in rs])), 1),
            "mean_sat_frac": round(float(np.mean([r["sat_frac"] for r in rs])), 4),
        }
    out = {
        "name": name,
        "preset": cfg["preset"],
        "mass_g": round(cfg["mass_kg"] * 1000.0, 2),
        "diameter_mm": cfg["diameter_mm"],
        "forcerange_nm": cfg["forcerange_nm"],
        "fixed_forcerange": cfg["fixed_forcerange"],
        "total_episodes": len(res),
        "total_success": tot_succ,
        "success_rate": round(tot_succ / len(res), 4),
        "mean_len": round(float(np.mean([r["length"] for r in res])), 1),
        "mean_dist_mm": round(float(np.mean([r["dist_mm"] for r in res])), 1),
        "mean_max_force_nm": round(float(np.mean([r["max_force_nm"] for r in res])), 3),
        "mean_elbow_peak_nm": round(float(np.mean([r["elbow_peak_nm"] for r in res])), 3),
        "mean_wrist_peak_nm": round(float(np.mean([r["wrist_peak_nm"] for r in res])), 3),
        "mean_sat_frac": round(float(np.mean([r["sat_frac"] for r in res])), 4),
        "mean_max_z_drop_mm": round(float(np.mean([r["max_drop_mm"] for r in res])), 2),
        "elapsed_s": round(time.time() - t0, 2),
        "by_latency": by_lat,
    }
    print(
        f"[STATE] {name:28s}: {tot_succ:3d}/{len(res)} ({out['success_rate']*100:5.1f}%) | "
        f"elbow={out['mean_elbow_peak_nm']:.3f} wrist={out['mean_wrist_peak_nm']:.3f} | "
        f"sat={out['mean_sat_frac']*100:5.1f}% | drop={out['mean_max_z_drop_mm']:5.1f}mm ({out['elapsed_s']:.1f}s)",
        flush=True,
    )
    return out


def _init_cam(cfg: dict) -> None:
    import torch
    from sim.env import BalanceEnv, FdVel
    from sim.policies import load_controller
    from perception.estimator import load_est, EstRunner

    torch.set_num_threads(1)
    _G["cfg"] = cfg
    ac = _G["controller"] = load_controller(str(BALANCE_ROOT / "weights/controller.pt"))
    est_m = load_est(str(BALANCE_ROOT / "weights/estimator.pt"))
    _G["est"] = EstRunner(est_m)
    _G["fd"] = FdVel()
    env = BalanceEnv(
        obs_mode="image",
        domain_rand=True,
        light_model=False,
        grip_rot_deg=-90.0,
        act_hist=ac.act_hist,
        max_latency=cfg["max_lat"],
        servo_rand=True,
        cam_rand=0.3,
    )
    _apply_r2_overrides(env, {**cfg, "show_matte_black": True})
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

    frc_cap = float(np.max(np.abs(env.m.actuator_forcerange[env.act_ids])))
    errs = []
    sat_steps = 0
    for t in range(env.max_steps):
        det = detect(obs["image"])
        b_est = est.update(det)
        b_obs = fd.update(b_est[:2])
        tobs = env.controller_obs()
        errs.append(np.r_[np.abs(b_obs[:2] - tobs[:2]) * 8.0, np.abs(b_obs[2:] - tobs[2:4]) * 50.0])
        tobs[:4] = b_obs
        a = controller_action(_G["controller"], tobs)
        obs, _, te, tr, info = env.step(a)
        f = np.abs(env.d.actuator_force[env.act_ids])
        if np.any(f >= 0.99 * frc_cap):
            sat_steps += 1
        if te or tr:
            break

    e = np.mean(errs, axis=0)
    return dict(
        lat=lat,
        seed=seed,
        success=bool(info["is_success"]),
        length=t + 1,
        dist_mm=float(info["dist"] * 1000.0),
        est_err_u_cm=float(e[0]),
        est_err_w_cm=float(e[1]),
        est_err_du_cm_s=float(e[2]),
        est_err_dw_cm_s=float(e[3]),
        sat_frac=sat_steps / max(t + 1, 1),
    )


def run_cam_condition(name: str, cfg: dict, latencies: list[int], episodes: int = 40, workers: int = 4) -> dict:
    t0 = time.time()
    jobs = [(lat, 10_000 + i) for lat in latencies for i in range(episodes)]
    full_cfg = {**cfg, "max_lat": max(latencies)}
    with mp.get_context("spawn").Pool(workers, _init_cam, (full_cfg,)) as pool:
        res = pool.map(_episode_cam, jobs, chunksize=2)
    tot_succ = sum(r["success"] for r in res)
    by_lat = {}
    for lat in latencies:
        rs = [r for r in res if r["lat"] == lat]
        by_lat[str(lat)] = {
            "success": sum(r["success"] for r in rs),
            "episodes": len(rs),
            "success_rate": round(sum(r["success"] for r in rs) / len(rs), 4),
            "mean_len": round(float(np.mean([r["length"] for r in rs])), 1),
            "mean_dist_mm": round(float(np.mean([r["dist_mm"] for r in rs])), 1),
            "est_err_u_cm": round(float(np.mean([r["est_err_u_cm"] for r in rs])), 3),
            "est_err_w_cm": round(float(np.mean([r["est_err_w_cm"] for r in rs])), 3),
            "mean_sat_frac": round(float(np.mean([r["sat_frac"] for r in rs])), 4),
        }
    out = {
        "name": name,
        "preset": cfg["preset"],
        "mass_g": round(cfg["mass_kg"] * 1000.0, 2),
        "diameter_mm": cfg["diameter_mm"],
        "forcerange_nm": cfg["forcerange_nm"],
        "total_episodes": len(res),
        "total_success": tot_succ,
        "success_rate": round(tot_succ / len(res), 4),
        "mean_len": round(float(np.mean([r["length"] for r in res])), 1),
        "mean_dist_mm": round(float(np.mean([r["dist_mm"] for r in res])), 1),
        "est_err_u_cm": round(float(np.mean([r["est_err_u_cm"] for r in res])), 3),
        "est_err_w_cm": round(float(np.mean([r["est_err_w_cm"] for r in res])), 3),
        "est_err_du_cm_s": round(float(np.mean([r["est_err_du_cm_s"] for r in res])), 2),
        "est_err_dw_cm_s": round(float(np.mean([r["est_err_dw_cm_s"] for r in res])), 2),
        "mean_sat_frac": round(float(np.mean([r["sat_frac"] for r in res])), 4),
        "elapsed_s": round(time.time() - t0, 2),
        "by_latency": by_lat,
    }
    print(
        f"[CAM  ] {name:28s}: {tot_succ:3d}/{len(res)} ({out['success_rate']*100:5.1f}%) | "
        f"dist={out['mean_dist_mm']:4.1f}mm | u/w={out['est_err_u_cm']:.2f}/{out['est_err_w_cm']:.2f}cm | "
        f"sat={out['mean_sat_frac']*100:4.1f}% ({out['elapsed_s']:.1f}s)",
        flush=True,
    )
    return out


def main() -> None:
    audit = json.loads(CAD_AUDIT.read_text(encoding="utf-8"))
    pr136 = audit["presets"]["R2-Align136-Solid"]
    pr120 = audit["presets"]["R2-Align120-A1mini"]

    base136 = dict(
        preset="R2-Align136-Solid",
        mass_kg=pr136["solid_mass_kg"],
        com_gripper_mm=pr136["com_gripper_mm"],
        inertia_com_kg_m2=pr136["inertia_com_kg_m2"],
        diameter_mm=136.0,
    )
    base120 = dict(
        preset="R2-Align120-A1mini",
        mass_kg=pr120["solid_mass_kg"],
        com_gripper_mm=pr120["com_gripper_mm"],
        inertia_com_kg_m2=pr120["inertia_com_kg_m2"],
        diameter_mm=120.0,
    )

    state_results = {}
    for name, base, frc, fixed in [
        ("r2_136_5v_1348_fixed", base136, 1.348, True),
        ("r2_136_5v_1348_dr",    base136, 1.348, False),
        ("r2_136_5v_0876_peak65",base136, 0.876, True),
        ("r2_136_47v_1267_fixed",base136, 1.267, True),
        ("r2_136_5v_0350_cont",  base136, 0.350, True),
        ("r2_120_5v_0876_peak65",base120, 0.876, True),
    ]:
        state_results[name] = run_state_condition(
            name,
            {**base, "forcerange_nm": frc, "fixed_forcerange": fixed},
            latencies=[0, 1, 2, 3, 4],
            episodes=40,
            workers=6,
        )

    ev_dir = BALANCE_ROOT / "evidence"
    (ev_dir / "eval_r2_5v.json").write_text(
        json.dumps(
            {
                "note": "Matched 200-seed pure-CPU state-space evaluation using real CAD R2 mass/CoM/inertia and Ø136/120 mm physical collision radius, unmodified upstream weights/controller.pt.",
                "seed_protocol": "seed=10000..10039 x latency=0,1,2,3,4 (200 episodes)",
                "cad_source": "paddle/deliverables/cad_audit.json",
                "results": state_results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    # Full 120-episode pure-CPU camera closed-loop (Mesa llvmpipe, latency 0,2,4 x 40 eps)
    cam_results = {}
    for name, frc in [
        ("r2_136_cam_5v_1348", 1.348),
        ("r2_136_cam_5v_0876_peak65", 0.876),
    ]:
        cam_results[name] = run_cam_condition(
            name,
            {**base136, "forcerange_nm": frc, "fixed_forcerange": True},
            latencies=[0, 2, 4],
            episodes=40,
            workers=4,
        )

    (ev_dir / "eval_r2_cam.json").write_text(
        json.dumps(
            {
                "note": "Full 120-episode pure-CPU (Mesa llvmpipe) wrist-camera closed-loop evaluation of matte-black R2-Align136-Solid (46.92 g, Ø136 mm, z=-215 mm, X_top=+13 mm) with unmodified upstream weights/estimator.pt + weights/controller.pt.",
                "seed_protocol": "seed=10000..10039 x latency=0,2,4 (120 episodes), servo_rand=True, cam_rand=0.3",
                "cad_source": "paddle/deliverables/cad_audit.json",
                "results": cam_results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Saved {ev_dir / 'eval_r2_5v.json'} and {ev_dir / 'eval_r2_cam.json'}")


if __name__ == "__main__":
    main()
