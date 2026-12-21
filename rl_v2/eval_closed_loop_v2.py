"""Unseen-seed 200-episode state-space & full-vision closed-loop evaluator + 4-panel visual audit renderer."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "real2sim") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "real2sim"))

from vision_white_ball import detect_white_ball_on_blade, draw_detection_overlay
from rl_v2.env_cn2 import BLADE_RADIUS_M, CN2DirectGraspEnv, FdVelV2
from rl_v2.estimator_v2 import EstV2Runner, Poly2Mapper, extract_vis_feature, load_estimator_v2
from rl_v2.ppo_v2 import controller_action_v2, load_controller_v2
from rl_v2.vision_net_v3 import VisionNetV3Runner, load_vision_net_v3


def eval_episodes(
    controller_path: Path,
    mode: str,
    latencies: list[int],
    episodes_per_lat: int,
    domain_rand: bool,
    dr_scale: float = 0.5,
    mapper_type: str = "poly2",
    mapper_path: Path | None = None,
    seed_base: int = 500_000,
    image_hw: tuple[int, int] = (240, 320),
    drop_prob: float = 0.0,
    drop_max_mm: float = 100.0,
    fixed_drop_height_m: float | None = None,
    fixed_bounce_solref: tuple[float, float] | None = None,
    eval_edge_mode: bool = False,
    bg_presets: list[str] | None = None,
    vision_device: str = "cpu",
) -> dict:
    ctrl = load_controller_v2(controller_path)
    poly = Poly2Mapper.load(mapper_path) if (mode == "vision" and mapper_type == "poly2" and mapper_path) else None
    est_runner = EstV2Runner(load_estimator_v2(mapper_path)) if (mode == "vision" and mapper_type == "mlp" and mapper_path) else None
    cnn_runner = None
    if mode == "vision" and mapper_type == "cnn_v3" and mapper_path:
        v3_model, v3_ck = load_vision_net_v3(mapper_path, device=vision_device)
        cnn_runner = VisionNetV3Runner(
            v3_model,
            ball_thresh=float(v3_ck.get("ball_thresh", 0.65)),
            blade_thresh=float(v3_ck.get("blade_thresh", 0.50)),
            device=vision_device,
        )
    fd = FdVelV2(blade_radius=BLADE_RADIUS_M)

    eff_dr = float(dr_scale) if domain_rand else 0.0
    contract = getattr(ctrl, "deploy_contract", None)
    ctrl_space = str(getattr(contract, "control_space", "legacy_joint_5dof"))
    is_v6 = ctrl_space in ("wrist_2dof_residual", "wrist_2dof_direct")
    env = CN2DirectGraspEnv(
        obs_mode="image" if mode == "vision" else "controller",
        image_hw=image_hw,
        domain_rand=domain_rand,
        dr_scale=eff_dr,
        min_latency=min(latencies),
        max_latency=max(latencies),
        act_hist=ctrl.act_hist,
        control_space=ctrl_space if is_v6 else "legacy_joint_5dof",
        action_lpf_alpha=float(getattr(contract, "action_lpf_alpha", 1.0)) if is_v6 else 1.0,
        qd_ema_alpha=float(getattr(contract, "qd_ema_alpha", 1.0)) if is_v6 else 1.0,
        residual_max_deg=float(getattr(contract, "residual_max_deg", 4.0)) if is_v6 else 4.0,
        ball_noise=1.0 if (mode == "state" and domain_rand) else 0.0,
        drop_prob=drop_prob,
        drop_max_height_m=drop_max_mm * 1e-3,
        fixed_drop_height_m=fixed_drop_height_m,
        fixed_bounce_solref=fixed_bounce_solref,
        bounce_dr=(fixed_bounce_solref is None and drop_prob > 0.0),
        eval_edge_mode=bool(eval_edge_mode),
        eval_bg_preset=(bg_presets[0] if bg_presets else None),
        light_model=(mode == "state"),
        seed=seed_base,
    )

    records = []
    try:
        ep_global = 0
        for lat in latencies:
            for i in range(episodes_per_lat):
                ep_seed = seed_base + lat * 10_000 + i
                if bg_presets:
                    env.eval_bg_preset = bg_presets[ep_global % len(bg_presets)]
                ep_global += 1
                obs, _ = env.reset(seed=ep_seed)
                ctrl.reset_hidden()
                env._action_delay = lat
                env._delay_buf = [np.zeros(5, dtype=np.float64) for _ in range(lat)]
                env._q_cmd_delay_buf = [env._q_home_target.copy() for _ in range(lat)]
                fd.reset()
                if est_runner is not None:
                    est_runner.reset()
                if cnn_runner is not None:
                    cnn_runner.reset()

                pos_errs_mm = []
                det_ok = 0
                for t in range(env.max_steps):
                    if mode == "vision":
                        if cnn_runner is not None:
                            pred = cnn_runner.predict(obs["image"], is_bgr=False)
                            p_est, vis_ok = pred.uv_norm, bool(pred.ball_found)
                        else:
                            bgr = cv2.cvtColor(obs["image"], cv2.COLOR_RGB2BGR)
                            det = detect_white_ball_on_blade(bgr)
                            f5 = extract_vis_feature(det)
                            if poly is not None:
                                p_est, vis_ok = poly.predict_one(f5)
                            else:
                                assert est_runner is not None
                                p_est, vis_ok = est_runner.update(f5)
                        if vis_ok:
                            det_ok += 1
                            u_gt, w_gt, _, _ = env.ball_in_blade()
                            pos_errs_mm.append(float(np.hypot(p_est[0] * BLADE_RADIUS_M - u_gt, p_est[1] * BLADE_RADIUS_M - w_gt) * 1000.0))
                        b_obs = fd.update(p_est, visible=vis_ok)
                        if is_v6:
                            env._last_seen_packet = (np.asarray(p_est, dtype=np.float64).copy(), bool(vis_ok), t + 2)
                            c_obs = env.controller_obs()
                        else:
                            c_obs = env.controller_obs(ball_obs_override=b_obs)
                    else:
                        c_obs = obs
                    a = controller_action_v2(ctrl, c_obs)
                    obs, _, te, tr, info = env.step(a)
                    if te or tr:
                        records.append(
                            {
                                "latency": lat,
                                "seed": ep_seed,
                                "success": bool(info["is_success"]),
                                "length": t + 1,
                                "final_dist_mm": round(float(info["dist"] * 1000.0), 2),
                                "grasp_tilt_deg": round(float(info["grasp_tilt_deg"]), 2),
                                "torque_cap_nm": round(float(info["torque_cap_nm"]), 3),
                                "elbow_sat_pct": round(float(info["elbow_sat_ratio"] * 100.0), 2),
                                "wrist_clip_pct": round(float(info["wrist_clip_ratio"] * 100.0), 2),
                                "vis_det_pct": round(det_ok / max(1, t + 1) * 100.0, 1) if mode == "vision" else 100.0,
                                "vis_err_mm": round(float(np.mean(pos_errs_mm)), 2) if pos_errs_mm else 0.0,
                                "settled_ratio_pct": round(float(info.get("settled_ratio", 0.0) * 100.0), 1),
                                "peak_bounce_mm": round(float(info.get("peak_bounce_gap_m", 0.0) * 1000.0), 1),
                                "settled_action_delta_rms": float(info.get("settled_action_delta_rms", 0.0)),
                                "settled_action_norm_rms": float(info.get("settled_action_norm_rms", 0.0)),
                                "settled_action_ticks": int(info.get("settled_action_ticks", 0)),
                            }
                        )
                        break
    finally:
        env.close()

    by_lat = {}
    for lat in latencies:
        sub = [r for r in records if r["latency"] == lat]
        by_lat[str(lat)] = {
            "passed": sum(r["success"] for r in sub),
            "total": len(sub),
            "rate_pct": round(100.0 * sum(r["success"] for r in sub) / max(1, len(sub)), 1),
            "mean_len": round(float(np.mean([r["length"] for r in sub])), 1),
            "mean_elbow_sat_pct": round(float(np.mean([r["elbow_sat_pct"] for r in sub])), 2),
            "mean_wrist_clip_pct": round(float(np.mean([r["wrist_clip_pct"] for r in sub])), 2),
            "mean_vis_err_mm": round(float(np.mean([r["vis_err_mm"] for r in sub])), 2),
            "mean_settled_ratio_pct": round(float(np.mean([r["settled_ratio_pct"] for r in sub])), 1),
        }
    overall_pass = sum(r["success"] for r in records)
    ch_sub = [r["settled_action_delta_rms"] for r in records if r["settled_action_ticks"] > 5]
    an_sub = [r["settled_action_norm_rms"] for r in records if r["settled_action_ticks"] > 5]
    return {
        "mode": mode,
        "mapper_type": mapper_type if mode == "vision" else "state",
        "domain_rand": domain_rand,
        "dr_scale": eff_dr,
        "drop_prob": drop_prob,
        "eval_edge_mode": bool(eval_edge_mode),
        "bg_presets": list(bg_presets) if bg_presets else None,
        "fixed_drop_height_m": fixed_drop_height_m,
        "fixed_bounce_solref": list(fixed_bounce_solref) if fixed_bounce_solref else None,
        "overall_passed": overall_pass,
        "overall_total": len(records),
        "overall_rate_pct": round(100.0 * overall_pass / max(1, len(records)), 2),
        "mean_elbow_sat_pct": round(float(np.mean([r["elbow_sat_pct"] for r in records])), 2),
        "mean_wrist_clip_pct": round(float(np.mean([r["wrist_clip_pct"] for r in records])), 2),
        "mean_vis_det_pct": round(float(np.mean([r["vis_det_pct"] for r in records])), 2),
        "mean_vis_err_mm": round(float(np.mean([r["vis_err_mm"] for r in records])), 2),
        "mean_settled_ratio_pct": round(float(np.mean([r["settled_ratio_pct"] for r in records])), 1),
        "mean_peak_bounce_mm": round(float(np.mean([r["peak_bounce_mm"] for r in records])), 1),
        "mean_settled_action_delta_rms": round(float(np.mean(ch_sub)), 4) if ch_sub else 0.0,
        "mean_settled_action_norm_rms": round(float(np.mean(an_sub)), 4) if an_sub else 0.0,
        "by_latency": by_lat,
    }


def render_audit_sheet(
    controller_path: Path,
    mapper_type: str,
    mapper_path: Path,
    out_img: Path,
    out_mp4: Path | None = None,
    seed: int = 777_001,
    dr_scale: float = 0.5,
    drop_prob: float = 0.0,
    drop_max_mm: float = 100.0,
    fixed_drop_height_m: float | None = None,
    fixed_bounce_solref: tuple[float, float] | None = None,
    eval_edge_mode: bool = False,
    bg_preset: str | None = None,
) -> None:
    """Render side-by-side wrist + 3D third-person visual audit with non-occluding top HUD banners."""
    ctrl = load_controller_v2(controller_path)
    poly = Poly2Mapper.load(mapper_path) if mapper_type == "poly2" else None
    est_runner = EstV2Runner(load_estimator_v2(mapper_path)) if mapper_type == "mlp" else None
    cnn_runner = None
    if mapper_type == "cnn_v3":
        v3_m, v3_ck = load_vision_net_v3(mapper_path, device="cpu")
        cnn_runner = VisionNetV3Runner(v3_m, ball_thresh=float(v3_ck.get("ball_thresh", 0.65)), device="cpu")
    fd = FdVelV2(blade_radius=BLADE_RADIUS_M)

    env = CN2DirectGraspEnv(
        obs_mode="image",
        image_hw=(360, 480),
        domain_rand=dr_scale > 0.0,
        dr_scale=float(dr_scale),
        min_latency=2,
        max_latency=2,
        act_hist=ctrl.act_hist,
        ball_noise=0.0,
        drop_prob=float(drop_prob),
        drop_max_height_m=float(drop_max_mm) * 1e-3,
        fixed_drop_height_m=fixed_drop_height_m,
        fixed_bounce_solref=fixed_bounce_solref,
        bounce_dr=(fixed_bounce_solref is None and drop_prob > 0.0),
        eval_edge_mode=bool(eval_edge_mode),
        eval_bg_preset=bg_preset,
        light_model=False,
        seed=seed,
    )
    obs, _ = env.reset(seed=seed)
    env._action_delay = 2
    env._delay_buf = [np.zeros(5, dtype=np.float64) for _ in range(2)]
    ren3p = mujoco.Renderer(env.m, height=360, width=480)
    cam3p = mujoco.MjvCamera()
    cam3p.lookat[:] = [0.16, 0.0, 0.18]
    cam3p.distance = 0.62
    cam3p.azimuth = 135
    cam3p.elevation = -22

    vw = None
    if out_mp4 is not None:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30, (960, 386))

    snapshots: dict[int, np.ndarray] = {}
    snap_steps = {0, 30, 120, 299}
    try:
        for t in range(env.max_steps):
            bgr = cv2.cvtColor(obs["image"], cv2.COLOR_RGB2BGR)
            det = detect_white_ball_on_blade(bgr)
            if cnn_runner is not None:
                pred = cnn_runner.predict(obs["image"], is_bgr=False)
                p_est, vis_ok = pred.uv_norm, bool(pred.ball_found)
                extra_tag = f"CNN p={pred.p_ball:.2f} ({pred.uv_norm[0]*75:+.0f},{pred.uv_norm[1]*75:+.0f})"
            else:
                f5 = extract_vis_feature(det)
                if poly is not None:
                    p_est, vis_ok = poly.predict_one(f5)
                else:
                    assert est_runner is not None
                    p_est, vis_ok = est_runner.update(f5)
                extra_tag = mapper_type.upper()
            b_obs = fd.update(p_est, visible=vis_ok)
            c_obs = env.controller_obs(ball_obs_override=b_obs)
            a = controller_action_v2(ctrl, c_obs)

            ren3p.update_scene(env.d, camera=cam3p)
            arm_bgr = cv2.cvtColor(ren3p.render(), cv2.COLOR_RGB2BGR)
            u_gt, w_gt, _, _ = env.ball_in_blade()
            dist_mm = float(np.hypot(u_gt, w_gt) * 1000.0)
            left = draw_detection_overlay(
                bgr,
                det,
                f"{extra_tag} t={t/30:.1f}s | dist={dist_mm:.1f}mm | bg={bg_preset or 'dr'}",
                banner_above=True,
            )
            banner3p = np.full((26, 480, 3), (18, 22, 30), dtype=np.uint8)
            cv2.putText(
                banner3p,
                f"3D Clamped ({mapper_type.upper()} | 5V cap={env._torque_cap_nm:.2f} Nm, lat=2+M2)",
                (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (240, 248, 255),
                1,
                cv2.LINE_AA,
            )
            right = np.vstack([banner3p, arm_bgr])
            pair = np.hstack([left, right])
            if vw is not None:
                vw.write(pair)
            if t in snap_steps:
                snapshots[t] = pair

            obs, _, te, tr, info = env.step(a)
            if te or tr:
                if 299 not in snapshots:
                    snapshots[t] = pair
                break
    finally:
        if vw is not None:
            vw.release()
        ren3p.close()
        env.close()

    keys = sorted(snapshots.keys())[:4]
    while len(keys) < 4:
        keys.append(keys[-1])
    grid = np.vstack([snapshots[k] for k in keys])
    out_img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate PPO V2/V3 on unseen seeds (state & full vision closed-loop).")
    p.add_argument("--controller", type=Path, required=True)
    p.add_argument("--mode", choices=["state", "vision"], default="state")
    p.add_argument("--mapper-type", choices=["poly2", "mlp", "cnn_v3"], default="poly2")
    p.add_argument("--mapper-path", type=Path, default=None)
    p.add_argument("--latency", default="0,1,2,3")
    p.add_argument("--episodes", type=int, default=50, help="Episodes per latency row (50 x 4 = 200)")
    p.add_argument("--dr-scale", type=float, default=0.5, help="Domain randomization scale in [0.0, 1.0]")
    p.add_argument("--no-dr", action="store_true")
    p.add_argument("--drop-prob", type=float, default=0.0, help="Fraction of vertical-drop episodes in eval")
    p.add_argument("--drop-max-mm", type=float, default=100.0, help="Max vertical drop height in eval (mm)")
    p.add_argument("--drop-height-mm", type=float, default=None, help="Optional fixed drop height in mm (e.g. 3 or 60)")
    p.add_argument("--bounce-solref", default="", help="Optional fixed 'tc,dr' solref (e.g. '0.010,0.16' for e~0.75)")
    p.add_argument("--eval-edge-mode", action="store_true", help="360-deg perimeter edge-recovery benchmark (r=45-68 mm + outward roll)")
    p.add_argument("--bg-presets", default="", help="Comma-separated SIM background presets (e.g. 'real_workbench,white_desk_glare,red_clutter_hard')")
    p.add_argument("--vision-device", default="cpu", help="Device for cnn_v3 inference ('cpu' or 'cuda')")
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--render-audit-img", type=Path, default=None)
    p.add_argument("--render-audit-mp4", type=Path, default=None)
    p.add_argument("--audit-seed", type=int, default=777_001)
    p.add_argument("--audit-edge", action="store_true", help="Force eval_edge_mode=True when rendering the audit sheet/mp4")
    a = p.parse_args()

    lats = [int(v) for v in a.latency.split(",")]
    bounce_sr = None
    if a.bounce_solref.strip():
        parts = [float(x.strip()) for x in a.bounce_solref.split(",")]
        assert len(parts) == 2
        bounce_sr = (parts[0], parts[1])
    bg_list = [x.strip() for x in a.bg_presets.split(",") if x.strip()] or None
    res = eval_episodes(
        a.controller,
        mode=a.mode,
        latencies=lats,
        episodes_per_lat=a.episodes,
        domain_rand=not a.no_dr,
        dr_scale=a.dr_scale,
        mapper_type=a.mapper_type,
        mapper_path=a.mapper_path,
        drop_prob=a.drop_prob,
        drop_max_mm=a.drop_max_mm,
        fixed_drop_height_m=None if a.drop_height_mm is None else a.drop_height_mm * 1e-3,
        fixed_bounce_solref=bounce_sr,
        eval_edge_mode=bool(a.eval_edge_mode),
        bg_presets=bg_list,
        vision_device=a.vision_device,
    )
    print(json.dumps(res, indent=2))
    if a.out_json:
        a.out_json.parent.mkdir(parents=True, exist_ok=True)
        a.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    if a.render_audit_img and a.mapper_path:
        render_audit_sheet(
            a.controller,
            a.mapper_type,
            a.mapper_path,
            a.render_audit_img,
            a.render_audit_mp4,
            seed=a.audit_seed,
            dr_scale=0.0 if a.no_dr else a.dr_scale,
            drop_prob=a.drop_prob,
            drop_max_mm=a.drop_max_mm,
            fixed_drop_height_m=None if a.drop_height_mm is None else a.drop_height_mm * 1e-3,
            fixed_bounce_solref=bounce_sr,
            eval_edge_mode=bool(a.eval_edge_mode or a.audit_edge),
            bg_preset=(bg_list[0] if bg_list else None),
        )


if __name__ == "__main__":
    main()
