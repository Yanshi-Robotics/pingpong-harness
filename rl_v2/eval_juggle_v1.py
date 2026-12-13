"""Closed-loop single-wrist-camera (`VisionNet V3` + `BalanceFirstJuggleSupervisor`) evaluator for Juggle V1.

Runs BOTH `steady_pop` and `rhythm_juggle` across unseen seeds on `studio_clean` and `real_workbench`
backgrounds, measuring real physical bounce heights, blind-flight recaptures, 5V elbow saturation,
and rendering 4-panel visual audit sheets + a side-by-side 3D/Wrist-Cam MP4 video.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
import torch

from rl_v2.env_cn2 import BLADE_RADIUS_M, FdVelV2
from rl_v2.env_cn2_juggle import CN2JuggleEnv, JUGGLE_CTRL_DT_S
from rl_v2.harness.config import HarnessConfig
from rl_v2.harness.juggle_supervisor import BalanceFirstJuggleSupervisor, JUGGLE_ACTION_SCALE_RAD
from rl_v2.ppo_v2 import controller_action_v2, load_controller_v2
from rl_v2.vision_net_v3 import VisionNetV3Runner, load_vision_net_v3


def _build_balance_obs_34(env: CN2JuggleEnv, b_obs_4d: np.ndarray, bal_hist: np.ndarray) -> np.ndarray:
    """Build exact V3 Balance 34-D observation matching `CN2DirectGraspEnv.controller_obs()`."""
    q_off = (env.d.qpos[env.q_adr] - env.ep_home_q) / 0.2
    qd = env.d.qvel[env.v_adr] * 0.1
    return np.concatenate([b_obs_4d, q_off, qd, bal_hist.ravel()]).astype(np.float32)


def eval_closed_loop_juggle(
    *,
    balance_ckpt: Path,
    juggle_ckpt: Path,
    vision_ckpt: Path,
    rhythm: str = "steady_pop",
    sensor_mode: str = "wrist_only",
    bg_preset: str = "real_workbench",
    episodes: int = 200,
    max_steps: int = 450,  # 15 s @ 30.3 Hz
    seed_base: int = 700_000,
    dr_scale: float = 1.0,
    vision_device: str = "cuda",
    record_4panel_path: Path | None = None,
    record_video_path: Path | None = None,
) -> dict:
    if str(vision_device).lower() == "cpu":
        torch.set_num_threads(1)
    ctrl_bal = load_controller_v2(balance_ckpt)
    ctrl_jug = load_controller_v2(juggle_ckpt)
    jug_obs_dim = int(getattr(ctrl_jug, "obs_dim", 38))
    if jug_obs_dim == 41:
        sensor_mode = "wrist_top_fusion"
    v3_model, v3_ck = load_vision_net_v3(vision_ckpt, device=vision_device)
    cnn_runner = VisionNetV3Runner(
        v3_model,
        ball_thresh=float(v3_ck.get("ball_thresh", 0.85)),
        blade_thresh=float(v3_ck.get("blade_thresh", 0.50)),
        device=vision_device,
    )
    cfg = HarnessConfig(juggle_rhythm=rhythm, juggle_sensor_mode=sensor_mode)

    env = CN2JuggleEnv(
        obs_mode="image",
        image_hw=(240, 320),
        max_steps=max_steps,
        use_balance_residual=False,  # BalanceFirstJuggleSupervisor externally blends V3 Balance + Juggle V1!
        domain_rand=True,
        dr_scale=dr_scale,
        min_latency=0,
        max_latency=2,
        fixed_start_mode="rest",
        eval_bg_preset=bg_preset,
        light_model=False,
        seed=seed_base,
    )

    ren_3d = None
    cam_3d = None
    if record_4panel_path is not None or record_video_path is not None:
        ren_3d = mujoco.Renderer(env.m, height=360, width=480)
        cam_3d = mujoco.MjvCamera()
        cam_3d.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam_3d.lookat[:] = [0.24, 0.0, 0.25]
        cam_3d.distance = 0.72
        cam_3d.azimuth = 142.0
        cam_3d.elevation = -16.0

    records: list[dict] = []
    captured_frames: list[np.ndarray] = []
    panel_frames: dict[str, np.ndarray] = {}
    best_rec_taps = -1
    recorded_seed: int | None = None
    want_media = record_4panel_path is not None or record_video_path is not None
    t_eval_start = time.time()

    try:
        for i in range(episodes):
            ep_seed = seed_base + i
            obs, _ = env.reset(seed=ep_seed)
            fd = FdVelV2(blade_radius=BLADE_RADIUS_M, dt=JUGGLE_CTRL_DT_S)
            cnn_runner.reset()
            ctrl_jug.reset_hidden()
            top_rng = np.random.default_rng(ep_seed + 88_888)
            sup = BalanceFirstJuggleSupervisor(
                cfg,
                balance_policy_fn=lambda o34: controller_action_v2(ctrl_bal, o34),
                juggle_policy_fn=lambda o_j: controller_action_v2(ctrl_jug, o_j),
                juggle_obs_dim=jug_obs_dim,
                juggle_reset_fn=ctrl_jug.reset_hidden,
            )
            bal_hist = np.zeros((4, 5), dtype=np.float64)
            rescue_count = 0
            prev_phase = sup.phase
            low_vis_ok = 0
            low_vis_tot = 0
            high_blind_ok = 0
            high_blind_tot = 0
            # Record candidate media among the first 12 episodes until we capture a >=3-tap rollout
            do_record_ep = want_media and (i < 12) and (best_rec_taps < 3)
            ep_frames: list[np.ndarray] = []
            ep_panels: dict[str, np.ndarray] = {}

            for t in range(max_steps):
                rgb = obs["image"]
                pred = cnn_runner.predict(rgb, is_bgr=False)
                vis_ok = bool(pred.ball_found)
                p_est = np.asarray(pred.uv_norm, dtype=np.float64)
                b_obs = fd.update(p_est, visible=vis_ok)
                dist_mm = float(math.hypot(float(b_obs[0]), float(b_obs[1])) * BLADE_RADIUS_M * 1000.0) if vis_ok else 0.0

                u_true, w_true, h_true, _ = env.ball_in_blade()
                h_gap_cm = max(0.0, (h_true - env.ball_radius) * 100.0)
                top_uv_norm = None
                top_h_cm = 0.0
                top_vis = False
                if sensor_mode == "wrist_top_fusion":
                    # Realistic Top-cam measurement with 2.5 mm XY jitter, 1.0 cm height jitter & 5% frame dropout
                    top_vis = bool(top_rng.uniform() >= 0.05) and (math.hypot(u_true, w_true) <= 0.14)
                    if top_vis:
                        top_uv_norm = (
                            float(np.clip((u_true + top_rng.normal(0.0, 0.0025)) / BLADE_RADIUS_M, -1.6, 1.6)),
                            float(np.clip((w_true + top_rng.normal(0.0, 0.0025)) / BLADE_RADIUS_M, -1.6, 1.6)),
                        )
                        top_h_cm = float(np.clip(h_gap_cm + top_rng.normal(0.0, 1.0), 0.0, 28.0))
                if h_gap_cm < 2.2:
                    low_vis_tot += 1
                    if vis_ok:
                        low_vis_ok += 1
                elif h_gap_cm >= 4.2:
                    high_blind_tot += 1
                    if not vis_ok:
                        high_blind_ok += 1

                obs_34 = _build_balance_obs_34(env, b_obs, bal_hist)
                step_act = sup.compute_action(
                    obs_34=obs_34,
                    b_obs_4d=b_obs,
                    ball_visible=vis_ok,
                    dist_mm=dist_mm,
                    dt_s=JUGGLE_CTRL_DT_S,
                    q_meas_deg=np.rad2deg(env.d.qpos[env.q_adr]),
                    qd_meas_deg_s=np.rad2deg(env.d.qvel[env.v_adr]),
                    q_home_deg=np.rad2deg(env.ep_home_q),
                    q_target_deg=np.rad2deg(env._q_target),
                    top_uv_norm=top_uv_norm,
                    top_h_cm=top_h_cm,
                    top_visible=top_vis,
                )
                if step_act.phase == "rescue_balance" and prev_phase != "rescue_balance":
                    rescue_count += 1
                prev_phase = step_act.phase

                # Always keep V3 Balance's 4-step action history fresh
                bal_hist = np.roll(bal_hist, 1, axis=0)
                bal_hist[0] = (
                    step_act.bal_action_5 if step_act.bal_action_5 is not None else step_act.action_5
                )

                # Scale action precisely into CN2JuggleEnv's action_scale (0.04 for Balance, 0.08 for Juggle V1)
                a_env = step_act.action_5 * (float(step_act.action_scale_rad) / float(env.action_scale))
                obs, _, te, tr, info = env.step(a_env)

                if do_record_ep and ren_3d is not None and cam_3d is not None:
                    ren_3d.update_scene(env.d, camera=cam_3d)
                    side_bgr = cv2.cvtColor(ren_3d.render(), cv2.COLOR_RGB2BGR)
                    wrist_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                    wrist_big = cv2.resize(wrist_bgr, (480, 360), interpolation=cv2.INTER_LINEAR)
                    # Draw clean HUD on wrist view
                    hud_col = (80, 230, 120) if vis_ok else (0, 190, 255)
                    vis_txt = f"VISION: BALL ({pred.p_ball:.2f})" if vis_ok else f"BLIND FLIGHT ({sup._t_blind_s*1000:.0f}ms)"
                    cv2.rectangle(wrist_big, (8, 8), (472, 62), (20, 22, 26), -1)
                    cv2.putText(wrist_big, vis_txt, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, hud_col, 2)
                    cv2.putText(
                        wrist_big,
                        f"phase={step_act.phase} | h={h_gap_cm:4.1f}cm | taps={info['tap_count']} (5-15:{info['in_band_taps']})",
                        (16, 54),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        (230, 235, 240),
                        1,
                    )
                    cv2.rectangle(side_bgr, (8, 8), (472, 38), (20, 22, 26), -1)
                    cv2.putText(
                        side_bgr,
                        f"SO-101 5V ({rhythm}/{bg_preset}) seed={ep_seed} t={t/30.3:4.1f}s",
                        (12, 29),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.46,
                        (240, 240, 240),
                        1,
                    )
                    pair = np.hstack([side_bgr, wrist_big])
                    ep_frames.append(pair)
                    # Capture 4 canonical storytelling keyframes for 4-panel sheet
                    if "1_lock" not in ep_panels and step_act.phase == "lock_center" and t >= 4:
                        ep_panels["1_lock"] = pair.copy()
                    if "2_launch" not in ep_panels and step_act.phase == "juggle_tap" and h_gap_cm >= 1.8:
                        ep_panels["2_launch"] = pair.copy()
                    if "3_blind_apex" not in ep_panels and (not vis_ok) and h_gap_cm >= 4.0:
                        ep_panels["3_blind_apex"] = pair.copy()
                    if "4_recapture" not in ep_panels and info["tap_count"] >= 2 and vis_ok and h_gap_cm < 2.2:
                        ep_panels["4_recapture"] = pair.copy()

                if te or tr:
                    if do_record_ep and int(info["tap_count"]) > best_rec_taps:
                        best_rec_taps = int(info["tap_count"])
                        recorded_seed = ep_seed
                        captured_frames = ep_frames
                        panel_frames = ep_panels
                    records.append(
                        {
                            "seed": ep_seed,
                            "survived": bool(tr and not te),
                            "length": t + 1,
                            "duration_s": round((t + 1) * JUGGLE_CTRL_DT_S, 2),
                            "phys_taps": int(info["tap_count"]),
                            "in_band_taps": int(info["in_band_taps"]),
                            "in_band_ratio": round(float(info["in_band_ratio"]), 3),
                            "mean_apex_cm": round(float(info["mean_apex_cm"]), 2),
                            "max_apex_cm": round(float(info["max_apex_cm"]), 2),
                            "sup_recaptures": int(step_act.tap_count),
                            "rescue_triggers": int(rescue_count),
                            "elbow_sat_pct": round(float(info["elbow_sat_ratio"] * 100.0), 2),
                            "wrist_clip_pct": round(float(info["wrist_clip_ratio"] * 100.0), 2),
                            "low_vis_pct": round(100.0 * low_vis_ok / max(1, low_vis_tot), 1),
                            "high_blind_pct": round(100.0 * high_blind_ok / max(1, high_blind_tot), 1) if high_blind_tot else 0.0,
                        }
                    )
                    if (i + 1) % 10 == 0 or (i + 1) == episodes:
                        el = time.time() - t_eval_start
                        eta = el * (episodes - (i + 1)) / max(1, i + 1)
                        print(
                            f"[EVAL {rhythm}/{bg_preset}] {i+1:3d}/{episodes} | "
                            f"taps={np.mean([r['phys_taps'] for r in records]):.2f} "
                            f"ge1={100*np.mean([r['phys_taps']>=1 for r in records]):.1f}% "
                            f"elapsed={el:.0f}s eta={eta:.0f}s",
                            flush=True,
                        )
                    break
    finally:
        if ren_3d is not None:
            ren_3d.close()
        env.close()

    # Save 4-panel JPG (fallback to evenly spaced frames if a rare milestone wasn't hit on ep 0)
    if record_4panel_path is not None and (panel_frames or captured_frames):
        order = ["1_lock", "2_launch", "3_blind_apex", "4_recapture"]
        chosen = []
        for idx, k in enumerate(order):
            if k in panel_frames:
                chosen.append(panel_frames[k])
            elif captured_frames:
                fi = min(len(captured_frames) - 1, int((idx + 0.5) * len(captured_frames) / 4))
                chosen.append(captured_frames[fi])
        if len(chosen) == 4:
            grid = np.vstack([np.hstack([chosen[0], chosen[1]]), np.hstack([chosen[2], chosen[3]])])
            record_4panel_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(record_4panel_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    # Save MP4
    if record_video_path is not None and captured_frames:
        record_video_path.parent.mkdir(parents=True, exist_ok=True)
        h, w = captured_frames[0].shape[:2]
        vw = cv2.VideoWriter(str(record_video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
        for f in captured_frames:
            vw.write(f)
        vw.release()

    apexes_all = [r["mean_apex_cm"] for r in records if r["phys_taps"] > 0]
    in_ratios_all = [r["in_band_ratio"] for r in records if r["phys_taps"] > 0]
    summary = {
        "rhythm": rhythm,
        "bg_preset": bg_preset,
        "episodes": len(records),
        "max_steps": max_steps,
        "survival_pct": round(100.0 * float(np.mean([r["survived"] for r in records])), 2),
        "ge_1_tap_pct": round(100.0 * float(np.mean([r["phys_taps"] >= 1 for r in records])), 2),
        "ge_3_taps_pct": round(100.0 * float(np.mean([r["phys_taps"] >= 3 for r in records])), 2),
        "ge_5_taps_pct": round(100.0 * float(np.mean([r["phys_taps"] >= 5 for r in records])), 2),
        "mean_duration_s": round(float(np.mean([r["duration_s"] for r in records])), 2),
        "mean_phys_taps": round(float(np.mean([r["phys_taps"] for r in records])), 2),
        "mean_in_band_taps": round(float(np.mean([r["in_band_taps"] for r in records])), 2),
        "in_band_5_15_pct": round(100.0 * float(np.mean(in_ratios_all)), 2) if in_ratios_all else 0.0,
        "mean_apex_cm": round(float(np.mean(apexes_all)), 2) if apexes_all else 0.0,
        "p90_apex_cm": round(float(np.percentile([r["max_apex_cm"] for r in records if r["phys_taps"] > 0] or [0.0], 90)), 2),
        "mean_sup_recaptures": round(float(np.mean([r["sup_recaptures"] for r in records])), 2),
        "mean_rescue_triggers": round(float(np.mean([r["rescue_triggers"] for r in records])), 2),
        "mean_elbow_sat_pct": round(float(np.mean([r["elbow_sat_pct"] for r in records])), 2),
        "mean_wrist_clip_pct": round(float(np.mean([r["wrist_clip_pct"] for r in records])), 2),
        "low_vis_det_pct": round(float(np.mean([r["low_vis_pct"] for r in records])), 2),
        "high_blind_pct": round(float(np.mean([r["high_blind_pct"] for r in records])), 2),
        "recorded_seed": recorded_seed,
    }
    return {"summary": summary, "records": records}


def main() -> None:
    p = argparse.ArgumentParser(description="Closed-loop VisionNet V3 + BalanceFirstJuggleSupervisor evaluator.")
    p.add_argument("--balance-ckpt", type=Path, required=True)
    p.add_argument("--juggle-ckpt", type=Path, required=True)
    p.add_argument("--vision-ckpt", type=Path, required=True)
    p.add_argument("--rhythm", choices=["steady_pop", "rhythm_juggle"], default="steady_pop")
    p.add_argument("--sensor-mode", choices=["wrist_only", "wrist_top_fusion"], default="wrist_only")
    p.add_argument("--bg-preset", default="real_workbench")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--max-steps", type=int, default=450)
    p.add_argument("--seed-base", type=int, default=700_000)
    p.add_argument("--dr-scale", type=float, default=1.0)
    p.add_argument("--vision-device", default="cuda")
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-4panel", type=Path, default=None)
    p.add_argument("--out-video", type=Path, default=None)
    a = p.parse_args()

    res = eval_closed_loop_juggle(
        balance_ckpt=a.balance_ckpt,
        juggle_ckpt=a.juggle_ckpt,
        vision_ckpt=a.vision_ckpt,
        rhythm=a.rhythm,
        sensor_mode=a.sensor_mode,
        bg_preset=a.bg_preset,
        episodes=a.episodes,
        max_steps=a.max_steps,
        seed_base=a.seed_base,
        dr_scale=a.dr_scale,
        vision_device=a.vision_device,
        record_4panel_path=a.out_4panel,
        record_video_path=a.out_video,
    )
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(res["summary"], indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
