"""P2: Matched 200-seed 5V/7.4V/12V torque comparison and DR / paddle-mass ablation.

Does NOT modify any vendored upstream files in `balance/`. Runs pure CPU physics
(`obs_mode="controller"`, `CUDA_VISIBLE_DEVICES=""`) across the exact same 200
(latency, seed) pairs used in P0.2 (`seed=10000..10039`, `latency=0,1,2,3,4`).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

BALANCE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BALANCE_ROOT))

_G: dict = {}


def _apply_overrides(env, cfg: dict) -> None:
    """Override actuator forcerange and/or paddle mass/inertia on the compiled MuJoCo model."""
    m = env.m
    # 1. Paddle mass & inertia override (upstream XML baseline is 90 g, NOT randomized by env._randomize)
    mass_g = cfg["paddle_mass_g"]
    if mass_g != 90:
        pid = m.body("paddle").id
        scale = (mass_g / 1000.0) / 0.090
        m.body_mass[pid] = 0.090 * scale
        m.body_inertia[pid] = np.array([2.5e-4, 4.0e-4, 2.5e-4]) * scale

    # 2. Nominal actuator forcerange override before _randomize() uses _nominal["frc"]
    frc = cfg["forcerange_nm"]
    if frc is not None:
        arr = np.tile(np.array([-frc, frc], dtype=np.float64), (len(env.act_ids), 1))
        m.actuator_forcerange[env.act_ids] = arr
        env._nominal["frc"] = arr.copy()


def _init(cfg: dict) -> None:
    import torch
    from sim.env import BalanceEnv
    from sim.policies import load_controller

    torch.set_num_threads(1)
    _G["cfg"] = cfg
    ac = _G["controller"] = load_controller(str(BALANCE_ROOT / "weights/controller.pt"))
    ta = ac.train_args
    env = BalanceEnv(
        obs_mode="controller",
        domain_rand=cfg["domain_rand"],
        light_model=True,
        grip_rot_deg=-90.0,
        act_hist=ac.act_hist,
        max_latency=cfg["max_lat"],
        servo_rand=cfg["servo_rand"] if cfg["servo_rand"] is not None else ta.get("servo_rand", False),
        ball_noise=cfg["ball_noise"] if cfg["ball_noise"] is not None else ta.get("ball_noise", 0.0),
    )
    _apply_overrides(env, cfg)
    _G["env"] = env


def _episode(job: tuple[int, int]) -> dict:
    from sim.policies import controller_action

    lat, seed = job
    cfg, env = _G["cfg"], _G["env"]
    obs, _ = env.reset(seed=seed)

    # If fixed_forcerange is requested, pin actuator_forcerange after _randomize() so servo_rand
    # still randomizes kp/kv while force cap stays strictly at the specified voltage limit.
    if cfg.get("fixed_forcerange") and cfg["forcerange_nm"] is not None:
        frc = cfg["forcerange_nm"]
        env.m.actuator_forcerange[env.act_ids] = np.array([-frc, frc], dtype=np.float64)

    env._action_delay = lat
    env._delay_buf = [np.zeros(5)] * lat

    peak_force = np.zeros(5, dtype=np.float64)
    sat_steps = 0
    frc_cap = float(np.max(np.abs(env.m.actuator_forcerange[env.act_ids])))
    max_z_drop_mm = 0.0
    c0, _ = env.blade_frame()[:2]

    for t in range(env.max_steps):
        a = controller_action(_G["controller"], env.controller_obs())
        obs, r, te, tr, info = env.step(a)
        f = np.abs(env.d.actuator_force[env.act_ids])
        peak_force = np.maximum(peak_force, f)
        if np.any(f >= 0.99 * frc_cap):
            sat_steps += 1
        c_now, _ = env.blade_frame()[:2]
        max_z_drop_mm = max(max_z_drop_mm, float((c0[2] - c_now[2]) * 1000.0))
        if te or tr:
            break

    return dict(
        lat=lat,
        seed=seed,
        success=bool(info["is_success"]),
        length=t + 1,
        dist_mm=float(info["dist"] * 1000.0),
        fell=bool(info["fell"]),
        bad_qacc=bool(info["bad_qacc"]),
        max_force_nm=round(float(np.max(peak_force)), 4),
        wrist_peak_nm=round(float(peak_force[3]), 4),
        elbow_peak_nm=round(float(peak_force[2]), 4),
        sat_step_frac=round(sat_steps / max(t + 1, 1), 4),
        max_z_drop_mm=round(max_z_drop_mm, 2),
    )


def run_experiment(name: str, cfg: dict, latencies: list[int], episodes: int = 40, seed0: int = 10_000, workers: int = 6) -> dict:
    t0 = time.time()
    jobs = [(lat, seed0 + i) for lat in latencies for i in range(episodes)]
    full_cfg = {**cfg, "max_lat": max(latencies)}
    with mp.get_context("spawn").Pool(workers, _init, (full_cfg,)) as pool:
        res = pool.map(_episode, jobs, chunksize=2)
    elapsed = time.time() - t0

    by_lat = {}
    for lat in latencies:
        rs = [r for r in res if r["lat"] == lat]
        by_lat[str(lat)] = {
            "success": sum(r["success"] for r in rs),
            "episodes": len(rs),
            "success_rate": round(sum(r["success"] for r in rs) / len(rs), 4),
            "mean_len": round(float(np.mean([r["length"] for r in rs])), 1),
            "mean_dist_mm": round(float(np.mean([r["dist_mm"] for r in rs])), 1),
            "mean_max_force_nm": round(float(np.mean([r["max_force_nm"] for r in rs])), 3),
            "mean_sat_frac": round(float(np.mean([r["sat_step_frac"] for r in rs])), 4),
        }
    total_succ = sum(r["success"] for r in res)
    summary = {
        "name": name,
        "config": cfg,
        "latencies": latencies,
        "episodes_per_latency": episodes,
        "seed0": seed0,
        "total_episodes": len(res),
        "total_success": total_succ,
        "success_rate": round(total_succ / len(res), 4),
        "mean_len": round(float(np.mean([r["length"] for r in res])), 1),
        "mean_dist_mm": round(float(np.mean([r["dist_mm"] for r in res])), 1),
        "mean_max_force_nm": round(float(np.mean([r["max_force_nm"] for r in res])), 3),
        "mean_elbow_peak_nm": round(float(np.mean([r["elbow_peak_nm"] for r in res])), 3),
        "mean_wrist_peak_nm": round(float(np.mean([r["wrist_peak_nm"] for r in res])), 3),
        "mean_sat_frac": round(float(np.mean([r["sat_step_frac"] for r in res])), 4),
        "mean_max_z_drop_mm": round(float(np.mean([r["max_z_drop_mm"] for r in res])), 2),
        "elapsed_s": round(elapsed, 2),
        "by_latency": by_lat,
        "episodes": res,
    }
    print(
        f"[{name:28s}] {total_succ:3d}/{len(res):<3d} ({summary['success_rate']*100:5.1f}%) | "
        f"len={summary['mean_len']:5.1f} | dist={summary['mean_dist_mm']:5.1f}mm | "
        f"maxF={summary['mean_max_force_nm']:.3f}Nm (el={summary['mean_elbow_peak_nm']:.3f}, wr={summary['mean_wrist_peak_nm']:.3f}) | "
        f"sat={summary['mean_sat_frac']*100:5.1f}% | drop={summary['mean_max_z_drop_mm']:5.1f}mm ({elapsed:.1f}s)"
    )
    return summary


def main() -> None:
    ev_dir = BALANCE_ROOT / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    lats_all = [0, 1, 2, 3, 4]

    # Part A: Voltage / torque comparison on exact same 200 seeds (90 g upstream paddle + 200 g real-paddle assumption)
    voltage_specs = [
        ("baseline_335_dr", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=3.35, fixed_forcerange=False, paddle_mass_g=90)),
        ("12v_294_fixed", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=2.94, fixed_forcerange=True, paddle_mass_g=90)),
        ("74v_191_fixed", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=1.91, fixed_forcerange=True, paddle_mass_g=90)),
        ("5v_1348_fixed_90g", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=1.348, fixed_forcerange=True, paddle_mass_g=90)),
        ("5v_1348_dr_90g", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=1.348, fixed_forcerange=False, paddle_mass_g=90)),
        ("5v_0876_peak65_90g", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=0.876, fixed_forcerange=True, paddle_mass_g=90)),
        ("5v_0350_cont_90g", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=0.350, fixed_forcerange=True, paddle_mass_g=90)),
        ("47v_1267_fixed_90g", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=1.267, fixed_forcerange=True, paddle_mass_g=90)),
    ]

    v_results = {}
    print("=== PART A: VOLTAGE / TORQUE COMPARISON (90g paddle, matched 200 seeds) ===")
    for name, cfg in voltage_specs:
        v_results[name] = run_experiment(name, cfg, lats_all)

    # Save individual 5V evidence JSONs per plan P2
    for key, fname in [
        ("5v_1348_fixed_90g", "eval_5v_1348.json"),
        ("5v_0876_peak65_90g", "eval_5v_0876.json"),
        ("5v_0350_cont_90g", "eval_5v_0350.json"),
    ]:
        (ev_dir / fname).write_text(json.dumps(v_results[key], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Part B: DR & paddle-mass ablation on matched seeds
    ablation_specs = [
        ("dr_full_90g_335", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=3.35, fixed_forcerange=False, paddle_mass_g=90), lats_all),
        ("no_domain_rand_90g", dict(domain_rand=False, servo_rand=False, ball_noise=0.0, forcerange_nm=3.35, fixed_forcerange=True, paddle_mass_g=90), lats_all),
        ("max_latency_0_only", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=3.35, fixed_forcerange=False, paddle_mass_g=90), [0]),
        ("no_servo_rand_90g", dict(domain_rand=True, servo_rand=False, ball_noise=1.0, forcerange_nm=3.35, fixed_forcerange=True, paddle_mass_g=90), lats_all),
        ("no_ball_noise_90g", dict(domain_rand=True, servo_rand=True, ball_noise=0.0, forcerange_nm=3.35, fixed_forcerange=False, paddle_mass_g=90), lats_all),
        ("paddle_150g_335", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=3.35, fixed_forcerange=False, paddle_mass_g=150), lats_all),
        ("paddle_200g_335", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=3.35, fixed_forcerange=False, paddle_mass_g=200), lats_all),
        ("paddle_150g_5v_1348", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=1.348, fixed_forcerange=True, paddle_mass_g=150), lats_all),
        ("paddle_200g_5v_1348", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=1.348, fixed_forcerange=True, paddle_mass_g=200), lats_all),
        ("paddle_200g_5v_0876", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=0.876, fixed_forcerange=True, paddle_mass_g=200), lats_all),
        ("paddle_200g_74v_191", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=1.91, fixed_forcerange=True, paddle_mass_g=200), lats_all),
        ("paddle_200g_12v_294", dict(domain_rand=True, servo_rand=True, ball_noise=1.0, forcerange_nm=2.94, fixed_forcerange=True, paddle_mass_g=200), lats_all),
    ]

    a_results = {}
    print("\n=== PART B: DR & PADDLE-MASS ABLATION (matched seeds; paddle mass is NOT randomized in upstream DR) ===")
    for name, cfg, lats in ablation_specs:
        a_results[name] = run_experiment(name, cfg, lats)

    # Write compact combined summary JSON (without bulky per-episode arrays)
    def strip_eps(d: dict) -> dict:
        return {k: v for k, v in d.items() if k != "episodes"}

    combined = {
        "note": (
            "Matched-seed pure-CPU controller evaluation comparing upstream 3.35 N·m vs 5V/4.7V/7.4V/12V "
            "and DR / unrandomized paddle-mass (90g/150g/200g) ablations. Does NOT claim reproduction of "
            "113/120 camera-loop results on 5V hardware; zecice physical kit voltage remains unverified."
        ),
        "seed_protocol": "seed=10000..10039 x latency=0,1,2,3,4 (200 episodes; 40 episodes for max_latency=0)",
        "voltage_comparison_90g": {k: strip_eps(v) for k, v in v_results.items()},
        "dr_and_mass_ablation": {k: strip_eps(v) for k, v in a_results.items()},
    }
    (ev_dir / "p2_5v_and_dr_summary.json").write_text(json.dumps(combined, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved P2 evidence to {ev_dir / 'p2_5v_and_dr_summary.json'}")


if __name__ == "__main__":
    main()
