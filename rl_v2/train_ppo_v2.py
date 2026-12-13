"""Train the V2 5 V grasp-robust PPO controller on `scene_cn2_direct_grasp.xml`.

Runs identically on local RTX 5070 Ti (30 s smoke tests) and Google Colab L4/A100 High-RAM (full 30M-50M runs).
Key engineering features:
  - Linear curriculum ramping `dr_scale` from `--dr-start` to `1.0` over `--curriculum-steps`.
  - Held-out fixed validation seed evaluator (`--val-every`, `--val-episodes`) at FULL `dr_scale=1.0`
    so `best.pt` is NEVER chosen on noisy training-buffer return.
  - Strict separation of physical termination (`V_next = 0`) vs time truncation (`V_next = V(final_obs)`).
  - Atomic checkpoint saves (`best.pt`, `last.pt`) and seamless `--resume`.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from rl_v2.env_cn2 import CN2DirectGraspEnv, REPO_ROOT
from rl_v2.ppo_v2 import ActorCriticV2, compute_gae, controller_action_v2, ppo_update
from rl_v2.vec_env_v2 import VecCN2Env

DEFAULT_OUT = REPO_ROOT / "rl_v2" / "outputs" / "ppo"


def atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def eval_validation_seeds(
    ac: ActorCriticV2,
    val_episodes: int,
    env_kwargs: dict,
    seed_base: int = 900_000,
    val_dr: float = 1.0,
) -> dict[str, float]:
    """Run deterministic held-out validation at val_dr across BOTH gentle put-down AND bouncy vertical drops."""
    ac_cpu = ac.to("cpu").eval()
    min_l, max_l = int(env_kwargs.get("min_latency", 0)), int(env_kwargs.get("max_latency", 3))
    lats = list(range(min_l, max_l + 1))

    n_put = max(4, val_episodes // 2)
    n_drop = max(4, val_episodes - n_put)

    def _run_split(
        n_eps: int,
        split_seed: int,
        fixed_h: float | None,
        drop_prob: float,
        bounce_sr: tuple[float, float] | None,
        eval_edge: bool = False,
    ):
        kw = dict(env_kwargs)
        kw["dr_scale"] = float(val_dr)
        kw["domain_rand"] = True
        kw["drop_prob"] = drop_prob
        kw["fixed_drop_height_m"] = fixed_h
        kw["fixed_bounce_solref"] = bounce_sr
        kw["eval_edge_mode"] = eval_edge
        env = CN2DirectGraspEnv(**kw, seed=split_seed)
        succ, lens, sats, clips, settles, chatters = [], [], [], [], [], []
        try:
            for i in range(n_eps):
                lat = lats[i % len(lats)]
                obs, _ = env.reset(seed=split_seed + i)
                env._action_delay = lat
                env._delay_buf = [np.zeros(5, dtype=np.float64) for _ in range(lat)]
                for t in range(env.max_steps):
                    a = controller_action_v2(ac_cpu, obs)
                    obs, _, te, tr, info = env.step(a)
                    if te or tr:
                        succ.append(float(info["is_success"]))
                        lens.append(t + 1)
                        sats.append(float(info["elbow_sat_ratio"]))
                        clips.append(float(info["wrist_clip_ratio"]))
                        settles.append(float(info.get("settled_ratio", 0.0)))
                        if int(info.get("settled_action_ticks", 0)) > 5:
                            chatters.append(float(info.get("settled_action_delta_rms", 0.0)))
                        break
        finally:
            env.close()
        return succ, lens, sats, clips, settles, chatters

    is_v3 = bool(env_kwargs.get("v3_edge_sim2real", False))
    if is_v3:
        n_each = max(4, val_episodes // 3)
        s_p, l_p, sat_p, cl_p, st_p, ch_p = _run_split(n_each, seed_base, fixed_h=0.003, drop_prob=0.0, bounce_sr=(0.010, 0.22))
        s_d, l_d, sat_d, cl_d, st_d, ch_d = _run_split(n_each, seed_base + 50_000, fixed_h=None, drop_prob=1.0, bounce_sr=(0.010, 0.16))
        s_e, l_e, sat_e, cl_e, st_e, ch_e = _run_split(n_each, seed_base + 100_000, fixed_h=0.004, drop_prob=0.0, bounce_sr=(0.010, 0.22), eval_edge=True)
        put_rate = float(np.mean(s_p)) if s_p else 0.0
        drop_rate = float(np.mean(s_d)) if s_d else 0.0
        edge_rate = float(np.mean(s_e)) if s_e else 0.0
        all_ch = ch_p + ch_d + ch_e
        return {
            "val_success": (put_rate + drop_rate + edge_rate) / 3.0,
            "val_putdown_success": put_rate,
            "val_drop_success": drop_rate,
            "val_edge_success": edge_rate,
            "val_chatter_rms": float(np.mean(all_ch)) if all_ch else 0.0,
            "val_settled_ratio": float(np.mean(st_p + st_d + st_e)) if (st_p or st_d or st_e) else 0.0,
            "val_len": float(np.mean(l_p + l_d + l_e)) if (l_p or l_d or l_e) else 0.0,
            "val_elbow_sat": float(np.mean(sat_p + sat_d + sat_e)) if (sat_p or sat_d or sat_e) else 0.0,
            "val_wrist_clip": float(np.mean(cl_p + cl_d + cl_e)) if (cl_p or cl_d or cl_e) else 0.0,
        }

    s_p, l_p, sat_p, cl_p, st_p, ch_p = _run_split(n_put, seed_base, fixed_h=0.003, drop_prob=0.0, bounce_sr=(0.010, 0.22))
    s_d, l_d, sat_d, cl_d, st_d, ch_d = _run_split(n_drop, seed_base + 50_000, fixed_h=None, drop_prob=1.0, bounce_sr=(0.010, 0.16))
    put_rate = float(np.mean(s_p)) if s_p else 0.0
    drop_rate = float(np.mean(s_d)) if s_d else 0.0
    all_ch = ch_p + ch_d
    return {
        "val_success": 0.5 * (put_rate + drop_rate),
        "val_putdown_success": put_rate,
        "val_drop_success": drop_rate,
        "val_edge_success": float("nan"),
        "val_chatter_rms": float(np.mean(all_ch)) if all_ch else 0.0,
        "val_settled_ratio": float(np.mean(st_p + st_d)) if (st_p or st_d) else 0.0,
        "val_len": float(np.mean(l_p + l_d)) if (l_p or l_d) else 0.0,
        "val_elbow_sat": float(np.mean(sat_p + sat_d)) if (sat_p or sat_d) else 0.0,
        "val_wrist_clip": float(np.mean(cl_p + cl_d)) if (cl_p or cl_d) else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train V2 5 V grasp-robust PPO controller.")
    p.add_argument("--name", default="cn2_v2_seed0")
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    p.add_argument("--iters", type=int, default=6000, help="Total PPO iterations (6000 x 5120 = 30.72M steps)")
    p.add_argument("--steps", type=int, default=128, help="Steps per env per iteration")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--envs-per-worker", type=int, default=4)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--reward-scale", type=float, default=0.1)
    p.add_argument("--ent-coef", type=float, default=0.0)
    p.add_argument("--min-latency", type=int, default=0)
    p.add_argument("--max-latency", type=int, default=3)
    p.add_argument("--act-hist", type=int, default=4)
    p.add_argument("--home-penalty", type=float, default=0.04)
    p.add_argument("--home-deadzone-deg", type=float, default=10.0)
    p.add_argument("--ready-pose-rand-deg", type=float, default=6.0)
    p.add_argument("--ball-noise", type=float, default=1.0)
    p.add_argument("--drop-prob", type=float, default=0.60, help="Fraction of vertical-drop episodes")
    p.add_argument("--drop-max-mm", type=float, default=120.0, help="Max vertical drop height above rubber (mm)")
    p.add_argument("--no-bounce-dr", action="store_true")
    p.add_argument("--no-parallax-noise", action="store_true")
    p.add_argument("--v3-edge-sim2real", action="store_true", help="Enable V3 full-blade edge recovery + zoned 5V anti-chatter + backlash/5V-sag DR")
    p.add_argument("--v3-quiet-5v", action="store_true", help="Enable V3 quiet-5V shaping (stronger center damping + elbow torque headroom penalty)")
    p.add_argument("--wide-grasp", action="store_true", help="Enable V4 wide grasp pitch (-8..+24 deg -> 16..48 deg) & roll (+-10 deg) DR")
    p.add_argument("--grasp-pitch-min", type=float, default=-8.0)
    p.add_argument("--grasp-pitch-max", type=float, default=24.0)
    p.add_argument("--grasp-roll-max", type=float, default=10.0)
    p.add_argument("--mix-high-margin-ready", action="store_true", help="Mix REAL_HIGH_MARGIN_READY_Q_DEG (21 deg margin) into episode home poses")
    p.add_argument("--init-from", type=Path, default=None, help="Optional pretrained controller .pt for warm-start fine-tuning")
    p.add_argument("--init-std-floor", type=float, default=0.32, help="Minimum exploration std when warm-starting")
    p.add_argument("--critic-warmup-iters", type=int, default=20, help="Value-only warmup iters when warm-starting (protects pretrained actor)")
    p.add_argument("--dr-start", type=float, default=0.30, help="Initial curriculum dr_scale")
    p.add_argument("--dr-max", type=float, default=1.0, help="Maximum curriculum dr_scale ceiling")
    p.add_argument("--curriculum-steps", type=int, default=5_000_000, help="Env steps to ramp dr_scale -> dr_max")
    p.add_argument("--val-every", type=int, default=200, help="Iterations between held-out validation checks")
    p.add_argument("--val-episodes", type=int, default=24)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(2)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = a.out_root / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = None
    if a.resume:
        last_pt = run_dir / "last.pt"
        if not last_pt.exists():
            raise SystemExit(f"--resume requested but {last_pt} does not exist")
        ckpt = torch.load(last_pt, map_location="cpu", weights_only=True)
        keep = {"iters", "save_every", "val_every", "val_episodes", "resume", "workers", "envs_per_worker", "name", "out_root"}
        for k, v in ckpt["args"].items():
            if k not in keep and hasattr(a, k):
                setattr(a, k, v)
        if ckpt["iter"] >= a.iters:
            print(f"[DONE] Already at iter {ckpt['iter']}/{a.iters}")
            return

    start_it = int(ckpt["iter"]) if ckpt else 0
    total = int(ckpt["steps"]) if ckpt else 0
    best_val = float(ckpt.get("best_val", -1.0)) if ckpt else -1.0

    args_dict = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    (run_dir / "args.json").write_text(json.dumps(args_dict, indent=2) + "\n", encoding="utf-8")

    env_kwargs = dict(
        obs_mode="controller",
        domain_rand=True,
        dr_scale=a.dr_start,
        min_latency=a.min_latency,
        max_latency=a.max_latency,
        act_hist=a.act_hist,
        home_penalty=a.home_penalty,
        home_deadzone_deg=a.home_deadzone_deg,
        ready_pose_rand_deg=a.ready_pose_rand_deg,
        ball_noise=a.ball_noise,
        drop_prob=a.drop_prob,
        drop_max_height_m=a.drop_max_mm * 1e-3,
        bounce_dr=not a.no_bounce_dr,
        parallax_noise=not a.no_parallax_noise,
        v3_edge_sim2real=bool(a.v3_edge_sim2real),
        v3_quiet_5v=bool(a.v3_quiet_5v),
        grasp_pitch_range_deg=(a.grasp_pitch_min, a.grasp_pitch_max) if a.wide_grasp else None,
        grasp_roll_range_deg=(-a.grasp_roll_max, a.grasp_roll_max) if a.wide_grasp else None,
        mix_high_margin_ready=bool(a.mix_high_margin_ready),
        light_model=True,
    )
    vec = VecCN2Env(a.workers, a.envs_per_worker, seed=a.seed * 100_000 + start_it * 31, **env_kwargs)
    N, T = vec.n_envs, a.steps
    ac = ActorCriticV2(obs_dim=vec.obs_dim, act_dim=vec.act_dim, hidden=a.hidden).to(dev)
    opt = torch.optim.Adam(ac.parameters(), lr=a.lr, eps=1e-5)
    if ckpt:
        ac.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        print(f"[RESUME] {a.name} from iter {start_it} ({total/1e6:.2f}M steps), best_val={best_val:.3f}", flush=True)
    elif a.init_from is not None:
        init_ckpt = torch.load(a.init_from, map_location="cpu", weights_only=True)
        ac.load_state_dict(init_ckpt["model"])
        with torch.no_grad():
            min_log_std = float(np.log(max(0.05, a.init_std_floor)))
            ac.log_std.data.clamp_(min=min_log_std)
        ac.to(dev)
        print(
            f"[WARM-START] Loaded weights from {a.init_from} (std_floor={a.init_std_floor:.2f}, mean_std={float(ac.log_std.exp().mean().detach()):.2f})",
            flush=True,
        )

    log_path = run_dir / "log.csv"
    fieldnames = [
        "iter", "steps", "fps", "dr_scale", "lr", "std", "pg", "vf", "ent", "kl", "clipfrac",
        "ep_return", "ep_len", "train_success", "train_elbow_sat", "train_wrist_clip",
        "val_success", "val_putdown_success", "val_drop_success", "val_edge_success",
        "val_chatter_rms", "val_settled_ratio", "val_len", "val_elbow_sat", "val_wrist_clip",
    ]
    if ckpt and log_path.exists():
        csv_f = open(log_path, "a", newline="", encoding="utf-8")
        writer = csv.DictWriter(csv_f, fieldnames=fieldnames, extrasaction="ignore")
    else:
        csv_f = open(log_path, "w", newline="", encoding="utf-8")
        writer = csv.DictWriter(csv_f, fieldnames=fieldnames)
        writer.writeheader()

    dr_max = float(np.clip(a.dr_max, a.dr_start, 1.0))
    cur_dr = a.dr_start if a.curriculum_steps > 0 else dr_max
    if total > 0 and a.curriculum_steps > 0:
        cur_dr = min(dr_max, a.dr_start + (dr_max - a.dr_start) * (total / a.curriculum_steps))
    vec.set_dr_scale(cur_dr)
    obs = vec.reset()

    recent = deque(maxlen=250)
    total0 = total
    t0 = time.time()

    print(
        f"[START] {a.name} | dev={dev} | envs={N} ({a.workers}x{a.envs_per_worker}) | "
        f"obs_dim={vec.obs_dim} | target={a.iters * T * N / 1e6:.2f}M steps | "
        f"home_penalty={a.home_penalty} (deadzone={a.home_deadzone_deg} deg) | dr={a.dr_start:.2f}->{dr_max:.2f}",
        flush=True,
    )

    try:
        for it in range(start_it + 1, a.iters + 1):
            # Linear LR decay + curriculum DR ramp
            lr_now = a.lr * max(0.02, 1.0 - (it - 1) / max(1, a.iters))
            for g in opt.param_groups:
                g["lr"] = lr_now
            if a.curriculum_steps > 0:
                new_dr = min(dr_max, a.dr_start + (dr_max - a.dr_start) * (total / a.curriculum_steps))
                if abs(new_dr - cur_dr) >= 0.02 or (new_dr >= dr_max and cur_dr < dr_max):
                    cur_dr = new_dr
                    vec.set_dr_scale(cur_dr)

            # 1. Rollout
            B = {
                "obs": np.zeros((T, N, vec.obs_dim), np.float32),
                "act": np.zeros((T, N, vec.act_dim), np.float32),
                "logp": np.zeros((T, N), np.float32),
                "val": np.zeros((T, N), np.float32),
                "rew": np.zeros((T, N), np.float32),
                "done": np.zeros((T, N), np.float32),
                "vnext": np.zeros((T, N), np.float32),
            }
            trunc_idx: list[tuple[int, int]] = []
            trunc_obs: list[np.ndarray] = []
            for t in range(T):
                o_t = torch.as_tensor(obs, device=dev)
                act, logp, val = ac.act(o_t)
                act_np = act.cpu().numpy()
                nobs, rew, term, trunc, fobs, eps = vec.step(act_np)
                B["obs"][t] = obs
                B["act"][t] = act_np
                B["logp"][t] = logp.cpu().numpy()
                B["val"][t] = val.cpu().numpy()
                B["rew"][t] = rew * a.reward_scale
                B["done"][t] = (term | trunc).astype(np.float32)
                for i in np.flatnonzero(trunc & ~term):
                    trunc_idx.append((t, int(i)))
                    trunc_obs.append(fobs[i])
                recent.extend(eps)
                obs = nobs
            total += T * N

            # 2. GAE (strictly bootstrapping ONLY truncated episodes, zeroing terminated ones)
            with torch.no_grad():
                v_all = ac.value(torch.as_tensor(np.concatenate([B["obs"][1:], obs[None]], axis=0), device=dev)).cpu().numpy()
                B["vnext"][:] = np.where(B["done"] > 0, 0.0, v_all)
                if trunc_obs:
                    vf = ac.value(torch.as_tensor(np.stack(trunc_obs), device=dev)).cpu().numpy()
                    for (t_i, e_i), v_i in zip(trunc_idx, vf):
                        B["vnext"][t_i, e_i] = v_i
            adv, ret = compute_gae(B["rew"], B["val"], B["vnext"], B["done"], a.gamma, a.lam)

            # 3. PPO update (during warm-start critic warmup, update critic only so pretrained actor isn't perturbed!)
            flat = lambda x: torch.as_tensor(x.reshape(T * N, *x.shape[2:]), device=dev)
            batch = {
                "obs": flat(B["obs"]),
                "act": flat(B["act"]),
                "logp": flat(B["logp"]),
                "adv": flat(adv),
                "ret": flat(ret),
            }
            if (a.init_from is not None) and (not ckpt) and (it <= a.critic_warmup_iters):
                for p_actor in list(ac.actor.parameters()) + [ac.log_std]:
                    p_actor.requires_grad_(False)
                s = ppo_update(ac, opt, batch, ent_coef=0.0)
                for p_actor in list(ac.actor.parameters()) + [ac.log_std]:
                    p_actor.requires_grad_(True)
            else:
                s = ppo_update(ac, opt, batch, ent_coef=a.ent_coef)

            # 4. Held-out validation & checkpointing
            val_metrics = {
                "val_success": float("nan"),
                "val_putdown_success": float("nan"),
                "val_drop_success": float("nan"),
                "val_edge_success": float("nan"),
                "val_chatter_rms": float("nan"),
                "val_settled_ratio": float("nan"),
                "val_len": float("nan"),
                "val_elbow_sat": float("nan"),
                "val_wrist_clip": float("nan"),
            }
            do_val = (it % a.val_every == 0) or (it == a.iters)
            if do_val:
                val_metrics = eval_validation_seeds(ac, a.val_episodes, env_kwargs, val_dr=dr_max)
                ac.to(dev).train()
                if val_metrics["val_success"] >= best_val:
                    best_val = val_metrics["val_success"]
                    atomic_save(
                        {
                            "model": {k: v.cpu() for k, v in ac.state_dict().items()},
                            "args": args_dict,
                            "iter": it,
                            "steps": total,
                            "val_metrics": val_metrics,
                        },
                        run_dir / "best.pt",
                    )

            if (it % a.save_every == 0) or (it == a.iters):
                atomic_save(
                    {
                        "model": {k: v.cpu() for k, v in ac.state_dict().items()},
                        "opt": opt.state_dict(),
                        "args": args_dict,
                        "iter": it,
                        "steps": total,
                        "best_val": best_val,
                    },
                    run_dir / "last.pt",
                )

            fps = int((total - total0) / max(1e-3, time.time() - t0))
            row = {
                "iter": it,
                "steps": total,
                "fps": fps,
                "dr_scale": round(cur_dr, 3),
                "lr": lr_now,
                "std": float(ac.log_std.exp().mean().detach()),
                **s,
                "ep_return": float(np.mean([e["ret"] for e in recent])) if recent else float("nan"),
                "ep_len": float(np.mean([e["length"] for e in recent])) if recent else float("nan"),
                "train_success": float(np.mean([e["success"] for e in recent])) if recent else float("nan"),
                "train_elbow_sat": float(np.mean([e["elbow_sat_ratio"] for e in recent])) if recent else float("nan"),
                "train_wrist_clip": float(np.mean([e["wrist_clip_ratio"] for e in recent])) if recent else float("nan"),
                **val_metrics,
            }
            writer.writerow(row)
            csv_f.flush()

            if it == 1 or it % 25 == 0 or do_val:
                eta_min = (time.time() - t0) / max(1, it - start_it) * (a.iters - it) / 60.0
                edge_str = f" edge={val_metrics['val_edge_success']:.2f}" if a.v3_edge_sim2real else ""
                ch_str = f" ch={val_metrics['val_chatter_rms']:.2f}" if a.v3_edge_sim2real else ""
                val_str = (
                    f" | VAL succ={val_metrics['val_success']:.2f} "
                    f"(put={val_metrics['val_putdown_success']:.2f} drop={val_metrics['val_drop_success']:.2f}{edge_str} "
                    f"settle={val_metrics['val_settled_ratio']*100:.0f}%{ch_str}) "
                    f"len={val_metrics['val_len']:.0f} sat={val_metrics['val_elbow_sat']*100:.1f}%"
                    if do_val
                    else ""
                )
                print(
                    f"it {it:5d}/{a.iters} ({total/1e6:5.2f}M) fps={fps:6d} eta={eta_min:4.1f}m dr={cur_dr:.2f} | "
                    f"tr_succ={row['train_success']:.2f} len={row['ep_len']:5.1f} ret={row['ep_return']:6.1f} "
                    f"kl={s['kl']:.4f} std={row['std']:.2f}{val_str}",
                    flush=True,
                )
    finally:
        csv_f.close()
        vec.close()

    summary = {
        "name": a.name,
        "steps": total,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_val_success": round(best_val, 4),
        "best_ckpt": "best.pt",
        "last_ckpt": "last.pt",
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
