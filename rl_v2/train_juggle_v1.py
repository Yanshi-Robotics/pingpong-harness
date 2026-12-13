"""Train the dedicated 5 V SO-101 low-bounce (5-15 cm) juggling PPO policy (`controller_juggle_v1.pt`).

Uses `CN2JuggleEnv` (dt=0.001 s strictly passive restitution, 38-D blind-flight memory obs, 0.08 rad/tick)
and saves standard `ActorCriticV2` checkpoints loadable natively by `rl_v2.ppo_v2.load_controller_v2()`.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from rl_v2.env_cn2 import REPO_ROOT
from rl_v2.env_cn2_juggle import CN2JuggleEnv, JUGGLE_DUALCAM_OBS_DIM, JUGGLE_ORACLE_OBS_DIM
from rl_v2.harness.juggle_supervisor import JUGGLE_OBS_DIM
from rl_v2.ppo_v2 import ActorCriticV2, compute_gae, controller_action_v2, ppo_update

DEFAULT_OUT = REPO_ROOT / "rl_v2" / "outputs" / "juggle_ppo"


def atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _juggle_worker(pipe, n_envs: int, seed: int, kwargs: dict) -> None:
    envs = [CN2JuggleEnv(**kwargs, seed=seed + i) for i in range(n_envs)]
    rets = [0.0] * n_envs
    lens = [0] * n_envs
    try:
        while True:
            cmd, payload = pipe.recv()
            if cmd == "reset":
                obs = np.stack([e.reset()[0] for e in envs])
                rets = [0.0] * n_envs
                lens = [0] * n_envs
                pipe.send(obs)
            elif cmd == "set_dr_scale":
                for e in envs:
                    e.set_dr_scale(float(payload))
                pipe.send(True)
            elif cmd == "step":
                obs_l, rew_l, term_l, trunc_l, fobs_l, eps = [], [], [], [], [], []
                for i, (e, a) in enumerate(zip(envs, payload)):
                    o, r, te, tr, info = e.step(a)
                    rets[i] += r
                    lens[i] += 1
                    fobs = o
                    if te or tr:
                        eps.append(
                            {
                                "ret": rets[i],
                                "length": lens[i],
                                "success": bool(info["is_success"]),
                                "survived": bool(tr and not te),
                                "tap_count": int(info["tap_count"]),
                                "in_band_taps": int(info["in_band_taps"]),
                                "in_band_ratio": float(info["in_band_ratio"]),
                                "mean_apex_cm": float(info["mean_apex_cm"]),
                                "elbow_sat_ratio": float(info["elbow_sat_ratio"]),
                                "wrist_clip_ratio": float(info["wrist_clip_ratio"]),
                            }
                        )
                        o, _ = e.reset()
                        rets[i] = 0.0
                        lens[i] = 0
                    obs_l.append(o)
                    rew_l.append(r)
                    term_l.append(te)
                    trunc_l.append(tr)
                    fobs_l.append(fobs)
                pipe.send(
                    (
                        np.stack(obs_l),
                        np.asarray(rew_l, dtype=np.float32),
                        np.asarray(term_l, dtype=bool),
                        np.asarray(trunc_l, dtype=bool),
                        np.stack(fobs_l),
                        eps,
                    )
                )
            elif cmd == "close":
                for e in envs:
                    e.close()
                break
    finally:
        pipe.close()


class VecJuggleEnv:
    def __init__(self, workers: int = 10, envs_per_worker: int = 4, seed: int = 0, **env_kwargs):
        self.workers = int(workers)
        self.envs_per_worker = int(envs_per_worker)
        self.n_envs = self.workers * self.envs_per_worker
        mode_obs = str(env_kwargs.get("obs_mode", "controller"))
        if mode_obs == "oracle":
            self.obs_dim = JUGGLE_ORACLE_OBS_DIM
        elif mode_obs == "dualcam":
            self.obs_dim = JUGGLE_DUALCAM_OBS_DIM
        else:
            self.obs_dim = JUGGLE_OBS_DIM
        self.act_dim = 5
        ctx = mp.get_context("spawn")
        self._pipes = []
        self._procs = []
        for w in range(self.workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(
                target=_juggle_worker,
                args=(child, self.envs_per_worker, seed + 1000 * w, env_kwargs),
                daemon=True,
            )
            p.start()
            child.close()
            self._pipes.append(parent)
            self._procs.append(p)

    def reset(self) -> np.ndarray:
        for pipe in self._pipes:
            pipe.send(("reset", None))
        return np.concatenate([pipe.recv() for pipe in self._pipes], axis=0)

    def set_dr_scale(self, scale: float) -> None:
        for pipe in self._pipes:
            pipe.send(("set_dr_scale", float(scale)))
        for pipe in self._pipes:
            pipe.recv()

    def step(self, actions: np.ndarray):
        k = self.envs_per_worker
        for w, pipe in enumerate(self._pipes):
            pipe.send(("step", actions[w * k : (w + 1) * k]))
        res = [pipe.recv() for pipe in self._pipes]
        return (
            np.concatenate([r[0] for r in res], axis=0),
            np.concatenate([r[1] for r in res], axis=0),
            np.concatenate([r[2] for r in res], axis=0),
            np.concatenate([r[3] for r in res], axis=0),
            np.concatenate([r[4] for r in res], axis=0),
            [e for r in res for e in r[5]],
        )

    def close(self) -> None:
        for pipe in self._pipes:
            try:
                pipe.send(("close", None))
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()


def eval_juggle_validation(
    ac: ActorCriticV2,
    val_episodes: int,
    env_kwargs: dict,
    seed_base: int = 920_000,
    val_dr: float = 1.0,
) -> dict[str, float]:
    """Deterministic held-out full-DR validation across BOTH resting launch and mid-air return."""
    ac_cpu = ac.to("cpu").eval()
    kw = dict(env_kwargs)
    kw["dr_scale"] = float(val_dr)
    kw["domain_rand"] = True
    env = CN2JuggleEnv(**kw, seed=seed_base)
    n_rest = max(4, val_episodes // 2)
    n_drop = max(4, val_episodes - n_rest)
    surv, succ, taps, in_taps, in_ratios, apexes, sats, clips, lens = [], [], [], [], [], [], [], [], []
    try:
        for split_idx, (mode_name, n_eps) in enumerate([("rest", n_rest), ("drop", n_drop)]):
            env.fixed_start_mode = mode_name
            for i in range(n_eps):
                obs, _ = env.reset(seed=seed_base + split_idx * 10_000 + i)
                if hasattr(ac_cpu, "reset_hidden"):
                    ac_cpu.reset_hidden()
                for t in range(env.max_steps):
                    a = controller_action_v2(ac_cpu, obs)
                    obs, _, te, tr, info = env.step(a)
                    if te or tr:
                        surv.append(float(tr and not te))
                        succ.append(float(info["is_success"]))
                        taps.append(float(info["tap_count"]))
                        in_taps.append(float(info["in_band_taps"]))
                        if info["tap_count"] > 0:
                            in_ratios.append(float(info["in_band_ratio"]))
                            apexes.append(float(info["mean_apex_cm"]))
                        sats.append(float(info["elbow_sat_ratio"]))
                        clips.append(float(info["wrist_clip_ratio"]))
                        lens.append(t + 1)
                        break
    finally:
        env.close()

    surv_rate = float(np.mean(surv)) if surv else 0.0
    succ_rate = float(np.mean(succ)) if succ else 0.0
    mean_taps = float(np.mean(taps)) if taps else 0.0
    mean_in_taps = float(np.mean(in_taps)) if in_taps else 0.0
    mean_in_ratio = float(np.mean(in_ratios)) if in_ratios else 0.0
    mean_apex = float(np.mean(apexes)) if apexes else 0.0
    mean_sat = float(np.mean(sats)) if sats else 0.0
    # Principled best-checkpoint selector: zero-tap static balancer ALWAYS scores 0.000!
    active_gate = min(1.0, mean_in_taps / 3.0)
    score = active_gate * (
        0.45 * succ_rate
        + 0.25 * surv_rate
        + 0.25 * min(1.0, mean_in_taps / 12.0)
        + 0.05 * mean_in_ratio
    ) - 0.15 * max(0.0, mean_sat - 0.35)
    return {
        "val_score": float(score),
        "val_success": succ_rate,
        "val_survival": surv_rate,
        "val_taps": mean_taps,
        "val_in_band_taps": mean_in_taps,
        "val_in_band_ratio": mean_in_ratio,
        "val_mean_apex_cm": mean_apex,
        "val_len": float(np.mean(lens)) if lens else 0.0,
        "val_elbow_sat": mean_sat,
        "val_wrist_clip": float(np.mean(clips)) if clips else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train SO-101 5 V low-bounce juggling PPO controller.")
    p.add_argument("--name", default="cn2_juggle_v1_seed0")
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    p.add_argument("--obs-mode", choices=["controller", "oracle", "dualcam"], default="controller")
    p.add_argument("--no-balance-residual", action="store_true")
    p.add_argument("--init-from", type=Path, default=None)
    p.add_argument("--init-std", type=float, default=0.50)
    p.add_argument("--critic-warmup-iters", type=int, default=0, help="Value-only warmup iters when warm-starting from DAgger")
    p.add_argument("--iters", type=int, default=2600, help="Total PPO iterations (2600 x 5120 = 13.31M steps)")
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--envs-per-worker", type=int, default=4)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--reward-scale", type=float, default=0.1)
    p.add_argument("--ent-coef", type=float, default=0.0025)
    p.add_argument("--min-latency", type=int, default=0)
    p.add_argument("--max-latency", type=int, default=2)
    p.add_argument("--dr-start", type=float, default=0.35)
    p.add_argument("--dr-max", type=float, default=1.0)
    p.add_argument("--curriculum-steps", type=int, default=3_000_000)
    p.add_argument("--val-every", type=int, default=150)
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
    if a.resume and (run_dir / "last.pt").exists():
        ckpt = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
        if ckpt["iter"] >= a.iters:
            print(f"[DONE] Already at iter {ckpt['iter']}/{a.iters}", flush=True)
            return

    start_it = int(ckpt["iter"]) if ckpt else 0
    total = int(ckpt["steps"]) if ckpt else 0
    best_score = float(ckpt.get("best_score", -1e9)) if ckpt else -1e9

    args_dict = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    (run_dir / "args.json").write_text(json.dumps(args_dict, indent=2) + "\n", encoding="utf-8")

    env_kwargs = dict(
        obs_mode=a.obs_mode,
        use_balance_residual=not a.no_balance_residual,
        domain_rand=True,
        dr_scale=a.dr_start,
        min_latency=a.min_latency,
        max_latency=a.max_latency,
        light_model=True,
    )
    vec = VecJuggleEnv(a.workers, a.envs_per_worker, seed=a.seed * 100_000 + start_it * 31, **env_kwargs)
    N, T = vec.n_envs, a.steps
    ac = ActorCriticV2(obs_dim=vec.obs_dim, act_dim=vec.act_dim, hidden=a.hidden, init_std=a.init_std).to(dev)
    opt = torch.optim.Adam(ac.parameters(), lr=a.lr, eps=1e-5)
    if ckpt:
        ac.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        print(f"[RESUME] {a.name} from iter {start_it} ({total/1e6:.2f}M steps), best_score={best_score:.3f}", flush=True)
    elif a.init_from is not None:
        init_ck = torch.load(a.init_from, map_location="cpu", weights_only=True)
        ac.load_state_dict(init_ck["model"])
        with torch.no_grad():
            ac.log_std.data.fill_(float(np.log(max(0.10, a.init_std))))
        ac.to(dev)
        print(f"[WARM-START] Loaded weights from {a.init_from} (init_std={a.init_std:.2f})", flush=True)

    log_path = run_dir / "log.csv"
    fieldnames = [
        "iter", "steps", "fps", "dr_scale", "lr", "std", "pg", "vf", "ent", "kl",
        "ep_return", "ep_len", "train_surv", "train_taps", "train_in_band_taps",
        "train_apex_cm", "train_elbow_sat",
        "val_score", "val_success", "val_survival", "val_taps", "val_in_band_taps",
        "val_in_band_ratio", "val_mean_apex_cm", "val_len", "val_elbow_sat", "val_wrist_clip",
    ]
    if ckpt and log_path.exists():
        csv_f = open(log_path, "a", newline="", encoding="utf-8")
        writer = csv.DictWriter(csv_f, fieldnames=fieldnames, extrasaction="ignore")
    else:
        csv_f = open(log_path, "w", newline="", encoding="utf-8")
        writer = csv.DictWriter(csv_f, fieldnames=fieldnames, extrasaction="ignore")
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
        f"[START JUGGLE V1] {a.name} | dev={dev} | envs={N} ({a.workers}x{a.envs_per_worker}) | "
        f"obs_dim={vec.obs_dim} | target={a.iters * T * N / 1e6:.2f}M steps | dr={a.dr_start:.2f}->{dr_max:.2f}",
        flush=True,
    )

    try:
        for it in range(start_it + 1, a.iters + 1):
            lr_now = a.lr * max(0.03, 1.0 - (it - 1) / max(1, a.iters))
            for g in opt.param_groups:
                g["lr"] = lr_now
            if a.curriculum_steps > 0:
                new_dr = min(dr_max, a.dr_start + (dr_max - a.dr_start) * (total / a.curriculum_steps))
                if abs(new_dr - cur_dr) >= 0.02 or (new_dr >= dr_max and cur_dr < dr_max):
                    cur_dr = new_dr
                    vec.set_dr_scale(cur_dr)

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
                for idx in np.where(trunc & ~term)[0]:
                    trunc_idx.append((t, int(idx)))
                    trunc_obs.append(fobs[idx])
                recent.extend(eps)
                obs = nobs

            with torch.no_grad():
                last_v = ac.value(torch.as_tensor(obs, device=dev)).cpu().numpy()
                B["vnext"][:-1] = B["val"][1:] * (1.0 - B["done"][:-1])
                B["vnext"][-1] = last_v * (1.0 - B["done"][-1])
                if trunc_obs:
                    tv = ac.value(torch.as_tensor(np.stack(trunc_obs), device=dev)).cpu().numpy()
                    for (ti, ei), v_val in zip(trunc_idx, tv):
                        B["vnext"][ti, ei] = v_val

            adv, ret = compute_gae(B["rew"], B["val"], B["vnext"], B["done"], gamma=a.gamma, lam=a.lam)
            batch = {
                "obs": torch.as_tensor(B["obs"].reshape(-1, vec.obs_dim), device=dev),
                "act": torch.as_tensor(B["act"].reshape(-1, vec.act_dim), device=dev),
                "logp": torch.as_tensor(B["logp"].reshape(-1), device=dev),
                "adv": torch.as_tensor(adv.reshape(-1), device=dev),
                "ret": torch.as_tensor(ret.reshape(-1), device=dev),
            }
            if a.init_from is not None and (it - start_it) <= a.critic_warmup_iters:
                # Critic-only warmup: protects distilled actor weights while value head calibrates!
                for p_par in ac.actor.parameters():
                    p_par.requires_grad_(False)
                ac.log_std.requires_grad_(False)
                stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0}
                n_s = batch["obs"].shape[0]
                mb = max(1, n_s // 8)
                for _ in range(6):
                    perm = torch.randperm(n_s, device=dev)
                    for bi in range(8):
                        idx = perm[bi * mb : (bi + 1) * mb]
                        vf = 0.5 * (ac.value(batch["obs"][idx]) - batch["ret"][idx]).pow(2).mean()
                        opt.zero_grad(set_to_none=True)
                        vf.backward()
                        torch.nn.utils.clip_grad_norm_(ac.critic.parameters(), 0.5)
                        opt.step()
                        stats["vf"] += float(vf.item()) / 48.0
                for p_par in ac.actor.parameters():
                    p_par.requires_grad_(True)
                ac.log_std.requires_grad_(True)
            else:
                stats = ppo_update(ac, opt, batch, epochs=10, minibatches=8, ent_coef=a.ent_coef)
                # Keep exploration alive through full DR ramp (floor 0.12 for first 60% of training, then polish)
                if it < int(0.60 * a.iters):
                    with torch.no_grad():
                        ac.log_std.data.clamp_(min=float(np.log(0.12)))
            total += T * N
            fps = (total - total0) / max(1e-3, time.time() - t0)
            std_now = float(ac.log_std.exp().mean().detach().cpu())

            row: dict[str, object] = {
                "iter": it,
                "steps": total,
                "fps": round(fps, 1),
                "dr_scale": round(cur_dr, 3),
                "lr": round(lr_now, 7),
                "std": round(std_now, 3),
                "pg": round(stats["pg"], 4),
                "vf": round(stats["vf"], 4),
                "ent": round(stats["ent"], 3),
                "kl": round(stats["kl"], 5),
                "ep_return": round(float(np.mean([e["ret"] for e in recent])), 2) if recent else 0.0,
                "ep_len": round(float(np.mean([e["length"] for e in recent])), 1) if recent else 0.0,
                "train_surv": round(float(np.mean([e["survived"] for e in recent])), 3) if recent else 0.0,
                "train_taps": round(float(np.mean([e["tap_count"] for e in recent])), 2) if recent else 0.0,
                "train_in_band_taps": round(float(np.mean([e["in_band_taps"] for e in recent])), 2) if recent else 0.0,
                "train_apex_cm": round(float(np.mean([e["mean_apex_cm"] for e in recent if e["tap_count"] > 0] or [0.0])), 2),
                "train_elbow_sat": round(float(np.mean([e["elbow_sat_ratio"] for e in recent])), 3) if recent else 0.0,
            }

            if it % a.val_every == 0 or it == a.iters:
                val_m = eval_juggle_validation(ac, a.val_episodes, env_kwargs, seed_base=920_000 + a.seed * 1000)
                ac.to(dev)
                row.update({k: round(v, 4) for k, v in val_m.items()})
                print(
                    f"[VAL it={it:4d} {total/1e6:5.2f}M dr={cur_dr:.2f} fps={fps:5.0f}] "
                    f"score={val_m['val_score']:.3f} succ={val_m['val_success']*100:5.1f}% "
                    f"surv={val_m['val_survival']*100:5.1f}% taps={val_m['val_taps']:4.1f} "
                    f"(5-15cm:{val_m['val_in_band_taps']:4.1f} / {val_m['val_in_band_ratio']*100:4.0f}%) "
                    f"apex={val_m['val_mean_apex_cm']:4.1f}cm sat={val_m['val_elbow_sat']*100:4.1f}%",
                    flush=True,
                )
                if val_m["val_score"] > best_score:
                    best_score = val_m["val_score"]
                    atomic_save(
                        {
                            "model": ac.state_dict(),
                            "arch": getattr(ac, "arch", "mlp"),
                            "obs_dim": int(vec.obs_dim),
                            "hidden": int(a.hidden),
                            "sensor_mode": "wrist_top" if a.obs_mode == "dualcam" else "wrist_only",
                            "iter": it,
                            "steps": total,
                            "best_score": best_score,
                            "val_metrics": val_m,
                            "args": args_dict,
                        },
                        run_dir / "best.pt",
                    )
                    print(f"  -> NEW BEST saved ({best_score:.3f})", flush=True)
            elif it % 25 == 0 or it == 1:
                print(
                    f"[it={it:4d} {total/1e6:5.2f}M dr={cur_dr:.2f} fps={fps:5.0f}] "
                    f"ret={row['ep_return']:6.1f} len={row['ep_len']:5.1f} surv={row['train_surv']*100:4.0f}% "
                    f"taps={row['train_taps']:4.1f} (5-15:{row['train_in_band_taps']:4.1f}) "
                    f"apex={row['train_apex_cm']:4.1f}cm sat={row['train_elbow_sat']*100:4.1f}% std={std_now:.2f}",
                    flush=True,
                )

            writer.writerow(row)
            csv_f.flush()

            if it % a.save_every == 0 or it == a.iters:
                atomic_save(
                    {
                        "model": ac.state_dict(),
                        "arch": getattr(ac, "arch", "mlp"),
                        "obs_dim": int(vec.obs_dim),
                        "hidden": int(a.hidden),
                        "sensor_mode": "wrist_top" if a.obs_mode == "dualcam" else "wrist_only",
                        "opt": opt.state_dict(),
                        "iter": it,
                        "steps": total,
                        "best_score": best_score,
                        "args": args_dict,
                    },
                    run_dir / "last.pt",
                )
    finally:
        csv_f.close()
        vec.close()


if __name__ == "__main__":
    main()
