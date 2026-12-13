"""DAgger Teacher->Student distillation for SO-101 5 V low-bounce juggling (MLP / GRU / TCN, 38-D & 41-D Dual-Cam).

Distills the privileged 33-D Oracle Teacher (`obs_mode="oracle"`, exact 3D ball pos/vel & blade normal)
into deployable student architectures under FULL domain randomization (`dr_scale=1.0`):
  - `--arch mlp` (`ActorCriticV2`): single-step feedforward student (38-D wrist-only or 41-D Wrist+Top Dual-Cam).
  - `--arch gru` (`RecurrentActorCriticV2`): full-episode sequence BPTT GRU maintaining ballistic memory through
    wrist-cam blind flight (`h > 3.5 cm`), with exact `t=0` hidden reset parity.
  - `--arch tcn` (`TCNActorCriticV2`): causal dilated 1D-Conv over `L=16` frames (`~0.53 s` full bounce window),
    with exact `ep_obs[0]` left-padding parity matching `TCNActorCriticV2.step_action()`.
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from rl_v2.env_cn2_juggle import CN2JuggleEnv, JUGGLE_DUALCAM_OBS_DIM
from rl_v2.harness.juggle_supervisor import JUGGLE_OBS_DIM
from rl_v2.ppo_v2 import (
    ActorCriticV2,
    RecurrentActorCriticV2,
    TCNActorCriticV2,
    controller_action_v2,
    load_controller_v2,
)
from rl_v2.train_juggle_v1 import atomic_save, eval_juggle_validation


def _build_student(arch: str, obs_dim: int, hidden: int, seq_len: int) -> nn.Module:
    arch = str(arch).lower()
    if arch == "gru":
        return RecurrentActorCriticV2(obs_dim=obs_dim, act_dim=5, hidden=hidden, init_std=0.20)
    if arch == "tcn":
        return TCNActorCriticV2(obs_dim=obs_dim, act_dim=5, hidden=hidden, seq_len=seq_len, init_std=0.20)
    return ActorCriticV2(obs_dim=obs_dim, act_dim=5, hidden=hidden, init_std=0.20)


def _collect_worker(
    teacher_path: str,
    student_state: dict,
    arch: str,
    obs_mode: str,
    obs_dim: int,
    hidden: int,
    seq_len: int,
    beta: float,
    steps_target: int,
    seed: int,
    dr_scale: float,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict]:
    torch.set_num_threads(1)
    teacher = load_controller_v2(teacher_path)
    student = _build_student(arch, obs_dim, hidden, seq_len).eval()
    student.load_state_dict(student_state)

    env = CN2JuggleEnv(
        obs_mode=obs_mode,
        use_balance_residual=False,
        domain_rand=True,
        dr_scale=dr_scale,
        min_latency=0,
        max_latency=2,
        light_model=True,
        seed=seed,
    )
    episodes: list[tuple[np.ndarray, np.ndarray]] = []
    cur_obs: list[np.ndarray] = []
    cur_act: list[np.ndarray] = []
    taps_l, inb_l, surv_l, lens_l = [], [], [], []
    rng = np.random.default_rng(seed + 17)
    try:
        obs_s, _ = env.reset(seed=seed)
        student.reset_hidden()
        ep_len = 0
        # Episode-level mixing keeps trajectories smooth & realistic for temporal students (GRU/TCN)
        use_teacher_ep = bool(rng.uniform() < beta)
        for _ in range(steps_target):
            obs33 = env.oracle_obs_33()
            a_t = controller_action_v2(teacher, obs33)
            cur_obs.append(obs_s.astype(np.float32, copy=True))
            cur_act.append(a_t.astype(np.float32, copy=True))
            if beta >= 0.999:
                a_exec = a_t
            elif beta <= 0.001:
                a_exec = controller_action_v2(student, obs_s)
            else:
                a_s = controller_action_v2(student, obs_s)
                if arch in ("gru", "tcn"):
                    a_exec = a_t if use_teacher_ep else a_s
                else:
                    a_exec = a_t if rng.uniform() < beta else a_s
            obs_s, _, te, tr, info = env.step(a_exec)
            ep_len += 1
            if te or tr:
                episodes.append((np.stack(cur_obs, axis=0), np.stack(cur_act, axis=0)))
                cur_obs.clear()
                cur_act.clear()
                taps_l.append(int(info["tap_count"]))
                inb_l.append(int(info["in_band_taps"]))
                surv_l.append(float(tr and not te))
                lens_l.append(ep_len)
                obs_s, _ = env.reset()
                student.reset_hidden()
                ep_len = 0
                use_teacher_ep = bool(rng.uniform() < beta)
        if len(cur_obs) >= 8:
            episodes.append((np.stack(cur_obs, axis=0), np.stack(cur_act, axis=0)))
    finally:
        env.close()
    stats = {
        "episodes": len(lens_l),
        "mean_len": float(np.mean(lens_l)) if lens_l else 0.0,
        "surv": float(np.mean(surv_l)) if surv_l else 0.0,
        "taps": float(np.mean(taps_l)) if taps_l else 0.0,
        "in_band_taps": float(np.mean(inb_l)) if inb_l else 0.0,
    }
    return episodes, stats


def _extract_tcn_windows(episodes: list[tuple[np.ndarray, np.ndarray]], seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Build exact left-padded `(N, L, D)` windows matching `TCNActorCriticV2.step_action()`."""
    wins_l: list[np.ndarray] = []
    acts_l: list[np.ndarray] = []
    L = int(seq_len)
    for obs_ep, act_ep in episodes:
        T, D = obs_ep.shape
        pad = np.repeat(obs_ep[0:1], L - 1, axis=0)
        padded = np.concatenate([pad, obs_ep], axis=0)  # (T + L - 1, D)
        # Zero-copy sliding window view along axis 0 -> (T, L, D)
        idx = np.arange(T)[:, None] + np.arange(L)[None, :]
        wins_l.append(padded[idx])
        acts_l.append(act_ep)
    return np.concatenate(wins_l, axis=0), np.concatenate(acts_l, axis=0)


def _train_epoch_mlp(
    student: ActorCriticV2,
    opt: torch.optim.Optimizer,
    loss_fn: nn.Module,
    episodes: list[tuple[np.ndarray, np.ndarray]],
    batch_size: int,
    dev: torch.device,
) -> float:
    obs_all = np.concatenate([e[0] for e in episodes], axis=0)
    act_all = np.concatenate([e[1] for e in episodes], axis=0)
    n = obs_all.shape[0]
    obs_t = torch.from_numpy(obs_all).to(dev)
    act_t = torch.from_numpy(act_all).to(dev)
    perm = torch.randperm(n, device=dev)
    tot_l, n_b = 0.0, 0
    for bi in range(0, n, batch_size):
        idx = perm[bi : bi + batch_size]
        pred = student.actor(obs_t[idx]).clamp(-1.2, 1.2)
        loss = loss_fn(pred, act_t[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(student.actor.parameters(), 1.0)
        opt.step()
        tot_l += float(loss.item())
        n_b += 1
    return tot_l / max(1, n_b)


def _train_epoch_gru(
    student: RecurrentActorCriticV2,
    opt: torch.optim.Optimizer,
    episodes: list[tuple[np.ndarray, np.ndarray]],
    ep_batch_size: int,
    dev: torch.device,
) -> float:
    """Exact full-episode BPTT with `h0=None` at `t=0` and masked SmoothL1 loss."""
    n_eps = len(episodes)
    order = np.random.permutation(n_eps)
    tot_l, n_b = 0.0, 0
    loss_fn = nn.SmoothL1Loss(beta=0.15, reduction="none")
    for bi in range(0, n_eps, ep_batch_size):
        chunk = [episodes[int(i)] for i in order[bi : bi + ep_batch_size]]
        B = len(chunk)
        T_max = max(e[0].shape[0] for e in chunk)
        D = chunk[0][0].shape[1]
        obs_pad = np.zeros((B, T_max, D), dtype=np.float32)
        act_pad = np.zeros((B, T_max, 5), dtype=np.float32)
        mask = np.zeros((B, T_max, 1), dtype=np.float32)
        for k, (oe, ae) in enumerate(chunk):
            tk = oe.shape[0]
            obs_pad[k, :tk] = oe
            act_pad[k, :tk] = ae
            mask[k, :tk, 0] = 1.0
        obs_t = torch.from_numpy(obs_pad).to(dev)
        act_t = torch.from_numpy(act_pad).to(dev)
        mask_t = torch.from_numpy(mask).to(dev)
        pred, _ = student.forward_seq(obs_t, None)
        pred = pred.clamp(-1.2, 1.2)
        per_elem = loss_fn(pred, act_t) * mask_t
        loss = per_elem.sum() / torch.clamp(mask_t.sum() * 5.0, min=1.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        tot_l += float(loss.item())
        n_b += 1
    return tot_l / max(1, n_b)


def _train_epoch_tcn(
    student: TCNActorCriticV2,
    opt: torch.optim.Optimizer,
    loss_fn: nn.Module,
    wins_np: np.ndarray,
    acts_np: np.ndarray,
    batch_size: int,
    dev: torch.device,
) -> float:
    n = wins_np.shape[0]
    order = np.random.permutation(n)
    tot_l, n_b = 0.0, 0
    for bi in range(0, n, batch_size):
        idx = order[bi : bi + batch_size]
        w_t = torch.from_numpy(wins_np[idx]).to(dev)
        a_t = torch.from_numpy(acts_np[idx]).to(dev)
        pred = student.forward_window(w_t).clamp(-1.2, 1.2)
        loss = loss_fn(pred, a_t)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        tot_l += float(loss.item())
        n_b += 1
    return tot_l / max(1, n_b)


def main() -> None:
    p = argparse.ArgumentParser(description="DAgger distillation: 33-D Oracle Teacher -> MLP / GRU / TCN Juggle Student.")
    p.add_argument("--teacher-ckpt", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--arch", choices=["mlp", "gru", "tcn"], default="mlp")
    p.add_argument("--sensor-mode", choices=["wrist_only", "wrist_top"], default="wrist_only")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--seq-len", type=int, default=16)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--steps-per-round", type=int, default=40_000)
    p.add_argument("--max-buffer", type=int, default=260_000)
    p.add_argument("--epochs-per-round", type=int, default=14)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--ep-batch-size", type=int, default=48, help="Episodes per batch for GRU full-episode BPTT")
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--val-episodes", type=int, default=30)
    p.add_argument("--dr-scale", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    obs_mode = "dualcam" if a.sensor_mode == "wrist_top" else "controller"
    obs_dim = JUGGLE_DUALCAM_OBS_DIM if obs_mode == "dualcam" else JUGGLE_OBS_DIM

    student = _build_student(a.arch, obs_dim, a.hidden, a.seq_len).to(dev)
    params = student.actor.parameters() if a.arch == "mlp" else student.parameters()
    opt = torch.optim.Adam(params, lr=a.lr, weight_decay=1e-5)
    loss_fn = nn.SmoothL1Loss(beta=0.15)

    ep_ring: deque[tuple[np.ndarray, np.ndarray]] = deque()
    buf_steps = 0

    best_score = -1e9
    best_val_metrics: dict = {}
    history: list[dict] = []

    val_env_kwargs = dict(
        obs_mode=obs_mode,
        use_balance_residual=False,
        domain_rand=True,
        dr_scale=a.dr_scale,
        min_latency=0,
        max_latency=2,
        light_model=True,
    )

    ctx = mp.get_context("spawn")
    t0 = time.time()
    # Smooth beta schedule from pure teacher (1.0) -> pure student rollouts under teacher labels (0.0)
    betas = [1.0, 0.88, 0.76, 0.64, 0.52, 0.40, 0.30, 0.22, 0.14, 0.08, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0]

    print(
        f"[START DAGGER] arch={a.arch} sensor={a.sensor_mode} obs_dim={obs_dim} hidden={a.hidden} "
        f"rounds={a.rounds} steps/rd={a.steps_per_round} dev={dev}",
        flush=True,
    )

    for rd in range(a.rounds):
        beta = betas[rd] if rd < len(betas) else 0.0
        st_cpu = {k: v.detach().cpu() for k, v in student.state_dict().items()}
        per_w = max(500, a.steps_per_round // a.workers)
        worker_args = [
            (
                str(a.teacher_ckpt),
                st_cpu,
                a.arch,
                obs_mode,
                obs_dim,
                a.hidden,
                a.seq_len,
                beta,
                per_w,
                a.seed * 10_000 + rd * 100 + w,
                a.dr_scale,
            )
            for w in range(a.workers)
        ]
        with ctx.Pool(processes=a.workers) as pool:
            results = pool.starmap(_collect_worker, worker_args)

        for eps_w, _ in results:
            for ep in eps_w:
                ep_ring.append(ep)
                buf_steps += int(ep[0].shape[0])
        while buf_steps > a.max_buffer and len(ep_ring) > 32:
            old = ep_ring.popleft()
            buf_steps -= int(old[0].shape[0])

        ep_list = list(ep_ring)
        lr_now = a.lr * (0.20 + 0.80 * (1.0 - rd / max(1, a.rounds - 1)))
        for g in opt.param_groups:
            g["lr"] = lr_now
        student.train()
        last_loss = 0.0
        if a.arch == "tcn":
            wins_np, acts_np = _extract_tcn_windows(ep_list, a.seq_len)
            for _ in range(a.epochs_per_round):
                last_loss = _train_epoch_tcn(student, opt, loss_fn, wins_np, acts_np, a.batch_size, dev)
        elif a.arch == "gru":
            for _ in range(a.epochs_per_round):
                last_loss = _train_epoch_gru(student, opt, ep_list, a.ep_batch_size, dev)
        else:
            for _ in range(a.epochs_per_round):
                last_loss = _train_epoch_mlp(student, opt, loss_fn, ep_list, a.batch_size, dev)

        # Held-out full-DR student validation (beta=0.0, pure student rollout!)
        val_m = eval_juggle_validation(student, a.val_episodes, val_env_kwargs, seed_base=940_000, val_dr=a.dr_scale)
        student.to(dev)
        coll_surv = float(np.mean([r[1]["surv"] for r in results]))
        coll_taps = float(np.mean([r[1]["taps"] for r in results]))
        row = {
            "round": rd + 1,
            "beta": beta,
            "buf_steps": buf_steps,
            "buf_eps": len(ep_list),
            "loss": round(last_loss, 5),
            "coll_surv": round(coll_surv, 3),
            "coll_taps": round(coll_taps, 2),
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            **{k: round(v, 4) for k, v in val_m.items()},
        }
        history.append(row)
        print(
            f"[DAGGER {a.arch}/{a.sensor_mode} rd={rd+1:2d}/{a.rounds} beta={beta:.2f} buf={buf_steps//1000:3d}k loss={last_loss:.4f}] "
            f"VAL score={val_m['val_score']:.3f} succ={val_m['val_success']*100:5.1f}% "
            f"surv={val_m['val_survival']*100:5.1f}% taps={val_m['val_taps']:4.1f} "
            f"(5-15cm:{val_m['val_in_band_taps']:4.1f} / {val_m['val_in_band_ratio']*100:4.0f}%) "
            f"apex={val_m['val_mean_apex_cm']:4.1f}cm sat={val_m['val_elbow_sat']*100:4.1f}%",
            flush=True,
        )
        if val_m["val_score"] > best_score:
            best_score = val_m["val_score"]
            best_val_metrics = val_m
            atomic_save(
                {
                    "model": student.state_dict(),
                    "arch": a.arch,
                    "obs_dim": int(obs_dim),
                    "hidden": int(a.hidden),
                    "seq_len": int(a.seq_len),
                    "sensor_mode": a.sensor_mode,
                    "round": rd + 1,
                    "best_score": best_score,
                    "val_metrics": val_m,
                    "args": {
                        "distilled_from": str(a.teacher_ckpt),
                        "arch": a.arch,
                        "sensor_mode": a.sensor_mode,
                        "hidden": a.hidden,
                        "seq_len": a.seq_len,
                        "rounds": a.rounds,
                    },
                },
                a.out_dir / "student_dagger.pt",
            )
            print(f"  -> NEW BEST {a.arch.upper()} STUDENT saved ({best_score:.3f})", flush=True)

    (a.out_dir / "dagger_summary.json").write_text(
        json.dumps(
            {
                "arch": a.arch,
                "sensor_mode": a.sensor_mode,
                "obs_dim": obs_dim,
                "hidden": a.hidden,
                "best_score": best_score,
                "best_val_metrics": best_val_metrics,
                "history": history,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
