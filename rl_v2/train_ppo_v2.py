"""Train V2-V6 5 V SO-101 PPO controllers (`ActorCriticV2` & `AsymmetricActorCriticV6`) with 6-Gate FSM selection.

Key engineering features:
  - Supports both legacy 34-D 5-DoF `ActorCriticV2` (via `VecCN2Env`) and V6 20-D operational-space
    2-DoF residual `AsymmetricActorCriticV6` (MLP or Truncated-BPTT 128-D GRU + 32-D privileged GT critic
    via `AsymmetricVecCN2Env`).
  - Pre-LPF Zone-Gated Raw-Action CAPS regularization (`calm_zone_gated=True`) preventing hidden bang-bang.
  - 6-Gate `BalanceHarnessFSM` Closed-Loop Checkpoint Selector (`evaluate_6gate_fsm_checkpoint`) ensuring
    `best.pt` is ONLY promoted when all 6 physical Sim2Real deployment gates pass inside the real FSM.
  - Self-describing `DeployContractV2` embedded into every saved checkpoint.
"""
from __future__ import annotations

import argparse
from collections import deque
import csv
import json
import math
import multiprocessing as mp
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from rl_v2.control_contract import DeployContractV2
from rl_v2.env_cn2 import BLADE_RADIUS_M, CN2DirectGraspEnv, REPO_ROOT, point_on_cn2_blade_mm
from rl_v2.ppo_v2 import (
    ActorCriticV2,
    AnyController,
    AsymmetricActorCriticV6,
    compute_gae,
    controller_action_v2,
    ppo_update,
    ppo_update_recurrent,
)
from rl_v2.vec_env_v2 import VecCN2Env

DEFAULT_OUT = REPO_ROOT / "rl_v2" / "outputs" / "ppo"


def atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _asym_worker(remote, parent_remote, n_envs: int, base_seed: int, env_kwargs: dict) -> None:
    parent_remote.close()
    torch.set_num_threads(1)
    envs = [CN2DirectGraspEnv(**env_kwargs, seed=base_seed + i) for i in range(n_envs)]
    obs_dim = envs[0].obs_dim
    c_dim = envs[0].critic_obs_dim
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "reset":
                obs = np.zeros((n_envs, obs_dim), np.float32)
                c_obs = np.zeros((n_envs, c_dim), np.float32)
                for i, e in enumerate(envs):
                    o, info = e.reset(seed=base_seed + i if data else None)
                    obs[i] = o
                    c_obs[i] = info["critic_obs"]
                remote.send((obs, c_obs))
            elif cmd == "step":
                obs = np.zeros((n_envs, obs_dim), np.float32)
                c_obs = np.zeros((n_envs, c_dim), np.float32)
                fobs = np.zeros((n_envs, obs_dim), np.float32)
                fc_obs = np.zeros((n_envs, c_dim), np.float32)
                rew = np.zeros(n_envs, np.float32)
                term = np.zeros(n_envs, bool)
                trunc = np.zeros(n_envs, bool)
                ep_infos = []
                for i, e in enumerate(envs):
                    ep_ret = getattr(e, "_ep_ret", 0.0)
                    ep_len = getattr(e, "_ep_len", 0)
                    o, r, te, tr, info = e.step(data[i])
                    ep_ret += r
                    ep_len += 1
                    rew[i], term[i], trunc[i] = r, te, tr
                    fobs[i] = o
                    fc_obs[i] = info["critic_obs"]
                    if te or tr:
                        ep_infos.append(
                            {
                                "ret": float(ep_ret),
                                "length": int(ep_len),
                                "success": float(info["is_success"]),
                                "elbow_sat_ratio": float(info["elbow_sat_ratio"]),
                                "wrist_clip_ratio": float(info["wrist_clip_ratio"]),
                            }
                        )
                        o, r_info = e.reset()
                        c_cur = r_info["critic_obs"]
                        ep_ret, ep_len = 0.0, 0
                    else:
                        c_cur = info["critic_obs"]
                    e._ep_ret, e._ep_len = ep_ret, ep_len
                    obs[i] = o
                    c_obs[i] = c_cur
                remote.send((obs, c_obs, rew, term, trunc, fobs, fc_obs, ep_infos))
            elif cmd == "set_dr":
                for e in envs:
                    e.set_dr_scale(float(data))
                remote.send(True)
            elif cmd == "close":
                for e in envs:
                    e.close()
                remote.close()
                break
    except EOFError:
        pass


class AsymmetricVecCN2Env:
    """Vectorized `CN2DirectGraspEnv` supporting dynamic `(obs_dim, critic_obs_dim, act_dim)` for V6 PPO."""

    def __init__(self, n_workers: int, envs_per_worker: int = 4, seed: int = 0, **env_kwargs):
        probe = CN2DirectGraspEnv(**env_kwargs, seed=seed)
        self.obs_dim = int(probe.obs_dim)
        self.critic_obs_dim = int(probe.critic_obs_dim)
        self.act_dim = int(probe.action_space.shape[0])
        probe.close()

        self.n_workers = max(1, int(n_workers))
        self.epw = max(1, int(envs_per_worker))
        self.n_envs = self.n_workers * self.epw
        self._inproc_envs: list[CN2DirectGraspEnv] | None = None
        self.remotes: list[Any] = []
        self.ps: list[Any] = []

        if self.n_workers == 1:
            self._inproc_envs = [CN2DirectGraspEnv(**env_kwargs, seed=seed + i) for i in range(self.epw)]
        else:
            ctx = mp.get_context("spawn")
            self.remotes, work_remotes = zip(*[ctx.Pipe() for _ in range(self.n_workers)])
            self.ps = [
                ctx.Process(
                    target=_asym_worker,
                    args=(wr, r, self.epw, seed + i * 1000, env_kwargs),
                    daemon=True,
                )
                for i, (wr, r) in enumerate(zip(work_remotes, self.remotes))
            ]
            for p_w in self.ps:
                p_w.start()
            for wr in work_remotes:
                wr.close()
        self._closed = False

    def reset(self, initial: bool = True) -> tuple[np.ndarray, np.ndarray]:
        if self._inproc_envs is not None:
            obs = np.zeros((self.n_envs, self.obs_dim), np.float32)
            c_obs = np.zeros((self.n_envs, self.critic_obs_dim), np.float32)
            for i, e in enumerate(self._inproc_envs):
                o, info = e.reset()
                e._ep_ret, e._ep_len = 0.0, 0
                obs[i] = o
                c_obs[i] = info["critic_obs"]
            return obs, c_obs
        for r in self.remotes:
            r.send(("reset", initial))
        parts = [r.recv() for r in self.remotes]
        return (
            np.concatenate([p[0] for p in parts], axis=0),
            np.concatenate([p[1] for p in parts], axis=0),
        )

    def step(self, actions: np.ndarray):
        acts = np.asarray(actions, dtype=np.float32)
        if self._inproc_envs is not None:
            obs = np.zeros((self.n_envs, self.obs_dim), np.float32)
            c_obs = np.zeros((self.n_envs, self.critic_obs_dim), np.float32)
            fobs = np.zeros((self.n_envs, self.obs_dim), np.float32)
            fc_obs = np.zeros((self.n_envs, self.critic_obs_dim), np.float32)
            rew = np.zeros(self.n_envs, np.float32)
            term = np.zeros(self.n_envs, bool)
            trunc = np.zeros(self.n_envs, bool)
            eps = []
            for i, e in enumerate(self._inproc_envs):
                ep_ret = getattr(e, "_ep_ret", 0.0)
                ep_len = getattr(e, "_ep_len", 0)
                o, r_val, te, tr, info = e.step(acts[i])
                ep_ret += r_val
                ep_len += 1
                rew[i], term[i], trunc[i] = r_val, te, tr
                fobs[i] = o
                fc_obs[i] = info["critic_obs"]
                if te or tr:
                    eps.append(
                        {
                            "ret": float(ep_ret),
                            "length": int(ep_len),
                            "success": float(info["is_success"]),
                            "elbow_sat_ratio": float(info["elbow_sat_ratio"]),
                            "wrist_clip_ratio": float(info["wrist_clip_ratio"]),
                        }
                    )
                    o, r_info = e.reset()
                    c_cur = r_info["critic_obs"]
                    ep_ret, ep_len = 0.0, 0
                else:
                    c_cur = info["critic_obs"]
                e._ep_ret, e._ep_len = ep_ret, ep_len
                obs[i] = o
                c_obs[i] = c_cur
            return obs, c_obs, rew, term, trunc, fobs, fc_obs, eps

        acts_split = acts.reshape(self.n_workers, self.epw, self.act_dim)
        for r, a_chunk in zip(self.remotes, acts_split):
            r.send(("step", a_chunk))
        res = [r.recv() for r in self.remotes]
        obs = np.concatenate([x[0] for x in res], axis=0)
        c_obs = np.concatenate([x[1] for x in res], axis=0)
        rew = np.concatenate([x[2] for x in res], axis=0)
        term = np.concatenate([x[3] for x in res], axis=0)
        trunc = np.concatenate([x[4] for x in res], axis=0)
        fobs = np.concatenate([x[5] for x in res], axis=0)
        fc_obs = np.concatenate([x[6] for x in res], axis=0)
        eps = [info for x in res for info in x[7]]
        return obs, c_obs, rew, term, trunc, fobs, fc_obs, eps

    def set_dr_scale(self, scale: float) -> None:
        if self._inproc_envs is not None:
            for e in self._inproc_envs:
                e.set_dr_scale(float(scale))
            return
        for r in self.remotes:
            r.send(("set_dr", float(scale)))
        for r in self.remotes:
            r.recv()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._inproc_envs is not None:
            for e in self._inproc_envs:
                e.close()
            return
        for r in self.remotes:
            try:
                r.send(("close", None))
            except BrokenPipeError:
                pass
        for p_w in self.ps:
            p_w.join(timeout=2)


def evaluate_6gate_fsm_checkpoint(
    ac: AnyController,
    *,
    deploy_contract: DeployContractV2,
    n_episodes: int = 16,
    seed_base: int = 940_000,
    uncal_tilt_max_deg: float = 5.0,
    vis_noise_mm: float = 2.5,
    act_delay: int = 3,
    vis_delay: int = 2,
    backlash_deg: float = 0.7,
) -> dict[str, Any]:
    """Run closed-loop `BalanceHarnessFSM` 6-Gate Sim2Real audit under full physical impairments.

    Six Mandatory Promotion Gates:
      G1 `sr >= 0.85`                    (10-second closed-loop survival & settled success rate)
      G2 `settled_ratio >= 0.80`         (quiet rubber contact over final 3 s)
      G3 `raw_act_delta_rms <= 0.30`     (pre-LPF raw policy Lipschitz smoothness; blocks hidden bang-bang)
      G4 `wrist_flips_per_s <= 2.4`      (command direction reversals/s across wrist joints)
      G5 `elbow_sat_pct <= 5.0`          (5V rail torque saturation percentage)
      G6 `base_joint_drift_deg <= 1e-4`  (bit-exact `q[0:3]` lock in 2-DoF operational spaces)
    """
    import mujoco
    from rl_v2.harness.config import HarnessConfig
    from rl_v2.harness.state_machine import BalanceHarnessFSM, HarnessMode, StepInput

    ac_cpu = ac.to("cpu").eval()
    env = CN2DirectGraspEnv(
        obs_mode="controller",
        max_steps=300,
        domain_rand=False,
        ball_noise=0.0,
        drop_prob=0.0,
        v3_edge_sim2real=True,
        v3_quiet_5v=True,
        back_emf_omega_nl_rad_s=4.4,
        light_model=True,
        seed=seed_base,
    )
    rng = np.random.default_rng(seed_base + 77)
    succ_list: list[float] = []
    settle_list: list[float] = []
    raw_delta_list: list[float] = []
    flips_list: list[float] = []
    elbow_sat_list: list[float] = []
    base_drift_list: list[float] = []

    is_2dof = deploy_contract.control_space in ("wrist_2dof_residual", "wrist_2dof_direct", "wrist_2dof_pd")
    try:
        for ep in range(max(1, int(n_episodes))):
            env.reset(seed=seed_base + ep)
            ac_cpu.reset_hidden()
            q_believed = env.ep_home_q.copy()
            from rl_v2.control_contract import BladeOperationalSpaceMapper

            m_tmp = BladeOperationalSpaceMapper()
            m_tmp.calibrate_from_mujoco(
                env.m,
                env.d,
                blade_site=env.blade_site,
                q_adr=env.q_adr,
                v_adr=env.v_adr,
                q_ctrl0_rad=q_believed,
                q_meas0_rad=q_believed,
            )
            t_mag = math.radians(float(rng.uniform(0.0, uncal_tilt_max_deg)))
            t_az = float(rng.uniform(0.0, 2.0 * math.pi))
            tilt_err = m_tmp.map_tilt_to_wrist_dq(t_mag * math.cos(t_az), t_mag * math.sin(t_az))
            q_true = q_believed.copy()
            q_true[3:5] = np.clip(q_believed[3:5] + tilt_err, env.q_lo[3:5] + 0.05, env.q_hi[3:5] - 0.05)
            uncal_off = q_true - q_believed

            env.d.qpos[env.q_adr] = q_true
            env.d.qpos[env.grip_qadr] = 0.18
            mujoco.mj_forward(env.m, env.d)
            kp_c = np.maximum(env.m.actuator_gainprm[env.act_ids, 0], 1.0)
            q_ctrl_true = np.clip(q_true + env.d.qfrc_bias[env.v_adr] / kp_c, env.q_lo, env.q_hi)
            env.d.ctrl[env.act_ids] = q_ctrl_true
            env.d.ctrl[env.grip_act] = 0.18
            for _ in range(12 * env.n_substeps):
                mujoco.mj_step(env.m, env.d)

            q_meas0_true = env.d.qpos[env.q_adr].copy()
            q_meas0_believed_deg = np.rad2deg(q_meas0_true - uncal_off)
            q_ctrl0_believed_deg = np.rad2deg(q_ctrl_true - uncal_off)

            c, n_ax, u_ax, w_ax = env.blade_frame()
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            rad = 0.016 * math.sqrt(float(rng.uniform()))
            env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = (
                c + n_ax * (env.ball_radius + 0.002) + u_ax * (rad * math.cos(ang)) + w_ax * (rad * math.sin(ang))
            )
            env.d.qvel[env.ball_vadr : env.ball_vadr + 6] = 0.0
            mujoco.mj_forward(env.m, env.d)

            raw_actions_ep: list[np.ndarray] = []

            def _wrapped_policy(obs_vec: np.ndarray) -> np.ndarray:
                a_out = controller_action_v2(ac_cpu, obs_vec)
                raw_actions_ep.append(np.asarray(a_out, dtype=np.float64).copy())
                return a_out

            hcfg = HarnessConfig(
                mode="sim",
                sag_cal_s=0.01,
                arm_consec_frames=1,
                balance_controller_mode="wrist_2dof_residual" if deploy_contract.control_space == "wrist_2dof_residual" else "ppo",
                smooth_vis_lag_steps=vis_delay,
                smooth_act_lag_steps=act_delay,
                residual_gain=1.0,
            )
            fsm = BalanceHarnessFSM(
                hcfg,
                policy_fn=_wrapped_policy,
                deploy_contract=deploy_contract,
            )
            fsm.enter_hold(q_meas0_believed_deg, 15.0)
            fsm.start_rl(q_meas0_believed_deg, now_s=0.0)
            fsm.step(
                StepInput(
                    now_s=0.005,
                    dt_s=1.0 / 30.0,
                    q_meas_deg=q_meas0_believed_deg,
                    qd_meas_deg_s=np.zeros(5),
                    grip_meas_pct=15.0,
                    q_cmd_prev_deg=q_ctrl0_believed_deg,
                    ball_uv_norm=np.zeros(2),
                    ball_visible=False,
                    blade_visible=True,
                    voltage_v=np.full(6, 5.0),
                    current_ma=np.full(6, 150.0),
                    load_pct=np.full(6, 20.0),
                    temp_c=np.full(6, 32.0),
                    vis_seq=0,
                ),
                wall_s=0.005,
            )

            u0, w0, _, _ = env.ball_in_blade()
            p0_norm = (np.array([u0, w0]) + rng.normal(0.0, vis_noise_mm * 1e-3, 2)) / BLADE_RADIUS_M
            vis_q = [(p0_norm.copy(), 1) for _ in range(max(1, vis_delay))]
            tgt_buf = [q_ctrl_true.copy() for _ in range(act_delay)]
            q_cmd_applied = q_ctrl_true.copy()
            q_cmd_prev_deg: np.ndarray | None = None
            dq_wrist_hist: list[np.ndarray] = []
            half_db = 0.5 * math.radians(backlash_deg)
            seq_c = 1
            last_cap = (p0_norm.copy(), 1)

            settled_90 = 0
            ticks_90 = 0
            elbow_sat = 0
            max_base_drift = 0.0
            survived = True
            t_sim = 0.05

            for k in range(300):
                t_sim += 1.0 / 30.0
                p_seen, s_id = vis_q.pop(0)
                qm_bel_deg = np.rad2deg(env.d.qpos[env.q_adr] - uncal_off)
                qd_deg_s = np.rad2deg(env.d.qvel[env.v_adr])
                out = fsm.step(
                    StepInput(
                        now_s=t_sim,
                        dt_s=1.0 / 30.0,
                        q_meas_deg=qm_bel_deg,
                        qd_meas_deg_s=qd_deg_s,
                        grip_meas_pct=15.0,
                        q_cmd_prev_deg=q_ctrl0_believed_deg if q_cmd_prev_deg is None else q_cmd_prev_deg,
                        ball_uv_norm=p_seen,
                        ball_visible=True,
                        blade_visible=True,
                        voltage_v=np.full(6, 5.0),
                        current_ma=np.full(6, 150.0),
                        load_pct=np.full(6, 20.0),
                        temp_c=np.full(6, 32.0),
                        vis_seq=s_id,
                    ),
                    wall_s=t_sim,
                )
                if out.mode != HarnessMode.RL_ACTIVE:
                    survived = False
                    break
                if q_cmd_prev_deg is not None:
                    dq_wrist_hist.append(out.q_target_deg[3:5] - q_cmd_prev_deg[3:5])
                else:
                    anchor_base = out.q_target_deg[:3].copy()
                max_base_drift = max(max_base_drift, float(np.max(np.abs(out.q_target_deg[:3] - anchor_base))))
                q_cmd_prev_deg = out.q_target_deg.copy()

                q_cmd_true_rad = np.clip(np.deg2rad(out.q_target_deg) + uncal_off, env.q_lo, env.q_hi)
                tgt_buf.append(q_cmd_true_rad)
                q_app = tgt_buf.pop(0)
                diff = q_app - q_cmd_applied
                q_cmd_applied = np.where(np.abs(diff) > half_db, q_app - np.sign(diff) * half_db, q_cmd_applied)
                env.d.ctrl[env.act_ids] = q_cmd_applied

                sat_k = False
                for _ in range(env.n_substeps):
                    qd_sub = env.d.qvel[env.v_adr]
                    aid_s = np.clip(1.0 - np.abs(qd_sub) / 4.4, 0.08, 1.0)
                    cap = env._torque_cap_nm
                    env.m.actuator_forcerange[env.act_ids, 0] = np.where(qd_sub < -1e-4, -cap * aid_s, -cap)
                    env.m.actuator_forcerange[env.act_ids, 1] = np.where(qd_sub > 1e-4, cap * aid_s, cap)
                    mujoco.mj_step(env.m, env.d)
                    if abs(float(env.d.actuator_force[env.act_ids[2]])) >= 0.98 * cap:
                        sat_k = True
                if sat_k:
                    elbow_sat += 1

                um, wm, hm, _ = env.ball_in_blade()
                hg = max(0.0, hm - env.ball_radius)
                if (not point_on_cn2_blade_mm(um * 1000.0, wm * 1000.0, margin_mm=2.0)) or hm < -0.010 or hm > 0.22:
                    survived = False
                    break
                if k >= 210:
                    ticks_90 += 1
                    if hg < 0.008:
                        settled_90 += 1
                if k % 2 == 0:
                    seq_c += 1
                    last_cap = ((np.array([um, wm]) + rng.normal(0.0, vis_noise_mm * 1e-3, 2)) / BLADE_RADIUS_M, seq_c)
                vis_q.append(last_cap)

            settle_r = settled_90 / max(1, ticks_90) if ticks_90 > 0 else 0.0
            um_f, wm_f, hm_f, _ = env.ball_in_blade()
            ep_succ = survived and (math.hypot(um_f, wm_f) < 0.065) and (settle_r >= 0.75)
            succ_list.append(1.0 if ep_succ else 0.0)
            settle_list.append(settle_r)
            elbow_sat_list.append(100.0 * elbow_sat / max(1, k + 1))
            base_drift_list.append(max_base_drift)

            if len(raw_actions_ep) >= 2:
                ra = np.asarray(raw_actions_ep)
                raw_delta_list.append(float(np.sqrt(np.mean((ra[1:] - ra[:-1]) ** 2))))
            else:
                raw_delta_list.append(0.0)

            if dq_wrist_hist:
                dqs = np.asarray(dq_wrist_hist)
                flips = 0
                for j in range(2):
                    nz = [float(x) for x in dqs[:, j] if abs(float(x)) > 0.10]
                    for idx in range(1, len(nz)):
                        if nz[idx] * nz[idx - 1] < 0:
                            flips += 1
                flips_list.append(flips / max(0.1, len(dqs) / 30.0) / 2.0)
            else:
                flips_list.append(0.0)
    finally:
        env.close()

    sr = float(np.mean(succ_list))
    settled = float(np.mean(settle_list))
    raw_delta = float(np.mean(raw_delta_list))
    flips_s = float(np.mean(flips_list))
    elbow_pct = float(np.mean(elbow_sat_list))
    base_drift = float(np.max(base_drift_list)) if base_drift_list else 0.0

    gates = {
        "G1_sr_ge_85pct": sr >= 0.85,
        "G2_settled_ge_80pct": settled >= 0.80,
        "G3_raw_delta_le_0p30": raw_delta <= 0.30,
        "G4_flips_per_s_le_2p4": flips_s <= 2.4,
        "G5_elbow_sat_le_5pct": elbow_pct <= 5.0,
        "G6_base_frozen": (base_drift <= 1e-4) if is_2dof else True,
    }
    passed_all = all(gates.values())
    composite = sr + 0.25 * settled - 0.25 * raw_delta - 0.05 * flips_s - 0.01 * elbow_pct
    return {
        "passed_all_6_gates": bool(passed_all),
        "gates": gates,
        "sr": round(sr, 4),
        "settled_ratio": round(settled, 4),
        "raw_act_delta_rms": round(raw_delta, 4),
        "wrist_flips_per_s": round(flips_s, 3),
        "elbow_sat_pct": round(elbow_pct, 2),
        "base_joint_drift_deg": round(base_drift, 6),
        "composite_score": round(float(composite), 4),
    }


def eval_validation_seeds(
    ac: AnyController,
    val_episodes: int,
    env_kwargs: dict,
    seed_base: int = 900_000,
    val_dr: float = 1.0,
) -> dict[str, float]:
    """Run deterministic held-out validation at val_dr across gentle put-down, drops, and edge saves."""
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
                ac_cpu.reset_hidden()
                obs, _ = env.reset(seed=split_seed + i)
                env._action_delay = lat
                env._delay_buf = [np.zeros(5, dtype=np.float64) for _ in range(lat)]
                env._q_cmd_delay_buf = [env._q_home_target.copy() for _ in range(lat)]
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
    p = argparse.ArgumentParser(description="Train V2-V6 5 V SO-101 PPO controller.")
    p.add_argument("--name", default="cn2_v2_seed0")
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    p.add_argument("--iters", type=int, default=6000)
    p.add_argument("--steps", type=int, default=128)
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
    p.add_argument("--drop-prob", type=float, default=0.60)
    p.add_argument("--drop-max-mm", type=float, default=120.0)
    p.add_argument("--no-bounce-dr", action="store_true")
    p.add_argument("--no-parallax-noise", action="store_true")
    p.add_argument("--v3-edge-sim2real", action="store_true")
    p.add_argument("--v3-quiet-5v", action="store_true")
    p.add_argument("--wide-grasp", action="store_true")
    p.add_argument("--grasp-pitch-min", type=float, default=-8.0)
    p.add_argument("--grasp-pitch-max", type=float, default=24.0)
    p.add_argument("--grasp-roll-max", type=float, default=10.0)
    p.add_argument("--mix-high-margin-ready", action="store_true")
    p.add_argument("--control-space", choices=("legacy_joint_5dof", "wrist_2dof_residual", "wrist_2dof_direct"), default="legacy_joint_5dof")
    p.add_argument("--arch", choices=("mlp", "mlp_v6", "gru_v6"), default="mlp")
    p.add_argument("--bptt-len", type=int, default=16)
    p.add_argument("--residual-max-deg", type=float, default=4.0)
    p.add_argument("--action-lpf-alpha", type=float, default=1.0)
    p.add_argument("--qd-ema-alpha", type=float, default=1.0)
    p.add_argument("--caps-lambda-t", type=float, default=0.0)
    p.add_argument("--caps-lambda-s", type=float, default=0.0)
    p.add_argument("--calm-zone-caps", action="store_true")
    p.add_argument("--require-6gate", action="store_true")
    p.add_argument("--init-from", type=Path, default=None)
    p.add_argument("--init-std-floor", type=float, default=0.32)
    p.add_argument("--critic-warmup-iters", type=int, default=20)
    p.add_argument("--dr-start", type=float, default=0.30)
    p.add_argument("--dr-max", type=float, default=1.0)
    p.add_argument("--curriculum-steps", type=int, default=5_000_000)
    p.add_argument("--val-every", type=int, default=200)
    p.add_argument("--val-episodes", type=int, default=24)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(2)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    is_v6 = a.control_space in ("wrist_2dof_residual", "wrist_2dof_direct") or a.arch in ("mlp_v6", "gru_v6")
    eff_arch = a.arch if a.arch != "mlp" else ("mlp_v6" if is_v6 else "mlp")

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
    best_val = float(ckpt.get("best_val", -1e9)) if ckpt else -1e9

    args_dict = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    (run_dir / "args.json").write_text(json.dumps(args_dict, indent=2) + "\n", encoding="utf-8")

    env_kwargs: dict[str, Any] = dict(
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
        control_space=a.control_space,
        residual_max_deg=float(a.residual_max_deg),
        action_lpf_alpha=float(a.action_lpf_alpha),
        qd_ema_alpha=float(a.qd_ema_alpha),
        light_model=True,
    )
    if is_v6:
        env_kwargs.update(
            vis_delay_range=(1, 3),
            lock_latency_dr=True,
            async_vis_hz_range=(12.0, 30.0),
            wrist_frustum_clip=True,
            uncalibrated_tilt_deg_range=(-6.5, 6.5),
            back_emf_omega_nl_rad_s=4.4,
            backlash_deg_range=(0.3, 0.8),
            blade_scale_dr_range=(0.88, 1.28),
        )
        vec: Any = AsymmetricVecCN2Env(a.workers, a.envs_per_worker, seed=a.seed * 100_000 + start_it * 31, **env_kwargs)
        N, T = vec.n_envs, a.steps
        use_gru = eff_arch == "gru_v6"
        ac: Any = AsymmetricActorCriticV6(
            obs_dim=vec.obs_dim,
            act_dim=vec.act_dim,
            critic_obs_dim=vec.critic_obs_dim,
            hidden=128 if use_gru else a.hidden,
            critic_hidden=256,
            use_gru=use_gru,
            init_std=0.25,
        ).to(dev)
        deploy_contract = DeployContractV2(
            schema_version=2,
            control_space=a.control_space,
            act_dim=vec.act_dim,
            obs_dim=vec.obs_dim,
            action_lpf_alpha=float(a.action_lpf_alpha),
            qd_ema_alpha=float(a.qd_ema_alpha),
            residual_max_deg=float(a.residual_max_deg),
            wrist_tilt_max_deg=17.0,
            expected_servo_kp=32,
            expected_servo_kd=32,
            vis_lag_steps=2,
            act_delay_steps=3,
        ).validate()
        ac.deploy_contract = deploy_contract
    else:
        vec = VecCN2Env(a.workers, a.envs_per_worker, seed=a.seed * 100_000 + start_it * 31, **env_kwargs)
        N, T = vec.n_envs, a.steps
        ac = ActorCriticV2(obs_dim=vec.obs_dim, act_dim=vec.act_dim, hidden=a.hidden).to(dev)
        deploy_contract = DeployContractV2.from_dict(None)

    opt = torch.optim.Adam(ac.parameters(), lr=a.lr, eps=1e-5)
    if ckpt:
        ac.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
    elif a.init_from is not None:
        init_ckpt = torch.load(a.init_from, map_location="cpu", weights_only=True)
        ac.load_state_dict(init_ckpt["model"])
        with torch.no_grad():
            min_log_std = float(np.log(max(0.05, a.init_std_floor)))
            ac.log_std.data.clamp_(min=min_log_std)
        ac.to(dev)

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
        writer = csv.DictWriter(csv_f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()

    dr_max = float(np.clip(a.dr_max, a.dr_start, 1.0))
    cur_dr = a.dr_start if a.curriculum_steps > 0 else dr_max
    if total > 0 and a.curriculum_steps > 0:
        cur_dr = min(dr_max, a.dr_start + (dr_max - a.dr_start) * (total / a.curriculum_steps))
    vec.set_dr_scale(cur_dr)
    if is_v6:
        obs, c_obs = vec.reset()
        ac.reset_hidden(batch_size=N, device=dev)
    else:
        obs = vec.reset()
        c_obs = obs

    recent: deque = deque(maxlen=250)
    total0 = total
    t0 = time.time()

    try:
        for it in range(start_it + 1, a.iters + 1):
            lr_now = a.lr * max(0.02, 1.0 - (it - 1) / max(1, a.iters))
            for g in opt.param_groups:
                g["lr"] = lr_now
            if a.curriculum_steps > 0:
                new_dr = min(dr_max, a.dr_start + (dr_max - a.dr_start) * (total / a.curriculum_steps))
                if abs(new_dr - cur_dr) >= 0.02 or (new_dr >= dr_max and cur_dr < dr_max):
                    cur_dr = new_dr
                    vec.set_dr_scale(cur_dr)

            c_dim = vec.critic_obs_dim if is_v6 else vec.obs_dim
            B: dict[str, Any] = {
                "obs": np.zeros((T, N, vec.obs_dim), np.float32),
                "obs_next": np.zeros((T, N, vec.obs_dim), np.float32),
                "critic_obs": np.zeros((T, N, c_dim), np.float32),
                "act": np.zeros((T, N, vec.act_dim), np.float32),
                "logp": np.zeros((T, N), np.float32),
                "val": np.zeros((T, N), np.float32),
                "rew": np.zeros((T, N), np.float32),
                "done": np.zeros((T, N), np.float32),
                "vnext": np.zeros((T, N), np.float32),
            }
            trunc_idx: list[tuple[int, int]] = []
            trunc_c_obs: list[np.ndarray] = []
            prev_done_np = np.zeros(N, dtype=np.float32)

            for t in range(T):
                o_t = torch.as_tensor(obs, device=dev)
                co_t = torch.as_tensor(c_obs, device=dev)
                if isinstance(ac, AsymmetricActorCriticV6) and ac.use_gru:
                    act, logp, val = ac.act(o_t, co_t, dones_mask=prev_done_np)
                else:
                    act, logp, val = ac.act(o_t, co_t)
                act_np = act.cpu().numpy()
                if is_v6:
                    nobs, nc_obs, rew, term, trunc, fobs, fc_obs, eps = vec.step(act_np)
                else:
                    nobs, rew, term, trunc, fobs, eps = vec.step(act_np)
                    nc_obs, fc_obs = nobs, fobs
                B["obs"][t] = obs
                B["obs_next"][t] = fobs
                B["critic_obs"][t] = c_obs
                B["act"][t] = act_np
                B["logp"][t] = logp.cpu().numpy()
                B["val"][t] = val.cpu().numpy()
                B["rew"][t] = rew * a.reward_scale
                done_now = (term | trunc).astype(np.float32)
                B["done"][t] = done_now
                prev_done_np = done_now
                for i in np.flatnonzero(trunc & ~term):
                    trunc_idx.append((t, int(i)))
                    trunc_c_obs.append(fc_obs[i])
                recent.extend(eps)
                obs, c_obs = nobs, nc_obs
            total += T * N

            with torch.no_grad():
                v_all = ac.value(torch.as_tensor(np.concatenate([B["critic_obs"][1:], c_obs[None]], axis=0), device=dev)).cpu().numpy()
                B["vnext"][:] = np.where(B["done"] > 0, 0.0, v_all)
                if trunc_c_obs:
                    vf = ac.value(torch.as_tensor(np.stack(trunc_c_obs), device=dev)).cpu().numpy()
                    for (t_i, e_i), v_i in zip(trunc_idx, vf):
                        B["vnext"][t_i, e_i] = v_i
            adv, ret = compute_gae(B["rew"], B["val"], B["vnext"], B["done"], a.gamma, a.lam)

            if isinstance(ac, AsymmetricActorCriticV6) and ac.use_gru:
                L = max(4, min(T, int(a.bptt_len)))
                n_seg = T // L
                T_use = n_seg * L
                reshape_seq = lambda arr: torch.as_tensor(
                    arr[:T_use].reshape(n_seg, L, N, *arr.shape[2:]).swapaxes(1, 2).reshape(n_seg * N, L, *arr.shape[2:]),
                    device=dev,
                )
                seq_batch = {
                    "obs": reshape_seq(B["obs"]),
                    "critic_obs": reshape_seq(B["critic_obs"]),
                    "act": reshape_seq(B["act"]),
                    "logp": reshape_seq(B["logp"]),
                    "adv": reshape_seq(adv),
                    "ret": reshape_seq(ret),
                    "done": reshape_seq(B["done"]),
                }
                s = ppo_update_recurrent(
                    ac,
                    opt,
                    seq_batch,
                    ent_coef=a.ent_coef,
                    caps_lambda_t=float(a.caps_lambda_t),
                    caps_lambda_s=float(a.caps_lambda_s),
                    calm_zone_gated=bool(a.calm_zone_caps or is_v6),
                )
            else:
                flat = lambda x: torch.as_tensor(x.reshape(T * N, *x.shape[2:]), device=dev)
                batch = {
                    "obs": flat(B["obs"]),
                    "obs_next": flat(B["obs_next"]),
                    "critic_obs": flat(B["critic_obs"]),
                    "done": flat(B["done"]),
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
                    s = ppo_update(
                        ac,
                        opt,
                        batch,
                        ent_coef=a.ent_coef,
                        caps_lambda_t=float(a.caps_lambda_t),
                        caps_lambda_s=float(a.caps_lambda_s),
                        calm_zone_gated=bool(a.calm_zone_caps or is_v6),
                    )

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
                six_gate: dict[str, Any] | None = None
                promote = False
                cand_score = float(val_metrics["val_success"])
                if is_v6 or a.require_6gate:
                    six_gate = evaluate_6gate_fsm_checkpoint(ac, deploy_contract=deploy_contract, n_episodes=16)
                    cand_score = float(six_gate["composite_score"])
                    promote = bool(six_gate["passed_all_6_gates"]) and (cand_score >= best_val)
                else:
                    promote = cand_score >= best_val

                ac.to(dev).train()
                if is_v6:
                    ac.reset_hidden(batch_size=N, device=dev)
                if promote:
                    best_val = cand_score
                    atomic_save(
                        {
                            "arch": ac.arch,
                            "obs_dim": ac.obs_dim,
                            "act_dim": ac.act_dim,
                            "critic_obs_dim": getattr(ac, "critic_obs_dim", ac.obs_dim),
                            "hidden": ac.hidden,
                            "deploy_contract": deploy_contract.to_dict(),
                            "six_gate_report": six_gate,
                            "model": {k: v.cpu() for k, v in ac.state_dict().items()},
                            "args": args_dict,
                            "iter": it,
                            "steps": total,
                            "best_val": best_val,
                            "val_metrics": val_metrics,
                        },
                        run_dir / "best.pt",
                    )

            if (it % a.save_every == 0) or (it == a.iters):
                atomic_save(
                    {
                        "arch": ac.arch,
                        "obs_dim": ac.obs_dim,
                        "act_dim": ac.act_dim,
                        "critic_obs_dim": getattr(ac, "critic_obs_dim", ac.obs_dim),
                        "hidden": ac.hidden,
                        "deploy_contract": deploy_contract.to_dict(),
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
    finally:
        csv_f.close()
        vec.close()

    summary = {
        "name": a.name,
        "arch": eff_arch,
        "control_space": a.control_space,
        "steps": total,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_val_score": round(best_val, 4),
        "best_ckpt": "best.pt" if (run_dir / "best.pt").is_file() else None,
        "last_ckpt": "last.pt",
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
