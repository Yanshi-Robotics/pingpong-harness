"""Fast CPU unit tests for V5 Smooth Sim2Real RL environment, CAPS loss, and Colab V5 preset."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rl_v2.colab_v070_runner import build_v5_smooth_sim2real_config
from rl_v2.env_cn2 import BLADE_RADIUS_M, CN2DirectGraspEnv
from rl_v2.ppo_v2 import ActorCriticV2, compute_caps_loss, ppo_update


def test_default_env_backward_compatibility():
    """Default CN2DirectGraspEnv preserves 34-D obs, vis_delay=0, no action LPF, and V4 compatibility."""
    env = CN2DirectGraspEnv(obs_mode="controller", domain_rand=False, dr_scale=0.0, ball_noise=0.0, seed=42)
    obs0, info0 = env.reset(seed=42)
    assert obs0.shape == (34,)
    assert obs0.dtype == np.float32
    assert np.all(np.isfinite(obs0))
    assert env._vis_delay == 0
    assert env.action_lpf_alpha == 1.0
    assert env.qd_ema_alpha == 1.0
    assert env._deadband_rad == 0.0
    assert not env.wrist_2dof_mode
    assert env.residual_pd_scale == 0.0

    q_tgt0 = env._q_target.copy()
    a = np.array([0.5, -0.25, 0.25, -0.5, 0.5], dtype=np.float32)
    obs1, rew, te, tr, info1 = env.step(a)
    assert obs1.shape == (34,)
    assert math.isfinite(rew)
    assert info1["vis_delay"] == 0
    # Unfiltered 5-DoF delta-integrator semantics unchanged
    expected_q = np.clip(q_tgt0 + a.astype(np.float64) * env.action_scale, env.q_lo, env.q_hi)
    assert np.allclose(env._q_target, expected_q, atol=1e-7)
    # Raw qd matches MuJoCo qvel * 0.1
    assert np.allclose(obs1[9:14], env.d.qvel[env.v_adr] * 0.1, atol=1e-6)
    env.close()


def test_split_vis_delay_delays_ball_while_keeping_q_live():
    """vis_delay_range=(2, 2) delays ball observations by exactly 2 ticks while q & qd remain live."""
    env = CN2DirectGraspEnv(
        obs_mode="controller",
        domain_rand=False,
        dr_scale=0.0,
        ball_noise=0.0,
        min_latency=0,
        max_latency=0,
        vis_delay_range=(2, 2),
        seed=7,
    )
    obs0, _ = env.reset(seed=7)
    assert env._vis_delay == 2

    # Place ball at exact known initial point p0 and give steady horizontal roll along +u
    c, n, u_ax, w_ax = env.blade_frame()
    env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = c + n * (env.ball_radius + 0.001) + u_ax * 0.005
    env.d.qvel[env.ball_vadr : env.ball_vadr + 3] = u_ax * 0.20
    mujoco.mj_forward(env.m, env.d)

    u0, w0, _, _ = env.ball_in_blade()
    p0 = np.array([u0 / BLADE_RADIUS_M, w0 / BLADE_RADIUS_M], dtype=np.float64)
    env._fd.reset()
    env._vis_delay_buf = [(p0.copy(), True), (p0.copy(), True)]
    env._ball_obs = env._fd.update(p0, visible=True)

    true_p_hist = [p0.copy()]
    obs_p_hist = [env._ball_obs[:2].copy()]
    live_q_errs = []

    for step_k in range(1, 6):
        # Move wrist_flex actively so live q changes every tick
        act = np.array([0.0, 0.0, 0.0, 0.5, 0.0], dtype=np.float32)
        obs, _, te, tr, info = env.step(act)
        assert info["vis_delay"] == 2
        bu, bw, _, _ = env.ball_in_blade()
        true_p_hist.append(np.array([bu / BLADE_RADIUS_M, bw / BLADE_RADIUS_M], dtype=np.float64))
        obs_p_hist.append(obs[:2].astype(np.float64).copy())
        # Proprioception q_off must match LIVE MuJoCo qpos at step_k (zero lag!)
        live_q_off = (env.d.qpos[env.q_adr] - env.ep_home_q) / 0.2
        live_q_errs.append(float(np.max(np.abs(obs[4:9] - live_q_off))))
        if te or tr:
            break

    assert max(live_q_errs) < 1e-5, f"q_off was unexpectedly delayed: max err={max(live_q_errs)}"
    # Step 1 and 2 still observe p0; step 3 observes p1, step 4 observes p2, step 5 observes p3!
    assert np.allclose(obs_p_hist[1], true_p_hist[0], atol=1e-6)
    assert np.allclose(obs_p_hist[2], true_p_hist[0], atol=1e-6)
    assert np.allclose(obs_p_hist[3], true_p_hist[1], atol=1e-6)
    assert np.allclose(obs_p_hist[4], true_p_hist[2], atol=1e-6)
    assert not np.allclose(true_p_hist[3], true_p_hist[1], atol=1e-3), "Ball did not move enough to test delay"
    env.close()


def test_action_lpf_and_qd_ema_smoothing():
    """action_lpf_alpha=0.45 smooths step/bang-bang actions; qd_ema_alpha=0.3 smooths qd observations."""
    alpha = 0.45
    env = CN2DirectGraspEnv(
        obs_mode="controller",
        domain_rand=False,
        dr_scale=0.0,
        ball_noise=0.0,
        min_latency=0,
        max_latency=0,
        action_lpf_alpha=alpha,
        qd_ema_alpha=0.30,
        seed=11,
    )
    env.reset(seed=11)
    q0 = env._q_target.copy()

    # Step input a = +1.0 on wrist_roll: after 1 step a_lpf = 0.45, after 2 steps = 0.45 + 0.55*0.45 = 0.6975
    a_step = np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    obs1, _, _, _, _ = env.step(a_step)
    assert math.isclose(env._a_lpf[4], alpha, rel_tol=1e-6)
    assert math.isclose(env._q_target[4] - q0[4], alpha * env.action_scale, abs_tol=1e-6)

    q1 = env._q_target.copy()
    obs2, _, _, _, _ = env.step(a_step)
    expected_a2 = (1.0 - alpha) * alpha + alpha * 1.0
    assert math.isclose(env._a_lpf[4], expected_a2, rel_tol=1e-6)
    assert math.isclose(env._q_target[4] - q1[4], expected_a2 * env.action_scale, abs_tol=1e-6)

    # Bang-bang reversal to -1.0 must be heavily attenuated instead of snapping to -1.0
    obs3, _, _, _, _ = env.step(-a_step)
    expected_a3 = (1.0 - alpha) * expected_a2 + alpha * (-1.0)
    assert math.isclose(env._a_lpf[4], expected_a3, rel_tol=1e-6)
    assert abs(env._a_lpf[4]) < 0.25

    # EMA qd must differ smoothly from raw qvel while staying finite and matching _qd_ema * 0.1
    assert np.allclose(obs3[9:14], env._qd_ema * 0.1, atol=1e-6)
    assert np.linalg.norm(env._qd_ema) > 0.0
    assert not np.allclose(env._qd_ema, env.d.qvel[env.v_adr], atol=1e-4)
    env.close()


def test_backlash_hysteresis_deadband():
    """backlash_deg_range=(0.5, 0.5) holds motor command inside +-0.25 deg half-play and hysteresis reversal."""
    env = CN2DirectGraspEnv(
        obs_mode="controller",
        domain_rand=False,
        dr_scale=0.0,
        ball_noise=0.0,
        min_latency=0,
        max_latency=0,
        action_scale=math.radians(0.20),  # 0.20 deg per |a|=1 step
        backlash_deg_range=(0.5, 0.5),
        seed=19,
    )
    env.reset(seed=19)
    assert math.isclose(math.degrees(env._deadband_rad), 0.5, rel_tol=1e-6)
    q_applied0 = env._q_cmd_applied[4]

    # Step 1: +0.20 deg < 0.25 deg half-deadband -> motor target must NOT move yet
    env.step(np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    assert math.isclose(env._q_cmd_applied[4], q_applied0, abs_tol=1e-9)

    # Step 2: total +0.40 deg > 0.25 deg -> engages! applied shifts by +(0.40 - 0.25) = +0.15 deg
    env.step(np.array([0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32))
    assert math.isclose(math.degrees(env._q_cmd_applied[4] - q_applied0), 0.15, abs_tol=1e-5)

    # Step 3: reverse by -0.20 deg (target at +0.20 deg, diff = +0.05 deg inside +-0.25 deg) -> MUST stay stuck!
    q_applied_peak = env._q_cmd_applied[4]
    env.step(np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32))
    assert math.isclose(env._q_cmd_applied[4], q_applied_peak, abs_tol=1e-9)

    # Step 4: reverse another -0.20 deg (target at 0.0 deg, diff = -0.15 deg still inside +-0.25 deg) -> still stuck!
    env.step(np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32))
    assert math.isclose(env._q_cmd_applied[4], q_applied_peak, abs_tol=1e-9)

    # Step 5: reverse another -0.20 deg (target at -0.20 deg, diff = -0.35 deg > 0.25 deg) -> breaks free!
    env.step(np.array([0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32))
    assert math.degrees(env._q_cmd_applied[4] - q_applied_peak) < -0.05
    env.close()


def test_wrist_2dof_and_residual_pd_freeze_base_joints():
    """wrist_2dof_mode=True keeps q_target[0:3] strictly frozen; residual_pd_scale adds bounded PD+RL wrist control."""
    # Pure 2-DoF mode
    env_pure = CN2DirectGraspEnv(
        obs_mode="controller",
        domain_rand=False,
        dr_scale=0.0,
        ball_noise=0.0,
        min_latency=0,
        max_latency=0,
        action_lpf_alpha=0.45,
        wrist_2dof_mode=True,
        residual_pd_scale=0.0,
        wrist_tilt_max_deg=8.0,
        seed=23,
    )
    env_pure.reset(seed=23)
    q_base_init = env_pure._q_home_target[:3].copy()
    q_wrist_init = env_pure._q_home_target[3:5].copy()
    for _ in range(15):
        # Attempt huge commands on all 5 joints including shoulder/elbow
        env_pure.step(np.array([1.0, -1.0, 1.0, 0.6, -0.8], dtype=np.float32))
        assert np.allclose(env_pure._q_target[:3], q_base_init, atol=1e-9), "q_target[0:3] moved in wrist_2dof_mode!"
        assert np.all(np.abs(env_pure._q_target[3:5] - q_wrist_init) <= math.radians(8.0) + 1e-6)
    assert np.max(np.abs(env_pure._q_target[3:5] - q_wrist_init)) > math.radians(3.0)
    env_pure.close()

    # Residual 2-DoF mode: even with zero RL action, analytical PD base tilts wrist smoothly while freezing q[0:3]
    env_res = CN2DirectGraspEnv(
        obs_mode="controller",
        domain_rand=False,
        dr_scale=0.0,
        ball_noise=0.0,
        min_latency=1,
        max_latency=1,
        vis_delay_range=(1, 1),
        action_lpf_alpha=0.45,
        wrist_2dof_mode=True,
        residual_pd_scale=0.05,
        wrist_tilt_max_deg=10.0,
        seed=29,
    )
    env_res.reset(seed=29)
    q_base_res = env_res._q_home_target[:3].copy()
    q_wrist_res = env_res._q_home_target[3:5].copy()
    # Offset ball 30 mm along +u, +w so analytical PD base produces non-zero corrective wrist tilt
    c, n, u_ax, w_ax = env_res.blade_frame()
    env_res.d.qpos[env_res.ball_qadr : env_res.ball_qadr + 3] = c + n * (env_res.ball_radius + 0.001) + u_ax * 0.03 + w_ax * 0.03
    env_res.d.qvel[env_res.ball_vadr : env_res.ball_vadr + 6] = 0.0
    mujoco.mj_forward(env_res.m, env_res.d)
    for _ in range(10):
        env_res.step(np.zeros(5, dtype=np.float32))
        assert np.allclose(env_res._q_target[:3], q_base_res, atol=1e-9)
        assert np.all(np.abs(env_res._q_target[3:5] - q_wrist_res) <= math.radians(10.0) + 1e-6)
    assert np.max(np.abs(env_res._q_target[3:5] - q_wrist_res)) > math.radians(0.5)
    env_res.close()


def test_caps_loss_gradients_and_ppo_backward_compat():
    """CAPS temporal & spatial loss produces finite non-zero gradients; default ppo_update keeps 5 legacy keys."""
    torch.manual_seed(0)
    ac = ActorCriticV2(obs_dim=34, act_dim=5, hidden=64)
    obs = torch.randn(64, 34)
    obs_next = obs + 0.1 * torch.randn(64, 34)
    done = torch.zeros(64)
    done[::8] = 1.0

    # Direct CAPS gradient verification
    caps_total, caps_t, caps_s = compute_caps_loss(
        ac,
        obs,
        obs_next=obs_next,
        done=done,
        caps_lambda_t=1.0,
        caps_lambda_s=2.0,
        caps_spatial_std=0.02,
    )
    assert torch.isfinite(caps_total) and caps_total.item() > 0.0
    assert torch.isfinite(caps_t) and caps_t.item() > 0.0
    assert torch.isfinite(caps_s) and caps_s.item() > 0.0

    ac.zero_grad(set_to_none=True)
    caps_total.backward()
    actor_grad_norm = sum(float(p.grad.norm().item()) for p in ac.actor.parameters() if p.grad is not None)
    assert math.isfinite(actor_grad_norm) and actor_grad_norm > 0.0

    # All-done transitions must cleanly zero L_T without NaN
    _, caps_t_done, _ = compute_caps_loss(
        ac, obs, obs_next=obs_next, done=torch.ones(64), caps_lambda_t=1.0, caps_lambda_s=0.0
    )
    assert torch.isfinite(caps_t_done) and caps_t_done.item() == 0.0

    # ppo_update default (CAPS off) preserves exact 5 legacy keys
    with torch.no_grad():
        act, logp, val = ac.act(obs)
    batch = {
        "obs": obs,
        "obs_next": obs_next,
        "done": done,
        "act": act,
        "logp": logp,
        "adv": torch.randn(64),
        "ret": val + torch.randn(64) * 0.1,
    }
    opt = torch.optim.Adam(ac.parameters(), lr=3e-4)
    stats_legacy = ppo_update(ac, opt, batch, epochs=2, minibatches=4)
    assert set(stats_legacy.keys()) == {"pg", "vf", "ent", "kl", "clipfrac"}

    # ppo_update with CAPS enabled runs cleanly and logs finite caps_t / caps_s
    stats_caps = ppo_update(
        ac,
        opt,
        batch,
        epochs=2,
        minibatches=4,
        caps_lambda_t=1.0,
        caps_lambda_s=2.0,
        caps_spatial_std=0.02,
    )
    assert "caps_t" in stats_caps and "caps_s" in stats_caps
    assert all(math.isfinite(v) for v in stats_caps.values())


def test_colab_v5_smooth_sim2real_preset_cli():
    """colab_v070_runner.py --list and --dry-run expose v5_smooth_sim2real (pure_2dof & residual_2dof)."""
    runner = REPO / "rl_v2" / "colab_v070_runner.py"

    r_list = subprocess.run([sys.executable, str(runner), "--list"], capture_output=True, text=True, check=True)
    assert "v5_smooth_sim2real" in r_list.stdout
    assert "pure_2dof" in r_list.stdout and "residual_2dof" in r_list.stdout

    for mode, expected_res in (("pure_2dof", 0.0), ("residual_2dof", 0.05)):
        r_dry = subprocess.run(
            [sys.executable, str(runner), "--preset", "v5_smooth_sim2real", "--v5-mode", mode, "--dry-run"],
            capture_output=True,
            text=True,
            check=True,
        )
        cfg = json.loads(r_dry.stdout)
        assert cfg["preset"] == "v5_smooth_sim2real"
        assert cfg["v5_mode"] == mode
        env_kw = cfg["env_kwargs"]
        ppo_kw = cfg["ppo_kwargs"]
        assert env_kw["vis_delay_range"] == [1, 3]
        assert env_kw["min_latency"] == 1 and env_kw["max_latency"] == 3
        assert math.isclose(env_kw["action_lpf_alpha"], 0.45)
        assert math.isclose(env_kw["qd_ema_alpha"], 0.30)
        assert env_kw["backlash_deg_range"] == [0.2, 0.7]
        assert env_kw["wrist_2dof_mode"] is True
        assert math.isclose(env_kw["residual_pd_scale"], expected_res)
        assert math.isclose(env_kw["drop_prob"], 0.15)
        assert math.isclose(env_kw["drop_max_height_m"], 0.03)
        assert math.isclose(ppo_kw["caps_lambda_t"], 1.0)
        assert math.isclose(ppo_kw["caps_lambda_s"], 2.0)
        assert cfg["headless_colab_cmd"].startswith("colab exec -- ")

        # Verify built env_kwargs instantiate CN2DirectGraspEnv cleanly on CPU
        cfg_direct = build_v5_smooth_sim2real_config(v5_mode=mode)
        env = CN2DirectGraspEnv(**cfg_direct["env_kwargs"], seed=101)
        obs, _ = env.reset(seed=101)
        assert obs.shape == (34,) and np.all(np.isfinite(obs))
        env.close()


def test_base_plus_residual_delayed_together_zero_pd_cheat():
    """dq_base + dq_rl MUST be combined BEFORE _delay_buf so act_delay delays analytical PD identically to RL."""
    # 1. V5 residual_pd_scale mode with act_delay = 3
    env_v5 = CN2DirectGraspEnv(
        obs_mode="controller",
        domain_rand=False,
        dr_scale=0.0,
        ball_noise=0.0,
        min_latency=3,
        max_latency=3,
        wrist_2dof_mode=True,
        residual_pd_scale=0.05,
        wrist_tilt_max_deg=10.0,
        seed=301,
    )
    env_v5.reset(seed=301)
    c, n, u_ax, w_ax = env_v5.blade_frame()
    env_v5.d.qpos[env_v5.ball_qadr : env_v5.ball_qadr + 3] = c + n * (env_v5.ball_radius + 0.001) + u_ax * 0.035 + w_ax * 0.035
    mujoco.mj_forward(env_v5.m, env_v5.d)
    env_v5._ball_obs = env_v5._fd.update(np.array([0.035 / BLADE_RADIUS_M, 0.035 / BLADE_RADIUS_M]), visible=True)
    q_home_w = env_v5._q_home_target[3:5].copy()
    for tick in range(3):
        env_v5.step(np.zeros(5, dtype=np.float32))
        assert np.allclose(env_v5._q_target[3:5], q_home_w, atol=1e-12), f"0-tick V5 PD cheat on tick {tick}!"
    env_v5.step(np.zeros(5, dtype=np.float32))
    assert float(np.max(np.abs(env_v5._q_target[3:5] - q_home_w))) > math.radians(0.2)
    env_v5.close()

    # 2. V6 wrist_2dof_residual mode with act_delay = 3
    env_v6 = CN2DirectGraspEnv(
        obs_mode="controller",
        domain_rand=False,
        dr_scale=0.0,
        ball_noise=0.0,
        min_latency=3,
        max_latency=3,
        vis_delay_range=(2, 2),
        control_space="wrist_2dof_residual",
        action_lpf_alpha=0.50,
        qd_ema_alpha=0.30,
        seed=302,
    )
    obs0, info0 = env_v6.reset(seed=302)
    assert obs0.shape == (20,) and info0["critic_obs"].shape == (32,)
    q_home_v6 = env_v6._q_home_target[3:5].copy()
    for tick in range(3):
        env_v6.step(np.array([0.8, -0.6], dtype=np.float32))
        assert np.allclose(env_v6._q_target[3:5], q_home_v6, atol=1e-12), f"0-tick V6 base+RL cheat on tick {tick}!"
    env_v6.step(np.array([0.8, -0.6], dtype=np.float32))
    assert float(np.max(np.abs(env_v6._q_target[3:5] - q_home_v6))) > math.radians(0.2)
    env_v6.close()


def test_v6_env_fsm_300step_bit_exact_parity():
    """Verify < 1e-6 bit-exact 300-step parity between V6 CN2DirectGraspEnv (act_dim=2, obs_dim=20) and BalanceHarnessFSM."""
    from rl_v2.control_contract import DeployContractV2
    from rl_v2.harness.config import HarnessConfig
    from rl_v2.harness.state_machine import BalanceHarnessFSM, HarnessMode, StepInput
    from rl_v2.ppo_v2 import AsymmetricActorCriticV6, controller_action_v2

    torch.manual_seed(2026)
    ac = AsymmetricActorCriticV6(obs_dim=20, act_dim=2, critic_obs_dim=32, hidden=64, use_gru=True).eval()
    contract = DeployContractV2(
        schema_version=2,
        control_space="wrist_2dof_residual",
        act_dim=2,
        obs_dim=20,
        action_lpf_alpha=0.50,
        qd_ema_alpha=0.30,
        residual_max_deg=4.0,
        wrist_tilt_max_deg=17.0,
        vis_lag_steps=2,
        act_delay_steps=3,
    )

    env = CN2DirectGraspEnv(
        obs_mode="controller",
        max_steps=300,
        domain_rand=False,
        dr_scale=0.0,
        ball_noise=0.0,
        drop_prob=0.0,
        min_latency=3,
        max_latency=3,
        vis_delay_range=(2, 2),
        async_vis_hz_range=(15.0, 15.0),
        backlash_deg_range=(0.7, 0.7),
        back_emf_omega_nl_rad_s=4.4,
        control_space="wrist_2dof_residual",
        residual_max_deg=4.0,
        action_lpf_alpha=0.50,
        qd_ema_alpha=0.30,
        v3_edge_sim2real=True,
        light_model=True,
        seed=808,
    )
    obs_env, _ = env.reset(seed=808)

    # Instantiate independent policy clone for BalanceHarnessFSM so GRU hidden states evolve independently
    torch.manual_seed(2026)
    ac_fsm = AsymmetricActorCriticV6(obs_dim=20, act_dim=2, critic_obs_dim=32, hidden=64, use_gru=True).eval()
    ac.reset_hidden()
    ac_fsm.reset_hidden()

    fsm_obs_log: list[np.ndarray] = []

    def _fsm_policy(o20: np.ndarray) -> np.ndarray:
        fsm_obs_log.append(o20.copy())
        return controller_action_v2(ac_fsm, o20)

    hcfg = HarnessConfig(
        mode="sim",
        sag_cal_s=0.01,
        arm_consec_frames=1,
        balance_controller_mode="wrist_2dof_residual",
        smooth_vis_lag_steps=2,
        smooth_act_lag_steps=3,
        residual_gain=1.0,
    )
    fsm = BalanceHarnessFSM(hcfg, policy_fn=_fsm_policy, deploy_contract=contract)
    q_home_deg = np.rad2deg(env._q_believed_home)
    q_anchor_deg = np.rad2deg(env._q_home_target)
    fsm.enter_hold(q_home_deg, 15.0)
    fsm.start_rl(q_home_deg, now_s=0.0)
    fsm.step(
        StepInput(
            now_s=0.005,
            dt_s=1.0 / 30.0,
            q_meas_deg=q_home_deg,
            qd_meas_deg_s=np.rad2deg(env.d.qvel[env.v_adr]),
            grip_meas_pct=15.0,
            q_cmd_prev_deg=q_anchor_deg,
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

    t_sim = 0.05
    q_prev_deg = q_anchor_deg.copy()
    max_obs_diff = 0.0
    max_q_cmd_diff_rad = 0.0
    steps_ran = 0
    try:
        for k in range(300):
            t_sim += 1.0 / 30.0
            p_seen, vis_seen, seq_seen = env._last_seen_packet
            q_meas_deg = np.rad2deg(env.d.qpos[env.q_adr])
            qd_meas_deg_s = np.rad2deg(env.d.qvel[env.v_adr])

            out_fsm = fsm.step(
                StepInput(
                    now_s=t_sim,
                    dt_s=1.0 / 30.0,
                    q_meas_deg=q_meas_deg,
                    qd_meas_deg_s=qd_meas_deg_s,
                    grip_meas_pct=15.0,
                    q_cmd_prev_deg=q_prev_deg,
                    ball_uv_norm=p_seen.copy(),
                    ball_visible=bool(vis_seen),
                    blade_visible=True,
                    voltage_v=np.full(6, 5.0),
                    current_ma=np.full(6, 150.0),
                    load_pct=np.full(6, 20.0),
                    temp_c=np.full(6, 32.0),
                    vis_seq=int(seq_seen),
                ),
                wall_s=t_sim,
            )
            assert out_fsm.mode == HarnessMode.RL_ACTIVE
            q_prev_deg = out_fsm.q_target_deg.copy()

            max_obs_diff = max(max_obs_diff, float(np.max(np.abs(obs_env - fsm_obs_log[-1]))))
            a_env = controller_action_v2(ac, obs_env)
            obs_env, _, te, tr, _ = env.step(a_env)
            # Latest pre-delay command pushed onto env._q_cmd_delay_buf[-1] must match FSM q_target_deg!
            q_env_pushed_rad = env._q_cmd_delay_buf[-1]
            max_q_cmd_diff_rad = max(
                max_q_cmd_diff_rad,
                float(np.max(np.abs(q_env_pushed_rad - np.deg2rad(out_fsm.q_target_deg)))),
            )
            steps_ran += 1
            if te or tr:
                break
    finally:
        env.close()

    assert steps_ran == 300, f"Expected full 300-step parity trajectory, stopped at {steps_ran}"
    assert max_obs_diff < 1e-6, f"20-D obs diverged between Env and FSM: {max_obs_diff}"
    assert max_q_cmd_diff_rad < 1e-6, f"5-DoF joint target diverged between Env and FSM: {max_q_cmd_diff_rad}"


def test_5v_back_emf_envelope_and_wrist_frustum_ray_clip():
    """Verify 5V brushed-DC Back-EMF torque-speed envelope and true wrist-cam frustum y_px < 4 clipping."""
    from rl_v2.env_cn2_juggle import CN2JuggleEnv

    # 1. Back-EMF envelope: aiding torque decays with |qd|/omega_nl while opposing braking torque keeps full cap
    env = CN2DirectGraspEnv(
        obs_mode="controller",
        domain_rand=False,
        ball_noise=0.0,
        back_emf_omega_nl_rad_s=4.4,
        wrist_frustum_clip=True,
        seed=51,
    )
    env.reset(seed=51)
    # Resting ball on paddle center MUST project inside wrist camera frustum (y_px >= 4)
    x0, y0, z0 = env.project_ball_to_wrist_pixel()
    assert z0 > 0.05 and 4.0 <= y0 < env.image_hw[0] and env._check_wrist_frustum_visible()

    # Lift ball 14 cm above paddle -> projects off top edge (y_px < 4) -> frustum clip forces vis=False!
    c, n_ax, _, _ = env.blade_frame()
    env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = c + n_ax * (env.ball_radius + 0.14)
    mujoco.mj_forward(env.m, env.d)
    _, y_high, _ = env.project_ball_to_wrist_pixel()
    assert y_high < 4.0 and (not env._check_wrist_frustum_visible())

    # Force high negative shoulder_pan velocity (-3.6 rad/s near omega_nl=4.4, inside +-113 deg joint range)
    # with large aiding step (action_scale=0.60 rad so kp*dq - kv*qd < 0 commands full aiding torque):
    env_bemf = CN2DirectGraspEnv(
        obs_mode="controller",
        domain_rand=False,
        ball_noise=0.0,
        action_scale=0.60,
        back_emf_omega_nl_rad_s=4.4,
        seed=51,
    )
    env_no_bemf = CN2DirectGraspEnv(
        obs_mode="controller",
        domain_rand=False,
        ball_noise=0.0,
        action_scale=0.60,
        back_emf_omega_nl_rad_s=None,
        seed=51,
    )
    env_bemf.reset(seed=51)
    env_no_bemf.reset(seed=51)
    for e in (env_bemf, env_no_bemf):
        e.d.qvel[e.v_adr[0]] = -3.6
        mujoco.mj_forward(e.m, e.d)
    env_bemf.step(np.array([-1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    env_no_bemf.step(np.array([-1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert abs(env_bemf.d.qpos[env_bemf.q_adr[0]]) < abs(env_no_bemf.d.qpos[env_no_bemf.q_adr[0]]), (
        "Back-EMF failed to limit high-speed aiding torque!"
    )
    env.close()
    env_bemf.close()
    env_no_bemf.close()

    # 2. CN2JuggleEnv frustum clip + 4-D task juggle residual space
    jenv = CN2JuggleEnv(
        obs_mode="controller",
        domain_rand=False,
        ball_noise=0.0,
        fixed_start_mode="rest",
        control_space="task_juggle_4d_residual",
        wrist_frustum_clip=True,
        use_xml_timestep=True,
        seed=61,
    )
    jobs, jinfo = jenv.reset(seed=61)
    assert jobs.shape == (24,) and jinfo["critic_obs"].shape == (33,)
    assert jenv.n_substeps == 32  # 960 Hz XML timestep!
    jobs2, jrew, _, _, _ = jenv.step(np.zeros(4, dtype=np.float32))
    assert jobs2.shape == (24,) and math.isfinite(jrew)
    jenv.close()


def test_v6_asymmetric_mlp_gru_zone_caps_and_6gate_no_last_pt_export(tmp_path):
    """Verify AsymmetricActorCriticV6 (MLP & Truncated-BPTT GRU), Zone-Gated Raw-Action CAPS, V6 preset, and last.pt ban."""
    import pytest
    from rl_v2.colab_v070_runner import build_v6_operational_residual_config, export_verified_best_checkpoint
    from rl_v2.ppo_v2 import AsymmetricActorCriticV6, load_controller_v2, ppo_update_recurrent

    torch.manual_seed(99)
    ac_gru = AsymmetricActorCriticV6(obs_dim=20, act_dim=2, critic_obs_dim=32, hidden=128, use_gru=True)
    # 1. Zone-Gated Raw-Action CAPS: identical perturbation inside calm center (r=0, v=0) vs outer rim (r=0.95, v=0.8)
    obs_calm = torch.zeros(16, 20)
    obs_calm_next = obs_calm + 0.08 * torch.randn(16, 20)
    obs_edge = obs_calm.clone()
    obs_edge[:, 0] = 0.95
    obs_edge[:, 2] = 0.80
    obs_edge_next = obs_edge + (obs_calm_next - obs_calm)

    caps_c, _, _ = compute_caps_loss(
        ac_gru, obs_calm, obs_next=obs_calm_next, caps_lambda_t=1.0, caps_lambda_s=1.0, calm_zone_gated=True
    )
    caps_e, _, _ = compute_caps_loss(
        ac_gru, obs_edge, obs_next=obs_edge_next, caps_lambda_t=1.0, caps_lambda_s=1.0, calm_zone_gated=True
    )
    assert caps_c.item() > 2.5 * caps_e.item(), f"Expected calm-center CAPS >> edge CAPS, got {caps_c.item():.6f} vs {caps_e.item():.6f}"

    # 2. Truncated-BPTT recurrent PPO update with privileged 32-D critic_obs
    seq_batch = {
        "obs": torch.randn(8, 16, 20),
        "critic_obs": torch.randn(8, 16, 32),
        "act": torch.randn(8, 16, 2) * 0.2,
        "logp": torch.zeros(8, 16),
        "adv": torch.randn(8, 16),
        "ret": torch.randn(8, 16),
        "done": torch.zeros(8, 16),
    }
    seq_batch["done"][:, 7] = 1.0  # Mid-chunk episode reset
    opt = torch.optim.Adam(ac_gru.parameters(), lr=2e-4)
    r_stats = ppo_update_recurrent(
        ac_gru, opt, seq_batch, epochs=2, minibatches=2, caps_lambda_t=1.0, caps_lambda_s=1.5, calm_zone_gated=True
    )
    assert "caps_t" in r_stats and all(math.isfinite(v) for v in r_stats.values())

    # 3. Checkpoint save -> load_controller_v2 round-trip + last.pt release ban
    last_pt = tmp_path / "last.pt"
    best_pt = tmp_path / "best.pt"
    dst_pt = tmp_path / "weights" / "controller_balance_v6_gru_v6.pt"
    payload = {
        "arch": "gru_v6",
        "obs_dim": 20,
        "act_dim": 2,
        "critic_obs_dim": 32,
        "hidden": 128,
        "critic_hidden": 256,
        "deploy_contract": ac_gru.deploy_contract.to_dict(),
        "six_gate_report": {"passed_all_6_gates": False},
        "model": ac_gru.state_dict(),
    }
    torch.save(payload, last_pt)
    torch.save(payload, best_pt)

    with pytest.raises(ValueError, match="last.pt"):
        export_verified_best_checkpoint(last_pt, dst_pt)
    with pytest.raises(RuntimeError, match="6 BalanceHarnessFSM gates"):
        export_verified_best_checkpoint(best_pt, dst_pt, require_6gate=True)

    payload["six_gate_report"] = {"passed_all_6_gates": True}
    torch.save(payload, best_pt)
    export_verified_best_checkpoint(best_pt, dst_pt, require_6gate=True)
    loaded = load_controller_v2(dst_pt)
    assert loaded.arch == "gru_v6" and loaded.act_dim == 2 and loaded.obs_dim == 20
    assert loaded.deploy_contract.control_space == "wrist_2dof_residual"

    # 4. V6 Colab CLI dry-run preset
    runner = REPO / "rl_v2" / "colab_v070_runner.py"
    r_v6 = subprocess.run(
        [sys.executable, str(runner), "--preset", "v6_operational_residual", "--v6-arch", "gru_v6", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    cfg_v6 = json.loads(r_v6.stdout)
    assert cfg_v6["deploy_contract"]["act_dim"] == 2 and cfg_v6["deploy_contract"]["obs_dim"] == 20
    assert cfg_v6["env_kwargs"]["lock_latency_dr"] is True
    assert cfg_v6["colab_sop_v120_commands"]["provision"].startswith("colab new")
    assert "/home/" not in r_v6.stdout
    cfg_direct = build_v6_operational_residual_config(v6_arch="mlp_v6")
    assert cfg_direct["v6_arch"] == "mlp_v6"
