"""Physics, passive-restitution, and 38-D supervisor-parity invariant tests for `CN2JuggleEnv`."""
from __future__ import annotations

import math
import mujoco
import numpy as np

from rl_v2.env_cn2_juggle import (
    CN2JuggleEnv,
    JUGGLE_CTRL_DT_S,
    JUGGLE_DT_S,
    JUGGLE_SOLREF_DR_RANGE,
    JUGGLE_SOLREF_TC_RANGE,
)
from rl_v2.harness.config import HarnessConfig
from rl_v2.harness.juggle_supervisor import BalanceFirstJuggleSupervisor, JUGGLE_OBS_DIM


def test_juggle_passive_restitution_strictly_dissipative_across_dr_grid():
    """Verify NO (tc, dr) corner in the Juggle DR range gains energy (e_eff <= 0.85, zero rest jitter)."""
    env = CN2JuggleEnv(obs_mode="controller", use_balance_residual=False, domain_rand=False, light_model=True, seed=101)
    try:
        assert abs(env.m.opt.timestep - JUGGLE_DT_S) < 1e-9
        tc_lo, tc_hi = JUGGLE_SOLREF_TC_RANGE
        dr_lo, dr_hi = JUGGLE_SOLREF_DR_RANGE
        corners = [
            (tc_lo, dr_lo),
            (tc_lo, dr_hi),
            (tc_hi, dr_lo),
            (tc_hi, dr_hi),
            (0.5 * (tc_lo + tc_hi), 0.5 * (dr_lo + dr_hi)),
        ]
        for tc, dr in corners:
            # 1. Resting ball must not self-bounce (< 1.5 mm)
            env.fixed_solref = (tc, dr)
            env.fixed_start_mode = "rest"
            env.reset(seed=7)
            c, n, _, _ = env.blade_frame()
            env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = c + n * (env.ball_radius + 0.0005)
            env.d.qvel[env.ball_vadr : env.ball_vadr + 3] = 0.0
            mujoco.mj_forward(env.m, env.d)
            max_rest_h = 0.0
            for _ in range(15):
                env.step(np.zeros(5, dtype=np.float32))
                _, _, h, _ = env.ball_in_blade()
                max_rest_h = max(max_rest_h, h - env.ball_radius)
            assert max_rest_h < 0.0025, f"Resting jitter too high at ({tc}, {dr}): {max_rest_h*1000:.2f} mm"

            # 2. 10 cm vertical drop onto passive arm must obey 0.48 <= e_eff <= 0.85
            env.reset(seed=8)
            c, n, _, _ = env.blade_frame()
            h_drop = 0.10
            env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = c + n * (env.ball_radius + h_drop)
            env.d.qvel[env.ball_vadr : env.ball_vadr + 3] = 0.0
            mujoco.mj_forward(env.m, env.d)
            hit = False
            peak_h = 0.0
            for _ in range(800):
                mujoco.mj_step(env.m, env.d)
                _, _, h, _ = env.ball_in_blade()
                hg = h - env.ball_radius
                if not hit and hg < 0.002:
                    hit = True
                elif hit and hg > peak_h:
                    peak_h = hg
            e_eff = math.sqrt(max(0.0, peak_h) / h_drop)
            assert 0.48 <= e_eff <= 0.85, f"Non-passive restitution at ({tc}, {dr}): e_eff={e_eff:.3f}"
    finally:
        env.close()


def test_juggle_obs_38_matches_supervisor_contract_bit_for_bit():
    """Verify env.controller_obs_38() matches BalanceFirstJuggleSupervisor.build_juggle_obs_38()."""
    env = CN2JuggleEnv(obs_mode="controller", domain_rand=False, ball_noise=0.0, fixed_start_mode="rest", light_model=True, seed=42)
    try:
        obs, _ = env.reset(seed=42)
        assert obs.shape == (JUGGLE_OBS_DIM,)
        assert np.all(np.isfinite(obs))
        assert obs[4] == 1.0  # visible at rest
        assert obs[5] == 0.0  # zero blind time

        sup = BalanceFirstJuggleSupervisor(HarnessConfig(), balance_policy_fn=lambda o: np.zeros(5))
        sup._last_seen_uv = env._last_seen_uv.copy()
        sup._last_seen_vuv = env._last_seen_vuv.copy()
        sup._t_blind_s = env._t_blind_s
        sup._tap_tick = env._tap_tick
        sup._juggle_hist = env._hist.copy()

        sup_obs = sup.build_juggle_obs_38(
            q_meas_deg=np.rad2deg(env.d.qpos[env.q_adr]),
            qd_meas_deg_s=np.rad2deg(env.d.qvel[env.v_adr]),
            q_home_deg=np.rad2deg(env.ep_home_q),
            q_target_deg=np.rad2deg(env._q_target),
            visible=bool(env._vis_now),
        )
        np.testing.assert_allclose(obs, sup_obs, atol=1e-5)

        # Force ball to h_gap = 0.07 m -> must go blind (vis_flag == 0.0) and increment t_blind_s!
        c, n, _, _ = env.blade_frame()
        env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = c + n * (env.ball_radius + 0.07)
        env.d.qvel[env.ball_vadr : env.ball_vadr + 3] = 0.0
        mujoco.mj_forward(env.m, env.d)
        prev_uv = env._last_seen_uv.copy()
        env._update_vision_memory(allow_drop=False)
        obs_blind = env.controller_obs_38()
        assert obs_blind[4] == 0.0, "Ball at h=7 cm must be blind in wrist camera!"
        assert abs(obs_blind[5] - (JUGGLE_CTRL_DT_S / 0.50)) < 1e-4
        np.testing.assert_allclose(obs_blind[:2], prev_uv, atol=1e-6)
    finally:
        env.close()


def test_juggle_zero_action_earns_zero_in_band_taps():
    """Anti-cheat gate: a passive zero-action arm must NEVER earn free 5-15 cm taps from rest or drop starts."""
    for mode in ("rest", "drop"):
        env = CN2JuggleEnv(obs_mode="controller", use_balance_residual=False, domain_rand=False, fixed_start_mode=mode, light_model=True, seed=99)
        try:
            env.reset(seed=99)
            info = {}
            for _ in range(45):
                _, _, te, tr, info = env.step(np.zeros(5, dtype=np.float32))
                if te or tr:
                    break
            assert info["in_band_taps"] == 0, f"Passive arm earned free in-band tap on {mode}: {info}"
            if mode == "rest":
                assert info["tap_count"] == 0, f"Passive arm earned tap from rest: {info}"
        finally:
            env.close()
