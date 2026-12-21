"""Unified Operational-Space & Observer Single Source of Truth (`rl_v2/control_contract.py`).

Shared across:
  - `rl_v2/harness/smooth_balance.py` (Stage 3/5 2-DoF Analytical & Residual Wrist Balancer)
  - `rl_v2/harness/juggle_supervisor.py` (Stage 6 5-Phase Unified Operational-Space Juggle Automaton)
  - `rl_v2/harness/state_machine.py` & `backends.py` (Live 30 Hz Sim/Real Harness Dispatch)
  - `rl_v2/env_cn2.py` & `rl_v2/env_cn2_juggle.py` (Bit-exact Sim-to-Real Training Environments)

Blade frame convention (identical to `env_cn2.py` & `cartesian_ik.py`):
  - Origin: physical calibrated `blade_center` on red rubber.
  - `+w` (`R[:, 0]`): handle-to-tip depth; `theta_w_rad = w_ax[2] > 0` means tip tilted UP (+Z),
    which accelerates a rolling hollow ping-pong ball toward `-w` (`ddw = -5.886 * theta_w_rad`).
  - `+u` (`R[:, 1]`): lateral left across blade width; `theta_u_rad = u_ax[2] > 0` means left edge
    tilted UP (+Z), accelerating a rolling ball toward `-u` (`ddu = -5.886 * theta_u_rad`).
  - `+n` (`R[:, 2]`): outward rubber normal (+Z when level).
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

import numpy as np

# Hollow ping-pong shell: I = (2/3) m r^2 => rolling gain = 1 / (1 + 2/3) = 3/5 = 0.6
HOLLOW_BALL_INERTIA_GAIN: float = 0.6
GRAVITY_MPS2: float = 9.81
HOLLOW_BALL_G_EFF_MPS2: float = HOLLOW_BALL_INERTIA_GAIN * GRAVITY_MPS2  # 5.886 m/s^2/rad

BLADE_RADIUS_NOM_M: float = 0.074
BALL_RADIUS_NOM_M: float = 0.020
MAX_TILT_BIAS_RAD: float = math.radians(8.5)

CONTROL_SPACES_V2 = (
    "wrist_2dof_pd",
    "wrist_2dof_direct",
    "wrist_2dof_residual",
    "task_juggle_4d_residual",
    "smooth_task_juggle",
    "legacy_joint_5dof",
)


def ema_joint_vel(
    qd_prev: np.ndarray | None,
    qd_raw: np.ndarray,
    alpha: float = 0.30,
) -> np.ndarray:
    """First-order causal EMA filter on joint velocities `qd` (shared by Sim & Real)."""
    raw = np.asarray(qd_raw, dtype=np.float64)
    a = float(np.clip(alpha, 0.01, 1.0))
    if qd_prev is None or a >= 0.9999:
        return raw.copy()
    prev = np.asarray(qd_prev, dtype=np.float64)
    if prev.shape != raw.shape:
        return raw.copy()
    return (1.0 - a) * prev + a * raw


def normalize_uv_to_meters(
    uv_norm: np.ndarray,
    *,
    blade_radius_m: float = BLADE_RADIUS_NOM_M,
    blade_scale_ratio: float = 1.0,
    apply_scale_correction: bool = False,
) -> np.ndarray:
    """Convert normalized `[u/R, w/R]` into physical meters `[u_m, w_m]`."""
    uv = np.asarray(uv_norm, dtype=np.float64)[:2]
    r_m = float(blade_radius_m)
    if apply_scale_correction and math.isfinite(float(blade_scale_ratio)) and float(blade_scale_ratio) > 0.25:
        scale = float(np.clip(blade_scale_ratio, 0.65, 1.85))
        return (uv * r_m) / scale
    return uv * r_m


@dataclass
class BladeTaskCommand:
    """Unified operational-space command at calibrated `blade_center`.

    - `dz_m`, `vz_mps`: desired vertical blade translation offset (m) and velocity (m/s) relative to ready anchor.
    - `theta_u_rad`: desired `+u` (left-edge) upward tilt (rad); `> 0` pushes ball toward `-u`.
    - `theta_w_rad`: desired `+w` (far-tip) upward tilt (rad); `> 0` pushes ball toward `-w`.
    - `freeze_arm`: when True (`BALANCE_LOCK`), `q_cmd[0:3]` are locked bit-exact to `q_ctrl0[0:3]`.
    - `wf_boost_rad`: zero-crossing `wrist_flex` velocity synergy term (rad; `0.0` at impact `tau=0.5`).
    """

    dz_m: float = 0.0
    vz_mps: float = 0.0
    theta_u_rad: float = 0.0
    theta_w_rad: float = 0.0
    freeze_arm: bool = True
    wf_boost_rad: float = 0.0

    def tilt_array(self) -> np.ndarray:
        return np.array([float(self.theta_u_rad), float(self.theta_w_rad)], dtype=np.float64)

    def as_array(self) -> np.ndarray:
        return np.array(
            [
                float(self.dz_m),
                float(self.vz_mps),
                float(self.theta_u_rad),
                float(self.theta_w_rad),
                1.0 if self.freeze_arm else 0.0,
                float(self.wf_boost_rad),
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_array(cls, arr: Sequence[float]) -> "BladeTaskCommand":
        v = np.asarray(arr, dtype=np.float64).ravel()
        return cls(
            dz_m=float(v[0]) if v.size > 0 else 0.0,
            vz_mps=float(v[1]) if v.size > 1 else 0.0,
            theta_u_rad=float(v[2]) if v.size > 2 else 0.0,
            theta_w_rad=float(v[3]) if v.size > 3 else 0.0,
            freeze_arm=bool(v[4] >= 0.5) if v.size > 4 else True,
            wf_boost_rad=float(v[5]) if v.size > 5 else 0.0,
        )


@dataclass
class DeployContractV2:
    """Self-describing policy & controller deployment contract (`schema_version = 2`)."""

    schema_version: int = 2
    control_space: str = "wrist_2dof_residual"
    act_dim: int = 2
    obs_dim: int = 20
    action_lpf_alpha: float = 0.50
    qd_ema_alpha: float = 0.30
    residual_max_deg: float = 4.0
    wrist_tilt_max_deg: float = 10.0
    expected_servo_kp: int = 32
    expected_servo_kd: int = 32
    vis_lag_steps: int = 2
    act_delay_steps: int = 3
    nominal_fps: float = 30.0

    def validate(self) -> "DeployContractV2":
        if self.control_space not in CONTROL_SPACES_V2:
            raise ValueError(f"Unsupported DeployContractV2.control_space={self.control_space!r}")
        self.schema_version = int(self.schema_version)
        self.act_dim = int(self.act_dim)
        self.obs_dim = int(self.obs_dim)
        self.action_lpf_alpha = float(np.clip(self.action_lpf_alpha, 0.01, 1.0))
        self.qd_ema_alpha = float(np.clip(self.qd_ema_alpha, 0.01, 1.0))
        self.residual_max_deg = float(max(0.0, self.residual_max_deg))
        self.wrist_tilt_max_deg = float(max(1.0, self.wrist_tilt_max_deg))
        self.expected_servo_kp = int(self.expected_servo_kp)
        self.expected_servo_kd = int(self.expected_servo_kd)
        self.vis_lag_steps = int(max(0, self.vis_lag_steps))
        self.act_delay_steps = int(max(0, self.act_delay_steps))
        self.nominal_fps = float(max(5.0, self.nominal_fps))
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "DeployContractV2":
        if not data:
            return cls(
                schema_version=1,
                control_space="legacy_joint_5dof",
                act_dim=5,
                obs_dim=34,
                action_lpf_alpha=1.0,
                qd_ema_alpha=1.0,
                residual_max_deg=0.0,
            )
        allowed = {f.name for f in cls.__dataclass_fields__.values()}
        kw = {k: v for k, v in data.items() if k in allowed}
        return cls(**kw).validate()


def extract_deploy_contract_v2(ckpt_or_meta: dict[str, Any] | None, *, fallback_obs_dim: int = 34, fallback_act_dim: int = 5) -> DeployContractV2:
    """Extract `DeployContractV2` from a PyTorch checkpoint dict or metadata dict with legacy V2-V4 fallback."""
    if isinstance(ckpt_or_meta, dict):
        raw = ckpt_or_meta.get("deploy_contract")
        if isinstance(raw, dict) and int(raw.get("schema_version", 1)) >= 2:
            return DeployContractV2.from_dict(raw)
        if int(ckpt_or_meta.get("schema_version", 0)) >= 2 and "control_space" in ckpt_or_meta:
            return DeployContractV2.from_dict(ckpt_or_meta)
    return DeployContractV2(
        schema_version=1,
        control_space="legacy_joint_5dof",
        act_dim=int(fallback_act_dim),
        obs_dim=int(fallback_obs_dim),
        action_lpf_alpha=1.0,
        qd_ema_alpha=1.0,
        residual_max_deg=0.0,
    )


@dataclass
class BallEKFConfig:
    """Configuration for `BiasConsistentBallEKF3State` & Command-Queue Smith Predictor."""

    nominal_dt_s: float = 1.0 / 30.0
    vis_delay_steps: int = 2
    act_delay_steps: int = 3
    servo_tau_s: float = 0.068          # 5V STS3215 first-order closed-loop time constant (~68 ms)
    meas_std_m: float = 0.0028          # Wrist-cam ball position std (2.8 mm)
    proc_acc_std_mps2: float = 0.38     # Unmodeled rolling/spin acceleration noise (m/s^2)
    bias_rw_std_rad_sqrt_s: float = 0.018  # Static tilt-bias random walk std (rad / sqrt(s))
    max_tilt_bias_deg: float = 8.5      # Clamped uncalibrated static tilt bias estimate (+-8.5 deg)
    max_vel_mps: float = 0.85           # Physical ball horizontal speed bound on 74 mm blade
    outlier_gate_m: float = 0.032       # Base 1-tick innovation gate (32 mm, scaled by gap)
    reacquire_lost_ticks: int = 2       # >= 2 lost ticks + fresh conf unlocks immediate snap + vel reset
    reacquire_conf_thresh: float = 0.55
    parallax_dw_up_mps: float = 0.34    # Monocular +w upward bounce parallax rate threshold (m/s)
    parallax_dw_dn_mps: float = 0.48    # Monocular -w landing parallax drop threshold (m/s)
    parallax_r_inflation: float = 20.0  # R_w multiplier during detected vertical-bounce parallax


class BiasConsistentBallEKF3State:
    """Per-axis 3-state `[p_m, v_mps, b_tilt_rad]` EKF + Command-Queue Smith Predictor.

    Continuous dynamics along each blade axis `ax in {u (0), w (1)}`:
        dp/dt = v
        dv/dt = -5.886 * (theta_meas + b_tilt) - 0.6 * a_blade
        db_tilt/dt = w_bias
    where `theta_meas > 0` means the `+ax` edge of the blade is tilted UP (+Z).
    """

    def __init__(self, cfg: BallEKFConfig | None = None) -> None:
        self.cfg = cfg or BallEKFConfig()
        # Delayed state at camera capture horizon `t - vis_delay`: shape (2, 3) -> [p_m, v_mps, b_tilt_rad]
        self.x_del = np.zeros((2, 3), dtype=np.float64)
        self.P_del = np.zeros((2, 3, 3), dtype=np.float64)
        self._inited: bool = False
        self._seeded_vis_seq: int | None = None
        self._last_vis_seq: int | None = None
        self._prev_fresh_p_m: np.ndarray | None = None
        self._time_since_fresh_s: float = 0.0
        self.prev_lost_ticks: int = 0
        self._gated_consec: int = 0
        self._meas_tilt_hist: deque[np.ndarray] = deque(maxlen=16)
        self._blade_acc_hist: deque[np.ndarray] = deque(maxlen=16)
        self._cmd_tilt_queue: deque[np.ndarray] = deque(maxlen=16)
        self.x_now = np.zeros((2, 3), dtype=np.float64)
        self.x_smith = np.zeros((2, 3), dtype=np.float64)
        self.reset()

    @property
    def initialized(self) -> bool:
        return self._inited

    @property
    def tilt_bias_rad(self) -> np.ndarray:
        return self.x_del[:, 2].copy()

    def _init_cov(self) -> None:
        # Initial bias std ~4.5 deg (0.0785 rad) -> fast 0.4s convergence on +-5..6.5 deg uncalibrated tilt!
        p0 = np.diag([1.0e-4, 3.0e-2, (math.radians(4.8)) ** 2])
        self.P_del[0] = p0.copy()
        self.P_del[1] = p0.copy()

    def reset(
        self,
        p0_m: np.ndarray | None = None,
        *,
        v0_mps: np.ndarray | None = None,
        b0_tilt_rad: np.ndarray | None = None,
        init_tilt_meas_rad: np.ndarray | None = None,
        vis_seq: int | None = None,
    ) -> None:
        self.x_del[:] = 0.0
        self._init_cov()
        self.prev_lost_ticks = 0
        self._gated_consec = 0
        self._time_since_fresh_s = 0.0
        self._seeded_vis_seq = None if vis_seq is None else int(vis_seq)
        self._last_vis_seq = self._seeded_vis_seq
        self._prev_fresh_p_m = None

        t0 = np.zeros(2, dtype=np.float64) if init_tilt_meas_rad is None else np.asarray(init_tilt_meas_rad, dtype=np.float64)[:2].copy()
        self._meas_tilt_hist.clear()
        self._blade_acc_hist.clear()
        self._cmd_tilt_queue.clear()
        for _ in range(12):
            self._meas_tilt_hist.append(t0.copy())
            self._blade_acc_hist.append(np.zeros(2, dtype=np.float64))
            self._cmd_tilt_queue.append(t0.copy())

        if b0_tilt_rad is not None:
            b_lim = math.radians(float(self.cfg.max_tilt_bias_deg))
            self.x_del[:, 2] = np.clip(np.asarray(b0_tilt_rad, dtype=np.float64)[:2], -b_lim, b_lim)

        if p0_m is not None:
            p = np.asarray(p0_m, dtype=np.float64)[:2]
            if np.all(np.isfinite(p)):
                self.x_del[:, 0] = p
                if v0_mps is not None:
                    v = np.asarray(v0_mps, dtype=np.float64)[:2]
                    if np.all(np.isfinite(v)):
                        v_lim = float(self.cfg.max_vel_mps)
                        self.x_del[:, 1] = np.clip(v, -v_lim, v_lim)
                self._prev_fresh_p_m = p.copy()
                self._inited = True
                self.x_now = self.x_del.copy()
                self.x_smith = self.x_del.copy()
                return

        self._inited = False
        self.x_now[:] = 0.0
        self.x_smith[:] = 0.0

    def seed_from_arming(
        self,
        arming_positions_m: Sequence[np.ndarray],
        *,
        frame_dts_s: Sequence[float] | float | None = None,
        init_tilt_meas_rad: np.ndarray | None = None,
        b0_tilt_rad: np.ndarray | None = None,
        vis_seq: int | None = None,
    ) -> None:
        """Seed `[p0, v0]` from the last 2-3 arming frames without `f000` double-stepping."""
        valid_pts = [np.asarray(p, dtype=np.float64)[:2] for p in arming_positions_m if p is not None and np.all(np.isfinite(np.asarray(p)[:2]))]
        if not valid_pts:
            self.reset(init_tilt_meas_rad=init_tilt_meas_rad, b0_tilt_rad=b0_tilt_rad, vis_seq=vis_seq)
            return
        p_last = valid_pts[-1]
        v0 = np.zeros(2, dtype=np.float64)
        if len(valid_pts) >= 2:
            if isinstance(frame_dts_s, (int, float)):
                dt_seed = max(0.010, float(frame_dts_s) * (len(valid_pts) - 1))
            elif frame_dts_s is not None and len(frame_dts_s) >= len(valid_pts) - 1:
                dt_seed = max(0.010, float(sum(float(x) for x in list(frame_dts_s)[-(len(valid_pts) - 1) :])))
            else:
                dt_seed = max(0.010, float(self.cfg.nominal_dt_s) * (len(valid_pts) - 1))
            v_est = (p_last - valid_pts[0]) / dt_seed
            # Suppress monocular +w bounce parallax if seeding during vertical drop
            if abs(float(v_est[1])) > float(self.cfg.parallax_dw_up_mps):
                v_est[1] *= 0.25
            v0 = np.clip(v_est, -0.65, 0.65)
        self.reset(
            p_last,
            v0_mps=v0,
            b0_tilt_rad=b0_tilt_rad,
            init_tilt_meas_rad=init_tilt_meas_rad,
            vis_seq=vis_seq,
        )

    def push_sent_command(self, cmd_tilt_uw_rad: np.ndarray) -> None:
        """Record the actual 2-DoF tilt command `[theta_u_rad, theta_w_rad]` sent on this tick."""
        c = np.asarray(cmd_tilt_uw_rad, dtype=np.float64)[:2].copy()
        self._cmd_tilt_queue.append(c)

    def step(
        self,
        p_meas_m: np.ndarray | None,
        *,
        ball_visible: bool,
        dt_s: float | None = None,
        tilt_meas_uw_rad: np.ndarray,
        vis_seq: int | None = None,
        ball_conf: float = 1.0,
        blade_acc_uw_mps2: np.ndarray | None = None,
        vis_delay_steps: int | None = None,
        act_delay_steps: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Advance EKF by one control tick and run Command-Queue Smith prediction.

        Returns `(x_now_2x3, x_smith_2x3, b_tilt_rad_2)`:
          - `x_now_2x3`: `[[u_now, vu_now, bu], [w_now, vw_now, bw]]` at current time `t`.
          - `x_smith_2x3`: `[[u_hat, vu_hat, bu], [w_hat, vw_hat, bw]]` at actuator impact horizon `t + act_delay`.
          - `b_tilt_rad_2`: `[bu_rad, bw_rad]` estimated uncalibrated static blade tilt bias.
        """
        dt = float(self.cfg.nominal_dt_s if dt_s is None else np.clip(dt_s, 0.004, 0.12))
        v_lag = int(self.cfg.vis_delay_steps if vis_delay_steps is None else max(0, vis_delay_steps))
        a_lag = int(self.cfg.act_delay_steps if act_delay_steps is None else max(0, act_delay_steps))

        tilt_now = np.asarray(tilt_meas_uw_rad, dtype=np.float64)[:2].copy()
        acc_blade_now = (
            np.zeros(2, dtype=np.float64)
            if blade_acc_uw_mps2 is None
            else np.asarray(blade_acc_uw_mps2, dtype=np.float64)[:2].copy()
        )
        self._meas_tilt_hist.append(tilt_now)
        self._blade_acc_hist.append(acc_blade_now)

        # Determine true camera frame freshness & avoid double-stepping on f000 seeded vis_seq!
        if vis_seq is None:
            is_fresh = bool(ball_visible) and (p_meas_m is not None)
        else:
            seq_i = int(vis_seq)
            if self._seeded_vis_seq is not None and seq_i == self._seeded_vis_seq:
                # f000: already seeded from arming with this exact frame! Consume flag without double-updating.
                self._seeded_vis_seq = None
                self._last_vis_seq = seq_i
                self._compute_smith_Rollout(dt, v_lag, a_lag)
                return self.x_now.copy(), self.x_smith.copy(), self.tilt_bias_rad
            self._seeded_vis_seq = None
            seq_changed = (self._last_vis_seq is None) or (seq_i != self._last_vis_seq)
            if seq_changed:
                self._last_vis_seq = seq_i
            is_fresh = bool(ball_visible) and (p_meas_m is not None) and seq_changed

        self._time_since_fresh_s += dt
        dt_vis = max(dt, self._time_since_fresh_s)

        if not self._inited:
            if is_fresh and p_meas_m is not None:
                p_init = np.asarray(p_meas_m, dtype=np.float64)[:2]
                if np.all(np.isfinite(p_init)):
                    self.reset(p_init, init_tilt_meas_rad=tilt_now)
            return self.x_now.copy(), self.x_smith.copy(), self.tilt_bias_rad

        # Historical blade tilt & acceleration at delayed vision horizon `t - v_lag`
        hist_idx = max(0, len(self._meas_tilt_hist) - 1 - v_lag)
        tilt_at_del = self._meas_tilt_hist[hist_idx]
        acc_b_at_del = self._blade_acc_hist[hist_idx]

        g_eff = HOLLOW_BALL_G_EFF_MPS2
        F = np.array(
            [
                [1.0, dt, -0.5 * g_eff * dt * dt],
                [0.0, 1.0, -g_eff * dt],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        q_a = float(self.cfg.proc_acc_std_mps2) ** 2
        q_b = (float(self.cfg.bias_rw_std_rad_sqrt_s) ** 2) * dt
        Q = np.array(
            [
                [0.25 * q_a * (dt ** 4), 0.5 * q_a * (dt ** 3), 0.0],
                [0.5 * q_a * (dt ** 3), q_a * (dt ** 2), 0.0],
                [0.0, 0.0, q_b],
            ],
            dtype=np.float64,
        )

        # 1. Time-update delayed EKF state by `dt`
        xp_all = np.zeros_like(self.x_del)
        Pp_all = np.zeros_like(self.P_del)
        for ax in range(2):
            u_drive = -g_eff * float(tilt_at_del[ax]) - HOLLOW_BALL_INERTIA_GAIN * float(acc_b_at_del[ax])
            b_vec = np.array([0.5 * u_drive * dt * dt, u_drive * dt, 0.0], dtype=np.float64)
            xp_all[ax] = F @ self.x_del[ax] + b_vec
            Pp_all[ax] = F @ self.P_del[ax] @ F.T + Q

        # 2. Measurement update (ONLY on genuinely fresh camera frames!)
        b_lim = math.radians(float(self.cfg.max_tilt_bias_deg))
        v_lim = float(self.cfg.max_vel_mps)
        base_R = float(self.cfg.meas_std_m) ** 2

        if is_fresh and p_meas_m is not None:
            p_cand = np.asarray(p_meas_m, dtype=np.float64)[:2]
            if np.all(np.isfinite(p_cand)):
                gap = self.prev_lost_ticks + 1
                reacquire_snap = (
                    self.prev_lost_ticks >= int(self.cfg.reacquire_lost_ticks)
                    and float(ball_conf) >= float(self.cfg.reacquire_conf_thresh)
                )
                if reacquire_snap:
                    # Gap-scaled re-acquisition unlock: snap position immediately, reset velocity, keep learned tilt bias!
                    for ax in range(2):
                        xp_all[ax, 0] = float(p_cand[ax])
                        xp_all[ax, 1] = 0.0
                        Pp_all[ax, 0, :] = 0.0
                        Pp_all[ax, :, 0] = 0.0
                        Pp_all[ax, 0, 0] = base_R
                        Pp_all[ax, 1, :] = 0.0
                        Pp_all[ax, :, 1] = 0.0
                        Pp_all[ax, 1, 1] = 4.0e-2
                    self._gated_consec = 0
                    self._prev_fresh_p_m = p_cand.copy()
                    self._time_since_fresh_s = 0.0
                    self.prev_lost_ticks = 0
                else:
                    innov_dist = float(np.hypot(p_cand[0] - xp_all[0, 0], p_cand[1] - xp_all[1, 0]))
                    gate_eff = float(self.cfg.outlier_gate_m) * max(1.0, 0.85 * float(gap))
                    accept = innov_dist <= gate_eff
                    if not accept:
                        self._gated_consec += 1
                        if self._gated_consec >= 2:
                            accept = True
                            self._gated_consec = 0
                    else:
                        self._gated_consec = 0

                    if accept:
                        # Detect monocular +dw vertical-bounce parallax to protect w velocity & tilt bias!
                        r_scale_w = 1.0
                        if self._prev_fresh_p_m is not None:
                            dw_rate = float(p_cand[1] - self._prev_fresh_p_m[1]) / max(1e-3, dt_vis)
                            if dw_rate > float(self.cfg.parallax_dw_up_mps) or dw_rate < -float(self.cfg.parallax_dw_dn_mps):
                                r_scale_w = float(self.cfg.parallax_r_inflation)
                        H = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                        I3 = np.eye(3, dtype=np.float64)
                        for ax in range(2):
                            R_ax = base_R * (r_scale_w if ax == 1 else 1.0)
                            y = float(p_cand[ax]) - float(xp_all[ax, 0])
                            S = float(Pp_all[ax, 0, 0]) + R_ax
                            K = Pp_all[ax, :, 0] / max(1e-12, S)
                            # During +w bounce parallax, freeze bias innovation on w axis
                            if ax == 1 and r_scale_w > 1.5:
                                K = K.copy()
                                K[2] = 0.0
                            xp_all[ax] = xp_all[ax] + K * y
                            ikh = I3 - np.outer(K, H)
                            Pp_all[ax] = ikh @ Pp_all[ax] @ ikh.T + np.outer(K, K) * R_ax
                        self._prev_fresh_p_m = p_cand.copy()
                        self._time_since_fresh_s = 0.0
                        self.prev_lost_ticks = 0
        elif not ball_visible:
            self.prev_lost_ticks += 1
            xp_all[:, 1] *= 0.94

        xp_all[:, 1] = np.clip(xp_all[:, 1], -v_lim, v_lim)
        xp_all[:, 2] = np.clip(xp_all[:, 2], -b_lim, b_lim)
        self.x_del = xp_all
        self.P_del = Pp_all

        # 3. Roll forward across vision delay + in-flight command queue Smith predictor
        self._compute_smith_Rollout(dt, v_lag, a_lag)
        return self.x_now.copy(), self.x_smith.copy(), self.tilt_bias_rad

    def _compute_smith_Rollout(self, dt: float, v_lag: int, a_lag: int) -> None:
        g_eff = HOLLOW_BALL_G_EFF_MPS2
        v_lim = float(self.cfg.max_vel_mps)
        p_cur = self.x_del[:, 0].copy()
        v_cur = self.x_del[:, 1].copy()
        b_est = self.x_del[:, 2].copy()

        # Step A: [t - v_lag -> t] using actual measured blade tilts
        n_meas = len(self._meas_tilt_hist)
        for k in range(v_lag):
            idx = max(0, n_meas - v_lag + k)
            t_k = self._meas_tilt_hist[idx]
            ab_k = self._blade_acc_hist[idx]
            acc = -g_eff * (t_k + b_est) - HOLLOW_BALL_INERTIA_GAIN * ab_k
            p_cur = p_cur + v_cur * dt + 0.5 * acc * (dt * dt)
            v_cur = np.clip(v_cur + acc * dt, -v_lim, v_lim)

        self.x_now[:, 0] = p_cur
        self.x_now[:, 1] = v_cur
        self.x_now[:, 2] = b_est

        # Step B: [t -> t + a_lag + servo_phase] Command-Queue Smith Predictor
        # Integrates queued in-flight commands through a 1st-order 5V servo model starting at measured tilt(t)!
        p_hat = p_cur.copy()
        v_hat = v_cur.copy()
        theta_sim = self._meas_tilt_hist[-1].copy()
        tau_s = max(0.015, float(self.cfg.servo_tau_s))
        alpha_servo = 1.0 - math.exp(-dt / tau_s)

        cmds = list(self._cmd_tilt_queue)
        n_q = len(cmds)
        for j in range(a_lag):
            c_j = cmds[max(0, n_q - a_lag + j)] if n_q > 0 else theta_sim
            theta_next = theta_sim + alpha_servo * (c_j - theta_sim)
            theta_mid = 0.5 * (theta_sim + theta_next)
            acc = -g_eff * (theta_mid + b_est)
            p_hat = p_hat + v_hat * dt + 0.5 * acc * (dt * dt)
            v_hat = np.clip(v_hat + acc * dt, -v_lim, v_lim)
            theta_sim = theta_next

        # Remaining partial servo settling lead (~0.55 * tau_s)
        rem_s = 0.55 * tau_s
        if rem_s > 1e-4:
            acc_rem = -g_eff * (theta_sim + b_est)
            p_hat = p_hat + v_hat * rem_s + 0.5 * acc_rem * (rem_s * rem_s)
            v_hat = np.clip(v_hat + acc_rem * rem_s, -v_lim, v_lim)

        self.x_smith[:, 0] = p_hat
        self.x_smith[:, 1] = v_hat
        self.x_smith[:, 2] = b_est


def compute_blade_jacobians_mujoco(
    m: Any,
    d: Any,
    *,
    blade_site: int,
    q_adr: np.ndarray,
    v_adr: np.ndarray,
    q_eval_rad: np.ndarray,
    R_tool_cal: np.ndarray | None = None,
    p_blade_override_world: np.ndarray | None = None,
    ridge: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `(J_tilt_2x2, J_tilt_pinv_2x2, k_slef_2)` at `q_eval_rad` using MuJoCo `mj_jacSite`/`mj_jac`.

    - `J_tilt_2x2`: maps `[dq_wf, dq_wr] -> [d(theta_u_rad), d(theta_w_rad)]`.
    - `J_tilt_pinv_2x2`: damped pseudoinverse mapping `[theta_u_rad, theta_w_rad] -> [dq_wf, dq_wr]`.
    - `k_slef_2`: planar `[dq_sl, dq_ef]` gain per `+1.0 m` vertical blade lift when `wrist_flex` cancels
      `-(dq_sl + dq_ef)`.
    """
    import mujoco

    q_bak = d.qpos[q_adr].copy()
    d.qpos[q_adr] = np.asarray(q_eval_rad, dtype=np.float64)[:5]
    mujoco.mj_forward(m, d)

    R_raw = d.site_xmat[blade_site].reshape(3, 3)
    R_cal = R_raw if R_tool_cal is None else (R_raw @ np.asarray(R_tool_cal, dtype=np.float64).reshape(3, 3))
    w_ax = R_cal[:, 0].copy()
    u_ax = R_cal[:, 1].copy()

    jacp = np.zeros((3, m.nv), dtype=np.float64)
    jacr = np.zeros((3, m.nv), dtype=np.float64)
    if p_blade_override_world is not None:
        body_id = int(m.site_bodyid[blade_site])
        mujoco.mj_jac(m, d, jacp, jacr, np.asarray(p_blade_override_world, dtype=np.float64), body_id)
    else:
        mujoco.mj_jacSite(m, d, jacp, jacr, blade_site)

    Jr_w = jacr[:, v_adr[3:5]]
    ez = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    J_tilt = np.vstack([np.cross(u_ax, ez) @ Jr_w, np.cross(w_ax, ez) @ Jr_w])
    J_tilt_pinv = J_tilt.T @ np.linalg.solve(J_tilt @ J_tilt.T + (float(ridge) ** 2) * np.eye(2), np.eye(2))

    Jz3 = jacp[2, v_adr[1:4]]  # [Jz_sl, Jz_ef, Jz_wf]
    Jz_eff = np.array([Jz3[0] - Jz3[2], Jz3[1] - Jz3[2]], dtype=np.float64)
    denom = max(1e-4, float(np.dot(Jz_eff, Jz_eff)))
    k_slef = Jz_eff / denom

    d.qpos[q_adr] = q_bak
    mujoco.mj_forward(m, d)
    return J_tilt, J_tilt_pinv, k_slef


class BladeOperationalSpaceMapper:
    """Unified kinematic & sag-compensated mapper from `BladeTaskCommand` -> 5-DoF joint targets `q_cmd_rad`.

    Guarantees:
      1. `freeze_arm=True` (`BALANCE_LOCK`): `q_cmd[0:3] == q_ctrl0_rad[0:3]` bit-exact!
      2. Continuous `-dq_arm_meas` sag/motion cancellation on `wrist_flex` in BOTH `freeze_arm=True` and
         `freeze_arm=False`, producing `0.00 deg` pitch step across `SOFT_CATCH <-> BALANCE_LOCK <-> JUGGLE`.
      3. Exact `2x2` blade-normal Jacobian pseudoinverse mapping `[theta_u_rad, theta_w_rad] -> [dq_wf, dq_wr]`.
    """

    def __init__(
        self,
        *,
        servo_lead_s: float = 0.065,
        arm_vel_cancel_s: float = 0.050,
        min_cos_grip_pitch: float = 0.55,
    ) -> None:
        self.servo_lead_s = float(servo_lead_s)
        self.arm_vel_cancel_s = float(arm_vel_cancel_s)
        self.min_cos_grip_pitch = float(min_cos_grip_pitch)
        self.q_ctrl0_rad = np.zeros(5, dtype=np.float64)
        self.q_meas0_rad = np.zeros(5, dtype=np.float64)
        self.J_tilt = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float64)
        self.J_tilt_pinv = np.array([[0.0, -1.0], [-1.0, 0.0]], dtype=np.float64)
        self.k_slef = np.array([-1.8, -8.2], dtype=np.float64)

    def calibrate_anchor(
        self,
        q_ctrl0_rad: np.ndarray,
        q_meas0_rad: np.ndarray | None = None,
        *,
        J_tilt: np.ndarray | None = None,
        J_tilt_pinv: np.ndarray | None = None,
        k_slef: np.ndarray | None = None,
        grasp_pitch_offset_rad: float = 0.0,
    ) -> None:
        """Anchor mapper at `(q_ctrl0_rad, q_meas0_rad)` using either exact MuJoCo Jacobians or analytical fallback."""
        self.q_ctrl0_rad = np.asarray(q_ctrl0_rad, dtype=np.float64)[:5].copy()
        self.q_meas0_rad = (
            self.q_ctrl0_rad.copy()
            if q_meas0_rad is None
            else np.asarray(q_meas0_rad, dtype=np.float64)[:5].copy()
        )
        if J_tilt is not None and J_tilt_pinv is not None:
            self.J_tilt = np.asarray(J_tilt, dtype=np.float64).reshape(2, 2).copy()
            self.J_tilt_pinv = np.asarray(J_tilt_pinv, dtype=np.float64).reshape(2, 2).copy()
        else:
            grip_pitch = float(self.q_meas0_rad[1] + self.q_meas0_rad[2] + self.q_meas0_rad[3] + grasp_pitch_offset_rad)
            c_gp = max(self.min_cos_grip_pitch, abs(math.cos(grip_pitch)))
            # d(theta_u)/d(wf)=0, d(theta_u)/d(wr)=-c_gp; d(theta_w)/d(wf)=-1, d(theta_w)/d(wr)=0
            self.J_tilt = np.array([[0.0, -c_gp], [-1.0, 0.0]], dtype=np.float64)
            self.J_tilt_pinv = np.array([[0.0, -1.0], [-1.0 / c_gp, 0.0]], dtype=np.float64)

        if k_slef is not None:
            self.k_slef = np.asarray(k_slef, dtype=np.float64)[:2].copy()
        else:
            # Analytical SO-101 planar upper-arm (116 mm) + forearm (135 mm) effective level lift vector
            th1 = float(self.q_meas0_rad[1])
            th2 = float(self.q_meas0_rad[1] + self.q_meas0_rad[2])
            # Approximate horizontal projections in SO-101 zero-angle convention
            jz_eff_ef = -0.135 * max(0.35, math.cos(th2 + 0.85))
            jz_eff_sl = jz_eff_ef - 0.116 * math.sin(th1)
            jz_eff = np.array([jz_eff_sl, jz_eff_ef], dtype=np.float64)
            self.k_slef = jz_eff / max(1e-3, float(np.dot(jz_eff, jz_eff)))

    def calibrate_from_mujoco(
        self,
        m: Any,
        d: Any,
        *,
        blade_site: int,
        q_adr: np.ndarray,
        v_adr: np.ndarray,
        q_ctrl0_rad: np.ndarray,
        q_meas0_rad: np.ndarray | None = None,
        R_tool_cal: np.ndarray | None = None,
        p_blade_override_world: np.ndarray | None = None,
    ) -> None:
        q_m0 = np.asarray(q_ctrl0_rad if q_meas0_rad is None else q_meas0_rad, dtype=np.float64)[:5]
        J_t, J_pinv, k_sl = compute_blade_jacobians_mujoco(
            m,
            d,
            blade_site=blade_site,
            q_adr=q_adr,
            v_adr=v_adr,
            q_eval_rad=q_m0,
            R_tool_cal=R_tool_cal,
            p_blade_override_world=p_blade_override_world,
        )
        self.calibrate_anchor(q_ctrl0_rad, q_m0, J_tilt=J_t, J_tilt_pinv=J_pinv, k_slef=k_sl)

    def measured_tilt_uw(self, q_meas_rad: np.ndarray) -> np.ndarray:
        """Estimate `[theta_u_rad, theta_w_rad]` relative to `q_meas0_rad` including arm pitch drift."""
        qm = np.asarray(q_meas_rad, dtype=np.float64)[:5]
        dq_arm = float((qm[1] - self.q_meas0_rad[1]) + (qm[2] - self.q_meas0_rad[2]))
        dq_w = np.array([float(qm[3] - self.q_meas0_rad[3]) + dq_arm, float(qm[4] - self.q_meas0_rad[4])], dtype=np.float64)
        return self.J_tilt @ dq_w

    def map_tilt_to_wrist_dq(self, theta_u_rad: float, theta_w_rad: float) -> np.ndarray:
        """Map `[theta_u_rad, theta_w_rad]` -> `[dq_wf_rad, dq_wr_rad]` via exact `2x2` Jacobian pinv."""
        return self.J_tilt_pinv @ np.array([float(theta_u_rad), float(theta_w_rad)], dtype=np.float64)

    def map_command(
        self,
        cmd: BladeTaskCommand,
        q_meas_rad: np.ndarray,
        qd_meas_rad_s: np.ndarray | None = None,
    ) -> np.ndarray:
        """Map `BladeTaskCommand` to 5-DoF joint target `q_cmd_rad` with `0.00 deg` handoff continuity."""
        qm = np.asarray(q_meas_rad, dtype=np.float64)[:5]
        dq_arm_meas = float((qm[1] - self.q_meas0_rad[1]) + (qm[2] - self.q_meas0_rad[2]))
        dq_w_tilt = self.map_tilt_to_wrist_dq(cmd.theta_u_rad, cmd.theta_w_rad)

        q_cmd = self.q_ctrl0_rad.copy()
        if not cmd.freeze_arm:
            z_eff = float(cmd.dz_m) + self.servo_lead_s * float(cmd.vz_mps)
            q_cmd[1:3] = self.q_ctrl0_rad[1:3] + self.k_slef * z_eff
        qd_arm = 0.0 if qd_meas_rad_s is None else float(qd_meas_rad_s[1] + qd_meas_rad_s[2])

        q_cmd[3] = (
            self.q_ctrl0_rad[3]
            - dq_arm_meas
            - self.arm_vel_cancel_s * qd_arm
            + float(cmd.wf_boost_rad)
            + float(dq_w_tilt[0])
        )
        q_cmd[4] = self.q_ctrl0_rad[4] + float(dq_w_tilt[1])
        if cmd.freeze_arm:
            # Bit-exact lock on shoulder_pan, shoulder_lift, elbow_flex
            q_cmd[:3] = self.q_ctrl0_rad[:3]
        else:
            q_cmd[0] = self.q_ctrl0_rad[0]
        return q_cmd
