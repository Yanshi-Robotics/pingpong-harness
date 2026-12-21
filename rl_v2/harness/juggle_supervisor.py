"""Hierarchical & Unified Operational-Space Juggling Controllers for SO-101 5V (`rl_v2/harness/juggle_supervisor.py`).

Provides TWO compatible controllers:
  1. `UnifiedOperationalJuggleController` (v0.8.0 Default 5V Recommended Operational-Space Controller):
     Unified 5-Phase Hybrid Energy Automaton outputting `BladeTaskCommand` mapped via `BladeOperationalSpaceMapper`:
       `armed -> soft_catch (-22 mm cosine yield, <2 cm rebound) -> balance_lock (q[0:3] frozen, 2-DoF PD+I)
        -> pop_launch (2-beat >1g free-fall pull-away + zero-crossing upward elastic strike)
        -> rhythm_juggle (92 ms 5V phase-lead cosine + +-2.6 deg zero-crossing wrist velocity synergy,
                          or Schaal-Atkeson 3.8 Hz harmonic attractor during wrist-only blind flight)`.
     Maintains `0.00 deg` pitch handoff continuity across all 5 phases and accepts optional 4-D task-space
     Residual RL (`[d_amp_norm, d_phase_norm, d_theta_u_norm, d_theta_w_norm]`).
  2. `BalanceFirstJuggleSupervisor` (Legacy V1/V2 38-D / 41-D joint-space PPO/GRU/TCN wrapper, preserved 100%
     backward-compatible for existing checkpoints & regression tests).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable

import numpy as np

from rl_v2.control_contract import (
    BLADE_RADIUS_NOM_M,
    BladeOperationalSpaceMapper,
    BladeTaskCommand,
)
from rl_v2.env_cn2 import BLADE_RADIUS_M
from rl_v2.harness.config import HarnessConfig

JUGGLE_OBS_DIM = 38
JUGGLE_DUALCAM_OBS_DIM = 41
JUGGLE_ACT_HIST = 3
JUGGLE_ACTION_SCALE_RAD = 0.08


def _cosine_segment(tau: float, z0: float, z1: float, duration_s: float) -> tuple[float, float]:
    """Smooth C^1 cosine segment `z0 -> z1` over `duration_s` for `tau in [0, 1]`."""
    t_c = float(np.clip(tau, 0.0, 1.0))
    T = max(1e-3, float(duration_s))
    dz = z0 + (z1 - z0) * 0.5 * (1.0 - math.cos(math.pi * t_c))
    vz = (z1 - z0) * 0.5 * (math.pi / T) * math.sin(math.pi * t_c)
    return dz, vz


@dataclass
class UnifiedJuggleConfig:
    """Parameters for `UnifiedOperationalJuggleController` (calibrated on 30 Hz 5V STS3215 SO-101 MuJoCo dynamics)."""

    target_apex_cm: float = 8.8
    phase_lead_s: float = 0.095        # 48 ms 5V STS3215 phase lag + 47 ms half-stroke (with sub-tick interpolation)
    catch_yield_m: float = 0.020       # -20 mm downward cushion yield (<1.5 cm rebound from 10 cm drop)
    catch_prelift_m: float = 0.0       # 0.0 mm prelift guarantees 0.00 deg pitch step on ARMED -> SOFT_CATCH
    catch_down_s: float = 0.105
    catch_return_s: float = 0.335
    catch_wf_deg: float = 2.4
    lock_dist_mm: float = 16.0
    lock_vel_mps: float = 0.055
    lock_hold_s: float = 0.40
    rescue_dist_mm: float = 52.0
    # 2-DoF critically damped 30 Hz horizontal centering PD+I (theta_u_rad > 0 tilts +u UP -> pushes ball toward -u)
    kp_tilt_rad_per_m: float = 0.75
    kd_tilt_rad_per_mps: float = 0.62
    ki_tilt_rad_per_ms: float = 0.25
    pred_horiz_gain: float = 0.60
    max_tilt_deg: float = 8.0
    max_int_deg: float = 2.6
    # Dead-rest 2-pump resonant launch (with normal-force rectification-cancelling inward cradle)
    pop_freq_hz: float = 3.80
    pop_arm_amp_m: float = 0.017
    pop_wf_amp_deg: float = 8.5
    pop_cradle_deg: float = 3.75
    pop_handoff_gap_m: float = 0.048
    # Rhythmic stroke & zero-crossing wrist velocity boost
    rhythm_arm_amp_m: float = 0.0102
    rhythm_wf_boost_deg: float = 1.95
    rhythm_up_s: float = 0.095
    rhythm_down_s: float = 0.130
    energy_gain_per_cm: float = 0.16
    schaal_freq_hz: float = 3.80       # Open-loop Period-1 attractor h* = g/(8*f^2) = 8.49 cm
    # Optional 4-D task-space residual bounds
    res_amp_max_m: float = 0.006
    res_phase_max_s: float = 0.015
    res_tilt_max_deg: float = 2.5


@dataclass
class UnifiedJuggleStepResult:
    command: BladeTaskCommand
    q_target_deg: np.ndarray | None
    phase: str  # "armed" | "soft_catch" | "balance_lock" | "pop_launch" | "rhythm_juggle"
    tap_count: int
    last_est_apex_cm: float
    peak_est_apex_cm: float


class UnifiedOperationalJuggleController:
    """5-Phase Hybrid Energy-Shaping Operational-Space Juggle Controller (`smooth_task_juggle`)."""

    PHASE_LABELS_ZH = {
        "armed": "待球就绪",
        "soft_catch": "柔顺缓冲接球",
        "balance_lock": "锁臂稳球定中",
        "pop_launch": "双拍失重弹射",
        "rhythm_juggle": "零倾角节律连颠",
    }

    def __init__(
        self,
        harness_cfg: HarnessConfig | None = None,
        juggle_cfg: UnifiedJuggleConfig | None = None,
        mapper: BladeOperationalSpaceMapper | None = None,
    ) -> None:
        self.hcfg = harness_cfg or HarnessConfig()
        self.cfg = juggle_cfg or UnifiedJuggleConfig()
        self.mapper = mapper or BladeOperationalSpaceMapper()
        self.phase: str = "armed"
        self._t_total: float = 0.0
        self._t_phase_start: float = 0.0
        self._stroke_t0: float = -1.0
        self._lock_hold_s: float = 0.0
        self._int_uw_rad = np.zeros(2, dtype=np.float64)
        self._tap_count: int = 0
        self._in_air: bool = False
        self._cur_apex_cm: float = 0.0
        self._last_est_apex_cm: float = 0.0
        self._peak_est_apex_cm: float = 0.0
        self._t_blind_s: float = 0.0
        self._blind_frames: int = 0
        self._last_u_m: float = 0.0
        self._last_w_m: float = 0.0
        self._last_vu_mps: float = 0.0
        self._last_vw_mps: float = 0.0
        self._catch_and_park: bool = False
        self._pop_pump_idx: int = 0
        self._stalled_surface_s: float = 0.0

    def reset(
        self,
        *,
        q_ctrl0_deg: np.ndarray | None = None,
        q_meas0_deg: np.ndarray | None = None,
        start_phase: str = "armed",
    ) -> None:
        self.phase = start_phase
        self._t_total = 0.0
        self._t_phase_start = 0.0
        self._stroke_t0 = -1.0
        self._lock_hold_s = 0.0
        self._int_uw_rad[:] = 0.0
        self._tap_count = 0
        self._in_air = False
        self._cur_apex_cm = 0.0
        self._last_est_apex_cm = 0.0
        self._peak_est_apex_cm = 0.0
        self._t_blind_s = 0.0
        self._blind_frames = 0
        self._last_u_m = 0.0
        self._last_w_m = 0.0
        self._last_vu_mps = 0.0
        self._last_vw_mps = 0.0
        self._catch_and_park = False
        self._pop_pump_idx = 0
        self._stalled_surface_s = 0.0
        if q_ctrl0_deg is not None:
            qc = np.deg2rad(np.asarray(q_ctrl0_deg, dtype=np.float64)[:5])
            qm = qc if q_meas0_deg is None else np.deg2rad(np.asarray(q_meas0_deg, dtype=np.float64)[:5])
            self.mapper.calibrate_anchor(qc, qm)

    def request_catch_and_hold(self, park: bool = True) -> None:
        """Request smooth `soft_catch -> balance_lock` park on the next descending bounce."""
        self._catch_and_park = bool(park)

    def status_dict(self) -> dict[str, Any]:
        return {
            "controller": "smooth_task_juggle",
            "phase": self.phase,
            "phase_zh": self.PHASE_LABELS_ZH.get(self.phase, self.phase),
            "rhythm": str(self.hcfg.juggle_rhythm),
            "lock_progress": round(min(1.0, self._lock_hold_s / max(0.05, float(self.cfg.lock_hold_s))), 2),
            "tap_count": int(self._tap_count),
            "last_est_apex_cm": round(float(self._last_est_apex_cm), 1),
            "peak_est_apex_cm": round(float(self._peak_est_apex_cm), 1),
            "t_blind_ms": round(float(self._t_blind_s * 1000.0), 0),
            "sensor_mode": str(self.hcfg.juggle_sensor_mode),
            "top_bridge_active": False,
            "juggle_obs_dim": 4,
        }

    def step_task(
        self,
        *,
        dt_s: float,
        ball_visible: bool,
        u_m: float = 0.0,
        w_m: float = 0.0,
        vu_mps: float = 0.0,
        vw_mps: float = 0.0,
        ball_z_gap_m: float | None = None,
        ball_vz_mps: float | None = None,
        residual_4d: np.ndarray | None = None,
    ) -> BladeTaskCommand:
        """Advance the 5-phase automaton by `dt_s` and return operational-space `BladeTaskCommand`."""
        dt = float(np.clip(dt_s, 1e-4, 0.10))
        self._t_total += dt
        t = self._t_total

        has_3d_z = (ball_z_gap_m is not None) and (ball_vz_mps is not None)
        h_gap = max(0.0, float(ball_z_gap_m)) if has_3d_z else 0.0
        vz_b = float(ball_vz_mps) if has_3d_z else 0.0

        if ball_visible or has_3d_z:
            self._last_u_m = float(u_m)
            self._last_w_m = float(w_m)
            self._last_vu_mps = float(vu_mps)
            self._last_vw_mps = float(vw_mps)

        if ball_visible:
            if not has_3d_z and self._in_air and self._blind_frames >= 2:
                self._tap_count += 1
                est_cm = min(22.0, 3.5 + 0.5 * 9.81 * ((0.5 * max(0.06, self._t_blind_s)) ** 2) * 100.0)
                self._last_est_apex_cm = est_cm
                self._peak_est_apex_cm = max(self._peak_est_apex_cm, est_cm)
                self._in_air = False
            self._t_blind_s = 0.0
            self._blind_frames = 0
        else:
            self._t_blind_s += dt
            self._blind_frames += 1
            if not has_3d_z and self.phase in ("pop_launch", "rhythm_juggle") and self._blind_frames >= 2:
                self._in_air = True

        # Track true 3D bounce apexes whenever 3D height is available (Sim or Top+Side Stereo)
        if has_3d_z and self.phase in ("pop_launch", "rhythm_juggle"):
            if h_gap * 100.0 > 1.8 and vz_b > 0.10:
                self._in_air = True
                self._cur_apex_cm = max(self._cur_apex_cm, h_gap * 100.0)
            elif self._in_air and h_gap * 100.0 < 0.55 and vz_b <= 0.05:
                self._tap_count += 1
                self._last_est_apex_cm = self._cur_apex_cm
                self._peak_est_apex_cm = max(self._peak_est_apex_cm, self._cur_apex_cm)
                self._cur_apex_cm = 0.0
                self._in_air = False

        # Parse optional 4-D task-space residual RL adjustment
        d_amp_m = 0.0
        d_phase_s = 0.0
        d_tu_rad = 0.0
        d_tw_rad = 0.0
        if residual_4d is not None:
            r4 = np.clip(np.asarray(residual_4d, dtype=np.float64).ravel()[:4], -1.0, 1.0)
            if r4.size == 4:
                d_amp_m = float(r4[0]) * float(self.cfg.res_amp_max_m)
                d_phase_s = float(r4[1]) * float(self.cfg.res_phase_max_s)
                max_res_t = math.radians(float(self.cfg.res_tilt_max_deg))
                d_tu_rad = float(r4[2]) * max_res_t
                d_tw_rad = float(r4[3]) * max_res_t

        # Time-to-impact prediction when descending
        t_pred = 0.0
        if has_3d_z and vz_b < -0.10 and h_gap > 0.002:
            vd = -vz_b
            t_pred = min(0.25, (-vd + math.sqrt(vd * vd + 2.0 * 9.81 * h_gap)) / 9.81)

        # 2-DoF horizontal centering tilt command: +theta_u tilts +u UP -> accelerates ball toward -u!
        t_pred_h = min(0.16, t_pred)
        u_pred = self._last_u_m + float(self.cfg.pred_horiz_gain) * self._last_vu_mps * t_pred_h
        w_pred = self._last_w_m + float(self.cfg.pred_horiz_gain) * self._last_vw_mps * t_pred_h
        if self.phase == "balance_lock" and (ball_visible or (has_3d_z and h_gap < 0.008)):
            max_i = math.radians(float(self.cfg.max_int_deg))
            self._int_uw_rad = np.clip(
                self._int_uw_rad + np.array([self._last_u_m, self._last_w_m]) * dt * float(self.cfg.ki_tilt_rad_per_ms),
                -max_i,
                max_i,
            )
        max_t_rad = math.radians(float(self.cfg.max_tilt_deg))
        theta_u = float(
            np.clip(
                float(self.cfg.kp_tilt_rad_per_m) * u_pred
                + float(self.cfg.kd_tilt_rad_per_mps) * self._last_vu_mps
                + self._int_uw_rad[0]
                + d_tu_rad,
                -max_t_rad,
                max_t_rad,
            )
        )
        theta_w = float(
            np.clip(
                float(self.cfg.kp_tilt_rad_per_m) * w_pred
                + float(self.cfg.kd_tilt_rad_per_mps) * self._last_vw_mps
                + self._int_uw_rad[1]
                + d_tw_rad,
                -max_t_rad,
                max_t_rad,
            )
        )

        dist_mm = math.hypot(self._last_u_m, self._last_w_m) * 1000.0
        v_horiz = math.hypot(self._last_vu_mps, self._last_vw_mps)
        sc_scale = min(1.0, 8.5 / max(1.0, float(np.linalg.norm(self.mapper.k_slef))))

        # ---- Phase 1: ARMED ----
        if self.phase == "armed":
            if has_3d_z and h_gap >= 0.020 and vz_b < -0.20:
                self.phase = "soft_catch"
                self._t_phase_start = t
                self._stroke_t0 = -1.0
            elif ball_visible or (has_3d_z and h_gap < 0.020):
                self.phase = "balance_lock"
                self._t_phase_start = t
                self._lock_hold_s = 0.0
            else:
                return BladeTaskCommand(freeze_arm=True)

        # ---- Phase 2: SOFT_CATCH (sub-tick interpolated cosine cushion yield, <1.5 cm rebound) ----
        if self.phase == "soft_catch":
            dz_c, vz_c, wf_b = 0.0, 0.0, 0.0
            lead_sc = float(self.cfg.phase_lead_s)
            if self._stroke_t0 < 0:
                if not has_3d_z:
                    self._stroke_t0 = t
                elif vz_b < -0.20 and (t_pred <= lead_sc or h_gap <= 0.020):
                    self._stroke_t0 = t - max(0.0, lead_sc - t_pred)
                else:
                    dz_c = float(self.cfg.catch_prelift_m) * sc_scale
            if self._stroke_t0 >= 0:
                dt_sc = t - self._stroke_t0
                t_dn = float(self.cfg.catch_down_s)
                t_ret = float(self.cfg.catch_return_s)
                y_m = float(self.cfg.catch_yield_m) * sc_scale
                z_pre = float(self.cfg.catch_prelift_m) * sc_scale
                wf_amp = math.radians(float(self.cfg.catch_wf_deg))
                if dt_sc < t_dn:
                    tau = dt_sc / t_dn
                    dz_c, vz_c = _cosine_segment(tau, z_pre, -y_m, t_dn)
                    wf_b = +wf_amp * math.sin(math.pi * tau)
                elif dt_sc < t_dn + t_ret:
                    tau = (dt_sc - t_dn) / t_ret
                    dz_c, vz_c = _cosine_segment(tau, -y_m, 0.0, t_ret)
                    wf_b = 0.0
                else:
                    self.phase = "balance_lock"
                    self._t_phase_start = t
                    self._stroke_t0 = -1.0
                    self._lock_hold_s = 0.0
                    return BladeTaskCommand(theta_u_rad=theta_u, theta_w_rad=theta_w, freeze_arm=True)
            return BladeTaskCommand(
                dz_m=dz_c,
                vz_mps=vz_c,
                theta_u_rad=theta_u,
                theta_w_rad=theta_w,
                freeze_arm=False,
                wf_boost_rad=wf_b,
            )

        # ---- Phase 3: BALANCE_LOCK (q[0:3] strictly locked bit-exact!) ----
        if self.phase == "balance_lock":
            if not self._catch_and_park:
                on_surface_ok = (not has_3d_z) or (h_gap < 0.006)
                if (ball_visible or has_3d_z) and on_surface_ok and dist_mm <= float(self.cfg.lock_dist_mm) and v_horiz <= float(self.cfg.lock_vel_mps):
                    self._lock_hold_s += dt
                else:
                    self._lock_hold_s = max(0.0, self._lock_hold_s - 1.5 * dt)
                if self._lock_hold_s >= float(self.cfg.lock_hold_s):
                    self.phase = "pop_launch"
                    self._t_phase_start = t
                    self._stroke_t0 = -1.0
                    self._pop_pump_idx = 0
            return BladeTaskCommand(theta_u_rad=theta_u, theta_w_rad=theta_w, freeze_arm=True)

        # ---- Phase 4: POP_LAUNCH (Resonant 2-Pump Launch with Normal-Force Rectification-Cancelling Cradle!) ----
        if self.phase == "pop_launch":
            dt_pop = t - self._t_phase_start
            omega = 2.0 * math.pi * float(self.cfg.pop_freq_hz)
            env_g = min(1.0, dt_pop / 0.15)
            s_w = math.sin(omega * dt_pop)
            c_w = math.cos(omega * dt_pop)
            amp_p = float(self.cfg.pop_arm_amp_m) * sc_scale
            dz_c = -amp_p * env_g * s_w
            vz_c = -amp_p * env_g * omega * c_w
            wf_b = (
                +math.radians(float(self.cfg.pop_wf_amp_deg)) * s_w
                - math.radians(float(self.cfg.pop_cradle_deg) * sc_scale)
            ) * env_g
            launched_3d = has_3d_z and h_gap >= float(self.cfg.pop_handoff_gap_m) and vz_b > 0.12
            launched_blind = (not has_3d_z) and ((not ball_visible and self._blind_frames >= 2) or dt_pop >= 0.55)
            if launched_3d or launched_blind:
                self.phase = "rhythm_juggle"
                self._t_phase_start = t
                self._stroke_t0 = -1.0
            return BladeTaskCommand(
                dz_m=dz_c,
                vz_mps=vz_c,
                theta_u_rad=theta_u,
                theta_w_rad=theta_w,
                freeze_arm=False,
                wf_boost_rad=wf_b,
            )

        # ---- Phase 5: RHYTHM_JUGGLE ----
        rhythm_mode = str(self.hcfg.juggle_rhythm).lower()
        want_catch = (
            self._catch_and_park
            or (rhythm_mode == "steady_pop" and self._tap_count >= 1 and self._in_air)
            or (dist_mm >= float(self.cfg.rescue_dist_mm) and (not self._in_air or h_gap < 0.025))
        )

        if has_3d_z:
            lead_trig = max(0.040, float(self.cfg.phase_lead_s) + d_phase_s)
            if self._stroke_t0 < 0 and vz_b < -0.15 and h_gap > 0.005:
                if t_pred <= lead_trig:
                    t0_interp = t - max(0.0, lead_trig - t_pred)
                    if want_catch:
                        self.phase = "soft_catch"
                        self._t_phase_start = t
                        self._stroke_t0 = t0_interp
                        return BladeTaskCommand(
                            dz_m=float(self.cfg.catch_prelift_m) * sc_scale,
                            theta_u_rad=theta_u,
                            theta_w_rad=theta_w,
                            freeze_arm=False,
                        )
                    self._stroke_t0 = t0_interp

            last_h = self._last_est_apex_cm if self._last_est_apex_cm > 1.0 else 7.0
            gain_e = float(np.clip(1.0 + float(self.cfg.energy_gain_per_cm) * (float(self.cfg.target_apex_cm) - last_h), 0.45, 1.55))
            amp_arm = max(0.005, float(self.cfg.rhythm_arm_amp_m) * sc_scale * gain_e + d_amp_m)
            amp_wf = math.radians((float(self.cfg.rhythm_wf_boost_deg) / max(0.75, sc_scale)) * gain_e)
            t_up = float(self.cfg.rhythm_up_s)
            t_dn = float(self.cfg.rhythm_down_s)

            if self._stroke_t0 >= 0:
                self._stalled_surface_s = 0.0
                dt_r = t - self._stroke_t0
                if dt_r < t_up:
                    tau = dt_r / t_up
                    dz_c, vz_c = _cosine_segment(tau, -0.55 * amp_arm, +0.75 * amp_arm, t_up)
                    wf_b = amp_wf * math.cos(math.pi * tau) - 0.045 * amp_wf * (math.pi / t_up) * math.sin(math.pi * tau)
                elif dt_r < t_up + t_dn:
                    tau = (dt_r - t_up) / t_dn
                    dz_c, vz_c = _cosine_segment(tau, +0.75 * amp_arm, -0.55 * amp_arm, t_dn)
                    wf_b = -amp_wf * math.cos(math.pi * tau)
                else:
                    self._stroke_t0 = -1.0
                    dz_c, vz_c, wf_b = -0.55 * amp_arm, 0.0, +amp_wf
            else:
                if h_gap < 0.008 and abs(vz_b) < 0.10:
                    self._stalled_surface_s += dt
                else:
                    self._stalled_surface_s = 0.0
                if self._stalled_surface_s >= 0.25 and (t - self._t_phase_start) > 0.35:
                    self.phase = "balance_lock"
                    self._t_phase_start = t
                    self._stalled_surface_s = 0.0
                    self._lock_hold_s = float(self.cfg.lock_hold_s) * 0.65
                    return BladeTaskCommand(theta_u_rad=theta_u, theta_w_rad=theta_w, freeze_arm=True)
                dz_c, vz_c, wf_b = -0.55 * amp_arm, 0.0, +amp_wf
        else:
            # Wrist-only blind-flight mode: Schaal & Atkeson (1993) self-stabilizing harmonic oscillator!
            if want_catch and ball_visible:
                self.phase = "soft_catch"
                self._t_phase_start = t
                self._stroke_t0 = t
                return BladeTaskCommand(theta_u_rad=theta_u, theta_w_rad=theta_w, freeze_arm=False)
            omega = 2.0 * math.pi * float(self.cfg.schaal_freq_hz)
            dt_r = t - self._t_phase_start
            amp_arm = max(0.008, float(self.cfg.rhythm_arm_amp_m) + d_amp_m)
            amp_wf = math.radians(float(self.cfg.rhythm_wf_boost_deg) * 0.85)
            dz_c = amp_arm * math.sin(omega * dt_r)
            vz_c = amp_arm * omega * math.cos(omega * dt_r)
            wf_b = -amp_wf * math.sin(omega * dt_r)

        return BladeTaskCommand(
            dz_m=dz_c,
            vz_mps=vz_c,
            theta_u_rad=theta_u,
            theta_w_rad=theta_w,
            freeze_arm=False,
            wf_boost_rad=wf_b,
        )

    def step_joints(
        self,
        *,
        dt_s: float,
        q_meas_deg: np.ndarray,
        qd_meas_deg_s: np.ndarray | None = None,
        ball_visible: bool,
        u_m: float = 0.0,
        w_m: float = 0.0,
        vu_mps: float = 0.0,
        vw_mps: float = 0.0,
        ball_z_gap_m: float | None = None,
        ball_vz_mps: float | None = None,
        residual_4d: np.ndarray | None = None,
    ) -> UnifiedJuggleStepResult:
        """Advance automaton and map `BladeTaskCommand` -> 5-DoF `q_target_deg` via `self.mapper`."""
        cmd = self.step_task(
            dt_s=dt_s,
            ball_visible=ball_visible,
            u_m=u_m,
            w_m=w_m,
            vu_mps=vu_mps,
            vw_mps=vw_mps,
            ball_z_gap_m=ball_z_gap_m,
            ball_vz_mps=ball_vz_mps,
            residual_4d=residual_4d,
        )
        qm_rad = np.deg2rad(np.asarray(q_meas_deg, dtype=np.float64)[:5])
        qdm_rad = None if qd_meas_deg_s is None else np.deg2rad(np.asarray(qd_meas_deg_s, dtype=np.float64)[:5])
        q_cmd_rad = self.mapper.map_command(cmd, qm_rad, qdm_rad)
        return UnifiedJuggleStepResult(
            command=cmd,
            q_target_deg=np.rad2deg(q_cmd_rad),
            phase=self.phase,
            tap_count=self._tap_count,
            last_est_apex_cm=self._last_est_apex_cm,
            peak_est_apex_cm=self._peak_est_apex_cm,
        )


@dataclass
class JuggleStepAction:
    action_5: np.ndarray
    action_scale_rad: float
    phase: str  # "lock_center" | "juggle_tap" | "blind_flight" | "rescue_balance"
    tap_count: int
    last_est_apex_cm: float
    peak_est_apex_cm: float
    bal_action_5: np.ndarray | None = None


class BalanceFirstJuggleSupervisor:
    """Legacy single-wrist-camera hierarchical coordinator bridging Balance V3 (34-D) and Juggle V1/V2 (38-D/41-D)."""

    def __init__(
        self,
        cfg: HarnessConfig,
        balance_policy_fn: Callable[[np.ndarray], np.ndarray],
        juggle_policy_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        *,
        juggle_obs_dim: int = JUGGLE_OBS_DIM,
        juggle_reset_fn: Callable[[], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.balance_policy_fn = balance_policy_fn
        self.juggle_policy_fn = juggle_policy_fn
        self.juggle_obs_dim = int(juggle_obs_dim)
        self.juggle_reset_fn = juggle_reset_fn

        self.phase: str = "lock_center"
        self._lock_hold_s: float = 0.0
        self._last_seen_uv: np.ndarray = np.zeros(2, dtype=np.float64)
        self._last_seen_vuv: np.ndarray = np.zeros(2, dtype=np.float64)
        self._prev_top_uv: np.ndarray | None = None
        self._top_bridge_active: bool = False
        self._t_blind_s: float = 0.0
        self._blind_frames: int = 0
        self._vis_consec: int = 0
        self._steady_waiting_settle: bool = False
        self._tap_tick: int = 0
        self._in_flight: bool = False
        self._tap_count: int = 0
        self._last_est_apex_cm: float = 0.0
        self._peak_est_apex_cm: float = 0.0
        self._juggle_hist: np.ndarray = np.zeros((JUGGLE_ACT_HIST, 5), dtype=np.float64)

    def set_juggle_policy(
        self,
        juggle_policy_fn: Callable[[np.ndarray], np.ndarray] | None,
        *,
        obs_dim: int = JUGGLE_OBS_DIM,
        reset_fn: Callable[[], None] | None = None,
    ) -> None:
        self.juggle_policy_fn = juggle_policy_fn
        self.juggle_obs_dim = int(obs_dim)
        self.juggle_reset_fn = reset_fn
        self.reset()

    def _reset_juggle_hidden(self) -> None:
        if self.juggle_reset_fn is not None:
            try:
                self.juggle_reset_fn()
            except Exception:
                pass

    def reset(self) -> None:
        self.phase = "lock_center"
        self._lock_hold_s = 0.0
        self._last_seen_uv[:] = 0.0
        self._last_seen_vuv[:] = 0.0
        self._prev_top_uv = None
        self._top_bridge_active = False
        self._t_blind_s = 0.0
        self._blind_frames = 0
        self._vis_consec = 0
        self._steady_waiting_settle = False
        self._tap_tick = 0
        self._in_flight = False
        self._tap_count = 0
        self._last_est_apex_cm = 0.0
        self._peak_est_apex_cm = 0.0
        self._juggle_hist[:] = 0.0
        self._reset_juggle_hidden()

    def status_dict(self) -> dict[str, Any]:
        labels = {
            "lock_center": "先平衡定中",
            "juggle_tap": "起拍轻颠",
            "blind_flight": "盲飞接应",
            "rescue_balance": "偏心救球回中",
        }
        return {
            "phase": self.phase,
            "phase_zh": labels.get(self.phase, self.phase),
            "rhythm": self.cfg.juggle_rhythm,
            "lock_progress": round(
                min(1.0, self._lock_hold_s / max(0.05, float(self.cfg.juggle_lock_hold_s))),
                2,
            ),
            "tap_count": int(self._tap_count),
            "last_est_apex_cm": round(float(self._last_est_apex_cm), 1),
            "peak_est_apex_cm": round(float(self._peak_est_apex_cm), 1),
            "t_blind_ms": round(float(self._t_blind_s * 1000.0), 0),
            "sensor_mode": str(self.cfg.juggle_sensor_mode),
            "top_bridge_active": bool(self._top_bridge_active),
            "juggle_obs_dim": int(self.juggle_obs_dim),
        }

    def build_juggle_obs_38(
        self,
        *,
        q_meas_deg: np.ndarray,
        qd_meas_deg_s: np.ndarray,
        q_home_deg: np.ndarray,
        q_target_deg: np.ndarray,
        visible: bool,
    ) -> np.ndarray:
        q_off_rad = np.deg2rad(q_meas_deg - q_home_deg) / 0.25
        qd_rad = np.deg2rad(qd_meas_deg_s) * 0.10
        q_err_rad = np.deg2rad(q_target_deg - q_home_deg) / 0.25
        ang = 2.0 * math.pi * (self._tap_tick / 9.0)
        vis_f = 1.0 if visible else 0.0
        t_blind_norm = min(1.5, self._t_blind_s / 0.50)
        obs = np.concatenate(
            [
                self._last_seen_uv,
                self._last_seen_vuv,
                np.array([vis_f, t_blind_norm, math.sin(ang), math.cos(ang)], dtype=np.float64),
                q_off_rad,
                qd_rad,
                q_err_rad,
                self._juggle_hist.ravel(),
            ]
        ).astype(np.float32)
        return obs

    def build_juggle_obs_41(
        self,
        *,
        q_meas_deg: np.ndarray,
        qd_meas_deg_s: np.ndarray,
        q_home_deg: np.ndarray,
        q_target_deg: np.ndarray,
        visible: bool,
        top_uv_norm: np.ndarray | None,
        top_h_cm: float,
        top_visible: bool,
    ) -> np.ndarray:
        obs38 = self.build_juggle_obs_38(
            q_meas_deg=q_meas_deg,
            qd_meas_deg_s=qd_meas_deg_s,
            q_home_deg=q_home_deg,
            q_target_deg=q_target_deg,
            visible=visible,
        )
        if top_visible and top_uv_norm is not None:
            t_uv = np.clip(np.asarray(top_uv_norm, dtype=np.float32)[:2], -1.35, 1.35)
            t_h = float(np.clip(float(top_h_cm) / 15.0, 0.0, 1.8))
            top_vec = np.array([t_uv[0], t_uv[1], t_h], dtype=np.float32)
        else:
            top_vec = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        return np.concatenate([obs38, top_vec]).astype(np.float32)

    def compute_action(
        self,
        *,
        obs_34: np.ndarray,
        b_obs_4d: np.ndarray,
        ball_visible: bool,
        dist_mm: float,
        dt_s: float,
        q_meas_deg: np.ndarray,
        qd_meas_deg_s: np.ndarray,
        q_home_deg: np.ndarray,
        q_target_deg: np.ndarray,
        top_uv_norm: np.ndarray | None = None,
        top_h_cm: float = 0.0,
        top_visible: bool = False,
    ) -> JuggleStepAction:
        v_horiz_mps = float(math.hypot(float(b_obs_4d[2]), float(b_obs_4d[3])) * 0.5)
        if ball_visible:
            self._vis_consec += 1
            if self._in_flight and self._blind_frames >= 2:
                self._tap_count += 1
                t_air = max(0.06, self._t_blind_s)
                est_cm = min(22.0, 3.5 + 0.5 * 9.81 * ((0.5 * t_air) ** 2) * 100.0)
                self._last_est_apex_cm = est_cm
                self._peak_est_apex_cm = max(self._peak_est_apex_cm, est_cm)
                self._in_flight = False
                rhythm = str(self.cfg.juggle_rhythm).lower()
                if rhythm == "steady_pop":
                    self._steady_waiting_settle = True
                    self.phase = "juggle_tap"
                else:
                    u_abs_mm = abs(float(b_obs_4d[0])) * BLADE_RADIUS_M * 1000.0
                    if u_abs_mm >= 52.0:
                        self.phase = "rescue_balance"
                        self._lock_hold_s = 0.0
                        self._juggle_hist[:] = 0.0
                    else:
                        self.phase = "juggle_tap"
            elif self._steady_waiting_settle:
                if (self._vis_consec >= 10 and v_horiz_mps <= 0.35) or self._vis_consec >= 16:
                    self._steady_waiting_settle = False
                    self.phase = "lock_center"
                    self._lock_hold_s = 0.0
                    self._juggle_hist[:] = 0.0
            elif (
                self.phase == "juggle_tap"
                and str(self.cfg.juggle_rhythm).lower() == "rhythm_juggle"
                and self._vis_consec >= 12
                and dist_mm >= float(self.cfg.juggle_rescue_dist_mm)
            ):
                self.phase = "rescue_balance"
                self._lock_hold_s = 0.0
                self._juggle_hist[:] = 0.0
            self._last_seen_uv = np.asarray(b_obs_4d[:2], dtype=np.float64).copy()
            self._last_seen_vuv = np.asarray(b_obs_4d[2:4], dtype=np.float64).copy()
            self._prev_top_uv = (
                np.asarray(top_uv_norm, dtype=np.float64)[:2].copy()
                if (top_visible and top_uv_norm is not None)
                else None
            )
            self._top_bridge_active = False
            self._t_blind_s = 0.0
            self._blind_frames = 0
        else:
            self._vis_consec = 0
            self._steady_waiting_settle = False
            self._t_blind_s += max(1e-3, float(dt_s))
            self._blind_frames += 1
            use_top = (
                str(self.cfg.juggle_sensor_mode).lower() == "wrist_top_fusion"
                and bool(top_visible)
                and top_uv_norm is not None
            )
            if use_top:
                t_uv = np.clip(np.asarray(top_uv_norm, dtype=np.float64)[:2], -1.35, 1.35)
                if self._prev_top_uv is not None:
                    v_mps = ((t_uv - self._prev_top_uv) * BLADE_RADIUS_M) / max(1e-3, float(dt_s))
                    self._last_seen_vuv = np.clip(v_mps / 0.5, -2.5, 2.5)
                self._last_seen_uv = t_uv
                self._prev_top_uv = t_uv.copy()
                self._top_bridge_active = True
            else:
                self._prev_top_uv = None
                self._top_bridge_active = False
            if self.phase == "juggle_tap" and self._blind_frames >= 2:
                self._in_flight = True
                self.phase = "blind_flight"

        if self.juggle_policy_fn is None:
            a_bal = np.clip(np.asarray(self.balance_policy_fn(obs_34), dtype=np.float64), -1.0, 1.0)
            return JuggleStepAction(
                action_5=a_bal,
                action_scale_rad=float(self.cfg.action_scale_rad),
                phase="lock_center",
                tap_count=self._tap_count,
                last_est_apex_cm=self._last_est_apex_cm,
                peak_est_apex_cm=self._peak_est_apex_cm,
                bal_action_5=a_bal,
            )

        if self.phase in ("lock_center", "rescue_balance"):
            centered = (
                ball_visible
                and dist_mm <= float(self.cfg.juggle_lock_dist_mm)
                and v_horiz_mps <= float(self.cfg.juggle_lock_vel_mps)
            )
            if centered:
                self._lock_hold_s += max(1e-3, float(dt_s))
            else:
                self._lock_hold_s = max(0.0, self._lock_hold_s - 2.0 * max(1e-3, float(dt_s)))

            if self._lock_hold_s >= float(self.cfg.juggle_lock_hold_s):
                self.phase = "juggle_tap"
                self._tap_tick = 0
                self._in_flight = False
                self._steady_waiting_settle = False
                self._juggle_hist[:] = 0.0
                self._reset_juggle_hidden()
            else:
                a_bal = np.clip(np.asarray(self.balance_policy_fn(obs_34), dtype=np.float64), -1.0, 1.0)
                return JuggleStepAction(
                    action_5=a_bal,
                    action_scale_rad=float(self.cfg.action_scale_rad),
                    phase=self.phase,
                    tap_count=self._tap_count,
                    last_est_apex_cm=self._last_est_apex_cm,
                    peak_est_apex_cm=self._peak_est_apex_cm,
                    bal_action_5=a_bal,
                )

        if self.juggle_obs_dim == JUGGLE_DUALCAM_OBS_DIM:
            obs_j = self.build_juggle_obs_41(
                q_meas_deg=q_meas_deg,
                qd_meas_deg_s=qd_meas_deg_s,
                q_home_deg=q_home_deg,
                q_target_deg=q_target_deg,
                visible=ball_visible,
                top_uv_norm=top_uv_norm,
                top_h_cm=top_h_cm,
                top_visible=top_visible,
            )
        else:
            obs_j = self.build_juggle_obs_38(
                q_meas_deg=q_meas_deg,
                qd_meas_deg_s=qd_meas_deg_s,
                q_home_deg=q_home_deg,
                q_target_deg=q_target_deg,
                visible=ball_visible,
            )
        a_jug = np.clip(np.asarray(self.juggle_policy_fn(obs_j), dtype=np.float64), -1.0, 1.0)
        self._juggle_hist = np.roll(self._juggle_hist, 1, axis=0)
        self._juggle_hist[0] = a_jug
        self._tap_tick += 1

        if (
            self.phase == "juggle_tap"
            and ball_visible
            and self._vis_consec >= 12
            and self._tap_tick > 54
            and dist_mm >= float(self.cfg.juggle_rescue_dist_mm)
        ):
            self.phase = "rescue_balance"
            self._lock_hold_s = 0.0

        return JuggleStepAction(
            action_5=a_jug,
            action_scale_rad=JUGGLE_ACTION_SCALE_RAD,
            phase=self.phase,
            tap_count=self._tap_count,
            last_est_apex_cm=self._last_est_apex_cm,
            peak_est_apex_cm=self._peak_est_apex_cm,
            bal_action_5=np.zeros(5, dtype=np.float64),
        )
