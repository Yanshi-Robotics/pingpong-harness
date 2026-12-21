#!/usr/bin/env python3
"""Headless Google Colab CLI + tmux unified orchestrator for pingpong-harness v0.7.0 multi-policy suite.

Reuses the verified 33-D Oracle Juggle Teacher (`oracle_teacher_seed0/best.pt`) and V3 Quiet-5V Balance
(`weights_v3/controller_v2.pt`) included in the payload to train 6 complementary real-robot policies:
  1. Juggle V2 · GRU 38-D       (`controller_juggle_v2_gru.pt`)         — 16-round full-episode BPTT DAgger
  2. Juggle V2 · TCN 38-D       (`controller_juggle_v2_tcn.pt`)         — 16-round causal 16-frame DAgger
  3. Juggle V2 · Dual-Cam 41-D  (`controller_juggle_v2_dualcam.pt`)     — 12-round 41-D DAgger + 700-iter PPO Polish
  4. Juggle V2 · Dual-Cam GRU   (`controller_juggle_v2_dualcam_gru.pt`) — 14-round full-episode BPTT 41-D DAgger
  5. Balance V4 · Wide-Grasp    (`controller_balance_v4_widegrasp.pt`)  — 900-iter PPO (16-48 deg grasp + high-margin + bouncy catch)
  6. Balance V4 · High-Margin   (`controller_balance_v4_highmargin.pt`) — 900-iter PPO (heavy latency 0..4 + 16-50 deg grasp DR)

Then runs closed-loop VisionNet V3 multi-policy benchmarks (4-panel JPGs + MP4 + wide-grasp matrix),
uploads everything to HuggingFace Hub under `v070_multi_policy/`, and packages `/content/work/v070_bundle.tar.gz`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import select
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path

WORK_ROOT = Path("/content/work")
REPO_DIR = WORK_ROOT / "repo"
OUT_ROOT = WORK_ROOT / "outputs_v070_20261211"
STATE_DIR = WORK_ROOT / "state_v070"
STATUS_PATH = STATE_DIR / "stage_status.json"
DONE_PATH = STATE_DIR / "v070_done.json"

DEFAULT_HF_REPO = "yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203"
HF_STAGE_PREFIX = "v070_multi_policy"
WATCHDOG_TIMEOUT_S = 2400


def run_cmd(
    cmd: list[str],
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout_s: int = WATCHDOG_TIMEOUT_S,
) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    last_out = time.time()
    while True:
        rlist, _, _ = select.select([proc.stdout], [], [], 30.0)
        if rlist:
            line = proc.stdout.readline()
            if line:
                print(line, end="", flush=True)
                last_out = time.time()
            elif proc.poll() is not None:
                break
        else:
            if proc.poll() is not None:
                break
            silent = time.time() - last_out
            if silent > timeout_s:
                proc.kill()
                raise TimeoutError(f"Watchdog killed stalled process after {silent:.0f}s: {' '.join(cmd)}")
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def load_status() -> dict:
    if STATUS_PATH.exists():
        return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    return {"completed": [], "metrics": {}, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def save_status(status: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    status["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    tmp = STATUS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    tmp.replace(STATUS_PATH)


def upload_stage_hf(stage_name: str, local_dir: Path, hf_repo: str) -> bool:
    if not hf_repo or not local_dir.exists():
        return False
    try:
        from huggingface_hub import HfApi

        HfApi().upload_folder(
            folder_path=str(local_dir),
            path_in_repo=f"{HF_STAGE_PREFIX}/{stage_name}",
            repo_id=hf_repo,
            repo_type="model",
            allow_patterns=["*.pt", "*.json", "*.csv", "*.jpg", "*.png", "*.mp4", "*.md"],
            commit_message=f"Upload v0.7.0 multi-policy stage: {stage_name}",
        )
        print(f"[HF HUB] Uploaded {HF_STAGE_PREFIX}/{stage_name} -> https://huggingface.co/{hf_repo}", flush=True)
        return True
    except Exception as exc:
        print(f"[HF HUB WARN] Upload failed for {stage_name}: {exc}", flush=True)
        return False


class PeriodicHFSync:
    def __init__(self, stage_name: str, local_dir: Path, hf_repo: str, interval_s: int = 300):
        self.stage_name = stage_name
        self.local_dir = local_dir
        self.hf_repo = hf_repo
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            if (self.local_dir / "last.pt").exists() or (self.local_dir / "student_dagger.pt").exists():
                upload_stage_hf(self.stage_name, self.local_dir, self.hf_repo)

    def __enter__(self):
        if self.hf_repo:
            self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)


def probe_gl(base_env: dict[str, str]) -> str:
    nv_egl = Path("/usr/lib64-nvidia/libEGL_nvidia.so.0")
    icd_path = Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if nv_egl.exists():
        try:
            icd_path.parent.mkdir(parents=True, exist_ok=True)
            if not icd_path.exists():
                icd_path.write_text(
                    '{"file_format_version":"1.0.0","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0"}}\n',
                    encoding="utf-8",
                )
            base_env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(icd_path)
            base_env["LD_LIBRARY_PATH"] = f"/usr/lib64-nvidia:{base_env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        except Exception:
            pass
    gl_probe_code = (
        "import mujoco; "
        "xml = '<mujoco><worldbody><geom type=\"sphere\" size=\"0.1\"/></worldbody></mujoco>'; "
        "m = mujoco.MjModel.from_xml_string(xml); d = mujoco.MjData(m); "
        "r = mujoco.Renderer(m, 64, 64); r.update_scene(d); _ = r.render()"
    )
    for cand in ("egl", "osmesa"):
        rc = subprocess.run([sys.executable, "-c", gl_probe_code], env=dict(base_env, MUJOCO_GL=cand), capture_output=True, text=True)
        if rc.returncode == 0:
            return cand
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "libegl1", "libosmesa6"], check=False)
    for cand in ("egl", "osmesa"):
        rc = subprocess.run([sys.executable, "-c", gl_probe_code], env=dict(base_env, MUJOCO_GL=cand), capture_output=True, text=True)
        if rc.returncode == 0:
            return cand
    raise RuntimeError("Neither MUJOCO_GL=egl nor osmesa succeeded!")


def choose_parallelism(cpu_count: int) -> tuple[int, int]:
    # Always reserve >= 2 vCPUs for OS + Jupyter kernel heartbeats so Colab CLI never starves!
    if cpu_count >= 24:
        return 20, 2
    if cpu_count >= 12:
        return 10, 4
    if cpu_count >= 8:
        return 6, 6
    return max(2, cpu_count - 1), max(2, 32 // max(2, cpu_count - 1))


def _eval_wide_grasp_balance_matrix(
    repo_dir: Path,
    weights_dir: Path,
    v3_bal_ckpt: Path,
    v3_vis_ckpt: Path,
    out_json: Path,
    episodes_per_angle: int = 30,
    vision_device: str = "cuda",
) -> dict:
    """Closed-loop VisionNet V3 wide-grasp benchmark (24/34/42/48 deg) comparing V3 Quiet vs Balance V4."""
    sys.path.insert(0, str(repo_dir))
    import numpy as np
    from rl_v2.env_cn2 import BLADE_RADIUS_M, CN2DirectGraspEnv, FdVelV2
    from rl_v2.ppo_v2 import controller_action_v2, load_controller_v2
    from rl_v2.vision_net_v3 import VisionNetV3Runner, load_vision_net_v3

    v3_model, v3_ck = load_vision_net_v3(v3_vis_ckpt, device=vision_device)
    cnn = VisionNetV3Runner(
        v3_model,
        ball_thresh=float(v3_ck.get("ball_thresh", 0.85)),
        blade_thresh=float(v3_ck.get("blade_thresh", 0.50)),
        device=vision_device,
    )
    policies = [
        ("v3_quiet", v3_bal_ckpt),
        ("v4_wide_grasp", weights_dir / "controller_balance_v4_widegrasp.pt"),
        ("v4_high_margin", weights_dir / "controller_balance_v4_highmargin.pt"),
    ]
    angles_rel = [0.0, 10.0, 18.0, 24.0]  # relative to nominal 24.17 deg -> 24.2, 34.2, 42.2, 48.2 deg
    report: dict[str, dict] = {}
    for pname, ppath in policies:
        if not ppath.is_file():
            continue
        ctrl = load_controller_v2(ppath)
        report[pname] = {}
        for rel_deg in angles_rel:
            abs_deg = round(24.17 + rel_deg, 1)
            env = CN2DirectGraspEnv(
                obs_mode="image",
                image_hw=(240, 320),
                max_steps=300,
                domain_rand=True,
                dr_scale=0.8,
                min_latency=0,
                max_latency=2,
                drop_prob=0.5,
                drop_max_height_m=0.06,
                fixed_grasp_pitch_deg=rel_deg,
                mix_high_margin_ready=True,
                eval_bg_preset="real_workbench",
                light_model=False,
                seed=850_000 + int(rel_deg * 100),
            )
            succs, elbs, lens = [], [], []
            try:
                for i in range(episodes_per_angle):
                    obs, _ = env.reset(seed=850_000 + int(rel_deg * 100) + i)
                    fd = FdVelV2(blade_radius=BLADE_RADIUS_M, dt=1.0 / 30.0)
                    cnn.reset()
                    hist = np.zeros((4, 5), dtype=np.float64)
                    for t in range(300):
                        pred = cnn.predict(obs["image"], is_bgr=False)
                        b_obs = fd.update(np.asarray(pred.uv_norm, dtype=np.float64), visible=bool(pred.ball_found))
                        q_off = (env.d.qpos[env.q_adr] - env.ep_home_q) / 0.2
                        qd = env.d.qvel[env.v_adr] * 0.1
                        obs34 = np.concatenate([b_obs, q_off, qd, hist.ravel()]).astype(np.float32)
                        a = controller_action_v2(ctrl, obs34)
                        hist = np.roll(hist, 1, axis=0)
                        hist[0] = a
                        obs, _, te, tr, info = env.step(a)
                        if te or tr:
                            succs.append(float(info["is_success"]))
                            elbs.append(float(info["elbow_sat_ratio"] * 100.0))
                            lens.append(t + 1)
                            break
            finally:
                env.close()
            key = f"grasp_{abs_deg:.0f}deg"
            report[pname][key] = {
                "grasp_pitch_deg": abs_deg,
                "success_pct": round(100.0 * float(np.mean(succs)), 1),
                "mean_len": round(float(np.mean(lens)), 1),
                "elbow_sat_pct": round(float(np.mean(elbs)), 2),
            }
            print(f"[WIDE-GRASP BAL] {pname:15s} {key}: succ={report[pname][key]['success_pct']:5.1f}% len={report[pname][key]['mean_len']:5.1f} sat={report[pname][key]['elbow_sat_pct']:4.2f}%", flush=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


PRESET_CATALOG: dict[str, str] = {
    "v070_multi_policy": "Full v0.7.0 multi-policy pipeline (Stages 1-7: Juggle V2 + Balance V4)",
    "v5_smooth_sim2real": "V5 Smooth Sim2Real Balance PPO (split vis_delay 1-3 + act_delay 1-3 + action LPF + EMA qd + backlash DR + 2-DoF pure/residual + CAPS)",
    "v6_operational_residual": "V6 Operational-Space 2-DoF Residual PPO (20-D EKF obs + 32-D privileged GT critic + MLP/128-D GRU + locked latency + 5V Back-EMF + frustum clip + Zone-Gated CAPS + 6-Gate FSM selector)",
}


def export_verified_best_checkpoint(
    best_pt: Path,
    dst_pt: Path,
    *,
    require_6gate: bool = False,
) -> Path:
    """Strictly export ONLY a verified `best.pt` into release weights (`last.pt` export is permanently banned!)."""
    import torch

    src = Path(best_pt)
    if src.name == "last.pt":
        raise ValueError(f"Release policy gate violation: exporting unverified 'last.pt' ({src}) is permanently forbidden!")
    if not src.is_file():
        raise FileNotFoundError(
            f"Missing verified best checkpoint {src}; refusing to fall back to last.pt for release export!"
        )
    if require_6gate:
        ck = torch.load(src, map_location="cpu", weights_only=True)
        rep = ck.get("six_gate_report")
        if not (isinstance(rep, dict) and rep.get("passed_all_6_gates") is True):
            raise RuntimeError(f"Checkpoint {src} did not pass all 6 BalanceHarnessFSM gates: {rep}")
    dst_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst_pt)
    return dst_pt


def build_v6_operational_residual_config(
    *,
    v6_arch: str = "gru_v6",
    iters: int = 1200,
    steps_per_env: int = 128,
    bptt_len: int = 16,
    lr: float = 2.0e-4,
    seed: int = 606,
    hf_repo: str = DEFAULT_HF_REPO,
) -> dict:
    """Return the V6 Operational-Space 2-DoF Residual PPO + Privileged Critic + 6-Gate config (SOP v1.2.0)."""
    arch = str(v6_arch).strip().lower()
    if arch not in ("mlp_v6", "gru_v6"):
        raise ValueError(f"Unsupported --v6-arch '{v6_arch}'; expected 'mlp_v6' or 'gru_v6'.")
    ckpt_name = f"controller_balance_v6_{arch}.pt"
    deploy_contract = {
        "schema_version": 2,
        "control_space": "wrist_2dof_residual",
        "act_dim": 2,
        "obs_dim": 20,
        "action_lpf_alpha": 0.50,
        "qd_ema_alpha": 0.30,
        "residual_max_deg": 4.0,
        "wrist_tilt_max_deg": 17.0,
        "expected_servo_kp": 32,
        "expected_servo_kd": 32,
        "vis_lag_steps": 2,
        "act_delay_steps": 3,
        "nominal_fps": 30.0,
    }
    env_kwargs = {
        "obs_mode": "controller",
        "max_steps": 300,
        "domain_rand": True,
        "dr_scale": 0.70,
        "control_space": "wrist_2dof_residual",
        "residual_max_deg": 4.0,
        "residual_gain": 1.0,
        "min_latency": 2,
        "max_latency": 4,
        "vis_delay_range": [1, 3],
        "lock_latency_dr": True,
        "async_vis_hz_range": [12.0, 30.0],
        "wrist_frustum_clip": True,
        "uncalibrated_tilt_deg_range": [-6.5, 6.5],
        "back_emf_omega_nl_rad_s": 4.4,
        "blade_scale_dr_range": [0.88, 1.28],
        "action_lpf_alpha": 0.50,
        "qd_ema_alpha": 0.30,
        "backlash_deg_range": [0.3, 0.8],
        "ball_noise": 1.0,
        "drop_prob": 0.25,
        "drop_min_height_m": 0.008,
        "drop_max_height_m": 0.060,
        "v3_edge_sim2real": True,
        "v3_quiet_5v": True,
        "grasp_pitch_range_deg": [-8.0, 24.0],
        "grasp_roll_range_deg": [-10.0, 10.0],
        "mix_high_margin_ready": True,
        "ready_pose_rand_deg": 10.0,
        "home_penalty": 0.04,
        "home_deadzone_deg": 10.0,
        "light_model": True,
    }
    ppo_kwargs = {
        "arch": arch,
        "iters": int(iters),
        "steps_per_env": int(steps_per_env),
        "bptt_len": int(bptt_len),
        "lr": float(lr),
        "gamma": 0.99,
        "lam": 0.95,
        "reward_scale": 0.1,
        "ent_coef": 0.0,
        "caps_lambda_t": 1.2,
        "caps_lambda_s": 2.0,
        "caps_spatial_std": 0.02,
        "calm_zone_gated": True,
        "require_6gate": True,
        "dr_start": 0.70,
        "dr_max": 1.0,
        "curriculum_steps": 1_500_000,
        "val_every": 150,
        "val_episodes": 24,
        "seed": int(seed),
    }
    # SOP v1.2.0 neutral headless google-colab-cli lifecycle (zero private local paths!)
    colab_sop_v120_commands = {
        "provision": "colab new --gpu l4 --high-ram",
        "upload_repo": "colab copy ./ /content/work/repo",
        "launch_tmux": (
            f"colab ssh -- \"tmux new-session -d -s v6_rl "
            f"'cd /content/work/repo && python3 -m rl_v2.colab_v070_runner "
            f"--preset v6_operational_residual --v6-arch {arch} --v6-iters {int(iters)} --hf-repo {hf_repo}'\""
        ),
        "teardown": "colab stop",
    }
    return {
        "preset": "v6_operational_residual",
        "v6_arch": arch,
        "output_ckpt": ckpt_name,
        "hf_repo": hf_repo,
        "deploy_contract": deploy_contract,
        "env_kwargs": env_kwargs,
        "ppo_kwargs": ppo_kwargs,
        "colab_sop_v120_commands": colab_sop_v120_commands,
        "headless_colab_cmd": colab_sop_v120_commands["launch_tmux"],
    }


def build_v5_smooth_sim2real_config(
    *,
    v5_mode: str = "residual_2dof",
    iters: int = 1200,
    steps_per_env: int = 128,
    lr: float = 2.0e-4,
    seed: int = 505,
    hf_repo: str = DEFAULT_HF_REPO,
) -> dict:
    """Return the exact V5 Smooth Sim2Real PPO training & env preset config (no GPU touched)."""
    mode = str(v5_mode).strip().lower()
    if mode not in ("pure_2dof", "residual_2dof"):
        raise ValueError(f"Unsupported --v5-mode '{v5_mode}'; expected 'pure_2dof' or 'residual_2dof'.")
    residual_scale = 0.05 if mode == "residual_2dof" else 0.0  # +-0.05 rad (~+-2.86 deg) residual over +-10 deg PD base
    ckpt_name = f"controller_balance_v5_{mode}.pt"
    env_kwargs = {
        "obs_mode": "controller",
        "max_steps": 300,
        "domain_rand": True,
        "dr_scale": 0.70,
        "min_latency": 1,
        "max_latency": 3,
        "vis_delay_range": (1, 3),
        "action_lpf_alpha": 0.45,
        "qd_ema_alpha": 0.30,
        "backlash_deg_range": (0.2, 0.7),
        "wrist_2dof_mode": True,
        "residual_pd_scale": residual_scale,
        "wrist_tilt_max_deg": 10.0,
        "act_hist": 4,
        "ball_noise": 1.0,
        "drop_prob": 0.15,
        "drop_min_height_m": 0.008,
        "drop_max_height_m": 0.030,
        "v3_edge_sim2real": True,
        "v3_quiet_5v": True,
        "grasp_pitch_range_deg": (-8.0, 24.0),
        "grasp_roll_range_deg": (-10.0, 10.0),
        "mix_high_margin_ready": True,
        "ready_pose_rand_deg": 10.0,
        "home_penalty": 0.04,
        "home_deadzone_deg": 10.0,
        "light_model": True,
    }
    ppo_kwargs = {
        "iters": int(iters),
        "steps_per_env": int(steps_per_env),
        "lr": float(lr),
        "gamma": 0.99,
        "lam": 0.95,
        "reward_scale": 0.1,
        "ent_coef": 0.0,
        "caps_lambda_t": 1.0,
        "caps_lambda_s": 2.0,
        "caps_spatial_std": 0.02,
        "dr_start": 0.70,
        "dr_max": 1.0,
        "curriculum_steps": 1_500_000,
        "seed": int(seed),
    }
    colab_cmd = (
        f"colab exec -- "
        f"python3 -m rl_v2.colab_v070_runner --preset v5_smooth_sim2real --v5-mode {mode} "
        f"--v5-iters {int(iters)} --hf-repo {hf_repo}"
    )
    return {
        "preset": "v5_smooth_sim2real",
        "v5_mode": mode,
        "output_ckpt": ckpt_name,
        "hf_repo": hf_repo,
        "env_kwargs": env_kwargs,
        "ppo_kwargs": ppo_kwargs,
        "headless_colab_cmd": colab_cmd,
    }


def run_v5_smooth_sim2real_training(
    cfg: dict,
    *,
    repo_dir: Path,
    out_dir: Path,
    weights_dir: Path,
    workers: int,
    envs_per_worker: int,
) -> dict:
    """Execute V5 Smooth Sim2Real PPO + CAPS training (called only on authorized Colab GPU runs)."""
    sys.path.insert(0, str(repo_dir))
    import numpy as np
    import torch
    from rl_v2.ppo_v2 import ActorCriticV2, compute_gae, ppo_update
    from rl_v2.vec_env_v2 import VecCN2Env

    ppo_cfg = cfg["ppo_kwargs"]
    env_kw = dict(cfg["env_kwargs"])
    torch.manual_seed(int(ppo_cfg["seed"]))
    np.random.seed(int(ppo_cfg["seed"]))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v5_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    vec = VecCN2Env(workers, envs_per_worker, seed=int(ppo_cfg["seed"]) * 1000, **env_kw)
    N, T = vec.n_envs, int(ppo_cfg["steps_per_env"])
    ac = ActorCriticV2(obs_dim=vec.obs_dim, act_dim=vec.act_dim, hidden=256).to(dev)
    opt = torch.optim.Adam(ac.parameters(), lr=float(ppo_cfg["lr"]), eps=1e-5)

    obs = vec.reset()
    total_steps = 0
    iters = int(ppo_cfg["iters"])
    dr_start, dr_max = float(ppo_cfg["dr_start"]), float(ppo_cfg["dr_max"])
    cur_steps = max(1, int(ppo_cfg["curriculum_steps"]))
    last_stats: dict[str, float] = {}
    try:
        for it in range(1, iters + 1):
            lr_now = float(ppo_cfg["lr"]) * max(0.02, 1.0 - (it - 1) / max(1, iters))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            dr_now = min(dr_max, dr_start + (dr_max - dr_start) * (total_steps / cur_steps))
            vec.set_dr_scale(dr_now)

            obs_b = np.zeros((T, N, vec.obs_dim), np.float32)
            obs_next_b = np.zeros((T, N, vec.obs_dim), np.float32)
            act_b = np.zeros((T, N, vec.act_dim), np.float32)
            logp_b = np.zeros((T, N), np.float32)
            val_b = np.zeros((T, N), np.float32)
            rew_b = np.zeros((T, N), np.float32)
            done_b = np.zeros((T, N), np.float32)
            vnext_b = np.zeros((T, N), np.float32)
            trunc_idx: list[tuple[int, int]] = []
            trunc_obs: list[np.ndarray] = []

            for t in range(T):
                act, logp, val = ac.act(torch.as_tensor(obs, device=dev))
                act_np = act.cpu().numpy()
                nobs, rew, term, trunc, fobs, _ = vec.step(act_np)
                obs_b[t] = obs
                obs_next_b[t] = fobs
                act_b[t] = act_np
                logp_b[t] = logp.cpu().numpy()
                val_b[t] = val.cpu().numpy()
                rew_b[t] = rew * float(ppo_cfg["reward_scale"])
                done_b[t] = (term | trunc).astype(np.float32)
                for i in np.flatnonzero(trunc & ~term):
                    trunc_idx.append((t, int(i)))
                    trunc_obs.append(fobs[i])
                obs = nobs
            total_steps += T * N

            with torch.no_grad():
                v_all = ac.value(torch.as_tensor(np.concatenate([obs_b[1:], obs[None]], axis=0), device=dev)).cpu().numpy()
                vnext_b[:] = np.where(done_b > 0, 0.0, v_all)
                if trunc_obs:
                    vf = ac.value(torch.as_tensor(np.stack(trunc_obs), device=dev)).cpu().numpy()
                    for (t_i, e_i), v_i in zip(trunc_idx, vf):
                        vnext_b[t_i, e_i] = v_i
            adv, ret = compute_gae(rew_b, val_b, vnext_b, done_b, float(ppo_cfg["gamma"]), float(ppo_cfg["lam"]))

            flat = lambda x: torch.as_tensor(x.reshape(T * N, *x.shape[2:]), device=dev)
            batch = {
                "obs": flat(obs_b),
                "obs_next": flat(obs_next_b),
                "done": flat(done_b),
                "act": flat(act_b),
                "logp": flat(logp_b),
                "adv": flat(adv),
                "ret": flat(ret),
            }
            last_stats = ppo_update(
                ac,
                opt,
                batch,
                ent_coef=float(ppo_cfg["ent_coef"]),
                caps_lambda_t=float(ppo_cfg["caps_lambda_t"]),
                caps_lambda_s=float(ppo_cfg["caps_lambda_s"]),
                caps_spatial_std=float(ppo_cfg["caps_spatial_std"]),
            )
            if it % 100 == 0 or it == iters:
                ckpt_obj = {
                    "model": {k: v.cpu() for k, v in ac.state_dict().items()},
                    "args": cfg,
                    "iter": it,
                    "steps": total_steps,
                    "stats": last_stats,
                }
                torch.save(ckpt_obj, out_dir / "last.pt")
                from rl_v2.train_ppo_v2 import eval_validation_seeds

                val_m = eval_validation_seeds(ac, 18, env_kw, val_dr=dr_max)
                ac.to(dev).train()
                prev_best = -1.0
                if (out_dir / "best.pt").is_file():
                    prev_best = float(torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True).get("best_val", -1.0))
                if float(val_m["val_success"]) >= prev_best:
                    ckpt_best = dict(ckpt_obj, best_val=float(val_m["val_success"]), val_metrics=val_m)
                    torch.save(ckpt_best, out_dir / "best.pt")
    finally:
        vec.close()

    dst_pt = weights_dir / cfg["output_ckpt"]
    export_verified_best_checkpoint(out_dir / "best.pt", dst_pt, require_6gate=False)
    return {"output_ckpt": str(dst_pt), "steps": total_steps, "last_stats": last_stats}


def run_v6_operational_residual_training(
    cfg: dict,
    *,
    repo_dir: Path,
    out_root: Path,
    weights_dir: Path,
    workers: int,
    envs_per_worker: int,
) -> dict:
    """Execute V6 Operational-Space Residual PPO + 6-Gate FSM checkpoint selection."""
    ppo_cfg = cfg["ppo_kwargs"]
    arch = str(cfg["v6_arch"])
    run_name = f"balance_v6_{arch}"
    out_dir = out_root / run_name
    out_root.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)
    (out_root / f"{run_name}_preset.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    cmd = [
        sys.executable,
        "-m",
        "rl_v2.train_ppo_v2",
        "--name",
        run_name,
        "--out-root",
        str(out_root),
        "--control-space",
        "wrist_2dof_residual",
        "--arch",
        arch,
        "--bptt-len",
        str(ppo_cfg["bptt_len"]),
        "--residual-max-deg",
        "4.0",
        "--action-lpf-alpha",
        "0.50",
        "--qd-ema-alpha",
        "0.30",
        "--min-latency",
        "2",
        "--max-latency",
        "4",
        "--v3-edge-sim2real",
        "--v3-quiet-5v",
        "--wide-grasp",
        "--mix-high-margin-ready",
        "--caps-lambda-t",
        str(ppo_cfg["caps_lambda_t"]),
        "--caps-lambda-s",
        str(ppo_cfg["caps_lambda_s"]),
        "--calm-zone-caps",
        "--require-6gate",
        "--lr",
        str(ppo_cfg["lr"]),
        "--dr-start",
        str(ppo_cfg["dr_start"]),
        "--dr-max",
        str(ppo_cfg["dr_max"]),
        "--curriculum-steps",
        str(ppo_cfg["curriculum_steps"]),
        "--iters",
        str(ppo_cfg["iters"]),
        "--steps",
        str(ppo_cfg["steps_per_env"]),
        "--workers",
        str(workers),
        "--envs-per-worker",
        str(envs_per_worker),
        "--val-every",
        str(ppo_cfg["val_every"]),
        "--val-episodes",
        str(ppo_cfg["val_episodes"]),
        "--seed",
        str(ppo_cfg["seed"]),
    ]
    env = dict(os.environ, PYTHONPATH=str(repo_dir))
    run_cmd(cmd, cwd=repo_dir, env=env, timeout_s=7200)
    dst_pt = weights_dir / cfg["output_ckpt"]
    export_verified_best_checkpoint(out_dir / "best.pt", dst_pt, require_6gate=True)
    return {"output_ckpt": str(dst_pt), "run_dir": str(out_dir), "arch": arch}


def main() -> int:
    ap = argparse.ArgumentParser(description="Headless Colab v0.7.0 / V5 smooth-sim2real trainer & evaluator.")
    ap.add_argument("--list", action="store_true", help="List available presets/stages and exit without running training")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved preset config & headless colab command and exit")
    ap.add_argument("--preset", choices=sorted(PRESET_CATALOG.keys()), default="v070_multi_policy")
    ap.add_argument("--v5-mode", choices=("pure_2dof", "residual_2dof"), default="residual_2dof")
    ap.add_argument("--v5-iters", type=int, default=1200)
    ap.add_argument("--v6-arch", choices=("mlp_v6", "gru_v6"), default="gru_v6")
    ap.add_argument("--v6-iters", type=int, default=1200)
    ap.add_argument("--payload", type=Path, default=WORK_ROOT / "v070_payload.tar.gz")
    ap.add_argument("--payload-sha256", default="")
    ap.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    ap.add_argument("--gru-rounds", type=int, default=16)
    ap.add_argument("--tcn-rounds", type=int, default=16)
    ap.add_argument("--dualcam-dagger-rounds", type=int, default=12)
    ap.add_argument("--dualcam-ppo-iters", type=int, default=400)
    ap.add_argument("--dualcam-gru-rounds", type=int, default=14)
    ap.add_argument("--balance-v4-iters", type=int, default=800)
    ap.add_argument("--steps-per-round", type=int, default=40_000)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--resume-hf", action="store_true", help="Auto-restore already-completed stage weights from HF Hub")
    ap.add_argument("--only-stages", default="", help="Optional comma-separated stage numbers to run, e.g. '3,4' or '5,6' or '7'")
    args = ap.parse_args()

    if args.list:
        print("Available Colab presets:")
        for name, desc in PRESET_CATALOG.items():
            print(f"  - {name:24s}: {desc}")
        print("V5 modes (--preset v5_smooth_sim2real --v5-mode ...): pure_2dof | residual_2dof")
        print("V6 archs (--preset v6_operational_residual --v6-arch ...): mlp_v6 | gru_v6")
        return 0

    if args.preset == "v6_operational_residual":
        v6_cfg = build_v6_operational_residual_config(
            v6_arch=args.v6_arch,
            iters=args.v6_iters,
            hf_repo=args.hf_repo,
        )
        if args.dry_run:
            print(json.dumps(v6_cfg, indent=2))
            return 0
        cpu_count = os.cpu_count() or 8
        workers, envs_per_worker = choose_parallelism(cpu_count)
        repo_dir = REPO_DIR if (REPO_DIR / "rl_v2" / "env_cn2.py").is_file() else Path(__file__).resolve().parent.parent
        out_root = OUT_ROOT / "ppo_balance_v6"
        weights_dir = OUT_ROOT / "weights_v6"
        res = run_v6_operational_residual_training(
            v6_cfg,
            repo_dir=repo_dir,
            out_root=out_root,
            weights_dir=weights_dir,
            workers=workers,
            envs_per_worker=envs_per_worker,
        )
        upload_stage_hf(f"training/balance_v6_{args.v6_arch}", out_root / f"balance_v6_{args.v6_arch}", args.hf_repo)
        upload_stage_hf("weights_v6", weights_dir, args.hf_repo)
        print(json.dumps(res, indent=2), flush=True)
        return 0

    if args.preset == "v5_smooth_sim2real":
        v5_cfg = build_v5_smooth_sim2real_config(
            v5_mode=args.v5_mode,
            iters=args.v5_iters,
            hf_repo=args.hf_repo,
        )
        if args.dry_run:
            print(json.dumps(v5_cfg, indent=2))
            return 0
        cpu_count = os.cpu_count() or 8
        workers, envs_per_worker = choose_parallelism(cpu_count)
        repo_dir = REPO_DIR if (REPO_DIR / "rl_v2" / "env_cn2.py").is_file() else Path(__file__).resolve().parent.parent
        out_dir = OUT_ROOT / f"ppo_balance_v5_{args.v5_mode}"
        weights_dir = OUT_ROOT / "weights_v5"
        res = run_v5_smooth_sim2real_training(
            v5_cfg,
            repo_dir=repo_dir,
            out_dir=out_dir,
            weights_dir=weights_dir,
            workers=workers,
            envs_per_worker=envs_per_worker,
        )
        upload_stage_hf(f"training/balance_v5_{args.v5_mode}", out_dir, args.hf_repo)
        upload_stage_hf("weights_v5", weights_dir, args.hf_repo)
        print(json.dumps(res, indent=2), flush=True)
        return 0

    if args.dry_run:
        print(json.dumps({"preset": args.preset, "only_stages": args.only_stages or "1,2,3,4,5,6,7", "hf_repo": args.hf_repo}, indent=2))
        return 0

    if not args.payload_sha256:
        ap.error("--payload-sha256 is required for non-dry-run v070_multi_policy execution.")

    only_stages = {int(x.strip()) for x in args.only_stages.split(",") if x.strip()} if args.only_stages else {1, 2, 3, 4, 5, 6, 7}

    t0 = time.time()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    weights_dir = OUT_ROOT / "weights_v070"
    weights_dir.mkdir(parents=True, exist_ok=True)
    status = load_status()

    try:
        cpu_count = os.cpu_count() or 8
        workers, envs_per_worker = choose_parallelism(cpu_count)
        print(f"[BOOT v0.7.0 MULTI-POLICY] cpu={cpu_count} | ppo={workers}x{envs_per_worker}={workers*envs_per_worker} envs", flush=True)
        if shutil.which("nvidia-smi"):
            run_cmd(["nvidia-smi"])
        run_cmd(["df", "-h", "/content"])

        assert args.payload.exists(), f"Missing payload: {args.payload}"
        actual_sha = hashlib.sha256(args.payload.read_bytes()).hexdigest()
        assert actual_sha == args.payload_sha256, f"Payload SHA-256 mismatch: {actual_sha} != {args.payload_sha256}"
        if not (REPO_DIR / "rl_v2" / "env_cn2_juggle.py").is_file():
            REPO_DIR.mkdir(parents=True, exist_ok=True)
            with tarfile.open(args.payload, mode="r:gz") as tf:
                tf.extractall(path=REPO_DIR)
            print(f"[OK] Unpacked verified payload ({actual_sha[:12]}) -> {REPO_DIR}", flush=True)

        pip_pkgs = ["mujoco==3.3.7", "gymnasium", "opencv-python-headless", "scipy", "pytest", "huggingface_hub"]
        if shutil.which("uv"):
            run_cmd(["uv", "pip", "install", "--system", "-q", *pip_pkgs])
        else:
            run_cmd([sys.executable, "-m", "pip", "install", "-q", *pip_pkgs])

        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_DIR)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        gl_backend = probe_gl(env)
        env["MUJOCO_GL"] = gl_backend
        status["hardware"] = {"cpu_count": cpu_count, "ppo_workers": workers, "envs_per_worker": envs_per_worker, "gl_backend": gl_backend}
        save_status(status)

        v3_bal_ckpt = REPO_DIR / "rl_v2/outputs/v3_20261209/weights_v3/controller_v2.pt"
        v3_vis_ckpt = REPO_DIR / "rl_v2/outputs/v3_20261209/weights_v3/vision_net_v3.pt"
        teacher_pt = REPO_DIR / "rl_v2/outputs/juggle_v1_20261210/training/oracle_teacher_seed0/best.pt"
        assert v3_bal_ckpt.exists() and v3_vis_ckpt.exists() and teacher_pt.exists(), "Missing required base weights/teacher in payload!"

        import torch

        def _try_restore_hf(stage_key: str, hf_rel_pt: str, hf_rel_marker: str, dst_weight: Path, metric_key: str) -> bool:
            if not args.resume_hf or not args.hf_repo or stage_key in status["completed"]:
                return False
            try:
                from huggingface_hub import HfApi, hf_hub_download

                files = set(HfApi().list_repo_files(args.hf_repo, repo_type="model"))
                full_pt = f"{HF_STAGE_PREFIX}/{hf_rel_pt}"
                full_mk = f"{HF_STAGE_PREFIX}/{hf_rel_marker}"
                if full_pt in files and full_mk in files:
                    p_pt = Path(hf_hub_download(args.hf_repo, full_pt, repo_type="model"))
                    shutil.copy2(p_pt, dst_weight)
                    ck_r = torch.load(dst_weight, map_location="cpu", weights_only=True)
                    status["metrics"][metric_key] = ck_r.get("val_metrics", {"best_score": ck_r.get("best_score")})
                    status["completed"].append(stage_key)
                    save_status(status)
                    print(f"[HF RESUME] Restored {stage_key} -> {dst_weight.name}", flush=True)
                    return True
            except Exception as exc:
                print(f"[HF RESUME WARN] {stage_key}: {exc}", flush=True)
            return False

        if "stage0_preflight" not in status["completed"]:
            print("\n=== STAGE 0: PREFLIGHT (HF AUTH + INVARIANTS) ===", flush=True)
            if args.hf_repo:
                run_cmd([sys.executable, "-c", "from huggingface_hub import HfApi; print('[HF WHOAMI]', HfApi().whoami().get('name'))"], env=env)
            run_cmd([sys.executable, "-m", "pytest", "rl_v2/tests/test_juggle_env_invariants.py", "-v"], cwd=REPO_DIR, env=env)
            status["completed"].append("stage0_preflight")
            save_status(status)

        if args.resume_hf:
            _try_restore_hf("stage1_juggle_v2_gru", "training/juggle_v2_gru/student_dagger.pt", "training/juggle_v2_gru/dagger_summary.json", weights_dir / "controller_juggle_v2_gru.pt", "juggle_v2_gru_val")
            _try_restore_hf("stage2_juggle_v2_tcn", "training/juggle_v2_tcn/student_dagger.pt", "training/juggle_v2_tcn/dagger_summary.json", weights_dir / "controller_juggle_v2_tcn.pt", "juggle_v2_tcn_val")
            _try_restore_hf("stage3_juggle_v2_dualcam", "weights_v070/controller_juggle_v2_dualcam.pt", "weights_v070/controller_juggle_v2_dualcam.pt", weights_dir / "controller_juggle_v2_dualcam.pt", "juggle_v2_dualcam_val")
            _try_restore_hf("stage4_juggle_v2_dualcam_gru", "training/juggle_v2_dualcam_gru/student_dagger.pt", "training/juggle_v2_dualcam_gru/dagger_summary.json", weights_dir / "controller_juggle_v2_dualcam_gru.pt", "juggle_v2_dualcam_gru_val")
            _try_restore_hf("stage5_balance_v4_widegrasp", "weights_v070/controller_balance_v4_widegrasp.pt", "weights_v070/controller_balance_v4_widegrasp.pt", weights_dir / "controller_balance_v4_widegrasp.pt", "balance_v4_widegrasp_val")
            if not _try_restore_hf("stage6_balance_v4_highmargin", "weights_v070/controller_balance_v4_highmargin.pt", "weights_v070/controller_balance_v4_highmargin.pt", weights_dir / "controller_balance_v4_highmargin.pt", "balance_v4_highmargin_val"):
                _try_restore_hf("stage6_balance_v4_highmargin", "training/balance_v4_highmargin/best.pt", "training/balance_v4_highmargin/best.pt", weights_dir / "controller_balance_v4_highmargin.pt", "balance_v4_highmargin_val")

        # Stage 1: Juggle V2 · GRU 38-D (Full-Episode BPTT DAgger)
        gru_dir = OUT_ROOT / "juggle_v2_gru"
        if 1 in only_stages and "stage1_juggle_v2_gru" not in status["completed"]:
            print(f"\n=== STAGE 1: JUGGLE V2 GRU 38-D ({args.gru_rounds} rounds BPTT DAgger) ===", flush=True)
            with PeriodicHFSync("training/juggle_v2_gru", gru_dir, args.hf_repo, interval_s=300):
                run_cmd(
                    [
                        sys.executable, "-m", "rl_v2.distill_juggle_dagger",
                        "--teacher-ckpt", str(teacher_pt),
                        "--out-dir", str(gru_dir),
                        "--arch", "gru",
                        "--sensor-mode", "wrist_only",
                        "--hidden", "256",
                        "--rounds", str(args.gru_rounds),
                        "--steps-per-round", str(args.steps_per_round),
                        "--max-buffer", "320000",
                        "--epochs-per-round", "14",
                        "--ep-batch-size", "48",
                        "--workers", str(workers),
                        "--val-episodes", "30",
                        "--dr-scale", "1.0",
                        "--seed", "11",
                    ],
                    cwd=REPO_DIR,
                    env=env,
                    timeout_s=3600,
                )
            shutil.copy2(gru_dir / "student_dagger.pt", weights_dir / "controller_juggle_v2_gru.pt")
            ck = torch.load(gru_dir / "student_dagger.pt", map_location="cpu", weights_only=True)
            status["metrics"]["juggle_v2_gru_val"] = ck.get("val_metrics", {})
            upload_stage_hf("training/juggle_v2_gru", gru_dir, args.hf_repo)
            status["completed"].append("stage1_juggle_v2_gru")
            save_status(status)

        # Stage 2: Juggle V2 · TCN 38-D (Causal 16-Frame Window DAgger)
        tcn_dir = OUT_ROOT / "juggle_v2_tcn"
        if 2 in only_stages and "stage2_juggle_v2_tcn" not in status["completed"]:
            print(f"\n=== STAGE 2: JUGGLE V2 TCN 38-D ({args.tcn_rounds} rounds 16-frame DAgger) ===", flush=True)
            with PeriodicHFSync("training/juggle_v2_tcn", tcn_dir, args.hf_repo, interval_s=300):
                run_cmd(
                    [
                        sys.executable, "-m", "rl_v2.distill_juggle_dagger",
                        "--teacher-ckpt", str(teacher_pt),
                        "--out-dir", str(tcn_dir),
                        "--arch", "tcn",
                        "--sensor-mode", "wrist_only",
                        "--hidden", "256",
                        "--seq-len", "16",
                        "--rounds", str(args.tcn_rounds),
                        "--steps-per-round", str(args.steps_per_round),
                        "--max-buffer", "240000",
                        "--epochs-per-round", "12",
                        "--batch-size", "512",
                        "--workers", str(workers),
                        "--val-episodes", "30",
                        "--dr-scale", "1.0",
                        "--seed", "22",
                    ],
                    cwd=REPO_DIR,
                    env=env,
                    timeout_s=3600,
                )
            shutil.copy2(tcn_dir / "student_dagger.pt", weights_dir / "controller_juggle_v2_tcn.pt")
            ck = torch.load(tcn_dir / "student_dagger.pt", map_location="cpu", weights_only=True)
            status["metrics"]["juggle_v2_tcn_val"] = ck.get("val_metrics", {})
            upload_stage_hf("training/juggle_v2_tcn", tcn_dir, args.hf_repo)
            status["completed"].append("stage2_juggle_v2_tcn")
            save_status(status)

        # Stage 3: Juggle V2 · Dual-Cam 41-D MLP (12-round DAgger + PPO Polish)
        dc_dag_dir = OUT_ROOT / "juggle_v2_dualcam_dagger"
        dc_ppo_root = OUT_ROOT / "juggle_v2_dualcam_ppo"
        dc_ppo_dir = dc_ppo_root / "dualcam_polish"
        if 3 in only_stages and "stage3_juggle_v2_dualcam" not in status["completed"]:
            print(f"\n=== STAGE 3: JUGGLE V2 DUAL-CAM 41-D ({args.dualcam_dagger_rounds} rd DAgger + {args.dualcam_ppo_iters} it PPO) ===", flush=True)
            dc_dag_pt = dc_dag_dir / "student_dagger.pt"
            if args.resume_hf and args.hf_repo and not dc_dag_pt.exists():
                try:
                    from huggingface_hub import HfApi, hf_hub_download

                    hf_f = f"{HF_STAGE_PREFIX}/training/juggle_v2_dualcam_dagger/student_dagger.pt"
                    if hf_f in set(HfApi().list_repo_files(args.hf_repo, repo_type="model")):
                        dc_dag_dir.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(hf_hub_download(args.hf_repo, hf_f, repo_type="model"), dc_dag_pt)
                        ck_tmp = torch.load(dc_dag_pt, map_location="cpu", weights_only=True)
                        if float(ck_tmp.get("best_score", 0.0)) >= 0.30:
                            print(f"[HF RESUME] Reusing strong Dual-Cam DAgger ckpt (score={ck_tmp.get('best_score'):.3f})", flush=True)
                        else:
                            dc_dag_pt.unlink()
                except Exception as exc:
                    print(f"[HF RESUME WARN] dualcam_dagger: {exc}", flush=True)
            if not dc_dag_pt.exists():
                with PeriodicHFSync("training/juggle_v2_dualcam_dagger", dc_dag_dir, args.hf_repo, interval_s=300):
                    run_cmd(
                        [
                            sys.executable, "-m", "rl_v2.distill_juggle_dagger",
                            "--teacher-ckpt", str(teacher_pt),
                            "--out-dir", str(dc_dag_dir),
                            "--arch", "mlp",
                            "--sensor-mode", "wrist_top",
                            "--hidden", "256",
                            "--rounds", str(args.dualcam_dagger_rounds),
                            "--steps-per-round", str(args.steps_per_round),
                            "--max-buffer", "260000",
                            "--epochs-per-round", "14",
                            "--workers", str(workers),
                            "--val-episodes", "30",
                            "--dr-scale", "1.0",
                            "--seed", "33",
                        ],
                        cwd=REPO_DIR,
                        env=env,
                        timeout_s=3600,
                    )
            dc_dag_ck = torch.load(dc_dag_pt, map_location="cpu", weights_only=True)
            dc_dag_score = float(dc_dag_ck.get("best_score", -1e9))

            cmd_ppo = [
                sys.executable, "-m", "rl_v2.train_juggle_v1",
                "--name", "dualcam_polish",
                "--out-root", str(dc_ppo_root),
                "--obs-mode", "dualcam",
                "--no-balance-residual",
                "--init-from", str(dc_dag_pt),
                "--init-std", "0.16",
                "--critic-warmup-iters", "25",
                "--lr", "1.5e-4",
                "--ent-coef", "0.001",
                "--dr-start", "1.0",
                "--dr-max", "1.0",
                "--curriculum-steps", "0",
                "--iters", str(args.dualcam_ppo_iters),
                "--workers", str(workers),
                "--envs-per-worker", str(envs_per_worker),
                "--val-every", "100",
                "--val-episodes", "30",
                "--save-every", "100",
                "--seed", "34",
            ]
            if (dc_ppo_dir / "last.pt").exists():
                cmd_ppo.append("--resume")
            with PeriodicHFSync("training/juggle_v2_dualcam_ppo", dc_ppo_dir, args.hf_repo, interval_s=300):
                run_cmd(cmd_ppo, cwd=REPO_DIR, env=env, timeout_s=3600)

            dc_ppo_pt = dc_ppo_dir / "best.pt"
            dc_ppo_score = -1e9
            dc_ppo_val = {}
            if dc_ppo_pt.exists():
                pck = torch.load(dc_ppo_pt, map_location="cpu", weights_only=True)
                dc_ppo_score = float(pck.get("best_score", -1e9))
                dc_ppo_val = pck.get("val_metrics", {})
            best_dc = dc_ppo_pt if (dc_ppo_pt.exists() and dc_ppo_score > dc_dag_score) else dc_dag_pt
            shutil.copy2(best_dc, weights_dir / "controller_juggle_v2_dualcam.pt")
            status["metrics"]["juggle_v2_dualcam_val"] = {
                "selected": "ppo_polish" if best_dc == dc_ppo_pt else "dagger",
                "dagger_score": dc_dag_score,
                "ppo_score": dc_ppo_score,
                "dagger_metrics": dc_dag_ck.get("val_metrics", {}),
                "ppo_metrics": dc_ppo_val,
            }
            upload_stage_hf("training/juggle_v2_dualcam_ppo", dc_ppo_dir, args.hf_repo)
            upload_stage_hf("weights_v070", weights_dir, args.hf_repo)
            status["completed"].append("stage3_juggle_v2_dualcam")
            save_status(status)

        # Stage 4: Juggle V2 · Dual-Cam 41-D GRU (14-round BPTT DAgger)
        dc_gru_dir = OUT_ROOT / "juggle_v2_dualcam_gru"
        if 4 in only_stages and "stage4_juggle_v2_dualcam_gru" not in status["completed"]:
            print(f"\n=== STAGE 4: JUGGLE V2 DUAL-CAM 41-D GRU ({args.dualcam_gru_rounds} rounds BPTT DAgger) ===", flush=True)
            with PeriodicHFSync("training/juggle_v2_dualcam_gru", dc_gru_dir, args.hf_repo, interval_s=300):
                run_cmd(
                    [
                        sys.executable, "-m", "rl_v2.distill_juggle_dagger",
                        "--teacher-ckpt", str(teacher_pt),
                        "--out-dir", str(dc_gru_dir),
                        "--arch", "gru",
                        "--sensor-mode", "wrist_top",
                        "--hidden", "256",
                        "--rounds", str(args.dualcam_gru_rounds),
                        "--steps-per-round", str(args.steps_per_round),
                        "--max-buffer", "320000",
                        "--epochs-per-round", "14",
                        "--ep-batch-size", "48",
                        "--workers", str(workers),
                        "--val-episodes", "30",
                        "--dr-scale", "1.0",
                        "--seed", "44",
                    ],
                    cwd=REPO_DIR,
                    env=env,
                    timeout_s=3600,
                )
            shutil.copy2(dc_gru_dir / "student_dagger.pt", weights_dir / "controller_juggle_v2_dualcam_gru.pt")
            ck = torch.load(dc_gru_dir / "student_dagger.pt", map_location="cpu", weights_only=True)
            status["metrics"]["juggle_v2_dualcam_gru_val"] = ck.get("val_metrics", {})
            upload_stage_hf("training/juggle_v2_dualcam_gru", dc_gru_dir, args.hf_repo)
            upload_stage_hf("weights_v070", weights_dir, args.hf_repo)
            status["completed"].append("stage4_juggle_v2_dualcam_gru")
            save_status(status)

        # Stage 5: Balance V4 · Wide-Grasp (16-48 deg) + High-Margin + Bouncy Catch
        bal_root = OUT_ROOT / "ppo_balance_v4"
        bal_wg_dir = bal_root / "balance_v4_widegrasp"
        if 5 in only_stages and "stage5_balance_v4_widegrasp" not in status["completed"]:
            print(f"\n=== STAGE 5: BALANCE V4 WIDE-GRASP (16-48 deg + High-Margin + Bouncy Catch, {args.balance_v4_iters} iters) ===", flush=True)
            cmd_wg = [
                sys.executable, "-m", "rl_v2.train_ppo_v2",
                "--name", "balance_v4_widegrasp",
                "--out-root", str(bal_root),
                "--init-from", str(v3_bal_ckpt),
                "--init-std-floor", "0.24",
                "--critic-warmup-iters", "20",
                "--v3-edge-sim2real",
                "--v3-quiet-5v",
                "--wide-grasp",
                "--grasp-pitch-min", "-8.0",
                "--grasp-pitch-max", "24.0",
                "--grasp-roll-max", "10.0",
                "--mix-high-margin-ready",
                "--ready-pose-rand-deg", "10.0",
                "--drop-prob", "0.65",
                "--drop-max-mm", "120.0",
                "--lr", "2.0e-4",
                "--dr-start", "0.70",
                "--dr-max", "1.0",
                "--curriculum-steps", "1500000",
                "--iters", str(args.balance_v4_iters),
                "--workers", str(workers),
                "--envs-per-worker", str(envs_per_worker),
                "--val-every", "150",
                "--val-episodes", "30",
                "--save-every", "150",
                "--seed", "55",
            ]
            if (bal_wg_dir / "last.pt").exists():
                cmd_wg.append("--resume")
            with PeriodicHFSync("training/balance_v4_widegrasp", bal_wg_dir, args.hf_repo, interval_s=300):
                run_cmd(cmd_wg, cwd=REPO_DIR, env=env, timeout_s=3600)
            src_wg = export_verified_best_checkpoint(bal_wg_dir / "best.pt", weights_dir / "controller_balance_v4_widegrasp.pt")
            ck = torch.load(src_wg, map_location="cpu", weights_only=True)
            status["metrics"]["balance_v4_widegrasp_val"] = ck.get("val_metrics", {"best_val": ck.get("best_val")})
            upload_stage_hf("training/balance_v4_widegrasp", bal_wg_dir, args.hf_repo)
            upload_stage_hf("weights_v070", weights_dir, args.hf_repo)
            status["completed"].append("stage5_balance_v4_widegrasp")
            save_status(status)

        # Stage 6: Balance V4 · High-Margin Heavy-DR (0..4 latency + 16-50 deg grasp + 14 deg deadzone)
        bal_hm_dir = bal_root / "balance_v4_highmargin"
        if 6 in only_stages and "stage6_balance_v4_highmargin" not in status["completed"]:
            print(f"\n=== STAGE 6: BALANCE V4 HIGH-MARGIN HEAVY-DR (max_lat=4, {args.balance_v4_iters} iters) ===", flush=True)
            cmd_hm = [
                sys.executable, "-m", "rl_v2.train_ppo_v2",
                "--name", "balance_v4_highmargin",
                "--out-root", str(bal_root),
                "--init-from", str(v3_bal_ckpt),
                "--init-std-floor", "0.24",
                "--critic-warmup-iters", "20",
                "--v3-edge-sim2real",
                "--v3-quiet-5v",
                "--wide-grasp",
                "--grasp-pitch-min", "-8.0",
                "--grasp-pitch-max", "26.0",
                "--grasp-roll-max", "12.0",
                "--mix-high-margin-ready",
                "--max-latency", "4",
                "--home-deadzone-deg", "14.0",
                "--ready-pose-rand-deg", "12.0",
                "--drop-prob", "0.65",
                "--drop-max-mm", "120.0",
                "--lr", "2.0e-4",
                "--dr-start", "0.75",
                "--dr-max", "1.0",
                "--curriculum-steps", "1500000",
                "--iters", str(args.balance_v4_iters),
                "--workers", str(workers),
                "--envs-per-worker", str(envs_per_worker),
                "--val-every", "150",
                "--val-episodes", "30",
                "--save-every", "150",
                "--seed", "66",
            ]
            if (bal_hm_dir / "last.pt").exists():
                cmd_hm.append("--resume")
            with PeriodicHFSync("training/balance_v4_highmargin", bal_hm_dir, args.hf_repo, interval_s=300):
                run_cmd(cmd_hm, cwd=REPO_DIR, env=env, timeout_s=3600)
            src_hm = export_verified_best_checkpoint(bal_hm_dir / "best.pt", weights_dir / "controller_balance_v4_highmargin.pt")
            ck = torch.load(src_hm, map_location="cpu", weights_only=True)
            status["metrics"]["balance_v4_highmargin_val"] = ck.get("val_metrics", {"best_val": ck.get("best_val")})
            upload_stage_hf("training/balance_v4_highmargin", bal_hm_dir, args.hf_repo)
            upload_stage_hf("weights_v070", weights_dir, args.hf_repo)
            status["completed"].append("stage6_balance_v4_highmargin")
            save_status(status)

        # Stage 7: Closed-Loop VisionNet V3 Multi-Policy Eval + 4-Panel JPGs + Wide-Grasp Balance Matrix
        eval_dir = OUT_ROOT / "eval_v070"
        eval_dir.mkdir(parents=True, exist_ok=True)
        if 7 in only_stages and "stage7_closed_loop_eval" not in status["completed"]:
            print(f"\n=== STAGE 7: CLOSED-LOOP VISIONNET V3 MULTI-POLICY EVAL ({args.eval_episodes} eps/suite) ===", flush=True)
            vis_dev = "cuda" if torch.cuda.is_available() else "cpu"
            juggle_suites = [
                ("juggle_v2_gru_rhythm", weights_dir / "controller_juggle_v2_gru.pt", "rhythm_juggle", "wrist_only", 810_000, eval_dir / "audit_4panel_juggle_v2_gru.jpg", None),
                ("juggle_v2_gru_steady", weights_dir / "controller_juggle_v2_gru.pt", "steady_pop", "wrist_only", 815_000, None, None),
                ("juggle_v2_tcn_rhythm", weights_dir / "controller_juggle_v2_tcn.pt", "rhythm_juggle", "wrist_only", 820_000, eval_dir / "audit_4panel_juggle_v2_tcn.jpg", None),
                ("juggle_v2_dualcam_rhythm", weights_dir / "controller_juggle_v2_dualcam.pt", "rhythm_juggle", "wrist_top_fusion", 830_000, eval_dir / "audit_4panel_juggle_v2_dualcam.jpg", eval_dir / "audit_video_juggle_v2_dualcam.mp4"),
                ("juggle_v2_dualcam_gru_rhythm", weights_dir / "controller_juggle_v2_dualcam_gru.pt", "rhythm_juggle", "wrist_top_fusion", 840_000, eval_dir / "audit_4panel_juggle_v2_dualcam_gru.jpg", None),
            ]
            eval_summary: dict[str, dict] = {}
            for sname, ck_path, rhy, smode, sbase, p4, vid in juggle_suites:
                out_j = eval_dir / f"{sname}.json"
                cmd_ev = [
                    sys.executable, "-m", "rl_v2.eval_juggle_v1",
                    "--balance-ckpt", str(weights_dir / "controller_balance_v4_widegrasp.pt"),
                    "--juggle-ckpt", str(ck_path),
                    "--vision-ckpt", str(v3_vis_ckpt),
                    "--rhythm", rhy,
                    "--sensor-mode", smode,
                    "--bg-preset", "real_workbench",
                    "--episodes", str(args.eval_episodes),
                    "--max-steps", "450",
                    "--seed-base", str(sbase),
                    "--dr-scale", "1.0",
                    "--vision-device", vis_dev,
                    "--out-json", str(out_j),
                ]
                if p4 is not None:
                    cmd_ev.extend(["--out-4panel", str(p4)])
                if vid is not None:
                    cmd_ev.extend(["--out-video", str(vid)])
                run_cmd(cmd_ev, cwd=REPO_DIR, env=env, timeout_s=7200)
                eval_summary[sname] = json.loads(out_j.read_text(encoding="utf-8"))

            wg_report = _eval_wide_grasp_balance_matrix(
                repo_dir=REPO_DIR,
                weights_dir=weights_dir,
                v3_bal_ckpt=v3_bal_ckpt,
                v3_vis_ckpt=v3_vis_ckpt,
                out_json=eval_dir / "wide_grasp_balance_matrix.json",
                episodes_per_angle=30,
                vision_device=vis_dev,
            )

            # Manifest with SHA-256 of every v0.7.0 weight
            manifest = {"version": "0.7.0", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "files": {}}
            for pt in sorted(weights_dir.glob("*.pt")):
                manifest["files"][pt.name] = {
                    "sha256": hashlib.sha256(pt.read_bytes()).hexdigest(),
                    "bytes": pt.stat().st_size,
                }
            (weights_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            (weights_dir / "v070_eval_summary.json").write_text(
                json.dumps({"juggle_suites": eval_summary, "wide_grasp_balance": wg_report, "train_metrics": status["metrics"]}, indent=2) + "\n",
                encoding="utf-8",
            )
            for media in eval_dir.glob("audit_*"):
                shutil.copy2(media, weights_dir / media.name)

            upload_stage_hf("weights_v070", weights_dir, args.hf_repo)
            status["metrics"]["eval_summary"] = eval_summary
            status["metrics"]["wide_grasp_balance"] = wg_report
            status["completed"].append("stage7_closed_loop_eval")
            save_status(status)

        # Package clean downloadable bundle BEFORE shutdown!
        bundle_path = WORK_ROOT / "v070_bundle.tar.gz"
        with tarfile.open(bundle_path, "w:gz") as tf:
            tf.add(weights_dir, arcname="weights_v070")
            tf.add(eval_dir, arcname="eval_v070")
            if STATUS_PATH.exists():
                tf.add(STATUS_PATH, arcname="stage_status.json")
        bundle_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
        done_payload = {
            "status": "completed",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "bundle_path": str(bundle_path),
            "bundle_sha256": bundle_sha,
            "bundle_mb": round(bundle_path.stat().st_size / 1e6, 2),
            "completed_stages": status["completed"],
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        DONE_PATH.write_text(json.dumps(done_payload, indent=2) + "\n", encoding="utf-8")
        print("\n=== ALL v0.7.0 MULTI-POLICY STAGES COMPLETE ===", json.dumps(done_payload, indent=2), flush=True)
        return 0
    except Exception as exc:
        done_payload = {
            "status": "failed",
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "failed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        DONE_PATH.write_text(json.dumps(done_payload, indent=2) + "\n", encoding="utf-8")
        print("\n[FATAL]", traceback.format_exc(), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
