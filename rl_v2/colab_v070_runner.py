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


def main() -> int:
    ap = argparse.ArgumentParser(description="Headless Colab v0.7.0 multi-policy trainer & evaluator.")
    ap.add_argument("--payload", type=Path, default=WORK_ROOT / "v070_payload.tar.gz")
    ap.add_argument("--payload-sha256", required=True)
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
            src_wg = bal_wg_dir / "best.pt" if (bal_wg_dir / "best.pt").exists() else bal_wg_dir / "last.pt"
            shutil.copy2(src_wg, weights_dir / "controller_balance_v4_widegrasp.pt")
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
            src_hm = bal_hm_dir / "best.pt" if (bal_hm_dir / "best.pt").exists() else bal_hm_dir / "last.pt"
            shutil.copy2(src_hm, weights_dir / "controller_balance_v4_highmargin.pt")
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
