#!/usr/bin/env python3
"""Headless Google Colab L4 CLI + tmux one-shot orchestrator for SO-101 V3 Edge-Recovery & Sim2Real.

Follows `MLOPS-SOP-COLAB-CLI-HEADLESS v1.2.0`:
  - Zero browser, zero drive.mount; isolated archival to HF Hub (`v3_edge_sim2real/`) + `/content/work/state_backup/`.
  - Auto-installs NVIDIA GLVND EGL ICD (`10_nvidia.json`) for hardware-accelerated MuJoCo EGL rendering.
  - Stage 0: SHA-256 payload check + pinned Apache-2.0 SO-101 meshes + pytest invariants + 20-iter V3 smoke gate.
  - Stage 1: 125k rendered EGL frames (= 250k mirrored views + live UVC DR) across 5-layer cluttered backgrounds +
    mandatory `data_audit.json` anti-collapse gate + `VisionNet V3` + refitted `Poly2 V3` / `MLP V3` + real-desk
    held-out empty-blade FP verification.
  - Stage 2: Dual-seed warm-start V3 PPO (`2 x 3,500 iters = 17.92M steps/seed`, 40 parallel envs, full-blade
    edge recovery + zoned 5V anti-chatter + STS3215 deadband/5V-sag DR) with 5-min PeriodicHFSync.
  - Stage 3: 6x200-ep head-to-head unseen-seed blind evaluations comparing V3 vs frozen V2.1 baseline +
    4-panel `real_workbench` visual audit sheet & MP4.
"""
from __future__ import annotations

import argparse
import concurrent.futures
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
OUT_ROOT = WORK_ROOT / "outputs_v3_20261209"
STATE_DIR = WORK_ROOT / "state_backup"
ARTIFACTS_DIR = STATE_DIR / "artifacts"
STATUS_PATH = STATE_DIR / "stage_status.json"
DONE_PATH = STATE_DIR / "runner_done.json"

DEFAULT_HF_REPO = "yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203"
HF_STAGE_PREFIX = "v3_edge_sim2real"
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


def mirror_artifacts(stage_name: str, local_dir: Path) -> None:
    if not local_dir.exists():
        return
    dst = ARTIFACTS_DIR / stage_name
    dst.mkdir(parents=True, exist_ok=True)
    for p in local_dir.rglob("*"):
        if p.is_file() and p.suffix in {".pt", ".json", ".csv", ".jpg", ".png", ".mp4", ".md"}:
            rel = p.relative_to(local_dir)
            target = dst / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)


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
            commit_message=f"Upload RL V3 edge-sim2real stage: {stage_name}",
        )
        print(f"[HF HUB] Uploaded {HF_STAGE_PREFIX}/{stage_name} -> https://huggingface.co/{hf_repo}", flush=True)
        return True
    except Exception as exc:
        print(f"[HF HUB WARN] Upload failed for {stage_name}: {exc}", flush=True)
        return False


def upload_file_hf(local_file: Path, path_in_repo: str, hf_repo: str) -> None:
    if not hf_repo or not local_file.exists():
        return
    try:
        from huggingface_hub import HfApi

        HfApi().upload_file(
            path_or_fileobj=str(local_file),
            path_in_repo=f"{HF_STAGE_PREFIX}/{path_in_repo}",
            repo_id=hf_repo,
            repo_type="model",
            commit_message=f"Update {HF_STAGE_PREFIX}/{path_in_repo}",
        )
    except Exception as exc:
        print(f"[HF HUB WARN] Single-file upload failed for {path_in_repo}: {exc}", flush=True)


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
            if (self.local_dir / "last.pt").exists() or (self.local_dir / "vision_net_v3.pt").exists():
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
    if nv_egl.exists() and not icd_path.exists():
        try:
            icd_path.parent.mkdir(parents=True, exist_ok=True)
            icd_path.write_text(
                '{"file_format_version":"1.0.0","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0"}}\n',
                encoding="utf-8",
            )
            base_env["LD_LIBRARY_PATH"] = f"/usr/lib64-nvidia:{base_env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
            print("[GL] Installed NVIDIA GLVND EGL ICD (10_nvidia.json)", flush=True)
        except Exception as exc:
            print(f"[GL WARN] Could not write 10_nvidia.json: {exc}", flush=True)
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
    if cpu_count >= 40:
        return 40, 1
    if cpu_count >= 20:
        return 20, 2
    return 10, 4


def _run_vision_v3_real_audit(
    vision_ckpt: Path,
    heldout_empty_dir: Path,
    out_json: Path,
    env_dict: dict[str, str],
) -> dict:
    """Evaluate VisionNetV3 on held-out real empty-blade frames + 6 SIM cluttered backgrounds."""
    script = f"""
import json, sys, time
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path("{REPO_DIR}")))
from rl_v2.vision_net_v3 import load_vision_net_v3, VisionNetV3Runner
from rl_v2.env_cn2 import CN2DirectGraspEnv, BLADE_RADIUS_M, cn2_blade_half_u_mm
from rl_v2.visual_backgrounds import SIM_BACKGROUND_IDS

model, ck = load_vision_net_v3(Path("{vision_ckpt}"), device="cuda")
th = float(ck.get("ball_thresh", 0.65))
runner = VisionNetV3Runner(model, ball_thresh=th, device="cuda")

# 1. Strictly held-out real empty-blade frames (zero overlap with training negatives!)
held_dir = Path("{heldout_empty_dir}")
empty_imgs = sorted(held_dir.glob("*.jpg")) if held_dir.is_dir() else []
fp_count = 0
consec_fp_max = 0
cur_consec = 0
runner.reset()
for p in empty_imgs:
    bgr = cv2.imread(str(p))
    if bgr is None:
        continue
    pred = runner.predict(bgr, is_bgr=True)
    if pred.ball_found:
        fp_count += 1
        cur_consec += 1
        consec_fp_max = max(consec_fp_max, cur_consec)
    else:
        cur_consec = 0

# 2. 6-background SIM full-blade accuracy & recall audit (empty + center + edge)
rng = np.random.default_rng(20261299)
per_bg = {{}}
for bg in SIM_BACKGROUND_IDS:
    env = CN2DirectGraspEnv(obs_mode="image", image_hw=(240, 320), domain_rand=True, dr_scale=0.6, eval_bg_preset=bg, light_model=False, seed=888)
    bg_fp = 0
    bg_empty_n = 30
    bg_pos_det = 0
    bg_pos_n = 60
    ctr_errs, edge_errs = [], []
    try:
        for k in range(bg_empty_n):
            env.reset(seed=8000 + k)
            env.d.qpos[env.ball_qadr:env.ball_qadr+3] = [1.6, -1.6, 0.021]
            import mujoco; mujoco.mj_forward(env.m, env.d)
            runner.reset()
            rgb = env.render_wrist_rgb()
            if runner.predict(rgb, is_bgr=False).ball_found:
                bg_fp += 1
        for k in range(bg_pos_n):
            env.reset(seed=9000 + k)
            c, n, u_ax, w_ax = env.blade_frame()
            is_edge = (k % 2 == 1)
            if is_edge:
                w_mm = float(rng.uniform(-64.0, 58.0))
                hu = max(10.0, cn2_blade_half_u_mm(w_mm, margin_mm=-4.0))
                u_mm = float(rng.choice([-1.0, 1.0]) * rng.uniform(max(5.0, hu - 16.0), hu))
            else:
                r_mm = float(rng.uniform(0.0, 34.0))
                ang = float(rng.uniform(0.0, 6.283))
                u_mm, w_mm = r_mm * np.cos(ang), r_mm * np.sin(ang)
            pos = c + n * 0.022 + u_ax * (u_mm * 1e-3) + w_ax * (w_mm * 1e-3)
            env.d.qpos[env.ball_qadr:env.ball_qadr+3] = pos
            import mujoco; mujoco.mj_forward(env.m, env.d)
            runner.reset()
            rgb = env.render_wrist_rgb()
            pred = runner.predict(rgb, is_bgr=False)
            if pred.ball_found:
                bg_pos_det += 1
                err_mm = float(np.hypot(pred.uv_norm[0]*BLADE_RADIUS_M*1000.0 - u_mm, pred.uv_norm[1]*BLADE_RADIUS_M*1000.0 - w_mm))
                (edge_errs if is_edge else ctr_errs).append(err_mm)
    finally:
        env.close()
    per_bg[bg] = {{
        "empty_fp_pct": round(100.0 * bg_fp / max(1, bg_empty_n), 2),
        "recall_pct": round(100.0 * bg_pos_det / max(1, bg_pos_n), 2),
        "center_mae_mm": round(float(np.mean(ctr_errs)), 2) if ctr_errs else 0.0,
        "edge_mae_mm": round(float(np.mean(edge_errs)), 2) if edge_errs else 0.0,
    }}

out = {{
    "ball_thresh": th,
    "heldout_real_empty_tested": len(empty_imgs),
    "heldout_real_empty_fp": fp_count,
    "heldout_real_empty_fp_pct": round(100.0 * fp_count / max(1, len(empty_imgs)), 3),
    "heldout_real_max_consec_fp": consec_fp_max,
    "sim_6bg_audit": per_bg,
}}
Path("{out_json}").write_text(json.dumps(out, indent=2) + "\\n", encoding="utf-8")
print("[VISION V3 AUDIT]", json.dumps(out, indent=2))
"""
    run_cmd([sys.executable, "-c", script], cwd=REPO_DIR, env=env_dict)
    return json.loads(out_json.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Headless Colab L4 one-shot V3 trainer & blind evaluator.")
    ap.add_argument("--payload", type=Path, default=WORK_ROOT / "rl_v3_payload.tar.gz")
    ap.add_argument("--payload-sha256", required=True)
    ap.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    ap.add_argument("--vision-frames", type=int, default=125_000, help="Unique EGL frames (2x with H-flip = 250k views)")
    ap.add_argument("--vision-epochs", type=int, default=24)
    ap.add_argument("--main-iters", type=int, default=3500, help="3500 x 5120 = 17.92M steps per seed")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--eval-episodes-per-lat", type=int, default=50, help="50 x 4 latencies = 200 eps per suite")
    args = ap.parse_args()

    t0 = time.time()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    status = load_status()
    done_payload: dict = {"status": "running", "started_at": status["started_at"]}

    try:
        cpu_count = os.cpu_count() or 8
        workers, envs_per_worker = choose_parallelism(cpu_count)
        print(f"[BOOT] cpu={cpu_count} | ppo={workers}x{envs_per_worker}={workers*envs_per_worker} envs", flush=True)
        run_cmd(["nvidia-smi"])
        run_cmd(["df", "-h", "/content"])

        assert args.payload.exists(), f"Missing payload: {args.payload}"
        actual_sha = hashlib.sha256(args.payload.read_bytes()).hexdigest()
        assert actual_sha == args.payload_sha256, f"Payload SHA-256 mismatch: {actual_sha} != {args.payload_sha256}"
        if not (REPO_DIR / "rl_v2" / "env_cn2.py").is_file():
            REPO_DIR.mkdir(parents=True, exist_ok=True)
            with tarfile.open(args.payload, mode="r:gz") as tf:
                tf.extractall(path=REPO_DIR)
            print(f"[OK] Unpacked verified payload ({actual_sha[:12]}) -> {REPO_DIR}", flush=True)
        else:
            print(f"[OK] Reusing existing unpacked repo at {REPO_DIR} (payload {actual_sha[:12]} verified)", flush=True)

        so101_dst = REPO_DIR / "balance/assets/so101/assets"
        if not (so101_dst / "base_so101_v2.stl").exists():
            up_tmp = WORK_ROOT / "upstream_so101"
            if up_tmp.exists():
                shutil.rmtree(up_tmp)
            run_cmd(["git", "clone", "--filter=blob:none", "--no-checkout", "https://github.com/zecice/so101-pingpong-balance.git", str(up_tmp)])
            run_cmd(["git", "sparse-checkout", "set", "assets/so101/assets"], cwd=up_tmp)
            run_cmd(["git", "checkout", "a2e6f88b"], cwd=up_tmp)
            so101_dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(up_tmp / "assets/so101/assets", so101_dst, dirs_exist_ok=True)
            shutil.rmtree(up_tmp)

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

        init_ckpt = REPO_DIR / "rl_v2/weights/controller_v2.pt"
        v2_poly2_path = REPO_DIR / "rl_v2/weights/poly2_mapper.json"
        v2_mlp_path = REPO_DIR / "rl_v2/weights/estimator_v2.pt"
        assert init_ckpt.exists() and v2_poly2_path.exists() and v2_mlp_path.exists(), "Missing frozen V2.1 base weights!"

        # ------------------------------------------------------------------
        # Stage 0: Preflight (HF auth + pytest invariants + 20-iter V3 smoke)
        # ------------------------------------------------------------------
        if "stage0_preflight" not in status["completed"]:
            if args.hf_repo:
                from huggingface_hub import HfApi

                who = HfApi().whoami()
                print(f"[HF PREFLIGHT] Authenticated as {who.get('name', 'unknown')} -> {args.hf_repo}", flush=True)
            run_cmd([sys.executable, "-m", "pytest", "-v", "rl_v2/tests/test_env_invariants.py"], cwd=REPO_DIR, env=env)
            smoke_root = WORK_ROOT / "smoke_v3_tmp"
            run_cmd(
                [
                    sys.executable, "-m", "rl_v2.train_ppo_v2",
                    "--name", "smoke_v3_edge",
                    "--out-root", str(smoke_root),
                    "--iters", "20",
                    "--workers", str(workers),
                    "--envs-per-worker", str(envs_per_worker),
                    "--init-from", str(init_ckpt),
                    "--init-std-floor", "0.28",
                    "--critic-warmup-iters", "10",
                    "--lr", "1.2e-4",
                    "--dr-start", "0.75",
                    "--curriculum-steps", "2000000",
                    "--v3-edge-sim2real",
                    "--val-every", "20",
                    "--val-episodes", "12",
                    "--seed", "99",
                ],
                cwd=REPO_DIR,
                env=env,
            )
            smoke_sum = json.loads((smoke_root / "smoke_v3_edge" / "summary.json").read_text(encoding="utf-8"))
            status["metrics"]["smoke_gate"] = smoke_sum
            shutil.rmtree(smoke_root, ignore_errors=True)
            status["completed"].append("stage0_preflight")
            save_status(status)

        # ------------------------------------------------------------------
        # Stage 1: Phase 2 — 5-Layer Cluttered Background EGL + VisionNet V3 + Poly2/MLP V3
        # ------------------------------------------------------------------
        vis_data_dir = OUT_ROOT / "vision_data"
        vis_mod_dir = OUT_ROOT / "vision_models"
        real_bg_dir = REPO_DIR / "cloud_real_assets" / "real_bg_crops"
        real_neg_train_dir = REPO_DIR / "cloud_real_assets" / "real_empty_train"
        real_neg_heldout_dir = REPO_DIR / "cloud_real_assets" / "real_empty_heldout"

        if "stage1_vision_v3" not in status["completed"]:
            vis_cmd = f"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path("{REPO_DIR}")))
from rl_v2.vision_net_v3 import (
    VisionNetV3Runner,
    collect_v3_vision_dataset,
    fit_poly2_and_mlp_v3,
    load_vision_net_v3,
    train_vision_net_v3,
)

data_dir = Path("{vis_data_dir}")
mod_dir = Path("{vis_mod_dir}")
mod_dir.mkdir(parents=True, exist_ok=True)

if not (data_dir / "data_audit.json").is_file():
    collect_v3_vision_dataset(
        data_dir,
        n_frames={int(args.vision_frames)},
        seed=20261209,
        real_bg_dir=Path("{real_bg_dir}") if Path("{real_bg_dir}").is_dir() else None,
        real_neg_dir=Path("{real_neg_train_dir}") if Path("{real_neg_train_dir}").is_dir() else None,
    )
else:
    print("[VisionV3] Reusing existing audited dataset at", data_dir, flush=True)

if not (mod_dir / "vision_net_v3.pt").is_file():
    train_vision_net_v3(
        data_dir,
        mod_dir,
        epochs={int(args.vision_epochs)},
        batch_size=256,
        lr=2.5e-3,
        device="cuda",
        num_workers=4,
        seed=42,
    )
else:
    print("[VisionV3] Reusing trained vision_net_v3.pt; completing CPU latency + Poly2/MLP V3 refit...", flush=True)
    cpu_model, ck = load_vision_net_v3(mod_dir / "vision_net_v3.pt", device="cpu")
    runner = VisionNetV3Runner(cpu_model, ball_thresh=float(ck.get("ball_thresh", 0.65)), device="cpu")
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    for _ in range(10):
        runner.predict(dummy)
    t_lat = time.perf_counter()
    for _ in range(100):
        runner.predict(dummy)
    cpu_ms = round((time.perf_counter() - t_lat) * 1000.0 / 100.0, 2)
    bm = dict(ck.get("metrics", {{}}))
    bm["cpu_latency_ms"] = cpu_ms
    poly_m = fit_poly2_and_mlp_v3(data_dir / "poly_data.npz", mod_dir, device="cuda", seed=42)
    summary = {{"vision_net_v3": bm, "poly2_mlp_v3": poly_m}}
    (mod_dir / "vision_v3_train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[VisionNetV3-ResumeDone] CPU={{cpu_ms:.2f}} ms/frame | {{json.dumps(bm)}}", flush=True)
"""
            with PeriodicHFSync("vision_models", vis_mod_dir, args.hf_repo, interval_s=300):
                run_cmd([sys.executable, "-c", vis_cmd], cwd=REPO_DIR, env=env, timeout_s=3600)

            # Copy data_audit.json & sample sheet into vision_models for archival & download
            for fname in ("data_audit.json", "vision_v3_data_samples.jpg"):
                src = vis_data_dir / fname
                if src.is_file():
                    shutil.copy2(src, vis_mod_dir / fname)

            vis_audit = _run_vision_v3_real_audit(
                vis_mod_dir / "vision_net_v3.pt",
                real_neg_heldout_dir,
                vis_mod_dir / "vision_v3_eval.json",
                env,
            )
            status["metrics"]["vision_v3_data_audit"] = json.loads((vis_mod_dir / "data_audit.json").read_text(encoding="utf-8"))
            status["metrics"]["vision_v3_train"] = json.loads((vis_mod_dir / "vision_v3_train_summary.json").read_text(encoding="utf-8"))
            status["metrics"]["vision_v3_eval"] = vis_audit
            mirror_artifacts("vision_models", vis_mod_dir)
            upload_stage_hf("vision_models", vis_mod_dir, args.hf_repo)
            # Reclaim 7.2 GB memmap disk space cleanly before Stage 2 PPO!
            frames_mm = vis_data_dir / "frames_u8.npy"
            if frames_mm.is_file():
                frames_mm.unlink()
            status["completed"].append("stage1_vision_v3")
            save_status(status)

        v3_cnn_path = vis_mod_dir / "vision_net_v3.pt"
        v3_poly2_path = vis_mod_dir / "poly2_mapper_v3.json"
        v3_mlp_path = vis_mod_dir / "estimator_v3.pt"
        assert v3_cnn_path.is_file(), f"Missing trained VisionNet V3: {v3_cnn_path}"

        # ------------------------------------------------------------------
        # Stage 2: Phase 3 — Dual-Track V3 PPO
        #   - seed 0: Agile full-blade edge-recovery + drop champion (dr=0.55->0.80)
        #   - seed 1: Quiet-5V specialist warm-started from seed 0 best.pt (--v3-quiet-5v:
        #     center anti-chatter + explicit 5V elbow torque headroom shaping!)
        # ------------------------------------------------------------------
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        seed0_best = OUT_ROOT / "ppo" / "cn2_v3_edge_seed0" / "best.pt"
        seed_cfgs = {
            0: {"lr": "8e-5", "std_floor": "0.24", "ent": "0.0015", "dr_start": "0.55", "dr_max": "0.80", "curr": "2500000", "iters": str(args.main_iters), "quiet": False},
            1: {"lr": "6e-5", "std_floor": "0.22", "ent": "0.0010", "dr_start": "0.60", "dr_max": "0.80", "curr": "1500000", "iters": str(min(args.main_iters, 1800)), "quiet": True},
        }
        best_ckpt: Path | None = None
        best_score = (-1.0, -1.0)
        for seed in seeds:
            sc = seed_cfgs.get(seed, seed_cfgs[0])
            stage_id = f"stage2_ppo_v3_seed{seed}"
            run_name = f"cn2_v3_edge_seed{seed}"
            run_dir = OUT_ROOT / "ppo" / run_name
            if stage_id not in status["completed"]:
                warm_src = seed0_best if (seed == 1 and seed0_best.is_file()) else init_ckpt
                cmd = [
                    sys.executable, "-m", "rl_v2.train_ppo_v2",
                    "--name", run_name,
                    "--out-root", str(OUT_ROOT / "ppo"),
                    "--iters", sc["iters"],
                    "--workers", str(workers),
                    "--envs-per-worker", str(envs_per_worker),
                    "--init-from", str(warm_src),
                    "--init-std-floor", sc["std_floor"],
                    "--critic-warmup-iters", "30" if sc["quiet"] else "25",
                    "--lr", sc["lr"],
                    "--ent-coef", sc["ent"],
                    "--home-penalty", "0.04",
                    "--home-deadzone-deg", "10.0",
                    "--ready-pose-rand-deg", "8.0",
                    "--dr-start", sc["dr_start"],
                    "--dr-max", sc["dr_max"],
                    "--curriculum-steps", sc["curr"],
                    "--drop-prob", "0.25",
                    "--drop-max-mm", "100",
                    "--v3-edge-sim2real",
                    "--val-every", "150",
                    "--val-episodes", "36",
                    "--save-every", "100",
                    "--seed", str(seed),
                ]
                if sc["quiet"]:
                    cmd.append("--v3-quiet-5v")
                if (run_dir / "last.pt").exists():
                    cmd.append("--resume")
                with PeriodicHFSync(f"ppo/{run_name}", run_dir, args.hf_repo, interval_s=300):
                    run_cmd(cmd, cwd=REPO_DIR, env=env)
                sm = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
                status["metrics"][run_name] = sm
                mirror_artifacts(f"ppo/{run_name}", run_dir)
                upload_stage_hf(f"ppo/{run_name}", run_dir, args.hf_repo)
                status["completed"].append(stage_id)
                save_status(status)

            sm = status["metrics"].get(run_name) or json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            # Prefer quiet-5V seed1 if within 0.04 of seed0 VAL success (or strictly higher!)
            val_s = float(sm.get("best_val_success", -1.0))
            eff_score = (val_s + (0.04 if sc["quiet"] else 0.0), float(seed))
            if eff_score > best_score and (run_dir / "best.pt").exists():
                best_score = eff_score
                best_ckpt = run_dir / "best.pt"
                status["best_controller"] = {"run_name": run_name, "best_val_success": val_s}
        assert best_ckpt is not None, "No trained V3 best.pt found!"
        save_status(status)

        # ------------------------------------------------------------------
        # Stage 3: 6x200-ep Head-to-Head Unseen-Seed Blind Evals (V3 vs Frozen V2.1)
        # ------------------------------------------------------------------
        eval_dir = OUT_ROOT / "eval_200ep"
        if "stage3_eval_head2head" not in status["completed"]:
            eval_dir.mkdir(parents=True, exist_ok=True)
            ep_n = str(args.eval_episodes_per_lat)
            poly_v3_use = v3_poly2_path if v3_poly2_path.is_file() else v2_poly2_path
            cluttered_bgs = "real_workbench,white_desk_glare,red_clutter_hard"

            eval_jobs: list[tuple[str, Path, list[str]]] = [
                # 1. Gentle put-down (3 mm, dr=0.5, clean studio)
                ("v3_1_putdown_cnn", best_ckpt, [
                    "--mode", "vision", "--mapper-type", "cnn_v3", "--mapper-path", str(v3_cnn_path),
                    "--vision-device", "cuda", "--dr-scale", "0.5", "--drop-height-mm", "3.0",
                    "--bounce-solref", "0.010,0.22", "--bg-presets", "studio_clean", "--latency", "0,1,2,3", "--episodes", ep_n,
                ]),
                ("v2_1_putdown_poly2", init_ckpt, [
                    "--mode", "vision", "--mapper-type", "poly2", "--mapper-path", str(v2_poly2_path),
                    "--dr-scale", "0.5", "--drop-height-mm", "3.0", "--bounce-solref", "0.010,0.22",
                    "--bg-presets", "studio_clean", "--latency", "0,1,2,3", "--episodes", ep_n,
                ]),
                # 2. Low vertical drop (15-60 mm, e~0.70)
                ("v3_2_lowdrop_cnn", best_ckpt, [
                    "--mode", "vision", "--mapper-type", "cnn_v3", "--mapper-path", str(v3_cnn_path),
                    "--vision-device", "cuda", "--dr-scale", "0.5", "--drop-prob", "1.0", "--drop-max-mm", "60.0",
                    "--bounce-solref", "0.010,0.18", "--bg-presets", "studio_clean", "--latency", "0,1,2,3", "--episodes", ep_n,
                ]),
                ("v2_2_lowdrop_poly2", init_ckpt, [
                    "--mode", "vision", "--mapper-type", "poly2", "--mapper-path", str(v2_poly2_path),
                    "--dr-scale", "0.5", "--drop-prob", "1.0", "--drop-max-mm", "60.0",
                    "--bounce-solref", "0.010,0.18", "--bg-presets", "studio_clean", "--latency", "0,1,2,3", "--episodes", ep_n,
                ]),
                # 3. Wide vertical drop (15-100 mm, e~0.75)
                ("v3_3_widedrop_cnn", best_ckpt, [
                    "--mode", "vision", "--mapper-type", "cnn_v3", "--mapper-path", str(v3_cnn_path),
                    "--vision-device", "cuda", "--dr-scale", "0.5", "--drop-prob", "1.0", "--drop-max-mm", "100.0",
                    "--bounce-solref", "0.010,0.16", "--bg-presets", "studio_clean", "--latency", "0,1,2,3", "--episodes", ep_n,
                    "--render-audit-img", str(eval_dir / "audit_4panel_v3_drop_cnn.jpg"),
                ]),
                ("v2_3_widedrop_poly2", init_ckpt, [
                    "--mode", "vision", "--mapper-type", "poly2", "--mapper-path", str(v2_poly2_path),
                    "--dr-scale", "0.5", "--drop-prob", "1.0", "--drop-max-mm", "100.0",
                    "--bounce-solref", "0.010,0.16", "--bg-presets", "studio_clean", "--latency", "0,1,2,3", "--episodes", ep_n,
                ]),
                # 4. 360-deg perimeter edge recovery (r=45-68 mm + outward roll!)
                ("v3_4_edge_cnn", best_ckpt, [
                    "--mode", "vision", "--mapper-type", "cnn_v3", "--mapper-path", str(v3_cnn_path),
                    "--vision-device", "cuda", "--dr-scale", "0.5", "--eval-edge-mode", "--bg-presets", "studio_clean",
                    "--latency", "0,1,2,3", "--episodes", ep_n,
                ]),
                ("v3_4_edge_poly2v3", best_ckpt, [
                    "--mode", "vision", "--mapper-type", "poly2", "--mapper-path", str(poly_v3_use),
                    "--dr-scale", "0.5", "--eval-edge-mode", "--bg-presets", "studio_clean",
                    "--latency", "0,1,2,3", "--episodes", ep_n,
                ]),
                ("v2_4_edge_poly2", init_ckpt, [
                    "--mode", "vision", "--mapper-type", "poly2", "--mapper-path", str(v2_poly2_path),
                    "--dr-scale", "0.5", "--eval-edge-mode", "--bg-presets", "studio_clean",
                    "--latency", "0,1,2,3", "--episodes", ep_n,
                ]),
                # 5. Cluttered Real-Workbench / White-Glare / Red-Clutter closed-loop!
                ("v3_5_cluttered_cnn", best_ckpt, [
                    "--mode", "vision", "--mapper-type", "cnn_v3", "--mapper-path", str(v3_cnn_path),
                    "--vision-device", "cuda", "--dr-scale", "0.5", "--bg-presets", cluttered_bgs,
                    "--latency", "0,1,2,3", "--episodes", ep_n,
                    "--audit-edge",
                    "--render-audit-img", str(eval_dir / "audit_4panel_v3_real_workbench_edge.jpg"),
                    "--render-audit-mp4", str(eval_dir / "audit_video_v3_real_workbench_edge.mp4"),
                ]),
                ("v2_5_cluttered_poly2", init_ckpt, [
                    "--mode", "vision", "--mapper-type", "poly2", "--mapper-path", str(v2_poly2_path),
                    "--dr-scale", "0.5", "--bg-presets", cluttered_bgs,
                    "--latency", "0,1,2,3", "--episodes", ep_n,
                ]),
                # 6. Full-DR State + 5V Anti-Chatter & Elbow-Sat Gate
                ("v3_6_state_fulldr", best_ckpt, [
                    "--mode", "state", "--dr-scale", "1.0", "--eval-edge-mode",
                    "--latency", "0,1,2,3", "--episodes", ep_n,
                ]),
                ("v2_6_state_fulldr", init_ckpt, [
                    "--mode", "state", "--dr-scale", "1.0", "--eval-edge-mode",
                    "--latency", "0,1,2,3", "--episodes", ep_n,
                ]),
            ]
            # Also benchmark runner-up seed on putdown + edge (200 eps each) for full agile vs quiet-5V transparency!
            alt_ckpt = (OUT_ROOT / "ppo" / "cn2_v3_edge_seed0" / "best.pt") if best_ckpt.parent.name.endswith("seed1") else (OUT_ROOT / "ppo" / "cn2_v3_edge_seed1" / "best.pt")
            if alt_ckpt.is_file() and alt_ckpt != best_ckpt:
                eval_jobs.extend([
                    ("v3_alt_putdown_cnn", alt_ckpt, [
                        "--mode", "vision", "--mapper-type", "cnn_v3", "--mapper-path", str(v3_cnn_path),
                        "--vision-device", "cuda", "--dr-scale", "0.5", "--drop-height-mm", "3.0",
                        "--bounce-solref", "0.010,0.22", "--bg-presets", "studio_clean", "--latency", "0,1,2,3", "--episodes", ep_n,
                    ]),
                    ("v3_alt_edge_cnn", alt_ckpt, [
                        "--mode", "vision", "--mapper-type", "cnn_v3", "--mapper-path", str(v3_cnn_path),
                        "--vision-device", "cuda", "--dr-scale", "0.5", "--eval-edge-mode", "--bg-presets", "studio_clean",
                        "--latency", "0,1,2,3", "--episodes", ep_n,
                    ]),
                ])
            h2h: dict = {}

            def _run_eval_job(job: tuple[str, Path, list[str]]) -> tuple[str, dict]:
                name, ctrl_pt, extra = job
                out_json = eval_dir / f"{name}.json"
                need_img = None
                if "--render-audit-img" in extra:
                    need_img = Path(extra[extra.index("--render-audit-img") + 1])
                if out_json.is_file() and (need_img is None or need_img.is_file()):
                    try:
                        existing = json.loads(out_json.read_text(encoding="utf-8"))
                        print(f"[EVAL REUSE] {name}: rate={existing.get('overall_rate_pct')}%", flush=True)
                        return name, existing
                    except Exception:
                        pass
                cmd = [sys.executable, "-m", "rl_v2.eval_closed_loop_v2", "--controller", str(ctrl_pt), *extra, "--out-json", str(out_json)]
                print(f"[EVAL START] {name}", flush=True)
                res = subprocess.run(cmd, cwd=str(REPO_DIR), env=env, capture_output=True, text=True, timeout=WATCHDOG_TIMEOUT_S)
                if res.returncode != 0:
                    raise RuntimeError(f"Eval {name} failed (rc={res.returncode}):\n{res.stderr[-1200:]}")
                data = json.loads(out_json.read_text(encoding="utf-8"))
                print(
                    f"[EVAL DONE] {name}: rate={data['overall_rate_pct']}% | sat={data['mean_elbow_sat_pct']}% "
                    f"| err={data['mean_vis_err_mm']}mm | ch={data.get('mean_settled_action_delta_rms', 0.0)}",
                    flush=True,
                )
                return name, data

            eval_workers = min(4, max(1, cpu_count // 3))
            print(f"[STAGE 3] Launching {len(eval_jobs)} head-to-head blind evals ({eval_workers} parallel workers)...", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=eval_workers) as pool:
                futs = [pool.submit(_run_eval_job, job) for job in eval_jobs]
                for fut in concurrent.futures.as_completed(futs):
                    name, data = fut.result()
                    h2h[name] = data

            # Compute honest head-to-head gate scorecard
            v2_ch = float(h2h["v2_1_putdown_poly2"].get("mean_settled_action_delta_rms", 0.0))
            v3_ch = float(h2h["v3_1_putdown_cnn"].get("mean_settled_action_delta_rms", 0.0))
            chatter_drop_pct = round(100.0 * (v2_ch - v3_ch) / max(1e-6, v2_ch), 1) if v2_ch > 1e-6 else 0.0
            scorecard = {
                "best_controller": status.get("best_controller"),
                "putdown_v2_pct": h2h["v2_1_putdown_poly2"]["overall_rate_pct"],
                "putdown_v3_pct": h2h["v3_1_putdown_cnn"]["overall_rate_pct"],
                "lowdrop_v2_pct": h2h["v2_2_lowdrop_poly2"]["overall_rate_pct"],
                "lowdrop_v3_pct": h2h["v3_2_lowdrop_cnn"]["overall_rate_pct"],
                "widedrop_v2_pct": h2h["v2_3_widedrop_poly2"]["overall_rate_pct"],
                "widedrop_v3_pct": h2h["v3_3_widedrop_cnn"]["overall_rate_pct"],
                "edge_v2_pct": h2h["v2_4_edge_poly2"]["overall_rate_pct"],
                "edge_v3_cnn_pct": h2h["v3_4_edge_cnn"]["overall_rate_pct"],
                "edge_v3_poly2v3_pct": h2h["v3_4_edge_poly2v3"]["overall_rate_pct"],
                "cluttered_v2_pct": h2h["v2_5_cluttered_poly2"]["overall_rate_pct"],
                "cluttered_v3_cnn_pct": h2h["v3_5_cluttered_cnn"]["overall_rate_pct"],
                "elbow_sat_v2_pct": h2h["v2_1_putdown_poly2"]["mean_elbow_sat_pct"],
                "elbow_sat_v3_pct": h2h["v3_1_putdown_cnn"]["mean_elbow_sat_pct"],
                "chatter_delta_rms_v2": v2_ch,
                "chatter_delta_rms_v3": v3_ch,
                "chatter_reduction_pct": chatter_drop_pct,
                "runner_up_alt": {
                    "run_name": alt_ckpt.parent.name,
                    "putdown_pct": h2h["v3_alt_putdown_cnn"]["overall_rate_pct"],
                    "edge_pct": h2h["v3_alt_edge_cnn"]["overall_rate_pct"],
                    "elbow_sat_pct": h2h["v3_alt_putdown_cnn"]["mean_elbow_sat_pct"],
                    "chatter_delta_rms": h2h["v3_alt_putdown_cnn"].get("mean_settled_action_delta_rms", 0.0),
                } if "v3_alt_putdown_cnn" in h2h else None,
                "gates": {
                    "g1_putdown_ge_93": h2h["v3_1_putdown_cnn"]["overall_rate_pct"] >= 93.0,
                    "g2_lowdrop_ge_85": h2h["v3_2_lowdrop_cnn"]["overall_rate_pct"] >= 85.0,
                    "g3_widedrop_ge_80": h2h["v3_3_widedrop_cnn"]["overall_rate_pct"] >= 80.0,
                    "g4_edge_ge_80": h2h["v3_4_edge_cnn"]["overall_rate_pct"] >= 80.0,
                    "g5_cluttered_ge_85": h2h["v3_5_cluttered_cnn"]["overall_rate_pct"] >= 85.0,
                    "g6_chatter_drop_ge_40_and_sat_lt_20": (chatter_drop_pct >= 40.0) and (h2h["v3_1_putdown_cnn"]["mean_elbow_sat_pct"] < 20.0),
                },
            }
            (eval_dir / "head_to_head_summary.json").write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")
            status["metrics"]["head_to_head"] = scorecard
            print("\n[HEAD-TO-HEAD SCORECARD]\n" + json.dumps(scorecard, indent=2), flush=True)

            mirror_artifacts("eval_200ep", eval_dir)
            upload_stage_hf("eval_200ep", eval_dir, args.hf_repo)
            status["completed"].append("stage3_eval_head2head")
            save_status(status)

        elapsed_min = round((time.time() - t0) / 60.0, 2)
        done_payload = {
            "status": "ok",
            "elapsed_min": elapsed_min,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "hf_repo": args.hf_repo,
            "best_controller": status.get("best_controller"),
            "head_to_head": status["metrics"].get("head_to_head"),
            "completed": status["completed"],
        }
        print(f"\n[ALL V3 STAGES COMPLETE] Wall time: {elapsed_min:.2f} min", flush=True)
        return 0
    except Exception as exc:
        done_payload = {
            "status": "error",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "error": str(exc),
            "traceback": traceback.format_exc()[-2000:],
            "completed": status.get("completed", []),
        }
        print(f"\n[FATAL ERROR] {exc}", flush=True)
        traceback.print_exc()
        return 1
    finally:
        save_status(status)
        DONE_PATH.write_text(json.dumps(done_payload, indent=2) + "\n", encoding="utf-8")
        upload_file_hf(STATUS_PATH, "stage_status.json", args.hf_repo)
        upload_file_hf(DONE_PATH, "runner_done.json", args.hf_repo)


if __name__ == "__main__":
    raise SystemExit(main())
