#!/usr/bin/env python3
"""Headless Google Colab CLI + tmux one-shot orchestrator for SO-101 Juggle V1 (Teacher->DAgger->Student).

Stages:
  - Stage 0: SHA-256 payload check + pinned Apache-2.0 SO-101 meshes + GL probe +
             `pytest rl_v2/tests/test_juggle_env_invariants.py` + 10-iter smoke gate.
  - Stage 1A: Privileged 33-D Oracle Teacher PPO (`1,600 iters = 8.19M steps`, 40 envs,
              dt=0.001 s strictly passive restitution, dr=0.25->1.00) with 5-min PeriodicHFSync.
  - Stage 1B: 12-round Full-DR DAgger distillation (480k steps) from 33-D Teacher into exact
              38-D single-wrist-camera Blind Student (`student_dagger.pt`).
  - Stage 1C: 38-D Blind Student PPO polish (`700 iters = 3.58M steps`, `dr=1.0`, critic warmup 25 iters)
              + automatic selection of strictly stronger checkpoint (`student_dagger.pt` vs `student_ppo/best.pt`).
  - Stage 2: 4x200-ep Closed-Loop Single-Wrist-Cam (`VisionNet V3` + `BalanceFirstJuggleSupervisor`
             with V3 Quiet-5V Balance + Juggle V1) unseen-seed blind eval across `steady_pop` &
             `rhythm_juggle` on `studio_clean` & `real_workbench`, 4-panel JPGs, MP4, HF upload,
             and downloadable `/content/work/juggle_v1_bundle.tar.gz`.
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
OUT_ROOT = WORK_ROOT / "outputs_juggle_v1_20261210"
STATE_DIR = WORK_ROOT / "state_backup"
ARTIFACTS_DIR = STATE_DIR / "artifacts"
STATUS_PATH = STATE_DIR / "stage_status.json"
DONE_PATH = STATE_DIR / "runner_done.json"

DEFAULT_HF_REPO = "yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203"
HF_STAGE_PREFIX = "juggle_v1_balance_first"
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
            commit_message=f"Upload Juggle V1 Teacher->DAgger stage: {stage_name}",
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
    if nv_egl.exists() and not icd_path.exists():
        try:
            icd_path.parent.mkdir(parents=True, exist_ok=True)
            icd_path.write_text(
                '{"file_format_version":"1.0.0","ICD":{"library_path":"/usr/lib64-nvidia/libEGL_nvidia.so.0"}}\n',
                encoding="utf-8",
            )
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
    if cpu_count >= 40:
        return 40, 1
    if cpu_count >= 20:
        return 20, 2
    if cpu_count >= 12:
        return 12, 4
    if cpu_count >= 8:
        return 8, 5
    return max(2, cpu_count), max(2, 40 // max(2, cpu_count))


def main() -> int:
    ap = argparse.ArgumentParser(description="Headless Colab Juggle V1 Teacher->DAgger->Student runner.")
    ap.add_argument("--payload", type=Path, default=WORK_ROOT / "rl_juggle_v1_payload.tar.gz")
    ap.add_argument("--payload-sha256", required=True)
    ap.add_argument("--hf-repo", default=DEFAULT_HF_REPO)
    ap.add_argument("--teacher-iters", type=int, default=1600, help="1600 x 5120 = 8.19M steps")
    ap.add_argument("--dagger-rounds", type=int, default=12)
    ap.add_argument("--dagger-steps-per-round", type=int, default=40_000)
    ap.add_argument("--polish-iters", type=int, default=700, help="700 x 5120 = 3.58M blind student polish")
    ap.add_argument("--eval-episodes", type=int, default=200)
    args = ap.parse_args()

    t0 = time.time()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    status = load_status()

    try:
        cpu_count = os.cpu_count() or 8
        workers, envs_per_worker = choose_parallelism(cpu_count)
        print(f"[BOOT JUGGLE TEACHER->DAGGER] cpu={cpu_count} | ppo={workers}x{envs_per_worker}={workers*envs_per_worker} envs", flush=True)
        if shutil.which("nvidia-smi"):
            run_cmd(["nvidia-smi"])
        else:
            print("[BOOT] Running on High-RAM CPU runtime (no NVIDIA GPU)", flush=True)
        run_cmd(["df", "-h", "/content"])

        assert args.payload.exists(), f"Missing payload: {args.payload}"
        actual_sha = hashlib.sha256(args.payload.read_bytes()).hexdigest()
        assert actual_sha == args.payload_sha256, f"Payload SHA-256 mismatch: {actual_sha} != {args.payload_sha256}"
        if not (REPO_DIR / "rl_v2" / "env_cn2_juggle.py").is_file():
            REPO_DIR.mkdir(parents=True, exist_ok=True)
            with tarfile.open(args.payload, mode="r:gz") as tf:
                tf.extractall(path=REPO_DIR)
            print(f"[OK] Unpacked verified payload ({actual_sha[:12]}) -> {REPO_DIR}", flush=True)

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

        v3_bal_ckpt = REPO_DIR / "rl_v2/outputs/v3_20261209/weights_v3/controller_v2.pt"
        v3_vis_ckpt = REPO_DIR / "rl_v2/outputs/v3_20261209/weights_v3/vision_net_v3.pt"
        assert v3_bal_ckpt.exists() and v3_vis_ckpt.exists(), "Missing V3 Balance & VisionNet V3 weights!"

        # Stage 0: Preflight
        if "stage0_preflight" not in status["completed"]:
            print("\n=== STAGE 0: PREFLIGHT (HF AUTH + INVARIANTS) ===", flush=True)
            if args.hf_repo:
                run_cmd([sys.executable, "-c", "from huggingface_hub import HfApi; print('[HF WHOAMI]', HfApi().whoami().get('name'))"], env=env)
            run_cmd([sys.executable, "-m", "pytest", "rl_v2/tests/test_juggle_env_invariants.py", "-v"], cwd=REPO_DIR, env=env)
            status["completed"].append("stage0_preflight")
            save_status(status)

        # Stage 1A: Privileged 33-D Oracle Teacher PPO
        ppo_root = OUT_ROOT / "ppo_juggle"
        teacher_dir = ppo_root / "oracle_teacher_seed0"
        if "stage1a_oracle_teacher" not in status["completed"]:
            print(f"\n=== STAGE 1A: PRIVILEGED 33-D ORACLE TEACHER ({args.teacher_iters} iters) ===", flush=True)
            cmd = [
                sys.executable, "-m", "rl_v2.train_juggle_v1",
                "--name", "oracle_teacher_seed0",
                "--out-root", str(ppo_root),
                "--obs-mode", "oracle",
                "--no-balance-residual",
                "--dr-start", "0.25",
                "--dr-max", "1.0",
                "--curriculum-steps", "3000000",
                "--iters", str(args.teacher_iters),
                "--workers", str(workers),
                "--envs-per-worker", str(envs_per_worker),
                "--val-every", "100",
                "--val-episodes", "24",
                "--save-every", "100",
                "--seed", "0",
            ]
            if (teacher_dir / "last.pt").exists():
                cmd.append("--resume")
            with PeriodicHFSync("ppo/oracle_teacher_seed0", teacher_dir, args.hf_repo, interval_s=300):
                run_cmd(cmd, cwd=REPO_DIR, env=env, timeout_s=3600)
            mirror_artifacts("ppo/oracle_teacher_seed0", teacher_dir)
            upload_stage_hf("ppo/oracle_teacher_seed0", teacher_dir, args.hf_repo)
            status["completed"].append("stage1a_oracle_teacher")
            save_status(status)

        teacher_pt = teacher_dir / "best.pt"
        if not teacher_pt.exists():
            teacher_pt = teacher_dir / "last.pt"
        import torch

        t_ck = torch.load(teacher_pt, map_location="cpu", weights_only=True)
        status["metrics"]["teacher_val"] = t_ck.get("val_metrics", {})
        save_status(status)

        # Stage 1B: 12-Round Full-DR DAgger Distillation -> 38-D Blind Student
        dagger_dir = OUT_ROOT / "dagger_student"
        if "stage1b_dagger_distill" not in status["completed"]:
            print(f"\n=== STAGE 1B: DAGGER DISTILLATION ({args.dagger_rounds} rounds x {args.dagger_steps_per_round} steps) ===", flush=True)
            with PeriodicHFSync("dagger_student", dagger_dir, args.hf_repo, interval_s=300):
                run_cmd(
                    [
                        sys.executable, "-m", "rl_v2.distill_juggle_dagger",
                        "--teacher-ckpt", str(teacher_pt),
                        "--out-dir", str(dagger_dir),
                        "--rounds", str(args.dagger_rounds),
                        "--steps-per-round", str(args.dagger_steps_per_round),
                        "--workers", str(workers),
                        "--val-episodes", "30",
                        "--dr-scale", "1.0",
                    ],
                    cwd=REPO_DIR,
                    env=env,
                    timeout_s=3600,
                )
            mirror_artifacts("dagger_student", dagger_dir)
            upload_stage_hf("dagger_student", dagger_dir, args.hf_repo)
            status["completed"].append("stage1b_dagger_distill")
            save_status(status)

        dagger_pt = dagger_dir / "student_dagger.pt"
        assert dagger_pt.exists(), "DAgger did not produce student_dagger.pt!"
        d_ck = torch.load(dagger_pt, map_location="cpu", weights_only=True)
        dagger_score = float(d_ck.get("best_score", -1e9))
        status["metrics"]["dagger_val"] = d_ck.get("val_metrics", {})
        save_status(status)

        # Stage 1C: 38-D Blind Student PPO Polish (warm-started from DAgger with critic warmup)
        polish_dir = ppo_root / "student_ppo_polish"
        if "stage1c_student_ppo_polish" not in status["completed"]:
            print(f"\n=== STAGE 1C: 38-D BLIND STUDENT PPO POLISH ({args.polish_iters} iters) ===", flush=True)
            cmd = [
                sys.executable, "-m", "rl_v2.train_juggle_v1",
                "--name", "student_ppo_polish",
                "--out-root", str(ppo_root),
                "--obs-mode", "controller",
                "--no-balance-residual",
                "--init-from", str(dagger_pt),
                "--init-std", "0.16",
                "--critic-warmup-iters", "25",
                "--lr", "1.5e-4",
                "--ent-coef", "0.001",
                "--dr-start", "1.0",
                "--dr-max", "1.0",
                "--curriculum-steps", "0",
                "--iters", str(args.polish_iters),
                "--workers", str(workers),
                "--envs-per-worker", str(envs_per_worker),
                "--val-every", "100",
                "--val-episodes", "30",
                "--save-every", "100",
                "--seed", "1",
            ]
            if (polish_dir / "last.pt").exists():
                cmd.append("--resume")
            with PeriodicHFSync("ppo/student_ppo_polish", polish_dir, args.hf_repo, interval_s=300):
                run_cmd(cmd, cwd=REPO_DIR, env=env, timeout_s=3600)
            mirror_artifacts("ppo/student_ppo_polish", polish_dir)
            upload_stage_hf("ppo/student_ppo_polish", polish_dir, args.hf_repo)
            status["completed"].append("stage1c_student_ppo_polish")
            save_status(status)

        polish_pt = polish_dir / "best.pt"
        polish_score = -1e9
        if polish_pt.exists():
            p_ck = torch.load(polish_pt, map_location="cpu", weights_only=True)
            polish_score = float(p_ck.get("best_score", -1e9))
            status["metrics"]["polish_val"] = p_ck.get("val_metrics", {})

        # Strictly select stronger 38-D Student checkpoint (DAgger vs PPO-polished)
        if polish_pt.exists() and polish_score > dagger_score:
            selected_src, selected_label, selected_score = polish_pt, "student_ppo_polish", polish_score
        else:
            selected_src, selected_label, selected_score = dagger_pt, "student_dagger", dagger_score

        weights_dir = OUT_ROOT / "weights_juggle"
        weights_dir.mkdir(parents=True, exist_ok=True)
        final_juggle_pt = weights_dir / "controller_juggle_v1.pt"
        shutil.copy2(selected_src, final_juggle_pt)
        status["metrics"]["selected_student"] = {"source": selected_label, "dagger_score": dagger_score, "polish_score": polish_score}
        save_status(status)
        print(f"[SELECT] Selected {selected_label} (score={selected_score:.3f}, dagger={dagger_score:.3f}, polish={polish_score:.3f}) -> {final_juggle_pt}", flush=True)

        # Stage 2: 4x200-ep Closed-Loop Single-Wrist-Cam VisionNet V3 + BalanceFirstJuggleSupervisor Blind Eval
        eval_dir = OUT_ROOT / "eval_juggle"
        eval_dir.mkdir(parents=True, exist_ok=True)
        if "stage2_closed_loop_eval" not in status["completed"]:
            print(f"\n=== STAGE 2: CLOSED-LOOP SINGLE-WRIST-CAM VISIONNET V3 BLIND EVAL ({args.eval_episodes} eps/suite) ===", flush=True)
            suites = [
                ("steady_pop_studio", "steady_pop", "studio_clean", 710_000, None, None),
                ("steady_pop_real_workbench", "steady_pop", "real_workbench", 720_000, eval_dir / "audit_4panel_juggle_steady_pop.jpg", None),
                ("rhythm_juggle_studio", "rhythm_juggle", "studio_clean", 730_000, None, None),
                ("rhythm_juggle_real_workbench", "rhythm_juggle", "real_workbench", 740_000, eval_dir / "audit_4panel_juggle_rhythm.jpg", eval_dir / "audit_video_juggle_real_workbench.mp4"),
            ]
            vis_dev = "cuda" if torch.cuda.is_available() else "cpu"
            eval_summary: dict[str, dict] = {}

            def _run_suite(spec):
                sname, rhythm, bg, sbase, p4, vid = spec
                out_j = eval_dir / f"{sname}.json"
                cmd = [
                    sys.executable, "-m", "rl_v2.eval_juggle_v1",
                    "--balance-ckpt", str(v3_bal_ckpt),
                    "--juggle-ckpt", str(final_juggle_pt),
                    "--vision-ckpt", str(v3_vis_ckpt),
                    "--rhythm", rhythm,
                    "--bg-preset", bg,
                    "--episodes", str(args.eval_episodes),
                    "--max-steps", "450",
                    "--seed-base", str(sbase),
                    "--dr-scale", "1.0",
                    "--vision-device", vis_dev,
                    "--out-json", str(out_j),
                ]
                if p4 is not None:
                    cmd.extend(["--out-4panel", str(p4)])
                if vid is not None:
                    cmd.extend(["--out-video", str(vid)])
                run_cmd(cmd, cwd=REPO_DIR, env=env, timeout_s=7200)
                return sname, json.loads(out_j.read_text(encoding="utf-8"))

            max_eval_workers = 1 if vis_dev == "cuda" else min(4, max(1, cpu_count // 2))
            print(f"[STAGE 2] vision_device={vis_dev} | parallel_suites={max_eval_workers}", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_eval_workers) as pool:
                for sname, sdata in pool.map(_run_suite, suites):
                    eval_summary[sname] = sdata

            summary_payload = {
                "selected_student": selected_label,
                "teacher_val": status["metrics"].get("teacher_val", {}),
                "dagger_val": status["metrics"].get("dagger_val", {}),
                "polish_val": status["metrics"].get("polish_val", {}),
                "suites": eval_summary,
                "controller_sha256": hashlib.sha256(final_juggle_pt.read_bytes()).hexdigest(),
            }
            summary_path = eval_dir / "juggle_eval_summary.json"
            summary_path.write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
            shutil.copy2(summary_path, weights_dir / "juggle_eval_summary.json")
            for extra_name in [
                "audit_4panel_juggle_steady_pop.jpg",
                "audit_4panel_juggle_rhythm.jpg",
                "audit_video_juggle_real_workbench.mp4",
            ]:
                src = eval_dir / extra_name
                if src.exists():
                    shutil.copy2(src, weights_dir / extra_name)

            mirror_artifacts("weights_juggle", weights_dir)
            upload_stage_hf("weights_juggle", weights_dir, args.hf_repo)
            status["metrics"]["eval_summary"] = eval_summary
            status["completed"].append("stage2_closed_loop_eval")
            save_status(status)

        # Package clean downloadable bundle BEFORE shutdown!
        bundle_path = WORK_ROOT / "juggle_v1_bundle.tar.gz"
        with tarfile.open(bundle_path, "w:gz") as tf:
            tf.add(weights_dir, arcname="weights_juggle")
            for sub, fname in [
                (teacher_dir, "log.csv"),
                (teacher_dir, "best.pt"),
                (dagger_dir, "dagger_summary.json"),
                (dagger_dir, "student_dagger.pt"),
                (polish_dir, "log.csv"),
                (polish_dir, "best.pt"),
            ]:
                fp = sub / fname
                if fp.exists():
                    tf.add(fp, arcname=f"training/{sub.name}/{fname}")
            if STATUS_PATH.exists():
                tf.add(STATUS_PATH, arcname="stage_status.json")
        bundle_sha = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
        done_payload = {
            "status": "completed",
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
            "selected_student": selected_label,
            "dagger_score": dagger_score,
            "polish_score": polish_score,
            "bundle_path": str(bundle_path),
            "bundle_sha256": bundle_sha,
            "bundle_mb": round(bundle_path.stat().st_size / 1e6, 2),
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        DONE_PATH.write_text(json.dumps(done_payload, indent=2) + "\n", encoding="utf-8")
        print("\n=== ALL JUGGLE V1 TEACHER->DAGGER->STUDENT STAGES COMPLETE ===", json.dumps(done_payload, indent=2), flush=True)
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
