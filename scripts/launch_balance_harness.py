#!/usr/bin/env python3
"""Universal cross-platform launcher (Linux / macOS / Windows) for SO-101 5V RL Balance Harness.

Usage:
  python scripts/launch_balance_harness.py
  python scripts/launch_balance_harness.py --mode sim --leader-port ""
  python scripts/launch_balance_harness.py --port 8181
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _venv_python(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _has_core_deps(python_exe: str) -> bool:
    try:
        res = subprocess.run(
            [python_exe, "-c", "import mujoco, cv2, torch, numpy"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
            check=False,
        )
        return res.returncode == 0
    except Exception:
        return False


def discover_python_executable(
    repo_root: Path = REPO_ROOT,
    env: dict[str, str] | None = None,
    *,
    verify_imports: bool = False,
) -> str:
    """Resolve Python executable in portable open-source priority order.

    When `verify_imports=True`, skips bare/empty venvs that lack core runtime packages
    (`mujoco, cv2, torch, numpy`) and continues checking downstream candidate venvs.
    """
    e = os.environ if env is None else env
    explicit = (e.get("HARNESS_PYTHON") or "").strip()
    if explicit and Path(explicit).is_file():
        return explicit

    candidates: list[Path] = []
    for var in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        base = (e.get(var) or "").strip()
        if base:
            candidates.append(_venv_python(Path(base)))

    candidates.extend(
        [
            _venv_python(repo_root / ".venv"),
            _venv_python(repo_root / "real2sim" / ".venv"),
            _venv_python(repo_root.parent / "Lets-Build-Robots-S1-SO101-VLA" / ".venv"),
            _venv_python(repo_root / "balance" / ".venv"),
        ]
    )

    first_existing: str | None = None
    for cand in candidates:
        if cand.is_file():
            s = str(cand)
            if first_existing is None:
                first_existing = s
            if (not verify_imports) or _has_core_deps(s):
                return s
    return first_existing or sys.executable


def detect_mujoco_gl(python_exe: str, platform: str = sys.platform, env: dict[str, str] | None = None) -> str | None:
    """Choose MUJOCO_GL automatically on Linux (egl -> osmesa); leave native default on macOS/Windows."""
    e = os.environ if env is None else env
    if (e.get("MUJOCO_GL") or "").strip():
        return e["MUJOCO_GL"].strip()
    if not platform.startswith("linux"):
        return None
    probe_env = dict(e)
    probe_env["MUJOCO_GL"] = "egl"
    res = subprocess.run(
        [python_exe, "-c", "import mujoco; ctx = mujoco.GLContext(64, 64); ctx.free()"],
        env=probe_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=10,
        check=False,
    )
    return "egl" if res.returncode == 0 else "osmesa"


def main(argv: list[str] | None = None) -> int:
    py = discover_python_executable(verify_imports=True)
    if not _has_core_deps(py):
        print(f"[HARNESS] Missing core dependencies in: {py}", file=sys.stderr)
        print("[HARNESS] Run `uv sync` or `pip install -e .` inside the repository first.", file=sys.stderr)
        return 1

    run_env = dict(os.environ)
    gl = detect_mujoco_gl(py, env=run_env)
    if gl:
        run_env["MUJOCO_GL"] = gl
    print(f"[HARNESS] Python    : {py}", flush=True)
    print(f"[HARNESS] MUJOCO_GL : {gl or '<native/default>'}", flush=True)

    cmd = [py, "-m", "rl_v2.harness.app", *(sys.argv[1:] if argv is None else argv)]
    return subprocess.call(cmd, cwd=str(REPO_ROOT), env=run_env)


if __name__ == "__main__":
    raise SystemExit(main())
