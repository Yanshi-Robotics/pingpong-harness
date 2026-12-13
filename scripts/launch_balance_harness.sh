#!/usr/bin/env bash
# Cross-platform Unix (Linux / macOS) one-command launcher for the
# SO-101 5V RL Ping-Pong Balance Test Harness (default: STANDBY @ http://127.0.0.1:8180)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 1. Resolve Python interpreter in standard open-source priority order:
#    HARNESS_PYTHON -> active $VIRTUAL_ENV -> active $CONDA_PREFIX -> repo .venv
#    -> repo real2sim/.venv -> sibling VLA .venv -> legacy balance/.venv -> system python3
#    Skips empty/incomplete venvs automatically so a stray bare .venv never blocks launch.
has_core_deps() {
  "$1" -c "import mujoco, cv2, torch, numpy" >/dev/null 2>&1
}

resolve_python() {
  local cand=""
  local first_existing=""
  if [[ -n "${HARNESS_PYTHON:-}" ]] && [[ -x "${HARNESS_PYTHON}" ]]; then
    echo "${HARNESS_PYTHON}"
    return 0
  fi
  if [[ -n "${VIRTUAL_ENV:-}" ]] && [[ -x "${VIRTUAL_ENV}/bin/python" ]]; then
    if has_core_deps "${VIRTUAL_ENV}/bin/python"; then
      echo "${VIRTUAL_ENV}/bin/python"
      return 0
    fi
    first_existing="${VIRTUAL_ENV}/bin/python"
  fi
  if [[ -n "${CONDA_PREFIX:-}" ]] && [[ -x "${CONDA_PREFIX}/bin/python" ]]; then
    if has_core_deps "${CONDA_PREFIX}/bin/python"; then
      echo "${CONDA_PREFIX}/bin/python"
      return 0
    fi
    [[ -z "$first_existing" ]] && first_existing="${CONDA_PREFIX}/bin/python"
  fi
  for cand in \
    "$REPO_ROOT/.venv/bin/python" \
    "$REPO_ROOT/real2sim/.venv/bin/python" \
    "$REPO_ROOT/../Lets-Build-Robots-S1-SO101-VLA/.venv/bin/python" \
    "$REPO_ROOT/balance/.venv/bin/python"; do
    if [[ -x "$cand" ]]; then
      if has_core_deps "$cand"; then
        echo "$cand"
        return 0
      fi
      [[ -z "$first_existing" ]] && first_existing="$cand"
    fi
  done
  if [[ -n "$first_existing" ]]; then
    echo "$first_existing"
    return 0
  fi
  command -v python3 || echo "python3"
}

PY="$(resolve_python)"

# 2. Verify minimal runtime imports up-front so users get an actionable install hint
if ! "$PY" -c "import mujoco, cv2, torch, numpy" >/dev/null 2>&1; then
  echo "[HARNESS] Missing Python runtime dependencies in: $PY" >&2
  echo "[HARNESS] Install the package first:" >&2
  echo "  uv sync                     # or: python3 -m venv .venv && .venv/bin/pip install -e ." >&2
  echo "  uv sync --extra hardware    # add physical SO-101 LeRobot driver" >&2
  exit 1
fi

# 3. Auto-select MUJOCO_GL unless user explicitly set it
if [[ -z "${MUJOCO_GL:-}" ]]; then
  OS_NAME="$(uname -s)"
  if [[ "$OS_NAME" == "Linux" ]]; then
    if MUJOCO_GL=egl "$PY" -c "import mujoco; ctx = mujoco.GLContext(64, 64); ctx.free()" >/dev/null 2>&1; then
      export MUJOCO_GL="egl"
    else
      export MUJOCO_GL="osmesa"
    fi
  fi
  # On macOS (Darwin), leave MUJOCO_GL unset so MuJoCo uses native CGL/Cocoa.
fi

echo "[HARNESS] Python    : $PY"
echo "[HARNESS] MUJOCO_GL : ${MUJOCO_GL:-<native/default>}"

cd "$REPO_ROOT"
exec "$PY" -m rl_v2.harness.app "$@"
