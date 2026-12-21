#!/usr/bin/env python3
"""CLI entrypoint for the SO-101 5 V RL Ping-Pong Balancing Test Harness (`--mode sim|real`).

Examples:
  # 1. Zero-hardware interactive MuJoCo sandbox (http://127.0.0.1:8180)
  python -m rl_v2.harness.app --mode sim

  # 2. Real hardware read-only preflight (cameras + ball tracking + voltage/temp, NO motor writes)
  python -m rl_v2.harness.app --mode real --dry-run --cameras configs/cameras.json

  # 3. Real hardware interactive test (Teleop -> HOLD -> RUN RL -> Auto-HOLD on drop -> Safe Torque OFF)
  python -m rl_v2.harness.app --mode real --cameras configs/cameras.json \
      --follower-port /dev/ttyACM0 --leader-port /dev/ttyACM1
"""
from __future__ import annotations

import argparse
import signal
import sys
import threading
from pathlib import Path

from rl_v2 import __version__ as APP_VERSION
from rl_v2.harness.config import (
    HarnessConfig,
    default_follower_port,
    default_leader_port,
    resolve_runtime_mapper_type,
    resolve_runtime_weights_dir,
)
from rl_v2.harness.manager import HarnessSessionManager
from rl_v2.harness.server import HarnessHTTPServer


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Interactive Sim & Real 5 V RL Ping-Pong Balance Test Harness.")
    p.add_argument("--version", action="version", version=f"so101-balance-harness {APP_VERSION}")
    p.add_argument(
        "--mode",
        choices=["standby", "sim", "real"],
        default="standby",
        help="standby (default) = unified dashboard waiting for SIM/REAL selection & system check; sim = direct MuJoCo sandbox; real = direct physical SO-101",
    )
    p.add_argument("--dry-run", action="store_true", help="[real] Read-only check: NO torque enabled, NO motor writes")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8180)
    p.add_argument(
        "--weights-dir",
        type=Path,
        default=None,
        help="Override weights directory (default: auto-prefer local V3 Quiet-5V if present, else bundled rl_v2/weights V2.1)",
    )
    p.add_argument("--juggle-weights-dir", type=Path, default=None, help="Optional isolated directory containing controller_juggle_v1.pt")
    p.add_argument(
        "--mapper",
        choices=["auto", "poly2", "mlp", "cnn_v3"],
        default="auto",
        help="Vision mapper (default: auto -> cnn_v3 if vision_net_v3.pt is present locally, else poly2)",
    )
    p.add_argument("--cnn-thresh", type=float, default=0.85, help="Ball detection probability threshold for VisionNet V3 (--mapper cnn_v3)")
    p.add_argument("--prepare-method", choices=["manual", "teleop"], default="teleop", help="Default Prepare Mode entry: teleop (Leader-assisted, default) or legacy manual")
    p.add_argument("--rl-task", choices=["balance", "juggle"], default="balance", help="Default RL Mode task: balance (V3) or juggle (5-15 cm)")
    p.add_argument("--session-dir", type=Path, default=None, help="Custom output directory for runs")
    p.add_argument("--auto-stop-10s", action="store_true", help="Automatically return to HOLD upon hitting 10.0 s")
    p.add_argument("--max-rl-s", type=float, default=30.0, help="Max continuous RL seconds before auto-HOLD")

    # Hardware args
    p.add_argument("--follower-port", default=default_follower_port())
    p.add_argument("--leader-port", default=default_leader_port(), help="Pass empty string '' to run without Leader arm")
    p.add_argument("--follower-id", default="so101-follower")
    p.add_argument("--leader-id", default="so101-leader")
    p.add_argument("--follower-calibration-dir", type=Path, default=None)
    p.add_argument("--leader-calibration-dir", type=Path, default=None)
    p.add_argument("--cameras", type=Path, default=None, help="Path to cameras.json (wrist + optional top)")
    p.add_argument("--kp", type=int, default=32)
    p.add_argument("--kd", type=int, default=32)
    p.add_argument("--gripper-kp", type=int, default=16)
    p.add_argument("--gripper-torque-limit", type=int, default=300)

    # Sim sandbox args
    p.add_argument("--sim-start-pose", choices=["rest", "ready"], default="rest", help="Initial Sim arm pose: rest (free paddle on desk) or ready (already holding paddle)")
    p.add_argument("--sim-dr-scale", type=float, default=0.0)
    p.add_argument("--sim-latency", type=int, default=2)
    p.add_argument("--sim-seed", type=int, default=777001)
    return p


def main(argv: list[str] | None = None) -> None:
    a = build_arg_parser().parse_args(argv)
    resolved_weights_dir = resolve_runtime_weights_dir(a.weights_dir)
    resolved_mapper = resolve_runtime_mapper_type(a.mapper, weights_dir=resolved_weights_dir)
    cfg = HarnessConfig(
        mode=a.mode,
        dry_run=bool(a.dry_run),
        host=a.host,
        port=int(a.port),
        weights_dir=resolved_weights_dir,
        juggle_weights_dir=a.juggle_weights_dir,
        mapper_type=resolved_mapper,
        cnn_ball_thresh=float(a.cnn_thresh),
        prepare_method=str(a.prepare_method),
        rl_task_mode=str(a.rl_task),
        session_dir=a.session_dir,
        auto_stop_at_10s=bool(a.auto_stop_10s),
        max_rl_s=float(a.max_rl_s),
        follower_port=a.follower_port,
        leader_port=a.leader_port,
        follower_id=a.follower_id,
        leader_id=a.leader_id,
        follower_calibration_dir=a.follower_calibration_dir,
        leader_calibration_dir=a.leader_calibration_dir,
        cameras_json=a.cameras,
        arm_kp=int(a.kp),
        arm_kd=int(a.kd),
        gripper_kp=int(a.gripper_kp),
        gripper_torque_limit=int(a.gripper_torque_limit),
        sim_start_pose=str(a.sim_start_pose),
        sim_dr_scale=float(a.sim_dr_scale),
        sim_latency=int(a.sim_latency),
        sim_seed=int(a.sim_seed),
    )

    backend = HarnessSessionManager(cfg)
    backend.start()
    server = HarnessHTTPServer((cfg.host, cfg.port), backend)

    _shutting_down = False

    def _shutdown(signum=None, frame=None):
        nonlocal _shutting_down
        if _shutting_down:
            return
        _shutting_down = True
        print("\n[HARNESS] Shutting down HTTP server & flushing async recorder...", flush=True)
        # Must call server.shutdown() from a helper thread to avoid deadlocking serve_forever() on main thread!
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(f"============================================================", flush=True)
    print(f"  SO-101 5V RL Ping-Pong Balance Harness v{APP_VERSION} ({cfg.mode.upper()}{' DRY-RUN' if cfg.dry_run else ''})", flush=True)
    print(f"  Web UI      : http://{cfg.host}:{cfg.port}/", flush=True)
    print(f"  Weights     : {cfg.weights_dir} (mapper={cfg.mapper_type})", flush=True)
    if cfg.mode == "standby":
        print(f"  Status      : STANDBY (zero serial/camera held — select SIM or REAL in browser)", flush=True)
    else:
        print(f"  Session Dir : {backend.session_dir}", flush=True)
    print(f"  Press Ctrl+C to stop safely.", flush=True)
    print(f"============================================================", flush=True)

    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        server.server_close()
        backend.stop()
        print("[HARNESS] Stopped cleanly.", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
