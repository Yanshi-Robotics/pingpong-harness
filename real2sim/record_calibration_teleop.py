#!/usr/bin/env python3
"""Single-bus 30 Hz Real2Sim teleoperation recorder with full STS3215 telemetry and four-layer motor protection.

Why this script exists alongside standard `lerobot-record`:
  - Standard `lerobot-record` only reads `Present_Position`, omitting STS3215
    `Present_Load`, `Present_Current`, `Present_Voltage`, and `Present_Temperature`.
  - Linux serial ports cannot be shared across two processes without corrupting the
    half-duplex Feetech bus.
  - This script uses LeRobot 0.6.1 official drivers in ONE single 30 Hz loop, integrates
    `ArmSafetyGuard` + `AdaptiveGripperGuard` (preventing F6 stall burnout and wrist > 85 deg
    hard-stop excursions), and writes compact episode_*.npz + wrist/top MP4 videos.

Safety:
  - Always run `--dry-run` first (read-only: torque stays OFF, prints registers, voltage, temp,
    and checks both cameras).
  - Refuses to enable torque if Leader vs Follower joint mismatch > 15 deg.
  - Live thermal (>= 52 C warn / >= 58 C safe-stop) and 5 V brownout (< 4.5 V) monitoring.
  - Drop-proof teardown: prompts operator to return Leader slowly to Rest before disabling torque.
"""
from __future__ import annotations

import argparse
import json
import select
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from gripper_guard import (
    ALL_JOINTS,
    ArmSafetyConfig,
    ArmSafetyGuard,
    GripperGuardConfig,
    configure_safe_follower_registers,
    decode_present_current_ma,
    decode_present_load_pct,
    decode_present_velocity_raw,
    safe_disable_torque_all,
    safe_enable_torque_staggered,
)

REGISTER_SNAPSHOT_KEYS = (
    "Torque_Enable",
    "Status",
    "Operating_Mode",
    "P_Coefficient",
    "I_Coefficient",
    "D_Coefficient",
    "Torque_Limit",
    "Max_Torque_Limit",
    "Protection_Current",
    "Overload_Torque",
    "Present_Voltage",
    "Present_Temperature",
)


def _decode_signed_10bit(raw: int) -> float:
    """Feetech STS3215 Present_Load / Present_Velocity sign-magnitude encoding (bit 10 = sign)."""
    mag = int(raw) & 0x3FF
    return -float(mag) if (int(raw) & 0x400) else float(mag)


class _CamGrabber:
    """Background OpenCV frame grabber with exact monotonic capture timestamp and rotation."""

    def __init__(self, spec: dict) -> None:
        src = spec["index_or_path"]
        src = int(src) if str(src).isdigit() else str(src)
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(src)
        fourcc = spec.get("fourcc", "MJPG")
        if fourcc:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(spec.get("width", 640)))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(spec.get("height", 480)))
        self.cap.set(cv2.CAP_PROP_FPS, int(spec.get("fps", 30)))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera: {src}")
        self.rotation = int(spec.get("rotation", 0))
        self._stop = False
        self._lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._latest_t: float = 0.0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _rotate(self, frame: np.ndarray) -> np.ndarray:
        if self.rotation == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        if self.rotation == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if self.rotation == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def _loop(self) -> None:
        while not self._stop:
            ok, f = self.cap.read()
            t = time.perf_counter()
            if ok:
                rf = self._rotate(f)
                with self._lock:
                    self._latest_frame = rf
                    self._latest_t = t

    def read_latest(self) -> tuple[np.ndarray | None, float]:
        with self._lock:
            return (None if self._latest_frame is None else self._latest_frame.copy()), self._latest_t

    def close(self) -> None:
        self._stop = True
        self._thread.join(timeout=1.0)
        self.cap.release()


def _snapshot_registers(bus) -> dict[str, dict[str, int]]:
    snap: dict[str, dict[str, int]] = {}
    for reg in REGISTER_SNAPSHOT_KEYS:
        try:
            vals = bus.sync_read(reg, normalize=False)
            snap[reg] = {m: int(v) for m, v in vals.items()}
        except Exception as exc:
            snap[reg] = {"error": str(exc)}
    return snap


def _nonblocking_line() -> str | None:
    if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
        return sys.stdin.readline().strip().lower()
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Safe 30 Hz SO-101 Real2Sim calibration recorder with full STS3215 telemetry.")
    ap.add_argument("--follower-port", required=True)
    ap.add_argument("--leader-port", required=True)
    ap.add_argument("--follower-id", default="so101-follower")
    ap.add_argument("--leader-id", default="so101-leader")
    ap.add_argument("--follower-calibration-dir", required=True)
    ap.add_argument("--leader-calibration-dir", required=True)
    ap.add_argument("--cameras", type=Path, required=True, help="Path to cameras.json (wrist + top).")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for meta.json, episode_*.npz, *.mp4.")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--episode-s", type=float, default=60.0)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--kp", type=int, default=32, help="Arm F1-F5 P_Coefficient (default 32).")
    ap.add_argument("--kd", type=int, default=32, help="Arm F1-F5 D_Coefficient (default 32).")
    ap.add_argument("--gripper-kp", type=int, default=16, help="F6 gripper P_Coefficient (default 16, derated).")
    ap.add_argument("--gripper-torque-limit", type=int, default=300, help="F6 Torque_Limit 0..1000 (default 300 = 30%%).")
    ap.add_argument("--dry-run", action="store_true", help="Read-only preflight check: NO torque enabled, NO motor writes.")
    args = ap.parse_args()

    # Lazy import so `--help` and static analysis work without hardware extras
    from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
    from lerobot.robots.so_follower.so_follower import SO101Follower
    from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig
    from lerobot.teleoperators.so_leader.so_leader import SO101Leader

    cam_specs = json.loads(args.cameras.read_text(encoding="utf-8"))
    cams = {k: _CamGrabber(v) for k, v in cam_specs.items() if k in ("wrist", "top")}
    t0_wait = time.perf_counter()
    for name, grabber in cams.items():
        while grabber.read_latest()[0] is None:
            if time.perf_counter() - t0_wait > 5.0:
                for g in cams.values():
                    g.close()
                raise SystemExit(f"Camera '{name}' returned no frames within 5 s.")
            time.sleep(0.02)
    print(f"[OK] Cameras ready: {list(cams.keys())}")

    follower = SO101Follower(
        SO101FollowerConfig(
            port=args.follower_port,
            id=args.follower_id,
            calibration_dir=Path(args.follower_calibration_dir),
            use_degrees=True,
            disable_torque_on_disconnect=False,
            position_p_coefficient=args.kp,
            position_d_coefficient=args.kd,
        )
    )
    leader = SO101Leader(
        SO101LeaderConfig(
            port=args.leader_port,
            id=args.leader_id,
            calibration_dir=Path(args.leader_calibration_dir),
            use_degrees=True,
        )
    )

    guard = ArmSafetyGuard(ArmSafetyConfig(), GripperGuardConfig())
    try:
        leader.bus.connect()
        follower.bus.connect()
        pre_snap = _snapshot_registers(follower.bus)
        l_pos = leader.bus.sync_read("Present_Position")
        f_pos = follower.bus.sync_read("Present_Position")
        aligned, diffs = guard.check_pre_torque_alignment(l_pos, f_pos)
        volt = {m: round(v * 0.1, 2) for m, v in pre_snap.get("Present_Voltage", {}).items() if isinstance(v, int)}
        temp = {m: v for m, v in pre_snap.get("Present_Temperature", {}).items() if isinstance(v, int)}
        print(f"[PREFLIGHT] Voltage (V): {volt}")
        print(f"[PREFLIGHT] Temp   (C): {temp}")
        print(f"[PREFLIGHT] Leader - Follower diff (deg): {diffs} (aligned={aligned})")

        if args.dry_run:
            print("[DRY-RUN] Read-only check passed. Torque untouched. Exiting safely.")
            return

        if not aligned:
            raise SystemExit(
                f"[SAFETY STOP] Leader vs Follower mismatch > {guard.arm_cfg.max_align_diff_deg} deg: {diffs}. "
                "Align Leader to Follower's Rest posture before enabling torque."
            )

        # Safe register setup: read-before-write F1-F5 P=32/D=32, F6 derated P=16 Torque_Limit=300
        # Leaves torque OFF so safe_enable_torque_staggered latches Goal_Position with per-motor ACK first!
        applied_regs = configure_safe_follower_registers(
            follower.bus,
            arm_kp=args.kp,
            arm_kd=args.kd,
            gripper_kp=args.gripper_kp,
            gripper_kd=args.kd,
            gripper_torque_limit=args.gripper_torque_limit,
            enable_torque_on_exit=False,
        )
        safe_enable_torque_staggered(
            follower.bus,
            f_pos,
            gripper_torque_limit=args.gripper_torque_limit,
        )
        post_snap = _snapshot_registers(follower.bus)

        args.out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "fps": args.fps,
            "episodes_target": args.episodes,
            "applied_registers": applied_regs,
            "pre_snapshot": pre_snap,
            "post_snapshot": post_snap,
            "cameras": cam_specs,
            "joints": list(ALL_JOINTS),
        }
        (args.out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        prompts = [
            "Episode 1 (Full pick -> hover 3s -> gentle tilt -> level put-down)",
            "Episode 2 (Re-grasp -> 3-4 static holds >= 2s each -> level put-down)",
            "Episode 3 (Re-grasp -> 4-6 small +/-5 deg nudges + ball roll -> level put-down)",
        ]

        dt_target = 1.0 / args.fps
        ep_done = 0
        while ep_done < args.episodes:
            desc = prompts[ep_done] if ep_done < len(prompts) else f"Episode {ep_done + 1}"
            cmd_in = input(f"\nReady for {desc}. Press Enter to start (or 'q' to finish): ").strip().lower()
            if cmd_in == "q":
                break
            guard.reset()
            writers = {}
            for cname, grabber in cams.items():
                f0, _ = grabber.read_latest()
                assert f0 is not None
                h, w = f0.shape[:2]
                mp4_path = args.out_dir / f"episode_{ep_done + 1:03d}_{cname}.mp4"
                writers[cname] = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))

            buf: dict[str, list] = {
                k: []
                for k in (
                    "t_cmd_s",
                    "t_state_s",
                    "t_wrist_s",
                    "t_top_s",
                    "action_raw_deg",
                    "action_deg",
                    "state_deg",
                    "vel_raw",
                    "load_pct",
                    "current_ma",
                    "voltage_v",
                    "temp_c",
                    "gripper_locked",
                )
            }
            last_v = np.full(6, 5.0, dtype=np.float64)
            last_temp = np.full(6, 30.0, dtype=np.float64)
            t_ep0 = time.perf_counter()
            t_prev = t_ep0
            tick = 0
            rerecord = False
            print("Recording... press Enter to end episode early, 'r' + Enter to re-record.")

            try:
                while time.perf_counter() - t_ep0 < args.episode_s:
                    t_loop = time.perf_counter()
                    dt = t_loop - t_prev
                    t_prev = t_loop

                    l_dict = leader.bus.sync_read("Present_Position")
                    f_dict = follower.bus.sync_read("Present_Position")
                    t_state = time.perf_counter()
                    v_raw = follower.bus.sync_read("Present_Velocity", normalize=False)
                    ld_raw = follower.bus.sync_read("Present_Load", normalize=False)
                    cur_raw = follower.bus.sync_read("Present_Current", normalize=False)

                    load_vec = np.array([decode_present_load_pct(ld_raw[m]) for m in ALL_JOINTS], dtype=np.float64)
                    vel_vec = np.array([decode_present_velocity_raw(v_raw[m]) for m in ALL_JOINTS], dtype=np.float64)
                    cur_vec = np.array([decode_present_current_ma(cur_raw[m]) for m in ALL_JOINTS], dtype=np.float64)

                    if tick % 6 == 0:
                        vt = follower.bus.sync_read("Present_Voltage", normalize=False)
                        tp = follower.bus.sync_read("Present_Temperature", normalize=False)
                        last_v = np.array([float(vt[m]) * 0.1 for m in ALL_JOINTS], dtype=np.float64)
                        last_temp = np.array([float(tp[m]) for m in ALL_JOINTS], dtype=np.float64)

                    safe_cmd, status = guard.filter_action(
                        cmd=l_dict,
                        state=f_dict,
                        dt_s=dt,
                        gripper_load_pct=float(load_vec[5]),
                        temps_c={m: float(last_temp[i]) for i, m in enumerate(ALL_JOINTS)},
                        voltages_v={m: float(last_v[i]) for i, m in enumerate(ALL_JOINTS)},
                    )
                    t_cmd = time.perf_counter()
                    follower.bus.sync_write("Goal_Position", safe_cmd)

                    t_cam = {"wrist": 0.0, "top": 0.0}
                    for cname, grabber in cams.items():
                        frame, tf = grabber.read_latest()
                        t_cam[cname] = tf
                        if frame is not None:
                            writers[cname].write(frame)

                    buf["t_cmd_s"].append(t_cmd)
                    buf["t_state_s"].append(t_state)
                    buf["t_wrist_s"].append(t_cam["wrist"])
                    buf["t_top_s"].append(t_cam["top"])
                    buf["action_raw_deg"].append([float(l_dict[m]) for m in ALL_JOINTS])
                    buf["action_deg"].append([float(safe_cmd[m]) for m in ALL_JOINTS])
                    buf["state_deg"].append([float(f_dict[m]) for m in ALL_JOINTS])
                    buf["vel_raw"].append(vel_vec)
                    buf["load_pct"].append(load_vec)
                    buf["current_ma"].append(cur_vec)
                    buf["voltage_v"].append(last_v.copy())
                    buf["temp_c"].append(last_temp.copy())
                    buf["gripper_locked"].append(bool(status.gripper_locked))

                    if tick % 30 == 0:
                        print(
                            f"  t={t_loop - t_ep0:4.1f}s | maxT={last_temp.max():4.1f}C | minV={last_v.min():4.2f}V | "
                            f"peakLoad={np.max(np.abs(load_vec)):4.1f}% | F6_lock={status.gripper_locked}",
                            flush=True,
                        )
                    if status.thermal_stop:
                        print(f"[SAFETY STOP] {status.messages}. Ending episode early.", flush=True)
                        break
                    line = _nonblocking_line()
                    if line is not None:
                        if line == "r":
                            rerecord = True
                        break
                    tick += 1
                    sleep_s = dt_target - (time.perf_counter() - t_loop)
                    if sleep_s > 0:
                        time.sleep(sleep_s)
            finally:
                for w in writers.values():
                    w.release()

            if rerecord:
                print("Discarding and re-recording this episode...")
                continue

            npz_path = args.out_dir / f"episode_{ep_done + 1:03d}.npz"
            np.savez_compressed(npz_path, **{k: np.asarray(v) for k, v in buf.items()})
            print(f"[SAVED] {npz_path} ({len(buf['t_state_s'])} frames)")
            ep_done += 1

        input("\n[SAFE TEARDOWN] Slowly return Leader to Rest pose so Follower rests on desk, then press Enter to disable torque: ")
        failed_off = safe_disable_torque_all(follower.bus)
        if failed_off:
            print(f"[WARN] Some motors failed torque-off: {failed_off}", flush=True)
        else:
            print("[OK] Torque disabled safely.")
    finally:
        for g in cams.values():
            g.close()
        try:
            leader.bus.disconnect()
        except Exception:
            pass
        try:
            follower.bus.disconnect(False)
        except Exception:
            pass


if __name__ == "__main__":
    main()
