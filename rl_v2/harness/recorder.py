"""Asynchronous per-run logger (H.264 MP4 + NPZ + JSONL + CSV) decoupled from the 30 Hz motor loop."""
from __future__ import annotations

import csv
import json
import queue
import shutil
import subprocess
import threading
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rl_v2.env_cn2 import BLADE_RADIUS_M
from rl_v2.harness.state_machine import RunSummary

CSV_COLUMNS = [
    "run_id",
    "timestamp",
    "mode",
    "mapper_type",
    "armed_wait_s",
    "balance_s",
    "passed_10s",
    "outcome",
    "reason",
    "final_dist_mm",
    "min_voltage_v",
    "peak_current_ma",
    "peak_elbow_load_pct",
    "max_temp_c",
    "frames",
    "note",
]


def _finalize_browser_mp4(raw_path: Path, final_path: Path) -> str:
    """Convert raw OpenCV mp4v capture into browser-playable H.264 (yuv420p + faststart) when ffmpeg is available."""
    if not raw_path.is_file():
        return ""
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        tmp_h264 = final_path.with_suffix(".h264.tmp.mp4")
        try:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(raw_path),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    "-preset",
                    "ultrafast",
                    "-crf",
                    "23",
                    str(tmp_h264),
                ],
                capture_output=True,
                timeout=20.0,
                check=False,
            )
            if proc.returncode == 0 and tmp_h264.is_file() and tmp_h264.stat().st_size > 0:
                tmp_h264.replace(final_path)
                raw_path.unlink(missing_ok=True)
                return "h264"
        except Exception:
            pass
        finally:
            tmp_h264.unlink(missing_ok=True)
    # Graceful fallback when ffmpeg/libx264 is unavailable
    raw_path.replace(final_path)
    return "mp4v"


class AsyncRunRecorder:
    """Background worker that writes per-run H.264 MP4s, NPZ telemetry, and runs_summary.csv without stalling 30 Hz."""

    def __init__(self, session_dir: Path, fps: float = 30.0) -> None:
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self._q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=600)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._summaries: list[dict[str, Any]] = []
        self._load_existing_index()
        self._thread = threading.Thread(target=self._worker, name="HarnessRecorder", daemon=True)
        self._thread.start()

    def _load_existing_index(self) -> None:
        jsonl_path = self.session_dir / "runs_index.jsonl"
        if not jsonl_path.is_file():
            return
        try:
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if isinstance(row, dict) and "run_id" in row:
                    rid = int(row["run_id"])
                    row.setdefault("has_wrist_mp4", (self.session_dir / f"run_{rid:03d}_wrist.mp4").is_file())
                    row.setdefault("has_top_mp4", (self.session_dir / f"run_{rid:03d}_top.mp4").is_file())
                    self._summaries.append(row)
        except Exception:
            self._summaries = []

    def start_run(self, run_id: int, meta: dict[str, Any] | None = None) -> None:
        self._enqueue(("start", (int(run_id), dict(meta) if meta else {})))

    def push_tick(
        self,
        tick_data: dict[str, Any],
        wrist_bgr: np.ndarray | None = None,
        top_bgr: np.ndarray | None = None,
    ) -> None:
        # Never block the 30 Hz motor thread; drop video copy only if queue is full
        item = (
            "tick",
            (
                tick_data,
                None if wrist_bgr is None else wrist_bgr.copy(),
                None if top_bgr is None else top_bgr.copy(),
            ),
        )
        try:
            self._q.put_nowait(item)
        except queue.Full:
            pass

    def end_run(self, summary: RunSummary) -> None:
        self._enqueue(("end", summary))

    def update_note(self, run_id: int, note: str) -> bool:
        with self._lock:
            found = False
            for row in self._summaries:
                if int(row["run_id"]) == int(run_id):
                    row["note"] = str(note)
                    found = True
                    break
            if found:
                self._flush_index_locked()
            return found

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._summaries]

    def get_run_video_path(self, run_id: int, stream: str) -> Path | None:
        if stream not in ("wrist", "top"):
            return None
        try:
            rid = int(run_id)
        except (TypeError, ValueError):
            return None
        if rid <= 0:
            return None
        cand = (self.session_dir / f"run_{rid:03d}_{stream}.mp4").resolve()
        if not cand.is_relative_to(self.session_dir.resolve()):
            return None
        return cand if cand.is_file() else None

    def load_run_telemetry(self, run_id: int, max_points: int = 600) -> dict[str, Any] | None:
        """Load per-tick telemetry curves from `run_NNN.npz` for synchronized web playback."""
        try:
            rid = int(run_id)
        except (TypeError, ValueError):
            return None
        if rid <= 0:
            return None
        npz_path = (self.session_dir / f"run_{rid:03d}.npz").resolve()
        if not npz_path.is_relative_to(self.session_dir.resolve()):
            return None

        summary_row: dict[str, Any] | None = None
        with self._lock:
            for r in self._summaries:
                if int(r.get("run_id", -1)) == rid:
                    summary_row = dict(r)
                    break

        if not npz_path.is_file() and summary_row is None:
            return None

        series: dict[str, list[float]] = {
            "t_s": [],
            "dist_mm": [],
            "min_voltage_v": [],
            "elbow_load_pct": [],
            "max_temp_c": [],
            "ball_u_mm": [],
            "ball_w_mm": [],
        }
        frames = 0
        if npz_path.is_file():
            with np.load(npz_path) as data:
                t_arr = np.asarray(data["t_s"], dtype=np.float64) if "t_s" in data else np.array([], dtype=np.float64)
                frames = int(t_arr.shape[0])
                if frames > 0:
                    idx = (
                        np.linspace(0, frames - 1, max_points, dtype=np.int64)
                        if frames > max_points
                        else np.arange(frames, dtype=np.int64)
                    )
                    series["t_s"] = [round(float(x), 3) for x in t_arr[idx]]
                    if "dist_mm" in data:
                        d_arr = np.asarray(data["dist_mm"], dtype=np.float64)[idx]
                        series["dist_mm"] = [round(float(x), 2) for x in d_arr]
                    if "voltage_v" in data:
                        v_arr = np.asarray(data["voltage_v"], dtype=np.float64)[idx]
                        min_v = np.min(v_arr, axis=1) if v_arr.ndim == 2 else v_arr
                        series["min_voltage_v"] = [round(float(x), 2) for x in min_v]
                    if "load_pct" in data:
                        l_arr = np.asarray(data["load_pct"], dtype=np.float64)[idx]
                        elbow = np.abs(l_arr[:, 2]) if (l_arr.ndim == 2 and l_arr.shape[1] >= 3) else np.abs(l_arr)
                        series["elbow_load_pct"] = [round(float(x), 1) for x in elbow]
                    if "temp_c" in data:
                        tc_arr = np.asarray(data["temp_c"], dtype=np.float64)[idx]
                        max_t = np.max(tc_arr, axis=1) if tc_arr.ndim == 2 else tc_arr
                        series["max_temp_c"] = [round(float(x), 1) for x in max_t]
                    if "ball_obs" in data:
                        b_arr = np.asarray(data["ball_obs"], dtype=np.float64)[idx]
                        if b_arr.ndim == 2 and b_arr.shape[1] >= 2:
                            scale_mm = BLADE_RADIUS_M * 1000.0
                            series["ball_u_mm"] = [round(float(x * scale_mm), 1) for x in b_arr[:, 0]]
                            series["ball_w_mm"] = [round(float(x * scale_mm), 1) for x in b_arr[:, 1]]

        return {
            "run_id": rid,
            "summary": summary_row or {"run_id": rid},
            "frames": frames,
            "has_wrist_mp4": self.get_run_video_path(rid, "wrist") is not None,
            "has_top_mp4": self.get_run_video_path(rid, "top") is not None,
            "series": series,
        }

    def close(self) -> None:
        self._enqueue(("close", None))
        self._thread.join(timeout=8.0)

    def _enqueue(self, item: tuple[str, Any]) -> None:
        try:
            self._q.put(item, timeout=1.0)
        except queue.Full:
            pass

    def _flush_index_locked(self) -> None:
        jsonl_path = self.session_dir / "runs_index.jsonl"
        csv_path = self.session_dir / "runs_summary.csv"
        with jsonl_path.open("w", encoding="utf-8") as fj:
            for row in self._summaries:
                fj.write(json.dumps(row, ensure_ascii=False) + "\n")
        with csv_path.open("w", encoding="utf-8", newline="") as fc:
            w = csv.DictWriter(fc, fieldnames=CSV_COLUMNS)
            w.writeheader()
            for row in self._summaries:
                w.writerow({k: row.get(k, "") for k in CSV_COLUMNS})

    def _worker(self) -> None:
        active_id: int | None = None
        active_meta: dict[str, Any] = {}
        buf: dict[str, list] = {}
        w_wrist: cv2.VideoWriter | None = None
        w_top: cv2.VideoWriter | None = None
        wrist_raw_path: Path | None = None
        top_raw_path: Path | None = None

        def _release_writers() -> None:
            nonlocal w_wrist, w_top
            if w_wrist is not None:
                w_wrist.release()
                w_wrist = None
            if w_top is not None:
                w_top.release()
                w_top = None

        while not self._stop.is_set():
            try:
                kind, payload = self._q.get(timeout=0.2)
            except queue.Empty:
                continue

            if kind == "close":
                _release_writers()
                break

            if kind == "start":
                _release_writers()
                if isinstance(payload, tuple):
                    active_id = int(payload[0])
                    active_meta = dict(payload[1]) if isinstance(payload[1], dict) else {}
                else:
                    active_id = int(payload)
                    active_meta = {}
                wrist_raw_path = None
                top_raw_path = None
                buf = {
                    k: []
                    for k in (
                        "t_s",
                        "q_deg",
                        "q_target_deg",
                        "action_rl",
                        "ball_obs",
                        "dist_mm",
                        "voltage_v",
                        "current_ma",
                        "load_pct",
                        "temp_c",
                        "blade_fk",
                    )
                }

            elif kind == "tick" and active_id is not None:
                td, f_wrist, f_top = payload
                for k in buf:
                    if k in td and td[k] is not None:
                        buf[k].append(td[k])
                if f_wrist is not None:
                    if w_wrist is None:
                        h, w = f_wrist.shape[:2]
                        wrist_raw_path = self.session_dir / f"run_{active_id:03d}_wrist.raw.mp4"
                        w_wrist = cv2.VideoWriter(str(wrist_raw_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
                    w_wrist.write(f_wrist)
                if f_top is not None:
                    if w_top is None:
                        h, w = f_top.shape[:2]
                        top_raw_path = self.session_dir / f"run_{active_id:03d}_top.raw.mp4"
                        w_top = cv2.VideoWriter(str(top_raw_path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
                    w_top.write(f_top)

            elif kind == "end":
                summary: RunSummary = payload
                rid = summary.run_id
                _release_writers()
                wrist_final = self.session_dir / f"run_{rid:03d}_wrist.mp4"
                top_final = self.session_dir / f"run_{rid:03d}_top.mp4"
                codec = ""
                if wrist_raw_path is not None and wrist_raw_path.is_file():
                    codec = _finalize_browser_mp4(wrist_raw_path, wrist_final)
                if top_raw_path is not None and top_raw_path.is_file():
                    _finalize_browser_mp4(top_raw_path, top_final)
                wrist_raw_path = None
                top_raw_path = None

                if buf and buf.get("t_s"):
                    npz_path = self.session_dir / f"run_{rid:03d}.npz"
                    np.savez_compressed(npz_path, **{k: np.asarray(v) for k, v in buf.items() if v})
                buf = {}
                active_id = None
                row = asdict(summary)
                row["timestamp"] = datetime.fromtimestamp(summary.started_at_wall).isoformat(timespec="seconds")
                row["npz_file"] = f"run_{rid:03d}.npz"
                row["wrist_mp4"] = f"run_{rid:03d}_wrist.mp4"
                row["has_wrist_mp4"] = wrist_final.is_file()
                row["has_top_mp4"] = top_final.is_file()
                row["video_codec"] = codec
                for mk, mv in active_meta.items():
                    if mk not in row:
                        row[mk] = mv
                active_meta = {}
                with self._lock:
                    self._summaries.append(row)
                    self._flush_index_locked()
