"""Asynchronous per-run multi-camera logger (3-cam H.264 MP4 + NPZ + JSONL + CSV) decoupled from the 30 Hz motor loop."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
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

VIDEO_STREAMS: tuple[str, ...] = ("wrist", "top", "side")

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

NPZ_TICK_KEYS: tuple[str, ...] = (
    "t_s",
    "q_deg",
    "qd_deg_s",
    "q_target_deg",
    "q_cmd_raw_deg",
    "action_rl",
    "ball_obs",
    "ball_visible",
    "p_ball",
    "p_blade",
    "raw_ball_uv_mm",
    "dist_mm",
    "wrist_age_ms",
    "top_age_ms",
    "side_age_ms",
    "vis_consume_age_ms",
    "cam_seq",
    "is_fresh_frame",
    "blade_scale_ratio",
    "blade_top_clipped",
    "blade_y_min_px",
    "blade_center_px",
    "ball_3d_pos_m",
    "ball_3d_vel_mps",
    "voltage_v",
    "current_ma",
    "load_pct",
    "temp_c",
    "blade_fk",
)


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
                    "-threads",
                    "2",
                    "-crf",
                    "23",
                    str(tmp_h264),
                ],
                capture_output=True,
                timeout=25.0,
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
    """Background worker writing 3-camera H.264 MP4s (`wrist`, `top`, `side`), NPZ, and JSONL/CSV without stalling 30 Hz.

    Architecture:
      - `push_tick(..., copy_frames=False)` enqueues immutable frame references in <0.02 ms (zero memcpy on motor loop).
      - `_worker` writes raw `.raw.mp4` streams & builds NPZ buffers without blocking on ffmpeg transcode.
      - `_finalize_exec` + `_ffmpeg_pool(max_workers=3)` transcode all 3 camera MP4s in parallel off the ingestion thread
        and atomically publish the completed run to `runs_index.jsonl` / `runs_summary.csv` once all MP4s are ready.
    """

    def __init__(self, session_dir: Path, fps: float = 30.0) -> None:
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self._q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=900)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._summaries: list[dict[str, Any]] = []
        self._load_existing_index()
        self._ffmpeg_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="HarnessFFmpeg")
        self._finalize_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="HarnessFinalize")
        self._finalize_futs: list[Any] = []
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
                    for stream in VIDEO_STREAMS:
                        row.setdefault(
                            f"has_{stream}_mp4",
                            (self.session_dir / f"run_{rid:03d}_{stream}.mp4").is_file(),
                        )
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
        side_bgr: np.ndarray | None = None,
        *,
        copy_frames: bool = True,
    ) -> None:
        # Never block the 30 Hz motor thread; drop frame packet only if queue is completely full.
        # Callers passing immutable/already-owned frame buffers can pass `copy_frames=False` for zero-copy handoff.
        if copy_frames:
            frames = {
                "wrist": None if wrist_bgr is None else wrist_bgr.copy(),
                "top": None if top_bgr is None else top_bgr.copy(),
                "side": None if side_bgr is None else side_bgr.copy(),
            }
        else:
            frames = {
                "wrist": wrist_bgr,
                "top": top_bgr,
                "side": side_bgr,
            }
        try:
            self._q.put_nowait(("tick", (tick_data, frames)))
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
        if stream not in VIDEO_STREAMS:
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
            "has_side_mp4": self.get_run_video_path(rid, "side") is not None,
            "series": series,
        }

    def close(self) -> None:
        self._enqueue(("close", None))
        self._thread.join(timeout=8.0)
        for fut in list(self._finalize_futs):
            try:
                fut.result(timeout=15.0)
            except Exception:
                pass
        self._finalize_futs.clear()
        self._finalize_exec.shutdown(wait=True)
        self._ffmpeg_pool.shutdown(wait=True)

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

    def _finalize_run_job(
        self,
        summary: RunSummary,
        active_meta: dict[str, Any],
        raw_paths: dict[str, Path | None],
        frames_written: dict[str, int],
    ) -> None:
        """Transcode all recorded camera streams in parallel to H.264 and publish run metadata atomically."""
        rid = int(summary.run_id)
        final_paths = {s: self.session_dir / f"run_{rid:03d}_{s}.mp4" for s in VIDEO_STREAMS}
        futs: dict[str, Any] = {}
        for stream in VIDEO_STREAMS:
            rp = raw_paths.get(stream)
            if rp is not None and rp.is_file():
                futs[stream] = self._ffmpeg_pool.submit(_finalize_browser_mp4, rp, final_paths[stream])

        codecs: dict[str, str] = {}
        for stream, fut in futs.items():
            try:
                codecs[stream] = str(fut.result(timeout=30.0) or "")
            except Exception:
                rp = raw_paths.get(stream)
                if rp is not None and rp.is_file():
                    try:
                        rp.replace(final_paths[stream])
                        codecs[stream] = "mp4v"
                    except Exception:
                        codecs[stream] = ""

        codec = codecs.get("wrist") or next((c for c in codecs.values() if c), "")

        row = asdict(summary)
        row["timestamp"] = datetime.fromtimestamp(summary.started_at_wall).isoformat(timespec="seconds")
        row["npz_file"] = f"run_{rid:03d}.npz"
        for stream in VIDEO_STREAMS:
            row[f"{stream}_mp4"] = f"run_{rid:03d}_{stream}.mp4"
            row[f"has_{stream}_mp4"] = final_paths[stream].is_file()
            row[f"{stream}_frames_written"] = int(frames_written.get(stream, 0))
        row["video_codec"] = codec
        row["video_codecs"] = codecs
        for mk, mv in active_meta.items():
            if mk not in row:
                row[mk] = mv
        with self._lock:
            self._summaries.append(row)
            self._flush_index_locked()

    def _worker(self) -> None:
        active_id: int | None = None
        active_meta: dict[str, Any] = {}
        buf: dict[str, list] = {}
        writers: dict[str, cv2.VideoWriter | None] = {s: None for s in VIDEO_STREAMS}
        stream_wh: dict[str, tuple[int, int] | None] = {s: None for s in VIDEO_STREAMS}
        frames_written: dict[str, int] = {s: 0 for s in VIDEO_STREAMS}
        raw_paths: dict[str, Path | None] = {s: None for s in VIDEO_STREAMS}

        def _release_writers() -> None:
            for stream in VIDEO_STREAMS:
                w = writers[stream]
                if w is not None:
                    w.release()
                    writers[stream] = None
                stream_wh[stream] = None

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
                for stream in VIDEO_STREAMS:
                    raw_paths[stream] = None
                    frames_written[stream] = 0
                buf = {k: [] for k in NPZ_TICK_KEYS}

            elif kind == "tick" and active_id is not None:
                td, frames_map = payload
                for k in buf:
                    if k in td and td[k] is not None:
                        buf[k].append(td[k])
                for stream in VIDEO_STREAMS:
                    frm = frames_map.get(stream)
                    if frm is None:
                        continue
                    if writers[stream] is None:
                        h, w = frm.shape[:2]
                        wh = (int(w), int(h))
                        stream_wh[stream] = wh
                        rp = self.session_dir / f"run_{active_id:03d}_{stream}.raw.mp4"
                        raw_paths[stream] = rp
                        writers[stream] = cv2.VideoWriter(str(rp), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, wh)
                    wh_cur = stream_wh[stream]
                    if wh_cur is not None and (frm.shape[1], frm.shape[0]) != wh_cur:
                        frm = cv2.resize(frm, wh_cur, interpolation=cv2.INTER_AREA)
                    writers[stream].write(frm)
                    frames_written[stream] += 1

            elif kind == "end":
                summary: RunSummary = payload
                rid = int(summary.run_id)
                _release_writers()

                # Persist NPZ immediately before offloading parallel ffmpeg H.264 finalization
                if buf and buf.get("t_s"):
                    npz_path = self.session_dir / f"run_{rid:03d}.npz"
                    n_ticks = len(buf["t_s"])
                    save_dict: dict[str, Any] = {k: np.asarray(v) for k, v in buf.items() if v}
                    # Guarantee Stage 0/1 forensic arrays (`cam_seq`, `blade_top_clipped`, `fresh_frame_ratio`) exist in every NPZ
                    if "cam_seq" not in save_dict:
                        save_dict["cam_seq"] = np.arange(n_ticks, dtype=np.int64)
                    if "blade_top_clipped" not in save_dict:
                        save_dict["blade_top_clipped"] = np.zeros(n_ticks, dtype=bool)
                    if "is_fresh_frame" in save_dict and len(save_dict["is_fresh_frame"]) > 0:
                        fresh_ratio = float(np.mean(save_dict["is_fresh_frame"].astype(np.float64)))
                    else:
                        cseq = np.asarray(save_dict["cam_seq"], dtype=np.int64)
                        if len(cseq) <= 1:
                            fresh_ratio = 1.0
                        else:
                            fresh_ratio = float((1 + int(np.sum(cseq[1:] != cseq[:-1]))) / len(cseq))
                    save_dict["fresh_frame_ratio"] = np.asarray(round(fresh_ratio, 4), dtype=np.float64)
                    active_meta.setdefault("fresh_frame_ratio", round(fresh_ratio, 4))
                    for mk in ("q_home_deg", "q_sag_bias_deg", "q_prepare_deg"):
                        if mk in active_meta and active_meta[mk] is not None:
                            save_dict[mk] = np.asarray(active_meta[mk], dtype=np.float64)
                    np.savez_compressed(npz_path, **save_dict)

                raw_copy = dict(raw_paths)
                cnt_copy = dict(frames_written)
                meta_copy = dict(active_meta)
                for stream in VIDEO_STREAMS:
                    raw_paths[stream] = None
                    frames_written[stream] = 0
                buf = {}
                active_id = None
                active_meta = {}

                # Prune completed futures and dispatch non-blocking parallel transcode job
                self._finalize_futs = [f for f in self._finalize_futs if not f.done()]
                self._finalize_futs.append(
                    self._finalize_exec.submit(
                        self._finalize_run_job,
                        summary,
                        meta_copy,
                        raw_copy,
                        cnt_copy,
                    )
                )
