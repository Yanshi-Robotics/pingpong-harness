"""Zero-dependency local HTTP + MJPEG + Range-MP4 server for the SO-101 5 V RL Balancing Harness."""
from __future__ import annotations

import json
import re
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from rl_v2.harness.backends import BaseHarnessController

STATIC_DIR = (Path(__file__).resolve().parent / "static").resolve()
INDEX_HTML_PATH = STATIC_DIR / "index.html"

_MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".mp4": "video/mp4",
}

_RUN_TELEM_RE = re.compile(r"^/api/runs/(\d+)/telemetry$")
_RUN_VIDEO_RE = re.compile(r"^/api/runs/(\d+)/video/(wrist|top|side)$")
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


class HarnessHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], controller: BaseHarnessController) -> None:
        self.controller = controller
        super().__init__(server_address, HarnessRequestHandler)


class HarnessRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-poll GET access logs; errors still print via log_error
        return

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 65_536))
        return json.loads(raw.decode("utf-8"))

    def _serve_static(self, rel_path: str) -> None:
        clean_rel = rel_path.lstrip("/")
        if not clean_rel or ".." in Path(clean_rel).parts:
            self._send_json({"error": "Forbidden"}, status=403)
            return
        try:
            target = (STATIC_DIR / clean_rel).resolve()
        except OSError:
            self._send_json({"error": "Not found"}, status=404)
            return
        if not target.is_relative_to(STATIC_DIR) or not target.is_file():
            self._send_json({"error": f"Static asset not found: {rel_path}"}, status=404)
            return
        ctype = _MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self._send_bytes(target.read_bytes(), ctype, status=200)

    def _serve_video_file(self, video_path: Path) -> None:
        """Serve MP4 with full HTTP 206 Partial Content byte-range support for browser video seeking."""
        total = video_path.stat().st_size
        range_hdr = (self.headers.get("Range") or "").strip()
        start = 0
        end = total - 1
        status = 200

        if range_hdr:
            m = _RANGE_RE.match(range_hdr)
            if not m:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{total}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            s_str, e_str = m.group(1), m.group(2)
            if s_str and e_str:
                start, end = int(s_str), min(int(e_str), total - 1)
            elif s_str:
                start, end = int(s_str), total - 1
            elif e_str:
                suffix = int(e_str)
                start, end = max(0, total - suffix), total - 1
            if start < 0 or start > end or start >= total:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{total}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = 206

        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        self.end_headers()

        try:
            with video_path.open("rb") as fh:
                fh.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = fh.read(min(65_536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def _stream_mjpeg(self, stream_name: str, fps: float = 15.0) -> None:
        srv: HarnessHTTPServer = self.server  # type: ignore[assignment]
        boundary = b"--frame\r\n"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Connection", "close")
        self.end_headers()
        dt = 1.0 / max(1.0, fps)
        try:
            while not srv.controller._stop_evt.is_set():
                t0 = time.perf_counter()
                jpg = srv.controller.get_jpeg(stream_name)
                if jpg:
                    header = (
                        boundary
                        + b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(header + jpg + b"\r\n")
                    self.wfile.flush()
                rem = dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def do_GET(self) -> None:
        try:
            self._handle_get()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            try:
                self._send_json({"ok": False, "error": f"Internal GET error: {type(exc).__name__}: {exc}"}, status=500)
            except Exception:
                return

    def _handle_get(self) -> None:
        srv: HarnessHTTPServer = self.server  # type: ignore[assignment]
        path = urlparse(self.path).path

        if path in ("/", "/index.html"):
            self._send_bytes(INDEX_HTML_PATH.read_bytes(), "text/html; charset=utf-8")
            return
        if path.startswith("/static/"):
            self._serve_static(path[len("/static/") :])
            return
        if path == "/api/state":
            self._send_json(srv.controller.get_snapshot())
            return
        if path == "/api/hardware_config":
            if hasattr(srv.controller, "get_hardware_config"):
                self._send_json(srv.controller.get_hardware_config())
            else:
                self._send_json({"discovered_ports": []})
            return
        if path == "/api/runs":
            self._send_json({"session_dir": str(srv.controller.session_dir), "runs": srv.controller.list_runs()})
            return
        if path == "/api/runs/csv":
            csv_path = srv.controller.session_dir / "runs_summary.csv"
            body = csv_path.read_bytes() if csv_path.exists() else b"run_id,timestamp,mode,mapper_type,balance_s,outcome\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="runs_summary.csv"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        m_tel = _RUN_TELEM_RE.match(path)
        if m_tel:
            rid = int(m_tel.group(1))
            data = srv.controller.get_run_telemetry(rid)
            if data is None:
                self._send_json({"error": f"Run #{rid} telemetry not found"}, status=404)
            else:
                self._send_json(data, status=200)
            return

        m_vid = _RUN_VIDEO_RE.match(path)
        if m_vid:
            rid = int(m_vid.group(1))
            stream = m_vid.group(2)
            vpath = srv.controller.get_run_video_path(rid, stream)
            if vpath is None:
                self._send_json({"error": f"Run #{rid} {stream} video not found"}, status=404)
            else:
                self._serve_video_file(vpath)
            return

        if path == "/stream/wrist":
            self._stream_mjpeg("wrist", fps=15.0)
            return
        if path == "/stream/mujoco":
            self._stream_mjpeg("mujoco", fps=15.0)
            return
        if path == "/stream/top":
            self._stream_mjpeg("top", fps=12.0)
            return
        if path == "/stream/side":
            self._stream_mjpeg("side", fps=10.0)
            return
        if path.startswith("/snap/"):
            stream_name = path.split("/snap/", 1)[1]
            if stream_name in ("wrist", "mujoco", "top", "side"):
                self._send_bytes(srv.controller.get_jpeg(stream_name), "image/jpeg")
                return

        self._send_json({"error": f"Not found: {path}"}, status=404)

    def do_POST(self) -> None:
        try:
            self._handle_post()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            try:
                self._send_json({"ok": False, "msg": f"请求处理异常 ({type(exc).__name__}): {exc}"}, status=500)
            except Exception:
                return

    def _handle_post(self) -> None:
        srv: HarnessHTTPServer = self.server  # type: ignore[assignment]
        path = urlparse(self.path).path
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json({"ok": False, "msg": f"Invalid JSON: {exc}"}, status=400)
            return

        if path == "/api/preflight":
            if hasattr(srv.controller, "run_preflight"):
                res = srv.controller.run_preflight(
                    target=str(body.get("target", "real")),
                    deep_probe=bool(body.get("deep_probe", True)),
                    updates=body.get("config") if isinstance(body.get("config"), dict) else None,
                )
                self._send_json(res, status=200)
            else:
                self._send_json(
                    {
                        "verdict": "SHALL_NOT_PASS",
                        "can_enter_real": False,
                        "can_connect": False,
                        "summary": "当前实例未启用模式切换管理器。",
                        "items": [],
                    },
                    status=400,
                )
            return

        if path in ("/api/connect", "/api/switch_mode"):
            if hasattr(srv.controller, "switch_mode"):
                res = srv.controller.switch_mode(
                    str(body.get("mode", "")),
                    dry_run=bool(body.get("dry_run", False)),
                    updates=body.get("config") if isinstance(body.get("config"), dict) else None,
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
            else:
                self._send_json({"ok": False, "msg": "当前实例不支持模式连接与切换。"}, status=400)
            return

        if path == "/api/disconnect":
            if hasattr(srv.controller, "disconnect"):
                res = srv.controller.disconnect()
                self._send_json(res, status=200 if res.get("ok") else 400)
            else:
                self._send_json({"ok": False, "msg": "当前实例不支持断开连接。"}, status=400)
            return

        if path == "/api/disconnect_torque_off":
            if hasattr(srv.controller, "disconnect_and_torque_off"):
                res = srv.controller.disconnect_and_torque_off(hand_supported=bool(body.get("hand_supported", False)))
                self._send_json(res, status=200 if res.get("ok") else 400)
            else:
                self._send_json({"ok": False, "msg": "当前实例不支持断开并卸力。"}, status=400)
            return

        if path == "/api/hardware_config":
            if hasattr(srv.controller, "update_hardware_config"):
                res = srv.controller.update_hardware_config(body)
                self._send_json(res, status=200)
            else:
                self._send_json({"ok": False, "msg": "当前实例不支持动态修改硬件配置。"}, status=400)
            return

        if path == "/api/cmd":
            cmd = str(body.get("cmd", "")).strip()
            if not cmd:
                self._send_json({"ok": False, "msg": "Missing `cmd` field."}, status=400)
                return
            res = srv.controller.enqueue_command(cmd, body)
            self._send_json(res, status=200 if res.get("ok") else 400)
            return

        if path == "/api/runs/note":
            rid = int(body.get("run_id", 0))
            note = str(body.get("note", ""))
            ok = srv.controller.update_run_note(rid, note)
            self._send_json({"ok": ok}, status=200 if ok else 404)
            return

        self._send_json({"error": f"Not found: {path}"}, status=404)
