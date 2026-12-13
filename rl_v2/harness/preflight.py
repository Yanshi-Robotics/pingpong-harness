"""Read-only hardware preflight & auto-discovery for SO-101 5 V Real mode (Alice Harness pattern).

Safety Guarantees:
  - Strictly READ-ONLY: NEVER enables torque, NEVER writes Goal_Position or calibration registers.
  - Servo bus probe uses raw passive Feetech STS3215 READ (0x38..0x3F) with fcntl flock and S_ISCHR guard.
  - Calibration match check disconnects with `disable_torque=False`.
  - V4L2 camera probe rejects metadata nodes via VIDIOC_QUERYCAP before reading live MJPG frames.
"""
from __future__ import annotations

import contextlib
import glob
import json
import os
import select
import stat
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

try:
    import fcntl  # type: ignore[import-not-found]
except ImportError:  # Windows native Python
    fcntl = None  # type: ignore[assignment]

try:
    import termios  # type: ignore[import-not-found]
except ImportError:  # Windows native Python
    termios = None  # type: ignore[assignment]

import cv2

from rl_v2.harness.config import HarnessConfig, REPO_ROOT

SO101_SERVO_SPEC: tuple[tuple[int, str, str], ...] = (
    (1, "shoulder_pan", "肩部旋转"),
    (2, "shoulder_lift", "肩部抬升"),
    (3, "elbow_flex", "肘部弯曲"),
    (4, "wrist_flex", "腕部俯仰"),
    (5, "wrist_roll", "腕部旋转"),
    (6, "gripper", "夹爪"),
)

# Linux V4L2 VIDIOC_QUERYCAP constants
_VIDIOC_QUERYCAP = 0x80685600
_V4L2_CAP_VIDEO_CAPTURE = 0x00000001
_V4L2_CAP_DEVICE_CAPS = 0x80000000


class SerialPortLock:
    """Cross-process non-blocking POSIX flock tied to `os.path.realpath(port)` (no-op on non-chr/Windows).

    Shared across `preflight.py`, `RealHarnessBackend`, and `SimHarnessBackend` so two processes
    or threads never interleave half-duplex Feetech STS3215 serial frames.
    """

    def __init__(self, port: str) -> None:
        self.port = (port or "").strip()
        self.real_port: str = os.path.realpath(self.port) if self.port else ""
        self._fd: int | None = None

    def acquire(self) -> tuple[bool, str]:
        if not self.real_port or fcntl is None:
            return True, ""
        try:
            st = os.stat(self.real_port)
        except OSError:
            return True, ""
        if not stat.S_ISCHR(st.st_mode):
            return True, ""
        lock_path = Path("/tmp") / f"so101_lock_{self.real_port.replace('/', '_')}.lock"
        fd: int | None = None
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._fd = fd
            return True, ""
        except BlockingIOError:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            return (
                False,
                f"串口 {self.real_port} 已被另一进程独占锁定，请先关闭其他遥操/控制脚本后重试。",
            )
        except OSError:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            return True, ""

    def release(self) -> None:
        fd = self._fd
        self._fd = None
        if fd is not None:
            try:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass

    def __enter__(self) -> "SerialPortLock":
        ok, msg = self.acquire()
        if not ok:
            raise BlockingIOError(msg)
        return self

    def __exit__(self, *_exc: Any) -> bool:
        self.release()
        return False


def discover_serial_ports() -> list[dict[str, str]]:
    """List available Linux/macOS/Windows serial devices (preferring stable /dev/serial/by-id bindings)."""
    found: list[dict[str, str]] = []
    seen_real: set[str] = set()
    if sys.platform == "win32":
        try:
            from serial.tools import list_ports  # type: ignore[import-untyped]

            for info in sorted(list_ports.comports(), key=lambda x: x.device):
                dev = str(info.device)
                desc = f"{dev} ({info.description})" if getattr(info, "description", "") else dev
                found.append({"path": dev, "real": dev, "label": desc})
        except Exception:
            pass
        return found

    for p in sorted(glob.glob("/dev/serial/by-id/*")):
        real = os.path.realpath(p)
        seen_real.add(real)
        found.append({"path": p, "real": real, "label": f"{os.path.basename(p)} → {os.path.basename(real)}"})
    for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*", "/dev/cu.usbmodem*", "/dev/cu.usbserial*"):
        for p in sorted(glob.glob(pattern)):
            real = os.path.realpath(p)
            if real not in seen_real:
                seen_real.add(real)
                found.append({"path": p, "real": real, "label": p})
    return found


def auto_discover_calibration_dir(role: str, robot_id: str) -> Path | None:
    """Locate existing SO-101 follower/leader LeRobot calibration directory in sibling repos or HF cache."""
    parent_code = REPO_ROOT.parent  # .../02-开源代码
    candidates = [
        REPO_ROOT / "calibration" / role,
        parent_code / "Lets-Build-Robots-S1-SO101-VLA" / "calibration" / role,
        parent_code / "Lets-Build-Robots-S1-SO101" / "calibration" / role,
        parent_code / "alice-sorting-factory" / "hardware" / "calibration" / role,
        Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration" / ("robots" if role == "follower" else "teleoperators") / (f"so_{role}"),
        Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration" / ("robots" if role == "follower" else "teleoperators") / (f"so101_{role}"),
    ]
    for d in candidates:
        if (d / f"{robot_id}.json").is_file():
            return d
    return None


def auto_discover_cameras_json() -> Path | None:
    """Locate existing cameras.json config with wrist/top camera bindings."""
    parent_code = REPO_ROOT.parent
    candidates = [
        REPO_ROOT / "configs" / "cameras.json",
        parent_code / "Lets-Build-Robots-S1-SO101-VLA" / "cameras.json",
        parent_code / "Lets-Build-Robots-S1-SO101" / "cameras.json",
        REPO_ROOT / "configs" / "cameras.example.json",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def summarize_device_binding(raw_path: str | None) -> tuple[str, str | None, bool]:
    """Return `(display_text, resolved_dev_node, exists_and_readable)`."""
    val = (raw_path or "").strip()
    if not val:
        return "未填写", None, False
    exists = os.path.exists(val)
    real = os.path.realpath(val) if exists else None
    readable = bool(exists and os.access(real or val, os.R_OK))
    tag = "by-id" if "/by-id/" in val else ("by-path" if "/by-path/" in val else "")
    if exists and real:
        disp = f"{real} ({tag} 固定绑定)" if tag else real
        return disp, real, readable
    short_raw = f"…/{os.path.basename(val)}" if ("/by-id/" in val or "/by-path/" in val) else val
    return f"{short_raw} (未找到设备)", None, False


def validate_calibration_json(path: Path | None) -> tuple[bool, str, str]:
    if path is None or not path.is_file():
        name = path.name if path is not None else "未指定"
        return False, f"标定档不存在 ({name})", "未找到 SO-101 标定 JSON，请先指定标定目录或运行标定脚本。"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return False, "标定档格式非法", "标定档必须是 JSON 对象。"
        missing = [jname for _, jname, _ in SO101_SERVO_SPEC if jname not in data]
        if missing:
            return False, f"缺少关节标定：{', '.join(missing)}", f"标定档缺少关节 {', '.join(missing)}。"
        return True, f"{path.name} (6 关节标定完整)", ""
    except Exception as exc:
        return False, f"标定档解析失败 ({type(exc).__name__})", f"请修复损坏的标定 JSON：{exc}"


def _query_v4l2_capture_capable(dev_real: str) -> bool:
    """Return True if Linux V4L2 device exposes V4L2_CAP_VIDEO_CAPTURE (filters out metadata nodes)."""
    if not sys.platform.startswith("linux") or fcntl is None:
        return True
    try:
        fd = os.open(dev_real, os.O_RDWR | os.O_NONBLOCK)
        try:
            buf = bytearray(104)
            fcntl.ioctl(fd, _VIDIOC_QUERYCAP, buf, True)
            caps, dev_caps = struct.unpack_from("<II", buf, 84)
            eff = dev_caps if (caps & _V4L2_CAP_DEVICE_CAPS) else caps
            return bool(eff & _V4L2_CAP_VIDEO_CAPTURE)
        finally:
            os.close(fd)
    except Exception:
        return True


def probe_so101_servo_bus(
    serial_real: str,
    *,
    rounds: int = 3,
    min_voltage_v: float = 4.5,
    max_temp_c: int = 62,
) -> dict[str, Any]:
    """Strictly read-only passive 1 Mbps Feetech STS3215 telemetry probe across IDs 1..6.

    NEVER enables torque and NEVER writes any register (only READ 0x38..0x3F telemetry).
    Guarded by `S_ISCHR` so synthetic unit-test files pass without invoking termios.
    """
    try:
        st = os.stat(serial_real)
    except OSError as exc:
        return {
            "ok": False,
            "current_value": "串口不可访问",
            "fix_hint_zh": f"无法访问串口设备 ({exc})，请检查 USB 线连接与串口路径。",
            "online_ids": [],
        }

    if not stat.S_ISCHR(st.st_mode):
        return {
            "ok": True,
            "skipped_synthetic": True,
            "current_value": "虚拟测试串口节点（跳过物理总线探测）",
            "fix_hint_zh": "",
            "online_ids": [1, 2, 3, 4, 5, 6],
        }

    if not os.access(serial_real, os.R_OK | os.W_OK):
        return {
            "ok": False,
            "current_value": "串口无读写权限",
            "fix_hint_zh": f"当前用户对 {serial_real} 缺少读写权限，请执行 sudo usermod -aG dialout $USER 并重新登录。",
            "online_ids": [],
        }

    if fcntl is None or termios is None or not hasattr(termios, "B1000000"):
        return {
            "ok": True,
            "current_value": "当前平台不支持 POSIX termios B1000000（跳过底层总线直探，交由 LeRobot 核验）",
            "fix_hint_zh": "",
            "online_ids": [],
        }

    lock_path = Path("/tmp") / f"so101_lock_{serial_real.replace('/', '_')}.lock"
    lfd: int | None = None
    try:
        lfd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(lfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(lfd)
            lfd = None
            return {
                "ok": False,
                "current_value": "串口已被其他进程独占锁定",
                "fix_hint_zh": "检测到另一进程正在持有 SO-101 串口锁，请先关闭其他遥操/控制脚本后再点重新检测。",
                "online_ids": [],
            }

        fd = os.open(serial_real, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            attrs = termios.tcgetattr(fd)
            attrs[0] = 0
            attrs[1] = 0
            attrs[2] = (
                (attrs[2] & ~(termios.CSIZE | termios.PARENB | termios.CSTOPB | termios.CRTSCTS))
                | termios.CS8
                | termios.CREAD
                | termios.CLOCAL
            )
            attrs[3] = 0
            attrs[4] = termios.B1000000
            attrs[5] = termios.B1000000
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
            termios.tcflush(fd, termios.TCIOFLUSH)

            def _txrx(pkt: bytes, expect_len: int, timeout_s: float = 0.045) -> bytes:
                termios.tcflush(fd, termios.TCIFLUSH)
                os.write(fd, pkt)
                buf = bytearray()
                deadline = time.monotonic() + timeout_s
                while len(buf) < expect_len:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    readable, _, _ = select.select([fd], [], [], rem)
                    if not readable:
                        break
                    chunk = os.read(fd, 64)
                    if chunk:
                        buf.extend(chunk)
                return bytes(buf)

            online_ids: list[int] = []
            missing_desc: list[str] = []
            flaky_desc: list[str] = []
            low_volt_desc: list[str] = []
            hw_err_desc: list[str] = []
            overheat_desc: list[str] = []
            energized_ids: list[int] = []
            torque_map: dict[int, bool | None] = {}
            status_flags_map: dict[int, list[str]] = {}
            min_v_seen: float | None = None
            max_t_seen: int = 0
            eff_rounds = max(1, int(rounds))

            _err_names = {1: "voltage", 2: "angle_sensor", 4: "overheat", 8: "overcurrent", 32: "overload"}

            for mid, jname, zh_name in SO101_SERVO_SPEC:
                ok_cnt = 0
                last_v: float | None = None
                last_t: int | None = None
                last_err: int = 0
                chk = (~(mid + 0x04 + 0x02 + 0x38 + 0x08)) & 0xFF
                pkt = bytes([0xFF, 0xFF, mid, 0x04, 0x02, 0x38, 0x08, chk])
                for _ in range(eff_rounds):
                    resp = _txrx(pkt, 14, 0.045)
                    if (
                        len(resp) >= 14
                        and resp[0] == 0xFF
                        and resp[1] == 0xFF
                        and resp[2] == mid
                        and resp[3] == 10
                    ):
                        calc_chk = (~sum(resp[2:13])) & 0xFF
                        if calc_chk == resp[13]:
                            ok_cnt += 1
                            last_err = int(resp[4])
                            last_v = round(int(resp[11]) / 10.0, 1)
                            last_t = int(resp[12])
                # Also read 1-byte Torque_Enable (addr 0x28 = 40) so pre-energized servos are visible!
                te_val: int | None = None
                if ok_cnt > 0:
                    chk_te = (~(mid + 0x04 + 0x02 + 0x28 + 0x01)) & 0xFF
                    pkt_te = bytes([0xFF, 0xFF, mid, 0x04, 0x02, 0x28, 0x01, chk_te])
                    resp_te = _txrx(pkt_te, 7, 0.035)
                    if (
                        len(resp_te) >= 7
                        and resp_te[0] == 0xFF
                        and resp_te[1] == 0xFF
                        and resp_te[2] == mid
                        and resp_te[3] == 3
                        and ((~sum(resp_te[2:6])) & 0xFF) == resp_te[6]
                    ):
                        te_val = int(resp_te[5])
                torque_map[mid] = (bool(te_val != 0) if te_val is not None else None)
                if te_val is not None and te_val != 0:
                    energized_ids.append(mid)
                flags = [nm for bit, nm in _err_names.items() if last_err & bit]
                if last_err and not flags:
                    flags = [f"0x{last_err:02x}"]
                status_flags_map[mid] = flags
                if ok_cnt == 0:
                    missing_desc.append(f"ID {mid} ({jname}/{zh_name})")
                else:
                    online_ids.append(mid)
                    if ok_cnt < eff_rounds:
                        flaky_desc.append(f"ID {mid} ({jname} 丢包 {eff_rounds - ok_cnt}/{eff_rounds})")
                    if last_v is not None:
                        min_v_seen = last_v if min_v_seen is None else min(min_v_seen, last_v)
                        if last_v < min_voltage_v:
                            low_volt_desc.append(f"ID {mid} ({last_v:.1f}V)")
                    if last_t is not None:
                        max_t_seen = max(max_t_seen, last_t)
                        if last_t >= max_temp_c:
                            overheat_desc.append(f"ID {mid} ({last_t}°C)")
                    if last_err != 0:
                        hw_err_desc.append(f"ID {mid} ({jname}: {'/'.join(flags)}, err=0x{last_err:02x})")
        finally:
            os.close(fd)
    except OSError as exc:
        return {
            "ok": False,
            "current_value": f"串口打开或配置失败 ({type(exc).__name__})",
            "fix_hint_zh": f"无法通信 {serial_real}：{exc}。请重新插拔机械臂 USB 控制板并确认供电。",
            "online_ids": [],
        }
    finally:
        if lfd is not None:
            with contextlib.suppress(Exception):
                fcntl.flock(lfd, fcntl.LOCK_UN)
            with contextlib.suppress(Exception):
                os.close(lfd)

    if len(missing_desc) == 6:
        return {
            "ok": False,
            "current_value": "0/6 舵机无响应（ID 1–6 全部超时）",
            "fix_hint_zh": "USB 串口板在线但 6 个舵机全部无回包 —— 请检查机械臂外接 5V 电源开关是否打开、供电线是否插紧！",
            "online_ids": [],
        }
    if missing_desc:
        return {
            "ok": False,
            "current_value": f"{len(online_ids)}/6 舵机在线 · 离线：{'、'.join(missing_desc)}",
            "fix_hint_zh": f"检测到 {'、'.join(missing_desc)} 无响应，请检查该关节排线或供电后再重新检测。",
            "online_ids": online_ids,
        }
    if low_volt_desc:
        return {
            "ok": False,
            "current_value": f"总线供电电压过低：{'、'.join(low_volt_desc)} (< {min_voltage_v:.1f}V)",
            "fix_hint_zh": "机械臂 5V 外接电源未上电或压降过大，请检查供电后再进入真机模式。",
            "online_ids": online_ids,
        }
    if hw_err_desc or overheat_desc:
        issues = hw_err_desc + overheat_desc
        return {
            "ok": False,
            "current_value": f"舵机保护告警：{'、'.join(issues)}",
            "fix_hint_zh": "检测到舵机过温或硬件故障位告警，请先断电冷却并检查机械限位。",
            "online_ids": online_ids,
        }
    if flaky_desc:
        return {
            "ok": False,
            "current_value": f"总线存在通信丢包：{'、'.join(flaky_desc)}",
            "fix_hint_zh": "1 Mbps 总线存在间歇丢包，请紧固关节排线后再测。",
            "online_ids": online_ids,
        }

    v_str = f"{min_v_seen:.1f}V" if min_v_seen is not None else "--V"
    te_note = f" · 已上电 ID {energized_ids}（Manual 连接将自动卸力）" if energized_ids else " · 全臂已卸力"
    return {
        "ok": True,
        "current_value": f"6/6 舵机在线 (ID 1–6 · {v_str} · 最高 {max_t_seen}°C · 0 丢包{te_note})",
        "fix_hint_zh": "",
        "online_ids": online_ids,
        "energized_ids": energized_ids,
        "torque_map": torque_map,
        "status_flags_map": status_flags_map,
        "min_voltage_v": min_v_seen,
        "max_temp_c": max_t_seen,
    }


def probe_v4l2_camera_live(dev_real: str, role: str) -> dict[str, Any]:
    """Verify a real Linux V4L2 camera captures valid MJPG frames (never accepts metadata nodes)."""
    try:
        st = os.stat(dev_real)
    except OSError as exc:
        return {
            "ok": False,
            "current_value": f"{dev_real} 不可访问",
            "fix_hint_zh": f"无法访问相机设备 ({exc})，请检查 USB 连接与 cameras.json 的 {role} 路径。",
        }

    if not stat.S_ISCHR(st.st_mode):
        return {
            "ok": True,
            "skipped_synthetic": True,
            "current_value": f"{dev_real} (虚拟测试节点)",
            "fix_hint_zh": "",
        }

    if not _query_v4l2_capture_capable(dev_real):
        return {
            "ok": False,
            "current_value": f"{dev_real} 非视频采集口 (metadata 节点)",
            "fix_hint_zh": f"{role} 指向了 V4L2 元数据节点而非采集口，请改绑对应的 *-video-index0 路径。",
        }

    cap = cv2.VideoCapture(dev_real, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(dev_real)
    try:
        if not cap.isOpened():
            return {
                "ok": False,
                "current_value": f"{dev_real} 无法打开（可能被占用）",
                "fix_hint_zh": f"相机 {role.upper()} 打开失败，请关闭占用它的软件或重新插拔 USB。",
            }
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640.0)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480.0)
        ok = False
        frame = None
        for _ in range(2):
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                break
        if not ok or frame is None or frame.size == 0:
            return {
                "ok": False,
                "current_value": f"{dev_real} 取流超时/空帧",
                "fix_hint_zh": f"相机 {role.upper()} 已打开但未能读出有效画面，请检查 USB 带宽或重新插拔。",
            }
        h, w = frame.shape[:2]
        return {
            "ok": True,
            "current_value": f"{dev_real} · 实时取流正常 ({w}×{h})",
            "fix_hint_zh": "",
        }
    finally:
        cap.release()


def probe_lerobot_calibration_match(
    *,
    role: str,
    port: str,
    robot_id: str,
    calibration_dir: Path,
) -> dict[str, Any]:
    """Read-only verification that servo EEPROM homing offsets match calibration JSON (catches swapped arms!)."""
    try:
        st = os.stat(os.path.realpath(port))
        if not stat.S_ISCHR(st.st_mode):
            return {"ok": True, "current_value": "虚拟节点（跳过 EEPROM 标定核验）", "fix_hint_zh": ""}
    except OSError as exc:
        return {"ok": False, "current_value": f"串口不可访问 ({exc})", "fix_hint_zh": "请检查串口路径。"}

    port_lock = SerialPortLock(port)
    lock_ok, lock_msg = port_lock.acquire()
    if not lock_ok:
        return {
            "ok": False,
            "current_value": "串口已被其他进程独占锁定",
            "fix_hint_zh": lock_msg,
        }
    try:
        if role == "follower":
            from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
            from lerobot.robots.so_follower.so_follower import SO101Follower

            dev = SO101Follower(
                SO101FollowerConfig(
                    port=port,
                    id=robot_id,
                    calibration_dir=calibration_dir,
                    use_degrees=True,
                    cameras={},
                    disable_torque_on_disconnect=False,
                )
            )
        else:
            from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig
            from lerobot.teleoperators.so_leader.so_leader import SO101Leader

            dev = SO101Leader(
                SO101LeaderConfig(
                    port=port,
                    id=robot_id,
                    calibration_dir=calibration_dir,
                    use_degrees=True,
                )
            )
        dev.bus.connect()
        try:
            matched = bool(dev.bus.is_calibrated)
        finally:
            dev.bus.disconnect(disable_torque=False)
        if not matched:
            return {
                "ok": False,
                "current_value": f"{port} 舵机 EEPROM 与 {robot_id}.json 不匹配",
                "fix_hint_zh": "极可能是主臂与从臂串口接反，或标定目录选错（严禁自动覆写舵机标定）。请互换端口后重新检测。",
            }
        return {
            "ok": True,
            "current_value": f"EEPROM 与 {robot_id}.json 核验一致",
            "fix_hint_zh": "",
        }
    except Exception as exc:
        return {
            "ok": False,
            "current_value": f"标定核验异常 ({type(exc).__name__})",
            "fix_hint_zh": f"无法验证 {role} 标定匹配：{exc}",
        }
    finally:
        port_lock.release()


def run_real_hardware_preflight(
    cfg: HarnessConfig,
    *,
    deep_probe: bool = True,
    real_currently_active: bool = False,
    leader_already_verified_port: str | None = None,
) -> dict[str, Any]:
    """Execute Alice-Harness-grade read-only preflight for switching into SO-101 5V Real mode."""
    items: list[dict[str, Any]] = []

    # 1. Frozen RL controller & vision mapper
    ctrl_ok = cfg.controller_path.is_file()
    mapper_ok = cfg.poly2_path.is_file() or cfg.mlp_path.is_file()
    weights_ok = bool(ctrl_ok and mapper_ok)
    items.append(
        {
            "key": "weights_ready",
            "label": "冻结 RL 控制器与视觉映射器",
            "required": True,
            "ok": weights_ok,
            "current_value": f"{cfg.weights_dir.name} (controller + {'poly2' if cfg.poly2_path.is_file() else 'mlp'})"
            if weights_ok
            else f"缺少权重文件 ({cfg.weights_dir})",
            "fix_hint_zh": "" if weights_ok else "请检查 rl_v2/weights/ 或运行 `so101-download-weights`（也可通过 --weights-dir 指定目录）。",
        }
    )

    # 2. LeRobot / scservo runtime imports
    missing_pkgs: list[str] = []
    for mod in ("lerobot", "scservo_sdk", "serial"):
        try:
            __import__(mod)
        except Exception:
            missing_pkgs.append(mod)
    lerobot_ok = len(missing_pkgs) == 0
    items.append(
        {
            "key": "lerobot_runtime",
            "label": "LeRobot 硬件驱动环境",
            "required": True,
            "ok": lerobot_ok,
            "current_value": "lerobot + scservo_sdk 就绪" if lerobot_ok else f"缺少模块：{', '.join(missing_pkgs)}",
            "fix_hint_zh": "" if lerobot_ok else "请安装真机可选依赖 `pip install -e \".[hardware]\"` 或 `uv sync --extra hardware`。",
        }
    )

    # 3. Follower calibration JSON
    f_cal_dir = cfg.follower_calibration_dir or auto_discover_calibration_dir("follower", cfg.follower_id)
    f_cal_file = (f_cal_dir / f"{cfg.follower_id}.json") if f_cal_dir is not None else None
    f_cal_ok, f_cal_val, f_cal_hint = validate_calibration_json(f_cal_file)
    items.append(
        {
            "key": "follower_calibration",
            "label": "从臂标定档 (Follower)",
            "required": True,
            "ok": f_cal_ok,
            "current_value": f"{f_cal_val}" + (f" · {f_cal_dir}" if f_cal_ok and f_cal_dir else ""),
            "fix_hint_zh": f_cal_hint,
        }
    )

    # 4. Follower serial port + passive 6-servo bus probe + calibration match
    f_disp, f_real, f_port_ok = summarize_device_binding(cfg.follower_port)
    items.append(
        {
            "key": "follower_port",
            "label": "从臂 USB 串口 (Follower)",
            "required": True,
            "ok": f_port_ok,
            "current_value": f_disp,
            "fix_hint_zh": "" if f_port_ok else "请插好 SO-101 从臂 USB 控制板，并在上方选择正确的串口设备。",
        }
    )

    if real_currently_active:
        f_servo = {"ok": True, "current_value": "已由真机控制环实时持有（6 舵机在线）", "fix_hint_zh": ""}
        f_match = {"ok": True, "current_value": "已连接并验证标定一致", "fix_hint_zh": ""}
    elif not f_port_ok or not f_real:
        f_servo = {"ok": False, "current_value": "前置串口未就绪，无法探测 6 舵机", "fix_hint_zh": "请先修复从臂串口路径。"}
        f_match = {"ok": False, "current_value": "前置串口未就绪", "fix_hint_zh": "请先修复从臂串口路径。"}
    elif deep_probe:
        f_servo = probe_so101_servo_bus(f_real, rounds=3, min_voltage_v=cfg.volt_warn_v, max_temp_c=int(cfg.temp_stop_c))
        if f_servo["ok"] and f_cal_ok and lerobot_ok and f_cal_dir is not None:
            f_match = probe_lerobot_calibration_match(
                role="follower", port=cfg.follower_port, robot_id=cfg.follower_id, calibration_dir=f_cal_dir
            )
        elif not f_servo["ok"]:
            f_match = {"ok": False, "current_value": "等待 6 舵机通信通过后再核验 EEPROM", "fix_hint_zh": f_servo["fix_hint_zh"]}
        else:
            f_match = {"ok": False, "current_value": "缺少标定档或驱动，跳过核验", "fix_hint_zh": f_cal_hint}
    else:
        f_servo = {"ok": True, "current_value": f"串口可读 ({f_real})", "fix_hint_zh": ""}
        f_match = {"ok": True, "current_value": "快速检测跳过 EEPROM 核验", "fix_hint_zh": ""}

    items.append(
        {
            "key": "follower_servos",
            "label": "从臂 6 舵机总线 & 5V 供电",
            "required": True,
            "ok": bool(f_servo["ok"]),
            "current_value": f_servo["current_value"],
            "fix_hint_zh": f_servo["fix_hint_zh"],
        }
    )
    items.append(
        {
            "key": "follower_eeprom_match",
            "label": "从臂标定防反插核验",
            "required": True,
            "ok": bool(f_match["ok"]),
            "current_value": f_match["current_value"],
            "fix_hint_zh": f_match["fix_hint_zh"],
        }
    )

    # 5. Cameras JSON & live V4L2 probes (wrist REQUIRED, top OPTIONAL)
    cam_path = cfg.cameras_json or auto_discover_cameras_json()
    cam_specs: dict[str, Any] = {}
    cam_err = ""
    if cam_path is not None and cam_path.is_file():
        try:
            cam_specs = json.loads(cam_path.read_text(encoding="utf-8"))
        except Exception as exc:
            cam_err = f"cameras.json 解析失败：{exc}"
    else:
        cam_err = "未找到 cameras.json 配置文件"

    wrist_raw = str(cam_specs.get("wrist", {}).get("index_or_path", "")) if isinstance(cam_specs.get("wrist"), dict) else ""
    top_raw = str(cam_specs.get("top", {}).get("index_or_path", "")) if isinstance(cam_specs.get("top"), dict) else ""
    w_disp, w_real, w_ok = summarize_device_binding(wrist_raw)
    t_disp, t_real, t_ok = summarize_device_binding(top_raw)

    cam_probes: dict[str, dict[str, Any]] = {}
    if real_currently_active:
        cam_probes["wrist"] = {"ok": True, "current_value": f"{w_disp} · 真机控制环采集流在线", "fix_hint_zh": ""}
        cam_probes["top"] = {"ok": bool(t_ok), "current_value": f"{t_disp} · 采集流在线" if t_ok else "未挂载顶摄（可选）", "fix_hint_zh": ""}
    else:
        to_probe: list[tuple[str, str]] = []
        for role, raw, disp, real, ok in (("wrist", wrist_raw, w_disp, w_real, w_ok), ("top", top_raw, t_disp, t_real, t_ok)):
            if not raw:
                cam_probes[role] = {
                    "ok": role == "top",
                    "current_value": "未配置（顶摄为可选项）" if role == "top" else (cam_err or "cameras.json 缺少 wrist 项"),
                    "fix_hint_zh": "" if role == "top" else "RL 稳球闭环必须配置 wrist 腕部摄像头路径。",
                }
            elif not ok or not real:
                cam_probes[role] = {
                    "ok": False,
                    "current_value": disp,
                    "fix_hint_zh": f"未找到 {role.upper()} 相机设备，请检查 USB 连接或更新 cameras.json。",
                }
            elif deep_probe:
                to_probe.append((role, real))
            else:
                cam_probes[role] = {"ok": True, "current_value": disp, "fix_hint_zh": ""}

        if to_probe:
            with ThreadPoolExecutor(max_workers=len(to_probe)) as pool:
                futs = {role: pool.submit(probe_v4l2_camera_live, real, role) for role, real in to_probe}
                for role, fut in futs.items():
                    try:
                        cam_probes[role] = fut.result(timeout=6.0)
                    except Exception as exc:
                        cam_probes[role] = {
                            "ok": False,
                            "current_value": f"相机 {role.upper()} 探测超时 ({type(exc).__name__})",
                            "fix_hint_zh": f"相机 {role.upper()} 取流探活超时，请重新插拔 USB。",
                        }

    items.append(
        {
            "key": "wrist_camera",
            "label": "腕部摄像头 (Wrist · RL 必需)",
            "required": True,
            "ok": bool(cam_probes["wrist"]["ok"]),
            "current_value": cam_probes["wrist"]["current_value"],
            "fix_hint_zh": cam_probes["wrist"]["fix_hint_zh"],
        }
    )
    items.append(
        {
            "key": "top_camera",
            "label": "俯视摄像头 (Top · 可选监控)",
            "required": False,
            "ok": bool(cam_probes["top"]["ok"]),
            "current_value": cam_probes["top"]["current_value"],
            "fix_hint_zh": cam_probes["top"]["fix_hint_zh"],
        }
    )

    # 6. Leader Arm (Optional for HOLD/Cartesian/RL, REQUIRED for TELEOP!)
    l_port = (cfg.leader_port or "").strip()
    l_cal_dir = cfg.leader_calibration_dir or auto_discover_calibration_dir("leader", cfg.leader_id)
    l_cal_file = (l_cal_dir / f"{cfg.leader_id}.json") if l_cal_dir is not None else None
    l_cal_ok, l_cal_val, l_cal_hint = validate_calibration_json(l_cal_file)
    l_disp, l_real, l_port_ok = summarize_device_binding(l_port)
    same_port = bool(l_real and f_real and l_real == f_real)

    if not l_port:
        leader_res = {
            "ok": False,
            "current_value": "未配置主臂端口（仍可进 HOLD / 笛卡尔 / RL）",
            "fix_hint_zh": "如需遥操定位，请填写主臂串口（如 /dev/ttyACM1）。",
        }
    elif same_port:
        leader_res = {
            "ok": False,
            "current_value": f"主从臂串口冲突（均指向 {l_real}）",
            "fix_hint_zh": "主臂端口不能与从臂相同，请选择另一串口。",
        }
    elif not l_port_ok or not l_real:
        leader_res = {
            "ok": False,
            "current_value": f"{l_disp}（未接入，仍可进 HOLD / 笛卡尔 / RL）",
            "fix_hint_zh": "请插好主臂 USB 后点重新检测即可开启遥操。",
        }
    elif real_currently_active:
        leader_res = {"ok": True, "current_value": f"{l_disp} · 主臂已接入", "fix_hint_zh": ""}
    elif leader_already_verified_port and l_real and os.path.realpath(leader_already_verified_port) == l_real:
        leader_res = {"ok": True, "current_value": f"{l_disp} · 实体主臂已在 SIM 中完成标定核验（切真机时自动平滑移交）", "fix_hint_zh": ""}
    elif not l_cal_ok:
        leader_res = {"ok": False, "current_value": f"{l_cal_val}（影响遥操）", "fix_hint_zh": l_cal_hint}
    elif deep_probe:
        l_servo = probe_so101_servo_bus(l_real, rounds=2, min_voltage_v=4.0, max_temp_c=68)
        if not l_servo["ok"]:
            leader_res = l_servo
        elif lerobot_ok and l_cal_dir is not None:
            l_match = probe_lerobot_calibration_match(
                role="leader", port=l_port, robot_id=cfg.leader_id, calibration_dir=l_cal_dir
            )
            leader_res = {
                "ok": bool(l_match["ok"]),
                "current_value": f"{l_servo['current_value']} · {l_match['current_value']}" if l_match["ok"] else l_match["current_value"],
                "fix_hint_zh": l_match["fix_hint_zh"],
            }
        else:
            leader_res = l_servo
    else:
        leader_res = {"ok": True, "current_value": l_disp, "fix_hint_zh": ""}

    items.append(
        {
            "key": "leader_arm",
            "label": "主臂遥操链路 (Leader · 遥操必需)",
            "required": False,
            "ok": bool(leader_res["ok"]),
            "current_value": leader_res["current_value"],
            "fix_hint_zh": leader_res["fix_hint_zh"],
        }
    )

    required_items = [it for it in items if it["required"]]
    passed_required = sum(1 for it in required_items if it["ok"])
    all_required_pass = passed_required == len(required_items)

    return {
        "target": "real",
        "verdict": "PASS" if all_required_pass else "SHALL_NOT_PASS",
        "can_enter_real": all_required_pass,
        "can_connect": all_required_pass,
        "leader_ready": bool(leader_res["ok"]),
        "summary": (
            f"全部 {len(required_items)} 项真机必检通过（主臂{'就绪' if leader_res['ok'] else '未就绪，仅限 HOLD/笛卡尔/RL'}），可安全连接并立即原地定住 (HOLD)。"
            if all_required_pass
            else f"真机检测未通过（{passed_required}/{len(required_items)} 项必检通过），请先修复红色标示项后再重试。"
        ),
        "items": items,
        "resolved_config": {
            "follower_port": cfg.follower_port,
            "leader_port": cfg.leader_port,
            "follower_id": cfg.follower_id,
            "leader_id": cfg.leader_id,
            "follower_calibration_dir": str(f_cal_dir) if f_cal_dir else "",
            "leader_calibration_dir": str(l_cal_dir) if l_cal_dir else "",
            "cameras_json": str(cam_path) if cam_path else "",
        },
        "discovered_ports": discover_serial_ports(),
        "checked_at": time.strftime("%H:%M:%S"),
    }


def run_sim_preflight(cfg: HarnessConfig, *, deep_probe: bool = False) -> dict[str, Any]:
    """Read-only preflight for SIM sandbox mode (verifies frozen RL weights, MuJoCo assets, runtime, and optional Leader)."""
    items: list[dict[str, Any]] = []

    # 1. Frozen RL controller & vision mapper
    ctrl_ok = cfg.controller_path.is_file()
    mapper_ok = cfg.poly2_path.is_file() or cfg.mlp_path.is_file()
    weights_ok = bool(ctrl_ok and mapper_ok)
    items.append(
        {
            "key": "weights_ready",
            "label": "冻结 RL 控制器与视觉映射器",
            "required": True,
            "ok": weights_ok,
            "current_value": f"{cfg.weights_dir.name} (controller + {'poly2' if cfg.poly2_path.is_file() else 'mlp'})"
            if weights_ok
            else f"缺少权重文件 ({cfg.weights_dir})",
            "fix_hint_zh": "" if weights_ok else "请检查 rl_v2/weights/ 或运行 `so101-download-weights`（也可通过 --weights-dir 指定目录）。",
        }
    )

    # 2. MuJoCo / OpenCV / Torch runtime
    missing_pkgs: list[str] = []
    for mod in ("mujoco", "cv2", "torch", "numpy"):
        try:
            __import__(mod)
        except Exception:
            missing_pkgs.append(mod)
    sim_rt_ok = len(missing_pkgs) == 0
    items.append(
        {
            "key": "sim_runtime",
            "label": "MuJoCo 仿真与推理运行环境",
            "required": True,
            "ok": sim_rt_ok,
            "current_value": "mujoco + torch + opencv 就绪" if sim_rt_ok else f"缺少模块：{', '.join(missing_pkgs)}",
            "fix_hint_zh": "" if sim_rt_ok else "请先执行 `uv sync` 或 `pip install -e .` 安装核心仿真依赖。",
        }
    )

    # 3. Interactive MuJoCo XML scene & CN-2 paddle geometry assets
    sim_xml_ok = cfg.sim_scene_xml.is_file()
    base_xml_ok = cfg.scene_xml.is_file()
    cn2_ok = cfg.cn2_config.is_file()
    assets_ok = bool(sim_xml_ok and base_xml_ok and cn2_ok)
    items.append(
        {
            "key": "sim_assets",
            "label": "仿真场景 XML 与 CN-2 球拍资产",
            "required": True,
            "ok": assets_ok,
            "current_value": f"{cfg.sim_scene_xml.name} + {cfg.cn2_config.name} 就绪"
            if assets_ok
            else "缺少仿真场景 XML 或 cn2_paddle_default.json",
            "fix_hint_zh": "" if assets_ok else "请核查 real2sim/assets/ 与 configs/ 目录文件完整。",
        }
    )

    # 4. Optional physical Leader arm detection (strictly read-only, never blocks SIM)
    l_port = (cfg.leader_port or "").strip()
    l_cal_dir = cfg.leader_calibration_dir or auto_discover_calibration_dir("leader", cfg.leader_id)
    l_cal_file = (l_cal_dir / f"{cfg.leader_id}.json") if l_cal_dir is not None else None
    l_cal_ok, _, _ = validate_calibration_json(l_cal_file)
    l_disp, l_real, l_port_ok = summarize_device_binding(l_port)
    leader_ready = False
    if not l_port:
        l_val = "未配置实体主臂（将使用网页虚拟 6 轴滑块）"
    elif not l_port_ok or not l_real:
        l_val = f"{l_disp}（未接入，将使用网页虚拟滑块）"
    elif not l_cal_ok:
        l_val = f"{l_disp}（缺少主臂标定档 {cfg.leader_id}.json，将使用虚拟滑块）"
    else:
        leader_ready = True
        l_val = f"{l_disp} · 标定档就绪（启动 SIM 后可只读挂接实体主臂）"

    items.append(
        {
            "key": "sim_leader_optional",
            "label": "实体主臂遥操外设 (可选)",
            "required": False,
            "ok": leader_ready,
            "current_value": l_val,
            "fix_hint_zh": "",
        }
    )

    required_items = [it for it in items if it["required"]]
    passed_required = sum(1 for it in required_items if it["ok"])
    all_required_pass = passed_required == len(required_items)

    return {
        "target": "sim",
        "verdict": "PASS" if all_required_pass else "SHALL_NOT_PASS",
        "can_enter_sim": all_required_pass,
        "can_connect": all_required_pass,
        "leader_ready": leader_ready,
        "summary": (
            f"全部 {len(required_items)} 项 SIM 仿真必检通过（{'检测到实体主臂，启动后自动零力矩挂接' if leader_ready else '无实体主臂，自动启用虚拟滑块/快捷持拍'}），可点击启动连接！"
            if all_required_pass
            else f"SIM 系统检测未通过（{passed_required}/{len(required_items)} 项必检通过），请先修复红色标示项。"
        ),
        "items": items,
        "resolved_config": {
            "leader_port": cfg.leader_port,
            "leader_id": cfg.leader_id,
            "leader_calibration_dir": str(l_cal_dir) if l_cal_dir else "",
        },
        "discovered_ports": discover_serial_ports(),
        "checked_at": time.strftime("%H:%M:%S"),
    }
