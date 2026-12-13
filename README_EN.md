# SO-101 · 5V Ping-Pong Balancing Sim2Real & RL Studio (EP29–36)

<p align="left">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%20--%203.13-3776AB.svg" alt="Python 3.10-3.13" />
  <img src="https://img.shields.io/badge/OS-Linux%20%7C%20macOS%20%7C%20Windows_(SIM)-2EA44F.svg" alt="Cross-Platform" />
  <a href="https://huggingface.co/yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203"><img src="https://img.shields.io/badge/HuggingFace-Weights_v2-FFD21E.svg" alt="HF Weights" /></a>
  <a href="README.md"><img src="https://img.shields.io/badge/文档-简体中文-D9381E.svg" alt="Chinese README" /></a>
</p>

**[简体中文](README.md)** · **English Documentation** · **[RL & Harness Manual](rl_v2/README.md)** · **[Contributing](CONTRIBUTING.md)** · **[Changelog](CHANGELOG.md)**

Open-source **Real2Sim calibration (`real2sim/`) + grasp-robust PPO & monocular vision estimation (`rl_v2/`) + zero-CDN interactive Sim & Real Web Test Harness (`rl_v2/harness/`)** for balancing a 40 mm ping-pong ball on a stock **5V SO-101 robot arm** holding an off-the-shelf **`118.0 g` YINHE CN-2 CS** paddle (zero gripper disassembly, zero 3D-printed task props).

**Frozen V2 weights (`760 KB`, SHA-256 verified) are bundled out-of-the-box** — anyone on **Linux, macOS, or Windows** can clone and launch the interactive 3D MuJoCo balancing studio in under 3 minutes with zero hardware.

> **Evidence-Layer Transparency**:
> - **Real2Sim hardware calibration (`real2sim/` + `reports/real2sim_v2/`)**: Measured `118.0 g` paddle (`L_com = 138.0 mm`), 5 × 30 Hz calibrated teleop datasets (`8,406` frames, zero drops), 5V STS3215 SysID holdout **`0.517°` RMSE** (`3.46×` better than upstream `1.789°`), pinhole wrist-camera alignment **`IoU = 0.8965`**, and `0.21%` empty-blade glare false positive rate on 882 real video frames.
> - **Offline RL training & closed-loop blind eval (`rl_v2/` + `reports/rl_v2/`)**: **V2.1 Unified Put-Down + Low-Drop Bounce-Damping PPO** warm-started from 30.72M-step V2 weights and fine-tuned on Colab L4 ([HuggingFace Hub](https://huggingface.co/yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203)) with physically passive ping-pong restitution (`e ∈ [0, 0.78]`), monocular parallax DR, and bounce-parallax-safe `FdVelV2`. Preserves exact **`92.0%` (`184/200`)** on the canonical V2 put-down vision benchmark (`DR=0.5`, `Poly2`), reaches **`91.5%`** on real-bounce put-down (`e≈0.60`), **`79.5%`** on `15–60 mm` low vertical drops (`e≈0.70`, mean peak bounce `3.5 mm`), **`74.5%`** on `15–100 mm` wide drops with `MLP EstimatorV2`, and lifts the 24-case interactive real-bounce workbench (`3–100 mm`, `e≈0.68`, `lat=2`) from `33.3% (8/24)` to **`79.2% (19/24)`** (`12/12 = 100%` across `3–100 mm` level drops, `100%` final-3s settled, zero juggling).
> - **Interactive Test Harness (`rl_v2/harness/`)**: Verified with full automated unit/integration tests and browser end-to-end QA (`STANDBY` default landing, read-only system preflight, disconnect-first mode lock, 5-gate single-source-of-truth `RUN RL` admission, H.264 synchronized telemetry replay, bilingual `中文 / EN` UI v2).
> - **Pending physical acceptance**: 20 independent physical 5V SO-101 drop-and-balance trials are to be executed manually by the operator using the real-robot workflow below.

---

## 1. 3-Minute Quickstart (Single Unified Entry for Both SIM & REAL)

Both **SIM** (with or without a physical Leader arm) and **REAL** share the **exact same startup command** — no mode-specific CLI flags needed:

### Option A: `uv` (Recommended)

```bash
git clone https://github.com/Yanshi-Robotics/pingpong-harness.git
cd pingpong-harness
uv sync
uv run so101-balance-harness
```

### Option B: Standard `venv` + `pip` (or Portable Launcher)

```bash
git clone https://github.com/Yanshi-Robotics/pingpong-harness.git
cd pingpong-harness

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
so101-balance-harness

# Or via the portable launcher (auto-detects active venv / .venv and MUJOCO_GL):
./scripts/launch_balance_harness.sh
```

```powershell
# Windows (PowerShell) — same unified entry
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
so101-balance-harness
# Or: .\scripts\launch_balance_harness.ps1
```

> **How the Unified Entry Works Automatically**:
> - Launches cleanly into **`Select Mode` (STANDBY)** with zero serial ports, cameras, or MuJoCo threads held; pick `SIM` or `REAL` directly inside the browser.
> - **Auto-detects physical Leader arm**: if a calibrated SO-101 Leader arm is plugged in, `SIM` attaches it read-only (zero torque) and `REAL` uses it for teleop; if no Leader arm is plugged in, `SIM` never blocks and automatically switches to web virtual sliders + Quick Ready.
> - Switching between `SIM` and `REAL` requires no restart — click **`Stop & Finish` → `Disconnect & Torque OFF`** to return to `Select Mode`.
> - *(Optional overrides for multi-venv or CI/headless isolation: `HARNESS_PYTHON=/path/to/python ./scripts/launch_balance_harness.sh`, `--port 8181`, or `--leader-port ""` to skip physical leader probing.)*

Open **`http://127.0.0.1:8180/`** (zero-scroll `100dvh` studio workbench; click the top-right **`?`** button for the full usage guide, **`Poly2 / MLP`** & `10s auto-stop` settings, Run replay & CSV export, **`EN / 中文`** switch, and Light/Dark theme):

1. **Step 1 · `Select Mode` (Standby with Studio Preview Thumbnails)**: Opens with zero serial ports, zero cameras, and zero MuJoCo threads. The left workspace displays pre-rendered studio preview thumbnails for MuJoCo 3D & Wrist Cam alongside the **Vision-Only Radar** and **5V Motor Telemetry Dashboard**; the right sidebar shows only `SIM` / `REAL` selection and read-only preflight.
2. **Step 2 · `Prepare Mode` (Minimal 2-Action Flow: `Start Teleop` → `Prepare Complete`)**: Arm starts at `REST` and verifies prepare readiness (5V/temp, camera, leader). Click **`🕹️ Start Teleop`** (with built-in `≤ 36°/s` smooth soft-catchup — no alignment deadlock) to grasp and position the paddle, then explicitly click **`✅ Prepare Complete`** to lock your exact posture as `q_prepare` and enter **`RL Mode`** (in SIM without a physical leader, expand the virtual sliders drawer for quick positioning).
3. **Step 3 · `RL Mode` (Strictly 2 Actions: `Start RL Mode` / `Cancel RL Mode`)**: Arm enters stationary (`HOLD`) with all pose edits locked:
   - **`▶ Start RL Mode`**: Enables unified put-down & low-drop bounce-damping RL balancing. In **SIM**, drag the 40 mm physical ball token (or pick the live ball off the paddle/desk directly) into 3D space above the **MuJoCo 3D paddle** (scroll mouse wheel while dragging to adjust drop height `8–180 mm`, default `50 mm`, with a live vertical plumb-line) and release — MuJoCo gravity (`-9.81 m/s²`) and realistic ping-pong restitution (`e ≈ 0.65–0.70`) take over with zero teleportation (releasing outside the paddle lets the ball fall naturally onto the desk; the Vision Radar strictly displays live detector output, decoupled from MuJoCo ground truth). In **REAL**, the wrist viewport streams the live V4L2 camera while MuJoCo mirrors real joints (simulated drops disabled). When a ball is gently placed or dropped from low height (2 bounce-tolerant arming frames), 30 Hz RL damps the bounce into quiet centered equilibrium; when the ball leaves, the Run archives H.264 video + 4-channel SVG telemetry and the arm **smoothly cosine-ramps back to your saved Prepare pose** before re-arming.
   - **`⏹ Cancel RL Mode`**: Immediately stops RL/return motion and holds stationary (`HOLD`, ignoring balls).
4. **Persistent Bottom Safety Footer (Every Mode)**:
   - **`🛑 Emergency Stop`** (`Space`): `<35 ms` immediate freeze (preserves `Torque OFF` if unpowered) with **Resume** or **Disconnect & Torque OFF**.
   - **`⏹ Stop & Finish`**: **Return to REST** (3-waypoint anti-scrape smooth retract; keeps jaws closed in Manual/taped mode before unloading torque) or **Disconnect & Torque OFF** back to `Select Mode`.

### Complete State Machine & Interaction Flow (`v0.4.0`)

> **Core Power-On Safety Rule**: **`Manual` Prepare Mode is strictly unpowered (`Torque OFF`)**. Regardless of path (`Manual → Lock & Lift to Ready` or `Teleop → Start Teleop`), **every action that energizes servo torque must pass the live Pre-Power-On Gate** (6/6 bus health, 5V rail `> 4.4 V`, temperature `< 55 °C`, valid encoder bounds, non-E-Stop, plus wrist red-rubber alignment for Manual or Leader readiness for Teleop). Any failing item locks both the UI button and backend torque-enable calls.

```mermaid
flowchart TD
    S0["1. Select Mode: SIM Sandbox / REAL 5V Robot (connects unpowered Torque OFF)"] --> PSEL

    subgraph PREP["2. Prepare Mode (3 Entries · Default Unpowered)"]
        PSEL["Choose Prepare Method"] --> PM["Manual (Default · Torque OFF): Mount/tape paddle with wrist alignment guide"]
        PSEL --> PT["Teleop (Leader Arm): Unpowered until Start Teleop passes power-on gate"]
        PSEL --> PV["VLA (Auto-Grasp · Coming Soon): Visible button placeholder, disabled"]

        PM --> GATE1{"Pre-Power-On Gate: Bus / 5V / Temp / Encoders / Red Blade Visible"}
        GATE1 -- "Any Fail" --> BLOCK1["Block Power-On: Button Disabled + Exact Blocker List"]
        GATE1 -- "All PASS" --> LIFT["Lock & Lift to Ready: Zero-jump lock -> 3-waypoint anti-scrape lift to q_ready"]

        PT --> GATE2{"Pre-Power-On Gate: Bus / 5V / Temp / Encoders / Leader Ready"}
        GATE2 -- "Any Fail" --> BLOCK2["Block Power-On"]
        GATE2 -- "All PASS" --> TEL["Start Teleop -> Prepare Complete: Soft-catchup grasp + smooth wrist leveling"]
    end

    LIFT --> RSEL
    TEL --> RSEL

    subgraph RLM["3. RL Mode (Dual Strategy · Single Wrist Camera)"]
        RSEL["Select RL Task Mode"] --> RB["RL Mode · Balance (Primary): V3 Quiet-5V Balance Policy · No Tape Required"]
        RSEL --> RJ["RL Mode · Juggling (5-15 cm): Juggle V1 Balance-First Policy · Tape Required"]
        RB --> RUN["Start RL Mode / Cancel RL Mode"]
        RJ --> RUN
    end

    RUN --> RET["Stop & End (System-0 Anti-Scrape Retract): Keeps jaws closed in Manual/taped mode -> Torque OFF on desk"]
```

---

## 2. Cross-Platform Compatibility Matrix

| OS | `SIM` Sandbox | `REAL` 5V Hardware | `MUJOCO_GL` Auto-Detection | Serial Port Naming | Optional `ffmpeg` |
| --- | --- | --- | --- | --- | --- |
| **Linux** (`x86_64` / `ARM64`) | Full | **Full (Recommended)** | Probes `egl`, falls back to `osmesa` | `/dev/ttyACM0`, `/dev/serial/by-id/*` | Recommended for H.264 browser replay |
| **macOS** (Apple Silicon / Intel) | Full | Experimental (via LeRobot) | Native CGL (unset) | `/dev/cu.usbmodem*` | `brew install ffmpeg` |
| **Windows 10/11** | Full | Experimental (skips POSIX raw bus probe) | Native WGL (unset) | `COM3`, `COM4` (auto-discovered) | `winget install Gyan.FFmpeg` |

---

## 3. Physical 5V SO-101 Hardware Bringup

1. **Install hardware extras**:
   ```bash
   pip install -e ".[hardware]"   # or: uv sync --extra hardware
   ```
2. **Prepare calibration & cameras**:
   - Place LeRobot calibration JSONs under `calibration/{follower,leader}/so101-{follower,leader}.json` or `~/.cache/huggingface/lerobot/calibration/`.
   - Copy `configs/cameras.example.json` to `configs/cameras.json` and bind your wrist camera (required) and optional top camera (prefer stable `/dev/v4l/by-id/*-video-index0` on Linux).
3. **Run Read-Only Preflight & Dry-Run First**:
   - Select **`REAL 5V Robot`** in Step 0 to run the 7-item read-only hardware check (6-servo bus voltage/temp, EEPROM anti-swap calibration verification, live V4L2 frames).
   - Always launch **`Dry-Run`** first (zero torque writes) and open **`🔬 Vision Diag`** to tune lighting, red rubber coverage, and glare before powering motors.
4. **Mandatory 5V Safety Rules** (see [`SECURITY.md`](SECURITY.md)):
   - 4-layer STS3215 protection is enforced (`arm_kp=32, arm_kd=32, gripper_kp=16, gripper_torque_limit=300`, `wrist_flex ∈ [-90°, +85°]`).
   - Always support the arm and 118 g paddle by hand before confirming **Safe Torque OFF**.
   - Cool down every **3–5 minutes** of continuous powered holding (`52 °C` warn / `58 °C` auto-stop / `< 4.4 V` RL gate). Press `Space` / `H` anytime for instant `HOLD`.

---

## 4. Weights & HuggingFace Model Sync

Bundled weights live in [`rl_v2/weights/`](rl_v2/weights/) and stay synced with [`yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203`](https://huggingface.co/yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203):

```bash
# Offline SHA-256 verification against MANIFEST.json
so101-download-weights --verify

# Pull / refresh canonical release weights from HuggingFace Hub
so101-download-weights --force

# Optional mirror (e.g. China)
HF_ENDPOINT=https://hf-mirror.com so101-download-weights --force
```

---

## 5. Development Tests, License & Citation

```bash
python3 scripts/check_oss_hygiene.py
pytest -v real2sim/tests/test_gripper_guard.py rl_v2/tests/test_env_invariants.py rl_v2/tests/test_harness.py
```

- **License**: Original code and docs are licensed under **[Apache License 2.0](LICENSE)**. The frozen upstream baseline in [`balance/`](balance/LICENSE) retains its original **MIT License** and 50/50 SHA-256 integrity lock (`balance/MANIFEST.json`).
- **Citation**: See [`CITATION.cff`](CITATION.cff).
