# SO-101 · 5V Ping-Pong Balancing Sim2Real & RL Studio (EP24–32)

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
> - **Interactive Test Harness & Operational-Space Stack (`rl_v2/` · `v0.8.0`)**: Single-source-of-truth operational-space control contract (`BladeTaskCommand` / `BladeOperationalSpaceMapper` / 3-state `BiasConsistentBallEKF3State` + Smith Predictor with `< 1e-6` 300-step env-to-FSM parity), `960 Hz` (`condim=6`) rolling-contact MuJoCo physics (`e_sim ≈ 0.69–0.71 < 1.0`), 4-DOF `SE(3)` paddle-in-jaw geometry & `0.40 s` rolling-ball auto-leveler, locked V4L2 manual exposure + `/dev/v4l/by-path/` 3-camera (`wrist` / `top` / `side`) 3D triangulation & parallel H.264 recording, 5-phase operational-space juggling supervisor, and `132/132` passing automated unit/integration tests.
> - **Pending physical acceptance**: Staged `v0.8.0` physical 5V SO-101 balance trials and 30 s hardware chirp/drop identification are to be executed manually by the operator using the real-robot workflow below.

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

1. **Step 1 · `Select Mode` (Standby & Lightweight Preflight)**: Opens with zero serial ports, zero cameras, and zero MuJoCo threads. Selecting `SIM` or `REAL` runs read-only hardware preflight (Option A 5V median gating, independent `Dry-Run`, and Leader check for REAL); connecting enters Prepare unpowered (`Torque OFF`).
2. **Step 2 · `Prepare` (Unified Leader Teleop → `Finish Preparation` Freeze)**: The topbar and orthogonal State Tree strip continuously expose **`paddle_grasp_state`** (`NO_PADDLE` / `GRASPING` / `GRASPED` / `GRASPED_OCCLUDED`) and **`policy_activation_state`** (`INACTIVE` / `PREPARING` / `ACTIVE`). Click **`🕹️ Prepare (Teleop)`** to grasp the bare wooden handle with the Leader arm (no tape required; `AdaptiveGripperGuard` safely holds `[7%, 55%]`; SIM without a physical leader falls back to virtual sliders + Quick Grasp), then click **`✅ Finish Preparation`** (zero heavy blockers — freezes immediately in `HOLD` so you can let go of the Leader arm) to enter **`RL Mode`**.
3. **Step 3 · `RL Mode` (Lightweight 4-Item Check + Auto Move to Ready → `ACTIVE`)**: Enters stationary `HOLD` (`INACTIVE`) with an optional taped-handle checkbox and 1-click **`↩ Return to Prepare`** (keeps `HOLD` without dropping torque):
   - **`▶ Start RL Mode`**: Runs a lightweight 4-item check (5V/temp OK, wrist cam live, `7% ≤ F6 ≤ 55%` non-empty jaws, red rubber visible). If not ready (e.g. empty closed claw `F6=1%` or occluded camera), stays safely in `HOLD` showing **`⏳ Policy Inactive — Preparing`** (`PREPARING`) with a clear reason and 1-click Return to Prepare. Once ready, stays in `PREPARING` while smoothly moving via `System0LiftToReadyPlanner` (`≤ 24°/s`, anti-scrape, frozen jaws) to the canonical Ready pose (preserving any manual `level_trim` or skipping if already within `6°`), completes `0.8 s` gravity sag calibration, and switches to **`🟢 Policy Active`** (`ACTIVE` / `RL_ARMED` / `RL_ACTIVE`).
   - **`⏹ Cancel RL Mode`**: Preempts move-to-ready or active RL immediately and freezes in `HOLD` (`INACTIVE`).
4. **Persistent Bottom Safety Footer & Zero-Crash Fault-Hold (Every Mode)**:
   - **`🛑 Emergency Stop`** (`Space`): `<35 ms` immediate freeze with **Resume**, **Return to REST**, or **Disconnect & Torque OFF**.
   - **`⏹ Stop & Finish`**: **Return to REST** (3-waypoint anti-scrape smooth retract; keeps jaws closed when optional tape checkbox is enabled) or **Disconnect & Torque OFF**.
   - **Zero-Crash Fault-Hold**: Any runtime fault freezes in-place (`HOLD`) and raises an explicit warning modal with 1-click Return to REST instead of crashing or dropping torque.

### Complete State Machine & Interaction Flow (`v0.8.0`)

> **Core Safety & Usability Rule**: Connecting enters unpowered (`Torque OFF`), while **`paddle_grasp_state`** and **`policy_activation_state`** are tracked orthogonally in the State Tree. `Finish Preparation` never stalls on heavy visual/tilt walls, while `Start RL Mode` enforces the 4-item lightweight check (preventing empty-claw `F6=1%` false activation) and smoothly moves to the canonical Ready pose before activating RL.

```mermaid
flowchart TD
    S0["a-b. Select Mode: SIM / REAL (Option A Preflight PASS -> Torque OFF)<br/>State Tree: NO_PADDLE · Policy INACTIVE"] --> PREP

    subgraph PREP["c-d. Prepare (Unified Leader Teleop · Bare Handle Default)"]
        PT["Prepare (Start Teleop): Soft-catchup <=36 deg/s grasp<br/>State Tree: GRASPING -> GRASPED (7%<=F6<=55% & blade visible)"]
        PT --> FIN["Finish Preparation: Zero heavy blockers -> Immediate HOLD (release Leader)"]
    end

    FIN --> RSEL

    subgraph RLM["e. RL Mode (Lightweight 4-Item Check -> Auto Ready Pose -> Policy Active)"]
        RSEL["RL Mode (HOLD · Policy INACTIVE)<br/>Balance (No Tape) / Juggle (Tape Req) · Return to Prepare"] --> CLICK["Click Start RL Mode"]
        CLICK --> CHK{"Lightweight 4-Item Check<br/>5V/Temp · Wrist Cam · 7%<=F6<=55% · Blade Visible"}
        CHK -- "Not Ready (e.g. Empty Claw 1%)" --> WAIT["Stay HOLD: Policy Inactive, Preparing (PREPARING)<br/>Show reason · 1-click Return to Prepare"]
        WAIT -. "Auto-continue when ready" .-> MOVE
        CHK -- "All Pass" --> MOVE["Policy Inactive, Preparing (PREPARING)<br/>Anti-scrape smooth move to Ready (<=24 deg/s, frozen jaws) -> 0.8s sag_cal"]
        MOVE --> ACT["Policy Active (ACTIVE · RL_ARMED / RL_ACTIVE)<br/>30 Hz control on ball · auto-return to Ready when clear"]
        ACT -- "Cancel RL Mode" --> RSEL
    end

    WAIT -- "Return to Prepare (Keep HOLD)" --> PT
    RSEL --> RET["f. Stop & End: E-Stop / Return to REST (anti-scrape) / Fault-Hold Modal"]
    ACT --> RET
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
   - Copy `configs/cameras.example.json` to `configs/cameras.json` and bind your wrist camera (required) plus optional top/side cameras for 3D triangulation and synchronized recording (prefer stable `/dev/v4l/by-path/*-video-index0` or `/dev/v4l/by-id/*-video-index0` on Linux).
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
pytest -q real2sim/tests/ rl_v2/tests/
```

- **License**: Original code and docs are licensed under **[Apache License 2.0](LICENSE)**. The frozen upstream baseline in [`balance/`](balance/LICENSE) retains its original **MIT License** and 50/50 SHA-256 integrity lock (`balance/MANIFEST.json`).
- **Citation**: See [`CITATION.cff`](CITATION.cff).
