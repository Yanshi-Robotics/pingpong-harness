# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.0] - 2026-12-11

### Changed
- **Repository & Package Rename (`pingpong-harness`)**:
  - Unified repository folder, GitHub remote (`Yanshi-Robotics/pingpong-harness`), Python package (`name = "pingpong-harness"`), and primary CLI entrypoints (`pingpong-harness`, `pingpong-download-weights`) while preserving backward-compatible script aliases (`so101-balance-harness`, `so101-download-weights`).

### Fixed
- **REAL Manual Mode Motor #2 Lockup & Fault-Tolerant STS3215 Torque Control**:
  - Ported fault-tolerant STS3215 release semantics into `real2sim/gripper_guard.py` (`safe_disable_torque_all()` now writes `Torque_Enable=0` with `raise_on_error=False` and verifies hardware readback across IDs 1–6 even when a servo enters `Overload`/`Overheating` protection; added `decode_sts3215_status()` and `read_motor_torque_and_status()`).
  - Fixed REAL connect torque-state lie (reads actual `Torque_Enable` & `Status` on connect and verifies release), eliminated the 30 Hz `Goal_Position` fallthrough that silently re-energized servos after a failed `Torque_Enable=0` write, fixed `safe_enable_torque_staggered()` Step 1/2/3 rollback across all touched motors, and fixed `disconnect_and_torque_off()` to always issue hardware torque release regardless of cached state.
  - Added per-motor `ON/OFF` & `Status` fault pills (`OVERLOAD`, etc.), a 1-click **Force Release Torque (`force_release_torque`)** control, and energized `Teleop -> Manual` hand-support confirmation.
- **REAL Kinematics Alignment (`Cartesian` Parity) & Non-Level Paddle Elimination**:
  - Aligned `CartesianLeveler.gripper_fk()` and `_InteractiveSimWorld.live_gripper_fk()` with `Lets-Build-Robots-S1-SO101/Cartesian/so101_model.py` (`decompose_gripper_pose_so101()` zero-coupling `R_ref` decomposition, verified `0.00°` match across poses) and replaced static half-travel guess with `load_calibration_half_travel_deg()`.
  - Added `REAL_HIGH_MARGIN_READY_Q_DEG = (0, -68, +38, +64, -78)` (`21°` margin below `+85°` `wrist_flex` soft stop), stopped `Prepare Complete` from auto-leveling uncalibrated REAL paddles against hardcoded MuJoCo geometry, and added 5-DoF `level_trim` (`Pitch ±1°/±3°`, `Roll ±1°/±3°`, `Z ±5 mm`), persistent `save_level_ready` (`runs_local/bench_level_calib.json`), and 1-click `calibrate_vision_center` (`±20 mm` clamped vision zero-offset).

### Added
- **Multi-Mode Real-Robot Test Suite, Optional Top-Cam Fusion & Juggle V2 (`GRU` / `TCN` / `41-D Dual-Cam`)**:
  - Added `rl_v2/harness/top_vision.py` (`TopBallBladeDetector`) with red-blade ROI clutter/white-basket rejection, online affine calibration against wrist cam, apparent-radius height estimation, SIM `<camera name="top"/>` rendering, and live Top-Cam PiP overlay in `:8180`.
  - Upgraded `rl_v2/ppo_v2.py` (`RecurrentActorCriticV2` GRU, `TCNActorCriticV2` causal 16-frame TCN), `rl_v2/env_cn2_juggle.py` (41-D `dualcam` observation mode), `rl_v2/harness/juggle_supervisor.py` (Wrist+Top blind-flight bridging + hidden-state reset), `rl_v2/distill_juggle_dagger.py` (exact full-episode BPTT GRU & left-padded TCN DAgger), and `rl_v2/env_cn2.py` (wide-grasp `16°–48°` + high-margin Balance V4 DR).
  - Added 1-click multi-policy hot-switching in `:8180` across Balance (`V3 Quiet-5V`, `V4 Wide-Grasp`, `V4 High-Margin`, `V3 Agile`, `V2.1`) and Juggle (`V2 Dual-Cam GRU`, `V2 Dual-Cam MLP`, `V2 GRU`, `V2 TCN`, `V1 MLP`), plus `Wrist Only` vs `Wrist+Top Fusion` switching.

## [0.4.0] - 2026-12-10

### Added
- **3-Entry Prepare Mode (`Manual` / `Teleop` / disabled `VLA` placeholder) & Universal Pre-Power-On Gate**:
  - Added unpowered **`Manual` Prepare Mode** (`Torque OFF` on connect and during mounting/taping, with wrist-camera red-rubber alignment overlay), allowing single-arm operation without requiring a physical Leader arm.
  - Added a single-source-of-truth **`evaluate_power_on_gate()`** safety gate enforced before **any** servo torque enablement across both `Manual → Lock & Lift to Ready` and `Teleop → Start Teleop` (bus 6/6 online, 5V voltage > 4.4 V, temperature < 55 °C, valid encoder/joint envelope, non-E-Stop, non-Dry-Run, plus red-rubber alignment for Manual or Leader readiness for Teleop).
  - Added **`System0LiftToReadyPlanner`** (`<= 24°/s`, 4-stage anti-scrape lift from desk/manual pose to calibrated `q_ready`, `< 35 ms` E-Stop preemptible) and `keep_gripper_closed` mode on `System0RetractPlanner` so tape-reinforced paddles are never pried open during Return-to-Rest.
  - Added visible `VLA` (auto-grasp) button placeholder in Prepare Mode set to `disabled` for future integration.
- **Dual RL Mode (`RL Mode · Balance` vs `RL Mode · Juggling / 击球`) — Balance-First Hierarchical Architecture**:
  - Preserved all frozen V2.1 (`rl_v2/weights/`) and V3 Balance (`rl_v2/outputs/v3_20261209/weights_v3/`) assets untouched while adding an independent **`RL Mode · Juggling (5–15 cm)`** task slot with mandatory tape-reinforcement confirmation and two selectable rhythms (`Steady Pop` balance-tap-catch-rebalance cycle & `Rhythm Juggle` with automatic V3 Balance edge-rescue fallback).
  - Added passive-restitution-verified (`dt = 0.001 s`, `e_eff ∈ [0.60, 0.78]`) single-wrist-camera blind-flight juggling environment (`rl_v2/env_cn2_juggle.py`), PPO trainer (`rl_v2/train_juggle_v1.py`), closed-loop `VisionNet V3` evaluator (`rl_v2/eval_juggle_v1.py`), and Colab L4 runner (`rl_v2/colab_juggle_runner.py`).
- **Complete State Machine & Workflow Documentation**:
  - Added full state-machine Mermaid flowcharts and interaction specs to `README.md` and `README_EN.md`.

## [0.3.1] - 2026-12-10

### Added
- **V3 Full-Blade Edge Recovery, 6 Switchable SIM Backgrounds, `VisionNet V3` & Quiet-5V PPO**:
  - Replaced legacy 74 mm raycast circle with exact CN-2 red-rubber contour (`100%` top-view raycast coverage), upgraded HSV perimeter/shoulder recovery (`12/12` edge sweep, `0.63%` real empty-blade FP), and widened FSM bounds to true CN-2 blade contour (`84 mm`).
  - Built 6 zero-collision live switchable SIM backgrounds (`studio_clean`, 1:1 `real_workbench`, `white_desk_glare`, `warm_wood_home`, `red_clutter_hard`, `random_dr`) and 5-layer cluttered background DR.
  - Trained `VisionNet V3` (`53,998` params, `1.55 ms/frame` desktop CPU, `ball_thresh = 0.85` real-video calibrated with `0.00%` FSM false-arm rate across 474 glare frames and `+37.8%` more real ball detections than HSV) and `--v3-quiet-5v` PPO (`cn2_v3_edge_seed1`), passing **6/6** 200-ep unseen-seed blind gates (`96.0%` put-down, `96.5%` 60 mm drop, `91.5%` 100 mm drop, `88.5%` 360° perimeter edge, `97.5%` cluttered backgrounds vs V2.1 `3.0%`, `-82.1%` steady-state chatter, `0.08%` 5V elbow saturation vs V2.1 `36.93%`).

## [0.3.0] - 2026-12-08

### Added
- **Workbench UI v3 & 2-Button Prepare/RL Workflow**:
  - Rebuilt 100vh zero-scroll two-column Workbench UI (`Select Mode` → `Prepare Mode` → `RL Mode`) with offline MuJoCo studio preview thumbnails in standby, vision-only ball radar, and persistent Emergency Stop / Stop & Finish footer.
  - Simplified `Prepare Mode` to explicit `Start Teleop` (smooth soft-catchup `<= 36 deg/s`) → manual `Prepare Complete`, and `RL Mode` to strictly two controls (`Start RL Mode` with empty-blade return to saved Prepare pose + auto-rearm, and `Cancel RL Mode`).
  - Added automatic smooth wrist-only leveling (`wrist_flex` + `wrist_roll`, `<= 0.35 rad/s`) on `Prepare Complete` for tilts in `(2°, 25°]` with desk-clearance guards (`z >= 115 mm` before & after), gravity-sag and gripper-bite preservation, `leveling_prepare` progress display, and `< 35 ms` E-Stop preemption (without adding any UI buttons).
  - Added System 0 3-waypoint anti-scrape Return-to-Rest planner (`rl_v2/harness/retract.py`).
- **True 3D Physical Ball Drop & V2.1 Bounce-Damping RL Policy**:
  - Upgraded SIM ball dragging to true rigid-body release (`scene_sim_interactive.xml` passive bounce `e ≈ 0.65–0.70`) and bounce-parallax-safe `FdVelV2` v3.
  - Retrained and synced V2.1 bounce-damping PPO policy (`controller_v2.pt`) supporting both gentle put-down (`92.0%` canonical pass rate) and 15–60 mm vertical low-drop catching (`79.5%` pass rate).
- **Unified Quick Start & Version Visibility**:
  - Documented single unified launcher (`so101-balance-harness` / `./scripts/launch_balance_harness.sh`) across `README.md`, `README_EN.md`, and `rl_v2/README.md`.
  - Exposed unified `0.3.0` version across `pyproject.toml`, `real2sim/pyproject.toml`, `CITATION.cff`, `rl_v2/__init__.py`, CLI `--version`, `/api/state`, and the Web UI topbar badge.

### Fixed
- **REAL 5V SO-101 Connect & Hardware Safety Hardening (Independent Audit P0/P1)**:
  - **Goal-Before-Torque Ordering & Staggered Power-On**: Removed LeRobot `with bus.torque_disabled():` auto-torque-on side effect from `configure_safe_follower_registers()`, implemented read-before-write EEPROM sync with explicit `Lock=0/1` handling (zero redundant flash writes), ACK-verified per-motor `Goal_Position` latching before energizing, 15 ms staggered per-motor torque-on with full RX+TX serial buffer flush (`reset_input_buffer`/`reset_output_buffer`), atomic rollback of half-enabled motors on startup failure, and Chinese joint-ID diagnostics (`ID 3 · elbow_flex`).
  - **Present_Load / Present_Current Sign Decoding**: Fixed double 10-bit sign-mask corruption on LeRobot-decoded `Present_Load` / `Present_Velocity` (which turned `-0.1%` noise into `-102.3%` and falsely locked F6 in mid-air) and added explicit bit-15 sign-magnitude decoding for `Present_Current`.
  - **Gripper Bite & Mid-Air Drop Protection**: Preserved commanded `grip_cmd_prev_pct` and `q_cmd_prev_deg` across `Prepare Complete` / `HOLD` / `Cancel RL` / `E-Stop` / `DROP` transitions; gated `Return to Rest` paddle-removal check strictly on `gripper_holding` instead of camera-dependent `paddle_grasped`; widened `AdaptiveGripperGuard.handle_max_open_pct` to `45%`; added non-wrapping Position-Mode `wrist_roll` bounds `[-175°, +175°]` and rest-aware `wrist_flex` ceiling so a resting arm at `86°–105°` does not snap at connect.
  - **Serial Locking, Concurrency & Launcher**: Shared `SerialPortLock` (`flock` on `realpath`) across preflight, Real, and Sim physical-leader paths; separated read vs write error counters and made secondary telemetry reads non-fatal; waited on real hardware torque-off ACK in `disconnect_and_torque_off()`; released `manager._lock` during slow preflight/connect I/O with a `0.15 s` `cdc_acm` settle pause and `12 s` startup timeout; updated `launch_balance_harness.{sh,py}` to skip empty venvs and discover `real2sim/.venv`.
- **3D Viewport Pan, Ball Drag-and-Drop & Closed-Loop Rollout Fixes**:
  - **MuJoCo 3D Right-Click Pan (SIM & REAL)**: Added browser `contextmenu` suppression, pointer capture, and right/middle/Shift+left screen-space `lookat` panning across both `SimHarnessBackend` and `RealHarnessBackend` (`_twin_render_loop`), with `dblclick` preset sync and `NaN`/`Inf` sanitization.
  - **Accurate, Race-Free 3D Ball Drag**: Switched `_cam3d_basis()` from left stereo eye (`camera[0]`, `+59 px` / `33 mm` error) to `mujoco.mjv_averageCamera(cam0, cam1)` (`< 1 px`); changed `raycast_to_blade_plane()` to intersect the actual blade/desk landing surface and elevate vertically by `ball_radius + h_m`; added pick-ray offset pinning (eliminating `360–463 mm` blade/desk pick teleports); suppressed `RL_ARMED -> RL_ACTIVE` while `world.ball_dragging` is active; added reload-safe monotonic `drag_seq` (`sim_drag_seq_floor`), trailing-throttle flush timers, chorded right-click cancel, outside-viewport cancel, and a compact `25 mm` drop-height slider in the SIM ball dock.
  - **Vision Self-Occlusion, FSM Limits & Workspace Generalization**: Added empty-blade `BladeAnchor` caching (with shrinkage/bloat/drift guards) and centerline-symmetric white-bridge-gated red CC merging in `real2sim/vision_white_ball.py` (recovering `100%` of bisected near-blade frames across all 12 recorded rollouts while keeping `0.21%` empty-blade FP on 882 real wrist frames); clipped all 5 arm joints in `BalanceHarnessFSM`, allowed `60°` `shoulder_pan` deviation (`35°` on gravity joints), eliminated the `f000` `+33 ms` dead tick, biased SIM manual grasp depth into `[0.038, 0.062] m`, reduced `ball_white_mat` emission to `0.25`, added 2-pass sag settle in `reset_to_ready_grasped()`, logged `live_blade_fk` in run telemetry, and surfaced non-blocking tilt/joint-margin warnings in `Prepare Mode`.

## [0.2.0] - 2026-12-05

### Added
- **Standard Open-Source Packaging & Out-of-the-Box Weights**:
  - Root `pyproject.toml` (`uv sync` / `pip install -e .` with `[hardware]`, `[weights]`, `[dev]`, `[all]` extras) and console entrypoints `so101-balance-harness` and `so101-download-weights`.
  - Bundled frozen V2 weights (`rl_v2/weights/`, ~760 KB) with SHA-256 `MANIFEST.json` plus `rl_v2/weights_cli.py` & `scripts/download_weights.py` synced to HuggingFace Hub (`yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203`, supporting `HF_ENDPOINT` mirrors).
  - Cross-platform launchers (`scripts/launch_balance_harness.sh`, `.py`, `.ps1`) with portable Python discovery (`$HARNESS_PYTHON` → `$VIRTUAL_ENV` → `$CONDA_PREFIX` → `.venv`) and automatic `MUJOCO_GL` selection (macOS native CGL, Linux `egl → osmesa`).
  - Cross-platform `preflight.py` (Windows-safe conditional POSIX imports + Windows `COM*` serial discovery).
- **Default `STANDBY` Landing & Exclusive Disconnect-First Lock**:
  - Launching with zero arguments opens in `STANDBY` (zero serial ports, zero cameras, zero MuJoCo loop).
  - Step 0 right-sidebar `SIM` / `REAL` selector runs read-only system preflight inline; downstream controls stay locked until PASS + Connect, and switching modes strictly requires clicking **Disconnect** first (enforced on both UI and backend HTTP 400).
- **Single-Source-of-Truth Capability Gating & Safety**:
  - `rl_v2/harness/capabilities.py` enforces 5-item `RUN RL` admission (`HOLD + torque + non-dry-run`, paddle grasped, red blade `>= 5` consecutive frames, safe pose `tilt <= 15° / z >= 120 mm / wrist_flex <= 85°`, 5V power `> 4.4 V` & temp `< 55 °C`) on both UI and `POST /api/cmd` HTTP 400.
  - Explicit ungrasped FK (`gripperframe` pose instead of fake underground blade), `can_level` guard for leveling & tilt nudges, MuJoCo grasp collision stratification & orientation-gated SLERP grasp weld, real-time wrist vision diagnostics (`vision_diag.py`), and USB hot-unplug / camera-stall resilience.
- **Swiss Robotics Studio UI v2 & Synchronized Run Replay**:
  - Modular zero-CDN ES Modules frontend (`rl_v2/harness/static/`), collapsible connected lock bar, 3-tab engineering toolbox (`Cartesian` / `5V Servos` / `Virtual Leader`) with persistent 5V health mini-strip, 3D camera presets, bilingual `中文 / EN` toggle (`i18n.js`), keyboard shortcuts overlay (`?`), toast notices, and H.264 `206 Partial Content` video + 4-channel SVG telemetry curve replay with speed control (`0.25×/0.5×/1.0×`) and ledger filters.
- **Open-Source Governance & CI**:
  - Added `LICENSE` (Apache-2.0), `CONTRIBUTING.md`, `CITATION.cff`, `SECURITY.md`, GitHub Issue/PR templates, `scripts/check_oss_hygiene.py`, `.github/workflows/ci.yml` (Ubuntu + macOS + Windows), and bilingual `README.md` / `README_EN.md`.

### Removed
- Removed monolithic 1,904-line `rl_v2/harness/web_ui.html` (replaced by modular `rl_v2/harness/static/`).

## [0.1.0] - 2026-12-04

### Added
- **Real2Sim V2 (`real2sim/`)**: Measured `118.0 g` `YINHE CN-2 CS` paddle asset, 5V STS3215 actuator SysID (`0.517°` holdout RMSE), pinhole wrist-camera alignment (`IoU = 0.8965`), glare-resistant white-ball detector, and 4-layer motor/gripper protection (`gripper_guard.py`).
- **RL V2 (`rl_v2/`)**: Clamped-grasp 6-DoF DR MuJoCo training environment, 30.72M-step Colab L4 PPO policy, 200k-frame `Poly2Mapper` (`92.0%` realistic `DR=0.5` closed-loop vision pass rate) & `EstimatorV2` 3-frame MLP, and initial interactive Web Test Harness (`:8180`).
