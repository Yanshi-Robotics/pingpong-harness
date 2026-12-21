# Source Audit · `zecice/so101-pingpong-balance`

- **Upstream repository**: `https://github.com/zecice/so101-pingpong-balance`
- **Pinned commit**: `a2e6f88b50e97b93e492debe4279d6047add6716` (`README: correct training hardware`, 2026)
- **Full-tree manifest**: [MANIFEST.json](MANIFEST.json) (50 tracked files, `uv.lock` preserved, full SHA-256)
- **Licenses**:
  - Code & pretrained weights (`sim/`, `perception/`, `hardware/`, `weights/`): **MIT** ([LICENSE](LICENSE), Copyright 2026 zecice)
  - SO-101 robot model & meshes (`assets/so101/assets/*.stl`, arm links/joints in `so101_new_calib_paddle.xml`): **Apache-2.0** ([assets/so101/LICENSE](assets/so101/LICENSE), upstream `TheRobotStudio/SO-ARM100`)
  - Table-tennis paddle meshes (`assets/so101/assets/paddle_Material_00{4,5,6}.obj`): **MIT** ([assets/so101/assets/PADDLE_LICENSE.txt](assets/so101/assets/PADDLE_LICENSE.txt), Copyright 2026 Samuel Galla and Tim Huber)

---

## 1. Four Core Source Audit Findings

### Audit Point 1 · Control Loop, Timing, and Action-Rate Ceiling (`sim/env.py`)
- **Physics vs. control rate**: `sim/env.py:94-95` sets `m.opt.timestep = 1.0 / 480.0` with `n_substeps = 16`, yielding a **30 Hz** (`33.33 ms`) control loop (`scene_balance.xml:6` declares `0.002`, which `env.py` overrides at runtime).
- **Action-rate hard cap**: `sim/env.py:64, 288-292` applies `a = clip(action, -1, 1)` and `_q_target = clip(_q_target + a_applied * 0.04, q_lo, q_hi)`. At 30 Hz, the maximum commanded joint velocity is strictly:
  $$\dot{q}_{\max} = 30\ \text{Hz} \times 0.04\ \text{rad/step} = 1.20\ \text{rad/s}\ (\approx 68.75^\circ/\text{s})$$
  `hardware/run_real.py:34, 280` replicates the exact same `HZ = 30`, `ACTION_SCALE = 0.04`. While sufficient for gentle balancing tilts, this controller **cannot directly execute** higher-frequency active hitting or 2 Hz / 10 mm vertical wobble (~`2.0 rad/s` required).
- **Home pose & grip angle**: `HOME_Q = [0.0, -0.65, 0.15, 0.5, -1.52212]` rad (`sim/env.py:27`); with real edge-on clamping `grip_rot_deg = -90°`, `env.py:92` rotates `paddle` by `-90°` about gripper `z` and shifts `home_q[4] -= deg2rad(-90)` so the world blade orientation stays horizontal (`~ (0.415, 0, 0.297)` m).
- **Success & termination**: `max_steps = 300` (10 s); falls if `dist > 0.08 - 0.5*0.02 = 0.07 m`, `h < -0.01 m`, or `h > 0.08 m` (`sim/env.py:308`); success requires surviving 300 steps with `dist < 0.06 m` (`sim/env.py:69, 314`).

### Audit Point 2 · Domain Randomization Coverage vs. Fixed Assumptions (`sim/env.py:176-207`)
- **Randomized in `_randomize()`**:
  - Wrist camera pose (`±4 mm` xyz, `0–2.5°` random axis rotation, `±4°` FOV) scaled by `cam_rand`;
  - Ball RGB (`×[0.75, 1.1]`), mass/inertia (`×[0.85, 1.2]` around `2.7 g`), sliding friction (`×[0.6, 1.4]`), blade friction (`×[0.6, 1.4]`);
  - Lighting diffuse (`×[0.5, 1.3]`), ambient (`×[0.5, 1.5]`), image contrast/brightness/Gaussian noise, paddle dark-to-wood color, and procedural floor/sky textures;
  - Control latency `integers(0, max_latency + 1)` extra 33 ms steps (`0–4` during training → `0–133 ms`);
  - Soft servos (`servo_rand`): `kp × exp(U(ln 0.03, 0))`, `kv × U(0.3, 1.5)`, **`forcerange × U(0.6, 1.0)`**;
  - Ball observation noise (`ball_noise=1.0`, `sim/env.py:31-35, 280-284, 344-349`): bias + Ornstein-Uhlenbeck drift + white jitter + gain error (`±10%`), passed through `FdVel` (`alpha = 0.5`) so training matches real camera velocity filtering.
- **Explicitly FIXED (NOT randomized)**:
  - **Paddle mass and inertia**: `so101_new_calib_paddle.xml:143` fixes `mass="0.09"` (90 g), `pos="0 0.005 -0.185"`, `diaginertia="2.5e-4 4.0e-4 2.5e-4"`. Never modified by `_randomize()`. Therefore a 200 g real paddle is **NOT covered by upstream DR**.
  - **Clamp location & geometry**, **camera mounting rigid body**, **absence of table** (floor only at `z=0`), **servo bus voltage / thermal derating**, **ball radius (20 mm) & spin aerodynamics**, **arm link masses/inertias**, **contact `solref="0.004 1"`**, and **static gravity sag under real `P=32`**.

### Audit Point 3 · Layered Perception vs. End-to-End CNN (`perception/detector.py`, `perception/estimator.py`)
- **Pipeline**: Wrist camera (`640×480` → `128×96` RGB) → HSV orange blob detector (`H∈[3,22], S∈[110,255], V∈[110,255]`, `area∈[40,1200]`, aspect/fill filters → `[x, y, r, visible]`) → 3-frame history MLP (`12 → 256×3 → 4`, trained on 500k sim frames with radius augmentation `±7%` and `3%` dropped detections) → `FdVel` finite-difference velocity filter (`alpha=0.5`, `sim/env.py:38-53`) → PPO MLP (`obs_dim = 14 + 5*act_hist = 29` for `act_hist=3`, `256×2 Tanh`).
- **Why this matters**: Training the controller on exact ground-truth ball velocity failed on real camera-derived velocity (`README.md:28-29`), and an end-to-end CNN trained via BC+DAgger worked in sim but failed on real camera frames (`README.md:31-32`). Separating color blob detection, 3-frame geometric estimation, and identical `FdVel` filtering in sim and real is the key architectural choice.

### Audit Point 4 · Real-Arm Deployment Pitfalls (`hardware/run_real.py`, `pose_guide.py`, `measure_latency.py`, `torque_off.py`)
- **Servo proportional gain `P=32` vs. sim `P=16`**: `so101_new_calib_paddle.xml:33-37` notes that the MuJoCo `sts3215` default (`kp="998.22" kv="2.731"`) was derived assuming LeRobot's default `P=16`, yet `hardware/run_real.py:108, 142` explicitly sets **`--kp 32`** (`position_p_coefficient=32`) because at `P=16` the real arm sagged `4–7°` and ignored small commands.
- **Gravity sag compensation at Home**: `hardware/run_real.py:208-217` runs a 2 s integral trim loop (`60` steps, `bias` clipped to `±12°`) to pre-compensate gravity sag before handing over to PPO (which has no integral state).
- **Load-based gripper squeeze (`10%`)**: `hardware/run_real.py:109, 173-199` writes `Torque_Limit = 300` and closes in 3-tick steps until `Present_Load >= 100` (`10%`), aborting if `>= 180` (`18%`), because commanding "fully closed" stalls the Feetech servo above its ~20% overload trip and drops the motor off the bus until power-cycled.
- **Safety envelopes & calibration**:
  - `max_relative_target = 10.0°` per command (`run_real.py:142`);
  - `--r-corr 1.1` (real blob radius looks ~10% larger than sim, `run_real.py:104`);
  - Stop/hold triggers: `--lost 10` frames, `--max-ball 6.5 cm`, `--max-dev 25°` (`run_real.py:105-107, 275-282`);
  - Torque remains **ON** after script exit (`disable_torque_on_disconnect=False`); operator must hold the arm and run `hardware.torque_off` (`run_real.py:308, 313`).
  - `--dry` mode skips all motor writes for safe pre-flight checks (`run_real.py:114`).

---

## 2. Actuator Torque Discrepancy & 5V / 7.4V / 12V Accounting

### Compiled MJCF Force Range vs. Domain Randomization
- `assets/so101/so101_new_calib_paddle.xml:37` sets `<position kp="998.22" kv="2.731" forcerange="-2.94 2.94"/>` on `<default class="sts3215">` (corresponding to 12 V 30 kg·cm ≈ 2.94 N·m).
- **However**, lines `205–210` explicitly override every actuator with `forcerange="-3.35 3.35"`!
- Therefore, compiled `m.actuator_forcerange` is **`±3.35 N·m`**, and `servo_rand` (`sim/env.py:198`, `× U(0.6, 1.0)`) actually samples **`[2.01, 3.35] N·m`** — **above** both 5 V and 7.4 V stall torques!

### Hardware Voltage Tiers & Derived 5V Envelope

| Supply / Servo Variant | Stall Torque (N·m) | 65% Peak Budget (N·m) | Continuous Thermal Budget (N·m) | Basis / Provenance |
|---|---:|---:|---:|---|
| Upstream sim compiled (`XML L205–210`) | 3.350 | — | — | Compiled MJCF actuator override (DR `2.01–3.35 N·m`) |
| STS3215 12V (Seeed Pro: 12V + 12V 2A) | 2.940 | 1.910 | 0.980 | Vendor 30 kg·cm @ 12V; 33% continuous / 65% peak |
| STS3215-C001 7.4V (rated @ 7.4V) | 1.910 | 1.243 | 0.490 | Vendor 19.5 kg·cm @ 7.4V; ~25.6% continuous / 65% peak |
| **Season 1 Standard Kit (7.4V C001 on 5V 4A PSU)** | **1.348** | **0.876** | **0.350** (0.33–0.41) | Linear voltage scaling from 7.4V (note: `0.49` is the 7.4V point, NOT 5V) |
| 4.7V Brownout / Cable Drop | 1.267 | 0.824 | 0.331 | Derived undervoltage sag (~6% below 5.0V) |

### Three SO-101 Kit Distinctions & zecice Voltage Status
1. **Seeed Studio Standard Kit**: 7.4V STS3215-C001 servos + 5V 3A PSU.
2. **Seeed Studio Pro Kit**: 12V STS3215 servos + 12V 2A PSU.
3. **Yanshi Season 1 Course Baseline**: 6 × 7.4V STS3215-C001 (Follower) + Waveshare `PSU-5V4A-5.5-2.1-CN` (5V 4A).
4. **zecice actual hardware voltage**: **Unrecorded in upstream repository (`README.md`, `hardware/`, `assets/` do not state PSU voltage or 7.4V vs. 12V servo SKU)**. Until verified from upstream author or nameplate/telemetry, courses must treat zecice's physical supply voltage as **unverified ("待查证")** and must NOT claim 5V kits reproduce the upstream 3.35 N·m / 2.01–3.35 N·m simulation results (`97.5%` / `113/120`).

---

## 3. Baseline Verification Results (P0.2 · Pure CPU `Mesa llvmpipe`, MuJoCo `3.17.0`)

Executed on 2026-11-22 with `CUDA_VISIBLE_DEVICES="" __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json MUJOCO_EGL_DEVICE_ID=2 MUJOCO_GL=egl` (zero GPU usage):

### 3.1 Controller Policy (`sim.eval_policy`, 200 episodes, `forcerange = ±3.35 N·m`, DR `2.01–3.35 N·m`)
- Raw evidence: `evidence/eval_335.json`, `evidence/eval_335.txt`
- Command: `uv run python -m sim.eval_policy --episodes 40 --latency 0,1,2,3,4 --seed 10000 --workers 4 --json evidence/eval_335.json`

| Latency (33 ms steps) | Success | Mean Length (steps) | Mean Final Dist (mm) |
|---:|---:|---:|---:|
| 0 | 39/40 | 293 | 11.0 |
| 1 | 39/40 | 293 | 10.9 |
| 2 | 39/40 | 293 | 11.0 |
| 3 | 39/40 | 293 | 11.0 |
| 4 | 39/40 | 293 | 10.9 |
| **All** | **195/200 (97.5%)** | **293** | **10.9** |

*(Exact match to upstream README's `97.5%` under the compiled `±3.35 N·m` actuator ceiling.)*

### 3.2 Full Camera Pipeline (`perception.estimator --eval`, 120 episodes, `--servo-rand`, `cam_rand=0.3`)
- Raw evidence: `evidence/estimator_eval_335.txt`, `evidence/estimator_eval_335.json`
- Command: `uv run python -m perception.estimator --eval weights/estimator.pt --latency 0,2,4 --workers 4 --servo-rand --episodes 40`

| Latency (33 ms steps) | Success | Mean Length (steps) | Mean Final Dist (mm) | Est Err `u / w` (cm) | Est Err `du / dw` (cm/s) |
|---:|---:|---:|---:|---:|---:|
| 0 | 40/40 | 300 | 9.1 | 0.35 / 1.03 | 0.6 / 1.0 |
| 2 | 38/40 | 287 | 12.2 | 0.36 / 1.04 | 0.7 / 1.1 |
| 4 | 37/40 | 280 | 14.0 | 0.36 / 1.04 | 0.9 / 1.2 |
| **All** | **115/120 (95.8%)** | **289** | **11.8** | **0.36 / 1.03** | **0.7 / 1.1** |

*(Matches/exceeds upstream README's `113/120` under pure-CPU `llvmpipe` software rendering; still uses upstream `±3.35 N·m` / DR `2.01–3.35 N·m`, NOT 5V hardware limits.)*
