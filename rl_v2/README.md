# `rl_v2/` — SO-101 5V CN-2 CS 直抓 RL 平衡与交互测试台

`rl_v2/` 是独立于冻结上游 `balance/`（50/50 只读锁）的 **V2 5V 实测校准强化学习与部署套件**，覆盖：
1. **物理夹紧 5V 仿真环境**（`env_cn2.py`、`vec_env_v2.py`）
2. **双种子 PPO 训练与消融**（`ppo_v2.py`、`train_ppo_v2.py`、Colab L4 无头编排 `colab_cli_runner.py`、`build_colab_notebook.py`）
3. **双路线红胶皮归一化视觉映射器**（`estimator_v2.py`：`Poly2Mapper` 14 参数零延迟 + `EstimatorV2` 40k 3 帧 MLP）
4. **内置冻结权重与 HF 同步工具**（`weights/` + `weights_cli.py`）
5. **交互式 Sim & Real 平衡测试台（Workbench UI v4）**（`harness/`：`100dvh` 零滚动单屏工作台、`Select Mode 示意图 → Prepare Mode (Start Teleop / Prepare Complete) → RL Mode (Start RL Mode / Cancel RL Mode)`、MuJoCo 3D 直接拖球与 Alice 防刮桌回 REST，`http://127.0.0.1:8180`）

---

## 一、核心工程设计

- **34 维观测契约（训练 / 离线视觉评测 / 真机完全一致）**：
  - `[u/R, w/R, vu/0.5, vw/0.5]`（统一走防弹跳视差跳变 `FdVelV2` 有限差分速度滤波：识别单目腕摄弹跳 `+w` 虚高跳变并抑振、跨遮挡丢帧按帧间隔除法防速度尖峰、丢帧保持位置与速度 `0.70×` 衰减）
  - `(q - q_home) / 0.2`（5 臂关节相对当前 Ready 姿偏移）
  - `qd * 0.1`（5 臂关节角速度）
  - 最近 `act_hist = 4` 步动作历史（20 维）
- **V2.1 轻放 + 低空落球阻尼平衡（`env_cn2.py` + `colab_drop_catch_runner.py`）**：
  - `60%` 低空垂直落球（`12–120 mm`）+ `40%` 轻放（`2–8 mm`）混合初始化、物理无源真实乒乓球恢复系数 DR（`solref tc ∈ [0.009, 0.012], dr ∈ [0.15, 0.36]`，`e ∈ [0.0, 0.78]`）、实测单目高度视差与遮挡建模（`par_w ∈ [1.80, 2.90]`，`h_occl ∈ [20, 28] mm`），以及反颠球贴拍抑振奖励（末 3 秒贴拍稳态率 `≥ 80%` 门禁）。
  - 交互仿真工作台（`scene_sim_interactive.xml` + `backends.py` + `state_machine.py`）：40 mm 真实物理刚体白球 3D 拖拽（滚轮调节落高 `8–180 mm`、默认 `50 mm`，松手原地自由落体碰撞拍面/桌面无瞬移）、耐弹跳漏斗触发（`arm_consec_frames=2` + 下包络 `w` 触发初值 + `1.2 s` 接球防误停窗口）。
- **物理夹紧 6-DoF Grasp DR（绕夹持中心 `CLAMP_PIVOT_M = [5.5, -5.0, -78.0] mm`）**：
  - `dx ±2.5 mm`、`dy ±4.0 mm`、`dz ±15.0 mm`、`pitch/yaw ±6°`、`roll ±5°`，叠加 M2 实测 5V 舵机增益与 `[0.876, 1.348] N·m` 力矩包络、`[0, 3]` 步传输延迟及 `±10°` 死区姿态正则 + `wrist_flex ∈ [-90°, +85°]` 软件限位。

---

## 二、交互测试台 `rl_v2/harness/` 使用手册

### 1. 统一启动命令（SIM / REAL 共用，默认 `Select Mode` 待机页）

```bash
# 统一入口：无参数直接启动（零串口/零相机/零 MuJoCo 占用，在网页内选 SIM 或 REAL）
so101-balance-harness

# 或使用跨平台便携脚本（自动查找 venv / conda 与 MUJOCO_GL）
./scripts/launch_balance_harness.sh            # Linux / macOS
python scripts/launch_balance_harness.py       # Linux / macOS / Windows

# 进阶可选参数（仅多 venv / 自定义端口 / 显式屏蔽实体主臂时使用）：
# HARNESS_PYTHON=/path/to/python ./scripts/launch_balance_harness.sh --port 8181
# so101-balance-harness --leader-port ""
```

启动后自动探测主臂状态（插上已标定实体主臂则 SIM 自动只读挂接、REAL 用于遥操；未插主臂则 SIM 自动回退网页虚拟滑块与快捷摆拍），在浏览器打开 **`http://127.0.0.1:8180/`**（仅监听本机回环，按 `Ctrl+C` 安全退出）。

### 2. 三段式工作台状态机（`capabilities.py` 前后端单源真值）

| 阶段 / 状态 | 机械臂与系统行为 | 允许迁移 |
| --- | --- | --- |
| `Select Mode` (`STANDBY`) | 默认待机态：零串口、零相机、零仿真；左侧展示离线棚拍示意图，`/api/cmd` 强制 HTTP 400 | 在右侧选择 `SIM` 或 `REAL` → 通过只读系统检测 → 点击连接进入 Prepare Mode |
| `Prepare Mode` (`HOLD` → `TELEOP`) | 自动核验能否继续 Prepare（5V/温控、腕摄、主臂）；点击 **`Start Teleop`** 以 `≤ 36°/s` 平滑软追随接管主从遥操 + `gripper_guard.py` 四层护机 | 夹紧球拍并摆至红胶皮入镜的理想位置 → 手动点击 **`Prepare Complete`** 锁定 `q_prepare` 进入 RL Mode（不自动跳转） |
| `RL Mode` (`paused` / `RL_ARMED` / `RL_ACTIVE` / `returning_prepare`) | 姿态修改全程锁死，右侧仅留 **`Start RL Mode`** 与 **`Cancel RL Mode`** 两按钮。点击 `Start RL Mode` 后有球即 30 Hz RL 稳球、球离开后自动归档并**平滑恢复至 `q_prepare` 姿态**重新待球；点击 `Cancel RL Mode` 立刻原地定住不动 | 随时点击底部 **`🛑 紧急停止`**（`Space`，支持恢复或断开卸力）或 **`⏹ 停止并结束`**（支持 Alice 防刮桌回 REST 或手托后断开卸力） |

> **跨模式排他锁**：一旦连入 `SIM` 或 `REAL`，`POST /api/connect` 强制拒绝直接切换至另一模式（HTTP 400）；必须通过底部 **`⏹ 停止并结束` → `⚡ 断开并卸力`**（`POST /api/disconnect`）安全释放资源返回 `Select Mode` 后再选新模式。

### 3. 每轮 Run 归档与网页同步回放

每次 `RL_ARMED → RL_ACTIVE → HOLD` 自动归档：`runs_summary.csv`、`runs_index.jsonl`、`run_NNN.npz`、`run_NNN_wrist.mp4`（系统存在 `ffmpeg` 时自动转码为浏览器兼容 H.264 + `faststart`）。点击右上角 **`?`** 弹窗中的 Run 记录列表即可在回放弹窗同步查看视频（支持 `0.25× / 0.5× / 1×` 倍速与 HTTP `206` 分段拖动）及 4 联 SVG 曲线（`dist_mm`、`5V 最低电压`、`肘部负载`、`最高温度`）。

---

## 三、开发测试与离线评测命令

```bash
# 1. 权重完整性与开源卫生门禁
so101-download-weights --verify
python3 scripts/check_oss_hygiene.py

# 2. 全套四层护机、环境物理夹紧不变量与测试台集成单测（零物理硬件）
pytest -v real2sim/tests/test_gripper_guard.py rl_v2/tests/test_env_invariants.py rl_v2/tests/test_harness.py

# 3. 本地离线写实物理夹紧视觉盲测
python -m rl_v2.eval_closed_loop_v2 \
  --controller rl_v2/weights/controller_v2.pt \
  --mode vision --mapper-type poly2 --mapper-path rl_v2/weights/poly2_mapper.json \
  --dr-scale 0.5 --episodes 50 \
  --render-audit-img reports/rl_v2/audit_4panel_poly2_v2.jpg
```
