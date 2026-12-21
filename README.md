# SO-101 · 5 V 乒乓球平衡 Sim2Real & RL 开源测试台（EP24–32）

<p align="left">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0" /></a>
  <img src="https://img.shields.io/badge/Python-3.10%20--%203.13-3776AB.svg" alt="Python 3.10-3.13" />
  <img src="https://img.shields.io/badge/OS-Linux%20%7C%20macOS%20%7C%20Windows_(SIM)-2EA44F.svg" alt="Cross-Platform" />
  <a href="https://huggingface.co/yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203"><img src="https://img.shields.io/badge/HuggingFace-Weights_v2-FFD21E.svg" alt="HF Weights" /></a>
  <a href="README_EN.md"><img src="https://img.shields.io/badge/Docs-English-0969DA.svg" alt="English README" /></a>
</p>

**中文文档** · **[English Documentation](README_EN.md)** · **[技术细节 `rl_v2/`](rl_v2/README.md)** · **[贡献指南](CONTRIBUTING.md)** · **[更新日志](CHANGELOG.md)**

本仓库面向 **5 V 原装 SO-101 机械臂（不拆原装夹爪、零 3D 打印任务道具）**，以市售现货 **`118.0 g` 银河 `YINHE CN-2` 儿童单面胶直拍短柄（`CN-2 CS`）** 为唯一主线末端，完整开源从 **Real2Sim 实物建模（`real2sim/`）→ 物理夹紧抗抓握偏差 PPO 训练与单目视觉映射器（`rl_v2/`）→ 零外部 CDN 的交互式 Sim & Real 测试台（`rl_v2/harness/`）** 全链路工程。**内置 `760 KB` 冻结 V2 权重，无需额外硬件即可在 Linux / macOS / Windows 上 3 分钟跑起 3D 交互仿真稳球。**

> **证据分层说明（严守真实性边界）**：
> - **已完成真机实测采集与 Real2Sim 建模（`real2sim/` + `reports/real2sim_v2/`）**：`118.0 g` / `L_com = 138.0 mm` 实体资产、5 组 30 Hz 标定遥操（`8,406` 帧零丢帧）、5 V STS3215 动力学留出集验证（**`0.517°` RMSE**，较上游 `1.789°` 提升 `3.46×`；`0.445°` 重力下垂误差）、`IoU = 0.8965` 腕摄几何对齐、882 帧实拍滚动白球跟踪（`0.21%` 空拍反光误报）。
> - **已完成仿真训练与离线闭环盲测（`rl_v2/` + `reports/rl_v2/`）**：Colab L4 双阶段训练的 **V2.1 轻放 + 低空垂直落球抑振 PPO**（基于 `30.72M` 步 V2 权重继续强化 `9.22M` 步真实弹跳落球与单目视差抑振，托管于 HuggingFace [`yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203`](https://huggingface.co/yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203)）。原版轻放口径 `DR=0.5` 单目 `Poly2` 保持 **`92.0%` (`184/200`)** 零退化；开启真实乒乓球弹性（`e ≈ 0.60–0.75`）后，写实 `DR=0.5` 下轻放 **`91.5%`**、`15–60 mm` 低空垂直落球 **`79.5%`**（峰值弹跳仅 `3.5 mm`）、`15–100 mm` 视觉 `MLP` **`74.5%`**；24 组交互式真实弹跳仿真盲测（`e≈0.68`, `lat=2` 67 ms）从旧版 `33.3% (8/24)` 跃升至 **`79.2% (19/24)`**，水平拍面 `3–100 mm` **`12/12 (100%)`**，末 3 秒贴拍稳态率 **`100.0%`**（零颠球）。
> - **已完成软件与仿真交互测试台验收（`rl_v2/` · `v0.8.0`）**：单源真值操作空间控制契约（`BladeTaskCommand` / `BladeOperationalSpaceMapper` / 3 态偏置一致 `BiasConsistentBallEKF3State` + Smith 预估器，训练环境与部署状态机 300 步轨迹误差 `< 1e-6`）、`960 Hz`（`condim=6`）滚动接触物理（`2–20 cm` 落球恢复系数 `e_sim ≈ 0.69–0.71 < 1.0`）、4-DOF `SE(3)` 夹持几何辨识与 `0.40 s` 滚球自动调平、60 fps 手动曝光锁 + `/dev/v4l/by-path/` 三摄（`wrist` / `top` / `side`）空间三角化与并行 H.264 录制、五相受控颠球监督器以及 `132/132` 自动化单元与集成测试全部通过。
> - **待操作者亲手执行的真机实测项**：使用 `rl_v2/harness/` 在物理 5 V SO-101 上按阶梯完成 `v0.8.0` 放球平衡验收、30 s 扫频/落球恢复系数采集与 5 V 压降/温升记录（全部真机上电与动作须由操作者亲手确认执行）。

---

## 一、3 分钟极速上手（SIM / REAL 统一入口）

仓库已直接内置经 SHA-256 校验的冻结 V2.1 模型（`rl_v2/weights/`，共 `760 KB`），**SIM 仿真与 REAL 真机共用同一条启动命令**，无需按模式拼接不同命令行参数，也无需物理机械臂或外网下载大文件即可开箱体验。

### 方式 A：使用 `uv`（推荐，2 条命令）

```bash
git clone https://github.com/Yanshi-Robotics/pingpong-harness.git
cd pingpong-harness
uv sync
uv run so101-balance-harness
```

### 方式 B：标准 `python -m venv` + `pip`（或便携启动脚本）

```bash
git clone https://github.com/Yanshi-Robotics/pingpong-harness.git
cd pingpong-harness

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
so101-balance-harness

# 或直接使用便携脚本（自动识别已激活 venv / .venv 与 MUJOCO_GL）：
./scripts/launch_balance_harness.sh
```

```powershell
# Windows (PowerShell) — 同一条命令直接启动
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
so101-balance-harness
# 或：.\scripts\launch_balance_harness.ps1
```

> **为什么只需要这一条统一入口？**
> - 无参数启动后默认进入 **`Select Mode` 待机页**（不占用串口、不打开相机、不启动仿真），所有模式选择、只读体检与硬件连接都在网页内完成；
> - **自动识别实体主臂（Leader）**：插上已标定的实体主臂时，进入 `SIM` 会自动以零力矩只读方式挂接主臂，进入 `REAL` 则直接用于遥操；**未插实体主臂时不会阻塞 `SIM`**，系统会自动切换为网页虚拟 6 轴滑块与一键快捷摆拍；
> - 如需从 `SIM` 切换到 `REAL`（或反向切换），直接在页面底部点击 **`停止并结束` → `断开并卸力`** 返回 `Select Mode` 即可，全程无需重启服务或更换启动命令。

启动后在浏览器打开 **`http://127.0.0.1:8180/`**（单屏 `100vh` 零滚动工作台；点击右上角 **`?`** 查看详细说明、切换 **`Poly2 / MLP`** 与 `10s 自动定住`、查阅历史 Run 回放，或切换 **`中文 / EN`** 与 **浅色 / 深色主题**）：

1. **Step 1 · `Select Mode`（灰态待机 · 棚拍示意图预览）**：默认零串口、零相机、零仿真占用；左侧展示高精 MuJoCo 3D / 腕部示意图预览、**视觉球位雷达**与 **5V 电机遥测面板**，右侧仅显示 `SIM 仿真` / `REAL 真机` 选择与只读系统检测（含方案 A 5V 总线中位数分级、独立只读 `Dry-Run` 与 REAL 主臂链路核验），全部 `PASS` 并连接后进入 Prepare。
2. **Step 2 · `Prepare`（统一主臂遥操 → `Finish Preparation` 立刻定住）**：连接后保持未上电（`Torque OFF`），顶栏与右侧状态树同步显示 **球拍抓握状态**（`未持拍 / 主臂抓拍中 / 已抓握球拍 / 已持拍·遮挡`）与 **策略状态**（`策略未激活 / 策略未激活，准备中 / 策略激活`）。点击 **`🕹️ Prepare（主臂遥操）`** 用主臂夹稳裸柄球拍（默认免胶带，由 `AdaptiveGripperGuard` 在 `[7%, 55%]` 安全控力；SIM 无实体主臂时展开虚拟滑块/快捷持拍），准备好后点击 **`✅ Finish Preparation（完成准备并定住）`**（零重拦截，立刻原地定住 `HOLD` 让操作者松开主臂）进入 **`RL Mode`**。
3. **Step 3 · `RL Mode`（`Start RL Mode` 轻量检 + 自动归位 → `策略激活`）**：进入后机械臂默认定住（`策略未激活`），支持可选「已加绕胶带」与 **`↩ 返回 Prepare（主臂调整）`** 不断电回退：
   - **`▶ Start RL Mode`**：先执行 4 项轻量检测（5V/温控正常、腕摄在线、`7% ≤ F6 ≤ 55%` 非空爪、腕摄见红胶皮）。若未就绪（例如空爪 `F6=1%` 或遮挡）则原地定住并醒目显示 **`⏳ 策略未激活，准备中`** 及原因（可点 `↩ 返回 Prepare` 重调，或条件满足自动继续）；全部通过后在 **`⏳ 策略未激活，准备中`** 状态下经 `System0LiftToReadyPlanner`（`≤ 24°/s`、防刮桌、冻结夹爪）自动平滑移至规定 Ready 位姿（若刚用 `level_trim` 手动调平或已在 `≤ 6°` 内则保留不动）并完成 `0.8 s` 重力校准，随后切换为 **`🟢 策略激活`**！在 **SIM 模式** 下拖 40 mm 物理白球到 3D 拍面松手（滚轮调落高 `8–180 mm`），在 **REAL 模式** 下轻放或低落实体白球即 30 Hz 控球，球离拍后自动归档 H.264 视频与 5V 遥测并平滑回规定位姿保持激活；
   - **`⏹ Cancel RL Mode`**：随时可中止移位或策略，立刻原地定住（`HOLD` · `策略未激活`）。
4. **常驻底部安全区与零闪退故障定住（任意模式可见）**：
   - **`🛑 紧急停止`**（快捷键 `Space`）：`<35 ms` 立刻原地定住（未上电态保持卸力），弹出「▶ 恢复运行 / 🏠 回到 REST 位 / ⚡ 断开并卸力」；
   - **`⏹ 停止并结束`**：弹出「🏠 回到 REST 位（防刮桌 3 航点闭环收回；勾选胶带模式全程保持夹爪闭合防撬拍）」或「⚡ 断开并卸力（返回 Select Mode）」；
   - **运行异常零闪退保护**：运行期如遇策略/监督器异常或 5V/温度越界，后台不闪退、不突然卸力，立刻原地定住 `HOLD` 并自动弹出警告框供一键平滑回 REST。

### 完整状态机与交互流程（`v0.8.0`）

> **核心原则**：连接进入默认 **未上电（`Torque OFF`）**；**球拍抓握状态（`paddle_grasp_state`）** 与 **策略激活状态（`policy_activation_state`）** 作为正交状态树实时暴露。`Finish Preparation` 零重拦截一键定住，轻量 4 项检测与防刮桌自动归位集中在 **`Start RL Mode`**，既杜绝空爪 `F6=1%` 误激活策略，又保持顺滑上手体验。

```mermaid
flowchart TD
    S0["a-b. Select Mode: SIM 仿真 / REAL 真机 (方案 A 轻量只读预检 PASS → 连接后 6/6 未上电)<br/>状态树：⚪ 未持拍 · ⚪ 策略未激活"] --> PREP

    subgraph PREP["c-d. Prepare (统一主臂遥操 · 默认裸柄免胶带)"]
        PT["🕹️ Prepare (Start Teleop): 上电前轻检通过 → ≤36°/s 软追随抓握球拍<br/>状态树：🟡 主臂抓拍中 → 🟢 已抓握球拍 (7%≤F6≤55% 且见红胶皮)"]
        PT --> FIN["✅ Finish Preparation: 零重拦截 · 立即原地定住 HOLD (可立刻松开主臂)"]
    end

    FIN --> RSEL

    subgraph RLM["e. RL Mode (轻量 4 项检测 → 自动移至规定 Ready 位姿 → 策略激活)"]
        RSEL["进入 RL Mode (定住 HOLD · ⚪ 策略未激活)<br/>Balance 平衡(免胶带) / Juggle 颠球(需胶带) · 支持 ↩ 返回 Prepare"] --> CLICK["点击 ▶ Start RL Mode"]
        CLICK --> CHK{"轻量 4 项检测<br/>5V/温控 · 腕摄在线 · 7%≤F6≤55% · 见红胶皮"}
        CHK -- "未就绪 (如空爪 F6=1% / 遮挡)" --> WAIT["保持 HOLD 定住<br/>⏳ 策略未激活，准备中 (提示原因 · 可点 ↩ 返回 Prepare)"]
        WAIT -. "条件就绪自动继续" .-> MOVE
        CHK -- "全部通过" --> MOVE["⏳ 策略未激活，准备中<br/>防刮桌平滑移至规定 Ready 位姿 (≤24°/s · 冻结夹爪) → 0.8s 重力校准"]
        MOVE --> ACT["🟢 策略激活 (RL_ARMED / RL_ACTIVE)<br/>放球即 30 Hz 控球 · 球离拍自动回规定位姿保持激活"]
        ACT -- "⏹ Cancel RL Mode" --> RSEL
    end

    WAIT -- "↩ 返回 Prepare (不断电 HOLD)" --> PT
    RSEL --> RET["f. 结束流程: 🛑 紧急停止 / ⏹ 停止并结束 (3 航点防刮桌回 REST 或安全卸力) / 异常定住弹窗回 REST"]
    ACT --> RET
```

---

## 二、跨平台支持矩阵

| 操作系统 | `SIM` 仿真沙盒 | `REAL` 5V 真机 | `MUJOCO_GL` 自动适配 | 默认串口格式 | 可选 `ffmpeg` |
| --- | --- | --- | --- | --- | --- |
| **Linux** (`x86_64` / `ARM64`) | 完整支持 | **完整支持（推荐）** | 自动探测 `egl`，无 GPU 回退 `osmesa` | `/dev/ttyACM0`, `/dev/serial/by-id/*` | 建议安装（用于 H.264 浏览器回放） |
| **macOS** (Apple Silicon / Intel) | 完整支持 | 实验支持（通过 LeRobot） | 自动留空走原生 CGL | `/dev/cu.usbmodem*` | `brew install ffmpeg` |
| **Windows 10/11** | 完整支持 | 实验支持（跳过 POSIX 裸总线探测） | 自动留空走原生 WGL | `COM3`, `COM4`（自动扫描） | `winget install Gyan.FFmpeg` |

> **进阶 / 可选命令行覆盖参数**（日常使用均无需指定，直接用上方统一入口即可）：
> - `so101-balance-harness --port 8181 --weights-dir /path/to/weights`（自定义监听端口或外部权重目录）
> - `HARNESS_PYTHON=/path/to/python ./scripts/launch_balance_harness.sh`（本机存在多个虚拟环境时显式指定 Python 解释器）
> - `so101-balance-harness --leader-port ""`（仅用于自动化测试或显式屏蔽已插主臂串口，不探测实体主臂）

---

## 三、物理 5V SO-101 真机实测流程

### 1. 安装真机硬件可选依赖

```bash
# uv 用户
uv sync --extra hardware

# pip 用户
pip install -e ".[hardware]"
```

### 2. 准备标定档与三摄配置
1. 完成 SO-101 Follower（与可选 Leader）的 LeRobot 标定，标定 JSON 放在 `calibration/{follower,leader}/so101-{follower,leader}.json` 或默认 `~/.cache/huggingface/lerobot/calibration/`（系统会自动发现）。
2. 复制模板并绑定腕部摄像头（必需）以及顶摄/侧摄（可选，用于三维三角化与同步观测录档）：
   ```bash
   cp configs/cameras.example.json configs/cameras.json
   # 建议在 Linux 使用稳定的 /dev/v4l/by-path/*-video-index0 或 /dev/v4l/by-id/*-video-index0 路径，避免同型号相机碰撞或重启漂移
   ```
   > `calibration/` 与 `configs/cameras.json` 已加入 `.gitignore`，切勿提交本地硬件设备号到 Git。

### 3. 在网页控制台执行只读体检与 3 步实测
1. 启动 `so101-balance-harness`，在右侧 `Select Mode` 选择 **`🦾 REAL 真机`**，展开配置核对串口/标定/相机路径并点击检测；系统会以**严格只读**方式完成 7 项硬件门禁（含 6 舵机 5V 电压温度读取、EEPROM 防主从臂反插校验、V4L2 活流校验）。
2. **首次实测务必先点 `👁️ 只读体检 (Dry-Run)`**：零电机写入、零力矩上电，打开左侧 **`🔬 视觉体检`** 确认红胶皮占比、白球 HSV 均值与曝光/反光无告警。
3. 通过底部 **`⏹ 停止并结束` → `⚡ 断开并卸力`** 返回 `Select Mode` 后，点击 **`✅ 连接真机`**，按极简三步流推进：
   - **1. `Prepare Mode`**：检查就绪后点击 **`🕹️ Start Teleop`**（`≤ 36°/s` 平滑软追随），遥操夹紧拍柄并抬平至红胶皮入镜，摆好理想姿态后点击 **`✅ Prepare Complete`** 锁定该姿态并进入 RL Mode；
   - **2. `RL Mode`**：点击 **`▶ Start RL Mode`**（等待约 `0.8 s` 重力校准后人工轻放白球，有球即稳球、无球自动平滑恢复到 Prepare 姿态），随时可点 **`⏹ Cancel RL Mode`** 定住不动；
   - **3. 安全收尾**：通过底部 **`⏹ 停止并结束`** 选择 **回到 REST 位**（防刮桌收回）或 **手托球拍后安全卸力**（**必须单手稳稳托住机械臂与 118 g 球拍**后再确认关闭力矩）。

### 4. 5V 真机不可突破的安全红线
- **四层护机全程启用**：臂部 `F1–F5` 设 `P=32, D=32` 抑制重力下垂；夹爪 `F6` 硬件降额至 `P=16, Torque_Limit=300` + 位置滞后咬合锁；`wrist_flex ∈ [-90°, +85°]`，单步限幅 `10°`。
- **间歇散热纪律**：5V 持 `118 g` 球拍静载高于 `0.350 N·m` 连续热载，每连续通电 **`3–5 分钟`** 须手托安全卸力冷却，严守 **`52 °C` 预警 / `58 °C` 停机 / `< 4.4 V` 欠压门禁**。
- **紧急定住**：运行期随时按 **`Space`** 或 **`H`** 立即原地定住 `HOLD`；发生 USB 串口拔出或腕摄断流时控制环会自动安全退出 RL 保持响应。

---

## 四、权重管理与 HuggingFace 模型同步

本仓默认内置冻结 V2 权重于 [`rl_v2/weights/`](rl_v2/weights/)，并与 HuggingFace 模型仓库 **[`yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203`](https://huggingface.co/yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203)** 保持同步：

```bash
# 1. 离线校验本地内置权重 SHA-256 完整性
so101-download-weights --verify

# 2. 后续模型更新时一键从 HuggingFace 拉取最新规范权重
so101-download-weights --force

# 3. 国内网络环境可指定镜像站
HF_ENDPOINT=https://hf-mirror.com so101-download-weights --force
```

---

## 五、常见问题排障速查（Troubleshooting FAQ）

| 现象 | 原因 | 解决方法 |
| --- | --- | --- |
| Linux 启动报 `EGL` / `GLContext` 错 | 机器无 GPU/EGL 驱动或运行在纯 CPU 容器/WSL | 运行 `MUJOCO_GL=osmesa so101-balance-harness`（需安装 `libosmesa6-dev`）；使用 `./scripts/launch_balance_harness.sh` 会自动探测回退 |
| Linux 提示串口无读写权限 | 当前用户不在 `dialout` 组 | 执行 `sudo usermod -aG dialout $USER` 后注销重新登录 |
| 相机检测提示 `非视频采集口 (metadata 节点)` | V4L2 每个 USB 相机同时暴露 `index0`（采集）和 `index1`（元数据） | 将 `configs/cameras.json` 改为对应的 `*-video-index0` 设备节点 |
| 提示 `舵机 EEPROM 与标定不匹配` | 主臂和从臂 USB 串口接反，或标定目录不对 | 互换 `--follower-port` 与 `--leader-port` 后点重新检测（系统严禁自动覆写舵机标定） |
| 网页回放弹窗无法播放 MP4 | 本机未安装 `ffmpeg`，录像回退为 OpenCV `mp4v` 编码 | 安装 `ffmpeg`（Ubuntu `sudo apt install ffmpeg` / macOS `brew install ffmpeg`），新录制的 Run 将自动转为浏览器兼容 H.264 |
| 想复现或重训 RL 策略 | 需要 GPU 训练环境 | 打开 Colab L4 单 Cell 复现脚本 [`notebooks/rl_v2_cn2_ppo_and_estimator_colab.ipynb`](notebooks/rl_v2_cn2_ppo_and_estimator_colab.ipynb) |

---

## 六、目录结构与核心定量验收汇总

### 目录结构

| 目录 / 文件 | 职责与定位 | 核心产物 |
| --- | --- | --- |
| [`rl_v2/`](rl_v2/README.md) | **V2 5V 物理夹紧 RL 训练、视觉映射器、内置权重与 Web 测试台** | `harness/`（UI v2 + 后端状态机）、`weights/`（760 KB 冻结权重 + `MANIFEST.json`）、`weights_cli.py`、`env_cn2.py`、`train_ppo_v2.py`、`estimator_v2.py`、`tests/` |
| [`real2sim/`](real2sim/README.md) | **Real2Sim V2 实物标定建模（M0–M5）与四层电机保护** | `gripper_guard.py`、`build_paddle_asset.py`、`fit_actuator_sysid.py`、`vision_white_ball.py`、`assets/scene_sim_interactive.xml`、`tests/` |
| [`scripts/`](scripts/) | 跨平台启动器、权重拉取与开源卫生门禁 | `launch_balance_harness.{sh,py,ps1}`、`download_weights.py`、`check_oss_hygiene.py` |
| [`notebooks/`](notebooks/rl_v2_cn2_ppo_and_estimator_colab.ipynb) | Google Colab L4 单 Cell 全量复现 Notebook | `rl_v2_cn2_ppo_and_estimator_colab.ipynb` |
| [`configs/`](configs/cn2_paddle_default.json) | 球拍实测物理参数与双摄配置模板 | `cn2_paddle_default.json`、`cameras.example.json` |
| [`reports/`](reports/) | Real2Sim & RL V2 分阶段定量报告与视觉审片图集 | `reports/real2sim_v2/`、`reports/rl_v2/` |
| [`balance/`](balance/README.md) | 上游 `zecice/so101-pingpong-balance` 锁定基线（`MANIFEST.json` **50/50 只读完整**，沿用 MIT） | `scripts/`、`evidence/`、`MANIFEST.json` |
| [`posture/`](posture/README.md) & [`paddle/`](paddle/README.md) & [`design/`](design/EP35-capstone-switching-design.md) | 纯 CPU 四拍力矩对比、历史垂直击球基准与选修 R2 归档（只读） | `r2_compare.py`、`deliverables/*.3mf` |

### 1. Real2Sim V2 实物标定与 5V 动力学辨识（2026-12-03）

| 阶段 | 核心指标 | 实测结果 | 门禁 | 结论 |
| --- | --- | --- | --- | --- |
| **Audit + Guard** | 5 组 30 Hz 遥操完整性 & 四层保护单测 | `8,406` 帧零丢帧；`5/5 pytest` 通过 | `≥ 3` 组 / 全过 | PASS |
| **M1 + M2** | `CN-2 CS` 实体资产 & 5V 动力学留出集盲测 | `118.0 g` / `0.0000 mm` 静球漂移；**`0.517°` RMSE**（`3.46×` 优于上游）；`0.445°` 重力下垂误差 | `< 1.5°` / `< 0.8°` | PASS |
| **M3 + M4** | 腕摄几何对齐 & 882 帧实拍视频抗高光检测 | 针孔轮廓 **`IoU = 0.8965`**；红胶皮召回 `100.0%`；滚动白球 `87` 帧；空拍误报 **`0.21%` (`1/474`)** | `< 1.0%` 误报 | PASS |

### 2. Colab L4 PPO 主训 & 物理夹紧视觉闭环 2,600 回合盲测（离线仿真基准）

| 评测项（冻结 `cn2_v2_seed1`，30.72M 步 Colab L4，各 200 回合） | 标称 `DR=0.0` | 写实夹紧 `DR=0.5` | 极限夹紧 `DR=1.0` | `DR=0.5` 误差 / 腕触限 |
| --- | ---: | ---: | ---: | ---: |
| **纯状态空间（Oracle）** | `200/200 (100.0%)` | **`200/200 (100.0%)`** | **`186/200 (93.0%)`** | `—` / `0.00%` |
| **单目视觉 `Poly2Mapper`（14p 零延迟，默认主选）** | `200/200 (100.0%)` (`1.75 mm`) | **`184/200 (92.0%)`** (`L3=94%`) | `131/200 (65.5%)` | `5.11 mm` / **`0.00%`** |
| **单目视觉 `EstimatorV2`（40k 3 帧 MLP，备选）** | `200/200 (100.0%)` (`3.61 mm`) | **`184/200 (92.0%)`** (`L3=92%`) | `130/200 (65.0%)` | `4.31 mm` / **`0.00%`** |

### 3. V2.1 真实弹跳轻放 + 低空垂直落球抑振闭环盲测（2026-12-05，`reports/rl_v2/drop_catch_v2_1_eval.json`）

| 评测协议（参数约束与实测指标分列；均启用防弹跳视差 `FdVelV2`） | 对比旧版 `V2` | 新版 **`V2.1`** | 关键物理观测 |
| --- | ---: | ---: | --- |
| **原版 V2 轻放同口径**（`3 mm`, 默认阻尼, `DR=0.5`, `Poly2`, `200 ep`） | `184/200 (92.0%)` | **`184/200 (92.0%)`** | 零退化；`lat=3` (100 ms) 达 `92.0%` |
| **真实弹性轻放**（`3 mm`, `e≈0.60`, `DR=0.5`, `Poly2`, `200 ep`） | `179/200 (89.5%)` | **`183/200 (91.5%)`** | 峰值弹跳 `0.0 mm`，腕触限 `0.00%` |
| **低空垂直落球**（`15–60 mm`, `e≈0.70`, `DR=0.5`, `Poly2`, `200 ep`） | `—` | **`159/200 (79.5%)`** | 峰值弹跳 `3.5 mm`，通过回合末 3 秒 `100%` 贴拍 |
| **宽程垂直落球 `Poly2`**（`15–100 mm`, `e≈0.75`, `DR=0.5`, `200 ep`） | `126/200 (63.0%)` | **`138/200 (69.0%)`** | `lat=3` (100 ms) 从 `48.0%` 升至 **`66.0%`**（`+18 pp`） |
| **宽程垂直落球 `MLP EstimatorV2`**（`15–100 mm`, `e≈0.75`, `DR=0.5`, `200 ep`） | `—` | **`149/200 (74.5%)`** | 腕触限 `0.00%`，峰值弹跳 `7.5 mm` |
| **交互工作台 24 组实测**（`3–100 mm`, `e≈0.68`, `lat=2` 67 ms, `0°/+3°` 拍倾, `Poly2`） | `8/24 (33.3%)` *(旧状态机)* | **`19/24 (79.2%)`** | 水平拍面 `3–100 mm` **`12/12 (100%)`**，`3–40 mm` 全含倾斜 **`12/12 (100%)`**，末 3 秒贴拍 **`100%`** |

---

## 七、开发者测试、许可归属与引用

```bash
# 运行开源卫生、50/50 冻结基线与权重完整性门禁
python3 scripts/check_oss_hygiene.py

# 运行全套 132 项单元测试与集成测试（零物理硬件需求）
pytest -q real2sim/tests/ rl_v2/tests/
```

- **开源协议**：本仓库原创代码与文档采用 **[Apache License 2.0](LICENSE)**；子目录 [`balance/`](balance/LICENSE) 保留上游 `zecice/so101-pingpong-balance` 的原始 **MIT License** 与 50/50 SHA-256 锁定快照。
- **引用与安全**：学术或工程项目引用请参考 [`CITATION.cff`](CITATION.cff)；真机操作安全与漏洞反馈请阅读 [`SECURITY.md`](SECURITY.md)。
