# `real2sim/` · SO-101 + YINHE CN-2 CS Real2Sim 标定、电机保护与建模流水线

本目录承接《一起手搓机器人》Season 1 Module 5（`EP24–EP32`）的 **Real2Sim 实物标定、四层电机保护与 MuJoCo 建模验证**，严守不修改 `../balance/MANIFEST.json` 锁定基线的原则。

## 目录与脚本一览

| 阶段 | 脚本 | 作用 |
|---|---|---|
| **电机保护** | [`gripper_guard.py`](gripper_guard.py) | 四层电机保护：F6 硬件降额（`P=16, Torque_Limit=300`）+ 软件位置滞后自适应咬合防堵转 + 释放滞回 + `wrist_flex ∈ [-90°, +85°]` 软限位 + 5 V 热/欠压看门狗（可复用于遥操 / VLA / RL） |
| **安全遥操采集** | [`record_calibration_teleop.py`](record_calibration_teleop.py) | 单总线 30 Hz 全遥测录制器（角度 + 速度 + `Present_Load / Current / Voltage / Temperature` + 腕摄/顶摄 + `--dry-run` 只读预检），集成 `gripper_guard` |
| **数据体检** | [`audit_teleop_data.py`](audit_teleop_data.py) | 离线体检脚本，兼容标准 `lerobot-record` v3 数据集与单总线 `.npz` 数据 |
| **M0 · 零点标定** | [`calibrate_joint_offsets.py`](calibrate_joint_offsets.py) | 核验实机 `calibration/follower` 与 MuJoCo URDF 零点一致性、计算平桌斜夹俯仰角 |
| **M1 · 球拍 3D 资产** | [`build_paddle_asset.py`](build_paddle_asset.py) | 从俯拍原图提取 `CN-2 CS` 非圆形轮廓 → 分层 STL + 绝对平顶凸碰撞体 → 质量/重心双约束惯量积分 → `assets/cn2_paddle/cn2_paddle.xml` |
| **M2 · 5 V 动力学辨识** | [`fit_actuator_sysid.py`](fit_actuator_sysid.py) | 静停重力下垂解析 + MuJoCo 开环回放最小二乘拟合 `kp / kv / damping / frictionloss`（严格留出一整条轨迹交叉验证） |
| **M3 · 延迟与抓握配准** | [`calibrate_latency_and_grasp.py`](calibrate_latency_and_grasp.py) | 拆解指令→关节→腕摄延迟，统计 5 次独立桌面重抓波动（Grasp-Pose DR），以红胶皮投影 IoU 对齐 6-DoF 抓取位姿与腕摄参数 |
| **M4 · 白球视觉验真** | [`vision_white_ball.py`](vision_white_ball.py) / [`validate_vision_detector.py`](validate_vision_detector.py) | 自适应红胶皮随动坐标系 + 红领环过滤高光，在真实空拍反光帧与白球滚动帧上评测 |
| **M5 · 场景与闭环验收** | [`assemble_scene.py`](assemble_scene.py) / [`verify_sim_vs_real.py`](verify_sim_vs_real.py) | 组装 `assets/scene_cn2_direct_grasp.xml`、更新 `../configs/cn2_paddle_default.json`，生成真实 vs 仿真腕摄并排叠图与汇总报告 |

## 快速复现

### 1. 运行四层电机保护单测
```bash
cd real2sim
uv run pytest tests/test_gripper_guard.py -v
```

### 2. 离线重跑全套 Real2Sim 建模（消费 `../data/` 已归档实测数据）
```bash
cd real2sim
python audit_teleop_data.py \
  ../data/teleop_calibration/cn2_real2sim_20261202 \
  ../data/teleop_calibration/cn2_real2sim_10ep_120s_20261203 \
  --out-json ../data/teleop_calibration/audit_summary_20261203.json \
  --out-sheet ../reports/real2sim_v2/audit_5ep_contact_sheet.jpg

python build_paddle_asset.py
python calibrate_joint_offsets.py
python fit_actuator_sysid.py
python validate_vision_detector.py
python calibrate_latency_and_grasp.py
python assemble_scene.py
python verify_sim_vs_real.py
```

### 3. （可选）使用带电机保护的单总线全遥测脚本补录 5 V 负载/压降数据
```bash
# 先执行只读预检（不开力矩，核验端口、电压、温度与双摄）
python record_calibration_teleop.py \
  --follower-port <FOLLOWER_PORT> \
  --leader-port <LEADER_PORT> \
  --follower-calibration-dir <FOLLOWER_CALIB_DIR> \
  --leader-calibration-dir <LEADER_CALIB_DIR> \
  --cameras ../configs/cameras.example.json \
  --out-dir ../data/teleop_calibration/telemetry_check \
  --dry-run

# 确认无误后去掉 --dry-run 开始安全录制（前 5 关节 P=32/D=32，F6 夹爪 P=16 + Torque_Limit=300 + 自适应咬合锁）
python record_calibration_teleop.py \
  --follower-port <FOLLOWER_PORT> \
  --leader-port <LEADER_PORT> \
  --follower-calibration-dir <FOLLOWER_CALIB_DIR> \
  --leader-calibration-dir <LEADER_CALIB_DIR> \
  --cameras ../configs/cameras.example.json \
  --out-dir ../data/teleop_calibration/telemetry_check \
  --episodes 3 --kp 32 --kd 32 --gripper-kp 16 --gripper-torque-limit 300
```
