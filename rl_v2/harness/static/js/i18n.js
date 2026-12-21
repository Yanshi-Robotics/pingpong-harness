/** Zero-dependency bilingual (zh / en) UI translator persisted in localStorage. */

const STORAGE_KEY = "so101_harness_lang";

const DICT = {
  zh: {
    camDefault: "标准",
    camTop: "俯视",
    camSide: "侧视",
    obsCamsBtn: "📷 桌面双摄",
    visionDiagBtn: "🔬 视觉体检",
    visionDiagTitle: "🔬 腕部视觉实时体检",
    vdRedLbl: "红胶皮占比",
    vdBallLbl: "白球半径 / 分数",
    vdHsvLbl: "白球 HSV 均值",
    vdExpLbl: "亮度 / 过曝 / 暗部",
    radarTitle: "视觉球位雷达",
    motorDashTitle: "5V 电机遥测与位姿监控",
    kpiVoltLbl: "5V 最低电压",
    kpiTempLbl: "最高舵机温度",
    kpiLoadLbl: "肘部实时负载",
    kpiDutyLbl: "连续通电",
    wfSelect: "Select Mode",
    wfPrepare: "Prepare",
    wfRl: "RL Mode",
    step0Title: "选择运行模式",
    simPickTitle: "SIM 仿真",
    simPickSub: "MuJoCo 3D + 模拟腕摄",
    realPickTitle: "REAL 真机",
    realPickSub: "5V 真机 + 实体腕摄",
    syscheckIdle: "请选择 SIM 或 REAL。系统先执行只读自检，全部 PASS 并连接后进入 Prepare 阶段。",
    btnReprobe: "🔄 重新检测",
    btnDryRun: "👁️ 只读体检",
    btnStartTeleop: "Prepare（主臂遥操）",
    btnPrepareComplete: "Finish Preparation（完成准备并定住）",
    simVirtSummary: "🎚️ 仿真虚拟主臂（无实体主臂时展开）",
    btnQuickReady: "🏓 快捷摆拍到位",
    rlPanelTitle: "RL Mode",
    btnStartRlMode: "Start RL Mode",
    btnCancelRlMode: "Cancel RL Mode",
    btnSaveAndStartRl: "🚀 保存零位并立即启动",
    btnAutoLevelBallRoll: "🎯 放球 0.4s 自动测倾调平",
    dock3dTitle: "按住物理白球拖到 3D 空间松手掉落",
    dock3dSub: "真实重力碰撞弹跳 · 滚轮/滑块调落高 · 移出区域可取消",
    dropHeightLbl: "落球高度",
    mapperLbl: "视觉识别映射器",
    auto10Lbl: "满 10.0 s 达标后自动定住并归档",
    btnEstopFooter: "紧急停止",
    btnStopEndFooter: "停止并结束",
    helpTitle: "❓ 使用说明、设置与实验记录",
    replayTitle: "🎬 实验 Run 回放与 5V 遥测曲线",
  },
  en: {
    camDefault: "Std",
    camTop: "Top",
    camSide: "Side",
    obsCamsBtn: "📷 Desk Cams",
    visionDiagBtn: "🔬 Vision Diag",
    visionDiagTitle: "🔬 Live Wrist Vision Diagnostics",
    vdRedLbl: "Red Rubber %",
    vdBallLbl: "Ball R / Score",
    vdHsvLbl: "Ball HSV Mean",
    vdExpLbl: "Luma / Over / Dark",
    radarTitle: "Vision Ball Radar",
    motorDashTitle: "5V Motor Telemetry & Pose",
    kpiVoltLbl: "Min 5V Bus",
    kpiTempLbl: "Max Temp",
    kpiLoadLbl: "Elbow Load",
    kpiDutyLbl: "Duty Time",
    wfSelect: "Select Mode",
    wfPrepare: "Prepare",
    wfRl: "RL Mode",
    step0Title: "Select Runtime Mode",
    simPickTitle: "SIM Sandbox",
    simPickSub: "MuJoCo 3D + Sim Wrist",
    realPickTitle: "REAL Robot",
    realPickSub: "5V Arm + Real Wrist",
    syscheckIdle: "Choose SIM or REAL. Read-only system preflight runs first; connecting enters Prepare.",
    btnReprobe: "🔄 Re-check",
    btnDryRun: "👁️ Dry-Run",
    btnStartTeleop: "Prepare (Teleop)",
    btnPrepareComplete: "Finish Preparation (HOLD)",
    simVirtSummary: "🎚️ Virtual Leader (expand without physical arm)",
    btnQuickReady: "🏓 Quick Grasp",
    rlPanelTitle: "RL Mode",
    btnStartRlMode: "Start RL Mode",
    btnCancelRlMode: "Cancel RL Mode",
    btnSaveAndStartRl: "🚀 Save Zero & Start Now",
    btnAutoLevelBallRoll: "🎯 0.4s Ball-Roll Auto Level",
    dock3dTitle: "Drag Rigid Ball to 3D & Release",
    dock3dSub: "Real gravity & bounce · slider/wheel height · release outside to cancel",
    dropHeightLbl: "Drop H",
    mapperLbl: "Vision Mapper",
    auto10Lbl: "Auto-HOLD & archive at 10.0 s PASS",
    btnEstopFooter: "Emergency Stop",
    btnStopEndFooter: "Stop & Finish",
    helpTitle: "❓ Guide, Settings & Run History",
    replayTitle: "🎬 Run Replay & 5V Telemetry Curves",
  },
};

let currentLang = "zh";
try {
  const saved = localStorage.getItem(STORAGE_KEY);
  if (saved === "zh" || saved === "en") currentLang = saved;
} catch (_) {}

export function getLang() {
  return currentLang;
}

export function t(key) {
  return (DICT[currentLang] && DICT[currentLang][key]) || DICT.zh[key] || key;
}

export function applyStaticTranslations() {
  document.documentElement.lang = currentLang === "en" ? "en" : "zh-CN";
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const k = el.getAttribute("data-i18n");
    if (k) el.textContent = t(k);
  });
  const langBtn = document.getElementById("langBtn");
  if (langBtn) langBtn.textContent = currentLang === "zh" ? "EN" : "中文";
}

export function toggleLang() {
  currentLang = currentLang === "zh" ? "en" : "zh";
  try {
    localStorage.setItem(STORAGE_KEY, currentLang);
  } catch (_) {}
  applyStaticTranslations();
  return currentLang;
}
