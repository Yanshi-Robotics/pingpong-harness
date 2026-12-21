/** Workbench UI bootstrap: binds minimal Prepare (Start Teleop -> Prepare Complete), 2-button RL Mode, safety modals, and ? Help/Settings. */
import { disconnectTorqueOff, fetchState, reconnectStreams, sendCmd, showAlert, showToast } from "./api.js";
import { applyStaticTranslations, toggleLang } from "./i18n.js";
import { initPaddleArena } from "./paddle_arena.js";
import { initPreflightUI, resetPreflightSelection } from "./preflight_ui.js";
import { initRunsReplay, pollRuns, resetRunsCache } from "./runs_replay.js";
import { renderState, resetSimSliders } from "./state_view.js";
import { initVisionPanel, resetVisionPanelPreference } from "./vision_panel.js";

const THEME_KEY = "so101_harness_theme";
let lastState = null;
let statePollInFlight = false;
let runsPollInFlight = false;
let lastShownFaultSeq = 0;

function formatPaddleRestConfirmText(s) {
  if (s && (s.prepare_method === "manual" || s.juggle_tape_confirmed)) {
    return "真机回 REST 确认（已加胶带模式）：全程保持夹爪闭合防撬拍，确认机械臂前方无障碍即可平滑回 REST 并卸力";
  }
  return "真机回 REST 确认（裸柄模式）：回 REST 将张开夹爪，我确认已单手取下球拍且机械臂前方无障碍";
}

function openEstopModal(s) {
  const modal = document.getElementById("estopModal");
  if (!modal) return;
  const isReal = !!(s && s.backend === "real");
  const isRealLive = !!(isReal && s.torque_enabled && !s.dry_run);
  const realHolding = !!(isReal && (s.gripper_holding || s.paddle_grasped) && !s.dry_run);
  const canRet = !!(s && !s.dry_run && !(s.hw_health && s.hw_health.hw_fault));
  const paddleWrap = document.getElementById("estopPaddleChkWrap");
  const paddleLbl = document.getElementById("estopPaddleChkLbl");
  const chkPaddle = document.getElementById("chkEstopPaddleRemoved");
  const chkWrap = document.getElementById("estopRealHandChkWrap");
  const chk = document.getElementById("chkEstopHandSupport");
  const btnRest = document.getElementById("btnEstopReturnRest");
  if (paddleWrap) paddleWrap.style.display = realHolding && canRet ? "flex" : "none";
  if (paddleLbl) paddleLbl.textContent = formatPaddleRestConfirmText(s);
  if (chkPaddle) chkPaddle.checked = false;
  if (chkWrap) chkWrap.style.display = isRealLive ? "flex" : "none";
  if (chk) chk.checked = false;
  if (btnRest) btnRest.disabled = !canRet;
  modal.style.display = "flex";
}

function openFaultHoldModal(s) {
  const modal = document.getElementById("faultHoldModal");
  if (!modal || !s) return;
  const fa = s.fault_alert || {};
  const isReal = s.backend === "real";
  const isRealLive = !!(isReal && s.torque_enabled && !s.dry_run);
  const realHolding = !!(isReal && (s.gripper_holding || s.paddle_grasped) && !s.dry_run);
  const canRet = !!(fa.can_return_to_rest && !s.dry_run && !(s.hw_health && s.hw_health.hw_fault));

  const titleEl = document.getElementById("faultModalTitle");
  const descEl = document.getElementById("faultModalDesc");
  const telemEl = document.getElementById("faultModalTelem");
  const paddleWrap = document.getElementById("faultPaddleChkWrap");
  const paddleLbl = document.getElementById("faultPaddleChkLbl");
  const chkPaddle = document.getElementById("chkFaultPaddleRemoved");
  const handWrap = document.getElementById("faultHandChkWrap");
  const chkHand = document.getElementById("chkFaultHandSupport");
  const btnRest = document.getElementById("btnFaultReturnRest");

  if (titleEl) titleEl.textContent = `⚠️ ${fa.title || "运行异常 · 机械臂已原地定住"}`;
  if (descEl) {
    descEl.textContent =
      fa.detail || "系统检测到运行异常或安全保护触发，已立即冻结当前姿态并原地定住（HOLD），保持夹爪咬合、零坠落风险。";
  }
  if (telemEl) {
    const vArr = Array.isArray(s.voltage_v) && s.voltage_v.length === 6
      ? s.voltage_v.map((v, idx) => `ID${idx + 1}=${Number(v).toFixed(1)}V`).join(" ")
      : `最低 ${Number(s.min_voltage_v || 0).toFixed(2)}V`;
    const maxT = Number(s.max_temp_c || 0).toFixed(1);
    const tsTxt = fa.ts ? ` · ${fa.ts}` : "";
    telemEl.textContent = `状态 ${s.mode || "HOLD"}${tsTxt} | 最高温度 ${maxT}°C\n6路电压：${vArr}`;
  }
  if (paddleWrap) paddleWrap.style.display = realHolding && canRet ? "flex" : "none";
  if (paddleLbl) paddleLbl.textContent = formatPaddleRestConfirmText(s);
  if (chkPaddle) chkPaddle.checked = false;
  if (handWrap) handWrap.style.display = isRealLive ? "flex" : "none";
  if (chkHand) chkHand.checked = false;
  if (btnRest) {
    btnRest.disabled = !canRet;
    btnRest.textContent = canRet
      ? "🏠 回到 REST 位（防刮桌平滑收回）"
      : "🏠 串口已中断 · 不可回 REST（请托稳后断开检查）";
  }
  modal.style.display = "flex";
}

function openStopEndModal(s) {
  const modal = document.getElementById("stopEndModal");
  if (!modal) return;
  const isReal = !!(s && s.backend === "real");
  const isRealLive = !!(isReal && s.torque_enabled && !s.dry_run);
  const paddleWrap = document.getElementById("stopEndPaddleChkWrap");
  const handWrap = document.getElementById("stopEndHandChkWrap");
  const chkPaddle = document.getElementById("chkStopEndPaddleRemoved");
  const chkHand = document.getElementById("chkStopEndHandSupport");
  const btnRest = document.getElementById("btnStopReturnRest");
  // Gate strictly on physical jaw state (gripper_holding), NOT wrist-cam red-rubber sight (paddle_grasped),
  // so reaching a hand over the camera can NEVER hide the confirmation and open jaws mid-air!
  const realHolding = !!(isReal && (s.gripper_holding || s.paddle_grasped) && !s.dry_run);
  if (paddleWrap) paddleWrap.style.display = realHolding ? "flex" : "none";
  if (handWrap) handWrap.style.display = isRealLive ? "flex" : "none";
  if (chkPaddle) chkPaddle.checked = false;
  if (chkHand) chkHand.checked = false;
  if (btnRest) btnRest.disabled = !!(s && (s.dry_run || (s.hw_health && s.hw_health.hw_fault)));
  modal.style.display = "flex";
}

async function pollStateOnce() {
  if (statePollInFlight) return;
  statePollInFlight = true;
  try {
    const s = await fetchState();
    lastState = s;
    renderState(s, {
      onEstopActivated: (st) => openEstopModal(st),
    });
    const fa = s && s.fault_alert;
    if (s && s.connected && fa && fa.active) {
      const seq = Number(fa.seq || 0);
      if (seq > 0 && seq !== lastShownFaultSeq) {
        lastShownFaultSeq = seq;
        openFaultHoldModal(s);
      }
    } else if (!s || !s.connected) {
      lastShownFaultSeq = 0;
      const fm = document.getElementById("faultHoldModal");
      if (fm && fm.style.display === "flex") fm.style.display = "none";
    }
  } catch (_) {
  } finally {
    statePollInFlight = false;
  }
}

async function pollRunsSafe() {
  if (runsPollInFlight) return;
  runsPollInFlight = true;
  try {
    await pollRuns();
  } catch (_) {
  } finally {
    runsPollInFlight = false;
  }
}

function applyTheme(theme) {
  const next = theme === "dark" ? "dark" : "light";
  document.documentElement.setAttribute("data-theme", next);
  const btn = document.getElementById("themeBtn");
  if (btn) btn.textContent = next === "dark" ? "☀️ 浅色" : "🌙 深色";
  try {
    localStorage.setItem(THEME_KEY, next);
  } catch (_) {}
}

function initTheme() {
  let saved = null;
  try {
    saved = localStorage.getItem(THEME_KEY);
  } catch (_) {}
  applyTheme(saved === "dark" ? "dark" : "light");
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme");
  applyTheme(cur === "dark" ? "light" : "dark");
}

function closeAllModals() {
  ["helpModal", "stopEndModal", "visionDiagModal", "runReplayModal"].forEach((id) => {
    const el = document.getElementById(id);
    if (el && el.style.display === "flex") {
      if (id === "runReplayModal") {
        const v = document.getElementById("replayVideo");
        if (v) v.pause();
      }
      el.style.display = "none";
    }
  });
}

async function handleDisconnectTorqueOff(handSupported) {
  const res = await disconnectTorqueOff(handSupported);
  if (res && res.ok) {
    const em = document.getElementById("estopModal");
    const sm = document.getElementById("stopEndModal");
    const fm = document.getElementById("faultHoldModal");
    if (em) em.style.display = "none";
    if (sm) sm.style.display = "none";
    if (fm) fm.style.display = "none";
    lastShownFaultSeq = 0;
    resetPreflightSelection();
    resetSimSliders();
    resetRunsCache();
    resetVisionPanelPreference();
    reconnectStreams();
    await pollStateOnce();
    await pollRuns();
  }
}

function bindControls() {
  // Help (?) Modal + Inline Theme, Language, Mapper, Auto-10s & Runs Replay
  const helpModal = document.getElementById("helpModal");
  document.getElementById("btnHelp").addEventListener("click", () => {
    helpModal.style.display = helpModal.style.display === "flex" ? "none" : "flex";
    if (helpModal.style.display === "flex") pollRuns();
  });
  document.getElementById("btnCloseHelp").addEventListener("click", () => {
    helpModal.style.display = "none";
  });
  helpModal.addEventListener("click", (e) => {
    if (e.target === helpModal) helpModal.style.display = "none";
  });

  document.getElementById("themeBtn").addEventListener("click", toggleTheme);
  document.getElementById("langBtn").addEventListener("click", () => {
    const next = toggleLang();
    if (lastState) renderState(lastState);
    showToast(next === "en" ? "Switched UI to English" : "已切换为中文界面");
  });

  // Stage 2: 3-Entry Prepare Method Bar (Manual / Teleop / VLA[disabled]) + Lock & Lift + Teleop
  const btnPrepManual = document.getElementById("btnPrepManual");
  const btnPrepTeleop = document.getElementById("btnPrepTeleop");
  const btnLockLiftReady = document.getElementById("btnLockLiftReady");
  if (btnPrepManual) {
    btnPrepManual.addEventListener("click", async () => {
      const isRealEnergized = !!(
        lastState &&
        lastState.backend === "real" &&
        lastState.torque_enabled &&
        !lastState.dry_run
      );
      let handSupported = false;
      if (isRealEnergized) {
        handSupported = window.confirm(
          "真机当前处于上电状态！切回 Manual（未上电卸力）前，请确认您已单手托稳机械臂与球拍？"
        );
        if (!handSupported) return;
      }
      await sendCmd("set_prepare_method", { method: "manual", hand_supported: handSupported }, { toast: true });
      await pollStateOnce();
    });
  }
  if (btnPrepTeleop) {
    btnPrepTeleop.addEventListener("click", async () => {
      await sendCmd("set_prepare_method", { method: "teleop" }, { toast: true });
      await pollStateOnce();
    });
  }
  if (btnLockLiftReady) {
    btnLockLiftReady.addEventListener("click", async () => {
      await sendCmd("lock_and_lift_to_ready", {}, { toast: true });
      await pollStateOnce();
    });
  }
  document.getElementById("btnStartTeleop").addEventListener("click", async () => {
    await sendCmd("teleop", {}, { toast: true });
    await pollStateOnce();
  });
  document.getElementById("btnPrepareComplete").addEventListener("click", async () => {
    await sendCmd("complete_prepare", {}, { toast: true });
    await pollStateOnce();
  });
  document.getElementById("btnSrcPhys").addEventListener("click", () =>
    sendCmd("set_sim_leader_source", { source: "physical" }, { toast: true })
  );
  document.getElementById("btnSrcVirt").addEventListener("click", () =>
    sendCmd("set_sim_leader_source", { source: "virtual" }, { toast: true })
  );
  document.getElementById("btnSimQuickReady").addEventListener("click", async () => {
    await sendCmd("sim_quick_grasp_ready", {}, { toast: true });
    await pollStateOnce();
  });

  // Stage 3: Dual RL Mode Selector (Balance vs Juggling) + Strictly 2 Action Buttons
  const btnRlTaskBalance = document.getElementById("btnRlTaskBalance");
  const btnRlTaskJuggle = document.getElementById("btnRlTaskJuggle");
  const btnRhySteady = document.getElementById("btnRhySteady");
  const btnRhyCont = document.getElementById("btnRhyCont");
  const chkJuggleTape = document.getElementById("chkJuggleTape");
  if (btnRlTaskBalance) {
    btnRlTaskBalance.addEventListener("click", async () => {
      await sendCmd("set_rl_task_mode", { task_mode: "balance" }, { toast: true });
      await pollStateOnce();
    });
  }
  if (btnRlTaskJuggle) {
    btnRlTaskJuggle.addEventListener("click", async () => {
      await sendCmd("set_rl_task_mode", { task_mode: "juggle" }, { toast: true });
      await pollStateOnce();
    });
  }
  if (btnRhySteady) {
    btnRhySteady.addEventListener("click", async () => {
      await sendCmd("set_juggle_rhythm", { rhythm: "steady_pop" }, { toast: true });
      await pollStateOnce();
    });
  }
  if (btnRhyCont) {
    btnRhyCont.addEventListener("click", async () => {
      await sendCmd("set_juggle_rhythm", { rhythm: "rhythm_juggle" }, { toast: true });
      await pollStateOnce();
    });
  }
  if (chkJuggleTape) {
    chkJuggleTape.addEventListener("change", async (e) => {
      await sendCmd("confirm_juggle_tape", { confirmed: !!e.target.checked }, { toast: false });
      await pollStateOnce();
    });
  }
  const chkOptTape = document.getElementById("chkOptionalTape");
  if (chkOptTape) {
    chkOptTape.addEventListener("change", async (e) => {
      await sendCmd("confirm_juggle_tape", { confirmed: !!e.target.checked }, { toast: true });
      await pollStateOnce();
    });
  }
  document.getElementById("btnStartRlMode").addEventListener("click", async () => {
    await sendCmd("start_rl_mode", {}, { toast: true });
    await pollStateOnce();
  });
  document.getElementById("btnCancelRlMode").addEventListener("click", async () => {
    await sendCmd("cancel_rl_mode", {}, { toast: true });
    await pollStateOnce();
  });
  const btnRetPrep = document.getElementById("btnReturnToPrepare");
  if (btnRetPrep) {
    btnRetPrep.addEventListener("click", async () => {
      await sendCmd("return_to_prepare", {}, { toast: true });
      await pollStateOnce();
    });
  }

  // v0.7.0: Force Fault-Tolerant Torque Release (Motor Dashboard Header)
  const btnForceRel = document.getElementById("btnForceReleaseTorque");
  if (btnForceRel) {
    btnForceRel.addEventListener("click", async () => {
      const isReal = !!(lastState && lastState.backend === "real" && !lastState.dry_run);
      const anyOn = !!(
        lastState &&
        (lastState.torque_enabled ||
          (Array.isArray(lastState.motor_torque_on) && lastState.motor_torque_on.some(Boolean)))
      );
      if (isReal && anyOn) {
        const ok = window.confirm(
          "即将向全部 6 颗舵机发送容错卸力（Torque_Enable=0）并核验读回，请确认已单手托稳机械臂与球拍？"
        );
        if (!ok) return;
      }
      await sendCmd("force_release_torque", { hand_supported: true }, { toast: true });
      await pollStateOnce();
    });
  }

  // Multi-Cam Desk Observation Column Toggle (zero MJPEG traffic when collapsed!)
  const btnObsCams = document.getElementById("btnToggleObsCams");
  const obsCamCol = document.getElementById("obsCamCol");
  const vpRow = document.getElementById("viewportRow");
  const setObsStreamsActive = (show) => {
    if (!obsCamCol) return;
    obsCamCol.style.display = show ? "grid" : "none";
    if (vpRow) vpRow.classList.toggle("has-obs", show);
    if (btnObsCams) btnObsCams.classList.toggle("active", show);
    const imgTop = document.getElementById("imgTopObs");
    const imgSide = document.getElementById("imgSideObs");
    if (!show) {
      if (imgTop) {
        imgTop.dataset.streamActive = "0";
        imgTop.removeAttribute("src");
      }
      if (imgSide) {
        imgSide.dataset.streamActive = "0";
        imgSide.removeAttribute("src");
      }
    } else {
      const ts = Date.now();
      if (imgTop && lastState && lastState.top_cam_available && imgTop.dataset.streamActive !== "1") {
        imgTop.dataset.streamActive = "1";
        imgTop.src = "/stream/top?t=" + ts;
      }
      if (imgSide && lastState && lastState.side_cam_available && imgSide.dataset.streamActive !== "1") {
        imgSide.dataset.streamActive = "1";
        imgSide.src = "/stream/side?t=" + ts;
      }
    }
  };
  if (btnObsCams && obsCamCol) {
    btnObsCams.addEventListener("click", () => {
      const shown = obsCamCol.style.display !== "none";
      obsCamCol.dataset.userToggled = shown ? "off" : "on";
      setObsStreamsActive(!shown);
    });
  }

  // v0.7.0: Multi-Policy Hot-Switchers & Juggle Sensor Fusion Mode
  const selBalPol = document.getElementById("selBalancePolicy");
  if (selBalPol) {
    selBalPol.addEventListener("change", async (e) => {
      await sendCmd("select_balance_policy", { key: e.target.value }, { toast: true });
      await pollStateOnce();
    });
  }
  const selJugPol = document.getElementById("selJugglePolicy");
  if (selJugPol) {
    selJugPol.addEventListener("change", async (e) => {
      await sendCmd("select_juggle_policy", { key: e.target.value }, { toast: true });
      await pollStateOnce();
    });
  }
  const btnSensorWrist = document.getElementById("btnSensorWrist");
  const btnSensorDual = document.getElementById("btnSensorDual");
  if (btnSensorWrist) {
    btnSensorWrist.addEventListener("click", async () => {
      await sendCmd("set_juggle_sensor_mode", { sensor_mode: "wrist_only" }, { toast: true });
      await pollStateOnce();
    });
  }
  if (btnSensorDual) {
    btnSensorDual.addEventListener("click", async () => {
      await sendCmd("set_juggle_sensor_mode", { sensor_mode: "wrist_top_fusion" }, { toast: true });
      if (obsCamCol && obsCamCol.dataset.userToggled !== "off") {
        setObsStreamsActive(true);
      }
      await pollStateOnce();
    });
  }

  // v0.7.0+: Spatial 3x3 Paddle Leveler (step selector + directional axis buttons + Save/Reset + Advanced Z/VisZero)
  let trimStepDeg = 2;
  const syncStepBadges = () => {
    document.querySelectorAll("[data-step-deg]").forEach((el) => {
      el.textContent = `${trimStepDeg}°`;
    });
    document.querySelectorAll("[data-trim-step]").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.trimStep) === trimStepDeg);
    });
  };
  document.querySelectorAll("[data-trim-step]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const v = Number(btn.dataset.trimStep || 2);
      if (Number.isFinite(v) && v > 0) {
        trimStepDeg = v;
        syncStepBadges();
      }
    });
  });
  syncStepBadges();

  document.querySelectorAll("[data-trim-axis]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const axis = String(btn.dataset.trimAxis || "");
      const sign = Number(btn.dataset.trimSign || 0);
      if (!sign) return;
      const payload = {
        dpitch_deg: axis === "pitch" ? sign * trimStepDeg : 0,
        droll_deg: axis === "roll" ? sign * trimStepDeg : 0,
        dz_mm: 0,
      };
      await sendCmd("level_trim", payload, { toast: true });
      await pollStateOnce();
    });
  });

  document.querySelectorAll("[data-trim-dp], [data-trim-dr], [data-trim-dz]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const payload = {
        dpitch_deg: Number(btn.dataset.trimDp || 0),
        droll_deg: Number(btn.dataset.trimDr || 0),
        dz_mm: Number(btn.dataset.trimDz || 0),
      };
      await sendCmd("level_trim", payload, { toast: true });
      await pollStateOnce();
    });
  });
  const btnSaveLevel = document.getElementById("btnSaveLevelReady");
  if (btnSaveLevel) {
    btnSaveLevel.addEventListener("click", async () => {
      await sendCmd("save_level_ready", {}, { toast: true });
      await pollStateOnce();
    });
  }
  const btnSaveAndStart = document.getElementById("btnSaveAndStartRl");
  if (btnSaveAndStart) {
    btnSaveAndStart.addEventListener("click", async () => {
      await sendCmd("save_and_start_rl", {}, { toast: true });
      await pollStateOnce();
    });
  }
  const btnAutoLevelRoll = document.getElementById("btnAutoLevelBallRoll");
  if (btnAutoLevelRoll) {
    btnAutoLevelRoll.addEventListener("click", async () => {
      await sendCmd("auto_level_ball_roll", {}, { toast: true });
      await pollStateOnce();
    });
  }
  const btnResetLevel = document.getElementById("btnResetLevelReady");
  if (btnResetLevel) {
    btnResetLevel.addEventListener("click", async () => {
      await sendCmd("reset_level_ready", {}, { toast: true });
      await pollStateOnce();
    });
  }
  const trimBoxEl = document.getElementById("rlLevelTrimBox");
  if (trimBoxEl) {
    const trimSummary = trimBoxEl.querySelector("summary");
    if (trimSummary) {
      trimSummary.addEventListener("click", () => {
        trimBoxEl.dataset.userToggled = "1";
      });
    }
  }
  const btnCalVis = document.getElementById("btnCalibVisZero");
  if (btnCalVis) {
    btnCalVis.addEventListener("click", async () => {
      await sendCmd("calibrate_vision_center", { reset: false }, { toast: true });
      await pollStateOnce();
    });
  }
  const btnResetVis = document.getElementById("btnResetVisZero");
  if (btnResetVis) {
    btnResetVis.addEventListener("click", async () => {
      await sendCmd("calibrate_vision_center", { reset: true }, { toast: true });
      await pollStateOnce();
    });
  }

  // Mapper & Auto-10s controls inside ? Help modal
  const segCnnV3 = document.getElementById("segCnnV3");
  if (segCnnV3) {
    segCnnV3.addEventListener("click", () =>
      sendCmd("set_mapper", { mapper_type: "cnn_v3" }, { toast: true })
    );
  }
  document.getElementById("segPoly2").addEventListener("click", () =>
    sendCmd("set_mapper", { mapper_type: "poly2" }, { toast: true })
  );
  document.getElementById("segMlp").addEventListener("click", () =>
    sendCmd("set_mapper", { mapper_type: "mlp" }, { toast: true })
  );
  document.getElementById("chkAuto10").addEventListener("change", (e) => {
    sendCmd("set_options", { auto_stop_at_10s: !!e.target.checked });
  });

  // Inline E-Stop & Fault-Hold banners
  document.querySelectorAll("[data-open-estop]").forEach((btn) => {
    btn.addEventListener("click", () => openEstopModal(lastState));
  });
  document.querySelectorAll("[data-open-fault]").forEach((btn) => {
    btn.addEventListener("click", () => openFaultHoldModal(lastState));
  });

  // Always-Visible Bottom Safety Footer: Emergency Stop
  const triggerEstop = async () => {
    if (!lastState || !lastState.connected) return;
    await sendCmd("estop", {});
    await pollStateOnce();
    openEstopModal(lastState);
  };

  document.getElementById("btnEstopFooter").addEventListener("click", triggerEstop);
  document.getElementById("btnEstopResume").addEventListener("click", async () => {
    const res = await sendCmd("estop_resume", {}, { toast: true });
    if (res && res.ok) {
      document.getElementById("estopModal").style.display = "none";
      await pollStateOnce();
    }
  });
  const btnEstopRest = document.getElementById("btnEstopReturnRest");
  if (btnEstopRest) {
    btnEstopRest.addEventListener("click", async () => {
      const isRealHolding = !!(
        lastState &&
        lastState.backend === "real" &&
        (lastState.gripper_holding || lastState.paddle_grasped) &&
        !lastState.dry_run
      );
      const chkEl = document.getElementById("chkEstopPaddleRemoved");
      const paddleRemoved = !isRealHolding || !!(chkEl && chkEl.checked);
      if (isRealHolding && !paddleRemoved) {
        showAlert("真机当前夹爪处于闭合态，请先勾选回 REST 安全确认框后再执行平滑回 REST！");
        return;
      }
      const res = await sendCmd("return_to_rest", { paddle_removed: paddleRemoved, torque_off_on_done: true }, { toast: true });
      if (res && res.ok) {
        document.getElementById("estopModal").style.display = "none";
        await pollStateOnce();
      }
    });
  }
  document.getElementById("btnEstopDisconnect").addEventListener("click", async () => {
    const isRealLive = !!(lastState && lastState.backend === "real" && lastState.torque_enabled && !lastState.dry_run);
    const handOk = !isRealLive || !!document.getElementById("chkEstopHandSupport").checked;
    if (isRealLive && !handOk) {
      showAlert("真机上电中：请先单手托稳机械臂与球拍并勾选确认框后再断开卸力！");
      return;
    }
    await handleDisconnectTorqueOff(handOk);
  });

  // Fault-Hold Protection Modal (Alice-Style Zero-Crash Containment: Escape & backdrop click intentionally disabled!)
  const btnFaultRest = document.getElementById("btnFaultReturnRest");
  if (btnFaultRest) {
    btnFaultRest.addEventListener("click", async () => {
      const isRealHolding = !!(
        lastState &&
        lastState.backend === "real" &&
        (lastState.gripper_holding || lastState.paddle_grasped) &&
        !lastState.dry_run
      );
      const chkEl = document.getElementById("chkFaultPaddleRemoved");
      const paddleRemoved = !isRealHolding || !!(chkEl && chkEl.checked);
      if (isRealHolding && !paddleRemoved) {
        showAlert("真机当前夹爪处于闭合态，请先勾选回 REST 安全确认框后再执行平滑回 REST！");
        return;
      }
      const res = await sendCmd("return_to_rest", { paddle_removed: paddleRemoved, torque_off_on_done: true }, { toast: true });
      if (res && res.ok) {
        document.getElementById("faultHoldModal").style.display = "none";
        await pollStateOnce();
      }
    });
  }
  const btnFaultKeep = document.getElementById("btnFaultKeepHold");
  if (btnFaultKeep) {
    btnFaultKeep.addEventListener("click", async () => {
      const res = await sendCmd("ack_fault_alert", {}, { toast: true });
      if (res && res.ok) {
        document.getElementById("faultHoldModal").style.display = "none";
        await pollStateOnce();
      }
    });
  }
  const btnFaultOff = document.getElementById("btnFaultDisconnectOff");
  if (btnFaultOff) {
    btnFaultOff.addEventListener("click", async () => {
      const isRealLive = !!(lastState && lastState.backend === "real" && lastState.torque_enabled && !lastState.dry_run);
      const chkEl = document.getElementById("chkFaultHandSupport");
      const handOk = !isRealLive || !!(chkEl && chkEl.checked);
      if (isRealLive && !handOk) {
        showAlert("真机上电中：请先单手托稳机械臂与球拍并勾选确认框后再断开卸力！");
        return;
      }
      await handleDisconnectTorqueOff(handOk);
    });
  }

  // Always-Visible Bottom Safety Footer: Stop & Finish
  const stopEndModal = document.getElementById("stopEndModal");
  document.getElementById("btnStopEndFooter").addEventListener("click", () => {
    if (!lastState || !lastState.connected) return;
    openStopEndModal(lastState);
  });
  document.getElementById("btnCloseStopEnd").addEventListener("click", () => {
    stopEndModal.style.display = "none";
  });
  document.getElementById("btnCancelStopEnd").addEventListener("click", () => {
    stopEndModal.style.display = "none";
  });
  stopEndModal.addEventListener("click", (e) => {
    if (e.target === stopEndModal) stopEndModal.style.display = "none";
  });

  document.getElementById("btnStopReturnRest").addEventListener("click", async () => {
    const isRealHolding = !!(
      lastState &&
      lastState.backend === "real" &&
      (lastState.gripper_holding || lastState.paddle_grasped) &&
      !lastState.dry_run
    );
    const paddleRemoved = !isRealHolding || !!document.getElementById("chkStopEndPaddleRemoved").checked;
    if (isRealHolding && !paddleRemoved) {
      showAlert("真机当前夹爪处于闭合并可能持拍，请先单手取下球拍并勾选确认框后再回 REST！");
      return;
    }
    const res = await sendCmd("return_to_rest", { paddle_removed: paddleRemoved, torque_off_on_done: true }, { toast: true });
    if (res && res.ok) {
      stopEndModal.style.display = "none";
      await pollStateOnce();
    }
  });

  document.getElementById("btnStopDisconnectOff").addEventListener("click", async () => {
    const isRealLive = !!(lastState && lastState.backend === "real" && lastState.torque_enabled && !lastState.dry_run);
    const handOk = !isRealLive || !!document.getElementById("chkStopEndHandSupport").checked;
    if (isRealLive && !handOk) {
      showAlert("真机上电中：请先用手托稳机械臂与球拍并勾选确认框后再断开卸力！");
      return;
    }
    await handleDisconnectTorqueOff(handOk);
  });

  // Global Keyboard Shortcuts
  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") return;
    if (e.key === "Escape") {
      closeAllModals();
      return;
    }
    if (e.key === "?") {
      e.preventDefault();
      helpModal.style.display = helpModal.style.display === "flex" ? "none" : "flex";
      if (helpModal.style.display === "flex") pollRuns();
      return;
    }
    if (e.key === "l" || e.key === "L") {
      toggleLang();
      if (lastState) renderState(lastState);
      return;
    }
    if (e.key === "t" || e.key === "T") {
      toggleTheme();
      return;
    }
    if (e.code === "Space" && !e.repeat && lastState && lastState.connected) {
      e.preventDefault();
      triggerEstop();
    }
  });
}

function bootstrap() {
  initTheme();
  applyStaticTranslations();
  bindControls();
  initVisionPanel();
  initPaddleArena({ getLastState: () => lastState });
  initRunsReplay();
  initPreflightUI({
    getLastState: () => lastState,
    onSessionChanged: async () => {
      resetSimSliders();
      resetRunsCache();
      resetVisionPanelPreference();
      await pollStateOnce();
      await pollRunsSafe();
    },
  });

  pollStateOnce();
  pollRunsSafe();
  setInterval(pollStateOnce, 140);
  setInterval(pollRunsSafe, 800);
}

bootstrap();
