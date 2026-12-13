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

function openEstopModal(s) {
  const modal = document.getElementById("estopModal");
  if (!modal) return;
  const isRealLive = !!(s && s.backend === "real" && s.torque_enabled && !s.dry_run);
  const chkWrap = document.getElementById("estopRealHandChkWrap");
  const chk = document.getElementById("chkEstopHandSupport");
  if (chkWrap) chkWrap.style.display = isRealLive ? "flex" : "none";
  if (chk) chk.checked = false;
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
    if (em) em.style.display = "none";
    if (sm) sm.style.display = "none";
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
  document.getElementById("btnStartRlMode").addEventListener("click", async () => {
    await sendCmd("start_rl_mode", {}, { toast: true });
    await pollStateOnce();
  });
  document.getElementById("btnCancelRlMode").addEventListener("click", async () => {
    await sendCmd("cancel_rl_mode", {}, { toast: true });
    await pollStateOnce();
  });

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

  // v0.7.0: Top-Cam PiP Toggle
  const btnTopPip = document.getElementById("btnToggleTopPip");
  const topCamPip = document.getElementById("topCamPip");
  if (btnTopPip && topCamPip) {
    btnTopPip.addEventListener("click", () => {
      const shown = topCamPip.style.display === "block";
      topCamPip.style.display = shown ? "none" : "block";
      topCamPip.dataset.userToggled = shown ? "off" : "on";
      btnTopPip.classList.toggle("active", !shown);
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
      if (topCamPip && topCamPip.dataset.userToggled !== "off") {
        topCamPip.style.display = "block";
        if (btnTopPip) btnTopPip.classList.add("active");
      }
      await pollStateOnce();
    });
  }

  // v0.7.0: 5-DoF Level Trim, Save/Reset Bench Level Zero & Vision Center Zero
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
  const btnResetLevel = document.getElementById("btnResetLevelReady");
  if (btnResetLevel) {
    btnResetLevel.addEventListener("click", async () => {
      await sendCmd("reset_level_ready", {}, { toast: true });
      await pollStateOnce();
    });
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

  // Inline E-Stop banners
  document.querySelectorAll("[data-open-estop]").forEach((btn) => {
    btn.addEventListener("click", () => openEstopModal(lastState));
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
  document.getElementById("btnEstopDisconnect").addEventListener("click", async () => {
    const isRealLive = !!(lastState && lastState.backend === "real" && lastState.torque_enabled && !lastState.dry_run);
    const handOk = !isRealLive || !!document.getElementById("chkEstopHandSupport").checked;
    if (isRealLive && !handOk) {
      showAlert("真机上电中：请先单手托稳机械臂与球拍并勾选确认框后再断开卸力！");
      return;
    }
    await handleDisconnectTorqueOff(handOk);
  });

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
