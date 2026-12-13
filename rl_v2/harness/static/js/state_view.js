/** Pure backend-driven Workbench UI state renderer (Minimal Prepare + 2-Button RL Mode + Vision-Only Radar). */
import { JOINT_SHORT, escHtml, fmtMMSS, sendCmd } from "./api.js";
import { syncSessionGateUI } from "./preflight_ui.js";
import { renderVisionDiagnostics } from "./vision_panel.js";

let simSlidersInitialized = false;
let simVirtDrawerAutoOpened = false;
let prevEstopActive = false;

export function resetSimSliders() {
  simSlidersInitialized = false;
  simVirtDrawerAutoOpened = false;
  const box = document.getElementById("simSliders");
  if (box) box.innerHTML = "";
}

function initSimSliders(qDeg, gripPct = 70) {
  if (simSlidersInitialized) return;
  simSlidersInitialized = true;
  const box = document.getElementById("simSliders");
  if (!box) return;
  const ranges = [
    [-110, 110],
    [-101, 60],
    [-95, 96],
    [-85, 85],
    [-160, 160],
  ];
  for (let i = 0; i < 5; i++) {
    const row = document.createElement("div");
    row.className = "slider-row";
    row.innerHTML = `<span style="color:var(--ink-secondary);font-weight:600">${JOINT_SHORT[i]}</span>
      <input type="range" id="sl_${i}" min="${ranges[i][0]}" max="${ranges[i][1]}" step="0.5" value="${Number(qDeg[i] || 0)}" />
      <span id="slv_${i}" class="mono" style="text-align:right">${Number(qDeg[i] || 0).toFixed(1)}°</span>`;
    box.appendChild(row);
    row.querySelector("input").addEventListener("input", () => {
      const vals = [0, 1, 2, 3, 4].map((k) => {
        const v = parseFloat(document.getElementById("sl_" + k).value);
        document.getElementById("slv_" + k).textContent = v.toFixed(1) + "°";
        return v;
      });
      sendCmd("sim_teleop_pose", { q_deg: vals }, { silent: true });
    });
  }
  const gRow = document.createElement("div");
  gRow.className = "slider-row";
  gRow.innerHTML = `<span style="color:var(--ink-secondary);font-weight:600">${JOINT_SHORT[5]}</span>
    <input type="range" id="sl_grip" min="0" max="100" step="1" value="${Number(gripPct || 70)}" />
    <span id="slv_grip" class="mono" style="text-align:right">${Number(gripPct || 70).toFixed(0)}%</span>`;
  box.appendChild(gRow);
  gRow.querySelector("input").addEventListener("input", () => {
    const gv = parseFloat(document.getElementById("sl_grip").value);
    document.getElementById("slv_grip").textContent = gv.toFixed(0) + "%";
    sendCmd("sim_teleop_pose", { grip_pct: gv }, { silent: true });
  });
}

function renderWorkflowRail(stage) {
  const s1 = document.getElementById("wfStep1");
  const s2 = document.getElementById("wfStep2");
  const s3 = document.getElementById("wfStep3");
  if (!s1 || !s2 || !s3) return;
  s1.className = "wf-step" + (stage === "select_mode" ? " active" : " done");
  s2.className = "wf-step" + (stage === "prepare" ? " active" : stage === "rl" ? " done" : "");
  s3.className = "wf-step" + (stage === "rl" ? " active-rl" : "");
}

function renderVisionOnlyRadar(s, isStandby) {
  const svg = document.getElementById("paddleStage");
  const grp = document.getElementById("radarBallGroup");
  const trail = document.getElementById("radarTrail");
  const readout = document.getElementById("ballReadout");
  const distPill = document.getElementById("wristDistPill");
  const srcPill = document.getElementById("radarSourcePill");

  if (svg) svg.classList.toggle("stage-standby", isStandby);
  if (srcPill) {
    srcPill.textContent = isStandby ? "VISION" : `VISION · ${(s.mapper_type || "poly2").toUpperCase()}`;
  }

  if (isStandby) {
    if (grp) grp.setAttribute("visibility", "hidden");
    if (trail) trail.setAttribute("points", "");
    if (readout) readout.textContent = "待机未连接";
    if (distPill) distPill.textContent = "PREVIEW";
    return;
  }

  // STRICT SEPARATION: Radar displays ONLY live vision model output (s.ball_visible & s.ball_uw_mm).
  if (s.ball_visible) {
    const uw = Array.isArray(s.ball_uw_mm) ? s.ball_uw_mm : [0, 0];
    const dist = Number(s.dist_mm || Math.hypot(uw[0], uw[1]));
    if (grp) {
      grp.setAttribute("visibility", "visible");
      grp.setAttribute("transform", `translate(${(-uw[0]).toFixed(1)}, ${(-uw[1]).toFixed(1)})`);
    }
    const pts = (s.trail_mm || []).map((p) => `${(-p[0]).toFixed(1)},${(-p[1]).toFixed(1)}`).join(" ");
    if (trail) trail.setAttribute("points", pts);
    if (readout) {
      readout.textContent = `u=${uw[0] >= 0 ? "+" : ""}${Number(uw[0]).toFixed(1)} · w=${uw[1] >= 0 ? "+" : ""}${Number(uw[1]).toFixed(1)} · r=${dist.toFixed(1)}mm`;
    }
    if (distPill) distPill.textContent = `dist ${dist.toFixed(1)} mm`;
  } else {
    if (grp) grp.setAttribute("visibility", "hidden");
    if (trail) trail.setAttribute("points", "");
    if (readout) {
      readout.textContent = s.blade_visible ? "红胶皮已识别 · 拍面无球" : "视觉未检测到红胶皮";
    }
    if (distPill) distPill.textContent = s.blade_visible ? "NO BALL" : "NO BLADE";
  }
}

function renderMotorDashboard(s, isStandby) {
  const kv = document.getElementById("kpiVolt");
  const kt = document.getElementById("kpiTemp");
  const kl = document.getElementById("kpiLoad");
  const kd = document.getElementById("kpiDuty");
  const gb = document.getElementById("gripLockBadge");
  const fp = document.getElementById("fkLevelPill");
  const jList = document.getElementById("jointList");
  const fTag = document.getElementById("fkFrameTag");
  const fXyz = document.getElementById("fkXyz");
  const fAng = document.getElementById("fkAngles");
  const alertPill = document.getElementById("motorAlertPill");

  if (isStandby) {
    kv.textContent = "-- V";
    kv.className = "kpi-val";
    kt.textContent = "-- °C";
    kt.className = "kpi-val";
    kl.textContent = "-- %";
    kl.className = "kpi-val";
    kd.textContent = "00:00";
    kd.className = "kpi-val";
    gb.textContent = "F6 待机";
    gb.className = "mini-pill";
    fp.textContent = "未连接";
    fp.className = "mini-pill";
    fTag.textContent = "待机未连接";
    fTag.className = "fk-tag";
    fXyz.textContent = "XYZ: --";
    fAng.textContent = "Pitch -- · Roll --";
    if (alertPill) alertPill.style.display = "none";
    jList.innerHTML = JOINT_SHORT.map(
      (n) => `<div class="joint-row"><span class="joint-name">${n}</span><span style="text-align:right">--</span><span class="motor-tq-pill">OFF</span><div class="load-track"><div class="load-fill" style="width:0%"></div></div><span style="text-align:right;color:var(--ink-muted)">0%</span><span style="text-align:right;color:var(--ink-muted)">--°C</span></div>`
    ).join("");
    const btnRel0 = document.getElementById("btnForceReleaseTorque");
    if (btnRel0) btnRel0.style.display = "none";
    return;
  }

  const vCls = s.min_voltage_v <= 4.4 ? "c-bad" : s.min_voltage_v < 4.75 ? "c-warn" : "c-ok";
  const tCls = s.max_temp_c >= 55 ? "c-bad" : s.max_temp_c >= 52 ? "c-warn" : "c-ok";
  const elbowLoad = Math.abs((s.load_pct || [0, 0, 0])[2] || 0);
  const lCls = elbowLoad >= 85 ? "c-bad" : elbowLoad >= 60 ? "c-warn" : "";
  const dCls = s.cooldown_warn ? "c-warn" : "";

  kv.textContent = `${Number(s.min_voltage_v || 0).toFixed(2)} V`;
  kv.className = "kpi-val " + vCls;
  kt.textContent = `${Number(s.max_temp_c || 0).toFixed(1)} °C`;
  kt.className = "kpi-val " + tCls;
  kl.textContent = `${elbowLoad.toFixed(1)} %`;
  kl.className = "kpi-val " + lCls;
  kd.textContent = fmtMMSS(s.torque_duty_s || 0);
  kd.className = "kpi-val " + dCls;

  gb.textContent = s.gripper_locked ? "F6 锁定" : "F6 自由";
  gb.className = "mini-pill " + (s.gripper_locked ? "ok" : "");

  if (s.fk_frame === "blade" && s.blade_fk) {
    const fk = s.blade_fk;
    const tilt = Number(fk.total_tilt_deg || 0);
    fTag.textContent = "已持拍 · 拍面";
    fTag.className = "fk-tag blade";
    fXyz.textContent = `XYZ (${fk.x_mm}, ${fk.y_mm}, ${fk.z_mm})mm`;
    fAng.textContent = `P ${fk.pitch_deg >= 0 ? "+" : ""}${fk.pitch_deg}° · R ${fk.roll_deg >= 0 ? "+" : ""}${fk.roll_deg}°`;
    fp.textContent = tilt <= 5.0 ? `✓ 水平 ${tilt.toFixed(1)}°` : `倾角 ${tilt.toFixed(1)}°`;
    fp.className = "mini-pill " + (tilt <= 5.0 ? "ok" : "warn");
  } else {
    const gf = s.gripper_fk || { x_mm: 0, y_mm: 0, z_mm: 0, pitch_deg: 0, roll_deg: 0 };
    fTag.textContent = "未持拍 · 夹爪";
    fTag.className = "fk-tag";
    fXyz.textContent = `XYZ (${gf.x_mm}, ${gf.y_mm}, ${gf.z_mm})mm`;
    fAng.textContent = `P ${gf.pitch_deg >= 0 ? "+" : ""}${gf.pitch_deg}° · R ${gf.roll_deg >= 0 ? "+" : ""}${gf.roll_deg}°`;
    fp.textContent = "未持拍";
    fp.className = "mini-pill";
  }

  const alerts = [];
  if (s.hw_health && s.hw_health.hw_fault) alerts.push(s.hw_health.fault_msg || "硬件通信故障");
  if (Array.isArray(s.safety_alerts) && s.safety_alerts.length) alerts.push(s.safety_alerts[0]);
  else if (s.cooldown_warn) alerts.push("已通电 >4 分钟，建议散热");
  if (alertPill) {
    if (alerts.length) {
      alertPill.style.display = "inline-block";
      alertPill.textContent = "⚠️ " + alerts[0];
    } else {
      alertPill.style.display = "none";
    }
  }

  const tqArr = Array.isArray(s.motor_torque_on) ? s.motor_torque_on : [];
  const flgArr = Array.isArray(s.motor_status_flags) ? s.motor_status_flags : [];
  const anyMotorHwOn = tqArr.some(Boolean);
  const anyMotorFault = flgArr.some((f) => Array.isArray(f) && f.length > 0);
  const btnRel = document.getElementById("btnForceReleaseTorque");
  if (btnRel) {
    const showRel = !s.dry_run && (s.backend === "real" || anyMotorHwOn || s.torque_enabled);
    btnRel.style.display = showRel ? "inline-flex" : "none";
    const mismatch = (!s.torque_enabled && anyMotorHwOn) || anyMotorFault;
    btnRel.classList.toggle("urgent", mismatch);
    btnRel.textContent = mismatch ? "⚡ 强制卸力!" : "⚡ 容错卸力";
  }

  const rows = [];
  for (let i = 0; i < 6; i++) {
    const valStr = i < 5 ? `${Number((s.q_deg || [])[i] || 0).toFixed(1)}°` : `${Number(s.grip_pct || 0).toFixed(0)}%`;
    const ld = Math.min(100, Math.abs(Number((s.load_pct || [])[i] || 0)));
    const barCls = ld >= 85 ? "load-fill high" : ld >= 60 ? "load-fill warn" : "load-fill";
    const tp = Number((s.temp_c || [])[i] || 0).toFixed(0);
    const mOn = i < tqArr.length ? !!tqArr[i] : !!s.torque_enabled;
    const mFlags = Array.isArray(flgArr[i]) ? flgArr[i] : [];
    const tqCls = mFlags.length > 0 ? "motor-tq-pill err" : mOn ? "motor-tq-pill on" : "motor-tq-pill";
    const tqTxt = mFlags.length > 0 ? escHtml(String(mFlags[0]).slice(0, 6)) : mOn ? "ON" : "OFF";
    const tqTitle = mFlags.length > 0 ? `ID ${i + 1} 故障位: ${mFlags.join(", ")}` : `ID ${i + 1} 力矩: ${mOn ? "ON" : "OFF"}`;
    rows.push(`<div class="joint-row">
      <span class="joint-name">${JOINT_SHORT[i]}</span>
      <span style="text-align:right">${valStr}</span>
      <span class="${tqCls}" title="${escHtml(tqTitle)}">${tqTxt}</span>
      <div class="load-track"><div class="${barCls}" style="width:${ld.toFixed(0)}%"></div></div>
      <span style="text-align:right;color:var(--ink-secondary)">${ld.toFixed(0)}%</span>
      <span style="text-align:right;color:var(--ink-muted)">${tp}°C</span>
    </div>`);
  }
  jList.innerHTML = rows.join("");
}

function renderPreparePanel(s, isSim) {
  const prepTitle = document.getElementById("prepBackendTitle");
  if (prepTitle) {
    prepTitle.textContent = isSim ? "Prepare Mode (SIM)" : s.dry_run ? "Prepare · 只读体检" : "Prepare Mode (REAL)";
  }
  const mp = document.getElementById("prepModePill");
  if (mp) {
    const cls = s.mode === "TELEOP" ? "badge-teleop" : "badge-hold";
    mp.className = "badge " + cls;
    mp.innerHTML = `<span class="dot"></span>${escHtml(s.mode === "TELEOP" ? "TELEOP" : "REST / HOLD")}`;
  }

  // Retract progress banner
  const ret = s.retract_state || {};
  const retBanner = document.getElementById("retractBanner");
  if (retBanner) {
    retBanner.style.display = ret.active ? "flex" : "none";
    if (ret.active) {
      document.getElementById("retractMsg").textContent = ret.msg || "正在平滑回 REST...";
      const pct = Math.round(Number(ret.progress || 0) * 100);
      document.getElementById("retractPct").textContent = pct + "%";
      document.getElementById("retractFill").style.width = pct + "%";
    }
  }

  // Lock & Lift to Ready Banner
  const lift = s.lift_state || {};
  const liftBanner = document.getElementById("liftBanner");
  if (liftBanner) {
    liftBanner.style.display = lift.active ? "flex" : "none";
    if (lift.active) {
      document.getElementById("liftMsg").textContent = lift.msg || "🔒 正在防刮桌平滑抬升至 Ready 位姿...";
      const lpct = Math.round(Number(lift.progress || 0) * 100);
      document.getElementById("liftPct").textContent = lpct + "%";
      document.getElementById("liftFill").style.width = lpct + "%";
    }
  }

  // E-stop banner
  const estopBanner = document.getElementById("estopBannerPrep");
  if (estopBanner) estopBanner.style.display = s.estop_active ? "flex" : "none";

  // 0. 3-Entry Prepare Method Segmented Bar (Manual | Teleop | VLA[disabled])
  const prepMethod = s.prepare_method || "manual";
  const isManual = prepMethod === "manual";
  const btnManualTab = document.getElementById("btnPrepManual");
  const btnTeleopTab = document.getElementById("btnPrepTeleop");
  const manualStack = document.getElementById("prepManualStack");
  const teleopStack = document.getElementById("prepTeleopStack");
  const busyMove = !!ret.active || !!lift.active;
  if (btnManualTab) {
    btnManualTab.classList.toggle("active", isManual);
    btnManualTab.disabled = busyMove;
  }
  if (btnTeleopTab) {
    btnTeleopTab.classList.toggle("active", !isManual);
    btnTeleopTab.disabled = busyMove;
  }
  if (manualStack) manualStack.style.display = isManual ? "flex" : "none";
  if (teleopStack) teleopStack.style.display = isManual ? "none" : "flex";

  // Update Prepare Mode status pill clearly indicating unpowered Torque OFF vs powered
  const modePill = document.getElementById("prepModePill");
  if (modePill) {
    if (lift.active) {
      modePill.className = "badge badge-armed";
      modePill.innerHTML = '<span class="dot"></span>抬升中';
    } else if (!s.torque_enabled) {
      modePill.className = "badge badge-idle";
      modePill.innerHTML = '<span class="dot"></span>未上电 (OFF)';
    } else {
      modePill.className = "badge badge-hold";
      modePill.innerHTML = `<span class="dot"></span>${s.mode || "HOLD"}`;
    }
  }

  // 1. Universal Pre-Power-On & Prepare Readiness Check Card
  const canPwr = !!s.can_power_on;
  const pwrChecks = Array.isArray(s.power_on_checks) ? s.power_on_checks : [];
  const pwrBlockers = Array.isArray(s.power_on_blockers) ? s.power_on_blockers : [];
  const canPrep = isManual ? !!s.can_lock_and_lift : (!!s.can_prepare && (s.torque_enabled || canPwr));
  const prepBlockers = isManual
    ? (Array.isArray(s.lock_and_lift_blockers) ? s.lock_and_lift_blockers : pwrBlockers)
    : (Array.isArray(s.prepare_blockers) ? s.prepare_blockers : []);
  const card = document.getElementById("prepCheckCard");
  const titleEl = document.getElementById("prepCanProceedLabel");
  const pillEl = document.getElementById("prepCanProceedPill");
  const hintEl = document.getElementById("prepCheckHint");
  const gatePills = document.getElementById("powerOnGatePills");

  card.className = "prep-check-card " + (canPrep ? "ok" : "bad");
  titleEl.textContent = canPrep
    ? (s.torque_enabled ? "✓ 已安全上电 · 可以继续" : "✓ 上电前体检全部通过")
    : "✕ 上电前检测未通过（禁止上电）";
  pillEl.textContent = canPrep ? "PASS" : "禁上电";
  pillEl.className = "mini-pill " + (canPrep ? "ok" : "bad");

  if (gatePills && pwrChecks.length > 0) {
    gatePills.innerHTML = pwrChecks
      .map(
        (c) =>
          `<span class="mini-pill ${c.ok ? "ok" : "bad"}" title="${c.detail || ""}">${c.ok ? "✓" : "✕"} ${c.label}</span>`
      )
      .join("");
  }

  const grasped = !!s.paddle_grasped || (isSim && !!s.sim_paddle_grasped);
  if (isManual) {
    if (lift.active) {
      hintEl.textContent = lift.msg || "正在平滑抬升至 Ready 位姿，请保持机械臂前方无障碍...";
    } else if (!canPrep) {
      hintEl.textContent = prepBlockers[0] || "上电前安全检测未通过，请排查红项后再上电";
    } else {
      hintEl.textContent = "✨ 上电体检全通过！确认球拍已稳固装入夹爪后，点击「Lock & Lift to Ready」自动抬平。";
    }
  } else if (!canPrep) {
    hintEl.textContent = prepBlockers[0] || "硬件/供电/主臂条件未满足";
  } else if (!s.prepare_started) {
    hintEl.textContent = "上电体检通过！点击下方「Start Teleop」上电并遥操抓拍摆姿。";
  } else if (s.can_complete_prepare) {
    hintEl.textContent = "✨ 已持拍且红胶皮入镜，摆好姿态后点击「Prepare Complete」即可进入 RL Mode！";
  } else {
    hintEl.textContent = "正在遥操 Prepare 中：请抓起球拍并抬至红胶皮入镜。";
  }

  // Manual Lock & Lift Button
  const btnLift = document.getElementById("btnLockLiftReady");
  const manualHint = document.getElementById("prepManualHint");
  if (btnLift) {
    btnLift.disabled = !s.can_lock_and_lift || !!lift.active;
    btnLift.title = s.can_lock_and_lift ? "零跳变上电锁稳并平滑抬升至水平 Ready 位姿" : prepBlockers.join("；");
  }
  if (manualHint) {
    manualHint.textContent = lift.active
      ? "正在防刮桌慢速抬平（≤24°/s），随时可按底部「紧急停止」中止。"
      : s.can_lock_and_lift
      ? "点击后先零跳变上电锁稳，再自动防刮桌慢速抬升至水平 Ready 位姿并进入 RL Mode。"
      : (prepBlockers[0] || "必须全部通过上电前安全检测才能上电抬平。");
  }

  // Non-blocking Prepare posture advisory (blade tilt > 5 deg or gravity-bearing joint margin < 8 deg)
  const prepWarn = document.getElementById("prepPostureWarn");
  if (prepWarn) {
    const pWarns = Array.isArray(s.posture_warnings) ? s.posture_warnings : [];
    const tiltNow = s.blade_fk ? Number(s.blade_fk.total_tilt_deg || 0) : 0;
    if (grasped && pWarns.length > 0) {
      prepWarn.style.display = "block";
      const autoHint =
        tiltNow > 5.0 && tiltNow <= 25.0
          ? "（5°–25° 倾角在点 Prepare Complete 时将仅动腕部自动调平；若肩肘限位余量不足请先微调抬高）"
          : "（不阻塞进入 RL；倾角 >25° 或关节近限位建议先微调）";
      prepWarn.textContent = "⚠️ 姿态提示：" + pWarns.join("；") + autoHint;
    } else {
      prepWarn.style.display = "none";
    }
  }

  // 2. Primary 2-Button Prepare Actions: Start Teleop -> Prepare Complete
  const btnTeleop = document.getElementById("btnStartTeleop");
  const btnTeleopLbl = document.getElementById("btnStartTeleopLbl");
  const btnComplete = document.getElementById("btnPrepareComplete");
  const compHint = document.getElementById("prepCompleteHint");

  const inTeleop = s.mode === "TELEOP";
  btnTeleop.disabled = !s.can_teleop || inTeleop;
  btnTeleop.classList.toggle("is-running", inTeleop);
  if (btnTeleopLbl) {
    btnTeleopLbl.textContent = inTeleop ? "Teleop 进行中..." : "Start Teleop";
  }

  const canComp = !!s.can_complete_prepare;
  const compBlockers = Array.isArray(s.complete_prepare_blockers) ? s.complete_prepare_blockers : [];
  btnComplete.disabled = !canComp;
  btnComplete.title = canComp ? "锁定当前姿态并进入 RL Mode" : compBlockers.join("；");
  if (compHint) {
    compHint.textContent = canComp
      ? "点击「Prepare Complete」将自动平滑调平拍面（≤5°）并锁定进入 RL Mode。"
      : compBlockers[0] || "请先点击 Start Teleop 完成持拍与摆姿。";
  }

  // 3. SIM-Only Grasp Hint & Collapsible Virtual Sliders Drawer
  const gbSim = document.getElementById("simGraspBar");
  const virtDrawer = document.getElementById("simVirtDrawer");
  if (isSim) {
    const gs = s.sim_grasp_state || {};
    gbSim.style.display = "block";
    let gCls = "";
    if (gs.status === "grasped" || s.sim_paddle_grasped) gCls = " grasped";
    else if (gs.status === "reversed" || gs.status === "crooked") gCls = " bad";
    gbSim.className = "grasp-strip" + gCls;
    document.getElementById("simGraspHint").textContent = gs.hint_zh || s.sim_grasp_hint || "";

    virtDrawer.style.display = "block";
    if (!simVirtDrawerAutoOpened) {
      simVirtDrawerAutoOpened = true;
      virtDrawer.open = !s.phys_leader_connected;
    }
    const isPhys = s.leader_source === "physical";
    document.getElementById("btnSrcPhys").classList.toggle("active", isPhys);
    document.getElementById("btnSrcVirt").classList.toggle("active", !isPhys);
    document.getElementById("btnSimQuickReady").disabled = !!s.estop_active || !!ret.active;

    initSimSliders(s.q_deg, s.grip_pct);
    if (Array.isArray(s.leader_deg)) {
      for (let i = 0; i < 5; i++) {
        const sl = document.getElementById("sl_" + i);
        if (sl && document.activeElement !== sl) {
          sl.value = Number(s.leader_deg[i]).toFixed(1);
          document.getElementById("slv_" + i).textContent = Number(s.leader_deg[i]).toFixed(1) + "°";
        }
      }
    }
    const slg = document.getElementById("sl_grip");
    if (slg && document.activeElement !== slg) {
      slg.value = Number(s.grip_pct || 0).toFixed(0);
      document.getElementById("slv_grip").textContent = Number(s.grip_pct || 0).toFixed(0) + "%";
    }
  } else {
    gbSim.style.display = "none";
    virtDrawer.style.display = "none";
  }
}

function renderRlPanel(s, isSim) {
  const estopBanner = document.getElementById("estopBannerRl");
  if (estopBanner) estopBanner.style.display = s.estop_active ? "flex" : "none";

  const sub = s.rl_substate || (s.rl_policy_enabled ? "armed" : "paused");
  const pill = document.getElementById("rlSubstatePill");
  const hero = document.getElementById("rlHeroCard");
  const timer = document.getElementById("rlTimerBig");
  const passBadge = document.getElementById("rlPassBadge");
  const desc = document.getElementById("rlStateDesc");
  const tiltWarn = document.getElementById("rlTiltWarn");
  const barWrap = document.getElementById("rlBarWrap");
  const barLbl = document.getElementById("rlBarLabel");
  const barVal = document.getElementById("rlBarVal");
  const barFill = document.getElementById("rlBarFill");
  const simDock = document.getElementById("simRlBallDock");
  const realNote = document.getElementById("realRlNotice");
  const dockBallEl = document.getElementById("dockBall3d");
  const btnStart = document.getElementById("btnStartRlMode");
  const btnCancel = document.getElementById("btnCancelRlMode");

  // Dual RL Task Mode (Balance vs Juggling)
  const taskMode = s.rl_task_mode || "balance";
  const isJuggle = taskMode === "juggle";
  const jStatus = s.juggle_status || {};
  const rlRunning = s.mode === "RL_ACTIVE" || s.mode === "RL_ARMED";
  const btnTaskBal = document.getElementById("btnRlTaskBalance");
  const btnTaskJug = document.getElementById("btnRlTaskJuggle");
  const jugBox = document.getElementById("rlJuggleBox");
  const btnRhyS = document.getElementById("btnRhySteady");
  const btnRhyC = document.getElementById("btnRhyCont");
  const chkTape = document.getElementById("chkJuggleTape");
  const jugPhasePill = document.getElementById("rlJugglePhasePill");
  const jugWarn = document.getElementById("rlJuggleWarn");
  if (btnTaskBal) {
    btnTaskBal.classList.toggle("active", !isJuggle);
    btnTaskBal.disabled = rlRunning;
  }
  if (btnTaskJug) {
    btnTaskJug.classList.toggle("active", isJuggle);
    btnTaskJug.disabled = rlRunning;
  }
  if (jugBox) jugBox.style.display = isJuggle ? "flex" : "none";
  if (btnRhyS) btnRhyS.classList.toggle("active", (s.juggle_rhythm || "steady_pop") === "steady_pop");
  if (btnRhyC) btnRhyC.classList.toggle("active", s.juggle_rhythm === "rhythm_juggle");
  if (chkTape) chkTape.checked = !!s.juggle_tape_confirmed;
  if (jugPhasePill) {
    jugPhasePill.textContent = jStatus.phase_zh || "先平衡定中";
    jugPhasePill.className = "mini-pill " + (jStatus.phase === "juggle_tap" || jStatus.phase === "blind_flight" ? "ok" : "");
  }
  if (jugWarn) {
    const jb = Array.isArray(s.juggle_blockers) ? s.juggle_blockers : [];
    if (isJuggle && jb.length > 0 && !rlRunning) {
      jugWarn.style.display = "block";
      jugWarn.textContent = "⚠️ " + jb.join("；");
    } else {
      jugWarn.style.display = "none";
    }
  }

  // v0.7.0: Balance & Juggle Multi-Policy Selectors + Sensor Fusion Mode
  const syncSelectOptions = (selEl, items, activeKey) => {
    if (!selEl || !Array.isArray(items)) return;
    const sig = items.map((x) => `${x.key}|${x.label}`).join(";");
    if (selEl.dataset.sig !== sig) {
      selEl.dataset.sig = sig;
      selEl.innerHTML = items.length
        ? items.map((x) => `<option value="${escHtml(x.key)}">${escHtml(x.label)}</option>`).join("")
        : '<option value="">无可用权重</option>';
    }
    if (activeKey && document.activeElement !== selEl && selEl.value !== activeKey) {
      selEl.value = activeKey;
    }
    selEl.disabled = rlRunning || items.length === 0;
  };
  const balBar = document.getElementById("rlBalancePolicyBar");
  if (balBar) balBar.style.display = isJuggle ? "none" : "flex";
  syncSelectOptions(document.getElementById("selBalancePolicy"), s.balance_policies || [], s.active_balance_policy || "");
  syncSelectOptions(document.getElementById("selJugglePolicy"), s.juggle_policies || [], s.active_juggle_policy || "");

  const sm = s.juggle_sensor_mode || "wrist_only";
  const btnSW = document.getElementById("btnSensorWrist");
  const btnSD = document.getElementById("btnSensorDual");
  if (btnSW) {
    btnSW.classList.toggle("active", sm === "wrist_only");
    btnSW.disabled = rlRunning;
  }
  if (btnSD) {
    btnSD.classList.toggle("active", sm === "wrist_top_fusion");
    btnSD.disabled = rlRunning;
  }
  const topPill = document.getElementById("topFusionPill");
  const tv = s.top_vision || {};
  if (topPill) {
    if (!s.top_cam_available) {
      topPill.textContent = "顶摄未连";
      topPill.className = "mini-pill";
    } else if (tv.ball_found) {
      topPill.textContent = `顶摄 h≈${Number(tv.est_height_cm || 0).toFixed(0)}cm`;
      topPill.className = "mini-pill ok";
    } else if (tv.calibrated) {
      topPill.textContent = "顶摄已对齐";
      topPill.className = "mini-pill ok";
    } else {
      topPill.textContent = "顶摄在线";
      topPill.className = "mini-pill";
    }
  }

  // v0.7.0: 5-DoF Level Trim, Bench Level Zero & Vision Center Zero Bar
  const trimBox = document.getElementById("rlLevelTrimBox");
  if (trimBox) {
    const showTrim = !!s.can_level_trim;
    trimBox.style.display = showTrim ? "block" : "none";
    const calPill = document.getElementById("benchCalibPill");
    if (calPill) {
      if (s.bench_calib_loaded) {
        const gp = s.bench_calib && s.bench_calib.grasp_pitch_in_jaws_deg != null
          ? ` ${Number(s.bench_calib.grasp_pitch_in_jaws_deg).toFixed(1)}°`
          : "";
        calPill.textContent = `✓ 已标定${gp}`;
        calPill.className = "mini-pill ok";
      } else {
        calPill.textContent = "未标定";
        calPill.className = "mini-pill";
      }
    }
    const vz = Array.isArray(s.vision_zero_offset_mm) ? s.vision_zero_offset_mm : [0, 0];
    const vzEl = document.getElementById("visZeroReadout");
    if (vzEl) {
      vzEl.textContent = `(${Number(vz[0] || 0).toFixed(1)}, ${Number(vz[1] || 0).toFixed(1)})mm`;
    }
  }

  if (isJuggle) {
    const taps = Number(jStatus.tap_count || 0);
    const apex = Number(jStatus.last_est_apex_cm || 0);
    timer.textContent = `${taps} 拍 · ${Number(s.balance_s || 0).toFixed(1)} s`;
    timer.className = "rl-timer" + (taps >= 3 ? " pass" : "");
    passBadge.textContent = apex > 0 ? `估高 ~${apex.toFixed(0)} cm` : "先稳后拍 5–15cm";
    passBadge.className = "mini-pill " + (taps >= 3 ? "ok" : "");
  } else {
    timer.textContent = `${Number(s.balance_s || 0).toFixed(1)} s` + (s.passed_10s_live ? " ★" : "");
    timer.className = "rl-timer" + (s.passed_10s_live ? " pass" : "");
    passBadge.textContent = s.passed_10s_live ? "✓ 10s PASS" : "目标 ≥10.0 s";
    passBadge.className = "mini-pill " + (s.passed_10s_live ? "ok" : "");
  }

  if (simDock) simDock.style.display = isSim ? "flex" : "none";
  if (realNote) realNote.style.display = isSim ? "none" : "block";
  if (dockBallEl) dockBallEl.classList.toggle("on-paddle", !!s.sim_has_ball);

  // Strictly 2 RL Mode buttons driven directly by backend capabilities
  if (btnStart) btnStart.disabled = !s.can_start_rl_mode;
  if (btnCancel) btnCancel.disabled = !s.can_cancel_rl_mode;

  // Non-blocking advisory if Prepare pose tilt > 5 deg or joint margin < 8 deg
  if (tiltWarn) {
    const pWarns = Array.isArray(s.posture_warnings) ? s.posture_warnings : [];
    const tilt = s.blade_fk ? Number(s.blade_fk.total_tilt_deg || 0) : 0;
    if (sub === "paused" && pWarns.length > 0) {
      tiltWarn.style.display = "block";
      tiltWarn.textContent = `提示：${pWarns.join("；")}（如需重摆可点底部「停止并结束」）。`;
    } else if (sub === "paused" && tilt > 5.0) {
      tiltWarn.style.display = "block";
      tiltWarn.textContent = `提示：当前 Prepare 拍面倾角 ${tilt.toFixed(1)}°（偏斜时白球易滑落，如需重摆可点底部「停止并结束」）。`;
    } else {
      tiltWarn.style.display = "none";
    }
  }

  const subMeta = {
    leveling_prepare: { cls: "badge-armed", txt: "腕部自动调平中" },
    paused: { cls: "badge-hold", txt: "定住不动" },
    sag_cal: { cls: "badge-armed", txt: "重力校准" },
    armed: { cls: "badge-armed", txt: "待球就绪" },
    active: { cls: "badge-active", txt: "RL 平衡中" },
    returning_prepare: { cls: "badge-hold", txt: "恢复 Prepare 姿态" },
    safety_locked: { cls: "badge-real", txt: "安全定住" },
  }[sub] || { cls: "badge-hold", txt: s.mode };

  pill.className = "badge " + (s.estop_active ? "badge-real" : subMeta.cls);
  pill.innerHTML = `<span class="dot"></span>${s.estop_active ? "E-STOP 定住" : subMeta.txt}`;
  hero.className = "rl-hero" + (sub === "active" ? " active" : sub === "returning_prepare" || sub === "leveling_prepare" ? " cooldown" : "");
  if (simDock) simDock.classList.toggle("pulse-ready", sub === "armed" && !s.estop_active);

  if (s.estop_active) {
    desc.textContent = "🛑 急停已激活：机械臂原地定住，请选择「恢复运行」或「断开并卸力」。";
    barWrap.style.display = "none";
  } else if (sub === "leveling_prepare") {
    const pct = Math.round(Number(s.auto_level_progress || 0) * 100);
    desc.textContent = "正在仅动腕部平滑调平拍面（≤20°/s），到位后自动定住（可随时急停中止）...";
    barWrap.style.display = "flex";
    barLbl.textContent = "腕部平滑调平";
    barVal.textContent = pct + "%";
    barFill.className = "prog-fill blue";
    barFill.style.width = pct + "%";
  } else if (sub === "paused") {
    desc.textContent = "机械臂已定住不动（HOLD）。点击「Start RL Mode」启动策略：有球即动，无球恢复 Prepare 姿态。";
    barWrap.style.display = "none";
  } else if (sub === "sag_cal") {
    const pct = Math.round(Number(s.sag_cal_progress || 0) * 100);
    desc.textContent = "正在执行静态重力校准（请勿碰拍面）...";
    barWrap.style.display = "flex";
    barLbl.textContent = "重力校准";
    barVal.textContent = pct + "%";
    barFill.className = "prog-fill blue";
    barFill.style.width = pct + "%";
  } else if (sub === "armed") {
    const c = Number(s.arm_consec_count || 0);
    const tgt = Math.max(1, Number(s.arm_consec_target || 5));
    desc.textContent = isSim
      ? "✨ 策略已就绪！拖白球到左侧 3D 拍面即动，无球自动回 Prepare 姿态"
      : "✨ 策略已就绪！轻放实体白球到拍面即动，无球自动回 Prepare 姿态";
    barWrap.style.display = "flex";
    barLbl.textContent = "视觉连续识别入拍";
    barVal.textContent = `${c}/${tgt} 帧`;
    barFill.className = "prog-fill emerald";
    barFill.style.width = `${Math.round((c / tgt) * 100)}%`;
  } else if (sub === "active") {
    const lc = Number(s.lost_consec_count || 0);
    const lt = Math.max(1, Number(s.lost_drop_target || 5));
    desc.textContent = `⚡ 30 Hz RL 平衡中 · 视觉球距 ${Number(s.dist_mm || 0).toFixed(1)} mm`;
    barWrap.style.display = "flex";
    barLbl.textContent = "视觉追踪中（球离拍自动回 Prepare 姿态）";
    barVal.textContent = lc > 0 ? `丢帧 ${lc}/${lt}` : "锁定中";
    barFill.className = "prog-fill " + (lc > 0 ? "amber" : "emerald");
    barFill.style.width = `${Math.max(10, Math.round(((lt - lc) / lt) * 100))}%`;
  } else if (sub === "returning_prepare") {
    const pct = Math.round(Number(s.rl_rearm_progress || 0) * 100);
    desc.textContent = "↺ 拍面无球：正在平滑恢复至 Prepare 姿态并重新待球...";
    barWrap.style.display = "flex";
    barLbl.textContent = "恢复 Prepare 姿态";
    barVal.textContent = pct > 0 ? pct + "%" : "回位中";
    barFill.className = "prog-fill amber";
    barFill.style.width = `${Math.max(15, pct)}%`;
  } else {
    desc.textContent = "⚠️ 触发温控/电压/视觉保护已安全定住，排查后可重新点「Start RL Mode」。";
    barWrap.style.display = "none";
  }

  // Sync mapper & auto-10s controls inside the ? Help modal
  const segC = document.getElementById("segCnnV3");
  const segP = document.getElementById("segPoly2");
  const segM = document.getElementById("segMlp");
  const chk10 = document.getElementById("chkAuto10");
  if (segC) {
    segC.classList.toggle("active", s.mapper_type === "cnn_v3");
    segC.disabled = s.cnn_v3_available === false;
    segC.title = s.cnn_v3_available === false ? "未发现 vision_net_v3.pt" : "VisionNet V3 抗杂乱背景与边缘视觉模型";
  }
  if (segP) segP.classList.toggle("active", s.mapper_type === "poly2");
  if (segM) segM.classList.toggle("active", s.mapper_type === "mlp");
  if (chk10) chk10.checked = !!s.auto_stop_at_10s;
}

export function renderState(s, { onEstopActivated } = {}) {
  const connected = !!s.connected;
  const isStandby = !connected || s.backend === "standby";
  const isSim = connected && s.backend === "sim";
  const stage = isStandby ? "select_mode" : s.workflow_stage || "prepare";

  // 1. Minimal Topbar status pill, version pill & Hz
  const topPill = document.getElementById("topStatusPill");
  const topHz = document.getElementById("topHzPill");
  const topVer = document.getElementById("topVersionPill");
  if (topVer && s.app_version) topVer.textContent = `v${s.app_version}`;
  if (topHz) topHz.textContent = `${Number(s.loop_hz || 0).toFixed(1)} Hz`;
  if (topPill) {
    if (isStandby) {
      topPill.className = "badge badge-idle";
      topPill.innerHTML = '<span class="dot"></span>SELECT MODE';
    } else if (s.estop_active) {
      topPill.className = "badge badge-real";
      topPill.innerHTML = '<span class="dot"></span>E-STOP 定住';
    } else if (stage === "rl") {
      topPill.className = "badge " + (s.mode === "RL_ACTIVE" ? "badge-active" : s.rl_policy_enabled ? "badge-armed" : "badge-hold");
      topPill.innerHTML = `<span class="dot"></span>${isSim ? "SIM" : "REAL"} · RL (${escHtml(s.mode)})`;
    } else {
      topPill.className = "badge " + (isSim ? "badge-sim" : s.dry_run ? "badge-dry" : "badge-real");
      topPill.innerHTML = `<span class="dot"></span>${isSim ? "SIM" : s.dry_run ? "REAL DRY" : "REAL"} · PREPARE`;
    }
  }

  // 2. Left Viewports overlays
  const mjBadge = document.getElementById("mujocoModeBadge");
  const mjHint = document.getElementById("mujocoHintPill");
  const wBadge = document.getElementById("wristCamBadge");
  const wEvt = document.getElementById("wristEventPill");
  document.querySelectorAll("#camPresetBar button").forEach((b) => {
    b.disabled = isStandby;
  });
  const bgWrap = document.getElementById("simBgWrap");
  const bgSel = document.getElementById("simBgSelect");
  const bgReroll = document.getElementById("btnSimBgReroll");
  if (bgWrap) bgWrap.style.display = isSim ? "inline-flex" : "none";
  if (bgSel && isSim && s.sim_background && document.activeElement !== bgSel) {
    if (bgSel.value !== s.sim_background) bgSel.value = s.sim_background;
  }
  if (bgReroll) bgReroll.style.display = isSim && s.sim_background === "random_dr" ? "inline-flex" : "none";
  const btnVD = document.getElementById("btnToggleVisionDiag");
  if (btnVD) btnVD.disabled = isStandby;
  const btnTopPip = document.getElementById("btnToggleTopPip");
  const topCamPip = document.getElementById("topCamPip");
  const topPipStatus = document.getElementById("topPipStatus");
  if (btnTopPip) {
    btnTopPip.disabled = isStandby || !s.top_cam_available;
    if (isStandby && topCamPip) {
      topCamPip.style.display = "none";
      btnTopPip.classList.remove("active");
    }
  }
  if (topPipStatus) {
    const tv2 = s.top_vision || {};
    if (!s.top_cam_available) topPipStatus.textContent = "OFF";
    else if (tv2.ball_found) topPipStatus.textContent = `BALL h≈${Number(tv2.est_height_cm || 0).toFixed(0)}cm`;
    else if (tv2.blade_found) topPipStatus.textContent = tv2.calibrated ? "CAL OK" : "BLADE";
    else topPipStatus.textContent = "LIVE";
  }

  if (isStandby) {
    if (mjBadge) mjBadge.textContent = "STANDBY · 示意图";
    if (mjHint) mjHint.textContent = "工作室 3D 示意图 · 请在右侧选择 SIM 或 REAL 模式";
    if (wBadge) wBadge.textContent = "WRIST CAM";
    if (wEvt) wEvt.textContent = "腕部视觉识别示意图 · 连接后切换实时画面";
  } else if (isSim) {
    if (mjBadge) mjBadge.textContent = s.sim_paddle_grasped ? "SIM · 已持拍" : "SIM · 桌面待抓";
    if (mjHint) {
      mjHint.textContent =
        stage === "rl"
          ? "拖白球放拍 · 左键旋转 · 右键平移 · 滚轮缩放 · 双击复位"
          : "左键旋转 · 右键平移 · 滚轮缩放 · 双击重置视角";
    }
    if (wBadge) wBadge.textContent = "SIM WRIST";
    if (wEvt) wEvt.textContent = s.event_msg || "";
  } else {
    if (mjBadge) mjBadge.textContent = "REAL · 3D 数字孪生";
    if (mjHint) mjHint.textContent = "真机实时镜像 · 左键旋转 · 右键平移 · 滚轮缩放";
    if (wBadge) wBadge.textContent = "REAL WRIST";
    if (wEvt) wEvt.textContent = s.event_msg || "";
  }

  // 3. Left Bottom Row: Vision-Only Radar + 5V Motor Dashboard
  renderVisionOnlyRadar(s, isStandby);
  renderMotorDashboard(s, isStandby);
  if (!isStandby) renderVisionDiagnostics(s);

  // 4. Right Sidebar Top: 3-Step Workflow Rail
  renderWorkflowRail(stage);

  // 5. Right Sidebar Middle: STRICT Stage-Exclusive Panels!
  const pSelect = document.getElementById("panelSelectMode");
  const pPrep = document.getElementById("panelPrepareMode");
  const pRl = document.getElementById("panelRlMode");
  if (pSelect) pSelect.style.display = stage === "select_mode" ? "flex" : "none";
  if (pPrep) pPrep.style.display = stage === "prepare" ? "flex" : "none";
  if (pRl) pRl.style.display = stage === "rl" ? "flex" : "none";

  if (stage === "select_mode") {
    syncSessionGateUI(s);
  } else if (stage === "prepare") {
    renderPreparePanel(s, isSim);
  } else if (stage === "rl") {
    renderRlPanel(s, isSim);
  }

  // 6. Right Sidebar Bottom (ALWAYS visible in every mode): E-Stop + Stop & Finish
  const btnEstop = document.getElementById("btnEstopFooter");
  const btnStopEnd = document.getElementById("btnStopEndFooter");
  if (btnEstop) btnEstop.disabled = isStandby;
  if (btnStopEnd) btnStopEnd.disabled = isStandby;

  if (s.estop_active && !prevEstopActive && typeof onEstopActivated === "function") {
    onEstopActivated(s);
  }
  prevEstopActive = !!s.estop_active;
}
