/** Stage 1 (Select Mode): Clean SIM/REAL picker, read-only preflight checklist, and Connect action. */
import { escHtml, reconnectStreams, showAlert, showToast } from "./api.js";

let selectedTarget = null; // "sim" | "real" | null
let preflightInFlight = false;
let lastPreflight = null;
let hwCfgLoaded = false;

export function resetPreflightSelection() {
  selectedTarget = null;
  lastPreflight = null;
  const idleHint = document.getElementById("sysCheckIdleHint");
  const checkPanel = document.getElementById("sysCheckPanel");
  const btnSim = document.getElementById("btnPickSim");
  const btnReal = document.getElementById("btnPickReal");
  if (idleHint) idleHint.style.display = "block";
  if (checkPanel) checkPanel.style.display = "none";
  if (btnSim) btnSim.className = "mode-pick-card";
  if (btnReal) btnReal.className = "mode-pick-card";
}

export function syncSessionGateUI(s) {
  const connected = !!s.connected;
  const btnPickSim = document.getElementById("btnPickSim");
  const btnPickReal = document.getElementById("btnPickReal");
  const connBadge = document.getElementById("connStatusBadge");
  const idleHint = document.getElementById("sysCheckIdleHint");
  const checkPanel = document.getElementById("sysCheckPanel");

  if (!connected) {
    if (btnPickSim) {
      btnPickSim.disabled = preflightInFlight;
      btnPickSim.className = "mode-pick-card" + (selectedTarget === "sim" ? " selected-sim" : "");
    }
    if (btnPickReal) {
      btnPickReal.disabled = preflightInFlight;
      btnPickReal.className = "mode-pick-card" + (selectedTarget === "real" ? " selected-real" : "");
    }
    if (connBadge) {
      connBadge.className = "badge badge-idle";
      connBadge.innerHTML = '<span class="dot"></span>STANDBY';
    }
    if (!selectedTarget) {
      if (idleHint) idleHint.style.display = "block";
      if (checkPanel) checkPanel.style.display = "none";
    } else {
      if (idleHint) idleHint.style.display = "none";
      if (checkPanel) checkPanel.style.display = "flex";
    }
  }
}

export function initPreflightUI({ getLastState, onSessionChanged }) {
  const readConfig = () => ({
    follower_port: document.getElementById("cfgFollowerPort").value.trim(),
    leader_port: document.getElementById("cfgLeaderPort").value.trim(),
    follower_calibration_dir: document.getElementById("cfgFollowerCal").value.trim(),
    leader_calibration_dir: document.getElementById("cfgLeaderCal").value.trim(),
    cameras_json: document.getElementById("cfgCamerasJson").value.trim(),
  });

  const fillConfig = (cfg, ports) => {
    if (cfg) {
      if (!hwCfgLoaded || !document.getElementById("cfgFollowerPort").value)
        document.getElementById("cfgFollowerPort").value = cfg.follower_port || "";
      if (!hwCfgLoaded || !document.getElementById("cfgLeaderPort").value)
        document.getElementById("cfgLeaderPort").value = cfg.leader_port || "";
      if (!hwCfgLoaded || !document.getElementById("cfgFollowerCal").value)
        document.getElementById("cfgFollowerCal").value = cfg.follower_calibration_dir || "";
      if (!hwCfgLoaded || !document.getElementById("cfgLeaderCal").value)
        document.getElementById("cfgLeaderCal").value = cfg.leader_calibration_dir || "";
      if (!hwCfgLoaded || !document.getElementById("cfgCamerasJson").value)
        document.getElementById("cfgCamerasJson").value = cfg.cameras_json || "";
      hwCfgLoaded = true;
    }
    if (Array.isArray(ports)) {
      document.getElementById("serialPortList").innerHTML = ports
        .map((p) => `<option value="${escHtml(p.path)}">${escHtml(p.label)}</option>`)
        .join("");
    }
  };

  const renderReport = (pf) => {
    lastPreflight = pf;
    const tgt = pf.target || selectedTarget || "sim";
    const pass = !!(pf.can_connect ?? pf.can_enter_sim ?? pf.can_enter_real);

    const badge = document.getElementById("pfVerdictBadge");
    badge.className = "badge " + (pass ? "badge-active" : "badge-real");
    badge.innerHTML = pass ? '<span class="dot"></span>PASS' : '<span class="dot"></span>未通过';

    const sum = document.getElementById("pfSummary");
    sum.className = "pf-summary " + (pass ? "pass" : "fail");
    sum.textContent = (pf.summary || "") + (pf.checked_at ? ` (${pf.checked_at})` : "");

    if (tgt === "real") {
      fillConfig(pf.resolved_config, pf.discovered_ports);
    }

    document.getElementById("pfList").innerHTML = (pf.items || [])
      .map((it) => {
        const isOk = !!it.ok;
        const isReq = !!it.required;
        const rowCls = isOk ? "ok" : isReq ? "fail" : "";
        const iconCls = isOk ? "ok" : isReq ? "fail" : "opt";
        const iconTxt = isOk ? "✓" : isReq ? "✕" : "!";
        const tagTxt = isReq ? "必检" : "可选";
        return `<div class="pf-item ${rowCls}">
          <div class="pf-icon ${iconCls}">${iconTxt}</div>
          <div class="pf-body">
            <div class="pf-row-top">
              <span>${escHtml(it.label)}</span>
              <span class="pf-tag">${tagTxt}</span>
            </div>
            <div class="pf-val">${escHtml(it.current_value || "")}</div>
            ${!isOk && it.fix_hint_zh ? `<div class="pf-hint">${escHtml(it.fix_hint_zh)}</div>` : ""}
          </div>
        </div>`;
      })
      .join("");

    const btnPri = document.getElementById("btnConnectPrimary");
    const btnDry = document.getElementById("btnConnectDryRun");
    btnPri.disabled = !pass;
    if (tgt === "sim") {
      btnPri.textContent = pass ? "▶ 检测通过 · 进入 SIM Prepare" : "必检未通过 · 不可连接";
      btnDry.style.display = "none";
      btnDry.disabled = true;
    } else {
      const canDry = !!(pf.can_enter_dry_run ?? pass);
      btnPri.textContent = pass ? "✅ 连接真机 · 进入 Prepare" : "必检未通过 · 不可连接";
      btnDry.style.display = "inline-flex";
      btnDry.disabled = !canDry;
      btnDry.title = canDry
        ? "零力矩只读体检：查看 6 路实时电压、温度与腕部摄像头画面"
        : "从臂串口或腕部摄像头未就绪，暂不可进入只读体检";
    }
  };

  const runSystemCheck = async (target, useEditedInputs = false) => {
    const st = getLastState();
    if (st && st.connected) return;
    if (preflightInFlight) return;
    selectedTarget = target;
    preflightInFlight = true;

    document.getElementById("sysCheckIdleHint").style.display = "none";
    document.getElementById("sysCheckPanel").style.display = "flex";
    document.getElementById("hwConfigBox").style.display = target === "real" ? "block" : "none";
    document.getElementById("pfTargetLabel").textContent =
      target === "sim" ? "SIM 仿真系统检测" : "REAL 真机只读硬件检测";
    document.getElementById("btnPickSim").className = "mode-pick-card" + (target === "sim" ? " selected-sim" : "");
    document.getElementById("btnPickReal").className = "mode-pick-card" + (target === "real" ? " selected-real" : "");

    const badge = document.getElementById("pfVerdictBadge");
    badge.className = "badge badge-armed";
    badge.innerHTML = '<span class="dot"></span>检测中';
    const sum = document.getElementById("pfSummary");
    sum.className = "pf-summary";
    sum.textContent = target === "sim" ? "正在检测权重与 MuJoCo 资产..." : "正在执行 5V 舵机总线与 V4L2 三摄只读检测...";

    document.getElementById("btnConnectPrimary").disabled = true;
    document.getElementById("btnConnectDryRun").disabled = true;
    document.getElementById("btnReprobe").disabled = true;
    document.getElementById("btnPickSim").disabled = true;
    document.getElementById("btnPickReal").disabled = true;

    try {
      const body = { target, deep_probe: true };
      if (target === "real" && useEditedInputs) body.config = readConfig();
      const res = await fetch("/api/preflight", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const pf = await res.json();
      renderReport(pf);
    } catch (e) {
      sum.className = "pf-summary fail";
      sum.textContent = "系统检测失败：" + e;
    } finally {
      preflightInFlight = false;
      document.getElementById("btnReprobe").disabled = false;
      const curSt = getLastState();
      if (!curSt || !curSt.connected) {
        document.getElementById("btnPickSim").disabled = false;
        document.getElementById("btnPickReal").disabled = false;
      }
    }
  };

  let connectInFlight = false;
  const connectSelected = async (dryRun = false) => {
    if (!selectedTarget || connectInFlight || preflightInFlight) return;
    connectInFlight = true;
    const btnPrimary = document.getElementById("btnConnectPrimary");
    const btnDry = document.getElementById("btnConnectDryRun");
    const btnReprobe = document.getElementById("btnReprobe");
    const btnPickSim = document.getElementById("btnPickSim");
    const btnPickReal = document.getElementById("btnPickReal");
    const btn = dryRun ? btnDry : btnPrimary;
    const origTxt = btn.textContent;
    [btnPrimary, btnDry, btnReprobe, btnPickSim, btnPickReal].forEach((b) => {
      if (b) b.disabled = true;
    });
    btn.textContent = selectedTarget === "sim" ? "正在启动 SIM..." : dryRun ? "进入体检..." : "连接真机中...";
    try {
      const payload = { mode: selectedTarget, dry_run: !!dryRun };
      if (selectedTarget === "real") payload.config = readConfig();
      const res = await fetch("/api/connect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (data.preflight) renderReport(data.preflight);
      if (data.ok) {
        reconnectStreams();
        showToast(selectedTarget === "sim" ? "✓ 已连接 SIM · 进入 Prepare Mode" : "✓ 已连接 REAL · 进入 Prepare Mode", "ok");
        await onSessionChanged(selectedTarget);
      } else {
        showAlert(data.msg || "连接启动失败");
      }
    } catch (e) {
      showAlert("连接请求异常：" + e);
    } finally {
      connectInFlight = false;
      btn.textContent = origTxt;
      const curSt = getLastState();
      const connectedNow = !!(curSt && curSt.connected);
      const canGo = !!(lastPreflight && (lastPreflight.can_connect ?? lastPreflight.can_enter_real ?? lastPreflight.can_enter_sim));
      const canDryNow = !!(lastPreflight && (lastPreflight.can_enter_dry_run ?? canGo));
      if (btnPrimary) btnPrimary.disabled = connectedNow || !canGo;
      if (btnDry) btnDry.disabled = connectedNow || !canDryNow;
      if (btnReprobe) btnReprobe.disabled = false;
      if (btnPickSim) btnPickSim.disabled = connectedNow;
      if (btnPickReal) btnPickReal.disabled = connectedNow;
    }
  };

  document.getElementById("btnPickSim").addEventListener("click", () => runSystemCheck("sim", false));
  document.getElementById("btnPickReal").addEventListener("click", () => runSystemCheck("real", hwCfgLoaded));
  document.getElementById("btnReprobe").addEventListener("click", () => {
    if (selectedTarget) runSystemCheck(selectedTarget, selectedTarget === "real");
  });
  document.getElementById("btnConnectPrimary").addEventListener("click", () => connectSelected(false));
  document.getElementById("btnConnectDryRun").addEventListener("click", () => connectSelected(true));
}
