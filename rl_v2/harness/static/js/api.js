/** Shared HTTP client, command dispatch, floating toast notifications, and formatting utilities. */

export const JOINT_SHORT = ["F1 肩转", "F2 肩抬", "F3 肘屈", "F4 腕俯", "F5 腕转", "F6 夹爪"];

export function escHtml(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function fmtMMSS(sec) {
  const sTot = Math.max(0, Number(sec || 0));
  const m = Math.floor(sTot / 60);
  const s = Math.floor(sTot % 60);
  return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
}

export function showToast(msg, kind = "info") {
  const stack = document.getElementById("toastStack");
  if (!stack || !msg) return;
  const el = document.createElement("div");
  el.className = `toast-item toast-${kind}`;
  el.textContent = msg;
  stack.appendChild(el);
  while (stack.children.length > 3) {
    stack.removeChild(stack.firstChild);
  }
  setTimeout(() => {
    el.classList.add("fade-out");
    setTimeout(() => el.remove(), 220);
  }, kind === "err" ? 3600 : 2300);
}

export function showAlert(msg) {
  showToast("⚠️ " + msg, "err");
}

export function hideAlert() {
  // Zero top alert bar in Workbench v3; transient errors auto-dismiss as toasts.
}

export async function sendCmd(cmd, extra = {}, { toast = false, silent = false } = {}) {
  try {
    const res = await fetch("/api/cmd", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cmd, ...extra }),
    });
    const data = await res.json();
    if (!data.ok) {
      if (!silent) showAlert(data.msg || "命令被后端门控拒绝");
    } else if (toast && data.msg) {
      showToast(data.msg, "ok");
    }
    return data;
  } catch (e) {
    if (!silent) showAlert("通信异常: " + e);
    return { ok: false };
  }
}

export async function disconnectTorqueOff(handSupported = false) {
  try {
    const res = await fetch("/api/disconnect_torque_off", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ hand_supported: !!handSupported }),
    });
    const data = await res.json();
    if (!data.ok) {
      showAlert(data.msg || "断开卸力失败");
    } else if (data.msg) {
      showToast(data.msg, "ok");
    }
    return data;
  } catch (e) {
    showAlert("断开卸力通信异常: " + e);
    return { ok: false };
  }
}

export async function fetchState() {
  const res = await fetch("/api/state");
  return res.json();
}

export async function fetchRuns() {
  const res = await fetch("/api/runs");
  return res.json();
}

export async function fetchRunTelemetry(runId) {
  const res = await fetch(`/api/runs/${encodeURIComponent(runId)}/telemetry`);
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

export async function saveRunNote(runId, note) {
  await fetch("/api/runs/note", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ run_id: runId, note }),
  });
}

export function reconnectStreams() {
  const ts = Date.now();
  const w = document.getElementById("imgWrist");
  const m = document.getElementById("imgMujoco");
  const obsCol = document.getElementById("obsCamCol");
  const obsVisible = !!(obsCol && obsCol.style.display !== "none");
  const tp = document.getElementById("imgTopObs");
  const sd = document.getElementById("imgSideObs");
  if (w) w.src = "/stream/wrist?t=" + ts;
  if (m) m.src = "/stream/mujoco?t=" + ts;
  if (obsVisible) {
    if (tp && tp.dataset.streamActive === "1") tp.src = "/stream/top?t=" + ts;
    if (sd && sd.dataset.streamActive === "1") sd.src = "/stream/side?t=" + ts;
  }
}
