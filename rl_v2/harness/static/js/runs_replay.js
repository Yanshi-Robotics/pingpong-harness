/** Compact RL sidebar Run history list, H.264 video replay modal, and synchronized 4-channel SVG telemetry curves. */
import { escHtml, fetchRunTelemetry, fetchRuns, showAlert, showToast } from "./api.js";

let cachedRuns = [];
let lastRunsDigest = "";
let activeReplayData = null;
let activeSpeed = 1.0;
let rafHandle = null;

const CHART_SPECS = [
  {
    key: "dist_mm",
    title: "球距中心 dist_mm",
    unit: "mm",
    color: "#2563eb",
    minY: 0,
    maxY: 78,
    refs: [
      { y: 60, color: "#059669", label: "60mm" },
      { y: 68, color: "#dc2626", label: "68mm" },
    ],
  },
  {
    key: "min_voltage_v",
    title: "5V 最低电压",
    unit: "V",
    color: "#059669",
    minY: 4.1,
    maxY: 5.2,
    refs: [
      { y: 4.5, color: "#d97706", label: "4.5V" },
      { y: 4.4, color: "#dc2626", label: "4.4V" },
    ],
  },
  {
    key: "elbow_load_pct",
    title: "肘部负载 |load|",
    unit: "%",
    color: "#7c3aed",
    minY: 0,
    maxY: 105,
    refs: [
      { y: 65, color: "#d97706", label: "65%" },
      { y: 85, color: "#dc2626", label: "85%" },
    ],
  },
  {
    key: "max_temp_c",
    title: "最高舵机温度",
    unit: "°C",
    color: "#dc2626",
    minY: 22,
    maxY: 62,
    refs: [
      { y: 52, color: "#d97706", label: "52°C" },
      { y: 55, color: "#dc2626", label: "55°C" },
    ],
  },
];

export function resetRunsCache() {
  lastRunsDigest = "";
  cachedRuns = [];
  renderMiniRunsList();
}

export function getRunsCount() {
  return cachedRuns.length;
}

function findNearestIndex(ts, targetT) {
  if (!ts || !ts.length) return -1;
  let lo = 0;
  let hi = ts.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (ts[mid] < targetT) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(ts[lo - 1] - targetT) < Math.abs(ts[lo] - targetT)) return lo - 1;
  return lo;
}

function updatePlayhead(tSec) {
  if (!activeReplayData) return;
  const series = activeReplayData.series || {};
  const ts = series.t_s || [];
  const tMax = ts.length ? Math.max(0.1, ts[ts.length - 1]) : 1.0;
  const clamped = Math.max(0, Math.min(tMax, Number(tSec || 0)));
  const frac = clamped / tMax;
  const xPx = 38 + frac * (520 - 46);

  const curEl = document.getElementById("replayTimeCursor");
  if (curEl) curEl.textContent = `t = ${clamped.toFixed(2)} s / ${tMax.toFixed(2)} s`;
  document.querySelectorAll(".chart-playhead").forEach((line) => {
    line.setAttribute("x1", xPx.toFixed(1));
    line.setAttribute("x2", xPx.toFixed(1));
    line.setAttribute("visibility", "visible");
  });

  const idx = findNearestIndex(ts, clamped);
  if (idx >= 0) {
    const d = (series.dist_mm || [])[idx];
    const v = (series.min_voltage_v || [])[idx];
    const l = (series.elbow_load_pct || [])[idx];
    const tc = (series.max_temp_c || [])[idx];
    const rd = document.getElementById("replayCursorReadout");
    if (rd) {
      rd.textContent = `t=${ts[idx].toFixed(2)}s | 球距 ${d != null ? d.toFixed(1) : "--"} mm | 5V ${v != null ? v.toFixed(2) : "--"} V | 肘负载 ${l != null ? l.toFixed(1) : "--"}% | 温度 ${tc != null ? tc.toFixed(1) : "--"} °C`;
    }
    CHART_SPECS.forEach((sp) => {
      const valEl = document.getElementById("chartVal_" + sp.key);
      const arr = series[sp.key] || [];
      if (valEl && idx < arr.length) {
        valEl.textContent = `${Number(arr[idx]).toFixed(sp.key === "min_voltage_v" ? 2 : 1)} ${sp.unit}`;
      }
    });
  }
}

function renderCharts(data) {
  const wrap = document.getElementById("replayCharts");
  if (!wrap) return;
  const series = data.series || {};
  const ts = series.t_s || [];
  if (!ts.length) {
    wrap.innerHTML = `<div class="chart-card" style="text-align:center;color:var(--ink-muted);padding:16px">该 Run 无逐帧 NPZ 曲线记录</div>`;
    return;
  }

  const tMax = Math.max(0.1, ts[ts.length - 1]);
  const W = 520;
  const H = 80;
  const padL = 38;
  const padR = 8;
  const padT = 8;
  const padB = 12;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  wrap.innerHTML = CHART_SPECS.map((sp) => {
    const vals = series[sp.key] || [];
    const dataMin = vals.length ? Math.min(...vals) : sp.minY;
    const dataMax = vals.length ? Math.max(...vals) : sp.maxY;
    const yLo = Math.min(sp.minY, dataMin);
    const yHi = Math.max(sp.maxY, dataMax);
    const ySpan = Math.max(1e-3, yHi - yLo);
    const mapX = (t) => padL + (t / tMax) * plotW;
    const mapY = (y) => padT + (1 - (y - yLo) / ySpan) * plotH;

    const pts = vals.map((y, i) => `${mapX(ts[i]).toFixed(1)},${mapY(y).toFixed(1)}`).join(" ");
    const refsSvg = (sp.refs || [])
      .map((r) => {
        const ry = mapY(r.y);
        if (ry < padT || ry > H - padB) return "";
        return `<line x1="${padL}" y1="${ry.toFixed(1)}" x2="${W - padR}" y2="${ry.toFixed(1)}" stroke="${r.color}" stroke-dasharray="3,3" stroke-width="1" opacity="0.7"/>
          <text x="${W - padR - 2}" y="${(ry - 2).toFixed(1)}" text-anchor="end" fill="${r.color}" font-size="8.5" font-weight="700">${r.label}</text>`;
      })
      .join("");

    const statTxt = vals.length
      ? `min ${Math.min(...vals).toFixed(sp.key === "min_voltage_v" ? 2 : 1)} / max ${Math.max(...vals).toFixed(sp.key === "min_voltage_v" ? 2 : 1)} ${sp.unit}`
      : "--";

    return `<div class="chart-card" data-chart-key="${sp.key}">
      <div class="chart-head">
        <span>${sp.title}</span>
        <span id="chartVal_${sp.key}" class="val">${statTxt}</span>
      </div>
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--border-strong)" stroke-width="1"/>
        <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="var(--border-strong)" stroke-width="1"/>
        <text x="${padL - 4}" y="${padT + 6}" text-anchor="end" fill="var(--ink-muted)" font-size="8.5">${yHi.toFixed(sp.key === "min_voltage_v" ? 1 : 0)}</text>
        <text x="${padL - 4}" y="${H - padB}" text-anchor="end" fill="var(--ink-muted)" font-size="8.5">${yLo.toFixed(sp.key === "min_voltage_v" ? 1 : 0)}</text>
        ${refsSvg}
        <polyline fill="none" stroke="${sp.color}" stroke-width="1.8" stroke-linejoin="round" points="${pts}"/>
        <line class="chart-playhead" x1="${padL}" y1="${padT}" x2="${padL}" y2="${H - padB}" stroke="var(--ink)" stroke-width="1.5" stroke-dasharray="2,2" visibility="hidden"/>
      </svg>
    </div>`;
  }).join("");

  wrap.querySelectorAll(".chart-card").forEach((card) => {
    card.addEventListener("click", (e) => {
      const svg = card.querySelector("svg");
      if (!svg) return;
      const r = svg.getBoundingClientRect();
      const sx = ((e.clientX - r.left) / Math.max(1, r.width)) * W;
      const frac = Math.max(0, Math.min(1, (sx - padL) / plotW));
      const targetT = frac * tMax;
      const video = document.getElementById("replayVideo");
      if (video && video.style.display !== "none" && isFinite(video.duration) && video.duration > 0) {
        video.currentTime = Math.min(video.duration, targetT);
      }
      updatePlayhead(targetT);
    });
  });
}

function loadVideoStream(runId, stream, hasWrist, hasTop, hasSide, { preserveTime = false } = {}) {
  const btnW = document.getElementById("btnReplayWrist");
  const btnT = document.getElementById("btnReplayTop");
  const btnS = document.getElementById("btnReplaySide");
  if (btnW) btnW.classList.toggle("active", stream === "wrist");
  if (btnT) {
    btnT.classList.toggle("active", stream === "top");
    btnT.style.display = hasTop ? "inline-block" : "none";
  }
  if (btnS) {
    btnS.classList.toggle("active", stream === "side");
    btnS.style.display = hasSide ? "inline-block" : "none";
  }

  const video = document.getElementById("replayVideo");
  const noVid = document.getElementById("replayNoVideo");
  const resumeTime = preserveTime && isFinite(video.currentTime) ? video.currentTime : 0;
  const wasPlaying = preserveTime && !video.paused && !video.ended;
  const hasCur = stream === "wrist" ? hasWrist : stream === "top" ? hasTop : hasSide;
  if (hasCur) {
    noVid.style.display = "none";
    video.style.display = "block";
    if (preserveTime && resumeTime > 0) {
      const onMeta = () => {
        if (isFinite(video.duration) && video.duration > 0) {
          video.currentTime = Math.min(video.duration, resumeTime);
        }
        video.playbackRate = activeSpeed;
        if (wasPlaying) video.play().catch(() => {});
      };
      video.addEventListener("loadedmetadata", onMeta, { once: true });
    }
    video.src = `/api/runs/${encodeURIComponent(runId)}/video/${stream}?t=${Date.now()}`;
    video.load();
    video.playbackRate = activeSpeed;
  } else {
    video.pause();
    video.removeAttribute("src");
    video.style.display = "none";
    noVid.style.display = "grid";
  }
}

export async function openRunReplay(runId) {
  const modal = document.getElementById("runReplayModal");
  if (!modal) return;
  modal.style.display = "flex";

  const sel = document.getElementById("replayRunSelect");
  if (sel) {
    sel.innerHTML = cachedRuns
      .slice()
      .reverse()
      .map((r) => `<option value="${r.run_id}">Run #${r.run_id} · ${r.outcome} · ${Number(r.balance_s).toFixed(2)}s</option>`)
      .join("");
    sel.value = String(runId);
  }

  try {
    const data = await fetchRunTelemetry(runId);
    activeReplayData = data;
    const sum = data.summary || {};
    const cls = sum.outcome === "PASS_10S" ? "tag-pass" : sum.outcome === "DROP" ? "tag-drop" : "tag-stop";
    document.getElementById("replayKpis").innerHTML = `
      <span class="tag ${cls}">${escHtml(sum.outcome || "--")}</span>
      <span class="replay-kpi-pill">稳球 ${Number(sum.balance_s || 0).toFixed(2)} s</span>
      <span class="replay-kpi-pill">终距 ${Number(sum.final_dist_mm || 0).toFixed(1)} mm</span>
      <span class="replay-kpi-pill">5V ${Number(sum.min_voltage_v || 0).toFixed(2)} V</span>
      <span class="replay-kpi-pill">肘负载 ${Number(sum.peak_elbow_load_pct || 0).toFixed(1)}%</span>
      <span class="replay-kpi-pill">温度 ${Number(sum.max_temp_c || 0).toFixed(1)} °C</span>
    `;
    document.getElementById("replayReason").textContent =
      `结束原因：${sum.reason || "--"} · 帧数：${data.frames || sum.frames || 0}`;

    renderCharts(data);
    loadVideoStream(runId, "wrist", !!data.has_wrist_mp4, !!data.has_top_mp4, !!data.has_side_mp4);
    updatePlayhead(0);
  } catch (e) {
    showAlert(`加载 Run #${runId} 回放失败：${e}`);
  }
}

function renderMiniRunsList() {
  const runs = cachedRuns || [];
  const cntEl = document.getElementById("sumTotalRuns");
  if (cntEl) cntEl.textContent = String(runs.length);

  const list = document.getElementById("rlRunsMiniList");
  if (!list) return;
  if (!runs.length) {
    list.innerHTML = '<div class="runs-empty">尚无记录 — 放白球上拍后自动归档视频与 5V 曲线</div>';
    return;
  }

  list.innerHTML = runs
    .slice()
    .reverse()
    .slice(0, 6)
    .map((x) => {
      const cls = x.outcome === "PASS_10S" ? "tag-pass" : x.outcome === "DROP" ? "tag-drop" : "tag-stop";
      const nCams = (x.has_wrist_mp4 ? 1 : 0) + (x.has_top_mp4 ? 1 : 0) + (x.has_side_mp4 ? 1 : 0);
      const camTag = nCams > 1 ? ` · ${nCams}摄` : "";
      return `<div class="run-mini-item" data-replay-run="${x.run_id}">
        <span class="mono"><strong>#${x.run_id}</strong> ${Number(x.balance_s).toFixed(2)}s</span>
        <span class="tag ${cls}">${escHtml(x.outcome)}</span>
        <span class="mono" style="color:var(--ink-muted)">${Number(x.min_voltage_v).toFixed(2)}V${camTag}</span>
      </div>`;
    })
    .join("");

  list.querySelectorAll("[data-replay-run]").forEach((row) => {
    row.addEventListener("click", () => {
      const rid = parseInt(row.dataset.replayRun, 10);
      if (rid > 0) openRunReplay(rid);
    });
  });
}

export function initRunsReplay() {
  const modal = document.getElementById("runReplayModal");
  const video = document.getElementById("replayVideo");
  if (!modal || !video) return;

  const stopRaf = () => {
    if (rafHandle != null) {
      cancelAnimationFrame(rafHandle);
      rafHandle = null;
    }
  };

  const closeModal = () => {
    stopRaf();
    video.pause();
    modal.style.display = "none";
  };

  document.getElementById("btnCloseReplay").addEventListener("click", closeModal);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) closeModal();
  });

  const btnOpenAll = document.getElementById("btnOpenAllRuns");
  if (btnOpenAll) {
    btnOpenAll.addEventListener("click", () => {
      if (!cachedRuns.length) {
        showToast("尚无已归档的 Run 记录，放白球触发一次平衡后即可回放。");
        return;
      }
      openRunReplay(cachedRuns[cachedRuns.length - 1].run_id);
    });
  }

  document.getElementById("replayRunSelect").addEventListener("change", (e) => {
    const rid = parseInt(e.target.value, 10);
    if (rid > 0) openRunReplay(rid);
  });

  document.getElementById("btnReplayWrist").addEventListener("click", () => {
    if (activeReplayData) {
      loadVideoStream(activeReplayData.run_id, "wrist", !!activeReplayData.has_wrist_mp4, !!activeReplayData.has_top_mp4, !!activeReplayData.has_side_mp4, { preserveTime: true });
    }
  });
  document.getElementById("btnReplayTop").addEventListener("click", () => {
    if (activeReplayData) {
      loadVideoStream(activeReplayData.run_id, "top", !!activeReplayData.has_wrist_mp4, !!activeReplayData.has_top_mp4, !!activeReplayData.has_side_mp4, { preserveTime: true });
    }
  });
  const btnReplaySide = document.getElementById("btnReplaySide");
  if (btnReplaySide) {
    btnReplaySide.addEventListener("click", () => {
      if (activeReplayData) {
        loadVideoStream(activeReplayData.run_id, "side", !!activeReplayData.has_wrist_mp4, !!activeReplayData.has_top_mp4, !!activeReplayData.has_side_mp4, { preserveTime: true });
      }
    });
  }

  document.querySelectorAll("#replaySpeedBar button[data-speed]").forEach((btn) => {
    btn.addEventListener("click", () => {
      activeSpeed = parseFloat(btn.dataset.speed || "1") || 1.0;
      video.playbackRate = activeSpeed;
      document.querySelectorAll("#replaySpeedBar button[data-speed]").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
    });
  });

  const syncLoop = () => {
    if (!video.paused && !video.ended) {
      updatePlayhead(video.currentTime);
      rafHandle = requestAnimationFrame(syncLoop);
    }
  };
  video.addEventListener("play", () => {
    stopRaf();
    rafHandle = requestAnimationFrame(syncLoop);
  });
  video.addEventListener("pause", stopRaf);
  video.addEventListener("ended", stopRaf);
  video.addEventListener("timeupdate", () => updatePlayhead(video.currentTime));
  video.addEventListener("seeked", () => updatePlayhead(video.currentTime));
}

export async function pollRuns() {
  try {
    const r = await fetchRuns();
    const runs = r.runs || [];
    cachedRuns = runs;
    const digest = runs
      .map((x) => `${x.run_id}:${x.outcome}:${x.has_wrist_mp4 ? 1 : 0}${x.has_top_mp4 ? 1 : 0}${x.has_side_mp4 ? 1 : 0}`)
      .join("|");
    if (digest === lastRunsDigest) return;
    lastRunsDigest = digest;
    renderMiniRunsList();
  } catch (_) {}
}
