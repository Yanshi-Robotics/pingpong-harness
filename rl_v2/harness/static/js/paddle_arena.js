/** MuJoCo 3D Viewport direct raycast ball drag-and-drop & 3D orbit/right-click pan controls (Radar stays strictly Vision-Only). */
import { sendCmd } from "./api.js";

const FOVY_HEIGHT_FACTOR = 2.0 * Math.tan((45.0 * Math.PI) / 360.0); // 2 * tan(fovy/2) for 45 deg vertical FOV (~0.8284)

export function initPaddleArena({ getLastState }) {
  const vpMujoco = document.getElementById("vpMujoco");
  const imgMujoco = document.getElementById("imgMujoco");
  const dockBall = document.getElementById("dockBall3d");
  const dragGhost = document.getElementById("dragGhost");
  const dragTooltip = document.getElementById("dragTooltip");
  const dropSlider = document.getElementById("dropHeightSlider");
  const dropVal = document.getElementById("dropHeightVal");

  // Default 25 mm gentle vertical drop height; slider or wheel while dragging adjusts 8..180 mm
  let dragHeightMm = 25;
  const syncDropHeightUI = (mm) => {
    dragHeightMm = Math.max(8, Math.min(180, Math.round(Number(mm) || 25)));
    if (dropSlider) dropSlider.value = String(dragHeightMm);
    if (dropVal) dropVal.textContent = dragHeightMm + " mm";
  };
  const getDropHeight = () => {
    if (dropSlider) return Math.max(8, Math.min(180, parseFloat(dropSlider.value || String(dragHeightMm))));
    return dragHeightMm;
  };

  if (dropSlider && dropVal) {
    syncDropHeightUI(parseFloat(dropSlider.value || "25"));
    dropSlider.addEventListener("input", () => {
      syncDropHeightUI(parseFloat(dropSlider.value || "25"));
    });
  }

  // Quick RL SIM Ball Buttons (optional legacy bindings)
  const btnQuickDrop = document.getElementById("btnQuickDrop");
  const btnRandomNudge = document.getElementById("btnRandomNudge");
  const btnRemoveBall = document.getElementById("btnRemoveBall");
  if (btnQuickDrop) {
    btnQuickDrop.addEventListener("click", () => {
      sendCmd("sim_drop_ball", { u_mm: 0, w_mm: 0, height_mm: getDropHeight() }, { toast: true });
    });
  }
  if (btnRandomNudge) {
    btnRandomNudge.addEventListener("click", () => {
      sendCmd("sim_nudge_ball", { dv_mps: 0.14 }, { toast: true });
    });
  }
  if (btnRemoveBall) {
    btnRemoveBall.addEventListener("click", () => {
      sendCmd("sim_remove_ball", {}, { toast: true });
    });
  }

  // 3D Camera Quick Presets & SIM Live Background Switcher
  document.querySelectorAll("#camPresetBar button[data-cam-preset]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      const preset = btn.dataset.camPreset || "default";
      document.querySelectorAll("#camPresetBar button[data-cam-preset]").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      sendCmd("sim_camera_preset", { preset });
    });
  });

  const simBgSelect = document.getElementById("simBgSelect");
  const btnSimBgReroll = document.getElementById("btnSimBgReroll");
  if (simBgSelect) {
    simBgSelect.addEventListener("pointerdown", (e) => e.stopPropagation());
    simBgSelect.addEventListener("change", (e) => {
      e.stopPropagation();
      const preset = simBgSelect.value || "studio_clean";
      sendCmd("sim_set_background", { preset }, { toast: true });
    });
  }
  if (btnSimBgReroll) {
    btnSimBgReroll.addEventListener("click", (e) => {
      e.stopPropagation();
      if (simBgSelect) simBgSelect.value = "random_dr";
      sendCmd("sim_set_background", { preset: "random_dr" }, { toast: true });
    });
  }

  /** Exact letterbox draw rectangle of the 960x720 MuJoCo render inside #imgMujoco. */
  function getMujocoDrawRect() {
    if (!imgMujoco) return null;
    const r = imgMujoco.getBoundingClientRect();
    if (r.width < 10 || r.height < 10) return null;
    const natW = imgMujoco.naturalWidth || 960;
    const natH = imgMujoco.naturalHeight || 720;
    const boxAspect = r.width / r.height;
    const imgAspect = natW / natH;
    let drawW = r.width;
    let drawH = r.height;
    let offX = 0;
    let offY = 0;
    if (boxAspect > imgAspect) {
      drawW = r.height * imgAspect;
      offX = (r.width - drawW) * 0.5;
    } else {
      drawH = r.width / imgAspect;
      offY = (r.height - drawH) * 0.5;
    }
    return { left: r.left + offX, top: r.top + offY, drawW, drawH };
  }

  /** Exact letterbox mapping from client viewport coords to normalized [0,1]x[0,1] on the 960x720 MuJoCo render. */
  function clientToMujocoNorm(clientX, clientY) {
    const rect = getMujocoDrawRect();
    if (!rect) return null;
    const lx = clientX - rect.left;
    const ly = clientY - rect.top;
    if (lx < 0 || lx > rect.drawW || ly < 0 || ly > rect.drawH) return null;
    return { nx: lx / rect.drawW, ny: ly / rect.drawH };
  }

  // Unified pointer, drag-sequence, orbit, and pan state
  let dragSeq = 0;
  let activeDragSeq = 0;
  let draggingBall = false;
  let dragFromDock = false;
  let lastDragSentMs = 0;
  let lastDragPt = null;
  let dragMoveInFlight = false;
  let pendingDragMove = null;
  let dragMoveTimer = null;
  let suppressNextContextMenuUntil = 0;

  let camMode = "none"; // "none" | "orbit" | "pan"
  let activePointerId = null;
  let capturedEl = null;
  let pendingPickSeq = 0;
  let lastCamX = 0;
  let lastCamY = 0;
  let accDx = 0;
  let accDy = 0;
  let camLastSentMs = 0;
  let camFlushTimer = null;

  /** Strictly monotonic drag sequence across page reloads & multi-tab sessions. */
  function nextDragSeq() {
    const s = getLastState();
    const floor = s && Number.isFinite(Number(s.sim_drag_seq_floor)) ? Number(s.sim_drag_seq_floor) : 0;
    dragSeq = Math.max(dragSeq + 1, floor + 1, Date.now() * 1000);
    return dragSeq;
  }

  function clearDragMoveTimer() {
    if (dragMoveTimer !== null) {
      clearTimeout(dragMoveTimer);
      dragMoveTimer = null;
    }
  }

  function clearCamFlushTimer() {
    if (camFlushTimer !== null) {
      clearTimeout(camFlushTimer);
      camFlushTimer = null;
    }
  }

  function releaseCapture() {
    if (capturedEl && activePointerId !== null) {
      try {
        capturedEl.releasePointerCapture(activePointerId);
      } catch (_) {}
    }
    capturedEl = null;
  }

  function clearDragVisuals() {
    if (vpMujoco) vpMujoco.classList.remove("dragging-ball", "drop-hover");
    if (dragGhost) dragGhost.style.display = "none";
    if (dragTooltip) dragTooltip.style.display = "none";
  }

  function flushCameraDelta(force = false) {
    if (camMode === "none") return;
    if (Math.hypot(accDx, accDy) < 0.5) return;
    const now = performance.now();
    const elapsed = now - camLastSentMs;
    if (!force && elapsed < 45) {
      if (camFlushTimer === null) {
        camFlushTimer = setTimeout(() => {
          camFlushTimer = null;
          flushCameraDelta(true);
        }, Math.max(1, 45 - elapsed));
      }
      return;
    }
    clearCamFlushTimer();
    const dx = accDx;
    const dy = accDy;
    accDx = 0;
    accDy = 0;
    camLastSentMs = now;
    if (camMode === "orbit") {
      sendCmd("sim_camera_orbit", { d_azimuth: -dx * 0.45, d_elevation: -dy * 0.35 }, { silent: true });
    } else if (camMode === "pan") {
      const rect = getMujocoDrawRect();
      const drawH = rect ? Math.max(120, rect.drawH) : 360;
      const panScale = FOVY_HEIGHT_FACTOR / drawH;
      sendCmd("sim_camera_orbit", { d_pan_x: dx * panScale, d_pan_y: dy * panScale }, { silent: true });
    }
  }

  function endCameraDrag(flush = false) {
    clearCamFlushTimer();
    if (flush) flushCameraDelta(true);
    camMode = "none";
    accDx = 0;
    accDy = 0;
    if (vpMujoco) vpMujoco.classList.remove("orbiting", "panning");
  }

  async function sendDragMove(nx, ny, seq) {
    if (!draggingBall || seq !== activeDragSeq) return;
    if (dragMoveInFlight) {
      pendingDragMove = { nx, ny, seq };
      return;
    }
    clearDragMoveTimer();
    dragMoveInFlight = true;
    try {
      const hMm = getDropHeight();
      const res = await sendCmd(
        "sim_drag_ball_3d",
        { action: "move", nx, ny, height_mm: hMm, drag_seq: seq },
        { silent: true }
      );
      if (draggingBall && seq === activeDragSeq && res && res.ok && !res.stale && dragTooltip) {
        const gMm = Math.round(Number(res.drop_gap_mm ?? hMm));
        if (res.on_blade) {
          dragTooltip.textContent = `松手自由落体 · 拍面上方 ${gMm} mm (${res.u_mm >= 0 ? "+" : ""}${res.u_mm}, ${res.w_mm >= 0 ? "+" : ""}${res.w_mm}) · 滚轮调落高`;
        } else {
          dragTooltip.textContent = `松手将自由掉落到桌面 · 高度 ${gMm} mm · 滚轮调落高`;
        }
      }
    } finally {
      dragMoveInFlight = false;
      const queued = pendingDragMove;
      pendingDragMove = null;
      if (queued && draggingBall && queued.seq === activeDragSeq) {
        lastDragSentMs = performance.now();
        sendDragMove(queued.nx, queued.ny, queued.seq);
      }
    }
  }

  function startBallDrag(clientX, clientY, fromDock, seq) {
    clearDragMoveTimer();
    draggingBall = true;
    dragFromDock = !!fromDock;
    activeDragSeq = seq;
    pendingDragMove = null;
    lastDragPt = null;
    lastDragSentMs = 0;
    if (vpMujoco) vpMujoco.classList.add("dragging-ball");
    if (dragTooltip) {
      dragTooltip.style.display = "block";
      dragTooltip.textContent = `拖入左侧 3D 空间松手自然掉落（当前落高 ${Math.round(getDropHeight())} mm · 滚轮可调）`;
    }
    updateBallDrag(clientX, clientY);
  }

  function updateBallDrag(clientX, clientY) {
    if (!draggingBall) return;
    const pt = clientToMujocoNorm(clientX, clientY);
    // Show 2D CSS ghost ONLY outside the MuJoCo viewport; inside #vpMujoco the real 3D physical ball renders directly!
    if (dragGhost) {
      dragGhost.style.display = dragFromDock && !pt ? "block" : "none";
      dragGhost.style.left = clientX + "px";
      dragGhost.style.top = clientY + "px";
    }
    if (dragTooltip) {
      dragTooltip.style.left = clientX + "px";
      dragTooltip.style.top = clientY + "px";
    }
    if (vpMujoco) vpMujoco.classList.toggle("drop-hover", !!pt);
    if (pt) {
      lastDragPt = pt;
      const now = performance.now();
      const elapsed = now - lastDragSentMs;
      if (elapsed >= 42) {
        lastDragSentMs = now;
        sendDragMove(pt.nx, pt.ny, activeDragSeq);
      } else {
        pendingDragMove = { nx: pt.nx, ny: pt.ny, seq: activeDragSeq };
        if (!dragMoveInFlight && dragMoveTimer === null) {
          dragMoveTimer = setTimeout(() => {
            dragMoveTimer = null;
            const queued = pendingDragMove;
            pendingDragMove = null;
            if (queued && draggingBall && queued.seq === activeDragSeq) {
              lastDragSentMs = performance.now();
              sendDragMove(queued.nx, queued.ny, queued.seq);
            }
          }, Math.max(1, 42 - elapsed));
        }
      }
    } else {
      clearDragMoveTimer();
      lastDragPt = null;
      pendingDragMove = null;
      if (dragTooltip) dragTooltip.textContent = `移出 3D 区域松手可取消 · 拖入左侧 3D 空间松手掉落`;
    }
  }

  function cancelBallDrag(park = true) {
    if (!draggingBall) return;
    clearDragMoveTimer();
    const seq = activeDragSeq;
    draggingBall = false;
    dragFromDock = false;
    activeDragSeq = 0;
    lastDragPt = null;
    pendingDragMove = null;
    clearDragVisuals();
    sendCmd("sim_drag_ball_3d", { action: "cancel", park: !!park, drag_seq: seq }, { silent: true });
  }

  async function finishBallDrag(clientX, clientY) {
    if (!draggingBall) return;
    clearDragMoveTimer();
    const seq = activeDragSeq;
    const pt = clientToMujocoNorm(clientX, clientY); // Strict: releasing outside #vpMujoco cancels instead of dropping!
    draggingBall = false;
    dragFromDock = false;
    activeDragSeq = 0;
    lastDragPt = null;
    pendingDragMove = null;
    clearDragVisuals();

    if (pt) {
      await sendCmd(
        "sim_drag_ball_3d",
        { action: "drop", nx: pt.nx, ny: pt.ny, height_mm: getDropHeight(), drag_seq: seq },
        { toast: true }
      );
    } else {
      await sendCmd("sim_drag_ball_3d", { action: "cancel", park: true, drag_seq: seq }, { silent: true });
    }
  }

  if (dockBall) {
    dockBall.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      const s = getLastState();
      if (!s || s.backend !== "sim") return;
      e.preventDefault();
      endCameraDrag(false);
      releaseCapture();
      activePointerId = e.pointerId;
      capturedEl = dockBall;
      try {
        dockBall.setPointerCapture(e.pointerId);
      } catch (_) {}
      startBallDrag(e.clientX, e.clientY, true, nextDragSeq());
    });
  }

  // MuJoCo 3D Viewport: Direct 3D rigid-body ball pick-and-drag (left), Orbit (left), Pan (right / middle / Shift+left)
  if (vpMujoco) {
    vpMujoco.addEventListener("contextmenu", (e) => {
      e.preventDefault();
    });

    vpMujoco.addEventListener("pointerdown", async (e) => {
      if (e.target.closest("button, select, option, #camPresetBar")) return;
      const s = getLastState();
      if (!s || !s.connected) return;

      // Right-click during an active ball drag cancels cleanly
      if (draggingBall && e.button === 2) {
        e.preventDefault();
        suppressNextContextMenuUntil = performance.now() + 350;
        releaseCapture();
        activePointerId = null;
        cancelBallDrag(true);
        return;
      }

      const wantPan = e.button === 2 || e.button === 1 || (e.button === 0 && e.shiftKey);
      if (!wantPan && e.button !== 0) return;
      e.preventDefault();

      releaseCapture();
      activePointerId = e.pointerId;
      capturedEl = vpMujoco;
      try {
        vpMujoco.setPointerCapture(e.pointerId);
      } catch (_) {}

      lastCamX = e.clientX;
      lastCamY = e.clientY;
      accDx = 0;
      accDy = 0;
      camLastSentMs = 0;

      if (wantPan) {
        pendingPickSeq = 0;
        camMode = "pan";
        vpMujoco.classList.remove("orbiting");
        vpMujoco.classList.add("panning");
        return;
      }

      // In SIM whenever the physical ball is live in the scene (on paddle OR desk), pick it directly in 3D!
      if (s.backend === "sim" && s.sim_has_ball) {
        const pt = clientToMujocoNorm(e.clientX, e.clientY);
        if (pt) {
          const seq = nextDragSeq();
          const pid = e.pointerId;
          pendingPickSeq = seq;
          const hitRes = await sendCmd("sim_pick_ball_3d", { nx: pt.nx, ny: pt.ny, drag_seq: seq }, { silent: true });
          // Guard against quick click/release race before async pick resolved!
          if (pendingPickSeq !== seq || activePointerId !== pid) {
            if (hitRes && hitRes.ok && hitRes.hit) {
              sendCmd("sim_drag_ball_3d", { action: "cancel", park: false, drag_seq: seq }, { silent: true });
            }
            return;
          }
          pendingPickSeq = 0;
          if (hitRes && hitRes.ok && hitRes.hit) {
            startBallDrag(lastCamX, lastCamY, false, seq);
            return;
          }
        }
      }

      if (activePointerId !== e.pointerId) return;
      camMode = "orbit";
      vpMujoco.classList.remove("panning");
      vpMujoco.classList.add("orbiting");
    });

    vpMujoco.addEventListener("dblclick", (e) => {
      if (e.target.closest("button")) return;
      const s = getLastState();
      if (s && s.connected) {
        document.querySelectorAll("#camPresetBar button[data-cam-preset]").forEach((b) => {
          b.classList.toggle("active", b.dataset.camPreset === "default");
        });
        sendCmd("sim_camera_orbit", { reset: true });
      }
    });

    vpMujoco.addEventListener(
      "wheel",
      (e) => {
        const s = getLastState();
        if (!s || !s.connected) return;
        e.preventDefault();
        if (draggingBall) {
          syncDropHeightUI(getDropHeight() + (e.deltaY < 0 ? 10 : -10));
          if (lastDragPt) sendDragMove(lastDragPt.nx, lastDragPt.ny, activeDragSeq);
          return;
        }
        sendCmd("sim_camera_orbit", { d_distance: e.deltaY > 0 ? 0.05 : -0.05 }, { silent: true });
      },
      { passive: false }
    );
  }

  window.addEventListener("contextmenu", (e) => {
    if (draggingBall || performance.now() < suppressNextContextMenuUntil) {
      e.preventDefault();
      if (draggingBall) {
        releaseCapture();
        activePointerId = null;
        cancelBallDrag(true);
      }
    }
  });

  window.addEventListener("pointermove", (e) => {
    if (activePointerId !== null && e.pointerId !== activePointerId) return;
    if (pendingPickSeq !== 0) {
      lastCamX = e.clientX;
      lastCamY = e.clientY;
      return;
    }
    if (draggingBall) {
      // Chorded right-click while holding left button fires pointermove with (buttons & 2), NOT pointerdown!
      if ((e.buttons & 2) !== 0) {
        suppressNextContextMenuUntil = performance.now() + 350;
        releaseCapture();
        activePointerId = null;
        cancelBallDrag(true);
        return;
      }
      if (e.buttons === 0) {
        releaseCapture();
        activePointerId = null;
        finishBallDrag(e.clientX, e.clientY);
        return;
      }
      updateBallDrag(e.clientX, e.clientY);
      return;
    }
    if (camMode === "none") return;
    if (e.buttons === 0) {
      releaseCapture();
      activePointerId = null;
      endCameraDrag(true);
      return;
    }
    accDx += e.clientX - lastCamX;
    accDy += e.clientY - lastCamY;
    lastCamX = e.clientX;
    lastCamY = e.clientY;
    flushCameraDelta(false);
  });

  window.addEventListener("pointerup", (e) => {
    if (activePointerId !== null && e.pointerId !== activePointerId) return;
    releaseCapture();
    activePointerId = null;
    pendingPickSeq = 0;
    if (draggingBall) {
      finishBallDrag(e.clientX, e.clientY);
    }
    endCameraDrag(true);
  });

  window.addEventListener("pointercancel", (e) => {
    if (activePointerId !== null && e.pointerId !== activePointerId) return;
    releaseCapture();
    activePointerId = null;
    pendingPickSeq = 0;
    if (draggingBall) {
      cancelBallDrag(dragFromDock);
    }
    endCameraDrag(false);
  });

  window.addEventListener("blur", () => {
    releaseCapture();
    activePointerId = null;
    pendingPickSeq = 0;
    if (draggingBall) {
      cancelBallDrag(dragFromDock);
    }
    endCameraDrag(false);
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && draggingBall) {
      releaseCapture();
      activePointerId = null;
      pendingPickSeq = 0;
      cancelBallDrag(dragFromDock);
    }
  });
}
