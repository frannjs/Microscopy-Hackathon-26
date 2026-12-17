/* ==========================================================================
   AISCIA / SPARE — Low-Dose SEM Evaluator
   ========================================================================== */

const DATA = window.SPARE_DATA;

const REPOS = {
  p1: { url: "https://github.com/frannjs/Microscopy-Hackathon-26", api: "https://api.github.com/repos/frannjs/Microscopy-Hackathon-26" },
  p2: { url: "https://github.com/frannjs/Microscopy-Hackathon-26", api: "https://api.github.com/repos/frannjs/Microscopy-Hackathon-26" },
};

const starCache = {};

let state = {
  pattern: "p2",
  activeEval: null,
  viewMode: "curtain",
  inspectorTab: "overview",
  benchTab: "p2_pareto",
  splitPct: 50,
  showPins: true,
  showLoupe: true,
  injectMode: false,
  injectedDefects: [],
  liveServer: false,
  liveLeaderboards: null,
  selectedSlots500: [],
  selectedSlots1k: [2, 4, 6, 8, 10, 12, 14, 16],
  profileRow: 108,
  probeX: null,
  probeY: null,
  probeLocked: false,
  burstFrames: [],
  burstIdx: 0,
  playTimer: null,
};

const pixelBuffers = { raw: null, recon: null, ref: null };

let _activeDragHandler = null;
let _activeTouchMoveHandler = null;
window.addEventListener("mouseup", () => { _activeDragHandler = null; });
window.addEventListener("mousemove", e => { if (_activeDragHandler) _activeDragHandler(e); });
window.addEventListener("touchend", () => { _activeTouchMoveHandler = null; });
window.addEventListener("touchmove", e => { if (_activeTouchMoveHandler && e.touches.length) _activeTouchMoveHandler(e); }, { passive: true });

const CAPTIONS = {
  p1_1x500: "<code>1× 500V [1]</code> · SSIM 0.9874 vs 5×1kV mean (0.9998 vs 11-frame reference); defect localized at <code>[44, 40]</code>.",
  p1_2x500: "<code>2× 500V [1,2]</code> · Two low-voltage frames; matches single-frame reconstruction accuracy.",
  p1_3x500_a: "<code>Split A · 3× 500V [1,3,5]</code> · Odd-slot disjoint cross-validation split.",
  p1_3x500_b: "<code>Split B · 3× 500V [2,4,6]</code> · Even-slot disjoint split; 0.00 px defect shift vs Split A.",
  p1_6x500: "<code>6× 500V [1..6]</code> · Full 500 V stack baseline.",
  p1_1x1k: "<code>1× 1kV [1]</code> · Single 1 kV acquisition (2.0× beam cost).",
  p1_mix: "<code>1× 500V + 1× 1kV</code> · Inverse-variance weighted multi-voltage fusion.",
  p1_5x1k: "<code>5× 1kV [1..5]</code> · Full 1 kV empirical reference stack.",
  p2_8f_even: "<code>even8 [2,4,6,8,10,12,14,16]</code> · Clean SSIM 0.9628 vs 17f ref (sim64 0.6231, disj64U 0.6061), 0 FPs (+0.95σ).",
  p2_8f_odd: "<code>odd8 [1,3,5,7,9,11,13,15]</code> · Disjoint 8-frame split. Clean SSIM 0.9634 (sim64 0.6251), 0 FPs (+0.66σ).",
  p2_8f_spcd: "<code>spcd8 [1,3,5,8,10,12,15,17]</code> · Full-burst 8-frame span. Clean SSIM 0.9654 (sim64 0.6250), 0 FPs (+0.87σ).",
  p2_6f: "<code>6f [2,5,8,11,14,16]</code> · 25% lower dose than 8f. Clean SSIM 0.9399, 0 FPs (+0.92σ).",
  p2_4f_spaced: "<code>4f spaced [2,6,10,14]</code> · 50% lower dose, drift-centered, Clean SSIM 0.9239, 0 FPs (+0.65σ).",
  p2_4f_early: "<code>4f early [1,2,3,4]</code> · Early-burst 4-frame control with +0.58 px lateral drift offset, 0 FPs.",
  p2_2f: "<code>2f [2,10]</code> · 2-frame low-dose test (Clean SSIM 0.8642, sim64 0.5823, 0 FPs).",
  p2_1f: "<code>1f [1]</code> · Single 1 kV scan (σ=0.40 correlated scanline noise, 27.8% hard clipping), 0 FPs (+0.83σ) under v8.",
  p2_synth_def: "<code>Synthetic +3 Defects (8f)</code> · Dashed teal boxes = ground truth; red circles = detected coordinates (8 px tolerance).",
  p2_synth_nonper: "<code>Synthetic Granular (8f)</code> · Non-periodic texture stress test (0 GT defects, 0 FPs).",
};

const SHORT_LABELS = {
  p1_1x500: "1× 500V [1]",
  p1_2x500: "2× 500V [1, 2]",
  p1_3x500_a: "Split A · 3× 500V",
  p1_3x500_b: "Split B · 3× 500V",
  p1_6x500: "6× 500V [1..6]",
  p1_1x1k: "1× 1kV [1]",
  p1_mix: "1× 500V + 1× 1kV",
  p1_5x1k: "5× 1kV [1..5]",
  p2_8f_even: "even8 · 8× 1kV",
  p2_8f_odd: "odd8 · 8× 1kV",
  p2_8f_spcd: "spcd8 · 8× 1kV",
  p2_6f: "6× 1kV (-25% dose)",
  p2_4f_spaced: "4× 1kV spaced",
  p2_4f_early: "4× 1kV early [1..4]",
  p2_2f: "2× 1kV [2, 10]",
  p2_1f: "1× 1kV [1]",
  p2_synth_def: "Synth · +3 defects",
  p2_synth_nonper: "Synth · granular",
};

async function init() {
  if (!DATA) {
    document.body.innerHTML = "<div style='padding:32px;font-family:monospace;'>Missing assets/manifest.js. Run: python3 evaluator/build_data.py</div>";
    return;
  }
  document.getElementById("footerMeta").textContent = `Built ${DATA.generated_at || "local"} · NumPy + SciPy`;
  await checkLiveEngine();
  wireSectionNavObserver();
  setPattern("p2");
  if (state.liveServer) {
    fetchLiveLeaderboard(false);
  }
}

function wireSectionNavObserver() {
  const links = Array.from(document.querySelectorAll('.top-nav a[href^="#"]'));
  const setActive = id => {
    links.forEach(a => a.classList.toggle("active", a.getAttribute("href") === "#" + id));
  };
  links.forEach(a => {
    a.addEventListener("click", () => setActive(a.getAttribute("href").slice(1)));
  });
  if ("IntersectionObserver" in window) {
    const obs = new IntersectionObserver(entries => {
      entries.forEach(e => {
        if (e.isIntersecting) setActive(e.target.id);
      });
    }, { rootMargin: "-25% 0px -60% 0px", threshold: 0.05 });
    ["workbench", "validation", "burst"].forEach(id => {
      const el = document.getElementById(id);
      if (el) obs.observe(el);
    });
  }
}

async function updateGithubButton(pattern) {
  const repo = REPOS[pattern];
  const btn = document.getElementById("githubBtn");
  const starsEl = document.getElementById("githubStars");
  if (!btn || !repo) return;
  btn.href = repo.url;
  if (starCache[pattern] !== undefined) {
    if (starCache[pattern] !== null) {
      starsEl.textContent = String(starCache[pattern]);
      starsEl.style.display = "inline";
    } else {
      starsEl.style.display = "none";
    }
    return;
  }
  starsEl.style.display = "none";
  try {
    const r = await fetch(repo.api, { headers: { Accept: "application/vnd.github+json" } });
    if (!r.ok) { starCache[pattern] = null; return; }
    const d = await r.json();
    if (typeof d.stargazers_count === "number") {
      starCache[pattern] = d.stargazers_count;
      if (state.pattern === pattern) {
        starsEl.textContent = String(d.stargazers_count);
        starsEl.style.display = "inline";
      }
    } else {
      starCache[pattern] = null;
    }
  } catch (_) {
    starCache[pattern] = null;
  }
}

async function fetchLiveLeaderboard(force = false) {
  if (!state.liveServer) {
    if (force) {
      showToast("Start evaluator/server.py locally to refresh live standings.", false);
      hideToast(2200);
    }
    return;
  }
  const btn = document.getElementById("btnRefreshLb");
  if (btn) btn.disabled = true;
  if (force) showToast("Fetching live standings from challenge.aiscia.com…", true);
  try {
    const r = await fetch(`/api/leaderboard${force ? "?force=1" : ""}`, { cache: "no-store" });
    if (!r.ok) throw new Error("HTTP " + r.status);
    state.liveLeaderboards = await r.json();
    renderBenchmarkStage();
    if (force) {
      const p1n = state.liveLeaderboards.p1?.count ?? 0;
      const p2n = state.liveLeaderboards.p2?.count ?? 0;
      showToast(`Standings updated · P1: ${p1n} · P2: ${p2n}`, false);
      hideToast(2200);
    }
  } catch (err) {
    if (force) {
      showToast("Leaderboard refresh failed: " + err.message, false);
      hideToast(2600);
    }
  } finally {
    if (btn) btn.disabled = false;
  }
}

async function checkLiveEngine() {
  if (location.protocol === "file:") {
    state.liveServer = false;
    updateLiveComposerUI();
    return;
  }
  try {
    const r = await fetch("/api/health", { cache: "no-store" });
    state.liveServer = r.ok;
  } catch (_) {
    state.liveServer = false;
  }
  updateLiveComposerUI();
}

function updateLiveComposerUI() {
  const btn = document.getElementById("runLiveBtn");
  const hint = document.getElementById("liveComposerHint");
  const injBtn = document.getElementById("btnInjectMode");
  if (state.liveServer) {
    btn.disabled = false;
    hint.innerHTML = "Local <code>run.py</code> server connected.";
    injBtn.style.display = state.pattern === "p2" ? "inline-flex" : "none";
  } else {
    btn.disabled = true;
    hint.innerHTML = "Run <code>evaluator/server.py</code> for custom slots.";
    injBtn.style.display = "none";
  }
}

function showToast(msg, spinning = true) {
  const t = document.getElementById("liveToast");
  document.getElementById("toastText").textContent = msg;
  document.getElementById("toastSpinner").style.display = spinning ? "inline-block" : "none";
  t.classList.add("show");
}

function hideToast(delay = 0) {
  setTimeout(() => document.getElementById("liveToast").classList.remove("show"), delay);
}

// ============================================================================
// Pattern Switching
// ============================================================================
function setPattern(p) {
  stopPlay();
  state.pattern = p;
  state.splitPct = 50;
  state.injectMode = false;
  state.injectedDefects = [];
  document.getElementById("injectBar").style.display = "none";
  document.getElementById("btnInjectMode").classList.remove("active");

  document.getElementById("sw-p1").classList.toggle("active", p === "p1");
  document.getElementById("sw-p2").classList.toggle("active", p === "p2");
  document.getElementById("sw-p1").setAttribute("aria-selected", p === "p1");
  document.getElementById("sw-p2").setAttribute("aria-selected", p === "p2");

  const cfg = DATA[p];
  state.burstFrames = [...cfg.frames_500v, ...cfg.frames_1kv];
  state.burstIdx = 0;

  document.getElementById("headerSpec").textContent =
    p === "p1" ? "64×64 · 6×500V + 5×1kV" : "216×720 · 17×1kV";

  document.getElementById("slotGroup500Wrap").style.display = p === "p1" ? "block" : "none";
  document.getElementById("cost1kLabel").textContent = p === "p1" ? "2.0×" : "1.0×";

  updateGithubButton(p);
  updateLiveComposerUI();
  renderPresetList();
  selectPreset(cfg.default_preset);
  renderContactSheet();
  renderDriftChart();
  jumpFrame(0);
  renderPatternValidationShell();
}

// ============================================================================
// Left Rail: Presets & Frame Composer
// ============================================================================
function renderPresetList() {
  const presets = Object.values(DATA[state.pattern].presets);
  document.getElementById("presetCountTag").textContent = presets.length;
  document.getElementById("presetList").innerHTML = presets.map(ev => {
    const isDemo = ev.mode && ev.mode !== "real";
    const ssimDisp = ev.pattern === "p2" && ev.mode === "real"
      ? `sim64 ${ev.metrics.ssim_vs_ref64_g15.toFixed(3)}`
      : `SSIM ${ev.metrics.ssim_vs_ref.toFixed(3)}`;
    const defDisp = ev.f1_stats ? `F1 ${ev.f1_stats.f1.toFixed(2)}` : `${ev.defects.length} def`;
    const label = SHORT_LABELS[ev.preset_id] || ev.preset_name;
    const tag = isDemo ? "synth" : `${ev.total_frames}f`;

    return `
      <button class="preset-item" data-id="${ev.preset_id}" title="${ev.preset_name}" onclick="selectPreset('${ev.preset_id}')">
        <div class="preset-top">
          <span class="preset-title">${label}</span>
          <span class="preset-tag">${tag}</span>
        </div>
        <div class="preset-sub">${ssimDisp} · ${defDisp}</div>
      </button>
    `;
  }).join("");
}

function selectPreset(id) {
  const ev = DATA[state.pattern].presets[id];
  if (ev) loadEval(ev, id);
}

function loadEval(ev, activePresetId = null) {
  state.activeEval = ev;
  state.selectedSlots500 = [...(ev.slots_500v || [])];
  state.selectedSlots1k = [...(ev.slots_1kv || [])];
  state.probeLocked = false;
  const [h, w] = ev.shape;
  state.profileRow = ev.defects && ev.defects.length ? ev.defects[0][1] : Math.floor(h / 2);
  state.probeX = ev.defects && ev.defects.length ? ev.defects[0][0] : Math.floor(w / 2);
  state.probeY = state.profileRow;

  document.querySelectorAll("#presetList .preset-item").forEach(el => {
    el.classList.toggle("active", el.dataset.id === activePresetId);
  });

  const slider = document.getElementById("profileRowSlider");
  slider.max = h - 1;
  slider.value = state.profileRow;
  document.getElementById("hudLockHint").textContent = "Hover to probe · Click to lock";

  renderSlotComposer();
  decodePixelBuffers(ev).then(() => {
    renderStage();
    renderInspector();
    updateLoupeAndHud(state.probeX, state.probeY);
    renderProfileChart();
  });
}

function renderSlotComposer() {
  const isP1 = state.pattern === "p1";
  const max500 = isP1 ? 6 : 0;
  const max1k = isP1 ? 5 : 17;

  if (isP1) {
    document.getElementById("slotGrid500").innerHTML = Array.from({ length: max500 }, (_, i) => {
      const s = i + 1;
      const sel = state.selectedSlots500.includes(s);
      return `<button class="slot-btn v500 ${sel ? "selected" : ""}" onclick="toggleSlot('500v', ${s})">${s}</button>`;
    }).join("");
    document.getElementById("cnt500").textContent = `${state.selectedSlots500.length}`;
  }

  document.getElementById("slotGrid1k").innerHTML = Array.from({ length: max1k }, (_, i) => {
    const s = i + 1;
    const sel = state.selectedSlots1k.includes(s);
    return `<button class="slot-btn ${sel ? "selected" : ""}" onclick="toggleSlot('1kv', ${s})">${s}</button>`;
  }).join("");
  document.getElementById("cnt1k").textContent = `${state.selectedSlots1k.length}`;

  const total = state.selectedSlots500.length + state.selectedSlots1k.length;
  document.getElementById("slotBudgetLabel").textContent = `${total} / 8`;
  const fill = document.getElementById("slotBudgetFill");
  fill.style.width = `${Math.min(100, (total / 8) * 100)}%`;
  fill.classList.toggle("over", total > 8 || total === 0);
}

function toggleSlot(voltage, slot) {
  const arr = voltage === "500v" ? state.selectedSlots500 : state.selectedSlots1k;
  const idx = arr.indexOf(slot);
  if (idx >= 0) {
    arr.splice(idx, 1);
  } else {
    const total = state.selectedSlots500.length + state.selectedSlots1k.length;
    if (total >= 8) {
      showToast("Maximum 8 total frames allowed per evaluation.", false);
      hideToast(2000);
      return;
    }
    arr.push(slot);
    arr.sort((a, b) => a - b);
  }
  renderSlotComposer();
}

async function runLiveCustom() {
  if (!state.liveServer) return;
  const total = state.selectedSlots500.length + state.selectedSlots1k.length;
  if (total === 0) {
    showToast("Select at least 1 frame slot.", false);
    hideToast(1800);
    return;
  }
  const btn = document.getElementById("runLiveBtn");
  btn.disabled = true;
  document.getElementById("runLiveBtnText").textContent = "Running…";
  showToast(`Running ${state.pattern.toUpperCase()} run.py on ${total} frame(s)…`, true);
  try {
    const resp = await fetch("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pattern: state.pattern,
        slots_500v: state.selectedSlots500,
        slots_1kv: state.selectedSlots1k,
        mode: "real",
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Evaluation failed");
    loadEval(data, null);
    showToast(`Completed in ${(data.metrics.runtime_ms / 1000).toFixed(2)}s · ${data.defects.length} defect(s)`, false);
    hideToast(2400);
  } catch (err) {
    showToast("Error: " + err.message, false);
    hideToast(3000);
  } finally {
    btn.disabled = false;
    document.getElementById("runLiveBtnText").textContent = "Run run.py";
  }
}

// ============================================================================
// Offscreen Pixel Buffer Decoder
// ============================================================================
function loadImageToBuffer(src) {
  return new Promise(resolve => {
    const img = new Image();
    img.onload = () => {
      const c = document.createElement("canvas");
      c.width = img.naturalWidth;
      c.height = img.naturalHeight;
      const ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(img, 0, 0);
      const imgData = ctx.getImageData(0, 0, c.width, c.height).data;
      resolve({ canvas: c, ctx, data: imgData, w: c.width, h: c.height });
    };
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

async function decodePixelBuffers(ev) {
  const [raw, recon, ref] = await Promise.all([
    loadImageToBuffer(ev.raw_mean_b64),
    loadImageToBuffer(ev.recon_b64),
    loadImageToBuffer(ev.ref_b64),
  ]);
  pixelBuffers.raw = raw;
  pixelBuffers.recon = recon;
  pixelBuffers.ref = ref;
}

function readGray(buf, x, y) {
  if (!buf) return 0;
  const cx = Math.max(0, Math.min(buf.w - 1, Math.round(x)));
  const cy = Math.max(0, Math.min(buf.h - 1, Math.round(y)));
  return buf.data[(cy * buf.w + cx) * 4] / 255.0;
}

// ============================================================================
// Center Optical Stage
// ============================================================================
function setViewMode(mode) {
  state.viewMode = mode;
  document.querySelectorAll(".mode-tabs button").forEach(b => {
    b.classList.toggle("active", b.dataset.view === mode);
  });
  const isFft = mode === "fft";
  document.getElementById("chipPins").classList.toggle("dimmed", isFft);
  document.getElementById("chipLoupe").classList.toggle("dimmed", isFft);
  document.getElementById("loupeDock").style.display = (!isFft && state.showLoupe) ? "grid" : "none";
  renderStage();
}

function onTogglePins() {
  state.showPins = document.getElementById("chkPins").checked;
  document.getElementById("chipPins").classList.toggle("active", state.showPins);
  renderStage();
}

function onToggleLoupe() {
  state.showLoupe = document.getElementById("chkLoupe").checked;
  document.getElementById("chipLoupe").classList.toggle("active", state.showLoupe);
  document.getElementById("loupeDock").style.display = state.showLoupe ? "grid" : "none";
}

function buildOverlaySvg(ev, showPreds = true, showGt = true, showScanline = true) {
  const [h, w] = ev.shape;
  const r = ev.tol_px;
  const sw = w > 200 ? 1.8 : 0.95;
  const out = [];

  if (showScanline) {
    out.push(`<line x1="0" y1="${state.profileRow + 0.5}" x2="${w}" y2="${state.profileRow + 0.5}" stroke="rgba(100, 181, 246, 0.58)" stroke-width="${w > 200 ? 1.0 : 0.5}" stroke-dasharray="4,3"/>`);
  }

  if (state.injectMode && state.injectedDefects.length) {
    state.injectedDefects.forEach(d => {
      const col = d.amp >= 0 ? "#64B5F6" : "#FDE68A";
      out.push(`<circle cx="${d.x}" cy="${d.y}" r="${d.radius + 2}" fill="none" stroke="${col}" stroke-width="${sw}" stroke-dasharray="2.5,2"/>`);
      out.push(`<circle cx="${d.x}" cy="${d.y}" r="1.5" fill="${col}"/>`);
    });
  }

  if (state.showPins) {
    if (showGt && ev.gt_defects) {
      ev.gt_defects.forEach(([gx, gy]) => {
        out.push(`<rect x="${gx - r}" y="${gy - r}" width="${2 * r}" height="${2 * r}" fill="none" stroke="#14B8A6" stroke-width="${sw}" stroke-dasharray="3.5,2.2"/>`);
      });
    }
    if (showPreds && ev.defects) {
      ev.defects.forEach(([px, py]) => {
        out.push(`<circle cx="${px}" cy="${py}" r="${r}" fill="rgba(220, 38, 38, 0.14)" stroke="#EF4444" stroke-width="${sw}"/>`);
        const arm = w > 200 ? 4.5 : 2.2;
        out.push(`<line x1="${px - arm}" y1="${py}" x2="${px + arm}" y2="${py}" stroke="#EF4444" stroke-width="${sw}"/>`);
        out.push(`<line x1="${px}" y1="${py - arm}" x2="${px}" y2="${py + arm}" stroke="#EF4444" stroke-width="${sw}"/>`);
      });
    }
  }

  if (!out.length) return "";
  return `<svg class="overlay-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">${out.join("")}</svg>`;
}

function renderStage() {
  const ev = state.activeEval;
  if (!ev) return;
  const mount = document.getElementById("stageMount");
  const isP1 = ev.pattern === "p1";
  const pixCls = isP1 ? "pixelated" : "";
  const widthCss = isP1 ? "292px" : "100%";
  const stackCls = isP1 ? "" : "stacked";

  if (state.viewMode === "curtain") {
    const leftTag = ev.total_frames === 1 ? "RAW (1f)" : `RAW AVG (${ev.total_frames}f)`;
    mount.innerHTML = `
      <div class="curtain-frame ${pixCls} ${state.injectMode ? "inject-cursor" : ""}" id="curtainBox" style="width:${widthCss}; max-width:740px;">
        <img src="${ev.recon_b64}" alt="Reconstructed SEM scan" />
        <div class="curtain-left-layer" id="curtainLeft" style="clip-path:inset(0 ${100 - state.splitPct}% 0 0);">
          <img src="${ev.raw_mean_b64}" alt="Raw SEM scan" />
        </div>
        ${buildOverlaySvg(ev, true, true, true)}
        <div class="curtain-divider" id="curtainDivider" style="left:${state.splitPct}%;">
          <div class="curtain-handle">↔</div>
        </div>
        <div class="viewport-tag left ${state.splitPct < 20 ? "hidden-tag" : ""}" id="tagLeft">${leftTag}</div>
        <div class="viewport-tag right ${state.splitPct > 80 ? "hidden-tag" : ""}" id="tagRight">RECONSTRUCTED</div>
      </div>
    `;
    wireCurtainInteractions();
  } else if (state.viewMode === "side") {
    mount.innerHTML = `
      <div class="dual-view ${stackCls}" style="max-width:${isP1 ? "620px" : "740px"};">
        <div class="dual-card ${pixCls}" data-probe="1">
          <img src="${ev.raw_mean_b64}" alt="Raw input" />
          ${buildOverlaySvg(ev, false, true, true)}
          <span class="dual-cap">RAW (${ev.total_frames}f)</span>
        </div>
        <div class="dual-card ${pixCls}" data-probe="1">
          <img src="${ev.recon_b64}" alt="Reconstructed output" />
          ${buildOverlaySvg(ev, true, true, true)}
          <span class="dual-cap">RECONSTRUCTED (${ev.pattern === "p1" ? "v3" : "v8"})</span>
        </div>
      </div>
    `;
    wireDualProbing();
  } else if (state.viewMode === "matrix") {
    mount.innerHTML = `
      <div class="dual-view" style="max-width:${isP1 ? "540px" : "100%"};">
        <div class="dual-card ${pixCls}" data-probe="1">
          <img src="${ev.raw_mean_b64}" alt="Raw input" />
          <span class="dual-cap">01 · RAW (${ev.total_frames}f · ${ev.metrics.clip_total_pct.toFixed(1)}% clip)</span>
        </div>
        <div class="dual-card ${pixCls}" data-probe="1">
          <img src="${ev.recon_b64}" alt="Reconstructed" />
          ${buildOverlaySvg(ev, true, true, false)}
          <span class="dual-cap">02 · RECON (${ev.defects.length} def)</span>
        </div>
        <div class="dual-card ${pixCls}" data-probe="1">
          <img src="${ev.diff_b64}" alt="Residual" />
          <span class="dual-cap">03 · RESIDUAL (NOISE + TOBIT BIAS)</span>
        </div>
        <div class="dual-card ${pixCls}" data-probe="1">
          <img src="${ev.ref_b64}" alt="Reference" />
          ${ev.gt_defects ? buildOverlaySvg(ev, false, true, false) : ""}
          <span class="dual-cap">04 · REF (${ev.mode === "real" ? "EMPIRICAL" : "GT"})</span>
        </div>
      </div>
    `;
    wireDualProbing();
  } else if (state.viewMode === "noise") {
    mount.innerHTML = `
      <div class="dual-view ${stackCls}" style="max-width:${isP1 ? "620px" : "740px"};">
        <div class="dual-card ${pixCls}" data-probe="1">
          <img src="${ev.recon_b64}" alt="Reconstructed" />
          ${buildOverlaySvg(ev, true, true, true)}
          <span class="dual-cap">RECONSTRUCTED</span>
        </div>
        <div class="dual-card ${pixCls}" data-probe="1">
          <img src="${ev.diff_b64}" alt="Residual" />
          <span class="dual-cap">RAW − CLEAN (SCANLINE NOISE + TOBIT BIAS)</span>
        </div>
      </div>
    `;
    wireDualProbing();
  } else if (state.viewMode === "clip") {
    mount.innerHTML = `
      <div class="dual-view ${stackCls}" style="max-width:${isP1 ? "620px" : "740px"};">
        <div class="dual-card ${pixCls}" data-probe="1">
          <img src="${ev.clip_map_b64}" alt="Censoring map" />
          <span class="dual-cap">CLIPPED · 0.0 (${ev.metrics.clip0_pct.toFixed(1)}%) · 1.0 (${ev.metrics.clip1_pct.toFixed(1)}%)</span>
        </div>
        <div class="dual-card ${pixCls}" data-probe="1">
          <img src="${ev.recon_b64}" alt="Tobit-EM reconstructed" />
          ${buildOverlaySvg(ev, true, true, false)}
          <span class="dual-cap">TOBIT-EM RECONSTRUCTION</span>
        </div>
      </div>
    `;
    wireDualProbing();
  } else if (state.viewMode === "fft") {
    mount.innerHTML = `
      <div class="dual-view ${stackCls}" style="max-width:${isP1 ? "620px" : "740px"};">
        <div class="dual-card">
          <img src="${ev.fft_raw_b64}" alt="Raw 2D FFT" />
          <span class="dual-cap">RAW 2D FFT (LOG MAGNITUDE)</span>
        </div>
        <div class="dual-card">
          <img src="${ev.fft_recon_b64}" alt="Recon 2D FFT" />
          <span class="dual-cap">RECONSTRUCTED 2D FFT</span>
        </div>
      </div>
    `;
  }

  document.getElementById("scenarioCaption").innerHTML =
    CAPTIONS[ev.preset_id] ||
    `<code>${ev.preset_name}</code> · Executed live via <code>run.py</code> (${ev.total_frames}f, ${(ev.metrics.runtime_ms / 1000).toFixed(2)}s).`;
}

function wireCurtainInteractions() {
  const box = document.getElementById("curtainBox");
  if (!box) return;
  let startX = 0;
  let moved = false;

  const getImgCoords = (clientX, clientY) => {
    const r = box.getBoundingClientRect();
    const [h, w] = state.activeEval.shape;
    const x = Math.max(0, Math.min(w - 1, Math.floor(((clientX - r.left) / r.width) * w)));
    const y = Math.max(0, Math.min(h - 1, Math.floor(((clientY - r.top) / r.height) * h)));
    return { x, y, pct: Math.max(0, Math.min(100, ((clientX - r.left) / r.width) * 100)) };
  };

  const applySplit = pct => {
    const clamped = Math.max(5, Math.min(95, pct));
    state.splitPct = clamped;
    const left = document.getElementById("curtainLeft");
    const div = document.getElementById("curtainDivider");
    const tagL = document.getElementById("tagLeft");
    const tagR = document.getElementById("tagRight");
    if (left) left.style.clipPath = `inset(0 ${100 - clamped}% 0 0)`;
    if (div) div.style.left = clamped + "%";
    if (tagL) tagL.classList.toggle("hidden-tag", clamped < 20);
    if (tagR) tagR.classList.toggle("hidden-tag", clamped > 80);
  };

  box.addEventListener("mousedown", e => {
    if (state.injectMode) {
      const { x, y } = getImgCoords(e.clientX, e.clientY);
      placeInjectedDefect(x, y);
      return;
    }
    startX = e.clientX;
    moved = false;
    _activeDragHandler = ev => {
      if (Math.abs(ev.clientX - startX) > 4) {
        moved = true;
        const { pct } = getImgCoords(ev.clientX, ev.clientY);
        applySplit(pct);
      }
    };
  });

  box.addEventListener("mousemove", e => {
    if (!state.probeLocked && !_activeDragHandler) {
      const { x, y } = getImgCoords(e.clientX, e.clientY);
      updateLoupeAndHud(x, y);
    }
  });

  box.addEventListener("click", e => {
    if (state.injectMode || moved) return;
    const { x, y } = getImgCoords(e.clientX, e.clientY);
    lockProbeAt(x, y);
  });

  box.addEventListener("touchstart", e => {
    if (state.injectMode) return;
    const { pct } = getImgCoords(e.touches[0].clientX, e.touches[0].clientY);
    applySplit(pct);
    _activeTouchMoveHandler = ev => {
      const { pct: p } = getImgCoords(ev.touches[0].clientX, ev.touches[0].clientY);
      applySplit(p);
    };
  }, { passive: true });
}

function wireDualProbing() {
  document.querySelectorAll('.dual-card[data-probe="1"]').forEach(card => {
    const getCoords = (cx, cy) => {
      const r = card.getBoundingClientRect();
      const [h, w] = state.activeEval.shape;
      return {
        x: Math.max(0, Math.min(w - 1, Math.floor(((cx - r.left) / r.width) * w))),
        y: Math.max(0, Math.min(h - 1, Math.floor(((cy - r.top) / r.height) * h))),
      };
    };
    card.addEventListener("mousemove", e => {
      if (!state.probeLocked) {
        const { x, y } = getCoords(e.clientX, e.clientY);
        updateLoupeAndHud(x, y);
      }
    });
    card.addEventListener("click", e => {
      const { x, y } = getCoords(e.clientX, e.clientY);
      if (state.injectMode) placeInjectedDefect(x, y);
      else lockProbeAt(x, y);
    });
  });
}

function lockProbeAt(x, y) {
  state.probeX = x;
  state.probeY = y;
  state.profileRow = y;
  state.probeLocked = true;
  document.getElementById("profileRowSlider").value = y;
  updateLoupeAndHud(x, y);
  renderProfileChart();
  renderStage();
  document.getElementById("hudLockHint").innerHTML = `Locked <b>[${x}, ${y}]</b> · <a href="#" onclick="unlockProbe(event)" style="color:#93C5FD;">Unlock</a>`;
}

function unlockProbe(e) {
  if (e) e.preventDefault();
  state.probeLocked = false;
  document.getElementById("hudLockHint").textContent = "Hover to probe · Click to lock";
}

function setProfileRow(y) {
  state.profileRow = y;
  renderProfileChart();
  renderStage();
}

function updateLoupeAndHud(x, y) {
  if (x == null || y == null || !pixelBuffers.recon) return;
  const vRaw = readGray(pixelBuffers.raw, x, y);
  const vRec = readGray(pixelBuffers.recon, x, y);
  const vRef = readGray(pixelBuffers.ref, x, y);
  const delta = vRec - vRaw;

  document.getElementById("hudXY").textContent = `[${x}, ${y}]`;
  document.getElementById("hudRaw").textContent = vRaw.toFixed(3);
  document.getElementById("hudRecon").textContent = vRec.toFixed(3);
  const diffEl = document.getElementById("hudDiff");
  diffEl.textContent = (delta >= 0 ? "+" : "") + delta.toFixed(3);
  diffEl.className = delta >= 0 ? "pos" : "neg";
  document.getElementById("hudRef").textContent = vRef.toFixed(3);

  const drawZoom = (canvasId, buf) => {
    const c = document.getElementById(canvasId);
    if (!c || !buf) return;
    const ctx = c.getContext("2d");
    ctx.imageSmoothingEnabled = false;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, 112, 112);
    const patch = state.pattern === "p1" ? 18 : 28;
    const half = Math.floor(patch / 2);
    const sx = Math.max(0, Math.min(buf.w - patch, x - half));
    const sy = Math.max(0, Math.min(buf.h - patch, y - half));
    ctx.drawImage(buf.canvas, sx, sy, patch, patch, 0, 0, 112, 112);
    const px = ((x - sx + 0.5) / patch) * 112;
    const py = ((y - sy + 0.5) / patch) * 112;
    ctx.strokeStyle = "rgba(100, 181, 246, 0.9)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(px - 8, py); ctx.lineTo(px + 8, py);
    ctx.moveTo(px, py - 8); ctx.lineTo(px, py + 8);
    ctx.stroke();
  };

  drawZoom("loupeRaw", pixelBuffers.raw);
  drawZoom("loupeRecon", pixelBuffers.recon);
  drawZoom("loupeRef", pixelBuffers.ref);

  const errRef = Math.abs(vRec - vRef);
  document.getElementById("loupeMeta").innerHTML = `
    <div class="loupe-grid-vals">
      <span>XY: <strong>[${x}, ${y}]</strong></span>
      <span>Patch: <strong>${state.pattern === "p1" ? "18×18" : "28×28"} px</strong></span>
      <span>Raw → Rec: <strong>${vRaw.toFixed(3)} → ${vRec.toFixed(3)}</strong></span>
      <span>Ref: <strong>${vRef.toFixed(3)}</strong> (|e| ${errRef.toFixed(3)})</span>
    </div>
    <span style="color:#64748B;font-size:10.5px;">${state.probeLocked ? "Locked — click elsewhere or unlock below." : "Click scan to lock loupe &amp; scanline."}</span>
  `;
}

// ============================================================================
// 1D Scanline Profile
// ============================================================================
function renderProfileChart() {
  const svg = document.getElementById("profileSvg");
  if (!svg || !pixelBuffers.recon) return;
  const w = pixelBuffers.recon.w;
  const y = Math.max(0, Math.min(pixelBuffers.recon.h - 1, state.profileRow));
  document.getElementById("profileRowTag").textContent = `y = ${y}`;

  const W = 720, H = 112, padL = 30, padR = 10, padT = 10, padB = 16;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const toPath = buf => {
    if (!buf) return "";
    const step = w > 360 ? 2 : 1;
    const pts = [];
    for (let x = 0; x < w; x += step) {
      const val = readGray(buf, x, y);
      const sx = padL + (x / Math.max(1, w - 1)) * plotW;
      const sy = padT + (1 - val) * plotH;
      pts.push(`${x === 0 ? "M" : "L"}${sx.toFixed(1)},${sy.toFixed(1)}`);
    }
    return pts.join(" ");
  };

  const grid = [0, 0.5, 1.0].map(v => {
    const gy = padT + (1 - v) * plotH;
    return `
      <line x1="${padL}" y1="${gy}" x2="${W - padR}" y2="${gy}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="${v === 0.5 ? "3,3" : ""}"/>
      <text x="${padL - 5}" y="${gy + 3}" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="9" fill="#64748B">${v.toFixed(1)}</text>
    `;
  }).join("");

  let marker = "";
  if (state.probeX != null) {
    const mx = padL + (state.probeX / Math.max(1, w - 1)) * plotW;
    marker = `<line x1="${mx.toFixed(1)}" y1="${padT}" x2="${mx.toFixed(1)}" y2="${H - padB}" stroke="rgba(37, 99, 235, 0.45)" stroke-width="1.2" stroke-dasharray="2,2"/>`;
  }

  const defMarkers = (state.activeEval.defects || [])
    .filter(([, dy]) => Math.abs(dy - y) <= state.activeEval.tol_px)
    .map(([dx]) => {
      const mx = padL + (dx / Math.max(1, w - 1)) * plotW;
      return `<rect x="${(mx - 6).toFixed(1)}" y="${padT}" width="12" height="${plotH}" fill="rgba(239, 68, 68, 0.14)"/>`;
    }).join("");

  svg.innerHTML = `
    ${grid}
    ${defMarkers}
    <path d="${toPath(pixelBuffers.raw)}" fill="none" stroke="#94A3B8" stroke-width="1.2" stroke-opacity="0.72"/>
    <path d="${toPath(pixelBuffers.ref)}" fill="none" stroke="#0F766E" stroke-width="1.5" stroke-opacity="0.88"/>
    <path d="${toPath(pixelBuffers.recon)}" fill="none" stroke="#2563EB" stroke-width="1.8"/>
    ${marker}
    <text x="${padL}" y="${H - 3}" font-family="IBM Plex Mono, monospace" font-size="8.5" fill="#64748B">x = 0</text>
    <text x="${W - padR}" y="${H - 3}" text-anchor="end" font-family="IBM Plex Mono, monospace" font-size="8.5" fill="#64748B">x = ${w - 1} px</text>
  `;
}

// ============================================================================
// Synthetic Defect Injector
// ============================================================================
function toggleInjectMode() {
  state.injectMode = !state.injectMode;
  document.getElementById("injectBar").style.display = state.injectMode ? "flex" : "none";
  document.getElementById("btnInjectMode").classList.toggle("active", state.injectMode);
  if (state.injectMode && state.viewMode !== "curtain" && state.viewMode !== "side") setViewMode("curtain");
  else renderStage();
}

function placeInjectedDefect(x, y) {
  const amp = parseFloat(document.getElementById("injPolarity").value);
  const radius = parseFloat(document.getElementById("injRadius").value) || 4.0;
  state.injectedDefects.push({ x, y, amp, radius });
  document.getElementById("injCountBadge").textContent = `${state.injectedDefects.length} placed`;
  renderStage();
}

function clearInjected() {
  state.injectedDefects = [];
  document.getElementById("injCountBadge").textContent = "0 placed";
  renderStage();
}

async function runInjectedSandbox() {
  if (!state.liveServer || !state.injectedDefects.length) {
    showToast("Click the scan to place at least 1 synthetic defect.", false);
    hideToast(2000);
    return;
  }
  const btn = document.getElementById("btnRunInjected");
  btn.disabled = true;
  showToast(`Injecting ${state.injectedDefects.length} defect(s) and running P2 v8…`, true);
  try {
    const resp = await fetch("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        pattern: "p2",
        slots_1kv: state.selectedSlots1k.length ? state.selectedSlots1k : [2, 4, 6, 8, 10, 12, 14, 16],
        mode: "synth_custom",
        custom_defects: state.injectedDefects,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "Injection run failed");
    state.injectMode = false;
    state.injectedDefects = [];
    document.getElementById("injectBar").style.display = "none";
    document.getElementById("btnInjectMode").classList.remove("active");
    loadEval(data, null);
    showToast(`F1 = ${data.f1_stats.f1.toFixed(2)} (TP=${data.f1_stats.tp}, FP=${data.f1_stats.fp})`, false);
    hideToast(2800);
  } catch (err) {
    showToast("Error: " + err.message, false);
    hideToast(3000);
  } finally {
    btn.disabled = false;
  }
}

// ============================================================================
// Right Quantitative Inspector
// ============================================================================
function setInspectorTab(tab) {
  state.inspectorTab = tab;
  document.querySelectorAll(".inspector-tabs button").forEach(b => {
    b.classList.toggle("active", b.dataset.tab === tab);
  });
  renderInspector();
}

function renderInspector() {
  const ev = state.activeEval;
  if (!ev) return;
  const body = document.getElementById("inspectorBody");
  const m = ev.metrics;
  const t = ev.telemetry || {};

  if (state.inspectorTab === "overview") {
    const isP2Real = ev.pattern === "p2" && ev.mode === "real";
    const keySsim = isP2Real ? m.ssim_vs_ref64_g15 : m.ssim_vs_ref;
    const ssimPass = keySsim >= ev.ssim_gate;
    const f1Pass = ev.f1_stats ? ev.f1_stats.f1 >= ev.f1_gate : (ev.pattern === "p2" ? ev.defects.length === 0 : ev.defects.length === 1);
    const overallPass = ssimPass && f1Pass;

    const verdictCls = overallPass ? "pass" : (ssimPass ? "warn" : "alert");
    const verdictTxt = overallPass ? "PASS" : (ssimPass ? "CHECK F1" : "BELOW GATE");
    const barScale = isP2Real ? 0.66 : 1.0;
    const fillPct = Math.min(100, (keySsim / barScale) * 100);
    const gatePct = Math.min(96, (ev.ssim_gate / barScale) * 100);

    const zMargin = (t.z_thr && t.max_z != null) ? (t.z_thr - t.max_z) : null;
    const defStatus = ev.f1_stats
      ? `F1 ${ev.f1_stats.f1.toFixed(2)}`
      : (ev.pattern === "p2" && zMargin != null
        ? (zMargin >= 0 ? `+${zMargin.toFixed(2)}σ margin` : `${zMargin.toFixed(2)}σ`)
        : `${t.max_z ? t.max_z.toFixed(1) + "σ" : "—"}`);

    let defectListHtml = "";
    if (ev.defect_cards && ev.defect_cards.length) {
      defectListHtml = `
        <div class="defect-list">
          ${ev.defect_cards.map((d, idx) => {
            const badge = d.matched === true
              ? `<span class="status-tag pass">TP · ${d.gt_dist_px}px</span>`
              : (d.matched === false ? `<span class="status-tag alert">FP</span>` : `<span class="status-tag neutral">${d.polarity}</span>`);
            return `
              <button type="button" class="defect-row" onclick="lockProbeAt(${d.x}, ${d.y})" title="Lock loupe &amp; scanline to [${d.x}, ${d.y}]">
                <canvas class="defect-crop" id="defCrop-${idx}" width="38" height="38"></canvas>
                <div class="defect-info">
                  <div class="defect-info-top">
                    <span class="defect-coord">[${d.x}, ${d.y}]</span>
                    ${badge}
                  </div>
                  <div class="defect-meta">Recon ${d.rec_val.toFixed(3)} · Δ ${d.local_delta >= 0 ? "+" : ""}${d.local_delta.toFixed(3)}</div>
                </div>
              </button>
            `;
          }).join("")}
        </div>
      `;
    } else {
      defectListHtml = `
        <div class="empty-clean">
          0 defects detected (${ev.pattern === "p2" ? `max_z ${t.max_z} / ${t.z_thr}` : "clean"}).
        </div>
      `;
    }

    body.innerHTML = `
      <div class="insp-card">
        <div class="insp-card-header">
          <span class="insp-card-title">${isP2Real ? "SSIM (sim64 G1.5)" : (ev.pattern === "p1" ? "SSIM vs 5×1kV Mean" : "SSIM vs Ground Truth")}</span>
          <span class="status-tag ${verdictCls}">${verdictTxt}</span>
        </div>
        <div class="score-hero">
          <span class="score-num tabular">${keySsim.toFixed(4)}</span>
          <span class="score-sub mono">${isP2Real ? `17f clean ${m.ssim_vs_ref.toFixed(4)}` : `gate ≥ ${ev.ssim_gate.toFixed(2)}`}</span>
        </div>
        <div class="meter-bar">
          <div class="meter-fill ${ssimPass ? "pass" : "hot"}" style="width:${fillPct.toFixed(1)}%;"></div>
          <div class="meter-gate-line" style="left:${gatePct.toFixed(1)}%;" title="Gate ${ev.ssim_gate}"></div>
        </div>
        <div class="meter-scale">
          <span>0.00</span>
          <span>gate ${ev.ssim_gate.toFixed(2)}</span>
          <span>${barScale.toFixed(2)}</span>
        </div>

        <div class="kv-grid">
          <div class="kv-box"><div class="kv-k">SSIM Gain</div><div class="kv-v pass">+${Math.max(0, m.ssim_gain).toFixed(3)}</div></div>
          <div class="kv-box"><div class="kv-k">PSNR</div><div class="kv-v">${m.psnr_vs_ref.toFixed(1)} dB</div></div>
          <div class="kv-box"><div class="kv-k">Frames / Cost</div><div class="kv-v">${ev.total_frames}f · ${m.beam_cost.toFixed(1)}×</div></div>
          <div class="kv-box"><div class="kv-k">CPU Time</div><div class="kv-v">${m.runtime_ms < 1000 ? m.runtime_ms.toFixed(0) + " ms" : (m.runtime_ms / 1000).toFixed(2) + " s"}</div></div>
        </div>
      </div>

      <div class="insp-card">
        <div class="insp-card-header">
          <span class="insp-card-title">Detected Defects (${ev.defects.length})</span>
          <span class="mono" style="font-size:11px; color:var(--muted);">${defStatus}</span>
        </div>
        ${defectListHtml}
      </div>
    `;

    if (ev.defect_cards && pixelBuffers.recon) {
      ev.defect_cards.forEach((d, idx) => {
        const c = document.getElementById(`defCrop-${idx}`);
        if (!c) return;
        const ctx = c.getContext("2d");
        ctx.imageSmoothingEnabled = false;
        const p = ev.pattern === "p1" ? 14 : 22;
        const sx = Math.max(0, Math.min(pixelBuffers.recon.w - p, d.x - Math.floor(p / 2)));
        const sy = Math.max(0, Math.min(pixelBuffers.recon.h - p, d.y - Math.floor(p / 2)));
        ctx.drawImage(pixelBuffers.recon.canvas, sx, sy, p, p, 0, 0, 38, 38);
        ctx.strokeStyle = "#EF4444";
        ctx.lineWidth = 1.4;
        ctx.strokeRect(13, 13, 12, 12);
      });
    }

  } else if (state.inspectorTab === "forensics") {
    const zVal = t.max_z || 0;
    const zThr = t.z_thr || 5.09;
    const zScale = Math.max(zThr * 1.4, zVal * 1.1, 8.0);
    const zPct = Math.min(100, (zVal / zScale) * 100);
    const gatePct = Math.min(96, (zThr / zScale) * 100);
    const isHot = zVal >= zThr;

    const acf = ev.acf || { x: [0,0,0,0,0,0], y: [0,0,0,0,0,0] };
    const acfHtml = acf.x.map((vx, i) => {
      const vy = acf.y[i] || 0;
      const hx = Math.max(3, Math.round(Math.max(0, vx) * 40));
      const hy = Math.max(3, Math.round(Math.max(0, vy) * 40));
      return `
        <div class="acf-col" title="Lag ${i+1}: ACF_x=${vx}, ACF_y=${vy}">
          <div class="acf-bars-pair">
            <div class="acf-bar x" style="height:${hx}px;"></div>
            <div class="acf-bar y" style="height:${hy}px;"></div>
          </div>
          <span class="acf-lag">L${i+1}</span>
        </div>
      `;
    }).join("");

    const latHtml = (t.lat && t.lat.length)
      ? t.lat.map(l => `<span class="status-tag neutral" style="margin-right:4px;">P=${l[0]}px (r=${l[2]})</span>`).join("")
      : (t.freqs && t.freqs.length
        ? t.freqs.map(f => `<span class="status-tag neutral">f=(${f[0]}, ${f[1]})</span>`).join("")
        : `<span class="status-tag neutral">Non-Periodic</span>`);

    body.innerHTML = `
      <div class="insp-card">
        <div class="insp-card-header">
          <span class="insp-card-title">Peak Anomaly Z-Score</span>
          <span class="mono" style="font-size:11.5px; font-weight:600; color:${isHot ? "var(--alert-ink)" : "var(--pass)"};">${zVal.toFixed(2)}σ / ${zThr.toFixed(2)}σ</span>
        </div>
        <div class="meter-bar">
          <div class="meter-fill ${isHot ? "hot" : "pass"}" style="width:${zPct.toFixed(1)}%;"></div>
          <div class="meter-gate-line" style="left:${gatePct.toFixed(1)}%;"></div>
        </div>
        <div class="meter-scale">
          <span>0σ</span>
          <span>gate ${zThr.toFixed(2)}σ</span>
          <span>${isHot ? "triggered" : `+${(zThr - zVal).toFixed(2)}σ`}</span>
        </div>
      </div>

      <div class="insp-card">
        <div class="insp-card-header">
          <span class="insp-card-title">Pixel Censoring &amp; Drift</span>
          <span class="status-tag ${m.clip_total_pct > 5 ? "warn" : "pass"}">${m.clip_total_pct.toFixed(1)}% clipped</span>
        </div>
        <div class="kv-grid" style="margin-top:4px;">
          <div class="kv-box"><div class="kv-k">Floor (0.0)</div><div class="kv-v">${m.clip0_pct.toFixed(1)}%</div></div>
          <div class="kv-box"><div class="kv-k">Ceiling (1.0)</div><div class="kv-v">${m.clip1_pct.toFixed(1)}%</div></div>
          <div class="kv-box"><div class="kv-k">Pre-Clip <span style="text-transform:none">σ</span></div><div class="kv-v">${(t.sigma || 0).toFixed(4)}</div></div>
          <div class="kv-box"><div class="kv-k">Avg Drift</div><div class="kv-v">${m.mean_dx >= 0 ? "+" : ""}${Number(m.mean_dx).toFixed(2)}, ${m.mean_dy >= 0 ? "+" : ""}${Number(m.mean_dy).toFixed(2)}</div></div>
        </div>
      </div>

      <div class="insp-card">
        <div class="insp-card-header">
          <span class="insp-card-title">Noise Spatial ACF</span>
          <span style="font-size:10px; color:var(--muted);"><b style="color:var(--accent);">■</b> X &nbsp;<b style="color:var(--pass);">■</b> Y</span>
        </div>
        <div class="acf-chart">${acfHtml}</div>
        <div style="margin-top:10px; padding-top:9px; border-top:1px solid var(--border);">
          <div class="kv-k" style="margin-bottom:5px;">Detected Periodicity</div>
          <div>${latHtml}</div>
        </div>
      </div>
    `;
  } else {
    const steps = ev.pattern === "p1"
      ? [
          ["01", "Noise Est. & IVW Fusion", "Haar HH MAD noise std, bounded subpixel alignment, inverse-variance multi-voltage fusion."],
          ["02", "VarPro MLE & Group-SURE", "Continuous L-BFGS-B 2D frequencies, Tobit debiasing, and periodic Group-SURE harmonic shrinkage (p<1e-6)."],
          ["03", "2nd-Order Bayes MMSE + BMA", "Unscented Laplace posterior predictive mean (beats 8-param CRLB oracle), 1-DOF integer-cycle BMA & concentric rings."],
          ["04", "Quadrature Exact-Variance Detection", "Reflect-border noise maps, 90° quadrature phase-shift channel, DoG & super-ellipse shapes."],
        ]
      : [
          ["01", "Glitch-Resistant LOO Registration", "Structure-tensor leave-one-out alignment, rank-1 stripe tangent projection, and median centering."],
          ["02", "2-Iter Raw-Coord Tobit-EM", "Unshifted [0, 1] censoring detection, truncated-normal tail imputation, and Fourier shift alignment."],
          ["03", "Row-Chunked Parseval AB-C-BM3D", "Adaptive (8×16) patches, 2× Parseval-cumsum, peak-gated Wiener recovery, 5.2× lower RAM (418 MB)."],
          ["04", "Forward Affine Charging & Pure-Min Veto", "Zero-division A ≈ g·B + b charging compensation, PatchCore, hollow-ring offset & signed-min lattice veto."],
        ];

    const cliCmd = ev.pattern === "p1"
      ? `python3 pattern1/run.py \\\n  --inputs spare-pattern-1-frames/inputs.json \\\n  --output prediction_p1.zip`
      : `python3 pattern2/run.py \\\n  --inputs spare-pattern-2-frames/inputs.json \\\n  --output prediction_p2.zip`;

    body.innerHTML = `
      <div class="insp-card">
        <div class="insp-card-header">
          <span class="insp-card-title">Pipeline (${ev.pattern === "p1" ? "v3" : "v8"})</span>
          <span class="mono" style="font-size:10.5px; color:var(--muted);">NumPy + SciPy</span>
        </div>
        <div class="pipe-steps">
          ${steps.map(([idx, title, desc]) => `
            <div class="pipe-step">
              <span class="pipe-idx">${idx}</span>
              <div><h4>${title}</h4><p>${desc}</p></div>
            </div>
          `).join("")}
        </div>
      </div>

      <div class="insp-card">
        <div class="insp-card-header">
          <span class="insp-card-title">CLI Reproduction</span>
          <span class="mono" style="font-size:10.5px; color:var(--muted);">CPU</span>
        </div>
        <pre class="cli-box" id="cliCode">${cliCmd}</pre>
        <button class="btn-outline btn-sm copy-cli-btn" onclick="copyCli()">Copy Command</button>
      </div>
    `;
  }
}

function copyCli() {
  navigator.clipboard?.writeText(document.getElementById("cliCode")?.textContent || "");
  showToast("Copied CLI command.", false);
  hideToast(1600);
}

// ============================================================================
// Pattern-Specific Validation & Live Official Leaderboards
// ============================================================================
const P1_GITHUB_RELEASES = [
  { ver: "v3 · Sub #21 · Bayes MMSE + Group-SURE (ec69bea)", score: 98.65, box: 0.99514, hi: true },
  { ver: "v2 · Sub #11 · Quadrature + DoG/SE (30c4ec6)", score: 98.65, box: 0.99490, hi: false },
  { ver: "v1 · Sub #10 · 3-Pass VarPro MLE + BMA (36f10c7)", score: 98.65, box: 0.99472, hi: false },
];

const P2_GITHUB_EVOLUTION = [
  { ver: "v8 · Sub #15 · Forward Affine + 5.2× RAM (5f9fd73)", oos: 0.8681, hi: true },
  { ver: "v7 · Local Affine Charging + Glitch Reg (a5f7fe9)", oos: 0.8580, hi: false },
  { ver: "v6 · 2× Parseval + Wiener Recovery (05ec174)", oos: 0.8519, hi: false },
  { ver: "v5 · Hardened Pure-Min Lattice Veto (29082e2)", oos: 0.8364, hi: false },
  { ver: "v4 · First Adaptive AB-C-BM3D + Geo (c8a51a6)", oos: 0.7742, hi: false },
  { ver: "v3 · First Raw-Coord Tobit-EM (0189f63)", oos: 0.7586, hi: false },
  { ver: "v2 · Sub #8 · Shifted Tobit w=0.38 (9b78220)", oos: 0.3448, hi: false },
  { ver: "v1 · Sub #7 · Clipped BM3D w=0 (e7f7e71)", oos: 0.4186, hi: false },
];

const P1_BENCH_TABS = [
  { id: "p1_pareto", title: "Frame & Voltage Pareto", sub: "500 V vs 1 kV presets" },
  { id: "p1_releases", title: "GitHub Releases (v1 → v3)", sub: "All 3 tagged submissions" },
  { id: "p1_ablation", title: "Simple Avg vs v3 VarPro MLE", sub: "SSIM vs 11-frame reference" },
  { id: "p1_stress", title: "Synthetic & 1,000-Field Suite", sub: "photon-patch + 60f + clean FP" },
  { id: "p1_leaderboard", title: "Live Pattern 1 Leaderboard", sub: "challenge.aiscia.com" },
];

const P2_BENCH_TABS = [
  { id: "p2_pareto", title: "Frame & Dose Pareto", sub: "1f–8f sim64 SSIM" },
  { id: "p2_evolution", title: "GitHub Releases (v1 → v8)", sub: "OOS WELL-33 F1 progression" },
  { id: "p2_domains", title: "8-Domain Reconstruction", sub: "v8 vs baseline clean SSIM" },
  { id: "p2_dualseed", title: "3-Seed 36-Scenario F1", sub: "s123 / s2027 / s9999 (v8)" },
  { id: "p2_leaderboard", title: "Live Pattern 2 Leaderboard", sub: "challenge.aiscia.com" },
];

const P1_ABLATION_DATA = [
  { label: "1× 500V [1]", raw: 0.7732, ours: 0.9998, box: 0.9973, hi: true },
  { label: "2× 500V [1, 2]", raw: 0.8772, ours: 0.9999, box: 0.9992, hi: false },
  { label: "Split A · 3× 500V [1,3,5]", raw: 0.9144, ours: 0.9998, box: 0.9983, hi: false },
  { label: "Split B · 3× 500V [2,4,6]", raw: 0.9126, ours: 0.9999, box: 0.9982, hi: false },
  { label: "1× 1kV [1]", raw: 0.9370, ours: 0.9999, box: 0.9991, hi: false },
  { label: "1× 500V + 1× 1kV", raw: 0.9166, ours: 0.9999, box: 0.9990, hi: false },
];

const P1_STRESS_DATA = [
  { label: "photon-patch (1f SSIM)", val: 0.9997, note: "0.00 px err · [120,76]" },
  { label: "photon-patch Defect-Box", val: 0.9990, note: "unbiased BMA peak" },
  { label: "60-Field Stress Mean SSIM", val: 0.9994, note: "min 0.9958" },
  { label: "60-Field Stress Defect F1", val: 1.0000, note: "20 clean + 40 defect" },
  { label: "1,000 Clean 500V Specificity", val: 1.0000, note: "0 / 1,000 FPs" },
];

function renderPatternValidationShell() {
  const isP1 = state.pattern === "p1";
  document.getElementById("valTitle").textContent = isP1 ? "Pattern 1 Validation" : "Pattern 2 Validation";
  document.getElementById("valSub").textContent = isP1
    ? "Voltage/frame ablations, synthetic stress tests, disjoint splits, and live Pattern 1 standings."
    : "Dose ablations, version progression, 8-domain benchmarks, disjoint splits, and live Pattern 2 standings.";

  const tabs = isP1 ? P1_BENCH_TABS : P2_BENCH_TABS;
  if (!tabs.some(t => t.id === state.benchTab)) {
    state.benchTab = tabs[0].id;
  }

  document.getElementById("valTabs").innerHTML = tabs.map(t => `
    <button class="val-tab ${t.id === state.benchTab ? "active" : ""}" data-bench="${t.id}" onclick="setBenchTab('${t.id}')">
      <span class="val-tab-title">${t.title}</span>
      <span class="val-tab-sub">${t.sub}</span>
    </button>
  `).join("");

  renderBenchmarkStage();
  renderDisjointCards();
}

function setBenchTab(tab) {
  state.benchTab = tab;
  document.querySelectorAll("#valTabs .val-tab").forEach(b => {
    b.classList.toggle("active", b.dataset.bench === tab);
  });
  renderBenchmarkStage();
}

function renderLiveLeaderboardStage(patKey) {
  const isP1 = patKey === "p1";
  const portalUrl = isP1
    ? "https://challenge.aiscia.com/microscopy-hackathon-2/"
    : "https://challenge.aiscia.com/microscopy-hackathon-2/pattern-2/";
  const lbAll = state.liveLeaderboards;
  const lb = lbAll ? lbAll[patKey] : null;
  const isLive = Boolean(lb && lb.ok);
  const fetchedAt = lbAll?.fetched_at || "offline";

  const rows = isLive
    ? lb.rows
    : (isP1 ? DATA.benchmarks.p1_leaderboard.map((r, i) => ({
        rank: i + 1,
        name: r.team,
        handle: "",
        submitted: "cached",
        score: r.score,
        is_us: r.highlight,
      })) : []);

  const headHtml = `
    <div>
      <div class="val-stage-head">
        <h3>Official Pattern ${isP1 ? "1" : "2"} Leaderboard</h3>
        <div class="lb-meta-row">
          <span class="status-tag ${isLive ? "pass" : "neutral"}">${isLive ? `LIVE · ${fetchedAt}` : "OFFLINE"}</span>
          <a class="lb-link" href="${portalUrl}" target="_blank" rel="noopener noreferrer">challenge.aiscia.com/${isP1 ? "" : "pattern-2/"} ↗</a>
        </div>
      </div>
      <p class="val-stage-desc">
        ${isLive
          ? `Live standings from the official AISCIA SPARE portal (${rows.length} qualifying ${rows.length === 1 ? "entry" : "entries"}).`
          : "Start evaluator/server.py locally to fetch live portal standings."}
      </p>
    </div>
  `;

  if (!rows.length) {
    const emptyMsg = lb?.empty_message || "Qualifying scores will appear here.";
    return `
      ${headHtml}
      <div class="lb-empty-box">
        <strong>0 qualifying entries on Pattern ${isP1 ? "1" : "2"}</strong>
        <p>Official portal message: "${emptyMsg}". Pattern 2 qualification requires SSIM ≥ 0.56 and defect F1 ≥ 0.80.</p>
      </div>
      <div class="val-footnote">Source: ${portalUrl}</div>
    `;
  }

  const topRows = rows.slice(0, 10);
  return `
    ${headHtml}
    <div class="hbar-list">
      ${topRows.map(r => `
        <div class="hbar-row">
          <span class="hbar-label ${r.rank === 1 ? "hi" : ""}" title="#${r.rank} ${r.name} ${r.handle} · ${r.submitted}">
            #${r.rank} ${r.name}<span class="lb-row-meta">${r.submitted ? r.submitted.replace(", ", " ").replace(" 2026", "") : ""}</span>
          </span>
          <div class="hbar-track">
            <div class="hbar-gate" style="left:60%;" title="60/100 threshold"></div>
            <div class="hbar-fill ${r.rank === 1 ? "hi" : ""}" style="width:${Math.min(100, r.score).toFixed(1)}%;"></div>
          </div>
          <span class="hbar-val ${r.rank === 1 ? "hi" : ""} tabular">${r.score.toFixed(2)}</span>
        </div>
      `).join("")}
    </div>
    <div class="val-footnote">Showing top ${topRows.length} of ${rows.length} entries · vertical rule = 60/100 threshold</div>
  `;
}

function renderBenchmarkStage() {
  const stage = document.getElementById("valStage");
  const B = DATA.benchmarks;
  const tab = state.benchTab;

  if (tab === "p1_pareto") {
    const rows = Object.values(DATA.p1.presets).map(ev => ({
      label: SHORT_LABELS[ev.preset_id] || ev.preset_name,
      val: ev.metrics.ssim_vs_ref,
      hi: ev.preset_id === "p1_1x500",
    }));
    stage.innerHTML = `
      <div>
        <h3>Frame-Count &amp; Voltage Tradeoff (Pattern 1)</h3>
        <p class="val-stage-desc">Single-frame 500 V (slot 1) reaches 0.9874 SSIM vs the noisy 5×1kV raw mean (0.9998 vs 11-frame reference), matching higher-dose stacks.</p>
      </div>
      <div class="hbar-list">
        ${rows.map(r => `
          <div class="hbar-row">
            <span class="hbar-label ${r.hi ? "hi" : ""}">${r.label}</span>
            <div class="hbar-track">
              <div class="hbar-gate" style="left:88%;"></div>
              <div class="hbar-fill ${r.hi ? "hi" : ""}" style="width:${(r.val * 100).toFixed(1)}%;"></div>
            </div>
            <span class="hbar-val ${r.hi ? "hi" : ""} tabular">${r.val.toFixed(4)}</span>
          </div>
        `).join("")}
      </div>
      <div class="val-footnote">Vertical rule = 0.88 Pattern 1 SSIM gate · measured on public frames</div>
    `;
  } else if (tab === "p1_releases") {
    stage.innerHTML = `
      <div>
        <h3>GitHub Release Progression (Pattern 1 · v1 → v3)</h3>
        <p class="val-stage-desc">All 3 tagged releases on <code>frannjs/Microscopy-Hackathon-26-1</code> score 98.65 / 100 on 1× 500 V. Blind v3 (2nd-order Bayes MMSE + Group-SURE) beats an omniscient 8-parameter CRLB oracle on defect-box SSIM (0.99514 vs 0.99472).</p>
      </div>
      <div class="hbar-list">
        ${P1_GITHUB_RELEASES.map(r => `
          <div class="hbar-row">
            <span class="hbar-label ${r.hi ? "hi" : ""}" title="${r.ver}">${r.ver}</span>
            <div class="hbar-track" title="Portal: ${r.score}/100 · MC boxSSIM: ${r.box.toFixed(5)}">
              <div class="hbar-gate" style="left:88%;"></div>
              <div class="hbar-fill ${r.hi ? "hi" : ""}" style="width:${r.score.toFixed(1)}%;"></div>
            </div>
            <span class="hbar-val ${r.hi ? "hi" : ""} tabular">${r.score.toFixed(2)}</span>
          </div>
        `).join("")}
      </div>
      <div class="val-footnote">Tags: pattern1-sub10-v1 · pattern1-sub11-v2 · pattern1-sub21-v3 (main)</div>
    `;
  } else if (tab === "p1_ablation") {
    stage.innerHTML = `
      <div>
        <h3>Simple Averaging vs v3 Variable-Projection MLE</h3>
        <p class="val-stage-desc">Full-image SSIM against the 11-frame reference. Vertical tick marks each configuration's simple-average baseline.</p>
      </div>
      <div class="hbar-list">
        ${P1_ABLATION_DATA.map(r => `
          <div class="hbar-row">
            <span class="hbar-label ${r.hi ? "hi" : ""}">${r.label}</span>
            <div class="hbar-track" title="Simple avg: ${r.raw} → v3: ${r.ours} (defect-box: ${r.box})">
              <div class="hbar-gate" style="left:${(r.raw * 100).toFixed(1)}%;"></div>
              <div class="hbar-fill ${r.hi ? "hi" : ""}" style="width:${(r.ours * 100).toFixed(1)}%;"></div>
            </div>
            <span class="hbar-val ${r.hi ? "hi" : ""} tabular">${r.ours.toFixed(4)}<span class="hbar-delta">(+${((r.ours - r.raw) * 1000).toFixed(0)}m)</span></span>
          </div>
        `).join("")}
      </div>
      <div class="val-footnote">Tick = raw simple-average SSIM · delta in milli-SSIM</div>
    `;
  } else if (tab === "p1_stress") {
    stage.innerHTML = `
      <div>
        <h3>Synthetic &amp; Clean-Field Stress Verification</h3>
        <p class="val-stage-desc">Official photon-patch benchmark (0.00 px error), 60-field multi-defect suite, and 1,000 defect-free 1-frame 500 V trials.</p>
      </div>
      <div class="hbar-list">
        ${P1_STRESS_DATA.map(r => `
          <div class="hbar-row">
            <span class="hbar-label hi">${r.label}</span>
            <div class="hbar-track" title="${r.note}">
              <div class="hbar-fill hi" style="width:${(r.val * 100).toFixed(1)}%;"></div>
            </div>
            <span class="hbar-val hi tabular">${r.val.toFixed(4)}</span>
          </div>
        `).join("")}
      </div>
      <div class="val-footnote">CPU-only (~30 ms/field) · 0 / 1,000 false positives on clean 500 V fields</div>
    `;
  } else if (tab === "p1_leaderboard") {
    stage.innerHTML = renderLiveLeaderboardStage("p1");
  } else if (tab === "p2_pareto") {
    const rows = Object.values(DATA.p2.presets)
      .filter(ev => ev.mode === "real")
      .map(ev => ({
        label: SHORT_LABELS[ev.preset_id] || ev.preset_name,
        val: ev.metrics.ssim_vs_ref64_g15,
        hi: ev.preset_id === "p2_8f_even",
        maxScale: 0.66,
        gate: 0.56,
      }));
    stage.innerHTML = `
      <div>
        <h3>Frame-Count &amp; Dose Tradeoff (Pattern 2)</h3>
        <p class="val-stage-desc">Simulated 64-frame Gaussian SSIM across 1–8 frames. All multi-frame subsets (2f–8f) exceed the 0.56 gate with 0 false positives.</p>
      </div>
      <div class="hbar-list">
        ${rows.map(r => `
          <div class="hbar-row">
            <span class="hbar-label ${r.hi ? "hi" : ""}">${r.label}</span>
            <div class="hbar-track">
              <div class="hbar-gate" style="left:${((r.gate / r.maxScale) * 100).toFixed(1)}%;"></div>
              <div class="hbar-fill ${r.hi ? "hi" : ""}" style="width:${Math.min(100, (r.val / r.maxScale) * 100).toFixed(1)}%;"></div>
            </div>
            <span class="hbar-val ${r.hi ? "hi" : ""} tabular">${r.val.toFixed(4)}</span>
          </div>
        `).join("")}
      </div>
      <div class="val-footnote">Vertical rule = 0.56 Pattern 2 SSIM gate</div>
    `;
  } else if (tab === "p2_evolution") {
    stage.innerHTML = `
      <div>
        <h3>GitHub Release Progression (Pattern 2 · v1 → v8)</h3>
        <p class="val-stage-desc">Out-of-sample WELL-33 F1 across all 8 tagged GitHub releases on <code>frannjs/Microscopy-Hackathon-26-2</code> (from <code>v1</code> clipped BM3D through <code>v8</code> forward affine charging + 5.2× lower-RAM Parseval BM3D).</p>
      </div>
      <div class="hbar-list">
        ${P2_GITHUB_EVOLUTION.map(r => `
          <div class="hbar-row">
            <span class="hbar-label ${r.hi ? "hi" : ""}" title="${r.ver}">${r.ver}</span>
            <div class="hbar-track">
              <div class="hbar-gate" style="left:80%;"></div>
              <div class="hbar-fill ${r.hi ? "hi" : ""}" style="width:${(r.oos * 100).toFixed(1)}%;"></div>
            </div>
            <span class="hbar-val ${r.hi ? "hi" : ""} tabular">${r.oos.toFixed(4)}</span>
          </div>
        `).join("")}
      </div>
      <div class="val-footnote">Vertical rule = 0.80 defect F1 gate · v8 3-seed WELL-33 mean = 0.8681 · 0/8 real FPs</div>
    `;
  } else if (tab === "p2_domains") {
    stage.innerHTML = `
      <div>
        <h3>8-Domain Reconstruction Benchmark (v8 vs v6 baseline)</h3>
        <p class="val-stage-desc">Clean SSIM across real SEM splits, non-periodic granular textures, 2D contacts, 30° tilted stripes, extreme noise, and 3×5 px drift (mean 0.9260 → 0.9392).</p>
      </div>
      <div class="hbar-list">
        ${B.p2_domains.map(r => `
          <div class="hbar-row">
            <span class="hbar-label hi">${r.domain}</span>
            <div class="hbar-track">
              <div class="hbar-fill hi" style="width:${(r.v71 * 100).toFixed(1)}%;"></div>
            </div>
            <span class="hbar-val hi tabular">${r.v71.toFixed(3)}<span class="hbar-delta">(+${((r.v71 - r.v6)*1000).toFixed(0)}m)</span></span>
          </div>
        `).join("")}
      </div>
      <div class="val-footnote">Delta shown in milli-SSIM over v6 baseline</div>
    `;
  } else if (tab === "p2_dualseed") {
    stage.innerHTML = `
      <div>
        <h3>3-Seed 36-Scenario F1 Suite (v8)</h3>
        <p class="val-stage-desc">Evaluated uncached across seeds 123, 2027, and 9999 (99 WELL-33 fields + 20-trial random MC).</p>
      </div>
      <div class="hbar-list">
        ${B.p2_dual_seed.map(r => {
          const pass = r.v71_oos >= 0.80;
          return `
          <div class="hbar-row">
            <span class="hbar-label ${pass ? "hi" : ""}" title="${r.suite}">${r.suite}</span>
            <div class="hbar-track" title="s123: ${r.v71_s123} · 3-seed/OOS: ${r.v71_oos}">
              <div class="hbar-gate" style="left:80%;"></div>
              <div class="hbar-fill ${pass ? "hi" : ""}" style="width:${(r.v71_oos * 100).toFixed(1)}%;"></div>
            </div>
            <span class="hbar-val ${pass ? "hi" : ""} tabular">${r.v71_oos.toFixed(3)}</span>
          </div>
        `;
        }).join("")}
      </div>
      <div class="val-footnote">Bars = v8 3-seed / unseen OOS F1 · WELL-33 3-seed mean = 0.8681 (3 FPs / 99 fields)</div>
    `;
  } else {
    stage.innerHTML = renderLiveLeaderboardStage("p2");
  }
}

function renderDisjointCards() {
  const strip = document.getElementById("disjointStrip");
  if (state.pattern === "p1") {
    const p1c = DATA.p1.disjoint_cv;
    strip.innerHTML = `
      <div class="disjoint-card">
        <div class="disjoint-head">
          <h4>Disjoint Split (${p1c.split_a} vs ${p1c.split_b})</h4>
          <span class="status-tag pass">0.00 px shift</span>
        </div>
        <div class="disjoint-metrics">
          <div class="disjoint-stat"><span>Inter-Split SSIM</span><strong>${p1c.inter_ssim.toFixed(4)}</strong></div>
          <div class="disjoint-stat"><span>Split A</span><strong>${JSON.stringify(p1c.defects_a[0] || [])}</strong></div>
          <div class="disjoint-stat"><span>Split B</span><strong>${JSON.stringify(p1c.defects_b[0] || [])}</strong></div>
        </div>
      </div>

      <div class="disjoint-card">
        <div class="disjoint-head">
          <h4>Synthetic photon-patch (seed 2026)</h4>
          <span class="status-tag pass">0.00 px error</span>
        </div>
        <div class="disjoint-metrics">
          <div class="disjoint-stat"><span>Full / Box SSIM</span><strong>0.9997 / .9990</strong></div>
          <div class="disjoint-stat"><span>Ground Truth</span><strong>[120, 76]</strong></div>
          <div class="disjoint-stat"><span>Predicted (1f)</span><strong>[120, 76]</strong></div>
        </div>
      </div>
    `;
  } else {
    const p2c = DATA.p2.disjoint_cv;
    strip.innerHTML = `
      <div class="disjoint-card">
        <div class="disjoint-head">
          <h4>Disjoint Split (even8 vs odd8)</h4>
          <span class="status-tag pass">0 / 0 FPs</span>
        </div>
        <div class="disjoint-metrics">
          <div class="disjoint-stat"><span>Inter-Split SSIM</span><strong>${p2c.inter_ssim.toFixed(4)}</strong></div>
          <div class="disjoint-stat"><span>even8 Defects</span><strong>${p2c.defects_a.length}</strong></div>
          <div class="disjoint-stat"><span>odd8 Defects</span><strong>${p2c.defects_b.length}</strong></div>
        </div>
      </div>

      <div class="disjoint-card">
        <div class="disjoint-head">
          <h4>Pattern 2 Summary (even8 · GitHub v8)</h4>
          <span class="status-tag pass">Local Gates Clear</span>
        </div>
        <div class="disjoint-metrics">
          <div class="disjoint-stat"><span>disj64U (G1.5)</span><strong>0.6061</strong></div>
          <div class="disjoint-stat"><span>Z-Score Margin</span><strong>+0.95σ</strong></div>
          <div class="disjoint-stat"><span>3-Seed WELL-33</span><strong>0.8681</strong></div>
        </div>
      </div>
    `;
  }
}

// ============================================================================
// Raw Burst & Drift Telemetry
// ============================================================================
function renderContactSheet() {
  const grid = document.getElementById("contactGrid");
  const isP1 = state.pattern === "p1";
  grid.className = "sheet-grid" + (isP1 ? " sq-grid" : "");
  const slider = document.getElementById("frameSlider");
  slider.max = Math.max(0, state.burstFrames.length - 1);
  slider.value = 0;

  grid.innerHTML = state.burstFrames.map((f, idx) => `
    <button type="button" class="thumb ${isP1 ? "pixelated" : ""}" id="thumb-${idx}" onclick="jumpFrame(${idx})">
      <img src="${f.img_b64}" alt="${f.label}" />
      <div class="thumb-meta">
        <span>${f.label}</span>
        <span>${(f.clip0_pct + f.clip1_pct).toFixed(0)}%</span>
      </div>
    </button>
  `).join("");
}

function renderDriftChart() {
  const svg = document.getElementById("driftSvg");
  const frames = state.burstFrames;
  if (!svg || !frames.length) return;

  const W = 320, H = 110, padL = 30, padR = 10, padT = 10, padB = 16;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const allVals = frames.flatMap(f => [f.dx, f.dy]);
  const maxAbs = Math.max(1.0, ...allVals.map(v => Math.abs(v))) * 1.15;

  const mapX = i => padL + (frames.length === 1 ? plotW / 2 : (i / (frames.length - 1)) * plotW);
  const mapY = v => padT + ((maxAbs - v) / (2 * maxAbs)) * plotH;

  const pathDx = frames.map((f, i) => `${i === 0 ? "M" : "L"}${mapX(i).toFixed(1)},${mapY(f.dx).toFixed(1)}`).join(" ");
  const pathDy = frames.map((f, i) => `${i === 0 ? "M" : "L"}${mapX(i).toFixed(1)},${mapY(f.dy).toFixed(1)}`).join(" ");

  const curX = mapX(state.burstIdx);
  const curF = frames[state.burstIdx];

  svg.innerHTML = `
    <line x1="${padL}" y1="${mapY(0).toFixed(1)}" x2="${W - padR}" y2="${mapY(0).toFixed(1)}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="3,3"/>
    <text x="${padL - 4}" y="${padT + 4}" text-anchor="end" font-family="IBM Plex Mono" font-size="8.5" fill="#64748B">+${maxAbs.toFixed(1)}</text>
    <text x="${padL - 4}" y="${mapY(0) + 3}" text-anchor="end" font-family="IBM Plex Mono" font-size="8.5" fill="#64748B">0.0</text>
    <text x="${padL - 4}" y="${H - padB}" text-anchor="end" font-family="IBM Plex Mono" font-size="8.5" fill="#64748B">-${maxAbs.toFixed(1)}</text>
    <path d="${pathDx}" fill="none" stroke="#2563EB" stroke-width="1.8"/>
    <path d="${pathDy}" fill="none" stroke="#0F766E" stroke-width="1.8"/>
    <line x1="${curX.toFixed(1)}" y1="${padT}" x2="${curX.toFixed(1)}" y2="${H - padB}" stroke="#0F172A" stroke-width="1.1" stroke-dasharray="2,2"/>
    <circle cx="${curX.toFixed(1)}" cy="${mapY(curF.dx).toFixed(1)}" r="3.2" fill="#2563EB"/>
    <circle cx="${curX.toFixed(1)}" cy="${mapY(curF.dy).toFixed(1)}" r="3.2" fill="#0F766E"/>
    <text x="${padL}" y="${H - 3}" font-family="IBM Plex Mono" font-size="8.5" fill="#2563EB">● dx</text>
    <text x="${padL + 42}" y="${H - 3}" font-family="IBM Plex Mono" font-size="8.5" fill="#0F766E">● dy</text>
    <text x="${W - padR}" y="${H - 3}" text-anchor="end" font-family="IBM Plex Mono" font-size="8.5" fill="#64748B">px</text>
  `;
}

function jumpFrame(idx) {
  state.burstIdx = idx;
  const f = state.burstFrames[idx];
  if (!f) return;

  const img = document.getElementById("burstImg");
  const isP1 = state.pattern === "p1";
  img.src = f.img_b64;
  img.style.width = isP1 ? "244px" : "100%";
  img.style.imageRendering = isP1 ? "pixelated" : "auto";

  document.getElementById("frameSlider").value = idx;
  const clipTot = (f.clip0_pct + f.clip1_pct).toFixed(1);
  document.getElementById("filmReadout").innerHTML =
    `<strong>${f.label}</strong> (${idx + 1}/${state.burstFrames.length}) · dx=${f.dx >= 0 ? "+" : ""}${Number(f.dx).toFixed(2)}, dy=${f.dy >= 0 ? "+" : ""}${Number(f.dy).toFixed(2)} px`;

  document.getElementById("burstFrameStats").innerHTML = `
    <div class="kv-box"><div class="kv-k">Mean / Std</div><div class="kv-v">${Number(f.mean).toFixed(3)} / ${Number(f.std).toFixed(3)}</div></div>
    <div class="kv-box"><div class="kv-k">Raw SSIM</div><div class="kv-v">${Number(f.ssim_vs_ref).toFixed(3)}</div></div>
    <div class="kv-box"><div class="kv-k">Clipped</div><div class="kv-v">${clipTot}%</div></div>
    <div class="kv-box"><div class="kv-k">Drift (px)</div><div class="kv-v">${f.dx >= 0 ? "+" : ""}${Number(f.dx).toFixed(2)}, ${f.dy >= 0 ? "+" : ""}${Number(f.dy).toFixed(2)}</div></div>
  `;

  document.querySelectorAll("#contactGrid .thumb").forEach((el, i) => {
    el.classList.toggle("active", i === idx);
  });
  renderDriftChart();
}

function toggleCurrentBurstSlot() {
  const f = state.burstFrames[state.burstIdx];
  if (!f) return;
  toggleSlot(f.voltage, f.slot);
  showToast(`Toggled ${f.label} in Frame Selector.`, false);
  hideToast(1500);
}

function togglePlay() {
  if (state.playTimer) { stopPlay(); return; }
  document.getElementById("playBtn").textContent = "❚❚ Pause";
  state.playTimer = setInterval(() => {
    jumpFrame((state.burstIdx + 1) % state.burstFrames.length);
  }, 420);
}

function stopPlay() {
  if (state.playTimer) { clearInterval(state.playTimer); state.playTimer = null; }
  const btn = document.getElementById("playBtn");
  if (btn) btn.textContent = "▶ Play";
}

window.addEventListener("DOMContentLoaded", init);
