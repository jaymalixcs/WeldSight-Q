import {
  renderBarChart,
  renderConfusionMatrix,
  renderLinePlot,
} from "/static/charts.js";
import {
  AuditTimeline,
  animateMetricCounters,
  CANONICAL_CLASSES,
  DistributionBar,
  DomainShiftPanel,
  EmptyState,
  ErrorState,
  GateMatrixPanel,
  InspectionTable,
  LabScopeNotice,
  LoadingState,
  MetricStrip,
  ModelDisagreementPanel,
  ModelPredictionPanel,
  PageHeader,
  PredictionStabilityPanel,
  QGSEDecisionPanel,
  QualityAssessmentPanel,
  ReviewPanel,
  SystemStatus,
  ToastNotification,
  TwoStageScreeningPanel,
  esc,
  fmtNum,
  gateTagClass,
  pct,
  prettyClass,
} from "/static/components.js";

const SETTINGS_KEY = "weldsight_q_workstation_settings_v1";

function loadSettings() {
  const defaults = {
    defaultGradcam: true,
    defaultSegmentation: true,
    defaultStability: true,
    defaultOverlayOpacity: 75,
    defaultCompareMode: false,
    compactTables: false,
    reducedMotion: false,
  };
  try {
    const saved = JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}");
    return { ...defaults, ...saved };
  } catch {
    return defaults;
  }
}

function saveSettings(next) {
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(next));
  document.documentElement.classList.toggle("reduced-motion", Boolean(next.reducedMotion));
}

const state = {
  route: "workbench",
  previousRoute: "workbench",
  loading: true,
  backendError: null,

  modelsStatus: null,
  compareData: null,
  analyticsData: null,
  analyticsRefreshing: false,
  animateTelemetry: false,
  configData: null,
  settings: loadSettings(),

  // Upload & Queue
  queuedFiles: [], // { id, file, name, size, previewUrl, dimsText, status, inspectionId, error }
  uploading: false,
  uploadProgress: 0,
  optGradcam: true,
  optSegmentation: true,
  optStability: true,

  // Workbench history table state
  wbHistory: { items: [], total: 0, limit: 8, offset: 0 },
  wbFilters: { search: "", decision_state: "", quality_label: "", review_status: "", sort_by: "timestamp_utc", sort_dir: "desc" },

  // Dedicated History page state
  fullHistory: { items: [], total: 0, limit: 20, offset: 0 },
  histFilters: { search: "", predicted_defect: "", decision_state: "", quality_label: "", review_status: "", date_from: "", date_to: "", sort_by: "timestamp_utc", sort_dir: "desc" },

  // Detailed Inspection Result & Radiograph Viewer state
  activeInspection: null,
  viewer: {
    mode: "original", // original | resnet_gradcam | effnet_gradcam | unet_seg | overlay
    compareSync: false,
    showOriginalHold: false,
    zoom: 1.0,
    panX: 0,
    panY: 0,
    contrastPct: 100,
    overlayOpacity: 75,
  },
  viewerDrag: { active: false, sx: 0, sy: 0, ox: 0, oy: 0 },
  performanceTab: "test", // test | validation | live
};
let entranceObserver = null;

state.optGradcam = state.settings.defaultGradcam;
state.optSegmentation = state.settings.defaultSegmentation;
state.optStability = state.settings.defaultStability;
state.viewer.overlayOpacity = state.settings.defaultOverlayOpacity;
state.viewer.compareSync = state.settings.defaultCompareMode;
document.documentElement.classList.toggle("reduced-motion", Boolean(state.settings.reducedMotion));

async function apiFetch(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const data = await res.json();
      msg = data.detail || msg;
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(msg);
  }
  return res.json();
}

function updateSidebarNav() {
  const activeRoute = state.route === "detail" ? state.previousRoute : state.route;
  const nav = document.getElementById("sidebarNav");
  let activeButton = null;
  document.querySelectorAll("#sidebarNav .nav-item").forEach((btn) => {
    const active = btn.dataset.route === activeRoute;
    btn.classList.toggle("active", active);
    if (active) {
      activeButton = btn;
      btn.setAttribute("aria-current", "page");
    } else {
      btn.removeAttribute("aria-current");
    }
  });
  const indicator = nav?.querySelector(".nav-active-indicator");
  if (indicator && activeButton) {
    indicator.style.height = `${activeButton.offsetHeight}px`;
    indicator.style.transform = `translateY(${activeButton.offsetTop}px)`;
  }
  const sideStatus = document.getElementById("sidebarSystemStatus");
  if (sideStatus) sideStatus.innerHTML = SystemStatus({ modelsStatus: state.modelsStatus });
}

async function fetchCoreState() {
  state.backendError = null;
  try {
    const [modelsStatus, compareData, analyticsData, configData] = await Promise.all([
      apiFetch("/api/models/status"),
      apiFetch("/api/models/compare"),
      apiFetch("/api/analytics/summary"),
      apiFetch("/api/config").catch(() => null),
    ]);
    state.modelsStatus = modelsStatus;
    state.compareData = compareData;
    state.analyticsData = analyticsData;
    state.configData = configData || analyticsData?.config_thresholds || null;
  } catch (err) {
    state.backendError = err.message || "Backend unavailable";
  }
  updateSidebarNav();
}

async function fetchHistoryFor(target, filters) {
  const params = new URLSearchParams({
    limit: String(target.limit),
    offset: String(target.offset),
    sort_by: filters.sort_by || "timestamp_utc",
    sort_dir: filters.sort_dir || "desc",
  });
  Object.entries(filters).forEach(([k, v]) => {
    if (v && k !== "sort_by" && k !== "sort_dir") params.set(k, v);
  });
  const data = await apiFetch(`/api/inspection/history?${params.toString()}`);
  target.items = data.items || [];
  target.total = data.total || 0;
}

async function refreshAll() {
  state.loading = true;
  state.analyticsRefreshing = true;
  render();
  await fetchCoreState();
  if (!state.backendError) {
    try {
      await Promise.all([
        fetchHistoryFor(state.wbHistory, state.wbFilters),
        fetchHistoryFor(state.fullHistory, state.histFilters),
      ]);
    } catch (err) {
      state.backendError = err.message;
    }
  }
  state.loading = false;
  state.analyticsRefreshing = false;
  state.animateTelemetry = true;
  render();
}

async function openInspectionDetail(inspectionId) {
  try {
    const rec = await apiFetch(`/api/inspection/${encodeURIComponent(inspectionId)}`);
    state.activeInspection = rec;
    if (state.route !== "detail") state.previousRoute = state.route;
    state.route = "detail";
    state.viewer.zoom = 1.0;
    state.viewer.panX = 0;
    state.viewer.panY = 0;
    state.viewer.contrastPct = 100;
    state.viewer.showOriginalHold = false;
    // Choose an informative default available view
    const art = rec.artifacts || {};
    state.viewer.mode = art.unet_overlay ? "overlay" : "original";
    render();
    window.scrollTo({ top: 0, behavior: "smooth" });
  } catch (err) {
    ToastNotification(`Failed to load inspection: ${err.message}`, "error");
  }
}

function navigateTo(route) {
  state.route = route;
  document.getElementById("sidebarNav")?.classList.remove("open");
  render();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// ==================== QUEUE & INSPECTION EXECUTION ====================
function getIngestionLimits() {
  const ing = state.configData?.ingestion || {};
  return {
    allowed: new Set(ing.allowed_extensions || [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]),
    minW: ing.min_width ?? 64,
    minH: ing.min_height ?? 64,
    maxW: ing.max_width ?? 512,
    maxH: ing.max_height ?? 512,
    maxMb: ing.max_file_size_mb ?? 10,
  };
}

function updateRunButtonState() {
  const runnableCount = state.queuedFiles.filter((f) => f.status === "queued" || f.status === "failed").length;
  const runBtn = document.getElementById("runInspectBtn");
  if (runBtn) runBtn.disabled = runnableCount === 0 || state.uploading;
  const msgEl = document.getElementById("queueReadyMsg");
  if (msgEl) {
    msgEl.textContent =
      runnableCount > 0
        ? `${runnableCount} valid patch image(s) ready for screening.`
        : "Supply at least one valid radiographic patch to enable inspection.";
  }
}

function queueUploadedFiles(fileList) {
  const { allowed, minW, minH, maxW, maxH, maxMb } = getIngestionLimits();
  const maxBytes = maxMb * 1024 * 1024;
  const incoming = Array.from(fileList || []);
  if (!incoming.length) return;

  incoming.forEach((file) => {
    const ext = file.name.includes(".") ? `.${file.name.split(".").pop().toLowerCase()}` : "";
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    const validExt = allowed.has(ext);
    const withinSize = file.size > 0 && file.size <= maxBytes;
    let initStatus = "queued";
    let initError = null;
    if (!validExt) {
      initStatus = "invalid";
      initError = `Unsupported format '${ext || "unknown"}'`;
    } else if (!withinSize) {
      initStatus = "invalid";
      initError = file.size === 0 ? "Empty file (0 bytes)" : `File exceeds max patch size (${maxMb} MB)`;
    }

    const previewUrl = validExt ? URL.createObjectURL(file) : "";
    const entry = {
      id,
      file,
      name: file.name,
      size: file.size,
      previewUrl,
      dimsText: validExt ? "Reading dimensions..." : "Unsupported extension",
      status: initStatus,
      inspectionId: null,
      error: initError,
    };
    state.queuedFiles.push(entry);

    if (validExt) {
      const img = new Image();
      img.onload = () => {
        const w = img.naturalWidth;
        const h = img.naturalHeight;
        entry.dimsText = `${w}x${h} px`;
        if (w < minW || h < minH || w > maxW || h > maxH) {
          entry.status = "invalid";
          entry.error = `Dimensions ${w}x${h} px outside patch contract (${minW}-${maxW}x${minH}-${maxH} px; full-radiograph inspection not yet validated).`;
        }
        const dimsEl = document.querySelector(`[data-qdims="${id}"]`);
        if (dimsEl) dimsEl.textContent = `${entry.dimsText} | ${(file.size / 1024).toFixed(1)} KB`;
        const tagEl = document.querySelector(`[data-qstatus="${id}"]`);
        if (tagEl) {
          tagEl.textContent = entry.status;
          tagEl.className = `tag ${entry.status === "invalid" ? "tag-HUMAN_REVIEW" : "tag-neutral"}`;
        }
        const errEl = document.querySelector(`[data-qerror="${id}"]`);
        if (errEl) {
          errEl.textContent = entry.error || "";
          errEl.style.display = entry.error ? "block" : "none";
        }
        updateRunButtonState();
      };
      img.onerror = () => {
        entry.dimsText = "Preview unavailable (backend will verify magic bytes)";
        const dimsEl = document.querySelector(`[data-qdims="${id}"]`);
        if (dimsEl) dimsEl.textContent = `${entry.dimsText} | ${(file.size / 1024).toFixed(1)} KB`;
      };
      img.src = previewUrl;
    }
  });
  render();
}

function removeQueuedFile(id) {
  const idx = state.queuedFiles.findIndex((f) => f.id === id);
  if (idx >= 0) {
    if (state.queuedFiles[idx].previewUrl) URL.revokeObjectURL(state.queuedFiles[idx].previewUrl);
    state.queuedFiles.splice(idx, 1);
    render();
  }
}

async function runQueuedInspections() {
  const runnable = state.queuedFiles.filter((f) => f.status === "queued" || f.status === "failed");
  if (!runnable.length || state.uploading) return;

  state.uploading = true;
  state.uploadProgress = 0;
  render();

  let lastOkId = null;
  let succeeded = 0;
  let failed = 0;

  for (let i = 0; i < runnable.length; i++) {
    const item = runnable[i];
    item.status = "processing";
    item.error = null;
    state.uploadProgress = Math.round((i / runnable.length) * 100);
    render();

    try {
      const fd = new FormData();
      fd.append("file", item.file);
      const rep = await apiFetch(
        `/api/inspect?include_gradcam=${state.optGradcam}&include_segmentation=${state.optSegmentation}&include_stability=${state.optStability}`,
        { method: "POST", body: fd }
      );
      item.status = "complete";
      item.inspectionId = rep.inspection_id;
      lastOkId = rep.inspection_id;
      succeeded++;
    } catch (err) {
      item.status = "failed";
      item.error = err.message;
      failed++;
    }
    state.uploadProgress = Math.round(((i + 1) / runnable.length) * 100);
  }

  state.uploading = false;
  await fetchCoreState();
  await Promise.all([
    fetchHistoryFor(state.wbHistory, state.wbFilters),
    fetchHistoryFor(state.fullHistory, state.histFilters),
  ]);

  if (succeeded > 0) {
    ToastNotification(
      runnable.length === 1
        ? `Inspection ${lastOkId} complete`
        : `Completed ${succeeded}/${runnable.length} inspections${failed ? ` (${failed} failed)` : ""}`,
      failed ? "info" : "success"
    );
    if (runnable.length === 1 && lastOkId) {
      await openInspectionDetail(lastOkId);
      return;
    }
  } else {
    ToastNotification(`Inspection failed: ${runnable[0]?.error || "Unknown error"}`, "error");
  }
  render();
}

// ==================== PAGE RENDERERS ====================
function renderLiveTelemetryBlock(live, loadedModels) {
  const total = live.total_inspections ?? 0;
  const lastActivity = live.last_inspection_utc
    ? live.last_inspection_utc.replace("T", " ").slice(0, 19) + " UTC"
    : "No inspections yet";

  if (total === 0) {
    return `
      <div class="${state.analyticsRefreshing ? "telemetry-refreshing" : ""}">
        <div class="card-desc" style="margin-bottom:6px; font-weight:500;">Live Operational Telemetry</div>
        ${MetricStrip({
          items: [
            { label: "Inspections Performed", value: "0", countUp: 0, meta: "SQLite audit table empty" },
            { label: "Pending Human Reviews", value: "0", countUp: 0, meta: "No live records yet" },
            { label: "Model Availability", value: `${loadedModels} / 3 Ready`, meta: "ResNet18, EfficientNetB0, U-Net" },
            { label: "Recent Activity", value: "—", meta: "Awaiting first patch upload" },
          ],
        })}
        <div style="margin-top:10px;">
          ${EmptyState({
            title: "No Live Inspections Recorded Yet",
            message: "SQLite has 0 stored inspection records. Upload a weld patch below to populate live review rates, stability scores, and domain-shift telemetry.",
          })}
        </div>
      </div>
    `;
  }

  const classRates = live.class_review_rates || {};
  const stabCounts = live.stability_counts || {};
  const dsCounts = live.domain_shift_counts || {};
  const stabilityItems = ["stable", "moderate", "unstable", "not_evaluated", "unavailable"].map((key) => ({ key, label: key, value: stabCounts[key] || 0 }));
  const shiftItems = ["low", "moderate", "high", "not_evaluated", "unavailable"].map((key) => ({
    key,
    label: key === "not_evaluated" || key === "unavailable" ? key : `${key}_shift`,
    value: dsCounts[key] ?? dsCounts[`${key}_shift`] ?? 0,
  }));
  const distributionColors = { stable: "success", unstable: "warning", low: "success", moderate: "warning", high: "danger", not_evaluated: "unavailable", unavailable: "unavailable" };

  return `
    <div class="${state.analyticsRefreshing ? "telemetry-refreshing" : ""}">
      <div class="card-desc" style="margin-bottom:6px; font-weight:500;">Live Operational Telemetry (N=${total})</div>
      ${MetricStrip({
        items: [
          { label: "Inspections Performed", value: String(total), countUp: total, meta: `Agree ${pct(live.agreement_rate, 1)} | Last ${lastActivity}` },
          { label: "Pending Human Reviews", value: String(live.pending_reviews ?? 0), countUp: live.pending_reviews ?? 0, meta: `Review rate ${pct(live.human_review_rate, 1)}` },
          { label: "Mean Stability / Shift", value: "", countValues: [{ value: live.mean_stability_score }, { value: live.mean_domain_shift_score }], meta: "Perturbation score / Patch Z" },
          { label: "Model Availability", value: `${loadedModels} / 3 Ready`, meta: "ResNet18, EfficientNetB0, U-Net" },
        ],
      })}
      <div class="grid-3" style="margin-top:10px; gap:10px;">
        <div class="surface-card" style="padding:12px 14px;">
          <div class="metric-label" style="margin-bottom:6px;">Class-Specific Review Rates</div>
          <div class="class-rate-list">
            ${CANONICAL_CLASSES.map((cls) => {
              const info = classRates[cls] || {};
              const rate = Math.min(1, Math.max(0, Number(info.human_review_rate) || 0));
              return `<div class="class-rate-row">
                <div class="class-rate-label"><span>${esc(cls)}</span><span class="mono">${info.human_review_count ?? 0}/${info.total ?? 0} · ${pct(info.human_review_rate, 0)}</span></div>
                <div class="class-rate-track"><span style="width:${(rate * 100).toFixed(1)}%"></span></div>
              </div>`;
            }).join("")}
          </div>
        </div>
        <div class="surface-card" style="padding:12px 14px;">
          <div class="metric-label" style="margin-bottom:6px;">Live Stability Distribution</div>
          ${DistributionBar({ items: stabilityItems, colors: distributionColors })}
        </div>
        <div class="surface-card" style="padding:12px 14px;">
          <div class="metric-label" style="margin-bottom:6px;">Live Patch Domain-Shift Distribution</div>
          ${DistributionBar({ items: shiftItems, colors: distributionColors })}
        </div>
      </div>
    </div>
  `;
}

function renderWorkbenchPage() {
  const live = state.analyticsData?.live_database || {};
  const models = state.modelsStatus?.models || [];
  const loadedModels = models.filter((m) => m.loaded).length;
  const { minW, minH, maxW, maxH, maxMb } = getIngestionLimits();
  const runnableCount = state.queuedFiles.filter((f) => f.status === "queued" || f.status === "failed").length;

  return `
    ${PageHeader({
      title: "Inspection Workbench",
      subtitle: "Patch-level radiographic weld screening and model-assisted analysis.",
      actionsHtml: `
        ${SystemStatus({ modelsStatus: state.modelsStatus })}
        <button class="btn btn-sm refresh-button ${state.analyticsRefreshing ? "is-refreshing" : ""}" id="wbRefreshBtn" type="button" ${state.analyticsRefreshing ? "disabled" : ""}><svg class="refresh-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M20 7v5h-5M4 17v-5h5M5.6 9a7 7 0 0 1 11.6-2L20 12M4 12l2.8 5a7 7 0 0 0 11.6-2"/></svg>Refresh</button>
        <button class="btn btn-primary btn-sm" id="wbNewInspectBtn" type="button">New Inspection</button>
      `,
    })}

    ${LabScopeNotice({ configData: state.configData, patchContract: state.analyticsData?.patch_contract })}

    ${state.backendError ? ErrorState({ title: "Backend Connection Error", message: state.backendError, retryId: "retryBackendBtn" }) : ""}

    ${renderLiveTelemetryBlock(live, loadedModels)}

    <section class="surface-card upload-workbench ${state.uploading ? "is-processing" : ""}" id="uploadWorkbenchSection">
      <div class="card-header" style="margin-bottom:10px;">
        <div>
          <h2 class="card-title">Upload &amp; Screening Queue</h2>
          <p class="card-desc">Accepted patch formats: PNG, JPG, JPEG, BMP, TIF, TIFF (8-bit or 16-bit grayscale / RGB, ${minW}&times;${minH} to ${maxW}&times;${maxH} px, max ${maxMb} MB; magic-byte verified)</p>
        </div>
        <div style="display:flex; gap:14px; align-items:center; flex-wrap:wrap;">
          <label class="switch-control">
            <input type="checkbox" id="optGradcamChk" ${state.optGradcam ? "checked" : ""} /><span class="switch-track" aria-hidden="true"></span><span>Grad-CAM</span>
          </label>
          <label class="switch-control">
            <input type="checkbox" id="optSegChk" ${state.optSegmentation ? "checked" : ""} /><span class="switch-track" aria-hidden="true"></span><span>U-Net visual evidence</span>
          </label>
          <label class="switch-control">
            <input type="checkbox" id="optStabilityChk" ${state.optStability ? "checked" : ""} /><span class="switch-track" aria-hidden="true"></span><span>Perturbation Stability</span>
          </label>
        </div>
      </div>

      <div class="upload-zone" id="wbDropzone" role="button" tabindex="0" aria-label="Choose or drop radiographic patch images">
        <div class="upload-title">Drag and drop radiographic weld patches here, or click to browse files</div>
        <div class="upload-sub">Single patch or multi-file batch supported (${minW}&ndash;${maxW} px). Oversized full-radiograph strips are blocked before inference.</div>
        <div class="upload-format-pills" aria-label="Accepted patch formats and limits"><span>PNG</span><span>JPG</span><span>BMP</span><span>TIF</span><span class="mono">${minW}–${maxW} px</span><span class="mono">≤${maxMb} MB</span></div>
        <input type="file" id="wbFileInput" accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff" multiple style="display:none;" />
      </div>

      ${state.queuedFiles.length ? `
        <div class="preview-grid">
          ${state.queuedFiles.map((q) => `
            <div class="preview-item">
              ${q.previewUrl ? `<img class="preview-thumb" src="${q.previewUrl}" alt="${esc(q.name)}" />` : `<div class="preview-thumb"></div>`}
              <div class="preview-meta">
                <div class="preview-name" title="${esc(q.name)}">${esc(q.name)}</div>
                <div class="preview-dims" data-qdims="${q.id}">${esc(q.dimsText)} | ${(q.size / 1024).toFixed(1)} KB</div>
                <div style="margin-top:3px; display:flex; align-items:center; gap:6px;">
                  <span class="tag ${q.status === "complete" ? "tag-ok" : q.status === "failed" || q.status === "invalid" ? "tag-HUMAN_REVIEW" : q.status === "processing" ? "tag-info" : "tag-neutral"}" data-qstatus="${q.id}">${esc(q.status)}</span>
                  ${q.inspectionId ? `<button class="btn btn-sm" data-open-id="${esc(q.inspectionId)}" style="padding:2px 7px; font-size:11px;">Open</button>` : ""}
                </div>
                <div data-qerror="${q.id}" style="font-size:11px; color:var(--danger); margin-top:2px; display:${q.error ? "block" : "none"};">${esc(q.error || "")}</div>
              </div>
              <button class="btn btn-sm" data-remove-q="${q.id}" type="button" ${state.uploading ? "disabled" : ""}>Remove</button>
            </div>
          `).join("")}
        </div>
      ` : ""}

      ${state.uploading ? `
        <div class="progress-track" role="progressbar" aria-label="Resolved queued patches" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${state.uploadProgress}"><div class="progress-fill" style="width:${state.uploadProgress}%"></div></div>
        <div class="pipeline-status" role="status" aria-live="polite">Inspection request in progress · ${state.uploadProgress}% of queued patches resolved</div>
      ` : ""}
      <ol class="pipeline-tracker" aria-label="Sequential screening pipeline">
        <li><span>1</span><strong>Quality Q &amp; ResNet18</strong></li>
        <li><span>2</span><strong>EfficientNetB0 &amp; Calibration</strong></li>
        <li><span>3</span><strong>U-Net, Stability &amp; QGSE</strong></li>
      </ol>

      <div class="upload-toolbar">
        <div class="card-desc" id="queueReadyMsg">
          ${runnableCount > 0 ? `${runnableCount} valid patch image(s) ready for screening.` : "Supply at least one valid radiographic patch to enable inspection."}
        </div>
        <div style="display:flex; gap:8px;">
          ${state.queuedFiles.length ? `<button class="btn btn-sm" id="clearQueueBtn" type="button" ${state.uploading ? "disabled" : ""}>Clear Queue</button>` : ""}
          <button class="btn btn-primary" id="runInspectBtn" type="button" ${runnableCount === 0 || state.uploading ? "disabled" : ""}>
            ${state.uploading ? "Running..." : "Run Inspection"}
          </button>
        </div>
      </div>
    </section>

    <section class="surface-card">
      <div class="card-header">
        <div>
          <h2 class="card-title">Recent Inspection Records</h2>
          <p class="card-desc">Click any row to open the Detailed Radiographic Inspection Workstation</p>
        </div>
        <div class="filter-bar">
          <input type="text" id="wbSearchInput" placeholder="Search ID or filename..." value="${esc(state.wbFilters.search)}" />
          <select id="wbDecisionFilter">
            <option value="">All QGSE Decisions</option>
            <option value="PREDICTION" ${state.wbFilters.decision_state === "PREDICTION" ? "selected" : ""}>PREDICTION</option>
            <option value="POTENTIAL_DEFECT" ${state.wbFilters.decision_state === "POTENTIAL_DEFECT" ? "selected" : ""}>POTENTIAL_DEFECT</option>
            <option value="HUMAN_REVIEW" ${state.wbFilters.decision_state === "HUMAN_REVIEW" ? "selected" : ""}>HUMAN_REVIEW</option>
          </select>
          <select id="wbReviewFilter">
            <option value="">All Review Status</option>
            <option value="pending" ${state.wbFilters.review_status === "pending" ? "selected" : ""}>pending</option>
            <option value="approved" ${state.wbFilters.review_status === "approved" ? "selected" : ""}>approved</option>
            <option value="escalated" ${state.wbFilters.review_status === "escalated" ? "selected" : ""}>escalated</option>
            <option value="rejected" ${state.wbFilters.review_status === "rejected" ? "selected" : ""}>rejected</option>
            <option value="auto_screened" ${state.wbFilters.review_status === "auto_screened" ? "selected" : ""}>auto_screened</option>
          </select>
          <button class="btn btn-sm" id="wbFilterApplyBtn" type="button">Filter</button>
        </div>
      </div>

      ${InspectionTable({
        items: state.wbHistory.items,
        compact: state.settings.compactTables,
        sortBy: state.wbFilters.sort_by,
        sortDir: state.wbFilters.sort_dir,
      })}

      <div class="pagination-bar">
        <span>Showing ${state.wbHistory.items.length} of ${state.wbHistory.total} record(s)</span>
        <div style="display:flex; gap:6px;">
          <button class="btn btn-sm" id="wbPrevPage" ${state.wbHistory.offset === 0 ? "disabled" : ""}>Previous</button>
          <button class="btn btn-sm" id="wbNextPage" ${state.wbHistory.offset + state.wbHistory.limit >= state.wbHistory.total ? "disabled" : ""}>Next</button>
        </div>
      </div>
    </section>
  `;
}

function renderDetailPage() {
  const r = state.activeInspection;
  if (!r) {
    return `
      ${PageHeader({
        title: "Detailed Inspection Result",
        subtitle: "No inspection selected.",
        actionsHtml: `<button class="btn btn-sm" id="backFromDetailBtn">Back to Workbench</button>`,
      })}
      ${EmptyState({
        title: "No Inspection Loaded",
        message: "Select an inspection record from the Inspection Workbench or Inspection History.",
        actionHtml: `<button class="btn btn-primary btn-sm" id="backFromDetailBtn2">Go to Inspection Workbench</button>`,
      })}
    `;
  }

  const art = r.artifacts || {};
  const meta = r.image_metadata;
  const rn = r.models.resnet18;
  const eff = r.models.efficientnetb0;
  const seg = r.segmentation || {};
  const qgse = r.qgse_decision;
  const v = state.viewer;

  const vizOptions = [
    { key: "original", label: "Original X-ray", available: Boolean(art.original) },
    { key: "resnet_gradcam", label: "ResNet18 Grad-CAM", available: Boolean(art.gradcam_resnet18_overlay) },
    { key: "effnet_gradcam", label: "EffNetB0 Grad-CAM", available: Boolean(art.gradcam_effnet_overlay) },
    { key: "unet_seg", label: "U-Net Pseudo-Mask", available: Boolean(art.unet_mask || art.unet_prob_map) },
    { key: "overlay", label: "U-Net Overlay", available: Boolean(art.unet_overlay) },
  ].filter((o) => o.available);

  if (!vizOptions.some((o) => o.key === v.mode)) {
    v.mode = vizOptions[0]?.key || "original";
  }

  const getOverlayUrl = (mode) => {
    if (mode === "resnet_gradcam") return art.gradcam_resnet18_overlay;
    if (mode === "effnet_gradcam") return art.gradcam_effnet_overlay;
    if (mode === "unet_seg") return art.unet_prob_map || art.unet_mask;
    if (mode === "overlay") return art.unet_overlay;
    return null;
  };

  const activeOverlayUrl = v.showOriginalHold ? null : getOverlayUrl(v.mode);
  const activeModeLabel = v.showOriginalHold
    ? "Original X-ray (Toggle Active)"
    : vizOptions.find((o) => o.key === v.mode)?.label || "Original X-ray";
  const transformCss = `translate(${v.panX}px, ${v.panY}px) scale(${v.zoom})`;
  const filterCss = `contrast(${v.contrastPct}%)`;

  return `
    ${PageHeader({
      titleHtml: `Inspection <span class="mono">${esc(r.inspection_id)}</span>`,
      subtitleHtml: `${esc(meta.filename)} | ${meta.width}x${meta.height} px (${esc(meta.original_mode)}${meta.normalization_applied ? `, ${esc(meta.normalization_applied)}` : ""}) | <span class="mono">Pipeline ${esc(r.total_pipeline_ms)} ms</span>`,
      actionsHtml: `
        <button class="btn btn-sm" id="backFromDetailBtn" type="button">Back to ${state.previousRoute === "history" ? "History" : "Workbench"}</button>
        <button class="btn btn-primary btn-sm" id="detailNewInspectBtn" type="button">New Inspection</button>
      `,
    })}

    ${LabScopeNotice({ configData: state.configData, patchContract: r.patch_contract })}

    <div class="detail-layout">
      <!-- LEFT: GRAPHITE RADIOGRAPHIC WORKSTATION VIEWER -->
      <div class="detail-viewer-column">
        <div class="detail-viewer-sticky">
          <div class="viewer-shell">
            <div class="viewer-tools-row">
              <div class="segmented-control" role="tablist">
                ${vizOptions.map((o) => `
                  <button class="seg-btn ${v.mode === o.key && !v.showOriginalHold ? "active" : ""}" data-viz-mode="${o.key}" type="button">${esc(o.label)}</button>
                `).join("")}
              </div>
              <button class="viewer-btn ${v.compareSync ? "active" : ""}" id="toggleCompareSyncBtn" type="button">
                ${v.compareSync ? "Synced Compare: ON" : "Synced Compare: OFF"}
              </button>
            </div>

            <div class="viewer-tools-row">
              <div style="display:flex; gap:6px; flex-wrap:wrap;">
                <button class="viewer-btn" id="zoomInBtn" type="button">Zoom +</button>
                <button class="viewer-btn" id="zoomOutBtn" type="button">Zoom -</button>
                <button class="viewer-btn" id="fitViewBtn" type="button">Fit</button>
                <button class="viewer-btn" id="resetViewBtn" type="button">Reset</button>
                <button class="viewer-btn ${v.showOriginalHold ? "active" : ""}" id="toggleOriginalBtn" type="button">Original Toggle</button>
              </div>
              <span class="mono" style="font-size:11.5px; color:#C9CCC4;" id="zoomReadout">${Math.round(v.zoom * 100)}%</span>
            </div>

            <div class="viewer-canvas-grid ${v.compareSync ? "compare-mode" : ""}">
              ${v.compareSync ? `
                <div class="viewer-pane" data-pan-pane="left">
                  <span class="viewer-pane-label">Original X-ray (Synced)</span>
                  <div class="viewer-transform-layer" style="transform:${transformCss};">
                    <img src="${esc(art.original)}" alt="Original X-ray" style="filter:${filterCss};" />
                  </div>
                </div>
              ` : ""}

              <div class="viewer-pane" data-pan-pane="main">
                <span class="viewer-pane-label">${esc(activeModeLabel)}</span>
                <div class="viewer-transform-layer" style="transform:${transformCss};">
                  <img src="${esc(art.original)}" alt="Original Radiograph" style="filter:${filterCss};" />
                  ${activeOverlayUrl ? `<img id="activeOverlayLayer" src="${esc(activeOverlayUrl)}" alt="${esc(activeModeLabel)}" style="opacity:${v.overlayOpacity / 100}; filter:${filterCss};" />` : ""}
                </div>
              </div>
            </div>

            <div class="viewer-sliders">
              <div class="slider-group">
                <span>Overlay Opacity</span>
                <input type="range" id="overlayOpacitySlider" min="0" max="100" value="${v.overlayOpacity}" ${activeOverlayUrl ? "" : "disabled"} />
                <span class="mono" id="overlayOpacityVal">${v.overlayOpacity}%</span>
              </div>
              <div class="slider-group">
                <span>Display Contrast</span>
                <input type="range" id="contrastSlider" min="60" max="200" value="${v.contrastPct}" />
                <span class="mono" id="contrastVal">${v.contrastPct}%</span>
              </div>
            </div>

            <div class="viewer-disclaimer-row">
              <div><strong>Grad-CAM:</strong> Classifier attention, not defect boundaries.</div>
              <div><strong>U-Net:</strong> Weakly supervised pseudo-mask, not expert truth.</div>
            </div>
          </div>

          ${AuditTimeline({ inspection: r })}
        </div>
      </div>

      <!-- RIGHT: DECISION, SUPPORTING EVIDENCE, THEN HUMAN REVIEW -->
      <div style="display:flex; flex-direction:column; gap:14px;">
        ${QGSEDecisionPanel({ qgse, reviewStatus: r.human_review_status })}
        ${TwoStageScreeningPanel({ qgse, disagreement: r.disagreement })}
        ${GateMatrixPanel({ qgse, quality: r.quality, disagreement: r.disagreement, stability: r.stability, domainShift: r.domain_shift, segmentation: seg, calibration: r.calibration })}

        <div class="grid-2" style="gap:12px;">
          ${ModelPredictionPanel({
            title: "ResNet18",
            subtitle: "PyTorch",
            modelOutput: rn,
            barVariant: "primary",
            temperature: r.calibration.resnet18_temperature,
          })}
          ${ModelPredictionPanel({
            title: "EfficientNetB0",
            subtitle: "TensorFlow/Keras",
            modelOutput: eff,
            barVariant: "secondary",
            temperature: r.calibration.efficientnetb0_temperature,
          })}
        </div>

        ${QualityAssessmentPanel({ quality: r.quality })}
        ${ModelDisagreementPanel({ disagreement: r.disagreement, segmentation: seg, qgse })}
        ${PredictionStabilityPanel({ stability: r.stability })}
        ${DomainShiftPanel({ domainShift: r.domain_shift })}
        ${ReviewPanel({ inspection: r })}
      </div>
    </div>
  `;
}

function renderHistoryPage() {
  const f = state.histFilters;
  return `
    ${PageHeader({
      title: "Inspection History",
      subtitle: "Searchable SQLite audit trail preserving predictions, quality metrics, and reviewer sign-offs.",
      actionsHtml: `<button class="btn btn-sm refresh-button ${state.analyticsRefreshing ? "is-refreshing" : ""}" id="histRefreshBtn" type="button" ${state.analyticsRefreshing ? "disabled" : ""}><svg class="refresh-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M20 7v5h-5M4 17v-5h5M5.6 9a7 7 0 0 1 11.6-2L20 12M4 12l2.8 5a7 7 0 0 0 11.6-2"/></svg>Refresh</button>`,
    })}
    ${LabScopeNotice({ configData: state.configData, patchContract: state.analyticsData?.patch_contract })}

    <section class="surface-card">
      <div class="card-header">
        <div class="filter-bar">
          <input type="text" id="histSearch" placeholder="Search ID or filename..." value="${esc(f.search)}" />
          <select id="histDefect">
            <option value="">All Predicted Classes</option>
            ${CANONICAL_CLASSES.map((c) => `<option value="${c}" ${f.predicted_defect === c ? "selected" : ""}>${c}</option>`).join("")}
          </select>
          <select id="histDecision">
            <option value="">All QGSE Decisions</option>
            <option value="PREDICTION" ${f.decision_state === "PREDICTION" ? "selected" : ""}>PREDICTION</option>
            <option value="POTENTIAL_DEFECT" ${f.decision_state === "POTENTIAL_DEFECT" ? "selected" : ""}>POTENTIAL_DEFECT</option>
            <option value="HUMAN_REVIEW" ${f.decision_state === "HUMAN_REVIEW" ? "selected" : ""}>HUMAN_REVIEW</option>
          </select>
          <select id="histReview">
            <option value="">All Review Status</option>
            <option value="pending" ${f.review_status === "pending" ? "selected" : ""}>pending</option>
            <option value="approved" ${f.review_status === "approved" ? "selected" : ""}>approved</option>
            <option value="escalated" ${f.review_status === "escalated" ? "selected" : ""}>escalated</option>
            <option value="rejected" ${f.review_status === "rejected" ? "selected" : ""}>rejected</option>
            <option value="auto_screened" ${f.review_status === "auto_screened" ? "selected" : ""}>auto_screened</option>
          </select>
          <input type="date" id="histDateFrom" value="${esc(f.date_from)}" title="From date" />
          <input type="date" id="histDateTo" value="${esc(f.date_to)}" title="To date" />
          <button class="btn btn-primary btn-sm" id="histApplyBtn" type="button">Apply</button>
          <button class="btn btn-sm" id="histResetBtn" type="button">Reset</button>
        </div>
      </div>

      ${InspectionTable({
        items: state.fullHistory.items,
        compact: state.settings.compactTables,
        sortBy: f.sort_by,
        sortDir: f.sort_dir,
      })}

      <div class="pagination-bar">
        <span>Total matching records: ${state.fullHistory.total}</span>
        <div style="display:flex; gap:6px;">
          <button class="btn btn-sm" id="histPrevBtn" ${state.fullHistory.offset === 0 ? "disabled" : ""}>Previous</button>
          <button class="btn btn-sm" id="histNextBtn" ${state.fullHistory.offset + state.fullHistory.limit >= state.fullHistory.total ? "disabled" : ""}>Next</button>
        </div>
      </div>
    </section>
  `;
}

function renderGroupedCvSection(gcv) {
  if (!gcv || !gcv.track_a_vs_cluster_bootstrap_ci) {
    return EmptyState({
      title: "Track B Grouped CV Results Pending",
      message: "Run experiments/cv/run_grouped_cv.py --mode local_diagnostic to generate grouped_cv_results.json.",
    });
  }
  const execStatus = gcv.execution_status || {};
  const cis = gcv.track_a_vs_cluster_bootstrap_ci || {};
  const loro = gcv.loro_sensitivity_test_6_radiographs || [];
  const calEns = gcv.calibration_track_a_and_ensemble || {};
  const calLoro = gcv.calibration_track_b_val_loro_oof || {};
  const probe = gcv.track_b_5fold_frozen_probe_diagnostic;
  const fmtCi = (arr) => (Array.isArray(arr) && arr.length === 2 ? `[${pct(arr[0], 1)}, ${pct(arr[1], 1)}]` : "—");

  return `
    <div style="display:flex; flex-direction:column; gap:14px;">
      <div class="notice-bar">
        <strong>Execution Status:</strong>
        Track A Fixed Split: <span class="mono">${esc(execStatus.track_a_fixed_split || "EXECUTED")}</span> |
        Cluster CI &amp; LORO: <span class="mono">${esc(execStatus.track_b_cluster_bootstrap_and_loro || "EXECUTED")}</span> |
        Full Kaggle T4 Retraining: <span class="mono">${esc(execStatus.track_b_full_kaggle_t4_cnn_retraining || "SCRIPT-READY ONLY")}</span>
      </div>

      <div class="grid-2">
        <div class="table-wrap">
          <table class="compact-table">
            <thead><tr><th>Model (Test N=2,729, K=6 Films)</th><th>Point Acc</th><th>Track A Patch 95% CI</th><th>Track B Cluster 95% CI (K=6)</th><th>Width Ratio</th></tr></thead>
            <tbody>
              ${[
                ["resnet18", "ResNet18"],
                ["efficientnetb0", "EfficientNetB0"],
                ["dual_consensus", "Dual Consensus"],
              ].map(([k, lbl]) => {
                const row = cis[k];
                if (!row) return "";
                return `
                  <tr>
                    <td><strong>${esc(lbl)}</strong></td>
                    <td class="mono">${pct(row.point_accuracy, 2)}</td>
                    <td class="mono">${fmtCi(row.patch_ci95)}</td>
                    <td class="mono">${fmtCi(row.cluster_ci95)}</td>
                    <td class="mono">${row.ci_width_ratio ? `${row.ci_width_ratio}x` : "—"}</td>
                  </tr>
                `;
              }).join("")}
            </tbody>
          </table>
        </div>

        <div class="table-wrap">
          <table class="compact-table">
            <thead><tr><th>LORO Dropped Test Film</th><th>Dropped</th><th>ResNet18</th><th>EffNetB0</th><th>Dual Acc</th><th>&Delta; Dual</th></tr></thead>
            <tbody>
              ${loro.map((r) => `
                <tr>
                  <td class="mono"><strong>${esc(r.dropped_radiograph)}</strong></td>
                  <td class="mono">${r.n_dropped}</td>
                  <td class="mono">${pct(r.resnet18_acc, 2)}</td>
                  <td class="mono">${pct(r.efficientnetb0_acc, 2)}</td>
                  <td class="mono">${pct(r.dual_consensus_acc, 2)}</td>
                  <td class="mono">${r.delta_dual_acc >= 0 ? "+" : ""}${pct(r.delta_dual_acc, 2)}</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      </div>

      ${calEns.models ? `
        <div class="table-wrap">
          <table class="compact-table">
            <thead><tr><th>Calibration Variant (Track A Test N=2,729)</th><th>Test ECE</th><th>Test Brier</th><th>Test NLL</th><th>Val ECE</th></tr></thead>
            <tbody>
              ${[
                ["resnet18_uncalibrated", "ResNet18 Uncalibrated"],
                ["resnet18_calibrated", "ResNet18 Temp-Scaled"],
                ["efficientnetb0_uncalibrated", "EfficientNetB0 Uncalibrated"],
                ["efficientnetb0_calibrated", "EfficientNetB0 Temp-Scaled"],
                ["ensemble_uncalibrated_mean", "Ensemble Uncalibrated Mean"],
                ["ensemble_mean_of_calibrated", "Ensemble Mean of Calibrated"],
                ["ensemble_independently_calibrated_prob", "Ensemble Independently Calibrated (Prob Power)"],
                ["ensemble_independently_calibrated_logit", "Ensemble Independently Calibrated (Logit Mean)"],
              ].map(([k, lbl]) => {
                const m = calEns.models[k];
                if (!m) return "";
                return `
                  <tr>
                    <td>${esc(lbl)}</td>
                    <td class="mono">${fmtNum(m.test?.ece, 4)}</td>
                    <td class="mono">${fmtNum(m.test?.brier_score, 4)}</td>
                    <td class="mono">${fmtNum(m.test?.nll, 4)}</td>
                    <td class="mono">${fmtNum(m.val?.ece, 4)}</td>
                  </tr>
                `;
              }).join("")}
            </tbody>
          </table>
        </div>
      ` : ""}

      ${calLoro.oof_metrics ? `
        <div class="card-desc mono">
          Track B Validation 8-Film LORO OOF Calibration:
          Mean-of-Calibrated ECE=${fmtNum(calLoro.oof_metrics.ensemble_mean_of_oof_calibrated?.ece, 4)} (NLL=${fmtNum(calLoro.oof_metrics.ensemble_mean_of_oof_calibrated?.nll, 4)}) |
          Indep-Calibrated ECE=${fmtNum(calLoro.oof_metrics.ensemble_independently_oof_calibrated?.ece, 4)} (NLL=${fmtNum(calLoro.oof_metrics.ensemble_independently_oof_calibrated?.nll, 4)})
        </div>
      ` : ""}

      ${probe ? `
        <div class="surface-card" style="background:var(--surface-subtle);">
          <div class="card-header" style="margin-bottom:8px;">
            <div>
              <h3 class="card-title">5-Fold StratifiedGroupKFold Frozen-Embedding Probe (29 Radiographs)</h3>
              <p class="card-desc">${esc(probe.note || "")}</p>
            </div>
            <span class="tag tag-POTENTIAL_DEFECT">DIAGNOSTIC ONLY</span>
          </div>
          <div class="card-desc mono">
            OOF Dual Probe Acc: ${pct(probe.oof_summary?.dual_probe?.accuracy, 2)} | Macro-F1: ${fmtNum(probe.oof_summary?.dual_probe?.macro_f1, 4)} |
            Fold Mean&plusmn;Std: ${pct(probe.oof_summary?.fold_acc_mean_std?.dual?.[0], 1)} &plusmn; ${pct(probe.oof_summary?.fold_acc_mean_std?.dual?.[1], 1)}
          </div>
        </div>
      ` : ""}
    </div>
  `;
}

function renderModelPerformancePage() {
  const cmp = state.compareData;
  const live = state.analyticsData?.live_database || {};
  const models = state.modelsStatus?.models || [];
  const base = cmp?.baseline_comparison;
  const valBase = cmp?.validation_baseline;
  const cal = cmp?.calibration_summary;
  const rocs = cmp?.roc_curves_test;
  const groupedCv = cmp?.grouped_cv || state.analyticsData?.grouped_cv;

  if (!base) {
    return `
      ${PageHeader({ title: "Model Performance", subtitle: "Baseline classification, calibration, and hardware latency metrics." })}
      ${EmptyState({ title: "Baseline Evaluation Not Executed", message: "Run experiments/run_experiments.py to generate baseline_comparison.json." })}
    `;
  }

  return `
    ${PageHeader({
      title: "Model Performance",
      subtitle: "Separated Validation, Held-Out Test (6 source radiographs), Track B Grouped CV, and Live Operational metrics.",
    })}

    ${LabScopeNotice({ configData: state.configData, patchContract: state.analyticsData?.patch_contract })}

    <div class="notice-bar">
      <strong>Evaluation Scope Notice:</strong> ${esc(cmp.test_population_limitation)}
    </div>

    <div class="tabs-inline">
      <button class="tab-link ${state.performanceTab === "test" ? "active" : ""}" data-perf-tab="test" type="button">Held-Out Test Split (N=${base.n_test})</button>
      <button class="tab-link ${state.performanceTab === "validation" ? "active" : ""}" data-perf-tab="validation" type="button">Validation Split (N=${base.n_val})</button>
      <button class="tab-link ${state.performanceTab === "grouped" ? "active" : ""}" data-perf-tab="grouped" type="button">Track B: Grouped CV &amp; CIs (E11)</button>
      <button class="tab-link ${state.performanceTab === "live" ? "active" : ""}" data-perf-tab="live" type="button">Live Operational Telemetry</button>
    </div>

    ${state.performanceTab === "test" ? `
      <section class="surface-card">
        <div class="card-header">
          <div><h2 class="card-title">Held-Out Test Classification &amp; Calibration Summary</h2><p class="card-desc">Evaluated strictly on untouched RIAWELC-RS test split (N=${base.n_test}, 6 source radiographs)</p></div>
        </div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Model (Test Split)</th><th>Accuracy</th><th>Balanced Acc</th><th>Macro F1</th><th>Macro Recall</th><th>Calibrated ECE</th><th>Calibrated NLL</th></tr></thead>
            <tbody>
              <tr>
                <td><strong>ResNet18 (PyTorch)</strong></td>
                <td class="mono">${pct(base.resnet18.accuracy, 2)}</td>
                <td class="mono">${pct(base.resnet18.balanced_accuracy, 2)}</td>
                <td class="mono">${fmtNum(base.resnet18.macro_f1, 4)}</td>
                <td class="mono">${pct(base.resnet18.macro_recall, 2)}</td>
                <td class="mono">${cal ? fmtNum(cal.resnet18_test_calibrated.ece, 4) : "—"}</td>
                <td class="mono">${cal ? fmtNum(cal.resnet18_test_calibrated.nll, 4) : "—"}</td>
              </tr>
              <tr>
                <td><strong>EfficientNetB0 (TF/Keras)</strong></td>
                <td class="mono">${pct(base.efficientnetb0.accuracy, 2)}</td>
                <td class="mono">${pct(base.efficientnetb0.balanced_accuracy, 2)}</td>
                <td class="mono">${fmtNum(base.efficientnetb0.macro_f1, 4)}</td>
                <td class="mono">${pct(base.efficientnetb0.macro_recall, 2)}</td>
                <td class="mono">${cal ? fmtNum(cal.efficientnetb0_test_calibrated.ece, 4) : "—"}</td>
                <td class="mono">${cal ? fmtNum(cal.efficientnetb0_test_calibrated.nll, 4) : "—"}</td>
              </tr>
              <tr>
                <td><strong>Dual-Model Calibrated Mean</strong></td>
                <td class="mono">${pct(base.dual_consensus.accuracy, 2)}</td>
                <td class="mono">${pct(base.dual_consensus.balanced_accuracy, 2)}</td>
                <td class="mono">${fmtNum(base.dual_consensus.macro_f1, 4)}</td>
                <td class="mono">${pct(base.dual_consensus.macro_recall, 2)}</td>
                <td class="mono">${groupedCv?.calibration_track_a_and_ensemble?.models?.ensemble_mean_of_calibrated ? fmtNum(groupedCv.calibration_track_a_and_ensemble.models.ensemble_mean_of_calibrated.test.ece, 4) : "—"}</td>
                <td class="mono">${groupedCv?.calibration_track_a_and_ensemble?.models?.ensemble_mean_of_calibrated ? fmtNum(groupedCv.calibration_track_a_and_ensemble.models.ensemble_mean_of_calibrated.test.nll, 4) : "—"}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      <div class="grid-2">
        <div class="surface-card"><div class="chart-wrap"><canvas id="perfCmResnet" class="chart-canvas"></canvas></div></div>
        <div class="surface-card"><div class="chart-wrap"><canvas id="perfCmEffnet" class="chart-canvas"></canvas></div></div>
      </div>

      ${rocs ? `
        <div class="grid-2">
          <div class="surface-card"><div class="chart-wrap"><canvas id="perfRocResnet" class="chart-canvas"></canvas></div></div>
          <div class="surface-card"><div class="chart-wrap"><canvas id="perfRocEffnet" class="chart-canvas"></canvas></div></div>
        </div>
      ` : ""}

      <section class="surface-card">
        <div class="card-header"><h2 class="card-title">Per-Class Test Recall &amp; F1 Score</h2></div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Class</th><th>Support</th><th>ResNet18 Recall / F1</th><th>EfficientNetB0 Recall / F1</th><th>Dual Mean Recall / F1</th></tr></thead>
            <tbody>
              ${CANONICAL_CLASSES.map((c) => `
                <tr>
                  <td class="mono">${esc(c)}</td>
                  <td class="mono">${base.resnet18.per_class[c].support}</td>
                  <td class="mono">${pct(base.resnet18.per_class[c].recall, 1)} / ${fmtNum(base.resnet18.per_class[c].f1, 4)}</td>
                  <td class="mono">${pct(base.efficientnetb0.per_class[c].recall, 1)} / ${fmtNum(base.efficientnetb0.per_class[c].f1, 4)}</td>
                  <td class="mono">${pct(base.dual_consensus.per_class[c].recall, 1)} / ${fmtNum(base.dual_consensus.per_class[c].f1, 4)}</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      </section>
    ` : ""}

    ${state.performanceTab === "validation" ? `
      <section class="surface-card">
        <div class="card-header"><div><h2 class="card-title">Validation Split Performance (N=${base.n_val})</h2><p class="card-desc">Used exclusively for checkpoint selection, temperature scaling, and threshold tuning</p></div></div>
        ${valBase ? `
          <div class="table-wrap">
            <table>
              <thead><tr><th>Model (Validation Split)</th><th>Accuracy</th><th>Balanced Acc</th><th>Macro F1</th><th>Calibrated ECE</th><th>Calibrated NLL</th></tr></thead>
              <tbody>
                <tr>
                  <td><strong>ResNet18</strong></td>
                  <td class="mono">${pct(valBase.resnet18.accuracy, 2)}</td>
                  <td class="mono">${pct(valBase.resnet18.balanced_accuracy, 2)}</td>
                  <td class="mono">${fmtNum(valBase.resnet18.macro_f1, 4)}</td>
                  <td class="mono">${cal ? fmtNum(cal.resnet18_val_calibrated.ece, 4) : "—"}</td>
                  <td class="mono">${cal ? fmtNum(cal.resnet18_val_calibrated.nll, 4) : "—"}</td>
                </tr>
                <tr>
                  <td><strong>EfficientNetB0</strong></td>
                  <td class="mono">${pct(valBase.efficientnetb0.accuracy, 2)}</td>
                  <td class="mono">${pct(valBase.efficientnetb0.balanced_accuracy, 2)}</td>
                  <td class="mono">${fmtNum(valBase.efficientnetb0.macro_f1, 4)}</td>
                  <td class="mono">${cal ? fmtNum(cal.efficientnetb0_val_calibrated.ece, 4) : "—"}</td>
                  <td class="mono">${cal ? fmtNum(cal.efficientnetb0_val_calibrated.nll, 4) : "—"}</td>
                </tr>
              </tbody>
            </table>
          </div>
        ` : EmptyState({ title: "Validation Summary Unavailable", message: "Validation cache was not found on disk." })}
      </section>
    ` : ""}

    ${state.performanceTab === "grouped" ? `
      <section class="surface-card">
        <div class="card-header"><div><h2 class="card-title">Track A vs. Track B Grouped Evaluation &amp; Uncertainty (E11)</h2><p class="card-desc">6-radiograph cluster bootstrap CIs, Leave-One-Radiograph-Out (LORO), and ensemble calibration</p></div></div>
        ${renderGroupedCvSection(groupedCv)}
      </section>
    ` : ""}

    ${state.performanceTab === "live" ? `
      <section class="surface-card">
        <div class="card-header"><div><h2 class="card-title">Live Model Sizes &amp; Operational Latency</h2><p class="card-desc">Measured directly from deployed model files and live SQLite inspection records (N=${live.total_inspections ?? 0})</p></div></div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Model</th><th>Framework</th><th>Device</th><th>Checkpoint Size</th><th>Mean Live Latency</th><th>Status</th></tr></thead>
            <tbody>
              ${models.map((m) => {
                const lat = m.model_name === "ResNet18" ? live.avg_resnet18_ms : m.model_name === "EfficientNetB0" ? live.avg_efficientnetb0_ms : null;
                return `
                  <tr>
                    <td><strong>${esc(m.model_name)}</strong></td>
                    <td>${esc(m.framework)}</td>
                    <td class="mono">${esc(m.device)}</td>
                    <td class="mono">${m.file_size_mb ? `${m.file_size_mb} MB` : "—"}</td>
                    <td class="mono">${lat !== null && lat !== undefined ? `${lat} ms` : "Awaiting live inspection"}</td>
                    <td><span class="tag ${m.loaded ? "tag-ok" : "tag-HUMAN_REVIEW"}">${m.loaded ? "LOADED" : "ERROR"}</span></td>
                  </tr>
                `;
              }).join("")}
            </tbody>
          </table>
        </div>
      </section>
      ${renderLiveTelemetryBlock(live, models.filter((m) => m.loaded).length)}
    ` : ""}
  `;
}

function renderResearchAnalyticsPage() {
  const a = state.analyticsData;
  const qdist = a?.quality_distribution;
  const qhist = a?.test_quality_histograms;
  const disDist = a?.disagreement_distributions;
  const base = a?.baseline;
  const cal = a?.calibration;
  const sel = a?.selective_prediction;
  const mc = a?.matched_coverage?.selectors ? a.matched_coverage : null;
  const abl = a?.ablation?.ablation_table ? a.ablation : null;
  const twoSt = a?.two_stage_screening?.stage_a_defect_screening ? a.two_stage_screening : null;
  const dsAudit = a?.domain_shift?.all_29_source_groups ? a.domain_shift : null;
  const dsDet = a?.patch_domain_shift_detector?.test_detection_metrics ? a.patch_domain_shift_detector : null;
  const gcv = a?.grouped_cv?.track_a_vs_cluster_bootstrap_ci ? a.grouped_cv : null;
  const rob = a?.robustness;
  const stab = a?.stability;
  const errAn = a?.error_analysis;

  return `
    ${PageHeader({
      title: "Research Analytics",
      subtitle: "Quality-Gated Selective Ensemble (QGSE) evidence: matched coverage, RRT-30R shift, Group-CV CIs, two-stage screening, and U-Net ablation.",
    })}
    ${LabScopeNotice({ configData: state.configData, patchContract: state.analyticsData?.patch_contract })}

    <section class="surface-card">
      <div class="card-header">
        <div><h2 class="card-title">1. Matched-Coverage Selective Comparison (E8: 50%&ndash;90% Coverage)</h2><p class="card-desc">Fair comparison at identical acceptance coverage levels on RIAWELC-RS test split (N=2,729)</p></div>
      </div>
      ${mc ? `
        <div class="grid-2" style="margin-bottom:14px;">
          <div class="chart-wrap"><canvas id="matchedCovChart" class="chart-canvas"></canvas></div>
          <div class="chart-wrap"><canvas id="matchedF1Chart" class="chart-canvas"></canvas></div>
        </div>
        <div class="table-wrap">
          <table class="compact-table">
            <thead>
              <tr>
                <th>Selector</th>
                ${(mc.coverage_levels || [0.5, 0.6, 0.7, 0.8, 0.9]).map((c) => `<th>Acc @ ${Math.round(c * 100)}%</th>`).join("")}
                <th>False Clear @ 80%</th>
                <th>No-Defect Cov @ 80%</th>
                <th>Cluster 95% CI @ 80%</th>
              </tr>
            </thead>
            <tbody>
              ${Object.entries(mc.selectors).map(([name, rows]) => {
                const r80 = rows.find((x) => Math.abs((x.target_coverage ?? x.coverage) - 0.8) < 0.02);
                const ci80 = r80?.cluster_acc_ci95;
                return `
                  <tr>
                    <td><strong>${esc(name)}</strong></td>
                    ${rows.map((r) => `<td class="mono">${pct(r.accepted_accuracy, 2)}</td>`).join("")}
                    <td class="mono">${r80 ? pct(r80.false_clear_rate_among_defects, 2) : "—"}</td>
                    <td class="mono">${r80?.per_class_coverage?.no_defect !== undefined ? pct(r80.per_class_coverage.no_defect, 1) : "—"}</td>
                    <td class="mono">${ci80 ? `[${pct(ci80[0], 1)}, ${pct(ci80[1], 1)}]` : "—"}</td>
                  </tr>
                `;
              }).join("")}
            </tbody>
          </table>
        </div>
      ` : EmptyState({ title: "Matched-Coverage Results Pending", message: "Run experiments/selective_prediction/run_e8_e9_e10_e12.py to generate matched_coverage_e8.json." })}
    </section>

    <section class="surface-card">
      <div class="card-header">
        <div><h2 class="card-title">2. Full QGSE Component Ablation &amp; U-Net Role Audit (E10)</h2><p class="card-desc">Verifying whether U-Net hard gating adds classification value vs. non-gating visual evidence</p></div>
      </div>
      ${abl ? `
        ${abl.unet_hard_gate_audit ? `
          <div class="notice-bar" style="margin-bottom:12px;">
            <strong>U-Net Hard-Gate Audit:</strong>
            Val extra deferrals: <span class="mono">${abl.unet_hard_gate_audit.validation?.extra_cases_flagged_by_unet_gate ?? "—"}</span>
            (no_defect false alarm <span class="mono">${pct(abl.unet_hard_gate_audit.validation?.false_alarm_rate_on_nodefect, 2)}</span>) |
            Test extra deferrals: <span class="mono">${abl.unet_hard_gate_audit.testing?.extra_cases_flagged_by_unet_gate ?? "—"}</span>
            (no_defect false alarm <span class="mono">${pct(abl.unet_hard_gate_audit.testing?.false_alarm_rate_on_nodefect, 2)}</span>).
            ${esc(abl.unet_hard_gate_audit.conclusion || "")}
          </div>
        ` : ""}
        <div class="table-wrap">
          <table class="compact-table">
            <thead><tr><th>Ablation Variant</th><th>Coverage</th><th>Review</th><th>Accepted Acc</th><th>Cluster 95% CI</th><th>Macro F1</th><th>False Clear (Defects)</th></tr></thead>
            <tbody>
              ${abl.ablation_table.map((row) => `
                <tr>
                  <td>${esc(row.variant)}</td>
                  <td class="mono">${pct(row.coverage, 2)}</td>
                  <td class="mono">${pct(row.review_rate, 2)}</td>
                  <td class="mono">${pct(row.accepted_accuracy, 2)}</td>
                  <td class="mono">${row.cluster_acc_ci95 ? `[${pct(row.cluster_acc_ci95[0], 1)}, ${pct(row.cluster_acc_ci95[1], 1)}]` : "—"}</td>
                  <td class="mono">${row.accepted_macro_f1 !== undefined ? fmtNum(row.accepted_macro_f1, 4) : "—"}</td>
                  <td class="mono">${pct(row.false_clear_rate_among_defects ?? row.defect_miss_rate, 2)}</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
        ${sel?.risk_coverage_curves ? `<div class="chart-wrap" style="margin-top:14px;"><canvas id="rcChart" class="chart-canvas"></canvas></div>` : ""}
      ` : sel?.ablation_table ? `
        <div class="grid-2" style="margin-bottom:14px;">
          <div class="chart-wrap"><canvas id="rcChart" class="chart-canvas"></canvas></div>
          <div class="table-wrap">
            <table class="compact-table">
              <thead><tr><th>QGSE Variant</th><th>Coverage</th><th>Review</th><th>Accepted Acc</th><th>Miss Rate</th></tr></thead>
              <tbody>
                ${sel.ablation_table.map((row) => `
                  <tr>
                    <td>${esc(row.variant)}</td>
                    <td class="mono">${pct(row.coverage, 2)}</td>
                    <td class="mono">${pct(row.review_rate, 2)}</td>
                    <td class="mono">${pct(row.accepted_accuracy, 2)}</td>
                    <td class="mono">${pct(row.defect_miss_rate, 2)}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        </div>
      ` : EmptyState({ title: "Ablation Results Pending", message: "Run experiments/selective_prediction/run_e8_e9_e10_e12.py." })}
    </section>

    <section class="surface-card">
      <div class="card-header">
        <div><h2 class="card-title">3. Two-Stage P(defect) Screening &amp; Candidate Class Sets (E9)</h2><p class="card-desc">Separating defect vs. no_defect screening from Crack / Lack of Penetration subtype ambiguity</p></div>
      </div>
      ${twoSt ? `
        <div class="grid-2" style="margin-bottom:14px;">
          <div class="chart-wrap"><canvas id="twoStageChart" class="chart-canvas"></canvas></div>
          <div style="display:flex; flex-direction:column; gap:10px;">
            <div class="surface-card" style="background:var(--surface-subtle);">
              <div class="metric-label">Stage A &middot; Binary Defect Screening</div>
              <div class="mono" style="font-size:12px; margin-top:4px;">
                Val AUROC=${fmtNum(twoSt.stage_a_defect_screening.validation?.auroc, 4)} / AUPRC=${fmtNum(twoSt.stage_a_defect_screening.validation?.auprc, 4)}<br/>
                Test AUROC=${fmtNum(twoSt.stage_a_defect_screening.testing?.auroc, 4)} / AUPRC=${fmtNum(twoSt.stage_a_defect_screening.testing?.auprc, 4)}
              </div>
            </div>
            ${twoSt.stage_b_subtype_analysis ? `
              <div class="surface-card" style="background:var(--surface-subtle);">
                <div class="metric-label">Stage B &middot; Subtype &amp; Candidate Sets</div>
                <div class="mono" style="font-size:12px; margin-top:4px;">
                  Crack/LOP share of subtype errors: ${pct(twoSt.stage_b_subtype_analysis.crack_lop_share_of_subtype_errors, 1)} (${twoSt.stage_b_subtype_analysis.crack_lop_confusion_errors}/${twoSt.stage_b_subtype_analysis.total_subtype_errors})<br/>
                  Top-1 Test Acc: ${pct(twoSt.candidate_class_sets?.test_top1_accuracy, 2)} &rarr; Candidate-Set Cov: ${pct(twoSt.candidate_class_sets?.test_candidate_set_coverage, 2)}<br/>
                  RRT-30R Top-1 Acc: ${pct(twoSt.candidate_class_sets?.rrt30r_top1_accuracy, 2)} &rarr; Candidate-Set Cov: ${pct(twoSt.candidate_class_sets?.rrt30r_candidate_set_coverage, 2)}
                </div>
              </div>
            ` : ""}
          </div>
        </div>
        <div class="table-wrap">
          <table class="compact-table">
            <thead><tr><th>P(defect) Threshold (Test)</th><th>Sensitivity (Defect Recall)</th><th>Specificity (No-Defect)</th><th>Missed Defects (FN)</th><th>False Clear Rate</th></tr></thead>
            <tbody>
              ${(twoSt.stage_a_defect_screening.testing?.threshold_sweep || []).map((r) => `
                <tr>
                  <td class="mono">${fmtNum(r.threshold, 2)}</td>
                  <td class="mono">${pct(r.sensitivity_defect_recall, 2)}</td>
                  <td class="mono">${pct(r.specificity_nodefect, 2)}</td>
                  <td class="mono">${r.fn_missed_defects}</td>
                  <td class="mono">${pct(r.false_clear_rate_among_clears, 2)}</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      ` : EmptyState({ title: "Two-Stage Screening Results Pending", message: "Run experiments/selective_prediction/run_e8_e9_e10_e12.py." })}
    </section>

    <section class="surface-card">
      <div class="card-header">
        <div><h2 class="card-title">4. RRT-30R Source-Radiograph Shift &amp; Patch Domain-Shift Detector (E2 &amp; E7)</h2><p class="card-desc">Per-radiograph accuracy, LOP&rarr;Crack confusion, and training-fitted embedding shift detection</p></div>
      </div>
      ${dsAudit || dsDet ? `
        ${dsAudit?.rrt30r_deep_dive ? `
          <div class="notice-bar" style="margin-bottom:12px;">
            <strong>RRT-30R Deep Dive (N=${dsAudit.rrt30r_deep_dive.n_patches}):</strong>
            LOP&rarr;Crack consensus errors: <span class="mono">${dsAudit.rrt30r_deep_dive.lop_to_crack_consensus}</span>
            (${pct(dsAudit.rrt30r_deep_dive.share_of_all_lop_to_crack_errors, 1)} of all test LOP&rarr;Crack errors;
            ${pct(dsAudit.rrt30r_deep_dive.share_of_all_test_errors, 1)} of all test errors).
            ${dsDet?.test_detection_metrics ? ` | <strong>E7 Detector (Train-Fit):</strong> RRT-30R vs other test AUROC=<span class="mono">${fmtNum(dsDet.test_detection_metrics.rrt30r_vs_other_test_auroc_combined, 3)}</span>, RRT-30R TPR@val-p95=<span class="mono">${pct(dsDet.test_detection_metrics.rrt30r_tpr_at_val_p95, 1)}</span> (other FPR=<span class="mono">${pct(dsDet.test_detection_metrics.other_test_fpr_at_val_p95, 1)}</span>).` : ""}
          </div>
        ` : ""}
        <div class="grid-2" style="margin-bottom:12px;">
          <div class="chart-wrap"><canvas id="rrtShiftChart" class="chart-canvas"></canvas></div>
          <div class="table-wrap">
            <table class="compact-table">
              <thead><tr><th>Test Film</th><th>Patches</th><th>Consensus Acc</th><th>Mean JSD</th><th>Mean Shift Z</th><th>Flagged (&gt;p95)</th></tr></thead>
              <tbody>
                ${(dsDet?.per_test_radiograph || dsAudit?.all_29_source_groups?.testing || []).map((r) => {
                  const gRow = (dsAudit?.all_29_source_groups?.testing || []).find((x) => x.source_radiograph === r.source_radiograph);
                  return `
                    <tr>
                      <td class="mono"><strong>${esc(r.source_radiograph)}</strong></td>
                      <td class="mono">${r.n_patches}</td>
                      <td class="mono">${pct(r.consensus_acc ?? gRow?.classification?.consensus_acc, 2)}</td>
                      <td class="mono">${fmtNum(gRow?.classification?.mean_jsd, 4)}</td>
                      <td class="mono">${fmtNum(r.mean_combined_z ?? gRow?.domain_shift?.mean_combined_z, 3)}</td>
                      <td class="mono">${r.flagged_moderate_rate !== undefined ? pct(r.flagged_moderate_rate, 1) : "—"}</td>
                    </tr>
                  `;
                }).join("")}
              </tbody>
            </table>
          </div>
        </div>
      ` : EmptyState({ title: "Domain-Shift & RRT-30R Analysis Pending", message: "Run experiments/domain_shift/analyze_rrt30r.py." })}
    </section>

    <section class="surface-card">
      <div class="card-header">
        <div><h2 class="card-title">5. Track A vs. Track B Grouped Evaluation &amp; Cluster CIs (E11)</h2><p class="card-desc">6-radiograph cluster bootstrap CIs, LORO sensitivity, and ensemble calibration comparison</p></div>
      </div>
      ${renderGroupedCvSection(gcv)}
    </section>

    <section class="surface-card">
      <div class="card-header">
        <div><h2 class="card-title">6. Image-Quality Analysis (Non-Neural Vector Q)</h2><p class="card-desc">Distributions across RIAWELC-RS test split (N=2,729) and validation-derived tier counts</p></div>
      </div>
      ${qhist ? `
        <div class="grid-3">
          <div class="chart-wrap"><canvas id="qBlurChart" class="chart-canvas"></canvas></div>
          <div class="chart-wrap"><canvas id="qContrastChart" class="chart-canvas"></canvas></div>
          <div class="chart-wrap"><canvas id="qNoiseChart" class="chart-canvas"></canvas></div>
        </div>
      ` : EmptyState({ title: "Quality Histograms Unavailable", message: "Test cache not found." })}
      ${qdist ? `
        <div style="margin-top:12px;" class="card-desc mono">
          Test Quality Tiers: Good=${qdist.clean_test_tier_counts.Good}, Acceptable=${qdist.clean_test_tier_counts.Acceptable}, Uncertain=${qdist.clean_test_tier_counts.Uncertain}, Poor=${qdist.clean_test_tier_counts.Poor}
        </div>
      ` : ""}
    </section>

    <section class="surface-card">
      <div class="card-header">
        <div><h2 class="card-title">7. Dual-Model Disagreement Analysis (E4)</h2><p class="card-desc">Agreement percentage, Jensen-Shannon divergence (JSD), and disagreement by class</p></div>
      </div>
      ${base && disDist ? `
        <div class="grid-2">
          <div class="chart-wrap"><canvas id="jsdHistChart" class="chart-canvas"></canvas></div>
          <div class="chart-wrap"><canvas id="disByClassChart" class="chart-canvas"></canvas></div>
        </div>
        <div style="margin-top:12px;" class="card-desc mono">
          Test Agreement Rate: ${pct(base.agreement_analysis.agreement_rate, 2)} | Error when agreeing: ${pct(base.agreement_analysis.agree_error_rate, 2)} | Error when disagreeing: ${pct(base.agreement_analysis.disagree_error_rate, 2)}
          ${a.disagreement?.jsd_error_detection_auroc !== undefined ? ` | Error-Detection AUROC (JSD)=${fmtNum(a.disagreement.jsd_error_detection_auroc, 4)} | Ratio=${a.disagreement.disagree_vs_agree_error_ratio}x` : ""}
        </div>
      ` : EmptyState({ title: "Disagreement Analytics Not Generated", message: "Run experiments/run_experiments.py." })}
    </section>

    <section class="surface-card">
      <div class="card-header">
        <div><h2 class="card-title">8. Probability Calibration (Temperature Scaling, E3)</h2><p class="card-desc">Fitted on validation only (T_ResNet18=${cal?.resnet18_temperature ?? "—"}, T_EffNetB0=${cal?.efficientnetb0_temperature ?? "—"})</p></div>
      </div>
      ${cal ? `
        <div class="grid-2" style="margin-bottom:14px;">
          <div class="chart-wrap"><canvas id="calResnetChart" class="chart-canvas"></canvas></div>
          <div class="chart-wrap"><canvas id="calEffnetChart" class="chart-canvas"></canvas></div>
        </div>
        <div class="table-wrap">
          <table class="compact-table">
            <thead><tr><th>Test Model</th><th>Uncal ECE</th><th>Cal ECE</th><th>Uncal Brier</th><th>Cal Brier</th><th>Uncal NLL</th><th>Cal NLL</th></tr></thead>
            <tbody>
              <tr><td>ResNet18</td><td class="mono">${fmtNum(cal.resnet18_test_uncalibrated.ece, 4)}</td><td class="mono">${fmtNum(cal.resnet18_test_calibrated.ece, 4)}</td><td class="mono">${fmtNum(cal.resnet18_test_uncalibrated.brier_score, 4)}</td><td class="mono">${fmtNum(cal.resnet18_test_calibrated.brier_score, 4)}</td><td class="mono">${fmtNum(cal.resnet18_test_uncalibrated.nll, 4)}</td><td class="mono">${fmtNum(cal.resnet18_test_calibrated.nll, 4)}</td></tr>
              <tr><td>EfficientNetB0</td><td class="mono">${fmtNum(cal.efficientnetb0_test_uncalibrated.ece, 4)}</td><td class="mono">${fmtNum(cal.efficientnetb0_test_calibrated.ece, 4)}</td><td class="mono">${fmtNum(cal.efficientnetb0_test_uncalibrated.brier_score, 4)}</td><td class="mono">${fmtNum(cal.efficientnetb0_test_calibrated.brier_score, 4)}</td><td class="mono">${fmtNum(cal.efficientnetb0_test_uncalibrated.nll, 4)}</td><td class="mono">${fmtNum(cal.efficientnetb0_test_calibrated.nll, 4)}</td></tr>
            </tbody>
          </table>
        </div>
      ` : EmptyState({ title: "Calibration Results Missing", message: "Run experiments/run_experiments.py." })}
    </section>

    <section class="surface-card">
      <div class="card-header">
        <div><h2 class="card-title">9. Image-Quality Degradation Robustness (E5)</h2><p class="card-desc">Independent corruptions on all 2,729 test radiographs (clean archive unchanged)</p></div>
      </div>
      ${rob ? `
        <div class="chart-wrap" style="margin-bottom:14px;"><canvas id="robChart" class="chart-canvas"></canvas></div>
        <div class="table-wrap">
          <table class="compact-table">
            <thead><tr><th>Condition</th><th>ResNet18 Acc</th><th>EffNetB0 Acc</th><th>Quality Flagged</th><th>QGSE Coverage</th><th>QGSE Accepted Acc</th></tr></thead>
            <tbody>
              ${rob.conditions.map((c) => `
                <tr>
                  <td>${esc(c.label)}</td>
                  <td class="mono">${pct(c.resnet18_accuracy, 2)}</td>
                  <td class="mono">${pct(c.efficientnetb0_accuracy, 2)}</td>
                  <td class="mono">${pct(c.quality_poor_or_uncertain_rate, 2)}</td>
                  <td class="mono">${pct(c.qgse_coverage, 2)}</td>
                  <td class="mono">${c.qgse_coverage > 0 ? pct(c.qgse_accepted_accuracy, 2) : "100% Deferred"}</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      ` : EmptyState({ title: "Robustness Experiment Not Executed", message: "Run experiments/run_robustness.py." })}
    </section>

    <section class="surface-card">
      <div class="card-header">
        <div><h2 class="card-title">10. Perturbation Stability Analysis (E6)</h2><p class="card-desc">4 mild radiographic transformations across RIAWELC-RS test split (N=2,729)</p></div>
      </div>
      ${stab ? `
        <div class="grid-2" style="margin-bottom:12px;">
          <div class="table-wrap">
            <table class="compact-table">
              <thead><tr><th>Stability Tier</th><th>Count</th><th>Share</th><th>Test Error Rate</th></tr></thead>
              <tbody>
                ${["stable", "moderate", "unstable"].map((tier) => {
                  const row = stab.test_summary?.tier_breakdown?.[tier] || {};
                  return `
                    <tr>
                      <td><span class="tag ${tier === "stable" ? "tag-ok" : tier === "moderate" ? "tag-POTENTIAL_DEFECT" : "tag-HUMAN_REVIEW"}">${esc(tier)}</span></td>
                      <td class="mono">${row.count ?? "—"}</td>
                      <td class="mono">${pct(row.fraction, 2)}</td>
                      <td class="mono">${pct(row.error_rate, 2)}</td>
                    </tr>
                  `;
                }).join("")}
              </tbody>
            </table>
          </div>
          <div class="table-wrap">
            <table class="compact-table">
              <thead><tr><th>Perturbation</th><th>Consensus Flip Rate</th><th>Flips</th><th>Error When Flipped</th></tr></thead>
              <tbody>
                ${(stab.per_perturbation || []).map((p) => `
                  <tr>
                    <td class="mono" style="font-size:12px;">${esc(p.perturbation)}</td>
                    <td class="mono">${pct(p.consensus_flip_rate, 2)}</td>
                    <td class="mono">${p.flip_count}</td>
                    <td class="mono">${pct(p.error_rate_when_flipped, 2)}</td>
                  </tr>
                `).join("")}
              </tbody>
            </table>
          </div>
        </div>
        <div class="card-desc mono">
          Passed Stability Gate: ${stab.test_summary?.passed_stability_gate ?? "—"} (err ${pct(stab.test_summary?.error_rate_passed_stability, 2)}) |
          Flagged Unstable/Moderate: ${stab.test_summary?.flagged_unstable_or_moderate ?? "—"} (err ${pct(stab.test_summary?.error_rate_flagged_instability, 2)})
        </div>
      ` : EmptyState({ title: "Stability Experiment Not Executed", message: "Run experiments/run_stability_and_errors.py." })}
    </section>

    <section class="surface-card">
      <div class="card-header">
        <div><h2 class="card-title">11. Systematic Test Error Analysis (E12)</h2><p class="card-desc">Held-out failure modes, RRT-30R shift errors, and Crack/LOP candidate-set recovery</p></div>
      </div>
      ${errAn ? `
        <div class="table-wrap">
          <table class="compact-table">
            <thead><tr><th>Analysis Category</th><th>Count</th><th>Notes / Failure Pattern</th></tr></thead>
            <tbody>
              <tr><td>Correct Consensus Predictions</td><td class="mono">${errAn.categories.correct_predictions.count}</td><td>${pct(errAn.categories.correct_predictions.rate, 2)} of test set</td></tr>
              <tr><td>Incorrect Consensus Predictions</td><td class="mono">${errAn.categories.incorrect_predictions.count}</td><td>Caught for Human Review: ${errAn.categories.incorrect_predictions.human_review_caught_count}</td></tr>
              ${errAn.categories.rrt30r_domain_shift_errors ? `<tr><td>RRT-30R Domain-Shift Errors</td><td class="mono">${errAn.categories.rrt30r_domain_shift_errors.count}</td><td>Caught for Review: ${errAn.categories.rrt30r_domain_shift_errors.human_review_caught_count} | Candidate-Set Covered: ${errAn.categories.rrt30r_domain_shift_errors.candidate_set_covered_count}</td></tr>` : ""}
              ${errAn.categories.candidate_set_crack_lop_cases ? `<tr><td>Ambiguous Candidate-Set Cases</td><td class="mono">${errAn.categories.candidate_set_crack_lop_cases.count}</td><td>Candidate-Set Coverage: ${pct(errAn.categories.candidate_set_crack_lop_cases.candidate_set_coverage_rate, 2)}</td></tr>` : ""}
              <tr><td>High-Confidence Errors (&ge;75%)</td><td class="mono">${errAn.categories.high_confidence_errors.count}</td><td>Caught for Human Review: ${errAn.categories.high_confidence_errors.human_review_caught_count}</td></tr>
              <tr><td>Dual-Model Disagreements</td><td class="mono">${errAn.categories.model_disagreement.count}</td><td>Group error rate: ${pct(errAn.categories.model_disagreement.error_rate_within_group, 2)}</td></tr>
              <tr><td>Unstable / Moderate Predictions</td><td class="mono">${errAn.categories.unstable_predictions.count}</td><td>Group error rate: ${pct(errAn.categories.unstable_predictions.error_rate_within_group, 2)}</td></tr>
              <tr><td>Low-Quality Inputs (Uncertain/Poor)</td><td class="mono">${errAn.categories.low_quality_inputs.count}</td><td>Group error rate: ${pct(errAn.categories.low_quality_inputs.error_rate_within_group, 2)}</td></tr>
            </tbody>
          </table>
        </div>
      ` : EmptyState({ title: "Error Analysis Not Generated", message: "Run experiments/run_stability_and_errors.py." })}
    </section>
  `;
}

function renderModelConfigPage() {
  const cfg = state.configData;
  const models = state.modelsStatus?.models || [];
  if (!cfg) {
    return `${PageHeader({ title: "Model Configuration", subtitle: "Read-only model contracts and validation-frozen thresholds." })}${LoadingState({ rows: 4 })}`;
  }
  const ing = cfg.ingestion || {};
  const qgse = cfg.qgse || {};
  const dsCfg = cfg.domain_shift || {};
  return `
    ${PageHeader({
      title: "Model Configuration",
      subtitle: "Verified model contracts, patch ingestion bounds, temperature scaling, and validation-derived QGSE thresholds.",
    })}

    ${LabScopeNotice({ configData: cfg, patchContract: ing.patch_contract })}

    <section class="surface-card">
      <div class="card-header"><h2 class="card-title">Core Deep-Learning Models (Strictly 3)</h2></div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>Model</th><th>Framework</th><th>Input Shape</th><th>Output Shape</th><th>Preprocessing</th><th>Artifact</th></tr></thead>
          <tbody>
            ${models.map((m) => {
              const key = m.model_name === "ResNet18" ? "resnet18" : m.model_name === "EfficientNetB0" ? "efficientnetb0" : "unet";
              const mc = cfg.models?.[key] || {};
              return `
                <tr>
                  <td><strong>${esc(m.model_name)}</strong><div class="card-desc mono">${esc(m.version)}</div></td>
                  <td>${esc(m.framework)}</td>
                  <td class="mono">${esc(JSON.stringify(m.input_shape))}</td>
                  <td class="mono">${esc(JSON.stringify(m.output_shape))}</td>
                  <td class="mono" style="font-size:12px;">${esc(mc.scaling || "—")}</td>
                  <td class="mono" style="font-size:12px;">${esc(mc.checkpoint_path || m.checkpoint_path)}</td>
                </tr>
              `;
            }).join("")}
          </tbody>
        </table>
      </div>
    </section>

    <div class="grid-2">
      <section class="surface-card">
        <div class="card-header"><div><h2 class="card-title">Calibration &amp; QGSE Decision Thresholds</h2><p class="card-desc">${esc(qgse.source || "")}</p></div></div>
        <table class="compact-table">
          <tbody>
            <tr><td>ResNet18 / EffNetB0 Temperature</td><td class="mono">${cfg.calibration?.resnet18_temperature} / ${cfg.calibration?.efficientnetb0_temperature}</td></tr>
            <tr><td>Ensemble Combination / Calibrated</td><td class="mono">${esc(cfg.calibration?.ensemble_method || "mean_calibrated_probabilities")} / ${Boolean(cfg.calibration?.ensemble_calibration_applied)} (T=${cfg.calibration?.ensemble_temperature ?? 1.0})</td></tr>
            <tr><td>Min Calibrated Confidence</td><td class="mono">${qgse.min_calibrated_confidence}</td></tr>
            <tr><td>Min Probability Margin</td><td class="mono">${qgse.min_probability_margin}</td></tr>
            <tr><td>Max Predictive Entropy / JSD</td><td class="mono">${qgse.max_predictive_entropy} / ${qgse.max_js_divergence}</td></tr>
            <tr><td>Stage A P(defect) / False-Clear Guard</td><td class="mono">${qgse.stage_a_defect_threshold ?? 0.5} / ${qgse.stage_a_false_clear_guard_threshold ?? 0.25}</td></tr>
            <tr><td>Require Model Agreement</td><td class="mono">${qgse.require_model_agreement_for_auto_prediction}</td></tr>
            <tr><td>U-Net Hard Decision Gate</td><td class="mono">${Boolean(qgse.use_unet_as_hard_gate)} (${esc(qgse.unet_role || "supporting_visual_evidence_only")})</td></tr>
            <tr><td>Stability Max Flip Rate / JSD</td><td class="mono">${cfg.stability?.max_flip_rate ?? 0.25} / ${cfg.stability?.max_mean_jsd ?? 0.06}</td></tr>
            <tr><td>Domain-Shift Gate / Reference</td><td class="mono">${Boolean(qgse.enable_domain_shift_gate)} | ${esc(dsCfg.reference_stats_path || "—")}</td></tr>
          </tbody>
        </table>
      </section>

      <section class="surface-card">
        <div class="card-header"><div><h2 class="card-title">Quality Thresholds &amp; Patch Ingestion Contract</h2><p class="card-desc">${esc(cfg.quality_thresholds?.source || "")}</p></div></div>
        <table class="compact-table">
          <tbody>
            <tr><td>Patch Dimensions (Min / Max)</td><td class="mono">${ing.min_width ?? 64}&times;${ing.min_height ?? 64} to ${ing.max_width ?? 512}&times;${ing.max_height ?? 512} px</td></tr>
            <tr><td>Max File Size / Magic Bytes</td><td class="mono">${ing.max_file_size_mb ?? 10} MB / enforced=${Boolean(ing.enforce_magic_bytes ?? true)}</td></tr>
            <tr><td>Blur Poor / Acceptable</td><td class="mono">&lt; ${cfg.quality_thresholds?.blur_laplacian_var_poor} / &lt; ${cfg.quality_thresholds?.blur_laplacian_var_acceptable}</td></tr>
            <tr><td>Contrast Poor / Acceptable</td><td class="mono">&lt; ${cfg.quality_thresholds?.contrast_std_poor} / &lt; ${cfg.quality_thresholds?.contrast_std_acceptable}</td></tr>
            <tr><td>Noise &sigma; Acceptable / Poor</td><td class="mono">&gt; ${cfg.quality_thresholds?.noise_sigma_acceptable} / &gt; ${cfg.quality_thresholds?.noise_sigma_poor}</td></tr>
            <tr><td>Brightness Range</td><td class="mono">${cfg.quality_thresholds?.brightness_mean_low} – ${cfg.quality_thresholds?.brightness_mean_high}</td></tr>
            <tr><td>Clipping Fraction Poor / Min Res</td><td class="mono">&gt; ${cfg.quality_thresholds?.clipping_fraction_poor} / ${cfg.quality_thresholds?.min_resolution} px</td></tr>
          </tbody>
        </table>
      </section>
    </div>
  `;
}

function renderSettingsPage() {
  const s = state.settings;
  return `
    ${PageHeader({
      title: "Settings",
      subtitle: "Workstation inspection defaults and interface accessibility preferences.",
    })}

    <section class="surface-card" style="max-width:720px;">
      <div class="card-header"><h2 class="card-title">Workstation Defaults (Saved Locally)</h2></div>
      <div style="display:flex; flex-direction:column; gap:14px;">
        <label style="display:flex; justify-content:space-between; align-items:center;">
          <span>Enable Grad-CAM explanations by default</span>
          <input type="checkbox" id="setGradcam" ${s.defaultGradcam ? "checked" : ""} />
        </label>
        <label style="display:flex; justify-content:space-between; align-items:center;">
          <span>Enable U-Net segmentation by default</span>
          <input type="checkbox" id="setSeg" ${s.defaultSegmentation ? "checked" : ""} />
        </label>
        <label style="display:flex; justify-content:space-between; align-items:center;">
          <span>Enable Perturbation Stability test by default</span>
          <input type="checkbox" id="setStability" ${s.defaultStability ? "checked" : ""} />
        </label>
        <label style="display:flex; justify-content:space-between; align-items:center;">
          <span>Open radiograph viewer in Synchronized Compare mode</span>
          <input type="checkbox" id="setCompare" ${s.defaultCompareMode ? "checked" : ""} />
        </label>
        <label style="display:flex; justify-content:space-between; align-items:center;">
          <span>Compact inspection table density</span>
          <input type="checkbox" id="setCompact" ${s.compactTables ? "checked" : ""} />
        </label>
        <label style="display:flex; justify-content:space-between; align-items:center;">
          <span>Reduce interface transitions</span>
          <input type="checkbox" id="setReducedMotion" ${s.reducedMotion ? "checked" : ""} />
        </label>
        <label style="display:flex; justify-content:space-between; align-items:center; gap:16px;">
          <span>Default overlay opacity (%)</span>
          <input type="number" id="setOpacity" min="10" max="100" value="${s.defaultOverlayOpacity}" style="width:90px; padding:6px 8px; border:1px solid var(--border-strong); border-radius:4px;" />
        </label>
        <div style="display:flex; gap:10px; margin-top:6px;">
          <button class="btn btn-primary" id="saveSettingsBtn" type="button">Save Preferences</button>
          <button class="btn" id="pingBackendBtn" type="button">Check Backend Health</button>
        </div>
      </div>
    </section>
  `;
}

// ==================== CHART HYDRATION & EVENT WIRING ====================
function hydrateCharts() {
  if (state.route === "performance" && state.performanceTab === "test" && state.compareData?.baseline_comparison) {
    const b = state.compareData.baseline_comparison;
    renderConfusionMatrix(document.getElementById("perfCmResnet"), b.resnet18.confusion_matrix, CANONICAL_CLASSES, "ResNet18 Test Confusion Matrix");
    renderConfusionMatrix(document.getElementById("perfCmEffnet"), b.efficientnetb0.confusion_matrix, CANONICAL_CLASSES, "EfficientNetB0 Test Confusion Matrix");
    const rocs = state.compareData.roc_curves_test;
    if (rocs) {
      const colors = ["#D95D24", "#477A92", "#059669", "#D97706"];
      const mkSeries = (m) => [
        { label: "Chance", points: [[0, 0], [1, 1]], color: "#A6AAA2", dashed: true },
        ...CANONICAL_CLASSES.map((c, i) => ({
          label: `${c} (AUC=${m[c].auc.toFixed(3)})`,
          points: m[c].points,
          color: colors[i],
          pointRadius: 2.5,
        })),
      ];
      renderLinePlot(document.getElementById("perfRocResnet"), mkSeries(rocs.resnet18), {
        title: "ResNet18 One-vs-Rest ROC (Test)", xLabel: "False Positive Rate", yLabel: "True Positive Rate",
      });
      renderLinePlot(document.getElementById("perfRocEffnet"), mkSeries(rocs.efficientnetb0), {
        title: "EfficientNetB0 One-vs-Rest ROC (Test)", xLabel: "False Positive Rate", yLabel: "True Positive Rate",
      });
    }
  }

  if (state.route === "analytics" && state.analyticsData) {
    const a = state.analyticsData;
    if (a.matched_coverage?.selectors) {
      const mcColors = ["#94a3b8", "#64748b", "#477A92", "#111318", "#D97706", "#059669", "#D95D24"];
      const sels = Object.entries(a.matched_coverage.selectors);
      const allAccs = sels.flatMap(([, rows]) => rows.map((r) => r.accepted_accuracy)).filter((v) => v !== undefined);
      const allF1s = sels.flatMap(([, rows]) => rows.map((r) => r.accepted_macro_f1)).filter((v) => v !== undefined);
      const accMin = allAccs.length ? Math.max(0, Math.floor((Math.min(...allAccs) - 0.03) * 20) / 20) : 0.75;
      const accMax = allAccs.length ? Math.min(1, Math.ceil((Math.max(...allAccs) + 0.02) * 20) / 20) : 1.0;
      const f1Min = allF1s.length ? Math.max(0, Math.floor((Math.min(...allF1s) - 0.03) * 20) / 20) : 0.70;
      const f1Max = allF1s.length ? Math.min(1, Math.ceil((Math.max(...allF1s) + 0.02) * 20) / 20) : 1.0;

      renderLinePlot(
        document.getElementById("matchedCovChart"),
        sels.map(([name, rows], idx) => ({
          label: name,
          points: rows.map((r) => [r.target_coverage ?? r.coverage, r.accepted_accuracy]),
          color: mcColors[idx % mcColors.length],
          pointRadius: name.includes("Improved") ? 6 : 3.5,
        })),
        {
          title: "E8: Matched-Coverage Accepted Accuracy",
          xLabel: "Matched Coverage",
          yLabel: "Accepted Accuracy",
          yMin: accMin,
          yMax: accMax,
          xTicks: (a.matched_coverage.coverage_levels || [0.5, 0.6, 0.7, 0.8, 0.9]).map((c) => [c, `${Math.round(c * 100)}%`]),
        }
      );
      renderLinePlot(
        document.getElementById("matchedF1Chart"),
        sels.map(([name, rows], idx) => ({
          label: name,
          points: rows.map((r) => [r.target_coverage ?? r.coverage, r.accepted_macro_f1]),
          color: mcColors[idx % mcColors.length],
          pointRadius: name.includes("Improved") ? 6 : 3.5,
        })),
        {
          title: "E8: Matched-Coverage Accepted Macro-F1",
          xLabel: "Matched Coverage",
          yLabel: "Accepted Macro-F1",
          yMin: f1Min,
          yMax: f1Max,
          xTicks: (a.matched_coverage.coverage_levels || [0.5, 0.6, 0.7, 0.8, 0.9]).map((c) => [c, `${Math.round(c * 100)}%`]),
        }
      );
    }
    if (a.two_stage_screening?.stage_a_defect_screening?.testing?.threshold_sweep) {
      const sweep = a.two_stage_screening.stage_a_defect_screening.testing.threshold_sweep;
      const vals = sweep.flatMap((r) => [r.sensitivity_defect_recall, r.specificity_nodefect]).filter((v) => v !== undefined);
      const tsMin = vals.length ? Math.max(0, Math.floor((Math.min(...vals) - 0.03) * 20) / 20) : 0.7;
      renderLinePlot(
        document.getElementById("twoStageChart"),
        [
          { label: "Defect Recall (Sensitivity)", points: sweep.map((r) => [r.threshold, r.sensitivity_defect_recall]), color: "#D95D24", pointRadius: 4 },
          { label: "No-Defect Specificity", points: sweep.map((r) => [r.threshold, r.specificity_nodefect]), color: "#477A92", pointRadius: 4 },
        ],
        {
          title: "E9 Stage A: P(defect) Sensitivity vs. Specificity",
          xLabel: "P(defect) Threshold",
          yLabel: "Rate",
          yMin: tsMin,
          yMax: 1.0,
        }
      );
    }
    if (a.patch_domain_shift_detector?.per_test_radiograph || a.domain_shift?.all_29_source_groups?.testing) {
      const radRows = a.patch_domain_shift_detector?.per_test_radiograph || a.domain_shift.all_29_source_groups.testing;
      renderBarChart(
        document.getElementById("rrtShiftChart"),
        radRows.map((r) => ({
          label: r.source_radiograph,
          value: Number(((r.consensus_acc ?? r.classification?.consensus_acc ?? 0) * 100).toFixed(1)),
          color: r.source_radiograph === "RRT-30R" ? "#DC2626" : "#059669",
        })),
        {
          title: "E2/E7: Test Accuracy (%) by Source Radiograph",
          xLabel: "Source Radiograph (K=6)",
          yLabel: "Accuracy (%)",
        }
      );
    }
    if (a.test_quality_histograms) {
      const h = a.test_quality_histograms;
      renderBarChart(document.getElementById("qBlurChart"), h.blur.map((x) => ({ label: x.range, value: x.count })), {
        title: "Blur (Laplacian Var) Distribution", xLabel: "Laplacian Var Bin", yLabel: "Images", color: "#477A92",
      });
      renderBarChart(document.getElementById("qContrastChart"), h.contrast.map((x) => ({ label: x.range, value: x.count })), {
        title: "Contrast (Std) Distribution", xLabel: "Std Bin", yLabel: "Images", color: "#059669",
      });
      renderBarChart(document.getElementById("qNoiseChart"), h.noise.map((x) => ({ label: x.range, value: x.count })), {
        title: "Noise (Sigma) Distribution", xLabel: "Sigma Bin", yLabel: "Images", color: "#D97706",
      });
    }
    if (a.disagreement_distributions) {
      const dd = a.disagreement_distributions;
      renderBarChart(document.getElementById("jsdHistChart"), dd.jsd_histogram.map((x) => ({ label: x.bin, value: x.count })), {
        title: "Jensen-Shannon Divergence Distribution", xLabel: "JSD Bin", yLabel: "Test Images", color: "#111318",
      });
      renderBarChart(
        document.getElementById("disByClassChart"),
        CANONICAL_CLASSES.map((c) => ({ label: c, value: Number((dd.by_true_class[c].disagreement_rate * 100).toFixed(2)) })),
        { title: "Disagreement Rate (%) by True Class", xLabel: "True Class", yLabel: "Disagreement (%)", color: "#D95D24" }
      );
    }
    if (a.calibration) {
      const cal = a.calibration;
      const pts = (bins) => bins.filter((b) => b.count > 0).map((b) => [b.confidence, b.accuracy]);
      renderLinePlot(document.getElementById("calResnetChart"), [
        { label: "Perfect", points: [[0, 0], [1, 1]], color: "#A6AAA2", dashed: true },
        { label: `Uncalibrated (ECE=${cal.resnet18_test_uncalibrated.ece})`, points: pts(cal.resnet18_test_uncalibrated.bins), color: "#D97706" },
        { label: `Temp-Scaled (ECE=${cal.resnet18_test_calibrated.ece})`, points: pts(cal.resnet18_test_calibrated.bins), color: "#D95D24" },
      ], { title: "ResNet18 Test Reliability Diagram", xLabel: "Confidence", yLabel: "Empirical Accuracy" });
      renderLinePlot(document.getElementById("calEffnetChart"), [
        { label: "Perfect", points: [[0, 0], [1, 1]], color: "#A6AAA2", dashed: true },
        { label: `Uncalibrated (ECE=${cal.efficientnetb0_test_uncalibrated.ece})`, points: pts(cal.efficientnetb0_test_uncalibrated.bins), color: "#D97706" },
        { label: `Temp-Scaled (ECE=${cal.efficientnetb0_test_calibrated.ece})`, points: pts(cal.efficientnetb0_test_calibrated.bins), color: "#059669" },
      ], { title: "EfficientNetB0 Test Reliability Diagram", xLabel: "Confidence", yLabel: "Empirical Accuracy" });
    }
    if (a.selective_prediction) {
      const sel = a.selective_prediction;
      const rc = sel.risk_coverage_curves;
      renderLinePlot(document.getElementById("rcChart"), [
        { label: "ResNet18 Conf", points: rc.resnet18.map((p) => [p.coverage, p.risk]), color: "#477A92", pointRadius: 3 },
        { label: "EffNetB0 Conf", points: rc.efficientnetb0.map((p) => [p.coverage, p.risk]), color: "#D97706", pointRadius: 3 },
        { label: "Consensus Conf", points: rc.consensus.map((p) => [p.coverage, p.risk]), color: "#111318", pointRadius: 3 },
        { label: "Full QGSE", points: [[sel.qgse_test_summary.coverage, sel.qgse_test_summary.accepted_error_rate]], color: "#D95D24", pointRadius: 8 },
      ], { title: "E7: Selective Risk-Coverage Curve", xLabel: "Coverage", yLabel: "Accepted Error Rate", yMin: 0, yMax: 0.25 });
    }
    if (a.robustness) {
      const conds = a.robustness.conditions;
      const validQgse = conds.map((c, i) => [i, c.qgse_coverage > 0 ? c.qgse_accepted_accuracy : null]).filter((p) => p[1] !== null);
      renderLinePlot(document.getElementById("robChart"), [
        { label: "ResNet18 (100%)", points: conds.map((c, i) => [i, c.resnet18_accuracy]), color: "#477A92" },
        { label: "EffNetB0 (100%)", points: conds.map((c, i) => [i, c.efficientnetb0_accuracy]), color: "#D97706" },
        { label: "QGSE Accepted", points: validQgse, color: "#059669" },
      ], {
        title: "E5: Accuracy Under Controlled Degradation (N=2,729)",
        xLabel: "Degradation Condition",
        yLabel: "Accuracy",
        yMin: 0.65,
        yMax: 0.94,
        xTicks: conds.map((c, i) => [i, c.short_name]),
      });
    }
  }
}

function wireRouteEvents() {
  const root = document.getElementById("workspaceRoot");

  // Shared retry / refresh / navigation buttons
  document.getElementById("retryBackendBtn")?.addEventListener("click", refreshAll);
  document.getElementById("wbRefreshBtn")?.addEventListener("click", refreshAll);
  document.getElementById("histRefreshBtn")?.addEventListener("click", refreshAll);
  document.getElementById("wbNewInspectBtn")?.addEventListener("click", () => {
    document.getElementById("uploadWorkbenchSection")?.scrollIntoView({ behavior: "smooth" });
    document.getElementById("wbFileInput")?.click();
  });

  // Upload zone
  const dz = document.getElementById("wbDropzone");
  const fi = document.getElementById("wbFileInput");
  if (dz && fi) {
    let dragDepth = 0;
    dz.addEventListener("click", () => fi.click());
    dz.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fi.click();
      }
    });
    dz.addEventListener("dragenter", (e) => {
      e.preventDefault();
      dragDepth += 1;
      dz.classList.add("dragover");
    });
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
    dz.addEventListener("dragleave", (e) => {
      e.preventDefault();
      dragDepth = Math.max(0, dragDepth - 1);
      if (!dragDepth) dz.classList.remove("dragover");
    });
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dragDepth = 0;
      dz.classList.remove("dragover");
      queueUploadedFiles(e.dataTransfer.files);
    });
    fi.addEventListener("change", () => queueUploadedFiles(fi.files));
  }

  document.getElementById("optGradcamChk")?.addEventListener("change", (e) => { state.optGradcam = e.target.checked; });
  document.getElementById("optSegChk")?.addEventListener("change", (e) => { state.optSegmentation = e.target.checked; });
  document.getElementById("optStabilityChk")?.addEventListener("change", (e) => { state.optStability = e.target.checked; });
  document.getElementById("clearQueueBtn")?.addEventListener("click", () => {
    state.queuedFiles.forEach((f) => f.previewUrl && URL.revokeObjectURL(f.previewUrl));
    state.queuedFiles = [];
    render();
  });
  document.getElementById("runInspectBtn")?.addEventListener("click", runQueuedInspections);

  root.querySelectorAll("[data-remove-q]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      removeQueuedFile(btn.dataset.removeQ);
    });
  });

  // Open detail rows / buttons
  root.querySelectorAll("[data-open-id]").forEach((el) => {
    el.addEventListener("click", () => openInspectionDetail(el.dataset.openId));
  });

  // Workbench filters & pagination & sorting
  const applyWbFilters = async (resetOffset = true) => {
    state.wbFilters.search = document.getElementById("wbSearchInput")?.value || "";
    state.wbFilters.decision_state = document.getElementById("wbDecisionFilter")?.value || "";
    state.wbFilters.review_status = document.getElementById("wbReviewFilter")?.value || "";
    if (resetOffset) state.wbHistory.offset = 0;
    await fetchHistoryFor(state.wbHistory, state.wbFilters);
    render();
  };
  document.getElementById("wbFilterApplyBtn")?.addEventListener("click", () => applyWbFilters(true));
  document.getElementById("wbSearchInput")?.addEventListener("keydown", (e) => { if (e.key === "Enter") applyWbFilters(true); });
  document.getElementById("wbPrevPage")?.addEventListener("click", async () => {
    state.wbHistory.offset = Math.max(0, state.wbHistory.offset - state.wbHistory.limit);
    await applyWbFilters(false);
  });
  document.getElementById("wbNextPage")?.addEventListener("click", async () => {
    state.wbHistory.offset += state.wbHistory.limit;
    await applyWbFilters(false);
  });

  // History page filters & pagination
  const applyHistFilters = async (resetOffset = true) => {
    state.histFilters.search = document.getElementById("histSearch")?.value || "";
    state.histFilters.predicted_defect = document.getElementById("histDefect")?.value || "";
    state.histFilters.decision_state = document.getElementById("histDecision")?.value || "";
    state.histFilters.review_status = document.getElementById("histReview")?.value || "";
    state.histFilters.date_from = document.getElementById("histDateFrom")?.value || "";
    state.histFilters.date_to = document.getElementById("histDateTo")?.value || "";
    if (resetOffset) state.fullHistory.offset = 0;
    await fetchHistoryFor(state.fullHistory, state.histFilters);
    render();
  };
  document.getElementById("histApplyBtn")?.addEventListener("click", () => applyHistFilters(true));
  document.getElementById("histSearch")?.addEventListener("keydown", (e) => { if (e.key === "Enter") applyHistFilters(true); });
  document.getElementById("histResetBtn")?.addEventListener("click", async () => {
    state.histFilters = { search: "", predicted_defect: "", decision_state: "", quality_label: "", review_status: "", date_from: "", date_to: "", sort_by: "timestamp_utc", sort_dir: "desc" };
    state.fullHistory.offset = 0;
    await fetchHistoryFor(state.fullHistory, state.histFilters);
    render();
  });
  document.getElementById("histPrevBtn")?.addEventListener("click", async () => {
    state.fullHistory.offset = Math.max(0, state.fullHistory.offset - state.fullHistory.limit);
    await applyHistFilters(false);
  });
  document.getElementById("histNextBtn")?.addEventListener("click", async () => {
    state.fullHistory.offset += state.fullHistory.limit;
    await applyHistFilters(false);
  });

  // Column sorting
  root.querySelectorAll("th.sortable").forEach((th) => {
    th.addEventListener("click", async () => {
      const col = th.dataset.sort;
      const filters = state.route === "history" ? state.histFilters : state.wbFilters;
      const target = state.route === "history" ? state.fullHistory : state.wbHistory;
      if (filters.sort_by === col) {
        filters.sort_dir = filters.sort_dir === "desc" ? "asc" : "desc";
      } else {
        filters.sort_by = col;
        filters.sort_dir = "desc";
      }
      target.offset = 0;
      await fetchHistoryFor(target, filters);
      render();
    });
  });

  // Detailed Inspection Result Controls
  document.getElementById("backFromDetailBtn")?.addEventListener("click", () => navigateTo(state.previousRoute || "workbench"));
  document.getElementById("backFromDetailBtn2")?.addEventListener("click", () => navigateTo("workbench"));
  document.getElementById("detailNewInspectBtn")?.addEventListener("click", () => {
    navigateTo("workbench");
    setTimeout(() => document.getElementById("wbFileInput")?.click(), 60);
  });

  root.querySelectorAll("[data-viz-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.viewer.mode = btn.dataset.vizMode;
      state.viewer.showOriginalHold = false;
      render();
    });
  });

  document.getElementById("toggleCompareSyncBtn")?.addEventListener("click", () => {
    state.viewer.compareSync = !state.viewer.compareSync;
    render();
  });

  const syncDomTransforms = () => {
    const t = `translate(${state.viewer.panX}px, ${state.viewer.panY}px) scale(${state.viewer.zoom})`;
    root.querySelectorAll(".viewer-transform-layer").forEach((el) => { el.style.transform = t; });
    const readout = document.getElementById("zoomReadout");
    if (readout) readout.textContent = `${Math.round(state.viewer.zoom * 100)}%`;
  };

  document.getElementById("zoomInBtn")?.addEventListener("click", () => {
    state.viewer.zoom = Math.min(4.0, Number((state.viewer.zoom + 0.25).toFixed(2)));
    syncDomTransforms();
  });
  document.getElementById("zoomOutBtn")?.addEventListener("click", () => {
    state.viewer.zoom = Math.max(0.5, Number((state.viewer.zoom - 0.25).toFixed(2)));
    syncDomTransforms();
  });
  document.getElementById("fitViewBtn")?.addEventListener("click", () => {
    state.viewer.zoom = 1.0;
    state.viewer.panX = 0;
    state.viewer.panY = 0;
    syncDomTransforms();
  });
  document.getElementById("resetViewBtn")?.addEventListener("click", () => {
    state.viewer.zoom = 1.0;
    state.viewer.panX = 0;
    state.viewer.panY = 0;
    state.viewer.contrastPct = 100;
    state.viewer.showOriginalHold = false;
    render();
  });
  document.getElementById("toggleOriginalBtn")?.addEventListener("click", () => {
    state.viewer.showOriginalHold = !state.viewer.showOriginalHold;
    render();
  });

  document.getElementById("overlayOpacitySlider")?.addEventListener("input", (e) => {
    state.viewer.overlayOpacity = Number(e.target.value);
    const lbl = document.getElementById("overlayOpacityVal");
    if (lbl) lbl.textContent = `${state.viewer.overlayOpacity}%`;
    const img = document.getElementById("activeOverlayLayer");
    if (img) img.style.opacity = state.viewer.overlayOpacity / 100;
  });

  document.getElementById("contrastSlider")?.addEventListener("input", (e) => {
    state.viewer.contrastPct = Number(e.target.value);
    const lbl = document.getElementById("contrastVal");
    if (lbl) lbl.textContent = `${state.viewer.contrastPct}%`;
    root.querySelectorAll(".viewer-transform-layer img").forEach((img) => {
      img.style.filter = `contrast(${state.viewer.contrastPct}%)`;
    });
  });

  // Synchronized Mouse Drag Pan & Wheel Zoom (global drag listeners registered once below)
  root.querySelectorAll(".viewer-pane").forEach((pane) => {
    pane.addEventListener("mousedown", (e) => {
      state.viewerDrag = {
        active: true,
        sx: e.clientX,
        sy: e.clientY,
        ox: state.viewer.panX,
        oy: state.viewer.panY,
      };
    });
    pane.addEventListener("wheel", (e) => {
      e.preventDefault();
      const delta = e.deltaY < 0 ? 0.15 : -0.15;
      state.viewer.zoom = Math.min(4.0, Math.max(0.5, Number((state.viewer.zoom + delta).toFixed(2))));
      syncDomTransforms();
    }, { passive: false });
  });

  // Review persistence
  root.querySelectorAll("[data-review-action]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!state.activeInspection) return;
      const status = btn.dataset.reviewAction;
      const reviewer_name = document.getElementById("reviewerNameInput")?.value || "";
      const reviewer_decision = document.getElementById("reviewerDecisionInput")?.value || "";
      const reviewer_notes = document.getElementById("reviewerNotesInput")?.value || "";
      try {
        const updated = await apiFetch(`/api/inspection/${encodeURIComponent(state.activeInspection.inspection_id)}/review`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            status,
            human_review_status: status,
            reviewer_name,
            reviewer_decision,
            reviewer_notes,
          }),
        });
        state.activeInspection = updated;
        await Promise.all([
          fetchCoreState(),
          fetchHistoryFor(state.wbHistory, state.wbFilters),
          fetchHistoryFor(state.fullHistory, state.histFilters),
        ]);
        ToastNotification(`Review saved as '${status}'`, "success");
        render();
      } catch (err) {
        ToastNotification(`Failed to save review: ${err.message}`, "error");
      }
    });
  });

  // Model Performance subtabs
  root.querySelectorAll("[data-perf-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.performanceTab = btn.dataset.perfTab;
      render();
    });
  });

  // Settings save & ping
  document.getElementById("saveSettingsBtn")?.addEventListener("click", () => {
    const next = {
      defaultGradcam: document.getElementById("setGradcam").checked,
      defaultSegmentation: document.getElementById("setSeg").checked,
      defaultStability: document.getElementById("setStability").checked,
      defaultCompareMode: document.getElementById("setCompare").checked,
      compactTables: document.getElementById("setCompact").checked,
      reducedMotion: document.getElementById("setReducedMotion").checked,
      defaultOverlayOpacity: Math.min(100, Math.max(10, Number(document.getElementById("setOpacity").value || 75))),
    };
    state.settings = next;
    state.optGradcam = next.defaultGradcam;
    state.optSegmentation = next.defaultSegmentation;
    state.optStability = next.defaultStability;
    state.viewer.overlayOpacity = next.defaultOverlayOpacity;
    state.viewer.compareSync = next.defaultCompareMode;
    saveSettings(next);
    ToastNotification("Workstation preferences saved", "success");
    render();
  });

  document.getElementById("pingBackendBtn")?.addEventListener("click", async () => {
    try {
      const h = await apiFetch("/api/health");
      ToastNotification(`Backend healthy | models_loaded=${h.models_loaded}`, "success");
    } catch (err) {
      ToastNotification(`Backend check failed: ${err.message}`, "error");
    }
  });
}

function render() {
  updateSidebarNav();
  const root = document.getElementById("workspaceRoot");
  if (!root) return;

  if (state.loading && !state.modelsStatus) {
    root.innerHTML = LoadingState({ rows: 5 });
    return;
  }

  let html = "";
  if (state.route === "workbench") html = renderWorkbenchPage();
  else if (state.route === "detail") html = renderDetailPage();
  else if (state.route === "history") html = renderHistoryPage();
  else if (state.route === "performance") html = renderModelPerformancePage();
  else if (state.route === "analytics") html = renderResearchAnalyticsPage();
  else if (state.route === "config") html = renderModelConfigPage();
  else if (state.route === "settings") html = renderSettingsPage();

  root.innerHTML = html;
  revealWorkspaceCards(root);
  wireRouteEvents();
  hydrateCharts();
  if (state.animateTelemetry) {
    animateMetricCounters(root);
    state.animateTelemetry = false;
  }
}

function revealWorkspaceCards(root) {
  entranceObserver?.disconnect();
  const cards = root.querySelectorAll(".page-header, .lab-scope-notice, .metric-strip, .surface-card, .detail-layout");
  if (document.documentElement.classList.contains("reduced-motion")) {
    cards.forEach((card) => card.classList.add("is-visible"));
    return;
  }
  cards.forEach((card, index) => {
    card.classList.add("view-enter");
    card.style.setProperty("--stagger-index", String(Math.min(index, 9)));
  });
  if (!("IntersectionObserver" in window)) {
    cards.forEach((card) => card.classList.add("is-visible"));
    return;
  }
  entranceObserver = new IntersectionObserver((entries, observer) => {
    entries.forEach((entry) => {
      if (entry.isIntersecting) {
        entry.target.classList.add("is-visible");
        observer.unobserve(entry.target);
      }
    });
  }, { threshold: 0.04 });
  cards.forEach((card) => entranceObserver.observe(card));
}

// Sidebar & Mobile Toggle
document.querySelectorAll("#sidebarNav .nav-item").forEach((btn) => {
  btn.addEventListener("click", () => navigateTo(btn.dataset.route));
});
document.getElementById("mobileNavBtn")?.addEventListener("click", () => {
  document.getElementById("sidebarNav")?.classList.toggle("open");
  updateSidebarNav();
});

// Single global viewer drag handler (prevents listener accumulation across renders)
window.addEventListener("mousemove", (e) => {
  if (!state.viewerDrag.active) return;
  state.viewer.panX = state.viewerDrag.ox + (e.clientX - state.viewerDrag.sx);
  state.viewer.panY = state.viewerDrag.oy + (e.clientY - state.viewerDrag.sy);
  const t = `translate(${state.viewer.panX}px, ${state.viewer.panY}px) scale(${state.viewer.zoom})`;
  document.querySelectorAll("#workspaceRoot .viewer-transform-layer").forEach((el) => {
    el.style.transform = t;
  });
});
window.addEventListener("mouseup", () => {
  state.viewerDrag.active = false;
});

refreshAll();
