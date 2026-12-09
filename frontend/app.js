import {
  renderBarChart,
  renderConfusionMatrix,
  renderLinePlot,
} from "/static/charts.js";
import {
  AuditTimeline,
  CANONICAL_CLASSES,
  EmptyState,
  ErrorState,
  InspectionTable,
  LoadingState,
  MetricStrip,
  ModelDisagreementPanel,
  ModelPredictionPanel,
  PageHeader,
  QGSEDecisionPanel,
  QualityAssessmentPanel,
  ReviewPanel,
  SystemStatus,
  ToastNotification,
  esc,
  fmtNum,
  pct,
} from "/static/components.js";

const SETTINGS_KEY = "weldsight_q_workstation_settings_v1";

function loadSettings() {
  const defaults = {
    defaultGradcam: true,
    defaultSegmentation: true,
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
  configData: null,
  settings: loadSettings(),

  // Upload & Queue
  queuedFiles: [], // { id, file, name, size, previewUrl, dimsText, status, inspectionId, error }
  uploading: false,
  uploadProgress: 0,
  optGradcam: true,
  optSegmentation: true,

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
  performanceTab: "test", // test | validation | live
};

state.optGradcam = state.settings.defaultGradcam;
state.optSegmentation = state.settings.defaultSegmentation;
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
  document.querySelectorAll("#sidebarNav .nav-item").forEach((btn) => {
    const activeRoute = state.route === "detail" ? state.previousRoute : state.route;
    btn.classList.toggle("active", btn.dataset.route === activeRoute);
  });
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
function queueUploadedFiles(fileList) {
  const allowed = new Set([".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]);
  const incoming = Array.from(fileList || []);
  if (!incoming.length) return;

  incoming.forEach((file) => {
    const ext = file.name.includes(".") ? `.${file.name.split(".").pop().toLowerCase()}` : "";
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    const validExt = allowed.has(ext);
    const previewUrl = validExt ? URL.createObjectURL(file) : "";
    const entry = {
      id,
      file,
      name: file.name,
      size: file.size,
      previewUrl,
      dimsText: validExt ? "Reading dimensions..." : "Unsupported extension",
      status: validExt ? "queued" : "invalid",
      inspectionId: null,
      error: validExt ? null : `Unsupported format '${ext || "unknown"}'`,
    };
    state.queuedFiles.push(entry);

    if (validExt) {
      const img = new Image();
      img.onload = () => {
        entry.dimsText = `${img.naturalWidth}x${img.naturalHeight} px`;
        const el = document.querySelector(`[data-qdims="${id}"]`);
        if (el) el.textContent = `${entry.dimsText} | ${(file.size / 1024).toFixed(1)} KB`;
      };
      img.onerror = () => {
        entry.dimsText = "Preview unavailable (check image validity)";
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
  state.uploadProgress = 5;
  render();

  let lastOkId = null;
  let succeeded = 0;
  let failed = 0;

  for (let i = 0; i < runnable.length; i++) {
    const item = runnable[i];
    item.status = "processing";
    item.error = null;
    state.uploadProgress = Math.round(((i + 0.3) / runnable.length) * 100);
    render();

    try {
      const fd = new FormData();
      fd.append("file", item.file);
      const rep = await apiFetch(
        `/api/inspect?include_gradcam=${state.optGradcam}&include_segmentation=${state.optSegmentation}`,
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
function renderWorkbenchPage() {
  const live = state.analyticsData?.live_database || {};
  const models = state.modelsStatus?.models || [];
  const loadedModels = models.filter((m) => m.loaded).length;
  const lastActivity = live.last_inspection_utc
    ? live.last_inspection_utc.replace("T", " ").slice(0, 19) + " UTC"
    : "No inspections yet";

  const runnableCount = state.queuedFiles.filter((f) => f.status === "queued" || f.status === "failed").length;

  return `
    ${PageHeader({
      title: "Inspection Workbench",
      subtitle: "Radiographic weld inspection and model-assisted analysis.",
      actionsHtml: `
        ${SystemStatus({ modelsStatus: state.modelsStatus })}
        <button class="btn btn-sm" id="wbRefreshBtn" type="button">Refresh</button>
        <button class="btn btn-primary btn-sm" id="wbNewInspectBtn" type="button">New Inspection</button>
      `,
    })}

    ${state.backendError ? ErrorState({ title: "Backend Connection Error", message: state.backendError, retryId: "retryBackendBtn" }) : ""}

    <div>
      <div class="card-desc" style="margin-bottom:6px; font-weight:500;">Live Operational Telemetry</div>
      ${MetricStrip({
        items: [
          { label: "Inspections Performed", value: String(live.total_inspections ?? 0), meta: "SQLite audit records" },
          { label: "Pending Human Reviews", value: String(live.pending_reviews ?? 0), meta: live.human_review_rate !== null && live.human_review_rate !== undefined ? `Review rate ${pct(live.human_review_rate, 1)}` : "Awaiting data" },
          { label: "Model Availability", value: `${loadedModels} / 3 Ready`, meta: "ResNet18, EfficientNetB0, U-Net" },
          { label: "Recent Activity", value: live.last_inspection_utc ? live.last_inspection_utc.slice(11, 19) + " UTC" : "—", meta: lastActivity },
        ],
      })}
    </div>

    <section class="surface-card" id="uploadWorkbenchSection">
      <div class="card-header" style="margin-bottom:10px;">
        <div>
          <h2 class="card-title">Upload &amp; Screening Queue</h2>
          <p class="card-desc">Accepted formats: PNG, JPG, JPEG, BMP, TIF, TIFF (8-bit or 16-bit grayscale / RGB, min 64&times;64 px)</p>
        </div>
        <div style="display:flex; gap:14px; align-items:center; flex-wrap:wrap;">
          <label style="display:inline-flex; align-items:center; gap:6px; font-size:12.5px; cursor:pointer;">
            <input type="checkbox" id="optGradcamChk" ${state.optGradcam ? "checked" : ""} /> Grad-CAM
          </label>
          <label style="display:inline-flex; align-items:center; gap:6px; font-size:12.5px; cursor:pointer;">
            <input type="checkbox" id="optSegChk" ${state.optSegmentation ? "checked" : ""} /> U-Net Segmentation
          </label>
        </div>
      </div>

      <div class="upload-zone" id="wbDropzone">
        <div class="upload-title">Drag and drop weld radiographs here, or click to browse files</div>
        <div class="upload-sub">Single image or multi-file batch supported. Original pixel arrays are preserved untouched.</div>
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
                  <span class="tag ${q.status === "complete" ? "tag-ok" : q.status === "failed" || q.status === "invalid" ? "tag-HUMAN_REVIEW" : q.status === "processing" ? "tag-info" : "tag-neutral"}">${esc(q.status)}</span>
                  ${q.inspectionId ? `<button class="btn btn-sm" data-open-id="${esc(q.inspectionId)}" style="padding:2px 7px; font-size:11px;">Open</button>` : ""}
                </div>
                ${q.error ? `<div style="font-size:11px; color:var(--danger); margin-top:2px;">${esc(q.error)}</div>` : ""}
              </div>
              <button class="btn btn-sm" data-remove-q="${q.id}" type="button" ${state.uploading ? "disabled" : ""}>Remove</button>
            </div>
          `).join("")}
        </div>
      ` : ""}

      ${state.uploading ? `
        <div class="progress-track"><div class="progress-fill" style="width:${state.uploadProgress}%"></div></div>
        <div class="card-desc mono" style="margin-top:6px;">Executing sequential 3-model inspection... ${state.uploadProgress}%</div>
      ` : ""}

      <div class="upload-toolbar">
        <div class="card-desc">
          ${runnableCount > 0 ? `${runnableCount} valid image(s) ready for screening.` : "Supply at least one valid radiograph to enable inspection."}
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
    { key: "effnet_gradcam", label: "EfficientNetB0 Explanation", available: Boolean(art.gradcam_effnet_overlay) },
    { key: "unet_seg", label: "U-Net Segmentation", available: Boolean(art.unet_mask || art.unet_prob_map) },
    { key: "overlay", label: "Overlay", available: Boolean(art.unet_overlay) },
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
      title: `Inspection ${r.inspection_id}`,
      subtitle: `${meta.filename} | ${meta.width}x${meta.height} px (${meta.original_mode}) | Pipeline ${r.total_pipeline_ms} ms`,
      actionsHtml: `
        <button class="btn btn-sm" id="backFromDetailBtn" type="button">Back to ${state.previousRoute === "history" ? "History" : "Workbench"}</button>
        <button class="btn btn-primary btn-sm" id="detailNewInspectBtn" type="button">New Inspection</button>
      `,
    })}

    <div class="detail-layout">
      <!-- LEFT: GRAPHITE RADIOGRAPHIC WORKSTATION VIEWER -->
      <div style="display:flex; flex-direction:column; gap:14px;">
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

          <div style="font-size:11.5px; color:#999D97;">
            Drag image to pan, scroll wheel to zoom. Grad-CAM explains classifier attention; U-Net masks reflect weakly supervised Grad-CAM pseudo-labels, not expert pixel boundaries.
          </div>
        </div>

        ${AuditTimeline({ inspection: r })}
      </div>

      <!-- RIGHT: QGSE DECISION, INDEPENDENT MODELS, QUALITY, REVIEW -->
      <div style="display:flex; flex-direction:column; gap:14px;">
        ${QGSEDecisionPanel({ qgse, reviewStatus: r.human_review_status })}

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
      actionsHtml: `<button class="btn btn-sm" id="histRefreshBtn" type="button">Refresh</button>`,
    })}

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

function renderModelPerformancePage() {
  const cmp = state.compareData;
  const live = state.analyticsData?.live_database || {};
  const models = state.modelsStatus?.models || [];
  const base = cmp?.baseline_comparison;
  const valBase = cmp?.validation_baseline;
  const cal = cmp?.calibration_summary;
  const rocs = cmp?.roc_curves_test;

  if (!base) {
    return `
      ${PageHeader({ title: "Model Performance", subtitle: "Baseline classification, calibration, and hardware latency metrics." })}
      ${EmptyState({ title: "Baseline Evaluation Not Executed", message: "Run experiments/run_experiments.py to generate baseline_comparison.json." })}
    `;
  }

  return `
    ${PageHeader({
      title: "Model Performance",
      subtitle: "Separated Validation, Held-Out Test (6 source radiographs), and Live Operational metrics.",
    })}

    <div class="notice-bar">
      <strong>Evaluation Scope Notice:</strong> ${esc(cmp.test_population_limitation)}
    </div>

    <div class="tabs-inline">
      <button class="tab-link ${state.performanceTab === "test" ? "active" : ""}" data-perf-tab="test" type="button">Held-Out Test Split (N=${base.n_test})</button>
      <button class="tab-link ${state.performanceTab === "validation" ? "active" : ""}" data-perf-tab="validation" type="button">Validation Split (N=${base.n_val})</button>
      <button class="tab-link ${state.performanceTab === "live" ? "active" : ""}" data-perf-tab="live" type="button">Live Operational Telemetry</button>
    </div>

    ${state.performanceTab === "test" ? `
      <section class="surface-card">
        <div class="card-header">
          <div><h2 class="card-title">Held-Out Test Classification &amp; Calibration Summary</h2><p class="card-desc">Evaluated strictly on untouched RIAWELC-RS test split (N=${base.n_test})</p></div>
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
                <td class="mono">—</td>
                <td class="mono">—</td>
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
                    <td class="mono">${lat !== null && lat !== undefined ? `${lat} ms` : "Run live inspection"}</td>
                    <td><span class="tag ${m.loaded ? "tag-ok" : "tag-HUMAN_REVIEW"}">${m.loaded ? "LOADED" : "ERROR"}</span></td>
                  </tr>
                `;
              }).join("")}
            </tbody>
          </table>
        </div>
      </section>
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
  const rob = a?.robustness;

  return `
    ${PageHeader({
      title: "Research Analytics",
      subtitle: "Quality-Gated Selective Ensemble (QGSE) evidence: image quality, disagreement, calibration, selective risk-coverage, and robustness.",
    })}

    <section class="surface-card">
      <div class="card-header">
        <div><h2 class="card-title">1. Image-Quality Analysis (Non-Neural Vector Q)</h2><p class="card-desc">Distributions across RIAWELC-RS test split (N=2,729) and validation-derived tier counts</p></div>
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
        <div><h2 class="card-title">2. Dual-Model Disagreement Analysis</h2><p class="card-desc">Agreement percentage, Jensen-Shannon divergence (JSD), and disagreement by class</p></div>
      </div>
      ${base && disDist ? `
        <div class="grid-2">
          <div class="chart-wrap"><canvas id="jsdHistChart" class="chart-canvas"></canvas></div>
          <div class="chart-wrap"><canvas id="disByClassChart" class="chart-canvas"></canvas></div>
        </div>
        <div style="margin-top:12px;" class="card-desc mono">
          Test Agreement Rate: ${pct(base.agreement_analysis.agreement_rate, 2)} | Error when agreeing: ${pct(base.agreement_analysis.agree_error_rate, 2)} | Error when disagreeing: ${pct(base.agreement_analysis.disagree_error_rate, 2)}
        </div>
      ` : EmptyState({ title: "Disagreement Analytics Not Generated", message: "Run experiments/run_experiments.py." })}
    </section>

    <section class="surface-card">
      <div class="card-header">
        <div><h2 class="card-title">3. Probability Calibration (Temperature Scaling)</h2><p class="card-desc">Fitted on validation only (T_ResNet18=${cal?.resnet18_temperature ?? "—"}, T_EffNetB0=${cal?.efficientnetb0_temperature ?? "—"})</p></div>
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
        <div><h2 class="card-title">4. Selective Prediction &amp; QGSE Ablation (E7 &amp; E8)</h2><p class="card-desc">Risk-coverage trade-off and component-wise ablation on held-out test split (N=2,729)</p></div>
      </div>
      ${sel ? `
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
      ` : EmptyState({ title: "Selective Prediction Data Missing", message: "Run experiments/run_experiments.py." })}
    </section>

    <section class="surface-card">
      <div class="card-header">
        <div><h2 class="card-title">5. Image-Quality Degradation Robustness (E5)</h2><p class="card-desc">Independent corruptions on all 2,729 test radiographs (clean archive unchanged)</p></div>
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
  `;
}

function renderModelConfigPage() {
  const cfg = state.configData;
  const models = state.modelsStatus?.models || [];
  if (!cfg) {
    return `${PageHeader({ title: "Model Configuration", subtitle: "Read-only model contracts and validation-frozen thresholds." })}${LoadingState({ rows: 4 })}`;
  }
  return `
    ${PageHeader({
      title: "Model Configuration",
      subtitle: "Verified model contracts, temperature scaling parameters, and validation-derived QGSE thresholds.",
    })}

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
        <div class="card-header"><div><h2 class="card-title">Calibration &amp; QGSE Decision Thresholds</h2><p class="card-desc">${esc(cfg.qgse?.source || "")}</p></div></div>
        <table class="compact-table">
          <tbody>
            <tr><td>ResNet18 Temperature</td><td class="mono">${cfg.calibration?.resnet18_temperature}</td></tr>
            <tr><td>EfficientNetB0 Temperature</td><td class="mono">${cfg.calibration?.efficientnetb0_temperature}</td></tr>
            <tr><td>Min Calibrated Confidence</td><td class="mono">${cfg.qgse?.min_calibrated_confidence}</td></tr>
            <tr><td>Min Probability Margin</td><td class="mono">${cfg.qgse?.min_probability_margin}</td></tr>
            <tr><td>Max Predictive Entropy</td><td class="mono">${cfg.qgse?.max_predictive_entropy}</td></tr>
            <tr><td>Max Jensen-Shannon Divergence</td><td class="mono">${cfg.qgse?.max_js_divergence}</td></tr>
            <tr><td>Require Model Agreement</td><td class="mono">${cfg.qgse?.require_model_agreement_for_auto_prediction}</td></tr>
          </tbody>
        </table>
      </section>

      <section class="surface-card">
        <div class="card-header"><div><h2 class="card-title">Validation-Derived Image Quality Thresholds</h2><p class="card-desc">${esc(cfg.quality_thresholds?.source || "")}</p></div></div>
        <table class="compact-table">
          <tbody>
            <tr><td>Blur Poor / Acceptable</td><td class="mono">&lt; ${cfg.quality_thresholds?.blur_laplacian_var_poor} / &lt; ${cfg.quality_thresholds?.blur_laplacian_var_acceptable}</td></tr>
            <tr><td>Contrast Poor / Acceptable</td><td class="mono">&lt; ${cfg.quality_thresholds?.contrast_std_poor} / &lt; ${cfg.quality_thresholds?.contrast_std_acceptable}</td></tr>
            <tr><td>Noise &sigma; Acceptable / Poor</td><td class="mono">&gt; ${cfg.quality_thresholds?.noise_sigma_acceptable} / &gt; ${cfg.quality_thresholds?.noise_sigma_poor}</td></tr>
            <tr><td>Brightness Range</td><td class="mono">${cfg.quality_thresholds?.brightness_mean_low} – ${cfg.quality_thresholds?.brightness_mean_high}</td></tr>
            <tr><td>Clipping Fraction Poor</td><td class="mono">&gt; ${cfg.quality_thresholds?.clipping_fraction_poor}</td></tr>
            <tr><td>Minimum Resolution</td><td class="mono">${cfg.quality_thresholds?.min_resolution} px</td></tr>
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
      const colors = ["#D46E3E", "#477A92", "#31775B", "#B47A29"];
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
    if (a.test_quality_histograms) {
      const h = a.test_quality_histograms;
      renderBarChart(document.getElementById("qBlurChart"), h.blur.map((x) => ({ label: x.range, value: x.count })), {
        title: "Blur (Laplacian Var) Distribution", xLabel: "Laplacian Var Bin", yLabel: "Images", color: "#477A92",
      });
      renderBarChart(document.getElementById("qContrastChart"), h.contrast.map((x) => ({ label: x.range, value: x.count })), {
        title: "Contrast (Std) Distribution", xLabel: "Std Bin", yLabel: "Images", color: "#31775B",
      });
      renderBarChart(document.getElementById("qNoiseChart"), h.noise.map((x) => ({ label: x.range, value: x.count })), {
        title: "Noise (Sigma) Distribution", xLabel: "Sigma Bin", yLabel: "Images", color: "#B47A29",
      });
    }
    if (a.disagreement_distributions) {
      const dd = a.disagreement_distributions;
      renderBarChart(document.getElementById("jsdHistChart"), dd.jsd_histogram.map((x) => ({ label: x.bin, value: x.count })), {
        title: "Jensen-Shannon Divergence Distribution", xLabel: "JSD Bin", yLabel: "Test Images", color: "#292F32",
      });
      renderBarChart(
        document.getElementById("disByClassChart"),
        CANONICAL_CLASSES.map((c) => ({ label: c, value: Number((dd.by_true_class[c].disagreement_rate * 100).toFixed(2)) })),
        { title: "Disagreement Rate (%) by True Class", xLabel: "True Class", yLabel: "Disagreement (%)", color: "#D46E3E" }
      );
    }
    if (a.calibration) {
      const cal = a.calibration;
      const pts = (bins) => bins.filter((b) => b.count > 0).map((b) => [b.confidence, b.accuracy]);
      renderLinePlot(document.getElementById("calResnetChart"), [
        { label: "Perfect", points: [[0, 0], [1, 1]], color: "#A6AAA2", dashed: true },
        { label: `Uncalibrated (ECE=${cal.resnet18_test_uncalibrated.ece})`, points: pts(cal.resnet18_test_uncalibrated.bins), color: "#B47A29" },
        { label: `Temp-Scaled (ECE=${cal.resnet18_test_calibrated.ece})`, points: pts(cal.resnet18_test_calibrated.bins), color: "#D46E3E" },
      ], { title: "ResNet18 Test Reliability Diagram", xLabel: "Confidence", yLabel: "Empirical Accuracy" });
      renderLinePlot(document.getElementById("calEffnetChart"), [
        { label: "Perfect", points: [[0, 0], [1, 1]], color: "#A6AAA2", dashed: true },
        { label: `Uncalibrated (ECE=${cal.efficientnetb0_test_uncalibrated.ece})`, points: pts(cal.efficientnetb0_test_uncalibrated.bins), color: "#B47A29" },
        { label: `Temp-Scaled (ECE=${cal.efficientnetb0_test_calibrated.ece})`, points: pts(cal.efficientnetb0_test_calibrated.bins), color: "#31775B" },
      ], { title: "EfficientNetB0 Test Reliability Diagram", xLabel: "Confidence", yLabel: "Empirical Accuracy" });
    }
    if (a.selective_prediction) {
      const sel = a.selective_prediction;
      const rc = sel.risk_coverage_curves;
      renderLinePlot(document.getElementById("rcChart"), [
        { label: "ResNet18 Conf", points: rc.resnet18.map((p) => [p.coverage, p.risk]), color: "#477A92", pointRadius: 3 },
        { label: "EffNetB0 Conf", points: rc.efficientnetb0.map((p) => [p.coverage, p.risk]), color: "#B47A29", pointRadius: 3 },
        { label: "Consensus Conf", points: rc.consensus.map((p) => [p.coverage, p.risk]), color: "#292F32", pointRadius: 3 },
        { label: "Full QGSE", points: [[sel.qgse_test_summary.coverage, sel.qgse_test_summary.accepted_error_rate]], color: "#D46E3E", pointRadius: 8 },
      ], { title: "E7: Selective Risk-Coverage Curve", xLabel: "Coverage", yLabel: "Accepted Error Rate", yMin: 0, yMax: 0.25 });
    }
    if (a.robustness) {
      const conds = a.robustness.conditions;
      const validQgse = conds.map((c, i) => [i, c.qgse_coverage > 0 ? c.qgse_accepted_accuracy : null]).filter((p) => p[1] !== null);
      renderLinePlot(document.getElementById("robChart"), [
        { label: "ResNet18 (100%)", points: conds.map((c, i) => [i, c.resnet18_accuracy]), color: "#477A92" },
        { label: "EffNetB0 (100%)", points: conds.map((c, i) => [i, c.efficientnetb0_accuracy]), color: "#B47A29" },
        { label: "QGSE Accepted", points: validQgse, color: "#31775B" },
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
    dz.addEventListener("click", () => fi.click());
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("dragover");
      queueUploadedFiles(e.dataTransfer.files);
    });
    fi.addEventListener("change", () => queueUploadedFiles(fi.files));
  }

  document.getElementById("optGradcamChk")?.addEventListener("change", (e) => { state.optGradcam = e.target.checked; });
  document.getElementById("optSegChk")?.addEventListener("change", (e) => { state.optSegmentation = e.target.checked; });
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

  // Synchronized Mouse Drag Pan & Wheel Zoom
  root.querySelectorAll(".viewer-pane").forEach((pane) => {
    let dragging = false, sx = 0, sy = 0, ox = 0, oy = 0;
    pane.addEventListener("mousedown", (e) => {
      dragging = true;
      sx = e.clientX; sy = e.clientY;
      ox = state.viewer.panX; oy = state.viewer.panY;
    });
    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      state.viewer.panX = ox + (e.clientX - sx);
      state.viewer.panY = oy + (e.clientY - sy);
      syncDomTransforms();
    });
    window.addEventListener("mouseup", () => { dragging = false; });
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
      const reviewer_notes = document.getElementById("reviewerNotesInput")?.value || "";
      try {
        const updated = await apiFetch(`/api/inspection/${encodeURIComponent(state.activeInspection.inspection_id)}/review`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ status, reviewer_notes }),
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
      defaultCompareMode: document.getElementById("setCompare").checked,
      compactTables: document.getElementById("setCompact").checked,
      reducedMotion: document.getElementById("setReducedMotion").checked,
      defaultOverlayOpacity: Math.min(100, Math.max(10, Number(document.getElementById("setOpacity").value || 75))),
    };
    state.settings = next;
    state.optGradcam = next.defaultGradcam;
    state.optSegmentation = next.defaultSegmentation;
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
  wireRouteEvents();
  hydrateCharts();
}

// Sidebar & Mobile Toggle
document.querySelectorAll("#sidebarNav .nav-item").forEach((btn) => {
  btn.addEventListener("click", () => navigateTo(btn.dataset.route));
});
document.getElementById("mobileNavBtn")?.addEventListener("click", () => {
  document.getElementById("sidebarNav")?.classList.toggle("open");
});

refreshAll();
