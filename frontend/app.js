const CLASSES = ["crack", "lack_of_penetration", "no_defect", "porosity"];

const state = {
  activeTab: "workbench",
  analyticsSub: "models",
  selectedFiles: [],
  batchItems: [],
  currentInspection: null,
  activeLayer: "unet_overlay",
  viewMode: "stage", // 'stage' | 'grid'
  modelsStatus: null,
  compareData: null,
  analyticsData: null,
  historyData: null,
};

function esc(v) {
  return String(v ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function pct(v, d = 1) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return `${(Number(v) * 100).toFixed(d)}%`;
}

function num(v, d = 4) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(d);
}

async function apiFetch(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      msg = err.detail || msg;
    } catch (_) {}
    throw new Error(msg);
  }
  return res.json();
}

// ==================== NAVIGATION ====================
function switchTab(tabId) {
  state.activeTab = tabId;
  document.querySelectorAll(".view-panel").forEach((el) => el.classList.remove("active"));
  document.getElementById(`tab-${tabId}`).classList.add("active");
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.tab === tabId);
  });
  if (tabId === "history") loadHistory();
  if (tabId === "analytics") renderAnalytics();
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

document.addEventListener("click", (e) => {
  const gotoBtn = e.target.closest("[data-goto-tab]");
  if (gotoBtn) switchTab(gotoBtn.dataset.gotoTab);
});

document.querySelectorAll("#analyticsSubtabs .layer-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.analyticsSub = btn.dataset.sub;
    document.querySelectorAll("#analyticsSubtabs .layer-pill").forEach((b) => {
      b.classList.toggle("active", b.dataset.sub === state.analyticsSub);
    });
    renderAnalytics();
  });
});

// ==================== DATA LOADING ====================
async function refreshAll() {
  try {
    const [modelsStatus, analytics, compare, history] = await Promise.all([
      apiFetch("/api/models/status"),
      apiFetch("/api/analytics/summary"),
      apiFetch("/api/models/compare"),
      apiFetch("/api/inspection/history?limit=20"),
    ]);
    state.modelsStatus = modelsStatus;
    state.analyticsData = analytics;
    state.compareData = compare;
    state.historyData = history;

    const allLoaded = modelsStatus.models.every((m) => m.loaded);
    const badge = document.getElementById("healthBadge");
    badge.textContent = allLoaded ? "3/3 Core Models Online" : "Partial Model Load";
    badge.className = `badge ${allLoaded ? "badge-ok" : "badge-HUMAN_REVIEW"}`;

    renderWorkbenchKpis();
    renderRecentTables();
    if (state.activeTab === "history") renderHistoryTable(history);
    if (state.activeTab === "analytics") renderAnalytics();
  } catch (err) {
    const badge = document.getElementById("healthBadge");
    badge.textContent = `Offline: ${err.message}`;
    badge.className = "badge badge-HUMAN_REVIEW";
  }
}

document.getElementById("refreshBtn").addEventListener("click", refreshAll);

// ==================== KPI STRIP ====================
function renderWorkbenchKpis() {
  const live = state.analyticsData?.live_database || {};
  const base = state.compareData?.baseline_comparison;
  const qgse = state.analyticsData?.selective_prediction?.qgse_test_summary;
  const models = state.modelsStatus?.models || [];
  const loadedCount = models.filter((m) => m.loaded).length;

  document.getElementById("workbenchKpis").innerHTML = `
    <div class="kpi-tile">
      <div class="kpi-label">Pipeline Runtime</div>
      <div class="kpi-val">${loadedCount} / 3 Models</div>
      <div class="kpi-sub">Sequential PyTorch + TF/Keras</div>
    </div>
    <div class="kpi-tile">
      <div class="kpi-label">Live Audit Records</div>
      <div class="kpi-val">${live.total_inspections ?? 0}</div>
      <div class="kpi-sub">Pending review: ${live.pending_reviews ?? 0}</div>
    </div>
    <div class="kpi-tile">
      <div class="kpi-label">Live Agreement / JSD</div>
      <div class="kpi-val">${live.agreement_rate !== null && live.agreement_rate !== undefined ? pct(live.agreement_rate, 1) : "—"}</div>
      <div class="kpi-sub">Mean JSD: ${num(live.mean_js_divergence, 4)}</div>
    </div>
    <div class="kpi-tile">
      <div class="kpi-label">Test Baseline (E1 / E2)</div>
      <div class="kpi-val">${base ? `${pct(base.resnet18.accuracy, 1)} / ${pct(base.efficientnetb0.accuracy, 1)}` : "—"}</div>
      <div class="kpi-sub">Consensus: ${base ? pct(base.dual_consensus.accuracy, 1) : "—"}</div>
    </div>
    <div class="kpi-tile">
      <div class="kpi-label">QGSE Test Accepted Acc</div>
      <div class="kpi-val">${qgse ? pct(qgse.accepted_accuracy, 2) : "—"}</div>
      <div class="kpi-sub">${qgse ? `Cov ${pct(qgse.coverage, 1)} | Miss ${pct(qgse.defect_miss_rate, 2)}` : "—"}</div>
    </div>
  `;
}

// ==================== PERSISTENT UPLOAD / RE-INPUT DOCK ====================
const mainDrop = document.getElementById("mainDropzone");
const fileInput = document.getElementById("fileInput");
const runBtn = document.getElementById("runInspectBtn");

function handleFileSelection(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length) return;
  state.selectedFiles = files;
  runBtn.disabled = false;
  if (files.length === 1) {
    document.getElementById("dropTitle").textContent = `Selected: ${files[0].name} (${(files[0].size / 1024).toFixed(1)} KB)`;
    document.getElementById("dropSub").textContent = "Click 'Run Screening' or drop a different file anytime to replace.";
    runBtn.textContent = "Run Screening";
  } else {
    document.getElementById("dropTitle").textContent = `Selected ${files.length} radiographs for sequential batch screening`;
    document.getElementById("dropSub").textContent = files.slice(0, 4).map((f) => f.name).join(", ") + (files.length > 4 ? ` +${files.length - 4} more` : "");
    runBtn.textContent = `Screen Batch (${files.length})`;
  }
}

mainDrop.addEventListener("click", () => fileInput.click());
mainDrop.addEventListener("dragover", (e) => { e.preventDefault(); mainDrop.classList.add("dragover"); });
mainDrop.addEventListener("dragleave", () => mainDrop.classList.remove("dragover"));
mainDrop.addEventListener("drop", (e) => {
  e.preventDefault();
  mainDrop.classList.remove("dragover");
  handleFileSelection(e.dataTransfer.files);
});
fileInput.addEventListener("change", () => handleFileSelection(fileInput.files));

runBtn.addEventListener("click", async () => {
  const files = state.selectedFiles;
  if (!files.length) return;
  const incCam = document.getElementById("optGradcam").checked;
  const incSeg = document.getElementById("optSeg").checked;
  const statusBar = document.getElementById("inspectStatusBar");

  runBtn.disabled = true;
  statusBar.style.display = "block";
  statusBar.innerHTML = `<span class="badge badge-info">Running ResNet18 + EfficientNetB0 + U-Net + Quality + QGSE on ${files.length} file(s)...</span>`;

  try {
    if (files.length === 1) {
      const fd = new FormData();
      fd.append("file", files[0]);
      const report = await apiFetch(`/api/inspect?include_gradcam=${incCam}&include_segmentation=${incSeg}`, {
        method: "POST",
        body: fd,
      });
      state.batchItems = [];
      document.getElementById("batchQueueCard").style.display = "none";
      renderInspectionInWorkbench(report);
      statusBar.innerHTML = `<span class="badge badge-ok">Completed ${esc(report.inspection_id)} in ${report.total_pipeline_ms} ms — drop another X-ray anytime above to re-run</span>`;
    } else {
      const fd = new FormData();
      files.forEach((f) => fd.append("files", f));
      const res = await apiFetch(`/api/inspect/batch?include_gradcam=${incCam}&include_segmentation=${incSeg}`, {
        method: "POST",
        body: fd,
      });
      state.batchItems = res.results;
      renderBatchQueue(res);
      const firstOk = res.results.find((r) => r.status === "ok" && r.report);
      if (firstOk) renderInspectionInWorkbench(firstOk.report);
      statusBar.innerHTML = `<span class="badge badge-ok">Batch complete: ${res.succeeded}/${res.total_files} succeeded, ${res.failed} failed</span>`;
    }
    await refreshAll();
  } catch (err) {
    statusBar.innerHTML = `<span class="badge badge-HUMAN_REVIEW">Error: ${esc(err.message)}</span>`;
  } finally {
    runBtn.disabled = false;
  }
});

function renderBatchQueue(res) {
  const card = document.getElementById("batchQueueCard");
  card.style.display = "block";
  document.getElementById("batchCountLabel").textContent = `(${res.succeeded} OK, ${res.failed} Failed)`;
  document.getElementById("batchStrip").innerHTML = res.results.map((item, idx) => {
    if (item.status !== "ok") {
      return `<div class="batch-chip"><span class="badge badge-HUMAN_REVIEW">ERR</span><span>${esc(item.filename)}</span></div>`;
    }
    const isActive = state.currentInspection?.inspection_id === item.inspection_id;
    return `
      <div class="batch-chip ${isActive ? "active" : ""}" onclick="selectBatchReport(${idx})">
        <span class="badge badge-${item.decision_state}">${esc(item.decision_state)}</span>
        <div>
          <div style="font-weight:600;">${esc(item.filename)}</div>
          <div class="card-sub mono">${esc(item.displayed_class)} (${pct(item.combined_confidence, 0)})</div>
        </div>
      </div>
    `;
  }).join("");
}

window.selectBatchReport = function (idx) {
  const item = state.batchItems[idx];
  if (item?.report) {
    renderInspectionInWorkbench(item.report);
    renderBatchQueue({
      total_files: state.batchItems.length,
      succeeded: state.batchItems.filter((x) => x.status === "ok").length,
      failed: state.batchItems.filter((x) => x.status !== "ok").length,
      results: state.batchItems,
    });
  }
};

window.loadInspectionIntoWorkbench = async function (inspectionId) {
  try {
    const rec = await apiFetch(`/api/inspection/${encodeURIComponent(inspectionId)}`);
    renderInspectionInWorkbench(rec);
    switchTab("workbench");
    window.scrollTo({ top: 180, behavior: "smooth" });
  } catch (err) {
    alert(`Could not load inspection: ${err.message}`);
  }
};

// ==================== WORKBENCH INSPECTION RENDERER ====================
function renderProbBarsHtml(probsObj, effStyle = false) {
  return CLASSES.map((cls) => {
    const p = probsObj?.[cls] ?? 0;
    return `
      <div class="prob-row">
        <span class="mono">${esc(cls)}</span>
        <div class="prob-track"><div class="prob-fill ${effStyle ? "eff" : ""}" style="width:${(p * 100).toFixed(1)}%"></div></div>
        <span class="mono" style="text-align:right;">${pct(p, 1)}</span>
      </div>
    `;
  }).join("");
}

function renderStageLayers(r) {
  const art = r.artifacts || {};
  const rn = r.models.resnet18;
  const eff = r.models.efficientnetb0;
  const seg = r.segmentation;

  const layers = [
    { key: "original", label: "Original X-ray", overlayUrl: null, note: "Unmodified original radiographic patch preserved for audit." },
    { key: "unet_overlay", label: "U-Net Overlay", overlayUrl: art.unet_overlay, note: `Weakly supervised U-Net localization (fg area ${pct(seg.foreground_area_fraction, 2)}, peak ${num(seg.peak_probability, 3)}). Not expert pixel ground truth.` },
    { key: "unet_prob_map", label: "U-Net Prob Map", overlayUrl: art.unet_prob_map, note: `Sigmoid defect probability heatmap (p95=${num(seg.p95_probability, 3)}, regions=${seg.connected_components ?? 0}).` },
    { key: "unet_mask", label: "U-Net Binary Mask", overlayUrl: art.unet_mask, note: `Thresholded foreground mask (p >= ${seg.mask_threshold ?? 0.5}).` },
    { key: "gradcam_resnet18_overlay", label: `ResNet18 Grad-CAM`, overlayUrl: art.gradcam_resnet18_overlay, note: `Class-specific Grad-CAM (${rn.predicted_class}) on layer4[-1].conv2. Explanation aid only.` },
    { key: "gradcam_effnet_overlay", label: `EffNetB0 Grad-CAM`, overlayUrl: art.gradcam_effnet_overlay, note: `Class-specific Grad-CAM (${eff.predicted_class}) on top_activation. Explanation aid only.` },
  ].filter((l) => l.key === "original" || Boolean(art[l.key]));

  if (!layers.some((l) => l.key === state.activeLayer)) {
    state.activeLayer = layers[layers.length > 1 ? 1 : 0].key;
  }

  document.getElementById("layerButtons").innerHTML = layers.map((l) => `
    <button class="layer-pill ${state.activeLayer === l.key ? "active" : ""}" onclick="setActiveLayer('${l.key}')">${esc(l.label)}</button>
  `).join("");

  const cur = layers.find((l) => l.key === state.activeLayer) || layers[0];
  const alphaVal = Number(document.getElementById("alphaSlider").value) / 100;
  const stageBox = document.getElementById("stageImageBox");
  const sliderRow = document.getElementById("overlaySliderRow");

  if (cur.key === "original" || !cur.overlayUrl) {
    sliderRow.style.display = "none";
    stageBox.innerHTML = `<img src="${esc(art.original)}" alt="Original Radiograph" />`;
  } else {
    sliderRow.style.display = "flex";
    stageBox.innerHTML = `
      <img src="${esc(art.original)}" alt="Original Base" />
      <img id="stageOverlayImg" src="${esc(cur.overlayUrl)}" alt="${esc(cur.label)}" style="opacity:${alphaVal};" />
    `;
  }
  document.getElementById("stageCaption").textContent = cur.note;

  // Also populate 6-panel grid
  document.getElementById("sixPanelGrid").innerHTML = layers.map((l) => `
    <div class="mini-tile" onclick="focusLayerFromGrid('${l.key}')">
      <img src="${esc(l.key === "original" ? art.original : l.overlayUrl)}" alt="${esc(l.label)}" />
      <div class="mini-tile-title">${esc(l.label)}</div>
      <div class="mini-tile-sub">Click to zoom</div>
    </div>
  `).join("");
}

window.setActiveLayer = function (key) {
  state.activeLayer = key;
  if (state.currentInspection) renderStageLayers(state.currentInspection);
};

window.focusLayerFromGrid = function (key) {
  state.activeLayer = key;
  setViewMode("stage");
};

function setViewMode(mode) {
  state.viewMode = mode;
  document.getElementById("focusedStageContainer").style.display = mode === "stage" ? "block" : "none";
  document.getElementById("gridStageContainer").style.display = mode === "grid" ? "block" : "none";
  document.getElementById("viewModeStageBtn").className = `btn btn-sm ${mode === "stage" ? "btn-primary" : ""}`;
  document.getElementById("viewModeGridBtn").className = `btn btn-sm ${mode === "grid" ? "btn-primary" : ""}`;
}

document.getElementById("viewModeStageBtn").addEventListener("click", () => setViewMode("stage"));
document.getElementById("viewModeGridBtn").addEventListener("click", () => setViewMode("grid"));
document.getElementById("alphaSlider").addEventListener("input", (e) => {
  const v = e.target.value;
  document.getElementById("alphaVal").textContent = `${v}%`;
  const img = document.getElementById("stageOverlayImg");
  if (img) img.style.opacity = Number(v) / 100;
});

function renderInspectionInWorkbench(r) {
  state.currentInspection = r;
  document.getElementById("activeResultEmpty").style.display = "none";
  document.getElementById("activeResultArea").style.display = "flex";

  const meta = r.image_metadata;
  const dec = r.qgse_decision;
  const q = r.quality;
  const rn = r.models.resnet18;
  const eff = r.models.efficientnetb0;
  const dis = r.disagreement;
  const seg = r.segmentation;

  document.getElementById("resHeaderTitle").innerHTML = `Radiograph Studio — <span class="mono">${esc(meta.filename)}</span>`;
  document.getElementById("resHeaderSub").textContent = `ID: ${r.inspection_id} | ${meta.width}×${meta.height} (${meta.original_mode}) | Total pipeline: ${r.total_pipeline_ms} ms`;

  setViewMode(state.viewMode);
  renderStageLayers(r);

  // QGSE Decision Hero
  const reasonsHtml = dec.human_review_reasons.length
    ? `<ul style="margin:4px 0 0; padding-left:18px; font-size:12px; color:#fca5a5;">${dec.human_review_reasons.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>`
    : `<div class="card-sub">All quality, calibration, agreement, and segmentation consistency checks satisfied.</div>`;

  document.getElementById("decisionHero").innerHTML = `
    <div class="decision-hero-top">
      <div>
        <div class="kpi-label">Quality-Gated Selective Ensemble (QGSE)</div>
        <div style="display:flex; align-items:center; gap:10px; margin-top:4px;">
          <span class="badge badge-${dec.decision_state}" style="font-size:13px; padding:5px 12px;">${esc(dec.decision_state)}</span>
          <span class="mono" style="font-size:16px; font-weight:700;">${esc(dec.displayed_class)}</span>
          <span class="mono card-sub">(${pct(dec.combined_confidence, 1)} calibrated)</span>
        </div>
      </div>
      <div style="text-align:right;">
        <div class="kpi-label">Review Status</div>
        <span class="badge badge-${r.human_review_status}" style="margin-top:4px;">${esc(r.human_review_status)}</span>
      </div>
    </div>
    ${reasonsHtml}
  `;

  // Individual Classifier Cards
  document.getElementById("resnetCard").innerHTML = `
    <div class="card-head" style="margin-bottom:8px;">
      <div>
        <div class="card-title">ResNet18 (PyTorch)</div>
        <div class="card-sub mono">T=${r.calibration.resnet18_temperature} | ${rn.inference_time_ms} ms</div>
      </div>
      <span class="badge badge-info">${esc(rn.predicted_class)} (${pct(rn.confidence, 0)})</span>
    </div>
    ${renderProbBarsHtml(rn.calibrated_probabilities || rn.probabilities, false)}
  `;

  document.getElementById("effnetCard").innerHTML = `
    <div class="card-head" style="margin-bottom:8px;">
      <div>
        <div class="card-title">EfficientNetB0 (Keras)</div>
        <div class="card-sub mono">T=${r.calibration.efficientnetb0_temperature} | ${eff.inference_time_ms} ms</div>
      </div>
      <span class="badge badge-POTENTIAL_DEFECT">${esc(eff.predicted_class)} (${pct(eff.confidence, 0)})</span>
    </div>
    ${renderProbBarsHtml(eff.calibrated_probabilities || eff.probabilities, true)}
  `;

  // Quality + Disagreement + Segmentation Card
  document.getElementById("qualityAndDisagreementCard").innerHTML = `
    <div class="card-head" style="margin-bottom:10px;">
      <div>
        <div class="card-title">Image Quality Vector Q, Disagreement &amp; U-Net Consistency</div>
        <div class="card-sub">${esc(dec.segmentation_notes)}</div>
      </div>
      <div style="display:flex; gap:6px;">
        <span class="badge badge-${q.quality_label}">Quality: ${esc(q.quality_label)}</span>
        <span class="badge ${dis.models_agree ? "badge-ok" : "badge-HUMAN_REVIEW"}">${dis.models_agree ? "Agree" : "Disagree"} (JSD ${num(dis.jensen_shannon_divergence, 3)})</span>
      </div>
    </div>
    <div class="q-grid">
      <div class="q-cell"><div class="q-cell-label">Blur (LapVar)</div><div class="q-cell-val">${num(q.blur_laplacian_var, 1)}</div></div>
      <div class="q-cell"><div class="q-cell-label">Contrast (Std)</div><div class="q-cell-val">${num(q.contrast_std, 1)}</div></div>
      <div class="q-cell"><div class="q-cell-label">Noise (&sigma;)</div><div class="q-cell-val">${num(q.noise_sigma, 2)}</div></div>
      <div class="q-cell"><div class="q-cell-label">Brightness</div><div class="q-cell-val">${num(q.brightness_mean, 1)}</div></div>
      <div class="q-cell"><div class="q-cell-label">U-Net FG / Peak</div><div class="q-cell-val">${pct(seg.foreground_area_fraction, 1)} / ${num(seg.peak_probability, 2)}</div></div>
    </div>
    <div class="card-sub" style="margin-top:8px;">
      Entropy: <span class="mono">${num(dis.mean_predictive_entropy, 3)}</span> |
      Margin: <span class="mono">${num(dis.probability_margin, 3)}</span> |
      Exposure: <span class="mono">${esc(q.exposure_status)}</span> |
      Seg consistency: <span class="mono">${esc(dec.segmentation_consistency)}</span>
      ${q.flags.length ? ` | Flags: ${esc(q.flags.join("; "))}` : ""}
    </div>
  `;

  // Review & Export Card
  document.getElementById("reviewAndExportCard").innerHTML = `
    <div class="card-head" style="margin-bottom:10px;">
      <div class="card-title">Inspector Sign-Off &amp; Report Export</div>
      <div style="display:flex; gap:6px; flex-wrap:wrap;">
        <a class="btn btn-sm" href="/api/inspection/${encodeURIComponent(r.inspection_id)}/report?format=json" download="${esc(r.inspection_id)}.json">JSON</a>
        <a class="btn btn-sm" href="/api/inspection/${encodeURIComponent(r.inspection_id)}/report?format=markdown" download="${esc(r.inspection_id)}.md">Markdown</a>
        <a class="btn btn-sm btn-primary" href="/api/inspection/${encodeURIComponent(r.inspection_id)}/report?format=html" target="_blank">Printable Report</a>
      </div>
    </div>
    <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
      <select id="wbReviewStatus">
        ${["pending", "approved", "rejected", "escalated", "auto_screened"].map((s) => `<option value="${s}" ${r.human_review_status === s ? "selected" : ""}>${s}</option>`).join("")}
      </select>
      <input type="text" id="wbReviewNotes" placeholder="Inspector notes..." value="${esc(r.reviewer_notes || "")}" style="flex:1; min-width:180px;" />
      <button class="btn btn-sm btn-primary" id="wbSaveReviewBtn">Save Decision</button>
    </div>
  `;

  document.getElementById("wbSaveReviewBtn").addEventListener("click", async () => {
    const status = document.getElementById("wbReviewStatus").value;
    const reviewer_notes = document.getElementById("wbReviewNotes").value;
    const updated = await apiFetch(`/api/inspection/${encodeURIComponent(r.inspection_id)}/review`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status, reviewer_notes }),
    });
    renderInspectionInWorkbench(updated);
    await refreshAll();
  });

  renderRecentTables();
}

// ==================== HISTORY TABLES ====================
function buildHistoryHtml(items) {
  if (!items?.length) return `<div class="card-sub">No inspections stored yet.</div>`;
  return `
    <table>
      <thead>
        <tr>
          <th>Inspection ID</th>
          <th>File</th>
          <th>ResNet18</th>
          <th>EffNetB0</th>
          <th>Quality</th>
          <th>QGSE Decision</th>
          <th>Review</th>
        </tr>
      </thead>
      <tbody>
        ${items.map((r) => {
          const sel = state.currentInspection?.inspection_id === r.inspection_id ? "selected-row" : "";
          return `
            <tr class="clickable ${sel}" onclick="loadInspectionIntoWorkbench('${esc(r.inspection_id)}')">
              <td class="mono">${esc(r.inspection_id)}</td>
              <td>${esc(r.filename)}<div class="card-sub">${esc(r.timestamp_utc.slice(0, 19))}</div></td>
              <td class="mono">${esc(r.resnet18_class)} (${pct(r.resnet18_confidence, 0)})</td>
              <td class="mono">${esc(r.efficientnetb0_class)} (${pct(r.efficientnetb0_confidence, 0)})</td>
              <td><span class="badge badge-${r.quality_label}">${esc(r.quality_label)}</span></td>
              <td><span class="badge badge-${r.decision_state}">${esc(r.decision_state)}</span></td>
              <td><span class="badge badge-${r.human_review_status}">${esc(r.human_review_status)}</span></td>
            </tr>
          `;
        }).join("")}
      </tbody>
    </table>
  `;
}

function renderRecentTables() {
  const items = state.historyData?.items?.slice(0, 6) || [];
  const html = buildHistoryHtml(items);
  document.getElementById("quickRecentTable").innerHTML = html;
  document.getElementById("workbenchRecentTable").innerHTML = html;
}

async function loadHistory() {
  const params = new URLSearchParams({ limit: "100" });
  const dec = document.getElementById("filterDecision").value;
  const qual = document.getElementById("filterQuality").value;
  const rev = document.getElementById("filterReview").value;
  if (dec) params.set("decision_state", dec);
  if (qual) params.set("quality_label", qual);
  if (rev) params.set("review_status", rev);
  const data = await apiFetch(`/api/inspection/history?${params.toString()}`);
  state.historyData = data;
  renderHistoryTable(data);
}

function renderHistoryTable(data) {
  document.getElementById("historyTableBox").innerHTML = buildHistoryHtml(data?.items || []);
}

document.getElementById("applyFilterBtn").addEventListener("click", loadHistory);

// ==================== CHARTS & RESEARCH ANALYTICS ====================
function drawConfusionMatrix(canvasId, matrix, labels, title) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !matrix) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width = canvas.clientWidth * 2;
  const H = canvas.height = 520;
  ctx.fillStyle = "#080d14";
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#edf2f7";
  ctx.font = "bold 23px Inter, sans-serif";
  ctx.fillText(title, 22, 34);

  const padL = 175, padT = 62, padR = 24, padB = 72;
  const cw = (W - padL - padR) / 4;
  const ch = (H - padT - padB) / 4;
  const maxVal = Math.max(1, ...matrix.flat());

  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      const v = matrix[r][c];
      const rowSum = matrix[r].reduce((a, b) => a + b, 0) || 1;
      const intensity = v / maxVal;
      ctx.fillStyle = `rgba(56, 189, 248, ${0.09 + 0.78 * intensity})`;
      ctx.fillRect(padL + c * cw + 2, padT + r * ch + 2, cw - 4, ch - 4);
      ctx.fillStyle = intensity > 0.55 ? "#06101a" : "#edf2f7";
      ctx.font = "bold 22px monospace";
      ctx.textAlign = "center";
      ctx.fillText(`${v}`, padL + c * cw + cw / 2, padT + r * ch + ch / 2 - 2);
      ctx.font = "16px monospace";
      ctx.fillText(`${((v / rowSum) * 100).toFixed(0)}%`, padL + c * cw + cw / 2, padT + r * ch + ch / 2 + 22);
    }
  }
  ctx.fillStyle = "#9fb2c9";
  ctx.font = "17px monospace";
  ctx.textAlign = "right";
  for (let r = 0; r < 4; r++) ctx.fillText(labels[r], padL - 10, padT + r * ch + ch / 2 + 6);
  ctx.textAlign = "center";
  for (let c = 0; c < 4; c++) ctx.fillText(labels[c].replace("lack_of_penetration", "lack_pen"), padL + c * cw + cw / 2, H - 34);
}

function drawLineChart(canvasId, seriesList, xLabel, title, yMin = 0, yMax = 1, xTicks = null) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !seriesList?.length) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width = canvas.clientWidth * 2;
  const H = canvas.height = 520;
  ctx.fillStyle = "#080d14";
  ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "#edf2f7";
  ctx.font = "bold 22px Inter, sans-serif";
  ctx.fillText(title, 22, 34);

  const padL = 82, padR = 30, padT = 68, padB = 72;
  const pw = W - padL - padR;
  const ph = H - padT - padB;
  const allX = seriesList.flatMap((s) => s.points.map((p) => p[0]));
  const xMin = Math.min(...allX);
  const xMax = Math.max(...allX);
  const sx = (x) => padL + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * pw;
  const sy = (y) => padT + ph - ((y - yMin) / Math.max(1e-9, yMax - yMin)) * ph;

  ctx.strokeStyle = "#1e2d40";
  ctx.lineWidth = 1.5;
  for (let i = 0; i <= 5; i++) {
    const yv = yMin + (i / 5) * (yMax - yMin);
    const py = sy(yv);
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(W - padR, py); ctx.stroke();
    ctx.fillStyle = "#8aa0b8";
    ctx.font = "16px monospace";
    ctx.textAlign = "right";
    ctx.fillText(yv.toFixed(2), padL - 10, py + 5);
  }
  ctx.strokeStyle = "#3c526e";
  ctx.beginPath(); ctx.moveTo(padL, padT); ctx.lineTo(padL, padT + ph); ctx.lineTo(W - padR, padT + ph); ctx.stroke();

  ctx.textAlign = "center";
  ctx.fillStyle = "#8aa0b8";
  ctx.font = "15px monospace";
  if (xTicks) {
    xTicks.forEach(([val, lbl]) => ctx.fillText(lbl, sx(val), padT + ph + 26));
  } else {
    for (let i = 0; i <= 5; i++) {
      const xv = xMin + (i / 5) * (xMax - xMin);
      ctx.fillText(xv.toFixed(2), sx(xv), padT + ph + 26);
    }
  }
  ctx.fillStyle = "#9fb2c9";
  ctx.font = "16px Inter, sans-serif";
  ctx.fillText(xLabel, padL + pw / 2, H - 14);

  seriesList.forEach((s) => {
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.dashed ? 2 : 3.5;
    ctx.setLineDash(s.dashed ? [8, 6] : []);
    ctx.beginPath();
    s.points.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(sx(x), sy(y)) : ctx.lineTo(sx(x), sy(y))));
    ctx.stroke();
    ctx.setLineDash([]);
    if (!s.dashed) {
      ctx.fillStyle = s.color;
      s.points.forEach(([x, y]) => {
        ctx.beginPath(); ctx.arc(sx(x), sy(y), 5, 0, Math.PI * 2); ctx.fill();
      });
    }
  });

  let lx = padL;
  seriesList.forEach((s) => {
    ctx.fillStyle = s.color;
    ctx.fillRect(lx, 44, 16, 10);
    ctx.fillStyle = "#dce6f2";
    ctx.font = "15px Inter, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(s.label, lx + 22, 54);
    lx += ctx.measureText(s.label).width + 46;
  });
}

function renderAnalytics() {
  const c = state.compareData;
  const a = state.analyticsData;
  const elM = document.getElementById("analyticsSubModels");
  const elC = document.getElementById("analyticsSubCalibration");
  const elQ = document.getElementById("analyticsSubQgse");

  elM.style.display = state.analyticsSub === "models" ? "flex" : "none";
  elM.style.flexDirection = "column"; elM.style.gap = "16px";
  elC.style.display = state.analyticsSub === "calibration" ? "flex" : "none";
  elC.style.flexDirection = "column"; elC.style.gap = "16px";
  elQ.style.display = state.analyticsSub === "qgse" ? "flex" : "none";
  elQ.style.flexDirection = "column"; elQ.style.gap = "16px";

  if (state.analyticsSub === "models" && c?.baseline_comparison) {
    const b = c.baseline_comparison;
    const u = b.unet_e4_analysis;
    elM.innerHTML = `
      <div class="card">
        <div class="card-head">
          <div><div class="card-title">E1–E3 Official Test Evaluation (N=${b.n_test})</div><div class="card-sub">${esc(c.test_population_limitation)}</div></div>
        </div>
        <table>
          <thead><tr><th>Model / Policy</th><th>Accuracy</th><th>Balanced Acc</th><th>Macro Precision</th><th>Macro Recall</th><th>Macro F1</th></tr></thead>
          <tbody>
            <tr><td><strong>E1: ResNet18</strong></td><td class="mono">${pct(b.resnet18.accuracy, 2)}</td><td class="mono">${pct(b.resnet18.balanced_accuracy, 2)}</td><td class="mono">${pct(b.resnet18.macro_precision, 2)}</td><td class="mono">${pct(b.resnet18.macro_recall, 2)}</td><td class="mono">${pct(b.resnet18.macro_f1, 2)}</td></tr>
            <tr><td><strong>E2: EfficientNetB0</strong></td><td class="mono">${pct(b.efficientnetb0.accuracy, 2)}</td><td class="mono">${pct(b.efficientnetb0.balanced_accuracy, 2)}</td><td class="mono">${pct(b.efficientnetb0.macro_precision, 2)}</td><td class="mono">${pct(b.efficientnetb0.macro_recall, 2)}</td><td class="mono">${pct(b.efficientnetb0.macro_f1, 2)}</td></tr>
            <tr><td><strong>E3: Calibrated Dual Mean</strong></td><td class="mono">${pct(b.dual_consensus.accuracy, 2)}</td><td class="mono">${pct(b.dual_consensus.balanced_accuracy, 2)}</td><td class="mono">${pct(b.dual_consensus.macro_precision, 2)}</td><td class="mono">${pct(b.dual_consensus.macro_recall, 2)}</td><td class="mono">${pct(b.dual_consensus.macro_f1, 2)}</td></tr>
          </tbody>
        </table>
      </div>
      <div class="grid-2">
        <div class="card"><canvas id="cmRn" class="chart-canvas"></canvas></div>
        <div class="card"><canvas id="cmEff" class="chart-canvas"></canvas></div>
      </div>
      <div class="grid-2">
        <div class="card">
          <div class="card-head"><div class="card-title">E3 Per-Source-Radiograph Breakdown (6 Test Radiographs)</div></div>
          <table>
            <thead><tr><th>Source ID</th><th>Patches</th><th>ResNet18</th><th>EffNetB0</th><th>Consensus</th></tr></thead>
            <tbody>
              ${b.per_source_radiograph.map((r) => `
                <tr><td class="mono">${esc(r.source_radiograph)}</td><td class="mono">${r.n_patches}</td><td class="mono">${pct(r.resnet18_accuracy, 1)}</td><td class="mono">${pct(r.efficientnetb0_accuracy, 1)}</td><td class="mono">${pct(r.consensus_accuracy, 1)}</td></tr>
              `).join("")}
            </tbody>
          </table>
        </div>
        <div class="card">
          <div class="card-head"><div><div class="card-title">E4 U-Net Weakly Supervised Behavior</div><div class="card-sub">No expert pixel masks exist; peak AUROC vs no_defect = <strong class="mono">${num(u.defect_vs_nodefect_peak_auroc, 4)}</strong></div></div></div>
          <table>
            <thead><tr><th>True Class</th><th>Mean FG Area (&ge;0.5)</th><th>Mean Peak Prob</th><th>Mean P95 Prob</th></tr></thead>
            <tbody>
              ${CLASSES.map((cls) => `<tr><td class="mono">${esc(cls)}</td><td class="mono">${pct(u.per_class[cls].mean_fg_area, 2)}</td><td class="mono">${num(u.per_class[cls].mean_peak_prob, 3)}</td><td class="mono">${num(u.per_class[cls].mean_p95_prob, 3)}</td></tr>`).join("")}
            </tbody>
          </table>
        </div>
      </div>
    `;
    drawConfusionMatrix("cmRn", b.resnet18.confusion_matrix, CLASSES, "E1: ResNet18 Test Confusion Matrix");
    drawConfusionMatrix("cmEff", b.efficientnetb0.confusion_matrix, CLASSES, "E2: EfficientNetB0 Test Confusion Matrix");
  }

  if (state.analyticsSub === "calibration" && a?.calibration) {
    const cal = a.calibration;
    const qt = a.config_thresholds?.quality_thresholds || {};
    const qdist = a.quality_distribution;
    elC.innerHTML = `
      <div class="card">
        <div class="card-head"><div><div class="card-title">E6 Temperature Scaling (Fitted on Validation Only)</div><div class="card-sub">T_ResNet18 = ${cal.resnet18_temperature} | T_EfficientNetB0 = ${cal.efficientnetb0_temperature}</div></div></div>
        <table>
          <thead><tr><th>Model (Test)</th><th>Uncal ECE</th><th>Cal ECE</th><th>Uncal Brier</th><th>Cal Brier</th><th>Uncal NLL</th><th>Cal NLL</th></tr></thead>
          <tbody>
            <tr><td><strong>ResNet18</strong></td><td class="mono">${num(cal.resnet18_test_uncalibrated.ece, 4)}</td><td class="mono">${num(cal.resnet18_test_calibrated.ece, 4)}</td><td class="mono">${num(cal.resnet18_test_uncalibrated.brier_score, 4)}</td><td class="mono">${num(cal.resnet18_test_calibrated.brier_score, 4)}</td><td class="mono">${num(cal.resnet18_test_uncalibrated.nll, 4)}</td><td class="mono">${num(cal.resnet18_test_calibrated.nll, 4)}</td></tr>
            <tr><td><strong>EfficientNetB0</strong></td><td class="mono">${num(cal.efficientnetb0_test_uncalibrated.ece, 4)}</td><td class="mono">${num(cal.efficientnetb0_test_calibrated.ece, 4)}</td><td class="mono">${num(cal.efficientnetb0_test_uncalibrated.brier_score, 4)}</td><td class="mono">${num(cal.efficientnetb0_test_calibrated.brier_score, 4)}</td><td class="mono">${num(cal.efficientnetb0_test_uncalibrated.nll, 4)}</td><td class="mono">${num(cal.efficientnetb0_test_calibrated.nll, 4)}</td></tr>
          </tbody>
        </table>
      </div>
      <div class="grid-2">
        <div class="card"><canvas id="relRn" class="chart-canvas"></canvas></div>
        <div class="card"><canvas id="relEff" class="chart-canvas"></canvas></div>
      </div>
      <div class="card">
        <div class="card-head"><div><div class="card-title">Validation-Derived Image Quality Thresholds (Q)</div><div class="card-sub">${esc(qt.source)}</div></div></div>
        <table>
          <thead><tr><th>Indicator</th><th>Poor Threshold</th><th>Acceptable Threshold</th><th>Clean Validation p05–p95</th></tr></thead>
          <tbody>
            <tr><td>Blur (Laplacian Var)</td><td class="mono">&lt; ${qt.blur_laplacian_var_poor}</td><td class="mono">&lt; ${qt.blur_laplacian_var_acceptable}</td><td class="mono">${qdist ? `${num(qdist.clean_val_percentiles.blur.p05, 1)} – ${num(qdist.clean_val_percentiles.blur.p95, 1)}` : "—"}</td></tr>
            <tr><td>Contrast (Std)</td><td class="mono">&lt; ${qt.contrast_std_poor}</td><td class="mono">&lt; ${qt.contrast_std_acceptable}</td><td class="mono">${qdist ? `${num(qdist.clean_val_percentiles.contrast.p05, 1)} – ${num(qdist.clean_val_percentiles.contrast.p95, 1)}` : "—"}</td></tr>
            <tr><td>Noise (&sigma;)</td><td class="mono">&gt; ${qt.noise_sigma_poor}</td><td class="mono">&gt; ${qt.noise_sigma_acceptable}</td><td class="mono">${qdist ? `${num(qdist.clean_val_percentiles.noise.p05, 2)} – ${num(qdist.clean_val_percentiles.noise.p95, 2)}` : "—"}</td></tr>
            <tr><td>Brightness Mean</td><td class="mono">&lt; ${qt.brightness_mean_low} or &gt; ${qt.brightness_mean_high}</td><td class="mono">In range</td><td class="mono">${qdist ? `${num(qdist.clean_val_percentiles.brightness.p05, 1)} – ${num(qdist.clean_val_percentiles.brightness.p95, 1)}` : "—"}</td></tr>
          </tbody>
        </table>
      </div>
    `;
    const pts = (bins) => bins.filter((b) => b.count > 0).map((b) => [b.confidence, b.accuracy]);
    drawLineChart("relRn", [
      { label: "Perfect", points: [[0, 0], [1, 1]], color: "#64748b", dashed: true },
      { label: "Uncalibrated", points: pts(cal.resnet18_test_uncalibrated.bins), color: "#f59e0b" },
      { label: "Calibrated", points: pts(cal.resnet18_test_calibrated.bins), color: "#38bdf8" },
    ], "Confidence", "ResNet18 Test Reliability Diagram");
    drawLineChart("relEff", [
      { label: "Perfect", points: [[0, 0], [1, 1]], color: "#64748b", dashed: true },
      { label: "Uncalibrated", points: pts(cal.efficientnetb0_test_uncalibrated.bins), color: "#f59e0b" },
      { label: "Calibrated", points: pts(cal.efficientnetb0_test_calibrated.bins), color: "#22c55e" },
    ], "Confidence", "EfficientNetB0 Test Reliability Diagram");
  }

  if (state.analyticsSub === "qgse" && a?.selective_prediction && a?.robustness) {
    const sel = a.selective_prediction;
    const rob = a.robustness;
    elQ.innerHTML = `
      <div class="grid-2">
        <div class="card"><canvas id="rcChart" class="chart-canvas"></canvas></div>
        <div class="card"><canvas id="robChart" class="chart-canvas"></canvas></div>
      </div>
      <div class="card">
        <div class="card-head"><div class="card-title">E8: QGSE Ablation Study (Official Test Split, N=2,729)</div></div>
        <table>
          <thead><tr><th>Variant</th><th>Coverage</th><th>Review Rate</th><th>Accepted Acc</th><th>Accepted Error</th><th>Accepted F1</th><th>Defect Miss Rate</th></tr></thead>
          <tbody>
            ${sel.ablation_table.map((r) => `
              <tr><td><strong>${esc(r.variant)}</strong></td><td class="mono">${pct(r.coverage, 2)}</td><td class="mono">${pct(r.review_rate, 2)}</td><td class="mono">${pct(r.accepted_accuracy, 2)}</td><td class="mono">${pct(r.accepted_error_rate, 2)}</td><td class="mono">${pct(r.accepted_macro_f1, 2)}</td><td class="mono">${pct(r.defect_miss_rate, 2)}</td></tr>
            `).join("")}
          </tbody>
        </table>
      </div>
      <div class="card">
        <div class="card-head"><div class="card-title">E5: Controlled Degradation Robustness (13 Conditions, N=2,729 each)</div></div>
        <table>
          <thead><tr><th>Condition</th><th>ResNet18 Acc</th><th>EffNetB0 Acc</th><th>Quality Flagged</th><th>QGSE Coverage</th><th>QGSE Accepted Acc</th></tr></thead>
          <tbody>
            ${rob.conditions.map((r) => `
              <tr><td>${esc(r.label)}</td><td class="mono">${pct(r.resnet18_accuracy, 2)}</td><td class="mono">${pct(r.efficientnetb0_accuracy, 2)}</td><td class="mono">${pct(r.quality_poor_or_uncertain_rate, 2)}</td><td class="mono">${pct(r.qgse_coverage, 2)}</td><td class="mono">${r.qgse_coverage > 0 ? pct(r.qgse_accepted_accuracy, 2) : "— (100% Review)"}</td></tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    `;
    const rc = sel.risk_coverage_curves;
    drawLineChart("rcChart", [
      { label: "ResNet18", points: rc.resnet18.map((p) => [p.coverage, p.risk]), color: "#38bdf8" },
      { label: "EffNetB0", points: rc.efficientnetb0.map((p) => [p.coverage, p.risk]), color: "#f59e0b" },
      { label: "Consensus", points: rc.consensus.map((p) => [p.coverage, p.risk]), color: "#a78bfa" },
      { label: "QGSE", points: [[sel.qgse_test_summary.coverage, sel.qgse_test_summary.accepted_error_rate]], color: "#22c55e" },
    ], "Coverage", "E7: Risk-Coverage Curve (Lower Error is Better)", 0, 0.25);

    const validRob = rob.conditions.map((r, i) => [i, r.qgse_coverage > 0 ? r.qgse_accepted_accuracy : null]).filter((p) => p[1] !== null);
    drawLineChart("robChart", [
      { label: "ResNet18", points: rob.conditions.map((r, i) => [i, r.resnet18_accuracy]), color: "#38bdf8" },
      { label: "EffNetB0", points: rob.conditions.map((r, i) => [i, r.efficientnetb0_accuracy]), color: "#f59e0b" },
      { label: "QGSE Accepted", points: validRob, color: "#22c55e" },
    ], "Condition", "E5: Accuracy Under Degradation", 0.65, 0.95, rob.conditions.map((r, i) => [i, r.short_name]));
  }
}

refreshAll();
