/**
 * Reusable WeldSight-Q UI components matching the Industrial Precision design system.
 */

export const CANONICAL_CLASSES = ["crack", "lack_of_penetration", "no_defect", "porosity"];

export function esc(val) {
  return String(val ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export function pct(v, digits = 1) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return `${(Number(v) * 100).toFixed(digits)}%`;
}

export function fmtNum(v, digits = 4) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
  return Number(v).toFixed(digits);
}

export function PageHeader({ title, subtitle, actionsHtml = "" }) {
  return `
    <header class="page-header">
      <div>
        <h1 class="page-title">${esc(title)}</h1>
        ${subtitle ? `<p class="page-subtitle">${esc(subtitle)}</p>` : ""}
      </div>
      <div class="page-header-actions">${actionsHtml}</div>
    </header>
  `;
}

export function SystemStatus({ modelsStatus }) {
  if (!modelsStatus) {
    return `<span class="system-status-pill"><span class="status-dot warn"></span><span>Connecting to backend</span></span>`;
  }
  const models = modelsStatus.models || [];
  const loaded = models.filter((m) => m.loaded).length;
  const cls = loaded === 3 ? "ok" : loaded > 0 ? "warn" : "err";
  const label = loaded === 3 ? "3/3 Models Ready" : `${loaded}/3 Models Loaded`;
  return `<span class="system-status-pill"><span class="status-dot ${cls}"></span><span>${esc(label)}</span></span>`;
}

export function MetricStrip({ items }) {
  return `
    <div class="metric-strip">
      ${items.map((it) => `
        <div class="metric-strip-item">
          <span class="metric-label">${esc(it.label)}</span>
          <span class="metric-value">${esc(it.value)}</span>
          ${it.meta ? `<span class="metric-meta">${esc(it.meta)}</span>` : ""}
        </div>
      `).join("")}
    </div>
  `;
}

export function EmptyState({ title, message, actionHtml = "" }) {
  return `
    <div class="state-box">
      <div style="font-weight:600; color:var(--text-primary); margin-bottom:4px;">${esc(title)}</div>
      <div style="font-size:13px; margin-bottom:${actionHtml ? "12px" : "0"};">${esc(message)}</div>
      ${actionHtml}
    </div>
  `;
}

export function LoadingState({ rows = 3 }) {
  return `
    <div class="surface-card">
      ${Array.from({ length: rows }, (_, i) => `<div class="skeleton-line" style="width:${92 - i * 14}%"></div>`).join("")}
    </div>
  `;
}

export function ErrorState({ title = "Operation Failed", message, retryId = "" }) {
  return `
    <div class="state-box error">
      <div style="font-weight:600; margin-bottom:4px;">${esc(title)}</div>
      <div style="font-size:13px;">${esc(message)}</div>
      ${retryId ? `<button class="btn btn-sm" id="${esc(retryId)}" style="margin-top:10px;">Retry</button>` : ""}
    </div>
  `;
}

export function ToastNotification(message, variant = "info") {
  const stack = document.getElementById("toastStack");
  if (!stack) return;
  const el = document.createElement("div");
  el.className = `toast ${variant}`;
  el.innerHTML = `<span>${esc(message)}</span>`;
  stack.appendChild(el);
  setTimeout(() => el.remove(), 3800);
}

export function ProbabilityBars({ probs, variant = "primary" }) {
  return `
    <div class="prob-list">
      ${CANONICAL_CLASSES.map((cls) => {
        const val = probs?.[cls] ?? 0;
        return `
          <div class="prob-row">
            <div class="prob-row-top">
              <span class="mono">${esc(cls)}</span>
              <span class="mono tabular">${pct(val, 1)}</span>
            </div>
            <div class="prob-track"><div class="prob-fill ${variant}" style="width:${(val * 100).toFixed(1)}%"></div></div>
          </div>
        `;
      }).join("")}
    </div>
  `;
}

export function ModelPredictionPanel({ title, subtitle, modelOutput, barVariant = "primary", temperature = 1.0 }) {
  const calProbs = modelOutput.calibrated_probabilities || modelOutput.probabilities;
  const rawProbs = modelOutput.raw_probabilities || modelOutput.probabilities;
  return `
    <div class="surface-card">
      <div class="card-header" style="margin-bottom:10px;">
        <div>
          <h3 class="card-title">${esc(title)}</h3>
          <p class="card-desc mono">${esc(subtitle)} | T=${fmtNum(temperature, 3)} | ${modelOutput.inference_time_ms} ms</p>
        </div>
        <span class="tag tag-neutral">${esc(modelOutput.predicted_class)} (${pct(modelOutput.confidence, 1)})</span>
      </div>
      ${ProbabilityBars({ probs: calProbs, variant: barVariant })}
      <details style="margin-top:10px; font-size:12px; color:var(--text-secondary);">
        <summary style="cursor:pointer; font-weight:500;">Raw vs. Calibrated Details</summary>
        <div style="margin-top:6px;" class="mono">
          ${CANONICAL_CLASSES.map((c) => `${c}: raw=${pct(rawProbs?.[c], 1)} / cal=${pct(calProbs?.[c], 1)}`).join("<br/>")}
        </div>
      </details>
    </div>
  `;
}

export function QualityAssessmentPanel({ quality }) {
  return `
    <div class="surface-card">
      <div class="card-header" style="margin-bottom:10px;">
        <div>
          <h3 class="card-title">Image Quality Assessment</h3>
          <p class="card-desc">Non-neural vector Q = [blur, contrast, noise, brightness, resolution]</p>
        </div>
        <span class="tag tag-${esc(quality.quality_label)}">${esc(quality.quality_label)}</span>
      </div>
      <div class="q-metrics-grid">
        <div class="q-metric-box"><div class="q-metric-name">Blur (LapVar)</div><div class="q-metric-val">${fmtNum(quality.blur_laplacian_var, 1)}</div></div>
        <div class="q-metric-box"><div class="q-metric-name">Contrast (Std)</div><div class="q-metric-val">${fmtNum(quality.contrast_std, 1)}</div></div>
        <div class="q-metric-box"><div class="q-metric-name">Noise (&sigma;)</div><div class="q-metric-val">${fmtNum(quality.noise_sigma, 2)}</div></div>
        <div class="q-metric-box"><div class="q-metric-name">Brightness</div><div class="q-metric-val">${fmtNum(quality.brightness_mean, 1)}</div></div>
        <div class="q-metric-box"><div class="q-metric-name">Resolution</div><div class="q-metric-val">${quality.width}&times;${quality.height}</div></div>
      </div>
      <div class="card-desc" style="margin-top:10px;">
        Exposure: <span class="mono">${esc(quality.exposure_status)}</span> |
        Clipping: <span class="mono">${pct(quality.total_clipping_fraction, 2)}</span> |
        Composite score: <span class="mono">${fmtNum(quality.quality_score, 3)}</span>
        ${quality.flags?.length ? `<br/>Flags: ${esc(quality.flags.join(" | "))}` : ""}
      </div>
    </div>
  `;
}

export function ModelDisagreementPanel({ disagreement, segmentation, qgse }) {
  return `
    <div class="surface-card">
      <div class="card-header" style="margin-bottom:10px;">
        <div>
          <h3 class="card-title">Model Disagreement &amp; U-Net Consistency</h3>
          <p class="card-desc">Uncertainty quantification across independent classifier outputs</p>
        </div>
        <span class="tag ${disagreement.models_agree ? "tag-ok" : "tag-HUMAN_REVIEW"}">${disagreement.models_agree ? "Agree" : "Disagree"} (${esc(disagreement.disagreement_level)})</span>
      </div>
      <div class="table-wrap">
        <table class="compact-table">
          <tbody>
            <tr><td>Jensen-Shannon Divergence</td><td class="mono">${fmtNum(disagreement.jensen_shannon_divergence, 4)}</td><td>Probability Margin</td><td class="mono">${fmtNum(disagreement.probability_margin, 4)}</td></tr>
            <tr><td>Mean Predictive Entropy</td><td class="mono">${fmtNum(disagreement.mean_predictive_entropy, 4)}</td><td>U-Net Consistency</td><td class="mono">${esc(qgse.segmentation_consistency)}</td></tr>
            <tr><td>U-Net FG Area (p&ge;${segmentation.mask_threshold ?? 0.5})</td><td class="mono">${segmentation.available ? pct(segmentation.foreground_area_fraction, 2) : "Unavailable"}</td><td>U-Net Peak Prob</td><td class="mono">${segmentation.available ? fmtNum(segmentation.peak_probability, 3) : "—"}</td></tr>
          </tbody>
        </table>
      </div>
      <div class="card-desc" style="margin-top:8px;">${esc(qgse.segmentation_notes)}</div>
    </div>
  `;
}

export function QGSEDecisionPanel({ qgse, reviewStatus }) {
  return `
    <div class="decision-banner ${esc(qgse.decision_state)}">
      <div class="card-header" style="margin-bottom:8px;">
        <div>
          <div class="metric-label">Quality-Gated Selective Ensemble Decision</div>
          <div style="display:flex; align-items:center; gap:10px; margin-top:4px; flex-wrap:wrap;">
            <span class="tag tag-${esc(qgse.decision_state)}" style="font-size:12.5px; padding:4px 10px;">${esc(qgse.decision_state)}</span>
            <span class="mono" style="font-size:16px; font-weight:600;">${esc(qgse.displayed_class)}</span>
            <span class="mono card-desc">${pct(qgse.combined_confidence, 1)} calibrated</span>
          </div>
        </div>
        <span class="tag tag-${esc(reviewStatus)}">Review: ${esc(reviewStatus)}</span>
      </div>
      ${qgse.human_review_reasons?.length
        ? `<div style="font-size:13px;"><strong>Human-Review Rationale:</strong><ul style="margin:4px 0 0; padding-left:18px;">${qgse.human_review_reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul></div>`
        : `<div class="card-desc">All quality, calibration, agreement, and U-Net consistency gates passed.</div>`
      }
      <div class="screening-disclaimer">${esc(qgse.screening_disclaimer)}</div>
    </div>
  `;
}

export function ReviewPanel({ inspection }) {
  return `
    <div class="surface-card">
      <div class="card-header" style="margin-bottom:10px;">
        <div>
          <h3 class="card-title">Inspector Review &amp; Export</h3>
          <p class="card-desc">Persist NDT review decision and export audit report</p>
        </div>
        <div style="display:flex; gap:6px; flex-wrap:wrap;">
          <a class="btn btn-sm" href="/api/inspection/${encodeURIComponent(inspection.inspection_id)}/report?format=json" download="${esc(inspection.inspection_id)}.json">JSON</a>
          <a class="btn btn-sm" href="/api/inspection/${encodeURIComponent(inspection.inspection_id)}/report?format=markdown" download="${esc(inspection.inspection_id)}.md">Markdown</a>
          <a class="btn btn-sm btn-graphite" href="/api/inspection/${encodeURIComponent(inspection.inspection_id)}/report?format=html" target="_blank">Printable HTML</a>
        </div>
      </div>
      <div style="display:flex; flex-direction:column; gap:10px;">
        <textarea id="reviewerNotesInput" rows="2" placeholder="Enter NDT reviewer notes, defect observations, or re-shoot instructions...">${esc(inspection.reviewer_notes || "")}</textarea>
        <div style="display:flex; gap:8px; flex-wrap:wrap;">
          <button class="btn btn-primary btn-sm" data-review-action="approved">Mark Reviewed (Approved)</button>
          <button class="btn btn-sm" data-review-action="escalated">Escalate for Manual NDT</button>
          <button class="btn btn-sm" data-review-action="rejected">Reject Screening</button>
        </div>
      </div>
    </div>
  `;
}

export function AuditTimeline({ inspection }) {
  const seg = inspection.segmentation || {};
  const qgse = inspection.qgse_decision;
  const steps = [
    {
      title: "1. Radiograph Ingested & Preserved",
      meta: `${inspection.timestamp_utc} | ${inspection.image_metadata.width}x${inspection.image_metadata.height} | sha256:${inspection.image_metadata.sha256.slice(0, 12)}`,
    },
    {
      title: `2. Image Quality Assessed: ${inspection.quality.quality_label}`,
      meta: `Q=${JSON.stringify(inspection.quality.quality_vector)}`,
    },
    {
      title: `3. Sequential 3-Model Inference (${inspection.total_pipeline_ms} ms)`,
      meta: `ResNet18=${inspection.models.resnet18.predicted_class} | EffNetB0=${inspection.models.efficientnetb0.predicted_class} | UNet=${seg.available ? "available" : "unavailable"}`,
    },
    {
      title: `4. QGSE Routing: ${qgse.decision_state}`,
      meta: `Calibrated=${inspection.calibration.applied} | JSD=${fmtNum(inspection.disagreement.jensen_shannon_divergence, 4)}`,
    },
    {
      title: `5. Human Review Status: ${inspection.human_review_status}`,
      meta: inspection.reviewed_at_utc ? `Reviewed at ${inspection.reviewed_at_utc}` : "Awaiting or completed automated screening",
    },
  ];
  return `
    <div class="surface-card">
      <h3 class="card-title" style="margin-bottom:10px;">Inspection Audit Timeline</h3>
      <div class="timeline">
        ${steps.map((s) => `
          <div class="timeline-step">
            <div class="timeline-title">${esc(s.title)}</div>
            <div class="timeline-meta">${esc(s.meta)}</div>
          </div>
        `).join("")}
      </div>
    </div>
  `;
}

export function InspectionTable({ items, compact = false, sortBy = "timestamp_utc", sortDir = "desc" }) {
  if (!items || !items.length) {
    return EmptyState({
      title: "No Inspections Found",
      message: "Upload radiographic weld images on the Inspection Workbench or adjust your search filters.",
    });
  }
  const arrow = (col) => (sortBy === col ? (sortDir === "asc" ? " ▲" : " ▼") : "");
  return `
    <div class="table-wrap">
      <table class="${compact ? "compact-table" : ""}">
        <thead>
          <tr>
            <th class="sortable" data-sort="timestamp_utc">Inspection ID${arrow("timestamp_utc")}</th>
            <th class="sortable" data-sort="filename">Image Name${arrow("filename")}</th>
            <th>ResNet18</th>
            <th>EfficientNetB0</th>
            <th class="sortable" data-sort="quality_score">Quality${arrow("quality_score")}</th>
            <th class="sortable" data-sort="decision_state">QGSE Decision${arrow("decision_state")}</th>
            <th>Review Status</th>
            <th>Date &amp; Time (UTC)</th>
          </tr>
        </thead>
        <tbody>
          ${items.map((r) => `
            <tr class="clickable" data-open-id="${esc(r.inspection_id)}">
              <td class="mono" style="white-space:nowrap; font-size:12px;">${esc(r.inspection_id)}</td>
              <td style="max-width:155px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;" title="${esc(r.filename)}">${esc(r.filename)}</td>
              <td class="mono" style="white-space:nowrap; font-size:12px;">${esc(r.resnet18_class.replace("lack_of_penetration", "lack_pen"))} (${pct(r.resnet18_confidence, 0)})</td>
              <td class="mono" style="white-space:nowrap; font-size:12px;">${esc(r.efficientnetb0_class.replace("lack_of_penetration", "lack_pen"))} (${pct(r.efficientnetb0_confidence, 0)})</td>
              <td><span class="tag tag-${esc(r.quality_label)}">${esc(r.quality_label)}</span></td>
              <td><span class="tag tag-${esc(r.decision_state)}">${esc(r.decision_state)}</span></td>
              <td><span class="tag tag-${esc(r.human_review_status)}">${esc(r.human_review_status)}</span></td>
              <td class="mono" style="white-space:nowrap; font-size:12px;">${esc((r.timestamp_utc || "").replace("T", " ").slice(0, 16))}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
  `;
}
