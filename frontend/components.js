/**
 * Reusable WeldSight-Q UI components matching the Industrial Precision design system.
 */

export const CANONICAL_CLASSES = ["crack", "lack_of_penetration", "no_defect", "porosity"];

export const PRETTY_CLASS = {
  crack: "Crack",
  lack_of_penetration: "Lack of Penetration",
  no_defect: "No Defect",
  porosity: "Porosity",
};

export function prettyClass(cls) {
  return PRETTY_CLASS[cls] || cls || "—";
}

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

export function gateTagClass(status) {
  const norm = String(status || "UNAVAILABLE").toUpperCase().replaceAll(" ", "_");
  if (norm === "PASSED" || norm === "FAILED" || norm === "NOT_EVALUATED" || norm === "UNAVAILABLE") {
    return `tag-${norm}`;
  }
  return "tag-neutral";
}

export function PageHeader({ title, titleHtml = null, subtitle, subtitleHtml = null, actionsHtml = "" }) {
  return `
    <header class="page-header">
      <div>
        <h1 class="page-title">${titleHtml ?? esc(title)}</h1>
        ${subtitleHtml || subtitle ? `<p class="page-subtitle">${subtitleHtml ?? esc(subtitle)}</p>` : ""}
      </div>
      <div class="page-header-actions">${actionsHtml}</div>
    </header>
  `;
}

export function NonCertificationNotice({ compact = false }) {
  return `
    <div class="non-cert-banner" ${compact ? 'style="padding:7px 10px;"' : ""}>
      <strong>Research &amp; Screening Notice:</strong> WeldSight-Q v1 is a research prototype for patch-level radiographic weld screening. Automated outputs (<span class="mono">PREDICTION</span>, <span class="mono">POTENTIAL_DEFECT</span>, <span class="mono">HUMAN_REVIEW</span>) are screening indicators only and are <strong>not</strong> certified NDT pass/fail weld acceptance.
    </div>
  `;
}

export function PatchDomainBanner({ configData = null, patchContract = "" }) {
  const ing = configData?.ingestion || {};
  const minW = ing.min_width ?? 64;
  const minH = ing.min_height ?? 64;
  const maxW = ing.max_width ?? 512;
  const maxH = ing.max_height ?? 512;
  const maxMb = ing.max_file_size_mb ?? 10;
  const contractText =
    patchContract ||
    ing.patch_contract ||
    "WeldSight-Q v1 currently supports patch-level radiographic inspection (full-radiograph inspection not yet validated).";
  return `
    <div class="domain-banner" role="note" aria-label="Patch-level domain scope">
      <div>
        <div style="font-weight:600; color:var(--text-primary);">Patch-Level Radiographic Domain Scope</div>
        <div style="color:var(--text-secondary); margin-top:2px;">
          WeldSight-Q v1 currently supports patch-level radiographic inspection (full-radiograph inspection not yet validated).
          ${contractText !== "WeldSight-Q v1 currently supports patch-level radiographic inspection (full-radiograph inspection not yet validated)." ? ` <span class="mono">${esc(contractText)}</span>` : ""}
        </div>
      </div>
      <div class="mono" style="font-size:11.5px; color:var(--text-secondary); white-space:nowrap;">
        PNG/JPG/BMP/TIF &middot; ${minW}&times;${minH} to ${maxW}&times;${maxH} px &middot; &le;${maxMb} MB
      </div>
    </div>
  `;
}

export function LabScopeNotice({ configData = null, patchContract = "" }) {
  const ing = configData?.ingestion || {};
  const minW = ing.min_width ?? 64;
  const minH = ing.min_height ?? 64;
  const maxW = ing.max_width ?? 512;
  const maxH = ing.max_height ?? 512;
  const maxMb = ing.max_file_size_mb ?? 10;
  const contractText =
    patchContract ||
    ing.patch_contract ||
    "Patch-level radiographic inspection only; full-radiograph inspection has not been validated.";
  return `
    <details class="lab-scope-notice">
      <summary>
        <span class="scope-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24" fill="none"><path d="M4 5.5h16v13H4zM8 9h8M8 12h5M8 15h8" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>
        </span>
        <span class="scope-summary-copy">
          <strong>Patch-level radiographic scope</strong>
          <span>Research screening only · Not certified NDT</span>
        </span>
        <span class="scope-pills">
          <span class="scope-pill">PNG</span><span class="scope-pill">JPG</span><span class="scope-pill">BMP</span><span class="scope-pill">TIF</span>
          <span class="scope-pill mono">${minW}–${maxW} px</span><span class="scope-pill mono">≤${maxMb} MB</span>
        </span>
        <span class="scope-chevron" aria-hidden="true">⌄</span>
      </summary>
      <div class="scope-detail-grid">
        <p><strong>Domain:</strong> ${esc(contractText)} Supported patch dimensions are ${minW}×${minH} to ${maxW}×${maxH} pixels.</p>
        <p><strong>Screening notice:</strong> Automated <span class="mono">PREDICTION</span>, <span class="mono">POTENTIAL_DEFECT</span>, and <span class="mono">HUMAN_REVIEW</span> outputs are research indicators only—not certified NDT pass/fail or weld-acceptance decisions.</p>
      </div>
    </details>
  `;
}

export function SystemStatus({ modelsStatus }) {
  if (!modelsStatus) {
    return `<span class="system-status-pill is-warning"><span class="status-dot warn"></span><span>Connecting to backend</span></span>`;
  }
  const models = modelsStatus.models || [];
  const loaded = models.filter((m) => m.loaded).length;
  const cls = loaded === 3 ? "ok" : loaded > 0 ? "warn" : "err";
  const stateClass = loaded === 3 ? "is-ready" : loaded > 0 ? "is-warning" : "is-error";
  const label = loaded === 3 ? "3/3 Models Ready" : `${loaded}/3 Models Loaded`;
  return `<span class="system-status-pill ${stateClass}"><span class="status-dot ${cls}"></span><span>${esc(label)}</span></span>`;
}

export function MetricStrip({ items }) {
  return `
    <div class="metric-strip">
      ${items.map((it) => `
        <div class="metric-strip-item">
          <span class="metric-label">${esc(it.label)}</span>
          <span class="metric-value">${it.countValues
            ? it.countValues.map((part, index) => {
              const valid = part.value !== null && part.value !== undefined && Number.isFinite(Number(part.value));
              const digits = part.digits ?? 2;
              return `${index ? '<span class="metric-divider"> / </span>' : ""}${valid
                ? `<span data-count-up data-count-target="${Number(part.value)}" data-count-digits="${digits}">${Number(part.value).toFixed(digits)}</span>`
                : "<span>—</span>"}`;
            }).join("")
            : it.countUp !== undefined
              ? `<span data-count-up data-count-target="${Number(it.countUp) || 0}" data-count-digits="0">0</span>`
              : esc(it.value)}</span>
          ${it.meta ? `<span class="metric-meta">${esc(it.meta)}</span>` : ""}
        </div>
      `).join("")}
    </div>
  `;
}

export function animateMetricCounters(root) {
  root.querySelectorAll("[data-count-up]").forEach((el) => {
    const target = Number(el.dataset.countTarget);
    const digits = Number(el.dataset.countDigits) || 0;
    if (!Number.isFinite(target)) return;
    if (document.documentElement.classList.contains("reduced-motion") || window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
      el.textContent = target.toFixed(digits);
      return;
    }
    const start = performance.now();
    const duration = 720;
    const tick = (now) => {
      const progress = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - progress, 4);
      el.textContent = (target * eased).toFixed(digits);
      if (progress < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
}

export function DistributionBar({ items, colors }) {
  const total = items.reduce((sum, item) => sum + Math.max(0, Number(item.value) || 0), 0);
  return `
    <div class="distribution-track" role="img" aria-label="${esc(items.map((item) => `${item.label}: ${item.value}`).join(", "))}">
      ${items.map((item) => {
        const value = Math.max(0, Number(item.value) || 0);
        const width = total ? (value / total) * 100 : 0;
        return `<span class="distribution-segment ${esc(colors[item.key] || "unavailable")}" style="width:${width.toFixed(2)}%" title="${esc(item.label)}: ${value} (${total ? ((value / total) * 100).toFixed(1) : "0.0"}%)"></span>`;
      }).join("")}
    </div>
    <div class="distribution-legend">${items.map((item) => `
      <span class="distribution-legend-item" title="${esc(item.label)}: ${Math.max(0, Number(item.value) || 0)}">
        <i class="distribution-swatch ${esc(colors[item.key] || "unavailable")}"></i>${esc(item.label)} <b class="mono">${Math.max(0, Number(item.value) || 0)}</b>
      </span>
    `).join("")}</div>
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
    <div class="surface-card loading-state" aria-busy="true">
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

export function QGSEDecisionPanel({ qgse, reviewStatus }) {
  const category = qgse.decision_category || (qgse.requires_human_review ? "HUMAN REVIEW REQUIRED" : "ACCEPTED PREDICTION");
  const warnings = qgse.warnings || [];
  const explanation =
    qgse.decision_explanation ||
    (qgse.human_review_reasons?.length
      ? `Human review required because ${qgse.human_review_reasons.join("; ")}.`
      : `Automated prediction accepted for this research screening workflow (${qgse.displayed_class}, ${pct(qgse.combined_confidence, 1)} calibrated confidence).`);

  return `
    <div class="decision-banner ${esc(qgse.decision_state)}">
      <div class="card-header" style="margin-bottom:8px;">
        <div>
          <div class="metric-label">Quality-Gated Selective Ensemble Decision</div>
          <div style="display:flex; align-items:center; gap:10px; margin-top:4px; flex-wrap:wrap;">
            <span class="tag tag-${esc(qgse.decision_state)}" style="font-size:12.5px; padding:4px 10px;">${esc(category)} &middot; ${esc(qgse.decision_state)}</span>
            <span class="mono" style="font-size:16px; font-weight:600;">${esc(prettyClass(qgse.displayed_class))}</span>
            <span class="mono card-desc">${pct(qgse.combined_confidence, 1)} calibrated</span>
          </div>
        </div>
        <span class="tag tag-${esc(reviewStatus)}">Review: ${esc(reviewStatus)}</span>
      </div>

      <p class="decision-explanation">${esc(explanation)}</p>

      ${warnings.length
        ? `<div style="display:flex; gap:6px; flex-wrap:wrap; margin-top:10px;">${warnings.map((w) => `<span class="tag tag-POTENTIAL_DEFECT" style="font-size:11px;">${esc(w)}</span>`).join("")}</div>`
        : ""
      }

      ${qgse.human_review_reasons?.length
        ? `<div style="font-size:12.5px; margin-top:10px;"><strong>Escalation Signals:</strong><ul style="margin:4px 0 0; padding-left:18px;">${qgse.human_review_reasons.map((r) => `<li>${esc(r)}</li>`).join("")}</ul></div>`
        : ""
      }

      <div class="screening-disclaimer">${esc(qgse.screening_disclaimer)}</div>
    </div>
  `;
}

export function TwoStageScreeningPanel({ qgse, disagreement }) {
  const ts = qgse.two_stage;
  if (!ts) return "";
  const pDef = ts.stage_a_defect_probability ?? 0;
  const pNoDef = ts.stage_a_no_defect_probability ?? 0;
  const candidates = ts.candidate_classes || [];
  const meanProbs = disagreement?.mean_probabilities || {};

  return `
    <div class="surface-card">
      <div class="card-header" style="margin-bottom:10px;">
        <div>
          <h3 class="card-title">Two-Stage Screening &amp; Candidate Ambiguity</h3>
          <p class="card-desc">Stage A separates defect vs. no_defect before Stage B subtype localization</p>
        </div>
        <span class="tag ${ts.stage_a_screening === "defect_suspected" ? "tag-POTENTIAL_DEFECT" : "tag-PASSED"}">
          ${ts.stage_a_screening === "defect_suspected" ? "Stage A: Defect Suspected" : "Stage A: No Defect Likely"}
        </span>
      </div>

      <div class="two-stage-grid">
        <div class="stage-box">
          <div class="metric-label">Stage A &middot; Defect Screening</div>
          <div style="display:flex; justify-content:space-between; align-items:baseline; margin-top:4px;">
            <span style="font-size:12.5px; font-weight:600;">P(defect)</span>
            <span class="mono" style="font-size:15px; font-weight:600;">${pct(pDef, 1)}</span>
          </div>
          <div class="prob-track" style="margin:6px 0;">
            <div class="prob-fill primary" style="width:${(Math.min(1, Math.max(0, pDef)) * 100).toFixed(1)}%"></div>
          </div>
          <div class="card-desc mono" style="font-size:11.5px;">
            P(no_defect) = ${pct(pNoDef, 1)}
          </div>
        </div>

        <div class="stage-box">
          <div class="metric-label">Stage B &middot; Subtype &amp; Candidate Set</div>
          <div style="display:flex; justify-content:space-between; align-items:baseline; margin-top:4px;">
            <span style="font-size:12.5px; font-weight:600;">Top Defect Subtype</span>
            <span class="mono" style="font-size:13px; font-weight:600;">${esc(prettyClass(ts.stage_b_top_subtype))} (${pct(ts.stage_b_subtype_confidence, 1)})</span>
          </div>
          <div class="candidate-chips">
            ${candidates.map((c) => `
              <span class="candidate-chip">${esc(prettyClass(c))}${meanProbs[c] !== undefined ? ` (${pct(meanProbs[c], 0)})` : ""}</span>
            `).join("")}
          </div>
          <div class="card-desc" style="margin-top:6px; font-size:11.5px;">
            ${ts.is_ambiguous_candidate_set
              ? `<strong>Ambiguous Candidate Set:</strong> ${esc(ts.ambiguity_summary || candidates.map(prettyClass).join(" / "))}`
              : "Single clear top candidate (no subtype ambiguity triggered)."}
          </div>
        </div>
      </div>
    </div>
  `;
}

export function GateMatrixPanel({ qgse, quality, disagreement, stability, domainShift, segmentation, calibration }) {
  const g = qgse.gate_statuses || {};
  const hasExplicit = Object.keys(g).length > 0;
  const fallback = {
    quality: quality.quality_label in { Good: 1, Acceptable: 1 } ? "PASSED" : "FAILED",
    calibration: calibration?.applied ? "PASSED" : "NOT EVALUATED",
    confidence: qgse.human_review_reasons?.some((r) => r.toLowerCase().includes("confidence") || r.toLowerCase().includes("margin") || r.toLowerCase().includes("entropy")) ? "FAILED" : "PASSED",
    agreement: disagreement.models_agree ? "PASSED" : "FAILED",
    stability: !stability || !stability.available ? "NOT EVALUATED" : stability.is_stable ? "PASSED" : "FAILED",
    domain_shift: !domainShift || !domainShift.available ? "UNAVAILABLE" : domainShift.is_high_shift ? "FAILED" : "PASSED",
    segmentation: !segmentation || !segmentation.available ? "UNAVAILABLE" : qgse.segmentation_consistency === "conflicting" ? "NOT EVALUATED" : "PASSED",
  };
  const gates = hasExplicit ? g : fallback;
  const perClassDeltas = Object.entries(stability?.per_class_prob_deltas || {})
    .map(([cls, delta]) => `${prettyClass(cls)}: mean=${fmtNum(delta?.mean_delta, 4)}, max_abs=${fmtNum(delta?.max_abs_delta, 4)}`)
    .join("; ");

  const rows = [
    {
      name: "1. Image Quality (Q)",
      status: gates.quality || "UNAVAILABLE",
      detail: `${quality.quality_label} | score=${fmtNum(quality.quality_score, 3)} | ${quality.width}x${quality.height}`,
    },
    {
      name: "2. Probability Calibration",
      status: gates.calibration || "UNAVAILABLE",
      detail: `T_rn=${fmtNum(calibration?.resnet18_temperature, 3)}, T_eff=${fmtNum(calibration?.efficientnetb0_temperature, 3)}${calibration?.ensemble_calibration_applied ? ` | Ens T=${fmtNum(calibration?.ensemble_temperature, 3)}` : " | Mean Prob"}`,
    },
    {
      name: "3. Confidence & Margin",
      status: gates.confidence || "UNAVAILABLE",
      detail: `conf=${pct(disagreement.max_mean_confidence, 1)} | margin=${fmtNum(disagreement.probability_margin, 3)} | H=${fmtNum(disagreement.mean_predictive_entropy, 3)}`,
      evidence: `ResNet18 z-score=${fmtNum(domainShift?.resnet18_z_score, 3)} | EfficientNetB0 z-score=${fmtNum(domainShift?.efficientnetb0_z_score, 3)}`,
    },
    {
      name: "4. Dual-Model Agreement",
      status: gates.agreement || "UNAVAILABLE",
      detail: `${disagreement.models_agree ? "Agree" : "Disagree"} | JSD=${fmtNum(disagreement.jensen_shannon_divergence, 4)}`,
    },
    {
      name: "5. Perturbation Stability",
      status: gates.stability || "NOT EVALUATED",
      detail: stability?.available
        ? `${stability.stability_label} | flip=${pct(stability.label_flip_rate, 0)} (${stability.label_flip_count}/${stability.num_perturbations}) | JSD=${fmtNum(stability.mean_jsd_from_original, 4)}`
        : "Perturbation check skipped or unavailable",
      evidence: stability?.available
        ? `${stability.instability_reason || "No instability explanation reported."}${stability.perturbations?.length ? ` Flip details: ${stability.perturbations.filter((p) => p.flipped).map((p) => `${p.perturbation} (${p.consensus_class || "class changed"})`).join(", ") || "no label flips"}.` : ""} Per-class probability deltas: ${perClassDeltas || "unavailable"}.`
        : "No perturbation details available.",
    },
    {
      name: "6. Patch Domain-Shift Risk",
      status: gates.domain_shift || "UNAVAILABLE",
      detail: domainShift?.available
        ? `${domainShift.risk_level} risk | score=${fmtNum(domainShift.shift_score, 3)} (warn ${fmtNum(domainShift.warn_threshold, 2)} / high ${fmtNum(domainShift.high_threshold, 2)})`
        : domainShift?.reason || "Training reference stats unavailable",
    },
    {
      name: "7. U-Net Visual Pseudo-Mask",
      status: gates.segmentation || "UNAVAILABLE",
      detail: segmentation?.available
        ? `${qgse.segmentation_consistency} | area=${pct(segmentation.foreground_area_fraction, 1)} | peak=${fmtNum(segmentation.peak_probability, 2)} (supporting weakly supervised visual evidence; non-gating)`
        : "Weakly supervised U-Net visual mask unavailable or skipped",
      evidence: `Hard-gate configuration: ${qgse.segmentation_hard_gate_enabled ? "enabled" : "disabled"}. U-Net output is weakly supervised supporting visual evidence, not expert ground truth.`,
    },
  ];

  return `
    <div class="surface-card">
      <div class="card-header" style="margin-bottom:10px;">
        <div>
          <h3 class="card-title">4-State Reliability Gate Matrix</h3>
          <p class="card-desc">Explicit separation of PASSED, FAILED, NOT EVALUATED, and UNAVAILABLE</p>
        </div>
      </div>
      <div class="gate-matrix-grid">
        ${rows.map((row) => `
          <details class="gate-item">
            <summary class="gate-item-summary">
              <span class="gate-item-top">
                <span class="gate-item-name">${esc(row.name)}</span>
                <span class="tag ${gateTagClass(row.status)}">${esc(row.status)}</span>
              </span>
              <span class="gate-evidence-toggle">Inspect gate evidence</span>
            </summary>
            <div class="gate-item-detail">${esc(row.detail)}</div>
            ${row.evidence ? `<div class="gate-evidence-detail">${esc(row.evidence)}</div>` : ""}
          </details>
        `).join("")}
      </div>
    </div>
  `;
}

export function DomainShiftPanel({ domainShift }) {
  if (!domainShift || !domainShift.available) {
    return `
      <div class="surface-card">
        <div class="card-header" style="margin-bottom:6px;">
          <div>
            <h3 class="card-title">Patch-Level Domain-Shift Indicator</h3>
            <p class="card-desc">Embedding distance relative to RIAWELC-RS training-only features</p>
          </div>
          <span class="tag tag-UNAVAILABLE">UNAVAILABLE</span>
        </div>
        <div class="card-desc">${esc(domainShift?.reason || "Training reference embedding statistics were not loaded.")}</div>
      </div>
    `;
  }

  const level = domainShift.risk_level || "unavailable";
  const tagCls = level === "low" ? "tag-PASSED" : level === "moderate" ? "tag-POTENTIAL_DEFECT" : level === "high" ? "tag-FAILED" : "tag-UNAVAILABLE";

  return `
    <div class="surface-card">
      <div class="card-header" style="margin-bottom:10px;">
        <div>
          <h3 class="card-title">Patch-Level Domain-Shift Indicator</h3>
          <p class="card-desc">${esc(domainShift.scope_note || "Patch-level embedding distance vs. RIAWELC-RS training features; does not identify radiograph ID.")}</p>
        </div>
        <span class="tag ${tagCls}">${esc(level.toUpperCase())} SHIFT (${fmtNum(domainShift.shift_score, 3)})</span>
      </div>
      <div class="q-metrics-grid" style="grid-template-columns:repeat(4, minmax(0, 1fr)); margin-bottom:8px;">
        <div class="q-metric-box"><div class="q-metric-name">Combined Z</div><div class="q-metric-val">${fmtNum(domainShift.shift_score, 3)}</div></div>
        <div class="q-metric-box"><div class="q-metric-name">ResNet18 Dist / Z</div><div class="q-metric-val">${fmtNum(domainShift.resnet18_distance, 2)} / ${fmtNum(domainShift.resnet18_z_score, 2)}</div></div>
        <div class="q-metric-box"><div class="q-metric-name">EffNetB0 Dist / Z</div><div class="q-metric-val">${fmtNum(domainShift.efficientnetb0_distance, 2)} / ${fmtNum(domainShift.efficientnetb0_z_score, 2)}</div></div>
        <div class="q-metric-box"><div class="q-metric-name">Thresholds (W / H)</div><div class="q-metric-val">${fmtNum(domainShift.warn_threshold, 2)} / ${fmtNum(domainShift.high_threshold, 2)}</div></div>
      </div>
      <div class="card-desc">
        ${esc(domainShift.reason)}
        ${domainShift.resnet18_cosine_distance !== null && domainShift.resnet18_cosine_distance !== undefined
          ? `<br/><span class="mono">Nearest class cosine dist: ResNet18=${fmtNum(domainShift.resnet18_cosine_distance, 4)} | EffNetB0=${fmtNum(domainShift.efficientnetb0_cosine_distance, 4)}</span>`
          : ""}
      </div>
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
          <h3 class="card-title">Model Disagreement &amp; U-Net Visual Pseudo-Mask</h3>
          <p class="card-desc">Classifier uncertainty metrics + weakly supervised U-Net supporting visual evidence (non-gating).</p>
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

export function PredictionStabilityPanel({ stability }) {
  if (!stability || !stability.available) {
    const label = stability?.stability_label === "not_evaluated" ? "NOT EVALUATED" : "UNAVAILABLE";
    return `
      <div class="surface-card">
        <div class="card-header" style="margin-bottom:6px;">
          <div>
            <h3 class="card-title">Prediction Stability (Perturbation Test)</h3>
            <p class="card-desc">Distinct from original image quality Q</p>
          </div>
          <span class="tag ${gateTagClass(label)}">${label}</span>
        </div>
        <div class="card-desc">${esc(stability?.note || "Perturbation stability check was disabled or unavailable for this inspection.")}</div>
      </div>
    `;
  }
  const tagCls = stability.stability_label === "stable" ? "tag-ok" : stability.stability_label === "moderate" ? "tag-POTENTIAL_DEFECT" : "tag-HUMAN_REVIEW";
  const deltas = stability.per_class_prob_deltas || {};
  return `
    <div class="surface-card">
      <div class="card-header" style="margin-bottom:10px;">
        <div>
          <h3 class="card-title">Prediction Stability Under Mild Perturbations</h3>
          <p class="card-desc">Original consensus: <span class="mono">${esc(stability.original_class || "—")}</span> (RN=${esc(stability.original_resnet18_class || "—")}, Eff=${esc(stability.original_efficientnetb0_class || "—")})</p>
        </div>
        <span class="tag ${tagCls}">${esc(stability.stability_label)} (score ${fmtNum(stability.stability_score, 2)})</span>
      </div>
      <div class="q-metrics-grid" style="grid-template-columns:repeat(4, minmax(0, 1fr)); margin-bottom:10px;">
        <div class="q-metric-box"><div class="q-metric-name">Flip Rate</div><div class="q-metric-val">${pct(stability.label_flip_rate, 0)} (${stability.label_flip_count}/${stability.num_perturbations})</div></div>
        <div class="q-metric-box"><div class="q-metric-name">Mean / Max JSD</div><div class="q-metric-val">${fmtNum(stability.mean_jsd_from_original, 4)} / ${fmtNum(stability.max_jsd_from_original, 4)}</div></div>
        <div class="q-metric-box"><div class="q-metric-name">Mean Prob Var</div><div class="q-metric-val">${pct(stability.mean_prob_variation, 1)}</div></div>
        <div class="q-metric-box"><div class="q-metric-name">Max Prob Var</div><div class="q-metric-val">${pct(stability.max_prob_variation, 1)}</div></div>
      </div>
      ${stability.instability_reason ? `<div class="card-desc" style="margin-bottom:10px;">${esc(stability.instability_reason)}</div>` : ""}
      ${stability.perturbations?.length ? `
        <div class="table-wrap">
          <table class="compact-table">
            <thead><tr><th>Perturbation</th><th>ResNet18</th><th>EffNetB0</th><th>Consensus</th><th>JSD Shift</th><th>Prob Var</th><th>Flip</th></tr></thead>
            <tbody>
              ${stability.perturbations.map((p) => `
                <tr>
                  <td class="mono" style="font-size:11.5px;">${esc(p.perturbation)}</td>
                  <td class="mono" style="font-size:11.5px;">${esc((p.resnet18_class || "").replace("lack_of_penetration", "lack_pen"))}</td>
                  <td class="mono" style="font-size:11.5px;">${esc((p.efficientnetb0_class || "").replace("lack_of_penetration", "lack_pen"))}</td>
                  <td class="mono" style="font-size:11.5px;">${esc((p.consensus_class || "").replace("lack_of_penetration", "lack_pen"))}</td>
                  <td class="mono" style="font-size:11.5px;">${fmtNum(p.jsd_from_original, 4)}</td>
                  <td class="mono" style="font-size:11.5px;">${p.prob_variation !== undefined ? pct(p.prob_variation, 1) : "—"}</td>
                  <td><span class="tag ${p.flipped ? "tag-HUMAN_REVIEW" : "tag-ok"}">${p.flipped ? "FLIP" : "HOLD"}</span></td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        </div>
      ` : ""}
      ${Object.keys(deltas).length ? `
        <details style="margin-top:8px; font-size:12px; color:var(--text-secondary);">
          <summary style="cursor:pointer; font-weight:500;">Per-Class Probability Deltas</summary>
          <div class="mono" style="margin-top:6px;">
            ${CANONICAL_CLASSES.map((c) => {
              const d = deltas[c];
              if (!d) return "";
              return `${c}: mean_delta=${d.mean_delta >= 0 ? "+" : ""}${fmtNum(d.mean_delta, 4)}, max_abs=${fmtNum(d.max_abs_delta, 4)}`;
            }).filter(Boolean).join("<br/>")}
          </div>
        </details>
      ` : ""}
    </div>
  `;
}

export function ReviewPanel({ inspection }) {
  const qgse = inspection.qgse_decision;
  const rn = inspection.models?.resnet18;
  const eff = inspection.models?.efficientnetb0;
  const decisionChoices = [
    "Confirmed AI Screening",
    "Defect Confirmed (Crack)",
    "Defect Confirmed (Lack of Penetration)",
    "Defect Confirmed (Porosity)",
    "Cleared — No Defect",
    "Re-shoot / Poor Radiograph",
    "Escalated to Level III NDT",
  ];
  const currentDecision = inspection.reviewer_decision || "";

  return `
    <div class="surface-card">
      <div class="card-header" style="margin-bottom:10px;">
        <div>
          <h3 class="card-title">Human-Review Audit Trail &amp; Export</h3>
          <p class="card-desc">Persist reviewer decision without altering original AI prediction</p>
        </div>
        <div style="display:flex; gap:6px; flex-wrap:wrap;">
          <a class="btn btn-sm" href="/api/inspection/${encodeURIComponent(inspection.inspection_id)}/report?format=json" download="${esc(inspection.inspection_id)}.json">JSON</a>
          <a class="btn btn-sm" href="/api/inspection/${encodeURIComponent(inspection.inspection_id)}/report?format=markdown" download="${esc(inspection.inspection_id)}.md">Markdown</a>
          <a class="btn btn-sm btn-graphite" href="/api/inspection/${encodeURIComponent(inspection.inspection_id)}/report?format=html" target="_blank">Printable HTML</a>
        </div>
      </div>

      <div class="ai-verdict-box" style="margin-bottom:12px;">
        <div class="metric-label" style="margin-bottom:4px;">Immutable Original AI Verdict</div>
        <div class="mono" style="font-size:12px;">
          State: <strong>${esc(qgse.decision_state)}</strong> | Class: <strong>${esc(qgse.displayed_class)}</strong> (${pct(qgse.combined_confidence, 1)}) |
          RN: ${esc(rn?.predicted_class)} (${pct(rn?.confidence, 0)}) | Eff: ${esc(eff?.predicted_class)} (${pct(eff?.confidence, 0)})<br/>
          Captured: ${esc(inspection.timestamp_utc)}
        </div>
        ${inspection.reviewed_at_utc ? `
          <div class="mono" style="font-size:12px; margin-top:6px; padding-top:6px; border-top:1px solid var(--border); color:var(--text-secondary);">
            <strong>Latest Review:</strong> <span class="tag tag-${esc(inspection.human_review_status)}">${esc(inspection.human_review_status)}</span>
            ${inspection.reviewer_name ? ` by ${esc(inspection.reviewer_name)}` : ""}
            ${inspection.reviewer_decision ? ` &middot; ${esc(inspection.reviewer_decision)}` : ""}
            &middot; ${esc(inspection.reviewed_at_utc)}
          </div>
        ` : ""}
      </div>

      <div style="display:flex; flex-direction:column; gap:10px;">
        <div class="form-grid-2">
          <label class="field-label">
            <span>Reviewer Name</span>
            <input type="text" id="reviewerNameInput" maxlength="120" placeholder="e.g. A. Sharma (NDT Level II)" value="${esc(inspection.reviewer_name || "")}" />
          </label>
          <label class="field-label">
            <span>Reviewer Decision / Override</span>
            <select id="reviewerDecisionInput">
              <option value="">Select reviewer decision...</option>
              ${decisionChoices.map((opt) => `<option value="${esc(opt)}" ${currentDecision === opt ? "selected" : ""}>${esc(opt)}</option>`).join("")}
              ${currentDecision && !decisionChoices.includes(currentDecision) ? `<option value="${esc(currentDecision)}" selected>${esc(currentDecision)}</option>` : ""}
            </select>
          </label>
        </div>

        <label class="field-label">
          <span>Reviewer Notes</span>
          <textarea id="reviewerNotesInput" rows="2" placeholder="Enter NDT reviewer notes, defect observations, or re-shoot instructions...">${esc(inspection.reviewer_notes || "")}</textarea>
        </label>

        <div style="display:flex; gap:8px; flex-wrap:wrap;">
          <button class="btn btn-primary btn-sm" data-review-action="approved" type="button">Approve Screening</button>
          <button class="btn btn-sm" data-review-action="escalated" type="button">Escalate for Manual NDT</button>
          <button class="btn btn-sm" data-review-action="rejected" type="button">Reject / Override</button>
        </div>
      </div>
    </div>
  `;
}

export function AuditTimeline({ inspection }) {
  const seg = inspection.segmentation || {};
  const ds = inspection.domain_shift || {};
  const qgse = inspection.qgse_decision;
  const reviewMeta = inspection.reviewed_at_utc
    ? `Reviewed at ${inspection.reviewed_at_utc}${inspection.reviewer_name ? ` by ${inspection.reviewer_name}` : ""}${inspection.reviewer_decision ? ` (${inspection.reviewer_decision})` : ""}`
    : "Awaiting or completed automated screening";

  const steps = [
    {
      title: "1. Radiograph Patch Ingested & Preserved",
      meta: `${inspection.timestamp_utc} | ${inspection.image_metadata.width}x${inspection.image_metadata.height} | sha256:${inspection.image_metadata.sha256.slice(0, 12)}`,
    },
    {
      title: `2. Image Quality Assessed: ${inspection.quality.quality_label}`,
      meta: `Q=${JSON.stringify(inspection.quality.quality_vector)}`,
    },
    {
      title: `3. Sequential 3-Model Inference (${inspection.total_pipeline_ms} ms)`,
      meta: `ResNet18=${inspection.models.resnet18.predicted_class} | EffNetB0=${inspection.models.efficientnetb0.predicted_class} | UNet=${seg.available ? "visual pseudo-mask" : "unavailable"}`,
    },
    {
      title: `4. QGSE Routing: ${qgse.decision_state}`,
      meta: `Calibrated=${inspection.calibration.applied} | JSD=${fmtNum(inspection.disagreement.jensen_shannon_divergence, 4)} | DomainShift=${ds.available ? `${ds.risk_level} (${fmtNum(ds.shift_score, 2)})` : "unavailable"}`,
    },
    {
      title: `5. Human Review Status: ${inspection.human_review_status}`,
      meta: reviewMeta,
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
      message: "Upload radiographic weld patches on the Inspection Workbench or adjust your search filters.",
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
            <th>Shift</th>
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
              <td class="mono" style="font-size:11.5px;">${esc(r.domain_shift_level || "—")}</td>
              <td><span class="tag tag-${esc(r.decision_state)}">${esc(r.decision_state)}</span></td>
              <td>
                <span class="tag tag-${esc(r.human_review_status)}">${esc(r.human_review_status)}</span>
                ${r.reviewer_name ? `<div style="font-size:11px; color:var(--text-muted);">${esc(r.reviewer_name)}</div>` : ""}
              </td>
              <td class="mono" style="white-space:nowrap; font-size:12px;">${esc((r.timestamp_utc || "").replace("T", " ").slice(0, 16))}</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    </div>
  `;
}
