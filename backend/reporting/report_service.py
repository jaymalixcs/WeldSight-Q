"""InspectionReportService: Saves visual artifacts and builds structured/exportable reports."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image

from backend.adapters.resnet18_adapter import ClassifierOutput
from backend.adapters.unet_adapter import SegmentationOutput
from backend.calibration.manager import CalibrationManager
from backend.decision_engine.disagreement import DisagreementMetrics
from backend.decision_engine.domain_shift import DomainShiftResult
from backend.decision_engine.qgse import QGSEDecision
from backend.decision_engine.stability import StabilityResult
from backend.explainability.gradcam import GradCAMResult, render_segmentation_visuals
from backend.preprocessing.pipelines import (
    PATCH_CONTRACT_NOTICE,
    IngestedRadiograph,
    validate_inspection_id,
)
from backend.quality.analyzer import ImageQualityResult


class InspectionReportService:
    """Persists original + derived visual artifacts and generates JSON/HTML/Markdown reports."""

    def __init__(self, artifacts_root: Path | str):
        self.artifacts_root = Path(artifacts_root).resolve()
        self.artifacts_root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _save_rgb(arr_rgb: np.ndarray, path: Path) -> None:
        Image.fromarray(arr_rgb).save(path, format="PNG")

    def _safe_inspection_dir(self, inspection_id: str) -> Path:
        safe_id = validate_inspection_id(inspection_id)
        out_dir = (self.artifacts_root / safe_id).resolve()
        if not out_dir.is_relative_to(self.artifacts_root):
            raise ValueError("Resolved artifact path escapes configured artifacts directory.")
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def save_visual_artifacts(
        self,
        radiograph: IngestedRadiograph,
        gradcam_resnet: GradCAMResult | None,
        gradcam_effnet: GradCAMResult | None,
        segmentation: SegmentationOutput | None,
    ) -> Dict[str, str]:
        """Save original image (preserved) and all visual overlays; return URL paths."""
        insp_id = validate_inspection_id(radiograph.inspection_id)
        out_dir = self._safe_inspection_dir(insp_id)

        # Preserve original radiograph cleanly (and ensure 8-bit preview PNG renders accurately)
        orig_path = out_dir / "original.png"
        if radiograph.source_bit_depth > 8:
            Image.fromarray(radiograph.grayscale_uint8, mode="L").save(orig_path, format="PNG")
        else:
            radiograph.original_pil.save(orig_path, format="PNG")
        urls: Dict[str, str] = {
            "original": f"/artifacts/{insp_id}/original.png",
        }

        if gradcam_resnet is not None:
            self._save_rgb(gradcam_resnet.heatmap_rgb, out_dir / "gradcam_resnet18_heatmap.png")
            self._save_rgb(gradcam_resnet.overlay_rgb, out_dir / "gradcam_resnet18_overlay.png")
            urls["gradcam_resnet18_heatmap"] = f"/artifacts/{insp_id}/gradcam_resnet18_heatmap.png"
            urls["gradcam_resnet18_overlay"] = f"/artifacts/{insp_id}/gradcam_resnet18_overlay.png"

        if gradcam_effnet is not None:
            self._save_rgb(gradcam_effnet.heatmap_rgb, out_dir / "gradcam_effnet_heatmap.png")
            self._save_rgb(gradcam_effnet.overlay_rgb, out_dir / "gradcam_effnet_overlay.png")
            urls["gradcam_effnet_heatmap"] = f"/artifacts/{insp_id}/gradcam_effnet_heatmap.png"
            urls["gradcam_effnet_overlay"] = f"/artifacts/{insp_id}/gradcam_effnet_overlay.png"

        if (
            segmentation is not None
            and segmentation.available
            and segmentation.prob_map is not None
            and segmentation.binary_mask is not None
        ):
            vis = render_segmentation_visuals(
                radiograph.grayscale_uint8,
                segmentation.prob_map,
                segmentation.binary_mask,
            )
            self._save_rgb(vis["prob_map_rgb"], out_dir / "unet_prob_map.png")
            self._save_rgb(vis["binary_mask_rgb"], out_dir / "unet_mask.png")
            self._save_rgb(vis["overlay_rgb"], out_dir / "unet_overlay.png")
            urls["unet_prob_map"] = f"/artifacts/{insp_id}/unet_prob_map.png"
            urls["unet_mask"] = f"/artifacts/{insp_id}/unet_mask.png"
            urls["unet_overlay"] = f"/artifacts/{insp_id}/unet_overlay.png"

        return urls

    def build_report(
        self,
        radiograph: IngestedRadiograph,
        quality: ImageQualityResult,
        resnet_raw: ClassifierOutput,
        resnet_cal_probs: Dict[str, float],
        effnet_raw: ClassifierOutput,
        effnet_cal_probs: Dict[str, float],
        calibration: CalibrationManager,
        disagreement: DisagreementMetrics,
        segmentation: SegmentationOutput | None,
        gradcam_resnet: GradCAMResult | None,
        gradcam_effnet: GradCAMResult | None,
        qgse_decision: QGSEDecision,
        artifacts: Dict[str, str],
        total_pipeline_ms: float,
        stability: StabilityResult | None = None,
        domain_shift: DomainShiftResult | None = None,
    ) -> Dict[str, Any]:
        """Assemble the full structured inspection report payload."""
        rn_cal_class = max(resnet_cal_probs, key=resnet_cal_probs.get)
        eff_cal_class = max(effnet_cal_probs, key=effnet_cal_probs.get)

        return {
            "inspection_id": radiograph.inspection_id,
            "timestamp_utc": radiograph.timestamp_utc,
            "total_pipeline_ms": round(total_pipeline_ms, 2),
            "patch_contract": PATCH_CONTRACT_NOTICE,
            "image_metadata": {
                "filename": radiograph.filename,
                "sha256": radiograph.sha256,
                "file_size_bytes": radiograph.file_size_bytes,
                "width": radiograph.width,
                "height": radiograph.height,
                "original_mode": radiograph.original_mode,
                "channels": radiograph.channels,
                "source_bit_depth": radiograph.source_bit_depth,
                "normalization_applied": radiograph.normalization_applied,
            },
            "model_versions": {
                "resnet18": resnet_raw.model_version,
                "efficientnetb0": effnet_raw.model_version,
                "unet": segmentation.model_version if segmentation else "unavailable",
            },
            "quality": quality.to_dict(),
            "calibration": calibration.to_dict(),
            "models": {
                "resnet18": {
                    **resnet_raw.to_dict(),
                    "raw_probabilities": resnet_raw.probabilities,
                    "calibrated_probabilities": resnet_cal_probs,
                    "probabilities": resnet_cal_probs,
                    "predicted_class": rn_cal_class,
                    "confidence": float(resnet_cal_probs[rn_cal_class]),
                },
                "efficientnetb0": {
                    **effnet_raw.to_dict(),
                    "raw_probabilities": effnet_raw.probabilities,
                    "calibrated_probabilities": effnet_cal_probs,
                    "probabilities": effnet_cal_probs,
                    "predicted_class": eff_cal_class,
                    "confidence": float(effnet_cal_probs[eff_cal_class]),
                },
            },
            "disagreement": disagreement.to_dict(),
            "stability": (
                stability.to_dict()
                if stability is not None
                else {"available": False, "stability_label": "not_evaluated"}
            ),
            "domain_shift": (
                domain_shift.to_dict()
                if domain_shift is not None
                else {"available": False, "status": "unavailable", "risk_level": "unavailable"}
            ),
            "segmentation": (
                segmentation.to_summary_dict()
                if segmentation is not None
                else {"available": False}
            ),
            "explainability": {
                "resnet18": {
                    "target_class": gradcam_resnet.target_class,
                    "peak_region_bbox": gradcam_resnet.peak_region_bbox,
                    "note": gradcam_resnet.explanation_note,
                }
                if gradcam_resnet
                else None,
                "efficientnetb0": {
                    "target_class": gradcam_effnet.target_class,
                    "peak_region_bbox": gradcam_effnet.peak_region_bbox,
                    "note": gradcam_effnet.explanation_note,
                }
                if gradcam_effnet
                else None,
            },
            "qgse_decision": qgse_decision.to_dict(),
            "artifacts": artifacts,
            "human_review_status": "pending" if qgse_decision.requires_human_review else "auto_screened",
            "reviewer_name": "",
            "reviewer_decision": "",
            "reviewer_notes": "",
            "reviewed_at_utc": None,
        }

    @staticmethod
    def render_markdown(report: Dict[str, Any]) -> str:
        """Render an inspection record as a portable Markdown report."""
        q = report["quality"]
        rn = report["models"]["resnet18"]
        eff = report["models"]["efficientnetb0"]
        dis = report["disagreement"]
        seg = report["segmentation"]
        stab = report.get("stability") or {}
        ds = report.get("domain_shift") or {}
        dec = report["qgse_decision"]
        meta = report["image_metadata"]
        two_stage = dec.get("two_stage") or {}
        gates = dec.get("gate_statuses") or {}

        reasons = "\n".join(f"- {r}" for r in dec["human_review_reasons"]) or "- None"
        warnings_md = "\n".join(f"- {w}" for w in dec.get("warnings", [])) or "- None"
        flags = "\n".join(f"- {f}" for f in q["flags"]) or "- No quality flags"
        gates_md = "\n".join(f"- **{k}:** `{v}`" for k, v in gates.items()) or "- N/A"

        stab_section = (
            f"- **Stability Label:** `{stab.get('stability_label', 'N/A')}` (score `{stab.get('stability_score', 0.0):.3f}`)\n"
            f"- **Label Flip Rate:** `{stab.get('label_flip_rate', 0.0):.2%}` ({stab.get('label_flip_count', 0)}/{stab.get('num_perturbations', 0)}) | "
            f"**Mean Perturbation JSD:** `{stab.get('mean_jsd_from_original', 0.0):.4f}` | "
            f"**Mean Prob Variation:** `{stab.get('mean_prob_variation', 0.0):.2%}`\n"
            f"- **Reason:** {stab.get('instability_reason', '')}"
            if stab.get("available")
            else "- Not evaluated or unavailable for this inspection."
        )

        ds_section = (
            f"- **Risk Level:** `{ds.get('risk_level', 'unavailable')}` | **Shift Score:** `{ds.get('shift_score')}`\n"
            f"- **Note:** {ds.get('reason', '')} ({ds.get('scope_note', '')})"
            if ds.get("available")
            else f"- **Status:** `unavailable` — {ds.get('reason', 'Domain-shift reference stats unavailable.')}"
        )

        return f"""# WeldSight-Q Radiographic Screening Report

- **Inspection ID:** `{report['inspection_id']}`
- **Timestamp (UTC):** `{report['timestamp_utc']}`
- **Scope:** {report.get('patch_contract', PATCH_CONTRACT_NOTICE)}
- **Source File:** `{meta['filename']}` ({meta['width']}x{meta['height']}, mode `{meta['original_mode']}`, SHA-256 `{meta['sha256'][:16]}...`)
- **Human Review Status:** `{report.get('human_review_status', 'pending')}` | **Reviewer:** `{report.get('reviewer_name') or '—'}` | **Reviewer Decision:** `{report.get('reviewer_decision') or '—'}`

## 1. Quality-Gated Selective Ensemble (QGSE) Decision
- **Selective Category:** **{dec.get('decision_category', 'HUMAN REVIEW REQUIRED')}**
- **Decision State:** **{dec['decision_state']}**
- **Displayed Class:** `{dec['displayed_class']}`
- **Combined Calibrated Confidence:** `{dec['combined_confidence']:.2%}`
- **Decision Explanation:** {dec.get('decision_explanation', '')}
- **Two-Stage Screening:** Stage A `P(defect)={two_stage.get('stage_a_defect_probability', 0.0):.2%}` (`{two_stage.get('stage_a_screening', 'N/A')}`) | Stage B top subtype `{two_stage.get('stage_b_top_subtype', 'N/A')}` | Candidates: `{', '.join(two_stage.get('candidate_classes', []))}`
- **Requires Human Review:** `{dec['requires_human_review']}`
- **Segmentation Consistency:** `{dec['segmentation_consistency']}` — {dec['segmentation_notes']}

### Gate Matrix (4-State)
{gates_md}

### Warnings
{warnings_md}

### Review / Routing Reasons
{reasons}

## 2. Image Quality Assessment (Non-Neural)
- **Quality Tier:** **{q['quality_label']}** (composite score `{q['quality_score']:.3f}`)
- **Quality Vector `Q = [blur, contrast, noise, brightness, resolution]`:** `{q['quality_vector']}`
- **Exposure:** `{q['exposure_status']}` | **Clipping:** `{q['total_clipping_fraction']:.2%}`
### Flags
{flags}

## 3. Dual-Model Classification & Disagreement
| Model | Version | Predicted Class | Calibrated Confidence | Inference Time |
|---|---|---|---:|---:|
| ResNet18 (PyTorch) | `{rn['model_version']}` | `{rn['predicted_class']}` | `{rn['confidence']:.2%}` | `{rn['inference_time_ms']:.1f} ms` |
| EfficientNetB0 (TF/Keras) | `{eff['model_version']}` | `{eff['predicted_class']}` | `{eff['confidence']:.2%}` | `{eff['inference_time_ms']:.1f} ms` |

- **Models Agree:** `{dis['models_agree']}` (`{dis['disagreement_level']}` disagreement)
- **Jensen-Shannon Divergence:** `{dis['jensen_shannon_divergence']:.4f}`
- **Mean Predictive Entropy:** `{dis['mean_predictive_entropy']:.4f}`
- **Probability Margin:** `{dis['probability_margin']:.4f}`

## 4. Perturbation Prediction Stability
{stab_section}

## 5. Patch-Level Domain-Shift Indicator
{ds_section}

## 6. Weakly Supervised U-Net Localization (Supporting Evidence Only)
- **Available:** `{seg.get('available')}`
- **Foreground Area Fraction (p >= {seg.get('mask_threshold', 0.5)}):** `{seg.get('foreground_area_fraction', 0.0):.2%}`
- **Peak Probability:** `{seg.get('peak_probability', 0.0):.3f}` | **Connected Components:** `{seg.get('connected_components', 0)}`

> **Screening Disclaimer:** {dec['screening_disclaimer']}
"""

    @staticmethod
    def render_html(report: Dict[str, Any]) -> str:
        """Render a self-contained printable HTML inspection report."""
        md_escaped = html.escape(InspectionReportService.render_markdown(report))
        dec = report["qgse_decision"]
        q = report["quality"]
        rn = report["models"]["resnet18"]
        eff = report["models"]["efficientnetb0"]
        dis = report["disagreement"]
        seg = report["segmentation"]
        stab = report.get("stability") or {}
        ds = report.get("domain_shift") or {}
        meta = report["image_metadata"]
        gates = dec.get("gate_statuses") or {}
        reasons_html = "".join(f"<li>{html.escape(r)}</li>" for r in dec["human_review_reasons"]) or "<li>No automated review flags triggered.</li>"
        warnings_str = ", ".join(dec.get("warnings", [])) or "None"
        gates_rows = "".join(
            f"<tr><td>{html.escape(k)}</td><td><strong>{html.escape(str(v))}</strong></td></tr>"
            for k, v in gates.items()
        )
        stab_html = (
            f"<strong>Status:</strong> {html.escape(str(stab.get('stability_label', 'N/A')))} "
            f"(score {stab.get('stability_score', 0.0):.3f}) | "
            f"<strong>Flip Rate:</strong> {stab.get('label_flip_rate', 0.0):.1%} | "
            f"<strong>Mean Perturbation JSD:</strong> {stab.get('mean_jsd_from_original', 0.0):.4f} | "
            f"<strong>Reason:</strong> {html.escape(str(stab.get('instability_reason', '')))}"
            if stab.get("available")
            else "Not evaluated or unavailable for this inspection."
        )
        ds_html = (
            f"<strong>Risk Level:</strong> {html.escape(str(ds.get('risk_level', 'unavailable')))} "
            f"(score {ds.get('shift_score')}) — {html.escape(str(ds.get('reason', '')))}"
            if ds.get("available")
            else f"Unavailable — {html.escape(str(ds.get('reason', 'Reference stats missing.')))}"
        )
        return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>WeldSight-Q Report — {html.escape(report['inspection_id'])}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 32px; color: #0f172a; line-height: 1.5; }}
  h1, h2 {{ border-bottom: 1px solid #cbd5e1; padding-bottom: 6px; }}
  .badge {{ display: inline-block; padding: 4px 10px; border-radius: 4px; font-weight: 700; font-size: 13px; }}
  .PREDICTION {{ background: #dcfce7; color: #166534; }}
  .POTENTIAL_DEFECT {{ background: #fef3c7; color: #92400e; }}
  .HUMAN_REVIEW {{ background: #fee2e2; color: #991b1b; }}
  table {{ border-collapse: collapse; width: 100%; margin: 14px 0; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; font-size: 14px; }}
  th {{ background: #f1f5f9; }}
  .disclaimer {{ margin-top: 24px; padding: 12px; background: #f8fafc; border-left: 4px solid #64748b; font-size: 13px; }}
  pre {{ display: none; }}
</style>
</head>
<body>
  <h1>WeldSight-Q Radiographic Screening Report</h1>
  <p><strong>Inspection ID:</strong> {html.escape(report['inspection_id'])} &nbsp;|&nbsp;
     <strong>Timestamp (UTC):</strong> {html.escape(report['timestamp_utc'])} &nbsp;|&nbsp;
     <strong>File:</strong> {html.escape(meta['filename'])} ({meta['width']}x{meta['height']})</p>
  <p><strong>Scope:</strong> {html.escape(str(report.get('patch_contract', PATCH_CONTRACT_NOTICE)))}</p>
  <p><strong>QGSE Decision:</strong> <span class="badge {html.escape(dec['decision_state'])}">{html.escape(dec.get('decision_category', dec['decision_state']))} ({html.escape(dec['decision_state'])})</span>
     &nbsp; <strong>Displayed Class:</strong> {html.escape(str(dec['displayed_class']))}
     &nbsp; <strong>Confidence:</strong> {dec['combined_confidence']:.2%}</p>
  <p><strong>Explanation:</strong> {html.escape(str(dec.get('decision_explanation', '')))}</p>
  <p><strong>Active Warnings:</strong> {html.escape(warnings_str)}</p>
  <h2>4-State Gate Matrix</h2>
  <table><tr><th>Gate</th><th>Status</th></tr>{gates_rows}</table>
  <h2>Routing & Review Rationale</h2>
  <ul>{reasons_html}</ul>
  <h2>Dual-Classifier Summary</h2>
  <table>
    <tr><th>Model</th><th>Framework</th><th>Predicted Class</th><th>Calibrated Confidence</th><th>Time (ms)</th></tr>
    <tr><td>ResNet18</td><td>PyTorch</td><td>{html.escape(rn['predicted_class'])}</td><td>{rn['confidence']:.2%}</td><td>{rn['inference_time_ms']:.1f}</td></tr>
    <tr><td>EfficientNetB0</td><td>TF/Keras</td><td>{html.escape(eff['predicted_class'])}</td><td>{eff['confidence']:.2%}</td><td>{eff['inference_time_ms']:.1f}</td></tr>
  </table>
  <p><strong>Agreement:</strong> {dis['models_agree']} | <strong>JSD:</strong> {dis['jensen_shannon_divergence']:.4f} |
     <strong>Entropy:</strong> {dis['mean_predictive_entropy']:.4f} | <strong>Margin:</strong> {dis['probability_margin']:.4f}</p>
  <h2>Perturbation Prediction Stability</h2>
  <p>{stab_html}</p>
  <h2>Patch-Level Domain Shift</h2>
  <p>{ds_html}</p>
  <h2>Image Quality & U-Net Localization (Supporting Visual Evidence)</h2>
  <p><strong>Quality Tier:</strong> {html.escape(q['quality_label'])} (score {q['quality_score']:.3f}) |
     <strong>Q=[blur, contrast, noise, brightness, res]:</strong> {q['quality_vector']}</p>
  <p><strong>U-Net Consistency:</strong> {html.escape(dec['segmentation_consistency'])} — {html.escape(dec['segmentation_notes'])}
     (fg area: {seg.get('foreground_area_fraction', 0.0):.2%}, peak prob: {seg.get('peak_probability', 0.0):.3f})</p>
  <h2>Human Review Audit Trail</h2>
  <p><strong>Status:</strong> {html.escape(str(report.get('human_review_status', 'pending')))} |
     <strong>Reviewer:</strong> {html.escape(str(report.get('reviewer_name') or '—'))} |
     <strong>Decision:</strong> {html.escape(str(report.get('reviewer_decision') or '—'))} |
     <strong>Reviewed At:</strong> {html.escape(str(report.get('reviewed_at_utc') or '—'))}</p>
  <div class="disclaimer"><strong>Disclaimer:</strong> {html.escape(dec['screening_disclaimer'])}</div>
  <pre>{md_escaped}</pre>
</body>
</html>"""
