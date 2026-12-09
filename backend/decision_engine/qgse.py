"""Quality-Gated Selective Ensemble (QGSE) decision engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from backend.adapters.unet_adapter import SegmentationOutput
from backend.decision_engine.disagreement import DisagreementMetrics
from backend.quality.analyzer import ImageQualityResult


@dataclass
class QGSEDdecision:
    """
    Final Quality-Gated Selective Ensemble decision state.

    States:
      - PREDICTION: Acceptable quality and calibrated evidence support automated screening output (no_defect).
      - POTENTIAL_DEFECT: Defect class supported by quality & calibrated evidence; displayed for inspector verification.
      - HUMAN_REVIEW: Poor quality, low confidence, high uncertainty, or inter-model conflict -> defer to human NDT review.
    """

    decision_state: str               # PREDICTION | POTENTIAL_DEFECT | HUMAN_REVIEW
    displayed_class: str | None       # Predicted defect/no_defect class or None when deferred
    combined_confidence: float
    requires_human_review: bool
    human_review_reasons: List[str]
    quality_gate_passed: bool
    calibration_applied: bool
    segmentation_consistency: str     # consistent | weak_or_absent | conflicting | unavailable
    segmentation_notes: str
    evidence_summary: Dict[str, Any]
    screening_disclaimer: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SelectiveDecisionEngine:
    """
    Six-stage Quality-Gated Selective Ensemble (QGSE):
      Stage 1: Image-quality gate
      Stage 2: Separate calibrated classifier evidence
      Stage 3: Probability calibration status
      Stage 4: Dual-model disagreement & uncertainty check
      Stage 5: Weakly supervised U-Net segmentation consistency check (supporting evidence only)
      Stage 6: Selective routing -> PREDICTION | POTENTIAL_DEFECT | HUMAN_REVIEW
    """

    DISCLAIMER = (
        "WeldSight-Q is a research and screening prototype. Output states (PREDICTION, POTENTIAL_DEFECT, "
        "HUMAN_REVIEW) are screening indicators, not certified NDT pass/fail weld acceptance."
    )

    def __init__(self, qgse_cfg: Dict[str, Any] | None = None):
        self.cfg = qgse_cfg or {}

    def evaluate(
        self,
        quality: ImageQualityResult,
        disagreement: DisagreementMetrics,
        segmentation: SegmentationOutput | None,
        calibration_applied: bool = True,
    ) -> QGSEDdecision:
        c = self.cfg
        min_conf = float(c.get("min_calibrated_confidence", 0.70))
        min_margin = float(c.get("min_probability_margin", 0.25))
        max_entropy = float(c.get("max_predictive_entropy", 0.85))
        max_jsd = float(c.get("max_js_divergence", 0.15))
        require_agree = bool(c.get("require_model_agreement_for_auto_prediction", True))
        fg_area_thr = float(c.get("unet_foreground_area_threshold", 0.015))
        peak_prob_thr = float(c.get("unet_peak_prob_threshold", 0.65))

        review_reasons: List[str] = []

        # Stage 1: Image-quality evidence
        quality_gate_passed = quality.quality_label in ("Good", "Acceptable")
        if quality.quality_label == "Poor":
            review_reasons.append(
                f"Image quality classified as Poor ({'; '.join(quality.flags) or 'out-of-range measurements'})."
            )
        elif quality.quality_label == "Uncertain":
            review_reasons.append(
                f"Image quality classified as Uncertain ({'; '.join(quality.flags) or 'multiple borderline indicators'})."
            )

        # Stage 2-4: Classifier confidence, margin, entropy, and disagreement
        conf = disagreement.max_mean_confidence
        margin = disagreement.probability_margin
        entropy = disagreement.mean_predictive_entropy
        jsd = disagreement.jensen_shannon_divergence
        consensus_class = disagreement.consensus_class
        is_defect = consensus_class != "no_defect"

        if require_agree and not disagreement.models_agree:
            review_reasons.append(
                f"Classifier disagreement: ResNet18={disagreement.resnet18_class} vs EfficientNetB0={disagreement.efficientnetb0_class}."
            )

        if jsd > max_jsd:
            review_reasons.append(
                f"Elevated inter-model divergence (JSD={jsd:.3f} > {max_jsd:.3f})."
            )

        if conf < min_conf:
            review_reasons.append(
                f"Calibrated confidence below threshold ({conf:.3f} < {min_conf:.3f})."
            )

        if margin < min_margin:
            review_reasons.append(
                f"Low top-1 vs top-2 probability margin ({margin:.3f} < {min_margin:.3f})."
            )

        if entropy > max_entropy:
            review_reasons.append(
                f"High predictive entropy ({entropy:.3f} > {max_entropy:.3f})."
            )

        # Stage 5: U-Net segmentation consistency (supporting evidence, NOT an independent vote)
        seg_consistency = "unavailable"
        seg_notes = "Segmentation output unavailable."
        if segmentation is not None and segmentation.available:
            has_region = (
                segmentation.foreground_area_fraction >= fg_area_thr
                and segmentation.peak_probability >= peak_prob_thr
            )
            strong_region = (
                segmentation.foreground_area_fraction >= fg_area_thr * 2.5
                and segmentation.peak_probability >= 0.80
            )
            if is_defect:
                if has_region:
                    seg_consistency = "consistent"
                    seg_notes = (
                        f"U-Net highlights suspicious region(s) (area={segmentation.foreground_area_fraction:.1%}, "
                        f"peak={segmentation.peak_probability:.2f}) consistent with defect screening."
                    )
                else:
                    seg_consistency = "weak_or_absent"
                    seg_notes = (
                        f"Classifier predicts {consensus_class}, but U-Net activation is weak "
                        f"(area={segmentation.foreground_area_fraction:.1%}, peak={segmentation.peak_probability:.2f})."
                    )
            else:
                if strong_region:
                    seg_consistency = "conflicting"
                    seg_notes = (
                        f"Classifiers indicate no_defect, but U-Net highlights a strong localized region "
                        f"(area={segmentation.foreground_area_fraction:.1%}, peak={segmentation.peak_probability:.2f})."
                    )
                    review_reasons.append(
                        "Segmentation conflict: classifiers predict no_defect while U-Net highlights substantial foreground activation."
                    )
                else:
                    seg_consistency = "consistent"
                    seg_notes = (
                        f"U-Net shows low/non-persistent foreground activation "
                        f"(area={segmentation.foreground_area_fraction:.1%}), consistent with no_defect."
                    )

        # Stage 6: Selective decision
        if review_reasons:
            decision_state = "HUMAN_REVIEW"
            requires_review = True
            displayed_class = consensus_class
        elif is_defect:
            decision_state = "POTENTIAL_DEFECT"
            requires_review = True  # Defect detections are always presented for qualified human verification
            displayed_class = consensus_class
        else:
            decision_state = "PREDICTION"
            requires_review = False
            displayed_class = "no_defect"

        evidence_summary = {
            "quality_label": quality.quality_label,
            "quality_vector_Q": quality.quality_vector,
            "models_agree": disagreement.models_agree,
            "consensus_class": consensus_class,
            "calibrated_confidence": conf,
            "probability_margin": margin,
            "mean_predictive_entropy": entropy,
            "jensen_shannon_divergence": jsd,
            "segmentation_consistency": seg_consistency,
            "thresholds_used": {
                "min_calibrated_confidence": min_conf,
                "min_probability_margin": min_margin,
                "max_predictive_entropy": max_entropy,
                "max_js_divergence": max_jsd,
                "require_model_agreement": require_agree,
            },
        }

        return QGSEDdecision(
            decision_state=decision_state,
            displayed_class=displayed_class,
            combined_confidence=round(conf, 6),
            requires_human_review=requires_review,
            human_review_reasons=review_reasons,
            quality_gate_passed=quality_gate_passed,
            calibration_applied=calibration_applied,
            segmentation_consistency=seg_consistency,
            segmentation_notes=seg_notes,
            evidence_summary=evidence_summary,
            screening_disclaimer=self.DISCLAIMER,
        )
