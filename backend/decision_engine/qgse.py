"""Quality-Gated Selective Ensemble (QGSE) decision engine."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Dict, List

from backend.adapters.unet_adapter import SegmentationOutput
from backend.decision_engine.disagreement import DisagreementMetrics
from backend.decision_engine.domain_shift import DomainShiftResult
from backend.decision_engine.stability import StabilityResult
from backend.quality.analyzer import ImageQualityResult

logger = logging.getLogger("weldsight_q.qgse")

_PRETTY_CLASS = {
    "crack": "Crack",
    "lack_of_penetration": "Lack of Penetration",
    "no_defect": "No Defect",
    "porosity": "Porosity",
}


class GateStatus(str, Enum):
    """Explicit 4-state reliability gate status (never conflating missing/skipped with passed)."""

    PASSED = "PASSED"
    FAILED = "FAILED"
    NOT_EVALUATED = "NOT EVALUATED"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass
class QGSEDecision:
    """
    Final Quality-Gated Selective Ensemble decision state.

    States:
      - PREDICTION: Quality, calibration, confidence, agreement, stability, and domain-shift gates
        support automated no_defect screening.
      - POTENTIAL_DEFECT: Defect class supported by all reliability gates; displayed with Grad-CAM
        and U-Net visual evidence for operator verification.
      - HUMAN_REVIEW: One or more reliability gates failed or escalated to human NDT review.
    """

    decision_state: str               # PREDICTION | POTENTIAL_DEFECT | HUMAN_REVIEW
    decision_category: str            # ACCEPTED PREDICTION | HUMAN REVIEW REQUIRED
    displayed_class: str | None
    combined_confidence: float
    requires_human_review: bool
    verification_recommended: bool
    decision_explanation: str
    warnings: List[str]
    human_review_reasons: List[str]
    gate_statuses: Dict[str, str]
    two_stage: Dict[str, Any]
    segmentation_consistency: str     # consistent | weak_or_absent | conflicting | unavailable | not_evaluated
    segmentation_notes: str
    segmentation_hard_gate_enabled: bool
    evidence_summary: Dict[str, Any]
    screening_disclaimer: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _compute_two_stage_and_candidates(
    probs: Dict[str, float],
    disagreement: DisagreementMetrics,
    stage_a_defect_threshold: float,
    cand_min_prob: float,
    cand_margin_threshold: float,
    cand_cumulative_prob: float,
) -> Dict[str, Any]:
    """Compute Stage A defect vs no_defect probability, Stage B defect subtype, and candidate set."""
    p_crack = float(probs.get("crack", 0.0))
    p_lop = float(probs.get("lack_of_penetration", 0.0))
    p_por = float(probs.get("porosity", 0.0))
    p_none = float(probs.get("no_defect", 0.0))
    p_defect = float(min(1.0, max(0.0, p_crack + p_lop + p_por)))

    stage_a_screening = "defect_suspected" if p_defect >= stage_a_defect_threshold else "no_defect_likely"

    defect_ranked = sorted(
        [("crack", p_crack), ("lack_of_penetration", p_lop), ("porosity", p_por)],
        key=lambda kv: -kv[1],
    )
    stage_b_top_subtype, stage_b_subtype_conf = defect_ranked[0]

    ranked_all = sorted(probs.items(), key=lambda kv: -kv[1])
    top_cls, top_p = ranked_all[0]
    candidates: List[str] = [top_cls]

    if not disagreement.models_agree:
        for m_cls in (disagreement.resnet18_class, disagreement.efficientnetb0_class):
            if m_cls not in candidates:
                candidates.append(m_cls)

    cum_prob = sum(float(probs.get(c, 0.0)) for c in candidates)
    for cls_name, p_val in ranked_all[1:]:
        if cls_name in candidates:
            continue
        near_top = (top_p - p_val) <= cand_margin_threshold
        mass_needed = cum_prob < cand_cumulative_prob
        if p_val >= cand_min_prob and (near_top or mass_needed):
            candidates.append(cls_name)
            cum_prob += p_val

    is_ambiguous = len(candidates) > 1
    ambiguity_summary = (
        " / ".join(_PRETTY_CLASS.get(c, c) for c in candidates) + " ambiguity"
        if is_ambiguous
        else None
    )

    return {
        "stage_a_defect_probability": round(p_defect, 6),
        "stage_a_no_defect_probability": round(p_none, 6),
        "stage_a_screening": stage_a_screening,
        "stage_b_top_subtype": stage_b_top_subtype,
        "stage_b_subtype_confidence": round(stage_b_subtype_conf, 6),
        "candidate_classes": candidates,
        "is_ambiguous_candidate_set": is_ambiguous,
        "ambiguity_summary": ambiguity_summary,
    }


class SelectiveDecisionEngine:
    """
    Reliability and Selective Decision Layer (QGSE):
      Stage 1: Image-quality assessment (Q)
      Stage 2: Individual calibrated probabilities + ensemble combination
      Stage 3: Confidence, probability margin, entropy, and Stage A false-clear guard
      Stage 4: Dual-model disagreement & JSD + Stage B candidate class sets
      Stage 5: Perturbation stability check (mild controlled transformations)
      Stage 6: Patch-level domain-shift indicator (training-only embedding reference)
      Stage 7: Weakly supervised U-Net pseudo-mask evidence (supporting visual evidence by default)
      Stage 8: Transparent selective decision with 4-state gates & plain-English rationale
    """

    DISCLAIMER = (
        "WeldSight-Q is a research and patch-level screening prototype. Output states "
        "(PREDICTION, POTENTIAL_DEFECT, HUMAN_REVIEW) are screening indicators, not certified NDT "
        "pass/fail weld acceptance."
    )

    def __init__(self, qgse_cfg: Dict[str, Any] | None = None):
        self.cfg = dict(qgse_cfg or {})
        self._deprecated_ignored: List[str] = []
        if "defect_min_confidence" in self.cfg:
            logger.warning(
                "Config knob 'qgse.defect_min_confidence' is inactive/deprecated and ignored; "
                "using validated 'min_calibrated_confidence' and two-stage 'stage_a_defect_threshold'."
            )
            self._deprecated_ignored.append("defect_min_confidence")

    def evaluate(
        self,
        quality: ImageQualityResult,
        disagreement: DisagreementMetrics,
        segmentation: SegmentationOutput | None,
        calibration_applied: bool = True,
        stability: StabilityResult | None = None,
        domain_shift: DomainShiftResult | None = None,
        stability_requested: bool = True,
        segmentation_requested: bool = True,
    ) -> QGSEDecision:
        c = self.cfg
        min_conf = float(c.get("min_calibrated_confidence", 0.75))
        min_margin = float(c.get("min_probability_margin", 0.20))
        max_entropy = float(c.get("max_predictive_entropy", 0.85))
        max_jsd = float(c.get("max_js_divergence", 0.20))
        stage_a_defect_thr = float(c.get("stage_a_defect_threshold", 0.50))
        stage_a_false_clear_thr = float(c.get("stage_a_false_clear_guard_threshold", 0.20))
        cand_min_prob = float(c.get("candidate_min_prob", 0.15))
        cand_margin_thr = float(c.get("candidate_margin_threshold", 0.20))
        cand_cum_prob = float(c.get("candidate_cumulative_prob", 0.90))
        require_agree = bool(c.get("require_model_agreement_for_auto_prediction", True))
        use_unet_hard_gate = bool(c.get("use_unet_as_hard_gate", False))
        enable_domain_shift_gate = bool(c.get("enable_domain_shift_gate", True))
        fg_area_thr = float(c.get("unet_foreground_area_threshold", 0.02))
        peak_prob_thr = float(c.get("unet_peak_prob_threshold", 0.65))

        warnings: List[str] = []
        review_reasons: List[str] = []

        # Gate 1: Image-quality assessment
        if quality.quality_label in ("Good", "Acceptable"):
            quality_status = GateStatus.PASSED.value
        elif quality.quality_label == "Poor":
            quality_status = GateStatus.FAILED.value
            warnings.append("Low image quality")
            review_reasons.append(
                f"Original image quality is Poor ({'; '.join(quality.flags) or 'out-of-range measurements'})."
            )
        else:
            quality_status = GateStatus.FAILED.value
            warnings.append("Borderline image quality")
            review_reasons.append(
                f"Original image quality is Uncertain ({'; '.join(quality.flags) or 'multiple borderline indicators'})."
            )

        # Gate 2: Calibration status
        if calibration_applied:
            calibration_status = GateStatus.PASSED.value
        else:
            calibration_status = GateStatus.NOT_EVALUATED.value
            warnings.append("Uncalibrated confidence")

        # Two-stage probabilities & candidate sets
        two_stage = _compute_two_stage_and_candidates(
            probs=disagreement.mean_probabilities,
            disagreement=disagreement,
            stage_a_defect_threshold=stage_a_defect_thr,
            cand_min_prob=cand_min_prob,
            cand_margin_threshold=cand_margin_thr,
            cand_cumulative_prob=cand_cum_prob,
        )

        # Gate 3 & 4: Confidence/Uncertainty & Dual-Model Agreement
        conf = disagreement.max_mean_confidence
        margin = disagreement.probability_margin
        entropy = disagreement.mean_predictive_entropy
        jsd = disagreement.jensen_shannon_divergence
        consensus_class = disagreement.consensus_class
        is_defect = consensus_class != "no_defect"
        p_defect = two_stage["stage_a_defect_probability"]

        agreement_failed = False
        if require_agree and not disagreement.models_agree:
            agreement_failed = True
            warnings.append("Model disagreement")
            review_reasons.append(
                f"The two classifiers disagree (ResNet18={disagreement.resnet18_class} vs "
                f"EfficientNetB0={disagreement.efficientnetb0_class})."
            )
        if jsd > max_jsd:
            agreement_failed = True
            if "Model disagreement" not in warnings:
                warnings.append("Model disagreement")
            review_reasons.append(
                f"Elevated inter-model divergence (JSD={jsd:.3f} > {max_jsd:.3f})."
            )
        agreement_status = GateStatus.FAILED.value if agreement_failed else GateStatus.PASSED.value

        uncertainty_failed = False
        if conf < min_conf or margin < min_margin or entropy > max_entropy:
            uncertainty_failed = True
            warnings.append("Low calibrated confidence")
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
        if not is_defect and p_defect >= stage_a_false_clear_thr:
            uncertainty_failed = True
            if "Elevated defect screen probability" not in warnings:
                warnings.append("Elevated defect screen probability")
            review_reasons.append(
                f"Stage A defect screen probability is elevated (P(defect)={p_defect:.1%} >= "
                f"{stage_a_false_clear_thr:.1%}); cannot auto-clear as no_defect."
            )
        confidence_status = GateStatus.FAILED.value if uncertainty_failed else GateStatus.PASSED.value

        # Gate 5: Perturbation stability check
        if not stability_requested:
            stability_status = GateStatus.NOT_EVALUATED.value
        elif stability is None or not stability.available:
            stability_status = GateStatus.UNAVAILABLE.value
            warnings.append("Stability check unavailable")
        elif not stability.is_stable:
            stability_status = GateStatus.FAILED.value
            warnings.append("Unstable prediction")
            review_reasons.append(stability.instability_reason)
        else:
            stability_status = GateStatus.PASSED.value
            if stability.label_flip_count > 0:
                warnings.append("Moderate perturbation sensitivity")

        # Gate 6: Patch-level domain-shift indicator
        if not enable_domain_shift_gate:
            domain_shift_status = GateStatus.NOT_EVALUATED.value
        elif domain_shift is None or not domain_shift.available:
            domain_shift_status = GateStatus.UNAVAILABLE.value
        elif domain_shift.is_high_shift:
            domain_shift_status = GateStatus.FAILED.value
            warnings.append("High patch domain shift")
            review_reasons.append(domain_shift.reason)
        else:
            domain_shift_status = GateStatus.PASSED.value
            if domain_shift.risk_level == "moderate":
                warnings.append("Moderate patch domain shift")

        # Gate 7: U-Net weakly supervised pseudo-mask evidence (non-gating supporting visual evidence by default)
        if not segmentation_requested:
            seg_consistency = "not_evaluated"
            seg_notes = "U-Net pseudo-mask localization was skipped for this inspection."
            segmentation_status = GateStatus.NOT_EVALUATED.value
        elif segmentation is None or not segmentation.available:
            seg_consistency = "unavailable"
            seg_notes = (
                segmentation.weak_supervision_disclaimer
                if segmentation is not None
                else "U-Net segmentation model is unavailable."
            )
            segmentation_status = GateStatus.UNAVAILABLE.value
            warnings.append("U-Net pseudo-mask unavailable")
        else:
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
                        f"Supporting U-Net pseudo-mask highlights suspicious region(s) "
                        f"(area={segmentation.foreground_area_fraction:.1%}, "
                        f"peak={segmentation.peak_probability:.2f}) consistent with defect screening."
                    )
                    segmentation_status = GateStatus.PASSED.value
                else:
                    seg_consistency = "weak_or_absent"
                    seg_notes = (
                        f"Classifiers indicate {consensus_class}, while supporting U-Net pseudo-mask "
                        f"activation is weak (area={segmentation.foreground_area_fraction:.1%}, "
                        f"peak={segmentation.peak_probability:.2f})."
                    )
                    segmentation_status = (
                        GateStatus.PASSED.value if not use_unet_hard_gate else GateStatus.NOT_EVALUATED.value
                    )
            else:
                if strong_region:
                    seg_consistency = "conflicting"
                    if use_unet_hard_gate:
                        warnings.append("Segmentation conflict")
                        seg_notes = (
                            f"Classifiers indicate no_defect, while U-Net highlights a strong localized region "
                            f"(area={segmentation.foreground_area_fraction:.1%}, peak={segmentation.peak_probability:.2f})."
                        )
                        review_reasons.append(
                            "Segmentation conflict: classifiers predict no_defect while U-Net highlights "
                            "substantial foreground activation."
                        )
                        segmentation_status = GateStatus.FAILED.value
                    else:
                        warnings.append("U-Net visual mismatch (non-gating)")
                        seg_notes = (
                            f"Supporting U-Net pseudo-mask shows localized activation "
                            f"(area={segmentation.foreground_area_fraction:.1%}, peak={segmentation.peak_probability:.2f}) "
                            "while classifiers predict no_defect (advisory visual evidence only; non-gating)."
                        )
                        segmentation_status = GateStatus.NOT_EVALUATED.value
                else:
                    seg_consistency = "consistent"
                    seg_notes = (
                        f"Supporting U-Net pseudo-mask shows low foreground activation "
                        f"(area={segmentation.foreground_area_fraction:.1%}), consistent with no_defect."
                    )
                    segmentation_status = GateStatus.PASSED.value

        gate_statuses = {
            "quality": quality_status,
            "calibration": calibration_status,
            "confidence": confidence_status,
            "agreement": agreement_status,
            "stability": stability_status,
            "domain_shift": domain_shift_status,
            "segmentation": segmentation_status,
        }

        # Stage 8: Selective routing decision
        if review_reasons:
            decision_state = "HUMAN_REVIEW"
            decision_category = "HUMAN REVIEW REQUIRED"
            requires_review = True
            verification_recommended = True
            displayed_class = consensus_class
        elif is_defect:
            decision_state = "POTENTIAL_DEFECT"
            decision_category = "ACCEPTED PREDICTION"
            requires_review = False
            verification_recommended = True
            displayed_class = consensus_class
        else:
            decision_state = "PREDICTION"
            decision_category = "ACCEPTED PREDICTION"
            requires_review = False
            verification_recommended = False
            displayed_class = "no_defect"

        # Natural-language decision explanation
        if decision_state == "HUMAN_REVIEW":
            concise = "; ".join(r.rstrip(".") for r in review_reasons[:3])
            extra = f" (+{len(review_reasons) - 3} more)" if len(review_reasons) > 3 else ""
            cand_note = ""
            if two_stage["is_ambiguous_candidate_set"]:
                cand_note = (
                    f" Stage A defect probability is {p_defect:.1%}; candidate classes: "
                    f"{', '.join(two_stage['candidate_classes'])} ({two_stage['ambiguity_summary']})."
                )
            decision_explanation = (
                f"Human review required because {concise}{extra}.{cand_note}"
            )
        elif decision_state == "POTENTIAL_DEFECT":
            decision_explanation = (
                f"Automated screening accepted '{displayed_class}' as POTENTIAL_DEFECT "
                f"(calibrated confidence {conf:.1%}, Stage A P(defect)={p_defect:.1%}). "
                "All evaluated reliability gates passed; operator verification using Grad-CAM and "
                "supporting U-Net pseudo-mask overlays is recommended."
            )
        else:
            decision_explanation = (
                f"Automated screening accepted 'no_defect' as PREDICTION "
                f"(calibrated confidence {conf:.1%}, Stage A P(defect)={p_defect:.1%}). "
                "All evaluated quality, agreement, stability, and patch domain-shift gates passed."
            )

        evidence_summary = {
            "quality_label": quality.quality_label,
            "quality_vector_Q": quality.quality_vector,
            "models_agree": disagreement.models_agree,
            "consensus_class": consensus_class,
            "calibrated_confidence": conf,
            "probability_margin": margin,
            "mean_predictive_entropy": entropy,
            "jensen_shannon_divergence": jsd,
            "stage_a_defect_probability": p_defect,
            "candidate_classes": two_stage["candidate_classes"],
            "stability_label": stability.stability_label if stability else "not_evaluated",
            "stability_score": stability.stability_score if stability else None,
            "domain_shift_level": domain_shift.risk_level if domain_shift else "unavailable",
            "domain_shift_score": domain_shift.shift_score if domain_shift else None,
            "segmentation_consistency": seg_consistency,
            "gate_statuses": gate_statuses,
            "thresholds_used": {
                "min_calibrated_confidence": min_conf,
                "min_probability_margin": min_margin,
                "max_predictive_entropy": max_entropy,
                "max_js_divergence": max_jsd,
                "stage_a_defect_threshold": stage_a_defect_thr,
                "stage_a_false_clear_guard_threshold": stage_a_false_clear_thr,
                "require_model_agreement": require_agree,
                "use_unet_as_hard_gate": use_unet_hard_gate,
                "enable_domain_shift_gate": enable_domain_shift_gate,
                "deprecated_knobs_ignored": self._deprecated_ignored,
            },
        }

        return QGSEDecision(
            decision_state=decision_state,
            decision_category=decision_category,
            displayed_class=displayed_class,
            combined_confidence=round(conf, 6),
            requires_human_review=requires_review,
            verification_recommended=verification_recommended,
            decision_explanation=decision_explanation,
            warnings=warnings,
            human_review_reasons=review_reasons,
            gate_statuses=gate_statuses,
            two_stage=two_stage,
            segmentation_consistency=seg_consistency,
            segmentation_notes=seg_notes,
            segmentation_hard_gate_enabled=use_unet_hard_gate,
            evidence_summary=evidence_summary,
            screening_disclaimer=self.DISCLAIMER,
        )
