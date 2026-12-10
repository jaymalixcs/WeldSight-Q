"""PerturbationStabilityAnalyzer: Measures prediction consistency under mild input perturbations."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import cv2
import numpy as np
import torch

from backend.adapters.efficientnet_adapter import EfficientNetAdapter
from backend.adapters.resnet18_adapter import CANONICAL_CLASSES, ResNet18Adapter
from backend.calibration.manager import CalibrationManager
from backend.decision_engine.disagreement import jensen_shannon_divergence
from backend.preprocessing.pipelines import preprocess_for_efficientnet, preprocess_for_resnet18


@dataclass
class StabilityResult:
    """
    Prediction stability under mild controlled radiographic perturbations.
    Distinct from original-image quality Q: measures whether classifier predictions
    remain invariant when mild plausible variations are applied.
    """

    available: bool
    num_perturbations: int
    original_class: str
    original_resnet18_class: str
    original_efficientnetb0_class: str
    original_probabilities: Dict[str, float]
    label_flip_count: int
    label_flip_rate: float
    mean_prob_variation: float
    max_prob_variation: float
    mean_jsd_from_original: float
    max_jsd_from_original: float
    stability_score: float       # 1.0 - label_flip_rate (bounded [0, 1])
    stability_label: str         # stable | moderate | unstable
    is_stable: bool
    per_class_prob_deltas: Dict[str, Dict[str, float]]
    instability_reason: str
    perturbations: List[Dict[str, Any]]
    note: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def generate_mild_perturbations(gray_uint8: np.ndarray, seed: int = 42) -> List[tuple[str, np.ndarray]]:
    """
    Create 4 mild, plausible radiographic transformations (preserving weld semantics):
      1. contrast_mild: 10% contrast scaling around image mean
      2. noise_mild: additive Gaussian noise (sigma=4.0)
      3. blur_mild: 3x3 Gaussian smoothing (sigma=0.6)
      4. brightness_mild: +12 gray-level brightness shift
    """
    rng = np.random.default_rng(seed)
    g_f = gray_uint8.astype(np.float32)
    mean_val = float(np.mean(g_f))

    p_contrast = np.clip((g_f - mean_val) * 0.90 + mean_val, 0, 255).astype(np.uint8)
    p_noise = np.clip(g_f + rng.normal(0.0, 4.0, size=gray_uint8.shape), 0, 255).astype(np.uint8)
    p_blur = cv2.GaussianBlur(gray_uint8, (3, 3), sigmaX=0.6)
    p_bright = np.clip(g_f + 12.0, 0, 255).astype(np.uint8)

    return [
        ("contrast_mild (0.90x)", p_contrast),
        ("noise_mild (sigma=4)", p_noise),
        ("blur_mild (3x3, s=0.6)", p_blur),
        ("brightness_mild (+12)", p_bright),
    ]


class PerturbationStabilityAnalyzer:
    """Evaluates prediction stability across mild radiographic perturbations."""

    def __init__(self, max_flip_rate: float = 0.25, max_mean_jsd: float = 0.06):
        self.max_flip_rate = float(max_flip_rate)
        self.max_mean_jsd = float(max_mean_jsd)

    def evaluate_from_probs(
        self,
        orig_rn_probs: np.ndarray,
        orig_eff_probs: np.ndarray,
        pert_names: List[str],
        pert_rn_probs: np.ndarray,
        pert_eff_probs: np.ndarray,
        calibration: CalibrationManager | None = None,
    ) -> StabilityResult:
        """Compute stability metrics given original and perturbed calibrated probability arrays."""
        orig_rn_arr = np.asarray(orig_rn_probs, dtype=np.float64)
        orig_eff_arr = np.asarray(orig_eff_probs, dtype=np.float64)
        if calibration is not None:
            orig_mean = calibration.combine_ensemble(orig_rn_arr, orig_eff_arr)
        else:
            orig_mean = 0.5 * (orig_rn_arr + orig_eff_arr)

        orig_rn_cls = int(np.argmax(orig_rn_arr))
        orig_eff_cls = int(np.argmax(orig_eff_arr))
        orig_cons_cls = int(np.argmax(orig_mean))

        flips = 0
        flipped_names: List[str] = []
        flipped_targets: List[str] = []
        jsds: List[float] = []
        tv_variations: List[float] = []
        deltas_matrix: List[np.ndarray] = []
        details: List[Dict[str, Any]] = []

        for i, name in enumerate(pert_names):
            p_rn = np.asarray(pert_rn_probs[i], dtype=np.float64)
            p_eff = np.asarray(pert_eff_probs[i], dtype=np.float64)
            if calibration is not None:
                p_cons = calibration.combine_ensemble(p_rn, p_eff)
            else:
                p_cons = 0.5 * (p_rn + p_eff)

            c_rn = int(np.argmax(p_rn))
            c_eff = int(np.argmax(p_eff))
            c_cons = int(np.argmax(p_cons))

            flipped = (c_cons != orig_cons_cls) or (c_rn != orig_rn_cls) or (c_eff != orig_eff_cls)
            if flipped:
                flips += 1
                flipped_names.append(name)
                for c_idx in (c_cons, c_rn, c_eff):
                    c_name = CANONICAL_CLASSES[c_idx]
                    if c_name != CANONICAL_CLASSES[orig_cons_cls] and c_name not in flipped_targets:
                        flipped_targets.append(c_name)

            delta_vec = p_cons - orig_mean
            deltas_matrix.append(delta_vec)
            tv_var = float(0.5 * np.sum(np.abs(delta_vec)))
            tv_variations.append(tv_var)

            jsd = float(jensen_shannon_divergence(orig_mean, p_cons))
            jsds.append(jsd)
            details.append(
                {
                    "perturbation": name,
                    "consensus_class": CANONICAL_CLASSES[c_cons],
                    "resnet18_class": CANONICAL_CLASSES[c_rn],
                    "efficientnetb0_class": CANONICAL_CLASSES[c_eff],
                    "flipped": bool(flipped),
                    "jsd_from_original": round(jsd, 5),
                    "prob_variation": round(tv_var, 5),
                    "probabilities": {c: round(float(p_cons[j]), 5) for j, c in enumerate(CANONICAL_CLASSES)},
                    "per_class_deltas": {c: round(float(delta_vec[j]), 5) for j, c in enumerate(CANONICAL_CLASSES)},
                }
            )

        n = max(1, len(pert_names))
        flip_rate = flips / n
        mean_jsd = float(np.mean(jsds)) if jsds else 0.0
        max_jsd = float(np.max(jsds)) if jsds else 0.0
        mean_prob_var = float(np.mean(tv_variations)) if tv_variations else 0.0
        max_prob_var = float(np.max(tv_variations)) if tv_variations else 0.0
        score = max(0.0, 1.0 - flip_rate)

        delta_stack = np.stack(deltas_matrix, axis=0) if deltas_matrix else np.zeros((1, len(CANONICAL_CLASSES)))
        per_class_deltas = {
            cname: {
                "mean_delta": round(float(np.mean(delta_stack[:, idx])), 5),
                "max_abs_delta": round(float(np.max(np.abs(delta_stack[:, idx]))), 5),
                "min_delta": round(float(np.min(delta_stack[:, idx])), 5),
                "max_delta": round(float(np.max(delta_stack[:, idx])), 5),
            }
            for idx, cname in enumerate(CANONICAL_CLASSES)
        }

        if flip_rate > self.max_flip_rate or mean_jsd > self.max_mean_jsd:
            label = "unstable"
            is_stable = False
        elif flips > 0 or mean_jsd > self.max_mean_jsd * 0.5:
            label = "moderate"
            is_stable = True
        else:
            label = "stable"
            is_stable = True

        orig_label = CANONICAL_CLASSES[orig_cons_cls]
        if not is_stable:
            parts = []
            if flip_rate > self.max_flip_rate:
                target_note = f" toward {', '.join(flipped_targets)}" if flipped_targets else ""
                parts.append(
                    f"label flipped on {flips}/{len(pert_names)} perturbations "
                    f"({', '.join(flipped_names)}){target_note}"
                )
            if mean_jsd > self.max_mean_jsd:
                parts.append(f"mean perturbation JSD ({mean_jsd:.4f}) exceeded {self.max_mean_jsd:.4f}")
            instability_reason = (
                f"Prediction '{orig_label}' is unstable under mild radiographic perturbations: "
                f"{'; '.join(parts)} (max probability variation={max_prob_var:.1%})."
            )
        elif flips > 0:
            instability_reason = (
                f"Moderate sensitivity: '{orig_label}' flipped on {flips}/{len(pert_names)} perturbation(s) "
                f"({', '.join(flipped_names)}), within tolerance (flip rate={flip_rate:.0%}, mean JSD={mean_jsd:.4f})."
            )
        elif mean_jsd > self.max_mean_jsd * 0.5:
            instability_reason = (
                f"Moderate probability shift for '{orig_label}' without class flips "
                f"(mean JSD={mean_jsd:.4f}, mean prob variation={mean_prob_var:.1%})."
            )
        else:
            instability_reason = (
                f"All {len(pert_names)} mild perturbations preserved '{orig_label}' with minimal shift "
                f"(mean JSD={mean_jsd:.4f}, mean prob variation={mean_prob_var:.1%})."
            )

        return StabilityResult(
            available=True,
            num_perturbations=len(pert_names),
            original_class=orig_label,
            original_resnet18_class=CANONICAL_CLASSES[orig_rn_cls],
            original_efficientnetb0_class=CANONICAL_CLASSES[orig_eff_cls],
            original_probabilities={c: round(float(orig_mean[j]), 5) for j, c in enumerate(CANONICAL_CLASSES)},
            label_flip_count=flips,
            label_flip_rate=round(flip_rate, 4),
            mean_prob_variation=round(mean_prob_var, 5),
            max_prob_variation=round(max_prob_var, 5),
            mean_jsd_from_original=round(mean_jsd, 5),
            max_jsd_from_original=round(max_jsd, 5),
            stability_score=round(score, 4),
            stability_label=label,
            is_stable=is_stable,
            per_class_prob_deltas=per_class_deltas,
            instability_reason=instability_reason,
            perturbations=details,
            note="Evaluates classifier consistency under 4 mild plausible perturbations (distinct from original-image quality Q).",
        )

    def analyze(
        self,
        gray_uint8: np.ndarray,
        orig_rn_probs: np.ndarray,
        orig_eff_probs: np.ndarray,
        resnet: ResNet18Adapter,
        effnet: EfficientNetAdapter,
        calibration: CalibrationManager,
    ) -> StabilityResult:
        """Generate mild perturbations and run batched sequential inference through both classifiers."""
        perts = generate_mild_perturbations(gray_uint8)
        names = [p[0] for p in perts]

        rn_batch = torch.stack([preprocess_for_resnet18(p[1])[0] for p in perts], dim=0)
        l_rn, _ = resnet.predict_batch(rn_batch)
        p_rn_cal = calibration.calibrate_resnet18(l_rn)
        resnet.release_memory()

        eff_batch = np.stack([preprocess_for_efficientnet(p[1])[0] for p in perts], axis=0)
        l_eff, _ = effnet.predict_batch(eff_batch, batch_size=len(perts))
        p_eff_cal = calibration.calibrate_efficientnet(l_eff)
        effnet.release_memory()

        return self.evaluate_from_probs(
            orig_rn_probs=np.asarray(orig_rn_probs, dtype=np.float64),
            orig_eff_probs=np.asarray(orig_eff_probs, dtype=np.float64),
            pert_names=names,
            pert_rn_probs=p_rn_cal,
            pert_eff_probs=p_eff_cal,
            calibration=calibration,
        )
