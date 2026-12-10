"""ModelDisagreementAnalyzer: Quantifies inter-model conflict and predictive uncertainty."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Dict, List

import numpy as np

from backend.adapters.resnet18_adapter import CANONICAL_CLASSES

if TYPE_CHECKING:
    from backend.calibration.manager import CalibrationManager


@dataclass
class DisagreementMetrics:
    """Pairwise disagreement and uncertainty measures between ResNet18 and EfficientNetB0."""

    models_agree: bool
    resnet18_class: str
    efficientnetb0_class: str
    consensus_class: str
    mean_probabilities: Dict[str, float]
    max_mean_confidence: float
    probability_margin: float
    resnet18_entropy: float
    efficientnetb0_entropy: float
    mean_predictive_entropy: float
    jensen_shannon_divergence: float
    disagreement_level: str  # low | moderate | high

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def shannon_entropy(probs: np.ndarray, base: float = np.e) -> float:
    """Compute Shannon entropy H(p)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    h = -np.sum(p * np.log(p), axis=-1)
    if base != np.e:
        h = h / np.log(base)
    return float(h) if h.ndim == 0 else h


def jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """
    Jensen-Shannon divergence with base-2 logarithm, bounded cleanly in [0.0, 1.0].
    """
    p_arr = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    q_arr = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0)
    p_arr = p_arr / p_arr.sum(axis=-1, keepdims=True)
    q_arr = q_arr / q_arr.sum(axis=-1, keepdims=True)
    m = 0.5 * (p_arr + q_arr)

    kl_pm = np.sum(p_arr * np.log2(p_arr / m), axis=-1)
    kl_qm = np.sum(q_arr * np.log2(q_arr / m), axis=-1)
    jsd = 0.5 * (kl_pm + kl_qm)
    jsd = np.clip(jsd, 0.0, 1.0)
    return float(jsd) if np.ndim(jsd) == 0 else jsd


def probability_margin(probs: np.ndarray) -> float | np.ndarray:
    """Difference between top-1 and top-2 probabilities."""
    arr = np.asarray(probs, dtype=np.float64)
    sorted_p = np.sort(arr, axis=-1)
    margin = sorted_p[..., -1] - sorted_p[..., -2]
    return float(margin) if margin.ndim == 0 else margin


class ModelDisagreementAnalyzer:
    """Computes disagreement and uncertainty evidence from two independent classifiers."""

    def __init__(self, js_moderate_thr: float = 0.08, js_high_thr: float = 0.20):
        self.js_moderate_thr = js_moderate_thr
        self.js_high_thr = js_high_thr

    def analyze(
        self,
        probs_resnet: List[float] | np.ndarray,
        probs_effnet: List[float] | np.ndarray,
        calibration: "CalibrationManager | None" = None,
    ) -> DisagreementMetrics:
        p_rn = np.asarray(probs_resnet, dtype=np.float64)
        p_eff = np.asarray(probs_effnet, dtype=np.float64)
        p_rn = p_rn / max(p_rn.sum(), 1e-12)
        p_eff = p_eff / max(p_eff.sum(), 1e-12)

        idx_rn = int(np.argmax(p_rn))
        idx_eff = int(np.argmax(p_eff))
        agree = idx_rn == idx_eff

        if calibration is not None:
            p_mean = calibration.combine_ensemble(p_rn, p_eff)
        else:
            p_mean = 0.5 * (p_rn + p_eff)
        consensus_idx = int(np.argmax(p_mean))

        h_rn = float(shannon_entropy(p_rn))
        h_eff = float(shannon_entropy(p_eff))
        h_mean = float(shannon_entropy(p_mean))
        jsd = float(jensen_shannon_divergence(p_rn, p_eff))
        margin = float(probability_margin(p_mean))

        if not agree or jsd >= self.js_high_thr:
            level = "high"
        elif jsd >= self.js_moderate_thr:
            level = "moderate"
        else:
            level = "low"

        return DisagreementMetrics(
            models_agree=agree,
            resnet18_class=CANONICAL_CLASSES[idx_rn],
            efficientnetb0_class=CANONICAL_CLASSES[idx_eff],
            consensus_class=CANONICAL_CLASSES[consensus_idx],
            mean_probabilities={c: round(float(p_mean[i]), 6) for i, c in enumerate(CANONICAL_CLASSES)},
            max_mean_confidence=round(float(p_mean[consensus_idx]), 6),
            probability_margin=round(margin, 6),
            resnet18_entropy=round(h_rn, 6),
            efficientnetb0_entropy=round(h_eff, 6),
            mean_predictive_entropy=round(h_mean, 6),
            jensen_shannon_divergence=round(jsd, 6),
            disagreement_level=level,
        )
