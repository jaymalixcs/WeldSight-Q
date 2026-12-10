"""CalibrationManager: Validation-fitted temperature scaling and ensemble calibration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax


@dataclass
class CalibrationMetrics:
    """Calibration quality metrics and reliability diagram bins."""

    ece: float
    brier_score: float
    nll: float
    accuracy: float
    mean_confidence: float
    bins: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling softmax(logits / T). Handles 1D or 2D logits."""
    t = max(float(temperature), 1e-3)
    arr = np.asarray(logits, dtype=np.float64)
    return softmax(arr / t, axis=-1)


def apply_probability_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to probability vectors via log-probabilities."""
    t = max(float(temperature), 1e-3)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / np.sum(p, axis=-1, keepdims=True)
    if abs(t - 1.0) <= 1e-6:
        return p
    return softmax(np.log(p) / t, axis=-1)


def compute_calibration_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> CalibrationMetrics:
    """Compute ECE, multiclass Brier score, NLL, and reliability diagram bins."""
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    y_true = np.asarray(y_true, dtype=np.int64)
    n, k = probs.shape

    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == y_true).astype(np.float64)

    # Multiclass NLL
    nll = float(-np.mean(np.log(probs[np.arange(n), y_true])))

    # Multiclass Brier score: mean sum_c (p_c - y_c)^2
    one_hot = np.eye(k, dtype=np.float64)[y_true]
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    # Expected Calibration Error (ECE)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: List[Dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(bin_edges[i]), float(bin_edges[i + 1])
        if i == 0:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences > lo) & (confidences <= hi)
        count = int(np.sum(in_bin))
        if count > 0:
            acc_bin = float(np.mean(accuracies[in_bin]))
            conf_bin = float(np.mean(confidences[in_bin]))
            ece += (count / n) * abs(acc_bin - conf_bin)
        else:
            acc_bin = None
            conf_bin = None
        bins_out.append(
            {
                "bin_index": i,
                "lower": round(lo, 4),
                "upper": round(hi, 4),
                "count": count,
                "accuracy": round(acc_bin, 5) if acc_bin is not None else None,
                "confidence": round(conf_bin, 5) if conf_bin is not None else None,
            }
        )

    return CalibrationMetrics(
        ece=round(float(ece), 6),
        brier_score=round(brier, 6),
        nll=round(nll, 6),
        accuracy=round(float(np.mean(accuracies)), 6),
        mean_confidence=round(float(np.mean(confidences)), 6),
        bins=bins_out,
    )


class CalibrationManager:
    """
    Manages individual model temperature scaling, equal-weight mean ensemble combination,
    and optional ensemble-level temperature calibration fitted exclusively on validation/OOF data.
    """

    def __init__(
        self,
        resnet18_temperature: float = 1.0,
        efficientnetb0_temperature: float = 1.0,
        calibrated: bool = False,
        ensemble_temperature: float = 1.0,
        ensemble_calibration_applied: bool = False,
        ensemble_method: str = "mean_calibrated_probabilities",
    ):
        self.resnet18_temperature = float(resnet18_temperature)
        self.efficientnetb0_temperature = float(efficientnetb0_temperature)
        self.calibrated = bool(calibrated)
        self.ensemble_temperature = float(ensemble_temperature)
        self.ensemble_calibration_applied = bool(ensemble_calibration_applied)
        self.ensemble_method = str(ensemble_method)

    @classmethod
    def from_config(cls, cal_cfg: Dict[str, Any] | None) -> "CalibrationManager":
        c = cal_cfg or {}
        return cls(
            resnet18_temperature=float(c.get("resnet18_temperature", 1.0)),
            efficientnetb0_temperature=float(c.get("efficientnetb0_temperature", 1.0)),
            calibrated=bool(c.get("calibrated", False)),
            ensemble_temperature=float(c.get("ensemble_temperature", 1.0)),
            ensemble_calibration_applied=bool(c.get("ensemble_calibration_applied", False)),
            ensemble_method=str(c.get("ensemble_method", "mean_calibrated_probabilities")),
        )

    @staticmethod
    def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
        """Fit scalar temperature T > 0 by minimizing validation Negative Log-Likelihood."""
        logits = np.asarray(logits, dtype=np.float64)
        y_true = np.asarray(y_true, dtype=np.int64)
        n = len(y_true)

        def nll_objective(temp: float) -> float:
            p = apply_temperature(logits, temp)
            p_true = np.clip(p[np.arange(n), y_true], 1e-12, 1.0)
            return float(-np.mean(np.log(p_true)))

        res = minimize_scalar(nll_objective, bounds=(0.15, 10.0), method="bounded")
        return float(round(res.x, 6))

    @classmethod
    def fit_ensemble_temperature(cls, ensemble_probs: np.ndarray, y_true: np.ndarray) -> float:
        """Fit optional ensemble temperature T_ens > 0 on mean ensemble log-probabilities."""
        p = np.clip(np.asarray(ensemble_probs, dtype=np.float64), 1e-12, 1.0)
        p = p / np.sum(p, axis=-1, keepdims=True)
        return cls.fit_temperature(np.log(p), y_true)

    def fit_from_validation(
        self,
        resnet_val_logits: np.ndarray,
        effnet_val_logits: np.ndarray,
        y_val: np.ndarray,
        fit_ensemble: bool = False,
    ) -> Dict[str, Any]:
        """Fit temperatures on validation data and report pre/post validation metrics."""
        t_rn = self.fit_temperature(resnet_val_logits, y_val)
        t_eff = self.fit_temperature(effnet_val_logits, y_val)

        self.resnet18_temperature = t_rn
        self.efficientnetb0_temperature = t_eff
        self.calibrated = True

        p_rn_cal = apply_temperature(resnet_val_logits, t_rn)
        p_eff_cal = apply_temperature(effnet_val_logits, t_eff)
        p_ens_mean = 0.5 * (p_rn_cal + p_eff_cal)

        out: Dict[str, Any] = {
            "resnet18_temperature": t_rn,
            "efficientnetb0_temperature": t_eff,
            "resnet18_val_uncalibrated": compute_calibration_metrics(
                apply_temperature(resnet_val_logits, 1.0), y_val
            ).to_dict(),
            "resnet18_val_calibrated": compute_calibration_metrics(p_rn_cal, y_val).to_dict(),
            "efficientnetb0_val_uncalibrated": compute_calibration_metrics(
                apply_temperature(effnet_val_logits, 1.0), y_val
            ).to_dict(),
            "efficientnetb0_val_calibrated": compute_calibration_metrics(p_eff_cal, y_val).to_dict(),
            "ensemble_val_mean_uncalibrated_ens": compute_calibration_metrics(p_ens_mean, y_val).to_dict(),
        }

        if fit_ensemble:
            t_ens = self.fit_ensemble_temperature(p_ens_mean, y_val)
            self.ensemble_temperature = t_ens
            self.ensemble_calibration_applied = True
            p_ens_cal = apply_probability_temperature(p_ens_mean, t_ens)
            out["ensemble_temperature"] = t_ens
            out["ensemble_calibration_applied"] = True
            out["ensemble_val_calibrated"] = compute_calibration_metrics(p_ens_cal, y_val).to_dict()
        else:
            out["ensemble_temperature"] = self.ensemble_temperature
            out["ensemble_calibration_applied"] = self.ensemble_calibration_applied

        return out

    def calibrate_resnet18(self, logits: np.ndarray) -> np.ndarray:
        return apply_temperature(logits, self.resnet18_temperature)

    def calibrate_efficientnet(self, logits: np.ndarray) -> np.ndarray:
        return apply_temperature(logits, self.efficientnetb0_temperature)

    def combine_ensemble(
        self,
        resnet_cal_probs: np.ndarray,
        effnet_cal_probs: np.ndarray,
    ) -> np.ndarray:
        """Combine individually calibrated probabilities via equal-weight mean + optional ensemble T."""
        p_rn = np.asarray(resnet_cal_probs, dtype=np.float64)
        p_eff = np.asarray(effnet_cal_probs, dtype=np.float64)
        p_rn = p_rn / np.maximum(np.sum(p_rn, axis=-1, keepdims=True), 1e-12)
        p_eff = p_eff / np.maximum(np.sum(p_eff, axis=-1, keepdims=True), 1e-12)
        p_ens = 0.5 * (p_rn + p_eff)
        if self.ensemble_calibration_applied:
            p_ens = apply_probability_temperature(p_ens, self.ensemble_temperature)
        return p_ens

    def to_dict(self) -> Dict[str, Any]:
        return {
            "applied": self.calibrated,
            "resnet18_temperature": self.resnet18_temperature,
            "efficientnetb0_temperature": self.efficientnetb0_temperature,
            "ensemble_calibration_applied": self.ensemble_calibration_applied,
            "ensemble_temperature": self.ensemble_temperature,
            "ensemble_method": self.ensemble_method,
        }
