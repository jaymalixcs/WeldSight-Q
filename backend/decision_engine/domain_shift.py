"""Patch-level DomainShiftAnalyzer using ResNet18 avgpool (512-d) and EfficientNetB0 gap (1280-d) distances."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np

PATCH_DOMAIN_SHIFT_SCOPE_NOTE = (
    "Patch-level embedding distance indicator relative to RIAWELC-RS training-only reference statistics; "
    "does not identify source radiograph ID."
)


@dataclass
class DomainShiftResult:
    """Patch-level out-of-distribution / domain-shift risk assessment."""

    available: bool
    status: str                 # low_shift | moderate_shift | high_shift | unavailable
    risk_level: str             # low | moderate | high | unavailable
    shift_score: float | None
    resnet18_distance: float | None
    efficientnetb0_distance: float | None
    resnet18_z_score: float | None
    efficientnetb0_z_score: float | None
    resnet18_cosine_distance: float | None
    efficientnetb0_cosine_distance: float | None
    warn_threshold: float | None
    high_threshold: float | None
    is_high_shift: bool
    reference_source: str
    scope_note: str
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DomainShiftAnalyzer:
    """
    Lightweight patch-level domain-shift indicator comparing test-time embeddings
    against RIAWELC-RS training-only reference statistics (whitened L2 Mahalanobis-like
    distance, validation-calibrated z-scores, and nearest training-class cosine distance).
    """

    def __init__(self, reference_stats_path: Path | str | None = None, cfg: Dict[str, Any] | None = None):
        self.cfg = cfg or {}
        self.reference_stats_path = Path(reference_stats_path) if reference_stats_path else None
        self.loaded = False
        self.load_error: str | None = None
        self.stats: Dict[str, Any] = {}
        if self.reference_stats_path is not None:
            self.load_reference(self.reference_stats_path)

    def load_reference(self, path: Path | str) -> bool:
        """Load training-only reference statistics from .npz or .json without failing startup if absent."""
        p = Path(path)
        self.reference_stats_path = p
        if not p.exists():
            self.loaded = False
            self.load_error = f"Domain-shift reference stats not found: {p}"
            self.stats = {}
            return False

        try:
            if p.suffix.lower() == ".json":
                with open(p, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self.stats = {
                    k: (np.asarray(v, dtype=np.float64) if isinstance(v, list) else v)
                    for k, v in raw.items()
                }
            else:
                with np.load(p, allow_pickle=False) as npz:
                    self.stats = {
                        k: (npz[k].item() if npz[k].ndim == 0 else np.asarray(npz[k], dtype=np.float64))
                        for k in npz.files
                    }
            self.loaded = True
            self.load_error = None
            return True
        except Exception as exc:
            self.loaded = False
            self.load_error = str(exc)
            self.stats = {}
            return False

    @staticmethod
    def _compute_distance(
        vec: np.ndarray,
        mean: np.ndarray,
        whitening: np.ndarray | None = None,
        inv_cov: np.ndarray | None = None,
        std: np.ndarray | None = None,
    ) -> float:
        diff = vec - mean
        if whitening is not None and whitening.ndim == 2 and whitening.shape[0] == len(vec):
            proj = diff @ whitening
            return float(np.linalg.norm(proj))
        if inv_cov is not None and inv_cov.ndim == 2 and inv_cov.shape[0] == len(vec):
            val = float(diff @ inv_cov @ diff)
            return float(np.sqrt(max(val, 0.0) / max(1, len(vec))))
        if std is not None:
            denom = np.maximum(std, 1e-4)
            z = diff / denom
            return float(np.sqrt(np.mean(z * z)))
        return float(np.linalg.norm(diff) / np.sqrt(max(1, len(vec))))

    @staticmethod
    def _nearest_cosine_distance(vec: np.ndarray, class_means: np.ndarray | None) -> float | None:
        if class_means is None or class_means.ndim != 2 or class_means.shape[1] != len(vec):
            return None
        v_norm = np.linalg.norm(vec)
        if v_norm <= 1e-12:
            return None
        v_unit = vec / v_norm
        cm_norms = np.linalg.norm(class_means, axis=1, keepdims=True)
        cm_unit = class_means / np.maximum(cm_norms, 1e-12)
        sims = cm_unit @ v_unit
        return float(max(0.0, 1.0 - float(np.max(sims))))

    def analyze(
        self,
        resnet_embedding: np.ndarray | None = None,
        effnet_embedding: np.ndarray | None = None,
    ) -> DomainShiftResult:
        """Score a single patch's embedding distance relative to training-only reference stats."""
        if not self.loaded or not self.stats:
            return DomainShiftResult(
                available=False,
                status="unavailable",
                risk_level="unavailable",
                shift_score=None,
                resnet18_distance=None,
                efficientnetb0_distance=None,
                resnet18_z_score=None,
                efficientnetb0_z_score=None,
                resnet18_cosine_distance=None,
                efficientnetb0_cosine_distance=None,
                warn_threshold=None,
                high_threshold=None,
                is_high_shift=False,
                reference_source="Unavailable",
                scope_note=PATCH_DOMAIN_SHIFT_SCOPE_NOTE,
                reason=self.load_error or "Training reference embedding statistics are not loaded.",
            )

        rn_dist: float | None = None
        eff_dist: float | None = None
        rn_z: float | None = None
        eff_z: float | None = None
        rn_cos: float | None = None
        eff_cos: float | None = None

        rn_mean = self.stats.get("rn_mean", self.stats.get("resnet18_mean"))
        rn_whitening = self.stats.get("rn_whitening")
        rn_std = self.stats.get("rn_std", self.stats.get("resnet18_std"))
        rn_inv_cov = self.stats.get("rn_inv_cov", self.stats.get("resnet18_inv_cov"))
        rn_class_means = self.stats.get("rn_class_means")
        if resnet_embedding is not None and rn_mean is not None:
            vec_rn = np.asarray(resnet_embedding, dtype=np.float64).reshape(-1)
            rn_dist = self._compute_distance(vec_rn, rn_mean, rn_whitening, rn_inv_cov, rn_std)
            rn_cos = self._nearest_cosine_distance(vec_rn, rn_class_means)
            if "rn_dist_mean" in self.stats and "rn_dist_std" in self.stats:
                rn_ref_mu = float(self.stats["rn_dist_mean"])
                rn_ref_sd = max(float(self.stats["rn_dist_std"]), 1e-6)
                rn_z = (rn_dist - rn_ref_mu) / rn_ref_sd

        eff_mean = self.stats.get("eff_mean", self.stats.get("efficientnetb0_mean"))
        eff_whitening = self.stats.get("eff_whitening")
        eff_std = self.stats.get("eff_std", self.stats.get("efficientnetb0_std"))
        eff_inv_cov = self.stats.get("eff_inv_cov", self.stats.get("efficientnetb0_inv_cov"))
        eff_class_means = self.stats.get("eff_class_means")
        if effnet_embedding is not None and eff_mean is not None:
            vec_eff = np.asarray(effnet_embedding, dtype=np.float64).reshape(-1)
            eff_dist = self._compute_distance(vec_eff, eff_mean, eff_whitening, eff_inv_cov, eff_std)
            eff_cos = self._nearest_cosine_distance(vec_eff, eff_class_means)
            if "eff_dist_mean" in self.stats and "eff_dist_std" in self.stats:
                eff_ref_mu = float(self.stats["eff_dist_mean"])
                eff_ref_sd = max(float(self.stats["eff_dist_std"]), 1e-6)
                eff_z = (eff_dist - eff_ref_mu) / eff_ref_sd

        z_parts = [v for v in (rn_z, eff_z) if v is not None]
        d_parts = [v for v in (rn_dist, eff_dist) if v is not None]
        if not d_parts:
            return DomainShiftResult(
                available=False,
                status="unavailable",
                risk_level="unavailable",
                shift_score=None,
                resnet18_distance=None,
                efficientnetb0_distance=None,
                resnet18_z_score=None,
                efficientnetb0_z_score=None,
                resnet18_cosine_distance=None,
                efficientnetb0_cosine_distance=None,
                warn_threshold=None,
                high_threshold=None,
                is_high_shift=False,
                reference_source=str(self.stats.get("reference_source", self.reference_stats_path)),
                scope_note=PATCH_DOMAIN_SHIFT_SCOPE_NOTE,
                reason="No matching embedding vectors were available for domain-shift scoring.",
            )

        # Primary @stats contract: combined_score = 0.5 * (z_rn + z_eff) when whitening & dist stats exist
        if z_parts and (rn_whitening is not None or eff_whitening is not None or "moderate_threshold" in self.stats):
            shift_score = float(np.mean(z_parts))
        else:
            shift_score = float(np.mean(d_parts))

        warn_thr = float(
            self.stats.get(
                "moderate_threshold",
                self.stats.get("warn_threshold", self.cfg.get("warn_threshold", 1.35)),
            )
        )
        high_thr = float(
            self.stats.get("high_threshold", self.cfg.get("high_threshold", 1.65))
        )

        if shift_score >= high_thr:
            status = "high_shift"
            risk_level = "high"
            is_high = True
            reason = (
                f"Patch domain-shift score ({shift_score:.3f}) exceeds high threshold "
                f"({high_thr:.3f}, val p99) relative to RIAWELC-RS training features."
            )
        elif shift_score >= warn_thr:
            status = "moderate_shift"
            risk_level = "moderate"
            is_high = False
            reason = (
                f"Patch domain-shift score ({shift_score:.3f}) is moderately elevated "
                f"(>= {warn_thr:.3f}, < {high_thr:.3f}) relative to RIAWELC-RS training features."
            )
        else:
            status = "low_shift"
            risk_level = "low"
            is_high = False
            reason = (
                f"Patch domain-shift score ({shift_score:.3f} < {warn_thr:.3f}) is consistent with "
                "the RIAWELC-RS training feature distribution."
            )

        return DomainShiftResult(
            available=True,
            status=status,
            risk_level=risk_level,
            shift_score=round(shift_score, 5),
            resnet18_distance=round(rn_dist, 5) if rn_dist is not None else None,
            efficientnetb0_distance=round(eff_dist, 5) if eff_dist is not None else None,
            resnet18_z_score=round(rn_z, 4) if rn_z is not None else None,
            efficientnetb0_z_score=round(eff_z, 4) if eff_z is not None else None,
            resnet18_cosine_distance=round(rn_cos, 5) if rn_cos is not None else None,
            efficientnetb0_cosine_distance=round(eff_cos, 5) if eff_cos is not None else None,
            warn_threshold=round(warn_thr, 5),
            high_threshold=round(high_thr, 5),
            is_high_shift=is_high,
            reference_source=str(
                self.stats.get(
                    "reference_source",
                    self.reference_stats_path.name if self.reference_stats_path else "train_reference_stats",
                )
            ),
            scope_note=PATCH_DOMAIN_SHIFT_SCOPE_NOTE,
            reason=reason,
        )
