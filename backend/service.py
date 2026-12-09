"""Unified WeldSight-Q inspection orchestrator managing all three models sequentially."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Import TensorFlow before PyTorch on Windows so _pywrap_tensorflow_common.dll initializes cleanly.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
try:
    import numpy as _np
    if _np.__version__.startswith("2.") and "pyarrow" not in sys.modules:
        sys.modules["pyarrow"] = None  # type: ignore[assignment]
except Exception:
    pass
import tensorflow as _tf  # noqa: F401
try:
    _tf.config.threading.set_intra_op_parallelism_threads(2)
    _tf.config.threading.set_inter_op_parallelism_threads(1)
except Exception:
    pass

from backend.adapters.efficientnet_adapter import EfficientNetAdapter
from backend.adapters.resnet18_adapter import CANONICAL_CLASSES, ResNet18Adapter
from backend.adapters.unet_adapter import SegmentationOutput, UNetSegmentationAdapter
from backend.calibration.manager import CalibrationManager
from backend.config import load_config, resolve_project_path
from backend.database.repository import InspectionRepository
from backend.decision_engine.disagreement import ModelDisagreementAnalyzer
from backend.decision_engine.qgse import SelectiveDecisionEngine
from backend.explainability.gradcam import GradCAMExplainer
from backend.preprocessing.pipelines import ingest_image_bytes
from backend.quality.analyzer import ImageQualityAnalyzer
from backend.reporting.report_service import InspectionReportService


class WeldSightService:
    """Coordinates ingestion, quality analysis, sequential 3-model inference, Grad-CAM, QGSE, and persistence."""

    def __init__(self, config_path: Path | str | None = None):
        self.cfg = load_config(config_path)

        m_cfg = self.cfg["models"]
        self.resnet = ResNet18Adapter(
            checkpoint_path=resolve_project_path(m_cfg["resnet18"]["checkpoint_path"]),
            model_version=m_cfg["resnet18"]["version"],
        )
        self.effnet = EfficientNetAdapter(
            checkpoint_path=resolve_project_path(m_cfg["efficientnetb0"]["checkpoint_path"]),
            model_version=m_cfg["efficientnetb0"]["version"],
            image_size=int(m_cfg["efficientnetb0"]["input_size"][0]),
        )
        self.unet = UNetSegmentationAdapter(
            checkpoint_path=resolve_project_path(m_cfg["unet"]["checkpoint_path"]),
            model_version=m_cfg["unet"]["version"],
            image_size=int(m_cfg["unet"]["input_size"][0]),
            mask_threshold=float(m_cfg["unet"].get("mask_threshold", 0.5)),
        )

        self.quality_analyzer = ImageQualityAnalyzer(self.cfg.get("quality_thresholds", {}))
        cal_cfg = self.cfg.get("calibration", {})
        self.calibration = CalibrationManager(
            resnet18_temperature=float(cal_cfg.get("resnet18_temperature", 1.0)),
            efficientnetb0_temperature=float(cal_cfg.get("efficientnetb0_temperature", 1.0)),
            calibrated=bool(cal_cfg.get("calibrated", False)),
        )
        self.disagreement_analyzer = ModelDisagreementAnalyzer()
        self.decision_engine = SelectiveDecisionEngine(self.cfg.get("qgse", {}))
        self.gradcam = GradCAMExplainer()

        rt_cfg = self.cfg.get("runtime", {})
        self.repo = InspectionRepository(resolve_project_path(rt_cfg.get("db_path", "runtime_data/weldsight_q.db")))
        self.reporter = InspectionReportService(resolve_project_path(rt_cfg.get("artifacts_dir", "runtime_data/inspections")))
        self.experiments_dir = resolve_project_path("experiments")

    def warmup_models(self) -> Dict[str, Any]:
        """Load all three core models sequentially and report availability."""
        for adapter in (self.resnet, self.effnet, self.unet):
            try:
                adapter.ensure_loaded()
            except Exception:
                pass
        return self.get_models_status()

    def get_models_status(self) -> Dict[str, Any]:
        return {
            "core_model_count": 3,
            "sequential_inference": bool(self.cfg.get("runtime", {}).get("sequential_inference", True)),
            "calibration": {
                "applied": self.calibration.calibrated,
                "resnet18_temperature": self.calibration.resnet18_temperature,
                "efficientnetb0_temperature": self.calibration.efficientnetb0_temperature,
            },
            "models": [
                self.resnet.status(),
                self.effnet.status(),
                self.unet.status(),
            ],
        }

    def inspect_bytes(
        self,
        raw_bytes: bytes,
        filename: str,
        include_gradcam: bool = True,
        include_segmentation: bool = True,
    ) -> Dict[str, Any]:
        """Execute full WeldSight-Q screening pipeline on an uploaded image."""
        t_start = time.perf_counter()

        # Module A: Image ingestion & preservation
        radiograph = ingest_image_bytes(raw_bytes, filename, self.cfg)

        # Module B: Non-neural image-quality assessment
        quality = self.quality_analyzer.analyze(radiograph.grayscale_uint8)

        # Module C: Sequential dual-model classification
        resnet_out = self.resnet.predict(radiograph)
        effnet_out = self.effnet.predict(radiograph)

        # Stage 3: Validation-fitted temperature scaling
        rn_cal_vec = self.calibration.calibrate_resnet18(resnet_out.logits)
        eff_cal_vec = self.calibration.calibrate_efficientnet(effnet_out.logits)
        rn_cal_probs = {c: float(rn_cal_vec[i]) for i, c in enumerate(CANONICAL_CLASSES)}
        eff_cal_probs = {c: float(eff_cal_vec[i]) for i, c in enumerate(CANONICAL_CLASSES)}

        # Stage 4: Disagreement & uncertainty
        disagreement = self.disagreement_analyzer.analyze(rn_cal_vec, eff_cal_vec)

        # Module D: Independent U-Net segmentation (supporting evidence)
        seg_out: SegmentationOutput | None = None
        if include_segmentation:
            try:
                seg_out = self.unet.predict(radiograph)
            except Exception as exc:
                seg_out = SegmentationOutput(
                    model_name="UNet-EfficientNetB0",
                    framework="TensorFlow/Keras",
                    model_version=self.unet.model_version,
                    device=self.unet.device_str,
                    available=False,
                    mask_threshold=self.unet.mask_threshold,
                    foreground_area_fraction=0.0,
                    peak_probability=0.0,
                    mean_probability=0.0,
                    p95_probability=0.0,
                    connected_components=0,
                    bounding_boxes=[],
                    inference_time_ms=0.0,
                    weak_supervision_disclaimer=f"Segmentation failed: {exc}",
                )

        # Module E: Explainability (Grad-CAM)
        g_rn = None
        g_eff = None
        if include_gradcam:
            rn_idx = int(rn_cal_vec.argmax())
            eff_idx = int(eff_cal_vec.argmax())
            g_rn = self.gradcam.explain_resnet18(self.resnet, radiograph, target_class_index=rn_idx)
            g_eff = self.gradcam.explain_efficientnet(self.effnet, radiograph, target_class_index=eff_idx)

        # Stage 5 & 6: Quality-Gated Selective Ensemble decision
        qgse_decision = self.decision_engine.evaluate(
            quality=quality,
            disagreement=disagreement,
            segmentation=seg_out,
            calibration_applied=self.calibration.calibrated,
        )

        # Save visual artifacts and structured report
        artifacts = self.reporter.save_visual_artifacts(
            radiograph=radiograph,
            gradcam_resnet=g_rn,
            gradcam_effnet=g_eff,
            segmentation=seg_out,
        )
        total_ms = (time.perf_counter() - t_start) * 1000.0

        report = self.reporter.build_report(
            radiograph=radiograph,
            quality=quality,
            resnet_raw=resnet_out,
            resnet_cal_probs=rn_cal_probs,
            effnet_raw=effnet_out,
            effnet_cal_probs=eff_cal_probs,
            calibration=self.calibration,
            disagreement=disagreement,
            segmentation=seg_out,
            gradcam_resnet=g_rn,
            gradcam_effnet=g_eff,
            qgse_decision=qgse_decision,
            artifacts=artifacts,
            total_pipeline_ms=total_ms,
        )
        self.repo.save_inspection(report)
        return report

    def _load_experiment_json(self, rel_path: str) -> Dict[str, Any] | None:
        path = self.experiments_dir / rel_path
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return None

    def get_model_comparison(self) -> Dict[str, Any]:
        """Return verified model comparison metrics from baseline & calibration experiments."""
        baseline = self._load_experiment_json("baseline/baseline_comparison.json")
        calibration = self._load_experiment_json("calibration/calibration_summary.json")
        resnet_official = self._load_experiment_json("../models/resnet18/test_metrics.json")
        return {
            "dataset": "RIAWELC-RS v1.0.0",
            "test_population_limitation": (
                "Official test split contains 2,729 patches derived from only 6 source radiographs "
                "(RRT-22R, RRT-29R, RRT-30R, RRT-42R, RRT-90R, RRT-98R). Results cannot prove broad "
                "cross-machine or cross-factory generalization."
            ),
            "baseline_comparison": baseline,
            "calibration_summary": calibration,
            "resnet18_training_notebook_metrics": resnet_official,
        }

    def get_analytics_summary(self) -> Dict[str, Any]:
        """Return combined live inspection stats + verified E1-E8 experimental research results."""
        return {
            "live_database": self.repo.get_summary_stats(),
            "calibration": self._load_experiment_json("calibration/calibration_summary.json"),
            "robustness": self._load_experiment_json("robustness/robustness_results.json"),
            "selective_prediction": self._load_experiment_json("selective_prediction/qgse_evaluation.json"),
            "baseline": self._load_experiment_json("baseline/baseline_comparison.json"),
            "quality_distribution": self._load_experiment_json("calibration/quality_thresholds_analysis.json"),
            "config_thresholds": {
                "quality_thresholds": self.cfg.get("quality_thresholds"),
                "qgse": self.cfg.get("qgse"),
                "calibration": self.cfg.get("calibration"),
            },
        }
