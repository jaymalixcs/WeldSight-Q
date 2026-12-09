"""Smoke and unit tests for WeldSight-Q core components."""

from __future__ import annotations

import io
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.adapters.efficientnet_adapter import EfficientNetAdapter
from backend.adapters.resnet18_adapter import CANONICAL_CLASSES, ResNet18Adapter
from backend.adapters.unet_adapter import UNetSegmentationAdapter
from backend.calibration.manager import (
    CalibrationManager,
    apply_temperature,
    compute_calibration_metrics,
)
from backend.config import PROJECT_ROOT, load_config, resolve_project_path
from backend.decision_engine.disagreement import ModelDisagreementAnalyzer
from backend.decision_engine.qgse import SelectiveDecisionEngine
from backend.preprocessing.pipelines import (
    ImageIngestionError,
    ingest_image_bytes,
    preprocess_for_efficientnet,
    preprocess_for_resnet18,
    preprocess_for_unet,
)
from backend.quality.analyzer import ImageQualityAnalyzer


def _make_png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


class TestWeldSightCoreSmoke(unittest.TestCase):
    def test_ingestion_validation_and_rejection(self):
        cfg = load_config()
        arr = np.full((227, 227), 128, dtype=np.uint8)
        rad = ingest_image_bytes(_make_png_bytes(arr), "sample.png", cfg)
        self.assertEqual(rad.width, 227)
        self.assertEqual(rad.height, 227)
        self.assertEqual(rad.grayscale_uint8.shape, (227, 227))
        self.assertTrue(rad.inspection_id.startswith("WSQ-"))

        with self.assertRaises(ImageIngestionError):
            ingest_image_bytes(b"not-an-image", "bad.png", cfg)

        with self.assertRaises(ImageIngestionError):
            ingest_image_bytes(_make_png_bytes(arr), "bad.exe", cfg)

        small = np.full((32, 32), 120, dtype=np.uint8)
        with self.assertRaises(ImageIngestionError):
            ingest_image_bytes(_make_png_bytes(small), "tiny.png", cfg)

    def test_model_specific_preprocessing_contracts(self):
        cfg = load_config()
        arr = np.linspace(0, 255, 227 * 227, dtype=np.uint8).reshape(227, 227)
        rad = ingest_image_bytes(_make_png_bytes(arr), "grad.png", cfg)

        t_rn = preprocess_for_resnet18(rad)
        self.assertEqual(tuple(t_rn.shape), (1, 3, 224, 224))

        a_eff = preprocess_for_efficientnet(rad)
        self.assertEqual(a_eff.shape, (1, 227, 227, 1))
        self.assertEqual(a_eff.dtype, np.float32)
        self.assertGreater(float(a_eff.max()), 200.0)

        a_unet = preprocess_for_unet(rad)
        self.assertEqual(a_unet.shape, (1, 224, 224, 1))
        self.assertEqual(a_unet.dtype, np.float32)
        self.assertGreater(float(a_unet.max()), 200.0)

    def test_quality_analyzer_detects_degradations(self):
        qa = ImageQualityAnalyzer(
            {
                "blur_laplacian_var_poor": 15.0,
                "blur_laplacian_var_acceptable": 35.0,
                "contrast_std_poor": 2.5,
                "contrast_std_acceptable": 6.0,
                "noise_sigma_poor": 12.0,
                "noise_sigma_acceptable": 6.0,
                "brightness_mean_low": 35.0,
                "brightness_mean_high": 220.0,
                "clipping_fraction_poor": 0.15,
                "min_resolution": 112,
            }
        )
        rng = np.random.default_rng(7)
        clean = np.full((227, 227), 130, dtype=np.uint8)
        cv2.line(clean, (20, 113), (200, 113), 40, 2)
        cv2.circle(clean, (110, 90), 8, 210, -1)
        q_clean = qa.analyze(clean)
        self.assertEqual(len(q_clean.quality_vector), 5)
        self.assertIn(q_clean.quality_label, ("Good", "Acceptable"))

        noisy = np.clip(clean.astype(np.float32) + rng.normal(0, 30, clean.shape), 0, 255).astype(np.uint8)
        q_noisy = qa.analyze(noisy)
        self.assertGreater(q_noisy.noise_sigma, q_clean.noise_sigma)
        self.assertEqual(q_noisy.quality_label, "Poor")

        dark = np.clip(clean.astype(np.float32) - 125, 0, 255).astype(np.uint8)
        q_dark = qa.analyze(dark)
        self.assertEqual(q_dark.exposure_status, "underexposed")
        self.assertEqual(q_dark.quality_label, "Poor")

    def test_calibration_and_disagreement_and_qgse(self):
        rng = np.random.default_rng(42)
        logits = rng.normal(0, 3.0, size=(200, 4))
        y_true = logits.argmax(axis=1)
        flip = rng.random(200) < 0.15
        y_true[flip] = (y_true[flip] + 1) % 4

        t_opt = CalibrationManager.fit_temperature(logits, y_true)
        self.assertTrue(0.15 <= t_opt <= 10.0)
        m_before = compute_calibration_metrics(apply_temperature(logits, 1.0), y_true)
        m_after = compute_calibration_metrics(apply_temperature(logits, t_opt), y_true)
        self.assertLessEqual(m_after.nll, m_before.nll + 1e-6)

        dis = ModelDisagreementAnalyzer()
        agree = dis.analyze([0.02, 0.94, 0.02, 0.02], [0.03, 0.91, 0.03, 0.03])
        self.assertTrue(agree.models_agree)
        self.assertTrue(0.0 <= agree.jensen_shannon_divergence < 0.05)

        conflict = dis.analyze([0.90, 0.05, 0.03, 0.02], [0.02, 0.03, 0.90, 0.05])
        self.assertFalse(conflict.models_agree)
        self.assertGreater(conflict.jensen_shannon_divergence, 0.3)

        qa = ImageQualityAnalyzer()
        clean = np.full((227, 227), 130, dtype=np.uint8)
        cv2.line(clean, (20, 113), (200, 113), 40, 2)
        q_res = qa.analyze(clean)

        qgse = SelectiveDecisionEngine({"min_calibrated_confidence": 0.70, "min_probability_margin": 0.25})
        dec_conflict = qgse.evaluate(q_res, conflict, segmentation=None)
        self.assertEqual(dec_conflict.decision_state, "HUMAN_REVIEW")
        self.assertTrue(dec_conflict.requires_human_review)

    def test_real_three_model_smoke_inference(self):
        cfg = load_config()
        zip_path = PROJECT_ROOT / "riawelc-rs-dataset.zip"
        if not zip_path.exists():
            self.skipTest("riawelc-rs-dataset.zip not present")

        with zipfile.ZipFile(zip_path) as zf:
            sample_name = next(n for n in zf.namelist() if n.endswith(".png") and "/validation/porosity/" in n)
            raw = zf.read(sample_name)

        rad = ingest_image_bytes(raw, Path(sample_name).name, cfg)

        rn = ResNet18Adapter(resolve_project_path(cfg["models"]["resnet18"]["checkpoint_path"]))
        eff = EfficientNetAdapter(resolve_project_path(cfg["models"]["efficientnetb0"]["checkpoint_path"]))
        unet = UNetSegmentationAdapter(resolve_project_path(cfg["models"]["unet"]["checkpoint_path"]))

        out_rn = rn.predict(rad)
        out_eff = eff.predict(rad)
        out_seg = unet.predict(rad)

        self.assertIn(out_rn.predicted_class, CANONICAL_CLASSES)
        self.assertAlmostEqual(sum(out_rn.probabilities.values()), 1.0, places=3)
        self.assertIn(out_eff.predicted_class, CANONICAL_CLASSES)
        self.assertAlmostEqual(sum(out_eff.probabilities.values()), 1.0, places=3)
        self.assertTrue(out_seg.available)
        self.assertIsNotNone(out_seg.prob_map)
        self.assertEqual(out_seg.prob_map.shape, (224, 224))


if __name__ == "__main__":
    unittest.main()
