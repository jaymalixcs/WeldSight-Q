"""Comprehensive deterministic tests for all 10 QGSE scenarios, security, calibration, and DB audit."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from backend.adapters.resnet18_adapter import ResNet18Adapter
from backend.adapters.efficientnet_adapter import EfficientNetAdapter
from backend.adapters.unet_adapter import SegmentationOutput, UNetSegmentationAdapter
from backend.calibration.manager import CalibrationManager, apply_temperature, compute_calibration_metrics
from backend.config import load_config
from backend.database.repository import InspectionRepository
from backend.decision_engine.disagreement import ModelDisagreementAnalyzer
from backend.decision_engine.domain_shift import DomainShiftAnalyzer, DomainShiftResult
from backend.decision_engine.qgse import GateStatus, QGSEDecision, SelectiveDecisionEngine
from backend.decision_engine.stability import PerturbationStabilityAnalyzer, generate_mild_perturbations
from backend.preprocessing.pipelines import (
    PATCH_CONTRACT_NOTICE,
    ImageIngestionError,
    ingest_image_bytes,
    sanitize_filename,
    validate_inspection_id,
)
from backend.quality.analyzer import ImageQualityAnalyzer, ImageQualityResult


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _clean_quality() -> ImageQualityResult:
    qa = ImageQualityAnalyzer(load_config()["quality_thresholds"])
    img = np.full((227, 227), 130, dtype=np.uint8)
    cv2.line(img, (20, 113), (200, 113), 40, 2)
    cv2.circle(img, (110, 90), 8, 210, -1)
    return qa.analyze(img)


def _stable_result(orig_rn: np.ndarray, orig_eff: np.ndarray) -> object:
    stab = PerturbationStabilityAnalyzer(max_flip_rate=0.25, max_mean_jsd=0.06)
    names = [n for n, _ in generate_mild_perturbations(np.full((227, 227), 120, dtype=np.uint8))]
    rn_p = np.tile(orig_rn, (4, 1))
    eff_p = np.tile(orig_eff, (4, 1))
    return stab.evaluate_from_probs(orig_rn, orig_eff, names, rn_p, eff_p)


def _low_shift_result() -> DomainShiftResult:
    return DomainShiftResult(
        available=True,
        status="low_shift",
        risk_level="low",
        shift_score=-0.15,
        resnet18_distance=0.90,
        efficientnetb0_distance=0.94,
        resnet18_z_score=-0.2,
        efficientnetb0_z_score=-0.1,
        resnet18_cosine_distance=0.05,
        efficientnetb0_cosine_distance=0.06,
        warn_threshold=1.65,
        high_threshold=2.33,
        is_high_shift=False,
        reference_source="unit_test_train_ref",
        scope_note="Patch-level indicator.",
        reason="In-distribution patch.",
    )


def _available_seg(fg_area: float = 0.04, peak: float = 0.85) -> SegmentationOutput:
    return SegmentationOutput(
        model_name="UNet-EfficientNetB0",
        framework="TensorFlow/Keras",
        model_version="unet-v2",
        device="cpu",
        available=True,
        mask_threshold=0.5,
        foreground_area_fraction=fg_area,
        peak_probability=peak,
        mean_probability=0.05,
        p95_probability=0.35,
        connected_components=1,
        bounding_boxes=[[20, 20, 30, 30]],
        inference_time_ms=10.0,
        weak_supervision_disclaimer="Supporting visual pseudo-mask only.",
    )


class TestTenQGSEScenarios(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.engine = SelectiveDecisionEngine(self.cfg["qgse"])
        self.dis_analyzer = ModelDisagreementAnalyzer()
        self.q_good = _clean_quality()
        self.ds_low = _low_shift_result()

    def test_scenario_01_high_conf_and_stable_accepted(self):
        # 1a: no_defect -> PREDICTION (ACCEPTED PREDICTION, requires_human_review=False)
        p_rn = np.array([0.02, 0.02, 0.94, 0.02])
        p_eff = np.array([0.02, 0.03, 0.93, 0.02])
        dis = self.dis_analyzer.analyze(p_rn, p_eff)
        stab = _stable_result(p_rn, p_eff)
        dec = self.engine.evaluate(
            self.q_good, dis, _available_seg(fg_area=0.002, peak=0.25),
            calibration_applied=True, stability=stab, domain_shift=self.ds_low,
        )
        self.assertIsInstance(dec, QGSEDecision)
        self.assertEqual(dec.decision_state, "PREDICTION")
        self.assertEqual(dec.decision_category, "ACCEPTED PREDICTION")
        self.assertFalse(dec.requires_human_review)
        self.assertEqual(dec.gate_statuses["quality"], GateStatus.PASSED.value)
        self.assertEqual(dec.gate_statuses["stability"], GateStatus.PASSED.value)
        self.assertEqual(dec.gate_statuses["domain_shift"], GateStatus.PASSED.value)
        self.assertIn("accepted 'no_defect'", dec.decision_explanation)

        # 1b: defect (porosity) -> POTENTIAL_DEFECT (ACCEPTED PREDICTION, verification_recommended=True, requires_human_review=False)
        p_rn_d = np.array([0.02, 0.02, 0.02, 0.94])
        p_eff_d = np.array([0.02, 0.02, 0.04, 0.92])
        dis_d = self.dis_analyzer.analyze(p_rn_d, p_eff_d)
        dec_d = self.engine.evaluate(
            self.q_good, dis_d, _available_seg(fg_area=0.05, peak=0.88),
            calibration_applied=True, stability=_stable_result(p_rn_d, p_eff_d), domain_shift=self.ds_low,
        )
        self.assertEqual(dec_d.decision_state, "POTENTIAL_DEFECT")
        self.assertEqual(dec_d.decision_category, "ACCEPTED PREDICTION")
        self.assertFalse(dec_d.requires_human_review)
        self.assertTrue(dec_d.verification_recommended)
        self.assertGreater(dec_d.two_stage["stage_a_defect_probability"], 0.95)

    def test_scenario_02_model_disagreement(self):
        p_rn = np.array([0.90, 0.04, 0.03, 0.03])
        p_eff = np.array([0.03, 0.04, 0.90, 0.03])
        dis = self.dis_analyzer.analyze(p_rn, p_eff)
        dec = self.engine.evaluate(
            self.q_good, dis, _available_seg(), calibration_applied=True,
            stability=_stable_result(p_rn, p_eff), domain_shift=self.ds_low,
        )
        self.assertEqual(dec.decision_state, "HUMAN_REVIEW")
        self.assertTrue(dec.requires_human_review)
        self.assertEqual(dec.gate_statuses["agreement"], GateStatus.FAILED.value)
        self.assertIn("Model disagreement", dec.warnings)
        self.assertIn("Human review required because", dec.decision_explanation)

    def test_scenario_03_low_quality(self):
        qa = ImageQualityAnalyzer(self.cfg["quality_thresholds"])
        dark_noisy = np.full((227, 227), 10, dtype=np.uint8)
        q_bad = qa.analyze(dark_noisy)
        self.assertEqual(q_bad.quality_label, "Poor")

        p = np.array([0.02, 0.02, 0.94, 0.02])
        dis = self.dis_analyzer.analyze(p, p)
        dec = self.engine.evaluate(
            q_bad, dis, _available_seg(fg_area=0.001, peak=0.2), calibration_applied=True,
            stability=_stable_result(p, p), domain_shift=self.ds_low,
        )
        self.assertEqual(dec.decision_state, "HUMAN_REVIEW")
        self.assertEqual(dec.gate_statuses["quality"], GateStatus.FAILED.value)
        self.assertIn("Low image quality", dec.warnings)

    def test_scenario_04_unstable_prediction(self):
        p_rn = np.array([0.88, 0.05, 0.04, 0.03])
        p_eff = np.array([0.85, 0.06, 0.05, 0.04])
        names = [n for n, _ in generate_mild_perturbations(np.full((227, 227), 120, dtype=np.uint8))]
        flipped = np.array([
            [0.85, 0.05, 0.05, 0.05],
            [0.10, 0.78, 0.07, 0.05],
            [0.10, 0.75, 0.10, 0.05],
            [0.82, 0.08, 0.05, 0.05],
        ])
        stab = PerturbationStabilityAnalyzer(max_flip_rate=0.25, max_mean_jsd=0.06).evaluate_from_probs(
            p_rn, p_eff, names, flipped, flipped
        )
        self.assertFalse(stab.is_stable)
        self.assertEqual(stab.original_class, "crack")
        self.assertIn("crack", stab.per_class_prob_deltas)
        self.assertGreater(stab.mean_prob_variation, 0.1)
        self.assertIn("unstable", stab.instability_reason.lower())

        dis = self.dis_analyzer.analyze(p_rn, p_eff)
        dec = self.engine.evaluate(
            self.q_good, dis, _available_seg(), calibration_applied=True,
            stability=stab, domain_shift=self.ds_low,
        )
        self.assertEqual(dec.decision_state, "HUMAN_REVIEW")
        self.assertEqual(dec.gate_statuses["stability"], GateStatus.FAILED.value)
        self.assertIn("Unstable prediction", dec.warnings)

    def test_scenario_05_high_domain_shift(self):
        p = np.array([0.02, 0.02, 0.94, 0.02])
        dis = self.dis_analyzer.analyze(p, p)
        ds_high = DomainShiftResult(
            available=True,
            status="high_shift",
            risk_level="high",
            shift_score=2.45,
            resnet18_distance=2.3,
            efficientnetb0_distance=2.6,
            resnet18_z_score=4.5,
            efficientnetb0_z_score=5.0,
            resnet18_cosine_distance=0.42,
            efficientnetb0_cosine_distance=0.48,
            warn_threshold=1.65,
            high_threshold=2.33,
            is_high_shift=True,
            reference_source="unit_test_train_ref",
            scope_note="Patch-level indicator.",
            reason="Patch domain-shift score (2.450) exceeds high threshold (2.330, val p99).",
        )
        dec = self.engine.evaluate(
            self.q_good, dis, _available_seg(fg_area=0.001, peak=0.2), calibration_applied=True,
            stability=_stable_result(p, p), domain_shift=ds_high,
        )
        self.assertEqual(dec.decision_state, "HUMAN_REVIEW")
        self.assertEqual(dec.gate_statuses["domain_shift"], GateStatus.FAILED.value)
        self.assertIn("High patch domain shift", dec.warnings)

    def test_scenario_06_crack_lop_candidate_ambiguity(self):
        p_rn = np.array([0.48, 0.44, 0.04, 0.04])
        p_eff = np.array([0.45, 0.47, 0.04, 0.04])
        dis = self.dis_analyzer.analyze(p_rn, p_eff)
        dec = self.engine.evaluate(
            self.q_good, dis, _available_seg(), calibration_applied=True,
            stability=_stable_result(p_rn, p_eff), domain_shift=self.ds_low,
        )
        self.assertEqual(dec.decision_state, "HUMAN_REVIEW")
        self.assertEqual(dec.two_stage["stage_a_screening"], "defect_suspected")
        self.assertGreater(dec.two_stage["stage_a_defect_probability"], 0.90)
        self.assertTrue(dec.two_stage["is_ambiguous_candidate_set"])
        self.assertIn("crack", dec.two_stage["candidate_classes"])
        self.assertIn("lack_of_penetration", dec.two_stage["candidate_classes"])
        self.assertIn("Crack / Lack of Penetration", dec.two_stage["ambiguity_summary"])

    def test_scenario_07_false_defect_to_no_defect_screen_guard(self):
        # Even if min_calibrated_confidence were 0.70, Stage A P(defect)=0.28 >= 0.25 blocks auto-clear
        p_rn = np.array([0.12, 0.10, 0.72, 0.06])
        p_eff = np.array([0.11, 0.11, 0.72, 0.06])
        dis = self.dis_analyzer.analyze(p_rn, p_eff)
        cfg_low_thr = dict(self.cfg["qgse"], min_calibrated_confidence=0.70)
        eng = SelectiveDecisionEngine(cfg_low_thr)
        dec = eng.evaluate(
            self.q_good, dis, _available_seg(fg_area=0.001, peak=0.2), calibration_applied=True,
            stability=_stable_result(p_rn, p_eff), domain_shift=self.ds_low,
        )
        self.assertEqual(dec.decision_state, "HUMAN_REVIEW")
        self.assertIn("Elevated defect screen probability", dec.warnings)

    def test_scenario_08_unet_unavailable_and_non_gating(self):
        p = np.array([0.02, 0.02, 0.94, 0.02])
        dis = self.dis_analyzer.analyze(p, p)
        unavail_seg = SegmentationOutput(
            model_name="UNet-EfficientNetB0",
            framework="TensorFlow/Keras",
            model_version="unet-v2",
            device="cpu",
            available=False,
            mask_threshold=0.5,
            foreground_area_fraction=0.0,
            peak_probability=0.0,
            mean_probability=0.0,
            p95_probability=0.0,
            connected_components=0,
            bounding_boxes=[],
            inference_time_ms=0.0,
            weak_supervision_disclaimer="Missing checkpoint",
        )
        dec = self.engine.evaluate(
            self.q_good, dis, unavail_seg, calibration_applied=True,
            stability=_stable_result(p, p), domain_shift=self.ds_low,
            segmentation_requested=True,
        )
        # Never report missing U-Net as PASSED, and keep classification unblocked when U-Net hard gate is disabled
        self.assertEqual(dec.gate_statuses["segmentation"], GateStatus.UNAVAILABLE.value)
        self.assertEqual(dec.segmentation_consistency, "unavailable")
        self.assertEqual(dec.decision_state, "PREDICTION")

        # When segmentation_requested=False -> NOT EVALUATED
        dec_skip = self.engine.evaluate(
            self.q_good, dis, None, calibration_applied=True,
            stability=_stable_result(p, p), domain_shift=self.ds_low,
            segmentation_requested=False,
        )
        self.assertEqual(dec_skip.gate_statuses["segmentation"], GateStatus.NOT_EVALUATED.value)

    def test_scenario_09_invalid_upload_magic_bytes_oversized_and_16bit(self):
        # Invalid magic bytes disguised as .png
        with self.assertRaises(ImageIngestionError):
            ingest_image_bytes(b"MZ_FAKE_EXE_BYTES", "evil.png", self.cfg)

        # Valid PNG bytes named .jpg -> extension/magic mismatch rejected
        valid_png = _png_bytes(np.full((227, 227), 120, dtype=np.uint8))
        with self.assertRaises(ImageIngestionError):
            ingest_image_bytes(valid_png, "mismatch.jpg", self.cfg)

        # Oversized full radiograph (1024x1024 > 512x512 patch contract) rejected cleanly
        oversized = _png_bytes(np.full((1024, 1024), 120, dtype=np.uint8))
        with self.assertRaises(ImageIngestionError) as ctx:
            ingest_image_bytes(oversized, "full_radiograph.png", self.cfg)
        self.assertIn("patch-level", str(ctx.exception).lower())

        # Path traversal sanitization
        self.assertEqual(sanitize_filename("../../etc/passwd.png"), "passwd.png")
        with self.assertRaises(ImageIngestionError):
            validate_inspection_id("../escape")

        # 16-bit normalization preserves physical exposure (uniform 32768 -> ~127, not 0!)
        arr16_flat = np.full((227, 227), 32768, dtype=np.uint16)
        rad16 = ingest_image_bytes(_png_bytes(arr16_flat), "flat16.png", self.cfg)
        self.assertEqual(rad16.source_bit_depth, 16)
        self.assertAlmostEqual(float(rad16.grayscale_uint8.mean()), 127.0, delta=2.0)

        # Dark 16-bit radiograph stays dark (underexposed) instead of min-max stretched to 255
        arr16_dark = np.linspace(500, 1500, 227 * 227, dtype=np.uint16).reshape(227, 227)
        rad16_dark = ingest_image_bytes(_png_bytes(arr16_dark), "dark16.png", self.cfg)
        self.assertLess(float(rad16_dark.grayscale_uint8.max()), 15.0)

    def test_scenario_10_missing_checkpoint_no_dummy_fallback(self):
        rn = ResNet18Adapter(Path("nonexistent_model.pth"))
        with self.assertRaises(FileNotFoundError):
            rn.load()
        self.assertFalse(rn.loaded)

        eff = EfficientNetAdapter(Path("nonexistent_eff.keras"))
        with self.assertRaises(FileNotFoundError):
            eff.load()
        self.assertFalse(eff.loaded)

        unet = UNetSegmentationAdapter(Path("nonexistent_unet.keras"))
        with self.assertRaises(FileNotFoundError):
            unet.load()
        self.assertFalse(unet.loaded)

    def test_ensemble_calibration_and_domain_shift_analyzer_and_db_audit(self):
        # Ensemble calibration
        rng = np.random.default_rng(7)
        l_rn = rng.normal(0, 2.5, size=(120, 4))
        l_eff = rng.normal(0, 2.5, size=(120, 4))
        y = (l_rn + l_eff).argmax(axis=1)
        cm = CalibrationManager()
        summary = cm.fit_from_validation(l_rn, l_eff, y, fit_ensemble=True)
        self.assertTrue(cm.calibrated)
        self.assertTrue(cm.ensemble_calibration_applied)
        self.assertIn("ensemble_val_calibrated", summary)
        p_ens = cm.combine_ensemble(apply_temperature(l_rn[0], cm.resnet18_temperature), apply_temperature(l_eff[0], cm.efficientnetb0_temperature))
        self.assertAlmostEqual(float(p_ens.sum()), 1.0, places=5)

        # DomainShiftAnalyzer matching @stats whitening + z-score + cosine distance contract
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            ref_path = tmp_p / "train_ref.npz"
            rn_cm = np.eye(4, 512)
            eff_cm = np.eye(4, 1280)
            np.savez(
                ref_path,
                rn_mean=np.zeros(512),
                rn_whitening=np.eye(512),
                rn_class_means=rn_cm,
                rn_dist_mean=1.0,
                rn_dist_std=0.5,
                eff_mean=np.zeros(1280),
                eff_whitening=np.eye(1280),
                eff_class_means=eff_cm,
                eff_dist_mean=1.0,
                eff_dist_std=0.5,
                moderate_threshold=1.65,
                high_threshold=2.33,
                reference_source="test_train_only",
            )
            dsa = DomainShiftAnalyzer(ref_path)
            self.assertTrue(dsa.loaded)
            rn_in = np.zeros(512); rn_in[0] = 1.0
            eff_in = np.zeros(1280); eff_in[0] = 1.0
            res_low = dsa.analyze(rn_in, eff_in)
            self.assertFalse(res_low.is_high_shift)
            self.assertEqual(res_low.risk_level, "low")
            self.assertAlmostEqual(res_low.resnet18_cosine_distance, 0.0, places=5)
            res_high = dsa.analyze(np.full(512, 3.0), np.full(1280, 3.0))
            self.assertTrue(res_high.is_high_shift)
            self.assertEqual(res_high.risk_level, "high")

            # DB audit persistence without overwriting original AI prediction
            repo = InspectionRepository(tmp_p / "audit.db")
            p_rn = np.array([0.85, 0.05, 0.05, 0.05])
            p_eff = np.array([0.82, 0.08, 0.05, 0.05])
            dis = self.dis_analyzer.analyze(p_rn, p_eff)
            dec = self.engine.evaluate(self.q_good, dis, _available_seg(), stability=_stable_result(p_rn, p_eff), domain_shift=res_low)
            rec = {
                "inspection_id": "WSQ-20261210-000001-AAAABBBB",
                "timestamp_utc": "2026-12-10T00:00:00+00:00",
                "total_pipeline_ms": 42.0,
                "patch_contract": PATCH_CONTRACT_NOTICE,
                "image_metadata": {
                    "filename": "patch.png",
                    "sha256": "abc123",
                    "file_size_bytes": 1000,
                    "width": 227,
                    "height": 227,
                    "original_mode": "L",
                    "channels": 1,
                },
                "model_versions": {"resnet18": "rn-v1", "efficientnetb0": "eff-v1", "unet": "unet-v2"},
                "quality": self.q_good.to_dict(),
                "calibration": cm.to_dict(),
                "models": {
                    "resnet18": {"predicted_class": "crack", "confidence": 0.85, "probabilities": {"crack": 0.85, "lack_of_penetration": 0.05, "no_defect": 0.05, "porosity": 0.05}, "inference_time_ms": 10.0},
                    "efficientnetb0": {"predicted_class": "crack", "confidence": 0.82, "probabilities": {"crack": 0.82, "lack_of_penetration": 0.08, "no_defect": 0.05, "porosity": 0.05}, "inference_time_ms": 20.0},
                },
                "disagreement": dis.to_dict(),
                "stability": _stable_result(p_rn, p_eff).to_dict(),
                "domain_shift": res_low.to_dict(),
                "segmentation": _available_seg().to_summary_dict(),
                "qgse_decision": dec.to_dict(),
                "artifacts": {"original": "/artifacts/WSQ-20261210-000001-AAAABBBB/original.png"},
            }
            repo.save_inspection(rec)
            ok = repo.update_review_status(
                inspection_id="WSQ-20261210-000001-AAAABBBB",
                status="approved",
                reviewer_name="Dr. NDT",
                reviewer_decision="confirmed_crack",
                reviewer_notes="Verified linear crack.",
            )
            self.assertTrue(ok)
            loaded = repo.get_inspection("WSQ-20261210-000001-AAAABBBB")
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["reviewer_name"], "Dr. NDT")
            self.assertEqual(loaded["reviewer_decision"], "confirmed_crack")
            self.assertEqual(loaded["human_review_status"], "approved")
            self.assertIsNotNone(loaded["reviewed_at_utc"])
            # Original AI prediction preserved untouched
            self.assertEqual(loaded["qgse_decision"]["displayed_class"], "crack")
            self.assertEqual(loaded["models"]["resnet18"]["predicted_class"], "crack")

            stats = repo.get_summary_stats()
            self.assertIn("class_review_rates", stats)
            self.assertIn("domain_shift_counts", stats)
            self.assertIn("stability_counts", stats)


if __name__ == "__main__":
    unittest.main()
