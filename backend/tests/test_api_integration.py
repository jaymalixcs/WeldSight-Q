"""FastAPI integration tests for WeldSight-Q endpoints, CORS, validation, and SQLite audit trail."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import PROJECT_ROOT, load_config
from backend.main import create_app


def _sample_radiograph_bytes() -> tuple[str, bytes]:
    zip_path = PROJECT_ROOT / "riawelc-rs-dataset.zip"
    with zipfile.ZipFile(zip_path) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".png") and "/testing/crack/" in n)
        return Path(name).name, zf.read(name)


def _png_bytes(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((h, w), 128, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


class TestWeldSightAPIIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        tmp_dir = Path(cls._tmp.name)
        cfg = load_config()
        cfg["runtime"]["db_path"] = str(tmp_dir / "test_wsq.db")
        cfg["runtime"]["artifacts_dir"] = str(tmp_dir / "artifacts")
        cfg_path = tmp_dir / "test_config.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        app = create_app(warmup=True, config_path=cfg_path)
        cls._client_cm = TestClient(app)
        cls.client = cls._client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._client_cm.__exit__(None, None, None)
        cls._tmp.cleanup()

    def test_01_health_model_status_and_cors(self):
        r_health = self.client.get("/api/health", headers={"Origin": "http://localhost:8000"})
        self.assertEqual(r_health.status_code, 200)
        self.assertTrue(r_health.json()["models_loaded"])
        self.assertEqual(r_health.headers.get("access-control-allow-origin"), "http://localhost:8000")

        # Disallowed origin does not receive wildcard or echo CORS header
        r_evil = self.client.get("/api/health", headers={"Origin": "https://evil.example.com"})
        self.assertEqual(r_evil.status_code, 200)
        self.assertIsNone(r_evil.headers.get("access-control-allow-origin"))

        r_status = self.client.get("/api/models/status")
        self.assertEqual(r_status.status_code, 200)
        data = r_status.json()
        self.assertEqual(data["core_model_count"], 3)
        self.assertEqual(len(data["models"]), 3)
        self.assertTrue(all(m["loaded"] for m in data["models"]))
        self.assertIn("patch-level", data["patch_contract"].lower())

    def test_02_single_inspect_history_audit_review_and_reports(self):
        fname, raw = _sample_radiograph_bytes()
        r = self.client.post("/api/inspect", files={"file": (fname, raw, "image/png")})
        self.assertEqual(r.status_code, 200, r.text)
        rep = r.json()
        insp_id = rep["inspection_id"]
        dec = rep["qgse_decision"]
        self.assertIn(dec["decision_state"], ("PREDICTION", "POTENTIAL_DEFECT", "HUMAN_REVIEW"))
        self.assertIn(dec["decision_category"], ("ACCEPTED PREDICTION", "HUMAN REVIEW REQUIRED"))
        self.assertIn("decision_explanation", dec)
        self.assertIn("gate_statuses", dec)
        for gate in ("quality", "calibration", "confidence", "agreement", "stability", "domain_shift", "segmentation"):
            self.assertIn(dec["gate_statuses"][gate], ("PASSED", "FAILED", "NOT EVALUATED", "UNAVAILABLE"))
        self.assertIn("two_stage", dec)
        self.assertIn("stage_a_defect_probability", dec["two_stage"])
        self.assertIn("domain_shift", rep)
        self.assertTrue(rep["domain_shift"]["available"])
        self.assertIn(rep["domain_shift"]["risk_level"], ("low", "moderate", "high"))
        self.assertTrue(rep["stability"]["available"])
        self.assertIn("per_class_prob_deltas", rep["stability"])
        self.assertEqual(len(rep["stability"]["perturbations"]), 4)
        for key in ("original", "unet_overlay", "gradcam_resnet18_overlay", "gradcam_effnet_overlay"):
            self.assertIn(key, rep["artifacts"])

        orig_ai_class = dec["displayed_class"]

        r_get = self.client.get(f"/api/inspection/{insp_id}")
        self.assertEqual(r_get.status_code, 200)
        self.assertEqual(r_get.json()["inspection_id"], insp_id)

        r_hist = self.client.get("/api/inspection/history")
        self.assertEqual(r_hist.status_code, 200)
        self.assertGreaterEqual(r_hist.json()["total"], 1)

        r_art = self.client.get(rep["artifacts"]["original"])
        self.assertEqual(r_art.status_code, 200)
        self.assertTrue(r_art.headers["content-type"].startswith("image/"))

        r_rev = self.client.patch(
            f"/api/inspection/{insp_id}/review",
            json={
                "human_review_status": "approved",
                "reviewer_name": "Inspector A",
                "reviewer_decision": "confirmed_defect",
                "reviewer_notes": "Verified by integration test.",
            },
        )
        self.assertEqual(r_rev.status_code, 200)
        rev_data = r_rev.json()
        self.assertEqual(rev_data["human_review_status"], "approved")
        self.assertEqual(rev_data["reviewer_name"], "Inspector A")
        self.assertEqual(rev_data["reviewer_decision"], "confirmed_defect")
        self.assertIsNotNone(rev_data["reviewed_at_utc"])
        # Original AI prediction must remain immutable
        self.assertEqual(rev_data["qgse_decision"]["displayed_class"], orig_ai_class)

        r_md = self.client.get(f"/api/inspection/{insp_id}/report?format=markdown")
        self.assertEqual(r_md.status_code, 200)
        self.assertIn("WeldSight-Q Radiographic Screening Report", r_md.text)

        r_html = self.client.get(f"/api/inspection/{insp_id}/report?format=html")
        self.assertEqual(r_html.status_code, 200)
        self.assertIn("<html", r_html.text)

    def test_03_reject_invalid_upload_oversized_traversal_and_batch_partial(self):
        # Corrupt/invalid magic bytes
        r_bad = self.client.post("/api/inspect", files={"file": ("corrupt.png", b"corrupt-bytes", "image/png")})
        self.assertEqual(r_bad.status_code, 400)

        # Oversized full radiograph (>512x512)
        r_big = self.client.post("/api/inspect", files={"file": ("full.png", _png_bytes(800, 800), "image/png")})
        self.assertEqual(r_big.status_code, 400)
        self.assertIn("patch-level", r_big.json()["detail"].lower())

        # Path traversal inspection ID blocked cleanly
        r_trav = self.client.get("/api/inspection/..%2Fetc%2Fpasswd")
        self.assertIn(r_trav.status_code, (400, 404))

        fname, raw = _sample_radiograph_bytes()
        r_batch = self.client.post(
            "/api/inspect/batch?include_gradcam=false&include_segmentation=false&include_stability=false",
            files=[
                ("files", (fname, raw, "image/png")),
                ("files", ("bad.png", b"invalid", "image/png")),
            ],
        )
        self.assertEqual(r_batch.status_code, 200)
        b = r_batch.json()
        self.assertEqual(b["total_files"], 2)
        self.assertEqual(b["succeeded"], 1)
        self.assertEqual(b["failed"], 1)
        rep_batch = b["results"][0]["report"]
        self.assertEqual(rep_batch["qgse_decision"]["gate_statuses"]["segmentation"], "NOT EVALUATED")
        self.assertEqual(rep_batch["qgse_decision"]["gate_statuses"]["stability"], "NOT EVALUATED")

    def test_04_compare_analytics_and_frontend(self):
        r_cmp = self.client.get("/api/models/compare")
        self.assertEqual(r_cmp.status_code, 200)
        cmp_data = r_cmp.json()
        self.assertIn("baseline_comparison", cmp_data)

        r_ana = self.client.get("/api/analytics/summary")
        self.assertEqual(r_ana.status_code, 200)
        ana = r_ana.json()
        self.assertIn("class_counts", ana["live_database"])
        self.assertIn("class_review_rates", ana["live_database"])

        r_cfg = self.client.get("/api/config")
        self.assertEqual(r_cfg.status_code, 200)
        self.assertIn("qgse", r_cfg.json())
        self.assertNotIn("defect_min_confidence", r_cfg.json()["qgse"])

        r_hist_q = self.client.get("/api/inspection/history?search=WSQ-&sort_by=combined_confidence&sort_dir=desc")
        self.assertEqual(r_hist_q.status_code, 200)
        self.assertGreaterEqual(r_hist_q.json()["total"], 1)

        r_ui = self.client.get("/")
        self.assertEqual(r_ui.status_code, 200)
        self.assertIn("WeldSight-Q", r_ui.text)


if __name__ == "__main__":
    unittest.main()
