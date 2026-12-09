"""FastAPI integration tests for WeldSight-Q endpoints and SQLite audit trail."""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import PROJECT_ROOT, load_config
from backend.main import create_app


def _sample_radiograph_bytes() -> tuple[str, bytes]:
    zip_path = PROJECT_ROOT / "riawelc-rs-dataset.zip"
    with zipfile.ZipFile(zip_path) as zf:
        name = next(n for n in zf.namelist() if n.endswith(".png") and "/testing/crack/" in n)
        return Path(name).name, zf.read(name)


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

    def test_01_health_and_model_status(self):
        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertTrue(r_health.json()["models_loaded"])

        r_status = self.client.get("/api/models/status")
        self.assertEqual(r_status.status_code, 200)
        data = r_status.json()
        self.assertEqual(data["core_model_count"], 3)
        self.assertEqual(len(data["models"]), 3)
        self.assertTrue(all(m["loaded"] for m in data["models"]))

    def test_02_single_inspect_history_review_and_reports(self):
        fname, raw = _sample_radiograph_bytes()
        r = self.client.post("/api/inspect", files={"file": (fname, raw, "image/png")})
        self.assertEqual(r.status_code, 200, r.text)
        rep = r.json()
        insp_id = rep["inspection_id"]
        self.assertIn(rep["qgse_decision"]["decision_state"], ("PREDICTION", "POTENTIAL_DEFECT", "HUMAN_REVIEW"))
        for key in ("original", "unet_overlay", "gradcam_resnet18_overlay", "gradcam_effnet_overlay"):
            self.assertIn(key, rep["artifacts"])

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
            json={"status": "approved", "reviewer_notes": "Verified by integration test."},
        )
        self.assertEqual(r_rev.status_code, 200)
        self.assertEqual(r_rev.json()["human_review_status"], "approved")

        r_md = self.client.get(f"/api/inspection/{insp_id}/report?format=markdown")
        self.assertEqual(r_md.status_code, 200)
        self.assertIn("WeldSight-Q Radiographic Screening Report", r_md.text)

        r_html = self.client.get(f"/api/inspection/{insp_id}/report?format=html")
        self.assertEqual(r_html.status_code, 200)
        self.assertIn("<html", r_html.text)

    def test_03_reject_invalid_upload_and_batch_partial(self):
        r_bad = self.client.post("/api/inspect", files={"file": ("corrupt.png", b"corrupt-bytes", "image/png")})
        self.assertEqual(r_bad.status_code, 400)

        fname, raw = _sample_radiograph_bytes()
        r_batch = self.client.post(
            "/api/inspect/batch?include_gradcam=false&include_segmentation=true",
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

    def test_04_compare_analytics_and_frontend(self):
        r_cmp = self.client.get("/api/models/compare")
        self.assertEqual(r_cmp.status_code, 200)
        cmp_data = r_cmp.json()
        self.assertIn("baseline_comparison", cmp_data)

        r_ana = self.client.get("/api/analytics/summary")
        self.assertEqual(r_ana.status_code, 200)

        r_cfg = self.client.get("/api/config")
        self.assertEqual(r_cfg.status_code, 200)
        self.assertIn("qgse", r_cfg.json())

        # History search, defect filter, and sorting
        r_hist_q = self.client.get("/api/inspection/history?search=WSQ-&sort_by=combined_confidence&sort_dir=desc")
        self.assertEqual(r_hist_q.status_code, 200)
        self.assertGreaterEqual(r_hist_q.json()["total"], 1)

        r_ui = self.client.get("/")
        self.assertEqual(r_ui.status_code, 200)
        self.assertIn("WeldSight-Q", r_ui.text)


if __name__ == "__main__":
    unittest.main()
