# WeldSight-Q — Quality-Aware Multi-Model Radiographic Weld Inspection

WeldSight-Q is a research-oriented, quality-aware radiographic weld inspection prototype built strictly around **three core deep-learning models**, supplemented by classical computer-vision image-quality assessment, probability calibration, dual-model disagreement analysis, Grad-CAM explainability, and the **Quality-Gated Selective Ensemble (QGSE)** decision engine.

> **Disclaimer:** WeldSight-Q is a research and screening prototype. Output states (`PREDICTION`, `POTENTIAL_DEFECT`, `HUMAN_REVIEW`) are automated screening indicators and **not** certified NDT pass/fail weld acceptance.

---

## 1. Core Models (Strictly 3)

| # | Model | Framework | Artifact | Input Contract | Responsibility |
|---|---|---|---|---|---|
| 1 | **ResNet18** | PyTorch | `models/resnet18/best_resnet18.pth` | `(B, 3, 224, 224)` RGB, ImageNet norm | 4-class weld defect classification + Grad-CAM (`layer4[-1].conv2`) |
| 2 | **EfficientNetB0** | TensorFlow / Keras | `classifier_efficientnetb0_v1.keras` | `(B, 227, 227, 1)` grayscale `[0, 255]` | Independent 4-class classification + pre-softmax logits + Grad-CAM (`top_activation`) |
| 3 | **U-Net (EfficientNetB0 encoder)** | TensorFlow / Keras | `segmentation_unet_v2.keras` | `(B, 224, 224, 1)` grayscale `[0, 255]` | Weakly supervised foreground defect probability map & consistency evidence (not a voting classifier) |

Canonical class order across all adapters: `['crack', 'lack_of_penetration', 'no_defect', 'porosity']`.

---

## 2. Project Structure

```text
WeldSight-Q/
├── backend/
│   ├── adapters/           # ResNet18Adapter, EfficientNetAdapter, UNetSegmentationAdapter
│   ├── api/                # FastAPI routes & Pydantic schemas
│   ├── calibration/        # CalibrationManager (temperature scaling, ECE, Brier, NLL)
│   ├── database/           # SQLite schema & InspectionRepository audit trail
│   ├── decision_engine/    # ModelDisagreementAnalyzer & SelectiveDecisionEngine (QGSE)
│   ├── explainability/     # GradCAMExplainer & U-Net overlay renderers
│   ├── preprocessing/      # Image ingestion, validation & model-specific pipelines
│   ├── quality/            # Classical CV ImageQualityAnalyzer (Q=[blur, contrast, noise, brightness, res])
│   ├── reporting/          # InspectionReportService (JSON, Markdown, HTML reports)
│   ├── tests/              # Unit, smoke, and FastAPI integration tests
│   ├── config.py
│   ├── main.py             # FastAPI app + static UI serving
│   └── service.py          # Unified sequential inspection orchestrator
├── frontend/               # Unified 3-tab Inspection Workbench UI (HTML5 / CSS / ES6 + Canvas)
├── models/                 # ResNet18 extracted weights + EfficientNetB0 & U-Net metadata
├── experiments/            # Caching, calibration, E1-E8 runners & JSON outputs
├── configs/                # default_config.json (validation-fitted calibration & thresholds)
├── reports/                # architecture_and_methodology.md, evaluation_report.md, figures/
├── requirements.txt
└── README.md
```

---

## 3. Component Status Matrix

| Component | Status | Verification Notes |
|---|---|---|
| Existing model checkpoints & `RIAWELC-RS v1.0.0` audit | **Existing and verified** | Shapes, `[0, 255]` vs `[0, 1]` scaling, class order, and 6 test source radiographs verified |
| Core Modules (`A–E`), `CalibrationManager`, `QGSE`, SQLite, FastAPI, 7-page UI | **Newly implemented and tested** | All `9/9` smoke and FastAPI integration tests passed (`backend.tests.test_api_integration` + `backend.tests.test_smoke`) |
| Experiments `E1, E2, E3, E4, E5, E6, E7, E8` | **Newly implemented and tested** | Executed across full validation (`3,572`) and official test (`2,729`) splits, including all 13 `E5` controlled degradation conditions |
| External GDXray cross-dataset benchmark | **Proposed future work** | GDXray dataset not bundled locally; requires aligned patch extraction |

---

## 4. Installation & Execution Guide

### Prerequisites
- Python 3.11+ (Windows or Linux/Kaggle; CUDA GPU recommended for PyTorch/TF on Linux)
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

### Run the Backend + Inspection Workbench UI
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000/` in a browser. API documentation is available at `http://127.0.0.1:8000/docs`.

### Key API Endpoints
- `POST /api/inspect` — Single-radiograph screening (`file`, `include_gradcam`, `include_segmentation`)
- `POST /api/inspect/batch` — Batch radiograph screening
- `GET /api/inspection/history` — Filterable SQLite audit trail
- `GET /api/inspection/{inspection_id}` — Full inspection record
- `GET /api/inspection/{inspection_id}/report?format=json|markdown|html` — Exportable report
- `PATCH /api/inspection/{inspection_id}/review` — Record human inspector review decision
- `GET /api/models/status` — Live status & contracts of the 3 core models
- `GET /api/models/compare` — E1–E3 test evaluation & per-radiograph breakdown
- `GET /api/analytics/summary` — Live DB stats + E4–E8 research analytics

### Reproducing Experiments & Tests
```bash
# 1. Cache validation & test model outputs (sequential subprocess stages)
python experiments/run_cache_inference.py --stage all

# 2. Fit validation calibration & QGSE thresholds, then run E1-E4, E6-E8 on test
python experiments/run_experiments.py

# 3. Run E5 controlled degradation robustness (ResNet18 + EfficientNetB0)
python experiments/run_robustness.py --stage all

# 4. Run unit, smoke & integration tests
python -m unittest backend/tests/test_smoke.py -v
python -m unittest backend/tests/test_api_integration.py -v
```

---

## 5. Research & Engineering Limitations

1. **Test Population Size:** `RIAWELC-RS` testing (`2,729` patches) originates from only **6 source radiographs**.
2. **Weakly Supervised Segmentation:** U-Net outputs reflect Grad-CAM pseudo-labels, not expert-annotated pixel masks.
3. **NumPy/PyArrow Compatibility Note:** Environment has `numpy 2.4.6` with `pyarrow 13.0.0`; `backend/` guards against the non-fatal `pyarrow` import warning during Keras startup. For clean environments, pin `numpy<2` or `pyarrow>=16`.
4. **No Certification:** Not a substitute for qualified Level II/III NDT inspectors or radiographic acceptance codes.
