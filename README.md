# WeldSight-Q — Quality-Aware Multi-Model Radiographic Weld Inspection

**Research Title:** *WeldSight-Q: A Stability-Aware, Uncertainty-Calibrated Selective Inspection Framework for Weld Radiographs*

**WeldSight-Q** is a reproducible, full-stack **patch-level** radiographic weld inspection prototype built strictly around **three core deep-learning models** (`ResNet18`, `EfficientNetB0`, `U-Net`) on **RIAWELC-RS v1.0.0**, integrated with classical non-neural image-quality assessment (`Q`), validation-fitted temperature calibration, dual-classifier disagreement (`JSD`), mild perturbation stability, training-only embedding domain-shift risk scoring, two-stage `P(defect)` screening with candidate class sets, Grad-CAM explainability, and the **Quality-Gated Selective Ensemble (QGSE)**.

> **Patch-Level Scope & Responsible Screening Notice:** WeldSight-Q v1 currently supports **patch-level radiographic inspection** (`64..512 px`, `<= 10 MB`); full uncropped weld-strip radiography is not yet validated. Output categories (`ACCEPTED PREDICTION` [`PREDICTION`, `POTENTIAL_DEFECT`] and `HUMAN REVIEW REQUIRED` [`HUMAN_REVIEW`]) are research screening indicators and do **not** constitute certified industrial ASME, ISO, or AWS pass/fail weld acceptance.

---

## 1. Key Capabilities

- **Patch Ingestion, Magic-Byte & Dimension Guards (`backend/preprocessing/pipelines.py`):** Validates magic bytes, extensions (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`), size (`<= 10 MB`), and patch dimensions (`64..512 px`) while preserving untouched original radiographs (`original.png`) and SHA-256 checksums.
- **Classical Image-Quality Assessment (`Q` Vector — `backend/quality/analyzer.py`):** Non-neural OpenCV/NumPy measurement `Q = [blur_laplacian_var, contrast_std, noise_sigma, brightness_mean, resolution_min_dim]` plus clipping/exposure flags tuned solely on `RIAWELC-RS` validation data (`N=3,572`).
- **Strictly 3 Sequential Deep-Learning Models (`ModelRegistry` — `models/asset_manifest.json`):**
  1. **ResNet18** (`PyTorch`, `42.719 MB`): `(B, 3, 224, 224)` RGB `[0,1]` ImageNet-normalized $\rightarrow$ 4-class logits + `512-d` `avgpool` embedding (`models/resnet18/best_resnet18.pth`).
  2. **EfficientNetB0** (`TF/Keras`, `44.318 MB`): `(B, 227, 227, 1)` grayscale `[0.0, 255.0]` $\rightarrow$ 4-class probabilities + `1,280-d` `gap` pre-softmax logits (`classifier_efficientnetb0_v1.keras`).
  3. **U-Net (EfficientNetB0 encoder)** (`TF/Keras`, `98.068 MB`): `(B, 224, 224, 1)` grayscale `[0.0, 255.0]` $\rightarrow$ weakly supervised foreground pseudo-mask (`segmentation_unet_v2.keras`), serving strictly as **supporting visual evidence** rather than a third classifier vote or hard decision gate.
- **Reliability, Domain-Shift & Selective Engine (`QGSE` — `backend/decision_engine/`):**
  - Validation-fitted individual temperature scaling + optional post-ensemble calibration (`CalibrationManager`).
  - Inter-classifier disagreement (`models_agree`, base-2 `JSD`, Shannon entropy, margin).
  - 4-perturbation stability (`PerturbationStabilityAnalyzer`: `0.90x` contrast, `sigma=4` noise, `3x3` blur, `+12` brightness) with per-class probability deltas & plain-English `instability_reason`.
  - Patch-level domain-shift indicator (`DomainShiftAnalyzer`) relative to training-only reference embeddings (`experiments/domain_shift/train_reference_stats.npz`).
  - Two-stage screening (`Stage A P(defect)` + `Stage B` subtype & candidate class chips) and explicit **4-State Gate Matrix** (`PASSED`, `FAILED`, `NOT EVALUATED`, `UNAVAILABLE`).
- **Light-First Industrial Workstation UI (`frontend/` — 7 Views, Zero External CDNs):**
  - `Inspection Workbench`, `Detailed Radiograph Viewer` (zoom/pan, synchronized compare, opacity/contrast controls, Grad-CAM/U-Net disclaimers, plain-English decision explanation, two-stage & 4-state gates, immutable AI verdict + `reviewer_name`/`reviewer_decision` audit form, JSON/Markdown/HTML exports), `Inspection History`, `Model Performance` (Track A & Track B), `Research Analytics` (E1–E12 matched coverage, RRT-30R shift, Group-CV CIs, two-stage & ablation charts), `Model Configuration`, and `Settings`.
- **Complete Learning & Presentation Package:** Beginner-friendly docs ([`docs/00_START_HERE.md`](docs/00_START_HERE.md) through [`docs/14_VIVA_AND_INTERVIEW_QUESTIONS.md`](docs/14_VIVA_AND_INTERVIEW_QUESTIONS.md), plus offline interactive [`docs/04_CORE_COMPUTER_VISION_EXPLAINED.html`](docs/04_CORE_COMPUTER_VISION_EXPLAINED.html) covering 39 concepts) and a standalone 16-slide offline HTML deck ([`presentation/index.html`](presentation/index.html)) with spoken script and cheat sheet.

---

## 2. Backend API Endpoints

- `GET /api/health` — Liveness, loaded model count & patch contract
- `POST /api/inspect` & `POST /api/inspect/batch` — Single & batch (`1..25`) patch inspection
- `GET /api/inspection/history` — Filterable, sortable, paginated SQLite audit log
- `GET /api/inspection/{inspection_id}` — Saved inspection JSON payload
- `GET /api/inspection/{inspection_id}/report?format=json|markdown|html` — Exportable inspection report
- `PATCH /api/inspection/{inspection_id}/review` — Human review audit update (`reviewer_name`, `reviewer_decision`, `human_review_status`, `reviewer_notes`)
- `GET /api/models/status` & `GET /api/models/compare` — Model contracts, baselines, Track B grouped CV & `RRT-30R` shift
- `GET /api/analytics/summary` — Live SQLite telemetry + offline E1–E12 research benchmarks
- `GET /api/config` — Read-only system thresholds & configuration

---

## 3. Project Folder Structure

```text
WeldSight-Q/
├── backend/
│   ├── adapters/           # ModelRegistry + ResNet18, EfficientNetB0 & U-Net adapters
│   ├── api/                # FastAPI routes & Pydantic schemas
│   ├── calibration/        # CalibrationManager (individual + ensemble temperature scaling)
│   ├── database/           # SQLite schema & InspectionRepository audit trail
│   ├── decision_engine/    # disagreement.py, stability.py, domain_shift.py, qgse.py
│   ├── explainability/     # GradCAMExplainer & U-Net overlay renderers
│   ├── preprocessing/      # Magic-byte/patch validation & isolated 3-model pipelines
│   ├── quality/            # Classical CV ImageQualityAnalyzer (non-neural)
│   ├── reporting/          # InspectionReportService (JSON, Markdown, printable HTML)
│   ├── tests/              # Automated unittest smoke, QGSE scenario & API integration tests
│   ├── config.py
│   ├── logging_config.py
│   ├── main.py             # FastAPI app (restricted CORS, static UI + API)
│   └── service.py          # Sequential TF-first + PyTorch orchestrator
├── configs/
│   └── default_config.json # Validation-fitted calibration & frozen QGSE thresholds
├── docs/                   # 00_CURRENT_PROJECT_AUDIT.md, 00_START_HERE.md -> 14_VIVA_AND_INTERVIEW_QUESTIONS.md + HTML
├── experiments/            # Offline benchmarks E1-E12, domain_shift/, cv/, selective_prediction/
├── frontend/               # Light-first workstation UI (HTML5 / CSS / vanilla JS + Canvas)
├── models/                 # asset_manifest.json, resnet18 checkpoint & metadata
├── presentation/           # Standalone 16-slide HTML deck, speaker_script.md, cheat sheet
├── reports/                # Evaluation reports & generated matplotlib figures
├── sample_test_images/     # 16 real RIAWELC-RS test PNGs (4 per class) ready for immediate upload
├── .env.example            # Environment variable configuration template (CORS, limits, paths)
├── .gitignore              # Excludes weights (*.pth, *.keras), full dataset zip, runtime DB & caches
├── Dockerfile              # Container build recipe
├── PROJECT_COMPLETION_REPORT.md
├── requirements.txt        # Pinned Python dependencies
└── README.md
```

---

## 4. Dataset (`RIAWELC-RS v1.0.0`) & Limitations

- **Single Dataset:** [RIAWELC-RS v1.0.0](https://github.com/thfmn/riawelc-rs/releases/tag/v1.0.0) (`21,964` unique `227x227` grayscale `L` patches across `crack`, `lack_of_penetration`, `no_defect`, `porosity`; `29` disjoint source radiograph groups parsed on first underscore including `bam5` in validation).
- **Official Disjoint Splits Preserved (Track A):** Training `15,663` (15 groups) | Validation `3,572` (8 groups) | Testing `2,729` (only **6 source radiographs**: `RRT-22R`, `RRT-29R`, `RRT-30R`, `RRT-42R`, `RRT-90R`, `RRT-98R`).
- **Known Limitations:**
  1. **Patch-level only & small test population:** Only `6` test source radiographs exist, with sharp performance drop on unseen film `RRT-30R` (`lack_of_penetration -> crack` shift). Full-strip radiographs and physical millimeter sizing (no IQI scale) are unsupported.
  2. **Weakly supervised U-Net:** `segmentation_unet_v2.keras` was trained on Grad-CAM pseudo-masks (not expert pixel annotations) and serves strictly as supporting visual evidence.
  3. **No NDT Certification:** Research screening prototype only — never replaces qualified ASME/ISO/AWS human inspectors.

---

## 5. Installation & Execution

### Prerequisites
- Python `3.11+`
- Place the 3 required model checkpoints at their configured paths if starting from a clean clone (excluded from Git/ZIP):
  - `models/resnet18/best_resnet18.pth` (`42.719 MB`)
  - `classifier_efficientnetb0_v1.keras` (`44.318 MB`)
  - `segmentation_unet_v2.keras` (`98.068 MB`)

### Setup & Launch
```powershell
pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000/`** (or **`http://127.0.0.1:8000/docs`** for OpenAPI docs) and upload patch images from `sample_test_images/`.

### Running Tests & Presentations
```powershell
# Fast QGSE scenario unit tests
python -u -m unittest backend.tests.test_qgse_scenarios -v

# Full smoke & real-model FastAPI integration suite
python -u -m unittest backend.tests.test_smoke backend.tests.test_api_integration -v
```
- **Presentation Slides:** Open [`presentation/index.html`](presentation/index.html) directly in any browser (offline, 16 slides, zero external dependencies).
- **Beginner Guide:** Start with [`docs/00_START_HERE.md`](docs/00_START_HERE.md) or open [`docs/04_CORE_COMPUTER_VISION_EXPLAINED.html`](docs/04_CORE_COMPUTER_VISION_EXPLAINED.html).
