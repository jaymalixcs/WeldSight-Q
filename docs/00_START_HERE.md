# Start Here — Complete Beginner's Guide to WeldSight-Q

Welcome to **WeldSight-Q: A Stability-Aware, Uncertainty-Calibrated Selective Inspection Framework for Weld Radiographs**.

This guide assumes you are a B.Tech CSE / AI-ML student or newcomer to Computer Vision and explains how every folder, model, research script, and UI view in this repository fits together from scratch.

---

## 1. What Problem Does WeldSight-Q Solve?

In manufacturing (pipelines, bridges, pressure vessels), metal parts are joined by **welding**. Internal flaws inside solid steel cannot be seen with the naked eye, so technicians take **industrial X-ray photographs** (**radiographs**).

WeldSight-Q screens cropped weld X-ray patches (`227x227`-scale regions matching `RIAWELC-RS`) across four categories:

| Category | Plain-English Meaning | Why It Matters |
|---|---|---|
| `crack` | A thin, sharp fracture in the weld metal | Can propagate under stress and cause structural failure |
| `lack_of_penetration` | The weld metal did not fuse completely into the joint root | Creates a weak structural seam |
| `no_defect` | Sound weld region (within patch dataset limits) | Clean screening region |
| `porosity` | Small trapped gas bubbles (dark circular pockets) | Reduces weld strength if excessive |

Reading hundreds of noisy, low-contrast X-ray patches causes human fatigue. Rather than forcing an AI to emit overconfident guesses on every scan, **WeldSight-Q** acts as a **transparent screening assistant** that:
1. Enforces **patch-level inspection scope** (`64..512 px`, magic-byte validated) and checks image quality `Q` without a 4th neural net.
2. Runs **two independent classifiers** (`ResNet18` and `EfficientNetB0`) plus **one weakly supervised spatial aid** (`U-Net`).
3. Applies validation-fitted **temperature scaling** so probabilities are calibrated rather than overconfident.
4. Checks **dual-model disagreement (`JSD`)**, **perturbation stability** (4 mild transforms), and **patch-level domain-shift risk** (distance from training embeddings).
5. Computes **Two-Stage Screening** (`P(defect)` vs. subtype + **Candidate Class Chips**) and emits an explicit **4-State Gate Matrix** (`PASSED`, `FAILED`, `NOT EVALUATED`, `UNAVAILABLE`).
6. Outputs an honest verdict with plain-English `decision_explanation`: **`ACCEPTED PREDICTION`** (`PREDICTION` / `POTENTIAL_DEFECT`) or **`HUMAN REVIEW REQUIRED`** (`HUMAN_REVIEW`).

> **Critical Scope & Safety Rule:** WeldSight-Q v1 currently supports **patch-level radiographic inspection** (full-radiograph inspection is not yet validated). It is strictly a **research and screening prototype** — never certified ASME, ISO, or AWS pass/fail weld acceptance.

---

## 2. The Strictly Three Core AI Models

| # | Model File | Disk Size | Framework | Role | How It Works (Simple Version) |
|---|---|---|---|---|---|
| 1 | `models/resnet18/best_resnet18.pth` | `42.719 MB` | PyTorch | **Classifier 1** | Resizes to `224x224` RGB (`[0,1]` + ImageNet normalization); outputs 4 logits + `512-d` `avgpool` embedding. |
| 2 | `classifier_efficientnetb0_v1.keras` | `44.318 MB` | TF / Keras | **Classifier 2** | Keeps native `227x227` grayscale `[0.0, 255.0]`; outputs 4 probabilities + `1,280-d` `gap` pre-softmax logits. |
| 3 | `segmentation_unet_v2.keras` | `98.068 MB` | TF / Keras | **Visual Localizer** | Outputs `(224, 224)` foreground defect map. Trained on weak Grad-CAM pseudo-masks — used strictly as **supporting visual evidence**, not a classifier vote or hard gate. |

---

## 3. Repository Tour — What Every Folder & File Does

```text
WeldSight-Q/
├── backend/                     # FastAPI Python backend (API + AI pipeline)
│   ├── adapters/                # Strictly 3 model adapters + ModelRegistry
│   ├── api/                     # FastAPI HTTP routes & Pydantic schemas
│   ├── calibration/             # Temperature scaling + individual/ensemble calibration metrics
│   ├── database/                # SQLite schema & InspectionRepository audit trail
│   ├── decision_engine/         # disagreement.py, stability.py, domain_shift.py, qgse.py
│   ├── explainability/          # ResNet18 & EfficientNetB0 Grad-CAM + U-Net overlay renderers
│   ├── preprocessing/           # Magic-byte/patch validation & isolated 3-model pipelines
│   ├── quality/                 # Classical OpenCV image-quality vector Q (non-neural)
│   ├── reporting/               # JSON, Markdown, and printable HTML inspection reports
│   ├── tests/                   # Automated smoke, scenario, & API integration tests (unittest)
│   ├── config.py                # Config & environment variable loader
│   ├── logging_config.py        # Structured logging setup
│   ├── main.py                  # FastAPI entrypoint (restricted CORS, static UI + API)
│   └── service.py               # Sequential TF-first + PyTorch inspection orchestrator
├── configs/
│   └── default_config.json      # Validation-fitted calibration, quality, stability & QGSE config
├── docs/                        # Complete documentation & learning roadmap (00 to 14 + HTML)
│   └── prompts/                 # Archived project specification prompts
├── experiments/                 # Offline benchmarks E1-E12, domain_shift/, cv/, selective_prediction/
├── frontend/                    # Light-first Industrial Precision UI (HTML, CSS, vanilla JS + Canvas)
├── models/
│   ├── asset_manifest.json      # SHA-256 checksums, byte sizes, and 29-group RIAWELC-RS inventory
│   ├── resnet18/                # Trained PyTorch checkpoint & training history
│   ├── efficientnetb0/          # Model metadata JSON
│   └── unet/                    # Model metadata JSON
├── presentation/                # Standalone 16-slide HTML deck, speaker script & cheat sheet
├── reports/                     # Evaluation markdown reports & matplotlib figures
├── sample_test_images/          # 16 real RIAWELC-RS test PNGs (4 per class) ready for upload
├── .env.example                 # Environment configuration template (CORS, limits, paths)
├── .gitignore                   # Excludes weights (*.pth, *.keras), dataset zip, runtime DB & caches
├── Dockerfile                   # Reproducible container build recipe
├── PROJECT_COMPLETION_REPORT.md # Honest verification & status report
├── README.md                    # Main project overview & quickstart
└── requirements.txt             # Pinned Python dependencies
```

---

## 4. Recommended Step-by-Step Learning Path

1. **Inspect Project Audit & Scope:** [00_CURRENT_PROJECT_AUDIT.md](00_CURRENT_PROJECT_AUDIT.md)
2. **Understand What We Built & Why:** [01_PRODUCT_OVERVIEW.md](01_PRODUCT_OVERVIEW.md)
3. **Learn Computer Vision From Zero (All 39 Concepts):** [04_CORE_COMPUTER_VISION_EXPLAINED.md](04_CORE_COMPUTER_VISION_EXPLAINED.md) or open [04_CORE_COMPUTER_VISION_EXPLAINED.html](04_CORE_COMPUTER_VISION_EXPLAINED.html) directly in your browser (works offline!).
4. **Trace One Patch Through the System:** [02_SYSTEM_ARCHITECTURE.md](02_SYSTEM_ARCHITECTURE.md) and [03_END_TO_END_WORKFLOW.md](03_END_TO_END_WORKFLOW.md)
5. **Deep-Dive Into Models & Dataset:** [05_MODEL_ARCHITECTURE_GUIDE.md](05_MODEL_ARCHITECTURE_GUIDE.md) and [06_DATASET_AND_PREPROCESSING.md](06_DATASET_AND_PREPROCESSING.md)
6. **Master Reliability Science & XAI:** [07_RELIABILITY_AND_QGSE.md](07_RELIABILITY_AND_QGSE.md), [08_EXPLAINABLE_AI.md](08_EXPLAINABLE_AI.md), and [10_RESEARCH_CONTRIBUTION_AND_NOVELTY.md](10_RESEARCH_CONTRIBUTION_AND_NOVELTY.md)
7. **Review Empirical Experiments (Track A + Track B):** [09_RESEARCH_METHODOLOGY.md](09_RESEARCH_METHODOLOGY.md)
8. **Integrate, Run & Prepare Your Viva:** [11_API_REFERENCE.md](11_API_REFERENCE.md), [12_SETUP_AND_TROUBLESHOOTING.md](12_SETUP_AND_TROUBLESHOOTING.md), [13_GLOSSARY.md](13_GLOSSARY.md), and [14_VIVA_AND_INTERVIEW_QUESTIONS.md](14_VIVA_AND_INTERVIEW_QUESTIONS.md)
9. **Present the Work:** Open `presentation/index.html` alongside `presentation/speaker_script.md` and `presentation/presentation_cheat_sheet.md`.

---

## 5. Quick Run Command

From the project root (`WeldSight-Q/`):

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000`** in your browser and drag any PNG from `sample_test_images/` onto the Inspection Workbench.
