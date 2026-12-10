# Setup, Execution & Troubleshooting Guide

## 1. Prerequisites

- **OS:** Windows 10/11 (verified on Windows 11 with Python `3.11`) or Linux/Docker (`Dockerfile` provided).
- **Python:** `3.11+`
- **Hardware:** NVIDIA GPU optional (`RTX 3050 4 GB` supported for PyTorch ResNet18; automatic CPU fallback included). Native Windows TensorFlow runs cleanly on CPU.
- **Required Model Checkpoints (Strictly 3, excluded from Git/ZIP due to size; SHA-256 verified in `models/asset_manifest.json`):**
  - `models/resnet18/best_resnet18.pth` (`42.719 MB`)
  - `classifier_efficientnetb0_v1.keras` (`44.318 MB`)
  - `segmentation_unet_v2.keras` (`98.068 MB`)

---

## 2. Installation

From the repository root (`WeldSight-Q/`):

```powershell
# 1. Create & activate a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Copy environment configuration template
Copy-Item .env.example .env
```

Review `.env` if deploying beyond localhost (`ALLOWED_ORIGINS`, upload limits, storage paths). By default, CORS is restricted to `http://127.0.0.1:8000` and `http://localhost:8000`.

---

## 3. Running WeldSight-Q

### Start Backend + Frontend Together
```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in any modern browser. FastAPI serves the static frontend UI at `/` and API routes under `/api/*`. Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### Try Included Patch Samples Immediately
`16` real `RIAWELC-RS` test PNGs (`4` per class, `227x227` grayscale) are included in `sample_test_images/`. Drag any PNG onto the Inspection Workbench upload zone and click **Run Inspection**.

> **Patch-Level Scope:** WeldSight-Q v1 validates cropped weld patches (`64..512 px`, `<= 10 MB`). Oversized full-strip radiographs are rejected cleanly with `HTTP 400` so fine cracks are never destroyed by downsampling.

### Optional Docker Launch
```powershell
docker build -t weldsight-q .
docker run -p 8000:8000 -v "${PWD}/models:/app/models" -v "${PWD}/classifier_efficientnetb0_v1.keras:/app/classifier_efficientnetb0_v1.keras" -v "${PWD}/segmentation_unet_v2.keras:/app/segmentation_unet_v2.keras" weldsight-q
```

---

## 4. Running Automated Tests

All backend tests use Python's built-in `unittest` runner (`pytest` is not required):

```powershell
# Fast unit tests (QGSE 10+ scenarios, ensemble calibration, DB audit, API validation)
python -u -m unittest backend.tests.test_qgse_scenarios -v

# Full smoke + real-model FastAPI integration suite (sequential TF + PyTorch)
python -u -m unittest backend.tests.test_smoke backend.tests.test_api_integration -v
```

*Note:* Never launch two separate TensorFlow processes simultaneously on Windows CPU/GPU; run test suites and offline scripts sequentially.

---

## 5. Re-Running Offline Research Experiments (Requires `riawelc-rs-dataset.zip`)

Run one command at a time sequentially:

```powershell
# 1. Inference caches + E1-E4, E6 calibration, E7/E8
python -u experiments/run_cache_inference.py --stage all
python -u experiments/run_experiments.py

# 2. E5 controlled degradation robustness (13 conditions)
python -u experiments/run_robustness.py

# 3. E6 perturbation stability & error analysis
python -u experiments/run_stability_and_errors.py --stage all

# 4. E2 RRT-30R domain-shift audit & E7 training-only reference embedding stats
python -u experiments/domain_shift/analyze_rrt30r.py

# 5. Track B 29-group CV (diagnostic mode locally; full fold retraining on Kaggle T4)
python -u experiments/cv/run_grouped_cv.py --mode diagnostic
```

---

## 6. Common Issues & Fixes

| Symptom | Cause | Resolution |
|---|---|---|
| `TensorFlow` DLL crash alongside PyTorch on Windows | `torch` imported before `tensorflow` | Always start via `backend.main` / `backend.service`, or import `tensorflow` before `torch` in custom scripts. |
| `pyarrow` / `numpy 2.x` import error inside Keras/pandas | `pyarrow 13.0.0` binary mismatch with `numpy 2.4.6` | Already guarded in `backend/service.py` (`sys.modules["pyarrow"] = None`). |
| `EfficientNetB0` outputs `~25%` random accuracy in custom scripts | Pixels normalized to `[0, 1]` instead of `[0, 255]` | Pass raw `float32` grayscale `[0.0, 255.0]` to `EfficientNetB0` and `U-Net` (`backend/preprocessing/pipelines.py`). |
| `400 Bad Request` on large X-ray upload | Image exceeds `512x512 px` patch limit or `10 MB` or fails magic-byte check | Use cropped radiographic patches (`64..512 px`); full uncropped weld strips are out of scope for v1. |
| `Model file not found` on fresh clone | Checkpoints are excluded from Git/ZIP | Place the 3 `.pth`/`.keras` weights at the exact paths in `configs/default_config.json` and verify against `models/asset_manifest.json`. |
| `DomainShiftAnalyzer` status shows `unavailable` / `NOT EVALUATED` | `experiments/domain_shift/train_reference_stats.npz` missing | Run `experiments/domain_shift/analyze_rrt30r.py` (or `run_cache_inference.py`) to export training-only reference embedding stats. |
| Port `8000` already in use | Previous `uvicorn` server still bound | Pass `--port 8001` or stop the existing Python process. |
