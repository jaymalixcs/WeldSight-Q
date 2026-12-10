# WeldSight-Q — Current Project & Dataset Audit

**Auditor:** `@audit` (Repository & Dataset Auditor)  
**Scope:** Full read-only code, artifact, environment, and dataset audit of `WeldSight-Q` prior to research & engineering upgrades.  
**Core Constraints Preserved:** Strictly `RIAWELC-RS v1.0.0` (`riawelc-rs-dataset.zip`) and strictly 3 core deep-learning models (`ResNet18`, `EfficientNetB0`, `U-Net`).

---

## 1. Existing Architecture & Sequential 3-Model Pipeline

WeldSight-Q is a FastAPI + vanilla ES6/Canvas web application built around a sequential multi-framework inference pipeline (`backend/service.py` -> `WeldSightService`):

1. **Module A — Image Ingestion (`backend/preprocessing/pipelines.py`):** Validates uploaded image bytes, preserves untouched original pixels (`original.png`), computes SHA-256, extracts 8-bit grayscale (`grayscale_uint8`), and branches into three isolated preprocessing transforms.
2. **Module B — Classical Image Quality (`backend/quality/analyzer.py`):** Non-neural OpenCV/NumPy measurement of `Q = [blur_laplacian_var, contrast_std, noise_sigma, brightness_mean, resolution_min_dim]` plus dynamic range and histogram clipping (`Good`, `Acceptable`, `Uncertain`, `Poor`).
3. **Module C — Sequential Dual Classifiers (`backend/adapters/`):**
   - `ResNet18Adapter` (PyTorch) returns 4-class logits & probabilities in `CANONICAL_CLASSES = ['crack', 'lack_of_penetration', 'no_defect', 'porosity']`.
   - `EfficientNetAdapter` (TensorFlow/Keras) extracts exact pre-softmax logits (`gap` + `predictions` weights) and probabilities.
4. **Stage 3 & 4 — Calibration & Disagreement (`backend/calibration/manager.py`, `backend/decision_engine/disagreement.py`):** Applies validation-fitted temperature scaling ($T_{\text{RN}} = 1.863939$, $T_{\text{EFF}} = 1.67449$) and computes `models_agree`, equal-weight mean probabilities, base-2 Jensen-Shannon Divergence (`JSD`), Shannon entropies, and top-1 vs top-2 probability margin.
5. **Stage 5 — Perturbation Stability (`backend/decision_engine/stability.py`):** Runs 4 mild perturbations (`contrast_mild 0.90x`, `noise_mild sigma=4`, `blur_mild 3x3 s=0.6`, `brightness_mild +12`) through both classifiers to measure `label_flip_rate`, `mean_jsd_from_original`, and `stability_label` (`stable`, `moderate`, `unstable`).
6. **Module D — Weakly Supervised U-Net (`backend/adapters/unet_adapter.py`):** Produces a `(224, 224)` sigmoid foreground probability map, binary mask (`>= 0.5`), area fraction, peak/mean/p95 probability, connected components (`area >= 16 px`), and bounding boxes. Currently also acts as a hard conflict gate when `consensus == no_defect` and U-Net shows strong activation (`area >= 2.5 * 0.02` and `peak >= 0.80`).
7. **Module E — Explainability (`backend/explainability/gradcam.py`):** Computes class-specific Grad-CAM on ResNet18 (`layer4[-1].conv2`) and EfficientNetB0 (`top_activation`), plus U-Net mask/contour overlays.
8. **Stage 6 & 7 — QGSE Decision, Persistence & Reporting (`backend/decision_engine/qgse.py`, `backend/database/`, `backend/reporting/`):** Routes inspections into `PREDICTION`, `POTENTIAL_DEFECT`, or `HUMAN_REVIEW`, saves PNG artifacts under `runtime_data/inspections/<id>/`, stores full records in SQLite (`runtime_data/weldsight_q.db`), and serves JSON/Markdown/HTML reports.

---

## 2. Implemented Features

- **Backend API (`backend/api/routes.py`):** `GET /api/health`, `POST /api/inspect`, `POST /api/inspect/batch`, `GET /api/inspection/history` (filtering, search, date range, sorting, pagination), `GET /api/inspection/{inspection_id}`, `GET /api/inspection/{inspection_id}/report?format=json|markdown|html`, `PATCH /api/inspection/{inspection_id}/review`, `GET /api/models/status`, `GET /api/models/compare`, `GET /api/analytics/summary`, `GET /api/config`.
- **Frontend Workstation (`frontend/`):** Light-first Industrial Precision theme (`#F3F2EE` canvas, `#FFFFFF` cards, `#292F32` graphite viewer, `#D46E3E` accent) with 7 logical views (`workbench`, `detail`, `history`, `performance`, `analytics`, `config`, `settings`), drag-and-drop single/batch queue, zoom/pan/synced-compare/opacity/contrast viewer, HTML5 Canvas confusion matrices/ROC/reliability/risk-coverage/robustness charts, and localStorage settings.
- **Offline Experiment Suite (`experiments/`):** Reproducible scripts for cached inference (`run_cache_inference.py`), E1–E4/E6–E8 (`run_experiments.py`), 13-condition degradation robustness E5 (`run_robustness.py`, `run_e5_effnet_only.py`), and E6/E9 stability & error analysis (`run_stability_and_errors.py`).

---

## 3. File & Directory Map

| Path | Purpose | Audit Notes |
|---|---|---|
| `backend/` | FastAPI app, 3 model adapters, preprocessing, quality, calibration, QGSE, Grad-CAM, SQLite repo, tests | Uncommitted modifications already present in `git status`; do not alter outside `@backend` ownership |
| `configs/default_config.json` | Model contracts, validation-fitted temperatures, quality thresholds, QGSE & stability thresholds | Contains inactive `defect_min_confidence: 0.6` |
| `frontend/` | Vanilla JS SPA (`index.html`, `styles.css`, `app.js`, `components.js`, `charts.js`) | Served at `/` and `/static` by FastAPI |
| `models/` | `resnet18/best_resnet18.pth` + notebook training outputs, `efficientnetb0/model_info.json`, `unet/model_info.json`, **`asset_manifest.json`** | `asset_manifest.json` added by `@audit` |
| `classifier_efficientnetb0_v1.keras`, `segmentation_unet_v2.keras` | Root Keras 3 checkpoints | Preserved untouched; hashes recorded in `models/asset_manifest.json` |
| `riawelc-rs-dataset.zip` | Official RIAWELC-RS dataset archive (`441,296,163` bytes) | 21,970 entries total (21,964 partitioned PNGs + 5 `samples/*.png` + `README.md`) |
| `sample_test_images/` | 16 sample PNGs (4 per class) copied from RIAWELC-RS test split | Ready for UI upload testing |
| `experiments/` | Scripts and JSON outputs (`baseline/`, `calibration/`, `robustness/`, `selective_prediction/`, `stability/`) | Intermediate `.npz` caches gitignored |
| `reports/` | `architecture_and_methodology.md`, `evaluation_report.md`, `figures/*.png` | `evaluation_report.md` contains machine-specific `file:///C:/Users/...` links |
| `docs/` | `00_START_HERE.md` .. `14_FAQ_AND_VIVA.md`, `04_CORE_COMPUTER_VISION_EXPLAINED.html`, **`00_CURRENT_PROJECT_AUDIT.md`**, **`prompts/master_prompt.txt`** | `master_prompt.txt` moved cleanly from root into `docs/prompts/` |
| `presentation/` | `index.html` (standalone deck), `speaker_script.md`, `presentation_cheat_sheet.md` | `speaker_script.md` has a `file:///C:/Users/...` link |
| `runtime_data/` | `weldsight_q.db` (`21` existing inspection rows) + `inspections/WSQ-*` PNG folders | Live SQLite DB is non-empty (21 prior runs) |
| `WeldSight_RIAWELC_RS_Training_Kaggle.ipynb` | Kaggle training notebook for ResNet18 (`64` cells) | Source of `models/resnet18/` and `weldsight_training_artifacts.zip` |
| `weldsight_training_artifacts.zip`, `WeldSight-Q_Complete_Project.zip` | Archived ResNet18 training outputs (`9` files) & prior project snapshot (`111` entries) | Keep untouched as provenance archives |

---

## 4. Model Loading Behavior & Tensor Contracts

Verified directly from checkpoints (`models/asset_manifest.json`), `backend/adapters/`, and `configs/default_config.json`:

| Model | File | Size (Bytes / MB) | SHA-256 | Input Contract | Output / Probe |
|---|---|---|---|---|---|
| **ResNet18** (PyTorch) | `models/resnet18/best_resnet18.pth` | `44,794,571` (`42.719 MB`) | `d55cd8dad14f0e8f6fc903de553382e6c1d1715b0420acf0a522cb10b6b05948` | `(B, 3, 224, 224)` RGB `[0, 1]` ImageNet mean/std | `(B, 4)` raw logits; `epoch=13`, `val_macro_f1=0.97567` |
| **EfficientNetB0** (TF/Keras 3.13.2) | `classifier_efficientnetb0_v1.keras` | `46,470,910` (`44.318 MB`) | `c7d2c773dde9dadbc9eff2174ab2b95bd8b678fc942e7cdbe33a8ee8d6a20164` | `(B, 227, 227, 1)` float32 `[0.0, 255.0]` | Internal `grayscale_to_rgb` + `Rescaling(1/255)`; adapter builds `logit_probe` from `gap` + `predictions` kernel/bias and `gradcam_probe` from `top_activation` |
| **U-Net** (TF/Keras 3.13.2) | `segmentation_unet_v2.keras` | `102,831,694` (`98.068 MB`) | `46d99c9ee90ff65b2026120909f3a29aedafb69b67e9238e987291d35c9a512b215` | `(B, 224, 224, 1)` float32 `[0.0, 255.0]` | `(B, 224, 224, 1)` sigmoid foreground map (`segmentation_output`) |

**Critical Windows Loading Behavior:**
- `tensorflow` MUST be imported **before** `torch` (`backend/service.py` lines 12–25) so `_pywrap_tensorflow_common.dll` initializes cleanly.
- Because the local environment pairs `numpy==2.4.6` with `pyarrow==13.0.0`, `sys.modules["pyarrow"] = None` must be set before importing `tensorflow`/`keras`, otherwise Keras's `pandas` import triggers a pyarrow/NumPy-2 ABI error.
- `ModelRegistry.load_all()` catches load exceptions and records `loaded=False` + `load_error` without substituting dummy models, though `/api/inspect` only fails at inference time if a required classifier failed to load.

---

## 5. Existing Verified Metrics & Experimental Baselines

From `experiments/baseline/baseline_comparison.json`, `experiments/calibration/calibration_summary.json`, `experiments/selective_prediction/qgse_evaluation.json`, `experiments/stability/stability_results.json`, `experiments/robustness/robustness_results.json`, and `experiments/baseline/error_analysis.json` (RIAWELC-RS test split `N=2,729`):

- **Baseline Test Classification (E1–E3):**
  - **ResNet18:** `79.99%` (`0.79993`) accuracy, `75.63%` balanced acc, `0.73841` macro-F1. *(Note: `models/resnet18/test_metrics.json` from Kaggle FP16 autocast reports `80.03%` / `0.800293` — a 1-patch `2184` vs `2183` numerical difference from FP32 `ResNet18Adapter`.)*
  - **EfficientNetB0:** `81.86%` (`0.81861`) accuracy, `78.25%` balanced acc, `0.76349` macro-F1.
  - **Dual Consensus (Uncensored Mean):** `83.00%` (`0.82997`) accuracy, `79.74%` balanced acc, `0.77675` macro-F1.
  - **Agreement Signal:** Models agree on `89.89%` (`2,453/2,729`) with `15.45%` error rate; when disagreeing (`276` cases), error rate is `30.80%`.
  - **Dominant Failure Mode (`error_analysis.json`):** `464` consensus errors total; **`379` (`81.7%`) are `lack_of_penetration -> crack`**, largely concentrated in source radiograph **`RRT-30R`** (`591` patches, consensus accuracy **`43.99%`** vs `89.06%–100.00%` on the other 5 test films). `349` of `464` errors have consensus confidence `>= 0.75`.
- **Calibration (E6):** Validation-fitted $T_{\text{RN}}=1.863939$, $T_{\text{EFF}}=1.67449$ reduces test ECE (`0.1724 -> 0.1456` for ResNet18; `0.1493 -> 0.1267` for EfficientNetB0) and test NLL (`1.5217 -> 0.8651`; `1.0170 -> 0.6508`). No ensemble-level calibration (`T_ens`) is currently implemented.
- **U-Net E4 Spatial Discrimination:** Defect-vs-`no_defect` peak probability `AUROC = 0.99271`, foreground area `AUROC = 0.98165`. `no_defect` patches still exhibit mean peak probability `0.7443`.
- **Selective Prediction & U-Net Gate Observation (`qgse_evaluation.json`):**
  - Variant 4 (`Q + Uncertainty + Agreement/JSD`, **without U-Net gate**): `84.57%` coverage (`2,308` accepted), `85.44%` accepted acc, `0.056%` defect miss rate.
  - Variant 5 (`+ U-Net Consistency Gate`): `83.99%` coverage (`2,292` accepted), `85.38%` accepted acc, `0.00%` defect miss rate — adding the U-Net hard gate drops coverage by `-0.59%` (`16` more reviews) and slightly lowers accepted accuracy (`-0.06%`).
  - Variant 7 (`Complete + Stability`): `83.51%` coverage (`2,279` accepted), `85.30%` accepted acc, `0.00%` defect miss rate.
- **Stability (E6):** `stable` (`86.85%`, error `14.81%`), `moderate` (`7.84%`, error `27.57%`), `unstable` (`5.31%`, error `37.24%`).
- **Robustness (E5, 13 conditions):** `Gaussian Noise sigma=25` triggers `100.0%` Quality Gate deferral; across all 12 non-fully-deferred conditions, QGSE accepted accuracy (`81.72%–88.68%`) exceeds standalone classifiers.

---

## 6. Implementation Bugs & Contract Gaps

1. **Class Name Typo (`QGSEDdecision`):** `backend/decision_engine/qgse.py:15` (and imported in `backend/reporting/report_service.py:16`) misspells `QGSEDdecision` instead of `QGSEDecision`.
2. **Inactive Config Parameter (`defect_min_confidence`):** `configs/default_config.json:110` defines `"defect_min_confidence": 0.6`, which is never read or enforced in `SelectiveDecisionEngine.evaluate()`.
3. **Config vs Code Default Mismatches:** `qgse.py` fallback defaults (`min_conf=0.70`, `min_margin=0.25`, `max_jsd=0.15`, `fg_area_thr=0.015`) differ from `configs/default_config.json` (`0.75`, `0.20`, `0.20`, `0.02`). Similarly, `ImageQualityAnalyzer` fallback defaults (`blur_poor=25.0`, `contrast_poor=12.0`, etc.) differ dramatically from the validation-derived `default_config.json` values (`7.31`, `2.71`, etc.).
4. **Binary Gate Booleans Conflating Missing/Skipped States:** In `qgse.py:137-147`, `stability_passed = True` even when `stability is None` or `not stability.available`! Likewise, `quality_gate_passed`, `calibration_applied`, and `segmentation_consistency` lack uniform 4-state semantics (`PASSED`, `FAILED`, `NOT EVALUATED`, `UNAVAILABLE`).
5. **Semantic Contradiction in `POTENTIAL_DEFECT`:** `qgse.py:197-201` sets `decision_category = "ACCEPTED PREDICTION"` alongside `requires_human_review = True`.
6. **Wildcard CORS Policy:** `backend/main.py:35-41` configures `allow_origins=["*"]` with `allow_credentials=True` (invalid/insecure browser CORS combination).
7. **Incomplete Human-Review Audit Schema:** `ReviewUpdateRequest` (`backend/api/schemas.py:9-11`) only accepts `status` and `reviewer_notes`; SQLite `inspections` table (`backend/database/db.py`) lacks `reviewer_name` and `reviewer_decision` columns to preserve original AI verdict distinctly alongside human override.
8. **Upload & Path Validation Gaps:**
   - `ingest_image_bytes` (`backend/preprocessing/pipelines.py:80-82`) only checks extension if non-empty (`if ext and ext not in allowed_exts`), allowing extensionless files, and lacks explicit magic-byte verification before PIL decoding.
   - `inspection_id` in `routes.py` and `save_visual_artifacts` is not sanitized/regex-validated against path traversal if supplied externally.
   - `POST /api/inspect/batch` has no max file-count guard (even though docs claim `1..25`).
9. **Frontend Bugs (`frontend/app.js`):**
   - `renderDetailPage` event wiring (lines 1445–1451) attaches new `window.addEventListener("mousemove", ...)` and `window.addEventListener("mouseup", ...)` on every render without cleanup, leaking listeners.
   - `saveSettingsBtn` handler (lines 1495–1510) updates `state.optGradcam` and `state.optSegmentation` but omits `state.optStability = next.defaultStability`.
   - `frontend/styles.css:1` imports Google Fonts via external CDN (`@import url("https://fonts.googleapis.com/...")`), breaking strict offline reproducibility for typography.
10. **Missing Patch Domain-Shift & Two-Stage Screening Signals:** No embedding-distance domain-shift indicator (`avgpool` 512-d / `gap` 1280-d) and no explicit Stage A `P(defect)` vs Stage B subtype / ambiguity candidate set exist yet.

---

## 7. Documentation, Report & Path Mismatches

- **Hardcoded Local `file:///C:/Users/jayant/...` Paths:**
  - `reports/evaluation_report.md` lines `4, 43, 60, 77, 95, 101, 126`
  - `README.md` lines `102, 103`
  - `docs/00_START_HERE.md` lines `96–102`
  - `presentation/speaker_script.md` line `5`
  - `docs/12_SETUP_AND_TROUBLESHOOTING.md` line `19` (`cd C:\Users\jayant\Desktop\WeldSight-Q`)
- **`PROJECT_COMPLETION_REPORT.md` Inaccuracies:**
  - Lists `classifier_efficientnetb0_v1.keras` as `~16 MB` (actual: `44.318 MB`) and `segmentation_unet_v2.keras` as `~42 MB` (actual: `98.068 MB`).
  - Lists EfficientNet Grad-CAM layer as `top_conv` (actual: `top_activation`).
  - Claims "Six interactive views" then lists 7; cites `E1–E9` while `README.md` also says `15-slide` deck (`presentation/index.html` currently has `15` slides).
- **Documentation vs Code Mismatches:**
  - `docs/06_DATASET_AND_PREPROCESSING.md:44-56` cites nonexistent function `validate_and_ingest_image` / `orig_gray_uint8` (actual: `ingest_image_bytes` / `grayscale_uint8`) and claims `cv2.INTER_AREA` resizing for ResNet18/U-Net (actual: torchvision PIL `Resize((224, 224))` and `Image.Resampling.BILINEAR`).
  - `docs/07_RELIABILITY_DECISION_ENGINE.md:55` states `unstable` threshold as `flip_rate >= 0.50 or JSD > 0.12` (actual `stability.py:125`: `flip_rate > 0.25 or mean_jsd > 0.06`).
  - `docs/11_API_REFERENCE.md` documents several inaccurate response keys (`bit_depth`, `fitted_on`, `limitation_note`, `resnet18_gradcam`, `resnet_gradcam`) vs actual JSON keys (`weak_supervision_disclaimer`, `explainability.resnet18`, `artifacts.gradcam_resnet18_overlay`) and `limit (1..200)` vs actual `1..500`.

---

## 8. Patch vs. Full-Radiograph Handling & 16-bit Normalization

- **Unenforced Patch-Level Domain Contract:** `configs/default_config.json:79-83` allows uploads up to `4096 x 4096 px` and `25 MB`. Uploading a full weld strip radiograph silently downsamples the entire weld seam to `224x224` / `227x227`, destroying defect resolution while returning a normal patch-level verdict. Neither backend validation nor frontend UI warns/rejects oversized full radiographs.
- **16-Bit Per-Image Min-Max Normalization Caveat:** `backend/preprocessing/pipelines.py:47-55` converts 16-bit (`uint16` / `I;16`) images via per-image min-max normalization `((arr_f - lo) / (hi - lo) * 255.0)`. On uniform/low-contrast `no_defect` patches, per-image stretching amplifies sensor noise into artificial high-contrast grain, corrupting both `ImageQualityAnalyzer` (`contrast_std`, `blur_laplacian_var`) and classifier inputs.

---

## 9. Dependencies & Runtime Environment Audit

Comparing `requirements.txt` against the active Python environment (`python`):

| Package | `requirements.txt` | Installed Version | Audit Finding |
|---|---|---|---|
| `fastapi` / `uvicorn` | `>=0.110.0` / `>=0.29.0` | `0.110.1` / `0.30.6` | Unpinned `>=`; pin for reproducibility |
| `pydantic` | `>=2.6.0` | `2.13.5` | Installed |
| `torch` / `torchvision` | `>=2.2.0` / `>=0.17.0` | `2.4.1` / `0.19.1` | Installed |
| `tensorflow` / `keras` | `>=2.16.0` / `>=3.0.0` | `2.21.0` / `3.15.1` | Saved in Keras `3.13.2`; TF runs CPU-only on native Windows |
| `opencv-python` | `>=4.9.0` | `5.0.0.93` | Major version `5.x` installed |
| `numpy` | `>=1.26.0` | `2.4.6` | **Conflict:** `pyarrow 13.0.0` installed causes Keras/pandas import failure without `sys.modules["pyarrow"] = None` |
| `scipy` / `scikit-learn` / `pillow` | `>=1.12.0` / `>=1.4.0` / `>=10.2.0` | `1.17.1` / `1.5.0` / `10.4.0` | Installed |
| `matplotlib` / `seaborn` / `pandas` | `>=3.8.0` / `>=0.13.0` / `>=2.2.0` | `3.9.0` / `0.13.2` / `2.2.2` | Installed |
| `pytest` | `>=8.0.0` | **NOT INSTALLED** | Declared in `requirements.txt` but missing in env; tests run via `unittest` |
| `httpx` | `>=0.27.0` | `0.28.1` | Installed |

Also note: no `Dockerfile` currently exists at repo root.

---

## 10. What to Keep, Change, and Simplify

- **Keep:**
  - Strictly 3 core models (`ResNet18`, `EfficientNetB0`, `U-Net`) and `CANONICAL_CLASSES`.
  - Sequential multi-framework loading (`tensorflow` before `torch`, `pyarrow=None` guard, `release_memory()`).
  - Non-neural `ImageQualityAnalyzer` (`Q`), validation-fitted temperature scaling, `JSD`, 4-perturbation `PerturbationStabilityAnalyzer`, and Grad-CAM explainability.
  - Light-first Industrial Precision UI palette (`#F3F2EE`, `#292F32`, `#D46E3E`) and SQLite persistence.
- **Change:**
  - Fix `QGSEDdecision` -> `QGSEDecision`, remove/wire `defect_min_confidence`, and replace binary booleans with explicit 4-state enums (`PASSED`, `FAILED`, `NOT EVALUATED`, `UNAVAILABLE`).
  - Restrict CORS via `ALLOWED_ORIGINS` config/env, enforce magic-byte + patch-size ingestion contract, review 16-bit scaling, and sanitize `inspection_id`.
  - Add ensemble calibration option, Two-Stage `P(defect)` + candidate-set outputs (e.g., `crack` / `lack_of_penetration` ambiguity), lightweight patch-level domain-shift indicator (`avgpool` 512-d / `gap` 1280-d), and `reviewer_name` / `reviewer_decision` audit fields.
  - Move from Track A fixed-split-only reporting to include Track B 29-group CV, 6-radiograph cluster bootstrap CIs, and matched-coverage evaluation.
- **Simplify:**
  - **Demote U-Net from hard classification gate to visual pseudo-mask evidence only** (subject to `@stats` E10 ablation confirmation): in `qgse_evaluation.json`, adding U-Net as a hard gate slightly reduced coverage (`84.57% -> 83.99%`) and accepted accuracy (`85.44% -> 85.38%`), and `no_defect` patches average `0.7443` peak U-Net probability.

---

## 11. Dataset Audit (`riawelc-rs-dataset.zip`)

Programmatic audit of every entry in `riawelc-rs-dataset.zip` (`models/asset_manifest.json`):

- **Archive Contents:** `21,970` entries = `21,964` partitioned PNG patches + `5` sample PNGs (`Dataset_partitioned/samples/`) + `1` `Dataset_partitioned/training/README.md`.
- **Verified Image Format:** **All `21,964` partitioned patches (and all `5` samples) are `227 x 227` 8-bit grayscale (`PIL mode L`).** *(Caveat: `Dataset_partitioned/training/README.md` still quotes the parent RIAWELC description of "24,407 224x224" images.)*
- **Source Radiograph Grouping (`29` Disjoint Groups, `0` Overlap):**
  - **Training (`15,663` patches, `15` groups, `53` `_Img` views):** `crack=3,043`, `lack_of_penetration=4,684`, `no_defect=4,175`, `porosity=3,761`. Groups: `RRT-09R` (5), `RRT-11R` (4), `RRT-12R` (1,668), `RRT-13R` (1,852), `RRT-15R` (733), `RRT-20R` (1,071), `RRT-26R` (1,689), `RRT-27R` (667), `RRT-28R` (939), `RRT-39R` (1,634), `RRT-40R` (984), `RRT-88R` (1,058), `RRT-94R` (1,121), `RRT-99R` (1,709), `RRT-107R` (529).
  - **Validation (`3,572` patches, `8` groups, `32` `_Img` views):** `crack=521`, `lack_of_penetration=1,577`, `no_defect=684`, `porosity=790`. Groups: `RRT-23R` (440), `RRT-24R` (295), `RRT-31R` (660), `RRT-97R` (115), `RRT-101R` (461), `RRT-102R` (903), `RRT-105R` (235), **`bam5` (463)**.
  - **Testing (`2,729` patches, `6` groups, `24` `_Img` views):** `crack=442`, `lack_of_penetration=609`, `no_defect=541`, `porosity=1,137`. Groups:
    - `RRT-22R`: `566` (`lack_of_penetration=228`, `porosity=338`)
    - `RRT-29R`: `265` (`crack=63`, `no_defect=104`, `porosity=98`)
    - `RRT-30R`: `591` (`lack_of_penetration=381`, `no_defect=74`, `porosity=136`)
    - `RRT-42R`: `776` (`crack=175`, `no_defect=270`, `porosity=331`)
    - `RRT-90R`: `374` (`crack=204`, `no_defect=93`, `porosity=77`)
    - `RRT-98R`: `157` (`porosity=157`)
- **Critical Dataset Caveats:**
  1. **Parser Pitfall (`bam5`):** Prefix parsing must split on the first underscore (`^([^_]+)_`), NOT `RRT-\d+R`, or `bam5` (`463` validation patches across 3 defect classes) is dropped/misgrouped.
  2. **Extreme Group Size & Class Skew:** Training includes tiny single-class groups `RRT-09R` (5 `no_defect`) and `RRT-11R` (4 `no_defect`). In testing, `lack_of_penetration` appears in only **2** radiographs (`RRT-22R`, `RRT-30R`), `crack` in **3** (`RRT-29R`, `RRT-42R`, `RRT-90R`), and `RRT-98R` contains only `porosity`. This severely widens radiograph-level cluster confidence intervals and constrains StratifiedGroupKFold feasibility.
  3. **Undocumented Filename Tokens:** Neither `Dataset_partitioned/training/README.md` nor `WeldSight_RIAWELC_RS_Training_Kaggle.ipynb` defines `A80` or `S#` tokens; do not invent physical meanings for them.
  4. **No Expert Pixel Masks:** RIAWELC-RS provides patch-level class labels only; U-Net masks cannot be evaluated against expert ground-truth segmentation.

---

## 12. Recommended Remediation Checklist by Owner

- **`@stats`:** Verify E1–E3 & `RRT-30R` shift using `^([^_]+)_` group parsing (preserving `bam5`); run 29-group CV & 6-radiograph cluster bootstrap CIs; run matched-coverage E8 & U-Net ablation E10; export training-only reference embedding stats for domain-shift scoring; fix `file:///C:/Users/...` links in `reports/*.md`.
- **`@backend`:** Fix `QGSEDecision` typo, inactive `defect_min_confidence`, 4-state gate enums, U-Net simplification (if E10 confirms), patch-level upload guard + magic bytes + 16-bit review, restricted CORS, two-stage `P(defect)` + candidate sets, domain-shift analyzer, human-review audit columns, pinned `requirements.txt`, `Dockerfile`, and expanded `backend/tests/`.
- **`@frontend`:** Add patch-level banner & upload guidance, 4-state gate matrix UI, natural-language `decision_explanation` + two-stage/candidate-set chips, updated review audit form (`reviewer_name`, `reviewer_decision`), window listener cleanup & `optStability` settings sync, offline font fallback, and hydrated research/live charts.
- **`@docs`:** Eliminate all `file:///C:/Users/...` links; reconcile `README.md`, `PROJECT_COMPLETION_REPORT.md`, API/preprocessing/stability docs with actual code, model sizes (`42.7` / `44.3` / `98.1 MB`), `227x227` dimensions, and verified Track A + Track B results.
