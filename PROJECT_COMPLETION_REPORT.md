# WeldSight-Q — Project Completion Report

**Research Title:** *WeldSight-Q: A Stability-Aware, Uncertainty-Calibrated Selective Inspection Framework for Weld Radiographs*  
**Dataset Scope:** Strictly `RIAWELC-RS v1.0.0` (`21,964` deduplicated `227x227` grayscale `L` patches across `29` disjoint source radiographs: `15,663` Training / `3,572` Validation / `2,729` Testing)  
**Model Scope:** Strictly 3 deep-learning models (`ResNet18`, `EfficientNetB0`, `U-Net`)  

---

## 1. Summary of Existing Project & Improvements Implemented

The baseline WeldSight-Q application already combined FastAPI, SQLite, and three neural models (`ResNet18`, `EfficientNetB0`, `U-Net`), but had key scientific and engineering weaknesses identified in [`docs/00_CURRENT_PROJECT_AUDIT.md`](docs/00_CURRENT_PROJECT_AUDIT.md): uninvestigated `RRT-30R` source-radiograph shift (`lack_of_penetration -> crack` confusion), patch-only confidence intervals vs. 6-cluster uncertainty, calibration overfitting from validation (`0.0057`) to test (`0.1456`), U-Net hard gating adding `no_defect` false alarms, an inactive `defect_min_confidence` config field, binary gate flags masking `NOT EVALUATED`/`UNAVAILABLE`, `POTENTIAL_DEFECT` contradicted by `requires_human_review=True`, wildcard CORS (`*`), oversized image acceptance (`<=4096 px`), and missing domain-shift/two-stage screening telemetry.

### Core Improvements Delivered
1. **Repository Audit & Asset Hygiene:** Audited all files and 29 source groups (`models/asset_manifest.json`), relocated root prompts into `docs/prompts/master_prompt.txt`, and purged machine-specific absolute links (`C:/Users/...`) across documentation and reports.
2. **Backend & Decision Engine (`backend/`):**
   - Fixed `QGSEDdecision` -> `QGSEDecision`, removed inactive `defect_min_confidence` (emitting provenance warnings if supplied in legacy configs), and replaced binary gate flags with explicit 4-state enums (`PASSED`, `FAILED`, `NOT EVALUATED`, `UNAVAILABLE`).
   - Removed `POTENTIAL_DEFECT` / `HUMAN_REVIEW` flag contradiction (`requires_human_review=False` + `verification_recommended=True` on accepted defect alerts).
   - Simplified `U-Net` (`use_unet_as_hard_gate=false` per E10 ablation), retaining it strictly as supporting visual pseudo-mask evidence (`UNAVAILABLE` / `NOT EVALUATED` when absent/disabled).
   - Added [`DomainShiftAnalyzer`](backend/decision_engine/domain_shift.py) (training-only whitened Mahalanobis + cosine patch distance using ResNet18 `avgpool` 512-d and EffNetB0 `gap` 1,280-d), upgraded [`PerturbationStabilityAnalyzer`](backend/decision_engine/stability.py) (per-perturbation classes, probability variation, per-class deltas, `instability_reason`), added Two-Stage Screening (`Stage A P(defect)` + `Stage B` `{crack, lack_of_penetration}` candidate sets) + natural-language `decision_explanation`, and optional ensemble calibration support (`CalibrationManager`).
   - Enforced patch-level contract (`64..512 px`, `<=10 MB`, magic bytes + decompression protection), path-traversal guards, `ALLOWED_ORIGINS` CORS configuration, `Dockerfile`, pinned `requirements.txt`, and immutable SQLite human-review fields (`reviewer_name`, `reviewer_decision`, `reviewer_notes`, `reviewed_at_utc`).
3. **Frontend Workstation (`frontend/`):** Added patch-level scope banner and non-certification notices across all views, natural-language Decision Explanation panel, Two-Stage screening + candidate class chips, 4-state gate matrix, Stability & Domain-Shift panels, Grad-CAM/U-Net evidence disclaimers, immutable reviewer audit form, offline font safety (removed external Google Fonts import), and Research Analytics / Track B tabs hydrated from `/api/analytics/summary` & `/api/models/compare`.
4. **Statistical & Domain-Shift Research (`experiments/`, `reports/`):** Executed Track A reproduction, `RRT-30R` investigation (`analyze_rrt30r.py`), 29-group `StratifiedGroupKFold(5)` feasibility & cluster bootstrap / LORO / LORO-OOF calibration / linear-probe diagnostics (`run_grouped_cv.py`), exact matched-coverage comparisons (`50%–90%`), two-stage `P(defect)` + candidate-set evaluation, and U-Net hard-gate ablation (`E1–E12`, 10 figures in `reports/figures/`).
5. **Beginner-to-Advanced Docs & Presentation (`README.md`, `docs/`, `presentation/`):** Created complete guides [`docs/00_START_HERE.md`](docs/00_START_HERE.md) through [`docs/14_VIVA_AND_INTERVIEW_QUESTIONS.md`](docs/14_VIVA_AND_INTERVIEW_QUESTIONS.md) (55 Q&As), `39`-concept CV guide + standalone HTML [`docs/04_CORE_COMPUTER_VISION_EXPLAINED.html`](docs/04_CORE_COMPUTER_VISION_EXPLAINED.html), and 16-slide offline [`presentation/index.html`](presentation/index.html) with matched [`speaker_script.md`](presentation/speaker_script.md) and [`presentation_cheat_sheet.md`](presentation/presentation_cheat_sheet.md).

---

## 2. Files Inspected, Created & Updated

- **Model Files Inspected & Loaded (`models/asset_manifest.json`):**
  1. `models/resnet18/best_resnet18.pth` (`42.719 MB`, PyTorch, epoch 13, val macro-F1 `0.97567`) — **Loaded & Verified**
  2. `classifier_efficientnetb0_v1.keras` (`44.318 MB`, TF/Keras 3.13.2, `top_activation`) — **Loaded & Verified**
  3. `segmentation_unet_v2.keras` (`98.068 MB`, TF/Keras 3.13.2) — **Loaded & Verified**
- **New Code, Experiment & Config Files Created/Updated:**
  - `backend/decision_engine/domain_shift.py`, `backend/decision_engine/stability.py`, `backend/decision_engine/qgse.py`
  - `backend/adapters/`, `backend/api/routes.py`, `backend/api/schemas.py`, `backend/calibration/manager.py`, `backend/database/`, `backend/explainability/gradcam.py`, `backend/preprocessing/pipelines.py`, `backend/reporting/report_service.py`, `backend/service.py`, `backend/main.py`, `backend/config.py`, `backend/logging_config.py`
  - `backend/tests/test_qgse_scenarios.py`, `backend/tests/test_smoke.py`, `backend/tests/test_api_integration.py`
  - `configs/default_config.json`, `requirements.txt`, `.env.example`, `.gitignore`, `Dockerfile`
  - `frontend/index.html`, `frontend/styles.css`, `frontend/app.js`, `frontend/components.js`, `frontend/charts.js`
  - `experiments/domain_shift/{extract_embeddings.py,analyze_rrt30r.py,analyze_rrt30r_results.json,domain_shift_results.json,domain_shift_reference_meta.json}`, `experiments/cv/{run_grouped_cv.py,grouped_cv_results.json}`, `experiments/selective_prediction/{run_e8_e9_e10_e12.py,matched_coverage_e8.json,two_stage_screening_e9.json,ablation_e10.json}`, `experiments/disagreement/disagreement_results.json`, `experiments/baseline/error_analysis.json`, `experiments/stability/stability_results.json`, `reports/{architecture_and_methodology.md,evaluation_report.md,figures/*.png}`
  - `README.md`, `docs/00_CURRENT_PROJECT_AUDIT.md`, `docs/00_START_HERE.md` -> `docs/14_VIVA_AND_INTERVIEW_QUESTIONS.md`, `docs/04_CORE_COMPUTER_VISION_EXPLAINED.html`, `docs/prompts/master_prompt.txt`
  - `presentation/{index.html,speaker_script.md,presentation_cheat_sheet.md}`

---

## 3. Feature & Experiment Status Classification

| Component / Experiment | Classification | Verified Evidence / Status |
|---|---|---|
| Core 3-Model Inference, Preprocessing, Grad-CAM, QGSE 4-State Gates, Stability, Domain-Shift, Two-Stage Screening, SQLite Audit Trail | **Implemented and tested** | **`21 / 21`** tests passed (`backend.tests.test_qgse_scenarios`, `test_smoke`, `test_api_integration`, `196.2s`, `OK`) |
| Upgraded 7-View Frontend UI (`frontend/*`) | **Implemented (syntax-verified)** | `node --check` passed (`0` errors) across `app.js`, `components.js`, `charts.js`; live post-swarm Playwright pass on updated Track B/matched-coverage UI views not yet re-run |
| Track A Fixed-Split Evaluation (`E1–E10`, `E12`, `RRT-30R` Analysis, 13-Condition Robustness, Exact Matched Coverage) | **Experimental (executed)** | Verified on `N=3,572` val / `N=2,729` test; stored under `experiments/` and `reports/figures/` |
| Track B Statistical CIs, LORO, LORO-OOF Calibration, 29-Group 5-Fold Feasibility & Linear-Probe Diagnostic | **Experimental (executed)** | `StratifiedGroupKFold(5)` feasible (`0` missing classes); Cluster 95% CIs (`9.9×–12.3×` wider); `RRT-30R` LORO jump (`83.00% -> 93.78%`); OOF linear probe `92.91%` |
| Track B End-to-End 5-Fold CNN Retraining (`run_grouped_cv.py --mode kaggle_retrain`) | **Script-ready / Not executed locally** | Full multi-fold CNN retraining requires Kaggle T4 / CUDA GPU runtime; intentionally not executed on local CPU |
| Docs (`00`–`14`, CV HTML, `README.md`) & 16-Slide Presentation Package | **Implemented & verified** | Programmatic doc check passed (`0` `C:/Users` paths, `0` external URLs, `16` slides, `39` HTML CV concepts, `55` Viva Q&As) |
| External Multi-Site Datasets, Full-Strip Radiograph Scanning, Physical mm Sizing, NDT Certification | **Planned / Future work & Out of Scope** | Deliberately excluded per strict single-dataset (`RIAWELC-RS`) and patch-level (`64..512 px`) scope |

---

## 4. Key Research Findings Summary

- **Crack vs. Lack of Penetration & `RRT-30R` (`E1`, `E2`):** Dual consensus scores `83.00%` (`0.7768` Macro-F1) overall, but `lack_of_penetration` recall is `37.77%` (`379/609` misclassified as `crack`). `RRT-30R` (`591` patches, `0` cracks) accounts for `331` consensus `LOP -> crack` errors (`71.34%` of all `464` test errors) at `0.9229` mean confidence; excluding `RRT-30R` yields **`93.78%`** consensus accuracy across the other 5 test films.
- **29-Group Uncertainty & Calibration (`E11`, `E3`):** Six-cluster bootstrap CIs (`[63.06%, 95.49%]` for Dual Consensus) are `11.49×` wider than patch CIs (`[81.53%, 84.35%]`). Mean of individually temperature-scaled models (`T_RN=1.8639`, `T_EFF=1.6745`) delivers the strongest test calibration (`ECE=0.1144`, `NLL=0.6449`), whereas secondary ensemble scaling (`T_ens=0.8380`) helps ID validation (`0.0126 -> 0.0071`) but slightly worsens OOD test (`0.1144 -> 0.1185`).
- **U-Net Ablation (`E10`) & Matched Coverage (`E8`):** U-Net hard gating flagged `159/160` (`99.38%`) val and `15/16` (`93.75%`) test `no_defect` false alarms, so U-Net was removed from mandatory gating. At matched `50%–90%` coverage (`84.10%` natural operating point: `85.36%` acc, `0.06%` false-clear), Improved QGSE avoids naive class cherry-picking while preserving **`0`** false clears through `80%` coverage.
- **Two-Stage Screening (`E9`), Stability (`E6`) & Domain Shift (`E7`):** Stage A `P(defect)` reaches `0.99998` Test AUROC (`99.954%` sensitivity at `0.20`); `{crack, LOP}` candidate sets raise test coverage `83.00% -> 85.86%`. Stability error rises monotonically (`stable 14.81%` vs. `moderate 27.57%` vs. `unstable 37.24%`). Honestly, global Mahalanobis patch distance (`E7`) gave only `0.4985` AUROC for `RRT-30R` (`0%` TPR at `p95=5.23085`) because `RRT-30R` `LOP` embeddings fall inside the training `crack` manifold.

---

## 5. Limitations, Dataset Requirements & Run Commands

- **Limitations:** Patch-level only (`64..512 px`); `2,729` test patches come from only `6` source radiographs; U-Net uses Grad-CAM pseudo-masks (no verified boundary IoU or mm sizing); not certified for ASME/ISO/AWS NDT acceptance.
- **Dataset / Weight Requirements:** Offline experiments require `riawelc-rs-dataset.zip` (`21,964` patches); live inference requires the 3 checkpoints (`best_resnet18.pth`, `classifier_efficientnetb0_v1.keras`, `segmentation_unet_v2.keras`) excluded from Git/ZIP distribution.

### Exact Commands to Run & Verify

```powershell
# 1. Install dependencies & configure environment
pip install -r requirements.txt
Copy-Item .env.example .env

# 2. Run Backend + Frontend Workstation (served together on http://127.0.0.1:8000)
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 3. Run Unit, Smoke & Real-Model API Integration Tests
python -u -m unittest backend.tests.test_qgse_scenarios backend.tests.test_smoke backend.tests.test_api_integration -v

# 4. Execute Offline Research Experiments (with riawelc-rs-dataset.zip in repo root)
python -u experiments/domain_shift/extract_embeddings.py --stage all
python -u experiments/domain_shift/analyze_rrt30r.py
python -u experiments/cv/run_grouped_cv.py --mode local_diagnostic
# (Kaggle T4 GPU only: python -u experiments/cv/run_grouped_cv.py --mode kaggle_retrain)
python -u experiments/selective_prediction/run_e8_e9_e10_e12.py

# 5. Open Presentation & Interactive CV Learning Companion directly in any browser
# presentation/index.html
# docs/04_CORE_COMPUTER_VISION_EXPLAINED.html
```
