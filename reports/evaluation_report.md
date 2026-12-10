# WeldSight-Q — Experimental Evaluation Report (E1–E12)

> **Dataset:** `RIAWELC-RS v1.0.0` (Training `15,663` across 15 radiographs | Validation `3,572` across 8 radiographs | Testing `2,729` across 6 radiographs | Total `21,964` patches across 29 disjoint source radiographs)  
> **Strict Split Discipline:** All quality thresholds, temperature scaling parameters ($T_{\text{ResNet18}}, T_{\text{EfficientNetB0}}$), domain-shift thresholds, and QGSE selective thresholds were derived exclusively on the `training`/`validation` splits and frozen in [default_config.json](../configs/default_config.json) prior to evaluating once on the untouched `testing` split (`N=2,729`, 6 source radiographs).  
> **Track Labeling:** **Track A** evaluates the frozen pretrained checkpoints on the official `15/8/6` split (`EXECUTED`). **Track B** covers 29-radiograph `StratifiedGroupKFold(5)` feasibility (`EXECUTED`), 6-radiograph cluster bootstrap CIs (`EXECUTED`), LORO sensitivity (`EXECUTED`), 8-radiograph LORO OOF calibration (`EXECUTED`), 5-fold frozen-embedding linear-probe diagnostic (`EXECUTED`), and full end-to-end Kaggle T4 fold retraining via `run_grouped_cv.py --mode kaggle_retrain` (`SCRIPT-READY ONLY; NOT EXECUTED LOCALLY`).

---

## 1. Track A Baselines & Dual-Model Comparison (E1–E3, Official Test Split N=2,729)

Verified directly from [baseline_comparison.json](../experiments/baseline/baseline_comparison.json) and saved inference caches:

| Model / Policy | Accuracy | Balanced Acc | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| **E1: ResNet18 (PyTorch, FP32)** | 79.99% | 75.63% | 76.62% | 75.63% | 0.7384 |
| **E2: EfficientNetB0 (TF/Keras)** | 81.86% | 78.25% | 80.03% | 78.25% | 0.7635 |
| **E3: Calibrated Dual-Model Mean (Uncensored)** | **83.00%** | **79.74%** | **81.87%** | **79.74%** | **0.7768** |

*(Note: Kaggle FP16 autocast notebook metrics in [test_metrics.json](../models/resnet18/test_metrics.json) report `80.03%` / `2,184` correct vs `79.99%` / `2,183` correct in FP32 `ResNet18Adapter` — a 1-patch numerical difference.)*

### Per-Class Test Performance (Recall / F1) & Dominant `crack` vs `lack_of_penetration` Confusion

| Class | Support | ResNet18 Recall / F1 | EfficientNetB0 Recall / F1 | Dual Mean Recall / F1 |
|---|---:|---:|---:|---:|
| `crack` | 442 | 69.00% / 0.5318 | 78.73% / 0.5859 | 81.45% / 0.6097 |
| `lack_of_penetration` | 609 | 34.32% / 0.4609 | 36.45% / 0.4933 | 37.77% / 0.5186 |
| `no_defect` | 541 | 100.00% / 0.9801 | 98.15% / 0.9870 | 100.00% / 0.9927 |
| `porosity` | 1,137 | 99.21% / 0.9809 | 99.65% / 0.9878 | 99.74% / 0.9861 |

- **Dominant Confusion:** Out of `609` true `lack_of_penetration` test patches, `400` (ResNet18), `387` (EfficientNetB0), and **`379`** (Dual Mean) are misclassified as `crack`. Combined with `46` `crack -> lack_of_penetration` errors, `425 / 464` (`91.59%`) of all consensus errors are intra-defect `crack <-> lack_of_penetration` swaps.

![Confusion Matrices E1 and E2](figures/confusion_matrices_e1_e2.png)

---

## 2. E2 — 29-Group Radiograph Audit & `RRT-30R` Domain-Shift Deep Dive

From [analyze_rrt30r_results.json](../experiments/domain_shift/analyze_rrt30r_results.json) (all 29 source groups audited; filename tokens `A80`/`S#` are undocumented in RIAWELC-RS and not interpreted):

| Source Radiograph | Patches | Class Counts (`CR / LOP / ND / PO`) | ResNet18 Acc | EfficientNetB0 Acc | Consensus Acc | Mean JSD |
|---|---:|---|---:|---:|---:|---:|
| `RRT-22R` | 566 | `0 / 228 / 0 / 338` | 92.05% | 85.51% | 91.52% | 0.0553 |
| `RRT-29R` | 265 | `63 / 0 / 104 / 98` | 79.62% | 91.70% | 89.06% | 0.0726 |
| **`RRT-30R`** | **591** | **`0 / 381 / 74 / 136`** | **39.93%** | **48.39%** | **43.99%** | 0.0591 |
| `RRT-42R` | 776 | `175 / 0 / 270 / 331` | 97.29% | 91.62% | 96.65% | 0.0476 |
| `RRT-90R` | 374 | `204 / 0 / 93 / 77` | 81.02% | 94.39% | 91.98% | 0.0833 |
| `RRT-98R` | 157 | `0 / 0 / 0 / 157` | 100.00% | 100.00% | 100.00% | 0.0034 |

- **`RRT-30R` Impact:** Despite having **0** true `crack` patches, `RRT-30R` accounts for **`331` consensus `lack_of_penetration -> crack` errors** (`71.34%` of all `464` test errors and `87.34%` of all `379` LOP→Crack errors), with high mean confidence (`0.9229`) and low inter-model JSD (`0.0609`). Across the remaining 5 test radiographs (`N=2,138`), consensus accuracy is **`93.78%`**.
- **Dev-Only Mitigation Investigation (`15 train + 8 val`, test untouched):** Because the frozen classifiers already reach `98.32%` consensus accuracy on the 8 validation radiographs, a 4-fold `StratifiedGroupKFold` linear probe on concatenated L2-normalized embeddings (`val_oof_acc = 97.03%`, `macro_f1 = 0.9643`) did not outperform the CNNs on ID validation, confirming that unseen radiograph shift is best addressed via two-stage `P(defect)` screening and `Crack / Lack of Penetration` ambiguity candidate sets rather than dev-threshold tuning.

![RRT-30R Visual Patch Comparison Grid](figures/rrt30r_comparison_grid.png)

---

## 3. E4 — Dual-Classifier Disagreement & U-Net Spatial Behavior

- **E4 Disagreement ([disagreement_results.json](../experiments/disagreement/disagreement_results.json)):** Models agree on `89.89%` (`2,453 / 2,729`) of test patches (`15.45%` error rate) and disagree on `276` patches (`30.80%` error rate — **`1.993×`** higher). Mean JSD is `0.04919` on correct predictions vs `0.09196` on incorrect predictions (`JSD error-detection AUROC = 0.66362`).
- **Weakly Supervised U-Net Spatial Analysis ([baseline_comparison.json](../experiments/baseline/baseline_comparison.json)):** RIAWELC-RS contains no independent expert pixel masks; Dice/IoU against pseudo-masks is intentionally omitted. Defect vs `no_defect` peak probability AUROC is `0.99271` (`fg_area >= 0.5` AUROC `0.98165`), yet `no_defect` patches exhibit `mean peak prob = 0.7443` (`mean fg area = 1.20%`).

![U-Net Class Activation E4](figures/unet_class_distributions_e4.png)

---

## 4. E5 & E6 — Image-Quality Robustness (13 Conditions) & Perturbation Stability

### E5: Controlled Degradation Robustness ([robustness_results.json](../experiments/robustness/robustness_results.json), Test N=2,729 per Condition)

| Degradation Condition | ResNet18 Acc / F1 | EfficientNetB0 Acc / F1 | Quality Flagged | QGSE Coverage | QGSE Review Rate | QGSE Accepted Acc / F1 |
|---|---:|---:|---:|---:|---:|---:|
| Clean Official Test | 79.99% / 0.7384 | 81.86% / 0.7635 | 1.39% | 84.57% | 15.43% | **85.44%** / 0.7549 |
| Gaussian Noise ($\sigma=12$) | 79.77% / 0.7329 | 76.99% / 0.6811 | 6.23% | 79.00% | 21.00% | **82.98%** / 0.6835 |
| Gaussian Noise ($\sigma=25$) | 75.05% / 0.6652 | 73.29% / 0.6290 | **100.00%** | 0.00% | **100.00%** | — (all deferred) |
| Gaussian Blur ($k=5$) | 80.51% / 0.7475 | 82.41% / 0.7733 | 9.16% | 74.61% | 25.39% | **86.05%** / 0.7692 |
| Gaussian Blur ($k=9$) | 81.97% / 0.7630 | 82.01% / 0.7627 | 12.42% | 70.65% | 29.35% | **86.41%** / 0.7642 |
| Motion Blur ($L=9$) | 82.26% / 0.7548 | 81.20% / 0.7510 | 9.89% | 72.70% | 27.30% | **87.65%** / 0.7514 |
| Motion Blur ($L=15$) | 81.60% / 0.7220 | 83.91% / 0.7694 | 10.81% | 74.46% | 25.54% | **88.68%** / 0.7363 |
| Reduced Contrast ($\alpha=0.5$) | 81.02% / 0.7500 | 80.91% / 0.7439 | 22.24% | 66.58% | 33.42% | **85.58%** / **0.7785** |
| Reduced Contrast ($\alpha=0.3$) | 78.75% / 0.7205 | 78.20% / 0.7022 | 34.44% | 57.13% | 42.87% | **81.72%** / **0.7456** |
| Brightness Dark (`-45`) | 80.58% / 0.7487 | 81.17% / 0.7591 | 5.46% | 78.49% | 21.51% | **88.66%** / **0.7910** |
| Brightness Bright (`+45`) | 78.05% / 0.7048 | 78.20% / 0.6996 | 38.95% | 51.37% | 48.63% | **85.95%** / **0.7428** |
| JPEG Compression ($Q=25$) | 80.25% / 0.7413 | 81.17% / 0.7548 | 1.39% | 84.54% | 15.46% | **85.13%** / 0.7478 |
| JPEG Compression ($Q=10$) | 78.56% / 0.7206 | 77.57% / 0.7077 | 2.64% | 78.49% | 21.51% | **85.15%** / **0.7290** |

![Robustness Degradation Curves E5](figures/robustness_e5.png)

### E6: Per-Image Perturbation Stability ([stability_results.json](../experiments/stability/stability_results.json))
Across 4 mild perturbations (`contrast 0.90x`, `noise sigma=4`, `blur 3x3 s=0.6`, `brightness +12`), `2,584 / 2,729` pass the stability gate (`flip_rate <= 0.25` and `mean_jsd <= 0.06`). Error rate rises monotonically across tiers: **`stable`** (`2,370` / `86.85%`, error **`14.81%`**), **`moderate`** (`214` / `7.84%`, error **`27.57%`**), and **`unstable`** (`145` / `5.31%`, error **`37.24%`**).

---

## 5. E7 — Patch-Level Embedding Domain-Shift Indicator

From [domain_shift_results.json](../experiments/domain_shift/domain_shift_results.json):
- **Reference Fit (Training-Only `N=15,663`):** Ledoit-Wolf shrinkage covariance (`+1e-3*I`) on ResNet18 `avgpool` (`512-d`) and EfficientNetB0 `gap` (`1280-d`) exported to `experiments/domain_shift/train_reference_stats.npz`. Validation-calibrated (`N=3,572`) thresholds: `moderate_threshold_val_p95 = 5.23085`, `high_threshold_val_p99 = 10.74901`.
- **Honest Test Finding:** On test, global Mahalanobis embedding distance yields `AUROC = 0.49853` (`0.61045` ResNet18, `0.41008` EfficientNetB0) for separating `RRT-30R` from the other 5 test films (`TPR = 0.0%` at val `p95`/`p99`; `RRT-30R` `mean_combined_z = 1.0113` vs `RRT-98R` `3.1611`), and `AUROC = 0.52932` for error detection. Because `RRT-30R` `lack_of_penetration` patches map directly onto the training `crack` manifold in penultimate feature space, embedding-distance OOD alone cannot isolate covariate-shifted subtype errors — reinforcing why Two-Stage `P(defect)` screening and `Crack / LOP` ambiguity candidate sets are needed.

![Domain Shift E7](figures/domain_shift_e7.png)

---

## 6. E8, E9, E10 — Matched-Coverage Selective Prediction, Two-Stage Screening & U-Net Ablation

### E8: Exact Matched-Coverage Comparison ([matched_coverage_e8.json](../experiments/selective_prediction/matched_coverage_e8.json), Test N=2,729)

| Selector | 50% Cov Acc (Cluster 95% CI) | 60% Cov Acc | 70% Cov Acc | 80% Cov Acc (Cluster 95% CI) | 90% Cov Acc | 80% False Clears |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18 Confidence | 92.60% `[75.9%, 100.0%]` | 90.84% | 88.80% | 86.90% `[66.9%, 99.5%]` | 83.92% | 1 (`0.19%`) |
| EfficientNetB0 Confidence | 94.06% `[80.4%, 99.9%]` | 92.73% | 90.58% | 87.49% `[69.3%, 99.1%]` | 85.02% | 0 (`0.00%`) |
| Dual Confidence | 93.77% `[77.7%, 100.0%]` | 91.88% | 89.16% | 86.53% `[66.8%, 99.2%]` | 85.18% | 0 (`0.00%`) |
| Disagreement JSD | 89.96% `[67.9%, 99.9%]` | 88.88% | 87.91% | 85.71% `[66.3%, 98.5%]` | 83.96% | 0 (`0.00%`) |
| Old U-Net-Gated QGSE | 93.26% `[76.1%, 100.0%]` | 90.96% | 88.59% | 86.03% `[65.8%, 99.1%]` | 84.49% | 0 (`0.00%`) |
| No-U-Net QGSE | 93.26% `[76.1%, 100.0%]` | 91.08% | 88.64% | 86.17% `[66.0%, 99.1%]` | 84.45% | 1 (`0.19%`) |
| **Improved QGSE (No U-Net)** | **93.18%** `[75.8%, 100.0%]` | **90.96%** | **88.64%** | **86.21%** `[66.1%, 99.2%]` | **84.32%** | **0 (`0.00%`)** |

*Important Per-Class Coverage Insight:* At `50%` coverage, `EfficientNetB0 Confidence` achieves `94.06%` raw accuracy primarily by accepting `93.49%` of easy `porosity` patches while rejecting `71.72%` of `no_defect` and `87.10%` of `crack`. `Improved QGSE` preserves balanced `no_defect` automation (`64.33%` at 50% coverage; `96.12%` at 80% coverage) with **`0` false clears** through 80% coverage without needing the U-Net hard gate.

![Matched Coverage Comparison E8](figures/matched_coverage_e8.png)

### E9: Two-Stage `P(defect)` Screening & Candidate Sets ([two_stage_screening_e9.json](../experiments/selective_prediction/two_stage_screening_e9.json))
- **Stage A (`P(defect) = 1 - P(no_defect)`):** Validation `AUROC = 1.0000`, Test `AUROC = 0.99998`, `AUPRC = 1.0000`. At screening threshold `0.20`, Stage A achieves `99.954%` sensitivity (`1` missed defect; `false_clear_rate_among_clears = 0.191%`) and `96.67%` `no_defect` specificity (`0` missed defects at `0.10`).
- **Stage B & Candidate Sets:** True-defect subtype accuracy is `78.79%` (`425 / 464` subtype errors = `91.59%` are `crack <-> lack_of_penetration`). Using `{crack, lack_of_penetration}` candidate sets raises coverage of the true class from `83.00% -> 85.86%` on test (`98.80%` on val, `43.99% -> 49.07%` on `RRT-30R`) and recovers `16.81%` (`78 / 464`) of top-1 errors at mean set size `1.0813`.

![Two-Stage Screening E9](figures/two_stage_screening_e9.png)

### E10: Full Ablation & U-Net Hard-Gate Audit ([ablation_e10.json](../experiments/selective_prediction/ablation_e10.json))

| Variant (Official Test Split, N=2,729) | Coverage | Accepted Acc | Patch 95% CI | Cluster 95% CI | Macro-F1 | False Clears |
|---|---:|---:|---|---|---:|---:|
| 1. Baseline Dual Consensus (No Gate) | 100.00% | 83.00% | `[81.61%, 84.43%]` | `[61.68%, 95.49%]` | 0.7768 | 8 (`0.37%`) |
| 2. + Quality Gate (`Q`) | 98.61% | 83.13% | `[81.64%, 84.58%]` | `[62.59%, 95.77%]` | 0.7794 | 8 (`0.37%`) |
| 4. + Q + Uncertainty + Agreement (No U-Net) | 84.57% | 85.44% | `[83.97%, 86.87%]` | `[61.81%, 98.41%]` | 0.7549 | 1 (`0.06%`) |
| 5. Old QGSE (+ U-Net Hard Gate) | 83.99% | 85.38% | `[83.94%, 86.78%]` | `[60.88%, 98.45%]` | 0.7553 | 0 (`0.00%`) |
| **8. Improved QGSE (+ Stability + 2-Stage + Shift p99, No U-Net)** | **84.10%** | **85.36%** | `[83.83%, 86.80%]` | `[62.95%, 98.41%]` | 0.7487 | 1 (`0.06%`) |

- **Why U-Net Was Removed as a Hard Gate:** On validation, the U-Net conflict rule flagged `160` extra cases passing Quality+Uncertainty+Agreement, of which **`159 / 160` (`99.38%`) were false alarms on true `no_defect`**. On test, **`15 / 16` (`93.75%`) were false alarms on `no_defect`**, lowering coverage (`84.57% -> 83.99%`) and accepted accuracy (`85.44% -> 85.38%`). U-Net is therefore retained strictly as supporting visual pseudo-mask evidence.

---

## 7. E11 + E3 — Track B Grouped Evaluation, Cluster CIs, LORO & Calibration

From [grouped_cv_results.json](../experiments/cv/grouped_cv_results.json):
- **5-Fold CV Feasibility Across All 29 Radiographs:** `StratifiedGroupKFold(5)` IS feasible (`0` missing classes in all 5 folds; 5–7 radiographs and `3,938–4,839` patches per fold), whereas plain `GroupKFold(5)` fails (`crack = 0` in Fold 1). Full end-to-end CNN fold retraining is implemented in `experiments/cv/run_grouped_cv.py --mode kaggle_retrain` (**script-ready for Kaggle T4 GPU; NOT executed locally**).
- **Track A Patch CI vs Track B 6-Radiograph Cluster 95% CI (5,000 bootstraps):**
  - ResNet18 (`79.99%`): patch `[78.53%, 81.50%]` vs cluster `[58.16%, 94.77%]` (`12.33×` wider)
  - EfficientNetB0 (`81.86%`): patch `[80.40%, 83.33%]` vs cluster `[64.53%, 93.60%]` (`9.92×` wider)
  - Dual Consensus (`83.00%`): patch `[81.53%, 84.35%]` vs cluster `[63.06%, 95.49%]` (`11.49×` wider)
- **LORO Test Sensitivity:** Dropping `RRT-30R` raises Dual Consensus accuracy from `83.00%` to **`93.78%`** (`+10.78%`) and Macro-F1 from `0.7768` to **`0.9031`** (`+0.1263`).
- **Calibration (Track A, Ensemble, and LORO OOF):**

| Calibration Variant | Val ECE / Brier / NLL | Test ECE / Brier / NLL |
|---|---|---|
| ResNet18 Uncalibrated → Calibrated ($T=1.8639$) | `0.0116 / 0.0354 / 0.0914` → `0.0057 / 0.0348 / 0.0704` | `0.1724 / 0.3593 / 1.5217` → `0.1456 / 0.3335 / 0.8651` |
| EfficientNetB0 Uncalibrated → Calibrated ($T=1.6745$) | `0.0160 / 0.0443 / 0.1141` → `0.0052 / 0.0419 / 0.0915` | `0.1493 / 0.3215 / 1.0170` → `0.1267 / 0.3022 / 0.6508` |
| **Mean of Calibrated Probs (Default)** | `0.0126 / 0.0315 / 0.0690` | **`0.1144 / 0.2936 / 0.6449`** |
| Independently Calibrated Ensemble ($T_{\text{ens}}=0.8380$) | `0.0071 / 0.0303 / 0.0667` | `0.1185 / 0.2982 / 0.7376` |

*Ensemble Calibration Caveat:* Fitting $T_{\text{ens}} = 0.8380 < 1$ sharpens ID validation (`ECE 0.0126 -> 0.0071`; similarly on 8-radiograph LORO OOF `0.0116 -> 0.0086`), but slightly worsens OOD test ECE (`0.1144 -> 0.1185`) and NLL (`0.6449 -> 0.7376`), so `ensemble_calibration_applied` defaults to `false` in production.
- **Track B 5-Fold Frozen-Embedding Linear-Probe Diagnostic (All 29 Radiographs):** OOF Dual Probe accuracy `92.91%` (`fold mean=92.95%, std=6.45%`); even with all 29 radiographs in 5-fold CV, `RRT-30R` (`50.09%`) and `RRT-13R` (`55.83%`) remain the hardest shifted groups (note: frozen backbones were pretrained on the 15 training radiographs, so this probe measures group variance rather than de-novo CNN generalization).

![Track B Grouped CV E11](figures/grouped_cv_e11.png)

---

## 8. E12 — Systematic Error Analysis & Limitations

From [error_analysis.json](../experiments/baseline/error_analysis.json): out of `464` consensus test errors, **`331` (`71.34%`)** originate in `RRT-30R`, `78` are recovered within Stage B ambiguity candidate sets, and `128` are intercepted for human review by Improved QGSE.

### Key Limitations
1. **Small Test Radiograph Population:** Official test split (`2,729` patches) comes from only **6 source radiographs**, yielding wide cluster CIs (`[63.06%, 95.49%]`).
2. **Patch-Level Domain Contract:** Validated for `64×64` to `512×512` patches only; full-radiograph strip inspection is not yet validated.
3. **Weakly Supervised Segmentation:** `segmentation_unet_v2.keras` was trained on Grad-CAM pseudo-masks and serves solely as visual supporting evidence, not expert pixel truth.
4. **No Cross-Dataset Claim & No Industrial Certification:** External datasets (e.g., GDXray Welds) are not bundled or evaluated; outputs are research screening indicators, not certified NDT acceptance.
