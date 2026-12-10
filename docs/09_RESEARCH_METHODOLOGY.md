# Research Methodology & Experimental Evaluation (Track A + Track B, E1–E12)

All evaluation results reported here were measured strictly on `RIAWELC-RS v1.0.0` (`21,964` patches across `29` disjoint source radiographs: `15,663` train / `3,572` val / `2,729` test). Test labels were **never** used to fit temperatures ($T$), quality cutoffs, domain-shift percentiles, or QGSE thresholds.

---

## 1. Track A vs. Track B Evaluation Design

| Evaluation Track | Scope & Protocol | Execution Status |
|---|---|---|
| **Track A (Official Fixed Split)** | Preserves exact `RIAWELC-RS` `15 / 8 / 6` split (`N=2,729` test patches across `6` unseen source radiographs). | **Executed & verified** (`E1–E10`, `E12`) |
| **Track B (29-Group CV & Cluster CIs)** | Evaluates `StratifiedGroupKFold(5)` feasibility across all `29` source radiographs (parsed on `^([^_]+)_`, preserving `bam5`), `5,000`-resample **cluster bootstrap** CIs, Leave-One-Radiograph-Out (`LORO`) sensitivity, LORO OOF calibration, and 5-fold frozen-embedding linear-probe diagnostics. | **Diagnostic & statistical checks executed locally** (`experiments/cv/grouped_cv_results.json`); full 5-fold CNN retraining (`run_grouped_cv.py --mode kaggle_retrain`) is **script-ready for Kaggle T4 GPU (not executed locally)** |

### Existing Model Training Summary (Reused Without Retraining)
- **ResNet18 (`models/resnet18/best_resnet18.pth`):** Two-stage ImageNet transfer learning on `15,663` training patches (`2` head + `12` full `AdamW` epochs, class-weighted `CrossEntropyLoss`); epoch 13 saved at validation Macro-F1 `0.97567`.
- **EfficientNetB0 (`classifier_efficientnetb0_v1.keras`):** Pretrained `RIAWELC-RS` TF/Keras classifier (`(B, 227, 227, 1)` `[0.0, 255.0]`).
- **U-Net (`segmentation_unet_v2.keras`):** Pretrained `EfficientNetB0`-encoder U-Net trained on weakly supervised Grad-CAM pseudo-masks.

---

## 2. E1–E3: Track A Baselines & `crack` vs. `lack_of_penetration` Confusion

Verified from `experiments/baseline/baseline_comparison.json` (`N=2,729` test):

| Variant | Accuracy | Balanced Acc | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| **E1: ResNet18 (FP32 adapter)** | `79.99%` | `75.63%` | `76.62%` | `75.63%` | `0.7384` |
| **E2: EfficientNetB0** | `81.86%` | `78.25%` | `80.03%` | `78.25%` | `0.7635` |
| **E3: Dual Calibrated Mean (100% cov)** | **`83.00%`** | **`79.74%`** | **`81.87%`** | **`79.74%`** | **`0.7768`** |

*(Note: Kaggle FP16 autocast `models/resnet18/test_metrics.json` reports `80.03%` / `2,184` correct vs. `79.99%` / `2,183` correct in FP32 — a 1-patch numerical boundary difference.)*

### Per-Class Recall / F1 (`N=2,729`)
- `crack` (`442`): ResNet18 `69.00% / 0.5318` | EffNetB0 `78.73% / 0.5859` | Dual Mean `81.45% / 0.6097`
- `lack_of_penetration` (`609`): ResNet18 **`34.32% / 0.4609`** | EffNetB0 **`36.45% / 0.4933`** | Dual Mean **`37.77% / 0.5186`**
- `no_defect` (`541`): ResNet18 `100.00% / 0.9801` | EffNetB0 `98.15% / 0.9870` | Dual Mean `100.00% / 0.9927`
- `porosity` (`1,137`): ResNet18 `99.21% / 0.9809` | EffNetB0 `99.65% / 0.9878` | Dual Mean `99.74% / 0.9861`

Out of `609` true `lack_of_penetration` test patches, `400` (ResNet18), `387` (EffNetB0), and **`379`** (Dual Mean) are misclassified as `crack`. Together with `46` `crack -> lack_of_penetration` errors, `425 / 464` (`91.59%`) of consensus errors are intra-defect `crack <-> lack_of_penetration` swaps.

---

## 3. E2 & E7: `RRT-30R` Deep Dive & Patch Domain-Shift Indicator

From `experiments/domain_shift/analyze_rrt30r_results.json` and `domain_shift_results.json` (`A80`/`S#` filename tokens are undocumented in RIAWELC-RS and not interpreted):

| Source Film | Patches | Classes (`CR / LOP / ND / PO`) | ResNet18 Acc | EffNetB0 Acc | Consensus Acc | Mean JSD |
|---|---:|---|---:|---:|---:|---:|
| `RRT-22R` | `566` | `0 / 228 / 0 / 338` | `92.05%` | `85.51%` | `91.52%` | `0.0553` |
| `RRT-29R` | `265` | `63 / 0 / 104 / 98` | `79.62%` | `91.70%` | `89.06%` | `0.0726` |
| **`RRT-30R`** | **`591`** | **`0 / 381 / 74 / 136`** | **`39.93%`** | **`48.39%`** | **`43.99%`** | `0.0591` |
| `RRT-42R` | `776` | `175 / 0 / 270 / 331` | `97.29%` | `91.62%` | `96.65%` | `0.0476` |
| `RRT-90R` | `374` | `204 / 0 / 93 / 77` | `81.02%` | `94.39%` | `91.98%` | `0.0833` |
| `RRT-98R` | `157` | `0 / 0 / 0 / 157` | `100.00%` | `100.00%` | `100.00%` | `0.0034` |

- **`RRT-30R` Failure Mode:** Despite `0` true `crack` patches, `RRT-30R` causes **`331` consensus `LOP -> crack` errors** (`71.34%` of all `464` test errors; `87.34%` of all `379` `LOP -> crack` errors) at high mean confidence (`0.9229`) and low JSD (`0.0609`). Excluding `RRT-30R` (`N=2,138`), consensus accuracy across the other 5 test films is **`93.78%`**.
- **E7 Domain-Shift Indicator (`train_reference_stats.npz`):** Ledoit-Wolf whitened Mahalanobis reference statistics fitted strictly on `15,663` training patches (`ResNet18 avgpool 512-d`, `EffNetB0 gap 1,280-d`) with validation thresholds `p95 = 5.23085` and `p99 = 10.74901`. Honest test finding: global embedding distance achieves only `0.49853` AUROC for separating `RRT-30R` from the other 5 test films (`0.61045` ResNet18, `0.41008` EffNetB0; `0%` TPR at `p95`), because `RRT-30R` `lack_of_penetration` patches project directly *onto* the training `crack` manifold. Embedding-distance OOD alone cannot isolate covariate-shifted subtype swaps — motivating Two-Stage `P(defect)` + candidate sets.

---

## 4. E4, E5, E6: Disagreement, 13-Condition Robustness & Stability

- **E4 Disagreement (`disagreement/disagreement_results.json`):** Models agree on `89.89%` (`2,453/2,729`) with `15.45%` error rate, and disagree on `276` patches (`30.80%` error rate — **`1.993x`** higher). Mean JSD nearly doubles on errors (`0.09196` vs. `0.04919`; error-detection `AUROC = 0.66362`).
- **E5 Degradation Robustness (`robustness/robustness_results.json`, 13 conditions $\times$ `2,729`):** Under heavy Gaussian noise ($\sigma=25$), ResNet18 drops to `75.05%` and EfficientNetB0 to `73.29%`, while QGSE's classical Quality Gate defers **`100.00%`** for human review. Across the 12 non-fully-deferred stress conditions (`Noise s12`, `GBlur k5/k9`, `MBlur L9/L15`, `Contrast 0.5x/0.3x`, `Bright -45/+45`, `JPEG Q25/Q10`), QGSE accepted accuracy spans `81.72%–88.68%`.
- **E6 Perturbation Stability (`stability/stability_results.json`):** Across `contrast 0.90x`, `noise sigma=4`, `blur 3x3 s=0.6`, and `brightness +12`, test error rises monotonically across tiers: **`stable`** (`86.85%`, error **`14.81%`**), **`moderate`** (`7.84%`, error **`27.57%`**), and **`unstable`** (`5.31%`, error **`37.24%`**).

---

## 5. E8, E9, E10: Matched Coverage, Two-Stage Screening & U-Net Ablation

### E8: Exact Matched-Coverage Comparison (`matched_coverage_e8.json`, Test `N=2,729`)

| Selector | 50% Acc (Cluster 95% CI) | 60% Acc | 70% Acc | 80% Acc (Cluster 95% CI) | 90% Acc | 80% False Clears |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18 Confidence | `92.60%` `[75.9%, 100.0%]` | `90.84%` | `88.80%` | `86.90%` `[66.9%, 99.5%]` | `83.92%` | `1 (0.19%)` |
| EfficientNetB0 Confidence | `94.06%` `[80.4%, 99.9%]` | `92.73%` | `90.58%` | `87.49%` `[69.3%, 99.1%]` | `85.02%` | `0 (0.00%)` |
| Dual Confidence | `93.77%` `[77.7%, 100.0%]` | `91.88%` | `89.16%` | `86.53%` `[66.8%, 99.2%]` | `85.18%` | `0 (0.00%)` |
| Disagreement JSD | `89.96%` `[67.9%, 99.9%]` | `88.88%` | `87.91%` | `85.71%` `[66.3%, 98.5%]` | `83.96%` | `0 (0.00%)` |
| Old U-Net-Gated QGSE | `93.26%` `[76.1%, 100.0%]` | `90.96%` | `88.59%` | `86.03%` `[65.8%, 99.1%]` | `84.49%` | `0 (0.00%)` |
| No-U-Net QGSE | `93.26%` `[76.1%, 100.0%]` | `91.08%` | `88.64%` | `86.17%` `[66.0%, 99.1%]` | `84.45%` | `1 (0.19%)` |
| **Improved QGSE (No U-Net)** | **`93.18%`** `[75.8%, 100.0%]` | **`90.96%`** | **`88.64%`** | **`86.21%`** `[66.1%, 99.2%]` | **`84.32%`** | **`0 (0.00%)`** |

*Per-Class Balance Note:* At `50%` coverage, `EfficientNetB0 Confidence` reaches `94.06%` by cherry-picking `93.49%` of easy `porosity` while rejecting `71.72%` of `no_defect` and `87.10%` of `crack`. `Improved QGSE` preserves balanced `no_defect` automation (`64.33%` at `50%` coverage; `96.12%` at `80%` coverage) with **`0` false clears** up to `80%` coverage without needing the U-Net hard gate.

### E9: Two-Stage `P(defect)` Screening & Candidate Sets (`two_stage_screening_e9.json`)
- **Stage A (`P(defect) = 1 - P(no_defect)`):** Validation `AUROC = 1.0000`, Test `AUROC = 0.99998`, `AUPRC = 1.0000`. At `0.20`, sensitivity is `99.954%` (`1` missed defect; `false_clear_rate_among_clears = 0.191%`) and `no_defect` specificity is `96.67%` (`0` missed defects at `0.10`).
- **Stage B & Candidate Class Sets:** True-defect subtype accuracy is `78.79%` (`425/464` subtype errors = `91.59%` are `crack <-> LOP`). Using `{crack, lack_of_penetration}` candidate sets raises true-class coverage from `83.00% -> 85.86%` on test (`98.80%` val; `43.99% -> 49.07%` on `RRT-30R`) and recovers `78 / 464` (`16.81%`) top-1 errors at mean set size `1.0813`.

### E10: Full Ablation & U-Net Gate Removal (`ablation_e10.json`)
- Adding the U-Net hard `no_defect` gate flagged `160` extra validation reviews (`159/160 = 99.38%` false alarms on true `no_defect`) and `16` extra test reviews (`15/16 = 93.75%` false alarms on `no_defect`), dropping test coverage `84.57% -> 83.99%` and accuracy `85.44% -> 85.38%`.
- **Improved QGSE (No U-Net, + Stability + 2-Stage + Shift `p99`):** `84.10%` coverage (`2,295` accepted), `85.36%` accepted accuracy (`[83.83%, 86.80%]` patch CI; `[62.95%, 98.41%]` cluster CI), `0.7487` Macro-F1, `1` false clear (`0.06%`).

---

## 6. E11 + E3: Track B Grouped CV, Cluster Bootstrap CIs & Calibration

From `experiments/cv/grouped_cv_results.json`:
- **29-Group CV Feasibility:** `StratifiedGroupKFold(5)` succeeds with `0` missing classes across all 5 folds (`5–7` radiographs and `3,938–4,839` patches/fold), whereas plain `GroupKFold(5)` fails (`crack = 0` in Fold 1). Full CNN fold retraining (`--mode kaggle_retrain`) is script-ready for T4 GPU and unexecuted locally.
- **Patch vs. 6-Radiograph Cluster 95% CIs (`5,000` bootstraps, `N=2,729`):**
  - `ResNet18` (`79.99%`): patch `[78.53%, 81.50%]` vs. cluster **`[58.16%, 94.77%]`** (`12.33x` wider)
  - `EfficientNetB0` (`81.86%`): patch `[80.40%, 83.33%]` vs. cluster **`[64.53%, 93.60%]`** (`9.92x` wider)
  - `Dual Consensus` (`83.00%`): patch `[81.53%, 84.35%]` vs. cluster **`[63.06%, 95.49%]`** (`11.49x` wider)
- **LORO Test Sensitivity:** Dropping `RRT-30R` lifts Dual Consensus accuracy `+10.78%` (`83.00% -> 93.78%`) and Macro-F1 `+0.1263` (`0.7768 -> 0.9031`).
- **Calibration (`Track A` & `Ensemble` & `8-Fold LORO OOF`):**
  - Individual T-scaling ($T_{\text{RN}} = 1.8639$, $T_{\text{EFF}} = 1.6745$) cuts test ECE (`0.1724 -> 0.1456`, `0.1493 -> 0.1267`) and NLL (`1.5217 -> 0.8651`, `1.0170 -> 0.6508`).
  - Default **Mean of Calibrated Probs** gives the best test calibration (`ECE = 0.1144`, `Brier = 0.2936`, `NLL = 0.6449`), whereas fitting $T_{\text{ens}} = 0.8380$ sharpens ID val (`0.0126 -> 0.0071`; 8-fold LORO OOF `0.0116 -> 0.0086`, NLL `0.0758 -> 0.0850`) but slightly worsens OOD test (`ECE 0.1144 -> 0.1185`, `NLL 0.6449 -> 0.7376`).
- **5-Fold Frozen-Embedding Linear-Probe Diagnostic (All 29 Radiographs):** OOF Dual Probe accuracy `92.91%` (`fold mean = 92.95%, std = 6.45%`); `RRT-30R` (`50.09%`) and `RRT-13R` (`55.83%`) remain the hardest shifted groups.

---

## 7. E12: Systematic Test Error Summary (`experiments/baseline/error_analysis.json`)

Out of `464` dual consensus errors on `N=2,729` test patches: **`331` (`71.34%`)** come from `RRT-30R` (non-`RRT-30R` accuracy `93.78%`), `78` errors (`16.81%`) are covered within Stage B candidate sets, and `128` errors are intercepted for human review by Improved QGSE.
