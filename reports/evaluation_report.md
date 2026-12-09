# WeldSight-Q — Experimental Evaluation Report

> **Dataset:** `RIAWELC-RS v1.0.0` (Training `15,663` | Validation `3,572` | Testing `2,729` | Total `21,964`)  
> **Strict Split Discipline:** All quality thresholds, temperature scaling parameters ($T_{\text{ResNet18}}, T_{\text{EfficientNetB0}}$), and QGSE selective thresholds were derived exclusively on the `validation` split (`N=3,572`, 8 source radiographs) and frozen in [default_config.json](file:///C:/Users/jayant/Desktop/WeldSight-Q/configs/default_config.json) prior to evaluating once on the untouched `testing` split (`N=2,729`, 6 source radiographs).

---

## 1. E1, E2, E3 — Baseline Classifiers & Dual-Model Comparison (Official Test Split, N=2,729)

| Model / Policy | Accuracy | Balanced Acc | Macro Precision | Macro Recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| **E1: ResNet18 (PyTorch)** | 79.99% | 75.63% | 76.62% | 75.63% | 0.7384 |
| **E2: EfficientNetB0 (TF/Keras)** | 81.86% | 78.25% | 80.03% | 78.25% | 0.7635 |
| **E3: Calibrated Dual-Model Mean (Uncensored)** | **83.00%** | **79.74%** | **81.87%** | **79.74%** | **0.7768** |

### Per-Class Test Performance (Recall / F1)

| Class | Support | ResNet18 Recall / F1 | EfficientNetB0 Recall / F1 | Dual Mean Recall / F1 |
|---|---:|---:|---:|---:|
| `crack` | 442 | 69.00% / 0.5318 | 78.73% / 0.5859 | 81.45% / 0.6097 |
| `lack_of_penetration` | 609 | 34.32% / 0.4609 | 36.45% / 0.4933 | 37.77% / 0.5186 |
| `no_defect` | 541 | 100.00% / 0.9801 | 98.15% / 0.9870 | 100.00% / 0.9927 |
| `porosity` | 1,137 | 99.21% / 0.9809 | 99.65% / 0.9878 | 99.74% / 0.9861 |

### E3 Agreement & Disagreement Diagnostics (H4)
- **Model Agreement Rate:** `89.89%` (`2,453` agree vs `276` disagree).
- **Error Rate When Agreeing:** `15.45%` vs **Error Rate When Disagreeing:** **`30.80%`** (~2.0× higher error rate under classifier disagreement).
- **Mean Jensen-Shannon Divergence:** `0.0492` (correct predictions) vs **`0.0920`** (misclassified predictions).

### Per-Source-Radiograph Breakdown Across the 6 Test Radiographs

| Source Radiograph | Patches | ResNet18 Acc | EfficientNetB0 Acc | Consensus Acc |
|---|---:|---:|---:|---:|
| `RRT-22R` | 566 | 92.05% | 85.51% | 91.52% |
| `RRT-29R` | 265 | 79.62% | 91.70% | 89.06% |
| `RRT-30R` | 591 | **39.93%** | **48.39%** | **43.99%** |
| `RRT-42R` | 776 | 97.29% | 91.62% | 96.65% |
| `RRT-90R` | 374 | 81.02% | 94.39% | 91.98% |
| `RRT-98R` | 157 | 100.00% | 100.00% | 100.00% |

> **Critical Insight:** Radiograph `RRT-30R` (`591` patches) accounts for most of the `lack_of_penetration` → `crack` confusion across both architectures. Because the official test split contains only **six** source radiographs, a single radiograph shifts overall accuracy and macro-F1 dramatically.

![Confusion Matrices E1 and E2](file:///C:/Users/jayant/Desktop/WeldSight-Q/reports/figures/confusion_matrices_e1_e2.png)

---

## 2. E4 — Weakly Supervised U-Net Behavior Analysis

RIAWELC-RS does **not** include independent expert-annotated pixel-level defect masks; therefore, Dice/IoU against Grad-CAM pseudo-masks is intentionally omitted. Instead, we evaluated verifiable spatial activation behavior on the `2,729` test images:

- **Defect vs. `no_defect` Screening AUROC (U-Net peak probability):** `0.9927` (`foreground_area >= 0.5` AUROC: `0.9817`).
- **Per-Class Test Statistics:**
  - `crack`: mean FG area `18.71%`, mean peak prob `0.9938`, mean p95 prob `0.9265`
  - `lack_of_penetration`: mean FG area `21.74%`, mean peak prob `0.9994`, mean p95 prob `0.9914`
  - `porosity`: mean FG area `7.66%`, mean peak prob `0.9993`, mean p95 prob `0.7284`
  - `no_defect`: mean FG area `1.20%`, mean peak prob `0.7443`, mean p95 prob `0.1108`

Because `no_defect` patches still exhibit occasional localized peaks (`mean peak = 0.7443`), U-Net is used strictly as supporting consistency evidence (`HUMAN_REVIEW` trigger on strong conflict with `no_defect`) rather than a classification vote.

![U-Net Class Activation E4](file:///C:/Users/jayant/Desktop/WeldSight-Q/reports/figures/unet_class_distributions_e4.png)

---

## 3. E6 — Probability Calibration (Temperature Scaling, H3)

Temperatures were fitted strictly on validation logits (`N=3,572`): **$T_{\text{ResNet18}} = 1.8639$**, **$T_{\text{EfficientNetB0}} = 1.6745$**.

| Model & Split | Uncal ECE | Cal ECE | Uncal Brier | Cal Brier | Uncal NLL | Cal NLL |
|---|---:|---:|---:|---:|---:|---:|
| ResNet18 (Validation) | 0.0116 | **0.0057** | 0.0354 | **0.0348** | 0.0914 | **0.0704** |
| EfficientNetB0 (Validation) | 0.0160 | **0.0052** | 0.0443 | **0.0419** | 0.1141 | **0.0915** |
| ResNet18 (Test) | 0.1724 | **0.1456** | 0.3593 | **0.3335** | 1.5217 | **0.8651** |
| EfficientNetB0 (Test) | 0.1493 | **0.1267** | 0.3215 | **0.3022** | 1.0170 | **0.6508** |

Temperature scaling substantially improves test ECE, Brier score, and NLL (-43.1% NLL on ResNet18, -36.0% NLL on EfficientNetB0), confirming **H3**.

![Reliability Diagrams E6](file:///C:/Users/jayant/Desktop/WeldSight-Q/reports/figures/reliability_diagrams_e6.png)

---

## 4. E7 & E8 — Selective Prediction & QGSE Ablation (H5)

Thresholds frozen from validation (`min_calibrated_confidence=0.75`, `min_probability_margin=0.20`, `max_predictive_entropy=0.85`, `max_js_divergence=0.20`, `require_model_agreement=True`, `unet_foreground_area_threshold=0.02`):

| Configuration (Official Test Split, N=2,729) | Coverage | Review Rate | Accepted Acc | Accepted Error | Accepted Macro-F1 | Defect Miss Rate |
|---|---:|---:|---:|---:|---:|---:|
| 1. Baseline Dual Consensus (No Gate) | 100.00% | 0.00% | 83.00% | 17.00% | 0.7768 | 0.37% |
| 2. + Quality Gate (`Q`) | 98.61% | 1.39% | 83.13% | 16.87% | 0.7794 | 0.37% |
| 3. + Quality + Calibrated Uncertainty Gate | 85.78% | 14.22% | **85.48%** | **14.52%** | 0.7608 | 0.06% |
| 4. + Quality + Uncertainty + Agreement/JSD | 84.57% | 15.43% | 85.44% | 14.56% | 0.7549 | 0.06% |
| 5. **Full QGSE (+ U-Net Consistency Gate)** | 83.99% | 16.01% | 85.38% | 14.62% | 0.7553 | **0.00%** |

- Routing `16.01%` (`437 / 2,729`) of test cases to `HUMAN_REVIEW` reduces accepted error from `17.00%` (consensus) / `20.01%` (ResNet18) to `14.62%`, and reduces the **defect miss rate among automatically accepted predictions to `0.00%`** (`0` missed defects), supporting **H5**. Note that `RRT-30R` intra-defect confusion (`lack_of_penetration` vs `crack`) accounts for most remaining accepted errors when both models agree confidently.

![Risk Coverage Curve E7](file:///C:/Users/jayant/Desktop/WeldSight-Q/reports/figures/risk_coverage_e7.png)

---

## 5. E5 — Image-Quality Robustness (H1, H2) — Complete Results (N=2,729 per Condition)

Controlled degradations were generated independently on all `2,729` official test images without modifying the original test archive ([robustness_results.json](file:///C:/Users/jayant/Desktop/WeldSight-Q/experiments/robustness/robustness_results.json)).

| Degradation Condition (Test N=2,729) | ResNet18 Acc / F1 | EfficientNetB0 Acc / F1 | Quality Flagged | QGSE Coverage | QGSE Review Rate | QGSE Accepted Acc / F1 |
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

*(Note: In E5, `run_robustness.py --stage eval` evaluates QGSE using Quality + Calibrated Uncertainty + Agreement/JSD gates across all 13 degraded passes without re-running U-Net per degradation.)*

> **Key Insights on H1, H2, and H5:**
> - Severe Gaussian noise ($\sigma=25$), strong contrast reduction ($\alpha=0.3$), over-brightening (`+45`), and heavy JPEG compression (`Q=10`) degrade both classifiers' macro-F1 (**H1**).
> - The non-neural Quality Gate flags `100.0%` of $\sigma=25$ noise, `38.95%` of `+45` over-brightening, and `34.44%` of $\alpha=0.3$ contrast loss (**H2**).
> - Across all 12 non-fully-deferred degraded conditions, **QGSE Accepted Accuracy** (`81.72%–88.68%`) exceeds both standalone classifiers (**H5**). Mild blur slightly improved raw accuracy on `RRT-30R` by smoothing high-frequency texture that caused `crack` false positives, before degrading ResNet18 F1 at `Motion Blur L=15`.

![Robustness Degradation Curves E5](file:///C:/Users/jayant/Desktop/WeldSight-Q/reports/figures/robustness_e5.png)

---

## 6. External Evaluation Investigation (GDXray Welds)

Literature and dataset inspection confirm that the GRIMA **GDXray Welds** series (`W0001`–`W0003`, <100 full-field radiographs) contains compatible defect categories (`crack`, `porosity`, `lack_of_penetration`) alongside other weld indications (e.g., slag inclusions). However, GDXray is **not bundled** in the workspace and requires separate download and ROI patch-extraction alignment (full radiograph strips vs. RIAWELC-RS `227×227` patches). Cross-dataset accuracy is therefore **not claimed** and remains proposed future work under aligned patch protocols.

---

## 7. Key Limitations

1. **Small Test Radiograph Population:** Official test split (`2,729` patches) comes from only **6 source radiographs**, limiting external generalization claims.
2. **Weakly Supervised Segmentation:** `segmentation_unet_v2.keras` was trained on Grad-CAM pseudo-masks; its output is supporting spatial evidence, not expert-verified localization accuracy or physical defect sizing.
3. **CPU-Only Windows TensorFlow Execution:** On native Windows, TensorFlow >= 2.11 runs on CPU (`tf.config.list_physical_devices('GPU') == []`); CUDA GPU acceleration requires Linux/WSL2/Kaggle.
4. **No Industrial Certification:** Outputs are research screening indicators, not certified NDT pass/fail acceptance.
