# WeldSight-Q — Presentation Quick-Reference Cheat Sheet

Use this 2-page guide right before presenting or defending technical viva questions.

---

## 1. 30-Second Elevator Pitch
> "**WeldSight-Q** is a patch-level radiographic weld screening prototype built around strictly three models: `ResNet18` and `EfficientNetB0` for independent 4-class classification, plus a weakly supervised `U-Net` as supporting visual evidence. Rather than emitting blind guesses, our **Quality-Gated Selective Ensemble (QGSE)** evaluates classical image quality `Q`, validation-calibrated confidence, `JSD` disagreement, 4-perturbation stability, patch domain-shift distance, and two-stage `P(defect)` + candidate class sets—reporting an explicit **4-state gate matrix** (`PASSED`, `FAILED`, `NOT EVALUATED`, `UNAVAILABLE`) and routing risky patches to **`HUMAN REVIEW REQUIRED`** with plain-English explanations."

---

## 2. Strictly Three Core Models (`models/asset_manifest.json`)

| Model | Framework | File & Audited Size | Input Contract | Probes & Grad-CAM | Role / Test Acc |
|---|---|---|---|---|---|
| **ResNet18** | PyTorch 2.4 | `models/resnet18/best_resnet18.pth` (`42.719 MB`) | `(B, 3, 224, 224)` `[0,1]` + ImageNet norm | `avgpool` `512-d`, `layer4[-1].conv2` | Classifier 1 (`79.99%` FP32) |
| **EfficientNetB0** | TF/Keras 3.13 | `classifier_efficientnetb0_v1.keras` (`44.318 MB`) | `(B, 227, 227, 1)` raw **`[0.0, 255.0]`** | `gap` `1280-d`, `top_activation` | Classifier 2 (`81.86%`) |
| **U-Net (EffNetB0 Enc)** | TF/Keras 3.13 | `segmentation_unet_v2.keras` (`98.068 MB`) | `(B, 224, 224, 1)` raw **`[0.0, 255.0]`** | `segmentation_output` sigmoid | Visual aid only (`0.9927` defect AUROC; non-gating) |

- **Canonical class order:** `0: crack`, `1: lack_of_penetration`, `2: no_defect`, `3: porosity`
- **Startup order:** `tensorflow` before `torch`, `sys.modules["pyarrow"] = None`, sequential inference.

---

## 3. Dataset (`RIAWELC-RS v1.0.0`) & Patch Scope
- **Total unique images:** `21,964` (`227x227` mode `L` grayscale; internal README still quotes `224x224`).
- **29 Disjoint Groups (`^([^_]+)_`):** Train `15,663` (15 groups) | Val `3,572` (8 groups incl. `bam5`) | Test `2,729` (**6 films**: `RRT-22R`, `29R`, `30R`, `42R`, `90R`, `98R`). `A80`/`S#` tokens undocumented.
- **Patch Contract:** `64..512 px`, `<= 10 MB`, magic-byte validated. Full weld strips out of scope.

---

## 4. Key Numbers to Memorize (Untouched Test `N = 2,729`)
- **Track A Baselines (E1–E3):** ResNet18 `79.99%` (`0.7384` F1), EffNetB0 `81.86%` (`0.7635` F1), Dual Mean **`83.00%`** (`0.7768` F1; `379/609` `LOP -> crack`).
- **`RRT-30R` Shift (E2/E7):** `43.99%` consensus acc (`331/464` = `71.34%` of all test errors at `0.9229` conf, `0.0609` JSD); other 5 films = **`93.78%`** (`+10.78%` LORO). E7 Mahalanobis AUROC on `RRT-30R` = **`0.4985`** (val `p95=5.23085`, `p99=10.74901`).
- **Track B Cluster 95% CIs (`5,000` bootstraps):** Dual Consensus patch CI `[81.53%, 84.35%]` vs. 6-film cluster CI **`[63.06%, 95.49%]`** (`11.49x` wider). `StratifiedGroupKFold(5)` feasible (`0` missing classes); `--mode kaggle_retrain` T4-ready (unexecuted locally).
- **Calibration (E6/E11):** `T_rn=1.8639`, `T_eff=1.6745` -> mean calibrated ensemble hits **`0.1144` ECE**, **`0.6449` NLL** (extra `T_ens=0.8380` worsens OOD test `0.1185` ECE / `0.7376` NLL).
- **Disagreement (E4) & Stability (E6):** Disagree (`10.11%`) error = **`30.80%`** vs. Agree (`89.89%`) **`15.45%`** (`1.993x`). Stability error: `stable` `14.81%` vs. `moderate` `27.57%` vs. `unstable` **`37.24%`**.
- **Noise Stress Test (E5):** `sigma=25` drops standalone to `73–75%`; QGSE defers **`100.0%`**.
- **U-Net Hard-Gate Ablation (E10):** Hard gate flagged `159/160` (`99.38%`) val & `15/16` (`93.75%`) test `no_defect` false alarms -> removed (`Improved QGSE No U-Net`: `84.10%` cov, `85.36%` acc).
- **Matched Coverage (E8) & Two-Stage (E9):** Improved QGSE scores `93.18 / 90.96 / 88.64 / 86.21 / 84.32%` acc across `50–90%` coverage with **`0` false clears** up to `80%` cov. Stage A `P(defect)` Test AUROC = **`0.99998`** (`99.954%` sensitivity at `0.20`); `{crack, LOP}` candidate sets lift coverage `83.00% -> 85.86%`.

---

## 5. Sixteen Likely Audience Questions & Defensible Answers

1. **Why did validation accuracy (`~97.9%`) drop to `80–83%` on testing?**
   - Strict source-film separation (`0` overlap): `RRT-30R` alone causes `331/464` (`71.34%`) of test errors (`43.99%` acc), while the other 5 test films average `93.78%`.
2. **Why did Mahalanobis domain-shift detection get only `0.4985` AUROC on `RRT-30R`?**
   - Because `RRT-30R` `lack_of_penetration` patches map directly *onto* the training `crack` manifold in penultimate feature space—proving OOD distance alone cannot catch covariate-shifted subtype swaps.
3. **If embedding distance missed `RRT-30R`, how do you protect safety?**
   - Two-Stage `P(defect)` (`0.99998` AUROC) prevents false `no_defect` clears, and Stage B `{crack, LOP}` candidate chips surface subtype ambiguity cleanly (`83.00% -> 85.86%` coverage).
4. **Why are Cluster Bootstrap CIs `9.9x–12.3x` wider than Patch CIs?**
   - Patches from the same film are correlated; resampling the `6` test radiographs (`[63.06%, 95.49%]`) captures true film-to-film variance instead of pretending `2,729` independent coin flips.
5. **Why is `StratifiedGroupKFold(5)` feasible when `GroupKFold(5)` fails?**
   - `lack_of_penetration` and `crack` are absent from several radiographs; plain `GroupKFold` puts zero `crack` patches in Fold 1, whereas `StratifiedGroupKFold(5)` preserves all 4 classes in every fold.
6. **Did you run full 5-fold CNN retraining locally?**
   - No—local CPU ran diagnostic OOF/cluster-bootstrap/LORO evaluations (`92.91%` OOF linear probe); full CNN fold retraining (`--mode kaggle_retrain`) is script-ready for Kaggle T4 GPU.
7. **Why default `ensemble_calibration_applied = false` when individual T-scaling helped?**
   - Mean of individually calibrated probs already gives the best test ECE (`0.1144`) and NLL (`0.6449`); fitting `T_ens=0.8380` on validation slightly worsens OOD test ECE (`0.1185`) and NLL (`0.7376`).
8. **Why remove U-Net as a hard classification gate?**
   - U-Net was trained on weak Grad-CAM pseudo-masks (`no_defect` patches still average `0.7443` peak prob); E10 showed its hard gate flagged `99.38%` val / `93.75%` test false alarms on true `no_defect`.
9. **Why keep U-Net in the 3-model architecture then?**
   - It still provides strong defect-vs-clean spatial discrimination (`0.9927` AUROC) as **supporting visual evidence** alongside Grad-CAM (never a 3rd vote or millimeter ruler).
10. **Why compare selectors at matched coverage (`50%–90%`) in E8?**
    - Comparing policies at different coverages hides abstention bias. At `50%` coverage, `EffNet Conf` hits `94.06%` only by cherry-picking `93.5%` easy `porosity` while rejecting `71.7%` of `no_defect`, whereas `Improved QGSE` keeps balanced class coverage with `0` false clears through `80%`.
11. **Why replace boolean flags with 4-state gates (`PASSED`/`FAILED`/`NOT EVALUATED`/`UNAVAILABLE`)?**
    - So skipped toggles (`include_stability=false`, `include_segmentation=false`) or missing artifacts (`UNAVAILABLE`) are never misleadingly shown as `PASSED`.
12. **Why reject images over `512x512` instead of resizing a full 4000px radiograph?**
    - Downsampling a full weld strip to `224x224` erases hairline cracks; v1 enforces a patch-level contract (`64..512 px`) until validated sliding-window tiling is added.
13. **How is Prediction Stability distinct from Quality `Q`?**
    - `Q` measures input scan properties (blur, Immerkær noise, contrast, clipping); Stability measures neural boundary fragility under 4 mild transforms (`0.90x` contrast, `sigma=4` noise, `3x3` blur, `+12` brightness).
14. **Why can't WeldSight-Q report crack length in millimeters?**
    - Cropped `227x227` `RIAWELC-RS` patches lack geometric magnification metadata or an IQI wire reference.
15. **What do `A80` and `S#` in filenames mean?**
    - Neither the `RIAWELC-RS` README nor training notebook defines them; we intentionally avoid inventing meanings for undocumented tokens.
16. **How does the audit trail protect human authority?**
    - `PATCH /api/inspection/{id}/review` stores `reviewer_name`, `reviewer_decision`, `reviewer_notes`, and UTC timestamp separately in SQLite without overwriting original AI verdicts or `original.png`.
