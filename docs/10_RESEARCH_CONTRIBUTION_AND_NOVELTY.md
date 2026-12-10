# Research Contribution & Scientific Framing

## 1. Research Title & Primary Research Question

**Research Title:**
> **WeldSight-Q: A Stability-Aware, Uncertainty-Calibrated Selective Inspection Framework for Weld Radiographs**

**Primary Research Question:**
> *Can a quality-aware, uncertainty-calibrated dual-classifier selective screening framework—combining classical image quality (`Q`), inter-architecture disagreement (`JSD`), radiograph-aware perturbation stability, patch-level domain-shift scoring, and two-stage defect screening—improve reliability and error containment on weld radiographs under limited source-film generalization and image degradation?*

---

## 2. Problem Motivation & Industrial NDT Context

Industrial radiographic Non-Destructive Testing (NDT) screens welded joints for internal defects (`crack`, `lack_of_penetration`, `porosity`) versus sound metal (`no_defect`). Standard deep-learning classifiers fail in practical screening because they emit high-confidence predictions even on blurred/noisy images, brittle decision boundaries, subtype ambiguities (`crack` vs. `lack_of_penetration`), or unseen source radiographs (`RRT-30R`). Safe screening requires knowing **when to abstain and escalate to a qualified human inspector**.

---

## 3. What Is Established Prior Art vs. What Is Proposed

| Component | Scientific Status | Explanation |
|---|---|---|
| `ResNet18`, `EfficientNetB0`, `U-Net`, `Grad-CAM` | **Established prior art** | Standard architectures & pretrained `RIAWELC-RS` checkpoints reused strictly (`3` models total) without claiming new network designs. |
| Temperature Scaling, `ECE`, `Brier`, `NLL`, `JSD` | **Established statistical methods** | Standard post-hoc calibration and information-theoretic divergence measures. |
| Classical Quality Metrics (`Laplacian Var`, Immerkær `MAD` noise) | **Established signal processing** | Deterministic non-neural pixel statistics. |
| **WeldSight-Q / QGSE Framework** | **Proposed & empirically evaluated systems integration** | Unifying non-neural quality `Q`, dual-architecture calibrated disagreement, mild perturbation stability, training-only embedding domain-shift detection, two-stage `P(defect)` + candidate sets, and 4-state transparent human-review gating evaluated under grouped validation and matched-coverage protocols. |

---

## 4. Radiograph-Aware Perturbation Stability

WeldSight-Q explicitly separates **input image quality (`Q`)** from **neural decision stability**. A visually sharp, clean patch (`Q = Good`) can still lie on a fragile boundary where minor intensity or blur variations flip the predicted label. `PerturbationStabilityAnalyzer` probes 4 mild radiographic perturbations (`0.90x` contrast, `sigma=4` Gaussian noise, `3x3` blur, `+12` brightness) and quantifies flip rate, probability variation, and per-class probability deltas.

---

## 5. Patch-Level Domain-Shift Risk Indicator

Because `RIAWELC-RS` validation accuracy exceeds `97%` while test accuracy drops sharply on unseen source radiograph `RRT-30R`, WeldSight-Q introduces `DomainShiftAnalyzer` (`backend/decision_engine/domain_shift.py`). Using **training-only** reference statistics (`N=15,663`) of `ResNet18 avgpool` (`512-d`) and `EfficientNetB0 gap` (`1,280-d`) embeddings with validation-only percentile thresholds, it flags patches with elevated feature-space distance relative to training radiographs — transparently scoped as a patch-level statistical indicator without claiming physical film ID detection.

---

## 6. Two-Stage Defect Screening & Candidate Class Sets

Analysis of `RIAWELC-RS` errors shows that the overwhelming majority of mistakes are subtype confusions (`lack_of_penetration` vs. `crack`), rather than missing the presence of a flaw altogether. WeldSight-Q separates:
- **Stage A (`P(defect)`):** $1 - P(\text{no\_defect})$ with a false-clear guard (`>= 0.20`) preventing ambiguous patches from being auto-cleared as `no_defect`.
- **Stage B (Subtype & Candidate Sets):** Surfaces multi-class **Candidate Class Chips** (e.g., `Crack / Lack of Penetration ambiguity`) whenever defect subtypes overlap closely.

---

## 7. Honest U-Net Role Refinement (Ablation Finding E10)

Because `segmentation_unet_v2.keras` was trained on weakly supervised Grad-CAM pseudo-masks (not expert radiographer tracings), Experiment E10 proved that using U-Net as a hard automated gate flagged `159/160` validation false alarms (`99.38%`) and `15/16` test false alarms (`93.75%`) on true `no_defect` patches, slightly lowering both coverage (`84.57% -> 83.99%`) and accepted accuracy (`85.44% -> 85.38%`). WeldSight-Q therefore simplifies U-Net's role strictly to **supporting visual pseudo-mask evidence** alongside Grad-CAM overlays (`use_unet_as_hard_gate: false`), while Improved QGSE (No U-Net) achieves `84.10%` coverage and `85.36%` accepted accuracy.

---

## 8. Track A vs. Track B & Cluster Uncertainty Quantification

Standard patch-level confidence intervals treat `2,729` patches as independent trials even though they derive from only **6 source radiographs**. WeldSight-Q pairs:
- **Track A (Official Fixed Split):** Strict `15 / 8 / 6` train/val/test preservation with zero test tuning.
- **Track B (29-Group Cross-Validation & Cluster Bootstrap):** Source-film-grouped evaluation (`^([^_]+)_` parser preserving `bam5`) and radiograph-cluster bootstrap CIs that honestly expose film-to-film variance.

---

## 9. Matched-Coverage Selective Screening

Comparing gating rules at different automatic coverages is misleading. WeldSight-Q evaluates all uncertainty selectors (`ResNet18` conf, `EfficientNetB0` conf, dual consensus conf, `JSD`, and `QGSE` variants) at **matched coverage levels (`50%`, `60%`, `70%`, `80%`, `90%`)**, reporting accepted accuracy, accepted risk, per-class coverage, and false-clear rate.

---

## 10. Research Hypotheses (`H1`–`H5`)

- **H1 (Degradation Impact):** Controlled radiographic noise, blur, contrast loss, exposure shift, and JPEG compression degrade standalone classifier accuracy.
- **H2 (Non-Neural Quality Association):** Classical quality metrics (`Q`) detect severely degraded inputs upfront before unreliable predictions are accepted.
- **H3 (Calibration Improvement):** Validation-fitted temperature scaling improves Test ECE, Brier score, and NLL without altering top-1 accuracy (subject to checking post-ensemble calibration).
- **H4 (Disagreement, Instability & Shift Signals):** Inter-model disagreement (`JSD`), perturbation instability, and embedding domain-shift distance associate with elevated error rates.
- **H5 (Selective Risk Reduction):** Deferring flagged cases to human review lowers accepted error and false-clear rates relative to unscreened baselines at matched coverage.

---

## 11. Industrial Safety & Non-Certification Posture

WeldSight-Q v1 explicitly enforces a **patch-level scope** (`64..512 px`), preserves original pixels untouched, tracks a 4-state gate matrix (`PASSED`, `FAILED`, `NOT EVALUATED`, `UNAVAILABLE`), maintains immutable AI predictions alongside human reviewer overrides in SQLite, and states everywhere that it is **not** ASME, ISO, or AWS certified NDT software.

---

## 12. Claims Explicitly Avoided

1. **No claim of standalone algorithmic invention** for Temperature Scaling, JSD, or ResNet/EfficientNet/U-Net.
2. **No claim of certified NDT pass/fail weld acceptance.**
3. **No claim of broad cross-site generalization** beyond the `29` source radiographs (`6` test films) of `RIAWELC-RS`.
4. **No claim of expert pixel-level segmentation IoU/Dice** or physical millimeter defect sizing (no IQI scale).
5. **No tuning of temperatures, thresholds, or domain-shift cutoffs on test data.**

---

## 13. Future Research Roadmap

1. **Multi-site external validation:** Collect independent multi-machine weld radiographs across diverse plate thicknesses and exposures.
2. **Full-radiograph sliding-window validation:** Extend patch screening with validated tiling and IQI physical scale calibration.
3. **Expert pixel annotations:** Fine-tune `U-Net` on radiographer-verified defect masks to measure true localization IoU/Dice.
4. **Targeted `lack_of_penetration` & seam-shift training:** Collect `RRT-30R`-like seam geometries to close minority-class confusion, and integrate persisted human-review logs into controlled active recalibration.
