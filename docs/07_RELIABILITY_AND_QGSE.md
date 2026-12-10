# Reliability & Selective Decision Engine (`QGSE`)

**QGSE** stands for **Quality-Gated Selective Ensemble**. Implemented in `backend/decision_engine/qgse.py` (`SelectiveDecisionEngine`, returning `QGSEDecision`), it transforms raw neural outputs into transparent, auditable screening verdicts (`ACCEPTED PREDICTION` vs. `HUMAN REVIEW REQUIRED`).

---

## 1. Non-Neural Image Quality Assessment (`backend/quality/analyzer.py`)

Before trusting neural probabilities, `ImageQualityAnalyzer` computes a 5-element vector using OpenCV and NumPy (zero neural weights):
$$Q = [\text{blur\_laplacian\_var},\; \text{contrast\_std},\; \text{noise\_sigma},\; \text{brightness\_mean},\; \text{resolution\_min\_dim}]$$
- **`blur_laplacian_var`**: Variance of `cv2.Laplacian(..., ksize=3)`. Lower values indicate blurriness.
- **`contrast_std` & `dynamic_range_p95_p05`**: RMS pixel standard deviation and robust 95th–5th percentile spread.
- **`noise_sigma`**: Immerkær (1996) `3x3` high-pass Laplacian-like MAD estimator (`(MAD / 0.67448975) / 6.0`).
- **`brightness_mean` & exposure clipping**: Mean intensity plus fractions clipped at `<= 5` (`dark_clipping_fraction`) or `>= 250` (`bright_clipping_fraction`).

**Validation-Derived Thresholds (`configs/default_config.json` — fitted on `N=3,572` validation + `N=240` probe):**
- `min_resolution`: `112 px`
- `blur_laplacian_var`: Poor `< 7.31`, Acceptable `< 18.97`
- `contrast_std`: Poor `< 2.71`, Acceptable `< 5.26`
- `noise_sigma`: Poor `> 12.6`, Acceptable `> 3.0`
- `brightness_mean`: Underexposed `< 54.49`, Overexposed `> 240.0`
- `clipping_fraction_poor`: `> 0.247` (`24.7%`)

Images are labeled `Good`, `Acceptable`, `Uncertain`, or `Poor`. Notice why validation percentiles matter: clean `no_defect` steel patches naturally have smoother intensity transitions (lower Laplacian variance) than jagged `crack` patches, so arbitrarily guessing a high blur threshold would falsely fail sound welds.

---

## 2. Calibration & The Ensemble Calibration Caveat (`backend/calibration/manager.py`)

Raw CNNs systematically overstate certainty. **Temperature Scaling** rescales each model's raw logits $z \in \mathbb{R}^4$ by a positive scalar $T > 0$ fitted strictly on `RIAWELC-RS` validation data by minimizing Negative Log-Likelihood (NLL):
$$p_{\text{cal}, k} = \frac{\exp(z_k / T)}{\sum_{j=0}^{3} \exp(z_j / T)}$$
where $z_k$ is the logit for class $k$, $T$ is the temperature scalar, and $p_{\text{cal}, k}$ is the calibrated probability. Because $T > 0$ is identical across all classes, temperature scaling preserves `argmax` top-1 accuracy while reducing calibration error:
- **`resnet18_temperature`**: `1.863939` (Test ECE `0.1724 -> 0.1456`, Test NLL `1.5217 -> 0.8651`)
- **`efficientnetb0_temperature`**: `1.67449` (Test ECE `0.1493 -> 0.1267`, Test NLL `1.0170 -> 0.6508`)

### Ensemble Calibration Caveat (Empirically Verified in E11)
`CalibrationManager` supports both **individual calibration** and **post-ensemble calibration** (`ensemble_calibration_applied`, `ensemble_temperature`, `ensemble_method`). Why does this distinction matter?
- Averaging two individually calibrated probability vectors ($P_{\text{mean}} = \frac{1}{2}(P_{\text{RN}} + P_{\text{EFF}})$) blends two distributions that disagree on borderline cases, yielding the best out-of-sample test calibration (`ECE = 0.1144`, `Brier = 0.2936`, `NLL = 0.6449`).
- Fitting a second ensemble temperature $T_{\text{ens}} = 0.8380$ on validation sharpens in-distribution validation calibration (`ECE 0.0126 -> 0.0071`) — confirmed across 8-fold LORO out-of-fold validation (`ECE 0.0116 -> 0.0086`, though OOF NLL rises `0.0758 -> 0.0850`) — yet slightly worsens out-of-distribution test calibration (`ECE 0.1144 -> 0.1185`, `NLL 0.6449 -> 0.7376`).
- Therefore, in `configs/default_config.json`, `ensemble_calibration_applied` defaults cleanly to `false` (`ensemble_temperature = 1.0`, `ensemble_method = "mean_calibrated_probabilities"`), while keeping optional ensemble scaling configurable for controlled experiments.

---

## 3. Dual-Model Disagreement (`backend/decision_engine/disagreement.py`)

Keeping calibrated distributions $P_{\text{RN}}$ (`ResNet18`) and $P_{\text{EFF}}$ (`EfficientNetB0`) separate allows explicit conflict measurement:
1. **`models_agree`**: Whether $\arg\max P_{\text{RN}} == \arg\max P_{\text{EFF}}$.
2. **Jensen-Shannon Divergence (`JSD`)**: Base-2 symmetric divergence bounded cleanly in `[0.0, 1.0]` around midpoint $M = \frac{1}{2}(P_{\text{RN}} + P_{\text{EFF}})$:
   $$\text{JSD}(P_{\text{RN}} \parallel P_{\text{EFF}}) = \frac{1}{2}\sum_{k=0}^{3} P_{\text{RN}, k}\log_2\!\left(\frac{P_{\text{RN}, k}}{M_k}\right) + \frac{1}{2}\sum_{k=0}^{3} P_{\text{EFF}, k}\log_2\!\left(\frac{P_{\text{EFF}, k}}{M_k}\right)$$
3. **Probability Margin**: $\max_1(M) - \max_2(M)$ (gap between top-1 and top-2 consensus probabilities).
4. **Mean Predictive Entropy**: Average natural-log Shannon entropy $-\sum_k p_k \ln p_k$ across the two models.

**Exact Thresholds (`configs/default_config.json`):**
- `min_calibrated_confidence`: `0.75`
- `min_probability_margin`: `0.20`
- `max_predictive_entropy`: `0.85`
- `max_js_divergence`: `0.20`
- `require_model_agreement_for_auto_prediction`: `true`

---

## 4. Perturbation Stability (`backend/decision_engine/stability.py`)

**Image Quality (`Q`)** asks *"Is the uploaded image sharp, clean, and well-exposed?"* **Prediction Stability** asks *"Does the model decision remain steady under mild plausible variations?"*

`PerturbationStabilityAnalyzer` applies 4 mild radiographic perturbations (`generate_mild_perturbations`):
1. `contrast_mild (0.90x)`: 10% contrast scaling around image mean
2. `noise_mild (sigma=4)`: mild Gaussian sensor noise ($\sigma = 4.0$)
3. `blur_mild (3x3, s=0.6)`: mild Gaussian smoothing
4. `brightness_mild (+12)`: `+12` gray-level intensity shift

It reports `original_class`, per-perturbation predictions, `label_flip_rate`, `mean_prob_variation`, `max_prob_variation`, `mean_jsd_from_original`, `per_class_prob_deltas`, and plain-English `instability_reason`:
- Fails (`unstable`) when `label_flip_rate > 0.25` or `mean_jsd_from_original > 0.06`.
- `moderate` when at least 1 flip occurs within threshold or `mean_jsd > 0.03`.
- `stable` when `0` flips and `mean_jsd <= 0.03`.

---

## 5. Patch-Level Domain-Shift Risk (`backend/decision_engine/domain_shift.py`)

`DomainShiftAnalyzer` measures whether an incoming patch's internal neural embeddings look unfamiliar relative to **training-only** `RIAWELC-RS` reference statistics (`experiments/domain_shift/train_reference_stats.npz`, fitted strictly on `N=15,663` training patches with thresholds calibrated on `N=3,572` validation patches):
- Extracts `ResNet18` `avgpool` (`512-d`) and `EfficientNetB0` `gap` (`1,280-d`) embeddings.
- Computes whitened $L_2$ distances ($d_{\text{RN}}, d_{\text{EFF}}$), $z$-scores ($z_{\text{RN}}, z_{\text{EFF}}$), nearest-class cosine distances (`resnet18_cosine_distance`, `efficientnetb0_cosine_distance`), and combined `shift_score` against validation-calibrated thresholds **`warn_threshold = 5.23085` (val `p95`)** and **`high_threshold = 10.74901` (val `p99`)**.
- Categorizes risk as `low_shift`, `moderate_shift`, `high_shift` (escalating to `HUMAN_REVIEW` when `enable_domain_shift_gate: true`), or `unavailable`.
- **Empirical E7 Honesty Note:** While the detector flags severe out-of-manifold anomalies, `RRT-30R` (`0.4985` AUROC; `0.6105` ResNet18, `0.4101` EffNetB0; `0%` TPR at `p95`) maps directly *onto* the training `crack` manifold — proving why embedding-distance OOD alone cannot catch covariate-shifted subtype errors and why Two-Stage `P(defect)` + candidate sets remain essential.
- **Scope Disclosure:** Strictly a **patch-level indicator** relative to the `RIAWELC-RS` training distribution; it does not identify source radiograph IDs.

---

## 6. Two-Stage `P(defect)` Screening & Candidate Class Sets

To prevent subtype confusion (e.g., `crack` vs. `lack_of_penetration`) from hiding real defects or causing unsafe `no_defect` clearances:
- **Stage A (Defect Screening):**
  $$P(\text{defect}) = P(\text{crack}) + P(\text{lack\_of\_penetration}) + P(\text{porosity}) = 1 - P(\text{no\_defect})$$
  - `stage_a_defect_threshold`: `0.50` (`defect_suspected` vs. `no_defect_likely`).
  - `stage_a_false_clear_guard_threshold`: `0.20` (matching E9 `selected_review_threshold: 0.2`). Even if consensus top-1 is `no_defect`, if $P(\text{defect}) \ge 0.20$, the confidence gate fails and escalates to `HUMAN_REVIEW` so suspicious patches are not auto-cleared!
  - *(Note: The legacy inactive `defect_min_confidence: 0.6` knob was cleanly removed and logged as deprecated in favor of explicit `min_calibrated_confidence` + Stage A `P(defect)` gating.)*
- **Stage B (Subtype & Candidate Class Sets):**
  - Reports `stage_b_top_subtype` and builds `candidate_classes` using `candidate_min_prob = 0.15`, `candidate_margin_threshold = 0.20`, and `candidate_cumulative_prob = 0.90` (plus any disagreeing model's top prediction).
  - When multiple classes compete closely, QGSE emits `is_ambiguous_candidate_set: true` and `ambiguity_summary` (e.g., `"Crack / Lack of Penetration ambiguity"`).

---

## 7. Explicit 4-State Gate Matrix & U-Net Role

Every reliability gate reports an explicit 4-state status enum (`GateStatus` in `backend/decision_engine/qgse.py`):
- `PASSED`
- `FAILED`
- `NOT EVALUATED` (e.g., when optional `include_stability=false` or `include_segmentation=false`)
- `UNAVAILABLE` (e.g., when reference stats or a component failed to load)

The 7 tracked gates in `gate_statuses` are: `quality`, `calibration`, `confidence`, `agreement`, `stability`, `domain_shift`, and `segmentation`.

### Simplified U-Net Role (`use_unet_as_hard_gate: false`)
Verified by Experiment E10 ablation: on validation (`N=3,572`), using U-Net as a hard `no_defect` conflict gate flagged `160` extra reviews where `159/160` (`99.38%`) were true `no_defect` false alarms; on test (`N=2,729`), it flagged `16` extra reviews where `15/16` (`93.75%`) were true `no_defect` false alarms, reducing coverage (`84.57% -> 83.99%`) and accepted accuracy (`85.44% -> 85.38%`). Accordingly, `use_unet_as_hard_gate` is set to **`false`**: U-Net serves strictly as **supporting visual pseudo-mask evidence** (`PASSED` when consistent, `NOT EVALUATED` when skipped or advisory visual mismatch, `UNAVAILABLE` when off/missing).

---

## 8. Selective Decision Flowchart & Outputs

```mermaid
flowchart TD
    IN["Inputs: Quality Q, Calibrated Probs, Disagreement, Stability, Domain Shift, U-Net"] --> G1{"1. Quality Good or Acceptable?"}
    G1 -->|No| HR["HUMAN REVIEW REQUIRED (HUMAN_REVIEW)"]
    G1 -->|Yes| G2{"2. Models Agree & JSD <= 0.20?"}
    G2 -->|No| HR
    G2 -->|Yes| G3{"3. Conf >= 0.75, Margin >= 0.20, Entropy <= 0.85 & False-Clear Guard?"}
    G3 -->|No| HR
    G3 -->|Yes| G4{"4. Perturbation Stability Passed?"}
    G4 -->|No| HR
    G4 -->|Yes| G5{"5. Patch Domain Shift Not High?"}
    G5 -->|No| HR
    G5 -->|Yes| CLS{"Consensus Class == no_defect?"}
    CLS -->|Yes| PRED["ACCEPTED PREDICTION -> PREDICTION (requires_human_review=false)"]
    CLS -->|No| PDEF["ACCEPTED PREDICTION -> POTENTIAL_DEFECT (verification_recommended=true)"]
```

Every `QGSEDecision` includes a plain-English `decision_explanation` (`"Human review required because..."` or `"Automated screening accepted..."`) and an explicit non-certification disclaimer.
