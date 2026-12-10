# Viva & Technical Interview Preparation Guide — 55 Questions & Answers

Organized progressively from **Beginner & Product Understanding (`Q1–Q18`)**, **Engineering, Preprocessing & Architecture (`Q19–Q36`)**, to **Research Defense & Statistical Methodology (`Q37–Q55`)**.

---

## Section 1 — Beginner & Product Understanding (`Q1–Q18`)

**Q1. What does WeldSight-Q do in one sentence?**
WeldSight-Q is a local radiographic weld patch screening prototype that combines strictly three deep-learning models (`ResNet18`, `EfficientNetB0`, `U-Net`) with classical image quality (`Q`), temperature calibration, perturbation stability, patch domain-shift scoring, and two-stage screening to decide whether an automated prediction is trustworthy (`ACCEPTED PREDICTION`) or needs a human inspector (`HUMAN REVIEW REQUIRED`).

**Q2. What does the "Q" in WeldSight-Q stand for?**
Quality-aware & Quality-Gated (`Quality-Gated Selective Ensemble`, QGSE), emphasizing non-neural image-quality screening (`Q`) and multi-gate selective abstention.

**Q3. Can WeldSight-Q replace a certified NDT welding inspector?**
No. It is strictly a research and screening prototype, never certified industrial ASME, ISO 17636-2, or AWS pass/fail weld acceptance software.

**Q4. Why does WeldSight-Q v1 enforce a patch-level scope (`64..512 px`) instead of accepting huge full weld radiographs?**
`RIAWELC-RS` consists exclusively of `227x227` cropped patches without physical calibration markers. Shrinking a `3000x1000` full weld strip down to `224x224` would erase thin hairline cracks, so WeldSight-Q enforces patch-level upload bounds and displays a clear Patch-Level Domain Banner.

**Q5. What are the 4 canonical defect classes?**
In exact index order across all three models: `0: crack`, `1: lack_of_penetration`, `2: no_defect`, `3: porosity`.

**Q6. What happens if I upload a corrupted file, an extensionless file, or a 4000x4000 full radiograph?**
`ingest_image_bytes` (`backend/preprocessing/pipelines.py`) checks non-empty bytes, size (`<= 10 MB`), extension, **magic-byte signature**, Pillow decoding integrity, and patch dimensions (`64..512 px`), rejecting invalid or oversized inputs cleanly with `HTTP 400` without fabricating predictions.

**Q7. Are uploaded images altered before saving?**
No. `original.png` preserves the uploaded radiograph cleanly; UI display contrast (`60%–200%`) is CSS-only and never mutates AI inputs.

**Q8. Where can a user test sample images immediately?**
`16` real `RIAWELC-RS` test PNGs (`4` per class, `227x227` grayscale) are provided in `sample_test_images/`.

**Q9. What is the difference between the 2 selective categories and 3 decision states?**
- **`ACCEPTED PREDICTION`** (`requires_human_review = false`): `PREDICTION` (clean `no_defect` passed all gates) or `POTENTIAL_DEFECT` (a defect passed all gates; `verification_recommended = true`).
- **`HUMAN REVIEW REQUIRED`** (`requires_human_review = true`): `HUMAN_REVIEW` (one or more gates failed, paired with plain-English `decision_explanation`).

**Q10. Why did `@backend` fix `POTENTIAL_DEFECT` to set `requires_human_review = false`?**
Previously `POTENTIAL_DEFECT` contradicted itself by saying `decision_category = "ACCEPTED PREDICTION"` while `requires_human_review = True`. Separating `requires_human_review = false` (auto-accepted by QGSE gates) from `verification_recommended = true` (inspector should inspect overlays for confirmed defects) removes the contradiction cleanly.

**Q11. What does the 4-State Gate Matrix report (`PASSED`, `FAILED`, `NOT EVALUATED`, `UNAVAILABLE`)?**
Every reliability gate (`quality`, `calibration`, `confidence`, `agreement`, `stability`, `domain_shift`, `segmentation`) reports one of 4 explicit states so that a skipped toggle (like stability or U-Net off -> `NOT EVALUATED`) or missing artifact (`UNAVAILABLE`) is never falsely marked `PASSED`.

**Q12. What is the natural-language `decision_explanation` field?**
A plain-English summary inside `qgse_decision` explaining *why* a case was accepted or escalated (`"Human review required because..."`), including any Stage A defect probability and ambiguous candidate classes.

**Q13. What does SQLite store, and how does the Human Review Audit Form work?**
`runtime_data/weldsight_q.db` stores SHA-256 hash, metadata, quality vector, calibrated probabilities, stability, domain shift, 4-state gates, and `QGSEDecision`. `PATCH /api/inspection/{id}/review` records `reviewer_name`, `reviewer_decision`, `reviewer_notes`, `human_review_status`, and `reviewed_at_utc` without overwriting original AI verdicts.

**Q14. Why separate Live Operational Telemetry from Held-Out Research Analytics?**
Mixing live upload queue counts with offline benchmark datasets misleads operators into confusing current queue volume with historical test accuracy.

**Q15. Can reports be exported offline?**
Yes — `GET /api/inspection/{id}/report?format=json|markdown|html` downloads structured JSON, Markdown, or self-contained printable HTML.

**Q16. What happens if a model checkpoint file is missing?**
`ModelRegistry` records `loaded=False` and the exact `load_error` in `/api/models/status`; WeldSight-Q never substitutes dummy or mock models.

**Q17. What are `A80` and `S#` in RIAWELC-RS filenames like `RRT-30R_Img2_A80_S2_[6][6].png`?**
Their physical meanings are **not documented** in `Dataset_partitioned/training/README.md` or the training notebook; per scientific honesty rules, WeldSight-Q does not invent meanings for them.

**Q18. Why does the frontend use zero external CDN font imports at runtime?**
To guarantee offline, self-contained industrial workstation execution without external network dependencies.

---

## Section 2 — Models, Preprocessing & Architecture (`Q19–Q36`)

**Q19. Why use strictly 3 deep-learning models (`ResNet18`, `EfficientNetB0`, `U-Net`)?**
`ResNet18` (PyTorch) and `EfficientNetB0` (TF/Keras) provide dual independent classifier architectures for disagreement detection, while `U-Net` provides supporting spatial localization — avoiding bloat, extra VRAM cost, or unverified 4th networks.

**Q20. What are the exact audited file sizes and Grad-CAM target layers of the 3 models?**
From `models/asset_manifest.json`:
- `models/resnet18/best_resnet18.pth`: `42.719 MB` (Grad-CAM layer: `layer4[-1].conv2`, embedding: `avgpool` `512-d`).
- `classifier_efficientnetb0_v1.keras`: `44.318 MB` (Grad-CAM layer: `top_activation`, embedding: `gap` `1,280-d`).
- `segmentation_unet_v2.keras`: `98.068 MB` (output layer: `segmentation_output`, `(224,224,1)` sigmoid).

**Q21. Why must ResNet18 and EfficientNetB0 use completely separate preprocessing?**
`ResNet18` expects `(1, 3, 224, 224)` RGB in `[0, 1]` standardized with ImageNet mean/std, whereas `classifier_efficientnetb0_v1.keras` contains internal `grayscale_to_rgb` and `Rescaling(1/255)` layers expecting `(1, 227, 227, 1)` raw grayscale `[0.0, 255.0]`. Feeding `[0, 1]` into EfficientNetB0 drops accuracy to `~25%`.

**Q22. How does `EfficientNetAdapter` obtain pre-softmax logits for temperature scaling?**
Because `predictions` applies softmax internally, `EfficientNetAdapter` builds a `logit_probe` from the `gap` layer multiplied by `predictions` layer weights + bias ($z = W \cdot \text{gap}(x) + b$).

**Q23. Why run PyTorch and TensorFlow sequentially inside a single FastAPI process?**
On Windows and `4 GB` consumer GPUs (`RTX 3050`), sequential inference (`"sequential_inference": true`) avoids concurrent VRAM exhaustion, and importing `tensorflow` before `torch` prevents Windows native DLL initialization errors.

**Q24. Why is `sys.modules["pyarrow"] = None` in `backend/service.py`?**
Installed `pyarrow 13.0.0` collides with `numpy 2.4.6` ABI symbols when Keras lazily imports `pandas`, so blocking optional `pyarrow` prevents startup errors.

**Q25. How is `ImageQualityAnalyzer` implemented, and is it a 4th AI model?**
No — it is deterministic OpenCV/NumPy math measuring `Q = [blur_laplacian_var, contrast_std, noise_sigma, brightness_mean, resolution_min_dim]` plus dynamic range and clipping. Noise is estimated using Immerkær's `3x3` high-pass MAD filter.

**Q26. Why are quality thresholds derived from validation percentiles (`N=3,572`) rather than universal constants?**
Smooth `no_defect` weld regions naturally have lower Laplacian edge variance than jagged cracks; validation-derived cutoffs (`blur_poor=7.31`, `contrast_poor=2.71`, `noise_poor=12.6`) avoid falsely penalizing clean steel patches.

**Q27. Why was the legacy `defect_min_confidence: 0.6` knob removed?**
Our code audit proved it was an inactive config key shadowed by `min_calibrated_confidence = 0.75`. It was cleanly removed with provenance logging and replaced by explicit Two-Stage `P(defect)` screening (`stage_a_defect_threshold = 0.50`, `stage_a_false_clear_guard_threshold = 0.20`).

**Q28. How does `PerturbationStabilityAnalyzer` work, and how is it different from `Q`?**
`Q` measures input image quality; Stability tests whether the neural decision boundary flips when 4 mild transforms are applied (`0.90x` contrast, `sigma=4` noise, `3x3` blur, `+12` brightness). It tracks `label_flip_rate` (`max 0.25`), `mean_jsd_from_original` (`max 0.06`), `mean_prob_variation`, `per_class_prob_deltas`, and `instability_reason`.

**Q29. Why use base-2 Jensen-Shannon Divergence (`JSD`) instead of KL divergence?**
KL divergence is asymmetric and can diverge to infinity when probabilities approach `0`. Base-2 JSD measures both distributions against $M = \frac{1}{2}(P+Q)$, staying symmetric and bounded cleanly in `[0.0, 1.0]`.

**Q30. How do Grad-CAM and U-Net differ visually and mathematically?**
Grad-CAM backpropagates class logits to coarse `7x7` convolutional maps (`layer4[-1].conv2` / `top_activation`) to show *classifier attention*; U-Net runs an encoder-decoder with skip connections to output a `224x224` weakly supervised foreground probability map (`segmentation_output`).

**Q31. Why can't U-Net serve as a 3rd voting classifier or report millimeter crack widths?**
It outputs only 1 foreground channel (cannot separate `crack` vs. `porosity`), was trained on Grad-CAM pseudo-masks rather than expert pixel outlines, and `RIAWELC-RS` patches lack physical magnification/IQI calibration references.

**Q32. Why was `U-Net` demoted from a hard decision gate to supporting visual evidence only?**
Experiment E10 confirmed that using U-Net as a hard `no_defect` conflict gate flagged `159/160` (`99.38%`) validation false alarms and `15/16` (`93.75%`) test false alarms on true `no_defect` patches (since `no_defect` patches average `0.7443` peak U-Net activation), slightly lowering both coverage (`84.57% -> 83.99%`) and accepted accuracy (`85.44% -> 85.38%`).

**Q33. Why did `@backend` restrict CORS via `ALLOWED_ORIGINS` instead of `allow_origins=["*"]`?**
Using wildcard `"*"` with `allow_credentials=True` violates browser CORS specifications and exposes local endpoints unnecessarily; restricting to localhost origins (`http://127.0.0.1:8000`, `http://localhost:8000`) by default is cleaner and safer.

**Q34. What 16-bit normalization pitfall did `@audit` identify?**
Naively stretching every 16-bit patch by its own min/max amplifies sensor noise on uniform `no_defect` backgrounds into high-contrast grain, distorting `contrast_std` and classifier textures.

**Q35. How is `inspection_id` protected against path traversal?**
`validate_inspection_id` and `_safe_inspection_dir` enforce strict ID formatting and verify resolved artifact paths stay strictly inside `artifacts_root`.

**Q36. Why did `@audit` warn about parsing source radiograph IDs with `RRT-\d+R`?**
Because validation group `bam5` (`463` patches across 3 defect classes) does not start with `RRT-`! Splitting on the first underscore (`^([^_]+)_`) captures all `29` source groups cleanly without dropping `bam5`.

---

## Section 3 — Research Methodology & Defense (`Q37–Q55`)

**Q37. What makes `RIAWELC-RS` superior to raw RIAWELC, and what is its dataset README discrepancy?**
`RIAWELC-RS` (`21,964` patches) deduplicates patches and enforces zero source-radiograph overlap across `15` train / `8` val / `6` test films. Although the internal `README.md` still mentions `24,407 224x224` from the parent dataset, direct pixel inspection confirms all `21,964` partitioned PNGs are `227x227` 8-bit grayscale (`mode L`).

**Q38. Why does validation accuracy (`~97.9%` / `~97.3%`) drop to `~80%–83%` on testing?**
Because `RIAWELC-RS` tests genuine cross-radiograph generalization on `6` completely unseen films (`RRT-22R` to `RRT-98R`). One challenging film, `RRT-30R` (`591` patches), exhibits heavy appearance shift (`43.99%` dual consensus accuracy), primarily `lack_of_penetration -> crack` confusion.

**Q39. Why do `models/resnet18/test_metrics.json` (`80.03%`) and `baseline_comparison.json` (`79.99%`) differ by 0.04%?**
`test_metrics.json` was evaluated in Kaggle FP16 autocast (`2,184/2,729` correct), whereas `ResNet18Adapter` runs FP32 (`2,183/2,729` correct) — a `1`-patch floating-point boundary difference.

**Q40. What is the `RRT-30R` failure mode, and why must we NOT tune on test data to fix it?**
`RRT-30R` (`591` patches: `381` `lack_of_penetration`, `136` `porosity`, `74` `no_defect`, `0` `crack`) generates `331` consensus `lack_of_penetration -> crack` errors (`71.34%` of all test errors, `87.34%` of all `LOP -> crack` errors) at high mean confidence (`0.9229`, mean `JSD = 0.0609`). Tuning thresholds or models on `RRT-30R` would leak test labels; instead, WeldSight-Q fits a training-only embedding domain-shift detector and uses Two-Stage `P(defect)` + `Crack/LOP` candidate sets so subtype errors don't hide behind false `no_defect` clearances.

**Q41. How does the Patch-Level Domain-Shift Indicator (`DomainShiftAnalyzer`) work, and what did E7 reveal?**
It fits means, whitening matrices, and class centroids strictly on `15,663` **training** patches (`train_reference_stats.npz`) of `ResNet18 avgpool` (`512-d`) and `EfficientNetB0 gap` (`1,280-d`), calibrating `warn_threshold = 5.23085` (val `p95`) and `high_threshold = 10.74901` (val `p99`) on validation (`N=3,572`). Crucially, E7 revealed a sobering scientific finding: global Mahalanobis distance achieves only `0.4985` AUROC on `RRT-30R` (`0.6105` ResNet18, `0.4101` EffNetB0; `0%` TPR at `p95`) because `RRT-30R` LOP patches project directly *onto* the training `crack` manifold! That proves embedding-distance OOD alone cannot solve covariate-shifted subtype errors.

**Q42. Why can't `DomainShiftAnalyzer` identify which physical radiograph a patch came from?**
It operates on individual `227x227` patch embeddings relative to the global training distribution — it is an out-of-distribution / appearance-shift indicator, not a radiograph-ID classifier.

**Q43. What is the difference between Track A and Track B evaluation?**
**Track A** evaluates the exact official fixed `15 / 8 / 6` split (`N=2,729` test). **Track B** verifies `StratifiedGroupKFold(5)` feasibility across all `29` source radiographs (`0` missing classes per fold; `5–7` radiographs and `3,938–4,839` patches per fold — whereas plain `GroupKFold(5)` fails with `crack=0` in Fold 1), computes `5,000`-resample cluster bootstrap confidence intervals, and runs Leave-One-Radiograph-Out (`LORO`) sensitivity checks. Full 5-fold neural retraining (`--mode kaggle_retrain`) is script-ready in `experiments/cv/run_grouped_cv.py` for Kaggle T4 GPU (not executed locally on CPU).

**Q44. Why are Cluster Bootstrap CIs much wider than standard Patch-Level CIs on `RIAWELC-RS`?**
Patches cropped from the same radiograph share film density and weld geometry, violating independence assumptions. With `5,000` bootstrap resamples on `N=2,729`:
- `ResNet18` (`79.99%`): patch CI `[78.53%, 81.50%]` vs. 6-radiograph cluster CI **`[58.16%, 94.77%]`** (`12.33x` wider).
- `EfficientNetB0` (`81.86%`): patch CI `[80.40%, 83.33%]` vs. cluster CI **`[64.53%, 93.60%]`** (`9.92x` wider).
- `Dual Consensus` (`83.00%`): patch CI `[81.53%, 84.35%]` vs. cluster CI **`[63.06%, 95.49%]`** (`11.49x` wider).
And dropping `RRT-30R` in LORO sensitivity jumps Dual Consensus from `83.00%` to **`93.78%`** (`+10.78%`, Macro-F1 `0.7768 -> 0.9031`).

**Q45. What constraint limits `StratifiedGroupKFold` vs. `GroupKFold` across all 29 radiographs?**
Extreme class and size skew across groups: train has `RRT-09R` (5 patches) and `RRT-11R` (4 patches), while test has `lack_of_penetration` in only 2 films (`RRT-22R`, `RRT-30R`), `crack` in 3 films, and `RRT-98R` with only `porosity`. Plain `GroupKFold(5)` leaves `crack=0` in Fold 1, whereas `StratifiedGroupKFold(5)` balances all 4 classes across all 5 folds.

**Q46. What is the Ensemble Calibration Caveat?**
Individually calibrated models ($T_{\text{RN}} = 1.8639$, $T_{\text{EFF}} = 1.6745$) improve single-model test ECE (`0.1724 -> 0.1456` and `0.1493 -> 0.1267`). Simply averaging those two calibrated vectors yields the best test ensemble calibration (`ECE = 0.1144`, `Brier = 0.2936`, `NLL = 0.6449`). Fitting a second post-ensemble scalar $T_{\text{ens}} = 0.8380$ on validation sharpens ID validation (`ECE 0.0126 -> 0.0071`; 8-fold LORO OOF `ECE 0.0116 -> 0.0086` but NLL `0.0758 -> 0.0850`) while slightly worsening OOD test (`ECE 0.1144 -> 0.1185`, `NLL 0.6449 -> 0.7376`) — which is why `ensemble_calibration_applied` defaults to `false`.

**Q47. Does Temperature Scaling change top-1 classification accuracy?**
No — dividing all 4 logits by a uniform scalar $T > 0$ preserves their relative ordering (`argmax`), improving probability calibration (`ECE`, `Brier`, `NLL`) without altering predicted labels.

**Q48. Why does Matched-Coverage Evaluation (E8) matter when comparing selective predictors?**
Comparing Policy A at `85%` coverage against Policy B at `70%` coverage conflates abstention rate with ranking quality. E8 fixes exact coverages (`50%`, `60%`, `70%`, `80%`, `90%`). For example, at `50%` coverage `EfficientNetB0 Confidence` scores `94.06%` accuracy only by cherry-picking `93.49%` of easy `porosity` while rejecting `71.72%` of `no_defect` and `87.10%` of `crack`. `Improved QGSE (No U-Net)` preserves balanced `no_defect` automation (`64.33%` at `50%`, `96.12%` at `80%`) and achieves `93.18% / 90.96% / 88.64% / 86.21% / 84.32%` accuracy with **`0` false clears** up to `80%` coverage.

**Q49. What is False-Clear Rate, and why is it critical in weld inspection?**
False-Clear Rate is the rate at which true defective welds are mistakenly auto-accepted as `no_defect` (`PREDICTION`). In safety-critical screening, confusing `crack` with `lack_of_penetration` still flags a defect (`POTENTIAL_DEFECT`), whereas clearing a real defect as `no_defect` lets a flawed weld pass unreviewed.

**Q50. How did Two-Stage Screening (`P(defect)`, E9) perform quantitatively?**
Stage A (`P(defect) = 1 - P(no_defect)`) achieved `AUROC = 1.0000` on validation and `0.99998` on test (`AUPRC = 1.0000`); at `0.20`, sensitivity is `99.954%` (`1` miss; `0.191%` false clear). Stage B `{crack, lack_of_penetration}` candidate sets raised true-class coverage from `83.00% -> 85.86%` on test (`43.99% -> 49.07%` on `RRT-30R`), recovering `78 / 464` (`16.81%`) top-1 errors at mean set size `1.0813`.

**Q51. How does QGSE behave under severe synthetic noise (`sigma=25`) in Experiment E5?**
Standalone `ResNet18` falls to `75.05%` and `EfficientNetB0` falls to `73.29%`, while QGSE's classical Quality Gate (`Q`) flags **`100.0%`** of those noisy scans for `HUMAN_REVIEW` instead of emitting unreliable automated labels.

**Q52. Why not merge external datasets like SWRD or GDXray to boost accuracy?**
Per experimental controls, WeldSight-Q enforces strict single-dataset evaluation on `RIAWELC-RS` so gains come transparently from reliability gating rather than unverified cross-dataset label mixing.

**Q53. Why not train a 4th neural network to detect image quality or domain shift?**
Adding a 4th neural network violates the strict 3-model architectural scope (`ResNet18`, `EfficientNetB0`, `U-Net`), increases VRAM overhead, and replaces interpretable OpenCV/embedding math with another opaque black box.

**Q54. What parts of Track B are executed locally vs. intended for Kaggle T4 GPU?**
Local CPU runs diagnostic OOF/cluster-bootstrap/LORO evaluations using existing checkpoints/embeddings, while full multi-fold neural network retraining across all 5 grouped folds is implemented in `experiments/cv/run_grouped_cv.py` as a T4-ready script (explicitly marked runnable/unexecuted locally when full fold weights aren't retrained on CPU).

**Q55. What future work is required before real industrial deployment?**
Multi-facility external validation beyond `29` source films (`6` test films), full-radiograph sliding-window tiling with IQI physical scale references, expert radiographer pixel masks for U-Net calibration, targeted `lack_of_penetration` seam data, and ISO 17636-2 / ASME Section V compliance validation.
