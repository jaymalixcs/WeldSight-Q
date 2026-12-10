# Technical Glossary — Plain-English Reference

| Term | Simple Definition |
|---|---|
| **4-State Gate Matrix** | Explicit reliability gate reporting (`PASSED`, `FAILED`, `NOT EVALUATED`, `UNAVAILABLE`) so disabled or missing modules (e.g., U-Net off) are never falsely reported as passed. |
| **Accepted Prediction** | A QGSE decision outcome (`PREDICTION` or `POTENTIAL_DEFECT`) where image quality, calibrated confidence, model agreement, stability, and domain-shift gates all pass validated criteria. |
| **Brier Score** | Average squared error between predicted class probability vectors and true one-hot labels (`0` = perfect calibration and accuracy). |
| **Calibration (Temperature Scaling)** | Dividing logits by a validation-fitted scalar $T > 0$ (`softmax(logits / T)`) so predicted percentages match empirical accuracy without altering top-1 label rankings. |
| **Candidate Class Set** | When top defect subtypes score closely (e.g., `crack` vs. `lack_of_penetration`), QGSE surfaces a multi-label candidate chip set instead of hiding subtype ambiguity. |
| **Classifier** | A neural model that inspects a cropped weld patch and assigns probabilities across the 4 canonical categories (`crack`, `lack_of_penetration`, `no_defect`, `porosity`). |
| **Cluster Bootstrap CI** | Confidence intervals computed by resampling **source radiographs** (clusters) with replacement rather than individual patches, honestly reflecting film-to-film correlation. |
| **Confusion Matrix** | A table comparing true labels (rows) against predicted labels (columns) to show which defect categories get confused. |
| **Coverage** | Fraction of inspections handled automatically (`ACCEPTED PREDICTION`) without escalating to a human inspector (`1 - review_rate`). |
| **Defect Miss Rate / False-Clear Rate** | Among accepted predictions (or across all true defects), the rate at which a real defective weld is mistakenly auto-cleared as `no_defect`. Lower is safer. |
| **Domain Shift (Patch-Level)** | Statistical difference between an incoming patch's internal neural feature embedding (`ResNet18 avgpool` / `EfficientNetB0 gap`) and training-only reference embeddings (e.g., unseen film `RRT-30R`). |
| **ECE (Expected Calibration Error)** | Weighted average gap between bin confidence and empirical accuracy across confidence bins (`0` = ideal calibration). |
| **EfficientNetB0** | Compact CNN balancing depth, width, and input resolution via compound scaling (`classifier_efficientnetb0_v1.keras`, Model 2, TF/Keras). |
| **Ensemble Calibration Caveat** | Averaging two individually calibrated probability vectors can alter calibration (often making the mean ensemble slightly under-confident), motivating dedicated post-ensemble calibration checks on validation/OOF folds. |
| **Entropy (Predictive)** | Shannon uncertainty measure $-\sum_k p_k \ln p_k$. Near `0` means sharp certainty; higher values mean probability spread across classes. |
| **Grad-CAM** | Gradient-weighted Class Activation Mapping — upsampled `7x7` saliency heatmap showing where a classifier focused, **not** ground-truth defect boundaries. |
| **Human Review Required (`HUMAN_REVIEW`)** | QGSE routing state triggered whenever any active reliability gate fails, paired with a plain-English `decision_explanation` and persistent reviewer audit form. |
| **Jensen-Shannon Divergence (`JSD`)** | Symmetric base-2 divergence in `[0.0, 1.0]` measuring disagreement between two probability distributions (`ResNet18` vs `EfficientNetB0`, or original vs perturbed). |
| **Laplacian Variance** | Classical OpenCV edge-sharpness metric (`blur_laplacian_var`). Low values indicate blur, though smooth defect-free steel also scores lower than sharp cracks. |
| **LORO (Leave-One-Radiograph-Out)** | Sensitivity evaluation holding out one entire source radiograph at a time to inspect film-level variance. |
| **Macro F1** | Equal-weighted average of F1 scores across all 4 weld classes, preventing frequent classes from hiding poor minority recall. |
| **Matched-Coverage Evaluation** | Comparing different uncertainty/gating selectors fairly at **identical automatic coverage levels** (`50%`, `60%`, `70%`, `80%`, `90%`). |
| **NDT (Non-Destructive Testing)** | Inspecting industrial materials for internal flaws (via X-rays, ultrasound, etc.) without cutting or damaging the weld. |
| **NLL (Negative Log-Likelihood)** | Logarithmic cross-entropy loss $-\ln(p_{\text{true}})$; strongly penalizes confident errors. |
| **Patch-Level Inspection Scope** | WeldSight-Q v1 validates cropped weld patches (~`227x227` scale matching `RIAWELC-RS`); full uncropped multi-thousand-pixel radiographs are not yet validated. |
| **Perturbation Stability** | Consistency of predictions under 4 mild plausible transforms (`0.90x` contrast, `sigma=4` noise, `3x3` blur, `+12` brightness). Distinct from original image quality `Q`. |
| **Probability Margin** | Gap between highest and second-highest class probabilities (`p_1 - p_2`). Small margin indicates borderline ambiguity. |
| **Pseudo-Mask** | Training segmentation mask generated automatically from Grad-CAM heatmaps rather than drawn pixel-by-pixel by an expert radiographer. |
| **QGSE** | Quality-Gated Selective Ensemble — WeldSight-Q's multi-gate selective screening framework. |
| **Radiograph** | Industrial X-ray film or digital detector image showing internal weld density attenuation. |
| **ResNet18** | 18-layer Residual Neural Network using skip connections (`models/resnet18/best_resnet18.pth`, Model 1, PyTorch). |
| **RIAWELC-RS** | Corrected Radiographic Weld Defect Dataset (`21,964` deduplicated `227x227` patches across `29` source radiographs: `15` train / `8` val / `6` test). |
| **Risk-Coverage Curve** | Graph plotting accepted error rate (`Risk`) against fraction of auto-accepted images (`Coverage`). |
| **Segmentation** | Pixel-by-pixel foreground defect probability estimation (`Model 3`, `segmentation_unet_v2.keras`). |
| **Source Radiograph** | Original physical weld X-ray film from which `227x227` patches were cropped. |
| **StratifiedGroupKFold (Track B)** | Cross-validation splitting across all `29` source radiographs so patches from the same film never cross train/val folds. |
| **Track A vs. Track B** | Track A evaluates the fixed official `15/8/6` `RIAWELC-RS` split; Track B performs 5-fold grouped evaluation & cluster bootstrap across all `29` source radiographs. |
| **Two-Stage Defect Screening** | Stage A evaluates defect presence `P(defect) = 1 - P(no_defect)`; Stage B resolves defect subtype (`crack` / `lack_of_penetration` / `porosity`) + candidate sets. |
| **U-Net** | Encoder-decoder CNN with skip connections outputting `(224, 224)` weakly supervised foreground defect probabilities as supporting visual evidence. |
