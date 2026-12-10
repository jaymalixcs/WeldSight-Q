# End-to-End Inspection Workflow — Tracing One Radiograph Patch

This guide traces **step by step** what happens inside WeldSight-Q from uploading a weld X-ray patch until the workstation displays the final decision, 4-state gate matrix, visual overlays, and audit record.

---

## 1. End-to-End Inference Flowchart

```mermaid
flowchart TD
    A["1. Upload Patch (POST /api/inspect)"] --> B["2. Magic-Byte, Size (<=10MB) & Patch Guard (64..512px)"]
    B -->|Invalid / Oversized Full Film| ERR["HTTP 400 Error (Clear Patch Contract Message)"]
    B -->|Valid Patch| C["3. Classical Quality Q (Blur, Contrast, Noise, Brightness, Res)"]
    C --> D["4. Isolated 3-Model Preprocessing"]

    D --> D1["ResNet18: 224x224 RGB [0,1] ImageNet Norm"]
    D --> D2["EfficientNetB0: 227x227 Gray [0,255]"]
    D --> D3["U-Net: 224x224 Gray [0,255] (if enabled)"]

    D1 --> E1["5a. ResNet18 Logits + 512d avgpool + Grad-CAM"]
    D2 --> E2["5b. EfficientNetB0 Logits + 1280d gap + Grad-CAM"]
    D3 --> E3["5c. U-Net Weak Pseudo-Mask Map (Supporting Visual Aid)"]

    E1 --> F["6. CalibrationManager (Individual + Optional Ensemble Temp Scaling)"]
    E2 --> F

    F --> G["7. Disagreement (Agree, JSD, Entropy, Margin)"]
    F --> H["8. Perturbation Stability (4 Mild Transforms + Per-Class Deltas)"]
    E1 --> DS["9. Patch Domain-Shift Risk (Training-Only Reference Embeddings)"]
    E2 --> DS

    C --> I["10. QGSE Decision Engine (4-State Gates + Two-Stage P(defect) + Candidate Sets)"]
    G --> I
    H --> I
    DS --> I
    E3 --> I

    I --> J1["ACCEPTED PREDICTION -> PREDICTION or POTENTIAL_DEFECT"]
    I --> J2["HUMAN REVIEW REQUIRED -> HUMAN_REVIEW + Plain-English Explanation"]

    J1 --> K["11. Persist Artifacts & SQLite Audit Row -> Workstation UI"]
    J2 --> K
```

---

## 2. Step-by-Step Walkthrough

### Step 1 — Patch Upload (`POST /api/inspect`)
- The client submits a multipart form file (`file`) and optional inspection toggles (`include_gradcam`, `include_stability`, `include_segmentation`).
- FastAPI assigns a unique sanitized `inspection_id` (`WSQ-YYYYMMDD-HHMMSS-XXXXXXXX`).

### Step 2 — Magic-Byte & Patch-Level Validation (`ingest_image_bytes`)
Located in `backend/preprocessing/pipelines.py`:
- Verifies non-empty bytes, size cap (`<= 10 MB`), allowed extension, and **magic-byte image signature** before calling Pillow `verify()`.
- Enforces patch dimensions (`64 <= width, height <= 512` by default) to prevent full uncropped weld strips from being silently downsampled into `224x224`.
- Preserves untouched visual pixels (`original.png`), computes exact byte `SHA-256`, and extracts `grayscale_uint8` (with safe 16-bit handling).

### Step 3 — Classical Quality Assessment (`ImageQualityAnalyzer.analyze`)
Located in `backend/quality/analyzer.py`:
- Computes **`Q = [blur_laplacian_var, contrast_std, noise_sigma, brightness_mean, resolution_min_dim]`** plus `dynamic_range_p95_p05` and dark/bright histogram clipping (`<= 5` or `>= 250`).
- Noise is estimated non-neurally using Immerkær's `3x3` high-pass Laplacian-like MAD estimator (`noise_sigma`).
- Assigns `Good`, `Acceptable`, `Uncertain`, or `Poor` using thresholds calibrated on `RIAWELC-RS` validation (`N=3,572`).

### Step 4 — Model-Specific Preprocessing (`backend/preprocessing/pipelines.py`)
- **ResNet18:** `PIL L -> RGB`, `Resize((224, 224))`, `[0, 1]`, ImageNet mean/std $\rightarrow$ `(1, 3, 224, 224)`.
- **EfficientNetB0:** `PIL.Image.Resampling.BILINEAR` `(227, 227)`, `float32` **`[0.0, 255.0]`** $\rightarrow$ `(1, 227, 227, 1)`.
- **U-Net (when enabled):** `PIL.Image.Resampling.BILINEAR` `(224, 224)`, `float32` **`[0.0, 255.0]`** $\rightarrow$ `(1, 224, 224, 1)`.

### Step 5 — Sequential 3-Model Inference & Grad-CAM (`backend/service.py`)
1. **ResNet18Adapter** returns 4 raw logits, raw probabilities, and its `512-d` `avgpool` embedding.
2. **EfficientNetAdapter** returns 4 pre-softmax logits (`gap` + `predictions` probe), raw probabilities, and its `1,280-d` `gap` embedding.
3. **UNetSegmentationAdapter** (if `include_segmentation=true`) outputs a `(224, 224)` sigmoid foreground pseudo-mask map and summary stats (`foreground_area_fraction`, `peak_probability`, `connected_components`).
4. **GradCAMExplainer** (if `include_gradcam=true`) renders independent overlays from `layer4[-1].conv2` (ResNet18) and `top_activation` (EfficientNetB0).

### Step 6 — Calibration (`CalibrationManager`)
Located in `backend/calibration/manager.py`:
- Applies validation-fitted temperature scaling ($T_{\text{RN}} = 1.863939$, $T_{\text{EFF}} = 1.67449$) to logits before softmax: $p_{\text{cal}} = \text{softmax}(z / T)$.
- Combines calibrated distributions via `combine_ensemble(...)` (supporting optional post-ensemble temperature calibration when configured).

### Step 7 — Dual-Model Disagreement (`ModelDisagreementAnalyzer`)
Located in `backend/decision_engine/disagreement.py`:
- Evaluates `models_agree`, base-2 Jensen-Shannon Divergence `JSD` (`[0.0, 1.0]`), mean Shannon entropy, and probability margin (`p_top1 - p_top2`).

### Step 8 — Perturbation Stability (`PerturbationStabilityAnalyzer`)
Located in `backend/decision_engine/stability.py` (when `include_stability=true`):
- Applies 4 mild transformations (`contrast_mild 0.90x`, `noise_mild sigma=4`, `blur_mild 3x3 s=0.6`, `brightness_mild +12`).
- Computes `label_flip_rate`, `mean_jsd_from_original`, `mean_prob_variation`, `per_class_prob_deltas`, and plain-English `instability_reason`.

### Step 9 — Patch-Level Domain-Shift Risk (`DomainShiftAnalyzer`)
Located in `backend/decision_engine/domain_shift.py`:
- Compares the patch's `512-d` ResNet18 (`avgpool`) and `1,280-d` EfficientNetB0 (`gap`) embeddings against training-only reference statistics (`experiments/domain_shift/train_reference_stats.npz`) calibrated on validation percentiles.
- Outputs `low_shift`, `moderate_shift`, `high_shift`, or `unavailable` — strictly as a patch-level statistical shift indicator without claiming radiograph ID.

### Step 10 — QGSE Selective Decision (`SelectiveDecisionEngine.evaluate`)
Located in `backend/decision_engine/qgse.py`:
- Produces **4-state gate statuses** (`PASSED`, `FAILED`, `NOT EVALUATED`, `UNAVAILABLE`) across `quality`, `calibration`, `confidence`, `agreement`, `stability`, `domain_shift`, and `segmentation`.
- Computes **Two-Stage Screening** (`stage_a_defect_probability` = $1 - P(\text{no\_defect})$ and Stage B subtype + **Candidate Class Set** when subtypes overlap closely).
- Outputs `QGSEDecision` (`PREDICTION`, `POTENTIAL_DEFECT`, or `HUMAN_REVIEW`) with a plain-English `decision_explanation`. Note: `U-Net` defaults to **supporting visual pseudo-mask evidence only** (`use_unet_as_hard_gate: false`).

### Step 11 — Persistence, Human Review & Export
- Stores original image, overlays, and full structured JSON in SQLite (`runtime_data/weldsight_q.db`).
- Inspectors can record `reviewer_name`, `reviewer_decision`, and `reviewer_notes` via `PATCH /api/inspection/{id}/review` without altering original AI verdicts, and export JSON, Markdown, or printable HTML reports.
