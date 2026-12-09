# WeldSight-Q — System Architecture, Model Audit & Research Methodology

## 1. Existing Asset Audit

Before implementation, every existing artifact in the workspace was inspected programmatically to verify framework versions, tensor contracts, layer graphs, and dataset provenance.

| Model | Framework | Artifact | Input Shape | Output Shape | Class Mapping | Preprocessing | Status |
|---|---|---|---|---|---|---|---|
| **ResNet18** | PyTorch (`2.4.1`) | `models/resnet18/best_resnet18.pth` (extracted from `weldsight_training_artifacts.zip`) | `(B, 3, 224, 224)` float32 | `(B, 4)` raw logits | `['crack', 'lack_of_penetration', 'no_defect', 'porosity']` (from checkpoint metadata) | Grayscale → RGB (`3` repeated channels), resize `224×224`, scale `[0, 1]`, ImageNet mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)` | Existing & Verified (epoch 13, val macro-F1 `0.9757`) |
| **EfficientNetB0** | TensorFlow `2.21` / Keras `3` (saved `3.13.2`) | `classifier_efficientnetb0_v1.keras` | `(B, 227, 227, 1)` float32 | `(B, 4)` softmax probabilities | Empirically verified identical: `['crack', 'lack_of_penetration', 'no_defect', 'porosity']` | Grayscale `227×227×1` in **`[0.0, 255.0]`** float32; internal `grayscale_to_rgb` `Conv2D(3)` + `Rescaling(1/255)` + `Normalization`; pre-softmax logits extracted from `gap` + `predictions` kernel/bias | Existing & Verified (`96%` on 100-val sample with `[0,255]`, `25%` with `[0,1]`) |
| **U-Net (EfficientNetB0 encoder)** | TensorFlow `2.21` / Keras `3` (saved `3.13.2`) | `segmentation_unet_v2.keras` | `(B, 224, 224, 1)` float32 | `(B, 224, 224, 1)` sigmoid foreground probability map | Single foreground defect probability channel (`no_defect` is NOT a channel) | Grayscale `224×224×1` in **`[0.0, 255.0]`** float32; internal `grayscale_to_rgb` `Conv2D(3)` + `efficientnetb0_encoder` | Existing & Verified (weakly supervised on Grad-CAM pseudo-masks) |

### Dataset Audit (`riawelc-rs-dataset.zip`)
- **Total unique patches:** `21,964` PNG grayscale patches (`227×227`, mode `L`):
  - **Training:** `15,663` patches (`15` source radiograph prefixes, `53` `_Img` views)
  - **Validation:** `3,572` patches (`8` source radiograph prefixes, `32` `_Img` views)
  - **Testing:** `2,729` patches (`6` source radiograph prefixes: `RRT-22R`, `RRT-29R`, `RRT-30R`, `RRT-42R`, `RRT-90R`, `RRT-98R`; `24` `_Img` views)
- **Zero prefix overlap** verified across `training`, `validation`, and `testing`.

---

## 2. System Architecture Diagram

```mermaid
flowchart LR
    UI["7-Page Industrial Web UI\n(HTML5 / CSS / ES6 + Canvas)"] --> API["FastAPI Backend\n(/api/inspect, /batch, /history, /models, /analytics)"]
    API --> MODA["Module A: Image Ingestion\nValidate format/dims, preserve original pixels, assign WSQ ID"]
    MODA --> MODB["Module B: Image Quality Analyzer\nOpenCV/NumPy Q = [blur, contrast, noise, brightness, res]"]
    MODA --> MODC1["Module C1: ResNet18Adapter\nPyTorch 224x224 RGB ImageNet norm"]
    MODA --> MODC2["Module C2: EfficientNetAdapter\nKeras 227x227x1 [0,255] + pre-softmax logits"]
    MODA --> MODD["Module D: UNetSegmentationAdapter\nKeras 224x224x1 [0,255] -> prob map & mask"]
    MODC1 --> MODE1["Module E: ResNet18 Grad-CAM\nlayer4[-1].conv2"]
    MODC2 --> MODE2["Module E: EfficientNetB0 Grad-CAM\ntop_activation"]
    MODC1 --> CAL["CalibrationManager\nValidation-fitted Temp Scaling (T_rn, T_eff)"]
    MODC2 --> CAL
    CAL --> DIS["ModelDisagreementAnalyzer\nAgreement, JSD, Entropy, Margin"]
    MODB --> QGSE["SelectiveDecisionEngine (QGSE)\nPREDICTION | POTENTIAL_DEFECT | HUMAN_REVIEW"]
    DIS --> QGSE
    MODD --> QGSE
    QGSE --> REP["InspectionReportService\nPNG Artifacts + JSON / Markdown / HTML"]
    REP --> DB["SQLite Audit Trail\nweldsight_q.db"]
```

---

## 3. Complete Model Interaction Diagram

```mermaid
sequenceDiagram
    participant Client as Inspector / Batch Client
    participant Ingest as Module A (Ingestion)
    participant QA as Module B (Quality Q)
    participant RN as Model 1: ResNet18 (PyTorch)
    participant EFF as Model 2: EfficientNetB0 (Keras)
    participant UNET as Model 3: U-Net (Keras)
    participant QGSE as QGSE Engine + Calibration
    participant Store as SQLite + Artifacts

    Client->>Ingest: Upload X-ray bytes
    Ingest->>Ingest: Validate PNG/JPG/TIF/BMP, dims, preserve original
    Ingest->>QA: Grayscale uint8 array
    QA-->>QGSE: Quality vector Q & tier (Good/Acceptable/Uncertain/Poor)
    Ingest->>RN: 224x224 RGB ImageNet-normalized tensor
    RN-->>QGSE: Logits z_rn + Grad-CAM (layer4[-1].conv2)
    RN->>RN: release_memory()
    Ingest->>EFF: 227x227x1 float32 [0,255]
    EFF-->>QGSE: Pre-softmax logits z_eff + Grad-CAM (top_activation)
    EFF->>EFF: release_memory()
    Ingest->>UNET: 224x224x1 float32 [0,255]
    UNET-->>QGSE: Foreground prob map + area + peak prob (supporting evidence)
    UNET->>UNET: release_memory()
    QGSE->>QGSE: Apply validation-fit T_rn, T_eff -> JSD, entropy, margin, seg check
    QGSE->>Store: Persist evidence, overlays, QGSE state
    Store-->>Client: Structured Report + Visuals
```

---

## 4. QGSE Decision Flowchart

```mermaid
flowchart TD
    START["Ingested Radiograph"] --> S1["Stage 1: Compute Quality Vector Q\n[blur, contrast, noise, brightness, res]"]
    S1 --> QCHECK{"Quality Tier\nPoor or Uncertain?"}
    QCHECK -- Yes --> HR["HUMAN_REVIEW\n(Log quality flags)"]
    QCHECK -- No --> S2["Stage 2-3: Sequential Inference +\nValidation Temperature Scaling (T_rn, T_eff)"]
    S2 --> S4["Stage 4: Disagreement & Uncertainty\nAgreement, JSD, Entropy, Margin"]
    S4 --> D1{"Models Disagree OR\nJSD > max_jsd?"}
    D1 -- Yes --> HR
    D1 -- No --> D2{"Conf < min_conf OR\nMargin < min_margin OR\nEntropy > max_ent?"}
    D2 -- Yes --> HR
    D2 -- No --> S5["Stage 5: U-Net Consistency Check\n(Supporting evidence only)"]
    S5 --> D3{"Consensus == no_defect AND\nStrong U-Net Activation?"}
    D3 -- Yes --> HR
    D3 -- No --> D4{"Consensus is\nDefect Class?"}
    D4 -- Yes --> PD["POTENTIAL_DEFECT\n(Display defect + overlays for human verification)"]
    D4 -- No --> PR["PREDICTION\n(Automated no_defect screening pass)"]
```

---

## 5. Model Responsibility Matrix

| Component | Type | Responsibility | Strictly Prohibited Role |
|---|---|---|---|
| **ResNet18** | Deep Classifier (PyTorch) | Independent 4-class prediction + logits + Grad-CAM | Not averaged unchecked; Grad-CAM is not ground-truth segmentation |
| **EfficientNetB0** | Deep Classifier (TF/Keras) | Independent 4-class prediction + pre-softmax logits + Grad-CAM | Does not share preprocessing with ResNet18 |
| **U-Net (EffNetB0 encoder)** | Weakly Supervised Seg (TF/Keras) | Suspicious foreground probability map & consistency evidence | **Never** an independent classification vote; **never** physical measurement or expert mask accuracy |
| **ImageQualityAnalyzer** | Classical CV (OpenCV/NumPy) | `Q = [blur, contrast, noise, brightness, resolution]` quality gate | Not a 4th neural network |
| **CalibrationManager** | Statistical Post-Processing | Validation-fitted temperature scaling (`T_rn`, `T_eff`) | Never fitted on test data |
| **SelectiveDecisionEngine** | Rule + Uncertainty Gate (QGSE) | Transparent routing to `PREDICTION`, `POTENTIAL_DEFECT`, `HUMAN_REVIEW` | Never outputs certified NDT pass/fail weld acceptance |

---

## 6. Database Schema (SQLite `inspections` Table)

`runtime_data/weldsight_q.db` stores a complete audit trail per `inspection_id`:
- **Image metadata:** `filename`, `sha256`, `file_size_bytes`, `width`, `height`, `original_mode`, `channels`
- **Model versions:** `resnet18_version`, `efficientnetb0_version`, `unet_version`
- **Classifier outputs:** predicted class, calibrated confidence, probability JSON, inference latency (ms) for both models
- **Segmentation summary:** `segmentation_available`, `segmentation_fg_area`, `segmentation_peak_prob`, `segmentation_consistency`, `segmentation_summary_json`
- **Image quality:** `quality_label`, `quality_score`, `quality_vector_json`, `quality_full_json`
- **Calibration & disagreement:** `calibration_applied`, `resnet18_temperature`, `efficientnetb0_temperature`, `models_agree`, `consensus_class`, `js_divergence`, `predictive_entropy`, `probability_margin`, `disagreement_json`
- **QGSE decision & review workflow:** `decision_state`, `displayed_class`, `combined_confidence`, `requires_human_review`, `human_review_status` (`pending` / `approved` / `rejected` / `escalated` / `auto_screened`), `reviewer_notes`, `reviewed_at_utc`, `human_review_reasons_json`, `decision_evidence_json`, `artifacts_json`, `full_report_json`.
