# WeldSight-Q — System Architecture, Model Audit & Research Methodology

## 1. Existing Asset Audit

Every model checkpoint and dataset archive in the workspace was inspected programmatically to verify framework versions, tensor contracts, layer graphs, SHA-256 checksums (see [asset_manifest.json](../models/asset_manifest.json)), and dataset provenance.

| Model | Framework | Artifact | Input Shape | Output Shape | Class Mapping | Preprocessing | Status |
|---|---|---|---|---|---|---|---|
| **ResNet18** | PyTorch (`2.4.1`) | `models/resnet18/best_resnet18.pth` | `(B, 3, 224, 224)` float32 | `(B, 4)` raw logits (plus `avgpool` 512-d hook) | `['crack', 'lack_of_penetration', 'no_defect', 'porosity']` | Grayscale → RGB (`3` repeated channels), resize `224×224`, scale `[0, 1]`, ImageNet mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)` | Existing & Verified (epoch 13, val macro-F1 `0.97567`) |
| **EfficientNetB0** | TensorFlow `2.21` / Keras `3` (saved `3.13.2`) | `classifier_efficientnetb0_v1.keras` | `(B, 227, 227, 1)` float32 | `(B, 4)` softmax probabilities (plus `gap` 1280-d & pre-softmax logits) | `['crack', 'lack_of_penetration', 'no_defect', 'porosity']` | Grayscale `227×227×1` in **`[0.0, 255.0]`** float32; internal `grayscale_to_rgb` `Conv2D(3)` + `Rescaling(1/255)` + `Normalization` | Existing & Verified |
| **U-Net (EfficientNetB0 encoder)** | TensorFlow `2.21` / Keras `3` (saved `3.13.2`) | `segmentation_unet_v2.keras` | `(B, 224, 224, 1)` float32 | `(B, 224, 224, 1)` sigmoid foreground probability map | Single foreground defect probability channel (`no_defect` is NOT a channel) | Grayscale `224×224×1` in **`[0.0, 255.0]`** float32; internal `grayscale_to_rgb` `Conv2D(3)` + `efficientnetb0_encoder` | Supporting Visual Evidence Only (weakly supervised on Grad-CAM pseudo-masks; non-blocking) |

### Dataset Audit (`riawelc-rs-dataset.zip`)
- **Total unique partitioned patches:** `21,964` PNG grayscale patches (`227×227`, mode `L`):
  - **Training:** `15,663` patches (`15` source radiograph prefixes)
  - **Validation:** `3,572` patches (`8` source radiograph prefixes, including `bam5`)
  - **Testing:** `2,729` patches (`6` source radiograph prefixes: `RRT-22R`, `RRT-29R`, `RRT-30R`, `RRT-42R`, `RRT-90R`, `RRT-98R`)
- **Zero prefix overlap** verified across `training`, `validation`, and `testing`.
- **Scope & Metadata Note:** WeldSight-Q v1 supports **patch-level radiographic inspection** (`64×64` to `512×512`); full-radiograph strip inspection is not yet validated. Filename tokens (`A80`, `S#`) are undocumented in the official RIAWELC-RS release and are not assigned physical meanings.

---

## 2. System Architecture & Decision Flow

```mermaid
flowchart LR
    UI["7-View Industrial Web UI\n(HTML5 / CSS / ES6 + Canvas)"] --> API["FastAPI Backend\n(/api/inspect, /batch, /history, /models, /analytics)"]
    API --> MODA["Module A: Patch Ingestion\nMagic-bytes, <=512x512, <=10MB, WSQ ID"]
    MODA --> MODB["Module B: Image Quality Q\n[blur, contrast, noise, brightness, res]"]
    MODA --> MODC1["Module C1: ResNet18Adapter\n224x224 RGB + avgpool 512-d + Grad-CAM"]
    MODA --> MODC2["Module C2: EfficientNetAdapter\n227x227x1 [0,255] + gap 1280-d + Grad-CAM"]
    MODA --> MODD["Module D: UNetSegmentationAdapter\nSupporting Visual Pseudo-Mask Only"]
    MODC1 --> CAL["CalibrationManager\nVal-fitted T_rn, T_eff (+ optional T_ens)"]
    MODC2 --> CAL
    MODC1 --> DSHIFT["DomainShiftAnalyzer\nTrain-fitted Mahalanobis + Cosine Z-score"]
    MODC2 --> DSHIFT
    CAL --> DIS["Disagreement & Two-Stage\nJSD, Entropy, Margin, P(defect), Candidate Sets"]
    MODC1 --> STAB["PerturbationStabilityAnalyzer\n4 mild transforms (flip rate & JSD)"]
    MODC2 --> STAB
    MODB --> QGSE["SelectiveDecisionEngine (QGSEDecision)\n4-State Gates + PREDICTION | POTENTIAL_DEFECT | HUMAN_REVIEW"]
    DIS --> QGSE
    STAB --> QGSE
    DSHIFT --> QGSE
    MODD -.->|"Visual Evidence Only"| QGSE
    QGSE --> REP["InspectionReportService & SQLite Audit Trail\nImmutable AI Verdict + Reviewer Override Fields"]
```

---

## 3. Model Responsibility Matrix

| Component | Type | Responsibility | Strictly Prohibited Role |
|---|---|---|---|
| **ResNet18** | Deep Classifier (PyTorch) | Independent 4-class logits + `avgpool` 512-d embedding + Grad-CAM (`layer4[-1].conv2`) | Grad-CAM is classifier attention, not defect boundaries |
| **EfficientNetB0** | Deep Classifier (TF/Keras) | Independent 4-class pre-softmax logits + `gap` 1280-d embedding + Grad-CAM (`top_activation`) | Does not share preprocessing with ResNet18 |
| **U-Net (EffNetB0 encoder)** | Weakly Supervised Seg (TF/Keras) | Supporting visual foreground probability map & pseudo-mask overlay | **Never** a hard classification decision gate (disabled by default per E10); **never** expert pixel ground truth |
| **ImageQualityAnalyzer** | Classical CV (OpenCV/NumPy) | Non-neural quality vector `Q` & tier (`Good`/`Acceptable`/`Uncertain`/`Poor`) | Not a 4th neural network |
| **CalibrationManager** | Statistical Post-Processing | Validation-fitted temperature scaling (`T_rn`, `T_eff`, optional `T_ens`) | Never fitted on test data |
| **DomainShiftAnalyzer** | Embedding Distance Scorer | Training-fitted Ledoit-Wolf Mahalanobis Z-score + nearest-class cosine distance | Patch-level indicator only; does not identify radiograph ID |
| **PerturbationStabilityAnalyzer** | Perturbation Consistency | Label flip rate & JSD across 4 mild radiographic transforms | Distinct from original-image quality `Q` |
| **SelectiveDecisionEngine** | Rule + Uncertainty Gate (`QGSEDecision`) | Explicit 4-state gates (`PASSED`/`FAILED`/`NOT EVALUATED`/`UNAVAILABLE`), Two-Stage `P(defect)` + candidate sets, natural-language explanation | Never outputs certified NDT pass/fail weld acceptance |
