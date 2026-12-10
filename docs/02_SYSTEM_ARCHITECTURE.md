# System Architecture — WeldSight-Q

## 1. Architectural Design Principles

WeldSight-Q uses a **modular single-backend FastAPI architecture** serving a **light-first vanilla ES-module frontend** backed by **SQLite**:

1. **Single-Process Sequential Multi-Framework Execution:** PyTorch (`ResNet18`) and TensorFlow/Keras (`EfficientNetB0`, `U-Net`) execute sequentially (`"sequential_inference": true`) inside `backend/service.py` with `tensorflow` imported before `torch` and `sys.modules["pyarrow"] = None` so Windows DLLs and consumer VRAM (`RTX 3050 4 GB` + CPU fallback) never collide.
2. **Model-Specific Preprocessing Isolation:** `backend/preprocessing/pipelines.py` isolates `[0, 1]` ImageNet-normalized RGB (`ResNet18`) from `[0.0, 255.0]` grayscale (`EfficientNetB0`, `U-Net`) and enforces patch-level magic-byte and dimension bounds (`64..512 px`, `<= 10 MB`).
3. **Transparent Deterministic Reliability Layer:** Non-neural image quality (`ImageQualityAnalyzer`), temperature scaling (`CalibrationManager`), disagreement (`ModelDisagreementAnalyzer`), perturbation stability (`PerturbationStabilityAnalyzer`), patch domain-shift distance (`DomainShiftAnalyzer`), and selective gating (`SelectiveDecisionEngine`) emit explicit **4-state gate enums** (`PASSED`, `FAILED`, `NOT EVALUATED`, `UNAVAILABLE`) and plain-English explanations.
4. **Supporting U-Net Role:** `U-Net` (`segmentation_unet_v2.keras`) is configured as **supporting visual pseudo-mask evidence only** (`use_unet_as_hard_gate: false`), never acting as a third classifier vote.
5. **Security & Audit Integrity:** Restricted CORS (`security.allowed_origins` / `ALLOWED_ORIGINS`), sanitized `inspection_id` artifact paths, untouched `original.png`, and immutable AI verdict columns alongside `reviewer_name`, `reviewer_decision`, `reviewer_notes`, and `reviewed_at_utc` in SQLite.

---

## 2. System Architecture Diagram

```mermaid
flowchart TD
    UI["Frontend Workstation (frontend/index.html, app.js, components.js, charts.js)"]
    API["FastAPI Backend (backend/main.py & backend/api/routes.py)"]
    SVC["WeldSightInspectionService (backend/service.py)"]
    REG["ModelRegistry (backend/adapters/registry.py)"]

    ING["Patch Ingestion & Magic-Byte Guard (backend/preprocessing/pipelines.py)"]
    QA["ImageQualityAnalyzer (OpenCV/NumPy Vector Q)"]

    RN["ResNet18Adapter (PyTorch -> Logits + 512d avgpool)"]
    EFF["EfficientNetAdapter (TF/Keras -> Logits + 1280d gap)"]
    UN["UNetSegmentationAdapter (TF/Keras -> Weak Pseudo-Mask Visual Aid)"]
    GC["GradCAMExplainer (layer4[-1].conv2 & top_activation)"]

    CAL["CalibrationManager (Individual + Optional Ensemble Temp Scaling)"]
    DIS["ModelDisagreementAnalyzer (JSD, Entropy, Margin)"]
    STAB["PerturbationStabilityAnalyzer (4 Mild Transforms + Per-Class Deltas)"]
    DS["DomainShiftAnalyzer (Training-Only Reference Embedding Distance)"]
    QGSE["SelectiveDecisionEngine (QGSEDecision, 4-State Gates, Two-Stage P(defect), Candidate Sets)"]

    REP["InspectionReportService (JSON / Markdown / HTML)"]
    DB["SQLite Audit Trail (InspectionRepository - runtime_data/weldsight_q.db)"]
    ART["Artifact Store (runtime_data/inspections/{id}/*.png)"]

    UI <-->|"HTTP + JSON / Multipart (Restricted CORS)"| API
    API --> SVC
    SVC --> REG
    REG --> RN
    REG --> EFF
    REG --> UN

    SVC --> ING
    ING --> QA
    ING --> RN
    ING --> EFF
    ING --> UN

    RN --> CAL
    EFF --> CAL
    RN --> GC
    EFF --> GC
    RN --> DS
    EFF --> DS

    CAL --> DIS
    CAL --> STAB
    STAB --> RN
    STAB --> EFF

    QA --> QGSE
    CAL --> QGSE
    DIS --> QGSE
    STAB --> QGSE
    DS --> QGSE
    UN --> QGSE

    QGSE --> REP
    GC --> ART
    UN --> ART
    REP --> DB
    REP --> ART
    DB --> API
```

---

## 3. Core Module Responsibilities

| Module | File Path | Responsibility | Outputs |
|---|---|---|---|
| **Frontend Workstation** | `frontend/*` | Patch upload queue, synced radiograph viewer, 4-state gate matrix, two-stage & candidate chips, live/research charts, reviewer form | HTTP requests & rendered UI |
| **FastAPI Routes & Schemas** | `backend/api/routes.py`, `schemas.py` | Upload/batch guards (`1..25` files), sanitized ID lookups, CORS control, report export, review updates | Validated Pydantic JSON / files |
| **Model Registry** | `backend/adapters/registry.py` | Loads strictly the 3 core models, reports missing weights transparently without mock fallbacks | `ResNet18`, `EfficientNetB0`, `U-Net` adapters |
| **Patch Ingestion** | `backend/preprocessing/pipelines.py` | Magic-byte & extension validation, `<= 10 MB`, `64..512 px` patch guard, SHA-256, 3 isolated transforms | `IngestedRadiograph` + 3 input tensors |
| **Image Quality Analyzer** | `backend/quality/analyzer.py` | Classical `Q = [blur, contrast, noise, brightness, resolution]` + exposure/clipping checks | `ImageQualityResult` (`Good..Poor`) |
| **ResNet18 Adapter** | `backend/adapters/resnet18_adapter.py` | PyTorch `(1,3,224,224)` forward pass + `512-d` `avgpool` embedding | Logits `(4,)`, `512-d` embedding, ms |
| **EfficientNetB0 Adapter** | `backend/adapters/efficientnet_adapter.py` | Keras `(1,227,227,1)` `[0,255]` forward pass + `1280-d` `gap` embedding & pre-softmax logits | Pre-softmax logits `(4,)`, `1280-d` embedding, ms |
| **U-Net Adapter** | `backend/adapters/unet_adapter.py` | Keras `(1,224,224,1)` `[0,255]` weakly supervised foreground probability map | Map `(224,224)`, binary mask, stats |
| **Grad-CAM Explainer** | `backend/explainability/gradcam.py` | `layer4[-1].conv2` (ResNet18) and `top_activation` (EffNetB0) heatmaps + U-Net contour overlays | PNG overlays & activation bounding boxes |
| **Calibration Manager** | `backend/calibration/manager.py` | Validation-fitted individual temperature scaling + optional post-ensemble calibration | Calibrated probabilities & ensemble vector |
| **Disagreement Analyzer** | `backend/decision_engine/disagreement.py` | Computes `models_agree`, base-2 `JSD`, Shannon entropy, and probability margin | `DisagreementMetrics` |
| **Stability Analyzer** | `backend/decision_engine/stability.py` | 4 mild perturbations (`0.90x` contrast, `sigma=4` noise, `3x3` blur, `+12` brightness) + per-class deltas | `StabilityResult` + `instability_reason` |
| **Domain-Shift Analyzer** | `backend/decision_engine/domain_shift.py` | Compares patch `512-d` / `1280-d` embeddings to training-only reference stats (`train_reference_stats.npz`) | `DomainShiftResult` (`low`/`moderate`/`high`/`unavailable`) |
| **Selective Decision Engine** | `backend/decision_engine/qgse.py` | Evaluates 4-state gates, Stage A `P(defect)`, Stage B candidate sets, and plain-English explanation | `QGSEDecision` (`PREDICTION`/`POTENTIAL_DEFECT`/`HUMAN_REVIEW`) |
| **Report & SQLite Audit** | `backend/reporting/report_service.py`, `backend/database/*` | Persists full inspection JSON, original/XAI PNGs, and `reviewer_name`/`reviewer_decision` audit records | SQLite rows + JSON/MD/HTML exports |
