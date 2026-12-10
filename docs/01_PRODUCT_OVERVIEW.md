# Product Overview — WeldSight-Q

## 1. Product Purpose

**WeldSight-Q** is a local, reproducible radiographic weld screening workstation and research platform. It assists screening of cropped weld X-ray patches (`227x227`-scale regions matching `RIAWELC-RS`) while explicitly surfacing **image quality (`Q`)**, **calibrated dual-classifier confidence**, **inter-model disagreement (`JSD`)**, **perturbation stability**, **patch-level domain-shift risk**, **two-stage `P(defect)` + candidate class sets**, and **visual explanations**.

Its governing principle is simple:
> *A screening system that knows when to escalate an uncertain, unstable, or domain-shifted patch to a human inspector is far safer than a classifier that always emits a confident guess.*

> **Patch-Level Scope & Responsible Screening Notice:** WeldSight-Q v1 currently supports **patch-level radiographic inspection** (full-radiograph inspection is not yet validated). Output states (`PREDICTION`, `POTENTIAL_DEFECT`, `HUMAN_REVIEW`) are research screening indicators — **not** certified industrial ASME, ISO, or AWS pass/fail weld acceptance.

---

## 2. Problem Statement

Standard deep-learning weld classifiers evaluated solely by clean-patch accuracy suffer from five real-world screening failures:

1. **Silent failure on degraded scans:** Blur, photon noise, low contrast, or clipped exposure receive confident class labels with no quality warning.
2. **Softmax overconfidence:** Uncalibrated CNNs frequently emit `98%–99%` confidence even on misclassified cases.
3. **Single-model blind spots:** Using one network provides no independent architectural check on borderline welds (`crack` vs. `lack_of_penetration`).
4. **Boundary fragility:** Tiny, plausible shifts in brightness, contrast, blur, or noise can flip a knife-edge prediction.
5. **Cross-radiograph domain shift:** Unseen weld films (such as `RRT-30R` in `RIAWELC-RS`) differ in appearance from training films, causing sharp per-film accuracy drops.

WeldSight-Q addresses all five issues using strictly three audited models (`ResNet18`, `EfficientNetB0`, `U-Net`) and the `RIAWELC-RS` dataset.

---

## 3. Target Users

| User Group | How They Use WeldSight-Q |
|---|---|
| **Engineering & AI/ML Students** | Learn multi-model classification, calibration, disagreement, perturbation stability, domain shift, grouped CV, and selective screening hands-on. |
| **Computer Vision Researchers** | Audit cross-radiograph generalization, matched-coverage risk reduction, cluster bootstrap confidence intervals, and two-stage screening. |
| **NDT Screening Evaluators (Prototype)** | Upload cropped radiographic patches, inspect Grad-CAM and weak U-Net overlays side-by-side, read plain-English `decision_explanation` summaries, and log human review decisions in SQLite. |

---

## 4. Core Product Capabilities

1. **Patch-Level Domain Banner & Upload Guard (`backend/preprocessing/pipelines.py`):**
   - Explicitly displays *"WeldSight-Q v1 currently supports patch-level radiographic inspection (full-radiograph inspection not yet validated)"*.
   - Enforces magic-byte content checks, allowed formats (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.tif`, `.tiff`), `<= 10 MB` cap, and `64..512 px` patch dimensions so oversized full weld strips are rejected rather than silently downsampled.
2. **Natural-Language Decision Explanation & Two-Stage Screening:**
   - Plain-English `decision_explanation` summarizing why an inspection was accepted or escalated (`"Human review required because..."`).
   - **Stage A (`P(defect)`):** $P(\text{crack}) + P(\text{lack\_of\_penetration}) + P(\text{porosity}) = 1 - P(\text{no\_defect})$ guards against falsely clearing defective patches as `no_defect`.
   - **Stage B (Subtype & Candidate Sets):** Highlights top defect subtype plus **Candidate Class Chips** (e.g., `Crack / Lack of Penetration ambiguity`) when subtypes compete closely.
3. **Explicit 4-State Gate Matrix (`PASSED`, `FAILED`, `NOT EVALUATED`, `UNAVAILABLE`):**
   - Covers Quality `Q`, Calibration, Confidence/Uncertainty, Agreement/JSD, Perturbation Stability (with per-perturbation breakdown and flip rate), Patch Domain-Shift Risk, and U-Net Visual Pseudo-Mask status (supporting visual evidence only, never falsely marked `PASSED` when disabled).
4. **Evidence Viewer & Human Review Audit Trail:**
   - Graphite-framed radiograph viewer with zoom, pan, synchronized compare, `0–100%` overlay opacity, display-only CSS contrast slider, explicit Grad-CAM (*"classifier attention, not defect boundaries"*) and U-Net (*"weakly supervised pseudo-mask, not expert truth"*) disclaimers.
   - Persistent SQLite audit form (`reviewer_name`, `reviewer_decision`, `reviewer_notes`, timestamp) preserving original AI outputs untouched alongside inspector overrides/approvals, plus JSON, Markdown, and printable HTML exports.
5. **Separated Live Telemetry vs. Held-Out Research Analytics:**
   - Live SQLite metrics (class-specific review rates, stability & domain-shift distributions) never mix with offline `RIAWELC-RS` benchmark tables (Track A vs Track B grouped CV, cluster CIs, RRT-30R shift, matched-coverage comparisons, two-stage screening, and ablations).
