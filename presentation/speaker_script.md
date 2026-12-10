# WeldSight-Q — Complete Spoken Presentation Script (16 Slides)

**Target Duration:** ~9 minutes (`8–10 minutes`, approx. `25–40 seconds` per slide)  
**Audience:** Professors, researchers, and B.Tech / graduate students (assumes zero prior computer-vision background)  
**Matched Deck:** [`presentation/index.html`](index.html) (`Slide 01` through `Slide 16`)

---

## Slide 01 — Title: WeldSight-Q *(~25 seconds, Cumulative: 0:25)*
> "Good morning everyone. Today I am presenting **WeldSight-Q** — *A Stability-Aware, Uncertainty-Calibrated Selective Inspection Framework for Weld Radiographs*.
>
> The central idea behind WeldSight-Q is simple: instead of forcing an AI model to guess blindly on every weld X-ray patch, WeldSight-Q uses **strictly three deep-learning models** together with image-quality measurement, probability calibration, perturbation stability, and two-stage screening to decide when an automated prediction is trustworthy and when a patch must be escalated to a human inspector. Importantly, WeldSight-Q v1 supports **patch-level screening** (`64` to `512` pixels) and is strictly a research prototype—never certified industrial acceptance software."

*Transition:* "Let's start with why internal weld inspection is challenging and where standard classifiers break."

---

## Slide 02 — The Problem: Weld Inspection Using Radiographic X-Rays *(~35 seconds, Cumulative: 1:00)*
> "In pipelines, bridges, and pressure vessels, internal weld flaws sit inside solid steel where surface cameras cannot see. Radiographic X-rays reveal internal cavities and fractures across four categories: **crack**, **lack of penetration**, **porosity**, and clean **no defect** steel.
>
> Reading hundreds of noisy grayscale patches manually causes inspector fatigue. Yet naive standalone AI classifiers fail silently in five ways: they emit labels on blurred or noisy scans with no warning; they output 98 or 99 percent confidence even when wrong; single models lack a second opinion; tiny intensity changes can flip fragile predictions; and unseen weld films such as `RRT-30R` exhibit strong appearance shift.
>
> Our core question is: *Can we teach the system when its own evidence is weak and transparently route those cases to human review?*"

*Transition:* "Let's see how computer vision contributes responsibly to that workflow."

---

## Slide 03 — Why Computer Vision Can Assist Weld Screening *(~25 seconds, Cumulative: 1:25)*
> "Computer vision helps in three ways. First, classical OpenCV and NumPy formulas check focus, contrast, noise, and exposure *before* neural networks run. Second, convolutional neural networks screen local intensity patterns consistently in milliseconds without fatigue. Third, Grad-CAM and U-Net overlays let engineers inspect *which pixels* drove a decision.
>
> Even so, neural networks recognize statistical pixel textures—not physical metallurgy or millimeter code tolerances. So WeldSight-Q acts strictly as a screening assistant."

*Transition:* "Let's look at the working full-stack workstation we built."

---

## Slide 04 — Product Overview: 7-View Light-First Industrial Workstation *(~35 seconds, Cumulative: 2:00)*
> "We built a modular FastAPI and SQLite backend paired with an offline seven-view Light-First Industrial Precision frontend—with zero external CDN dependencies.
>
> On the backend, every uploaded patch passes magic-byte, extension, size (`<= 10 MB`), and patch-dimension (`64..512 px`) guards, restricted CORS, and path-traversal checks. On the frontend, users move seamlessly across **Inspection Workbench**, **Detailed Radiograph Viewer** (with zoom, pan, synchronized compare, opacity/contrast controls, 4-state gates, two-stage screening, and an immutable review audit form), **Inspection History**, **Model Performance**, **Research Analytics**, **Model Config**, and **Settings**—with real empty states when SQLite has zero records."

*Transition:* "Every trustworthy ML evaluation starts with strict dataset hygiene. Let's inspect our dataset."

---

## Slide 05 — Dataset: RIAWELC-RS v1.0.0 (`29` Disjoint Source Radiographs) *(~35 seconds, Cumulative: 2:35)*
> "WeldSight-Q uses **only one dataset**: **RIAWELC-RS v1.0.0**, containing `21,964` deduplicated grayscale patches. Crucially, our programmatic audit verified that all `21,964` partitioned PNGs are `227-by-227` mode `L`—even though the internal README still quotes the older `224-by-224` description—and that splitting prefixes on the first underscore captures **29 disjoint source radiographs** (`15` train, `8` val including `bam5`, and `6` test films) with zero overlap.
>
> We preserve those splits strictly without merging external datasets or tuning on test data. Equally important, we disclose dataset skew: all `2,729` test patches come from just six films, `lack_of_penetration` appears in only two test films, and filename tokens like `A80` and `S#` are undocumented—so we never invent meanings for them."

*Transition:* "Now let's review the strictly three deep-learning models inside WeldSight-Q."

---

## Slide 06 — Core Deep-Learning Inventory (Strictly Three Models) *(~40 seconds, Cumulative: 3:15)*
> "Our architecture uses **strictly three** audited neural models—no fourth neural network is added.
>
> First, **ResNet18** in PyTorch (`42.719 MB`) takes `224-by-224` RGB standardized in `[0, 1]`, outputting 4 logits, a `512`-dimensional `avgpool` embedding, and `layer4[-1].conv2` Grad-CAM, reaching `79.99%` FP32 test accuracy. Second, **EfficientNetB0** in TensorFlow/Keras (`44.318 MB`) takes `227-by-227` raw grayscale in `[0.0, 255.0]`, outputting probabilities, a `1,280`-dimensional `gap` pre-softmax logit probe, and `top_activation` Grad-CAM, reaching `81.86%` test accuracy. Feeding `[0, 1]` floats into EfficientNetB0 drops it to `~25%` random guessing, so isolated preprocessing is essential.
>
> Third, **U-Net** (`98.068 MB`) outputs a `224-by-224` foreground map trained on weak Grad-CAM pseudo-masks—so it serves strictly as supporting visual evidence, never a third vote or hard gate."

*Transition:* "For anyone new to computer vision, let's briefly summarize the core concepts powering these models."

---

## Slide 07 — Computer-Vision Foundations in Simple Terms *(~30 seconds, Cumulative: 3:45)*
> "A digital X-ray is a `0`-to-`255` spreadsheet of metal density shadows. Learned `3-by-3` convolutional kernels scan that grid for crack edges, seams, and pores, while Global Average Pooling compresses spatial maps into `512`-d and `1,280`-d embeddings used both for classification and patch shift checks.
>
> Temperature scaling `softmax(z / T)` softens overconfident spikes without altering top-1 accuracy, while base-2 Jensen-Shannon Divergence (`JSD`) measures probability conflict cleanly between `0` and `1`. All 39 concepts—from pixels to cluster bootstrap—are documented offline in `docs/04_CORE_COMPUTER_VISION_EXPLAINED.html`."

*Transition:* "Let's trace what happens step by step when a patch enters the API."

---

## Slide 08 — System Architecture & End-to-End Patch Workflow *(~35 seconds, Cumulative: 4:20)*
> "When a patch hits `POST /api/inspect`, nine auditable steps run sequentially inside `backend/service.py`:
> 1. Magic-byte and `64..512 px` patch validation, preserving `original.png` and SHA-256;
> 2. Classical OpenCV Quality Vector `Q`;
> 3. Sequential TF-first inference across `ResNet18`, `EfficientNetB0`, and `U-Net` so Windows DLLs and VRAM never collide;
> 4. Grad-CAM and U-Net overlay generation;
> 5. Validation-fitted temperature calibration;
> 6. Dual-model disagreement (`JSD`, margin, entropy);
> 7. Mild 4-perturbation stability testing;
> 8. Patch-level domain-shift distance scoring; and
> 9. QGSE two-stage routing, 4-state gates, and immutable SQLite persistence."

*Transition:* "Let's look closely at the four reliability signals evaluated before QGSE makes a decision."

---

## Slide 09 — Reliability Signals: Calibration, Disagreement, Stability & Shift *(~40 seconds, Cumulative: 5:00)*
> "Each reliability module targets a distinct failure mode using validation-derived parameters only.
>
> First, individual temperature scaling (`T_rn = 1.8639`, `T_eff = 1.6745`) cuts test ECE and NLL cleanly. Notably, averaging those two calibrated vectors achieves the best test ensemble calibration (`ECE = 0.1144`, `NLL = 0.6449`), whereas fitting a second ensemble temperature (`0.8380`) sharpens validation but slightly worsens OOD test (`0.1185`)—so ensemble scaling stays off by default.
>
> Second, when the two models disagree (`10.11%` of test), error rate doubles from `15.45%` to `30.80%`. Third, under 4 mild perturbations (`0.90x` contrast, `sigma=4` noise, `3x3` blur, `+12` brightness), error climbs monotonically from `14.81%` (`stable`) to `37.24%` (`unstable`). Notice the difference: `Q` measures *image cleanliness*, Stability measures *boundary fragility*, and Domain Shift measures *embedding distance from training patches*."

*Transition:* "How do those signals turn into clear, auditable screening verdicts?"

---

## Slide 10 — Two-Stage Screening, Candidate Sets & 4-State Gate Matrix *(~35 seconds, Cumulative: 5:35)*
> "Instead of legacy binary booleans that could falsely mark disabled checks as passed, QGSE now outputs an explicit **4-state status**—`PASSED`, `FAILED`, `NOT EVALUATED`, or `UNAVAILABLE`—across all seven gates: Quality, Calibration, Confidence, Agreement, Stability, Domain Shift, and U-Net Visual Aid.
>
> Equally important, Two-Stage Screening separates **Stage A defect detection** `P(defect) = 1 - P(no_defect)` from **Stage B subtype resolution**. If `P(defect) >= 0.20` on a `no_defect` call, the false-clear guard escalates to `HUMAN_REVIEW`; and when `crack` and `lack_of_penetration` tie closely, QGSE emits **Candidate Class Chips** alongside a plain-English `decision_explanation`."

*Transition:* "Let's see how inspectors review visual proof and record decisions in the workstation."

---

## Slide 11 — Explainability: Grad-CAM, Weak Pseudo-Masks & Audit Trail *(~30 seconds, Cumulative: 6:05)*
> "Inside the Detailed Radiograph Viewer, inspectors zoom, pan, and compare the original patch side-by-side against Grad-CAM and U-Net overlays with opacity and display-only contrast controls. Crucially, the UI explicitly labels Grad-CAM as *'Classifier attention, not defect boundaries'* and U-Net as *'Weakly supervised pseudo-mask, not expert truth'*.
>
> As shown in the illustrative walkthrough on the right, every case displays Stage A `P(defect)`, Stage B candidate classes, all 4-state gates, and a plain-English explanation. And when an inspector submits `reviewer_name`, `reviewer_decision`, and notes, SQLite stores them alongside the untouched original AI verdict."

*Transition:* "Now let's examine our quantitative Track A, Track B, and Matched-Coverage findings."

---

## Slide 12 — Track A Baselines & `RRT-30R` Domain-Shift Deep Dive *(~40 seconds, Cumulative: 6:45)*
> "On the untouched `2,729`-patch Track A test split, standalone ResNet18 scores `79.99%`, EfficientNetB0 scores `81.86%`, and Dual Mean Consensus scores `83.00%` (`0.7768` Macro-F1).
>
> Breaking performance down across the 6 test radiographs reveals a striking concentration: one film, **`RRT-30R`** (`591` patches with `381` `lack_of_penetration` and `0` `crack`), produces `331` of all `464` consensus errors (`71.34%`) as high-confidence `LOP-to-crack` swaps (`mean 0.9229`, low `JSD 0.0609`), while the other five test films average **`93.78%`** consensus accuracy.
>
> Honestly reporting Experiment E7: our training-fitted Mahalanobis embedding detector yields only `0.4985` AUROC for separating `RRT-30R` because `RRT-30R` LOP patches map directly *onto* the training `crack` manifold—proving why embedding-distance OOD alone cannot catch covariate-shifted subtype swaps."

*Transition:* "Because 2,729 patches come from only 6 test films, Track B examines group-level statistical uncertainty."

---

## Slide 13 — Track B: 29-Group CV, Cluster Bootstrap CIs & U-Net Ablation *(~40 seconds, Cumulative: 7:25)*
> "In Track B, we verified that `StratifiedGroupKFold(5)` across all 29 source radiographs is feasible with zero missing classes per fold, whereas plain `GroupKFold(5)` fails (`crack = 0` in Fold 1). Full CNN fold retraining is script-ready in `run_grouped_cv.py --mode kaggle_retrain` for Kaggle T4 GPU and unexecuted locally; local CPU diagnostics reach `92.91%` OOF linear-probe accuracy while still exposing `RRT-30R` (`50.09%`) and `RRT-13R` (`55.83%`) as shifted groups.
>
> Resampling the 6 test radiographs via `5,000`-iteration **cluster bootstrap** shows why patch CIs mislead: Dual Consensus patch CI is `[81.5%, 84.4%]`, whereas the honest cluster CI is **`[63.1%, 95.5%]`** (`11.49x` wider). And on the right, Experiment E10 proves why we removed U-Net as a hard decision gate: it flagged `159/160` (`99.38%`) validation false alarms and `15/16` (`93.75%`) test false alarms on true `no_defect` patches, hurting both coverage and accuracy."

*Transition:* "Finally, let's compare selective policies fairly at identical coverage levels."

---

## Slide 14 — Matched-Coverage Evaluation (E8) & Two-Stage Screening (E9) *(~40 seconds, Cumulative: 8:05)*
> "Comparing selectors at mismatched coverages can be misleading. In Experiment E8, we compare all policies at exact matched coverages from `50%` to `90%`. Notice an important trap: at `50%` coverage, raw `EfficientNetB0` confidence reaches `94.06%` only by cherry-picking `93.5%` easy `porosity` while rejecting `71.7%` of `no_defect`. By contrast, our **Improved QGSE (No U-Net)** achieves `93.18%` down to `86.21%` accuracy across `50%–80%` coverage while keeping `no_defect` automation balanced (`64.3%–96.1%`) and **`0` false clears** up to `80%` coverage!
>
> Meanwhile, Experiment E9 confirms Stage A `P(defect)` achieves `0.99998` test AUROC (`99.954%` defect sensitivity at `0.20`), and Stage B `{crack, LOP}` candidate sets raise true-class coverage from `83.00%` to `85.86%`—recovering `78` of `464` errors."

*Transition:* "Let's summarize our hypotheses and state our limitations clearly."

---

## Slide 15 — Hypotheses (`H1–H5`) & Honest Limitations *(~30 seconds, Cumulative: 8:35)*
> "All five pre-registered hypotheses (`H1–H5`) were empirically supported across controlled noise (`sigma=25`: `100%` QGSE deferral), validation calibration, `1.99x` disagreement error, `2.5x` stability error, and matched-coverage risk reduction.
>
> Four limitations always accompany WeldSight-Q: only `6` test source radiographs (`[63.1%, 95.5%]` cluster CI and `RRT-30R` shift); `64–512 px` patch-level scope only; weak Grad-CAM pseudo-masks without IQI millimeter scale; and strictly non-certified research screening status."

*Transition:* "Let's conclude with what we delivered and what comes next."

---

## Slide 16 — Conclusion & Future Research Directions *(~25 seconds, Cumulative: 9:00)*
> "To conclude: WeldSight-Q delivers a complete, tested, offline-ready screening platform built around strictly three audited models, `21/21` passing backend tests, a 7-view Light-First Workstation, and honest Track A plus Track B statistical validation.
>
> Next steps include running the T4 `kaggle_retrain` 5-fold benchmark, multi-site external validation with full-strip tiling and IQI metrology, expert pixel annotations for U-Net, and targeted `lack_of_penetration` seam data. Thank you—I welcome your questions or a live demonstration."
