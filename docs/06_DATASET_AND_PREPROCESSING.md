# Dataset & Model-Specific Preprocessing — RIAWELC-RS

## 1. RIAWELC-RS v1.0.0 Dataset Overview

WeldSight-Q uses **strictly one dataset**: **`RIAWELC-RS`** (Corrected Radiographic Weld Defect Dataset, release `v1.0.0`, sourced from `https://github.com/thfmn/riawelc-rs`). No external datasets (`SWRD`, `GDXray`, etc.) are merged or introduced.

### Official Audited Splits (`models/asset_manifest.json`)

Programmatic audit of `riawelc-rs-dataset.zip` (`21,970` entries = `21,964` partitioned PNGs + `5` files in `Dataset_partitioned/samples/` + `1` `Dataset_partitioned/training/README.md`):

| Split | Patches | Source Groups | `_Img` Views | Class Counts (`crack` / `lack_of_penetration` / `no_defect` / `porosity`) | Verified Format |
|---|---:|---:|---:|---|---|
| **Training** | `15,663` | `15` | `53` | `3,043` / `4,684` / `4,175` / `3,761` | `227x227` mode `L` (8-bit gray) |
| **Validation** | `3,572` | `8` | `32` | `521` / `1,577` / `684` / `790` | `227x227` mode `L` (8-bit gray) |
| **Testing** | `2,729` | `6` | `24` | `442` / `609` / `541` / `1,137` | `227x227` mode `L` (8-bit gray) |
| **Total** | **`21,964`** | **`29` disjoint** | **`109`** | `4,006` / `6,870` / `5,400` / `5,688` | **`0` overlap verified** |

> **Verified Image Format Caveat:** `Dataset_partitioned/training/README.md` inside the zip still quotes the parent raw RIAWELC description ("24,407 224x224" images). Direct inspection of all `21,964` partitioned PNGs and all `5` sample PNGs confirms every image in `RIAWELC-RS v1.0.0` is **`227 x 227` 8-bit grayscale (`PIL mode L`)**.

### Canonical Class Mapping (`CANONICAL_CLASSES`)
1. `crack` (index `0`)
2. `lack_of_penetration` (index `1`)
3. `no_defect` (index `2`)
4. `porosity` (index `3`)

---

## 2. Complete 29-Source-Radiograph Breakdown & Grouping Pitfalls

In the older raw RIAWELC dataset, duplicate patches and patches cropped from the same physical radiograph appeared across train and test splits, creating artificial data leakage. `RIAWELC-RS` removes duplicates and partitions images strictly by source radiograph prefix (`0` shared prefixes across splits).

### Exact Group Inventories (`^([^_]+)_` Prefix Parsing)
- **Training (`15` groups):** `RRT-09R` (5 `no_defect`), `RRT-11R` (4 `no_defect`), `RRT-12R` (1,668), `RRT-13R` (1,852), `RRT-15R` (733 `no_defect`), `RRT-20R` (1,071), `RRT-26R` (1,689), `RRT-27R` (667), `RRT-28R` (939), `RRT-39R` (1,634), `RRT-40R` (984), `RRT-88R` (1,058), `RRT-94R` (1,121), `RRT-99R` (1,709), `RRT-107R` (529).
- **Validation (`8` groups):** `RRT-23R` (440), `RRT-24R` (295), `RRT-31R` (660), `RRT-97R` (115 `lack_of_penetration`), `RRT-101R` (461), `RRT-102R` (903), `RRT-105R` (235), and **`bam5`** (`463`: `242` crack, `68` lack_of_penetration, `153` porosity).
- **Testing (`6` groups):**
  - `RRT-22R` (`566`: `228` lack_of_penetration, `338` porosity)
  - `RRT-29R` (`265`: `63` crack, `104` no_defect, `98` porosity)
  - `RRT-30R` (`591`: `381` lack_of_penetration, `74` no_defect, `136` porosity)
  - `RRT-42R` (`776`: `175` crack, `270` no_defect, `331` porosity)
  - `RRT-90R` (`374`: `204` crack, `93` no_defect, `77` porosity)
  - `RRT-98R` (`157`: `157` porosity)

### Crucial Dataset Caveats
1. **Grouping Parser Rule (`bam5`):** Source-group IDs must be parsed by splitting on the first underscore (`^([^_]+)_`), NOT matching `RRT-\d+R`, otherwise `bam5` (`463` validation patches across 3 defect classes) would be dropped or misgrouped.
2. **Severe Group Size & Class Skew:** Training includes tiny single-class groups (`RRT-09R`=5, `RRT-11R`=4). In testing, `lack_of_penetration` appears in only **2** radiographs (`RRT-22R`, `RRT-30R`), `crack` appears in **3** (`RRT-29R`, `RRT-42R`, `RRT-90R`), and `RRT-98R` contains only `porosity`. This explains why radiograph-cluster confidence intervals are wide and limits StratifiedGroupKFold stratification.
3. **Only Six Test Source Radiographs:** Patches from the same film share film grain, contrast, and weld seam geometry — they are correlated clusters, not independent samples.
4. **Undocumented Filename Tokens:** Neither the dataset README nor the training notebook defines physical meanings for filename tokens such as `A80` or `S#` (e.g., `RRT-30R_Img2_A80_S2_[6][6].png`); WeldSight-Q never invents undocumented meanings for these tokens.
5. **No Expert Pixel Masks:** `RIAWELC-RS` provides image-level patch labels only.

---

## 3. Image Ingestion & Model-Specific Preprocessing (`backend/preprocessing/pipelines.py`)

### Patch-Level Scope & Integrity Ingestion (`ingest_image_bytes`)
- **Patch-Level Contract:** WeldSight-Q v1 is validated for **cropped weld radiographic patches** (`227x227`-scale patches from `RIAWELC-RS`). Full uncropped weld-strip radiographs are out of scope because resizing multi-thousand-pixel strips down to `224x224` erases fine defect features.
- **Validation & Hashing:** `ingest_image_bytes` verifies non-empty bytes, size limits, allowed image formats (with magic-byte / header validation + Pillow `verify()` + `exif_transpose`), dimension bounds, and computes a `SHA-256` digest of exact uploaded bytes.
- **Grayscale Extraction (`grayscale_uint8`):** Preserves untouched original visual output (`original.png`) and produces a 2D `uint8` grayscale array for classical quality analysis and model-specific branches. (16-bit `uint16`/`I;16` inputs are handled carefully to avoid distorting low-contrast clean patches.)

### Strictly Isolated Model Pipelines

| Target Model | Pipeline Function | Output Spatial Size | Channels | Intensity Scaling | Exact Implementation |
|---|---|---|---|---|---|
| **ResNet18** | `preprocess_for_resnet18` | `(1, 3, 224, 224)` | `3` (RGB replicated) | Float `[0, 1]` standardized | `PIL L -> RGB`, `transforms.Resize((224, 224))`, `ToTensor()`, `Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225))` |
| **EfficientNetB0** | `preprocess_for_efficientnet` | `(1, 227, 227, 1)` | `1` (Grayscale) | Float **`[0.0, 255.0]`** | `PIL.Image.Resampling.BILINEAR` to `(227, 227)`, `float32` array `[0.0, 255.0]` |
| **U-Net** | `preprocess_for_unet` | `(1, 224, 224, 1)` | `1` (Grayscale) | Float **`[0.0, 255.0]`** | `PIL.Image.Resampling.BILINEAR` to `(224, 224)`, `float32` array `[0.0, 255.0]` |

Why strict isolation matters: `classifier_efficientnetb0_v1.keras` and `segmentation_unet_v2.keras` contain internal `grayscale_to_rgb` and `Rescaling(1/255)` layers. Passing `[0, 1]` floats into `EfficientNetB0` collapses validation accuracy from `~97%` to `~25%`.

---

## 4. Training vs. Robustness vs. Stability Transformations

1. **Training Augmentations (`WeldSight_RIAWELC_RS_Training_Kaggle.ipynb`):** Standard flips/rotations used strictly inside training batches.
2. **Experiment 5 Controlled Degradations (`experiments/run_robustness.py`):** Evaluates clean test robustness across 13 distinct corruption conditions (Gaussian noise, Gaussian blur, motion blur, reduced contrast, brightness shifts, JPEG compression) without modifying training or validation splits.
3. **Online Perturbation Stability (`backend/decision_engine/stability.py`):** Applies 4 mild, plausible screening transformations (`contrast_mild 0.90x`, `noise_mild sigma=4`, `blur_mild 3x3 s=0.6`, `brightness_mild +12`) at inference time to measure decision consistency without destroying defect visibility.
