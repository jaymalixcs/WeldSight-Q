# Model Architecture Guide — The Strictly Three Core Models

WeldSight-Q uses **strictly three** deep-learning checkpoints trained or supplied for `RIAWELC-RS v1.0.0`. No fourth neural network (such as MobileNetV3, PatchCore, or Vision Transformers) is included.

---

## 1. Audited Inventory Summary (`models/asset_manifest.json`)

| Model | Checkpoint File | Disk Size | Framework | Input Tensor | Output / Probe | Preprocessing | Role |
|---|---|---|---|---|---|---|---|
| **ResNet18** | `models/resnet18/best_resnet18.pth` | `42.719 MB` (`44,794,571 B`) | PyTorch (`2.4.1`) | `(B, 3, 224, 224)` float32 | `(B, 4)` raw logits + `avgpool` `512-d` embedding | Gray $\rightarrow$ RGB `[0, 1]` + ImageNet mean/std | Classifier 1 |
| **EfficientNetB0** | `classifier_efficientnetb0_v1.keras` | `44.318 MB` (`46,470,910 B`) | TF/Keras (`3.13.2` saved / `3.15.1` runtime) | `(B, 227, 227, 1)` float32 | `(B, 4)` softmax + `gap` `1280-d` pre-softmax logit probe | Native grayscale `[0.0, 255.0]` | Classifier 2 |
| **U-Net (EffNetB0 enc)** | `segmentation_unet_v2.keras` | `98.068 MB` (`102,831,694 B`) | TF/Keras (`3.13.2` saved / `3.15.1` runtime) | `(B, 224, 224, 1)` float32 | `(B, 224, 224, 1)` sigmoid (`segmentation_output`) | Grayscale `[0.0, 255.0]` | Weakly supervised visual evidence |

**Verified SHA-256 Checksums (`models/asset_manifest.json`):**
- `models/resnet18/best_resnet18.pth`: `d55cd8dad14f0e8f6fc903de553382e6c1d1715b0420acf0a522cb10b6b05948`
- `classifier_efficientnetb0_v1.keras`: `c7d2c773dde9dadbc9eff2174ab2b95bd8b678fc942e7cdbe33a8ee8d6a20164`
- `segmentation_unet_v2.keras`: `46d99c9ee90ff65b2026120909f3a29aedafb69b67e9238e987291d35c9a512b215`

All three models share the exact canonical class order (`CANONICAL_CLASSES`):
`0: crack`, `1: lack_of_penetration`, `2: no_defect`, `3: porosity`.

---

## 2. Model 1 — ResNet18 (PyTorch)

### Architecture & Why It Exists
Standard deep Convolutional Neural Networks (CNNs) can suffer from vanishing gradients during training. **ResNet18** (18 weighted layers) solves this using **residual skip connections**:
$$y = F(x) + x$$
where $x$ is the input feature tensor to a block, $F(x)$ is the learned convolutional residual mapping, and $y$ is the block output. Adding $x$ directly lets gradients flow unimpeded across layers.

### Training Provenance (`WeldSight_RIAWELC_RS_Training_Kaggle.ipynb`)
- Initialized from `torchvision.models.resnet18` ImageNet weights.
- Final linear layer (`fc`) adapted to `4` outputs (`512 -> 4`).
- Two-stage fine-tuning on the `15,663`-image `RIAWELC-RS` training split: `2` head epochs + `12` full fine-tuning epochs using class-weighted `CrossEntropyLoss` and `AdamW`, selecting the checkpoint with highest validation Macro-F1 (**epoch 13**, validation Macro-F1 `0.97567`).
- Preprocessing (`backend/preprocessing/pipelines.py`): grayscale `uint8` converted to 3-channel RGB, resized via `torchvision.transforms.Resize((224, 224))`, scaled to `[0, 1]`, and standardized by ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`.
- Grad-CAM target layer: `layer4[-1].conv2`.
- Internal `avgpool` layer provides a `512`-dimensional feature embedding vector used for patch-level domain-shift distance estimation.

### Strengths & Limitations
- **Strengths:** Crisp spatial gradient maps at `layer4`, strong recall on `no_defect` and `porosity`, fast GPU/CPU inference.
- **Limitations:** Resizing `227 -> 224` slightly interpolates pixels; raw logits are overconfident before temperature scaling; weak recall on `lack_of_penetration` on unseen source film `RRT-30R`.

---

## 3. Model 2 — EfficientNetB0 (TensorFlow / Keras)

### Architecture & Why It Exists
**EfficientNetB0** balances network **depth**, **width**, and **resolution** together using **compound scaling**, built from depthwise-separable inverted residual blocks (`MBConv`) and Squeeze-and-Excitation channel attention.

### Exact Verified Contract
- Supplied as `classifier_efficientnetb0_v1.keras` (`44.318 MB`, saved in Keras `3.13.2`).
- Top-level Keras layer stack: `input_image` $\rightarrow$ `grayscale_to_rgb` (`Conv2D`) $\rightarrow$ `efficientnetb0` $\rightarrow$ `gap` (`1280-d`) $\rightarrow$ `dropout` $\rightarrow$ `predictions`.
- **Crucial preprocessing isolation:** Because `grayscale_to_rgb` and internal `Rescaling(1/255)` layers reside *inside* the Keras graph, `EfficientNetAdapter` must receive `(B, 227, 227, 1)` `float32` grayscale values in **`[0.0, 255.0]`**. Passing `[0, 1]` floats drops accuracy to near-random (`~25%`).
- **Pre-softmax Logit Extraction & Embeddings:** Because `predictions` applies `softmax`, `EfficientNetAdapter` builds an internal probe extracting the `1,280`-d `gap` embedding and computing exact pre-softmax logits $z = W_{\text{predictions}} \cdot \text{gap}(x) + b_{\text{predictions}}$ so validation-fitted temperature scaling applies cleanly without distortion.
- Grad-CAM target layer: `top_activation` (inside the `efficientnetb0` sub-model).

### Strengths & Limitations
- **Strengths:** Distinct inductive bias and preprocessing path from `ResNet18`, making dual-classifier disagreement (`JSD`) informative; preserves native `227x227` patch dimensions when uploaded at dataset size.
- **Limitations:** Vulnerable to the same `RRT-30R` cross-film appearance shift (`lack_of_penetration -> crack` confusion); requires strict `[0, 255]` scaling isolation from PyTorch.

---

## 4. Model 3 — U-Net with EfficientNetB0 Encoder (TensorFlow / Keras)

### Architecture & Encoder-Decoder Principle
While classifiers output one label per patch (`4` numbers), **U-Net** performs pixel-wise localization (`224x224` probabilities):
- **Encoder (`efficientnetb0_encoder`):** Downsamples spatial dimensions to extract multiscale weld structure.
- **Decoder + Skip Connections:** Upsamples back to `224x224` while concatenating matching high-resolution encoder maps via skip connections.
- **Output (`segmentation_output`):** `1x1` convolution with `sigmoid` activation producing per-pixel foreground probability $p_{i,j} \in [0, 1]$.

### Critical Scientific Role & Limitations
> **`segmentation_unet_v2.keras` (`98.068 MB`) was trained on weakly supervised Grad-CAM pseudo-masks**, NOT pixel-by-pixel outlines traced by certified radiographers.

Therefore, inside WeldSight-Q:
1. `no_defect` is **not** a separate segmentation channel (single foreground channel only).
2. U-Net is **never** treated as an independent classification vote or averaged with `ResNet18`/`EfficientNetB0`.
3. U-Net serves strictly as **supporting visual pseudo-mask evidence** (inspectable alongside Grad-CAM overlays with explicit disclosure), rather than a hard mandatory classification gate or physical millimeter measurement tool.

---

## 5. Framework Coexistence & Sequential Inference

Inside `backend/service.py`:
1. **`tensorflow` is imported before `torch`** to prevent Windows native DLL initialization errors.
2. **`sys.modules["pyarrow"] = None`** is set before Keras/pandas imports to avoid a `pyarrow 13.0.0` + `numpy 2.4.6` ABI collision.
3. **Sequential Execution:** `ResNet18` (PyTorch) $\rightarrow$ `EfficientNetB0` (Keras CPU) $\rightarrow$ `U-Net` (Keras CPU) run sequentially with explicit memory cleanup so consumer GPUs (`RTX 3050 4 GB` VRAM) and CPU fallbacks never collide.
