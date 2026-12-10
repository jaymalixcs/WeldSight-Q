# Core Computer Vision Explained From Zero

**Your Complete Beginner's Textbook for WeldSight-Q (All 39 Concepts)**

If you are a B.Tech CSE / AI-ML student or researcher with zero prior Computer Vision background, start here. Every concept used in WeldSight-Q — from how an X-ray pixel becomes a number to grouped cross-validation and selective screening — is explained in plain English from `01` to `39`, with:
- **Simple Definition**
- **Why It Exists**
- **How It Works** (with every math symbol defined)
- **Real-World Analogy**
- **Where It Appears in WeldSight-Q**
- **Important Limitation**

---

## PART A — How Computers "See" X-Rays (Concepts 01–11)

### 01. What Is Computer Vision?
- **Simple Definition:** Computer Vision is the branch of AI that teaches computers to extract structured, meaningful information from digital images.
- **Why It Exists:** Human eyes fatigue quickly when screening hundreds of noisy, low-contrast industrial images; automated algorithms can screen repetitive pixel patterns consistently and flag risky images for review.
- **How It Works:** A detector captures brightness numbers in a 2D grid; mathematical filters and neural networks convert those numbers into class probabilities, visual heatmaps, and reliability checks.
- **Real-World Analogy:** Teaching a junior engineer to measure shadow lengths and textures on X-ray film quantitatively rather than guessing by quick glance.
- **Where It Appears in WeldSight-Q:** Every uploaded weld patch moves through quality measurement, 3 neural models, reliability checks, and selective routing inside `backend/service.py`.
- **Important Limitation:** Computer vision learns statistical pixel correlations, not physical metallurgy or structural mechanics; it can fail silently when imaging conditions shift.

### 02. What Is a Digital Image?
- **Simple Definition:** To a computer, a digital image is a rectangular spreadsheet (2D matrix) of numbers.
- **Why It Exists:** Computers cannot store continuous physical X-ray waves; they sample brightness onto a discrete pixel grid.
- **How It Works:** In standard 8-bit grayscale (`uint8`), every cell $(i, j)$ at row $i$ and column $j$ holds an integer intensity $I(i, j) \in \{0, 1, \dots, 255\}$, where `0` is pure black and `255` is pure white. (16-bit medical/industrial detectors store $0\dots 65535$, which WeldSight-Q rescales cleanly to 8-bit grayscale.)
- **Real-World Analogy:** A paint-by-numbers grid where every tiny square contains a brightness number instead of a color name.
- **Where It Appears in WeldSight-Q:** `RIAWELC-RS` patches load via Pillow/NumPy into 2D `uint8` arrays of shape `(227, 227)` (`backend/preprocessing/pipelines.py`).
- **Important Limitation:** Detail smaller than a single pixel cell is permanently lost once sampled.

### 03. Pixels, Resolution, Grayscale, and RGB
- **Simple Definition:** A **pixel** is one cell of an image grid; **resolution** is `Width x Height` ($W \times H$); **grayscale** has `1` brightness channel per pixel, while **RGB** stores `3` color channels (`Red`, `Green`, `Blue`).
- **Why It Exists:** Standard cameras record color (`3` channels), whereas X-ray detectors record single-channel radiation absorption (`1` channel).
- **How It Works:** A `227x227` grayscale patch has shape `(227, 227, 1)` ($51,529$ numbers). An RGB image of the same size has shape `(227, 227, 3)` ($154,587$ numbers).
- **Real-World Analogy:** Grayscale is a single black-and-white pencil sketch; RGB is three stacked transparent sheets (`Red`, `Green`, `Blue`) overlaid to form color.
- **Where It Appears in WeldSight-Q:** `EfficientNetB0` and `U-Net` take `1`-channel grayscale directly; `ResNet18` was pretrained on ImageNet RGB photos, so WeldSight-Q replicates the grayscale plane 3 times (`[gray, gray, gray]`).
- **Important Limitation:** Replicating grayscale across 3 channels satisfies an RGB network's input shape without adding any new physical information.

### 04. What Is an X-Ray Radiographic Image?
- **Simple Definition:** An industrial photograph made by passing X-ray radiation through a welded metal joint onto film or a digital flat-panel detector.
- **Why It Exists:** Surface cameras cannot see inside solid steel; X-rays penetrate metal to reveal hidden internal flaws such as fractures (`crack`), unmelted weld roots (`lack_of_penetration`), or trapped gas bubbles (`porosity`).
- **How It Works:** Thick, solid metal absorbs more X-rays, whereas cavities, gas pores, or thin unfused seams allow more X-rays through, producing distinct local brightness shadows and edge profiles.
- **Real-World Analogy:** A hospital chest X-ray checking for bone fractures, applied to steel pipelines and pressure vessels.
- **Where It Appears in WeldSight-Q:** All `21,964` images in `RIAWELC-RS` are `227x227` grayscale radiographic weld patches cropped from full weld radiographs.
- **Important Limitation:** A hairline crack oriented sideways to the X-ray beam or obscured by weld bead thickness changes can cast very faint contrast.

### 05. Image Preprocessing
- **Simple Definition:** Deterministic pixel formatting (resizing, channel conversion, intensity scaling) applied *before* an image enters a neural network.
- **Why It Exists:** Every trained neural checkpoint expects exact spatial dimensions, channel count, and numeric scale matching its training pipeline.
- **How It Works:** Raw file bytes are validated -> decoded to canonical grayscale `grayscale_uint8` -> transformed separately for each model inside `backend/preprocessing/pipelines.py`.
- **Real-World Analogy:** Cutting and measuring ingredients separately for three different recipes before turning on the stove.
- **Where It Appears in WeldSight-Q:** **Critical discovery from our audit:** `ResNet18` expects `[0, 1]` ImageNet-standardized RGB, whereas `EfficientNetB0` and `U-Net` contain internal Keras scaling layers and require `[0.0, 255.0]` grayscale floats. Sending `[0, 1]` into `EfficientNetB0` collapses accuracy from `~97%` validation to `~25%` (random guessing).
- **Important Limitation:** Preprocessing mismatches fail silently — code runs without error while predictions turn into noise.

### 06. Image Resizing and Interpolation
- **Simple Definition:** Changing an image's pixel grid dimensions (e.g., `227x227` $\rightarrow$ `224x224`) using mathematical **interpolation**.
- **Why It Exists:** Standard PyTorch `ResNet18` and Keras `U-Net` expect `224x224` grids, whereas `RIAWELC-RS` patches are `227x227`.
- **How It Works:** Interpolation estimates new pixel values as weighted averages of neighboring pixels (`transforms.Resize((224, 224))` / bilinear or area resampling).
- **Real-World Analogy:** Re-tiling a mosaic onto a slightly smaller frame by smoothly blending adjacent tile shades.
- **Where It Appears in WeldSight-Q:** `ResNet18` and `U-Net` resize inputs to `224x224`, while `EfficientNetB0` accepts native `227x227` patches directly (`backend/preprocessing/pipelines.py`).
- **Important Limitation:** Aggressive downsampling on oversized images can erase thin 1-pixel hairline cracks — one reason WeldSight-Q enforces a patch-level scope rather than squeezing huge full radiographs into `224x224`.

### 07. Normalization
- **Simple Definition:** Rescaling raw pixel values onto the numeric range expected by a neural network's learned weights.
- **Why It Exists:** Unscaled pixel numbers (`0..255`) can destabilize weights unless the network expects them or normalizes them internally.
- **How It Works:** For `ResNet18`, each pixel $x \in [0, 255]$ is scaled to $[0, 1]$ and standardized per channel $c \in \{R, G, B\}$:
  $$x_{\text{norm}, c} = \frac{x / 255.0 - \mu_c}{\sigma_c}$$
  where $\mu = (0.485, 0.456, 0.406)$ is the ImageNet channel mean and $\sigma = (0.229, 0.224, 0.225)$ is the ImageNet channel standard deviation. For `EfficientNetB0` and `U-Net`, raw `float32` values in $[0.0, 255.0]$ pass directly into internal Keras preprocessing layers.
- **Real-World Analogy:** Converting Celsius and Fahrenheit readings onto a common thermometer scale before comparing temperatures.
- **Where It Appears in WeldSight-Q:** Enforced strictly per model in `backend/preprocessing/pipelines.py`.
- **Important Limitation:** Fixed normalization constants cannot automatically fix severe film overexposure or extreme brightness shift across different X-ray machines.

### 08. Contrast Enhancement (and Contrast Reduction)
- **Simple Definition:** Stretching pixel values apart around the image mean (higher contrast) or compressing them closer together (lower contrast).
- **Why It Exists:** Weld flaws often appear as faint brightness dips; low film contrast makes defects blend into background steel.
- **How It Works:** Contrast scaling around mean intensity $\bar{I}$ with contrast factor $\alpha$:
  $$I_{\text{new}}(i, j) = \text{clip}\big((I(i, j) - \bar{I}) \cdot \alpha + \bar{I},\; 0,\; 255\big)$$
  where $\alpha > 1$ boosts contrast, $\alpha < 1$ reduces contrast, and $\text{clip}(\cdot, 0, 255)$ keeps values inside valid 8-bit bounds.
- **Real-World Analogy:** Adjusting the contrast knob on a dim monitor so faint gray shadows become distinguishable.
- **Where It Appears in WeldSight-Q:** Measured via `contrast_std` and `p95 - p05` dynamic range in `ImageQualityAnalyzer`; probed at `0.90x` in Perturbation Stability and `0.5x`/`0.3x` in Experiment E5 robustness; and exposed as a **display-only** CSS slider in the frontend radiograph viewer (never altering AI inputs).
- **Important Limitation:** Boosting contrast amplifies background film grain/noise right alongside real defect edges.

### 09. Gaussian Blur
- **Simple Definition:** Softening sharp image details by replacing each pixel with a bell-curve (`Gaussian`) weighted average of its neighbors.
- **Why It Exists:** Models X-ray focal-spot unsharpness and detector motion blur.
- **How It Works:** A 2D bell-curve kernel of size $k \times k$ and spread $\sigma$ slides over the image; center pixels receive the highest weight and farther neighbors receive exponentially smaller weights.
- **Real-World Analogy:** Viewing a sharp X-ray through slightly frosted glass or an out-of-focus lens.
- **Where It Appears in WeldSight-Q:** Measured inversely via Laplacian variance in `ImageQualityAnalyzer`; applied mildly (`3x3, sigma=0.6`) in `PerturbationStabilityAnalyzer`; and tested harshly (`k=5`, `k=9`, plus directional motion blur) in Experiment E5 robustness.
- **Important Limitation:** Blur suppresses high-frequency edges — which removes the exact visual cue distinguishing `crack` lines from smooth steel.

### 10. Gaussian Noise
- **Simple Definition:** Random positive or negative bell-curve fluctuations added independently to every pixel.
- **Why It Exists:** Models quantum X-ray photon grain (low radiation dose) and electronic detector readout static.
- **How It Works:** Each pixel shifts by $I_{\text{noisy}}(i, j) = \text{clip}(I(i, j) + \epsilon_{i,j}, 0, 255)$ where $\epsilon_{i,j} \sim \mathcal{N}(0, \sigma^2)$ is zero-mean Gaussian noise with standard deviation $\sigma$.
- **Real-World Analogy:** Static "snow" speckles on an old television broadcast in weak signal areas.
- **Where It Appears in WeldSight-Q:** Estimated non-neurally via Immerkær's `3x3` high-pass MAD filter (`noise_sigma`) in `ImageQualityAnalyzer`; probed mildly (`sigma=4`) in Perturbation Stability; and stress-tested (`sigma=12, 25`) in Experiment E5.
- **Important Limitation:** Heavy pixel-level speckles can mimic tiny circular `porosity` pores if quality screening does not catch the elevated noise first.

### 11. Data Augmentation
- **Simple Definition:** Creating label-preserving variants (flips, mild rotations) of **training** images only to improve generalization.
- **Why It Exists:** Prevents a model from memorizing exact pixel coordinates of `15,663` training patches.
- **How It Works:** Random flips/rotations are applied dynamically during training (`WeldSight_RIAWELC_RS_Training_Kaggle.ipynb`), while validation and test splits remain completely untouched.
- **Real-World Analogy:** Studying blueprints right-side up and upside down so orientation changes during an exam do not confuse you.
- **Where It Appears in WeldSight-Q:** Used strictly inside training; **never** allowed to leak across source radiographs or splits.
- **Important Limitation:** Unrealistic distortions (e.g., extreme warping) can alter defect geometry and teach wrong class boundaries.

---

## PART B — How Neural Networks Read Images (Concepts 12–23)

### 12. Convolution Operation
- **Simple Definition:** Sliding a small grid of learned weights (**kernel**) across an image, multiplying overlapping numbers, and summing them up.
- **Why It Exists:** A defect can appear anywhere inside a weld patch; convolution applies the same local pattern detector everywhere (`translation equivariance`).
- **How It Works:** At position $(i, j)$, the output value is:
  $$S(i, j) = \sum_u \sum_v I(i+u,\, j+v)\, K(u, v) + b$$
  where $I$ is the input grid, $K$ is the kernel matrix, $(u, v)$ index the kernel offsets (e.g. `-1, 0, +1` for `3x3`), and $b$ is a learned bias scalar.
- **Real-World Analogy:** Sliding a small magnifying stencil across a blueprint to spot every "T" junction regardless of its coordinates.
- **Where It Appears in WeldSight-Q:** Forms the core computational layer of `ResNet18`, `EfficientNetB0`, and `U-Net`.
- **Important Limitation:** A single `3x3` convolution only sees a tiny `3x3` neighborhood; seeing wider weld context requires stacking many layers.

### 13. Kernels and Feature Maps
- **Simple Definition:** A **kernel** (filter) is a small matrix of weights; a **feature map** is the resulting 2D output grid showing *where* that kernel activated strongly.
- **Why It Exists:** One kernel cannot detect cracks, root lines, and pores simultaneously; each convolutional layer learns dozens or hundreds of specialized kernels.
- **How It Works:** Applying $C$ different kernels in parallel produces a 3D stack of $C$ feature maps of shape `(H', W', C)`.
- **Real-World Analogy:** A stack of transparent highlighter sheets over the X-ray: one sheet lights up vertical seams, another lights up round bubbles.
- **Where It Appears in WeldSight-Q:** `ResNet18`'s final `layer4` produces `512` feature maps of size `7x7`, and `EfficientNetB0`'s `top_activation` produces `1,280` spatial feature maps — both also tapped by `Grad-CAM` and embedding extraction.
- **Important Limitation:** Early-layer feature maps reflect simple raw edges; only deep layers encode semantic weld concepts.

### 14. Filters and Edge Detection
- **Simple Definition:** Fixed or learned mathematical filters that produce large values where pixel brightness jumps rapidly (**edges**) and near-zero on smooth flat metal.
- **Why It Exists:** Sharp brightness transitions mark crack boundaries, weld root lines, and pore walls.
- **How It Works:** A **Laplacian filter** approximates second derivatives (`[0, 1, 0; 1, -4, 1; 0, 1, 0]` or OpenCV `ksize=3`) comparing each center pixel against its neighbors. High variance across the image indicates crisp edges; near-zero variance indicates blur or uniform flat steel.
- **Real-World Analogy:** Running your fingertip across paper: flat pages feel smooth (`~0`), while sharp creases pop out immediately.
- **Where It Appears in WeldSight-Q:** `ImageQualityAnalyzer` uses `cv2.Laplacian` variance (`blur_laplacian_var`) as the first element of Quality Vector `Q`.
- **Important Limitation:** Random high-frequency noise spikes also trigger sharp neighbor differences, which is why `ImageQualityAnalyzer` measures `noise_sigma` separately.

### 15. CNN Architecture (Convolutional Neural Network)
- **Simple Definition:** A layered deep-learning pipeline chaining convolutions, non-linear activations, pooling/downsampling, and output heads to map raw pixels to predictions.
- **Why It Exists:** Hand-written `if/else` pixel rules fail on noisy real radiographs; CNNs learn hierarchical edge $\rightarrow$ texture $\rightarrow$ defect representations directly from labeled training images.
- **How It Works:** Early layers extract simple lines/gradients $\rightarrow$ middle layers combine curves and circular voids $\rightarrow$ deep layers recognize defect patterns (`crack`, `porosity`, `lack_of_penetration`) $\rightarrow$ final head outputs class logits or pixel masks.
- **Real-World Analogy:** A factory inspection line where Station 1 flags scratches, Station 2 groups scratches into shapes, and Station 3 classifies the defect type.
- **Where It Appears in WeldSight-Q:** All three core deep models (`ResNet18`, `EfficientNetB0`, `U-Net`) are CNNs.
- **Important Limitation:** Standard CNNs always output a prediction even on corrupted or unseen-film inputs unless wrapped in quality, domain-shift, and selective gating.

### 16. Pooling (Downsampling & Global Average Pooling)
- **Simple Definition:** Shrinking spatial feature maps either by summarizing small blocks (`MaxPool`) or by averaging each entire feature map down to 1 number (`Global Average Pooling / GAP`).
- **Why It Exists:** Reduces computation, makes classifiers slightly invariant to small `1–2 px` shifts, and converts 2D spatial grids `(H, W, C)` into a compact `C`-dimensional feature vector (`embedding`).
- **How It Works:** For channel $c$ with spatial grid $A_c \in \mathbb{R}^{H \times W}$:
  $$\text{GAP}(A_c) = \frac{1}{H \cdot W} \sum_{i=1}^{H} \sum_{j=1}^{W} A_{c,i,j}$$
- **Real-World Analogy:** Summarizing every chapter of a 200-page report into a single 1-number score per topic.
- **Where It Appears in WeldSight-Q:** `ResNet18` outputs a `512`-d vector after `avgpool`, and `EfficientNetB0` outputs a `1,280`-d vector at `gap` — used both for classification heads and for **patch-level domain-shift distance measurement**!
- **Important Limitation:** `GAP` discards *where* inside the patch a feature occurred (which is why `U-Net` uses skip connections and `Grad-CAM` hooks pre-pooling maps).

### 17. Activation Functions (`ReLU`, `Swish/SiLU`, `Sigmoid`)
- **Simple Definition:** Non-linear functions applied to neuron outputs so a network can learn curved, complex boundaries instead of collapsing into plain linear algebra.
- **Why It Exists:** Stacking linear matrix multiplications without non-linearity mathematically collapses into a single linear equation that cannot separate complex weld textures.
- **How It Works:**
  - **$\text{ReLU}(x) = \max(0, x)$** (`ResNet18`, `Grad-CAM`): passes positive activations unchanged and zeroes negatives.
  - **$\text{Swish/SiLU}(x) = x \cdot \sigma(x)$** (`EfficientNetB0`): smooth self-gated cousin of ReLU.
  - **$\sigma(x) = \frac{1}{1 + e^{-x}}$** (`U-Net` final layer): squashes any real number cleanly into probability $(0, 1)$.
- **Real-World Analogy:** A one-way check valve (`ReLU`) letting positive evidence pass forward while blocking negative noise.
- **Where It Appears in WeldSight-Q:** Active inside every hidden block, inside `Grad-CAM` (`ReLU` keeps only positive class evidence), and at `U-Net`'s pixel output (`Sigmoid`).
- **Important Limitation:** Unbounded positive activations let logits grow arbitrarily large before softmax, driving raw model overconfidence.

### 18. Fully Connected (`Linear` / `Dense`) Layers
- **Simple Definition:** The final classification matrix multiplication connecting every pooled global feature number directly to each class score (**logit**).
- **Why It Exists:** Weighs combined evidence across all `512` (`ResNet18`) or `1,280` (`EfficientNetB0`) feature detectors to score each of the 4 weld categories.
- **How It Works:**
  $$z = W \cdot h + b$$
  where $h \in \mathbb{R}^d$ is the pooled feature vector (`embedding`), $W \in \mathbb{R}^{4 \times d}$ is the learned weight matrix, $b \in \mathbb{R}^4$ is the bias vector, and $z = [z_0, z_1, z_2, z_3]$ are the 4 raw **logits**.
- **Real-World Analogy:** A panel combining weighted evidence from 512 specialized detectives into 4 verdict scores.
- **Where It Appears in WeldSight-Q:** `model.fc` (`512 -> 4`) in `ResNet18`, and `predictions` (`1280 -> 4`) in `EfficientNetB0`. `EfficientNetAdapter` extracts pre-softmax logits $z = W \cdot \text{gap}(x) + b$ cleanly so temperature scaling works accurately.
- **Important Limitation:** Dense layers have no spatial map of *where* a flaw sits once `GAP` collapses height and width.

### 19. Softmax and Class Probabilities
- **Simple Definition:** The mathematical function converting 4 unconstrained raw logits $z = [z_0, z_1, z_2, z_3]$ into 4 positive probabilities summing to `1.0` (`100%`).
- **Why It Exists:** Raw logits can be negative or arbitrarily large (e.g., `[+8.4, +2.1, -4.0, +0.2]`); probabilities let us compare models and measure uncertainty on a `[0, 1]` scale.
- **How It Works:** With temperature $T > 0$ ($T=1$ for raw uncalibrated softmax):
  $$p_k = \frac{\exp(z_k / T)}{\sum_{j=0}^{3} \exp(z_j / T)}$$
  where $\exp(\cdot) = e^{(\cdot)}$ forces positivity and the denominator guarantees $\sum_{k=0}^{3} p_k = 1$.
- **Real-World Analogy:** Turning judges' raw point totals into percentage vote shares that add up to `100%`.
- **Where It Appears in WeldSight-Q:** Produces 4-class distributions over canonical order `["crack", "lack_of_penetration", "no_defect", "porosity"]`.
- **Important Limitation:** Because $\exp(\cdot)$ grows exponentially, even modest logit gaps make uncalibrated softmax claim `99%` confidence on errors!

### 20. Transfer Learning
- **Simple Definition:** Starting with weights pretrained on a massive general image dataset (`ImageNet`, ~1.2M photos) and fine-tuning them on weld radiographs (`RIAWELC-RS`).
- **Why It Exists:** `15,663` weld patches are far too small to train deep CNNs reliably from random initialization without heavy overfitting.
- **How It Works:** Early layers already know edges, corners, gradients, and textures; fine-tuning adapts the final head and upper layers to industrial weld categories.
- **Real-World Analogy:** Hiring an experienced photographer to learn industrial X-ray standards rather than training someone who has never held a camera.
- **Where It Appears in WeldSight-Q:** Used by `ResNet18` (`WeldSight_RIAWELC_RS_Training_Kaggle.ipynb`), `EfficientNetB0`, and the `EfficientNetB0` encoder inside `U-Net`.
- **Important Limitation:** `ImageNet` contains RGB daylight objects (`dogs, cars, boats`), whereas weld radiographs are single-channel X-ray density projections — making post-hoc calibration and unseen-film evaluation mandatory.

### 21. ResNet and Residual Skip Connections (Model 1)
- **Simple Definition:** A CNN architecture adding "shortcut highways" (**residual connections**) around convolutional blocks: $y = F(x) + x$.
- **Why It Exists:** Very deep plain CNNs suffer vanishing gradients during training; skip connections allow gradients and identity information to flow cleanly across 18+ layers.
- **How It Works:** Each `BasicBlock` computes a small residual correction $F(x)$ and adds the untouched input tensor $x$ back at the output.
- **Real-World Analogy:** Editing a technical draft with "Track Changes" — writing small adjustments $F(x)$ on top of the original page $x$ instead of rewriting from scratch.
- **Where It Appears in WeldSight-Q:** **Model 1 (`models/resnet18/best_resnet18.pth`, PyTorch)** — independent Classifier 1.
- **Important Limitation:** Overconfident without temperature scaling, and struggles when unseen weld seams look structurally different (e.g., `lack_of_penetration` on `RRT-30R`).

### 22. EfficientNet and Compound Scaling (Model 2)
- **Simple Definition:** A compact CNN architecture (`EfficientNetB0`) that scales network **depth** (layers), **width** (channels), and **input resolution** together in balanced ratios.
- **Why It Exists:** Achieves strong visual accuracy (`44.318 MB` checkpoint) using depthwise-separable inverted residual blocks (`MBConv`) and channel attention (`Squeeze-and-Excitation`).
- **How It Works:** Dynamically reweights feature channels based on global context inside each block while keeping native `227x227` grayscale resolution.
- **Real-World Analogy:** Upgrading an engine by scaling displacement, airflow, and fuel delivery in balanced harmony instead of making just one part oversized.
- **Where It Appears in WeldSight-Q:** **Model 2 (`classifier_efficientnetb0_v1.keras`, TF/Keras)** — independent Classifier 2 with genuinely different architecture and preprocessing from `ResNet18`.
- **Important Limitation:** Contains internal scaling layers requiring `[0.0, 255.0]` grayscale inputs; still drops sharply on unseen source radiograph `RRT-30R`.

### 23. Image Classification
- **Simple Definition:** Assigning **one overall category label** (plus probabilities across all candidate categories) to an entire `227x227` radiographic patch.
- **Why It Exists:** Rapidly triages whether a cropped weld region shows `crack`, `lack_of_penetration`, `no_defect`, or `porosity`.
- **How It Works:** Maps input image tensor $\rightarrow$ 4 calibrated class probabilities summing to `1.0`.
- **Real-World Analogy:** Sorting X-ray film cards into 4 labeled inspection trays.
- **Where It Appears in WeldSight-Q:** Executed independently by both `ResNet18` and `EfficientNetB0` (never averaged blindly without disagreement checks).
- **Important Limitation:** Classification tells you *what* class dominates the patch, not *where* inside the patch the defect lies.

---

## PART C — Localization, Pseudo-Masks, Reliability & Research Science (Concepts 24–39)

### 24. Encoder-Decoder Architecture
- **Simple Definition:** A two-stage symmetric neural architecture that compresses an image down to understand *what* pattern exists (**Encoder**), then expands back up to draw *where* it sits (**Decoder**).
- **Why It Exists:** Classifiers shrink `224x224` down to `1x1` pooled vectors; drawing a `224x224` pixel heatmap requires an expanding decoder path.
- **How It Works:** The encoder extracts compact semantic features (`224 -> 112 -> 56 -> 28 -> 14 -> 7`), and the decoder upsamples step-by-step back to `224x224`.
- **Real-World Analogy:** Reading a map to summarize its key landmarks (**Encoder**), then sketching a highlighted locator overlay (**Decoder**).
- **Where It Appears in WeldSight-Q:** Backbone structure of **Model 3 (`segmentation_unet_v2.keras`)**, combining an `EfficientNetB0` encoder with a U-Net decoder.
- **Important Limitation:** Compressing spatial grids into a narrow `7x7` bottleneck loses fine pixel edges unless rescued by skip connections.

### 25. U-Net and Skip Connections (Model 3)
- **Simple Definition:** An encoder-decoder CNN that bridges matching resolution stages with **skip connections**, copying sharp early spatial maps straight into the decoder.
- **Why It Exists:** Originally built for biomedical/radiographic imaging so segmented boundaries stay sharp instead of blurry.
- **How It Works:** At each decoder upsampling block, decoder features are concatenated directly with saved encoder feature maps of the exact same `H x W` size before convolving further; a final `1x1` conv + `sigmoid` outputs pixel probabilities $p_{i,j} \in [0, 1]$.
- **Real-World Analogy:** Tracing a blueprint with semi-transparent tracing paper laid over the original drawing so lines stay crisp.
- **Where It Appears in WeldSight-Q:** **Model 3 (`segmentation_unet_v2.keras`, TF/Keras)** generating a `(224, 224)` foreground defect probability map.
- **Important Limitation:** Output quality depends completely on what masks it was trained against — in `RIAWELC-RS`, those masks are weak pseudo-masks, not expert tracings!

### 26. Semantic Segmentation
- **Simple Definition:** Predicting a probability or label for **every single pixel** in an image rather than one label for the whole patch.
- **Why It Exists:** Gives an inspector visual localization cues ("look in this upper-left region of the patch") rather than just a text tag.
- **How It Works:** Produces a `224x224` grid of $50,176$ per-pixel foreground probabilities $p_{i,j} \in [0, 1]$.
- **Real-World Analogy:** Using a highlighter pen directly over suspicious zones of a printed X-ray film.
- **Where It Appears in WeldSight-Q:** Computed by `UNetSegmentationAdapter` as supporting visual evidence and foreground summary statistics (`foreground_area_fraction`, `peak_probability`, `connected_components`).
- **Important Limitation:** `segmentation_unet_v2.keras` outputs 1 binary foreground channel (`defect vs. background`), so it cannot tell `crack` apart from `porosity` and must NEVER be treated as a 3rd classifier vote.

### 27. Masks and Overlays
- **Simple Definition:** A **mask** is a binary (`0`/`1`) highlight map marking pixels above a cutoff (e.g., $p_{i,j} \ge 0.5$); an **overlay** alpha-blends the colored mask or heatmap over the original grayscale X-ray.
- **Why It Exists:** A raw binary mask hides the surrounding metal seam; an overlay lets an inspector inspect suspicious highlights directly in anatomical context.
- **How It Works:**
  $$I_{\text{overlay}} = (1 - \alpha) \cdot I_{\text{gray}} + \alpha \cdot I_{\text{color}}$$
  where $\alpha \in [0, 1]$ controls transparency opacity.
- **Real-World Analogy:** Placing a translucent red highlighted sheet over a black-and-white X-ray on a lightbox.
- **Where It Appears in WeldSight-Q:** Saved as `unet_mask.png` and `unet_overlay.png`, and interactively controllable in the frontend Radiograph Viewer with `0–100%` opacity and Synchronized Compare mode.
- **Important Limitation:** Hard thresholding at `0.5` hides borderline `0.45` probabilities, so inspecting the continuous overlay alongside the untouched original is essential.

### 28. Weakly Supervised Pseudo-Masks
- **Simple Definition:** Training segmentation masks generated automatically from a classifier's attention maps (like `Grad-CAM`) rather than drawn pixel-by-pixel by human experts.
- **Why It Exists:** Hand-tracing exact crack boundaries across `21,964` X-rays is prohibitively expensive, so `RIAWELC-RS` trained `segmentation_unet_v2.keras` using Grad-CAM pseudo-masks.
- **How It Works:** A classifier trained only on image-level labels (`crack`, `porosity`, etc.) produces rough spatial saliency blobs; thresholding those blobs creates synthetic training targets for `U-Net`.
- **Real-World Analogy:** Asking a student to circle where a teacher pointed with a laser pointer, then calling those rough circles "ground truth."
- **Where It Appears in WeldSight-Q:** Explicitly disclosed in UI labels (`"weakly supervised pseudo-mask, not expert truth"`), configs, and reports. Crucially, our ablation study tests whether using U-Net as a hard automated decision gate helps or hurts — showing U-Net should serve strictly as **supporting visual evidence** rather than a mandatory hard classification gate!
- **Important Limitation:** Reporting Dice or IoU against Grad-CAM pseudo-masks does **not** prove clinically/industrially accurate crack boundaries, and physical millimeter measurements cannot be derived from pseudo-masks.

### 29. Grad-CAM (Gradient-weighted Class Activation Mapping)
- **Simple Definition:** An explainability technique using neural gradients to highlight which coarse regions in the final convolutional layer pushed a classifier's score *up* for its predicted class.
- **Why It Exists:** Helps engineers audit *why* a classifier predicted `crack` (e.g., checking whether it looked at the weld seam vs. an irrelevant border shadow).
- **How It Works:** Computes spatial gradient weights $\alpha_k^c$ for class score $y^c$ over final feature maps $A_k \in \mathbb{R}^{H' \times W'}$ (size `7x7`):
  $$\alpha_k^c = \frac{1}{H' W'} \sum_{i=1}^{H'} \sum_{j=1}^{W'} \frac{\partial y^c}{\partial A_{k,i,j}}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_k \alpha_k^c A_k\right)$$
  where $\frac{\partial y^c}{\partial A_{k,i,j}}$ measures how strongly feature pixel $(i,j)$ in channel $k$ increases class $c$'s score, and $\text{ReLU}$ keeps only positive evidence.
- **Real-World Analogy:** Asking an inspector: *"Shine a thermal spotlight on the region of this film that convinced you it's a crack."*
- **Where It Appears in WeldSight-Q:** Computed independently for `ResNet18` (`layer4`) and `EfficientNetB0` (`top_activation`) in `backend/explainability/gradcam.py`.
- **Important Limitation:** Coarse `7x7` upsampled blobs show **classifier attention, not ground-truth defect boundaries**.

### 30. Classical Image-Quality Assessment (`Q` Vector)
- **Simple Definition:** Non-neural computer-vision measurements quantifying blur, contrast, noise, brightness, clipping, and resolution directly from pixel statistics.
- **Why It Exists:** CNNs give confident wrong answers on severely blurred, underexposed, or grainy radiographs; measuring `Q` catches bad inputs upfront without adding a 4th neural model.
- **How It Works:** `ImageQualityAnalyzer` (`backend/quality/analyzer.py`) uses OpenCV/NumPy to compute:
  $$Q = [\text{blur\_laplacian\_var},\; \text{contrast\_std},\; \text{noise\_sigma},\; \text{brightness\_mean},\; \text{min\_resolution}]$$
  plus dark/bright clipping fractions (`<=5` or `>=250`), checking them against thresholds derived solely from `RIAWELC-RS` validation data (`Good`, `Acceptable`, `Uncertain`, `Poor`).
- **Real-World Analogy:** Checking camera focus, exposure meter, and film grain before letting a radiologist read an X-ray.
- **Where It Appears in WeldSight-Q:** Gate 1 of QGSE (`backend/quality/analyzer.py`); catches severe synthetic noise (`sigma=25`) in robustness testing before unsafe predictions escape.
- **Important Limitation:** Clean `no_defect` steel patches naturally have smoother texture (lower Laplacian variance) than jagged cracks — which is why thresholds must be calibrated on validation data rather than guessed blindly.

### 31. Model Confidence, Temperature Calibration & Ensemble Calibration Caveat
- **Simple Definition:** **Confidence** is a model's top predicted probability ($\max_k p_k$); **calibration** adjusts probabilities so that across predictions claiming `80%` confidence, the model is actually right `~80%` of the time.
- **Why It Exists:** Cross-entropy training pushes raw logits large, making CNNs overconfident (`99%` certainty on mistakes).
- **How It Works:** **Temperature Scaling** divides raw logits $z$ by a single positive scalar $T > 0$ fitted **strictly on validation data** by minimizing Negative Log-Likelihood (NLL):
  $$p_{\text{cal}, k} = \frac{\exp(z_k / T)}{\sum_j \exp(z_j / T)}$$
  Because $T > 0$ scales all classes uniformly, `argmax` (top-1 accuracy) stays identical while probability calibration improves. Metrics tracked:
  - **ECE (Expected Calibration Error):** $\sum_{b=1}^{B} \frac{|B_b|}{N} |\text{acc}(B_b) - \text{conf}(B_b)|$ across $B=15$ confidence bins (`0` = ideal).
  - **Brier Score:** $\frac{1}{N} \sum_{n=1}^{N} \sum_{k=1}^{4} (p_{n,k} - y_{n,k})^2$ (proper scoring rule measuring probability squared error).
  - **NLL (Negative Log-Likelihood):** $-\frac{1}{N} \sum_{n=1}^{N} \ln(p_{n, y_n})$ (heavily penalizes confident errors).
- **Real-World Analogy:** Re-scaling a weather forecaster whose "95% chance of rain" actually rains only 70% of the time until their percentages match reality.
- **Where It Appears in WeldSight-Q:** `CalibrationManager` (`backend/calibration/manager.py`). **Important Ensemble Calibration Caveat:** Averaging two individually calibrated models ($\frac{1}{2}(P_{\text{RN}} + P_{\text{EFF}})$) often makes the *mean ensemble* slightly **under-confident** (or shifts its calibration curve) because averaging smooths sharp peaks! Therefore, WeldSight-Q evaluates both individual calibration *and* optional post-ensemble calibration cleanly on validation/OOF folds.
- **Important Limitation:** Single-scalar temperature scaling cannot fix rank-order mistakes or severe cross-film domain shift (such as `RRT-30R`).

### 32. Jensen-Shannon Divergence (`JSD`) & Dual-Model Disagreement
- **Simple Definition:** A smooth, symmetric distance between `0.0` and `1.0` measuring how differently two probability distributions (`ResNet18` vs `EfficientNetB0`) distribute belief across the 4 classes.
- **Why It Exists:** When two distinct neural architectures disagree (`ResNet18` says `crack`, `EfficientNetB0` says `lack_of_penetration`), that conflict is a strong warning signal of ambiguity.
- **How It Works:** Given two calibrated probability vectors $P$ and $Q$ and their midpoint mixture $M = \frac{1}{2}(P + Q)$, using base-2 logarithms ($\log_2$):
  $$\text{JSD}(P \parallel Q) = \frac{1}{2}\sum_{k=0}^{3} P_k \log_2\!\left(\frac{P_k}{M_k}\right) + \frac{1}{2}\sum_{k=0}^{3} Q_k \log_2\!\left(\frac{Q_k}{M_k}\right) \in [0.0, 1.0]$$
  - `0.0` means identical distributions; `1.0` means maximally conflicting certainty.
  - Paired with **Probability Margin** ($\max_1(M) - \max_2(M)$) and **Mean Predictive Entropy** ($-\sum_k p_k \ln p_k$).
- **Real-World Analogy:** Measuring how far apart two independent doctors' diagnostic probability scorecards are before signing off a report.
- **Where It Appears in WeldSight-Q:** `ModelDisagreementAnalyzer` (`backend/decision_engine/disagreement.py`). On `RIAWELC-RS` test data, error rates roughly double when the two models disagree vs. when they agree.
- **Important Limitation:** If both models share the exact same blind spot with high confidence (symmetric overconfident error), `JSD` alone will still be near `0.0` — which is why we pair it with stability and domain-shift checks.

### 33. Prediction Stability (Perturbation Consistency vs. Image Quality `Q`)
- **Simple Definition:** Testing whether the classifiers' predicted class and probability distribution stay steady when the uploaded patch receives **4 mild, physically plausible perturbations**.
- **Why It Exists:** **Quality `Q` and Stability are completely different!** A crystal-clear, high-contrast radiograph (`Q = Good`) can still sit right on a fragile neural knife-edge where a tiny `+12` gray-level brightness shift flips `crack` into `no_defect`.
- **How It Works:** `PerturbationStabilityAnalyzer` (`backend/decision_engine/stability.py`) applies 4 mild transformations (`contrast_mild 0.90x`, `noise_mild sigma=4`, `blur_mild 3x3 sigma=0.6`, `brightness_mild +12`), runs both calibrated classifiers on each, and measures:
  - **`label_flip_rate`**: fraction of perturbations that change the consensus top-1 class.
  - **`mean_jsd_from_original`**: average probability shift from the unperturbed prediction.
  - **`per-class probability deltas`**: how much each class probability swings across perturbations.
- **Real-World Analogy:** Gently tapping a model bridge with your finger: a solid structure barely trembles (`stable`), while a house of cards wobbles or collapses (`unstable`).
- **Where It Appears in WeldSight-Q:** `backend/decision_engine/stability.py` and QGSE's Stability Gate.
- **Important Limitation:** Probing 4 extra perturbations adds modest inference latency (~30–60 ms locally) and cannot detect errors that remain stubbornly stable across small local tweaks.

### 34. Domain Shift (Cross-Radiograph Appearance Shift & Patch Embedding Distance)
- **Simple Definition:** **Domain shift** occurs when incoming test images differ statistically (in film contrast, background grain, weld geometry, or detector calibration) from the training distribution.
- **Why It Exists:** In `RIAWELC-RS`, validation accuracy exceeds `97%`, yet test accuracy drops on specific unseen source films (dramatically on `RRT-30R`) because each physical radiograph has unique exposure and seam geometry.
- **How It Works:** Before the final linear classification head, `ResNet18` (`avgpool`, `512-d`) and `EfficientNetB0` (`gap`, `1,280-d`) produce internal feature vectors (**embeddings**). By comparing a new patch's embedding $e_{\text{new}}$ against training-only reference class centroids/covariances (Euclidean / Mahalanobis / cosine distance fitted **strictly on training embeddings**, with thresholds selected on validation/grouped OOF folds only), WeldSight-Q computes a **patch-level domain-shift risk score**.
- **Real-World Analogy:** Noticing that a patient's scan came from a different X-ray machine whose grey tones look unfamiliar compared to every training example in the textbook.
- **Where It Appears in WeldSight-Q:** `DomainShiftAnalyzer` (`backend/decision_engine/domain_shift.py`) and Experiment E2/E7 (`RRT-30R` shift analysis).
- **Important Limitation:** Embedding distance is a **patch-level statistical anomaly/shift indicator** — it flags unusual feature distance without knowing the physical radiograph ID or proving a specific root cause.

### 35. Patch-Level vs. Full-Radiograph Inspection Scope
- **Simple Definition:** WeldSight-Q v1 inspects **cropped weld patches** (`227x227`-scale regions matching `RIAWELC-RS`), **not** uncropped multi-thousand-pixel full weld radiographs.
- **Why It Exists:** `RIAWELC-RS` consists exclusively of `227x227` patches without whole-weld context or physical Image Quality Indicators (`IQI` wire penetrameters).
- **How It Works:** Uploading a `3000x1000` full weld film and squashing it down to `224x224` would obliterate millimeter-wide cracks into single sub-pixels! Therefore, WeldSight-Q enforces patch-level dimension guards and warns users explicitly in both the API and UI.
- **Real-World Analogy:** Using a microscope slide classifier (`227x227` crop) vs. trying to scan an entire panoramic X-ray sheet shrunk onto a postage stamp.
- **Where It Appears in WeldSight-Q:** Enforced in `backend/preprocessing/pipelines.py`, `README.md`, and the UI's Patch-Level Domain Banner.
- **Important Limitation:** Supporting full-strip radiographs in production requires validated sliding-window tiling + full-film calibration, which remains future work.

### 36. Two-Stage Defect Screening (`P(defect)`) & Candidate Class Sets
- **Simple Definition:** Separating the safety-critical question *"Is ANY defect present?"* (**Stage A**) from the harder fine-grained question *"Which exact defect subtype is it?"* (**Stage B**), and reporting a **candidate class set** (e.g., `Crack / Lack of Penetration`) when two defect subtypes overlap.
- **Why It Exists:** On `RIAWELC-RS`, almost all errors are **subtype confusions** between `crack` and `lack_of_penetration` (`379`+ errors), whereas distinguishing *defect* vs. *clean `no_defect`* is far more reliable! Escalating a `crack`/`lack_of_penetration` ambiguity as `POTENTIAL_DEFECT` or `HUMAN_REVIEW` with candidate subtypes prevents falsely clearing a real flaw as `no_defect`.
- **How It Works:**
  - **Stage A (Defect Presence):**
    $$P(\text{defect}) = P(\text{crack}) + P(\text{lack\_of\_penetration}) + P(\text{porosity}) = 1 - P(\text{no\_defect})$$
  - **Stage B (Subtype & Candidate Set):** Evaluates top predicted defect subtype and, when the gap between top-1 and top-2 defect probabilities is narrow, surfaces a multi-label **Candidate Class Set** (e.g., `["crack", "lack_of_penetration"]`).
- **Real-World Analogy:** An emergency triage nurse first confirming *"This patient definitely needs an X-ray specialist"* (Stage A) and noting *"Possible fracture or hairline fissure"* (Stage B Candidate Set) rather than falsely sending them home as healthy.
- **Where It Appears in WeldSight-Q:** Returned in `qgse_decision`, displayed in the UI's Two-Stage Screening Card & Candidate Class Chips, and evaluated in Experiment E9.
- **Important Limitation:** Does not eliminate subtype confusion itself — rather, it stops subtype ambiguity from causing dangerous `no_defect` false-clear decisions.

### 37. Grouped Cross-Validation & Cluster Bootstrap Confidence Intervals
- **Simple Definition:** Evaluating and computing uncertainty intervals (**confidence intervals / CIs**) by resampling **source radiographs (clusters)** rather than individual cropped patches.
- **Why It Exists:** Multiple `227x227` patches cropped from the same weld film share grain, exposure, and weld geometry — they are **correlated**, not independent coins! Standard patch-level bootstrap pretends all `2,729` test patches are independent, producing deceptively narrow CIs (e.g., `~±1.5%`) when true cross-film uncertainty across only `6` test radiographs spans tens of percentage points!
- **How It Works:**
  - **Track A (Official Fixed Split):** Preserves the exact `15 / 8 / 6` train/val/test film split of `RIAWELC-RS`.
  - **Track B (Grouped CV & Cluster Bootstrap):** Groups all `21,964` patches across all `29` source radiographs (`StratifiedGroupKFold` / Leave-One-Radiograph-Out `LORO`), and runs **cluster bootstrap** by sampling $G$ source radiographs *with replacement* (`1,000`–`2,000` resamples) to report honest 95% CIs reflecting film-to-film variance.
- **Real-World Analogy:** If you test a math tutor on 100 questions written by only 6 students, your real sample size of students is **6**, not 100 — resampling students tells you how much scores swing on a brand-new student!
- **Where It Appears in WeldSight-Q:** `experiments/cv/run_grouped_cv.py` and the Research Analytics view (`Track A` vs `Track B` + Cluster Bootstrap CIs).
- **Important Limitation:** With only `6` test radiographs (or `29` total films), true cross-film confidence intervals remain naturally wide — honesty about that variance is a strength, not a flaw.

### 38. Selective Prediction, Matched-Coverage Evaluation & 4-State Gate Matrix
- **Simple Definition:** Comparing different uncertainty/quality policies fairly at **identical automatic coverage levels** (e.g. `50%`, `60%`, `70%`, `80%`, `90%`), while tracking both **Accepted Error Rate (Risk)** and **False-Clear Rate** (missed defects cleared as `no_defect`), and reporting every reliability check with an explicit **4-state status** (`PASSED`, `FAILED`, `NOT EVALUATED`, `UNAVAILABLE`).
- **Why It Exists:** Comparing Policy A at `95%` coverage against Policy B at `75%` coverage is apples-to-oranges! **Matched-Coverage Evaluation** fixes coverage (fraction of inspections auto-accepted without human review) so we see which selector actually ranks errors better. Meanwhile, replacing boolean `true/false` flags with 4-state enums (`PASSED`, `FAILED`, `NOT EVALUATED`, `UNAVAILABLE`) ensures a disabled or missing check (like U-Net toggled off) is **never** falsely displayed as `PASSED`.
- **How It Works:** Sort predictions by each selector's risk score, retain the safest top-$c\%$ (**Coverage** $c \in \{0.5, 0.6, 0.7, 0.8, 0.9\}$), and measure **Accepted Accuracy**, **Accepted Risk ($1 - \text{Acc}$)**, and **False-Clear Rate** (`true defect` mistakenly accepted as `no_defect`).
- **Real-World Analogy:** Testing two airport scanners fairly by forcing *both* to pass exactly `80%` of bags automatically and counting how many forbidden items slipped through each one.
- **Where It Appears in WeldSight-Q:** `SelectiveDecisionEngine` (`backend/decision_engine/qgse.py`), 4-State Gate Matrix UI, and Experiment E8 Matched-Coverage benchmarks.
- **Important Limitation:** Lowering coverage reduces accepted errors at the direct operational cost of sending more radiographs to human inspectors.

### 39. Human Review & Auditability (Human-in-the-Loop Safety)
- **Simple Definition:** Ensuring every automated or escalated verdict preserves a complete, immutable evidence trail (`AI prediction` + `plain-English decision_explanation` + `human reviewer decision/notes/timestamp`) and explicitly disclaims industrial code certification.
- **Why It Exists:** Safety-critical screening requires knowing *why* an AI system flagged or accepted a patch, keeping human NDT authority intact, and never overwriting original AI evidence when a human overrides a verdict.
- **How It Works:** When any gate fails, QGSE emits `HUMAN REVIEW REQUIRED` (`HUMAN_REVIEW`) plus a plain-English `decision_explanation` (`"Human review required because..."`). Inspectors submit `reviewer_name`, `reviewer_decision`, and `reviewer_notes` via `PATCH /api/inspection/{id}/review`, stored alongside `reviewed_at_utc` in SQLite without mutating the original AI probabilities or verdict.
- **Real-World Analogy:** A medical radiology PACS record where the AI triage note, image measurements, and attending physician's signed diagnosis are all preserved permanently side-by-side.
- **Where It Appears in WeldSight-Q:** `backend/database/repository.py`, `PATCH /api/inspection/{id}/review`, Detailed Radiograph Workstation Review Form, and JSON/Markdown/HTML exports.
- **Important Limitation:** WeldSight-Q is strictly a **research and screening prototype** — never certified pass/fail acceptance under ASME, ISO 17636-2, or AWS standards.

---

## PART D — Quick Self-Check Questions

1. **Why do ResNet18 and EfficientNetB0 use different pixel scales (`[0, 1]` vs `[0, 255]`)?**
   - `ResNet18` applies external ImageNet mean/std normalization on `[0, 1]` RGB tensors, whereas `classifier_efficientnetb0_v1.keras` embeds internal rescaling layers expecting `[0.0, 255.0]` grayscale floats.
2. **How is Prediction Stability different from Image Quality (`Q`)?**
   - `Q` measures inherent properties of the uploaded image (blur, noise, contrast, exposure); Prediction Stability measures whether the *neural decision* flips under mild perturbations.
3. **Why is U-Net not used as a hard classification gate or 3rd vote?**
   - It outputs 1 foreground channel trained on weak Grad-CAM pseudo-masks (not expert pixel boundaries), cannot classify subtypes, and ablation tests verify its best role is supporting visual evidence rather than hard gating.
4. **Why are Cluster Bootstrap CIs much wider than Patch-Level CIs on RIAWELC-RS?**
   - Because `2,729` test patches come from only `6` source radiographs; patches from the same film are correlated, so resampling source films honestly reflects film-to-film shift (e.g., `RRT-30R`).
5. **What does Two-Stage Screening (`P(defect)`) solve?**
   - It separates defect presence (`1 - P(no_defect)`) from `crack` vs. `lack_of_penetration` subtype ambiguity, surfacing candidate class sets instead of letting subtype uncertainty hide a real defect.
