# Explainable AI (XAI) in WeldSight-Q

WeldSight-Q generates **two fundamentally different forms of visual evidence** so inspectors are never forced to trust a bare classification label:
1. **Grad-CAM heatmaps** for both independent classifiers (`ResNet18` and `EfficientNetB0`).
2. **Weakly supervised U-Net pseudo-mask segmentation overlays** from `segmentation_unet_v2.keras`.

Understanding **what each visualization actually shows — and what it does NOT show — is critical for safe screening**.

---

## 1. Grad-CAM (`backend/explainability/gradcam.py`)

**Grad-CAM** (Gradient-weighted Class Activation Mapping) answers:
> *"Which spatial locations in the final convolutional feature map pushed this classifier's score UP for its predicted class?"*

### How WeldSight-Q Computes It
1. **ResNet18 (`explain_resnet18`):**
   - Registers forward/backward hooks on `model.layer4[-1].conv2`.
   - Backpropagates from the target class logit $y^c$ to obtain gradients $\frac{\partial y^c}{\partial A_{k,i,j}}$ for each channel $k$ at spatial position $(i, j)$.
   - Computes global-average gradient weights and applies ReLU:
     $$\alpha_k^c = \frac{1}{H' W'} \sum_{i=1}^{H'} \sum_{j=1}^{W'} \frac{\partial y^c}{\partial A_{k,i,j}}, \qquad L_{\text{Grad-CAM}}^c = \text{ReLU}\!\left(\sum_k \alpha_k^c A_k\right)$$
     where $A_k$ is the $k$-th activation map (`7x7`), $\alpha_k^c$ is its scalar importance weight for class $c$, and $\text{ReLU}(\cdot) = \max(0, \cdot)$ keeps only positive supporting regions.
   - Bilinearly upsamples to `224x224`, min-max normalizes to `[0, 1]`, applies `cv2.COLORMAP_JET`, blends over the original grayscale image (`alpha = 0.42`), and computes the top-25% activation bounding box (`heatmap >= 0.75`).
2. **EfficientNetB0 (`explain_efficientnet`):**
   - Uses `tf.GradientTape()` watching `top_activation` inside the `efficientnetb0` sub-model (`gradcam_probe`) against the pre-softmax target class logit, producing an independent `JET` heatmap and overlay (`alpha = 0.42`).

### Honest Limitations of Grad-CAM
- **Coarse spatial resolution:** `layer4[-1].conv2` and `top_activation` are `7x7` feature grids upsampled to `224x224`/`227x227`, so hotspots appear as smooth clouds rather than crisp hairline crack outlines.
- **Classifier attention $\neq$ Defect ground truth:** Grad-CAM faithfully shows *where the classifier looked*. If a model relied on a spurious border edge or contrast gradient, Grad-CAM reveals that mistake rather than drawing a true weld defect boundary.

---

## 2. Weakly Supervised U-Net Pseudo-Masks (`backend/adapters/unet_adapter.py` & `render_segmentation_visuals`)

`segmentation_unet_v2.keras` outputs a `(224, 224)` sigmoid foreground probability map $p_{i,j} \in [0, 1]$, visualized via `render_segmentation_visuals`:
- **`unet_prob_map`:** Continuous probability map rendered with `cv2.COLORMAP_INFERNO`.
- **`unet_mask`:** Binary mask where $p_{i,j} \ge 0.5$.
- **`unet_overlay`:** Red foreground tint (`alpha = 0.45`) with gold contour lines (`cv2.findContours`) composited cleanly onto the original grayscale patch.
- **Summary Metrics:** `foreground_area_fraction`, `peak_probability`, `mean_probability`, `p95_probability`, and `connected_components` (filtering components $\ge 16$ px).

### Crucial Scientific Disclosure & Simplified QGSE Role
> **`segmentation_unet_v2.keras` was trained on weakly supervised pseudo-masks derived from Grad-CAM**, NOT expert human-annotated pixel masks.

Key safeguards enforced in WeldSight-Q:
1. **Explicit UI & Report Labeling:** The Radiograph Viewer labels Grad-CAM explicitly as *"classifier attention, not defect boundaries"* and U-Net explicitly as *"weakly supervised pseudo-mask, not expert truth"*.
2. **Supporting Visual Evidence Only (Not a Classifier Vote):** U-Net outputs 1 foreground channel (`no_defect` is not a separate channel), so it cannot separate `crack` from `porosity` or `lack_of_penetration`. Moreover, because `no_defect` patches can still trigger residual foreground probability (`mean peak ~0.7443`), U-Net is used as **supporting visual localization evidence** rather than an independent classification vote or a hard mandatory blocker.
3. **No Physical Metrology:** Because `RIAWELC-RS` cropped patches lack physical magnification calibration or an Image Quality Indicator (IQI), WeldSight-Q never reports crack length in millimeters or pore diameter.
4. **Never Report Pseudo-Mask IoU as Expert Accuracy:** Because no expert pixel ground-truth masks exist in `RIAWELC-RS`, WeldSight-Q reports U-Net's patch-level defect-vs-`no_defect` discrimination (`AUROC`) rather than misleading IoU/Dice scores against Grad-CAM pseudo-labels.
