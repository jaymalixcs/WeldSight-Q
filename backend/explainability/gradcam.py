"""MODULE E: Grad-CAM visual explanations for ResNet18 and EfficientNetB0 + visual overlay helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from backend.adapters.efficientnet_adapter import EfficientNetAdapter
from backend.adapters.resnet18_adapter import CANONICAL_CLASSES, ResNet18Adapter
from backend.preprocessing.pipelines import (
    IngestedRadiograph,
    preprocess_for_efficientnet,
    preprocess_for_resnet18,
)


@dataclass
class GradCAMResult:
    """Class-specific Grad-CAM heatmap and overlay image."""

    model_name: str
    target_class: str
    target_index: int
    heatmap: np.ndarray        # (H, W) float32 in [0, 1]
    overlay_rgb: np.ndarray    # (H, W, 3) uint8
    heatmap_rgb: np.ndarray    # (H, W, 3) uint8
    peak_region_bbox: list[int]  # [x, y, w, h] of top-25% activation region
    explanation_note: str


def _render_heatmap_and_overlay(
    gray_uint8: np.ndarray,
    heatmap_01: np.ndarray,
    alpha: float = 0.42,
) -> Tuple[np.ndarray, np.ndarray, list[int]]:
    """Render jet-colormapped heatmap, blended overlay on original grayscale, and peak bbox."""
    h, w = heatmap_01.shape[:2]
    gray_resized = cv2.resize(gray_uint8, (w, h), interpolation=cv2.INTER_LINEAR)
    gray_rgb = cv2.cvtColor(gray_resized, cv2.COLOR_GRAY2RGB)

    hm_u8 = np.clip(heatmap_01 * 255.0, 0, 255).astype(np.uint8)
    hm_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
    hm_rgb = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)

    overlay = cv2.addWeighted(gray_rgb, 1.0 - alpha, hm_rgb, alpha, 0)

    # Top-25% activation bounding box for highlighted region summary
    mask = (heatmap_01 >= 0.75).astype(np.uint8)
    ys, xs = np.where(mask > 0)
    if len(xs) > 0 and len(ys) > 0:
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bbox = [x0, y0, max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)]
    else:
        bbox = [0, 0, 0, 0]

    return hm_rgb, overlay, bbox


def render_segmentation_visuals(
    gray_uint8: np.ndarray,
    prob_map: np.ndarray,
    binary_mask: np.ndarray,
    alpha: float = 0.45,
) -> Dict[str, np.ndarray]:
    """Render U-Net probability map colormap, binary mask RGB, and contour+fill overlay."""
    h, w = prob_map.shape[:2]
    gray_resized = cv2.resize(gray_uint8, (w, h), interpolation=cv2.INTER_LINEAR)
    gray_rgb = cv2.cvtColor(gray_resized, cv2.COLOR_GRAY2RGB)

    pm_u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    pm_rgb = cv2.cvtColor(cv2.applyColorMap(pm_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

    mask_rgb = np.stack([binary_mask * 255] * 3, axis=-1).astype(np.uint8)

    overlay = gray_rgb.copy()
    tint = np.zeros_like(gray_rgb)
    tint[:, :, 0] = 255  # red highlight for suspicious region
    fg = binary_mask > 0
    if np.any(fg):
        overlay[fg] = (
            (1.0 - alpha) * gray_rgb[fg].astype(np.float32)
            + alpha * tint[fg].astype(np.float32)
        ).astype(np.uint8)
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (255, 215, 0), 1)

    return {
        "original_rgb": gray_rgb,
        "prob_map_rgb": pm_rgb,
        "binary_mask_rgb": mask_rgb,
        "overlay_rgb": overlay,
    }


class GradCAMExplainer:
    """Computes independent Grad-CAM heatmaps for ResNet18 and EfficientNetB0."""

    EXPLANATION_NOTE = (
        "Grad-CAM visualizes spatial regions driving the classifier score; "
        "it is not a verified pixel-level defect mask."
    )

    def explain_resnet18(
        self,
        adapter: ResNet18Adapter,
        radiograph: IngestedRadiograph,
        target_class_index: int | None = None,
    ) -> GradCAMResult:
        """Compute Grad-CAM on ResNet18 layer4[-1].conv2."""
        adapter.ensure_loaded()
        assert adapter.model is not None
        model = adapter.model
        model.eval()

        tensor = preprocess_for_resnet18(
            radiograph,
            mean=adapter.mean,
            std=adapter.std,
            image_size=adapter.image_size,
        ).to(adapter.device)

        activations: Dict[str, torch.Tensor] = {}
        gradients: Dict[str, torch.Tensor] = {}
        target_layer = model.layer4[-1].conv2

        def fwd_hook(_module: Any, _inp: Any, output: torch.Tensor) -> None:
            activations["val"] = output
            output.register_hook(lambda grad: gradients.update({"val": grad}))

        handle = target_layer.register_forward_hook(fwd_hook)
        try:
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = model(tensor)
                probs = torch.softmax(logits.float(), dim=1)
                pred_idx = int(probs.argmax(dim=1).item())
                cls_idx = pred_idx if target_class_index is None else int(target_class_index)
                score = logits[0, cls_idx]
                score.backward()
        finally:
            handle.remove()

        acts = activations["val"].detach()
        grads = gradients["val"].detach()
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam,
            size=(adapter.image_size, adapter.image_size),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam.squeeze().cpu().numpy().astype(np.float32)
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        hm_rgb, overlay_rgb, bbox = _render_heatmap_and_overlay(radiograph.grayscale_uint8, cam_np)
        adapter.release_memory()

        return GradCAMResult(
            model_name="ResNet18",
            target_class=CANONICAL_CLASSES[cls_idx],
            target_index=cls_idx,
            heatmap=cam_np,
            overlay_rgb=overlay_rgb,
            heatmap_rgb=hm_rgb,
            peak_region_bbox=bbox,
            explanation_note=self.EXPLANATION_NOTE,
        )

    def explain_efficientnet(
        self,
        adapter: EfficientNetAdapter,
        radiograph: IngestedRadiograph,
        target_class_index: int | None = None,
    ) -> GradCAMResult:
        """Compute Grad-CAM on EfficientNetB0 top_activation using pre-softmax logits."""
        adapter.ensure_loaded()
        assert adapter.model is not None and adapter.gradcam_probe is not None

        import tensorflow as tf

        arr = preprocess_for_efficientnet(radiograph, image_size=adapter.image_size)
        rgb_layer = adapter.model.get_layer("grayscale_to_rgb")
        gap_layer = adapter.model.get_layer("gap")
        w_tf = tf.constant(adapter._dense_w, dtype=tf.float32)
        b_tf = tf.constant(adapter._dense_b, dtype=tf.float32)

        with tf.GradientTape() as tape:
            xt = tf.convert_to_tensor(arr, dtype=tf.float32)
            rgb = rgb_layer(xt)
            conv_out, _ = adapter.gradcam_probe(rgb, training=False)
            tape.watch(conv_out)
            gap = gap_layer(conv_out)
            logits = tf.matmul(gap, w_tf) + b_tf
            pred_idx = int(tf.argmax(logits[0]).numpy())
            cls_idx = pred_idx if target_class_index is None else int(target_class_index)
            target_score = logits[0, cls_idx]

        grads = tape.gradient(target_score, conv_out)
        if grads is None:
            cam_np = np.zeros((adapter.image_size, adapter.image_size), dtype=np.float32)
        else:
            pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
            cam_small = tf.reduce_sum(conv_out[0] * pooled_grads, axis=-1)
            cam_small = tf.nn.relu(cam_small).numpy().astype(np.float32)
            cam_np = cv2.resize(
                cam_small,
                (adapter.image_size, adapter.image_size),
                interpolation=cv2.INTER_LINEAR,
            )
            cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
            if cam_max - cam_min > 1e-8:
                cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_np = np.zeros_like(cam_np)

        hm_rgb, overlay_rgb, bbox = _render_heatmap_and_overlay(radiograph.grayscale_uint8, cam_np)
        adapter.release_memory()

        return GradCAMResult(
            model_name="EfficientNetB0",
            target_class=CANONICAL_CLASSES[cls_idx],
            target_index=cls_idx,
            heatmap=cam_np,
            overlay_rgb=overlay_rgb,
            heatmap_rgb=hm_rgb,
            peak_region_bbox=bbox,
            explanation_note=self.EXPLANATION_NOTE,
        )
