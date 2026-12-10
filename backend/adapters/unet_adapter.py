"""Model 3 Adapter: U-Net with EfficientNetB0 encoder (TensorFlow/Keras) defect segmentation."""

from __future__ import annotations

import gc
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

import cv2
import numpy as np

from backend.preprocessing.pipelines import IngestedRadiograph, preprocess_for_unet


@dataclass
class SegmentationOutput:
    """Standardized output contract for U-Net weak-localization segmentation."""

    model_name: str
    framework: str
    model_version: str
    device: str
    available: bool
    mask_threshold: float
    foreground_area_fraction: float
    peak_probability: float
    mean_probability: float
    p95_probability: float
    connected_components: int
    bounding_boxes: list[list[int]]  # [x, y, w, h] in 224x224 mask coordinates
    inference_time_ms: float
    weak_supervision_disclaimer: str
    # Non-serialized arrays kept optional when generating visual overlays
    prob_map: np.ndarray | None = None
    binary_mask: np.ndarray | None = None

    def to_summary_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("prob_map", None)
        d.pop("binary_mask", None)
        return d


class UNetSegmentationAdapter:
    """
    Adapter for the weakly supervised U-Net with EfficientNetB0 encoder (segmentation_unet_v2.keras).

    Verified contract:
      - Input shape: (B, 224, 224, 1) float32 grayscale in [0.0, 255.0]
      - Output shape: (B, 224, 224, 1) sigmoid probability map in [0.0, 1.0]
      - Single foreground channel; trained on Grad-CAM pseudo-masks (not expert masks).
    """

    DISCLAIMER = (
        "Weakly supervised U-Net trained on Grad-CAM pseudo-masks (not expert pixel annotations). "
        "Outputs indicate suspicious radiographic regions as supporting consistency evidence, "
        "not verified defect boundaries or physical measurements."
    )

    def __init__(
        self,
        checkpoint_path: str | Path,
        model_version: str = "unet-efficientnetb0-v2-weakly-supervised",
        image_size: int = 224,
        mask_threshold: float = 0.5,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.model_version = model_version
        self.image_size = image_size
        self.mask_threshold = mask_threshold

        self.model = None
        self._infer_fn = None
        self.device_str = "cpu"
        self.loaded = False
        self.load_error: str | None = None

    def load(self) -> None:
        try:
            if not self.checkpoint_path.exists():
                raise FileNotFoundError(f"U-Net artifact not found: {self.checkpoint_path}")

            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
            if np.__version__.startswith("2.") and "pyarrow" not in sys.modules:
                try:
                    import importlib.metadata as md
                    pa_ver = md.version("pyarrow")
                    if int(pa_ver.split(".")[0]) < 15:
                        sys.modules["pyarrow"] = None  # type: ignore[assignment]
                except Exception:
                    pass

            import tensorflow as tf
            import keras

            gpus = tf.config.list_physical_devices("GPU")
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except Exception:
                    pass
            self.device_str = f"gpu:{len(gpus)}" if gpus else "cpu"
            self.model = keras.models.load_model(str(self.checkpoint_path), compile=False)
            self._infer_fn = tf.function(
                lambda xb: self.model(xb, training=False),
                reduce_retracing=True,
            )
            self.loaded = True
            self.load_error = None
        except Exception as exc:
            self.loaded = False
            self.load_error = str(exc)
            raise

    def ensure_loaded(self) -> None:
        if not self.loaded or self.model is None:
            self.load()

    def release_memory(self) -> None:
        gc.collect()

    @staticmethod
    def summarize_prob_map(prob_map: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
        """Compute summary statistics and connected regions from a 2D (H, W) probability map."""
        binary = (prob_map >= threshold).astype(np.uint8)
        fg_area = float(np.mean(binary))
        peak_p = float(np.max(prob_map))
        mean_p = float(np.mean(prob_map))
        p95_p = float(np.percentile(prob_map, 95.0))

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        bboxes = []
        valid_components = 0
        for lbl in range(1, num_labels):
            x, y, w, h, area = [int(v) for v in stats[lbl]]
            if area >= 16:  # filter tiny isolated 1-4px noise specks
                valid_components += 1
                bboxes.append([x, y, w, h])

        return {
            "binary_mask": binary,
            "foreground_area_fraction": round(fg_area, 5),
            "peak_probability": round(peak_p, 4),
            "mean_probability": round(mean_p, 4),
            "p95_probability": round(p95_p, 4),
            "connected_components": valid_components,
            "bounding_boxes": bboxes,
        }

    def predict(self, radiograph: IngestedRadiograph | Any, threshold: float | None = None) -> SegmentationOutput:
        """Run single-image segmentation and return probability map, mask, and region stats."""
        self.ensure_loaded()
        assert self.model is not None
        import tensorflow as tf

        thr = self.mask_threshold if threshold is None else float(threshold)

        t0 = time.perf_counter()
        arr = preprocess_for_unet(radiograph, image_size=self.image_size)
        pred = self._infer_fn(tf.convert_to_tensor(arr, dtype=tf.float32)).numpy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        prob_map = np.clip(pred[0, :, :, 0].astype(np.float32), 0.0, 1.0)
        stats = self.summarize_prob_map(prob_map, threshold=thr)
        self.release_memory()

        return SegmentationOutput(
            model_name="UNet-EfficientNetB0",
            framework="TensorFlow/Keras",
            model_version=self.model_version,
            device=self.device_str,
            available=True,
            mask_threshold=thr,
            foreground_area_fraction=stats["foreground_area_fraction"],
            peak_probability=stats["peak_probability"],
            mean_probability=stats["mean_probability"],
            p95_probability=stats["p95_probability"],
            connected_components=stats["connected_components"],
            bounding_boxes=stats["bounding_boxes"],
            inference_time_ms=round(elapsed_ms, 2),
            weak_supervision_disclaimer=self.DISCLAIMER,
            prob_map=prob_map,
            binary_mask=stats["binary_mask"],
        )

    def predict_batch(self, batch_arr: np.ndarray, batch_size: int = 8) -> np.ndarray:
        """Run batch inference on (N, 224, 224, 1) float32 [0,255] array. Returns (N, 224, 224) float32."""
        self.ensure_loaded()
        assert self._infer_fn is not None
        import tensorflow as tf

        chunks = []
        n = len(batch_arr)
        for start in range(0, n, batch_size):
            xb = tf.convert_to_tensor(batch_arr[start : start + batch_size], dtype=tf.float32)
            chunks.append(self._infer_fn(xb).numpy()[:, :, :, 0])
        preds = np.concatenate(chunks, axis=0)
        return np.clip(preds.astype(np.float32), 0.0, 1.0)

    def status(self) -> Dict[str, Any]:
        return {
            "model_name": "UNet-EfficientNetB0",
            "framework": "TensorFlow/Keras",
            "version": self.model_version,
            "checkpoint_path": str(self.checkpoint_path),
            "loaded": self.loaded,
            "device": self.device_str,
            "input_shape": [None, self.image_size, self.image_size, 1],
            "output_shape": [None, self.image_size, self.image_size, 1],
            "channels": ["defect_foreground_probability"],
            "mask_threshold": self.mask_threshold,
            "error": self.load_error,
        }
