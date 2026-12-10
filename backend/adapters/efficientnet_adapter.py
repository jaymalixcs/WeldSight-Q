"""Model 2 Adapter: EfficientNetB0 (TensorFlow/Keras) four-class weld defect classifier."""

from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from backend.adapters.resnet18_adapter import CANONICAL_CLASSES, ClassifierOutput
from backend.preprocessing.pipelines import IngestedRadiograph, preprocess_for_efficientnet


def _configure_tf_memory_growth(tf_mod: Any) -> str:
    """Enable GPU memory growth before allocating TF tensors when GPUs are present."""
    gpus = tf_mod.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf_mod.config.experimental.set_memory_growth(gpu, True)
        except Exception:
            pass
    return f"gpu:{len(gpus)}" if gpus else "cpu"


class EfficientNetAdapter:
    """
    Adapter for the pretrained Keras EfficientNetB0 classifier (classifier_efficientnetb0_v1.keras).

    Verified contract:
      - Input shape: (B, 227, 227, 1) float32 grayscale in [0.0, 255.0]
      - Output shape: (B, 4) softmax probabilities in canonical order:
        ['crack', 'lack_of_penetration', 'no_defect', 'porosity']
      - Extracts exact pre-softmax logits and 1280-d GAP embeddings for temperature scaling & shift analysis.
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        model_version: str = "efficientnetb0-v1-riawelc-rs",
        image_size: int = 227,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.model_version = model_version
        self.image_size = image_size
        self.class_names: List[str] = list(CANONICAL_CLASSES)

        self.model = None
        self.logit_probe = None
        self.gradcam_probe = None
        self._infer_fn = None
        self._dense_w = None
        self._dense_b = None
        self.device_str = "cpu"
        self.loaded = False
        self.load_error: str | None = None

    def load(self) -> None:
        """Load Keras model and build logit/embedding/Grad-CAM sub-models without modifying weights."""
        try:
            if not self.checkpoint_path.exists():
                raise FileNotFoundError(f"EfficientNetB0 artifact not found: {self.checkpoint_path}")

            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
            # Guard pyarrow<15 + numpy>=2 noisy traceback on pandas import inside Keras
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

            self.device_str = _configure_tf_memory_growth(tf)

            model = keras.models.load_model(str(self.checkpoint_path), compile=False)
            pred_layer = model.get_layer("predictions")
            w, b = pred_layer.get_weights()

            # Build single-pass probe that returns (pre_softmax_logits, probabilities, gap_1280)
            rgb_layer = model.get_layer("grayscale_to_rgb")
            eff_sub = model.get_layer("efficientnetb0")
            gap_layer = model.get_layer("gap")

            eff_probe = keras.Model(
                inputs=eff_sub.inputs,
                outputs=[eff_sub.get_layer("top_activation").output, eff_sub.output],
                name="eff_gradcam_probe",
            )

            inp = keras.Input(shape=(self.image_size, self.image_size, 1), name="probe_input")
            rgb = rgb_layer(inp)
            conv_out, _eff_out = eff_probe(rgb, training=False)
            gap = gap_layer(conv_out)
            logits = keras.layers.Lambda(
                lambda z: tf.matmul(z, tf.constant(w, dtype=tf.float32)) + tf.constant(b, dtype=tf.float32),
                name="pre_softmax_logits",
            )(gap)
            probs = keras.layers.Activation("softmax", name="probs_check")(logits)

            self.model = model
            self.logit_probe = keras.Model(
                inputs=inp, outputs=[logits, probs, gap], name="eff_logits_model"
            )
            self.gradcam_probe = eff_probe
            self._infer_fn = tf.function(
                lambda xb: self.logit_probe(xb, training=False),
                reduce_retracing=True,
            )
            self._dense_w = w
            self._dense_b = b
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

    def predict_with_embedding(
        self, radiograph: IngestedRadiograph | Any
    ) -> tuple[ClassifierOutput, np.ndarray]:
        """Run single-image inference and return (ClassifierOutput, 1280-d GAP embedding)."""
        self.ensure_loaded()
        assert self.logit_probe is not None and self._infer_fn is not None
        import tensorflow as tf

        t0 = time.perf_counter()
        arr = preprocess_for_efficientnet(radiograph, image_size=self.image_size)
        logits_t, probs_t, gap_t = self._infer_fn(tf.convert_to_tensor(arr, dtype=tf.float32))
        logits_np = logits_t.numpy()
        probs_np = probs_t.numpy()
        emb_np = gap_t.numpy()[0].astype(np.float64)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        logits_1d = logits_np[0].astype(np.float64)
        probs_1d = probs_np[0].astype(np.float64)
        pred_idx = int(np.argmax(probs_1d))
        self.release_memory()

        out = ClassifierOutput(
            model_name="EfficientNetB0",
            framework="TensorFlow/Keras",
            model_version=self.model_version,
            device=self.device_str,
            predicted_class=self.class_names[pred_idx],
            predicted_index=pred_idx,
            confidence=float(probs_1d[pred_idx]),
            probabilities={c: float(probs_1d[i]) for i, c in enumerate(self.class_names)},
            logits=[float(x) for x in logits_1d],
            inference_time_ms=round(elapsed_ms, 2),
        )
        return out, emb_np

    def predict(self, radiograph: IngestedRadiograph | Any) -> ClassifierOutput:
        """Run single-image inference and return probabilities + pre-softmax logits."""
        out, _ = self.predict_with_embedding(radiograph)
        return out

    def predict_batch(self, batch_arr: np.ndarray, batch_size: int = 16) -> tuple[np.ndarray, np.ndarray]:
        """Run batch inference on (N, 227, 227, 1) float32 [0,255] array. Returns (logits, probs)."""
        self.ensure_loaded()
        assert self._infer_fn is not None
        import tensorflow as tf

        logits_chunks = []
        probs_chunks = []
        n = len(batch_arr)
        for start in range(0, n, batch_size):
            xb = tf.convert_to_tensor(batch_arr[start : start + batch_size], dtype=tf.float32)
            l_t, p_t, _ = self._infer_fn(xb)
            logits_chunks.append(l_t.numpy())
            probs_chunks.append(p_t.numpy())
        return (
            np.concatenate(logits_chunks, axis=0).astype(np.float64),
            np.concatenate(probs_chunks, axis=0).astype(np.float64),
        )

    def extract_embeddings_batch(self, batch_arr: np.ndarray, batch_size: int = 16) -> np.ndarray:
        """Extract 1280-d GAP embeddings on (N, 227, 227, 1) float32 [0,255] array."""
        self.ensure_loaded()
        assert self._infer_fn is not None
        import tensorflow as tf

        emb_chunks = []
        n = len(batch_arr)
        for start in range(0, n, batch_size):
            xb = tf.convert_to_tensor(batch_arr[start : start + batch_size], dtype=tf.float32)
            _, _, g_t = self._infer_fn(xb)
            emb_chunks.append(g_t.numpy())
        return np.concatenate(emb_chunks, axis=0).astype(np.float64)

    def status(self) -> Dict[str, Any]:
        return {
            "model_name": "EfficientNetB0",
            "framework": "TensorFlow/Keras",
            "version": self.model_version,
            "checkpoint_path": str(self.checkpoint_path),
            "loaded": self.loaded,
            "device": self.device_str,
            "input_shape": [None, self.image_size, self.image_size, 1],
            "output_shape": [None, len(self.class_names)],
            "embedding_dim": 1280,
            "class_names": self.class_names,
            "error": self.load_error,
        }
