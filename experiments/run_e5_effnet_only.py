"""Minimal-footprint E5 EfficientNetB0 inference runner (imports TF first, batch=4, single-thread)."""

from __future__ import annotations

import io
import os
import sys
import time
import zipfile
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
sys.modules["pyarrow"] = None

import tensorflow as tf  # Import TF first before cv2/other native DLLs

tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(1)

import keras
import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLASSES = ["crack", "lack_of_penetration", "no_defect", "porosity"]


def apply_gaussian_noise(gray: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    return np.clip(gray.astype(np.float32) + rng.normal(0.0, sigma, size=gray.shape), 0, 255).astype(np.uint8)


def apply_gaussian_blur(gray: np.ndarray, ksize: int) -> np.ndarray:
    return cv2.GaussianBlur(gray, (ksize, ksize), sigmaX=ksize * 0.3)


def apply_motion_blur(gray: np.ndarray, length: int) -> np.ndarray:
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0 / length
    return cv2.filter2D(gray, -1, kernel)


def apply_reduced_contrast(gray: np.ndarray, alpha: float) -> np.ndarray:
    mean = float(np.mean(gray))
    return np.clip((gray.astype(np.float32) - mean) * alpha + mean, 0, 255).astype(np.uint8)


def apply_brightness_shift(gray: np.ndarray, delta: float) -> np.ndarray:
    return np.clip(gray.astype(np.float32) + delta, 0, 255).astype(np.uint8)


def apply_jpeg_compression(gray: np.ndarray, quality: int) -> np.ndarray:
    ok, enc = cv2.imencode(".jpg", gray, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return gray
    dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return dec if dec is not None else gray


CONDITIONS = [
    ("Clean", lambda g, _r: g),
    ("Noise s12", lambda g, r: apply_gaussian_noise(g, 12.0, r)),
    ("Noise s25", lambda g, r: apply_gaussian_noise(g, 25.0, r)),
    ("GBlur k5", lambda g, _r: apply_gaussian_blur(g, 5)),
    ("GBlur k9", lambda g, _r: apply_gaussian_blur(g, 9)),
    ("MBlur L9", lambda g, _r: apply_motion_blur(g, 9)),
    ("MBlur L15", lambda g, _r: apply_motion_blur(g, 15)),
    ("Cont 0.5", lambda g, _r: apply_reduced_contrast(g, 0.5)),
    ("Cont 0.3", lambda g, _r: apply_reduced_contrast(g, 0.3)),
    ("Dark -45", lambda g, _r: apply_brightness_shift(g, -45.0)),
    ("Bright +45", lambda g, _r: apply_brightness_shift(g, 45.0)),
    ("JPEG Q25", lambda g, _r: apply_jpeg_compression(g, 25)),
    ("JPEG Q10", lambda g, _r: apply_jpeg_compression(g, 10)),
]


def main() -> None:
    model = keras.models.load_model(str(PROJECT_ROOT / "classifier_efficientnetb0_v1.keras"), compile=False)

    @tf.function(reduce_retracing=True)
    def infer_fn(xb):
        return model(xb, training=False)

    images = []
    with zipfile.ZipFile(PROJECT_ROOT / "riawelc-rs-dataset.zip", "r") as zf:
        for name in sorted(zf.namelist()):
            if name.endswith(".png") and "/testing/" in name and name.split("/")[2] in CLASSES:
                with Image.open(io.BytesIO(zf.read(name))) as img:
                    images.append(np.asarray(img.convert("L"), dtype=np.uint8))

    n = len(images)
    c_num = len(CONDITIONS)
    eff_logits_all = np.zeros((c_num, n, 4), dtype=np.float32)
    batch_size = 16

    for ci, (short, fn) in enumerate(CONDITIONS):
        t0 = time.time()
        rng = np.random.default_rng(42)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = np.stack(
                [fn(images[idx], rng).astype(np.float32)[..., None] for idx in range(start, end)],
                axis=0,
            )
            probs = infer_fn(tf.convert_to_tensor(batch, dtype=tf.float32)).numpy()
            eff_logits_all[ci, start:end] = np.log(np.clip(probs, 1e-7, 1.0))
        print(f"[E5 effnet] {short:12s} done ({time.time()-t0:.1f}s)", flush=True)

    out_path = PROJECT_ROOT / "experiments" / "robustness" / "cache" / "e5_eff.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, eff_logits=eff_logits_all)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()

