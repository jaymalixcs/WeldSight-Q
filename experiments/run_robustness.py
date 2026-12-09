"""
Experiment E5: Controlled Image-Quality Robustness Evaluation on RIAWELC-RS Test Split (N=2,729).

Supports isolated subprocess stages (--stage resnet_quality, effnet, eval, all) so peak RAM
stays well within Windows commit limits. Evaluates each degradation independently while keeping
the original test archive untouched.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from PIL import Image

from backend.adapters.resnet18_adapter import CANONICAL_CLASSES
from backend.calibration.manager import apply_temperature
from backend.config import load_config, resolve_project_path
from backend.quality.analyzer import ImageQualityAnalyzer


def apply_gaussian_noise(gray: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noisy = gray.astype(np.float32) + rng.normal(0.0, sigma, size=gray.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def apply_gaussian_blur(gray: np.ndarray, ksize: int) -> np.ndarray:
    return cv2.GaussianBlur(gray, (ksize, ksize), sigmaX=ksize * 0.3)


def apply_motion_blur(gray: np.ndarray, length: int) -> np.ndarray:
    kernel = np.zeros((length, length), dtype=np.float32)
    kernel[length // 2, :] = 1.0 / length
    return cv2.filter2D(gray, -1, kernel)


def apply_reduced_contrast(gray: np.ndarray, alpha: float) -> np.ndarray:
    mean = float(np.mean(gray))
    scaled = (gray.astype(np.float32) - mean) * alpha + mean
    return np.clip(scaled, 0, 255).astype(np.uint8)


def apply_brightness_shift(gray: np.ndarray, delta: float) -> np.ndarray:
    return np.clip(gray.astype(np.float32) + delta, 0, 255).astype(np.uint8)


def apply_jpeg_compression(gray: np.ndarray, quality: int) -> np.ndarray:
    ok, enc = cv2.imencode(".jpg", gray, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return gray
    dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return dec if dec is not None else gray


CONDITIONS: List[tuple[str, str, Callable[[np.ndarray, np.random.Generator], np.ndarray]]] = [
    ("Clean Official Test", "Clean", lambda g, _r: g),
    ("Gaussian Noise (sigma=12)", "Noise s12", lambda g, r: apply_gaussian_noise(g, 12.0, r)),
    ("Gaussian Noise (sigma=25)", "Noise s25", lambda g, r: apply_gaussian_noise(g, 25.0, r)),
    ("Gaussian Blur (k=5)", "GBlur k5", lambda g, _r: apply_gaussian_blur(g, 5)),
    ("Gaussian Blur (k=9)", "GBlur k9", lambda g, _r: apply_gaussian_blur(g, 9)),
    ("Motion Blur (L=9)", "MBlur L9", lambda g, _r: apply_motion_blur(g, 9)),
    ("Motion Blur (L=15)", "MBlur L15", lambda g, _r: apply_motion_blur(g, 15)),
    ("Reduced Contrast (alpha=0.5)", "Cont 0.5", lambda g, _r: apply_reduced_contrast(g, 0.5)),
    ("Reduced Contrast (alpha=0.3)", "Cont 0.3", lambda g, _r: apply_reduced_contrast(g, 0.3)),
    ("Brightness Dark (-45)", "Dark -45", lambda g, _r: apply_brightness_shift(g, -45.0)),
    ("Brightness Bright (+45)", "Bright +45", lambda g, _r: apply_brightness_shift(g, 45.0)),
    ("JPEG Compression (Q=25)", "JPEG Q25", lambda g, _r: apply_jpeg_compression(g, 25)),
    ("JPEG Compression (Q=10)", "JPEG Q10", lambda g, _r: apply_jpeg_compression(g, 10)),
]


def load_test_images(zip_path: Path) -> tuple[List[np.ndarray], np.ndarray]:
    images: List[np.ndarray] = []
    labels: List[int] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".png") or "/testing/" not in name:
                continue
            cls_name = name.split("/")[2]
            if cls_name not in CANONICAL_CLASSES:
                continue
            with Image.open(io.BytesIO(zf.read(name))) as img:
                images.append(np.asarray(img.convert("L"), dtype=np.uint8))
            labels.append(CANONICAL_CLASSES.index(cls_name))
    return images, np.array(labels, dtype=np.int64)


def stage_resnet_quality(cache_dir: Path, batch_size: int = 64) -> None:
    import torch
    from backend.adapters.resnet18_adapter import ResNet18Adapter
    from backend.preprocessing.pipelines import preprocess_for_resnet18

    cfg = load_config()
    images, y_true = load_test_images(PROJECT_ROOT / "riawelc-rs-dataset.zip")
    rn = ResNet18Adapter(resolve_project_path(cfg["models"]["resnet18"]["checkpoint_path"]))
    rn.load()
    qa = ImageQualityAnalyzer(cfg["quality_thresholds"])

    n = len(images)
    c_num = len(CONDITIONS)
    rn_logits_all = np.zeros((c_num, n, 4), dtype=np.float32)
    q_mat_all = np.zeros((c_num, n, 8), dtype=np.float32)

    for ci, (_lbl, short, fn) in enumerate(CONDITIONS):
        t0 = time.time()
        rng = np.random.default_rng(42)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = []
            for idx in range(start, end):
                deg = fn(images[idx], rng)
                q = qa.analyze(deg)
                q_mat_all[ci, idx] = [
                    q.blur_laplacian_var, q.contrast_std, q.noise_sigma, q.brightness_mean,
                    float(q.resolution_min_dim), q.dynamic_range_p95_p05,
                    q.dark_clipping_fraction, q.bright_clipping_fraction,
                ]
                batch.append(preprocess_for_resnet18(deg)[0])
            l_rn, _ = rn.predict_batch(torch.stack(batch, dim=0))
            rn_logits_all[ci, start:end] = l_rn
        print(f"[E5 resnet+Q] {short:12s} done ({time.time()-t0:.1f}s)", flush=True)

    np.savez_compressed(cache_dir / "e5_rn_q.npz", y_true=y_true, rn_logits=rn_logits_all, q_mat=q_mat_all)


def stage_effnet(cache_dir: Path, batch_size: int = 8) -> None:
    import os as _os
    import sys as _sys
    _os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
    _os.environ["OMP_NUM_THREADS"] = "2"
    _sys.modules["pyarrow"] = None
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    import keras

    cfg = load_config()
    model_path = resolve_project_path(cfg["models"]["efficientnetb0"]["checkpoint_path"])
    model = keras.models.load_model(str(model_path), compile=False)

    @tf.function(reduce_retracing=True)
    def infer_fn(xb):
        return model(xb, training=False)

    from backend.preprocessing.pipelines import preprocess_for_efficientnet
    images, _ = load_test_images(PROJECT_ROOT / "riawelc-rs-dataset.zip")

    n = len(images)
    c_num = len(CONDITIONS)
    eff_logits_all = np.zeros((c_num, n, 4), dtype=np.float32)

    for ci, (_lbl, short, fn) in enumerate(CONDITIONS):
        t0 = time.time()
        rng = np.random.default_rng(42)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = np.stack([preprocess_for_efficientnet(fn(images[idx], rng))[0] for idx in range(start, end)], axis=0)
            probs = infer_fn(tf.convert_to_tensor(batch, dtype=tf.float32)).numpy()
            # log(softmax(z)) = z - const, invariant under softmax(logits / T)
            eff_logits_all[ci, start:end] = np.log(np.clip(probs, 1e-7, 1.0))
        print(f"[E5 effnet] {short:12s} done ({time.time()-t0:.1f}s)", flush=True)

    np.savez_compressed(cache_dir / "e5_eff.npz", eff_logits=eff_logits_all)


def stage_eval(cache_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    from experiments.run_experiments import classify_quality_array, evaluate_qgse_vectorized

    cfg = load_config()
    if not cfg["calibration"].get("calibrated", False):
        raise RuntimeError("Run experiments/run_experiments.py first to freeze validation calibration & thresholds.")

    d_rn = np.load(cache_dir / "e5_rn_q.npz", allow_pickle=False)
    d_eff = np.load(cache_dir / "e5_eff.npz", allow_pickle=False)
    y_true = d_rn["y_true"]
    t_rn = float(cfg["calibration"]["resnet18_temperature"])
    t_eff = float(cfg["calibration"]["efficientnetb0_temperature"])

    results = []
    for ci, (lbl, short, _fn) in enumerate(CONDITIONS):
        p_rn = apply_temperature(d_rn["rn_logits"][ci], t_rn)
        p_eff = apply_temperature(d_eff["eff_logits"][ci], t_eff)
        q_mat = d_rn["q_mat"][ci]

        pred_rn = p_rn.argmax(axis=1)
        pred_eff = p_eff.argmax(axis=1)
        acc_rn = float(accuracy_score(y_true, pred_rn))
        acc_eff = float(accuracy_score(y_true, pred_eff))
        f1_rn = float(precision_recall_fscore_support(y_true, pred_rn, average="macro", zero_division=0)[2])
        f1_eff = float(precision_recall_fscore_support(y_true, pred_eff, average="macro", zero_division=0)[2])

        q_labels = classify_quality_array(q_mat, cfg["quality_thresholds"])
        qgse_res = evaluate_qgse_vectorized(
            y_true, p_rn, p_eff, q_labels, unet_stats=None, qgse_cfg=cfg["qgse"],
            use_quality_gate=True, use_uncertainty_gate=True, use_agreement_gate=True, use_seg_gate=False,
        )
        results.append(
            {
                "label": lbl,
                "short_name": short,
                "n_images": int(len(y_true)),
                "resnet18_accuracy": round(acc_rn, 5),
                "resnet18_macro_f1": round(f1_rn, 5),
                "efficientnetb0_accuracy": round(acc_eff, 5),
                "efficientnetb0_macro_f1": round(f1_eff, 5),
                "quality_poor_or_uncertain_rate": round(float(np.mean((q_labels == "Poor") | (q_labels == "Uncertain"))), 5),
                "qgse_coverage": qgse_res["coverage"],
                "qgse_review_rate": qgse_res["review_rate"],
                "qgse_accepted_accuracy": qgse_res["accepted_accuracy"],
                "qgse_accepted_macro_f1": qgse_res["accepted_macro_f1"],
                "qgse_defect_miss_rate": qgse_res["defect_miss_rate"],
            }
        )

    out_dir = PROJECT_ROOT / "experiments" / "robustness"
    payload = {
        "dataset": "RIAWELC-RS v1.0.0 testing split (N=2,729)",
        "note": "Each degradation evaluated independently; original test archive preserved unchanged.",
        "conditions": results,
    }
    with open(out_dir / "robustness_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    fig_dir = PROJECT_ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    xs = np.arange(len(results))
    fig, ax = plt.subplots(figsize=(11.5, 5))
    ax.plot(xs, [r["resnet18_accuracy"] for r in results], marker="o", label="ResNet18 (100% cov)", color="#0284c7")
    ax.plot(xs, [r["efficientnetb0_accuracy"] for r in results], marker="s", label="EfficientNetB0 (100% cov)", color="#f59e0b")
    ax.plot(xs, [r["qgse_accepted_accuracy"] for r in results], marker="^", label="QGSE Accepted Accuracy", color="#16a34a", linewidth=2.2)
    ax.bar(xs, [r["qgse_review_rate"] for r in results], alpha=0.18, color="#ef4444", label="QGSE Human-Review Rate")
    ax.set_xticks(xs)
    ax.set_xticklabels([r["short_name"] for r in results], rotation=28, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy / Review Rate")
    ax.set_title("E5: Controlled Degradation Robustness & QGSE Selective Routing (RIAWELC-RS Test)")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "robustness_e5.png", dpi=180)
    plt.close(fig)
    print("Robustness E5 evaluation complete.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=["resnet_quality", "effnet", "eval", "all"])
    args = parser.parse_args()

    cache_dir = PROJECT_ROOT / "experiments" / "robustness" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "all":
        for st in ("resnet_quality", "effnet", "eval"):
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)
    elif args.stage == "resnet_quality":
        stage_resnet_quality(cache_dir)
    elif args.stage == "effnet":
        stage_effnet(cache_dir)
    elif args.stage == "eval":
        stage_eval(cache_dir)


if __name__ == "__main__":
    main()
