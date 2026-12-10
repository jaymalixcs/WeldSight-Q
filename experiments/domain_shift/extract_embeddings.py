"""
Extract ResNet18 (avgpool 512-d) and EfficientNetB0 (gap 1280-d) embeddings, logits,
and classical quality/intensity statistics across RIAWELC-RS training (15,663),
validation (3,572), and testing (2,729) splits.

Runs in isolated framework stages (--stage resnet | effnet | all) so TensorFlow and
PyTorch never collide in the same process on Windows.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image

CANONICAL_CLASSES = ["crack", "lack_of_penetration", "no_defect", "porosity"]


def parse_source_ids(filename: str) -> Tuple[str, str]:
    stem = Path(filename).stem
    prefix = stem.split("_Img", 1)[0] if "_Img" in stem else stem
    m = re.match(r"^(.+?_Img\d+)", stem)
    view_id = m.group(1) if m else prefix
    return prefix, view_id


def collect_split_entries(zf: zipfile.ZipFile, split_name: str) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    target_token = f"/{split_name}/"
    for name in sorted(zf.namelist()):
        if not name.endswith(".png") or target_token not in name:
            continue
        parts = name.split("/")
        if len(parts) < 4:
            continue
        cls_name = parts[2]
        if cls_name not in CANONICAL_CLASSES:
            continue
        fname = parts[-1]
        src_prefix, src_view = parse_source_ids(fname)
        entries.append(
            {
                "zip_path": name,
                "filename": fname,
                "class_name": cls_name,
                "label": CANONICAL_CLASSES.index(cls_name),
                "source_radiograph": src_prefix,
                "source_view": src_view,
            }
        )
    return entries


def run_resnet_stage(cache_dir: Path, batch_size: int = 64) -> None:
    import torch
    from backend.adapters.resnet18_adapter import ResNet18Adapter
    from backend.config import load_config, resolve_project_path
    from backend.preprocessing.pipelines import preprocess_for_resnet18
    from backend.quality.analyzer import ImageQualityAnalyzer

    cfg = load_config()
    rn = ResNet18Adapter(resolve_project_path(cfg["models"]["resnet18"]["checkpoint_path"]))
    rn.load()
    assert rn.model is not None

    qa = ImageQualityAnalyzer(cfg.get("quality_thresholds", {}))

    # Hook avgpool output (512-d) cleanly without modifying backend adapter code
    captured: Dict[str, torch.Tensor] = {}

    def _hook(_mod, _inp, out):
        captured["emb"] = torch.flatten(out, 1).detach().cpu()

    handle = rn.model.avgpool.register_forward_hook(_hook)

    try:
        with zipfile.ZipFile(PROJECT_ROOT / "riawelc-rs-dataset.zip", "r") as zf:
            for split, short in (("training", "train"), ("validation", "val"), ("testing", "test")):
                out_path = cache_dir / f"{short}_rn_emb.npz"
                entries = collect_split_entries(zf, split)
                n = len(entries)
                t0 = time.time()
                print(f"[resnet_emb:{split}] {n} images...", flush=True)

                y_true = np.array([e["label"] for e in entries], dtype=np.int64)
                rn_embeddings = np.zeros((n, 512), dtype=np.float32)
                rn_logits = np.zeros((n, 4), dtype=np.float32)
                quality_metrics = np.zeros((n, 8), dtype=np.float32)
                intensity_stats = np.zeros((n, 6), dtype=np.float32)  # p05, p25, p50, p75, p95, iqr

                for start in range(0, n, batch_size):
                    end = min(start + batch_size, n)
                    batch = []
                    for idx_local, e in enumerate(entries[start:end]):
                        with Image.open(io.BytesIO(zf.read(e["zip_path"]))) as img:
                            gray = np.asarray(img.convert("L"), dtype=np.uint8)
                        q = qa.analyze(gray)
                        quality_metrics[start + idx_local] = [
                            q.blur_laplacian_var,
                            q.contrast_std,
                            q.noise_sigma,
                            q.brightness_mean,
                            float(q.resolution_min_dim),
                            q.dynamic_range_p95_p05,
                            q.dark_clipping_fraction,
                            q.bright_clipping_fraction,
                        ]
                        pcts = np.percentile(gray, [5, 25, 50, 75, 95])
                        intensity_stats[start + idx_local] = [
                            pcts[0], pcts[1], pcts[2], pcts[3], pcts[4], pcts[3] - pcts[1]
                        ]
                        batch.append(preprocess_for_resnet18(gray)[0])

                    xb = torch.stack(batch, dim=0).to(rn.device)
                    with torch.no_grad():
                        lg = rn.model(xb).detach().cpu().numpy()
                    rn_logits[start:end] = lg.astype(np.float32)
                    rn_embeddings[start:end] = captured["emb"].numpy().astype(np.float32)

                    if end % 2048 == 0 or end == n:
                        print(f"  [{split}] {end}/{n} ({time.time() - t0:.1f}s)", flush=True)

                np.savez_compressed(
                    out_path,
                    y_true=y_true,
                    rn_embeddings=rn_embeddings,
                    rn_logits=rn_logits,
                    quality_metrics=quality_metrics,
                    intensity_stats=intensity_stats,
                    filenames=np.array([e["filename"] for e in entries]),
                    zip_paths=np.array([e["zip_path"] for e in entries]),
                    source_radiographs=np.array([e["source_radiograph"] for e in entries]),
                    source_views=np.array([e["source_view"] for e in entries]),
                )
                print(f"  saved {out_path.name} in {time.time() - t0:.1f}s", flush=True)
    finally:
        handle.remove()


def run_effnet_stage(cache_dir: Path, batch_size: int = 16) -> None:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
    os.environ["OMP_NUM_THREADS"] = "4"
    sys.modules["pyarrow"] = None  # type: ignore[assignment]

    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    import cv2
    import keras
    from backend.config import load_config, resolve_project_path

    cfg = load_config()
    model_path = resolve_project_path(cfg["models"]["efficientnetb0"]["checkpoint_path"])
    model = keras.models.load_model(str(model_path), compile=False)

    gap_layer = model.get_layer("gap")
    pred_layer = model.get_layer("predictions")
    feat_model = keras.Model(inputs=model.input, outputs=gap_layer.output)
    w_dense, b_dense = pred_layer.get_weights()
    w_tf = tf.constant(w_dense, dtype=tf.float32)
    b_tf = tf.constant(b_dense, dtype=tf.float32)

    @tf.function(reduce_retracing=True)
    def infer_emb_and_logits(xb):
        feats = feat_model(xb, training=False)
        logits = tf.matmul(feats, w_tf) + b_tf
        return feats, logits

    with zipfile.ZipFile(PROJECT_ROOT / "riawelc-rs-dataset.zip", "r") as zf:
        for split, short in (("training", "train"), ("validation", "val"), ("testing", "test")):
            out_path = cache_dir / f"{short}_eff_emb.npz"
            entries = collect_split_entries(zf, split)
            n = len(entries)
            t0 = time.time()
            print(f"[effnet_emb:{split}] {n} images (batch_size={batch_size})...", flush=True)

            eff_embeddings = np.zeros((n, 1280), dtype=np.float32)
            eff_logits = np.zeros((n, 4), dtype=np.float32)

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch = []
                for e in entries[start:end]:
                    with Image.open(io.BytesIO(zf.read(e["zip_path"]))) as img:
                        gray = np.asarray(img.convert("L"), dtype=np.uint8)
                    if gray.shape != (227, 227):
                        gray = cv2.resize(gray, (227, 227), interpolation=cv2.INTER_AREA)
                    batch.append(gray.astype(np.float32)[..., None])

                xb = tf.convert_to_tensor(np.stack(batch, axis=0), dtype=tf.float32)
                feats, lg = infer_emb_and_logits(xb)
                eff_embeddings[start:end] = feats.numpy().astype(np.float32)
                eff_logits[start:end] = lg.numpy().astype(np.float32)

                if end % 2048 == 0 or end == n:
                    print(f"  [{split}] {end}/{n} ({time.time() - t0:.1f}s)", flush=True)

            np.savez_compressed(
                out_path,
                eff_embeddings=eff_embeddings,
                eff_logits=eff_logits,
            )
            print(f"  saved {out_path.name} in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["resnet", "effnet", "all"], default="all")
    args = parser.parse_args()

    cache_dir = PROJECT_ROOT / "experiments" / "domain_shift" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "all":
        for st in ("resnet", "effnet"):
            print(f"\n=== Embedding Extraction Subprocess Stage: {st} ===", flush=True)
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)
    elif args.stage == "resnet":
        run_resnet_stage(cache_dir)
    elif args.stage == "effnet":
        run_effnet_stage(cache_dir)


if __name__ == "__main__":
    main()
