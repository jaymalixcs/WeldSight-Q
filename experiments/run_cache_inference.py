"""
Memory-safe sequential inference caching for RIAWELC-RS validation (3,572) & testing (2,729).

Supports --stage {resnet_quality, effnet, unet, merge, all} so each framework/model
runs in an isolated process with minimal peak RAM.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image

from backend.adapters.resnet18_adapter import CANONICAL_CLASSES
from backend.config import load_config, resolve_project_path
from backend.preprocessing.pipelines import (
    preprocess_for_efficientnet,
    preprocess_for_resnet18,
    preprocess_for_unet,
)
from backend.quality.analyzer import ImageQualityAnalyzer


def parse_source_ids(filename: str) -> Tuple[str, str]:
    stem = Path(filename).stem
    prefix = stem.split("_Img", 1)[0] if "_Img" in stem else stem
    m = re.match(r"^(.+?_Img\d+)", stem)
    view_id = m.group(1) if m else prefix
    return prefix, view_id


def collect_split_entries(zf: zipfile.ZipFile, split_name: str) -> List[Dict]:
    entries = []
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


def run_resnet_and_quality(cache_dir: Path, batch_size: int = 64) -> None:
    import torch
    from backend.adapters.resnet18_adapter import ResNet18Adapter

    cfg = load_config()
    rn = ResNet18Adapter(resolve_project_path(cfg["models"]["resnet18"]["checkpoint_path"]))
    rn.load()
    qa = ImageQualityAnalyzer(cfg.get("quality_thresholds", {}))

    with zipfile.ZipFile(PROJECT_ROOT / "riawelc-rs-dataset.zip", "r") as zf:
        for split in ("validation", "testing"):
            entries = collect_split_entries(zf, split)
            n = len(entries)
            t0 = time.time()
            print(f"[resnet_quality:{split}] {n} images...", flush=True)
            y_true = np.array([e["label"] for e in entries], dtype=np.int64)
            rn_logits = np.zeros((n, 4), dtype=np.float64)
            rn_probs = np.zeros((n, 4), dtype=np.float64)
            quality_metrics = np.zeros((n, 8), dtype=np.float64)

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                rn_batch = []
                for idx_local, e in enumerate(entries[start:end]):
                    with Image.open(io.BytesIO(zf.read(e["zip_path"]))) as img:
                        gray = np.asarray(img.convert("L"), dtype=np.uint8)
                        q = qa.analyze(gray)
                        quality_metrics[start + idx_local] = [
                            q.blur_laplacian_var, q.contrast_std, q.noise_sigma, q.brightness_mean,
                            float(q.resolution_min_dim), q.dynamic_range_p95_p05,
                            q.dark_clipping_fraction, q.bright_clipping_fraction,
                        ]
                        rn_batch.append(preprocess_for_resnet18(gray)[0])
                l_rn, p_rn = rn.predict_batch(torch.stack(rn_batch, dim=0))
                rn_logits[start:end] = l_rn
                rn_probs[start:end] = p_rn
                if end % 1024 == 0 or end == n:
                    print(f"  [{split}] {end}/{n} ({time.time()-t0:.1f}s)", flush=True)

            np.savez_compressed(
                cache_dir / f"{split}_part_rn_q.npz",
                y_true=y_true,
                rn_logits=rn_logits,
                rn_probs=rn_probs,
                quality_metrics=quality_metrics,
                filenames=np.array([e["filename"] for e in entries]),
                zip_paths=np.array([e["zip_path"] for e in entries]),
                source_radiographs=np.array([e["source_radiograph"] for e in entries]),
                source_views=np.array([e["source_view"] for e in entries]),
            )


def run_effnet(cache_dir: Path, batch_size: int = 16) -> None:
    from backend.adapters.efficientnet_adapter import EfficientNetAdapter

    cfg = load_config()
    eff = EfficientNetAdapter(resolve_project_path(cfg["models"]["efficientnetb0"]["checkpoint_path"]))
    eff.load()

    with zipfile.ZipFile(PROJECT_ROOT / "riawelc-rs-dataset.zip", "r") as zf:
        for split in ("validation", "testing"):
            entries = collect_split_entries(zf, split)
            n = len(entries)
            t0 = time.time()
            print(f"[effnet:{split}] {n} images...", flush=True)
            eff_logits = np.zeros((n, 4), dtype=np.float64)
            eff_probs = np.zeros((n, 4), dtype=np.float64)

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch = []
                for e in entries[start:end]:
                    with Image.open(io.BytesIO(zf.read(e["zip_path"]))) as img:
                        gray = np.asarray(img.convert("L"), dtype=np.uint8)
                        batch.append(preprocess_for_efficientnet(gray)[0])
                l_eff, p_eff = eff.predict_batch(np.stack(batch, axis=0), batch_size=batch_size)
                eff_logits[start:end] = l_eff
                eff_probs[start:end] = p_eff
                if end % 1024 == 0 or end == n:
                    print(f"  [{split}] {end}/{n} ({time.time()-t0:.1f}s)", flush=True)

            np.savez_compressed(cache_dir / f"{split}_part_eff.npz", eff_logits=eff_logits, eff_probs=eff_probs)


def run_unet(cache_dir: Path, batch_size: int = 8) -> None:
    from backend.adapters.unet_adapter import UNetSegmentationAdapter

    cfg = load_config()
    unet = UNetSegmentationAdapter(resolve_project_path(cfg["models"]["unet"]["checkpoint_path"]))
    unet.load()

    with zipfile.ZipFile(PROJECT_ROOT / "riawelc-rs-dataset.zip", "r") as zf:
        for split in ("validation", "testing"):
            entries = collect_split_entries(zf, split)
            n = len(entries)
            t0 = time.time()
            print(f"[unet:{split}] {n} images...", flush=True)
            unet_stats = np.zeros((n, 5), dtype=np.float64)

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                batch = []
                for e in entries[start:end]:
                    with Image.open(io.BytesIO(zf.read(e["zip_path"]))) as img:
                        gray = np.asarray(img.convert("L"), dtype=np.uint8)
                        batch.append(preprocess_for_unet(gray)[0])
                seg_maps = unet.predict_batch(np.stack(batch, axis=0), batch_size=batch_size)
                for idx_local in range(end - start):
                    s = unet.summarize_prob_map(seg_maps[idx_local], threshold=0.5)
                    unet_stats[start + idx_local] = [
                        s["foreground_area_fraction"], s["peak_probability"], s["mean_probability"],
                        s["p95_probability"], float(s["connected_components"]),
                    ]
                if end % 512 == 0 or end == n:
                    print(f"  [{split}] {end}/{n} ({time.time()-t0:.1f}s)", flush=True)

            np.savez_compressed(cache_dir / f"{split}_part_unet.npz", unet_stats=unet_stats)


def merge_parts(cache_dir: Path) -> None:
    for split in ("validation", "testing"):
        p_rn = np.load(cache_dir / f"{split}_part_rn_q.npz", allow_pickle=False)
        p_eff = np.load(cache_dir / f"{split}_part_eff.npz", allow_pickle=False)
        p_un = np.load(cache_dir / f"{split}_part_unet.npz", allow_pickle=False)
        merged = {k: p_rn[k] for k in p_rn.files}
        merged["eff_logits"] = p_eff["eff_logits"]
        merged["eff_probs"] = p_eff["eff_probs"]
        merged["unet_stats"] = p_un["unet_stats"]
        np.savez_compressed(cache_dir / f"{split}_cache.npz", **merged)
        print(f"Merged {split}_cache.npz ({len(merged['y_true'])} samples)", flush=True)

    meta = {
        "classes": CANONICAL_CLASSES,
        "quality_columns": [
            "blur_laplacian_var", "contrast_std", "noise_sigma", "brightness_mean",
            "resolution_min_dim", "dynamic_range_p95_p05", "dark_clipping_fraction", "bright_clipping_fraction",
        ],
        "unet_columns": [
            "foreground_area_fraction", "peak_probability", "mean_probability",
            "p95_probability", "connected_components",
        ],
    }
    with open(cache_dir / "cache_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", default="all", choices=["resnet_quality", "effnet", "unet", "merge", "all"])
    args = parser.parse_args()

    cache_dir = PROJECT_ROOT / "experiments" / "baseline" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "all":
        for st in ("resnet_quality", "effnet", "unet", "merge"):
            print(f"=== Subprocess stage: {st} ===", flush=True)
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)
    elif args.stage == "resnet_quality":
        run_resnet_and_quality(cache_dir)
    elif args.stage == "effnet":
        run_effnet(cache_dir)
    elif args.stage == "unet":
        run_unet(cache_dir)
    elif args.stage == "merge":
        merge_parts(cache_dir)


if __name__ == "__main__":
    main()
