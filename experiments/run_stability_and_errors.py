"""
Experiment 6 (Prediction Stability), Extended E8 Ablation (with Stability),
and Experiment 9 (Systematic Error Analysis) on RIAWELC-RS.

Runs in isolated subprocess stages (--stage resnet | effnet | eval | all)
to respect Windows PyTorch + TensorFlow memory rules.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from PIL import Image


CANONICAL_CLASSES = ["crack", "lack_of_penetration", "no_defect", "porosity"]
PERTURBATION_NAMES = [
    "contrast_mild (0.90x)",
    "noise_mild (sigma=4)",
    "blur_mild (3x3, s=0.6)",
    "brightness_mild (+12)",
]


def parse_source_ids(filename: str) -> Tuple[str, str]:
    stem = Path(filename).stem
    prefix = stem.split("_Img", 1)[0] if "_Img" in stem else stem
    m = re.match(r"^(.+?_Img\d+)", stem)
    view_id = m.group(1) if m else prefix
    return prefix, view_id


def collect_split_entries(zf: zipfile.ZipFile, split_name: str) -> List[Dict[str, Any]]:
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


def stratified_val_indices(y_val: np.ndarray, per_class: int = 100, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    chosen = []
    for c in range(len(CANONICAL_CLASSES)):
        idx = np.where(y_val == c)[0]
        pick = rng.choice(idx, size=min(per_class, len(idx)), replace=False)
        chosen.extend(sorted(pick.tolist()))
    return np.array(sorted(chosen), dtype=np.int64)


def run_resnet_stage(cache_dir: Path, batch_size: int = 64) -> None:
    import torch
    from backend.adapters.resnet18_adapter import ResNet18Adapter
    from backend.config import load_config, resolve_project_path
    from backend.decision_engine.stability import generate_mild_perturbations
    from backend.preprocessing.pipelines import preprocess_for_resnet18

    cfg = load_config()
    rn = ResNet18Adapter(resolve_project_path(cfg["models"]["resnet18"]["checkpoint_path"]))
    rn.load()
    val_cache = np.load(PROJECT_ROOT / "experiments" / "baseline" / "cache" / "validation_cache.npz", allow_pickle=False)
    val_sub_idx = stratified_val_indices(val_cache["y_true"], per_class=100, seed=42)

    with zipfile.ZipFile(PROJECT_ROOT / "riawelc-rs-dataset.zip", "r") as zf:
        for split, subset_idx in (("validation", val_sub_idx), ("testing", None)):
            entries = collect_split_entries(zf, split)
            if subset_idx is not None:
                entries = [entries[int(i)] for i in subset_idx]
            n = len(entries)
            t0 = time.time()
            print(f"[stability:resnet:{split}] {n} images x 4 perturbations...", flush=True)
            rn_logits = np.zeros((n, 4, 4), dtype=np.float32)

            batch_tensors: List[torch.Tensor] = []
            batch_coords: List[Tuple[int, int]] = []

            def flush() -> None:
                if not batch_tensors:
                    return
                xb = torch.cat(batch_tensors, dim=0).to(rn.device)
                with torch.no_grad():
                    lg = rn.model(xb).detach().cpu().numpy()
                for k, (idx_img, idx_p) in enumerate(batch_coords):
                    rn_logits[idx_img, idx_p] = lg[k]
                batch_tensors.clear()
                batch_coords.clear()

            for i, e in enumerate(entries):
                raw = zf.read(e["zip_path"])
                with Image.open(io.BytesIO(raw)) as img:
                    gray = np.asarray(img.convert("L"), dtype=np.uint8)
                perts = generate_mild_perturbations(gray, seed=42 + i)
                for p_idx, (_pname, p_gray) in enumerate(perts):
                    batch_tensors.append(preprocess_for_resnet18(p_gray))
                    batch_coords.append((i, p_idx))
                    if len(batch_tensors) >= batch_size:
                        flush()
                if (i + 1) % 500 == 0:
                    print(f"  processed {i + 1}/{n} ({time.time() - t0:.1f}s)", flush=True)
            flush()

            out_name = "rn_val_stab.npz" if split == "validation" else "rn_test_stab.npz"
            save_kwargs = {"rn_logits": rn_logits}
            if subset_idx is not None:
                save_kwargs["val_indices"] = subset_idx
            np.savez_compressed(cache_dir / out_name, **save_kwargs)
            print(f"[stability:resnet:{split}] saved in {time.time() - t0:.1f}s", flush=True)


def run_effnet_stage(cache_dir: Path, batch_size: int = 8) -> None:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
    os.environ["OMP_NUM_THREADS"] = "1"
    sys.modules["pyarrow"] = None

    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(1)

    import keras
    import cv2  # noqa: F401
    from backend.config import load_config, resolve_project_path
    from backend.decision_engine.stability import generate_mild_perturbations

    cfg = load_config()
    model_path = resolve_project_path(cfg["models"]["efficientnetb0"]["checkpoint_path"])
    model = keras.models.load_model(str(model_path), compile=False)

    # Precompute logits directly via feature_extractor + dense weights matching EfficientNetAdapter
    gap_layer = model.get_layer("gap")
    pred_layer = model.get_layer("predictions")
    feat_model = keras.Model(inputs=model.input, outputs=gap_layer.output)
    w_dense, b_dense = pred_layer.get_weights()
    w_tf = tf.constant(w_dense, dtype=tf.float32)
    b_tf = tf.constant(b_dense, dtype=tf.float32)

    @tf.function(reduce_retracing=True)
    def infer_logits(xb):
        feats = feat_model(xb, training=False)
        return tf.matmul(feats, w_tf) + b_tf

    val_cache = np.load(PROJECT_ROOT / "experiments" / "baseline" / "cache" / "validation_cache.npz", allow_pickle=False)
    val_sub_idx = stratified_val_indices(val_cache["y_true"], per_class=100, seed=42)

    with zipfile.ZipFile(PROJECT_ROOT / "riawelc-rs-dataset.zip", "r") as zf:
        for split, subset_idx in (("validation", val_sub_idx), ("testing", None)):
            entries = collect_split_entries(zf, split)
            if subset_idx is not None:
                entries = [entries[int(i)] for i in subset_idx]
            n = len(entries)
            t0 = time.time()
            print(f"[stability:effnet:{split}] {n} images x 4 perturbations...", flush=True)
            eff_logits = np.zeros((n, 4, 4), dtype=np.float32)

            batch_imgs: List[np.ndarray] = []
            batch_coords: List[Tuple[int, int]] = []

            def flush() -> None:
                if not batch_imgs:
                    return
                xb = tf.convert_to_tensor(np.stack(batch_imgs, axis=0), dtype=tf.float32)
                lg = infer_logits(xb).numpy()
                for k, (idx_img, idx_p) in enumerate(batch_coords):
                    eff_logits[idx_img, idx_p] = lg[k]
                batch_imgs.clear()
                batch_coords.clear()

            for i, e in enumerate(entries):
                raw = zf.read(e["zip_path"])
                with Image.open(io.BytesIO(raw)) as img:
                    gray = np.asarray(img.convert("L"), dtype=np.uint8)
                perts = generate_mild_perturbations(gray, seed=42 + i)
                for p_idx, (_pname, p_gray) in enumerate(perts):
                    # Exact EfficientNet preprocessing: 227x227 grayscale [0,255] float32 (227,227,1)
                    if p_gray.shape != (227, 227):
                        p_gray = cv2.resize(p_gray, (227, 227), interpolation=cv2.INTER_AREA)
                    batch_imgs.append(p_gray.astype(np.float32)[..., None])
                    batch_coords.append((i, p_idx))
                    if len(batch_imgs) >= batch_size:
                        flush()
                if (i + 1) % 400 == 0:
                    print(f"  processed {i + 1}/{n} ({time.time() - t0:.1f}s)", flush=True)
            flush()

            out_name = "eff_val_stab.npz" if split == "validation" else "eff_test_stab.npz"
            save_kwargs = {"eff_logits": eff_logits}
            if subset_idx is not None:
                save_kwargs["val_indices"] = subset_idx
            np.savez_compressed(cache_dir / out_name, **save_kwargs)
            print(f"[stability:effnet:{split}] saved in {time.time() - t0:.1f}s", flush=True)


def evaluate_all(cache_dir: Path) -> None:
    from sklearn.metrics import accuracy_score, f1_score

    from backend.calibration.manager import CalibrationManager, apply_temperature
    from backend.config import load_config
    from backend.decision_engine.disagreement import jensen_shannon_divergence, probability_margin, shannon_entropy
    from backend.decision_engine.stability import PerturbationStabilityAnalyzer

    cfg = load_config()
    base_cache_dir = PROJECT_ROOT / "experiments" / "baseline" / "cache"
    val = np.load(base_cache_dir / "validation_cache.npz", allow_pickle=False)
    tst = np.load(base_cache_dir / "testing_cache.npz", allow_pickle=False)

    rn_val_s = np.load(cache_dir / "rn_val_stab.npz", allow_pickle=False)
    eff_val_s = np.load(cache_dir / "eff_val_stab.npz", allow_pickle=False)
    rn_tst_s = np.load(cache_dir / "rn_test_stab.npz", allow_pickle=False)
    eff_tst_s = np.load(cache_dir / "eff_test_stab.npz", allow_pickle=False)

    cal_cfg = cfg["calibration"]
    T_rn = float(cal_cfg["resnet18_temperature"])
    T_eff = float(cal_cfg["efficientnetb0_temperature"])
    cal_mgr = CalibrationManager(resnet18_temperature=T_rn, efficientnetb0_temperature=T_eff, calibrated=True)

    stab_cfg = cfg.get("stability", {"max_flip_rate": 0.25, "max_mean_jsd": 0.06})
    analyzer = PerturbationStabilityAnalyzer(
        max_flip_rate=float(stab_cfg["max_flip_rate"]),
        max_mean_jsd=float(stab_cfg["max_mean_jsd"]),
    )

    # Helper to compute stability arrays for a split
    def compute_stability_arrays(
        orig_rn_lg: np.ndarray,
        orig_eff_lg: np.ndarray,
        pert_rn_lg: np.ndarray,
        pert_eff_lg: np.ndarray,
    ):
        p_rn0 = cal_mgr.calibrate_resnet18(orig_rn_lg)
        p_eff0 = cal_mgr.calibrate_efficientnet(orig_eff_lg)
        n = len(orig_rn_lg)

        labels = []
        flip_rates = np.zeros(n, dtype=np.float64)
        mean_jsds = np.zeros(n, dtype=np.float64)
        scores = np.zeros(n, dtype=np.float64)
        is_stable = np.zeros(n, dtype=bool)
        per_pert_flips = np.zeros((n, 4), dtype=bool)

        for i in range(n):
            pr_i = apply_temperature(pert_rn_lg[i], T_rn)
            pe_i = apply_temperature(pert_eff_lg[i], T_eff)
            res = analyzer.evaluate_from_probs(p_rn0[i], p_eff0[i], PERTURBATION_NAMES, pr_i, pe_i)
            labels.append(res.stability_label)
            flip_rates[i] = res.label_flip_rate
            mean_jsds[i] = res.mean_jsd_from_original
            scores[i] = res.stability_score
            is_stable[i] = res.is_stable
            for p_idx, d in enumerate(res.perturbations):
                per_pert_flips[i, p_idx] = bool(d["flipped"])

        return {
            "p_rn": p_rn0,
            "p_eff": p_eff0,
            "labels": np.array(labels),
            "flip_rates": flip_rates,
            "mean_jsds": mean_jsds,
            "scores": scores,
            "is_stable": is_stable,
            "per_pert_flips": per_pert_flips,
        }

    # 1. Validation stability check (N=400 stratified)
    v_idx = rn_val_s["val_indices"]
    y_val_sub = val["y_true"][v_idx]
    val_res = compute_stability_arrays(
        val["rn_logits"][v_idx],
        val["eff_logits"][v_idx],
        rn_val_s["rn_logits"],
        eff_val_s["eff_logits"],
    )
    p_val_cons = 0.5 * (val_res["p_rn"] + val_res["p_eff"])
    val_correct = p_val_cons.argmax(axis=1) == y_val_sub

    # 2. Test stability (N=2,729)
    y_test = tst["y_true"]
    test_res = compute_stability_arrays(
        tst["rn_logits"],
        tst["eff_logits"],
        rn_tst_s["rn_logits"],
        eff_tst_s["eff_logits"],
    )
    p_rn = test_res["p_rn"]
    p_eff = test_res["p_eff"]
    p_cons = 0.5 * (p_rn + p_eff)
    pred_rn = p_rn.argmax(axis=1)
    pred_eff = p_eff.argmax(axis=1)
    pred_cons = p_cons.argmax(axis=1)
    correct = pred_cons == y_test

    tier_summary = {}
    for tier in ("stable", "moderate", "unstable"):
        m = test_res["labels"] == tier
        cnt = int(np.sum(m))
        err = float(1.0 - np.mean(correct[m])) if cnt > 0 else None
        tier_summary[tier] = {
            "count": cnt,
            "fraction": round(cnt / len(y_test), 5),
            "error_rate": round(err, 5) if err is not None else None,
            "accuracy": round(1.0 - err, 5) if err is not None else None,
        }

    per_class_stab = {}
    for c_idx, cname in enumerate(CANONICAL_CLASSES):
        m = y_test == c_idx
        per_class_stab[cname] = {
            "n_samples": int(np.sum(m)),
            "mean_stability_score": round(float(np.mean(test_res["scores"][m])), 5),
            "mean_flip_rate": round(float(np.mean(test_res["flip_rates"][m])), 5),
            "mean_jsd_from_original": round(float(np.mean(test_res["mean_jsds"][m])), 5),
            "unstable_or_moderate_rate": round(float(np.mean(~test_res["is_stable"][m])), 5),
        }

    per_pert_summary = []
    for p_idx, pname in enumerate(PERTURBATION_NAMES):
        flips_p = test_res["per_pert_flips"][:, p_idx]
        per_pert_summary.append(
            {
                "perturbation": pname,
                "consensus_flip_rate": round(float(np.mean(flips_p)), 5),
                "flip_count": int(np.sum(flips_p)),
                "error_rate_when_flipped": round(float(1.0 - np.mean(correct[flips_p])), 5) if np.sum(flips_p) > 0 else None,
            }
        )

    stability_out = {
        "experiment": "Experiment 6: Perturbation Prediction Stability",
        "thresholds": {
            "max_flip_rate": analyzer.max_flip_rate,
            "max_mean_jsd": analyzer.max_mean_jsd,
        },
        "validation_probe": {
            "n_samples": int(len(y_val_sub)),
            "stable_count": int(np.sum(val_res["is_stable"])),
            "unstable_or_moderate_count": int(np.sum(~val_res["is_stable"])),
            "accuracy_when_stable": round(float(np.mean(val_correct[val_res["is_stable"]])), 5),
            "accuracy_when_unstable": round(float(np.mean(val_correct[~val_res["is_stable"]])), 5) if np.sum(~val_res["is_stable"]) > 0 else None,
        },
        "test_summary": {
            "n_total": int(len(y_test)),
            "passed_stability_gate": int(np.sum(test_res["is_stable"])),
            "flagged_unstable_or_moderate": int(np.sum(~test_res["is_stable"])),
            "error_rate_passed_stability": round(float(1.0 - np.mean(correct[test_res["is_stable"]])), 5),
            "error_rate_flagged_instability": round(float(1.0 - np.mean(correct[~test_res["is_stable"]])), 5) if np.sum(~test_res["is_stable"]) > 0 else None,
            "mean_stability_score_correct": round(float(np.mean(test_res["scores"][correct])), 5),
            "mean_stability_score_incorrect": round(float(np.mean(test_res["scores"][~correct])), 5),
            "mean_flip_rate_correct": round(float(np.mean(test_res["flip_rates"][correct])), 5),
            "mean_flip_rate_incorrect": round(float(np.mean(test_res["flip_rates"][~correct])), 5),
            "mean_jsd_correct": round(float(np.mean(test_res["mean_jsds"][correct])), 5),
            "mean_jsd_incorrect": round(float(np.mean(test_res["mean_jsds"][~correct])), 5),
            "tier_breakdown": tier_summary,
        },
        "per_true_class": per_class_stab,
        "per_perturbation": per_pert_summary,
    }

    stab_dir = PROJECT_ROOT / "experiments" / "stability"
    stab_dir.mkdir(parents=True, exist_ok=True)
    (stab_dir / "stability_results.json").write_text(json.dumps(stability_out, indent=2), encoding="utf-8")

    # 3. Extended E8 Ablation integrating Stability into QGSE
    from experiments.run_experiments import classify_quality_array

    with open(PROJECT_ROOT / "experiments" / "selective_prediction" / "qgse_evaluation.json", encoding="utf-8") as f:
        qgse_eval = json.load(f)

    qt = cfg["quality_thresholds"]
    q_labels_tst = classify_quality_array(tst["quality_metrics"], qt)
    q_pass = ~((q_labels_tst == "Poor") | (q_labels_tst == "Uncertain"))

    qg = cfg["qgse"]
    conf_cons = np.max(p_cons, axis=1)
    marg_cons = probability_margin(p_cons)
    ent_cons = shannon_entropy(p_cons)
    agree = pred_rn == pred_eff
    jsd = jensen_shannon_divergence(p_rn, p_eff)

    unc_pass = (
        (conf_cons >= float(qg["min_calibrated_confidence"]))
        & (marg_cons >= float(qg["min_probability_margin"]))
        & (ent_cons <= float(qg["max_predictive_entropy"]))
    )
    agree_pass = agree & (jsd <= float(qg["max_js_divergence"]))

    u_tst = tst["unet_stats"]  # [fg_area, peak, mean, p95, cc]
    strong_seg = (u_tst[:, 0] >= float(qg["unet_foreground_area_threshold"]) * 2.5) & (u_tst[:, 1] >= 0.80)
    unet_consistent = ~((pred_cons == 2) & strong_seg)

    def eval_mask(label: str, accepted_mask: np.ndarray) -> Dict[str, Any]:
        n_tot = len(y_test)
        n_acc = int(np.sum(accepted_mask))
        n_rev = n_tot - n_acc
        acc = float(accuracy_score(y_test[accepted_mask], pred_cons[accepted_mask])) if n_acc > 0 else 0.0
        mf1 = float(f1_score(y_test[accepted_mask], pred_cons[accepted_mask], average="macro", zero_division=0)) if n_acc > 0 else 0.0
        true_def = y_test != 2
        pred_nodef = pred_cons == 2
        miss_den = int(np.sum(accepted_mask & true_def))
        miss_num = int(np.sum(accepted_mask & true_def & pred_nodef))
        return {
            "variant": label,
            "n_total": n_tot,
            "n_accepted": n_acc,
            "n_review": n_rev,
            "coverage": round(n_acc / n_tot, 5),
            "review_rate": round(n_rev / n_tot, 5),
            "accepted_accuracy": round(acc, 5),
            "accepted_error_rate": round(1.0 - acc, 5),
            "accepted_macro_f1": round(mf1, 5),
            "defect_miss_rate": round(miss_num / miss_den, 5) if miss_den > 0 else 0.0,
        }

    # Keep variants 1..5 and replace/append 6 & 7
    base_variants = [v for v in qgse_eval["ablation_table"] if v["variant"].startswith(("1.", "2.", "3.", "4.", "5."))]
    mask_cal_stab = q_pass & unc_pass & test_res["is_stable"]
    mask_complete = q_pass & unc_pass & agree_pass & unet_consistent & test_res["is_stable"]

    v6 = eval_mask("6. + Quality + Calibrated Uncertainty + Stability", mask_cal_stab)
    v7 = eval_mask("7. Complete WeldSight-Q Reliability (Q + Calib + Agree + Stability + U-Net)", mask_complete)
    qgse_eval["ablation_table"] = base_variants + [v6, v7]
    qgse_eval["complete_reliability_test_summary"] = v7

    (PROJECT_ROOT / "experiments" / "selective_prediction" / "qgse_evaluation.json").write_text(
        json.dumps(qgse_eval, indent=2), encoding="utf-8"
    )

    # 4. Experiment 9: Systematic Error Analysis (N=2,729 Test)
    filenames = tst["filenames"]
    src_rads = tst["source_radiographs"]

    def make_sample_row(idx: int) -> Dict[str, Any]:
        return {
            "filename": str(filenames[idx]),
            "source_radiograph": str(src_rads[idx]),
            "true_class": CANONICAL_CLASSES[int(y_test[idx])],
            "resnet18_pred": CANONICAL_CLASSES[int(pred_rn[idx])],
            "efficientnetb0_pred": CANONICAL_CLASSES[int(pred_eff[idx])],
            "consensus_pred": CANONICAL_CLASSES[int(pred_cons[idx])],
            "consensus_confidence": round(float(conf_cons[idx]), 4),
            "js_divergence": round(float(jsd[idx]), 4),
            "stability_label": str(test_res["labels"][idx]),
            "stability_flip_rate": round(float(test_res["flip_rates"][idx]), 2),
            "quality_gate_passed": bool(q_pass[idx]),
            "flagged_for_human_review": bool(~mask_complete[idx]),
        }

    # Confusion pair counts on incorrect consensus predictions
    wrong_idx = np.where(~correct)[0]
    confusion_pairs: Dict[str, int] = {}
    for idx in wrong_idx:
        key = f"{CANONICAL_CLASSES[int(y_test[idx])]} -> {CANONICAL_CLASSES[int(pred_cons[idx])]}"
        confusion_pairs[key] = confusion_pairs.get(key, 0) + 1
    sorted_pairs = [{"pair": k, "count": v} for k, v in sorted(confusion_pairs.items(), key=lambda kv: -kv[1])]

    high_conf_err_idx = np.where((~correct) & (conf_cons >= 0.75))[0]
    disagree_idx = np.where(~agree)[0]
    unstable_idx = np.where(~test_res["is_stable"])[0]
    low_q_idx = np.where(~q_pass)[0]
    correct_idx = np.where(correct)[0]

    # Pick up to 5 diverse examples per category (sorted by worst confidence/severity)
    err_analysis = {
        "experiment": "Experiment 9: Systematic Test Error Analysis",
        "n_test": int(len(y_test)),
        "categories": {
            "correct_predictions": {
                "count": int(len(correct_idx)),
                "rate": round(len(correct_idx) / len(y_test), 5),
                "examples": [make_sample_row(int(i)) for i in correct_idx[:5]],
            },
            "incorrect_predictions": {
                "count": int(len(wrong_idx)),
                "rate": round(len(wrong_idx) / len(y_test), 5),
                "top_confusion_pairs": sorted_pairs[:6],
                "human_review_caught_count": int(np.sum(~mask_complete[wrong_idx])),
                "examples": [make_sample_row(int(i)) for i in wrong_idx[:5]],
            },
            "high_confidence_errors": {
                "definition": "Consensus calibrated confidence >= 0.75 while prediction != true class",
                "count": int(len(high_conf_err_idx)),
                "rate_of_all_errors": round(len(high_conf_err_idx) / max(1, len(wrong_idx)), 5),
                "human_review_caught_count": int(np.sum(~mask_complete[high_conf_err_idx])),
                "examples": [make_sample_row(int(i)) for i in high_conf_err_idx[np.argsort(-conf_cons[high_conf_err_idx])][:5]],
            },
            "model_disagreement": {
                "count": int(len(disagree_idx)),
                "rate": round(len(disagree_idx) / len(y_test), 5),
                "error_rate_within_group": round(float(1.0 - np.mean(correct[disagree_idx])), 5) if len(disagree_idx) > 0 else 0.0,
                "examples": [make_sample_row(int(i)) for i in disagree_idx[np.argsort(-jsd[disagree_idx])][:5]],
            },
            "unstable_predictions": {
                "definition": "Stability check failed (moderate or unstable under mild perturbations)",
                "count": int(len(unstable_idx)),
                "rate": round(len(unstable_idx) / len(y_test), 5),
                "error_rate_within_group": round(float(1.0 - np.mean(correct[unstable_idx])), 5) if len(unstable_idx) > 0 else 0.0,
                "examples": [make_sample_row(int(i)) for i in unstable_idx[np.argsort(-test_res["flip_rates"][unstable_idx])][:5]],
            },
            "low_quality_inputs": {
                "definition": "Image quality tier classified as Uncertain or Poor",
                "count": int(len(low_q_idx)),
                "rate": round(len(low_q_idx) / len(y_test), 5),
                "error_rate_within_group": round(float(1.0 - np.mean(correct[low_q_idx])), 5) if len(low_q_idx) > 0 else 0.0,
                "examples": [make_sample_row(int(i)) for i in low_q_idx[:5]],
            },
        },
    }

    (PROJECT_ROOT / "experiments" / "baseline" / "error_analysis.json").write_text(
        json.dumps(err_analysis, indent=2), encoding="utf-8"
    )
    print("Saved stability_results.json, updated qgse_evaluation.json, and error_analysis.json.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["resnet", "effnet", "eval", "all"], default="all")
    args = parser.parse_args()

    cache_dir = PROJECT_ROOT / "experiments" / "stability" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "all":
        for st in ("resnet", "effnet", "eval"):
            print(f"\n=== Stability & Error Subprocess Stage: {st} ===", flush=True)
            subprocess.run([sys.executable, __file__, "--stage", st], check=True)
    elif args.stage == "resnet":
        run_resnet_stage(cache_dir)
    elif args.stage == "effnet":
        run_effnet_stage(cache_dir)
    elif args.stage == "eval":
        evaluate_all(cache_dir)


if __name__ == "__main__":
    main()
