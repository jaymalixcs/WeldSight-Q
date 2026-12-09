"""
WeldSight-Q Research Experiments Runner (E1, E2, E3, E4, E6, E7, E8).

Strict Data-Split Hygiene:
  - Validation cache (N=3,572) is used ONLY to:
      1. Inspect clean quality metric distributions and calibrate Quality thresholds.
      2. Fit Temperature Scaling parameters (T_resnet18, T_efficientnetb0).
      3. Select QGSE selective-decision thresholds via validation risk-coverage trade-off.
  - Testing cache (N=2,729; 6 source radiographs) is evaluated ONCE after freezing all parameters.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)

from backend.adapters.resnet18_adapter import CANONICAL_CLASSES
from backend.calibration.manager import (
    CalibrationManager,
    apply_temperature,
    compute_calibration_metrics,
)
from backend.config import load_config, save_config
from backend.decision_engine.disagreement import (
    jensen_shannon_divergence,
    probability_margin,
    shannon_entropy,
)
from backend.quality.analyzer import ImageQualityAnalyzer


def compute_classifier_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    y_pred = probs.argmax(axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    wp, wr, wf1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    rep = classification_report(
        y_true, y_pred, labels=[0, 1, 2, 3], target_names=CANONICAL_CLASSES, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist()
    per_class = {
        c: {
            "precision": round(float(rep[c]["precision"]), 5),
            "recall": round(float(rep[c]["recall"]), 5),
            "f1": round(float(rep[c]["f1-score"]), 5),
            "support": int(rep[c]["support"]),
        }
        for c in CANONICAL_CLASSES
    }
    return {
        "accuracy": round(acc, 5),
        "balanced_accuracy": round(bacc, 5),
        "macro_precision": round(float(mp), 5),
        "macro_recall": round(float(mr), 5),
        "macro_f1": round(float(mf1), 5),
        "weighted_precision": round(float(wp), 5),
        "weighted_recall": round(float(wr), 5),
        "weighted_f1": round(float(wf1), 5),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def derive_quality_thresholds_from_validation(
    val_q: np.ndarray,
    val_y: np.ndarray,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Establish quality thresholds from clean validation statistics + controlled
    degradations on 300 validation samples (without touching test data).
    """
    # val_q columns: [blur, contrast, noise, brightness, resolution, dyn_range, dark_clip, bright_clip]
    blur = val_q[:, 0]
    contrast = val_q[:, 1]
    noise = val_q[:, 2]
    brightness = val_q[:, 3]
    clip_total = val_q[:, 6] + val_q[:, 7]

    def pct_stats(arr: np.ndarray) -> Dict[str, float]:
        return {
            "p01": round(float(np.percentile(arr, 1)), 4),
            "p05": round(float(np.percentile(arr, 5)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "p99": round(float(np.percentile(arr, 99)), 4),
        }

    per_class_stats = {}
    for i, c in enumerate(CANONICAL_CLASSES):
        m = val_y == i
        per_class_stats[c] = {
            "blur": pct_stats(blur[m]),
            "contrast": pct_stats(contrast[m]),
            "noise": pct_stats(noise[m]),
            "brightness": pct_stats(brightness[m]),
        }

    # Measure controlled degradation responses on 240 validation images (60/class)
    zip_path = PROJECT_ROOT / "riawelc-rs-dataset.zip"
    qa_probe = ImageQualityAnalyzer()
    deg_samples = {"blur_k5": [], "noise_s15": [], "contrast_035": [], "bright_shift": []}
    with zipfile.ZipFile(zip_path, "r") as zf:
        picked = {c: [] for c in CANONICAL_CLASSES}
        for n in sorted(zf.namelist()):
            if n.endswith(".png") and "/validation/" in n:
                cls = n.split("/")[2]
                if cls in picked and len(picked[cls]) < 60:
                    picked[cls].append(n)
        for c in CANONICAL_CLASSES:
            for n in picked[c]:
                with Image.open(io.BytesIO(zf.read(n))) as img:
                    g = np.asarray(img.convert("L"), dtype=np.uint8)
                g_blur = cv2.GaussianBlur(g, (5, 5), 1.5)
                deg_samples["blur_k5"].append(qa_probe.analyze(g_blur).blur_laplacian_var)
                rng = np.random.default_rng(123)
                g_noise = np.clip(g.astype(np.float32) + rng.normal(0, 15.0, g.shape), 0, 255).astype(np.uint8)
                deg_samples["noise_s15"].append(qa_probe.analyze(g_noise).noise_sigma)
                g_con = np.clip((g.astype(np.float32) - g.mean()) * 0.35 + g.mean(), 0, 255).astype(np.uint8)
                deg_samples["contrast_035"].append(qa_probe.analyze(g_con).contrast_std)

    # Principled thresholds:
    # Set Poor thresholds just below clean validation p01 (or above p99 for noise/clipping),
    # and Acceptable thresholds around clean validation p02-p05 / midpoint toward degraded distribution,
    # ensuring >= 95% of clean validation radiographs (including low-texture no_defect patches) are Good/Acceptable.
    blur_poor = round(max(4.0, float(np.percentile(blur, 1)) * 0.65), 2)
    blur_acc = round(max(blur_poor + 4.0, float(np.percentile(blur, 5)) * 0.90), 2)

    contrast_poor = round(max(1.5, float(np.percentile(contrast, 1)) * 0.70), 2)
    contrast_acc = round(max(contrast_poor + 1.0, float(np.percentile(contrast, 5)) * 0.95), 2)

    noise_acc = round(max(3.0, float(np.percentile(noise, 95)) * 1.25), 2)
    noise_poor = round(max(noise_acc + 3.0, float(np.median(deg_samples["noise_s15"])) * 0.85), 2)

    bright_low = round(max(15.0, float(np.percentile(brightness, 1)) * 0.75), 2)
    bright_high = round(min(240.0, float(np.percentile(brightness, 99)) * 1.08), 2)
    clip_poor = round(max(0.10, float(np.percentile(clip_total, 99)) + 0.05), 3)

    thresholds = {
        "source": "RIAWELC-RS validation split (N=3,572) + validation degradation probe (N=240)",
        "min_resolution": 112,
        "blur_laplacian_var_poor": blur_poor,
        "blur_laplacian_var_acceptable": blur_acc,
        "contrast_std_poor": contrast_poor,
        "contrast_std_acceptable": contrast_acc,
        "noise_sigma_poor": noise_poor,
        "noise_sigma_acceptable": noise_acc,
        "brightness_mean_low": bright_low,
        "brightness_mean_high": bright_high,
        "clipping_fraction_poor": clip_poor,
    }
    analysis = {
        "clean_val_percentiles": {
            "blur": pct_stats(blur),
            "contrast": pct_stats(contrast),
            "noise": pct_stats(noise),
            "brightness": pct_stats(brightness),
            "clipping_total": pct_stats(clip_total),
        },
        "per_class_clean_val": per_class_stats,
        "degraded_val_medians": {
            "blur_k5_median_lap_var": round(float(np.median(deg_samples["blur_k5"])), 3),
            "noise_s15_median_sigma": round(float(np.median(deg_samples["noise_s15"])), 3),
            "contrast_035_median_std": round(float(np.median(deg_samples["contrast_035"])), 3),
        },
        "derived_thresholds": thresholds,
    }
    return thresholds, analysis


def classify_quality_array(q_mat: np.ndarray, t: Dict[str, Any]) -> np.ndarray:
    """Vectorized quality tier assignment matching ImageQualityAnalyzer.analyze()."""
    blur = q_mat[:, 0]
    contrast = q_mat[:, 1]
    noise = q_mat[:, 2]
    brightness = q_mat[:, 3]
    res = q_mat[:, 4]
    clip_total = q_mat[:, 6] + q_mat[:, 7]

    poor_hits = (
        (res < t["min_resolution"]).astype(int)
        + (blur < t["blur_laplacian_var_poor"]).astype(int)
        + (contrast < t["contrast_std_poor"]).astype(int)
        + (noise > t["noise_sigma_poor"]).astype(int)
        + ((brightness < t["brightness_mean_low"]) | (brightness > t["brightness_mean_high"])).astype(int)
        + (clip_total > t["clipping_fraction_poor"]).astype(int)
    )
    warn_hits = (
        ((blur >= t["blur_laplacian_var_poor"]) & (blur < t["blur_laplacian_var_acceptable"])).astype(int)
        + ((contrast >= t["contrast_std_poor"]) & (contrast < t["contrast_std_acceptable"])).astype(int)
        + ((noise > t["noise_sigma_acceptable"]) & (noise <= t["noise_sigma_poor"])).astype(int)
        + ((clip_total > t["clipping_fraction_poor"] * 0.5) & (clip_total <= t["clipping_fraction_poor"])).astype(int)
    )

    labels = np.full(len(q_mat), "Good", dtype=object)
    labels[warn_hits == 1] = "Acceptable"
    labels[warn_hits >= 2] = "Uncertain"
    labels[poor_hits >= 1] = "Poor"
    return labels


def evaluate_qgse_vectorized(
    y_true: np.ndarray,
    p_rn: np.ndarray,
    p_eff: np.ndarray,
    q_labels: np.ndarray,
    unet_stats: np.ndarray | None,
    qgse_cfg: Dict[str, Any],
    use_quality_gate: bool = True,
    use_uncertainty_gate: bool = True,
    use_agreement_gate: bool = True,
    use_seg_gate: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate QGSE selective policy.
    Note: 'accepted' here means automated routing did NOT defer to HUMAN_REVIEW
    (i.e. PREDICTION or POTENTIAL_DEFECT).
    """
    p_mean = 0.5 * (p_rn + p_eff)
    pred_rn = p_rn.argmax(axis=1)
    pred_eff = p_eff.argmax(axis=1)
    pred_mean = p_mean.argmax(axis=1)
    agree = pred_rn == pred_eff

    conf = p_mean.max(axis=1)
    margin = probability_margin(p_mean)
    entropy = shannon_entropy(p_mean)
    jsd = jensen_shannon_divergence(p_rn, p_eff)

    defer = np.zeros(len(y_true), dtype=bool)
    if use_quality_gate:
        defer |= (q_labels == "Poor") | (q_labels == "Uncertain")
    if use_uncertainty_gate:
        defer |= (
            (conf < qgse_cfg["min_calibrated_confidence"])
            | (margin < qgse_cfg["min_probability_margin"])
            | (entropy > qgse_cfg["max_predictive_entropy"])
        )
    if use_agreement_gate:
        if qgse_cfg.get("require_model_agreement_for_auto_prediction", True):
            defer |= ~agree
        defer |= jsd > qgse_cfg["max_js_divergence"]
    if use_seg_gate and unet_stats is not None:
        fg_area = unet_stats[:, 0]
        peak_p = unet_stats[:, 1]
        strong_seg = (fg_area >= qgse_cfg["unet_foreground_area_threshold"] * 2.5) & (peak_p >= 0.80)
        seg_conflict = (pred_mean == 2) & strong_seg  # no_defect predicted but strong U-Net activation
        defer |= seg_conflict

    accepted = ~defer
    n = len(y_true)
    cov = float(np.mean(accepted))
    rev_rate = float(np.mean(defer))

    if np.sum(accepted) > 0:
        acc_sel = float(accuracy_score(y_true[accepted], pred_mean[accepted]))
        err_sel = 1.0 - acc_sel
        f1_sel = float(
            precision_recall_fscore_support(
                y_true[accepted], pred_mean[accepted], average="macro", zero_division=0
            )[2]
        )
        # Defect miss rate among accepted: true defect (label != 2) predicted as no_defect (pred == 2)
        true_defects_acc = accepted & (y_true != 2)
        if np.sum(true_defects_acc) > 0:
            miss_rate = float(np.mean(pred_mean[true_defects_acc] == 2))
        else:
            miss_rate = 0.0
    else:
        acc_sel = err_sel = f1_sel = miss_rate = 0.0

    return {
        "n_total": int(n),
        "n_accepted": int(np.sum(accepted)),
        "n_review": int(np.sum(defer)),
        "coverage": round(cov, 5),
        "review_rate": round(rev_rate, 5),
        "accepted_accuracy": round(acc_sel, 5),
        "accepted_error_rate": round(err_sel, 5),
        "accepted_macro_f1": round(f1_sel, 5),
        "defect_miss_rate": round(miss_rate, 5),
    }


def select_qgse_thresholds_on_validation(
    y_val: np.ndarray,
    p_rn_val: np.ndarray,
    p_eff_val: np.ndarray,
    q_labels_val: np.ndarray,
    unet_val: np.ndarray,
) -> Dict[str, Any]:
    """Grid search QGSE thresholds strictly on validation split to balance error reduction & coverage."""
    best_cfg = None
    best_score = -1e9
    for min_conf in (0.60, 0.65, 0.70, 0.75, 0.80):
        for min_margin in (0.20, 0.25, 0.35):
            for max_ent in (0.75, 0.85, 0.95):
                for max_jsd in (0.10, 0.15, 0.20):
                    cand = {
                        "source": "Selected on RIAWELC-RS validation split (N=3,572)",
                        "min_calibrated_confidence": min_conf,
                        "min_probability_margin": min_margin,
                        "max_predictive_entropy": max_ent,
                        "max_js_divergence": max_jsd,
                        "defect_min_confidence": 0.60,
                        "unet_foreground_area_threshold": 0.02,
                        "unet_peak_prob_threshold": 0.65,
                        "require_model_agreement_for_auto_prediction": True,
                    }
                    res = evaluate_qgse_vectorized(
                        y_val, p_rn_val, p_eff_val, q_labels_val, unet_val, cand
                    )
                    # Require >= 80% coverage on clean validation while maximizing accuracy & macro F1
                    if res["coverage"] >= 0.80:
                        obj = res["accepted_accuracy"] + 0.5 * res["accepted_macro_f1"] + 0.1 * res["coverage"]
                        if obj > best_score:
                            best_score = obj
                            best_cfg = {**cand, "validation_operating_metrics": res}

    assert best_cfg is not None
    return best_cfg


def build_risk_coverage_curve(y_true: np.ndarray, probs: np.ndarray, steps: int = 25) -> List[Dict[str, float]]:
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == y_true).astype(np.float64)
    order = np.argsort(-conf)
    sorted_corr = correct[order]
    n = len(y_true)
    pts = []
    for cov in np.linspace(0.35, 1.0, steps):
        k = max(1, int(round(cov * n)))
        acc = float(np.mean(sorted_corr[:k]))
        pts.append({"coverage": round(k / n, 4), "risk": round(1.0 - acc, 5), "accuracy": round(acc, 5)})
    return pts


def save_figures(
    fig_dir: Path,
    rn_metrics: Dict[str, Any],
    eff_metrics: Dict[str, Any],
    cal_summary: Dict[str, Any],
    risk_curves: Dict[str, Any],
    qgse_test: Dict[str, Any],
    unet_e4: Dict[str, Any],
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion matrices E1 & E2
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, title, cm in [
        (axes[0], f"E1: ResNet18 (Acc={rn_metrics['accuracy']:.1%}, F1={rn_metrics['macro_f1']:.3f})", np.array(rn_metrics["confusion_matrix"])),
        (axes[1], f"E2: EfficientNetB0 (Acc={eff_metrics['accuracy']:.1%}, F1={eff_metrics['macro_f1']:.3f})", np.array(eff_metrics["confusion_matrix"])),
    ]:
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(title, fontsize=11)
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(CANONICAL_CLASSES, rotation=25, ha="right", fontsize=9)
        ax.set_yticklabels(CANONICAL_CLASSES, fontsize=9)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        thresh = cm.max() * 0.55
        for i in range(4):
            for j in range(4):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black", fontsize=10)
    plt.tight_layout()
    plt.savefig(fig_dir / "confusion_matrices_e1_e2.png", dpi=180)
    plt.close(fig)

    # 2. Reliability diagrams E6
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, title, pre, post in [
        (axes[0], f"ResNet18 Test Reliability (T={cal_summary['resnet18_temperature']:.2f})", cal_summary["resnet18_test_uncalibrated"], cal_summary["resnet18_test_calibrated"]),
        (axes[1], f"EfficientNetB0 Test Reliability (T={cal_summary['efficientnetb0_temperature']:.2f})", cal_summary["efficientnetb0_test_uncalibrated"], cal_summary["efficientnetb0_test_calibrated"]),
    ]:
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        for lbl, m, col in [("Uncalibrated", pre, "#f59e0b"), ("Temp-Scaled", post, "#0284c7")]:
            pts = [(b["confidence"], b["accuracy"]) for b in m["bins"] if b["count"] > 0]
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=f"{lbl} (ECE={m['ece']:.4f})", color=col)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Confidence"); ax.set_ylabel("Empirical Accuracy")
        ax.legend(); ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "reliability_diagrams_e6.png", dpi=180)
    plt.close(fig)

    # 3. Risk-coverage E7
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for lbl, key, col in [
        ("ResNet18 Confidence", "resnet18", "#0284c7"),
        ("EfficientNetB0 Confidence", "efficientnetb0", "#f59e0b"),
        ("Dual-Model Consensus", "consensus", "#7c3aed"),
    ]:
        pts = risk_curves[key]
        ax.plot([p["coverage"] for p in pts], [p["risk"] for p in pts], label=lbl, color=col, linewidth=2)
    ax.scatter([qgse_test["coverage"]], [qgse_test["accepted_error_rate"]], color="#16a34a", s=110, zorder=5, label=f"Full QGSE (cov={qgse_test['coverage']:.1%}, err={qgse_test['accepted_error_rate']:.2%})")
    ax.set_title("E7: Selective Prediction Risk-Coverage Curve (RIAWELC-RS Test)")
    ax.set_xlabel("Coverage (Automatically Accepted Fraction)")
    ax.set_ylabel("Accepted Error Rate (Risk)")
    ax.legend(); ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "risk_coverage_e7.png", dpi=180)
    plt.close(fig)

    # 4. E4 U-Net behavior by true class
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    xs = np.arange(4)
    fg = [unet_e4["per_class"][c]["mean_fg_area"] for c in CANONICAL_CLASSES]
    pk = [unet_e4["per_class"][c]["mean_peak_prob"] for c in CANONICAL_CLASSES]
    ax.bar(xs - 0.18, fg, width=0.35, label="Mean FG Area (p>=0.5)", color="#0284c7")
    ax.bar(xs + 0.18, pk, width=0.35, label="Mean Peak Prob", color="#f59e0b")
    ax.set_xticks(xs); ax.set_xticklabels(CANONICAL_CLASSES, rotation=15)
    ax.set_title("E4: Weakly Supervised U-Net Activation by True Class (Test)")
    ax.set_ylabel("Score / Area Fraction")
    ax.legend(); ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "unet_class_distributions_e4.png", dpi=180)
    plt.close(fig)


def main() -> None:
    cache_dir = PROJECT_ROOT / "experiments" / "baseline" / "cache"
    val = np.load(cache_dir / "validation_cache.npz", allow_pickle=False)
    tst = np.load(cache_dir / "testing_cache.npz", allow_pickle=False)

    y_val = val["y_true"]
    y_test = tst["y_true"]

    # 1. Validation-only Quality Threshold Derivation
    q_thresholds, q_analysis = derive_quality_thresholds_from_validation(val["quality_metrics"], y_val)
    q_labels_val = classify_quality_array(val["quality_metrics"], q_thresholds)
    q_labels_test = classify_quality_array(tst["quality_metrics"], q_thresholds)
    q_analysis["clean_val_tier_counts"] = {
        k: int(np.sum(q_labels_val == k)) for k in ("Good", "Acceptable", "Uncertain", "Poor")
    }
    q_analysis["clean_test_tier_counts"] = {
        k: int(np.sum(q_labels_test == k)) for k in ("Good", "Acceptable", "Uncertain", "Poor")
    }

    # 2. Validation-only Temperature Scaling (E6)
    cal_mgr = CalibrationManager()
    val_cal_report = cal_mgr.fit_from_validation(val["rn_logits"], val["eff_logits"], y_val)

    p_rn_val_cal = cal_mgr.calibrate_resnet18(val["rn_logits"])
    p_eff_val_cal = cal_mgr.calibrate_efficientnet(val["eff_logits"])
    p_rn_test_uncal = apply_temperature(tst["rn_logits"], 1.0)
    p_eff_test_uncal = apply_temperature(tst["eff_logits"], 1.0)
    p_rn_test_cal = cal_mgr.calibrate_resnet18(tst["rn_logits"])
    p_eff_test_cal = cal_mgr.calibrate_efficientnet(tst["eff_logits"])

    cal_summary = {
        **val_cal_report,
        "resnet18_test_uncalibrated": compute_calibration_metrics(p_rn_test_uncal, y_test).to_dict(),
        "resnet18_test_calibrated": compute_calibration_metrics(p_rn_test_cal, y_test).to_dict(),
        "efficientnetb0_test_uncalibrated": compute_calibration_metrics(p_eff_test_uncal, y_test).to_dict(),
        "efficientnetb0_test_calibrated": compute_calibration_metrics(p_eff_test_cal, y_test).to_dict(),
    }

    # 3. Validation-only QGSE threshold selection
    qgse_cfg = select_qgse_thresholds_on_validation(
        y_val, p_rn_val_cal, p_eff_val_cal, q_labels_val, val["unet_stats"]
    )

    # Freeze validation-fitted calibration & thresholds into configs/default_config.json
    cfg = load_config()
    cfg["calibration"] = {
        "calibrated": True,
        "fitted_on": "RIAWELC-RS validation (N=3,572)",
        "resnet18_temperature": cal_mgr.resnet18_temperature,
        "efficientnetb0_temperature": cal_mgr.efficientnetb0_temperature,
    }
    cfg["quality_thresholds"] = q_thresholds
    cfg["qgse"] = {k: v for k, v in qgse_cfg.items() if k != "validation_operating_metrics"}
    save_config(cfg)

    # 4. E1, E2, E3 on Untouched Test Split (N=2,729)
    rn_test_metrics = compute_classifier_metrics(y_test, p_rn_test_cal)
    eff_test_metrics = compute_classifier_metrics(y_test, p_eff_test_cal)
    p_dual_test = 0.5 * (p_rn_test_cal + p_eff_test_cal)
    dual_test_metrics = compute_classifier_metrics(y_test, p_dual_test)

    pred_rn = p_rn_test_cal.argmax(axis=1)
    pred_eff = p_eff_test_cal.argmax(axis=1)
    pred_dual = p_dual_test.argmax(axis=1)
    agree = pred_rn == pred_eff
    jsd_test = jensen_shannon_divergence(p_rn_test_cal, p_eff_test_cal)
    correct_dual = pred_dual == y_test

    agreement_analysis = {
        "agreement_rate": round(float(np.mean(agree)), 5),
        "agree_count": int(np.sum(agree)),
        "disagree_count": int(np.sum(~agree)),
        "agree_error_rate": round(float(1.0 - np.mean(pred_dual[agree] == y_test[agree])), 5),
        "disagree_error_rate": round(float(1.0 - np.mean(pred_dual[~agree] == y_test[~agree])), 5) if np.sum(~agree) > 0 else 0.0,
        "mean_jsd_correct": round(float(np.mean(jsd_test[correct_dual])), 5),
        "mean_jsd_incorrect": round(float(np.mean(jsd_test[~correct_dual])), 5),
    }

    # Per-source-radiograph breakdown across the 6 test radiographs
    src_rads = tst["source_radiographs"]
    per_radiograph = []
    for rad_id in sorted(set(src_rads.tolist())):
        m = src_rads == rad_id
        per_radiograph.append(
            {
                "source_radiograph": rad_id,
                "n_patches": int(np.sum(m)),
                "resnet18_accuracy": round(float(accuracy_score(y_test[m], pred_rn[m])), 4),
                "efficientnetb0_accuracy": round(float(accuracy_score(y_test[m], pred_eff[m])), 4),
                "consensus_accuracy": round(float(accuracy_score(y_test[m], pred_dual[m])), 4),
            }
        )

    # 5. E4 U-Net Behavior Analysis on Test Split
    u_tst = tst["unet_stats"]  # [fg_area, peak, mean, p95, cc]
    is_defect_true = (y_test != 2).astype(int)
    auroc_peak = float(roc_auc_score(is_defect_true, u_tst[:, 1]))
    auroc_area = float(roc_auc_score(is_defect_true, u_tst[:, 0]))
    unet_e4 = {
        "limitation": "RIAWELC-RS provides no expert pixel-level defect annotations; Dice/IoU against pseudo-masks is intentionally omitted.",
        "defect_vs_nodefect_peak_auroc": round(auroc_peak, 5),
        "defect_vs_nodefect_area_auroc": round(auroc_area, 5),
        "per_class": {
            c: {
                "mean_fg_area": round(float(np.mean(u_tst[y_test == i, 0])), 5),
                "mean_peak_prob": round(float(np.mean(u_tst[y_test == i, 1])), 5),
                "mean_p95_prob": round(float(np.mean(u_tst[y_test == i, 3])), 5),
            }
            for i, c in enumerate(CANONICAL_CLASSES)
        },
    }

    baseline_out = {
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "resnet18": rn_test_metrics,
        "efficientnetb0": eff_test_metrics,
        "dual_consensus": dual_test_metrics,
        "agreement_analysis": agreement_analysis,
        "per_source_radiograph": per_radiograph,
        "unet_e4_analysis": unet_e4,
    }

    # 6. E7 & E8 Selective Prediction and QGSE Ablation on Test Split
    ablation_table = [
        {"variant": "1. Baseline Dual Consensus (No Gate)", **evaluate_qgse_vectorized(y_test, p_rn_test_cal, p_eff_test_cal, q_labels_test, u_tst, cfg["qgse"], False, False, False, False)},
        {"variant": "2. + Quality Gate (Q)", **evaluate_qgse_vectorized(y_test, p_rn_test_cal, p_eff_test_cal, q_labels_test, u_tst, cfg["qgse"], True, False, False, False)},
        {"variant": "3. + Quality + Calibrated Uncertainty Gate", **evaluate_qgse_vectorized(y_test, p_rn_test_cal, p_eff_test_cal, q_labels_test, u_tst, cfg["qgse"], True, True, False, False)},
        {"variant": "4. + Quality + Uncertainty + Agreement/JSD", **evaluate_qgse_vectorized(y_test, p_rn_test_cal, p_eff_test_cal, q_labels_test, u_tst, cfg["qgse"], True, True, True, False)},
        {"variant": "5. Full QGSE (+ U-Net Consistency Gate)", **evaluate_qgse_vectorized(y_test, p_rn_test_cal, p_eff_test_cal, q_labels_test, u_tst, cfg["qgse"], True, True, True, True)},
    ]
    qgse_test_summary = ablation_table[-1]

    risk_curves = {
        "resnet18": build_risk_coverage_curve(y_test, p_rn_test_cal),
        "efficientnetb0": build_risk_coverage_curve(y_test, p_eff_test_cal),
        "consensus": build_risk_coverage_curve(y_test, p_dual_test),
    }

    selective_out = {
        "validation_selected_config": qgse_cfg,
        "qgse_test_summary": qgse_test_summary,
        "ablation_table": ablation_table,
        "risk_coverage_curves": risk_curves,
    }

    # Save experiment outputs
    (PROJECT_ROOT / "experiments" / "baseline").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "experiments" / "calibration").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "experiments" / "selective_prediction").mkdir(parents=True, exist_ok=True)

    with open(PROJECT_ROOT / "experiments" / "baseline" / "baseline_comparison.json", "w", encoding="utf-8") as f:
        json.dump(baseline_out, f, indent=2)
    with open(PROJECT_ROOT / "experiments" / "calibration" / "calibration_summary.json", "w", encoding="utf-8") as f:
        json.dump(cal_summary, f, indent=2)
    with open(PROJECT_ROOT / "experiments" / "calibration" / "quality_thresholds_analysis.json", "w", encoding="utf-8") as f:
        json.dump(q_analysis, f, indent=2)
    with open(PROJECT_ROOT / "experiments" / "selective_prediction" / "qgse_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(selective_out, f, indent=2)

    save_figures(
        PROJECT_ROOT / "reports" / "figures",
        rn_test_metrics,
        eff_test_metrics,
        cal_summary,
        risk_curves,
        qgse_test_summary,
        unet_e4,
    )

    print("=== E1-E4, E6-E8 COMPLETE ===")
    print(f"ResNet18 Test Acc={rn_test_metrics['accuracy']:.4f}, Macro-F1={rn_test_metrics['macro_f1']:.4f}")
    print(f"EffNetB0 Test Acc={eff_test_metrics['accuracy']:.4f}, Macro-F1={eff_test_metrics['macro_f1']:.4f}")
    print(f"Consensus Test Acc={dual_test_metrics['accuracy']:.4f}, Macro-F1={dual_test_metrics['macro_f1']:.4f}")
    print(f"Temperatures: ResNet18={cal_mgr.resnet18_temperature}, EffNetB0={cal_mgr.efficientnetb0_temperature}")
    print(f"QGSE Test: Cov={qgse_test_summary['coverage']:.4f}, Review={qgse_test_summary['review_rate']:.4f}, Accepted Acc={qgse_test_summary['accepted_accuracy']:.4f}, Error={qgse_test_summary['accepted_error_rate']:.4f}")


if __name__ == "__main__":
    main()
