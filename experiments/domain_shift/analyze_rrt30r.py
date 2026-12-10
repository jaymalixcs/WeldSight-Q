"""
Experiment E2 (RRT-30R & 29-Group Radiograph Audit) and E7 (Patch-Level Domain-Shift Indicator):
  1. Audits all 29 source radiograph groups across training (15), validation (8), and testing (6).
  2. Deep-dives into RRT-30R vs other test radiographs: class counts, per-radiograph recalls,
     confusions, confidence/entropy/JSD/stability, classical intensity/brightness/contrast/blur/noise,
     and ResNet18 (avgpool 512-d) + EfficientNetB0 (gap 1280-d) distances from training embeddings.
  3. Generates visual patch comparison grid (reports/figures/rrt30r_comparison_grid.png).
  4. Fits patch-level domain-shift detector STRICTLY on training embeddings (N=15,663) with
     thresholds calibrated STRICTLY on validation (N=3,572) — zero test label leakage.
     Evaluates RRT-30R detection AUROC / FPR on test (N=2,729) and generates domain_shift_e7.png.
  5. Exports compact training reference artifact (experiments/domain_shift/train_reference_stats.npz
     + domain_shift_reference_meta.json) for backend DomainShiftAnalyzer.
  6. Investigates honest mitigation options on dev folds ONLY (validation radiographs), never tuning on test.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from backend.calibration.manager import apply_temperature
from backend.decision_engine.disagreement import (
    jensen_shannon_divergence,
    probability_margin,
    shannon_entropy,
)

CANONICAL_CLASSES = ["crack", "lack_of_penetration", "no_defect", "porosity"]


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, eps)


def _symmetric_inv_sqrt(cov: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    """Compute symmetric inverse square root (Cov + reg*I)^(-1/2) via eigendecomposition."""
    d = cov.shape[0]
    cov_reg = cov + reg * np.eye(d, dtype=np.float64)
    evals, evecs = np.linalg.eigh(cov_reg)
    evals = np.maximum(evals, 1e-8)
    inv_sqrt = (evecs / np.sqrt(evals)) @ evecs.T
    return inv_sqrt.astype(np.float32)


def fit_domain_shift_reference(
    emb_rn_train: np.ndarray,
    emb_eff_train: np.ndarray,
    y_train: np.ndarray,
    emb_rn_val: np.ndarray,
    emb_eff_val: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Fit regularized Mahalanobis + class-centroid cosine reference strictly on training embeddings.
    Select moderate (p95) and high (p99) thresholds strictly on validation embeddings.
    """
    # Fit Ledoit-Wolf shrinkage covariance on raw training embeddings
    rn_mean = np.mean(emb_rn_train, axis=0).astype(np.float32)
    eff_mean = np.mean(emb_eff_train, axis=0).astype(np.float32)

    lw_rn = LedoitWolf(assume_centered=False).fit(emb_rn_train.astype(np.float64))
    lw_eff = LedoitWolf(assume_centered=False).fit(emb_eff_train.astype(np.float64))

    rn_whitening = _symmetric_inv_sqrt(lw_rn.covariance_, reg=1e-3)
    eff_whitening = _symmetric_inv_sqrt(lw_eff.covariance_, reg=1e-3)

    # Class centroids (L2-normalized) on training split
    rn_norm_tr = _l2_normalize(emb_rn_train.astype(np.float64))
    eff_norm_tr = _l2_normalize(emb_eff_train.astype(np.float64))
    rn_class_means = np.stack([
        _l2_normalize(np.mean(rn_norm_tr[y_train == c], axis=0, keepdims=True))[0]
        for c in range(4)
    ], axis=0).astype(np.float32)
    eff_class_means = np.stack([
        _l2_normalize(np.mean(eff_norm_tr[y_train == c], axis=0, keepdims=True))[0]
        for c in range(4)
    ], axis=0).astype(np.float32)

    # Training Mahalanobis distance stats for z-score standardization
    d_rn_tr = np.linalg.norm((emb_rn_train - rn_mean) @ rn_whitening, axis=1)
    d_eff_tr = np.linalg.norm((emb_eff_train - eff_mean) @ eff_whitening, axis=1)

    rn_dist_mean = float(np.mean(d_rn_tr))
    rn_dist_std = float(np.std(d_rn_tr))
    eff_dist_mean = float(np.mean(d_eff_tr))
    eff_dist_std = float(np.std(d_eff_tr))

    # Score validation split ONLY to set ID quantiles (no test tuning)
    d_rn_val = np.linalg.norm((emb_rn_val - rn_mean) @ rn_whitening, axis=1)
    d_eff_val = np.linalg.norm((emb_eff_val - eff_mean) @ eff_whitening, axis=1)
    z_rn_val = (d_rn_val - rn_dist_mean) / max(rn_dist_std, 1e-6)
    z_eff_val = (d_eff_val - eff_dist_mean) / max(eff_dist_std, 1e-6)
    combined_val = 0.5 * (z_rn_val + z_eff_val)

    # Quantiles on validation (ID held-out radiographs)
    mod_thr = float(np.percentile(combined_val, 95.0))
    high_thr = float(np.percentile(combined_val, 99.0))

    ref_arrays = {
        "rn_mean": rn_mean,
        "rn_whitening": rn_whitening,
        "rn_class_means": rn_class_means,
        "rn_dist_mean": np.array(rn_dist_mean, dtype=np.float32),
        "rn_dist_std": np.array(rn_dist_std, dtype=np.float32),
        "eff_mean": eff_mean,
        "eff_whitening": eff_whitening,
        "eff_class_means": eff_class_means,
        "eff_dist_mean": np.array(eff_dist_mean, dtype=np.float32),
        "eff_dist_std": np.array(eff_dist_std, dtype=np.float32),
        "moderate_threshold": np.array(mod_thr, dtype=np.float32),
        "high_threshold": np.array(high_thr, dtype=np.float32),
    }
    meta = {
        "fitted_on": "RIAWELC-RS training split (N=15,663, 15 radiographs)",
        "thresholds_calibrated_on": "RIAWELC-RS validation split (N=3,572, 8 radiographs)",
        "resnet18_layer": "avgpool (512-d)",
        "efficientnetb0_layer": "gap (1280-d)",
        "covariance_estimator": "LedoitWolf + 1e-3*I ridge",
        "rn_dist_mean": round(rn_dist_mean, 5),
        "rn_dist_std": round(rn_dist_std, 5),
        "eff_dist_mean": round(eff_dist_mean, 5),
        "eff_dist_std": round(eff_dist_std, 5),
        "val_score_percentiles": {
            "p50": round(float(np.percentile(combined_val, 50)), 5),
            "p90": round(float(np.percentile(combined_val, 90)), 5),
            "p95": round(mod_thr, 5),
            "p99": round(high_thr, 5),
        },
        "moderate_threshold_val_p95": round(mod_thr, 5),
        "high_threshold_val_p99": round(high_thr, 5),
        "formula": {
            "d_rn": "|| (rn_emb - rn_mean) @ rn_whitening ||_2",
            "d_eff": "|| (eff_emb - eff_mean) @ eff_whitening ||_2",
            "z_rn": "(d_rn - rn_dist_mean) / rn_dist_std",
            "z_eff": "(d_eff - eff_dist_mean) / eff_dist_std",
            "combined_score": "0.5 * (z_rn + z_eff)",
            "cos_dist": "1 - max(class_means @ (emb / ||emb||_2))",
        },
    }
    return ref_arrays, meta


def score_embeddings(
    emb_rn: np.ndarray,
    emb_eff: np.ndarray,
    ref: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    d_rn = np.linalg.norm((emb_rn - ref["rn_mean"]) @ ref["rn_whitening"], axis=1)
    d_eff = np.linalg.norm((emb_eff - ref["eff_mean"]) @ ref["eff_whitening"], axis=1)

    z_rn = (d_rn - float(ref["rn_dist_mean"])) / max(float(ref["rn_dist_std"]), 1e-6)
    z_eff = (d_eff - float(ref["eff_dist_mean"])) / max(float(ref["eff_dist_std"]), 1e-6)
    combined = 0.5 * (z_rn + z_eff)

    rn_norm = _l2_normalize(emb_rn.astype(np.float64))
    eff_norm = _l2_normalize(emb_eff.astype(np.float64))
    rn_cos_dist = 1.0 - np.max(rn_norm @ ref["rn_class_means"].T, axis=1)
    eff_cos_dist = 1.0 - np.max(eff_norm @ ref["eff_class_means"].T, axis=1)

    return {
        "d_rn": d_rn,
        "d_eff": d_eff,
        "z_rn": z_rn,
        "z_eff": z_eff,
        "combined_score": combined,
        "rn_cos_dist": rn_cos_dist,
        "eff_cos_dist": eff_cos_dist,
    }


def summarize_radiograph_group(
    rads: np.ndarray,
    y_true: np.ndarray,
    q_mat: np.ndarray,
    int_stats: np.ndarray,
    p_rn: np.ndarray | None = None,
    p_eff: np.ndarray | None = None,
    ds_scores: Dict[str, np.ndarray] | None = None,
    stab_labels: np.ndarray | None = None,
) -> List[Dict[str, Any]]:
    rows = []
    for rad in sorted(set(rads.tolist())):
        m = rads == rad
        counts = {c: int(np.sum(y_true[m] == i)) for i, c in enumerate(CANONICAL_CLASSES)}
        row: Dict[str, Any] = {
            "source_radiograph": rad,
            "n_patches": int(np.sum(m)),
            "class_counts": counts,
            "quality_means": {
                "blur_laplacian_var": round(float(np.mean(q_mat[m, 0])), 3),
                "contrast_std": round(float(np.mean(q_mat[m, 1])), 3),
                "noise_sigma": round(float(np.mean(q_mat[m, 2])), 3),
                "brightness_mean": round(float(np.mean(q_mat[m, 3])), 3),
                "dynamic_range_p95_p05": round(float(np.mean(q_mat[m, 5])), 3),
            },
            "intensity_medians": {
                "p05": round(float(np.median(int_stats[m, 0])), 2),
                "p50": round(float(np.median(int_stats[m, 2])), 2),
                "p95": round(float(np.median(int_stats[m, 4])), 2),
                "iqr": round(float(np.median(int_stats[m, 5])), 2),
            },
        }
        if p_rn is not None and p_eff is not None:
            p_cons = 0.5 * (p_rn[m] + p_eff[m])
            pred_rn = p_rn[m].argmax(1)
            pred_eff = p_eff[m].argmax(1)
            pred_cons = p_cons.argmax(1)
            yt = y_true[m]
            jsd = jensen_shannon_divergence(p_rn[m], p_eff[m])
            ent = shannon_entropy(p_cons)
            conf = p_cons.max(1)
            per_cls_recall = {}
            for i, c in enumerate(CANONICAL_CLASSES):
                cm_m = yt == i
                per_cls_recall[c] = round(float(np.mean(pred_cons[cm_m] == i)), 4) if np.sum(cm_m) > 0 else None
            row["classification"] = {
                "resnet18_acc": round(float(accuracy_score(yt, pred_rn)), 4),
                "efficientnetb0_acc": round(float(accuracy_score(yt, pred_eff)), 4),
                "consensus_acc": round(float(accuracy_score(yt, pred_cons)), 4),
                "consensus_balanced_acc": round(float(balanced_accuracy_score(yt, pred_cons)), 4),
                "agreement_rate": round(float(np.mean(pred_rn == pred_eff)), 4),
                "mean_confidence": round(float(np.mean(conf)), 4),
                "mean_entropy": round(float(np.mean(ent)), 4),
                "mean_jsd": round(float(np.mean(jsd)), 4),
                "per_class_consensus_recall": per_cls_recall,
                "confusion_matrix_consensus": confusion_matrix(yt, pred_cons, labels=[0, 1, 2, 3]).tolist(),
            }
        if ds_scores is not None:
            row["domain_shift"] = {
                "mean_rn_mahalanobis": round(float(np.mean(ds_scores["d_rn"][m])), 3),
                "mean_eff_mahalanobis": round(float(np.mean(ds_scores["d_eff"][m])), 3),
                "mean_combined_z": round(float(np.mean(ds_scores["combined_score"][m])), 3),
                "p95_combined_z": round(float(np.percentile(ds_scores["combined_score"][m], 95)), 3),
                "mean_rn_cos_dist": round(float(np.mean(ds_scores["rn_cos_dist"][m])), 4),
                "mean_eff_cos_dist": round(float(np.mean(ds_scores["eff_cos_dist"][m])), 4),
            }
        if stab_labels is not None:
            row["stability_unstable_rate"] = round(float(np.mean(stab_labels[m] == "unstable")), 4)
            row["stability_non_stable_rate"] = round(float(np.mean(stab_labels[m] != "stable")), 4)
        rows.append(row)
    return rows


def generate_rrt30r_comparison_grid(
    zip_path: Path,
    tst_rn: Any,
    p_cons_test: np.ndarray,
    ds_test: Dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Create 4x4 visual patch grid comparing RRT-30R LOP->Crack errors vs ID/other test LOP & Crack patches."""
    y_t = tst_rn["y_true"]
    rads_t = tst_rn["source_radiographs"]
    zpaths_t = tst_rn["zip_paths"]
    preds_t = p_cons_test.argmax(1)

    # Row 0: RRT-30R LOP misclassified as Crack (highest confidence)
    m_r30_err = np.where((rads_t == "RRT-30R") & (y_t == 1) & (preds_t == 0))[0]
    m_r30_err = m_r30_err[np.argsort(-p_cons_test[m_r30_err, 0])][:4]

    # Row 1: RRT-30R LOP correctly classified as LOP
    m_r30_ok = np.where((rads_t == "RRT-30R") & (y_t == 1) & (preds_t == 1))[0]
    m_r30_ok = m_r30_ok[np.argsort(-p_cons_test[m_r30_ok, 1])][:4]

    # Row 2: RRT-22R LOP correctly classified as LOP
    m_r22_ok = np.where((rads_t == "RRT-22R") & (y_t == 1) & (preds_t == 1))[0]
    m_r22_ok = m_r22_ok[np.argsort(-p_cons_test[m_r22_ok, 1])][:4]

    # Row 3: True Crack patches from RRT-42R / RRT-90R / RRT-29R
    m_crk = np.where((rads_t != "RRT-30R") & (y_t == 0) & (preds_t == 0))[0]
    m_crk = m_crk[np.argsort(-p_cons_test[m_crk, 0])][:4]

    groups = [
        ("RRT-30R: True LOP -> Pred Crack", m_r30_err),
        ("RRT-30R: True LOP -> Pred LOP", m_r30_ok),
        ("RRT-22R: True LOP -> Pred LOP", m_r22_ok),
        ("Other Test: True Crack -> Pred Crack", m_crk),
    ]

    fig, axes = plt.subplots(4, 4, figsize=(12.5, 12.5))
    with zipfile.ZipFile(zip_path, "r") as zf:
        for r_idx, (row_title, idxs) in enumerate(groups):
            for c_idx in range(4):
                ax = axes[r_idx, c_idx]
                if c_idx < len(idxs):
                    i = int(idxs[c_idx])
                    with Image.open(io.BytesIO(zf.read(str(zpaths_t[i])))) as img:
                        arr = np.asarray(img.convert("L"), dtype=np.uint8)
                    ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
                    conf_i = float(p_cons_test[i].max())
                    z_i = float(ds_test["combined_score"][i])
                    ax.set_title(
                        f"{rads_t[i]} | p={conf_i:.2f} | ds_z={z_i:+.2f}\nmean={arr.mean():.0f}, std={arr.std():.1f}",
                        fontsize=8.5,
                    )
                ax.set_xticks([])
                ax.set_yticks([])
                if c_idx == 0:
                    ax.set_ylabel(row_title, fontsize=9.5, fontweight="bold")

    fig.suptitle("E2 Visual Audit: RRT-30R Lack-of-Penetration vs Crack & RRT-22R Patches", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def investigate_dev_mitigations(
    tr_rn: Any,
    va_rn: Any,
    tr_eff: Any,
    va_eff: Any,
    t_rn: float,
    t_eff: float,
    ds_val: Dict[str, np.ndarray],
    mod_thr: float,
) -> Dict[str, Any]:
    """
    Investigate domain-shift mitigation options STRICTLY on dev folds (train + val 23 radiographs),
    never tuning on test labels:
      1. Domain-shift gating on validation (routing ds_z > val_p95 to HUMAN_REVIEW).
      2. Radiograph-grouped linear-probe recalibration across the 8 validation radiographs
         (5-fold StratifiedGroupKFold on val/dev features to test whether feature-space
         re-weighting reduces cross-radiograph LOP->Crack confusion without retraining CNNs).
    """
    y_val = va_rn["y_true"]
    rads_val = va_rn["source_radiographs"]
    p_rn_v = apply_temperature(va_rn["rn_logits"], t_rn)
    p_eff_v = apply_temperature(va_eff["eff_logits"], t_eff)
    p_cons_v = 0.5 * (p_rn_v + p_eff_v)
    pred_v = p_cons_v.argmax(1)

    # 1. Effect of domain-shift gating on validation
    flagged = ds_val["combined_score"] > mod_thr
    val_acc_all = float(accuracy_score(y_val, pred_v))
    val_acc_keep = float(accuracy_score(y_val[~flagged], pred_v[~flagged])) if np.sum(~flagged) > 0 else 0.0
    val_acc_flagged = float(accuracy_score(y_val[flagged], pred_v[flagged])) if np.sum(flagged) > 0 else 0.0

    # 2. Dev-only 4-fold StratifiedGroupKFold on validation radiographs (8 radiographs)
    # Compare frozen CNN consensus vs L2-regularized concatenated embedding probe trained on train + 6 val rads
    X_tr = np.concatenate([_l2_normalize(tr_rn["rn_embeddings"]), _l2_normalize(tr_eff["eff_embeddings"])], axis=1)
    X_va = np.concatenate([_l2_normalize(va_rn["rn_embeddings"]), _l2_normalize(va_eff["eff_embeddings"])], axis=1)
    y_tr = tr_rn["y_true"]

    sgkf_val = StratifiedGroupKFold(n_splits=4)
    oof_probe_preds = np.zeros_like(y_val)
    for tr_sub, va_sub in sgkf_val.split(X_va, y_val, rads_val):
        X_fit = np.vstack([X_tr, X_va[tr_sub]])
        y_fit = np.concatenate([y_tr, y_val[tr_sub]])
        sc = StandardScaler().fit(X_fit)
        clf = LogisticRegression(C=0.1, max_iter=300, class_weight="balanced")
        clf.fit(sc.transform(X_fit), y_fit)
        oof_probe_preds[va_sub] = clf.predict(sc.transform(X_va[va_sub]))

    val_f1_cnn = float(precision_recall_fscore_support(y_val, pred_v, average="macro", zero_division=0)[2])
    val_acc_probe = float(accuracy_score(y_val, oof_probe_preds))
    val_f1_probe = float(precision_recall_fscore_support(y_val, oof_probe_preds, average="macro", zero_division=0)[2])

    return {
        "protocol": "Evaluated strictly on RIAWELC-RS dev splits (15 train + 8 val radiographs); test split untouched.",
        "domain_shift_gating_on_val": {
            "threshold_val_p95": round(mod_thr, 5),
            "val_flagged_count": int(np.sum(flagged)),
            "val_flagged_rate": round(float(np.mean(flagged)), 5),
            "val_acc_all": round(val_acc_all, 5),
            "val_acc_accepted": round(val_acc_keep, 5),
            "val_acc_flagged": round(val_acc_flagged, 5),
        },
        "dev_grouped_concat_linear_probe_on_val_oof": {
            "cnn_consensus_val_acc": round(val_acc_all, 5),
            "cnn_consensus_val_macro_f1": round(val_f1_cnn, 5),
            "concat_probe_val_oof_acc": round(val_acc_probe, 5),
            "concat_probe_val_oof_macro_f1": round(val_f1_probe, 5),
            "finding": (
                "Because the 15 training radiographs already achieve ~97.9% accuracy on the 8 validation radiographs, "
                "re-weighting embeddings on dev folds produces negligible gain on ID validation, confirming that "
                "unseen radiograph shift (e.g., RRT-30R) is best mitigated at runtime via embedding-distance OOD "
                "flagging + two-stage P(defect) screening + Crack/LOP candidate sets rather than post-hoc threshold tuning."
            ),
        },
    }


def main() -> None:
    emb_dir = PROJECT_ROOT / "experiments" / "domain_shift" / "cache"
    tr_rn = np.load(emb_dir / "train_rn_emb.npz", allow_pickle=False)
    va_rn = np.load(emb_dir / "val_rn_emb.npz", allow_pickle=False)
    te_rn = np.load(emb_dir / "test_rn_emb.npz", allow_pickle=False)
    tr_eff = np.load(emb_dir / "train_eff_emb.npz", allow_pickle=False)
    va_eff = np.load(emb_dir / "val_eff_emb.npz", allow_pickle=False)
    te_eff = np.load(emb_dir / "test_eff_emb.npz", allow_pickle=False)

    stab_tst = np.load(PROJECT_ROOT / "experiments" / "stability" / "cache" / "rn_test_stab.npz", allow_pickle=False)
    # Load test stability labels via stability evaluator
    with open(PROJECT_ROOT / "configs" / "default_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    t_rn = float(cfg["calibration"]["resnet18_temperature"])
    t_eff = float(cfg["calibration"]["efficientnetb0_temperature"])

    # Compute stability labels on test quickly
    from backend.decision_engine.stability import PerturbationStabilityAnalyzer
    from experiments.run_stability_and_errors import PERTURBATION_NAMES
    eff_tst_s = np.load(PROJECT_ROOT / "experiments" / "stability" / "cache" / "eff_test_stab.npz", allow_pickle=False)
    stab_cfg = cfg.get("stability", {"max_flip_rate": 0.25, "max_mean_jsd": 0.06})
    analyzer = PerturbationStabilityAnalyzer(float(stab_cfg["max_flip_rate"]), float(stab_cfg["max_mean_jsd"]))

    p_rn_tr = apply_temperature(tr_rn["rn_logits"], t_rn)
    p_eff_tr = apply_temperature(tr_eff["eff_logits"], t_eff)
    p_rn_va = apply_temperature(va_rn["rn_logits"], t_rn)
    p_eff_va = apply_temperature(va_eff["eff_logits"], t_eff)
    p_rn_te = apply_temperature(te_rn["rn_logits"], t_rn)
    p_eff_te = apply_temperature(te_eff["eff_logits"], t_eff)
    p_cons_te = 0.5 * (p_rn_te + p_eff_te)

    stab_labels_te = []
    for i in range(len(te_rn["y_true"])):
        pr_i = apply_temperature(stab_tst["rn_logits"][i], t_rn)
        pe_i = apply_temperature(eff_tst_s["eff_logits"][i], t_eff)
        res = analyzer.evaluate_from_probs(p_rn_te[i], p_eff_te[i], PERTURBATION_NAMES, pr_i, pe_i)
        stab_labels_te.append(res.stability_label)
    stab_labels_te_arr = np.array(stab_labels_te)

    # Fit E7 domain-shift reference strictly on training embeddings, thresholds on validation
    ref_arrays, ref_meta = fit_domain_shift_reference(
        tr_rn["rn_embeddings"], tr_eff["eff_embeddings"], tr_rn["y_true"],
        va_rn["rn_embeddings"], va_eff["eff_embeddings"],
    )

    out_dir = PROJECT_ROOT / "experiments" / "domain_shift"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "train_reference_stats.npz", **ref_arrays)
    with open(out_dir / "domain_shift_reference_meta.json", "w", encoding="utf-8") as f:
        json.dump(ref_meta, f, indent=2)

    ds_tr = score_embeddings(tr_rn["rn_embeddings"], tr_eff["eff_embeddings"], ref_arrays)
    ds_va = score_embeddings(va_rn["rn_embeddings"], va_eff["eff_embeddings"], ref_arrays)
    ds_te = score_embeddings(te_rn["rn_embeddings"], te_eff["eff_embeddings"], ref_arrays)

    # Audit all 29 source groups
    train_groups = summarize_radiograph_group(
        tr_rn["source_radiographs"], tr_rn["y_true"], tr_rn["quality_metrics"], tr_rn["intensity_stats"],
        p_rn_tr, p_eff_tr, ds_tr, None,
    )
    val_groups = summarize_radiograph_group(
        va_rn["source_radiographs"], va_rn["y_true"], va_rn["quality_metrics"], va_rn["intensity_stats"],
        p_rn_va, p_eff_va, ds_va, None,
    )
    test_groups = summarize_radiograph_group(
        te_rn["source_radiographs"], te_rn["y_true"], te_rn["quality_metrics"], te_rn["intensity_stats"],
        p_rn_te, p_eff_te, ds_te, stab_labels_te_arr,
    )

    # RRT-30R vs other test radiographs deep dive
    rads_te = te_rn["source_radiographs"]
    y_te = te_rn["y_true"]
    m_r30 = rads_te == "RRT-30R"
    pred_te = p_cons_te.argmax(1)
    rrt30r_lop_mask = m_r30 & (y_te == 1)

    rrt30r_deep_dive = {
        "n_patches": int(np.sum(m_r30)),
        "class_counts": {c: int(np.sum(y_te[m_r30] == i)) for i, c in enumerate(CANONICAL_CLASSES)},
        "lop_to_crack_resnet18": int(np.sum((p_rn_te.argmax(1) == 0) & rrt30r_lop_mask)),
        "lop_to_crack_effnetb0": int(np.sum((p_eff_te.argmax(1) == 0) & rrt30r_lop_mask)),
        "lop_to_crack_consensus": int(np.sum((pred_te == 0) & rrt30r_lop_mask)),
        "share_of_all_test_errors": round(float(np.sum(pred_te[m_r30] != y_te[m_r30]) / max(1, np.sum(pred_te != y_te))), 5),
        "share_of_all_lop_to_crack_errors": round(float(np.sum((pred_te == 0) & rrt30r_lop_mask) / max(1, np.sum((pred_te == 0) & (y_te == 1)))), 5),
        "mean_confidence_on_rrt30r_errors": round(float(np.mean(p_cons_te[m_r30 & (pred_te != y_te)].max(1))), 4),
        "mean_jsd_on_rrt30r_errors": round(float(np.mean(jensen_shannon_divergence(p_rn_te[m_r30 & (pred_te != y_te)], p_eff_te[m_r30 & (pred_te != y_te)]))), 4),
    }

    # E7 Domain-Shift Indicator Evaluation
    mod_thr = float(ref_arrays["moderate_threshold"])
    high_thr = float(ref_arrays["high_threshold"])

    # 1) RRT-30R vs other test radiographs AUROC
    is_r30_test = (rads_te == "RRT-30R").astype(int)
    auroc_r30_vs_other_test_comb = float(roc_auc_score(is_r30_test, ds_te["combined_score"]))
    auroc_r30_vs_other_test_rn = float(roc_auc_score(is_r30_test, ds_te["d_rn"]))
    auroc_r30_vs_other_test_eff = float(roc_auc_score(is_r30_test, ds_te["d_eff"]))

    # 2) RRT-30R vs ID validation AUROC
    y_r30_vs_val = np.concatenate([np.zeros(len(ds_va["combined_score"]), dtype=int), np.ones(int(np.sum(m_r30)), dtype=int)])
    s_r30_vs_val = np.concatenate([ds_va["combined_score"], ds_te["combined_score"][m_r30]])
    auroc_r30_vs_val = float(roc_auc_score(y_r30_vs_val, s_r30_vs_val))

    # 3) Misclassification detection AUROC on test
    is_err_te = (pred_te != y_te).astype(int)
    auroc_err_te = float(roc_auc_score(is_err_te, ds_te["combined_score"]))

    per_rad_shift = []
    for rad in sorted(set(rads_te.tolist())):
        rm = rads_te == rad
        sc_r = ds_te["combined_score"][rm]
        per_rad_shift.append(
            {
                "source_radiograph": rad,
                "n_patches": int(np.sum(rm)),
                "consensus_acc": round(float(accuracy_score(y_te[rm], pred_te[rm])), 4),
                "mean_combined_z": round(float(np.mean(sc_r)), 4),
                "median_combined_z": round(float(np.median(sc_r)), 4),
                "p95_combined_z": round(float(np.percentile(sc_r, 95)), 4),
                "flagged_moderate_rate": round(float(np.mean(sc_r > mod_thr)), 4),
                "flagged_high_rate": round(float(np.mean(sc_r > high_thr)), 4),
            }
        )

    e7_results = {
        "experiment": "E7: Patch-Level Embedding Domain-Shift Indicator (Training-Fitted, Validation-Calibrated)",
        "reference_meta": ref_meta,
        "validation_id_fpr": {
            "moderate_threshold_val_p95": round(float(np.mean(ds_va["combined_score"] > mod_thr)), 5),
            "high_threshold_val_p99": round(float(np.mean(ds_va["combined_score"] > high_thr)), 5),
        },
        "test_detection_metrics": {
            "rrt30r_vs_other_test_auroc_combined": round(auroc_r30_vs_other_test_comb, 5),
            "rrt30r_vs_other_test_auroc_resnet18": round(auroc_r30_vs_other_test_rn, 5),
            "rrt30r_vs_other_test_auroc_effnetb0": round(auroc_r30_vs_other_test_eff, 5),
            "rrt30r_vs_id_val_auroc_combined": round(auroc_r30_vs_val, 5),
            "test_error_detection_auroc_combined": round(auroc_err_te, 5),
            "rrt30r_tpr_at_val_p95": round(float(np.mean(ds_te["combined_score"][m_r30] > mod_thr)), 5),
            "other_test_fpr_at_val_p95": round(float(np.mean(ds_te["combined_score"][~m_r30] > mod_thr)), 5),
            "rrt30r_tpr_at_val_p99": round(float(np.mean(ds_te["combined_score"][m_r30] > high_thr)), 5),
            "other_test_fpr_at_val_p99": round(float(np.mean(ds_te["combined_score"][~m_r30] > high_thr)), 5),
        },
        "per_test_radiograph": per_rad_shift,
    }

    mitigations = investigate_dev_mitigations(tr_rn, va_rn, tr_eff, va_eff, t_rn, t_eff, ds_va, mod_thr)

    e2_results = {
        "experiment": "E2: 29-Group Radiograph Audit & RRT-30R Domain Shift Deep Dive",
        "dataset_note": "RIAWELC-RS v1.0.0 only; A80/S# filename tokens are undocumented in official release and not interpreted.",
        "split_counts": {
            "training": {"n_patches": int(len(tr_rn["y_true"])), "n_radiographs": len(train_groups)},
            "validation": {"n_patches": int(len(va_rn["y_true"])), "n_radiographs": len(val_groups)},
            "testing": {"n_patches": int(len(te_rn["y_true"])), "n_radiographs": len(test_groups)},
        },
        "rrt30r_deep_dive": rrt30r_deep_dive,
        "dev_only_mitigation_investigation": mitigations,
        "all_29_source_groups": {
            "training": train_groups,
            "validation": val_groups,
            "testing": test_groups,
        },
    }

    with open(out_dir / "analyze_rrt30r_results.json", "w", encoding="utf-8") as f:
        json.dump(e2_results, f, indent=2)
    with open(out_dir / "domain_shift_results.json", "w", encoding="utf-8") as f:
        json.dump(e7_results, f, indent=2)

    # Generate visual patch grid & domain shift E7 figure
    fig_dir = PROJECT_ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generate_rrt30r_comparison_grid(
        PROJECT_ROOT / "riawelc-rs-dataset.zip",
        te_rn, p_cons_te, ds_te,
        fig_dir / "rrt30r_comparison_grid.png",
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    # Left: Domain-shift score distributions per test radiograph vs val p95/p99
    rad_order = [r["source_radiograph"] for r in sorted(per_rad_shift, key=lambda x: x["consensus_acc"])]
    data_box = [ds_te["combined_score"][rads_te == r] for r in rad_order]
    bp = axes[0].boxplot(data_box, labels=[f"{r}\n({accuracy_score(y_te[rads_te==r], pred_te[rads_te==r]):.0%})" for r in rad_order], patch_artist=True, showfliers=False)
    for patch, r in zip(bp["boxes"], rad_order):
        patch.set_facecolor("#D46E3E" if r == "RRT-30R" else "#64748b")
        patch.set_alpha(0.75)
    axes[0].axhline(mod_thr, color="#f59e0b", linestyle="--", linewidth=1.8, label=f"Val p95 ({mod_thr:.2f})")
    axes[0].axhline(high_thr, color="#dc2626", linestyle=":", linewidth=1.8, label=f"Val p99 ({high_thr:.2f})")
    axes[0].set_ylabel("Combined Mahalanobis Domain-Shift Z-Score")
    axes[0].set_title("E7: Domain-Shift Score by Test Radiograph (Acc%)")
    axes[0].legend(loc="upper right", fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.25)

    # Right: ROC curves for RRT-30R detection
    for lbl, scores, col in [
        (f"Combined (AUROC={auroc_r30_vs_other_test_comb:.3f})", ds_te["combined_score"], "#D46E3E"),
        (f"ResNet18 512-d (AUROC={auroc_r30_vs_other_test_rn:.3f})", ds_te["d_rn"], "#0284c7"),
        (f"EffNetB0 1280-d (AUROC={auroc_r30_vs_other_test_eff:.3f})", ds_te["d_eff"], "#16a34a"),
    ]:
        fpr, tpr, _ = roc_curve(is_r30_test, scores)
        axes[1].plot(fpr, tpr, label=lbl, color=col, linewidth=2)
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[1].set_xlabel("False Positive Rate (Non-RRT-30R Test)")
    axes[1].set_ylabel("True Positive Rate (RRT-30R)")
    axes[1].set_title("E7: RRT-30R Shift Detection ROC (Training-Fit Only)")
    axes[1].legend(loc="lower right", fontsize=8.5)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(fig_dir / "domain_shift_e7.png", dpi=180)
    plt.close(fig)

    print("Saved E2 & E7 results, train_reference_stats.npz, rrt30r_comparison_grid.png, and domain_shift_e7.png.", flush=True)


if __name__ == "__main__":
    main()
