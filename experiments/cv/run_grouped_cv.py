"""
Track B Grouped Evaluation & Uncertainty (E11 + E3):
  - Checks 5-fold StratifiedGroupKFold vs GroupKFold feasibility across all 29 radiographs.
  - Mode 1 (--mode local_diagnostic): Executes locally on CPU using cached/extracted
    logits and embeddings:
      * Track A vs Track B labeling (explicitly distinguishing executed diagnostics vs
        unexecuted full end-to-end Kaggle T4 fold retraining).
      * 6-radiograph cluster bootstrap 95% CIs vs patch-level bootstrap 95% CIs.
      * Leave-One-Radiograph-Out (LORO) sensitivity on the 6 test radiographs & 8 val radiographs.
      * Individual, Mean Ensemble, and Independently Calibrated Ensemble calibration
        (ECE / Brier / NLL) on Track A val/test AND grouped-val 8-fold LORO OOF.
      * 5-fold StratifiedGroupKFold (29 radiographs) frozen-embedding linear-probe diagnostic.
  - Mode 2 (--mode kaggle_retrain): Full Kaggle T4 fold-retraining pipeline (ResNet18 PyTorch
    + EfficientNetB0 TF/Keras in isolated stages) across the 5 StratifiedGroupKFold folds.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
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
from scipy.optimize import minimize_scalar
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from backend.calibration.manager import (
    CalibrationManager,
    apply_temperature,
    compute_calibration_metrics,
)

CANONICAL_CLASSES = ["crack", "lack_of_penetration", "no_defect", "porosity"]


def collect_all_29_entries(zip_path: Path) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if not name.endswith(".png"):
                continue
            parts = name.split("/")
            if len(parts) < 4 or parts[1] not in ("training", "validation", "testing"):
                continue
            cls_name = parts[2]
            if cls_name not in CANONICAL_CLASSES:
                continue
            fname = parts[-1]
            rad = fname.split("_Img", 1)[0] if "_Img" in fname else fname
            entries.append(
                {
                    "zip_path": name,
                    "filename": fname,
                    "split": parts[1],
                    "class_name": cls_name,
                    "label": CANONICAL_CLASSES.index(cls_name),
                    "source_radiograph": rad,
                }
            )
    return entries


def check_cv_feasibility(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    y = np.array([e["label"] for e in entries], dtype=np.int64)
    g = np.array([e["source_radiograph"] for e in entries])
    sp = np.array([e["split"] for e in entries])

    def summarize_splitter(splitter, y_arr, g_arr) -> Dict[str, Any]:
        folds = []
        any_missing = False
        for fold_idx, (tr_idx, va_idx) in enumerate(splitter.split(np.zeros(len(y_arr)), y_arr, g_arr)):
            va_rads = sorted(set(g_arr[va_idx].tolist()))
            tr_rads = sorted(set(g_arr[tr_idx].tolist()))
            counts = {c: int(np.sum(y_arr[va_idx] == i)) for i, c in enumerate(CANONICAL_CLASSES)}
            missing = [c for c, cnt in counts.items() if cnt == 0]
            if missing:
                any_missing = True
            folds.append(
                {
                    "fold": fold_idx,
                    "n_train_patches": int(len(tr_idx)),
                    "n_val_patches": int(len(va_idx)),
                    "n_train_radiographs": len(tr_rads),
                    "n_val_radiographs": len(va_rads),
                    "val_radiographs": va_rads,
                    "val_class_counts": counts,
                    "missing_classes": missing,
                }
            )
        return {
            "feasible_all_classes_present": not any_missing,
            "folds": folds,
        }

    sgkf_29 = summarize_splitter(StratifiedGroupKFold(n_splits=5), y, g)
    gkf_29 = summarize_splitter(GroupKFold(n_splits=5), y, g)

    dev_mask = (sp == "training") | (sp == "validation")
    sgkf_23_dev = summarize_splitter(StratifiedGroupKFold(n_splits=5), y[dev_mask], g[dev_mask])

    return {
        "total_patches": int(len(y)),
        "total_radiographs": int(len(set(g.tolist()))),
        "stratified_group_kfold_5_all29": sgkf_29,
        "group_kfold_5_all29": gkf_29,
        "stratified_group_kfold_5_dev23": sgkf_23_dev,
    }


def compute_basic_metrics(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, Any]:
    pred = probs.argmax(axis=1)
    acc = float(accuracy_score(y_true, pred))
    bacc = float(balanced_accuracy_score(y_true, pred))
    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, pred, labels=[0, 1, 2, 3]).tolist()
    return {
        "n": int(len(y_true)),
        "accuracy": round(acc, 5),
        "balanced_accuracy": round(bacc, 5),
        "macro_precision": round(float(mp), 5),
        "macro_recall": round(float(mr), 5),
        "macro_f1": round(float(mf1), 5),
        "confusion_matrix": cm,
    }


def bootstrap_patch_vs_cluster(
    y_true: np.ndarray,
    preds: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    correct = (preds == y_true).astype(np.float64)
    uniq_groups = sorted(set(groups.tolist()))
    group_indices = [np.where(groups == g)[0] for g in uniq_groups]
    k_groups = len(uniq_groups)

    patch_acc = np.empty(n_boot, dtype=np.float64)
    cluster_acc = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        p_idx = rng.integers(0, n, size=n)
        patch_acc[b] = float(np.mean(correct[p_idx]))

        g_pick = rng.integers(0, k_groups, size=k_groups)
        c_idx = np.concatenate([group_indices[i] for i in g_pick])
        cluster_acc[b] = float(np.mean(correct[c_idx]))

    return {
        "point_accuracy": round(float(np.mean(correct)), 5),
        "n_patches": int(n),
        "n_clusters": int(k_groups),
        "n_bootstrap": int(n_boot),
        "patch_ci95": [round(float(np.percentile(patch_acc, 2.5)), 5), round(float(np.percentile(patch_acc, 97.5)), 5)],
        "patch_std": round(float(np.std(patch_acc)), 5),
        "cluster_ci95": [round(float(np.percentile(cluster_acc, 2.5)), 5), round(float(np.percentile(cluster_acc, 97.5)), 5)],
        "cluster_std": round(float(np.std(cluster_acc)), 5),
        "ci_width_ratio": round(
            float((np.percentile(cluster_acc, 97.5) - np.percentile(cluster_acc, 2.5))
                  / max(1e-9, np.percentile(patch_acc, 97.5) - np.percentile(patch_acc, 2.5))),
            2,
        ),
    }


def fit_ensemble_temperature_from_probs(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Fit scalar temperature T_ens on log(probs) minimizing NLL (equivalent to power scaling p^(1/T))."""
    log_p = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0))
    y_true = np.asarray(y_true, dtype=np.int64)
    n = len(y_true)

    def nll_obj(temp: float) -> float:
        p = apply_temperature(log_p, temp)
        p_true = np.clip(p[np.arange(n), y_true], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll_obj, bounds=(0.15, 10.0), method="bounded")
    return float(round(res.x, 6))


def compute_calibration_suite(
    rn_logits_val: np.ndarray,
    eff_logits_val: np.ndarray,
    y_val: np.ndarray,
    rn_logits_test: np.ndarray,
    eff_logits_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict[str, Any]:
    """Compare individual calibration, uncalibrated mean, calibrated mean, and independently calibrated ensemble."""
    cal_mgr = CalibrationManager()
    cal_mgr.fit_from_validation(rn_logits_val, eff_logits_val, y_val)
    t_rn = cal_mgr.resnet18_temperature
    t_eff = cal_mgr.efficientnetb0_temperature

    # Validation probabilities
    p_rn_v_raw = apply_temperature(rn_logits_val, 1.0)
    p_eff_v_raw = apply_temperature(eff_logits_val, 1.0)
    p_rn_v_cal = apply_temperature(rn_logits_val, t_rn)
    p_eff_v_cal = apply_temperature(eff_logits_val, t_eff)

    p_ens_v_raw_mean = 0.5 * (p_rn_v_raw + p_eff_v_raw)
    p_ens_v_cal_mean = 0.5 * (p_rn_v_cal + p_eff_v_cal)

    # Ensemble-level independent temperature scaling fitted on validation ONLY:
    # Option A: Power-scaling mean calibrated probability vector (softmax(log(p_mean_cal) / T_ens))
    t_ens_prob = fit_ensemble_temperature_from_probs(p_ens_v_cal_mean, y_val)
    p_ens_v_cal_indep = apply_temperature(np.log(np.clip(p_ens_v_cal_mean, 1e-12, 1.0)), t_ens_prob)

    # Option B: Temperature scaling on mean calibrated logits 0.5*(z_rn/T_rn + z_eff/T_eff)
    z_ens_v = 0.5 * (rn_logits_val / t_rn + eff_logits_val / t_eff)
    t_ens_logit = CalibrationManager.fit_temperature(z_ens_v, y_val)
    p_ens_v_logit_indep = apply_temperature(z_ens_v, t_ens_logit)

    # Evaluate on Test (untouched during fitting)
    p_rn_t_raw = apply_temperature(rn_logits_test, 1.0)
    p_eff_t_raw = apply_temperature(eff_logits_test, 1.0)
    p_rn_t_cal = apply_temperature(rn_logits_test, t_rn)
    p_eff_t_cal = apply_temperature(eff_logits_test, t_eff)

    p_ens_t_raw_mean = 0.5 * (p_rn_t_raw + p_eff_t_raw)
    p_ens_t_cal_mean = 0.5 * (p_rn_t_cal + p_eff_t_cal)
    p_ens_t_cal_indep = apply_temperature(np.log(np.clip(p_ens_t_cal_mean, 1e-12, 1.0)), t_ens_prob)
    z_ens_t = 0.5 * (rn_logits_test / t_rn + eff_logits_test / t_eff)
    p_ens_t_logit_indep = apply_temperature(z_ens_t, t_ens_logit)

    def summarize(p_v, p_t):
        mv = compute_calibration_metrics(p_v, y_val)
        mt = compute_calibration_metrics(p_t, y_test)
        return {
            "val": {"ece": mv.ece, "brier_score": mv.brier_score, "nll": mv.nll, "accuracy": mv.accuracy, "mean_confidence": mv.mean_confidence},
            "test": {"ece": mt.ece, "brier_score": mt.brier_score, "nll": mt.nll, "accuracy": mt.accuracy, "mean_confidence": mt.mean_confidence},
        }

    return {
        "temperatures_fitted_on_val": {
            "T_resnet18": t_rn,
            "T_efficientnetb0": t_eff,
            "T_ensemble_prob_power": t_ens_prob,
            "T_ensemble_mean_logit": t_ens_logit,
        },
        "models": {
            "resnet18_uncalibrated": summarize(p_rn_v_raw, p_rn_t_raw),
            "resnet18_calibrated": summarize(p_rn_v_cal, p_rn_t_cal),
            "efficientnetb0_uncalibrated": summarize(p_eff_v_raw, p_eff_t_raw),
            "efficientnetb0_calibrated": summarize(p_eff_v_cal, p_eff_t_cal),
            "ensemble_uncalibrated_mean": summarize(p_ens_v_raw_mean, p_ens_t_raw_mean),
            "ensemble_mean_of_calibrated": summarize(p_ens_v_cal_mean, p_ens_t_cal_mean),
            "ensemble_independently_calibrated_prob": summarize(p_ens_v_cal_indep, p_ens_t_cal_indep),
            "ensemble_independently_calibrated_logit": summarize(p_ens_v_logit_indep, p_ens_t_logit_indep),
        },
    }


def loro_calibration_on_val(
    rn_logits_val: np.ndarray,
    eff_logits_val: np.ndarray,
    y_val: np.ndarray,
    rads_val: np.ndarray,
) -> Dict[str, Any]:
    """Leave-One-Radiograph-Out OOF calibration across the 8 validation source radiographs."""
    uniq = sorted(set(rads_val.tolist()))
    n = len(y_val)
    oof_rn_raw = apply_temperature(rn_logits_val, 1.0)
    oof_eff_raw = apply_temperature(eff_logits_val, 1.0)
    oof_ens_raw = 0.5 * (oof_rn_raw + oof_eff_raw)

    oof_rn_cal = np.zeros_like(oof_rn_raw)
    oof_eff_cal = np.zeros_like(oof_eff_raw)
    oof_ens_mean_cal = np.zeros_like(oof_rn_raw)
    oof_ens_indep_cal = np.zeros_like(oof_rn_raw)

    fold_temps = []
    for rad in uniq:
        te_m = rads_val == rad
        tr_m = ~te_m
        t_rn = CalibrationManager.fit_temperature(rn_logits_val[tr_m], y_val[tr_m])
        t_eff = CalibrationManager.fit_temperature(eff_logits_val[tr_m], y_val[tr_m])

        p_rn_tr = apply_temperature(rn_logits_val[tr_m], t_rn)
        p_eff_tr = apply_temperature(eff_logits_val[tr_m], t_eff)
        t_ens = fit_ensemble_temperature_from_probs(0.5 * (p_rn_tr + p_eff_tr), y_val[tr_m])

        p_rn_te = apply_temperature(rn_logits_val[te_m], t_rn)
        p_eff_te = apply_temperature(eff_logits_val[te_m], t_eff)
        p_mean_te = 0.5 * (p_rn_te + p_eff_te)
        p_indep_te = apply_temperature(np.log(np.clip(p_mean_te, 1e-12, 1.0)), t_ens)

        oof_rn_cal[te_m] = p_rn_te
        oof_eff_cal[te_m] = p_eff_te
        oof_ens_mean_cal[te_m] = p_mean_te
        oof_ens_indep_cal[te_m] = p_indep_te
        fold_temps.append({"held_out_radiograph": rad, "n": int(np.sum(te_m)), "T_rn": t_rn, "T_eff": t_eff, "T_ens": t_ens})

    def mdict(p):
        m = compute_calibration_metrics(p, y_val)
        return {"ece": m.ece, "brier_score": m.brier_score, "nll": m.nll, "accuracy": m.accuracy, "mean_confidence": m.mean_confidence}

    return {
        "n_val": int(n),
        "n_radiograph_folds": len(uniq),
        "fold_temperatures": fold_temps,
        "oof_metrics": {
            "resnet18_uncalibrated": mdict(oof_rn_raw),
            "resnet18_oof_calibrated": mdict(oof_rn_cal),
            "efficientnetb0_uncalibrated": mdict(oof_eff_raw),
            "efficientnetb0_oof_calibrated": mdict(oof_eff_cal),
            "ensemble_uncalibrated_mean": mdict(oof_ens_raw),
            "ensemble_mean_of_oof_calibrated": mdict(oof_ens_mean_cal),
            "ensemble_independently_oof_calibrated": mdict(oof_ens_indep_cal),
        },
    }


def run_frozen_embedding_5fold_probe() -> Dict[str, Any] | None:
    """
    Diagnostic Track B evaluation across all 29 radiographs using frozen ResNet18 (512-d)
    and EfficientNetB0 (1280-d) embeddings if extracted caches are present.
    Explicitly labeled as a frozen-feature linear-probe diagnostic (NOT full CNN retraining).
    """
    emb_dir = PROJECT_ROOT / "experiments" / "domain_shift" / "cache"
    req_files = [
        emb_dir / "train_rn_emb.npz", emb_dir / "val_rn_emb.npz", emb_dir / "test_rn_emb.npz",
        emb_dir / "train_eff_emb.npz", emb_dir / "val_eff_emb.npz", emb_dir / "test_eff_emb.npz",
    ]
    if not all(p.exists() for p in req_files):
        return None

    tr_rn = np.load(emb_dir / "train_rn_emb.npz", allow_pickle=False)
    va_rn = np.load(emb_dir / "val_rn_emb.npz", allow_pickle=False)
    te_rn = np.load(emb_dir / "test_rn_emb.npz", allow_pickle=False)
    tr_eff = np.load(emb_dir / "train_eff_emb.npz", allow_pickle=False)
    va_eff = np.load(emb_dir / "val_eff_emb.npz", allow_pickle=False)
    te_eff = np.load(emb_dir / "test_eff_emb.npz", allow_pickle=False)

    y_all = np.concatenate([tr_rn["y_true"], va_rn["y_true"], te_rn["y_true"]], axis=0)
    rads_all = np.concatenate([tr_rn["source_radiographs"], va_rn["source_radiographs"], te_rn["source_radiographs"]], axis=0)
    X_rn = np.concatenate([tr_rn["rn_embeddings"], va_rn["rn_embeddings"], te_rn["rn_embeddings"]], axis=0)
    X_eff = np.concatenate([tr_eff["eff_embeddings"], va_eff["eff_embeddings"], te_eff["eff_embeddings"]], axis=0)

    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_rn_logits = np.zeros((len(y_all), 4), dtype=np.float64)
    oof_eff_logits = np.zeros((len(y_all), 4), dtype=np.float64)
    oof_rn_cal_probs = np.zeros((len(y_all), 4), dtype=np.float64)
    oof_eff_cal_probs = np.zeros((len(y_all), 4), dtype=np.float64)
    oof_ens_indep_probs = np.zeros((len(y_all), 4), dtype=np.float64)

    def _fit_linear_probe(X_tr_raw: np.ndarray, y_tr_arr: np.ndarray, X_eval_raw: np.ndarray) -> np.ndarray:
        """Fit L2-regularized multinomial linear probe on standardized embeddings via PyTorch AdamW (fast on CPU)."""
        import torch
        import torch.nn as nn

        mu = X_tr_raw.mean(axis=0, keepdims=True)
        sd = np.maximum(X_tr_raw.std(axis=0, keepdims=True), 1e-6)
        X_tr_n = ((X_tr_raw - mu) / sd).astype(np.float32)
        X_ev_n = ((X_eval_raw - mu) / sd).astype(np.float32)

        counts = np.bincount(y_tr_arr, minlength=4).astype(np.float32)
        w = torch.tensor(counts.sum() / (4.0 * np.maximum(counts, 1.0)), dtype=torch.float32)
        torch.manual_seed(42)
        layer = nn.Linear(X_tr_n.shape[1], 4)
        opt = torch.optim.AdamW(layer.parameters(), lr=1e-2, weight_decay=1e-2)
        crit = nn.CrossEntropyLoss(weight=w)

        xt = torch.from_numpy(X_tr_n)
        yt = torch.from_numpy(y_tr_arr.astype(np.int64))
        layer.train()
        for _ in range(80):
            opt.zero_grad()
            loss = crit(layer(xt), yt)
            loss.backward()
            opt.step()

        layer.eval()
        with torch.no_grad():
            return layer(torch.from_numpy(X_ev_n)).numpy().astype(np.float64)

    fold_rows = []
    for f_idx, (tr_idx, va_idx) in enumerate(sgkf.split(X_rn, y_all, rads_all)):
        # Inner calibration split on training radiographs (StratifiedGroupKFold on tr_idx)
        inner_sgkf = StratifiedGroupKFold(n_splits=4)
        in_tr_rel, in_cal_rel = next(inner_sgkf.split(X_rn[tr_idx], y_all[tr_idx], rads_all[tr_idx]))
        fit_idx = tr_idx[in_tr_rel]
        cal_idx = tr_idx[in_cal_rel]

        print(f"  [5-fold probe] fold {f_idx}/4...", flush=True)
        cal_lg_rn = _fit_linear_probe(X_rn[fit_idx], y_all[fit_idx], X_rn[cal_idx])
        cal_lg_eff = _fit_linear_probe(X_eff[fit_idx], y_all[fit_idx], X_eff[cal_idx])

        t_rn = CalibrationManager.fit_temperature(cal_lg_rn, y_all[cal_idx])
        t_eff = CalibrationManager.fit_temperature(cal_lg_eff, y_all[cal_idx])
        p_cal_mean = 0.5 * (apply_temperature(cal_lg_rn, t_rn) + apply_temperature(cal_lg_eff, t_eff))
        t_ens = fit_ensemble_temperature_from_probs(p_cal_mean, y_all[cal_idx])

        # Refit probes on full tr_idx for OOF prediction using inner-fitted temperatures
        va_lg_rn = _fit_linear_probe(X_rn[tr_idx], y_all[tr_idx], X_rn[va_idx])
        va_lg_eff = _fit_linear_probe(X_eff[tr_idx], y_all[tr_idx], X_eff[va_idx])
        p_rn_va = apply_temperature(va_lg_rn, t_rn)
        p_eff_va = apply_temperature(va_lg_eff, t_eff)
        p_mean_va = 0.5 * (p_rn_va + p_eff_va)
        p_indep_va = apply_temperature(np.log(np.clip(p_mean_va, 1e-12, 1.0)), t_ens)

        oof_rn_logits[va_idx] = va_lg_rn
        oof_eff_logits[va_idx] = va_lg_eff
        oof_rn_cal_probs[va_idx] = p_rn_va
        oof_eff_cal_probs[va_idx] = p_eff_va
        oof_ens_indep_probs[va_idx] = p_indep_va

        m_ens = compute_basic_metrics(y_all[va_idx], p_mean_va)
        fold_rows.append(
            {
                "fold": f_idx,
                "n_val": int(len(va_idx)),
                "val_radiographs": sorted(set(rads_all[va_idx].tolist())),
                "T_rn": t_rn,
                "T_eff": t_eff,
                "T_ens": t_ens,
                "resnet_probe_acc": round(float(accuracy_score(y_all[va_idx], p_rn_va.argmax(1))), 5),
                "effnet_probe_acc": round(float(accuracy_score(y_all[va_idx], p_eff_va.argmax(1))), 5),
                "dual_probe_acc": m_ens["accuracy"],
                "dual_probe_macro_f1": m_ens["macro_f1"],
            }
        )

    oof_rn_raw = apply_temperature(oof_rn_logits, 1.0)
    oof_eff_raw = apply_temperature(oof_eff_logits, 1.0)
    oof_mean_cal = 0.5 * (oof_rn_cal_probs + oof_eff_cal_probs)

    def cal_dict(p):
        m = compute_calibration_metrics(p, y_all)
        return {"ece": m.ece, "brier_score": m.brier_score, "nll": m.nll, "accuracy": m.accuracy}

    per_rad_oof = []
    for r in sorted(set(rads_all.tolist())):
        m = rads_all == r
        per_rad_oof.append(
            {
                "source_radiograph": r,
                "n_patches": int(np.sum(m)),
                "dual_probe_accuracy": round(float(accuracy_score(y_all[m], oof_mean_cal[m].argmax(1))), 5),
            }
        )

    return {
        "note": (
            "DIAGNOSTIC ONLY (Track B Frozen-Embedding Linear Probe): Fits L2-regularized multinomial "
            "logistic probes on frozen ResNet18 (512-d) and EfficientNetB0 (1280-d) features across 5-fold "
            "StratifiedGroupKFold over all 29 radiographs. Full end-to-end CNN fold retraining requires Kaggle T4 GPU (--mode kaggle_retrain)."
        ),
        "caveat": "Frozen backbones were originally trained on the official 15-radiograph training split, so cross-radiograph probe generalization is optimistic for original train radiographs and realistic mainly for inspecting group variance.",
        "fold_results": fold_rows,
        "oof_summary": {
            "resnet_probe": compute_basic_metrics(y_all, oof_rn_cal_probs),
            "effnet_probe": compute_basic_metrics(y_all, oof_eff_cal_probs),
            "dual_probe": compute_basic_metrics(y_all, oof_mean_cal),
            "fold_acc_mean_std": {
                "resnet": [round(float(np.mean([f["resnet_probe_acc"] for f in fold_rows])), 5), round(float(np.std([f["resnet_probe_acc"] for f in fold_rows])), 5)],
                "effnet": [round(float(np.mean([f["effnet_probe_acc"] for f in fold_rows])), 5), round(float(np.std([f["effnet_probe_acc"] for f in fold_rows])), 5)],
                "dual": [round(float(np.mean([f["dual_probe_acc"] for f in fold_rows])), 5), round(float(np.std([f["dual_probe_acc"] for f in fold_rows])), 5)],
            },
        },
        "oof_calibration": {
            "resnet_probe_uncalibrated": cal_dict(oof_rn_raw),
            "resnet_probe_calibrated": cal_dict(oof_rn_cal_probs),
            "effnet_probe_uncalibrated": cal_dict(oof_eff_raw),
            "effnet_probe_calibrated": cal_dict(oof_eff_cal_probs),
            "ensemble_mean_of_calibrated": cal_dict(oof_mean_cal),
            "ensemble_independently_calibrated": cal_dict(oof_ens_indep_probs),
        },
        "per_radiograph_oof": per_rad_oof,
    }


def run_local_diagnostic() -> None:
    zip_path = PROJECT_ROOT / "riawelc-rs-dataset.zip"
    entries = collect_all_29_entries(zip_path)
    feasibility = check_cv_feasibility(entries)

    val = np.load(PROJECT_ROOT / "experiments" / "baseline" / "cache" / "validation_cache.npz", allow_pickle=False)
    tst = np.load(PROJECT_ROOT / "experiments" / "baseline" / "cache" / "testing_cache.npz", allow_pickle=False)
    with open(PROJECT_ROOT / "configs" / "default_config.json", encoding="utf-8") as f:
        cfg = json.load(f)

    t_rn = float(cfg["calibration"]["resnet18_temperature"])
    t_eff = float(cfg["calibration"]["efficientnetb0_temperature"])

    p_rn_t = apply_temperature(tst["rn_logits"], t_rn)
    p_eff_t = apply_temperature(tst["eff_logits"], t_eff)
    p_dual_t = 0.5 * (p_rn_t + p_eff_t)
    y_test = tst["y_true"]
    rads_test = tst["source_radiographs"]

    p_rn_v = apply_temperature(val["rn_logits"], t_rn)
    p_eff_v = apply_temperature(val["eff_logits"], t_eff)
    p_dual_v = 0.5 * (p_rn_v + p_eff_v)
    y_val = val["y_true"]
    rads_val = val["source_radiographs"]

    # 1. Patch vs 6-radiograph cluster bootstrap CIs on Test
    ci_comparison = {
        "resnet18": bootstrap_patch_vs_cluster(y_test, p_rn_t.argmax(1), rads_test, n_boot=5000, seed=42),
        "efficientnetb0": bootstrap_patch_vs_cluster(y_test, p_eff_t.argmax(1), rads_test, n_boot=5000, seed=43),
        "dual_consensus": bootstrap_patch_vs_cluster(y_test, p_dual_t.argmax(1), rads_test, n_boot=5000, seed=44),
    }

    # 2. LORO sensitivity across the 6 test radiographs
    loro_test = []
    base_test_acc = float(accuracy_score(y_test, p_dual_t.argmax(1)))
    base_test_f1 = float(precision_recall_fscore_support(y_test, p_dual_t.argmax(1), average="macro", zero_division=0)[2])
    for rad in sorted(set(rads_test.tolist())):
        keep = rads_test != rad
        m_dual = compute_basic_metrics(y_test[keep], p_dual_t[keep])
        m_rn = compute_basic_metrics(y_test[keep], p_rn_t[keep])
        m_eff = compute_basic_metrics(y_test[keep], p_eff_t[keep])
        loro_test.append(
            {
                "dropped_radiograph": rad,
                "n_dropped": int(np.sum(~keep)),
                "n_remaining": int(np.sum(keep)),
                "resnet18_acc": m_rn["accuracy"],
                "efficientnetb0_acc": m_eff["accuracy"],
                "dual_consensus_acc": m_dual["accuracy"],
                "dual_consensus_macro_f1": m_dual["macro_f1"],
                "delta_dual_acc": round(m_dual["accuracy"] - base_test_acc, 5),
                "delta_dual_macro_f1": round(m_dual["macro_f1"] - base_test_f1, 5),
            }
        )

    # 3. LORO sensitivity across the 8 validation radiographs
    loro_val = []
    for rad in sorted(set(rads_val.tolist())):
        keep = rads_val != rad
        m_dual = compute_basic_metrics(y_val[keep], p_dual_v[keep])
        loro_val.append(
            {
                "dropped_radiograph": rad,
                "n_dropped": int(np.sum(~keep)),
                "n_remaining": int(np.sum(keep)),
                "dual_consensus_acc": m_dual["accuracy"],
                "dual_consensus_macro_f1": m_dual["macro_f1"],
            }
        )

    # 4. Track A + Ensemble-level Calibration + Track B 8-radiograph LORO OOF Calibration
    track_a_calibration = compute_calibration_suite(
        val["rn_logits"], val["eff_logits"], y_val,
        tst["rn_logits"], tst["eff_logits"], y_test,
    )
    track_b_val_loro_cal = loro_calibration_on_val(val["rn_logits"], val["eff_logits"], y_val, rads_val)

    # 5. Track B 5-fold StratifiedGroupKFold frozen-embedding linear-probe diagnostic (if caches exist)
    frozen_probe_5fold = run_frozen_embedding_5fold_probe()

    out = {
        "experiment": "E11 + E3: Track A vs Track B Grouped Evaluation, Cluster CIs, LORO & Calibration",
        "execution_status": {
            "track_a_fixed_split": "EXECUTED (15 train / 8 val / 6 test)",
            "track_b_cv_feasibility": "EXECUTED (all 29 radiographs)",
            "track_b_cluster_bootstrap_and_loro": "EXECUTED (6 test radiographs & 8 val radiographs)",
            "track_b_val_loro_oof_calibration": "EXECUTED (8 validation radiograph folds)",
            "track_b_frozen_embedding_5fold_probe": "EXECUTED" if frozen_probe_5fold is not None else "SKIPPED (extract embeddings first)",
            "track_b_full_kaggle_t4_cnn_retraining": "SCRIPT-READY ONLY (NOT EXECUTED LOCALLY; run --mode kaggle_retrain on Kaggle T4 GPU)",
        },
        "cv_feasibility_29_radiographs": feasibility,
        "track_a_vs_cluster_bootstrap_ci": ci_comparison,
        "loro_sensitivity_test_6_radiographs": loro_test,
        "loro_sensitivity_val_8_radiographs": loro_val,
        "calibration_track_a_and_ensemble": track_a_calibration,
        "calibration_track_b_val_loro_oof": track_b_val_loro_cal,
        "track_b_5fold_frozen_probe_diagnostic": frozen_probe_5fold,
    }

    out_dir = PROJECT_ROOT / "experiments" / "cv"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "grouped_cv_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # Generate clean summary plot
    fig_dir = PROJECT_ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: Patch vs Cluster 95% CIs
    models_k = ["resnet18", "efficientnetb0", "dual_consensus"]
    labels_k = ["ResNet18", "EfficientNetB0", "Dual Consensus"]
    xs = np.arange(len(models_k))
    for offset, ci_key, col, lbl in [
        (-0.15, "patch_ci95", "#0284c7", "Patch Bootstrap 95% CI (N=2,729)"),
        (0.15, "cluster_ci95", "#D46E3E", "Radiograph Cluster 95% CI (K=6)"),
    ]:
        pts = [ci_comparison[m]["point_accuracy"] * 100 for m in models_k]
        lo = [pts[i] - ci_comparison[m][ci_key][0] * 100 for i, m in enumerate(models_k)]
        hi = [ci_comparison[m][ci_key][1] * 100 - pts[i] for i, m in enumerate(models_k)]
        axes[0].errorbar(xs + offset, pts, yerr=[lo, hi], fmt="o", capsize=6, linewidth=2.5, markersize=7, color=col, label=lbl)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(labels_k)
    axes[0].set_ylim(50, 100)
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_title("Track A Patch CI vs Track B 6-Radiograph Cluster CI")
    axes[0].legend(loc="lower right", fontsize=8.5)
    axes[0].grid(alpha=0.25)

    # Right: LORO Test Sensitivity
    r_names = [f"Drop {row['dropped_radiograph']}" for row in loro_test]
    r_accs = [row["dual_consensus_acc"] * 100 for row in loro_test]
    colors = ["#16a34a" if row["dropped_radiograph"] == "RRT-30R" else "#475569" for row in loro_test]
    y_pos = np.arange(len(r_names))
    axes[1].barh(y_pos, r_accs, color=colors, alpha=0.88)
    axes[1].axvline(base_test_acc * 100, color="#D46E3E", linestyle="--", linewidth=2, label=f"Full Test ({base_test_acc*100:.2f}%)")
    for i, acc_v in enumerate(r_accs):
        axes[1].text(acc_v + 0.6, i, f"{acc_v:.1f}%", va="center", fontsize=9)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(r_names)
    axes[1].set_xlim(65, 102)
    axes[1].set_xlabel("Remaining Dual Consensus Accuracy (%)")
    axes[1].set_title("Leave-One-Radiograph-Out (LORO) Sensitivity (Test)")
    axes[1].legend(loc="lower right", fontsize=8.5)
    axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    plt.savefig(fig_dir / "grouped_cv_e11.png", dpi=180)
    plt.close(fig)
    print("Saved experiments/cv/grouped_cv_results.json and reports/figures/grouped_cv_e11.png", flush=True)


def run_kaggle_retrain_fold(fold: int, stage: str, epochs_head: int = 2, epochs_ft: int = 12, batch_size: int = 16) -> None:
    """
    Full Kaggle T4 5-fold StratifiedGroupKFold end-to-end CNN retraining mode.
    Runs ResNet18 (PyTorch) and EfficientNetB0 (TF/Keras) in isolated invocations.
    """
    zip_path = PROJECT_ROOT / "riawelc-rs-dataset.zip"
    entries = collect_all_29_entries(zip_path)
    y = np.array([e["label"] for e in entries], dtype=np.int64)
    g = np.array([e["source_radiograph"] for e in entries])

    sgkf = StratifiedGroupKFold(n_splits=5)
    splits = list(sgkf.split(np.zeros(len(y)), y, g))
    tr_idx, va_idx = splits[fold]

    out_dir = PROJECT_ROOT / "experiments" / "cv" / "kaggle_folds" / f"fold_{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

    if stage == "resnet":
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, Dataset
        from torchvision import models, transforms

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type != "cuda":
            print(f"[WARNING] Running --mode kaggle_retrain on {device}; Kaggle T4 GPU recommended.", flush=True)

        class ZipPatchDataset(Dataset):
            def __init__(self, idxs, transform):
                self.idxs = idxs
                self.transform = transform
                self.zf = zipfile.ZipFile(zip_path, "r")

            def __len__(self):
                return len(self.idxs)

            def __getitem__(self, i):
                e = entries[int(self.idxs[i])]
                with Image.open(io.BytesIO(self.zf.read(e["zip_path"]))) as img:
                    rgb = img.convert("RGB")
                return self.transform(rgb), int(e["label"])

        tf_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        tf_eval = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        ds_tr = ZipPatchDataset(tr_idx, tf_train)
        ds_va = ZipPatchDataset(va_idx, tf_eval)
        dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=2)
        dl_va = DataLoader(ds_va, batch_size=32, shuffle=False, num_workers=2)

        counts = np.bincount(y[tr_idx], minlength=4).astype(np.float32)
        weights = torch.tensor(counts.sum() / (4.0 * np.maximum(counts, 1.0)), device=device)
        crit = nn.CrossEntropyLoss(weight=weights)

        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, 4)
        model.to(device)

        # Stage 1: Head warmup
        for p in model.parameters():
            p.requires_grad = False
        for p in model.fc.parameters():
            p.requires_grad = True
        opt = torch.optim.AdamW(model.fc.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(epochs_head):
            model.train()
            for xb, yb in dl_tr:
                opt.zero_grad()
                loss = crit(model(xb.to(device)), yb.to(device))
                loss.backward()
                opt.step()

        # Stage 2: Full fine-tuning
        for p in model.parameters():
            p.requires_grad = True
        opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
        best_f1 = -1.0
        best_logits = None
        for _ in range(epochs_ft):
            model.train()
            for xb, yb in dl_tr:
                opt.zero_grad()
                loss = crit(model(xb.to(device)), yb.to(device))
                loss.backward()
                opt.step()
            model.eval()
            all_lg = []
            with torch.no_grad():
                for xb, _ in dl_va:
                    all_lg.append(model(xb.to(device)).cpu().numpy())
            va_lg = np.concatenate(all_lg, axis=0)
            f1 = float(precision_recall_fscore_support(y[va_idx], va_lg.argmax(1), average="macro", zero_division=0)[2])
            if f1 > best_f1:
                best_f1 = f1
                best_logits = va_lg
                torch.save(model.state_dict(), out_dir / "resnet18_best.pth")

        np.savez_compressed(out_dir / "oof_resnet18.npz", val_idx=va_idx, y_true=y[va_idx], logits=best_logits)
        print(f"[kaggle_retrain fold={fold} resnet18] best macro_f1={best_f1:.4f}", flush=True)

    elif stage == "effnet":
        os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
        sys.modules["pyarrow"] = None  # type: ignore[assignment]
        import cv2
        import tensorflow as tf
        import keras

        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)

        # Build grayscale-input EfficientNetB0 matching classifier_efficientnetb0_v1.keras contract
        inp = keras.Input(shape=(227, 227, 1), name="grayscale_input")
        x = keras.layers.Conv2D(3, (1, 1), padding="same", name="grayscale_to_rgb")(inp)
        base = keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_tensor=x)
        gap = keras.layers.GlobalAveragePooling2D(name="gap")(base.output)
        logits_layer = keras.layers.Dense(4, name="predictions_logits")(gap)
        probs_layer = keras.layers.Activation("softmax", name="predictions")(logits_layer)
        model = keras.Model(inputs=inp, outputs=probs_layer)

        def load_batch(idxs):
            xs, ys = [], []
            with zipfile.ZipFile(zip_path, "r") as zf:
                for i in idxs:
                    e = entries[int(i)]
                    with Image.open(io.BytesIO(zf.read(e["zip_path"]))) as img:
                        arr = np.asarray(img.convert("L"), dtype=np.uint8)
                    if arr.shape != (227, 227):
                        arr = cv2.resize(arr, (227, 227), interpolation=cv2.INTER_AREA)
                    xs.append(arr.astype(np.float32)[..., None])
                    ys.append(e["label"])
            return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)

        X_tr, y_tr = load_batch(tr_idx)
        X_va, y_va = load_batch(va_idx)

        base.trainable = False
        model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
        model.fit(X_tr, y_tr, batch_size=batch_size, epochs=epochs_head, verbose=2)

        base.trainable = True
        model.compile(optimizer=keras.optimizers.Adam(1e-4), loss="sparse_categorical_crossentropy")
        model.fit(X_tr, y_tr, batch_size=batch_size, epochs=epochs_ft, validation_data=(X_va, y_va), verbose=2)

        logit_model = keras.Model(inputs=model.input, outputs=logits_layer)
        va_lg = logit_model.predict(X_va, batch_size=batch_size, verbose=0)
        np.savez_compressed(out_dir / "oof_effnet.npz", val_idx=va_idx, y_true=y_va, logits=va_lg)
        model.save(out_dir / "effnet_best.keras")
        print(f"[kaggle_retrain fold={fold} effnet] saved OOF logits", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["local_diagnostic", "kaggle_retrain"], default="local_diagnostic")
    parser.add_argument("--fold", type=int, default=0, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--stage", choices=["resnet", "effnet", "all"], default="all")
    args = parser.parse_args()

    if args.mode == "local_diagnostic":
        run_local_diagnostic()
    else:
        if args.stage == "all":
            for f in range(5):
                for st in ("resnet", "effnet"):
                    subprocess.run(
                        [sys.executable, __file__, "--mode", "kaggle_retrain", "--fold", str(f), "--stage", st],
                        check=True,
                    )
        else:
            run_kaggle_retrain_fold(args.fold, args.stage)


if __name__ == "__main__":
    main()
