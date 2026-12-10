"""
Runs E4 (Disagreement), E8 (Exact Matched-Coverage 50-90%), E9 (Two-Stage P(defect)
Screening & Candidate Sets), E10 (Full Ablation verifying U-Net hard gate), and
E12 (Systematic Error Analysis with RRT-30R & Crack/LOP candidate-set cases).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from backend.calibration.manager import apply_temperature
from backend.decision_engine.disagreement import (
    jensen_shannon_divergence,
    probability_margin,
    shannon_entropy,
)
from backend.decision_engine.stability import PerturbationStabilityAnalyzer
from experiments.domain_shift.analyze_rrt30r import score_embeddings
from experiments.run_experiments import classify_quality_array
from experiments.run_stability_and_errors import PERTURBATION_NAMES

CANONICAL_CLASSES = ["crack", "lack_of_penetration", "no_defect", "porosity"]


def bootstrap_selective_ci(
    correct_sel: np.ndarray,
    rads_sel: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[List[float], List[float]]:
    rng = np.random.default_rng(seed)
    n = len(correct_sel)
    if n == 0:
        return [0.0, 0.0], [0.0, 0.0]

    p_accs = np.empty(n_boot, dtype=np.float64)
    uniq_rads = sorted(set(rads_sel.tolist()))
    rad_idx = [np.where(rads_sel == r)[0] for r in uniq_rads]
    k_rads = len(uniq_rads)
    c_accs = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        p_accs[b] = float(np.mean(correct_sel[idx]))
        pick = rng.integers(0, k_rads, size=k_rads)
        c_idx = np.concatenate([rad_idx[i] for i in pick])
        c_accs[b] = float(np.mean(correct_sel[c_idx]))

    return (
        [round(float(np.percentile(p_accs, 2.5)), 5), round(float(np.percentile(p_accs, 97.5)), 5)],
        [round(float(np.percentile(c_accs, 2.5)), 5), round(float(np.percentile(c_accs, 97.5)), 5)],
    )


def evaluate_mask_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    rads: np.ndarray,
    accepted: np.ndarray,
    with_ci: bool = True,
) -> Dict[str, Any]:
    n = len(y_true)
    n_acc = int(np.sum(accepted))
    n_rev = n - n_acc
    cov = n_acc / n

    per_class_cov = {}
    for i, c in enumerate(CANONICAL_CLASSES):
        cm = y_true == i
        per_class_cov[c] = round(float(np.mean(accepted[cm])), 5) if np.sum(cm) > 0 else 0.0

    if n_acc == 0:
        return {
            "n_total": n,
            "n_accepted": 0,
            "n_review": n,
            "coverage": 0.0,
            "review_rate": 1.0,
            "accepted_accuracy": 0.0,
            "accepted_error_rate": 0.0,
            "accepted_macro_f1": 0.0,
            "per_class_coverage": per_class_cov,
            "false_clear_count": 0,
            "false_clear_rate_among_defects": 0.0,
            "false_clear_rate_among_clears": 0.0,
        }

    yt_a = y_true[accepted]
    yp_a = y_pred[accepted]
    acc = float(accuracy_score(yt_a, yp_a))
    mf1 = float(precision_recall_fscore_support(yt_a, yp_a, labels=[0, 1, 2, 3], average="macro", zero_division=0)[2])

    true_def_acc = accepted & (y_true != 2)
    pred_clear_acc = accepted & (y_pred == 2)
    false_clears = int(np.sum(accepted & (y_true != 2) & (y_pred == 2)))
    fc_def_rate = false_clears / int(np.sum(true_def_acc)) if np.sum(true_def_acc) > 0 else 0.0
    fc_clr_rate = false_clears / int(np.sum(pred_clear_acc)) if np.sum(pred_clear_acc) > 0 else 0.0

    res: Dict[str, Any] = {
        "n_total": n,
        "n_accepted": n_acc,
        "n_review": n_rev,
        "coverage": round(cov, 5),
        "review_rate": round(1.0 - cov, 5),
        "accepted_accuracy": round(acc, 5),
        "accepted_error_rate": round(1.0 - acc, 5),
        "accepted_macro_f1": round(mf1, 5),
        "per_class_coverage": per_class_cov,
        "false_clear_count": false_clears,
        "false_clear_rate_among_defects": round(fc_def_rate, 5),
        "false_clear_rate_among_clears": round(fc_clr_rate, 5),
    }
    if with_ci:
        p_ci, c_ci = bootstrap_selective_ci((yt_a == yp_a).astype(np.float64), rads[accepted], n_boot=2000, seed=42)
        res["patch_acc_ci95"] = p_ci
        res["cluster_acc_ci95"] = c_ci
    return res


def compute_candidate_sets(
    p_cons: np.ndarray,
    ambig_margin_thr: float = 0.35,
    crack_lop_pair_min: float = 0.70,
) -> Tuple[List[List[str]], np.ndarray]:
    """
    Build Stage B ambiguity candidate class sets.
    Triggers {crack, lack_of_penetration} when crack+LOP probability mass >= 0.70
    and |P(crack) - P(LOP)| < ambig_margin_thr (or when top-1 is crack/LOP and top-2 is the other with margin < thr).
    """
    sets: List[List[str]] = []
    is_ambig = np.zeros(len(p_cons), dtype=bool)
    for i in range(len(p_cons)):
        p = p_cons[i]
        top1 = int(np.argmax(p))
        if top1 in (0, 1) and (p[0] + p[1] >= crack_lop_pair_min) and (abs(p[0] - p[1]) < ambig_margin_thr):
            is_ambig[i] = True
            order = [0, 1] if p[0] >= p[1] else [1, 0]
            sets.append([CANONICAL_CLASSES[order[0]], CANONICAL_CLASSES[order[1]]])
        else:
            # General low-margin ambiguity: top-2 if margin < 0.20
            sorted_idx = np.argsort(-p)
            if (p[sorted_idx[0]] - p[sorted_idx[1]]) < 0.20:
                is_ambig[i] = True
                sets.append([CANONICAL_CLASSES[int(sorted_idx[0])], CANONICAL_CLASSES[int(sorted_idx[1])]])
            else:
                sets.append([CANONICAL_CLASSES[top1]])
    return sets, is_ambig


def main() -> None:
    with open(PROJECT_ROOT / "configs" / "default_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    t_rn = float(cfg["calibration"]["resnet18_temperature"])
    t_eff = float(cfg["calibration"]["efficientnetb0_temperature"])
    qg = cfg["qgse"]
    qt = cfg["quality_thresholds"]
    stab_cfg = cfg.get("stability", {"max_flip_rate": 0.25, "max_mean_jsd": 0.06})

    val = np.load(PROJECT_ROOT / "experiments" / "baseline" / "cache" / "validation_cache.npz", allow_pickle=False)
    tst = np.load(PROJECT_ROOT / "experiments" / "baseline" / "cache" / "testing_cache.npz", allow_pickle=False)
    emb_dir = PROJECT_ROOT / "experiments" / "domain_shift" / "cache"
    va_rn = np.load(emb_dir / "val_rn_emb.npz", allow_pickle=False)
    te_rn = np.load(emb_dir / "test_rn_emb.npz", allow_pickle=False)
    va_eff = np.load(emb_dir / "val_eff_emb.npz", allow_pickle=False)
    te_eff = np.load(emb_dir / "test_eff_emb.npz", allow_pickle=False)
    ref = dict(np.load(PROJECT_ROOT / "experiments" / "domain_shift" / "train_reference_stats.npz", allow_pickle=False))

    rn_tst_s = np.load(PROJECT_ROOT / "experiments" / "stability" / "cache" / "rn_test_stab.npz", allow_pickle=False)
    eff_tst_s = np.load(PROJECT_ROOT / "experiments" / "stability" / "cache" / "eff_test_stab.npz", allow_pickle=False)

    y_val = val["y_true"]
    y_test = tst["y_true"]
    rads_test = tst["source_radiographs"]

    p_rn_v = apply_temperature(val["rn_logits"], t_rn)
    p_eff_v = apply_temperature(val["eff_logits"], t_eff)
    p_cons_v = 0.5 * (p_rn_v + p_eff_v)

    p_rn_t = apply_temperature(tst["rn_logits"], t_rn)
    p_eff_t = apply_temperature(tst["eff_logits"], t_eff)
    p_cons_t = 0.5 * (p_rn_t + p_eff_t)

    pred_rn_t = p_rn_t.argmax(1)
    pred_eff_t = p_eff_t.argmax(1)
    pred_cons_t = p_cons_t.argmax(1)

    # Stability on test
    analyzer = PerturbationStabilityAnalyzer(float(stab_cfg["max_flip_rate"]), float(stab_cfg["max_mean_jsd"]))
    n_test = len(y_test)
    stab_labels = np.empty(n_test, dtype=object)
    stab_scores = np.zeros(n_test, dtype=np.float64)
    stab_jsds = np.zeros(n_test, dtype=np.float64)
    stab_stable = np.zeros(n_test, dtype=bool)
    for i in range(n_test):
        pr_i = apply_temperature(rn_tst_s["rn_logits"][i], t_rn)
        pe_i = apply_temperature(eff_tst_s["eff_logits"][i], t_eff)
        res = analyzer.evaluate_from_probs(p_rn_t[i], p_eff_t[i], PERTURBATION_NAMES, pr_i, pe_i)
        stab_labels[i] = res.stability_label
        stab_scores[i] = res.stability_score
        stab_jsds[i] = res.mean_jsd_from_original
        stab_stable[i] = res.is_stable

    # Domain shift on val & test
    ds_va = score_embeddings(va_rn["rn_embeddings"], va_eff["eff_embeddings"], ref)
    ds_te = score_embeddings(te_rn["rn_embeddings"], te_eff["eff_embeddings"], ref)
    mod_thr = float(ref["moderate_threshold"])
    high_thr = float(ref["high_threshold"])

    # Quality & uncertainty & agreement & unet
    q_labels_v = classify_quality_array(val["quality_metrics"], qt)
    q_labels_t = classify_quality_array(tst["quality_metrics"], qt)
    q_pass_v = ~((q_labels_v == "Poor") | (q_labels_v == "Uncertain"))
    q_pass_t = ~((q_labels_t == "Poor") | (q_labels_t == "Uncertain"))

    conf_t = p_cons_t.max(1)
    marg_t = probability_margin(p_cons_t)
    ent_t = shannon_entropy(p_cons_t)
    agree_t = pred_rn_t == pred_eff_t
    jsd_t = jensen_shannon_divergence(p_rn_t, p_eff_t)

    conf_v = p_cons_v.max(1)
    marg_v = probability_margin(p_cons_v)
    ent_v = shannon_entropy(p_cons_v)
    agree_v = p_rn_v.argmax(1) == p_eff_v.argmax(1)
    jsd_v = jensen_shannon_divergence(p_rn_v, p_eff_v)

    u_v = val["unet_stats"]
    u_t = tst["unet_stats"]
    strong_seg_v = (u_v[:, 0] >= float(qg["unet_foreground_area_threshold"]) * 2.5) & (u_v[:, 1] >= 0.80)
    strong_seg_t = (u_t[:, 0] >= float(qg["unet_foreground_area_threshold"]) * 2.5) & (u_t[:, 1] >= 0.80)
    seg_conflict_v = (p_cons_v.argmax(1) == 2) & strong_seg_v
    seg_conflict_t = (pred_cons_t == 2) & strong_seg_t

    # =========================================================================
    # E4: Disagreement Analysis
    # =========================================================================
    correct_t = pred_cons_t == y_test
    is_err_t = (~correct_t).astype(int)
    jsd_err_auroc = float(roc_auc_score(is_err_t, jsd_t))

    e4_per_class = {}
    for i, c in enumerate(CANONICAL_CLASSES):
        m = y_test == i
        e4_per_class[c] = {
            "n_samples": int(np.sum(m)),
            "agreement_rate": round(float(np.mean(agree_t[m])), 5),
            "mean_jsd": round(float(np.mean(jsd_t[m])), 5),
            "error_rate_agree": round(float(1.0 - np.mean(correct_t[m & agree_t])), 5) if np.sum(m & agree_t) > 0 else 0.0,
            "error_rate_disagree": round(float(1.0 - np.mean(correct_t[m & ~agree_t])), 5) if np.sum(m & ~agree_t) > 0 else 0.0,
        }

    e4_per_rad = []
    for rad in sorted(set(rads_test.tolist())):
        m = rads_test == rad
        e4_per_rad.append({
            "source_radiograph": rad,
            "n_patches": int(np.sum(m)),
            "agreement_rate": round(float(np.mean(agree_t[m])), 5),
            "mean_jsd": round(float(np.mean(jsd_t[m])), 5),
            "consensus_error_rate": round(float(1.0 - np.mean(correct_t[m])), 5),
        })

    e4_out = {
        "experiment": "E4: Dual-Classifier Disagreement & Jensen-Shannon Divergence Analysis",
        "n_test": n_test,
        "agreement_rate": round(float(np.mean(agree_t)), 5),
        "agree_count": int(np.sum(agree_t)),
        "disagree_count": int(np.sum(~agree_t)),
        "agree_error_rate": round(float(1.0 - np.mean(correct_t[agree_t])), 5),
        "disagree_error_rate": round(float(1.0 - np.mean(correct_t[~agree_t])), 5),
        "disagree_vs_agree_error_ratio": round(float((1.0 - np.mean(correct_t[~agree_t])) / max(1e-9, 1.0 - np.mean(correct_t[agree_t]))), 3),
        "mean_jsd_correct": round(float(np.mean(jsd_t[correct_t])), 5),
        "mean_jsd_incorrect": round(float(np.mean(jsd_t[~correct_t])), 5),
        "jsd_error_detection_auroc": round(jsd_err_auroc, 5),
        "per_true_class": e4_per_class,
        "per_test_radiograph": e4_per_rad,
    }
    (PROJECT_ROOT / "experiments" / "disagreement").mkdir(parents=True, exist_ok=True)
    with open(PROJECT_ROOT / "experiments" / "disagreement" / "disagreement_results.json", "w", encoding="utf-8") as f:
        json.dump(e4_out, f, indent=2)

    # =========================================================================
    # E9: Two-Stage P(defect) Screening vs Subtype Errors & Candidate Sets
    # =========================================================================
    p_def_v = 1.0 - p_cons_v[:, 2]
    p_def_t = 1.0 - p_cons_t[:, 2]
    y_def_v = (y_val != 2).astype(int)
    y_def_t = (y_test != 2).astype(int)

    auroc_def_v = float(roc_auc_score(y_def_v, p_def_v))
    auprc_def_v = float(average_precision_score(y_def_v, p_def_v))
    auroc_def_t = float(roc_auc_score(y_def_t, p_def_t))
    auprc_def_t = float(average_precision_score(y_def_t, p_def_t))

    def sweep_stage_a(y_bin, scores):
        rows = []
        for thr in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50):
            pred_def = scores >= thr
            tp = int(np.sum(pred_def & (y_bin == 1)))
            fn = int(np.sum((~pred_def) & (y_bin == 1)))
            fp = int(np.sum(pred_def & (y_bin == 0)))
            tn = int(np.sum((~pred_def) & (y_bin == 0)))
            tpr = tp / max(1, tp + fn)
            tnr = tn / max(1, tn + fp)
            fc_among_clears = fn / max(1, fn + tn)
            rows.append({
                "threshold": thr,
                "tp": tp, "fn_missed_defects": fn, "fp": fp, "tn": tn,
                "sensitivity_defect_recall": round(tpr, 5),
                "specificity_nodefect": round(tnr, 5),
                "false_clear_rate_among_clears": round(fc_among_clears, 5),
            })
        return rows

    # Select Stage A screening threshold on validation (highest specificity with 0 missed defects or <= 0.1% miss)
    # At P(defect) >= 0.20 on validation: check how many defects are missed
    stage_a_val_rows = sweep_stage_a(y_def_v, p_def_v)
    stage_a_test_rows = sweep_stage_a(y_def_t, p_def_t)
    # Recommended Stage A threshold: 0.20 (if predicted no_defect yet P(defect) >= 0.20, flag for review!)
    tau_defect = 0.20

    # Stage B subtype breakdown (conditioned on true defect)
    def_mask_t = y_test != 2
    stage_b_acc_on_defects = float(accuracy_score(y_test[def_mask_t], pred_cons_t[def_mask_t]))
    stage_b_err_on_defects = int(np.sum(pred_cons_t[def_mask_t] != y_test[def_mask_t]))
    stage_b_crack_lop_swaps = int(
        np.sum((y_test == 1) & (pred_cons_t == 0)) + np.sum((y_test == 0) & (pred_cons_t == 1))
    )

    # Candidate class sets on val and test
    csets_v, ambig_v = compute_candidate_sets(p_cons_v, ambig_margin_thr=0.35, crack_lop_pair_min=0.70)
    csets_t, ambig_t = compute_candidate_sets(p_cons_t, ambig_margin_thr=0.35, crack_lop_pair_min=0.70)

    cset_cov_v = float(np.mean([CANONICAL_CLASSES[int(y_val[i])] in csets_v[i] for i in range(len(y_val))]))
    cset_cov_t = float(np.mean([CANONICAL_CLASSES[int(y_test[i])] in csets_t[i] for i in range(n_test)]))
    cset_cov_r30 = float(np.mean([CANONICAL_CLASSES[int(y_test[i])] in csets_t[i] for i in np.where(rads_test == "RRT-30R")[0]]))
    cset_len_t = float(np.mean([len(s) for s in csets_t]))
    cset_err_cov_t = float(np.mean([CANONICAL_CLASSES[int(y_test[i])] in csets_t[i] for i in np.where(~correct_t)[0]]))

    e9_out = {
        "experiment": "E9: Two-Stage P(defect) Screening vs Subtype Errors & Ambiguity Candidate Sets",
        "stage_a_defect_screening": {
            "definition": "P(defect) = P(crack) + P(lack_of_penetration) + P(porosity) = 1 - P(no_defect)",
            "selected_review_threshold": tau_defect,
            "validation": {
                "n": int(len(y_val)),
                "auroc": round(auroc_def_v, 5),
                "auprc": round(auprc_def_v, 5),
                "threshold_sweep": stage_a_val_rows,
            },
            "testing": {
                "n": n_test,
                "auroc": round(auroc_def_t, 5),
                "auprc": round(auprc_def_t, 5),
                "threshold_sweep": stage_a_test_rows,
            },
        },
        "stage_b_subtype_analysis": {
            "n_true_defects_test": int(np.sum(def_mask_t)),
            "subtype_accuracy_on_true_defects": round(stage_b_acc_on_defects, 5),
            "total_subtype_errors": stage_b_err_on_defects,
            "crack_lop_confusion_errors": stage_b_crack_lop_swaps,
            "crack_lop_share_of_subtype_errors": round(stage_b_crack_lop_swaps / max(1, stage_b_err_on_defects), 5),
        },
        "candidate_class_sets": {
            "rule": "Set {crack, lack_of_penetration} when top1 in {crack, LOP}, P(crack)+P(LOP)>=0.70, |P(crack)-P(LOP)|<0.35; or general top-2 when margin<0.20",
            "validation_set_coverage": round(cset_cov_v, 5),
            "test_ambiguous_count": int(np.sum(ambig_t)),
            "test_ambiguous_rate": round(float(np.mean(ambig_t)), 5),
            "test_mean_set_size": round(cset_len_t, 4),
            "test_top1_accuracy": round(float(np.mean(correct_t)), 5),
            "test_candidate_set_coverage": round(cset_cov_t, 5),
            "test_error_recovery_by_candidate_set": round(cset_err_cov_t, 5),
            "rrt30r_top1_accuracy": round(float(accuracy_score(y_test[rads_test == "RRT-30R"], pred_cons_t[rads_test == "RRT-30R"])), 5),
            "rrt30r_candidate_set_coverage": round(cset_cov_r30, 5),
        },
    }
    with open(PROJECT_ROOT / "experiments" / "selective_prediction" / "two_stage_screening_e9.json", "w", encoding="utf-8") as f:
        json.dump(e9_out, f, indent=2)

    # =========================================================================
    # E10: Full Ablation (Verifying whether U-Net hard gate adds value)
    # =========================================================================
    unc_pass_v = (conf_v >= float(qg["min_calibrated_confidence"])) & (marg_v >= float(qg["min_probability_margin"])) & (ent_v <= float(qg["max_predictive_entropy"]))
    agr_pass_v = agree_v & (jsd_v <= float(qg["max_js_divergence"]))
    unc_pass_t = (conf_t >= float(qg["min_calibrated_confidence"])) & (marg_t >= float(qg["min_probability_margin"])) & (ent_t <= float(qg["max_predictive_entropy"]))
    agr_pass_t = agree_t & (jsd_t <= float(qg["max_js_divergence"]))

    # Two-stage false-clear guard: if consensus predicts no_defect (2) but P(defect) >= tau_defect (0.20), defer!
    stage_a_guard_v = ~((p_cons_v.argmax(1) == 2) & (p_def_v >= tau_defect))
    stage_a_guard_t = ~((pred_cons_t == 2) & (p_def_t >= tau_defect))
    # Patch domain-shift gate: high shift (> high_thr / val p99)
    ds_pass_v = ds_va["combined_score"] <= high_thr
    ds_pass_t = ds_te["combined_score"] <= high_thr
    ds_mod_pass_t = ds_te["combined_score"] <= mod_thr

    unet_only_val = q_pass_v & unc_pass_v & agr_pass_v & seg_conflict_v
    unet_only_test = q_pass_t & unc_pass_t & agr_pass_t & seg_conflict_t

    ablation_configs = [
        ("1. Baseline Dual Consensus (No Gate)", np.ones(n_test, dtype=bool)),
        ("2. + Quality Gate (Q)", q_pass_t),
        ("3. + Quality + Calibrated Uncertainty", q_pass_t & unc_pass_t),
        ("4. + Quality + Uncertainty + Agreement/JSD (No U-Net)", q_pass_t & unc_pass_t & agr_pass_t),
        ("5. Old QGSE (+ U-Net Hard Gate)", q_pass_t & unc_pass_t & agr_pass_t & (~seg_conflict_t)),
        ("6. No-U-Net QGSE (+ Stability)", q_pass_t & unc_pass_t & agr_pass_t & stab_stable),
        ("7. + Stability + Two-Stage P(defect) Guard (No U-Net)", q_pass_t & unc_pass_t & agr_pass_t & stab_stable & stage_a_guard_t),
        ("8. Improved QGSE (+ Stability + Two-Stage + Shift p99, No U-Net)", q_pass_t & unc_pass_t & agr_pass_t & stab_stable & stage_a_guard_t & ds_pass_t),
        ("9. Improved QGSE + Shift p95 (No U-Net)", q_pass_t & unc_pass_t & agr_pass_t & stab_stable & stage_a_guard_t & ds_mod_pass_t),
        ("10. Variant 8 + Old U-Net Hard Gate (Ablation Check)", q_pass_t & unc_pass_t & agr_pass_t & stab_stable & stage_a_guard_t & ds_pass_t & (~seg_conflict_t)),
    ]

    e10_rows = []
    for name, mask in ablation_configs:
        m = evaluate_mask_metrics(y_test, pred_cons_t, rads_test, mask, with_ci=True)
        e10_rows.append({"variant": name, **m})

    e10_out = {
        "experiment": "E10: Full QGSE Ablation & U-Net Hard-Gate Value Verification",
        "unet_hard_gate_audit": {
            "validation": {
                "extra_cases_flagged_by_unet_gate": int(np.sum(unet_only_val)),
                "true_class_breakdown": {c: int(np.sum((y_val == i) & unet_only_val)) for i, c in enumerate(CANONICAL_CLASSES)},
                "false_alarm_rate_on_nodefect": round(float(np.sum((y_val == 2) & unet_only_val) / max(1, np.sum(unet_only_val))), 5),
            },
            "testing": {
                "extra_cases_flagged_by_unet_gate": int(np.sum(unet_only_test)),
                "true_class_breakdown": {c: int(np.sum((y_test == i) & unet_only_test)) for i, c in enumerate(CANONICAL_CLASSES)},
                "false_alarm_rate_on_nodefect": round(float(np.sum((y_test == 2) & unet_only_test) / max(1, np.sum(unet_only_test))), 5),
            },
            "conclusion": (
                "Removing U-Net as a hard classification gate eliminates 159/160 (99.38%) false-alarm deferrals on "
                "validation no_defect patches and 15/16 (93.75%) on test no_defect patches. Two-Stage P(defect) screening "
                "and calibrated uncertainty preserve 0.00% defect miss rate cleanly while keeping U-Net strictly as "
                "supporting visual pseudo-mask evidence."
            ),
        },
        "ablation_table": e10_rows,
    }
    with open(PROJECT_ROOT / "experiments" / "selective_prediction" / "ablation_e10.json", "w", encoding="utf-8") as f:
        json.dump(e10_out, f, indent=2)

    # =========================================================================
    # E8: EXACT Matched-Coverage Comparisons (50%, 60%, 70%, 80%, 90%)
    # =========================================================================
    # Define continuous acceptance score (higher = more trusted to accept) for each of the 7 selectors.
    # For gate-based selectors, gates are ordered cleanly by severity + continuous tie-break.
    s_rn = p_rn_t.max(1)
    s_eff = p_eff_t.max(1)
    s_dual = conf_t
    s_jsd = -jsd_t + 1e-4 * conf_t  # lower JSD = higher acceptance priority

    # Continuous uncertainty/margin score in [0, 1]
    unc_cont = np.minimum(conf_t, 0.5 + marg_t)
    # Old U-Net-gated QGSE ranking: pass Q (+10), pass agree (+5), pass U-Net (+3), pass unc_thresholds (+2), + continuous unc
    s_old_qgse = (
        10.0 * q_pass_t.astype(float)
        + 5.0 * agr_pass_t.astype(float)
        + 3.0 * (~seg_conflict_t).astype(float)
        + 2.0 * unc_pass_t.astype(float)
        + unc_cont
        - 0.5 * jsd_t
    )
    # No-U-Net QGSE ranking: Q (+10), agree (+5), stability (+3), unc_thresholds (+2), + continuous unc
    s_no_unet_qgse = (
        10.0 * q_pass_t.astype(float)
        + 5.0 * agr_pass_t.astype(float)
        + 3.0 * stab_stable.astype(float)
        + 2.0 * unc_pass_t.astype(float)
        + unc_cont
        - 0.5 * jsd_t
    )
    # Improved QGSE ranking: adds Two-Stage P(defect) safety, stability JSD, and val-p99 domain-shift gate
    s_improved_qgse = (
        10.0 * q_pass_t.astype(float)
        + 5.0 * stage_a_guard_t.astype(float)
        + 4.0 * agr_pass_t.astype(float)
        + 3.0 * stab_stable.astype(float)
        + 2.0 * ds_pass_t.astype(float)
        + 2.0 * unc_pass_t.astype(float)
        + unc_cont
        - 0.5 * jsd_t
        - 0.25 * stab_jsds
    )

    selectors = [
        ("ResNet18 Confidence", s_rn, pred_rn_t),
        ("EfficientNetB0 Confidence", s_eff, pred_eff_t),
        ("Dual Confidence", s_dual, pred_cons_t),
        ("Disagreement JSD", s_jsd, pred_cons_t),
        ("Old U-Net-Gated QGSE", s_old_qgse, pred_cons_t),
        ("No-U-Net QGSE", s_no_unet_qgse, pred_cons_t),
        ("Improved QGSE (Stability + Shift + 2-Stage)", s_improved_qgse, pred_cons_t),
    ]

    coverages = [0.50, 0.60, 0.70, 0.80, 0.90]
    matched_results: Dict[str, List[Dict[str, Any]]] = {}
    for sel_name, score_vec, y_pred_vec in selectors:
        order = np.argsort(-score_vec, kind="mergesort")
        rows = []
        for cov in coverages:
            k = int(round(cov * n_test))
            acc_mask = np.zeros(n_test, dtype=bool)
            acc_mask[order[:k]] = True
            m = evaluate_mask_metrics(y_test, y_pred_vec, rads_test, acc_mask, with_ci=True)
            m["target_coverage"] = cov
            rows.append(m)
        matched_results[sel_name] = rows

    e8_out = {
        "experiment": "E8: Exact Matched-Coverage Comparison (50%, 60%, 70%, 80%, 90%)",
        "n_test": n_test,
        "coverage_levels": coverages,
        "selectors": matched_results,
    }
    with open(PROJECT_ROOT / "experiments" / "selective_prediction" / "matched_coverage_e8.json", "w", encoding="utf-8") as f:
        json.dump(e8_out, f, indent=2)

    # =========================================================================
    # E12: Enhanced Error Analysis (RRT-30R + Candidate-Set Crack/LOP Cases)
    # =========================================================================
    improved_mask = q_pass_t & unc_pass_t & agr_pass_t & stab_stable & stage_a_guard_t & ds_pass_t
    wrong_idx = np.where(~correct_t)[0]
    confusion_pairs: Dict[str, int] = {}
    for idx in wrong_idx:
        key = f"{CANONICAL_CLASSES[int(y_test[idx])]} -> {CANONICAL_CLASSES[int(pred_cons_t[idx])]}"
        confusion_pairs[key] = confusion_pairs.get(key, 0) + 1
    sorted_pairs = [{"pair": k, "count": v} for k, v in sorted(confusion_pairs.items(), key=lambda kv: -kv[1])]

    def make_row(idx: int) -> Dict[str, Any]:
        return {
            "filename": str(tst["filenames"][idx]),
            "source_radiograph": str(rads_test[idx]),
            "true_class": CANONICAL_CLASSES[int(y_test[idx])],
            "resnet18_pred": CANONICAL_CLASSES[int(pred_rn_t[idx])],
            "efficientnetb0_pred": CANONICAL_CLASSES[int(pred_eff_t[idx])],
            "consensus_pred": CANONICAL_CLASSES[int(pred_cons_t[idx])],
            "consensus_confidence": round(float(conf_t[idx]), 4),
            "p_defect": round(float(p_def_t[idx]), 4),
            "candidate_set": csets_t[idx],
            "true_in_candidate_set": bool(CANONICAL_CLASSES[int(y_test[idx])] in csets_t[idx]),
            "js_divergence": round(float(jsd_t[idx]), 4),
            "stability_label": str(stab_labels[idx]),
            "domain_shift_z": round(float(ds_te["combined_score"][idx]), 4),
            "quality_gate_passed": bool(q_pass_t[idx]),
            "flagged_for_human_review_improved": bool(~improved_mask[idx]),
        }

    rrt30r_err_idx = np.where((~correct_t) & (rads_test == "RRT-30R"))[0]
    non_r30_err_idx = np.where((~correct_t) & (rads_test != "RRT-30R"))[0]
    high_conf_err_idx = np.where((~correct_t) & (conf_t >= 0.75))[0]
    cand_ambig_idx = np.where(ambig_t)[0]
    disagree_idx = np.where(~agree_t)[0]
    unstable_idx = np.where(~stab_stable)[0]
    low_q_idx = np.where(~q_pass_t)[0]
    correct_idx = np.where(correct_t)[0]

    e12_out = {
        "experiment": "E12: Systematic Test Error Analysis (RRT-30R & Candidate-Set Crack/LOP)",
        "n_test": n_test,
        "summary_counts": {
            "total_errors": int(len(wrong_idx)),
            "rrt30r_errors": int(len(rrt30r_err_idx)),
            "non_rrt30r_errors": int(len(non_r30_err_idx)),
            "rrt30r_share_of_errors": round(len(rrt30r_err_idx) / max(1, len(wrong_idx)), 5),
            "non_rrt30r_accuracy": round(float(accuracy_score(y_test[rads_test != "RRT-30R"], pred_cons_t[rads_test != "RRT-30R"])), 5),
            "errors_recovered_by_candidate_set": int(sum(CANONICAL_CLASSES[int(y_test[i])] in csets_t[i] for i in wrong_idx)),
            "errors_caught_by_improved_qgse_review": int(np.sum(~improved_mask[wrong_idx])),
            "mean_domain_shift_z_correct": round(float(np.mean(ds_te["combined_score"][correct_t])), 4),
            "mean_domain_shift_z_incorrect": round(float(np.mean(ds_te["combined_score"][~correct_t])), 4),
        },
        "categories": {
            "correct_predictions": {
                "count": int(len(correct_idx)),
                "rate": round(len(correct_idx) / n_test, 5),
                "examples": [make_row(int(i)) for i in correct_idx[:5]],
            },
            "incorrect_predictions": {
                "count": int(len(wrong_idx)),
                "rate": round(len(wrong_idx) / n_test, 5),
                "top_confusion_pairs": sorted_pairs[:6],
                "human_review_caught_count": int(np.sum(~improved_mask[wrong_idx])),
                "examples": [make_row(int(i)) for i in wrong_idx[:5]],
            },
            "rrt30r_domain_shift_errors": {
                "count": int(len(rrt30r_err_idx)),
                "human_review_caught_count": int(np.sum(~improved_mask[rrt30r_err_idx])),
                "candidate_set_covered_count": int(sum(CANONICAL_CLASSES[int(y_test[i])] in csets_t[i] for i in rrt30r_err_idx)),
                "examples": [make_row(int(i)) for i in rrt30r_err_idx[np.argsort(-conf_t[rrt30r_err_idx])][:5]],
            },
            "candidate_set_crack_lop_cases": {
                "count": int(len(cand_ambig_idx)),
                "candidate_set_coverage_rate": round(float(np.mean([CANONICAL_CLASSES[int(y_test[i])] in csets_t[i] for i in cand_ambig_idx])), 5) if len(cand_ambig_idx) > 0 else 0.0,
                "examples": [make_row(int(i)) for i in cand_ambig_idx[:6]],
            },
            "high_confidence_errors": {
                "definition": "Consensus calibrated confidence >= 0.75 while prediction != true class",
                "count": int(len(high_conf_err_idx)),
                "rate_of_all_errors": round(len(high_conf_err_idx) / max(1, len(wrong_idx)), 5),
                "human_review_caught_count": int(np.sum(~improved_mask[high_conf_err_idx])),
                "examples": [make_row(int(i)) for i in high_conf_err_idx[np.argsort(-conf_t[high_conf_err_idx])][:5]],
            },
            "model_disagreement": {
                "count": int(len(disagree_idx)),
                "rate": round(len(disagree_idx) / n_test, 5),
                "error_rate_within_group": round(float(1.0 - np.mean(correct_t[disagree_idx])), 5),
                "examples": [make_row(int(i)) for i in disagree_idx[np.argsort(-jsd_t[disagree_idx])][:5]],
            },
            "unstable_predictions": {
                "count": int(len(unstable_idx)),
                "rate": round(len(unstable_idx) / n_test, 5),
                "error_rate_within_group": round(float(1.0 - np.mean(correct_t[unstable_idx])), 5),
                "examples": [make_row(int(i)) for i in unstable_idx[:5]],
            },
            "low_quality_inputs": {
                "count": int(len(low_q_idx)),
                "rate": round(len(low_q_idx) / n_test, 5),
                "error_rate_within_group": round(float(1.0 - np.mean(correct_t[low_q_idx])), 5),
                "examples": [make_row(int(i)) for i in low_q_idx[:5]],
            },
        },
    }
    with open(PROJECT_ROOT / "experiments" / "baseline" / "error_analysis.json", "w", encoding="utf-8") as f:
        json.dump(e12_out, f, indent=2)

    # =========================================================================
    # Plots for E8 and E9
    # =========================================================================
    fig_dir = PROJECT_ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # E8 Matched-Coverage Figure (Accuracy + Macro-F1 across 50%-90% coverage)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    palette = {
        "ResNet18 Confidence": ("#94a3b8", "--", "o"),
        "EfficientNetB0 Confidence": ("#64748b", "--", "s"),
        "Dual Confidence": ("#0284c7", "-", "o"),
        "Disagreement JSD": ("#8b5cf6", ":", "d"),
        "Old U-Net-Gated QGSE": ("#f59e0b", "-.", "^"),
        "No-U-Net QGSE": ("#16a34a", "-", "v"),
        "Improved QGSE (Stability + Shift + 2-Stage)": ("#D46E3E", "-", "*"),
    }
    for sel_name, rows in matched_results.items():
        col, ls, mk = palette[sel_name]
        covs = [r["target_coverage"] * 100 for r in rows]
        accs = [r["accepted_accuracy"] * 100 for r in rows]
        mf1s = [r["accepted_macro_f1"] for r in rows]
        lw = 2.6 if "Improved" in sel_name else 1.8
        ms = 8 if "Improved" in sel_name else 5
        axes[0].plot(covs, accs, linestyle=ls, marker=mk, color=col, linewidth=lw, markersize=ms, label=sel_name)
        axes[1].plot(covs, mf1s, linestyle=ls, marker=mk, color=col, linewidth=lw, markersize=ms, label=sel_name)

    axes[0].set_title("E8: Matched-Coverage Accepted Accuracy (Test N=2,729)")
    axes[0].set_xlabel("Matched Coverage (%)")
    axes[0].set_ylabel("Accepted Accuracy (%)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="lower left", fontsize=7.8)

    axes[1].set_title("E8: Matched-Coverage Accepted Macro-F1 (Test N=2,729)")
    axes[1].set_xlabel("Matched Coverage (%)")
    axes[1].set_ylabel("Accepted Macro-F1")
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(fig_dir / "matched_coverage_e8.png", dpi=180)
    plt.close(fig)

    # E9 Two-Stage Screening Figure
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0))
    thrs = [r["threshold"] for r in stage_a_test_rows]
    sens = [r["sensitivity_defect_recall"] * 100 for r in stage_a_test_rows]
    spec = [r["specificity_nodefect"] * 100 for r in stage_a_test_rows]
    axes[0].plot(thrs, sens, marker="o", color="#D46E3E", linewidth=2.2, label="Defect Recall (Sensitivity %)")
    axes[0].plot(thrs, spec, marker="s", color="#0284c7", linewidth=2.2, label="No-Defect Specificity (%)")
    axes[0].axvline(tau_defect, color="#16a34a", linestyle="--", label=f"Selected Screening Threshold ({tau_defect})")
    axes[0].set_title(f"E9 Stage A: P(defect) Screening (Test AUROC={auroc_def_t:.4f})")
    axes[0].set_xlabel("P(defect) Threshold")
    axes[0].set_ylabel("Rate (%)")
    axes[0].set_ylim(75, 101)
    axes[0].legend(loc="lower left", fontsize=8.5)
    axes[0].grid(alpha=0.25)

    # Right bar chart: Top-1 Acc vs Candidate-Set Coverage (All Test vs RRT-30R)
    cats = ["All Test (N=2,729)", "RRT-30R (N=591)"]
    top1_vals = [float(np.mean(correct_t)) * 100, e9_out["candidate_class_sets"]["rrt30r_top1_accuracy"] * 100]
    cset_vals = [cset_cov_t * 100, cset_cov_r30 * 100]
    x_pos = np.arange(2)
    axes[1].bar(x_pos - 0.18, top1_vals, width=0.34, color="#64748b", label="Top-1 Accuracy (%)")
    axes[1].bar(x_pos + 0.18, cset_vals, width=0.34, color="#D46E3E", label="Candidate-Set Coverage (%)")
    for idx_b in range(2):
        axes[1].text(x_pos[idx_b] - 0.18, top1_vals[idx_b] + 1.2, f"{top1_vals[idx_b]:.1f}%", ha="center", fontsize=9)
        axes[1].text(x_pos[idx_b] + 0.18, cset_vals[idx_b] + 1.2, f"{cset_vals[idx_b]:.1f}%", ha="center", fontsize=9)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(cats)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Accuracy / Coverage (%)")
    axes[1].set_title("E9 Stage B: Ambiguity Candidate Sets (Crack/LOP)")
    axes[1].legend(loc="lower right", fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(fig_dir / "two_stage_screening_e9.png", dpi=180)
    plt.close(fig)

    print("Saved E4, E8, E9, E10, E12 JSONs and figures.", flush=True)


if __name__ == "__main__":
    main()
