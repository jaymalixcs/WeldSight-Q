"""CRUD repository for inspection audit records."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.database.db import get_connection, init_db
from backend.preprocessing.pipelines import validate_inspection_id


class InspectionRepository:
    """SQLite-backed audit trail for WeldSight-Q inspections."""

    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        init_db(self.db_path)

    def save_inspection(self, record: Dict[str, Any]) -> None:
        """Persist a full inspection record and decision evidence."""
        meta = record["image_metadata"]
        versions = record["model_versions"]
        rn = record["models"]["resnet18"]
        eff = record["models"]["efficientnetb0"]
        seg = record["segmentation"]
        qual = record["quality"]
        cal = record["calibration"]
        dis = record["disagreement"]
        stab = record.get("stability") or {}
        ds = record.get("domain_shift") or {}
        qgse = record["qgse_decision"]

        review_status = "pending" if qgse["requires_human_review"] else "auto_screened"

        conn = get_connection(self.db_path)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO inspections (
                    inspection_id, timestamp_utc, filename, sha256, file_size_bytes,
                    width, height, original_mode, channels,
                    resnet18_version, efficientnetb0_version, unet_version,
                    resnet18_class, resnet18_confidence, resnet18_probs_json, resnet18_time_ms,
                    efficientnetb0_class, efficientnetb0_confidence, efficientnetb0_probs_json, efficientnetb0_time_ms,
                    segmentation_available, segmentation_fg_area, segmentation_peak_prob,
                    segmentation_consistency, segmentation_summary_json,
                    quality_label, quality_score, quality_vector_json, quality_full_json,
                    calibration_applied, resnet18_temperature, efficientnetb0_temperature,
                    models_agree, consensus_class, js_divergence, predictive_entropy,
                    probability_margin, disagreement_json,
                    stability_score, stability_label, stability_json,
                    domain_shift_score, domain_shift_level, domain_shift_json,
                    decision_state, displayed_class, combined_confidence,
                    requires_human_review, human_review_status, reviewer_name, reviewer_decision,
                    reviewer_notes, reviewed_at_utc,
                    human_review_reasons_json, decision_evidence_json,
                    artifacts_json, full_report_json
                ) VALUES (
                    ?, ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?,
                    ?, ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?,
                    ?, ?, ?, ?,
                    ?, ?,
                    ?, ?,
                    ?, ?
                )
                """,
                (
                    record["inspection_id"],
                    record["timestamp_utc"],
                    meta["filename"],
                    meta["sha256"],
                    int(meta["file_size_bytes"]),
                    int(meta["width"]),
                    int(meta["height"]),
                    meta["original_mode"],
                    int(meta["channels"]),
                    versions["resnet18"],
                    versions["efficientnetb0"],
                    versions["unet"],
                    rn["predicted_class"],
                    float(rn["confidence"]),
                    json.dumps(rn["probabilities"]),
                    float(rn["inference_time_ms"]),
                    eff["predicted_class"],
                    float(eff["confidence"]),
                    json.dumps(eff["probabilities"]),
                    float(eff["inference_time_ms"]),
                    1 if seg.get("available") else 0,
                    seg.get("foreground_area_fraction"),
                    seg.get("peak_probability"),
                    qgse["segmentation_consistency"],
                    json.dumps(seg),
                    qual["quality_label"],
                    float(qual["quality_score"]),
                    json.dumps(qual["quality_vector"]),
                    json.dumps(qual),
                    1 if cal["applied"] else 0,
                    float(cal["resnet18_temperature"]),
                    float(cal["efficientnetb0_temperature"]),
                    1 if dis["models_agree"] else 0,
                    dis["consensus_class"],
                    float(dis["jensen_shannon_divergence"]),
                    float(dis["mean_predictive_entropy"]),
                    float(dis["probability_margin"]),
                    json.dumps(dis),
                    stab.get("stability_score"),
                    stab.get("stability_label", "not_evaluated"),
                    json.dumps(stab),
                    ds.get("shift_score"),
                    ds.get("risk_level", "unavailable"),
                    json.dumps(ds),
                    qgse["decision_state"],
                    qgse["displayed_class"],
                    float(qgse["combined_confidence"]),
                    1 if qgse["requires_human_review"] else 0,
                    review_status,
                    "",
                    "",
                    "",
                    None,
                    json.dumps(qgse["human_review_reasons"]),
                    json.dumps(qgse["evidence_summary"]),
                    json.dumps(record["artifacts"]),
                    json.dumps(record),
                ),
            )
            conn.commit()
        finally:
            conn.close()

    def get_inspection(self, inspection_id: str) -> Optional[Dict[str, Any]]:
        safe_id = validate_inspection_id(inspection_id)
        conn = get_connection(self.db_path)
        try:
            row = conn.execute(
                "SELECT full_report_json, human_review_status, reviewer_name, reviewer_decision, "
                "reviewer_notes, reviewed_at_utc "
                "FROM inspections WHERE inspection_id = ?",
                (safe_id,),
            ).fetchone()
            if row is None:
                return None
            payload = json.loads(row["full_report_json"])
            payload["human_review_status"] = row["human_review_status"]
            payload["reviewer_name"] = row["reviewer_name"] or ""
            payload["reviewer_decision"] = row["reviewer_decision"] or ""
            payload["reviewer_notes"] = row["reviewer_notes"] or ""
            payload["reviewed_at_utc"] = row["reviewed_at_utc"]
            return payload
        finally:
            conn.close()

    def list_history(
        self,
        limit: int = 50,
        offset: int = 0,
        decision_state: str | None = None,
        quality_label: str | None = None,
        review_status: str | None = None,
        predicted_defect: str | None = None,
        search: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        sort_by: str = "timestamp_utc",
        sort_dir: str = "desc",
    ) -> Dict[str, Any]:
        clauses: List[str] = []
        params: List[Any] = []
        if decision_state:
            clauses.append("decision_state = ?")
            params.append(decision_state)
        if quality_label:
            clauses.append("quality_label = ?")
            params.append(quality_label)
        if review_status:
            clauses.append("human_review_status = ?")
            params.append(review_status)
        if predicted_defect:
            clauses.append("(displayed_class = ? OR resnet18_class = ? OR efficientnetb0_class = ?)")
            params.extend([predicted_defect, predicted_defect, predicted_defect])
        if search:
            like = f"%{search.strip()}%"
            clauses.append("(inspection_id LIKE ? OR filename LIKE ? OR reviewer_name LIKE ?)")
            params.extend([like, like, like])
        if date_from:
            clauses.append("timestamp_utc >= ?")
            params.append(date_from)
        if date_to:
            clauses.append("timestamp_utc <= ?")
            params.append(date_to + "T23:59:59.999999+00:00" if len(date_to) == 10 else date_to)

        allowed_sorts = {
            "timestamp_utc": "timestamp_utc",
            "combined_confidence": "combined_confidence",
            "quality_score": "quality_score",
            "js_divergence": "js_divergence",
            "domain_shift_score": "domain_shift_score",
            "filename": "filename",
            "decision_state": "decision_state",
        }
        order_col = allowed_sorts.get(sort_by, "timestamp_utc")
        order_dir = "ASC" if str(sort_dir).lower() == "asc" else "DESC"

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        conn = get_connection(self.db_path)
        try:
            total = conn.execute(f"SELECT COUNT(*) FROM inspections {where}", params).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT inspection_id, timestamp_utc, filename, width, height,
                       resnet18_class, resnet18_confidence, resnet18_time_ms,
                       efficientnetb0_class, efficientnetb0_confidence, efficientnetb0_time_ms,
                       models_agree, consensus_class, js_divergence,
                       quality_label, quality_score,
                       stability_score, stability_label,
                       domain_shift_score, domain_shift_level,
                       decision_state, displayed_class, combined_confidence,
                       requires_human_review, human_review_status,
                       reviewer_name, reviewer_decision, reviewer_notes, reviewed_at_utc,
                       segmentation_available, artifacts_json
                FROM inspections {where}
                ORDER BY {order_col} {order_dir}
                LIMIT ? OFFSET ?
                """,
                [*params, limit, offset],
            ).fetchall()

            items = []
            for r in rows:
                d = dict(r)
                d["models_agree"] = bool(d["models_agree"])
                d["requires_human_review"] = bool(d["requires_human_review"])
                d["segmentation_available"] = bool(d["segmentation_available"])
                d["artifacts"] = json.loads(d.pop("artifacts_json"))
                items.append(d)
            return {"total": int(total), "limit": limit, "offset": offset, "items": items}
        finally:
            conn.close()

    def update_review_status(
        self,
        inspection_id: str,
        status: str,
        reviewer_notes: str = "",
        reviewer_name: str = "",
        reviewer_decision: str = "",
    ) -> bool:
        """
        Persist human reviewer audit fields without overwriting original AI prediction columns
        or the stored immutable AI full_report_json payload.
        """
        safe_id = validate_inspection_id(inspection_id)
        conn = get_connection(self.db_path)
        try:
            ts = datetime.now(timezone.utc).isoformat()
            cur = conn.execute(
                """
                UPDATE inspections
                SET human_review_status = ?,
                    reviewer_name = ?,
                    reviewer_decision = ?,
                    reviewer_notes = ?,
                    reviewed_at_utc = ?
                WHERE inspection_id = ?
                """,
                (
                    status,
                    reviewer_name.strip(),
                    reviewer_decision.strip(),
                    reviewer_notes.strip(),
                    ts,
                    safe_id,
                ),
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()

    def get_summary_stats(self) -> Dict[str, Any]:
        conn = get_connection(self.db_path)
        try:
            total = conn.execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
            if total == 0:
                return {
                    "total_inspections": 0,
                    "decision_counts": {},
                    "quality_counts": {},
                    "class_counts": {},
                    "class_review_rates": {},
                    "stability_counts": {},
                    "domain_shift_counts": {},
                    "agreement_rate": None,
                    "human_review_rate": None,
                    "pending_reviews": 0,
                    "mean_js_divergence": None,
                    "mean_stability_score": None,
                    "mean_domain_shift_score": None,
                }
            dec_rows = conn.execute(
                "SELECT decision_state, COUNT(*) AS c FROM inspections GROUP BY decision_state"
            ).fetchall()
            qual_rows = conn.execute(
                "SELECT quality_label, COUNT(*) AS c FROM inspections GROUP BY quality_label"
            ).fetchall()
            cls_rows = conn.execute(
                """
                SELECT displayed_class,
                       COUNT(*) AS c,
                       SUM(requires_human_review) AS review_c
                FROM inspections
                GROUP BY displayed_class
                """
            ).fetchall()
            stab_rows = conn.execute(
                "SELECT COALESCE(stability_label, 'unavailable') AS lbl, COUNT(*) AS c FROM inspections GROUP BY lbl"
            ).fetchall()
            ds_rows = conn.execute(
                "SELECT COALESCE(domain_shift_level, 'unavailable') AS lbl, COUNT(*) AS c FROM inspections GROUP BY lbl"
            ).fetchall()
            agg = conn.execute(
                """
                SELECT AVG(models_agree) AS agree_rate,
                       AVG(requires_human_review) AS review_rate,
                       AVG(js_divergence) AS mean_jsd,
                       AVG(stability_score) AS mean_stab,
                       AVG(domain_shift_score) AS mean_ds,
                       AVG(resnet18_time_ms) AS avg_rn_ms,
                       AVG(efficientnetb0_time_ms) AS avg_eff_ms,
                       MAX(timestamp_utc) AS last_inspection_utc,
                       SUM(CASE WHEN human_review_status = 'pending' THEN 1 ELSE 0 END) AS pending
                FROM inspections
                """
            ).fetchone()
            return {
                "total_inspections": int(total),
                "decision_counts": {r["decision_state"]: int(r["c"]) for r in dec_rows},
                "quality_counts": {r["quality_label"]: int(r["c"]) for r in qual_rows},
                "class_counts": {str(r["displayed_class"]): int(r["c"]) for r in cls_rows},
                "class_review_rates": {
                    str(r["displayed_class"]): {
                        "total": int(r["c"]),
                        "human_review_count": int(r["review_c"] or 0),
                        "human_review_rate": round(float(r["review_c"] or 0) / max(1, int(r["c"])), 4),
                    }
                    for r in cls_rows
                },
                "stability_counts": {str(r["lbl"]): int(r["c"]) for r in stab_rows},
                "domain_shift_counts": {str(r["lbl"]): int(r["c"]) for r in ds_rows},
                "agreement_rate": round(float(agg["agree_rate"]), 4),
                "human_review_rate": round(float(agg["review_rate"]), 4),
                "pending_reviews": int(agg["pending"] or 0),
                "mean_js_divergence": round(float(agg["mean_jsd"]), 4),
                "mean_stability_score": round(float(agg["mean_stab"]), 4) if agg["mean_stab"] is not None else None,
                "mean_domain_shift_score": round(float(agg["mean_ds"]), 4) if agg["mean_ds"] is not None else None,
                "avg_resnet18_ms": round(float(agg["avg_rn_ms"]), 2) if agg["avg_rn_ms"] is not None else None,
                "avg_efficientnetb0_ms": round(float(agg["avg_eff_ms"]), 2) if agg["avg_eff_ms"] is not None else None,
                "last_inspection_utc": agg["last_inspection_utc"],
            }
        finally:
            conn.close()
