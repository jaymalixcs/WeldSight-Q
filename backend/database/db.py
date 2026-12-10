"""SQLite schema initialization and connection management."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS inspections (
    inspection_id TEXT PRIMARY KEY,
    timestamp_utc TEXT NOT NULL,
    filename TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    original_mode TEXT NOT NULL,
    channels INTEGER NOT NULL,

    -- Model versions
    resnet18_version TEXT NOT NULL,
    efficientnetb0_version TEXT NOT NULL,
    unet_version TEXT NOT NULL,

    -- Individual model predictions (immutable AI audit record)
    resnet18_class TEXT NOT NULL,
    resnet18_confidence REAL NOT NULL,
    resnet18_probs_json TEXT NOT NULL,
    resnet18_time_ms REAL NOT NULL,

    efficientnetb0_class TEXT NOT NULL,
    efficientnetb0_confidence REAL NOT NULL,
    efficientnetb0_probs_json TEXT NOT NULL,
    efficientnetb0_time_ms REAL NOT NULL,

    -- U-Net segmentation
    segmentation_available INTEGER NOT NULL,
    segmentation_fg_area REAL,
    segmentation_peak_prob REAL,
    segmentation_consistency TEXT NOT NULL,
    segmentation_summary_json TEXT NOT NULL,

    -- Image quality
    quality_label TEXT NOT NULL,
    quality_score REAL NOT NULL,
    quality_vector_json TEXT NOT NULL,
    quality_full_json TEXT NOT NULL,

    -- Calibration & Disagreement & Stability & Domain Shift
    calibration_applied INTEGER NOT NULL,
    resnet18_temperature REAL NOT NULL,
    efficientnetb0_temperature REAL NOT NULL,
    models_agree INTEGER NOT NULL,
    consensus_class TEXT NOT NULL,
    js_divergence REAL NOT NULL,
    predictive_entropy REAL NOT NULL,
    probability_margin REAL NOT NULL,
    disagreement_json TEXT NOT NULL,
    stability_score REAL,
    stability_label TEXT DEFAULT 'not_evaluated',
    stability_json TEXT DEFAULT '{}',
    domain_shift_score REAL,
    domain_shift_level TEXT DEFAULT 'unavailable',
    domain_shift_json TEXT DEFAULT '{}',

    -- Selective Decision & Human Review Audit Trail
    decision_state TEXT NOT NULL,
    displayed_class TEXT,
    combined_confidence REAL NOT NULL,
    requires_human_review INTEGER NOT NULL,
    human_review_status TEXT NOT NULL DEFAULT 'pending',
    reviewer_name TEXT DEFAULT '',
    reviewer_decision TEXT DEFAULT '',
    reviewer_notes TEXT DEFAULT '',
    reviewed_at_utc TEXT,
    human_review_reasons_json TEXT NOT NULL,
    decision_evidence_json TEXT NOT NULL,

    -- Saved visual artifact relative paths
    artifacts_json TEXT NOT NULL,
    full_report_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_inspections_ts ON inspections(timestamp_utc DESC);
CREATE INDEX IF NOT EXISTS idx_inspections_decision ON inspections(decision_state);
CREATE INDEX IF NOT EXISTS idx_inspections_quality ON inspections(quality_label);
CREATE INDEX IF NOT EXISTS idx_inspections_review ON inspections(human_review_status);
"""


def get_connection(db_path: Path | str) -> sqlite3.Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str) -> None:
    conn = get_connection(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        existing_cols = {
            row[1] for row in conn.execute("PRAGMA table_info(inspections)").fetchall()
        }
        migrations = (
            ("stability_score", "ALTER TABLE inspections ADD COLUMN stability_score REAL"),
            ("stability_label", "ALTER TABLE inspections ADD COLUMN stability_label TEXT DEFAULT 'not_evaluated'"),
            ("stability_json", "ALTER TABLE inspections ADD COLUMN stability_json TEXT DEFAULT '{}'"),
            ("domain_shift_score", "ALTER TABLE inspections ADD COLUMN domain_shift_score REAL"),
            ("domain_shift_level", "ALTER TABLE inspections ADD COLUMN domain_shift_level TEXT DEFAULT 'unavailable'"),
            ("domain_shift_json", "ALTER TABLE inspections ADD COLUMN domain_shift_json TEXT DEFAULT '{}'"),
            ("reviewer_name", "ALTER TABLE inspections ADD COLUMN reviewer_name TEXT DEFAULT ''"),
            ("reviewer_decision", "ALTER TABLE inspections ADD COLUMN reviewer_decision TEXT DEFAULT ''"),
        )
        for col, ddl in migrations:
            if col not in existing_cols:
                conn.execute(ddl)
        conn.commit()
    finally:
        conn.close()
