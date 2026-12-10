"""Configuration management for WeldSight-Q."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default_config.json"


def _parse_allowed_origins(raw: str | None) -> List[str]:
    if not raw:
        return []
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return [o for o in origins if o != "*"]


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """Load system configuration from JSON file with optional env overrides."""
    path = Path(config_path) if config_path else Path(
        os.environ.get("WELDSIGHT_CONFIG", DEFAULT_CONFIG_PATH)
    )
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # Apply optional runtime/security overrides from environment when default config_path is used
    if config_path is None:
        rt = cfg.setdefault("runtime", {})
        if os.environ.get("WELDSIGHT_DB_PATH"):
            rt["db_path"] = os.environ["WELDSIGHT_DB_PATH"]
        if os.environ.get("WELDSIGHT_ARTIFACTS_DIR"):
            rt["artifacts_dir"] = os.environ["WELDSIGHT_ARTIFACTS_DIR"]
        if os.environ.get("WELDSIGHT_DOMAIN_SHIFT_STATS"):
            cfg.setdefault("domain_shift", {})["reference_stats_path"] = os.environ[
                "WELDSIGHT_DOMAIN_SHIFT_STATS"
            ]
        if os.environ.get("WELDSIGHT_MAX_UPLOAD_MB"):
            try:
                cfg.setdefault("ingestion", {})["max_file_size_mb"] = float(
                    os.environ["WELDSIGHT_MAX_UPLOAD_MB"]
                )
            except ValueError:
                pass

    env_origins = _parse_allowed_origins(os.environ.get("ALLOWED_ORIGINS"))
    if env_origins:
        cfg.setdefault("security", {})["allowed_origins"] = env_origins
    else:
        sec = cfg.setdefault("security", {})
        if not sec.get("allowed_origins"):
            sec["allowed_origins"] = ["http://127.0.0.1:8000", "http://localhost:8000"]

    return cfg


def resolve_project_path(rel_or_abs: str | Path) -> Path:
    """Resolve a relative path against PROJECT_ROOT."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def save_config(cfg: Dict[str, Any], config_path: Path | str | None = None) -> Path:
    """Persist updated configuration (e.g., validation-fitted calibration/QGSE params)."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return path
