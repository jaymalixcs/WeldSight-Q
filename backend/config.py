"""Configuration management for WeldSight-Q."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default_config.json"


def load_config(config_path: Path | str | None = None) -> Dict[str, Any]:
    """Load system configuration from JSON file."""
    path = Path(config_path) if config_path else Path(
        os.environ.get("WELDSIGHT_CONFIG", DEFAULT_CONFIG_PATH)
    )
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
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
