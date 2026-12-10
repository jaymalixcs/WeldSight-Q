"""Structured logging configuration for WeldSight-Q."""

from __future__ import annotations

import logging
import os


def configure_logging(name: str = "weldsight_q") -> logging.Logger:
    """Configure and return the WeldSight-Q application logger."""
    level_str = os.environ.get("WELDSIGHT_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_str, logging.INFO)

    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
