"""Model Registry managing lifecycle and contracts of the three core models."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict

from backend.adapters.efficientnet_adapter import EfficientNetAdapter
from backend.adapters.resnet18_adapter import ResNet18Adapter
from backend.adapters.unet_adapter import UNetSegmentationAdapter
from backend.config import resolve_project_path

logger = logging.getLogger("weldsight_q.registry")


class ModelRegistry:
    """Central registry enforcing the strictly-three-model WeldSight-Q architecture."""

    def __init__(self, cfg: Dict[str, Any]):
        m_cfg = cfg["models"]
        self.resnet = ResNet18Adapter(
            checkpoint_path=resolve_project_path(m_cfg["resnet18"]["checkpoint_path"]),
            model_version=m_cfg["resnet18"]["version"],
        )
        self.effnet = EfficientNetAdapter(
            checkpoint_path=resolve_project_path(m_cfg["efficientnetb0"]["checkpoint_path"]),
            model_version=m_cfg["efficientnetb0"]["version"],
            image_size=int(m_cfg["efficientnetb0"]["input_size"][0]),
        )
        self.unet = UNetSegmentationAdapter(
            checkpoint_path=resolve_project_path(m_cfg["unet"]["checkpoint_path"]),
            model_version=m_cfg["unet"]["version"],
            image_size=int(m_cfg["unet"]["input_size"][0]),
            mask_threshold=float(m_cfg["unet"].get("mask_threshold", 0.5)),
        )

    def load_all(self) -> Dict[str, Any]:
        """Load all three core models sequentially; log and preserve failure info cleanly."""
        for name, adapter in (
            ("ResNet18", self.resnet),
            ("EfficientNetB0", self.effnet),
            ("UNet-EfficientNetB0", self.unet),
        ):
            try:
                adapter.ensure_loaded()
                logger.info("Loaded model %s (%s)", name, adapter.model_version)
            except Exception as exc:
                logger.error("Failed to load model %s: %s", name, exc)
        return self.statuses()

    def statuses(self) -> Dict[str, Any]:
        models_out = []
        for s in (self.resnet.status(), self.effnet.status(), self.unet.status()):
            p = Path(s["checkpoint_path"])
            s["file_size_mb"] = round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else None
            models_out.append(s)
        return {
            "core_model_count": 3,
            "models": models_out,
        }
