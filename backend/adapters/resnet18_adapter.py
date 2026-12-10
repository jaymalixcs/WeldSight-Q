"""Model 1 Adapter: ResNet18 (PyTorch) four-class radiographic defect classifier."""

from __future__ import annotations

import gc
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from backend.preprocessing.pipelines import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    IngestedRadiograph,
    preprocess_for_resnet18,
)

CANONICAL_CLASSES = ["crack", "lack_of_penetration", "no_defect", "porosity"]


@dataclass
class ClassifierOutput:
    """Standardized output contract for a classification adapter."""

    model_name: str
    framework: str
    model_version: str
    device: str
    predicted_class: str
    predicted_index: int
    confidence: float
    probabilities: Dict[str, float]
    logits: List[float]
    inference_time_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ResNet18Adapter:
    """Adapter for the trained PyTorch ResNet18 checkpoint (best_resnet18.pth)."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        model_version: str = "resnet18-riawelc-rs-epoch13",
        device: str | None = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.model_version = model_version
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model: nn.Module | None = None
        self.class_names: List[str] = list(CANONICAL_CLASSES)
        self.image_size: int = 224
        self.mean = IMAGENET_MEAN
        self.std = IMAGENET_STD
        self.epoch: int | None = None
        self.val_macro_f1: float | None = None
        self.loaded: bool = False
        self.load_error: str | None = None

    def load(self) -> None:
        """Load ResNet18 architecture and verified checkpoint weights."""
        try:
            if not self.checkpoint_path.exists():
                raise FileNotFoundError(f"ResNet18 checkpoint not found: {self.checkpoint_path}")

            ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
            self.class_names = list(ckpt.get("class_names", CANONICAL_CLASSES))
            self.image_size = int(ckpt.get("image_size", 224))
            self.mean = tuple(ckpt.get("mean", IMAGENET_MEAN))
            self.std = tuple(ckpt.get("std", IMAGENET_STD))
            self.epoch = ckpt.get("epoch")
            self.val_macro_f1 = ckpt.get("val_macro_f1")

            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, len(self.class_names))
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(self.device)
            model.eval()

            self.model = model
            self.loaded = True
            self.load_error = None
        except Exception as exc:
            self.loaded = False
            self.load_error = str(exc)
            raise

    def ensure_loaded(self) -> None:
        if not self.loaded or self.model is None:
            self.load()

    def release_memory(self) -> None:
        """Release intermediate GPU cache when running sequential multi-framework inference."""
        gc.collect()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def predict_with_embedding(
        self, radiograph: IngestedRadiograph | Any
    ) -> tuple[ClassifierOutput, np.ndarray]:
        """Run single-image inference and return (ClassifierOutput, 512-d avgpool embedding)."""
        self.ensure_loaded()
        assert self.model is not None

        t0 = time.perf_counter()
        tensor = preprocess_for_resnet18(
            radiograph,
            mean=self.mean,
            std=self.std,
            image_size=self.image_size,
        ).to(self.device)

        captured: Dict[str, torch.Tensor] = {}

        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            captured["avgpool"] = out.flatten(1)

        handle = self.model.avgpool.register_forward_hook(_hook)
        try:
            logits_t = self.model(tensor)
        finally:
            handle.remove()

        probs_t = torch.softmax(logits_t.float(), dim=1)
        logits_np = logits_t[0].float().cpu().numpy()
        probs_np = probs_t[0].cpu().numpy()
        emb_np = captured["avgpool"][0].float().cpu().numpy().astype(np.float64)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Normalize class order into CANONICAL_CLASSES
        idx_map = {name: i for i, name in enumerate(self.class_names)}
        ordered_probs = np.array([float(probs_np[idx_map[c]]) for c in CANONICAL_CLASSES], dtype=np.float64)
        ordered_logits = np.array([float(logits_np[idx_map[c]]) for c in CANONICAL_CLASSES], dtype=np.float64)

        pred_idx = int(np.argmax(ordered_probs))
        self.release_memory()

        out = ClassifierOutput(
            model_name="ResNet18",
            framework="PyTorch",
            model_version=self.model_version,
            device=str(self.device),
            predicted_class=CANONICAL_CLASSES[pred_idx],
            predicted_index=pred_idx,
            confidence=float(ordered_probs[pred_idx]),
            probabilities={c: float(ordered_probs[i]) for i, c in enumerate(CANONICAL_CLASSES)},
            logits=[float(x) for x in ordered_logits],
            inference_time_ms=round(elapsed_ms, 2),
        )
        return out, emb_np

    @torch.no_grad()
    def predict(self, radiograph: IngestedRadiograph | Any) -> ClassifierOutput:
        """Run single-image inference and return canonical class probabilities and logits."""
        out, _ = self.predict_with_embedding(radiograph)
        return out

    @torch.no_grad()
    def predict_batch(self, tensors: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Run batch inference on preprocessed (N, 3, 224, 224) tensors. Returns (logits, probs)."""
        self.ensure_loaded()
        assert self.model is not None
        logits_t = self.model(tensors.to(self.device))
        probs_t = torch.softmax(logits_t.float(), dim=1)
        return logits_t.float().cpu().numpy(), probs_t.cpu().numpy()

    @torch.no_grad()
    def extract_embeddings_batch(self, tensors: torch.Tensor) -> np.ndarray:
        """Extract 512-d avgpool embeddings for a batch of preprocessed (N, 3, 224, 224) tensors."""
        self.ensure_loaded()
        assert self.model is not None
        captured: Dict[str, torch.Tensor] = {}

        def _hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> None:
            captured["avgpool"] = out.flatten(1)

        handle = self.model.avgpool.register_forward_hook(_hook)
        try:
            _ = self.model(tensors.to(self.device))
        finally:
            handle.remove()
        return captured["avgpool"].float().cpu().numpy().astype(np.float64)

    def status(self) -> Dict[str, Any]:
        return {
            "model_name": "ResNet18",
            "framework": "PyTorch",
            "version": self.model_version,
            "checkpoint_path": str(self.checkpoint_path),
            "loaded": self.loaded,
            "device": str(self.device),
            "input_shape": [None, 3, self.image_size, self.image_size],
            "output_shape": [None, len(self.class_names)],
            "embedding_dim": 512,
            "class_names": self.class_names,
            "epoch": self.epoch,
            "val_macro_f1": self.val_macro_f1,
            "error": self.load_error,
        }
