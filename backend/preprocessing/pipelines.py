"""MODULE A: Image ingestion, validation, and model-specific preprocessing."""

from __future__ import annotations

import hashlib
import io
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageIngestionError(ValueError):
    """Raised when an uploaded image fails validation or decoding."""


@dataclass
class IngestedRadiograph:
    """Validated radiograph container preserving original pixel data and metadata."""

    inspection_id: str
    filename: str
    timestamp_utc: str
    sha256: str
    file_size_bytes: int
    width: int
    height: int
    original_mode: str
    channels: int
    original_pil: Image.Image
    grayscale_uint8: np.ndarray


_RESNET_EVAL_TRANSFORM = None


def _to_grayscale_uint8(img: Image.Image) -> np.ndarray:
    """Convert PIL image (including 16-bit grayscale) cleanly to uint8 2D array."""
    arr = np.asarray(img)
    if arr.dtype == np.uint16 or img.mode.startswith("I;16"):
        arr_f = arr.astype(np.float32)
        hi = float(arr_f.max())
        lo = float(arr_f.min())
        if hi > lo:
            arr_u8 = ((arr_f - lo) / (hi - lo) * 255.0).clip(0, 255).astype(np.uint8)
        else:
            arr_u8 = np.zeros_like(arr_f, dtype=np.uint8)
        return arr_u8
    gray_pil = img.convert("L")
    return np.asarray(gray_pil, dtype=np.uint8)


def ingest_image_bytes(
    raw_bytes: bytes,
    filename: str,
    cfg: Dict[str, Any],
    inspection_id: str | None = None,
) -> IngestedRadiograph:
    """Validate and decode an uploaded radiographic image without altering original pixels."""
    ing_cfg = cfg.get("ingestion", {})
    allowed_exts = {e.lower() for e in ing_cfg.get("allowed_extensions", [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"])}
    max_bytes = int(ing_cfg.get("max_file_size_mb", 25) * 1024 * 1024)
    min_w = int(ing_cfg.get("min_width", 64))
    min_h = int(ing_cfg.get("min_height", 64))
    max_w = int(ing_cfg.get("max_width", 4096))
    max_h = int(ing_cfg.get("max_height", 4096))

    if not raw_bytes:
        raise ImageIngestionError("Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ImageIngestionError(f"File exceeds maximum allowed size of {ing_cfg.get('max_file_size_mb', 25)} MB.")

    ext = Path(filename or "upload.png").suffix.lower()
    if ext and ext not in allowed_exts:
        raise ImageIngestionError(f"Unsupported image extension '{ext}'. Allowed: {sorted(allowed_exts)}")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe.verify()
        img = Image.open(io.BytesIO(raw_bytes))
        img = ImageOps.exif_transpose(img)
        img.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageIngestionError(f"Corrupted or unreadable image file: {exc}") from exc

    width, height = img.size
    if width < min_w or height < min_h:
        raise ImageIngestionError(
            f"Image dimensions ({width}x{height}) below minimum required ({min_w}x{min_h})."
        )
    if width > max_w or height > max_h:
        raise ImageIngestionError(
            f"Image dimensions ({width}x{height}) exceed maximum allowed ({max_w}x{max_h})."
        )

    gray_u8 = _to_grayscale_uint8(img)
    channels = len(img.getbands())
    insp_id = inspection_id or f"WSQ-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8].upper()}"
    sha = hashlib.sha256(raw_bytes).hexdigest()

    return IngestedRadiograph(
        inspection_id=insp_id,
        filename=Path(filename or "radiograph.png").name,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        sha256=sha,
        file_size_bytes=len(raw_bytes),
        width=width,
        height=height,
        original_mode=img.mode,
        channels=channels,
        original_pil=img.copy(),
        grayscale_uint8=gray_u8,
    )


def preprocess_for_resnet18(
    radiograph: IngestedRadiograph | Image.Image | np.ndarray,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
    image_size: int = 224,
):
    """ResNet18 preprocessing: RGB 224x224, [0, 1] scaled, ImageNet normalized -> (1, 3, 224, 224)."""
    global _RESNET_EVAL_TRANSFORM
    from torchvision import transforms

    if _RESNET_EVAL_TRANSFORM is None:
        _RESNET_EVAL_TRANSFORM = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    if isinstance(radiograph, IngestedRadiograph):
        pil_rgb = Image.fromarray(radiograph.grayscale_uint8, mode="L").convert("RGB")
    elif isinstance(radiograph, np.ndarray):
        arr = radiograph.astype(np.uint8) if radiograph.dtype != np.uint8 else radiograph
        pil_rgb = Image.fromarray(arr).convert("RGB")
    else:
        pil_rgb = radiograph.convert("RGB")

    if image_size == 224 and mean == IMAGENET_MEAN and std == IMAGENET_STD:
        tensor = _RESNET_EVAL_TRANSFORM(pil_rgb)
    else:
        tf = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        tensor = tf(pil_rgb)
    return tensor.unsqueeze(0)


def preprocess_for_efficientnet(
    radiograph: IngestedRadiograph | Image.Image | np.ndarray,
    image_size: int = 227,
) -> np.ndarray:
    """EfficientNetB0 preprocessing: Grayscale 227x227x1 float32 in [0.0, 255.0] -> (1, 227, 227, 1)."""
    if isinstance(radiograph, IngestedRadiograph):
        pil_gray = Image.fromarray(radiograph.grayscale_uint8, mode="L")
    elif isinstance(radiograph, np.ndarray):
        arr = radiograph.astype(np.uint8) if radiograph.dtype != np.uint8 else radiograph
        pil_gray = Image.fromarray(arr).convert("L")
    else:
        pil_gray = radiograph.convert("L")

    resized = pil_gray.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)[None, ..., None]
    return arr


def preprocess_for_unet(
    radiograph: IngestedRadiograph | Image.Image | np.ndarray,
    image_size: int = 224,
) -> np.ndarray:
    """U-Net preprocessing: Grayscale 224x224x1 float32 in [0.0, 255.0] -> (1, 224, 224, 1)."""
    if isinstance(radiograph, IngestedRadiograph):
        pil_gray = Image.fromarray(radiograph.grayscale_uint8, mode="L")
    elif isinstance(radiograph, np.ndarray):
        arr = radiograph.astype(np.uint8) if radiograph.dtype != np.uint8 else radiograph
        pil_gray = Image.fromarray(arr).convert("L")
    else:
        pil_gray = radiograph.convert("L")

    resized = pil_gray.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)[None, ..., None]
    return arr
