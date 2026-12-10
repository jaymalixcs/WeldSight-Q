"""MODULE A: Image ingestion, validation, path/magic-byte hardening, and preprocessing."""

from __future__ import annotations

import hashlib
import io
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

PATCH_CONTRACT_NOTICE = (
    "WeldSight-Q v1 supports patch-level radiographic inspection; "
    "full-radiograph inspection not yet validated."
)

_INSPECTION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,63}$")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\[\]-]+")

_EXT_TO_PIL_FORMAT = {
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".bmp": "BMP",
    ".tif": "TIFF",
    ".tiff": "TIFF",
}


class ImageIngestionError(ValueError):
    """Raised when an uploaded image fails validation, security checks, or decoding."""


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
    source_bit_depth: int = 8
    normalization_applied: str = "8bit_direct"


_RESNET_EVAL_TRANSFORM = None


def sanitize_filename(filename: str | None, default: str = "upload.png") -> str:
    """Strip directory components and unsafe characters to prevent path traversal."""
    raw = (filename or "").replace("\x00", "").strip()
    if not raw:
        return default
    # Normalize both Windows and POSIX separators before taking basename
    base = raw.replace("\\", "/").split("/")[-1].strip()
    if not base or base in (".", ".."):
        return default
    cleaned = _SAFE_FILENAME_RE.sub("_", base).lstrip(".")
    if not cleaned or ".." in cleaned:
        return default
    return cleaned[:180]


def validate_inspection_id(inspection_id: str) -> str:
    """Validate inspection ID against strict safe pattern to block path traversal."""
    val = (inspection_id or "").strip()
    if not _INSPECTION_ID_RE.match(val) or ".." in val:
        raise ImageIngestionError("Invalid inspection ID format.")
    return val


def _detect_magic_format(raw_bytes: bytes) -> str | None:
    """Identify image format strictly from leading file magic bytes."""
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if raw_bytes.startswith(b"BM"):
        return "BMP"
    if raw_bytes.startswith((b"II*\x00", b"MM\x00*")):
        return "TIFF"
    return None


def _to_grayscale_uint8(img: Image.Image) -> Tuple[np.ndarray, str, int]:
    """
    Convert PIL image (including 16-bit/32-bit grayscale) cleanly to uint8 2D array.

    For 16-bit radiographs in [0, 65535], uses full-range linear scaling (val * 255 / 65535)
    rather than per-image min-max stretching so physical exposure and low-contrast quality
    signals are preserved faithfully.
    """
    arr = np.asarray(img)
    if arr.ndim == 3 and arr.dtype in (np.uint16, np.int32, np.float32, np.float64):
        arr = np.mean(arr[..., :3], axis=-1)

    if arr.dtype == np.uint16 or img.mode.startswith("I;16") or img.mode == "I":
        arr_f = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=65535.0, neginf=0.0)
        lo = float(arr_f.min())
        hi = float(arr_f.max())
        if 0.0 <= lo and hi <= 255.0:
            return np.clip(arr_f, 0, 255).astype(np.uint8), "16bit_container_8bit_range", 16
        if 0.0 <= lo and hi <= 65535.0:
            scaled = np.clip(arr_f * (255.0 / 65535.0), 0.0, 255.0).astype(np.uint8)
            return scaled, "16bit_linear_scale_65535_to_255", 16
        p_lo, p_hi = np.percentile(arr_f, [0.5, 99.5])
        if p_hi > p_lo:
            scaled = np.clip((arr_f - p_lo) / (p_hi - p_lo) * 255.0, 0.0, 255.0).astype(np.uint8)
            return scaled, "high_bit_robust_percentile_window", 32
        return np.clip(arr_f, 0.0, 255.0).astype(np.uint8), "high_bit_constant_clip", 32

    if img.mode == "F" or np.issubdtype(arr.dtype, np.floating):
        arr_f = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        lo = float(arr_f.min())
        hi = float(arr_f.max())
        if 0.0 <= lo and hi <= 1.0:
            return np.clip(arr_f * 255.0, 0.0, 255.0).astype(np.uint8), "float_0_1_to_255", 32
        if 0.0 <= lo and hi <= 255.0:
            return np.clip(arr_f, 0.0, 255.0).astype(np.uint8), "float_0_255_clip", 32
        p_lo, p_hi = np.percentile(arr_f, [0.5, 99.5])
        if p_hi > p_lo:
            scaled = np.clip((arr_f - p_lo) / (p_hi - p_lo) * 255.0, 0.0, 255.0).astype(np.uint8)
            return scaled, "float_robust_percentile_window", 32
        return np.clip(arr_f, 0.0, 255.0).astype(np.uint8), "float_constant_clip", 32

    gray_pil = img.convert("L")
    return np.asarray(gray_pil, dtype=np.uint8), "8bit_direct", 8


def ingest_image_bytes(
    raw_bytes: bytes,
    filename: str,
    cfg: Dict[str, Any],
    inspection_id: str | None = None,
) -> IngestedRadiograph:
    """Validate magic bytes, patch dimensions, and decode a radiographic patch without altering original pixels."""
    ing_cfg = cfg.get("ingestion", {})
    allowed_exts = {
        e.lower()
        for e in ing_cfg.get("allowed_extensions", [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"])
    }
    enforce_magic = bool(ing_cfg.get("enforce_magic_bytes", True))
    max_mb = float(ing_cfg.get("max_file_size_mb", 10))
    max_bytes = int(max_mb * 1024 * 1024)
    min_w = int(ing_cfg.get("min_width", 64))
    min_h = int(ing_cfg.get("min_height", 64))
    max_w = int(ing_cfg.get("max_width", 512))
    max_h = int(ing_cfg.get("max_height", 512))

    if not raw_bytes:
        raise ImageIngestionError("Uploaded file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ImageIngestionError(
            f"File exceeds maximum allowed patch upload size of {max_mb:g} MB."
        )

    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext and ext not in allowed_exts:
        raise ImageIngestionError(
            f"Unsupported image extension '{ext}'. Allowed: {sorted(allowed_exts)}"
        )

    magic_fmt = _detect_magic_format(raw_bytes)
    if enforce_magic:
        if magic_fmt is None:
            raise ImageIngestionError(
                "Invalid or unsupported file signature (magic bytes do not match PNG, JPEG, BMP, or TIFF)."
            )
        expected_fmt = _EXT_TO_PIL_FORMAT.get(ext) if ext else None
        if expected_fmt and magic_fmt != expected_fmt:
            raise ImageIngestionError(
                f"File content signature ({magic_fmt}) does not match extension '{ext}'."
            )

    prev_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max(max_w * max_h * 4, 4_000_000)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            probe_w, probe_h = probe.size
            if probe_w < min_w or probe_h < min_h:
                raise ImageIngestionError(
                    f"Image dimensions ({probe_w}x{probe_h}) below minimum required patch size ({min_w}x{min_h})."
                )
            if probe_w > max_w or probe_h > max_h:
                raise ImageIngestionError(
                    f"Image dimensions ({probe_w}x{probe_h}) exceed maximum patch-level limit ({max_w}x{max_h}). "
                    f"{PATCH_CONTRACT_NOTICE} Please crop a weld patch around the region of interest."
                )
            probe.verify()

        img = Image.open(io.BytesIO(raw_bytes))
        if enforce_magic and magic_fmt and img.format and img.format.upper() != magic_fmt:
            raise ImageIngestionError(
                f"Decoded image format ({img.format}) mismatches magic header ({magic_fmt})."
            )
        img = ImageOps.exif_transpose(img)
        img.load()
    except ImageIngestionError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageIngestionError(f"Corrupted or unreadable image file: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max_pixels

    width, height = img.size
    if width < min_w or height < min_h:
        raise ImageIngestionError(
            f"Image dimensions ({width}x{height}) below minimum required patch size ({min_w}x{min_h})."
        )
    if width > max_w or height > max_h:
        raise ImageIngestionError(
            f"Image dimensions ({width}x{height}) exceed maximum patch-level limit ({max_w}x{max_h}). "
            f"{PATCH_CONTRACT_NOTICE} Please crop a weld patch around the region of interest."
        )

    gray_u8, norm_note, bit_depth = _to_grayscale_uint8(img)
    channels = len(img.getbands())
    insp_id = (
        validate_inspection_id(inspection_id)
        if inspection_id is not None
        else f"WSQ-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8].upper()}"
    )
    sha = hashlib.sha256(raw_bytes).hexdigest()

    return IngestedRadiograph(
        inspection_id=insp_id,
        filename=safe_name,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        sha256=sha,
        file_size_bytes=len(raw_bytes),
        width=width,
        height=height,
        original_mode=img.mode,
        channels=channels,
        original_pil=img.copy(),
        grayscale_uint8=gray_u8,
        source_bit_depth=bit_depth,
        normalization_applied=norm_note,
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
