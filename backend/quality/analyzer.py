"""MODULE B: Classical Computer Vision Image-Quality Assessment (non-neural)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

import cv2
import numpy as np


@dataclass
class ImageQualityResult:
    """Structured radiographic image-quality measurements and quality tier."""

    blur_laplacian_var: float
    contrast_std: float
    noise_sigma: float
    brightness_mean: float
    resolution_min_dim: int
    width: int
    height: int
    dynamic_range_p95_p05: float
    dark_clipping_fraction: float
    bright_clipping_fraction: float
    total_clipping_fraction: float
    exposure_status: str
    quality_vector: List[float]  # Q = [blur, contrast, noise, brightness, resolution]
    quality_score: float         # Normalized composite [0, 1] for visualization/logging
    quality_label: str           # Good | Acceptable | Poor | Uncertain
    flags: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ImageQualityAnalyzer:
    """Computes Q = [blur, contrast, noise, brightness, resolution] using OpenCV and NumPy."""

    def __init__(self, thresholds: Dict[str, Any] | None = None):
        self.thresholds = thresholds or {}

    @staticmethod
    def estimate_noise_sigma(gray_f: np.ndarray) -> float:
        """
        Immerkær (1996) fast noise variance estimation via 3x3 Laplacian-like high-pass kernel.
        Separates high-frequency random noise from smooth structures and strong edges using MAD.
        """
        kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
        conv = cv2.filter2D(gray_f.astype(np.float64), cv2.CV_64F, kernel)
        # Robust MAD estimate scaled to Gaussian std dev (conv variance = 36 * sigma^2)
        mad = float(np.median(np.abs(conv)))
        sigma = (mad / 0.67448975) / 6.0
        return float(max(0.0, sigma))

    def analyze(self, grayscale_uint8: np.ndarray) -> ImageQualityResult:
        """Evaluate image quality on a 2D uint8 grayscale radiograph."""
        if grayscale_uint8.ndim == 3:
            gray = cv2.cvtColor(grayscale_uint8, cv2.COLOR_RGB2GRAY)
        else:
            gray = grayscale_uint8

        h, w = gray.shape[:2]
        min_dim = int(min(h, w))
        gray_f = gray.astype(np.float32)

        # 1. Blur (Laplacian variance)
        lap = cv2.Laplacian(gray_f, cv2.CV_32F, ksize=3)
        blur_var = float(np.var(lap))

        # 2. Contrast (RMS std and robust p95-p5 dynamic range)
        contrast_std = float(np.std(gray_f))
        p05, p95 = np.percentile(gray_f, [5.0, 95.0])
        dynamic_range = float(p95 - p05)

        # 3. Noise
        noise_sigma = self.estimate_noise_sigma(gray_f)

        # 4. Brightness & clipping
        brightness_mean = float(np.mean(gray_f))
        dark_clip = float(np.mean(gray <= 5))
        bright_clip = float(np.mean(gray >= 250))
        total_clip = dark_clip + bright_clip

        t = self.thresholds
        blur_poor = float(t.get("blur_laplacian_var_poor", 25.0))
        blur_acc = float(t.get("blur_laplacian_var_acceptable", 60.0))
        contrast_poor = float(t.get("contrast_std_poor", 12.0))
        contrast_acc = float(t.get("contrast_std_acceptable", 20.0))
        noise_poor = float(t.get("noise_sigma_poor", 18.0))
        noise_acc = float(t.get("noise_sigma_acceptable", 10.0))
        bright_low = float(t.get("brightness_mean_low", 35.0))
        bright_high = float(t.get("brightness_mean_high", 220.0))
        clip_poor = float(t.get("clipping_fraction_poor", 0.15))
        min_res = int(t.get("min_resolution", 112))

        flags: List[str] = []
        poor_hits = 0
        warn_hits = 0

        if min_dim < min_res:
            flags.append(f"Low resolution ({w}x{h} < {min_res}px)")
            poor_hits += 1

        if blur_var < blur_poor:
            flags.append(f"Severe blur (Laplacian var {blur_var:.1f} < {blur_poor:.1f})")
            poor_hits += 1
        elif blur_var < blur_acc:
            flags.append(f"Moderate blur (Laplacian var {blur_var:.1f} < {blur_acc:.1f})")
            warn_hits += 1

        if contrast_std < contrast_poor:
            flags.append(f"Low contrast (std {contrast_std:.1f} < {contrast_poor:.1f})")
            poor_hits += 1
        elif contrast_std < contrast_acc:
            flags.append(f"Reduced contrast (std {contrast_std:.1f} < {contrast_acc:.1f})")
            warn_hits += 1

        if noise_sigma > noise_poor:
            flags.append(f"High noise (sigma {noise_sigma:.1f} > {noise_poor:.1f})")
            poor_hits += 1
        elif noise_sigma > noise_acc:
            flags.append(f"Elevated noise (sigma {noise_sigma:.1f} > {noise_acc:.1f})")
            warn_hits += 1

        if brightness_mean < bright_low:
            exposure_status = "underexposed"
            flags.append(f"Underexposed (mean {brightness_mean:.1f} < {bright_low:.1f})")
            poor_hits += 1
        elif brightness_mean > bright_high:
            exposure_status = "overexposed"
            flags.append(f"Overexposed (mean {brightness_mean:.1f} > {bright_high:.1f})")
            poor_hits += 1
        else:
            exposure_status = "balanced"

        if total_clip > clip_poor:
            flags.append(f"Histogram clipping ({total_clip:.1%} > {clip_poor:.1%})")
            poor_hits += 1
        elif total_clip > clip_poor * 0.5:
            flags.append(f"Mild histogram clipping ({total_clip:.1%})")
            warn_hits += 1

        # Quality tier assignment
        if poor_hits >= 1:
            quality_label = "Poor"
        elif warn_hits >= 2:
            quality_label = "Uncertain"
        elif warn_hits == 1:
            quality_label = "Acceptable"
        else:
            quality_label = "Good"

        # Smooth composite score [0, 1] purely as a summary indicator
        s_blur = min(1.0, blur_var / max(blur_acc * 2.0, 1e-6))
        s_contrast = min(1.0, contrast_std / max(contrast_acc * 1.5, 1e-6))
        s_noise = max(0.0, 1.0 - noise_sigma / max(noise_poor * 1.5, 1e-6))
        s_bright = 1.0 if (bright_low <= brightness_mean <= bright_high) else 0.25
        s_clip = max(0.0, 1.0 - total_clip / max(clip_poor * 2.0, 1e-6))
        quality_score = float(np.clip(0.25 * s_blur + 0.25 * s_contrast + 0.20 * s_noise + 0.15 * s_bright + 0.15 * s_clip, 0.0, 1.0))

        q_vector = [
            round(blur_var, 4),
            round(contrast_std, 4),
            round(noise_sigma, 4),
            round(brightness_mean, 4),
            float(min_dim),
        ]

        return ImageQualityResult(
            blur_laplacian_var=round(blur_var, 4),
            contrast_std=round(contrast_std, 4),
            noise_sigma=round(noise_sigma, 4),
            brightness_mean=round(brightness_mean, 4),
            resolution_min_dim=min_dim,
            width=w,
            height=h,
            dynamic_range_p95_p05=round(dynamic_range, 4),
            dark_clipping_fraction=round(dark_clip, 4),
            bright_clipping_fraction=round(bright_clip, 4),
            total_clipping_fraction=round(total_clip, 4),
            exposure_status=exposure_status,
            quality_vector=q_vector,
            quality_score=round(quality_score, 4),
            quality_label=quality_label,
            flags=flags,
        )
