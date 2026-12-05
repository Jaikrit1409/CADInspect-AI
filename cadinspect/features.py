"""Lightweight, alpha-aware local edge and gradient features."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .components import BinaryMask, Pixels


@dataclass(frozen=True)
class FeatureConfig:
    canny_low: int = 35
    canny_high: int = 95
    clahe_clip: float = 2.0

    def __post_init__(self):
        if not 0 <= self.canny_low < self.canny_high <= 255 or not math.isfinite(self.clahe_clip) or self.clahe_clip <= 0:
            raise ValueError("Invalid feature configuration")


@dataclass(frozen=True)
class VisualFeatures:
    gray: np.ndarray
    edges: BinaryMask
    magnitude: np.ndarray
    orientation: np.ndarray
    distance: np.ndarray | None
    valid: BinaryMask


def grayscale(image: Pixels) -> np.ndarray:
    if image.ndim == 2 and image.dtype == np.uint8:
        return image
    if image.ndim != 3 or image.shape[2] not in (3, 4) or image.dtype != np.uint8:
        raise ValueError("Expected uint8 grayscale, RGB or RGBA input")
    return cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY if image.shape[2] == 4 else cv2.COLOR_RGB2GRAY)


def visual_features(image: Pixels, valid: BinaryMask | None = None,
                    config: FeatureConfig = FeatureConfig()) -> VisualFeatures:
    gray = grayscale(image)
    if min(gray.shape) < 3:
        raise ValueError("Visual features require a crop at least 3 x 3")
    support = np.ones(gray.shape, dtype=bool) if valid is None else valid
    if support.shape != gray.shape:
        raise ValueError("Feature validity mask must match crop dimensions")
    if not support.all():
        gray = np.where(support, gray, int(np.median(gray[support])) if support.any() else 0).astype(np.uint8)
    # A flat crop is low-information even if tile normalization could amplify it.
    if not support.any() or np.ptp(gray[support]) < 5:
        zero = np.zeros(gray.shape, dtype=np.float32)
        return VisualFeatures(gray, zero.astype(bool), zero, zero, None, support)

    # CLAHE tile grids are capped for small crops. Mild smoothing reduces pixel noise.
    tiles = tuple(max(1, min(8, size // 32)) for size in gray.shape[::-1])
    gray = cv2.createCLAHE(clipLimit=config.clahe_clip, tileGridSize=tiles).apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    support = cv2.erode(support.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) != 0
    edges = (cv2.Canny(gray, config.canny_low, config.canny_high) != 0) & support
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude, orientation = cv2.cartToPolar(gx, gy)
    magnitude[~support] = 0
    distance = cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 3) if edges.any() else None
    return VisualFeatures(gray, edges, magnitude, orientation, distance, support)


def boundary_points(mask: BinaryMask) -> tuple[np.ndarray, np.ndarray]:
    """Return y/x coordinates of the inner foreground boundary, including islands."""
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0
    return np.nonzero(mask & ~inner)


def normalized_similarity(a: np.ndarray, b: np.ndarray) -> float | None:
    """Zero-mean normalized correlation, undefined for constant evidence."""
    if a.size < 3 or a.shape != b.shape:
        return None
    x = a.astype(np.float64) - a.mean()
    y = b.astype(np.float64) - b.mean()
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    return float(np.clip(x @ y / denominator, -1, 1)) if denominator > 1e-8 else None
