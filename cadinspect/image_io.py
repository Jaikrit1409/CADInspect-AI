"""Decode native RGB/RGBA pixels with Pillow's channel ordering."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .schemas import ImageMetadata


def load_image(path: Path) -> tuple[NDArray[np.uint8], ImageMetadata]:
    """Return native HWC pixels and metadata for an RGB or RGBA PNG/BMP."""
    try:
        with Image.open(path) as image:
            if image.format not in {"PNG", "BMP"}:
                raise ValueError(f"unsupported format {image.format}; expected PNG or BMP")
            if image.mode not in {"RGB", "RGBA"}:
                raise ValueError(f"unsupported mode {image.mode}; expected RGB or RGBA")
            pixels = np.asarray(image)
            if pixels.dtype != np.uint8:
                raise ValueError(f"unsupported pixel type {pixels.dtype}; expected uint8")
            alpha_range = None
            if image.mode == "RGBA":
                alpha = pixels[:, :, 3]
                alpha_range = int(alpha.min()), int(alpha.max())
            metadata = ImageMetadata(image.width, image.height, image.format,
                                     image.mode, str(pixels.dtype), alpha_range)
            return pixels, metadata
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        raise ValueError(f"{path}: {error}") from error


def load_mask(path: Path) -> tuple[NDArray[np.uint8], ImageMetadata]:
    """Return the original RGB pixels for a red-byte stencil mask."""
    pixels, metadata = load_image(path)
    if metadata.mode != "RGB":
        raise ValueError(f"{path}: mask must be RGB")
    if np.any(pixels[:, :, 1:]):
        raise ValueError(f"{path}: mask pixels must use (StencilValue, 0, 0)")
    return pixels, metadata
