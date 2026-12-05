"""Extract lossless CAD references in native pixel coordinates."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import math

import cv2
import numpy as np
from numpy.typing import NDArray

from .schemas import ComponentDefinition, InspectionStatus

type Point = tuple[int, int]
type Box = tuple[int, int, int, int]
type Centroid = tuple[float, float]
type Pixels = NDArray[np.uint8]
type BinaryMask = NDArray[np.bool_]

CONNECTIVITY = 8


@dataclass(frozen=True)
class CropPadding:
    pixels: int = 8
    fraction: float = 0.0

    def __post_init__(self) -> None:
        if type(self.pixels) is not int or self.pixels < 0:
            raise ValueError("Padding pixels must be a nonnegative integer")
        if not math.isfinite(self.fraction) or self.fraction < 0:
            raise ValueError("Padding fraction must be finite and nonnegative")

    def bounds(self, box: Box, image_size: Point) -> Box:
        """Pad each axis by pixels plus its own rounded-up proportional allowance."""
        x0, y0, x1, y1 = box
        width, height = image_size
        pad_x = self.pixels + math.ceil(min(self.fraction, width) * (x1 - x0))
        pad_y = self.pixels + math.ceil(min(self.fraction, height) * (y1 - y0))
        return max(0, x0 - pad_x), max(0, y0 - pad_y), min(width, x1 + pad_x), min(height, y1 + pad_y)


@dataclass(frozen=True)
class Region:
    area_px: int
    bbox_xyxy_exclusive: Box
    centroid_xy: Centroid


@dataclass(frozen=True)
class ComponentReference:
    assembly_id: str
    definition: ComponentDefinition
    image_size_wh: Point
    area_px: int
    bbox_xyxy_exclusive: Box | None
    centroid_xy: Centroid | None
    regions: tuple[Region, ...]
    crop_origin_xy: Point | None
    mask_crop: BinaryMask | None
    cad_crop: Pixels | None
    inspection_status: InspectionStatus
    warnings: tuple[str, ...]

    @property
    def region_count(self) -> int:
        return len(self.regions)

    def reconstruct_mask(self) -> BinaryMask:
        width, height = self.image_size_wh
        full = np.zeros((height, width), dtype=bool)
        if self.mask_crop is not None and self.crop_origin_xy is not None:
            x, y = self.crop_origin_xy
            h, w = self.mask_crop.shape
            full[y:y + h, x:x + w] = self.mask_crop
        return full

    def component_pixels(self) -> Pixels | None:
        """Copy CAD values on the mask and return zeros outside it, including alpha."""
        if self.cad_crop is None or self.mask_crop is None:
            return None
        return np.where(self.mask_crop[:, :, None], self.cad_crop, np.uint8(0))


def crop_to_image(point: Point, origin: Point) -> Point:
    return point[0] + origin[0], point[1] + origin[1]


def image_to_crop(point: Point, origin: Point) -> Point:
    return point[0] - origin[0], point[1] - origin[1]


def mask_area(mask: BinaryMask) -> int:
    return int(np.count_nonzero(mask))


def mask_bbox(mask: BinaryMask, origin: Point = (0, 0)) -> Box | None:
    if not mask.size:
        return None
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8, copy=False))
    if not w:
        return None
    x, y = crop_to_image((x, y), origin)
    return x, y, x + w, y + h


def mask_centroid(mask: BinaryMask, origin: Point = (0, 0)) -> Centroid | None:
    if not mask.size:
        return None
    moments = cv2.moments(mask.astype(np.uint8, copy=False), binaryImage=True)
    area = moments["m00"]
    if not area:
        return None
    return moments["m10"] / area + origin[0], moments["m01"] / area + origin[1]


def connected_regions(mask: BinaryMask, origin: Point = (0, 0)) -> tuple[Region, ...]:
    """Report 8-connected foreground islands in deterministic spatial order."""
    if not mask.size:
        return ()
    _, _, stats, centers = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8, copy=False), connectivity=CONNECTIVITY,
    )
    regions = []
    for (x, y, w, h, area), (cx, cy) in zip(stats[1:], centers[1:], strict=True):
        x, y = crop_to_image((int(x), int(y)), origin)
        regions.append(Region(int(area), (x, y, x + int(w), y + int(h)),
                              (float(cx) + origin[0], float(cy) + origin[1])))
    return tuple(sorted(regions, key=lambda region: (
        region.bbox_xyxy_exclusive[1], region.bbox_xyxy_exclusive[0],
        region.bbox_xyxy_exclusive, region.centroid_xy,
    )))


def component_contours(mask: BinaryMask, origin: Point = (0, 0)) -> tuple[NDArray[np.int32], ...]:
    """Return foreground and hole contours in image coordinates for visualization."""
    if not mask.size:
        return ()
    contours, _ = cv2.findContours(
        mask.astype(np.uint8, copy=False), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE, offset=origin,
    )
    return tuple(contours)


def _check_rgb(mask_rgb: Pixels) -> None:
    if mask_rgb.ndim != 3 or mask_rgb.shape[2] != 3 or mask_rgb.dtype != np.uint8:
        raise ValueError("Stencil mask must be an HWC uint8 RGB array")


def stencil_region(mask_rgb: Pixels, stencil: int) -> BinaryMask:
    """Match all three RGB bytes; pixels of other colors are excluded."""
    _check_rgb(mask_rgb)
    if type(stencil) is not int or not 1 <= stencil <= 255:
        raise ValueError("Stencil value must be an integer in 1?255")
    return cv2.inRange(mask_rgb, (stencil, 0, 0), (stencil, 0, 0)) != 0


def extract_components(
    assembly_id: str, cad: Pixels, mask_rgb: Pixels,
    definitions: Iterable[ComponentDefinition], padding: CropPadding = CropPadding(),
) -> Iterator[ComponentReference]:
    """Yield one reference at a time without retaining full-resolution binary masks."""
    _check_rgb(mask_rgb)
    if (cad.ndim != 3 or cad.shape[2] not in (3, 4) or cad.dtype != np.uint8
            or min(cad.shape[:2]) == 0):
        raise ValueError("CAD image must be a nonempty HWC uint8 RGB or RGBA array")
    if cad.shape[:2] != mask_rgb.shape[:2]:
        raise ValueError("CAD/mask dimension mismatch")
    if np.any(mask_rgb[:, :, 1:]):
        raise ValueError("Stencil mask must encode pixels as (StencilValue, 0, 0)")
    definitions = tuple(definitions)
    stencils = {part.stencil_value for part in definitions}
    if len(stencils) != len(definitions) or len({part.name for part in definitions}) != len(definitions):
        raise ValueError("Duplicate stencil IDs or component names")
    observed = set(map(int, np.unique(mask_rgb[:, :, 0])))
    unmapped = sorted(observed - stencils - {0})
    if unmapped:
        raise ValueError(f"Unmapped non-background stencil IDs: {unmapped}")
    height, width = mask_rgb.shape[:2]
    image_size = width, height

    for part in definitions:
        if part.stencil_value not in observed:
            yield ComponentReference(
                assembly_id, part, image_size, 0, None, None, (), None, None, None,
                InspectionStatus.NOT_ASSESSABLE, ("Stencil has no visible CAD pixels.",),
            )
            continue

        value = part.stencil_value
        matched = cv2.inRange(mask_rgb, (value, 0, 0), (value, 0, 0))
        x, y, w, h = cv2.boundingRect(matched)
        box = x, y, x + w, y + h
        x0, y0, x1, y1 = padding.bounds(box, image_size)
        origin = x0, y0
        crop_mask = matched[y0:y1, x0:x1] != 0
        del matched
        area = mask_area(crop_mask)
        centroid = mask_centroid(crop_mask, origin)
        regions = connected_regions(crop_mask, origin)
        warnings = []
        if area < 100:
            warnings.append("CAD stencil covers fewer than 100 native pixels.")
        if len(regions) > 1:
            warnings.append("CAD stencil has disconnected regions.")
        crop_cad = cad[y0:y1, x0:x1].copy()
        yield ComponentReference(
            assembly_id, part, image_size, area, box, centroid, regions, origin, crop_mask,
            crop_cad, InspectionStatus.UNCERTAIN, tuple(warnings),
        )
