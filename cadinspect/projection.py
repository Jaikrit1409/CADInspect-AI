"""Project exact CAD stencils into real-image coordinates with nearest sampling."""

from dataclasses import dataclass
from enum import StrEnum
import math

import numpy as np

from .components import BinaryMask, Box, Centroid, ComponentReference, Point, mask_bbox, mask_centroid
from .registration import Matrix, Model, RegistrationResult, RegistrationState, transform_points, validate_transform


class ProjectionVisibility(StrEnum):
    NO_CAD_PIXELS = "NO_CAD_PIXELS"
    OUT_OF_FRAME = "OUT_OF_FRAME"
    RASTER_EMPTY = "RASTER_EMPTY"
    NO_VALID_ALPHA = "NO_VALID_ALPHA"
    PARTIALLY_VISIBLE = "PARTIALLY_VISIBLE"
    IN_FRAME = "IN_FRAME"


@dataclass(frozen=True)
class ProjectedComponent:
    reference_stencil: int
    name: str
    real_size_wh: Point
    visibility: ProjectionVisibility
    origin_xy: Point | None = None
    mask_crop: BinaryMask | None = None
    area_px: int = 0
    bbox_xyxy_exclusive: Box | None = None
    centroid_xy: Centroid | None = None
    clipped_px: int = 0
    invalid_alpha_px: int = 0

    @property
    def valid_area_px(self) -> int:
        return self.area_px - self.invalid_alpha_px

    def reconstruct_mask(self) -> BinaryMask:
        width, height = self.real_size_wh
        full = np.zeros((height, width), dtype=bool)
        if self.mask_crop is not None and self.origin_xy is not None:
            x, y = self.origin_xy
            h, w = self.mask_crop.shape
            full[y:y + h, x:x + w] = self.mask_crop
        return full


def _warp(source: BinaryMask, inverse: Matrix, origin: Point, window: Box) -> BinaryMask:
    """Sample a window in native coordinates with consistent absolute-grid rounding."""
    left, top, right, bottom = window
    output = np.zeros((bottom - top, right - left), dtype=bool)
    for y in range(top, bottom, 256):
        for x in range(left, right, 1024):
            y_end, x_end = min(bottom, y + 256), min(right, x + 1024)
            rows, cols = np.ogrid[y:y_end, x:x_end]
            denominator = inverse[2, 0] * cols + inverse[2, 1] * rows + inverse[2, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                cad_x = np.rint((inverse[0, 0] * cols + inverse[0, 1] * rows + inverse[0, 2])
                                / denominator) - origin[0]
                cad_y = np.rint((inverse[1, 0] * cols + inverse[1, 1] * rows + inverse[1, 2])
                                / denominator) - origin[1]
            good = ((cad_x >= 0) & (cad_x < source.shape[1])
                    & (cad_y >= 0) & (cad_y < source.shape[0]))
            tile = output[y - top:y_end - top, x - left:x_end - left]
            tile[good] = source[cad_y[good].astype(np.intp), cad_x[good].astype(np.intp)]
    return output


def _count_clipped(source: BinaryMask, inverse: Matrix, origin: Point,
                   outer: Box, real_size: Point) -> int:
    x0, y0, x1, y1 = outer
    width, height = real_size
    middle_y0, middle_y1 = max(y0, 0), min(y1, height)
    strips = ((x0, y0, x1, min(y1, 0)), (x0, max(y0, height), x1, y1),
              (x0, middle_y0, min(x1, 0), middle_y1),
              (max(x0, width), middle_y0, x1, middle_y1))
    count = 0
    for left, top, right, bottom in strips:
        for y in range(top, bottom, 512):
            for x in range(left, right, 1024):
                count += int(np.count_nonzero(_warp(
                    source, inverse, origin, (x, y, min(right, x + 1024), min(bottom, y + 512)))))
    return count


def project_component(
    reference: ComponentReference, registration: RegistrationResult,
    valid_real: BinaryMask | None = None, *, allow_identity: bool = False,
) -> ProjectedComponent:
    """Project a validated fit. Identity requires explicit independent approval by the caller."""
    if (registration.state is not RegistrationState.ACCEPTED or registration.matrix is None
            or (registration.model is Model.IDENTITY and not allow_identity)):
        raise ValueError("Mask projection requires an accepted, non-diagnostic registration")
    if reference.image_size_wh != registration.cad_size:
        raise ValueError("Reference image dimensions disagree with the registration")
    width, height = registration.real_size
    if valid_real is not None and (valid_real.shape != (height, width) or valid_real.dtype != np.bool_):
        raise ValueError("Real alpha support must be a boolean mask at real-image dimensions")
    matrix, _ = validate_transform(registration.matrix, registration.cad_size, registration.real_size)
    part = reference.definition
    args = part.stencil_value, part.name, registration.real_size
    if reference.mask_crop is None:
        return ProjectedComponent(*args, ProjectionVisibility.NO_CAD_PIXELS)

    # A nearest-neighbor foreground pixel occupies a half-pixel cell around its center.
    x0, y0, x1, y1 = reference.bbox_xyxy_exclusive
    corners = np.array([[x0 - .5, y0 - .5], [x1 - .5, y0 - .5],
                        [x1 - .5, y1 - .5], [x0 - .5, y1 - .5]])
    mapped = transform_points(corners, matrix)
    left, top = (math.floor(value) for value in mapped.min(axis=0))
    right, bottom = (math.ceil(value) + 1 for value in mapped.max(axis=0))
    x, y = max(0, left), max(0, top)
    x_end, y_end = min(width, right), min(height, bottom)

    # Round on the original CAD pixel lattice before subtracting the crop origin.
    source = reference.mask_crop
    origin = reference.crop_origin_xy
    inverse = np.linalg.inv(matrix)
    clipped = _count_clipped(source, inverse, origin, (left, top, right, bottom), (width, height))
    empty_state = ProjectionVisibility.OUT_OF_FRAME if clipped else ProjectionVisibility.RASTER_EMPTY
    if x >= x_end or y >= y_end:
        return ProjectedComponent(*args, empty_state, clipped_px=clipped)
    mask = _warp(source, inverse, origin, (x, y, x_end, y_end))
    box = mask_bbox(mask, (x, y))
    if box is None:
        return ProjectedComponent(*args, empty_state, clipped_px=clipped)
    x0, y0, x1, y1 = box
    mask = mask[y0 - y:y1 - y, x0 - x:x1 - x].copy()
    area = int(np.count_nonzero(mask))
    invalid = (int(np.count_nonzero(mask & ~valid_real[y0:y1, x0:x1]))
               if valid_real is not None else 0)
    if invalid == area:
        visibility = ProjectionVisibility.NO_VALID_ALPHA
    elif invalid or clipped:
        visibility = ProjectionVisibility.PARTIALLY_VISIBLE
    else:
        visibility = ProjectionVisibility.IN_FRAME
    return ProjectedComponent(*args, visibility, (x0, y0), mask, area, box,
                              mask_centroid(mask, (x0, y0)), clipped, invalid)
