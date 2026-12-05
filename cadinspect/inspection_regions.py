"""Native-coordinate search regions and held-out approximate alignment selection."""

from dataclasses import dataclass, replace
import math

import cv2
import numpy as np

from .components import BinaryMask, Box, Pixels, Point, image_to_crop, crop_to_image
from .projection import ProjectedComponent
from .registration import Matrix, Model, RegistrationResult, RegistrationState, XY, transform_points


@dataclass(frozen=True)
class AlignmentConfig:
    min_holdouts: int = 3
    min_holdout_hull_fraction: float = 0.005
    sparse_hull_fraction: float = 0.15
    max_held_out_rmse_px: float = 25
    min_valid_coverage: float = 0.85
    complexity_tie_px: float = 1

    def __post_init__(self):
        if (self.min_holdouts < 3 or not 0 < self.min_holdout_hull_fraction <= self.sparse_hull_fraction <= 1
                or not 0 < self.min_valid_coverage <= 1
                or not math.isfinite(self.max_held_out_rmse_px) or self.max_held_out_rmse_px <= 0
                or not math.isfinite(self.complexity_tie_px) or self.complexity_tie_px < 0):
            raise ValueError("Invalid inspection alignment configuration")


@dataclass(frozen=True)
class ApproximateAlignment:
    result: RegistrationResult | None
    held_out_rmse_px: float | None
    held_out_hull_fraction: float
    held_out_count: int
    sparse: bool
    reasons: tuple[str, ...]


def choose_approximate_alignment(
    attempts: list[RegistrationResult], support_area_px: int,
    config: AlignmentConfig = AlignmentConfig(),
) -> ApproximateAlignment:
    """Compare Step 4 candidates on independently reserved correspondences."""
    order = tuple(Model)
    candidates = []
    max_count = 0
    max_coverage = 0.0
    for attempt in attempts:
        points = np.asarray([row.cad for row in attempt.held_out], dtype=np.float32)
        max_count = max(max_count, len(points))
        if len(points) < config.min_holdouts:
            continue
        error = attempt.metrics.held_out_error
        fraction = min(1., float(cv2.contourArea(cv2.convexHull(points))) / max(support_area_px, 1))
        max_coverage = max(max_coverage, fraction)
        valid = attempt.metrics.valid_projected_foreground_coverage
        if valid is None:
            valid = attempt.metrics.valid_projected_image_coverage
        if (attempt.matrix is None or not attempt.metrics.plausible or error is None
                or error.rmse_px > config.max_held_out_rmse_px
                or fraction < config.min_holdout_hull_fraction
                or valid is None or valid < config.min_valid_coverage):
            continue
        if attempt.model is not Model.IDENTITY and attempt.state is not RegistrationState.ACCEPTED:
            continue
        candidates.append((attempt, error.rmse_px, fraction, len(points)))

    if not candidates:
        return ApproximateAlignment(None, None, max_coverage, max_count, True,
                                    ("No independently supported approximate alignment.",))
    best = min(row[1] for row in candidates)
    shortlist = [row for row in candidates if row[1] <= best + config.complexity_tie_px]
    attempt, error, fraction, count = min(shortlist, key=lambda row: (order.index(row[0].model), row[1]))
    sparse = fraction < config.sparse_hull_fraction
    reasons = ["Selected by held-out error with a simpler-model tie break."]
    if sparse:
        reasons.append("Held-out landmarks cover a small fraction of the assembly.")
    if attempt.model is Model.IDENTITY:
        reasons.append("Identity is independently supported for approximate positioning.")
    return ApproximateAlignment(attempt, error, fraction, count, sparse, tuple(reasons))


@dataclass(frozen=True)
class SearchConfig:
    base_padding_px: int = 6
    size_fraction: float = .08
    error_multiplier: float = 1.5
    max_shift_px: int = 32
    context_px: int = 8

    def __post_init__(self):
        if (min(self.base_padding_px, self.max_shift_px, self.context_px) < 0
                or any(not math.isfinite(value) or value < 0
                       for value in (self.size_fraction, self.error_multiplier))):
            raise ValueError("Invalid search configuration")


@dataclass(frozen=True)
class InspectionRegion:
    expected_bbox: Box
    search_bbox: Box
    crop_origin_xy: Point
    mask_origin_xy: Point
    expected_mask: BinaryMask
    valid_mask: BinaryMask
    real_crop: Pixels
    cad_aligned_crop: Pixels
    shift_radius_px: int
    padding_px: int
    valid_fraction: float
    held_out_rmse_px: float | None
    sparse_support: bool

    def local_to_real(self, point: Point) -> Point:
        return crop_to_image(point, self.crop_origin_xy)

    def real_to_local(self, point: Point) -> Point:
        return image_to_crop(point, self.crop_origin_xy)


    def cad_to_local(self, point: XY, cad_to_real: Matrix) -> XY:
        xy = transform_points(np.asarray([point]), cad_to_real)[0] - self.crop_origin_xy
        return float(xy[0]), float(xy[1])

    def local_to_cad(self, point: XY, cad_to_real: Matrix) -> XY:
        xy = transform_points(np.asarray([point]) + self.crop_origin_xy, np.linalg.inv(cad_to_real))[0]
        return float(xy[0]), float(xy[1])


def build_region(
    projected: ProjectedComponent, real: Pixels, aligned_cad: Pixels, valid: BinaryMask | None,
    alignment: ApproximateAlignment, config: SearchConfig = SearchConfig(),
) -> InspectionRegion | None:
    if projected.mask_crop is None:
        return None
    if (real.shape[:2] != aligned_cad.shape[:2] or real.shape[1::-1] != projected.real_size_wh
            or valid is not None and valid.shape != real.shape[:2]):
        raise ValueError("Inspection images and validity mask must share the projected pixel grid")
    height, width = real.shape[:2]
    x0, y0, x1, y1 = projected.bbox_xyxy_exclusive
    heuristic = config.base_padding_px + math.ceil(
        config.size_fraction * math.sqrt(projected.area_px)
        + config.error_multiplier * (alignment.held_out_rmse_px or 0))
    radius = min(config.max_shift_px, heuristic)
    padding = radius + config.context_px
    left, top, right, bottom = max(0, x0 - padding), max(0, y0 - padding), min(width, x1 + padding), min(height, y1 + padding)
    window = np.s_[top:bottom, left:right]
    crop_origin = left, top
    supported = valid[window] if valid is not None else np.ones((bottom-top, right-left), dtype=bool)
    return InspectionRegion(projected.bbox_xyxy_exclusive, (left, top, right, bottom), crop_origin,
                            image_to_crop(projected.origin_xy, crop_origin), projected.mask_crop,
                            supported, real[window], aligned_cad[window], radius, padding,
                            projected.valid_area_px / projected.area_px, alignment.held_out_rmse_px,
                            alignment.sparse)
