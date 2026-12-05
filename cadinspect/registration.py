"""CAD-to-photo transformations and quality assessment in native pixels."""

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from numpy.typing import NDArray

from .components import BinaryMask, Box, Pixels, Point
from .config import read_json, require_fields

type Matrix = NDArray[np.float64]
type XY = tuple[float, float]


class Model(StrEnum):
    IDENTITY = "identity"
    SIMILARITY = "similarity"
    AFFINE = "affine"
    HOMOGRAPHY = "homography"


class RegistrationState(StrEnum):
    ACCEPTED = "ACCEPTED"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    FAILED = "FAILED"


class FailureReason(StrEnum):
    DIAGNOSTIC_ONLY = "diagnostic_only"
    INVALID_CORRESPONDENCES = "invalid_correspondences"
    INSUFFICIENT_MATCHES = "insufficient_matches"
    DEGENERATE_POINTS = "degenerate_points"
    ESTIMATION_FAILED = "estimation_failed"
    INVALID_TRANSFORM = "invalid_transform"
    TOO_FEW_INLIERS = "too_few_inliers"
    LOW_INLIER_RATIO = "low_inlier_ratio"
    LARGE_RESIDUAL = "large_inlier_residual"
    LOW_SPATIAL_COVERAGE = "low_spatial_coverage"
    LOW_VALID_COVERAGE = "low_valid_coverage"
    LARGE_HELD_OUT_ERROR = "large_held_out_error"


MODEL_ORDER = (Model.SIMILARITY, Model.AFFINE, Model.HOMOGRAPHY)
MIN_POINTS = {Model.IDENTITY: 0, Model.SIMILARITY: 2, Model.AFFINE: 3, Model.HOMOGRAPHY: 4}


@dataclass(frozen=True)
class QualityGates:
    min_inliers: int = 10
    min_inlier_ratio: float = 0.50
    max_inlier_rmse_px: float = 8.0
    min_spatial_coverage: float = 0.10
    min_valid_coverage: float = 0.85
    max_held_out_rmse_px: float = 25.0

    def __post_init__(self) -> None:
        ratios = (self.min_inlier_ratio, self.min_spatial_coverage, self.min_valid_coverage)
        errors = (self.max_inlier_rmse_px, self.max_held_out_rmse_px)
        if (type(self.min_inliers) is not int or self.min_inliers < 1
                or not all(0 <= value <= 1 for value in ratios)
                or not all(np.isfinite(value) and value > 0 for value in errors)):
            raise ValueError("Invalid quality gates")


@dataclass(frozen=True)
class RegistrationConfig:
    ransac_threshold_px: float = 8.0
    feature_max_side: int = 1600
    feature_count: int = 3500
    ratio: float = 0.75
    mutual: bool = True
    min_alpha: int = 255
    gates: QualityGates = field(default_factory=QualityGates)

    def __post_init__(self) -> None:
        if (not np.isfinite(self.ransac_threshold_px) or self.ransac_threshold_px <= 0
                or self.feature_max_side < 32 or self.feature_count < 1
                or not 0 < self.ratio < 1 or not 1 <= self.min_alpha <= 255):
            raise ValueError("Invalid registration configuration")


@dataclass(frozen=True)
class Correspondence:
    cad: XY
    real: XY
    label: str = ""


@dataclass(frozen=True)
class LandmarkSet:
    fit: tuple[Correspondence, ...]
    held_out: tuple[Correspondence, ...] = ()


@dataclass(frozen=True)
class MatchData:
    points: tuple[Correspondence, ...] = ()
    cad_keypoints: int | None = None
    real_keypoints: int | None = None
    candidate_matches: int | None = None
    feature_seconds: float = 0.0
    matching_seconds: float = 0.0


@dataclass(frozen=True)
class ErrorStats:
    count: int
    mean_px: float
    median_px: float
    rmse_px: float


@dataclass
class QualityMetrics:
    cad_keypoints: int | None = None
    real_keypoints: int | None = None
    candidate_matches: int | None = None
    accepted_matches: int = 0
    inliers: int = 0
    inlier_ratio: float | None = None
    inlier_error: ErrorStats | None = None
    held_out_error: ErrorStats | None = None
    cad_spatial_coverage: float | None = None
    real_spatial_coverage: float | None = None
    valid_projected_image_coverage: float | None = None
    valid_projected_foreground_coverage: float | None = None
    normalized_condition: float | None = None
    plausible: bool | None = None


@dataclass(frozen=True)
class RegistrationResult:
    method: str
    model: Model
    state: RegistrationState
    matrix: Matrix | None
    cad_size: Point
    real_size: Point
    metrics: QualityMetrics
    reasons: tuple[FailureReason, ...] = ()
    detail: str = ""
    matches: tuple[Correspondence, ...] = ()
    held_out: tuple[Correspondence, ...] = ()
    inlier_indices: tuple[int, ...] = ()
    estimation_seconds: float = 0.0
    assessment_seconds: float = 0.0


def load_landmarks(path: Path) -> LandmarkSet:
    document = read_json(path)
    require_fields(document, ("fit",), ("held_out",))

    def parse(rows) -> tuple[Correspondence, ...]:
        if not isinstance(rows, list):
            raise ValueError(f"{path}: landmark group must be an array")
        pairs = []
        for row in rows:
            require_fields(row, ("cad", "real"), ("label",))
            coordinates = row["cad"], row["real"]
            if not all(isinstance(point, list) and len(point) == 2
                       and all(type(value) in (int, float) and np.isfinite(value) for value in point)
                       for point in coordinates):
                raise ValueError(f"{path}: each point must contain two finite coordinates")
            label = row.get("label", "")
            if not isinstance(label, str):
                raise ValueError(f"{path}: landmark label must be a string")
            pairs.append(Correspondence(tuple(coordinates[0]), tuple(coordinates[1]), label))
        return tuple(pairs)

    return LandmarkSet(parse(document["fit"]), parse(document.get("held_out", [])))


def transform_points(points: NDArray, matrix: Matrix) -> Matrix:
    points = np.asarray(points, dtype=np.float64)
    homogeneous = points @ matrix[:, :2].T + matrix[:, 2]
    denominator = homogeneous[:, 2:]
    if np.any(np.abs(denominator) <= 1e-12) or not np.isfinite(homogeneous).all():
        raise ValueError("Point maps to a projective horizon or nonfinite coordinates")
    return homogeneous[:, :2] / denominator


def _corners(size: Point) -> Matrix:
    w, h = size
    return np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5],
                     [-0.5, h - 0.5]], dtype=np.float64)


def validate_transform(matrix: Matrix, cad_size: Point, real_size: Point) -> tuple[Matrix, float]:
    """Validate conditioning and reject folds, reflections and extreme local scales."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or min(*cad_size, *real_size) < 1:
        raise ValueError("Expected a finite 3x3 matrix and positive image dimensions")
    magnitude = np.abs(matrix).max()
    if not magnitude:
        raise ValueError("Singular transformation")
    if abs(matrix[2, 2] / magnitude) <= 1e-12:
        raise ValueError("Projective horizon at the CAD origin")
    matrix = matrix / matrix[2, 2]
    source_scale = np.diag([*cad_size, 1.0])
    target_scale = np.diag([1 / real_size[0], 1 / real_size[1], 1.0])
    normalized = target_scale @ matrix @ source_scale
    condition = float(np.linalg.cond(normalized))
    if not np.isfinite(condition) or condition > 1e4:
        raise ValueError("Singular or ill-conditioned transformation")
    points = _corners(cad_size) / cad_size
    points = np.vstack((points, points.mean(axis=0)))
    denominators = points @ normalized[2, :2] + normalized[2, 2]
    if denominators.min() <= 1e-6:
        raise ValueError("Transformation crosses or approaches a projective horizon")
    projected = transform_points(points, normalized)
    jacobians = (normalized[:2, :2] - projected[:, :, None] * normalized[2, :2]) / denominators[:, None, None]
    scales = np.linalg.svd(jacobians, compute_uv=False)
    if (np.any(np.linalg.det(jacobians) <= 0) or scales.min() < 0.15
            or scales.max() > 6 or np.max(scales[:, 0] / scales[:, 1]) > 6):
        raise ValueError("Transformation reflects, collapses or excessively distorts the CAD image")
    matrix.setflags(write=False)
    return matrix, condition


def reprojection_errors(cad: Matrix, real: Matrix, matrix: Matrix) -> ErrorStats | None:
    if not len(cad):
        return None
    errors = np.linalg.norm(transform_points(cad, matrix) - real, axis=1)
    return ErrorStats(len(errors), float(errors.mean()), float(np.median(errors)),
                      float(np.sqrt(np.mean(errors ** 2))))


def resize_coordinates(source: Point, processed: Point) -> Matrix:
    """Map native pixel centers into the actual resized array, including half-pixel offsets."""
    sx, sy = np.divide(processed, source)
    return np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])


def _arrays(points: tuple[Correspondence, ...]) -> tuple[Matrix, Matrix]:
    return (np.array([point.cad for point in points], dtype=np.float64).reshape((-1, 2)),
            np.array([point.real for point in points], dtype=np.float64).reshape((-1, 2)))


def _valid_points(points: Matrix, size: Point) -> bool:
    return (np.isfinite(points).all() and bool(np.all((points >= 0) & (points < size)))
            and len(points) == len(np.unique(points, axis=0)))


def _hull_area(points: Matrix) -> float:
    if len(points) < 3:
        return 0.0
    return float(cv2.contourArea(cv2.convexHull(points.astype(np.float32))))


def _fit(cad: Matrix, real: Matrix, model: Model, threshold: float) -> tuple[Matrix | None, NDArray | None]:
    cv2.setRNGSeed(0)
    if model is Model.HOMOGRAPHY:
        return cv2.findHomography(cad, real, cv2.RANSAC, threshold, maxIters=5000, confidence=0.995)
    estimator = cv2.estimateAffinePartial2D if model is Model.SIMILARITY else cv2.estimateAffine2D
    matrix, inliers = estimator(cad, real, method=cv2.RANSAC, ransacReprojThreshold=threshold,
                                maxIters=5000, confidence=0.995, refineIters=10)
    return (None if matrix is None else np.vstack((matrix, [0, 0, 1]))), inliers


def _support_box(size: Point, foreground: BinaryMask | None) -> Box:
    if foreground is not None:
        x, y, w, h = cv2.boundingRect(foreground.astype(np.uint8))
        if w and h:
            return x, y, x + w, y + h
    return 0, 0, *size


def _valid_coverage(matrix: Matrix, box: Box, real_size: Point,
                    valid_real: BinaryMask | None, foreground: BinaryMask | None = None) -> float:
    x0, y0, x1, y1 = box
    columns = np.linspace(x0, x1 - 1, min(128, x1 - x0), dtype=int)
    rows = np.linspace(y0, y1 - 1, min(128, y1 - y0), dtype=int)
    x, y = np.meshgrid(columns, rows)
    points = np.column_stack((x.ravel(), y.ravel()))
    if foreground is not None:
        points = points[foreground[points[:, 1], points[:, 0]]]
    if not len(points):
        return 0.0
    projected = np.floor(transform_points(points, matrix) + 0.5)
    valid = ((projected >= 0) & (projected < real_size)).all(axis=1)
    if valid_real is not None:
        xy = projected[valid].astype(int)
        valid[valid] = valid_real[xy[:, 1], xy[:, 0]]
    return float(valid.mean())


def estimate_registration(
    matches: MatchData, cad_size: Point, real_size: Point, model: Model, config: RegistrationConfig,
    *, method: str = "manual", held_out: tuple[Correspondence, ...] = (),
    foreground: BinaryMask | None = None, valid_real: BinaryMask | None = None,
) -> RegistrationResult:
    metrics = QualityMetrics(matches.cad_keypoints, matches.real_keypoints, matches.candidate_matches,
                             len(matches.points))
    cad, real = _arrays(matches.points)
    hold_cad, hold_real = _arrays(held_out)
    inliers = np.zeros(len(cad), dtype=bool)
    estimation = 0.0
    assessment_start = perf_counter()

    def result(state: RegistrationState, reasons: tuple[FailureReason, ...],
               detail: str = "", matrix: Matrix | None = None) -> RegistrationResult:
        return RegistrationResult(method, model, state, matrix, cad_size, real_size, metrics,
                                  reasons, detail, matches.points, held_out,
                                  tuple(map(int, np.flatnonzero(inliers))), estimation,
                                  perf_counter() - assessment_start - estimation)

    if (foreground is not None and foreground.shape != cad_size[::-1]
            or valid_real is not None and valid_real.shape != real_size[::-1]):
        raise ValueError("Registration support masks must match their image dimensions")
    if (not _valid_points(np.vstack((cad, hold_cad)), cad_size)
            or not _valid_points(np.vstack((real, hold_real)), real_size)):
        return result(RegistrationState.FAILED, (FailureReason.INVALID_CORRESPONDENCES,),
                      "Fit and held-out points must be finite, unique and within image bounds.")
    if len(cad) < MIN_POINTS[model]:
        return result(RegistrationState.FAILED, (FailureReason.INSUFFICIENT_MATCHES,),
                      f"{model.value} requires at least {MIN_POINTS[model]} matches.")
    if model in (Model.AFFINE, Model.HOMOGRAPHY) and min(_hull_area(cad), _hull_area(real)) < 1:
        return result(RegistrationState.FAILED, (FailureReason.DEGENERATE_POINTS,),
                      "Correspondences are collinear or spatially collapsed.")
    if model is Model.IDENTITY:
        estimate = np.eye(3)
    else:
        start = perf_counter()
        try:
            estimate, flags = _fit(cad, real, model, config.ransac_threshold_px)
        except cv2.error:
            estimate, flags = None, None
        estimation = perf_counter() - start
        if estimate is None or flags is None:
            return result(RegistrationState.FAILED, (FailureReason.ESTIMATION_FAILED,),
                          "OpenCV could not estimate the requested model.")
        inliers = flags.ravel().astype(bool)

    metrics.inliers = int(inliers.sum())
    metrics.inlier_ratio = float(inliers.mean()) if len(cad) and model is not Model.IDENTITY else None
    try:
        matrix, metrics.normalized_condition = validate_transform(estimate, cad_size, real_size)
    except (ValueError, np.linalg.LinAlgError) as error:
        metrics.plausible = False
        return result(RegistrationState.FAILED, (FailureReason.INVALID_TRANSFORM,), str(error))
    metrics.plausible = True
    metrics.inlier_error = reprojection_errors(cad[inliers], real[inliers], matrix)
    metrics.held_out_error = reprojection_errors(hold_cad, hold_real, matrix)
    full_box = 0, 0, *cad_size
    bounds = _support_box(cad_size, foreground)
    metrics.valid_projected_image_coverage = _valid_coverage(matrix, full_box, real_size, valid_real)
    if foreground is not None:
        metrics.valid_projected_foreground_coverage = _valid_coverage(
            matrix, bounds, real_size, valid_real, foreground)
    valid_fraction = (metrics.valid_projected_foreground_coverage if foreground is not None
                      else metrics.valid_projected_image_coverage)
    if model is Model.IDENTITY:
        return result(RegistrationState.LOW_CONFIDENCE, (FailureReason.DIAGNOSTIC_ONLY,),
                      "Identity is a visual baseline only.", matrix)

    x0, y0, x1, y1 = bounds
    support = np.array([[x0, y0], [x1 - 1, y0], [x1 - 1, y1 - 1], [x0, y1 - 1]])
    metrics.cad_spatial_coverage = min(1.0, _hull_area(cad[inliers]) / ((x1 - x0) * (y1 - y0)))
    projected_support = _hull_area(transform_points(support, matrix))
    metrics.real_spatial_coverage = min(1.0, _hull_area(real[inliers]) / max(1, projected_support))
    gates = config.gates
    failures = []
    if metrics.inliers < max(gates.min_inliers, MIN_POINTS[model]):
        failures.append(FailureReason.TOO_FEW_INLIERS)
    if metrics.inlier_ratio < gates.min_inlier_ratio:
        failures.append(FailureReason.LOW_INLIER_RATIO)
    if metrics.inlier_error is not None and metrics.inlier_error.rmse_px > gates.max_inlier_rmse_px:
        failures.append(FailureReason.LARGE_RESIDUAL)
    if min(metrics.cad_spatial_coverage, metrics.real_spatial_coverage) < gates.min_spatial_coverage:
        failures.append(FailureReason.LOW_SPATIAL_COVERAGE)
    if valid_fraction < gates.min_valid_coverage:
        failures.append(FailureReason.LOW_VALID_COVERAGE)
    if metrics.held_out_error and metrics.held_out_error.rmse_px > gates.max_held_out_rmse_px:
        failures.append(FailureReason.LARGE_HELD_OUT_ERROR)
    state = RegistrationState.LOW_CONFIDENCE if failures else RegistrationState.ACCEPTED
    return result(state, tuple(failures), matrix=matrix)


def alpha_valid(image: Pixels, minimum: int = 255) -> BinaryMask | None:
    return image[:, :, 3] >= minimum if image.shape[2] == 4 else None


def _feature_inputs(image: Pixels, max_side: int, minimum_alpha: int,
                    foreground: BinaryMask | None, roi: Box | None) -> tuple[Pixels, Pixels | None, Matrix]:
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(width, height))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    # Convert the RGB(A) source before reducing its size. Clear invalid pixels before interpolation.
    gray = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY if image.shape[2] == 4 else cv2.COLOR_RGB2GRAY)
    valid = alpha_valid(image, minimum_alpha)
    mask = None
    if valid is not None and not valid.all():
        gray[~valid] = 0
        valid_small = cv2.resize(valid.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA)
        mask = cv2.erode((valid_small == 255).astype(np.uint8) * 255,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33)))
    if size != (width, height):
        gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    if foreground is not None:
        structure = cv2.resize(foreground.astype(np.uint8) * 255, size, interpolation=cv2.INTER_AREA)
        structure = cv2.dilate(structure, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        mask = structure if mask is None else cv2.bitwise_and(structure, mask)
    if roi is not None:
        x0, y0, x1, y1 = roi
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("Real feature ROI must lie within the real image")
        window = np.zeros((size[1], size[0]), dtype=np.uint8)
        window[y0 * size[1] // height:(y1 * size[1] + height - 1) // height,
               x0 * size[0] // width:(x1 * size[0] + width - 1) // width] = 255
        mask = window if mask is None else cv2.bitwise_and(window, mask)
    return gray, mask, resize_coordinates((width, height), size)


def feature_matches(
    cad: Pixels, real: Pixels, method: str, config: RegistrationConfig,
    *, foreground: BinaryMask | None = None, real_roi: Box | None = None,
) -> MatchData:
    start = perf_counter()
    if method == "sift":
        detector, norm = cv2.SIFT_create(nfeatures=config.feature_count), cv2.NORM_L2
    elif method == "orb":
        detector, norm = cv2.ORB_create(nfeatures=config.feature_count), cv2.NORM_HAMMING
    else:
        raise ValueError(f"Unknown feature method: {method!r}")

    cad_gray, cad_mask, cad_scale = _feature_inputs(
        cad, config.feature_max_side, config.min_alpha, foreground, None)
    real_gray, real_mask, real_scale = _feature_inputs(
        real, config.feature_max_side, config.min_alpha, None, real_roi)
    cad_keys, cad_desc = detector.detectAndCompute(cad_gray, cad_mask)
    real_keys, real_desc = detector.detectAndCompute(real_gray, real_mask)
    extracted = perf_counter() - start
    if cad_desc is None or real_desc is None or len(real_desc) < 2:
        return MatchData((), len(cad_keys), len(real_keys), 0, extracted)

    start = perf_counter()
    matcher = cv2.BFMatcher(norm)
    candidates = [pair for pair in matcher.knnMatch(cad_desc, real_desc, k=2) if len(pair) == 2]
    good = [a for a, b in candidates if a.distance < config.ratio * b.distance]
    if config.mutual and len(cad_desc) >= 2:
        reverse = {pair[0].queryIdx: pair[0].trainIdx
                   for pair in matcher.knnMatch(real_desc, cad_desc, k=2)
                   if len(pair) == 2 and pair[0].distance < config.ratio * pair[1].distance}
        good = [match for match in good if reverse.get(match.trainIdx) == match.queryIdx]
    elif config.mutual:
        good = []

    # SIFT can emit several orientations at the same coordinates.
    cad_xy = transform_points(np.asarray([key.pt for key in cad_keys]), np.linalg.inv(cad_scale))
    real_xy = transform_points(np.asarray([key.pt for key in real_keys]), np.linalg.inv(real_scale))
    seen_cad, seen_real = set(), set()
    pairs = []
    for match in sorted(good, key=lambda row: (row.distance, row.queryIdx, row.trainIdx)):
        a, b = tuple(cad_xy[match.queryIdx]), tuple(real_xy[match.trainIdx])
        if a not in seen_cad and b not in seen_real:
            seen_cad.add(a)
            seen_real.add(b)
            pairs.append(Correspondence(a, b))
    return MatchData(tuple(pairs), len(cad_keys), len(real_keys), len(candidates),
                     extracted, perf_counter() - start)


def select_registration(results: list[RegistrationResult]) -> RegistrationResult | None:
    accepted = [item for item in results if item.state is RegistrationState.ACCEPTED]
    if not accepted:
        return None
    return min(accepted, key=lambda item: (
        MODEL_ORDER.index(item.model),
        item.metrics.held_out_error is None,
        item.metrics.held_out_error.rmse_px if item.metrics.held_out_error else 0,
        -min(item.metrics.cad_spatial_coverage or 0, item.metrics.real_spatial_coverage or 0),
        -(item.metrics.inlier_ratio or 0),
    ))
