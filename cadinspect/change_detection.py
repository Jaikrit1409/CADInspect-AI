"""Verify same-view photo alignment and quantify appearance changes."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .components import BinaryMask, Box, Pixels
from .features import grayscale
from .projection import ProjectedComponent


@dataclass(frozen=True)
class ChangeConfig:
    verify_max_side: int = 1000
    min_patches: int = 5
    min_patch_response: float = .22
    min_agreement: float = .60
    max_shift_px: float = 16
    patch_tolerance_px: float = 2
    intensity_threshold: float = 19
    min_region_area_px: int = 25
    min_valid_overlap: float = .85

    def __post_init__(self):
        ratios = self.min_patch_response, self.min_agreement, self.min_valid_overlap
        limits = self.max_shift_px, self.patch_tolerance_px, self.intensity_threshold
        if (self.verify_max_side < 64 or not 3 <= self.min_patches <= 16 or self.min_region_area_px < 1
                or not all(0 < n <= 1 for n in ratios)
                or not all(math.isfinite(n) and n > 0 for n in limits)):
            raise ValueError("Invalid change comparison configuration")


@dataclass(frozen=True)
class PhotoAlignment:
    verified: bool
    shift_xy: tuple[float, float] | None
    textured_patches: int
    agreeing_patches: int
    agreement: float | None
    hull_fraction: float | None
    reason: str


@dataclass(frozen=True)
class ChangeRegion:
    bbox: Box
    area_px: int


@dataclass
class PhotoChange:
    alignment: PhotoAlignment
    valid: BinaryMask | None = None
    changes: BinaryMask | None = None
    edge_changes: BinaryMask | None = None
    intensity_difference: np.ndarray | None = None
    regions: tuple[ChangeRegion, ...] = ()
    valid_fraction: float | None = None
    photometric_gain: float | None = None
    photometric_offset: float | None = None
    appearance_note: str | None = None


@dataclass(frozen=True)
class ComponentChange:
    valid_px: int
    changed_px: int
    changed_fraction: float | None
    edge_changed_px: int
    mean_difference: float | None


def verify_photo_alignment(
    baseline: Pixels, variant: Pixels, valid: BinaryMask, config: ChangeConfig = ChangeConfig(),
) -> PhotoAlignment:
    """Use independent textured patch translations and spatial consensus."""
    if baseline.shape[:2] != variant.shape[:2] or valid.shape != variant.shape[:2]:
        return PhotoAlignment(False, None, 0, 0, None, None, "Photo dimensions differ.")
    height, width = valid.shape
    factor = min(1., config.verify_max_side / max(width, height))
    size = max(1, round(width*factor)), max(1, round(height*factor))
    if min(size) < 40:
        return PhotoAlignment(False, None, 0, 0, None, None, "Photos are too small for patch consensus.")
    first = cv2.resize(grayscale(baseline), size, interpolation=cv2.INTER_AREA)
    second = cv2.resize(grayscale(variant), size, interpolation=cv2.INTER_AREA)
    support = cv2.resize(valid.astype(np.uint8)*255, size, interpolation=cv2.INTER_AREA) == 255
    xs, ys = np.linspace(0, size[0], 5, dtype=int), np.linspace(0, size[1], 5, dtype=int)
    shifts, centers = [], []
    textured = 0
    for y0, y1 in zip(ys[:-1], ys[1:], strict=True):
        for x0, x1 in zip(xs[:-1], xs[1:], strict=True):
            window = np.s_[y0:y1, x0:x1]
            good = support[window]
            a, b = first[window].astype(np.float32), second[window].astype(np.float32)
            if good.mean() < .92 or min(a[good].std(), b[good].std()) < 8:
                continue
            textured += 1
            a = np.where(good, a-a[good].mean(), 0)
            b = np.where(good, b-b[good].mean(), 0)
            taper = cv2.createHanningWindow((x1-x0, y1-y0), cv2.CV_32F)
            (dx, dy), response = cv2.phaseCorrelate(a, b, taper)
            if response >= config.min_patch_response:
                shifts.append((dx*width/size[0], dy*height/size[1]))
                centers.append(((x0+x1)/2, (y0+y1)/2))
    if len(shifts) < config.min_patches:
        return PhotoAlignment(False, None, textured, 0, None, None, "Too few reliable patch shifts.")
    values = np.asarray(shifts)
    median = np.median(values, axis=0)
    agrees = np.linalg.norm(values-median, axis=1) <= config.patch_tolerance_px
    count = int(agrees.sum())
    agreement = count / textured
    hull = 0.0
    if count >= 3:
        hull = cv2.contourArea(cv2.convexHull(np.asarray(centers, dtype=np.float32)[agrees])) / (size[0]*size[1])
    if (count < config.min_patches or agreement < config.min_agreement or hull < .12
            or np.linalg.norm(median) > config.max_shift_px):
        return PhotoAlignment(False, None, textured, count, agreement, hull,
                              "Photo patches lack sufficient spatially distributed translation agreement.")
    shift = (0., 0.) if np.linalg.norm(median) < .35 else tuple(map(float, np.median(values[agrees], axis=0)))
    return PhotoAlignment(True, shift, textured, count, agreement, hull,
                          "Independent textured photo patches support a shared translation.")


def compare_photos(
    baseline: Pixels, variant: Pixels, baseline_valid: BinaryMask, variant_valid: BinaryMask,
    config: ChangeConfig = ChangeConfig(),
) -> PhotoChange:
    if (baseline.shape[:2] != baseline_valid.shape or variant.shape[:2] != variant_valid.shape):
        raise ValueError("Alpha validity masks must match their photographs")
    if baseline.shape[:2] != variant.shape[:2]:
        return PhotoChange(PhotoAlignment(False, None, 0, 0, None, None, "Photo dimensions differ."))
    check = verify_photo_alignment(baseline, variant, baseline_valid & variant_valid, config)
    output = PhotoChange(check)
    if not check.verified:
        return output
    dx, dy = check.shift_xy
    a, b = grayscale(baseline), grayscale(variant)
    if dx or dy:
        matrix = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float64)
        a = cv2.warpAffine(a, matrix, a.shape[::-1], flags=cv2.INTER_LINEAR)
        baseline_valid = cv2.warpAffine(baseline_valid.astype(np.uint8)*255, matrix, a.shape[::-1],
                                       flags=cv2.INTER_LINEAR) == 255
    valid = baseline_valid & variant_valid
    output.valid, output.valid_fraction = valid, float(valid.mean())
    if output.valid_fraction < config.min_valid_overlap:
        output.appearance_note = "Insufficient shared valid alpha for image differences."
        return output

    sample_a, sample_b = a[::5, ::5], b[::5, ::5]
    sampled_valid = valid[::5, ::5]
    if not sampled_valid.any():
        output.appearance_note = "No valid samples for photometric normalization."
        return output
    lo_a, mid_a, hi_a = np.quantile(sample_a[sampled_valid], [.10, .50, .90])
    lo_b, mid_b, hi_b = np.quantile(sample_b[sampled_valid], [.10, .50, .90])
    gain = float(np.clip((hi_b-lo_b)/max(1, hi_a-lo_a), .65, 1.5))
    offset = float(mid_b-gain*mid_a)
    corrected = np.clip(gain*a.astype(np.float32)+offset, 0, 255)
    target = np.where(valid, b, corrected).astype(np.float32)
    residual = target-corrected
    # Remove most of the very local brightness bias while retaining some intensity evidence.
    local = cv2.GaussianBlur(residual, (0, 0), 5)
    difference = np.clip(np.abs(residual)*.5 + np.abs(residual-local)*.5, 0, 255).astype(np.uint8)
    difference[~valid] = 0

    edge_support = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) != 0
    first = (cv2.Canny(corrected.astype(np.uint8), 40, 100) != 0) & edge_support
    second = (cv2.Canny(target.astype(np.uint8), 40, 100) != 0) & edge_support
    kernel = np.ones((3, 3), dtype=np.uint8)
    edge_change = (first & (cv2.dilate(second.astype(np.uint8), kernel) == 0)
                   | second & (cv2.dilate(first.astype(np.uint8), kernel) == 0))
    changed = valid & ((difference >= config.intensity_threshold)
                       | (edge_change & (difference >= .55*config.intensity_threshold)))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(changed.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= config.min_region_area_px
    keep[0] = False
    regions = tuple(ChangeRegion((int(x), int(y), int(x+w), int(y+h)), int(area))
                    for x, y, w, h, area in stats[keep])
    output.changes, output.edge_changes = keep[labels], edge_change
    output.intensity_difference, output.regions = difference, regions
    output.photometric_gain, output.photometric_offset = gain, offset
    if not regions and (abs(gain-1) > .02 or abs(offset) > 2):
        output.appearance_note = "Broad photometric shift is compatible with lighting; no retained local change."
    elif regions:
        output.appearance_note = "Localized appearance change remains after normalization; cause is unresolved."
    else:
        output.appearance_note = "No retained localized appearance change at the configured thresholds."
    return output


def change_for_component(change: PhotoChange, projected: ProjectedComponent) -> ComponentChange | None:
    if change.changes is None or projected.mask_crop is None:
        return None
    x0, y0, x1, y1 = projected.bbox_xyxy_exclusive
    window = np.s_[y0:y1, x0:x1]
    supported = projected.mask_crop & change.valid[window]
    n = int(supported.sum())
    area = int(np.count_nonzero(supported & change.changes[window]))
    edge = int(np.count_nonzero(supported & change.edge_changes[window]))
    return ComponentChange(n, area, area/n if n else None, edge,
                           float(change.intensity_difference[window][supported].mean()) if n else None)
