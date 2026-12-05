"""Bounded translation search on sampled native-resolution stencil boundaries."""

from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from .components import Box, Point
from .features import FeatureConfig, boundary_points, normalized_similarity, visual_features
from .inspection_regions import InspectionRegion


@dataclass(frozen=True)
class MatchConfig:
    coarse_step_px: int = 4
    sample_limit: int = 320
    min_samples: int = 12
    distance_scale_px: float = 2.5
    min_valid_fraction: float = .85
    alternate_separation_px: int = 8
    ambiguity_gap: float = .045
    min_dominant_region: float = .12

    def __post_init__(self):
        ratios = self.min_valid_fraction, self.ambiguity_gap, self.min_dominant_region
        if (self.coarse_step_px < 1 or not 3 <= self.min_samples <= self.sample_limit
                or not math.isfinite(self.distance_scale_px) or self.distance_scale_px <= 0
                or self.alternate_separation_px < 1 or not all(0 <= n <= 1 for n in ratios)):
            raise ValueError("Invalid local match configuration")


@dataclass(frozen=True)
class Candidate:
    bbox: Box
    displacement_xy: Point
    edge_similarity: float
    structural_similarity: float | None
    orientation_similarity: float | None
    boundary_valid_fraction: float
    score: float


@dataclass(frozen=True)
class LocalMatch:
    best: Candidate | None = None
    runner_up: Candidate | None = None
    score_gap: float | None = None
    ambiguous: bool = False
    evaluated_candidates: int = 0
    reason: str | None = None
    feature_seconds: float = 0.0
    search_seconds: float = 0.0


def match_region(
    region: InspectionRegion, config: MatchConfig = MatchConfig(),
    feature_config: FeatureConfig = FeatureConfig(),
) -> LocalMatch:
    start = perf_counter()
    ys, xs = boundary_points(region.expected_mask)
    if len(xs) < config.min_samples or min(region.real_crop.shape[:2]) < 3:
        return LocalMatch(reason="Too few native boundary samples.", feature_seconds=perf_counter() - start)
    if len(xs) > config.sample_limit:
        indices = np.linspace(0, len(xs) - 1, config.sample_limit, dtype=int)
        xs, ys = xs[indices], ys[indices]
    xs, ys = xs + region.mask_origin_xy[0], ys + region.mask_origin_xy[1]

    cad = visual_features(region.cad_aligned_crop, config=feature_config)
    real = visual_features(region.real_crop, region.valid_mask, feature_config)
    feature_time = perf_counter() - start
    if cad.distance is None or real.distance is None:
        return LocalMatch(reason="The CAD or real search crop has insufficient edge information.",
                          feature_seconds=feature_time)
    # Isolated stencil artifacts can be far from any CAD intensity edge.
    anchors = cad.distance[ys, xs] <= 2 * config.distance_scale_px
    xs, ys = xs[anchors], ys[anchors]
    if len(xs) < config.min_samples:
        return LocalMatch(reason="Too few stencil-boundary pixels near a visible CAD edge.",
                          feature_seconds=feature_time)
    magnitudes = cad.magnitude[ys, xs]
    orientations = cad.orientation[ys, xs]
    start = perf_counter()
    radius = region.shift_radius_px
    x0, y0, x1, y1 = region.expected_bbox
    left, top, right, bottom = region.search_bbox
    step = config.coarse_step_px
    feasible_x = max(-radius, left-x0), min(radius, right-x1)
    feasible_y = max(-radius, top-y0), min(radius, bottom-y1)
    evaluated = {}

    def evaluate(dx: int, dy: int):
        if ((dx, dy) in evaluated or not feasible_x[0] <= dx <= feasible_x[1]
                or not feasible_y[0] <= dy <= feasible_y[1]):
            return
        qx, qy = xs + dx, ys + dy
        supported = real.valid[qy, qx]
        fraction = float(supported.mean())
        evaluated[dx, dy] = None
        if fraction < config.min_valid_fraction or supported.sum() < config.min_samples:
            return
        qx, qy = qx[supported], qy[supported]
        distance = real.distance[qy, qx]
        # Only local edges at projected boundary samples contribute.
        edge_score = float(np.exp(-distance / config.distance_scale_px).mean())
        structure = normalized_similarity(magnitudes[supported], real.magnitude[qy, qx])
        informative = (magnitudes[supported] >= 20) & (real.magnitude[qy, qx] >= 20)
        orientation = None
        if informative.sum() >= config.min_samples:
            angles = orientations[supported][informative] - real.orientation[qy, qx][informative]
            orientation = float(np.abs(np.cos(angles)).mean())
        score = edge_score * (.65 + .20 * max(0, structure or 0) + .15 * (orientation or 0))
        evaluated[dx, dy] = Candidate((x0+dx, y0+dy, x1+dx, y1+dy), (dx, dy), edge_score,
                                      structure, orientation, fraction, score)

    def ranked():
        return sorted((value for value in evaluated.values() if value is not None),
                      key=lambda c: (-c.score, math.hypot(*c.displacement_xy), c.displacement_xy))

    def axis(bounds):
        return sorted({*range(bounds[0], bounds[1] + 1, step), 0, bounds[1]})

    for dy in axis(feasible_y):
        for dx in axis(feasible_x):
            evaluate(dx, dy)
    for candidate in ranked()[:5]:
        dx, dy = candidate.displacement_xy
        for y in range(dy - step + 1, dy + step):
            for x in range(dx - step + 1, dx + step):
                evaluate(x, y)
    results = ranked()
    total = perf_counter() - start
    if not results:
        return LocalMatch(reason="No candidate had enough valid boundary samples.",
                          evaluated_candidates=len(evaluated), feature_seconds=feature_time, search_seconds=total)
    best = results[0]
    alternative = next((item for item in results[1:] if math.dist(
        item.displacement_xy, best.displacement_xy) >= config.alternate_separation_px), None)
    gap = best.score - alternative.score if alternative else None
    return LocalMatch(best, alternative, gap, gap is not None and gap <= config.ambiguity_gap,
                      len(evaluated), feature_seconds=feature_time, search_seconds=total)


def competing_evidence(matches: dict[int, LocalMatch], min_iou: float = .6) -> dict[int, tuple[int, ...]]:
    """Identify different stencils that claim a highly overlapping candidate box."""
    boxes = [(stencil, result.best.bbox) for stencil, result in matches.items() if result.best]
    conflicts = {stencil: [] for stencil in matches}
    for index, (stencil, (x0, y0, x1, y1)) in enumerate(boxes):
        area = (x1-x0) * (y1-y0)
        for other, (u0, v0, u1, v1) in boxes[index+1:]:
            shared = max(0, min(x1,u1)-max(x0,u0)) * max(0,min(y1,v1)-max(y0,v0))
            if shared / (area + (u1-u0)*(v1-v0) - shared) >= min_iou:
                conflicts[stencil].append(other)
                conflicts[other].append(stencil)
    return {stencil: tuple(sorted(other)) for stencil, other in conflicts.items()}
