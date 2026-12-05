"""Bounded native-grid refinement from context edges and mounting rims."""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from .features import visual_features
from .mounting_rims import partial_rims


@dataclass(frozen=True)
class LocalConfig:
    radius_px: int = 32
    coarse_step_px: int = 4
    scales: tuple[float, ...] = (.94, .97, 1., 1.03, 1.06)
    crop_half_limit_px: int = 360
    min_context_points: int = 60
    min_valid_fraction: float = .85
    min_context_score: float = .32
    ambiguity_gap: float = .035
    distinct_px: float = 7.
    edge_tolerance_px: float = 3.

    def __post_init__(self):
        if (not 0 < self.coarse_step_px <= self.radius_px < self.crop_half_limit_px
                or not self.scales or any(not math.isfinite(s) or s <= 0 for s in self.scales)
                or 1. not in self.scales or self.min_context_points < 1
                or not 0 < self.min_valid_fraction <= 1 or not 0 <= self.min_context_score <= 1
                or min(self.ambiguity_gap, self.distinct_px, self.edge_tolerance_px) <= 0):
            raise ValueError("Invalid local registration configuration")


def warp_stencil(mask, anchor, center, scale):
    x, y = np.asarray(center) - scale * np.asarray(anchor)
    matrix = np.array([[scale, 0., x], [0., scale, y]])
    return cv2.warpAffine(mask.astype(np.uint8), matrix, mask.shape[::-1],
                          flags=cv2.INTER_NEAREST) != 0


def refine(cad, photo, stencil, cad_valid, photo_valid, anchor, diameter, *,
           hardware=False, dino_offset=None, config=LocalConfig()):
    """Estimate a residual transform, using the same objective for occupied and empty sites."""
    reference = visual_features(cad, cad_valid)
    observed = visual_features(photo, photo_valid)
    # Ignore the expected part and its immediate surroundings in the context objective.
    margin = max(5., .1 * diameter)
    outside_stencil = cv2.distanceTransform((~stencil).astype(np.uint8), cv2.DIST_L2, 3) > margin
    y, x = np.nonzero(reference.edges & outside_stencil)
    radial = np.hypot(x - anchor[0], y - anchor[1])
    keep = radial >= .62 * diameter
    x, y = x[keep], y[keep]
    stride = max(1, math.ceil(len(x) / 4500))
    x, y = x[::stride], y[::stride]
    points = np.column_stack((x, y)) - anchor
    orientation = reference.orientation[y, x]
    empty = {"center_xy": None, "best": None, "runner_up": None, "ambiguous": False,
             "context_points": len(points), "rims": [], "reason": "insufficient_context_or_photo_edges"}
    if len(points) < config.min_context_points or observed.distance is None:
        return empty
    # Lookup the nearest observed edge to compare unsigned gradient orientations.
    _, labels = cv2.distanceTransformWithLabels((~observed.edges).astype(np.uint8),
        cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    edge_angles = np.zeros(int(labels.max()) + 1, np.float32)
    edge_angles[labels[observed.edges]] = observed.orientation[observed.edges]
    rims = partial_rims(photo, observed.valid, observed.edges, anchor, diameter,
                        config.radius_px) if hardware else ()
    rims = [rim for rim in rims if rim.edge_coverage >= .35 and rim.validity >= config.min_valid_fraction]
    radius = config.radius_px
    height, width = photo.shape[:2]
    evaluated = {}

    def score(dx, dy, scale):
        key = (float(dx), float(dy), scale)
        if key in evaluated or math.hypot(dx, dy) > radius:
            return
        center = np.asarray(anchor) + [dx, dy]
        cx, cy = np.rint(center).astype(int)
        if not (0 <= cx < width and 0 <= cy < height and observed.valid[cy, cx]):
            return
        px, py = np.rint(points * scale + center).astype(int).T
        inside = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        valid = inside.copy()
        valid[inside] = observed.valid[py[inside], px[inside]]
        if valid.mean() < config.min_valid_fraction:
            return
        xx, yy = px[valid], py[valid]
        proximity = np.exp(-.5 * (observed.distance[yy, xx] / config.edge_tolerance_px) ** 2)
        agreement = np.abs(np.cos(orientation[valid] - edge_angles[labels[yy, xx]]))
        context = float(np.sum(proximity * (.35 + .65 * agreement)) / len(points))
        rim_support = max((rim.edge_coverage * math.exp(-.5 * (math.dist(center, rim.center_xy) / 4.) ** 2)
                           for rim in rims), default=0.)
        dino_support = 0. if dino_offset is None else math.exp(-.5 * (
            math.dist((dx, dy), dino_offset) / config.distinct_px) ** 2)
        total = context + .12 * rim_support + .015 * dino_support
        evaluated[key] = {"center_xy": center.tolist(), "offset_xy": [float(dx), float(dy)],
                          "scale": scale, "score": total, "context_score": context,
                          "rim_support": rim_support, "dino_support": dino_support,
                          "valid_fraction": float(valid.mean())}

    step = config.coarse_step_px
    offsets = range(-(radius // step) * step, radius + 1, step)
    for scale in config.scales:
        for dy in offsets:
            for dx in offsets:
                score(dx, dy, scale)
        for rim in rims:
            score(*(np.asarray(rim.center_xy) - anchor), scale)
    if not evaluated:
        return empty | {"reason": "insufficient_valid_overlap"}
    ranked = lambda: sorted(evaluated.values(), key=lambda candidate: -candidate["score"])
    seeds = []
    for candidate in ranked():
        if all(math.dist(candidate["center_xy"], seed["center_xy"]) >= step for seed in seeds):
            seeds.append(candidate)
        if len(seeds) == 8:
            break
    for seed in seeds:
        dx, dy = map(round, seed["offset_xy"])
        for y_step in range(dy - step + 1, dy + step):
            for x_step in range(dx - step + 1, dx + step):
                score(x_step, y_step, seed["scale"])
    best, *remaining = ranked()
    runner = next((row for row in remaining if
                   math.dist(row["center_xy"], best["center_xy"]) >= config.distinct_px), None)
    ambiguous = runner is not None and best["score"] - runner["score"] < config.ambiguity_gap
    accepted = best["context_score"] >= config.min_context_score and not ambiguous
    return {"center_xy": best["center_xy"] if accepted else None, "best": best, "runner_up": runner,
            "ambiguous": ambiguous, "context_points": len(points),
            "rims": [{"center_xy": list(rim.center_xy), "coverage": rim.edge_coverage}
                     for rim in rims],
            "reason": "accepted" if accepted else "ambiguous" if ambiguous else "weak_context"}
