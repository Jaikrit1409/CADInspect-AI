"""Component-specific structural evidence with a bounded native-pixel search."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .component_taxonomy import ComponentFamily as Family, classify_name
from .features import boundary_points, grayscale, visual_features
from .schemas import InspectionStatus
from .mounting_rims import Rim, partial_rims
from .structural_features import ContourCue, StencilGeometry, describe_stencil, observe_contours


@dataclass(frozen=True)
class StructuralConfig:
    min_target_area_px: int = 100
    min_anchor_minor_px: int = 10
    min_dominant_fraction: float = .40
    min_valid_fraction: float = .85
    max_search_px: int = 32
    boundary_tolerance_px: float = 2.5
    min_boundary_coverage: float = .62
    candidate_gap: float = .075
    min_axis_ratio: float = .45
    hole_darkness: float = 22
    max_reported_candidates: int = 6

    def __post_init__(self):
        ratios = (self.min_dominant_fraction, self.min_valid_fraction, self.min_boundary_coverage,
                  self.candidate_gap, self.min_axis_ratio)
        if (not all(math.isfinite(n) and 0 < n <= 1 for n in ratios)
                or not all(type(n) is int and n > 0 for n in (self.min_target_area_px,
                    self.min_anchor_minor_px, self.max_reported_candidates))
                or type(self.max_search_px) is not int or self.max_search_px < 0
                or not all(math.isfinite(n) and n > 0 for n in (self.boundary_tolerance_px, self.hole_darkness))):
            raise ValueError("Invalid structural inspection configuration")


@dataclass(frozen=True)
class Candidate:
    kind: str
    contour: ContourCue
    score: float
    displacement_xy: tuple[float, float]
    inner: ContourCue | None = None
    cues: tuple[str, ...] = ()


@dataclass(frozen=True)
class BoundaryEvidence:
    displacement_xy: tuple[int, int]
    coverage: float
    weakest_quadrant_coverage: float
    valid_fraction: float
    ambiguous: bool
    observed_edge_xy: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class StructuralEvidence:
    family: Family
    expected: StencilGeometry
    status: InspectionStatus
    cue_summary: str
    alpha_valid_fraction: float | None
    search_radius_px: int
    boundary: BoundaryEvidence | None = None
    component_candidates: tuple[Candidate, ...] = ()
    mounting_candidates: tuple[Candidate, ...] = ()
    structural_lines_xyxy: tuple[tuple[int, int, int, int], ...] = ()
    ambiguous: bool = False
    structural_corners_xy: tuple[tuple[int, int], ...] = ()
    warnings: tuple[str, ...] = ()
    partial_rim_candidates: tuple[Rim, ...] = ()


HARDWARE = {Family.BOLT_OR_SCREW, Family.NUT, Family.WASHER}


def _boundary_match(mask, fields, anchor, radius, config):
    y, x = boundary_points(mask)
    if not len(x) or fields.distance is None:
        return None
    if len(x) > 480:
        indices = np.linspace(0, len(x)-1, 480, dtype=int)
        x, y = x[indices], y[indices]
    h, w = mask.shape
    cx, cy = anchor
    quadrants = (x >= cx).astype(int) + 2*(y >= cy)
    scores = {}

    def evaluate(dx, dy):
        if (dx,dy) in scores or max(abs(dx),abs(dy)) > radius:
            return
        px, py = x+dx, y+dy
        inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        eligible = np.flatnonzero(inside)
        eligible = eligible[fields.valid[py[eligible], px[eligible]]]
        alpha = len(eligible)/len(x)
        if alpha < config.min_valid_fraction:
            scores[dx,dy] = None
            return
        near = np.zeros(len(x), dtype=bool)
        near[eligible] = fields.distance[py[eligible], px[eligible]] <= config.boundary_tolerance_px
        fractions = [float(near[eligible[quadrants[eligible]==i]].mean())
                     for i in range(4) if np.count_nonzero(quadrants[eligible]==i) >= 6]
        coverage = float(near[eligible].mean())
        weakest = min(fractions, default=coverage)
        scores[dx,dy] = (coverage, weakest, alpha)

    def ranked():
        return sorted((key for key in scores if scores[key] is not None),
                      key=lambda key: (-scores[key][0], -scores[key][1], math.hypot(*key), key))

    axis = sorted({0, radius, *range(-radius, radius+1, 4)})
    for dx in axis:
        for dy in axis:
            evaluate(dx,dy)
    for dx,dy in ranked()[:3]:
        for i in range(dx-3,dx+4):
            for j in range(dy-3,dy+4):
                evaluate(i,j)
    choices = ranked()
    if not choices:
        return None
    best = choices[0]
    coverage, weakest, alpha = scores[best]
    ambiguous = any(coverage-scores[key][0] <= config.candidate_gap and math.dist(best,key) >= 8
                    for key in choices[1:])
    # Record actual photo edge pixels near the shifted stencil samples, for audit overlays.
    dx, dy = best
    patch = math.ceil(config.boundary_tolerance_px)
    nearby = sorted((i*i+j*j,i,j) for i in range(-patch,patch+1)
                    for j in range(-patch,patch+1) if i*i+j*j <= config.boundary_tolerance_px**2)
    px, py = x+dx, y+dy
    nodes = set()
    for ox,oy in zip(px,py,strict=True):
        if not (0 <= ox < w and 0 <= oy < h and fields.valid[oy,ox]):
            continue
        for _, ex, ey in nearby:
            nx,ny = int(ox+ex),int(oy+ey)
            if 0 <= nx < w and 0 <= ny < h and fields.edges[ny,nx]:
                nodes.add((nx,ny))
                break
    return BoundaryEvidence(best, coverage, weakest, alpha, ambiguous, tuple(sorted(nodes)))


def _sort_unique(candidates, config):
    result = []
    for item in sorted(candidates, key=lambda r: (-r.score, math.hypot(*r.displacement_xy))):
        if all(math.dist(item.contour.center_xy, prior.contour.center_xy) >
               max(3., .18*min(item.contour.diameter_px, prior.contour.diameter_px)) for prior in result):
            result.append(item)
        if len(result) == config.max_reported_candidates:
            break
    return tuple(result)


def _hardware_candidates(family, contours, anchor, size, radius, config):
    parts, holes = [], []
    for outer in contours:
        dx, dy = outer.center_xy[0]-anchor[0], outer.center_xy[1]-anchor[1]
        relative = outer.diameter_px/size
        if (max(abs(dx), abs(dy)) > radius+1 or outer.valid_fraction < config.min_valid_fraction
                or outer.axis_ratio < config.min_axis_ratio):
            continue
        round_shape = outer.circularity >= .58
        proximity = 1-min(1, math.hypot(dx,dy)/(max(radius,1)*1.42))
        if (.26 <= relative < .72 and round_shape and outer.dark_center_contrast is not None
                and outer.dark_center_contrast >= config.hole_darkness):
            score = .6*outer.circularity + .25*min(1., outer.dark_center_contrast/90) + .15*proximity
            holes.append(Candidate("mounting_opening_candidate", outer, score, (dx,dy),
                                   cues=("dark_center", "smaller_closed_opening")))
        if not .72 <= relative <= 1.32 or not (round_shape or outer.polygonal):
            continue
        nested = [inner for inner in contours
                  if .22 <= inner.diameter_px/outer.diameter_px <= .75
                  and inner.valid_fraction >= config.min_valid_fraction
                  and math.dist(outer.center_xy, inner.center_xy) <= .18*outer.diameter_px]
        ring = next((inner for inner in nested if inner.circularity >= .56
                     and inner.axis_ratio >= config.min_axis_ratio), None)
        cues = ["closed_head_boundary"]
        inner = None
        if family is Family.NUT:
            if not outer.polygonal or ring is None:
                continue
            kind, inner = "polygonal_nut_candidate", ring
            cues += ["polygonal_perimeter", "central_bore_candidate"]
        elif family is Family.WASHER:
            if not round_shape or ring is None:
                continue
            kind, inner = "concentric_washer_candidate", ring
            cues += ["inner_ring", "outer_ring", "concentric_centers"]
        else:
            kind = "bolt_head_candidate"
            if outer.polygonal:
                cues.append("external_polygonal_drive_candidate")
            inner = next((item for item in nested if item.axis_ratio <= .5
                          or not item.convex and item.vertices >= 8 or item.polygonal), None)
            if inner is not None:
                cues.append("internal_drive_candidate")
        score = .43*max(0,1-abs(1-relative)) + .35*outer.circularity + .12*proximity + .10*bool(inner)
        parts.append(Candidate(kind, outer, score, (dx,dy), inner, tuple(cues)))
    parts = _sort_unique(parts, config)
    # An opening nested inside supported hardware is bore/drive evidence.
    holes = tuple(hole for hole in holes if not any(
        math.dist(hole.contour.center_xy, part.contour.center_xy) < .24*part.contour.diameter_px
        for part in parts))
    return parts, _sort_unique(holes, config)


def _structural_lines(edges, mask, displacement, span):
    dx, dy = displacement
    transform = np.float32([[1,0,dx],[0,1,dy]])
    h, w = mask.shape
    moved = cv2.warpAffine(mask.astype(np.uint8), transform, (w,h), flags=cv2.INTER_NEAREST)
    band = cv2.morphologyEx(moved, cv2.MORPH_GRADIENT, np.ones((9,9), dtype=np.uint8)) != 0
    lines = cv2.HoughLinesP((edges & band).astype(np.uint8)*255, 1, np.pi/180,
                           18, minLineLength=max(10, .14*span), maxLineGap=6)
    if lines is None:
        return ()
    segments = [tuple(map(int,line)) for line in lines.reshape(-1,4)]
    return tuple(sorted(segments,key=lambda p:(-math.hypot(p[2]-p[0],p[3]-p[1]),p))[:12])


def _structural_corners(gray, valid, mask, displacement):
    dx,dy = displacement
    moved = cv2.warpAffine(mask.astype(np.uint8),np.float32([[1,0,dx],[0,1,dy]]),
                           gray.shape[::-1],flags=cv2.INTER_NEAREST)
    band = cv2.morphologyEx(moved,cv2.MORPH_GRADIENT,np.ones((9,9),dtype=np.uint8)) != 0
    points = cv2.goodFeaturesToTrack(gray,maxCorners=16,qualityLevel=.04,minDistance=9,
                                     mask=(band & valid).astype(np.uint8))
    return tuple((int(round(x)),int(round(y))) for x,y in points.reshape(-1,2)) if points is not None else ()


def inspect_structure(name, image, mask, valid=None, *, radius=None, config=StructuralConfig()):
    """Use crop-local native coordinates. A cue is not a physical decision."""
    gray = grayscale(image)
    if mask.shape != gray.shape:
        raise ValueError("Expected stencil must share the native image grid")
    mask = np.asarray(mask,dtype=bool)
    valid = np.ones(gray.shape,dtype=bool) if valid is None else np.asarray(valid,dtype=bool).copy()
    if valid.shape != gray.shape:
        raise ValueError("Alpha validity mask must share the native image grid")
    if image.ndim == 3 and image.shape[2] == 4:
        valid &= image[:,:,3] == 255
    family = classify_name(name)
    stencil = describe_stencil(mask)
    radius = config.max_search_px if radius is None else min(config.max_search_px,max(0,int(radius)))
    if not stencil.area_px:
        return StructuralEvidence(family,stencil,InspectionStatus.NOT_ASSESSABLE,"empty_reference",None,radius)
    fraction = float(np.count_nonzero(mask & valid)/stencil.area_px)
    status = InspectionStatus.UNCERTAIN if fraction else InspectionStatus.NOT_ASSESSABLE
    args = family, stencil, status
    if fraction < config.min_valid_fraction:
        return StructuralEvidence(*args,"invalid_target_support",fraction,radius,
                                  warnings=("Expected stencil has insufficient valid photo pixels.",))
    main = max(stencil.regions, key=lambda row: row.area_px)
    anchor = main.centroid_xy if family in HARDWARE else stencil.centroid_xy
    x,y,u,v = main.bbox_xyxy_exclusive if family in HARDWARE else stencil.bbox
    size = math.sqrt((u-x)*(v-y))
    if stencil.area_px < config.min_target_area_px or (family in HARDWARE and stencil.dominant_fraction >=
            config.min_dominant_fraction and min(u-x,v-y) < config.min_anchor_minor_px):
        return StructuralEvidence(*args,"insufficient_resolution",fraction,radius,
                                  warnings=("Target support is too small for the configured structural checks.",))
    fields = visual_features(image,valid)
    boundary = _boundary_match(mask, fields, anchor, radius, config)
    if family in HARDWARE and stencil.dominant_fraction < config.min_dominant_fraction:
        return StructuralEvidence(*args,"fragmented_anchor",fraction,radius,boundary,
                                  warnings=("All stencil islands are retained. No dominant hardware footprint was established.",))
    if fields.distance is None:
        return StructuralEvidence(*args,"insufficient_edges",fraction,radius,boundary,
                                  warnings=("No supported local photo edges.",))
    parts, mounts, lines, corners = (), (), (), ()
    warnings = []
    rims = ()
    if family in HARDWARE:
        contours = observe_contours(fields.edges, gray, valid, max(4,.22*size))
        rims = partial_rims(image, fields.valid, fields.edges, anchor, size, radius)
        parts, mounts = _hardware_candidates(family, contours, anchor,size,radius,config)
        ambiguous = bool(parts and mounts) or any(
            len(items)>1 and items[0].score-items[1].score <= config.candidate_gap
            and math.dist(items[0].contour.center_xy,items[1].contour.center_xy) >= 8
            for items in (parts,mounts))
        cue = ("ambiguous_hardware" if ambiguous else "component_geometry" if parts else
               "opening_geometry" if mounts else "no_specific_geometry")
        if fraction < 1:
            warnings.append("Some target pixels are invalid. Confirm the structure independently.")
        if boundary is None or boundary.weakest_quadrant_coverage < .45:
            warnings.append("Stencil boundary support is weak or uneven. Occlusion or displacement is unresolved.")
    else:
        ambiguous = bool(boundary and boundary.ambiguous)
        support = boundary and boundary.coverage >= config.min_boundary_coverage and boundary.weakest_quadrant_coverage >= .45
        cue = "outline_support" if support else "weak_or_partial_outline"
        if family in (Family.ENCLOSURE, Family.COVER_PLATE) and boundary is not None:
            lines = _structural_lines(fields.edges,mask,boundary.displacement_xy,max(u-x,v-y))
            corners = _structural_corners(fields.gray, fields.valid, mask, boundary.displacement_xy)
            shifted_x,shifted_y = boundary.displacement_xy
            contours = observe_contours(fields.edges,gray,valid)
            proposals = []
            if family is Family.COVER_PLATE:
                for item in contours:
                    cx,cy = item.center_xy
                    if (x+shifted_x <= cx < u+shifted_x and y+shifted_y <= cy < v+shifted_y
                            and item.circularity >= .64 and item.axis_ratio >= config.min_axis_ratio
                            and item.valid_fraction >= config.min_valid_fraction
                            and .018*size <= item.diameter_px <= .18*size):
                        proposals.append(Candidate("mounting_pattern_center",item,item.circularity,
                                                   (cx-anchor[0],cy-anchor[1])))
                mounts = _sort_unique(proposals,config)
    return StructuralEvidence(*args,cue,fraction,radius,boundary,parts,mounts,lines,ambiguous,corners,tuple(warnings),rims)
