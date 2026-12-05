"""Describe native mounting-site appearance independently of the expected hardware identity."""
from dataclasses import dataclass
from math import sqrt

import cv2
import numpy as np

from .features import grayscale, visual_features
from .mounting_rims import partial_rims


@dataclass(frozen=True)
class SiteConfig:
    min_diameter_px: float = 24
    min_valid_fraction: float = .85
    texture_floor: float = 5
    texture_ratio: float = 1.5
    rim_coverage: float = .40
    radial_step_floor: float = 8
    radial_agreement: float = .65
    polygon_support: float = .70

    def __post_init__(self):
        if (self.min_diameter_px < 12 or self.texture_floor <= 0 or self.texture_ratio <= 1
                or self.radial_step_floor <= 0 or any(not 0 < x <= 1 for x in
                    (self.min_valid_fraction, self.rim_coverage, self.radial_agreement, self.polygon_support))):
            raise ValueError("Invalid site descriptor configuration")


def polygon_fit(edges, anchor, diameter):
    best = None
    contours, _ = cv2.findContours(edges.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if not .20 <= area / (np.pi * (diameter/2)**2) <= 1.65:
            continue
        polygon = cv2.approxPolyDP(contour, .025 * cv2.arcLength(contour, True), True)
        if not 5 <= len(polygon) <= 7 or not cv2.isContourConvex(polygon):
            continue
        moments = cv2.moments(contour)
        center = np.array([moments["m10"], moments["m01"]]) / moments["m00"]
        if np.linalg.norm(center - anchor) > .22 * diameter:
            continue
        distance = cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 3)
        line = np.zeros_like(edges, dtype=np.uint8)
        cv2.polylines(line, [polygon], True, 1, 1)
        support = float(np.mean(distance[line != 0] <= 2.))
        candidate = {"vertices_xy": polygon[:, 0, :].tolist(), "support": support,
                     "diameter_ratio": sqrt(area / np.pi) * 2 / diameter}
        if best is None or support > best["support"]:
            best = candidate
    return best


def describe_site(image, valid, anchor, diameter, config=SiteConfig()):
    gray = grayscale(image)
    valid = np.asarray(valid, dtype=bool).copy()
    if image.ndim == 3 and image.shape[2] == 4:
        valid &= image[:, :, 3] == 255
    anchor = np.asarray(anchor, dtype=float)
    y, x = np.ogrid[:gray.shape[0], :gray.shape[1]]
    radial = np.hypot(x-anchor[0], y-anchor[1]) / max(diameter / 2, 1)
    inner, outer = radial <= .62, (radial >= 1.2) & (radial <= 1.58)
    result = {"center_xy": anchor.tolist(), "nominal_diameter_px": diameter, "features": None,
              "occupancy": "UNCERTAIN", "exact_component": None, "occupied_evidence": [],
              "empty_evidence": [], "reason": "insufficient_resolution_or_valid_support"}
    # The ideal disk-area check catches crops clipped by the original image boundary.
    support = np.count_nonzero(valid & (radial <= 1.58)) / (np.pi * (.79*diameter)**2) if diameter else 0.
    if diameter < config.min_diameter_px or support < config.min_valid_fraction or not (inner & valid).any():
        return result
    if not (outer & valid).any():
        return result
    fields = visual_features(image, valid)
    clean = gray.copy()
    clean[~valid] = int(np.median(gray[valid]))
    smooth = cv2.GaussianBlur(clean, (0, 0), max(1.2, diameter*.025))
    detail = np.abs(clean.astype(np.float32) - smooth)
    core, surrounding = inner & fields.valid, outer & fields.valid
    if not core.any() or not surrounding.any():
        return result
    texture, surround_texture = (float(np.percentile(detail[m], 90)) for m in (core, surrounding))
    edge_density = float(fields.edges[core].mean())
    fine = cv2.Canny(cv2.GaussianBlur(fields.gray, (3, 3), .7), 20, 60) != 0
    broad = cv2.Canny(cv2.GaussianBlur(fields.gray, (9, 9), 2), 25, 75) != 0
    radius = max(4, round(.17*diameter))
    rims = partial_rims(image, fields.valid, (fine | fields.edges) & fields.valid, anchor, diameter, radius)
    rim = max(rims, key=lambda r: r.edge_coverage * r.radial_consistency, default=None)
    polygon = polygon_fit(broad & fields.valid, anchor, diameter)
    nested = None
    if rim is not None:
        nested = next((candidate for candidate in rims if candidate is not rim
                       and np.linalg.norm(np.subtract(candidate.center_xy, rim.center_xy)) <= .12 * diameter
                       and abs(candidate.scale_ratio - rim.scale_ratio) >= .12
                       and candidate.edge_coverage >= config.rim_coverage), None)
    inside, outside = (float(np.median(gray[m])) for m in (core, surrounding))
    shading = []
    for angle in np.arange(8) * np.pi / 4:
        angle_dist = np.cos(np.arctan2(y-anchor[1], x-anchor[0])-angle)
        region = valid & (radial > .7) & (radial < 1.2) & (angle_dist >= np.cos(np.pi/8))
        shading.append(float(np.median(gray[region])) if region.any() else None)
    profiles = []
    for r in np.linspace(.1, 1.6, 16):
        band = (np.abs(radial-r) <= .055) & valid
        profiles.append(float(np.median(gray[band])) if band.any() else None)
    measured_rim = None if rim is None else {
        "center_xy": list(rim.center_xy), "radii_xy": list(rim.radii_xy), "angle_degrees": rim.angle_degrees,
        "edge_coverage": rim.edge_coverage, "coverage_sectors": list(rim.coverage_sectors),
        "contiguous_fraction": rim.longest_run_fraction, "radial_step": rim.radial_step,
        "signed_consensus": rim.radial_signed_consensus, "center_minus_context": rim.center_minus_context,
        "diameter_ratio": rim.scale_ratio, "rim_profile": list(rim.profile),
    }
    result["features"] = {"valid_fraction": min(1., support), "interior_median": inside,
                          "annular_median": outside, "interior_minus_annulus": inside-outside,
                          "interior_texture_p90": texture, "annular_texture_p90": surround_texture,
                          "interior_edge_fraction": edge_density, "polygon": polygon, "rim": measured_rim,
                          "nested_annulus": None if nested is None else {"diameter_ratio": nested.scale_ratio, "coverage": nested.edge_coverage},
                          "radial_medians": profiles, "directional_annulus_medians": shading,
                          "fine_edge_fraction": float(fine[core].mean()), "broad_edge_fraction": float(broad[core].mean())}
    occupied, empty = result["occupied_evidence"], result["empty_evidence"]
    textured = texture >= config.texture_floor and texture >= config.texture_ratio * max(1., surround_texture)
    polygonal = polygon is not None and polygon["support"] >= config.polygon_support
    rim_supported = rim is not None and rim.edge_coverage >= config.rim_coverage and sum(rim.coverage_sectors) >= 4
    if textured:
        occupied.append("concentrated surface detail inside the site")
    if polygonal:
        occupied.append("supported approximately hexagonal boundary at compatible scale")
    if rim_supported:
        empty.append("partial circular or elliptical rim")
    if nested is not None:
        occupied.append("secondary concentric annular edge compatible with a washer or adjacent rim")
    if rim_supported and rim.radial_step <= -config.radial_step_floor and rim.center_minus_context > 0:
        occupied.append("inward-bright boundary transition consistent with a raised surface")
    recess = rim_supported and rim.radial_step >= config.radial_step_floor and (
        rim.radial_signed_consensus >= config.radial_agreement and rim.center_minus_context < 0)
    if recess:
        empty.append("coherent outward intensity step with darker interior")
    if rim_supported and not textured and edge_density < .08:
        empty.append("low interior texture and edge density")
    occupied_vote = textured and (polygonal or rim_supported)
    empty_vote = recess and not textured and not polygonal and edge_density < .08
    result["reason"] = "conflicting_or_insufficient_complementary_cues"
    if occupied_vote != empty_vote and not (occupied_vote and recess):
        result["occupancy"] = "OCCUPIED" if occupied_vote else "EMPTY"
        result["reason"] = "complementary_appearance_cues"
    return result
