"""Native stencil geometry and observed contour measurements."""

from dataclasses import dataclass

import cv2
import numpy as np

from .components import Box, Region, connected_regions, mask_bbox, mask_centroid


@dataclass(frozen=True)
class StencilGeometry:
    area_px: int
    bbox: Box | None
    centroid_xy: tuple[float, float] | None
    regions: tuple[Region, ...]
    dominant_fraction: float


@dataclass(frozen=True)
class ContourCue:
    bbox: Box
    center_xy: tuple[float, float]
    diameter_px: float
    axis_ratio: float
    circularity: float
    vertices: int
    convex: bool
    outline_xy: tuple[tuple[int, int], ...]
    valid_fraction: float
    dark_center_contrast: float | None

    @property
    def polygonal(self) -> bool:
        return self.convex and 5 <= self.vertices <= 7


def describe_stencil(mask):
    area = int(np.count_nonzero(mask))
    regions = connected_regions(mask)
    return StencilGeometry(area, mask_bbox(mask), mask_centroid(mask), regions,
                           max((row.area_px for row in regions), default=0)/area if area else 0.)


def _center_contrast(gray, valid, center, radius):
    x, y = center
    height, width = gray.shape
    left, right = max(0, int(x-1.5*radius)), min(width, int(x+1.5*radius)+2)
    top, bottom = max(0, int(y-1.5*radius)), min(height, int(y+1.5*radius)+2)
    yy, xx = np.ogrid[top:bottom, left:right]
    radial = ((xx-x)**2 + (yy-y)**2)/radius**2
    windows = ((radial <= .50**2), ((radial >= 1.05**2) & (radial <= 1.40**2)))
    medians = []
    for window in windows:
        support = window & valid[top:bottom, left:right]
        if support.sum() < 4 or support.sum() < .85*window.sum():
            return None
        medians.append(float(np.median(gray[top:bottom, left:right][support])))
    return medians[1] - medians[0]


def observe_contours(edges, gray, valid, min_diameter=4, max_contours=192):
    """Find closed contours, keeping alpha support and intensity sign as separate evidence."""
    contours, _ = cv2.findContours(edges.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    areas = [(cv2.contourArea(contour), index) for index, contour in enumerate(contours)]
    rows = []
    for area, index in sorted(areas, reverse=True):
        if area < max(3, .09*min_diameter**2) or len(rows) >= max_contours:
            break
        contour = contours[index]
        x, y, w, h = cv2.boundingRect(contour)
        diameter = float(np.sqrt(w*h))
        if diameter < min_diameter or min(w, h) < 3:
            continue
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0 or area/(w*h) < .28:
            continue
        polygon = cv2.approxPolyDP(contour, .032*perimeter, True)
        moments = cv2.moments(contour)
        center = (moments["m10"]/area, moments["m01"]/area)
        axis_ratio = min(w, h)/max(w, h)
        if len(contour) >= 5:
            _, axes, _ = cv2.fitEllipse(contour)
            axis_ratio = min(axes)/max(axes) if max(axes) > 0 else axis_ratio
        simplified = cv2.approxPolyDP(contour, max(.75, .006*perimeter), True)
        rows.append(ContourCue(
            (x,y,x+w,y+h), center, diameter, float(axis_ratio),
            min(1., float(4*np.pi*area/perimeter**2)), len(polygon),
            bool(cv2.isContourConvex(polygon)),
            tuple(tuple(map(int, p)) for p in simplified[:, 0]),
            float(valid[y:y+h, x:x+w].mean()),
            _center_contrast(gray, valid, center, diameter/2),
        ))
    return tuple(rows)
