"""Native display of saved Step 7D.3 inspection records."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from .components import BinaryMask, Box, Pixels, Point, stencil_region
from .registration import alpha_valid
from .visualization import BACKGROUND, INSPECTION_COLORS


@dataclass(frozen=True)
class OverlayOptions:
    opacity: float = 0.65
    contour_thickness: int = 2
    labels: bool = True

    def __post_init__(self):
        if not 0 <= self.opacity <= 1:
            raise ValueError("Opacity must be in [0, 1]")
        if type(self.contour_thickness) is not int or self.contour_thickness < 1:
            raise ValueError("Contour thickness must be a positive integer")


@dataclass(frozen=True)
class LegendEntry:
    component_id: str
    status: str
    geometry: tuple[str, ...]


@dataclass(frozen=True)
class InspectionOverlay:
    image: Image.Image
    components: tuple[LegendEntry, ...]
    photograph: bool

    def legend(self, title: str = "Inspection overlay") -> Image.Image:
        """Return a separate legend so the overlay retains the native image size."""
        lines = [(title, "white")]
        lines.extend((status, color) for status, color in INSPECTION_COLORS.items())
        if self.photograph:
            lines.extend((line, "white") for line in (
                "Outline = expected projection (ABSENT shows the expected missing part)",
                "Square = expected site   + = observed structural candidate",
                "Candidate markers represent tentative evidence",
                "Outline with + = saved observed component contour",
                "Diamond = plausible location   ? = uncertain",
            ))
        else:
            lines.append(("Tint and inner contour = original CAD stencil   ? = uncertain", "white"))
        lines.extend(
            (f"{entry.component_id}  |  {entry.status}  |  {', '.join(entry.geometry)}",
             INSPECTION_COLORS[entry.status])
            for entry in self.components
        )
        font = ImageFont.load_default(size=15)
        width = max(round(font.getlength(line) + 0.5) for line, _ in lines) + 28
        panel = Image.new("RGB", (width, 24 + 22 * len(lines)), BACKGROUND)
        draw = ImageDraw.Draw(panel)
        for index, (line, color) in enumerate(lines):
            draw.text((14, 10 + 22 * index), line, fill=color, font=font)
        return panel


def _records(records: Iterable[dict], group: str) -> list[dict]:
    rows = sorted(records, key=lambda row: row["component_id"])
    if len({row[group] for row in rows}) > 1:
        raise ValueError(f"An overlay requires records from the same {group}")
    if len({row["stencil_value"] for row in rows}) != len(rows):
        raise ValueError("An overlay requires unique stencil values")
    return rows


class _Canvas:
    def __init__(self, image: Pixels, options: OverlayOptions):
        if (image.ndim != 3 or image.shape[2] not in (3, 4) or image.dtype != np.uint8
                or min(image.shape[:2]) == 0):
            raise ValueError("Overlay image must be a nonempty uint8 RGB or RGBA array")
        self.options = options
        self.pixels = image.copy()
        self.valid = alpha_valid(image)
        self.size = image.shape[1::-1]
        self.labels: list[tuple[Point, str, tuple[int, int, int]]] = []

    def paint(self, mask: BinaryMask, origin: Point, color: tuple[int, int, int],
              opacity: float) -> Point | None:
        x, y = origin
        h, w = mask.shape
        if x < 0 or y < 0 or x + w > self.size[0] or y + h > self.size[1]:
            raise ValueError("Overlay crop is outside the native image")
        if self.valid is not None:
            mask = mask & self.valid[y:y+h, x:x+w]
        if not mask.any():
            return None
        target = self.pixels[y:y+h, x:x+w, :3]
        if opacity:
            ramp = np.arange(256) * (1 - opacity)
            palette = np.rint(ramp[:, None] + np.asarray(color) * opacity).astype(np.uint8)
            target[mask] = palette[target[mask], np.arange(3)]
        first_y = int(mask.any(axis=1).argmax())
        return x + int(mask[first_y].argmax()), y + first_y

    def contour(self, mask: BinaryMask, origin: Point, color, *, fill=False):
        thickness = self.options.contour_thickness
        # An inner contour keeps every changed geometry pixel inside its original support.
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * thickness + 1,) * 2)
        interior = cv2.erode(mask.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT,
                             borderValue=0).astype(bool)
        if fill:
            self.paint(interior, origin, color, self.options.opacity * 0.45)
        return self.paint(mask & ~interior, origin, color, self.options.opacity)

    def point(self, position, shape, color):
        if position is None:
            return None
        x, y = map(round, position)
        w, h = self.size
        if not (0 <= x < w and 0 <= y < h) or (self.valid is not None and not self.valid[y, x]):
            return None
        radius = 5 + self.options.contour_thickness + (3 if shape == "observed" else 0)
        side = radius * 2 + 1
        marker = Image.new("1", (side, side))
        draw = ImageDraw.Draw(marker)
        width = self.options.contour_thickness
        end = side - 1
        if shape == "alternative":
            draw.polygon(((radius, 0), (end, radius), (radius, end), (0, radius)),
                         outline=1, width=width)
        elif shape == "observed":
            draw.line((0, radius, end, radius), fill=1, width=width)
            draw.line((radius, 0, radius, end), fill=1, width=width)
        else:
            draw.rectangle((0, 0, end, end), outline=1, width=width)
        left, top = max(0, x-radius), max(0, y-radius)
        crop = marker.crop((left-x+radius, top-y+radius,
                            min(w, x+radius+1)-x+radius, min(h, y+radius+1)-y+radius))
        mask = np.asarray(crop)
        if shape == "observed":
            # Keep the cross legible when it touches a nearby alternative diamond.
            border = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)).astype(bool)
            self.paint(border & ~mask, (left, top), BACKGROUND, self.options.opacity)
        return self.paint(mask, (left, top), color, self.options.opacity)

    def finish(self, entries, photograph):
        image = Image.fromarray(self.pixels)
        if self.options.labels and self.labels and self.options.opacity:
            draw = ImageDraw.Draw(image)
            font = ImageFont.load_default(size=14)
            used = []
            for (x, y), label, color in self.labels:
                x0, y0, x1, y1 = draw.textbbox((0, 0), label, font=font, stroke_width=1)
                width, height = x1-x0, y1-y0
                if width > image.width:
                    continue
                left = max(0, min(x + 4, image.width - width))
                for top in (y - height - 4, y + 4, y + height + 8, y - 2*height - 8):
                    if top < 0 or top + height > image.height:
                        continue
                    right, bottom = left + width, top + height
                    if self.valid is not None and not self.valid[top:bottom, left:right].all():
                        continue
                    if any(left < r and right > l and top < b and bottom > t for l, t, r, b in used):
                        continue
                    draw.text((left - x0, top - y0), label, fill=color, font=font,
                              stroke_width=1, stroke_fill="black")
                    used.append((left, top, right, bottom))
                    break
        return InspectionOverlay(image, tuple(entries), photograph)


def _entry(canvas, row, geometry, anchor, color):
    status = row["final_status"]
    identifier = row["component_id"]
    if anchor is not None:
        label = f"{identifier} ?" if status == "UNCERTAIN" else identifier
        canvas.labels.append((anchor, label, color))
    return LegendEntry(identifier, status, tuple(geometry))


def render_cad_overlay(cad: Pixels, stencil_rgb: Pixels, records: Iterable[dict], *,
                       options: OverlayOptions = OverlayOptions()) -> InspectionOverlay:
    """Render one photo's inspection decisions on its original CAD image and stencil BMP."""
    canvas = _Canvas(cad, options)
    if stencil_rgb.shape != (*cad.shape[:2], 3) or stencil_rgb.dtype != np.uint8:
        raise ValueError("Native CAD and original RGB stencil dimensions must match")
    entries = []
    for row in _records(records, "photo_id"):
        color = ImageColor.getrgb(INSPECTION_COLORS[row["final_status"]])
        anchor = None
        if row["cad_geometry"]["area_px"]:
            mask = stencil_region(stencil_rgb, row["stencil_value"])
            x, y, w, h = cv2.boundingRect(mask.view(np.uint8))
            if w:
                anchor = canvas.contour(mask[y:y+h, x:x+w], (x, y), color, fill=True)
        geometry = ("original stencil",) if anchor else (_missing_geometry(row),)
        entries.append(_entry(canvas, row, geometry, anchor, color))
    return canvas.finish(entries, photograph=False)


def _missing_geometry(row):
    return "zero CAD area" if not row["cad_geometry"]["area_px"] else "no drawable geometry"


def _projection_mask(row, workspace: Path, size: Point):
    projected = row["projected_geometry"]
    if projected is None or not projected["area_px"]:
        return None
    if tuple(projected["real_size_wh"]) != size or projected["reference_stencil"] != row["stencil_value"]:
        raise ValueError("Saved projection does not match the photograph dimensions or stencil")
    x, y, right, bottom = projected["bbox_xyxy_exclusive"]
    if not (0 <= x < right <= size[0] and 0 <= y < bottom <= size[1]):
        raise ValueError("Saved projection bounds are outside the native photograph")
    shape = (bottom - y, right - x)
    if projected["mask_path"] is None:
        return np.ones(shape, dtype=bool), (x, y), "expected projection bounds"
    source = workspace / row["evidence_provenance"]["projection"]
    with Image.open(source.parent / projected["mask_path"]) as image:
        mask = np.asarray(image.convert("L")) != 0
    if mask.shape != shape or tuple(projected["origin_xy"]) != (x, y):
        raise ValueError("Saved projection mask does not match the native bounds")
    return mask, (x, y), "expected projection"


def _alternative_sites(location, match):
    saved = location.get("alternatives") or {}
    points = [*saved.get("identity", []), *saved.get("global", [])]
    points.extend(saved.get(key) for key in ("local", "guarded_identity", "guarded_global"))
    if match.get("ambiguous"):
        for key in ("best", "runner_up"):
            candidate = match.get(key)
            if candidate is not None:
                x, y, right, bottom = candidate["bbox"]
                points.append(((x + right - 1) / 2, (y + bottom - 1) / 2))
    return sorted({tuple(map(round, point)) for point in points if point is not None})


def _observed_outline(canvas, row, center, color):
    """Draw the saved photo contour only when it identifies the corroborated component."""
    if not (row["identity_evidence"] or {}).get("expected_component_supported"):
        return None
    evidence = row["occupancy_evidence"] or {}
    initial = evidence.get("initial_probe") or {}
    if "crop_bounds" not in initial:
        return None
    x, y, right, bottom = initial["crop_bounds"]
    local_center = (center[0] - x, center[1] - y)
    candidates = (evidence.get("structural_search") or {}).get("component_candidates", [])
    contours = [candidate["contour"]["outline_xy"] for candidate in candidates
                if np.allclose(candidate["contour"]["center_xy"], local_center, rtol=0, atol=1e-6)]
    if len(contours) != 1 or not contours[0]:
        return None
    mask = np.zeros((bottom-y, right-x), dtype=np.uint8)
    cv2.polylines(mask, [np.asarray(contours[0], dtype=np.int32)], isClosed=True, color=1,
                  thickness=canvas.options.contour_thickness)
    return canvas.paint(mask.view(np.bool_), (x, y), color, canvas.options.opacity)


def render_photo_overlay(photo: Pixels, records: Iterable[dict], *, workspace: Path,
                         options: OverlayOptions = OverlayOptions()) -> InspectionOverlay:
    """Render one native photograph using saved projections and candidate evidence."""
    canvas = _Canvas(photo, options)
    entries = []
    for row in _records(records, "photo_id"):
        if tuple(row["image_size_wh"]) != canvas.size:
            raise ValueError("Record dimensions do not match the native photograph")
        color = ImageColor.getrgb(INSPECTION_COLORS[row["final_status"]])
        geometry = []
        anchor = None
        if row["cad_geometry"]["area_px"]:
            projection = _projection_mask(row, workspace, canvas.size)
            if projection is not None:
                mask, origin, description = projection
                anchor = canvas.contour(mask, origin, color)
                if anchor is not None:
                    geometry.append(description)
            location = row["localization"]
            match = row["evidence_provenance"].get("classical_match") or {}
            markers = []
            if location["ambiguous"] or match.get("ambiguous"):
                markers.extend((pt, "alternative", "plausible locations")
                               for pt in _alternative_sites(location, match))
            else:
                markers.append((location["center_xy"], "expected", "expected site"))
            # Classical alternatives and a separate guarded structural observation can coexist.
            if not location["ambiguous"] and row["final_status"] != "ABSENT":
                markers.append((location.get("corroborated_candidate_xy"), "observed",
                                "observed structural candidate"))
            for point, shape, description in markers:
                position = canvas.point(point, shape, color)
                if position is not None:
                    anchor = anchor or position
                    if description not in geometry:
                        geometry.append(description)
                    if shape == "observed" and _observed_outline(canvas, row, point, color) is not None:
                        geometry.append("observed component contour")
        entries.append(_entry(canvas, row, geometry or [_missing_geometry(row)], anchor, color))
    return canvas.finish(entries, photograph=True)
