"""Display-only CAD overlays and contact sheets."""

import colorsys
from collections.abc import Iterable

import cv2

from PIL import Image, ImageColor, ImageDraw, ImageFont
import numpy as np

from .components import BinaryMask, ComponentReference, Pixels, Point, component_contours
from .projection import ProjectedComponent
from .registration import Correspondence, Matrix, resize_coordinates

BACKGROUND = (24, 28, 39)


def component_color(stencil: int) -> tuple[int, int, int]:
    """Map a stencil ID to an RGB display color independent of inspection status."""
    rgb = colorsys.hsv_to_rgb((0.62 + stencil * 0.61803398875) % 1, 0.62, 1)
    return tuple(round(channel * 255) for channel in rgb)


def display_size(size: Point, max_side: int | None) -> Point:
    if max_side is None:
        return size
    if max_side < 1:
        raise ValueError("Visualization maximum side must be positive")
    scale = min(1.0, max_side / max(size))
    return tuple(max(1, round(dimension * scale)) for dimension in size)


def cad_preview(cad: Pixels, max_side: int | None = None) -> Image.Image:
    image = Image.fromarray(cad)
    size = display_size(image.size, max_side)
    if size != image.size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    if image.mode == "RGBA":
        background = Image.new("RGB", size, BACKGROUND)
        background.paste(image, mask=image.getchannel("A"))
        return background
    return image.copy()


def mask_preview(mask_rgb: Pixels, max_side: int | None = None) -> Image.Image:
    """Use nearest-neighbor display sampling of verified stencil IDs before coloring."""
    labels = Image.fromarray(mask_rgb[:, :, 0])
    size = display_size(labels.size, max_side)
    if size != labels.size:
        labels = labels.resize(size, Image.Resampling.NEAREST)
    palette = [BACKGROUND] + [component_color(value) for value in range(1, 256)]
    labels.putpalette([channel for color in palette for channel in color])
    return labels.convert("RGB")


def _project(x: int, y: int, source: Point, target: Point) -> Point:
    return min(target[0] - 1, x * target[0] // source[0]), min(target[1] - 1, y * target[1] // source[1])


def draw_contours(canvas: Image.Image, reference: ComponentReference) -> None:
    if reference.mask_crop is None or reference.crop_origin_xy is None:
        return
    draw = ImageDraw.Draw(canvas)
    color = component_color(reference.definition.stencil_value)
    for contour in component_contours(reference.mask_crop, reference.crop_origin_xy):
        points = [_project(int(x), int(y), reference.image_size_wh, canvas.size)
                  for x, y in contour[:, 0]]
        if len(points) == 1:
            draw.point(points[0], fill=color)
        else:
            draw.line([*points, points[0]], fill=color, width=1)


def draw_box(canvas: Image.Image, reference: ComponentReference, labels: bool = False) -> None:
    if reference.bbox_xyxy_exclusive is None:
        return
    x0, y0, x1, y1 = reference.bbox_xyxy_exclusive
    start = _project(x0, y0, reference.image_size_wh, canvas.size)
    stop = _project(x1 - 1, y1 - 1, reference.image_size_wh, canvas.size)
    draw = ImageDraw.Draw(canvas)
    value = reference.definition.stencil_value
    color = component_color(value)
    draw.rectangle([start, stop], outline=color, width=1)
    if labels:
        font = ImageFont.load_default(size=12)
        draw.text(start, str(value), font=font, fill=color, stroke_width=2, stroke_fill="black")


def contact_tile(reference: ComponentReference) -> Image.Image | None:
    if reference.cad_crop is None:
        return None
    width, height = 224, 158
    tile = Image.new("RGB", (width, height), "#282e3c")
    image = cad_preview(reference.cad_crop, 122)
    # Enlarge small photo previews for display, independently of crop export.
    if max(image.size) < 40:
        scale = 40 / max(image.size)
        image = image.resize(tuple(max(1, round(n * scale)) for n in image.size), Image.Resampling.NEAREST)
    tile.paste(image, ((width - image.width) // 2, (126 - image.height) // 2))
    part = reference.definition
    label = f"{part.stencil_value:03d}  {part.name}"
    draw = ImageDraw.Draw(tile)
    font = ImageFont.load_default(size=12)
    if draw.textlength(label, font=font) > width - 24:
        label = label[:36] + "?"
        while draw.textlength(label, font=font) > width - 24:
            label = label[:-2] + "?"
    draw.rectangle((8, 136, 15, 143), fill=component_color(part.stencil_value))
    draw.text((22, 132), label, fill=ImageColor.getrgb("#f3f4f8"), font=font)
    return tile


def contact_sheet(tiles: list[Image.Image]) -> Image.Image:
    if not tiles:
        sheet = Image.new("RGB", (320, 72), BACKGROUND)
        ImageDraw.Draw(sheet).text((16, 24), "No visible CAD regions", fill="white")
        return sheet
    columns = min(4, len(tiles))
    rows = (len(tiles) + columns - 1) // columns
    width, height = tiles[0].size
    gap = 8
    sheet = Image.new("RGB", (columns * (width + gap) + gap, rows * (height + gap) + gap), BACKGROUND)
    for index, tile in enumerate(tiles):
        x, y = index % columns, index // columns
        sheet.paste(tile, (x * (width + gap) + gap, y * (height + gap) + gap))
    return sheet



def title_panel(image: Image.Image, title: str) -> Image.Image:
    panel = Image.new("RGB", (image.width, image.height + 28), BACKGROUND)
    panel.paste(image, (0, 28))
    ImageDraw.Draw(panel).text((8, 6), title, fill="#f1f3f8", font=ImageFont.load_default(size=13))
    return panel


def registration_comparison(cad: Pixels, real: Pixels, max_side: int) -> Image.Image:
    left = title_panel(cad_preview(cad, max_side // 2), "CAD reference")
    right = title_panel(cad_preview(real, max_side // 2), "Real photograph")
    panel = Image.new("RGB", (left.width + right.width + 8, max(left.height, right.height)), BACKGROUND)
    panel.paste(left, (0, 0))
    panel.paste(right, (left.width + 8, 0))
    return panel


def correspondence_preview(
    cad: Pixels, real: Pixels, max_side: int, matches: tuple[Correspondence, ...],
    inliers: tuple[int, ...] = (), *, title: str, inliers_only: bool = False,
    held_out: tuple[Correspondence, ...] = (),
) -> Image.Image:
    panel = registration_comparison(cad, real, max_side)
    source_size, target_size = cad.shape[1::-1], real.shape[1::-1]
    left, right = display_size(source_size, max_side // 2), display_size(target_size, max_side // 2)
    draw = ImageDraw.Draw(panel)
    accepted = set(inliers)
    points = [(row, "#62dded" if index in accepted else "#ac91f0")
              for index, row in enumerate(matches) if not inliers_only or index in accepted]
    points += [(row, "#ffc266") for row in held_out]
    for row, color in points[:160]:
        a = _project(*map(int, row.cad), source_size, left)
        b = _project(*map(int, row.real), target_size, right)
        ax, ay = a[0], a[1] + 28
        bx, by = b[0] + left[0] + 8, b[1] + 28
        draw.line((ax, ay, bx, by), fill=color)
        for x, y in ((ax, ay), (bx, by)):
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
    return title_panel(panel, title)


def registered_previews(
    cad: Pixels, real: Pixels, foreground: BinaryMask, matrix: Matrix,
    max_side: int | None, title: str,
) -> tuple[Image.Image, Image.Image]:
    source = cad_preview(cad, max_side)
    target = cad_preview(real, max_side)
    cad_scale = resize_coordinates(cad.shape[1::-1], source.size)
    real_scale = resize_coordinates(real.shape[1::-1], target.size)
    displayed = real_scale @ matrix @ np.linalg.inv(cad_scale)
    cad_rgb, photo = np.asarray(source), np.asarray(target)
    warped = cv2.warpPerspective(cad_rgb, displayed, target.size)
    source_support = cv2.resize(foreground.astype(np.uint8), source.size,
                                interpolation=cv2.INTER_NEAREST)
    support = cv2.warpPerspective(source_support, displayed, target.size,
                                  flags=cv2.INTER_NEAREST) != 0
    blended = photo.copy()
    blended[support] = cv2.addWeighted(photo, .55, warped, .45, 0)[support]
    edge_overlay = (photo * .56).astype(np.uint8)
    photo_edges = cv2.Canny(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY), 40, 110) != 0
    cad_edges = cv2.Canny(cv2.cvtColor(cad_rgb, cv2.COLOR_RGB2GRAY), 40, 110)
    warp_edges = cv2.warpPerspective(cad_edges, displayed, target.size,
                                     flags=cv2.INTER_NEAREST) != 0
    edge_overlay[photo_edges] = (110, 218, 248)
    edge_overlay[warp_edges] = (255, 184, 88)
    edge_overlay[photo_edges & warp_edges] = (250, 250, 250)
    return title_panel(Image.fromarray(blended), title), title_panel(
        Image.fromarray(edge_overlay), f"{title} | photo cyan / CAD amber")


def draw_projected(
    contours: Image.Image, boxes: Image.Image, projected: ProjectedComponent,
) -> None:
    if projected.mask_crop is None:
        return
    color = component_color(projected.reference_stencil)
    draw = ImageDraw.Draw(contours)
    for path in component_contours(projected.mask_crop, projected.origin_xy):
        points = [_project(int(x), int(y), projected.real_size_wh, contours.size)
                  for x, y in path[:, 0]]
        if len(points) == 1:
            draw.point(points[0], fill=color)
        else:
            draw.line([*points, points[0]], fill=color)
    x0, y0, x1, y1 = projected.bbox_xyxy_exclusive
    bounds = [_project(x0, y0, projected.real_size_wh, boxes.size),
              _project(x1 - 1, y1 - 1, projected.real_size_wh, boxes.size)]
    ImageDraw.Draw(boxes).rectangle(bounds, outline=color)


def quality_panel(lines: Iterable[str]) -> Image.Image:
    rows = list(lines)
    canvas = Image.new("RGB", (1040, 24 + 25 * len(rows)), BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    for index, line in enumerate(rows):
        draw.text((14, 10 + index * 25), line, fill="#f1f3f8", font=font)
    return canvas


# Inspection overlays use status colors only for provisional decisions.
INSPECTION_COLORS = {
    "PRESENT": "#36cd7b",
    "ABSENT": "#ef6262",
    "UNCERTAIN": "#f3bb55",
    "NOT_ASSESSABLE": "#abb4c1",
}


def draw_inspection_box(canvas, bbox, source_size, accent, label=None):
    if bbox is None:
        return
    x0, y0, x1, y1 = bbox
    a = _project(x0, y0, source_size, canvas.size)
    b = _project(x1-1, y1-1, source_size, canvas.size)
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([a, b], outline=accent, width=2)
    if label:
        draw.text((a[0]+2, a[1]+2), label, font=ImageFont.load_default(size=12), fill=accent,
                  stroke_width=2, stroke_fill="black")


def evidence_tile(label, status, cad, real, mask=None):
    tile = Image.new("RGB", (300, 146), BACKGROUND)
    draw = ImageDraw.Draw(tile)
    accent = INSPECTION_COLORS[status]
    draw.text((8, 5), label[:42], fill="#ffffff", font=ImageFont.load_default(size=12))
    draw.text((8, 121), status, fill=accent, font=ImageFont.load_default(size=12))
    for idx, values in enumerate((cad, real)):
        if values is None:
            continue
        image = cad_preview(values, 112)
        tile.paste(image, (idx*148 + (148 - image.width)//2, 22 + (94 - image.height)//2))
    if mask is not None and not mask.any():
        draw.text((155, 121), "No valid support", fill="#c6cddb")
    return tile


def edge_tile(label, cad, photo, valid):
    def view(image, support=None):
        gray = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY if image.shape[2] == 4 else cv2.COLOR_RGB2GRAY)
        if support is not None:
            gray = np.where(support, gray, 0).astype(np.uint8)
        if min(gray.shape) < 3:
            return np.repeat(gray[:, :, None], 3, axis=2)
        edges = cv2.Canny(gray, 35, 95) != 0
        if support is not None:
            edges &= cv2.erode(support.astype(np.uint8), np.ones((5,5), dtype=np.uint8)) != 0
        result = np.repeat((gray//5)[:, :, None], 3, axis=2)
        result[edges] = (116, 222, 247)
        return result

    tile = evidence_tile(label, "UNCERTAIN", view(cad), view(photo, valid))
    ImageDraw.Draw(tile).rectangle((0, 117, tile.width-1, tile.height-1), fill=BACKGROUND)
    ImageDraw.Draw(tile).text((8, 121), "CAD edges  /  photo edges", fill="white")
    return tile


def change_heatmap(real, change, max_side=1300):
    canvas = cad_preview(real, max_side)
    if change.changes is None:
        return title_panel(canvas, "Photo change unavailable | " + change.alignment.reason)
    photo = np.asarray(canvas).copy()
    changed = cv2.resize(change.changes.astype(np.uint8), canvas.size, interpolation=cv2.INTER_NEAREST) != 0
    valid = cv2.resize(change.valid.astype(np.uint8), canvas.size, interpolation=cv2.INTER_NEAREST) != 0
    heat = cv2.resize(change.intensity_difference, canvas.size, interpolation=cv2.INTER_AREA)
    colors = cv2.applyColorMap(heat, cv2.COLORMAP_INFERNO)[:, :, ::-1]
    photo[changed] = (.35*photo[changed]+.65*colors[changed]).astype(np.uint8)
    photo[~valid] = (104, 127, 181)
    return title_panel(Image.fromarray(photo), "Localized appearance difference | blue: invalid alpha")
