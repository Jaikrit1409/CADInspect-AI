"""Display-only CAD overlays and contact sheets."""

import colorsys

from PIL import Image, ImageColor, ImageDraw, ImageFont
import numpy as np

from .components import ComponentReference, Pixels, Point, component_contours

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
