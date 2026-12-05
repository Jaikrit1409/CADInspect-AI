"""Prepare local PNG evidence without changing the native Step 5 crops."""

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from .config import resolve_input


BACKGROUND = (25, 31, 42)
TARGET = (110, 223, 244)
INVALID = (133, 80, 155)


@dataclass(frozen=True)
class PreparedInputs:
    layout: str
    max_side: int
    images: tuple[bytes, ...]
    sha256: tuple[str, ...]
    native_sha256: dict[str, str]
    native_sizes: dict[str, tuple[int, int]]
    input_sizes: tuple[tuple[int, int], ...]
    invalid_fraction: float
    comparison: bytes
    target_overlay: bool


def png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def fit_native(image, max_side):
    if max_side < 32:
        raise ValueError("Image input maximum side must be at least 32 pixels")
    image = image.copy()
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return image


def _flat(image):
    if image.mode == "RGBA":
        result = Image.new("RGB", image.size, BACKGROUND)
        result.paste(image, mask=image.getchannel("A"))
        return result
    return image.convert("RGB")


def _scaled_mask(mask, size):
    return mask.convert("L").resize(size, Image.Resampling.BOX).point(lambda x: 255 if x > 0 else 0)


def _corners(image, box):
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(image)
    length = min(10, max(2, min(x1-x0, y1-y0)//3))
    for x, y, dx, dy in ((x0,y0,1,1),(x1-1,y0,-1,1),(x0,y1-1,1,-1),(x1-1,y1-1,-1,-1)):
        draw.line((x+length*dx,y,x,y,x,y+length*dy), fill=TARGET, width=1)


def labeled_pair(cad, real):
    gutter, header = 8, 25
    out = Image.new("RGB", (cad.width + real.width + gutter, max(cad.height, real.height) + header), BACKGROUND)
    out.paste(cad, (0, header))
    out.paste(real, (cad.width+gutter, header))
    draw = ImageDraw.Draw(out)
    draw.text((5, 5), "CAD reference", fill="white")
    draw.text((cad.width+gutter+5, 5), "Photo search region", fill="white")
    return out


def prepare_inputs(folder: Path, row: dict, stencil, *, max_side=512, layout="separate", target_overlay=True):
    if layout not in {"separate", "side_by_side"}:
        raise ValueError(f"Unknown AI input layout: {layout}")
    roles = ("cad_reference", "real_context", "valid_alpha", "expected_mask")
    assets, hashes = {}, {}
    for role in roles:
        path = resolve_input(folder.resolve(), Path(row["artifacts"][role]))
        data = path.read_bytes()
        hashes[role] = hashlib.sha256(data).hexdigest()
        with Image.open(BytesIO(data)) as source:
            assets[role] = source.copy()

    cad_native, photo_native = assets["cad_reference"], assets["real_context"]
    valid = assets["valid_alpha"].convert("1")
    expected = assets["expected_mask"].convert("1")
    if valid.size != photo_native.size:
        raise ValueError("Validity mask must share the photo crop dimensions")
    x0, y0, x1, y1 = row["expected_bbox"]
    rx, ry, r1, r2 = row["search_bbox"]
    if (expected.size != (x1-x0,y1-y0) or photo_native.size != (r1-rx,r2-ry)
            or not (rx <= x0 < x1 <= r1 and ry <= y0 < y1 <= r2)):
        raise ValueError("Expected region is inconsistent with the native search crop")
    ox, oy = row["cad_crop_origin_xy"]
    w, h = cad_native.size
    if not (0 <= ox < ox+w <= stencil.shape[1] and 0 <= oy < oy+h <= stencil.shape[0]):
        raise ValueError("CAD crop extends outside its stencil")
    mask = Image.fromarray(stencil[oy:oy+h, ox:ox+w, 0] == row["stencil_value"])
    if mask.histogram()[255] != row["cad_area_px"]:
        raise ValueError("Original stencil crop area does not match the indexed component")
    hashes["derived_cad_mask"] = hashlib.sha256(png_bytes(mask)).hexdigest()
    cad, photo = fit_native(_flat(cad_native), max_side), fit_native(_flat(photo_native), max_side)
    invalid = ImageChops.invert(valid.convert("L"))
    invalid_small = _scaled_mask(invalid, photo.size)
    photo.paste(INVALID, (0, 0, *photo.size), invalid_small)
    if target_overlay:
        cad_region = _scaled_mask(mask, cad.size)
        boundary = ImageChops.subtract(cad_region.filter(ImageFilter.MaxFilter(3)), cad_region.filter(ImageFilter.MinFilter(3)))
        cad.paste(TARGET, (0, 0, *cad.size), boundary.point(lambda x: x//2))
        if cad_region.getbbox() is None:
            x, y, u, v = mask.getbbox()
            _corners(cad, (x*cad.width//w,y*cad.height//h,
                           min(cad.width,max(x*cad.width//w+1,(u*cad.width+w-1)//w)),
                           min(cad.height,max(y*cad.height//h+1,(v*cad.height+h-1)//h))))
        sx, sy = photo.width / photo_native.width, photo.height / photo_native.height
        _corners(photo, (int((x0-rx)*sx), int((y0-ry)*sy),
                         min(photo.width, max(int((x0-rx)*sx)+1, round((x1-rx)*sx))),
                         min(photo.height, max(int((y0-ry)*sy)+1, round((y1-ry)*sy)))))
    comparison = labeled_pair(cad, photo)
    rendered = (cad, photo) if layout == "separate" else (comparison,)
    images = tuple(png_bytes(image) for image in rendered)
    return PreparedInputs(layout, max_side, images, tuple(hashlib.sha256(data).hexdigest() for data in images),
                          hashes, {role: asset.size for role, asset in assets.items()},
                          tuple(image.size for image in rendered), invalid.histogram()[255]/(valid.width*valid.height),
                          png_bytes(comparison), target_overlay)
