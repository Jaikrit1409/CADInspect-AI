import numpy as np

from cadinspect.components import CropPadding, extract_components
from cadinspect.schemas import ComponentDefinition
from cadinspect.visualization import (
    BACKGROUND, cad_preview, component_color, contact_sheet, contact_tile,
    draw_box, draw_contours, mask_preview,
)


def test_color_is_stable_and_encodes_stencil_id():
    baseline = {value: component_color(value) for value in range(1, 33)}
    assert baseline == {value: component_color(value) for value in reversed(range(1, 33))}
    assert len(set(baseline.values())) == 32
    assert BACKGROUND not in baseline.values()


def test_display_dimensions_and_overlay_geometry():
    cad = np.zeros((8, 12, 4), dtype=np.uint8)
    mask = np.zeros((8, 12, 3), dtype=np.uint8)
    mask[2, 4, 0] = 9
    reference, = extract_components("a", cad, mask, [ComponentDefinition(0, "plate", 9)], CropPadding())
    contours = cad_preview(cad, 6)
    boxes = contours.copy()
    draw_contours(contours, reference)
    draw_box(boxes, reference)
    assert contours.size == boxes.size == (6, 4)
    assert contours.getpixel((2, 1)) == boxes.getpixel((2, 1)) == component_color(9)
    assert mask_preview(mask, 6).size == (6, 4)
    full = mask_preview(mask)
    assert full.getpixel((4, 2)) == component_color(9)
    assert full.getpixel((0, 0)) == BACKGROUND
    assert contact_sheet([contact_tile(reference)]).size == (240, 174)
    assert contact_sheet([]).size == (320, 72)
