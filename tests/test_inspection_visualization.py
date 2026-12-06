"""Synthetic visualization fixtures. PRESENT and ABSENT here are invented test statuses."""

from dataclasses import replace

import numpy as np
from PIL import Image
import pytest

from cadinspect.inspection_visualization import (
    OverlayOptions,
    render_cad_overlay,
    render_photo_overlay,
)


SIZE = (320, 180)
FLAT = OverlayOptions(opacity=1, contour_thickness=1, labels=False)
GREEN = (54, 205, 123)
RED = (239, 98, 98)
AMBER = (243, 187, 85)
GRAY = (171, 180, 193)


def record(stencil, status, *, area=1):
    return {
        "component_id": f"Synthetic fixture {stencil:03d}",
        "photo_id": "synthetic_fixture",
        "image_size_wh": list(SIZE),
        "stencil_value": stencil,
        "cad_geometry": {"area_px": area},
        "final_status": status,
        "projected_geometry": None,
        "localization": {"ambiguous": False, "center_xy": None, "alternatives": None},
        "evidence_provenance": {"projection": "projection/projected_components.json"},
        "identity_evidence": None,
        "occupancy_evidence": None,
    }


def set_projection(workspace, row, origin, mask):
    x, y = origin
    height, width = mask.shape
    filename = f"stencil_{row['stencil_value']:03d}_projected.png"
    folder = workspace / "projection"
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(folder / filename)
    row["projected_geometry"] = {
        "reference_stencil": row["stencil_value"],
        "real_size_wh": list(SIZE),
        "area_px": int(mask.sum()),
        "origin_xy": list(origin),
        "bbox_xyxy_exclusive": [x, y, x + width, y + height],
        "mask_path": filename,
    }


def blank(channels=3):
    return np.full((*SIZE[::-1], channels), 31, dtype=np.uint8)


def test_all_four_status_colors():
    cad = blank()
    stencil = np.zeros_like(cad)
    statuses = ["PRESENT", "ABSENT", "UNCERTAIN", "NOT_ASSESSABLE"]
    records = [record(i, status) for i, status in enumerate(statuses, 1)]
    for i in range(1, 5):
        stencil[10, i * 15, 0] = i
    rendered = render_cad_overlay(cad, stencil, records, options=FLAT)
    image = np.asarray(rendered.image)
    assert [tuple(image[10, i * 15]) for i in range(1, 5)] == [GREEN, RED, AMBER, GRAY]
    assert [entry.status for entry in rendered.components] == statuses
    palette = set(map(tuple, np.asarray(rendered.legend()).reshape(-1, 3)))
    assert all(color in palette for color in (GREEN, RED, AMBER, GRAY))


def test_exact_cad_stencil_hole_and_disconnected_regions():
    cad = blank()
    stencil = np.zeros_like(cad)
    stencil[15:30, 22:37, 0] = 1
    stencil[19:26, 26:33, 0] = 0
    stencil[71, 102, 0] = 1
    stencil[75, 102] = (1, 1, 0)
    stencil[76, 102, 0] = 2
    result = render_cad_overlay(cad, stencil, [record(1, "PRESENT", area=177)], options=FLAT)
    pixels = np.asarray(result.image)
    np.testing.assert_array_equal(np.any(pixels != cad, axis=2), (stencil == (1, 0, 0)).all(axis=2))
    assert tuple(pixels[71, 102]) == GREEN


def test_expected_projection_and_independent_observed_geometry(tmp_path):
    photo = blank()
    row = record(1, "PRESENT")
    mask = np.zeros((16, 21), dtype=bool)
    mask[:12, :12] = True
    mask[15, 20] = True
    set_projection(tmp_path, row, (20, 35), mask)
    row["localization"].update(center_xy=[48, 43], corroborated_candidate_xy=[90, 70])
    row["identity_evidence"] = {"expected_component_supported": True}
    row["occupancy_evidence"] = {
        "initial_probe": {"crop_bounds": [70, 50, 113, 93]},
        "structural_search": {"component_candidates": [{"contour": {
            "center_xy": [20, 20],
            "outline_xy": [[9, 10], [31, 10], [30, 31], [10, 30]],
        }}]},
    }
    result = render_photo_overlay(photo, [row], workspace=tmp_path, options=FLAT)
    pixels = np.asarray(result.image)
    assert tuple(pixels[35, 20]) == GREEN
    assert tuple(pixels[50, 40]) == GREEN
    assert tuple(pixels[40, 25]) == (31, 31, 31)
    assert tuple(pixels[37, 42]) == GREEN
    assert tuple(pixels[43, 48]) == (31, 31, 31)
    assert tuple(pixels[70, 90]) == GREEN
    assert tuple(pixels[60, 79]) == GREEN
    assert result.components[0].geometry == (
        "expected projection", "expected site", "observed structural candidate",
        "observed component contour",
    )
    row["final_status"] = "ABSENT"
    absent = render_photo_overlay(photo, [row], workspace=tmp_path, options=FLAT)
    assert absent.image.getpixel((20, 35)) == RED
    assert absent.image.getpixel((90, 70)) == (31, 31, 31)
    assert absent.image.getpixel((79, 60)) == (31, 31, 31)
    assert absent.components[0].geometry == ("expected projection", "expected site")


def test_ambiguous_alternatives_never_render_a_selected_center(tmp_path):
    row = record(3, "UNCERTAIN")
    row["localization"].update(
        ambiguous=True, center_xy=[120, 110], corroborated_candidate_xy=[125, 110],
        alternatives={"identity": [[45, 60], [80, 65]], "global": [[80, 65]], "local": [90, 110]},
    )
    row["evidence_provenance"]["classical_match"] = {
        "ambiguous": True, "best": {"bbox": [145, 55, 156, 66]},
        "runner_up": {"bbox": [175, 55, 186, 66]},
    }
    result = render_photo_overlay(blank(), [row], workspace=tmp_path, options=FLAT)
    for x, y in ((45, 60), (80, 65), (90, 110), (150, 60), (180, 60)):
        assert result.image.getpixel((x, y-6)) == AMBER
        assert result.image.getpixel((x, y)) == (31, 31, 31)
    assert np.asarray(result.image)[100:121, 110:135].max() == 31
    assert result.components[0].geometry == ("plausible locations",)


def test_classical_alternatives_can_coexist_with_observed_structural_candidate(tmp_path):
    row = record(1, "UNCERTAIN")
    row["localization"].update(center_xy=[80, 40], corroborated_candidate_xy=[105, 70])
    row["evidence_provenance"]["classical_match"] = {
        "ambiguous": True, "best": {"bbox": [25, 25, 36, 36]},
        "runner_up": {"bbox": [45, 25, 56, 36]},
    }
    result = render_photo_overlay(blank(), [row], workspace=tmp_path, options=FLAT)
    assert result.components[0].geometry == ("plausible locations", "observed structural candidate")
    assert result.image.getpixel((105, 70)) == AMBER
    assert result.image.getpixel((30, 24)) == AMBER
    assert result.image.getpixel((50, 24)) == AMBER
    assert result.image.getpixel((80, 34)) == (31, 31, 31)


def test_zero_area_is_kept_in_both_summaries_without_geometry(tmp_path):
    image = blank()
    row = record(4, "NOT_ASSESSABLE", area=0)
    row["localization"]["center_xy"] = [65, 42]
    stencil = np.zeros_like(image)
    stencil[42, 65, 0] = 4
    cad = render_cad_overlay(image, stencil, [row], options=FLAT)
    photo = render_photo_overlay(image, [row], workspace=tmp_path, options=FLAT)
    for result in (cad, photo):
        np.testing.assert_array_equal(np.asarray(result.image), image)
        assert result.components[0].component_id == row["component_id"]
        assert result.components[0].status == "NOT_ASSESSABLE"
        assert result.components[0].geometry == ("zero CAD area",)


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_native_dimensions_alpha_and_original_image_immutability(tmp_path, mode):
    image = blank(len(mode))
    stencil = np.zeros((*SIZE[::-1], 3), dtype=np.uint8)
    stencil[20:45, 30:55, 0] = 1
    if mode == "RGBA":
        image[..., 3] = 255
        image[22:29, 30:55, 3] = 0
        image[29:31, 30:55, 3] = 254
    original = image.copy()
    original_stencil = stencil.copy()
    row = record(1, "PRESENT")
    set_projection(tmp_path, row, (30, 20), np.ones((25, 25), dtype=bool))
    config = replace(FLAT, labels=True, contour_thickness=3)
    cad = render_cad_overlay(image, stencil, [row], options=config)
    photo = render_photo_overlay(image, [row], workspace=tmp_path, options=config)
    for result in (cad, photo):
        assert result.image.size == SIZE
        assert result.image.mode == mode
        pixels = np.asarray(result.image)
        assert tuple(pixels[20, 30, :3]) == GREEN
        if mode == "RGBA":
            invalid = original[..., 3] != 255
            np.testing.assert_array_equal(pixels[invalid], original[invalid])
            np.testing.assert_array_equal(pixels[..., 3], original[..., 3])
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(stencil, original_stencil)


def test_deterministic_overlays_and_legends(tmp_path):
    image = blank()
    stencil = np.zeros_like(image)
    stencil[28:50, 30:55, 0] = 1
    stencil[100:122, 150:175, 0] = 2
    records = [record(1, "PRESENT"), record(2, "ABSENT")]
    for row in records:
        set_projection(tmp_path, row, (30, 35), np.ones((24, 25), dtype=bool))
    for render in (
        lambda rows: render_cad_overlay(image, stencil, rows),
        lambda rows: render_photo_overlay(image, rows, workspace=tmp_path),
    ):
        first, second = render(records), render(reversed(records))
        assert first.image.tobytes() == second.image.tobytes()
        assert first.legend().tobytes() == second.legend().tobytes()
        assert first.components == second.components


def test_invalid_alpha_excludes_photo_geometry_and_its_label(tmp_path):
    photo = blank(4)
    photo[..., 3] = 255
    photo[40:70, 40:70, 3] = 0
    row = record(1, "UNCERTAIN")
    set_projection(tmp_path, row, (42, 42), np.ones((20, 20), dtype=bool))
    row["localization"].update(center_xy=[48, 48], corroborated_candidate_xy=[56, 56])
    result = render_photo_overlay(photo, [row], workspace=tmp_path)
    np.testing.assert_array_equal(np.asarray(result.image), photo)
    assert result.components[0].geometry == ("no drawable geometry",)


def test_saved_projection_bounds_and_configurable_opacity(tmp_path):
    photo = blank()
    row = record(2, "ABSENT")
    set_projection(tmp_path, row, (40, 60), np.ones((30, 25), dtype=bool))
    row["projected_geometry"]["mask_path"] = None
    options = OverlayOptions(opacity=0.5, contour_thickness=3, labels=False)
    result = render_photo_overlay(photo, [row], workspace=tmp_path, options=options)
    assert result.image.getpixel((42, 80)) == (135, 64, 64)
    assert result.image.getpixel((43, 80)) == (31, 31, 31)
    assert result.components[0].geometry == ("expected projection bounds",)
    off = render_photo_overlay(photo, [row], workspace=tmp_path, options=replace(options, opacity=0))
    np.testing.assert_array_equal(np.asarray(off.image), photo)
