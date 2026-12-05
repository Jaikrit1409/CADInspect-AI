import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from cadinspect.components import (
    CropPadding, component_contours, connected_regions, crop_to_image, extract_components,
    image_to_crop, mask_area, mask_bbox, mask_centroid, stencil_region,
)
from cadinspect.dataset import Dataset
from cadinspect.schemas import ComponentDefinition, InspectionStatus


ROOT = Path(__file__).resolve().parents[1]
PART = ComponentDefinition(0, "cover", 9)
EMPTY = ComponentDefinition(0, "hidden", 250)


def test_exact_rgb_stencil_and_encoding_rejection():
    rgb = np.array([[[9, 0, 0], [9, 1, 0], [9, 0, 1], [0, 0, 9]]], dtype=np.uint8)
    np.testing.assert_array_equal(stencil_region(rgb, 9), [[True, False, False, False]])
    with pytest.raises(ValueError, match="StencilValue"):
        list(extract_components("a", rgb, rgb, [PART]))
    with pytest.raises(ValueError, match="RGB"):
        stencil_region(rgb[:, :, 0], 9)


def test_geometry_and_disconnected_regions():
    mask = np.zeros((4, 6), dtype=bool)
    mask[0, 0] = mask[1, 1] = mask[3, 5] = True
    origin = 8, 10
    assert mask_area(mask) == 3
    assert mask_bbox(mask, origin) == (8, 10, 14, 14)
    assert mask_centroid(mask, origin) == pytest.approx((10, 10 + 4 / 3))
    first, second = connected_regions(mask, origin)
    assert first.area_px == 2
    assert first.bbox_xyxy_exclusive == (8, 10, 10, 12)
    assert first.centroid_xy == (8.5, 10.5)
    assert second.area_px == 1
    assert second.bbox_xyxy_exclusive == (13, 13, 14, 14)
    assert second.centroid_xy == (13, 13)
    contours = component_contours(mask, origin)
    assert len(contours) == 2
    assert any(np.array_equal(contour, [[[13, 13]]]) for contour in contours)


@pytest.mark.parametrize("shape", [(0, 0), (4, 6)])
def test_empty_mask_geometry(shape):
    mask = np.zeros(shape, dtype=bool)
    assert mask_area(mask) == 0
    assert mask_bbox(mask) is None
    assert mask_centroid(mask) is None
    assert connected_regions(mask) == ()
    assert component_contours(mask) == ()


@pytest.mark.parametrize("channels", [3, 4])
def test_single_pixel_crop_and_zero_area_definition(channels):
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    rgb[0, 5] = (9, 0, 0)
    cad = np.arange(4 * 6 * channels, dtype=np.uint8).reshape(4, 6, channels)
    visible, empty = extract_components("fixture", cad, rgb, [PART, EMPTY], CropPadding(1, 0.4))
    assert visible.image_size_wh == (6, 4)
    assert visible.area_px == 1
    assert visible.bbox_xyxy_exclusive == (5, 0, 6, 1)
    assert visible.centroid_xy == (5, 0)
    assert visible.region_count == 1
    assert visible.crop_origin_xy == (3, 0)
    assert image_to_crop((5, 0), visible.crop_origin_xy) == (2, 0)
    assert crop_to_image((2, 0), visible.crop_origin_xy) == (5, 0)
    np.testing.assert_array_equal(visible.cad_crop, cad[:3, 3:])
    np.testing.assert_array_equal(visible.component_pixels()[0, 2], cad[0, 5])
    assert not visible.component_pixels()[1:].any()
    np.testing.assert_array_equal(visible.reconstruct_mask(), rgb[:, :, 0] == 9)
    assert visible.inspection_status is InspectionStatus.UNCERTAIN
    assert visible.warnings
    assert empty.definition == EMPTY
    assert empty.area_px == empty.region_count == 0
    assert empty.inspection_status is InspectionStatus.NOT_ASSESSABLE
    assert empty.bbox_xyxy_exclusive is empty.centroid_xy is empty.crop_origin_xy is None
    assert empty.cad_crop is empty.mask_crop is empty.component_pixels() is None
    assert not empty.reconstruct_mask().any()


def test_extract_rejects_size_mismatch_and_unknown_labels():
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    rgb[0, 0, 0] = 12
    with pytest.raises(ValueError, match="dimension mismatch"):
        list(extract_components("a", rgb[:1], rgb, [PART]))
    with pytest.raises(ValueError, match="Unmapped"):
        list(extract_components("a", rgb, rgb, [PART]))


@pytest.mark.parametrize("assembly", ["sample", "missing"])
def test_extraction_cli(dataset_files, tmp_path, assembly):
    root, manifest, _, _, _ = dataset_files
    output = tmp_path / "out"
    process = subprocess.run(
        [sys.executable, str(ROOT / "scripts/extract_components.py"), "--manifest",
         str(manifest), "--dataset-root", str(root), "--assembly", assembly,
         "--output-dir", str(output), "--padding-pixels", "0", "--labels"],
        capture_output=True, text=True, check=False,
    )
    if assembly == "missing":
        assert process.returncode == 1
        assert "Unknown assembly" in process.stderr
        assert not output.exists()
        return
    assert process.returncode == 0, process.stderr
    target = output / assembly
    report = json.loads((target / "components.json").read_text(encoding="utf-8"))
    visible, hidden = report["components"]
    assert visible["crop_size_wh"] == [2, 1]
    assert visible["inspection_status"] == "UNCERTAIN"
    assert hidden["inspection_status"] == "NOT_ASSESSABLE"
    assert hidden["artifacts"] == {}
    assert {p.name for p in target.iterdir()} == {
        "components.json", "component_boxes.png", "component_contours.png",
        "component_mask_preview.png", "component_contact_sheet.png", *visible["artifacts"].values(),
    }
    with Image.open(target / visible["artifacts"]["binary_mask"]) as mask:
        assert mask.mode == "1"
        np.testing.assert_array_equal(np.asarray(mask), [[True, True]])


def test_cli_rejects_output_inside_dataset(dataset_files):
    root, manifest, _, _, _ = dataset_files
    process = subprocess.run(
        [sys.executable, str(ROOT / "scripts/extract_components.py"), "--manifest",
         str(manifest), "--output-dir", str(root)], capture_output=True, text=True, check=False,
    )
    assert process.returncode == 1
    assert "outside raw data" in process.stderr
    assert not (root / "sample").exists()


@pytest.mark.parametrize(("assembly_id", "visible"), [("AI_sample_CAD", 29), ("TestCase2", 22)])
def test_supplied_assembly_geometry(assembly_id, visible):
    root = ROOT / "data/raw"
    if not (root / "AI_sample_CAD").exists():
        pytest.skip("Supplied raw data is not present")
    dataset = Dataset.from_manifest(ROOT / "configs/dataset_manifest.json", root)
    sample = next(item for item in dataset.manifest.assemblies if item.id == assembly_id)
    cad, _ = dataset.load_sample_image(sample, "cad")
    stencil, _ = dataset.load_sample_image(sample, "mask")
    parts = dataset.load_components(sample)
    inventory_path = ROOT / "reports/dataset_inventory.json"
    expected = {}
    if inventory_path.is_file():
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
        relative_mask = sample.mask.as_posix()
        match = next(group for group in inventory["samples"] if relative_mask in group["roles"]["mask"])
        expected = {row["StencilValue"]: row for row in match["mask_analysis"]["components"]}
    observed = 0
    for reference in extract_components(assembly_id, cad, stencil, parts):
        value = reference.definition.stencil_value
        original = stencil[:, :, 0] == value
        np.testing.assert_array_equal(reference.reconstruct_mask(), original)
        observed += reference.area_px > 0
        if expected:
            row = expected[value]
            assert reference.area_px == row["area_px"]
            box = tuple(row["bbox_xyxy_exclusive"]) if row["bbox_xyxy_exclusive"] is not None else None
            assert reference.bbox_xyxy_exclusive == box
            assert reference.region_count == row["regions_8_connected"]
            if reference.centroid_xy is None:
                assert row["centroid_xy"] is None
            else:
                assert reference.centroid_xy == pytest.approx(row["centroid_xy"], rel=0, abs=1e-9)
    assert (len(parts), observed) == (32, visible)
