"""Integration tests for the visualization command with a synthetic five-photo workspace."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "visualize_inspection.py"
CONTRACT = Path("outputs/step7d/hybrid_corrected/inspection.json")
PHOTO_SIZE = (121, 89)
CAD_SIZE = (128, 92)
STATUSES = {"PRESENT": 0, "ABSENT": 0, "UNCERTAIN": 1, "NOT_ASSESSABLE": 1}


def save_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_cli(workspace, *args):
    return subprocess.run([sys.executable, str(SCRIPT), "--workspace", str(workspace), *args],
                          cwd=workspace, capture_output=True, text=True, check=False, timeout=30)


def read_manifest(workspace, output="outputs/step8"):
    return json.loads((workspace / output / "visualization_manifest.json").read_text())


@pytest.fixture
def workspace(tmp_path):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    Image.new("RGB", CAD_SIZE, (70, 75, 80)).save(raw / "cad.png")
    stencil = np.zeros((CAD_SIZE[1], CAD_SIZE[0], 3), dtype=np.uint8)
    stencil[18:32, 22:36, 0] = 1
    stencil[51, 98, 0] = 1
    Image.fromarray(stencil).save(raw / "mask.bmp")
    save_json(raw / "parts.json", {"mask.bmp": [
        {"Name": "Split fixture", "NodeId": 0, "StencilValue": 1},
        {"Name": "Zero-area fixture", "NodeId": 1, "StencilValue": 2},
    ]})
    variants = []
    records = []
    projections = tmp_path / "projections"
    projections.mkdir()
    Image.new("1", (14, 14), 1).save(projections / "stencil_001_projected.png")
    for index in range(5):
        variant = f"view{index}"
        photo_id = f"fixture__{variant}" if index else "fixture"
        photo_path = f"{variant}.png"
        photo = Image.new("RGBA", PHOTO_SIZE, (30 + index, 40, 48, 255))
        photo.putpixel((25, 18), (91, 92, 93, 0))
        photo.save(raw / photo_path)
        if index:
            variants.append({"id": variant, "photo": photo_path, "assembly_id": "fixture",
                             "association_evidence": "Synthetic fixture"})
        for stencil_value, status in ((1, "UNCERTAIN"), (2, "NOT_ASSESSABLE")):
            visible = stencil_value == 1
            records.append({
                "component_id": f"{photo_id}--{stencil_value:03d}", "photo_id": photo_id,
                "assembly_id": "fixture", "photo_path": photo_path,
                "image_size_wh": list(PHOTO_SIZE), "stencil_value": stencil_value,
                "cad_geometry": {"area_px": 197 if visible else 0, "mask_path": "mask.bmp"},
                "final_status": status,
                "projected_geometry": {
                    "reference_stencil": 1, "real_size_wh": list(PHOTO_SIZE), "area_px": 196,
                    "origin_xy": [22, 18], "bbox_xyxy_exclusive": [22, 18, 36, 32],
                    "mask_path": "stencil_001_projected.png",
                } if visible else None,
                "localization": {"ambiguous": visible, "center_xy": None,
                                 "alternatives": {"identity": [[58, 55], [84, 63]]} if visible else None},
                "evidence_provenance": {"projection": "projections/projected_components.json"},
                "validity": {"projected_invalid_alpha_px": int(visible)},
                "identity_evidence": None, "occupancy_evidence": None,
            })
    save_json(tmp_path / "configs" / "dataset_manifest.json", {
        "version": 1, "dataset_root": "../data/raw",
        "assemblies": [{"id": "fixture", "real": "view0.png", "cad": "cad.png",
                        "mask": "mask.bmp", "mapping": "parts.json"}],
        "photo_variants": variants,
    })
    save_json(tmp_path / CONTRACT, {
        "schema_version": 1, "records": records, "status_counts": {"UNCERTAIN": 5, "NOT_ASSESSABLE": 5},
    })
    return tmp_path


def test_individual_case_native_dimensions_and_configurable_options(workspace):
    process = run_cli(workspace, "--case", "fixture__view3", "--output-dir", "single",
                      "--no-labels", "--opacity", "1", "--contour-thickness", "3")
    assert process.returncode == 0, process.stderr
    manifest = read_manifest(workspace, "single")
    assert manifest["selection"] == "fixture__view3"
    assert manifest["record_count"] == 2
    assert manifest["status_counts"] == STATUSES
    assert manifest["rendering_configuration"] == {"opacity": 1, "contour_thickness": 3, "labels": False}
    assert sorted(p.name for p in (workspace / "single").iterdir() if p.is_dir()) == ["fixture__view3"]
    folder = workspace / "single" / "fixture__view3"
    with Image.open(folder / "annotated_cad.png") as cad:
        assert cad.size == CAD_SIZE
        assert cad.getpixel((98, 51)) == (243, 187, 85)
        assert cad.getpixel((90, 51)) == (70, 75, 80)
    with Image.open(folder / "annotated_photo.png") as photo:
        assert (photo.size, photo.mode) == (PHOTO_SIZE, "RGBA")
        assert photo.getpixel((25, 18)) == (91, 92, 93, 0)
        assert photo.getpixel((22, 18)) == (243, 187, 85, 255)


def test_all_cases_reconcile_manifest_and_preserve_frozen_files(workspace):
    before = {path: sha(path) for path in workspace.rglob("*") if path.is_file()}
    process = run_cli(workspace, "--all")
    assert process.returncode == 0, process.stderr
    manifest = read_manifest(workspace)
    assert manifest["inspection_contract"] == {
        "path": CONTRACT.as_posix(), "sha256": before[workspace / CONTRACT],
        "record_count": 10, "status_counts": {status: 5*count for status, count in STATUSES.items()},
    }
    assert manifest["record_count"] == 10
    assert manifest["status_counts"] == manifest["inspection_contract"]["status_counts"]
    assert [case["case_id"] for case in manifest["cases"]] == [
        "fixture", "fixture__view1", "fixture__view2", "fixture__view3", "fixture__view4",
    ]
    artifacts = [manifest["contact_sheet"]]
    assert manifest["contact_sheet"]["reduced_resolution"] is True
    for case in manifest["cases"]:
        assert case["status_counts"] == STATUSES
        assert case["record_count"] == 2
        assert case["sources"]["photo"]["dimensions_wh"] == list(PHOTO_SIZE)
        assert case["sources"]["cad"]["dimensions_wh"] == list(CAD_SIZE)
        assert case["runtime_seconds"] >= 0
        assert case["rendered_geometry"]["cad"]["records_by_geometry_type"] == {"original stencil": 1}
        assert case["rendered_geometry"]["photo"]["records_by_geometry_type"] == {
            "expected projection": 1, "plausible locations": 1,
        }
        for view in case["rendered_geometry"].values():
            assert view["records_with_geometry"] == 1
            assert view["records_without_renderable_geometry"] == [{
                "component_id": f"{case['case_id']}--002", "status": "NOT_ASSESSABLE",
                "reason": "zero CAD area",
            }]
        assert any("invalid" in warning for warning in case["warnings"])
        artifacts.extend(case["artifacts"].values())
    output = workspace / "outputs" / "step8"
    assert manifest["image_artifact_count"] == len(artifacts) == 21
    assert manifest["image_artifact_size_bytes"] == sum(item["size_bytes"] for item in artifacts)
    for artifact in artifacts:
        path = output / artifact["path"]
        assert sha(path) == artifact["sha256"]
        assert path.stat().st_size == artifact["size_bytes"]
        with Image.open(path) as image:
            assert list(image.size) == artifact["dimensions_wh"]
    assert len(list(output.glob("**/*.png"))) == 21
    assert {path: sha(path) for path in before} == before

    repeat = run_cli(workspace, "--output-dir", "repeat")
    assert repeat.returncode == 0, repeat.stderr
    for artifact in artifacts:
        assert sha(workspace / "repeat" / artifact["path"]) == artifact["sha256"]


@pytest.mark.parametrize(("args", "message"), [
    (("--inspection", "missing.json"), "missing.json"),
    (("--case", "unknown"), "Unknown case"),
    (("--opacity", "1.1"), "Opacity must be"),
    (("--output-dir", "data/raw"), "overlap an input"),
])
def test_cli_reports_missing_or_invalid_inputs(workspace, args, message):
    result = run_cli(workspace, *args)
    assert result.returncode == 1
    assert message in result.stderr
    assert "Traceback" not in result.stderr
    assert not (workspace / "outputs" / "step8").exists()


@pytest.mark.parametrize("defect", ["broken_json", "status_mismatch", "missing_case", "missing_mask"])
def test_cli_rejects_invalid_contract_or_projection(workspace, defect):
    path = workspace / CONTRACT
    if defect == "broken_json":
        path.write_text("{ invalid json", encoding="utf-8")
    elif defect == "missing_mask":
        (workspace / "projections" / "stencil_001_projected.png").unlink()
    else:
        data = json.loads(path.read_text())
        if defect == "status_mismatch":
            data["status_counts"]["UNCERTAIN"] = 4
        else:
            data["records"] = [row for row in data["records"] if row["photo_id"] != "fixture"]
        save_json(path, data)
    process = run_cli(workspace, "--case", "fixture")
    assert process.returncode == 1
    assert "Visualization failed:" in process.stderr
    assert not (workspace / "outputs" / "step8" / "visualization_manifest.json").exists()
