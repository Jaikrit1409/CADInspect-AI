"""Reporting tests. Definitive decisions in this file are synthetic fixtures."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest

from cadinspect.inspection_reporting import build_case_report, validate_case_report
from scripts.generate_inspection_reports import validate_image_artifact
from scripts.visualize_inspection import main as visualize


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "scripts" / "generate_inspection_reports.py"


def synthetic_record(stencil, status, *, area=1):
    return {
        "component_id": f"synthetic_fixture--{stencil:03d}",
        "name": "Synthetic test fixture",
        "stencil_value": stencil,
        "family": "synthetic",
        "final_status": status,
        "decision_rationale": "Synthetic fixture decision",
        "cad_geometry": {"area_px": area, "bbox": [0, 0, 1, 1] if area else None},
    }


def report_for(records):
    return build_case_report("synthetic_fixture", records, node_ids={1: 0}, sources={},
                             artifacts={}, provenance={})


@pytest.mark.parametrize(("statuses", "expected"), [
    (["PRESENT", "PRESENT"], "PASS"),
    (["PRESENT", "UNCERTAIN"], "INCONCLUSIVE"),
    (["PRESENT", "NOT_ASSESSABLE"], "INCONCLUSIVE"),
    (["PRESENT", "ABSENT", "UNCERTAIN", "NOT_ASSESSABLE"], "FAIL"),
])
def test_synthetic_conclusions_and_separate_component_lists(statuses, expected):
    records = [synthetic_record(index, status) for index, status in enumerate(statuses, 1)]
    result = report_for(records)
    assert result["overall_conclusion"] == expected
    assert result["status_counts"] == {status: statuses.count(status) for status in
                                       ("PRESENT", "ABSENT", "UNCERTAIN", "NOT_ASSESSABLE")}
    for field, status in (("confirmed_missing_components", "ABSENT"),
                          ("uncertain_components", "UNCERTAIN"),
                          ("not_assessable_components", "NOT_ASSESSABLE")):
        assert result[field] == [row["component_id"] for row in records if row["final_status"] == status]
    assert result["overall_similarity"] is None


def test_zero_area_and_missing_optional_evidence_remain_explicit():
    source = synthetic_record(1, "NOT_ASSESSABLE", area=0)
    result = report_for([source])
    assert result["overall_conclusion"] == "INCONCLUSIVE"
    assert result["confirmed_missing_components"] == []
    item = result["component_results"][0]
    assert item["node_id"] == 0
    assert item["expected_geometry"] == {
        "cad_stencil": {"area_px": 0, "bbox": None},
        "photo_projection": None, "initialized_site_xy": None,
    }
    for field in ("observed_geometry", "occupancy_evidence", "component_identity_evidence",
                  "image_validity", "evidence_provenance", "reference_assisted_evidence"):
        assert item[field] is None
    assert item["localization"]["ambiguous"] is None


def test_record_keeps_saved_candidate_and_local_similarity_provenance():
    row = synthetic_record(2, "UNCERTAIN")
    row["localization"] = {"center_xy": [10, 15], "corroborated_candidate_xy": [10.25, 14.75],
                           "ambiguous": False}
    row["evidence_provenance"] = {
        "classical": "outputs/classical.json", "classical_match": {
            "best": {"edge_similarity": 0.35, "structural_similarity": -0.01, "score": 0.21},
            "ambiguous": True,
        },
    }
    original = deepcopy(row)
    result = report_for([row])
    item = result["component_results"][0]
    assert item["node_id"] is None
    assert item["observed_geometry"] == {
        "kind": "structural_candidate", "center_xy": [10.25, 14.75],
        "source_field": "localization.corroborated_candidate_xy",
    }
    assert item["expected_geometry"]["initialized_site_xy"] == [10, 15]
    assert item["localization"]["classical_match_ambiguous"] is True
    assert item["evidence_provenance"] == original["evidence_provenance"]
    assert row == original


@pytest.mark.parametrize(("field", "value", "message"), [
    ("schema_version", 2, "schema version"),
    ("component_count", 0, "inventory"),
    ("status_counts", {}, "disagree"),
    ("overall_conclusion", "PASS", "disagree"),
    ("confirmed_missing_components", ["invented"], "does not match"),
    ("overall_similarity", 0.5, "no overall similarity"),
])
def test_report_validation_rejects_inconsistent_data(field, value, message):
    result = report_for([synthetic_record(1, "UNCERTAIN")])
    result[field] = value
    with pytest.raises(ValueError, match=message):
        validate_case_report(result)


def test_zero_area_cannot_receive_a_definitive_synthetic_decision():
    with pytest.raises(ValueError, match="zero CAD area"):
        report_for([synthetic_record(1, "ABSENT", area=0)])


def test_visualization_artifact_reference_requires_correct_relative_path_and_hash(tmp_path):
    asset = tmp_path / "image.png"
    Image.new("RGB", (15, 20)).save(asset)
    artifact = {"path": asset.name, "dimensions_wh": [15, 20],
                "size_bytes": asset.stat().st_size, "sha256": hash_file(asset)}
    assert validate_image_artifact(artifact, tmp_path, tmp_path,
                                   expected_path=Path(asset.name)) == artifact
    with pytest.raises(ValueError, match="relative path"):
        validate_image_artifact(artifact | {"path": "../image.png"}, tmp_path, tmp_path,
                                expected_path=Path(asset.name))
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_image_artifact(artifact | {"sha256": "0"*64}, tmp_path, tmp_path,
                                expected_path=Path(asset.name))
    with pytest.raises(ValueError, match="dimensions mismatch"):
        validate_image_artifact(artifact | {"dimensions_wh": [20, 15]}, tmp_path, tmp_path,
                                expected_path=Path(asset.name))


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def seed_workspace(path):
    raw = path / "raw"
    raw.mkdir()
    size = (42, 37)
    for role in ("cad", "photo"):
        Image.new("RGB", size, (40, 55, 60)).save(raw / f"{role}.png")
    mask = Image.new("RGB", size)
    mask.putpixel((12, 13), (1, 0, 0))
    mask.save(raw / "stencil.bmp")
    save_json(raw / "mapping.json", {"stencil.bmp": [
        {"Name": "Synthetic test fixture", "NodeId": 7, "StencilValue": 1},
        {"Name": "Zero-area fixture", "NodeId": 8, "StencilValue": 2},
    ]})
    save_json(path / "configs/dataset_manifest.json", {
        "version": 1, "dataset_root": "../raw", "photo_variants": [],
        "assemblies": [{"id": "synthetic_fixture", "cad": "cad.png", "real": "photo.png",
                        "mask": "stencil.bmp", "mapping": "mapping.json"}],
    })
    records = [synthetic_record(1, "UNCERTAIN"), synthetic_record(2, "NOT_ASSESSABLE", area=0)]
    for row in records:
        row.update(photo_id="synthetic_fixture", photo_path="photo.png", assembly_id="synthetic_fixture",
                   image_size_wh=list(size), projected_geometry=None, validity=None,
                   localization={"center_xy": None, "ambiguous": False}, evidence_provenance={})
        row["cad_geometry"]["mask_path"] = "stencil.bmp"
    save_json(path / "outputs/step7d/hybrid_corrected/inspection.json", {
        "schema_version": 1, "records": records, "status_counts": {"UNCERTAIN": 1, "NOT_ASSESSABLE": 1},
    })
    assert visualize(["--workspace", str(path), "--no-labels"]) == 0


def run_cli(workspace, *args):
    return subprocess.run([sys.executable, str(CLI), "--workspace", str(workspace), *args],
                          capture_output=True, text=True, timeout=30, check=False)


def test_cli_validates_artifacts_exports_schema_shape_and_preserves_inputs(tmp_path):
    seed_workspace(tmp_path)
    before = {path: hash_file(path) for path in tmp_path.rglob("*") if path.is_file()}
    process = run_cli(tmp_path)
    assert process.returncode == 0, process.stderr
    output = tmp_path / "outputs" / "step9"
    case = json.loads((output / "cases" / "synthetic_fixture.json").read_text(encoding="utf-8"))
    schema = json.loads((ROOT / "configs" / "inspection_report_schema.json").read_text(encoding="utf-8"))
    assert set(case) == set(schema["required"]) == schema["properties"].keys()
    assert case["schema_version"] == schema["properties"]["schema_version"]["const"]
    assert case["overall_conclusion"] in schema["properties"]["overall_conclusion"]["enum"]
    component_schema = schema["$defs"]["component"]
    for component in case["component_results"]:
        assert set(component) == set(component_schema["required"]) == component_schema["properties"].keys()
        assert component["final_status"] in component_schema["properties"]["final_status"]["enum"]
    assert case["component_results"][0]["node_id"] == 7
    assert case["sources"]["component_mapping"]["path"] == "raw/mapping.json"
    assert case["sources"]["photo"]["dimensions_wh"] == [42, 37]
    validate_case_report(case)
    dataset = json.loads((output / "dataset_report.json").read_text(encoding="utf-8"))
    assert dataset["case_conclusion_counts"] == {"PASS": 0, "FAIL": 0, "INCONCLUSIVE": 1}
    assert dataset["status_counts"] == case["status_counts"]
    assert dataset["contact_sheet"]["path"] == "outputs/step8/contact_sheet.png"
    assert "empty confirmed-missing list" in (output / "inspection_summary.md").read_text(encoding="utf-8")
    manifest = json.loads((output / "report_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["artifacts"]) == 3
    for artifact in manifest["artifacts"]:
        path = output / artifact["path"]
        assert artifact["sha256"] == hash_file(path)
        assert artifact["size_bytes"] == path.stat().st_size
    assert {path: hash_file(path) for path in before} == before

    repeat = run_cli(tmp_path, "--output-dir", "repeat")
    assert repeat.returncode == 0, repeat.stderr
    for artifact in output.rglob("*.*"):
        assert hash_file(artifact) == hash_file(tmp_path / "repeat" / artifact.relative_to(output))

    damaged = tmp_path / case["visualization_artifacts"]["annotated_cad.png"]["path"]
    damaged.write_bytes(b"corrupt fixture")
    failed = run_cli(tmp_path, "--output-dir", "failed")
    assert failed.returncode == 1
    assert "artifact size or hash mismatch" in failed.stderr
    assert not (tmp_path / "failed").exists()
