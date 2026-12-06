"""Dashboard tests using a separate synthetic workspace and read-only real smoke checks."""

import hashlib
import json
from pathlib import Path

from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

from cadinspect.inspection_reporting import build_case_report, build_dataset_report
from dashboard.artifacts import (
    ArtifactError, Repository, components_matching, crop_component, display_measurement,
    download_contents, expected_box,
)


ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


@pytest.fixture
def fixture_workspace(tmp_path):
    root = tmp_path.resolve()
    case_id = "synthetic_fixture"
    size = (102, 76)
    source = root / "assets/source.png"
    source.parent.mkdir()
    Image.new("RGBA", size, (50, 90, 110, 200)).save(source)
    source_ref = {"path": "assets/source.png", "dimensions_wh": list(size)}
    records = [{
        "component_id": f"{case_id}--{index:03d}", "name": name, "stencil_value": index,
        "family": family, "final_status": status, "decision_rationale": "Synthetic fixture evidence",
        "cad_geometry": {"area_px": area, "bbox": [30, 20, 42, 31] if area else None},
    } for index, (name, family, status, area) in enumerate((
        ("Clip", "fixture_clip", "UNCERTAIN", 5),
        ("Cover", "fixture_cover", "NOT_ASSESSABLE", 0),
    ), 1)]
    report = build_case_report(case_id, records, node_ids={1: 11},
                               sources={"cad": source_ref, "photo": source_ref},
                               artifacts={"annotated_cad.png": source_ref, "annotated_photo.png": source_ref},
                               provenance={})
    relative = Path("cases") / (case_id + ".json")
    write(root / "outputs/step9" / relative, report)
    write(root / "outputs/step9/dataset_report.json", build_dataset_report([report], {case_id: relative}, {}))
    return Repository(root)


def test_discover_validate_and_filter_case(fixture_workspace):
    repository = fixture_workspace
    entry, = repository.dataset()["cases"]
    report = repository.case(entry)
    assert entry["case_id"] == report["case_id"] == "synthetic_fixture"
    assert report["overall_conclusion"] == "INCONCLUSIVE"
    assert report["status_counts"] == {"PRESENT": 0, "ABSENT": 0, "UNCERTAIN": 1, "NOT_ASSESSABLE": 1}
    rows = report["component_results"]
    assert [row["component_name"] for row in components_matching(rows, " CLIP ", ["UNCERTAIN"],
                                                                ["fixture_clip"])] == ["Clip"]
    assert components_matching(rows, "clip", ["NOT_ASSESSABLE"]) == []
    assert expected_box(rows[1], "cad") is None and expected_box(rows[1], "photo") is None
    assert display_measurement(None) == "Unavailable"
    assert display_measurement(0) == "0.00"


@pytest.mark.parametrize("defect", ["invalid_json", "unsupported", "wrong_count", "wrong_dataset_entry"])
def test_report_validation_rejects_bad_artifacts(fixture_workspace, defect):
    repository = fixture_workspace
    entry, = repository.dataset()["cases"]
    path = repository.case_path(entry)
    report = repository.case(entry)
    if defect == "invalid_json":
        path.write_text("{bad", encoding="utf-8")
    elif defect == "wrong_dataset_entry":
        entry["overall_conclusion"] = "PASS"
    else:
        if defect == "unsupported":
            report["schema_version"] = 99
        else:
            report["status_counts"]["PRESENT"] = 1
        write(path, report)
    with pytest.raises(ArtifactError):
        repository.case(entry)


def test_native_dimensions_crop_download_and_read_only_data(fixture_workspace):
    repository = fixture_workspace
    files = {path: path.read_bytes() for path in repository.root.rglob("*") if path.is_file()}
    entry, = repository.dataset()["cases"]
    report = repository.case(entry)
    path = repository.image(report["sources"]["photo"])
    with Image.open(path) as image:
        assert image.size == (102, 76)
    cropped = crop_component(path, box=[30, 20, 42, 31], padding=0)
    assert cropped.size == (12, 11) and cropped.mode == "RGBA"
    assert cropped.getpixel((0, 0)) == (50, 90, 110, 200)
    assert crop_component(path) is None
    assert download_contents(repository.case_path(entry)) == files[repository.case_path(entry)]
    assert download_contents(path) == files[path]
    with pytest.raises(ArtifactError, match="dimensions"):
        repository.image(report["sources"]["photo"] | {"dimensions_wh": [1, 1]})
    with pytest.raises(ArtifactError, match="outside"):
        repository.existing("../outside.png")
    assert {path: path.read_bytes() for path in files} == files


def test_missing_artifact_directory_and_invalid_evaluation(tmp_path):
    repository = Repository(tmp_path.resolve())
    with pytest.raises(ArtifactError, match="dataset_report.json"):
        repository.dataset()
    write(repository.root / "outputs/step10/recognition_evaluation.json", {"schema_version": 2})
    documents, notices = repository.evaluation()
    assert documents == {} and len(notices) == 6
    assert any("Unsupported schema" in item for item in notices)


def test_apptest_missing_optional_evidence_and_empty_selection(fixture_workspace):
    app = AppTest.from_string(
        f"from dashboard.app import main\nmain({str(fixture_workspace.root)!r})", default_timeout=20,
    ).run()
    assert not app.exception and len(app.get("image")) == 2
    app.radio(key="section").set_value("Components").run()
    assert not app.exception
    assert any(caption.value == "Unavailable" for caption in app.caption)
    app.text_input[0].set_value("no matching fixture").run()
    assert not app.exception and any("No components match" in item.value for item in app.info)
    app.radio(key="section").set_value("Visual inspection").run()
    assert not app.exception and any("no reference" in item.value for item in app.warning)
    app.radio(key="section").set_value("Evaluation").run()
    assert not app.exception and len(app.warning) == 6


def test_apptest_real_cases_images_filters_evaluation_and_downloads():
    repository = Repository(ROOT)
    if not (ROOT / "outputs/step9/dataset_report.json").is_file():
        pytest.skip("The frozen real-dataset reports are unavailable")
    entries = repository.dataset()["cases"]
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    paths = [repository.case_path(entry) for entry in entries]
    fingerprints = {path: digest(path) for path in paths}
    app = AppTest.from_file(ROOT / "dashboard/app.py", default_timeout=20).run()
    cases = app.selectbox(key="case_id").options
    assert len(cases) == 5
    for entry in entries:
        case_id = entry["case_id"]
        assert case_id in cases
        app.selectbox(key="case_id").set_value(case_id).run()
        assert not app.exception and not app.error
        assert any("INCONCLUSIVE" in instance.value for instance in app.warning)
        assert len(app.get("image")) == 2
        counts = [str(entry["component_count"]), *map(str, entry["status_counts"].values())]
        assert [value.value for value in app.subheader] == counts
    app.radio(key="section").set_value("Components").run()
    app.multiselect[0].set_value(["NOT_ASSESSABLE"]).run()
    assert set(app.dataframe[0].value["Status"]) == {"NOT_ASSESSABLE"}
    app.multiselect[0].set_value(["UNCERTAIN"]).run()
    app.multiselect[1].set_value(["bolt_or_screw"]).run()
    assert set(app.dataframe[0].value["Family"]) == {"bolt_or_screw"}
    app.text_input[0].set_value("TestCase2--031").run()
    assert not app.exception and not app.error
    assert len(app.dataframe[0].value) == 1
    assert any("Observed structural candidate" in value.value for value in app.markdown)
    assert len(app.get("image")) == 3
    app.radio(key="section").set_value("Visual inspection").run()
    app.radio(key="visual_layer").set_value("Original").run()
    assert not app.exception and len(app.get("download_button")) == 2
    app.radio(key="section").set_value("Evaluation").run()
    assert not app.exception and not app.error
    assert any(metric.label == "Definitive coverage" and metric.value == "0/6" for metric in app.metric)
    assert any("precision" in row.value and "Unavailable" in row.value for row in app.markdown)
    app.radio(key="section").set_value("Downloads").run()
    assert not app.exception and len(app.get("download_button")) == 7
    assert {path: digest(path) for path in paths} == fingerprints
