"""Synthetic metric and benchmark fixtures, plus read-only archived evaluation checks."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

import cadinspect.inspection_benchmark as performance
from cadinspect.inspection_benchmark import STAGES, compare_inspection_records, validate_benchmark_run
from cadinspect.inspection_evaluation import (
    classification_metrics, localization_evaluation, paired_localization, recognition_evaluation,
)
from cadinspect.inspection_experiments import experimental_comparison
from scripts.benchmark_inspection import (
    ANNOTATIONS, HYBRID_EVALUATION, LOCALIZATION, PREDICTIONS, evaluate, performance_rollup,
)


def test_classification_metrics_exclude_abstentions_from_confusion_counts():
    result = classification_metrics([
        ("PRESENT", "UNCERTAIN"), ("ABSENT", "NOT_ASSESSABLE"),
        ("PRESENT", "ABSENT"), ("ABSENT", "PRESENT"),
        ("PRESENT", "PRESENT"), ("ABSENT", "ABSENT"), ("UNCERTAIN", "UNCERTAIN"),
    ])
    assert result["reviewed_definitive"] == 6
    assert result["reviewed_uncertain"] == 1
    assert result["correct_definitive"] == result["incorrect_definitive"] == 2
    assert result["positive_label_abstentions"] == result["negative_label_abstentions"] == 1
    assert result["false_positives"] == result["false_negatives"] == 1
    assert result["definitive_coverage"] == pytest.approx(4 / 6)
    assert result["decided_only_precision"] == result["decided_only_recall"] == 0.5


def test_zero_definitive_coverage_has_undefined_decided_metrics():
    result = classification_metrics([("PRESENT", "UNCERTAIN"), ("ABSENT", "NOT_ASSESSABLE")])
    assert result["abstentions"] == 2
    assert result["definitive_coverage"] == 0
    assert result["false_positives"] == result["false_negatives"] == 0
    for metric in ("accuracy", "precision", "recall"):
        assert result[f"decided_only_{metric}"] is None
    assert classification_metrics([("UNCERTAIN", "UNCERTAIN")])["definitive_coverage"] is None


def test_recognition_uses_only_reviewed_records_and_separates_occupancy():
    annotations = [{"component_id": "reviewed", "status": "PRESENT"},
                   {"component_id": "unlabelled", "status": None}]
    predictions = [{"component_id": "reviewed", "final_status": "UNCERTAIN",
                    "occupancy_evidence": {"occupancy": "OCCUPIED"}},
                   {"component_id": "unlabelled", "final_status": "ABSENT"}]
    result = recognition_evaluation(annotations, predictions, sources=[])
    assert result["component_identity"]["reviewed_count"] == 1
    assert result["component_identity"]["abstentions"] == 1
    assert result["occupancy_diagnostic"]["correct_definitive"] == 1


def test_paired_localization_compares_only_shared_ids_and_handles_zero_baseline():
    result = paired_localization({"a": 10, "b": 70, "c": 5}, {"a": 8, "b": None, "d": 1})
    assert result["shared_component_ids"] == ["a"]
    assert result["baseline_available_count"] == 3
    assert result["candidate_available_count"] == 2
    assert result["baseline"] == {"count": 1, "mean_px": 10, "median_px": 10, "maximum_px": 10}
    assert result["candidate"]["mean_px"] == 8
    assert result["mean_improvement_percent"] == 20
    assert paired_localization({"a": 0}, {"a": 5})["mean_improvement_percent"] is None
    assert paired_localization({"a": 5}, {"b": 0})["candidate"]["mean_px"] is None


def test_localization_denominators_and_oracle_are_explicit():
    annotations = [
        {"component_id": key, "localization_verified": True, "observed_mounting_site_center_xy": [0, 0]}
        for key in ("a", "b")
    ]
    archived = [{
        "component_id": "a", "annotated_center_xy": [0, 0],
        "methods": {"identity": {"center_xy": [3, 4], "center_state": "measured"}},
        "recognition_diagnostic": {"oracle_human_center": {"cue": "unavailable"}},
    }]
    predictions = [{"component_id": "a", "localization": {"center_xy": [0, 1]}},
                   {"component_id": "b", "localization": {"center_xy": [0, 9]}}]
    result = localization_evaluation(annotations, archived, predictions, sources=[])
    assert result["automatic_summary"]["identity"]["coverage"] == 0.5
    assert result["automatic_summary"]["guarded_stencil"]["coverage"] == 1
    pair = next(row for row in result["paired_comparisons"]
                if row["candidate_method"] == "guarded_stencil")
    assert pair["paired_count"] == 1 and pair["candidate"]["mean_px"] == 1
    assert result["human_center_oracle_diagnostics"] == [
        {"component_id": "a", "diagnostic": {"cue": "unavailable"}},
    ]
    assert result["bbox_iou"] is None


def test_missing_experimental_measurement_is_null(tmp_path):
    localization = {"automatic_summary": {"guarded_stencil": {}}}
    recognition = {"component_identity": {"reviewed_count": 0}, "occupancy_diagnostic": {}}
    result = experimental_comparison(tmp_path, localization, recognition)
    assert len(result["experiments"]) == 10
    qwen = next(row for row in result["experiments"] if row["experiment"] == "Qwen vision pilot")
    assert qwen["measurements"] is None and qwen["sample_size"] is None
    assert all(source["sha256"] is None and not source["available"] for source in qwen["sources"])
    partial = tmp_path / "outputs/inspection_ai/inference_metrics.json"
    partial.parent.mkdir(parents=True)
    partial.write_text('{"live_trials":3,"outcomes":{"VALID":2}}', encoding="utf-8")
    result = experimental_comparison(tmp_path, localization, recognition)
    qwen = next(row for row in result["experiments"] if row["experiment"] == "Qwen vision pilot")
    assert qwen["sample_size"] == 3
    assert qwen["measurements"]["outcomes"] == {"VALID": 2}
    assert qwen["measurements"]["completed_api_attempts"] is None


def sample_stage(stage, duration=0.2):
    return {"stage": stage, "runtime_seconds": duration, "artifact_count": 1,
            "artifact_size_bytes": 12, "peak_working_set_bytes": 100}


@pytest.mark.parametrize("broken", ["order", "runtime", "case_count", "throughput", "peak", "artifacts"])
def test_benchmark_result_validation(broken):
    data = {
        "stages": [sample_stage(stage) for stage in STAGES], "end_to_end_seconds": 2,
        "component_image_records": 2, "component_image_records_per_second": 1,
        "peak_working_set_bytes": 100, "cases": [{"component_image_records": 2}],
        "artifact_count": 6, "artifact_size_bytes": 72,
    }
    validate_benchmark_run(data)
    case = deepcopy(data)
    if broken == "order":
        case["stages"].reverse()
    elif broken == "runtime":
        case["stages"][0]["runtime_seconds"] = float("nan")
    elif broken == "case_count":
        case["cases"][0]["component_image_records"] = 3
    elif broken == "throughput":
        case["component_image_records_per_second"] = 4
    elif broken == "peak":
        case["peak_working_set_bytes"] = 1
    else:
        case["artifact_count"] = 2
    with pytest.raises(ValueError):
        validate_benchmark_run(case)


def test_benchmark_writes_only_to_isolated_run(tmp_path, monkeypatch):
    workspace = tmp_path / "workspace"
    for directory in ("cadinspect", "scripts", "configs", "data/raw"):
        (workspace / directory).mkdir(parents=True)
    (workspace / "data/raw/source").write_bytes(b"frozen raw")
    for name in performance.REUSED:
        source = workspace / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text('{"entries":[]}', encoding="utf-8")
    frozen = workspace / PREDICTIONS
    frozen.parent.mkdir(parents=True)
    frozen.write_text('{"records":[{"component_id":"fixture","final_status":"UNCERTAIN"}]}',
                      encoding="utf-8")
    before = {path: path.read_bytes() for path in workspace.rglob("*") if path.is_file()}

    def execute(run, stage, commands, deadline):
        assert run != workspace and run.is_relative_to(tmp_path / "benchmark")
        if stage == "corrected_hybrid":
            isolated = run / PREDICTIONS
            isolated.parent.mkdir(parents=True)
            isolated.write_bytes(before[frozen])
        return sample_stage(stage, duration=1e-9)

    monkeypatch.setattr(performance, "_commands", lambda _: dict.fromkeys(STAGES))
    monkeypatch.setattr(performance, "_execute", execute)
    monkeypatch.setattr(performance, "_cases", lambda *_: [{"component_image_records": 1}])
    monkeypatch.setattr(performance, "_hardware", lambda: {"cpu": "synthetic fixture"})
    result = performance.benchmark(workspace, tmp_path / "benchmark", repetitions=0)
    assert result["runs"][0]["status_differences_from_frozen"] == 0
    assert {path: path.read_bytes() for path in before} == before


def test_isolated_comparison_excludes_timers_but_detects_evidence_drift():
    frozen = [{
        "component_id": "fixture", "final_status": "UNCERTAIN",
        "evidence_provenance": {"classical_match": {"score": 0.4, "feature_seconds": 5, "search_seconds": 5}},
    }]
    candidate = deepcopy(frozen)
    match = candidate[0]["evidence_provenance"]["classical_match"]
    match["feature_seconds"] = 1
    match["search_seconds"] = 1
    assert compare_inspection_records(frozen, candidate) == {
        "status_differences_from_frozen": 0, "non_timing_record_differences_from_frozen": 0,
    }
    match["score"] = 0.5
    assert compare_inspection_records(frozen, candidate)["non_timing_record_differences_from_frozen"] == 1


def test_rollup_keeps_initial_runtime_out_of_measured_medians():
    runs = []
    for kind, duration in (("initial", 8), ("measured", 2), ("measured", 4)):
        runs.append({
            "kind": kind, "end_to_end_seconds": duration, "stages": [sample_stage(stage) for stage in STAGES],
            "component_image_records": 2, "component_image_records_per_second": 2 / duration,
            "peak_working_set_bytes": 100, "artifact_count": 6, "artifact_size_bytes": 72,
            "cases": [{"case_id": "fixture", "component_image_records": 2,
                       "global_registration_wall_seconds": duration / 2,
                       "classical_preparation_seconds": duration / 4,
                       "visualization_seconds": duration / 4}],
        })
    result = performance_rollup({"runs": runs})
    assert result["initial_seconds"] == 8
    assert result["measured_median_seconds"] == 3
    assert result["per_case_measured_median_seconds"]["fixture"]["global_registration_wall_seconds"] == 1.5


def test_frozen_evaluation_is_deterministic_and_read_only():
    root = Path(__file__).resolve().parents[1]
    sources = [root / path for path in (ANNOTATIONS, LOCALIZATION, PREDICTIONS, HYBRID_EVALUATION)]
    if not all(path.is_file() for path in sources):
        pytest.skip("Frozen development artifacts are unavailable")
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    before = {path: digest(path) for path in sources}
    first = evaluate(root)
    second = evaluate(root)
    assert json.dumps(first) == json.dumps(second)
    assert first[0]["reviewed_classifications"] == 8
    assert first[0]["verified_localization_centers"] == 5
    assert {path: digest(path) for path in sources} == before
