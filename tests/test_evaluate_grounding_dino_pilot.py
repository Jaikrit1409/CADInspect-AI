from pathlib import Path

import pytest

from scripts.evaluate_grounding_dino_pilot import aggregate, conflicts, overlap, read, validate


def sample():
    return {"id": "crop", "category": "nut", "crop_native_xyxy": [10, 20, 50, 60],
            "original_size_wh": [100, 100], "input_crop_size_wh": [40, 40],
            "raw_query_max_scores": [.3, .55], "detections": [
                {"box_crop_xyxy": [-2, 3, 10, 13], "box_native_xyxy": [10, 23, 20, 33],
                 "label": "nut", "score": .55}]}


def test_validation_preserves_native_coordinates_and_rejects_misalignment():
    run = sample()
    validate(run, .3)
    assert run["detections"][0]["box_native_xyxy"] == [10, 23, 20, 33]
    run["detections"][0]["box_native_xyxy"][0] += 1
    with pytest.raises(ValueError, match="Invalid native box"):
        validate(run, .3)


def test_overlap_distinguishes_containment_from_iou():
    assert overlap([0, 0, 10, 10], [1, 1, 3, 3]) == (.04, 1)
    assert overlap([0, 0, 1, 1], [1, 0, 2, 1]) == (0, 0)


def test_aggregation_retains_conflicting_candidates_and_zero_counts():
    run = sample()
    regions, candidates = aggregate([run, run | {"category": "opening"},
                                      run | {"category": "bolt", "detections": []}])
    assert regions == {"crop": {"nut": 1, "opening": 1, "bolt": 0}}
    assert len(conflicts(candidates)) == 1
    assert {r["evidence"] for r in candidates} == {"unadjudicated_localization_candidate"}
    assert "evidence" not in run["detections"][0]
    with pytest.raises(ValueError, match="Duplicate run"):
        aggregate([run, run])


def test_missing_and_malformed_predictions(monkeypatch):
    path = Path("predictions.json")

    def missing(*args, **kwargs):
        raise FileNotFoundError(path)

    monkeypatch.setattr(Path, "read_text", missing)
    with pytest.raises(ValueError, match="Cannot read"):
        read(path)
    monkeypatch.setattr(Path, "read_text", lambda *args, **kwargs: "{")
    with pytest.raises(ValueError, match="Cannot read"):
        read(path)
    with pytest.raises(ValueError, match="Malformed run"):
        validate({}, .3)
    with pytest.raises(ValueError, match="retained queries"):
        validate(sample() | {"raw_query_max_scores": [.2]}, .3)
