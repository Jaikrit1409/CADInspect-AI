"""Check independent annotation validation and localization metrics."""
import pytest

from scripts.evaluate_localization import BOX, CENTER, measure, validate


CASES = {"sample--001": {"image_size_wh": [100, 80]}}


def annotation(**updates):
    return {
        "component_id": "sample--001", "image_size_wh": [100, 80], "status": "PRESENT",
        CENTER: [20, 30], BOX: [10, 20, 30, 40], "reviewer": "Reviewer",
        "verification_source": "Original photograph", "localization_verified": True,
        **updates,
    }


def test_measures_native_signed_error_normalized_error_and_iou():
    row = annotation()
    assert validate({"entries": [row]}, CASES)["sample--001"] == row
    assert measure(row, [23, 26], [20, 20, 40, 40], [0, 0, 30, 40]) == {
        "center_state": "measured", "box_state": "measured", "dx_px": 3, "dy_px": -4,
        "error_px": 5, "error_over_expected_diagonal": .1, "bbox_iou": pytest.approx(1 / 3),
    }


@pytest.mark.parametrize("updates", [
    {"image_size_wh": [100, 81]}, {"component_id": "other"}, {"status": "LIKELY"},
    {"reviewer": " "}, {"verification_source": None}, {CENTER: [100, 0]},
    {CENTER: [0, -1]}, {CENTER: [True, 5]}, {BOX: [0, 0, 101, 80]},
    {BOX: [10, 20, 10, 40]}, {"status": "ABSENT"}, {CENTER: None, BOX: None},
])
def test_rejects_invalid_annotation(updates):
    with pytest.raises(ValueError):
        validate({"entries": [annotation(**updates)]}, CASES)


def test_rejects_duplicates():
    with pytest.raises(ValueError, match="duplicate"):
        validate({"entries": [annotation(), annotation()]}, CASES)


def test_unverified_and_missing_fields_do_not_generate_errors():
    row = annotation(status="UNCERTAIN", localization_verified=False, **{CENTER: None, BOX: None})
    validate({"entries": [row]}, CASES)
    unavailable = measure(row, [10, 20], [10, 10, 20, 20], [10, 10, 20, 20])
    assert unavailable["error_px"] is None and unavailable["bbox_iou"] is None
    assert unavailable["center_state"] == "unavailable_unverified_annotation"
    box_only = annotation(**{CENTER: None})
    result = measure(box_only, None, [10, 20, 30, 40], None)
    assert result["center_state"] == "unavailable_missing_center"
    assert result["bbox_iou"] == 1
    assert measure(annotation(), None, None, None)["center_state"] == "unavailable_candidate_center"
