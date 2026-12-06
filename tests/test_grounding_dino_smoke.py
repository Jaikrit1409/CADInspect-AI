import pytest

from scripts.grounding_dino_smoke import native_box


def test_native_box_translates_and_clips_to_crop():
    assert native_box((10, 20, 60, 70), (100, 300, 200, 400), (300, 500)) == [110, 320, 160, 370]
    assert native_box((-10, 20, 110, 120), (100, 300, 200, 400), (300, 500)) == [100, 320, 200, 400]


@pytest.mark.parametrize("box", [(float("nan"), 0, 2, 4), (3, 2, 1, 4), (105, 0, 120, 10)])
def test_native_box_rejects_invalid_model_coordinates(box):
    with pytest.raises(ValueError):
        native_box(box, (100, 300, 200, 400), (300, 500))
