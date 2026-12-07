from PIL import Image

from scripts.grounding_dino_native import (
    alpha_tile, candidate_decision, compare_points, crop_bounds, footprint_for, geometry_review, select,
)
from scripts.grounding_dino_smoke import native_box


def test_native_crop_boundaries_and_transform():
    bounds = crop_bounds((4, 5), (20, 30), (200, 150), "tight")
    assert bounds == [0, 0, 52, 53]
    bounds = crop_bounds((195, 145), (20, 30), (200, 150), "tight")
    assert bounds == [147, 97, 200, 150]
    assert native_box([1, 2, 6, 9], bounds, (200, 150)) == [148, 99, 153, 106]


def test_alpha_mask_blocks_candidate_even_after_neutral_fill():
    image = Image.new("RGBA", (20, 20), (255, 20, 20, 255))
    image.paste((255, 20, 20, 0), (0, 0, 10, 20))
    rgb, valid, fraction = alpha_tile(image, [0, 0, 20, 20])
    assert fraction == .5 and rgb.getpixel((2, 2)) == (128, 128, 128)
    review = geometry_review([0, 0, 10, 10], (5, 5), (10, 10), [0, 0, 20, 20], valid)
    assert review["expected_box_iou"] == 1 and review["crop_coverage"] == .25
    assert review["rejections"] == ["invalid_alpha"]


def test_dominant_cluster_ignores_distant_fragments_but_respects_ambiguity():
    row = {"localization": {"ambiguous": False, "method": "guarded_identity", "center_xy": [10, 10]}}
    geom = {"ambiguous": False, "clusters": [{"box": [4, 6, 16, 14]}, {"box": [90, 90, 91, 92]}]}
    assert footprint_for(row, geom) == [12, 8]
    assert footprint_for(row, geom | {"ambiguous": True}) is None
    assert footprint_for(row, geom | {"clusters": [{"box": [1, 1, 3, 3]}]}) is None


def test_duplicate_locations_preserve_labels_and_distinct_sites_abstain():
    a = {"id": "a", "label": "washer", "scale": "tight", "center_xy": [10, 10],
         "box_native_xyxy": [0, 0, 20, 20], "distance_to_guard_px": 0, "rejections": []}
    b = a | {"id": "b", "label": "opening", "scale": "medium"}
    picked = select([a, b], (20, 20))
    assert picked["automatic_xy"] == [10, 10]
    assert picked["hypotheses"][0]["labels"] == ["opening", "washer"]
    incomplete = candidate_decision({"state": "eligible", "footprint_wh": (20, 20)}, [a, b],
                                    {"tight": "completed", "medium": "completed", "wide": "missing"})
    assert incomplete["state"] == "incomplete_predictions"
    assert compare_points(incomplete, [10, 10]) == (None, [10, 10])
    c = a | {"id": "c", "center_xy": [25, 10], "box_native_xyxy": [15, 0, 35, 20]}
    ambiguous = select([a, b, c], (20, 20))
    assert ambiguous["state"] == "ambiguous"
    assert compare_points(ambiguous, [26, 10]) == (None, [25, 10])


def test_missing_predictions_cannot_supply_automatic_or_oracle_result():
    missing = select([], (20, 20))
    assert compare_points(missing, [1, 2]) == (None, None)
