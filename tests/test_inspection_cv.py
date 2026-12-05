"""Controlled, synthetic tests for the classical CV evidence pipeline."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image
import pytest

from cadinspect.change_detection import change_for_component, compare_photos
from cadinspect.detection import (
    ComponentEvidence, RegistrationEvidence, VerifiedEmptyEvidence, classify,
)
from cadinspect.features import boundary_points, visual_features
from cadinspect.inspection_regions import (
    ApproximateAlignment, SearchConfig, build_region, choose_approximate_alignment,
)
from cadinspect.matching import Candidate, LocalMatch, MatchConfig, competing_evidence, match_region
from cadinspect.projection import ProjectedComponent, ProjectionVisibility
from cadinspect.registration import (
    Correspondence, ErrorStats, Model, QualityMetrics, RegistrationResult, RegistrationState,
)
from cadinspect.schemas import InspectionStatus


ROOT = Path(__file__).resolve().parents[1]


def registration(model, rmse):
    points = tuple(Correspondence(xy, xy) for xy in ((20, 20), (160, 40), (80, 150)))
    return RegistrationResult(
        "identity" if model is Model.IDENTITY else "manual", model,
        RegistrationState.LOW_CONFIDENCE if model is Model.IDENTITY else RegistrationState.ACCEPTED,
        np.eye(3), (200, 200), (200, 200),
        QualityMetrics(held_out_error=ErrorStats(3, rmse, rmse, rmse),
                       valid_projected_foreground_coverage=1., plausible=True),
        held_out=points,
    )


def test_held_out_identity_beats_fit_only_homography():
    identity = registration(Model.IDENTITY, 10)
    homography = registration(Model.HOMOGRAPHY, 15)
    choice = choose_approximate_alignment([homography, identity], 22000)
    assert choice.result is identity
    assert identity.state is RegistrationState.LOW_CONFIDENCE
    assert choice.held_out_rmse_px == 10
    assert choose_approximate_alignment([identity, registration(Model.AFFINE, 4)], 22000).result.model is Model.AFFINE
    assert choose_approximate_alignment([replace(identity, held_out=())], 22000).result is None


def projected(mask, x, y, size):
    h, w = mask.shape
    return ProjectedComponent(9, "part", size, ProjectionVisibility.IN_FRAME, (x, y), mask,
                              int(mask.sum()), (x, y, x+w, y+h))


def rgb(gray):
    return np.repeat(gray[:, :, None], 3, axis=2)


ALIGNMENT = ApproximateAlignment(None, 4., .10, 3, True, ())


def test_region_clipping_coordinate_conversion_and_fragment_preservation():
    photo = np.zeros((80, 90, 4), dtype=np.uint8)
    mask = np.zeros((20, 14), dtype=bool)
    mask[0, 0] = mask[10, 5] = mask[-1, -1] = True
    item = projected(mask, 2, 3, (90, 80))
    valid = np.ones((80, 90), dtype=bool)
    valid[9:30] = False
    item = replace(item, invalid_alpha_px=2)
    region = build_region(item, photo, photo, valid, ALIGNMENT,
                          SearchConfig(base_padding_px=3, size_fraction=.2, max_shift_px=10, context_px=3))
    assert region.search_bbox[:2] == (0, 0)
    assert region.shift_radius_px == 10
    assert region.real_to_local((2, 3)) == region.mask_origin_xy == (2, 3)
    assert region.local_to_real(region.real_to_local((9, 18))) == (9, 18)
    transform = np.array([[.95, .06, 14.], [.02, 1., -2.], [.0002, .0005, 1.]])
    assert region.local_to_cad(region.cad_to_local((9., 18.), transform), transform) == pytest.approx((9., 18.))
    assert np.array_equal(region.expected_mask, mask)
    assert len(boundary_points(region.expected_mask)[0]) == 3
    assert region.valid_fraction == pytest.approx(1/3)


def shape():
    mask = np.zeros((27, 23), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array([[1, 1], [18, 0], [22, 9], [14, 15], [14, 26], [3, 23]])], 1)
    return mask.astype(bool)


def render_shape(mask, translations):
    image = np.full((110, 128), 15, dtype=np.uint8)
    for x, y in translations:
        h, w = mask.shape
        local = image[y:y+h, x:x+w]
        local[mask] = 210
        local[5:9, 7:10] = 105
    return rgb(image)


def test_matching_recovers_known_native_translation():
    mask = shape()
    item = projected(mask, 45, 40, (128, 110))
    cad = render_shape(mask, [(45, 40)])
    photo = render_shape(mask, [(52, 35)])
    region = build_region(item, photo, cad, None, ALIGNMENT, SearchConfig(max_shift_px=14))
    result = match_region(region)
    assert result.best is not None
    assert result.best.displacement_xy == (7, -5)
    assert result.best.edge_similarity > .75
    assert result.best.structural_similarity > .8
    assert not result.ambiguous


def test_repeated_structures_and_competing_stencils_are_flagged():
    mask = shape()
    item = projected(mask, 45, 40, (128, 110))
    cad = render_shape(mask, [(45, 40)])
    photo = render_shape(mask, [(29, 40), (61, 40)])
    region = build_region(item, photo, cad, None, ALIGNMENT,
                          SearchConfig(base_padding_px=21, max_shift_px=20))
    result = match_region(region, MatchConfig(ambiguity_gap=.08))
    assert result.best and result.runner_up and result.ambiguous
    assert competing_evidence({9: result, 10: result}) == {9: (10,), 10: (9,)}


def test_invalid_alpha_small_and_flat_images_return_no_evidence():
    cad = render_shape(shape(), [(45, 40)])
    item = projected(shape(), 45, 40, (128, 110))
    valid = np.zeros(cad.shape[:2], dtype=bool)
    region = build_region(item, cad, cad, valid, ALIGNMENT)
    assert match_region(region).best is None
    assert visual_features(cad, valid).distance is None
    assert visual_features(np.zeros((15, 18), dtype=np.uint8)).distance is None
    tiny = projected(np.ones((1, 1), dtype=bool), 45, 40, (128, 110))
    assert "Too few" in match_region(build_region(tiny, cad, cad, None, ALIGNMENT)).reason


def texture():
    rng = np.random.default_rng(871)
    return rgb(rng.integers(35, 140, size=(240, 320), dtype=np.uint8))


@pytest.mark.parametrize("mode", ["unchanged", "lighting", "translated"])
def test_controlled_photo_pairs(mode):
    base = texture()
    valid = np.ones(base.shape[:2], dtype=bool)
    if mode == "lighting":
        next_photo = (base.astype(np.float32)*1.1+12).astype(np.uint8)
    elif mode == "translated":
        next_photo = cv2.warpAffine(base, np.float32([[1, 0, 3], [0, 1, -2]]), base.shape[1::-1])
    else:
        next_photo = base.copy()
    result = compare_photos(base, next_photo, valid, valid)
    assert result.alignment.verified
    if mode == "translated":
        assert result.alignment.shift_xy == pytest.approx((3, -2), abs=.5)
    else:
        assert result.alignment.shift_xy == (0, 0)
        assert not result.changes.any()
    if mode == "lighting":
        assert "lighting" in result.appearance_note


def test_unrelated_photo_and_dimension_mismatch_withhold_change():
    base = texture()
    valid = np.ones(base.shape[:2], dtype=bool)
    unrelated = base[::-1, ::-1].copy()
    result = compare_photos(base, unrelated, valid, valid)
    assert result.changes is None and not result.alignment.verified
    result = compare_photos(base, unrelated[:120], valid, valid[:120])
    assert result.changes is None and not result.alignment.verified


def test_synthetic_component_removal_and_invalid_alpha():
    empty = texture()
    installed = empty.copy()
    installed[96:132, 112:152] = 230
    support = np.ones(empty.shape[:2], dtype=bool)
    variant_valid = support.copy()
    variant_valid[96:132, 112:116] = False
    result = compare_photos(installed, empty, support, variant_valid)
    assert result.alignment.verified and result.regions
    assert not result.changes[~variant_valid].any()
    part = projected(np.ones((36, 40), dtype=bool), 112, 96, (320, 240))
    evidence = change_for_component(result, part)
    assert evidence.valid_px == 36*36
    assert evidence.changed_fraction > .8


def good_evidence():
    candidate = Candidate((1, 2, 101, 102), (1, 2), .91, .90, .91, 1., .90)
    return ComponentEvidence("a", "p", 9, "panel", 0, 10000, (0, 0, 100, 100), (0, 0),
                             10000, 1, (0, 0, 100, 100), (0, 0, 120, 120), 20, "IN_FRAME", 1., 1.,
                             RegistrationEvidence("identity", "identity", 3., 3, .04, True, True),
                             LocalMatch(best=candidate))


def test_decisions_require_corroboration_and_preserve_zero_area():
    row = good_evidence()
    assert classify(row).status is InspectionStatus.PRESENT
    assert classify(replace(row, cad_area_px=0)).status is InspectionStatus.NOT_ASSESSABLE
    assert classify(replace(row, valid_fraction=0.)).status is InspectionStatus.NOT_ASSESSABLE
    for uncertain in (
        replace(row, largest_region_px=4),
        replace(row, valid_fraction=.6),
        replace(row, match=LocalMatch(reason="Low information.")),
        replace(row, competing_stencils=(10,)),
    ):
        assert classify(uncertain).status is InspectionStatus.UNCERTAIN


def test_synthetic_absence_requires_verified_empty_support():
    from cadinspect.change_detection import ComponentChange

    row = good_evidence()
    best = replace(row.match.best, edge_similarity=.2)
    removed = replace(row, match=LocalMatch(best=best),
                      change=ComponentChange(10000, 9000, .90, 100, 80))
    assert classify(removed).status is InspectionStatus.UNCERTAIN
    assert classify(replace(removed, verified_empty=VerifiedEmptyEvidence("Synthetic empty template", .94))).status is InspectionStatus.ABSENT


@pytest.mark.parametrize("supported", [True, False])
def test_inspection_cli_preserves_rows_with_or_without_support(dataset_files, tmp_path, supported):
    root, manifest, _, _, _ = dataset_files
    image = np.zeros((100, 130, 3), dtype=np.uint8)
    image[20:80, 25:105, 0] = 9
    Image.fromarray(image).save(root / "mask.bmp")
    rendered = np.where(image > 0, 210, 5).astype(np.uint8)
    Image.fromarray(rendered).save(root / "cad.png")
    Image.fromarray(rendered).save(root / "real.png")
    points = [(42, 33), (89, 36), (62, 62)]
    if supported:
        (tmp_path / "sample.json").write_text(json.dumps(
            {"fit": [], "held_out": [{"cad": xy, "real": xy} for xy in points]}), encoding="utf-8")
    out = tmp_path / "out"
    result = subprocess.run([sys.executable, str(ROOT / "scripts/inspect_components.py"),
        "--manifest", str(manifest), "--output-dir", str(out), "--landmarks-dir", str(tmp_path),
        "--photo", "sample"], cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == (0 if supported else 2), result.stderr
    report = json.loads((out / "sample" / "inspection.json").read_text())
    rows = json.loads((out / "sample" / "component_evidence.json").read_text())["components"]
    assert len(rows) == 2 and rows[1]["decision"]["status"] == "NOT_ASSESSABLE"
    assert report["registration"]["approximate"] is supported
    assert bool(rows[0]["artifacts"]) is supported
    assert (out / "sample" / "local_matches.png").exists()
