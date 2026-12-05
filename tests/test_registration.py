import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image
import pytest

from cadinspect.registration import (
    Correspondence, FailureReason, MatchData, Model, QualityGates, RegistrationConfig,
    RegistrationState, estimate_registration, feature_matches, load_landmarks, reprojection_errors,
    resize_coordinates, select_registration, transform_points, validate_transform,
)


SIZE = 320, 240
POINTS = np.array([[40, 40], [130, 35], [265, 45], [48, 106], [170, 110],
                   [264, 120], [45, 199], [138, 184], [270, 196]], dtype=float)
CONFIG = RegistrationConfig(gates=QualityGates(min_inliers=5))
ROOT = Path(__file__).resolve().parents[1]


def matches(matrix, points=POINTS):
    return MatchData(tuple(Correspondence(tuple(a), tuple(b))
                           for a, b in zip(points, transform_points(points, matrix), strict=True)))


def test_identity_is_diagnostic():
    result = estimate_registration(MatchData(), SIZE, SIZE, Model.IDENTITY, CONFIG)
    assert result.state is RegistrationState.LOW_CONFIDENCE
    assert result.reasons == (FailureReason.DIAGNOSTIC_ONLY,)
    np.testing.assert_array_equal(result.matrix, np.eye(3))
    assert result.metrics.valid_projected_image_coverage == 1
    assert select_registration([result]) is None


@pytest.mark.parametrize(("model", "matrix"), [
    (Model.SIMILARITY, [[1, 0, 11], [0, 1, -5], [0, 0, 1]]),
    (Model.SIMILARITY, [[.9, -.15, 24], [.15, .9, 9], [0, 0, 1]]),
    (Model.AFFINE, [[.98, .07, 5], [.02, .87, 10], [0, 0, 1]]),
    (Model.HOMOGRAPHY, [[1, .09, 3], [-.02, 1, 7], [.0002, -.00015, 1]]),
])
def test_known_transform(model, matrix):
    matrix = np.array(matrix, dtype=float)
    hold_out = matches(matrix, np.array([[78., 146.], [220., 80.]])).points
    result = estimate_registration(matches(matrix), SIZE, SIZE, model, CONFIG, held_out=hold_out)
    assert result.state is RegistrationState.ACCEPTED, result
    assert result.metrics.inliers == len(POINTS)
    assert result.metrics.inlier_ratio == 1
    assert result.metrics.inlier_error.rmse_px < 1e-4
    assert result.metrics.held_out_error.rmse_px < 1e-4
    np.testing.assert_allclose(transform_points(POINTS, result.matrix),
                               transform_points(POINTS, matrix), atol=1e-4, rtol=0)


def test_ransac_rejects_incorrect_correspondence_and_prefers_simple_model():
    pairs = matches(np.eye(3)).points
    data = MatchData(pairs[:-1] + (Correspondence(pairs[-1].cad, (71, 30)),))
    affine = estimate_registration(data, SIZE, SIZE, Model.AFFINE, CONFIG)
    simple = estimate_registration(data, SIZE, SIZE, Model.SIMILARITY, CONFIG)
    assert affine.state is simple.state is RegistrationState.ACCEPTED
    assert simple.inlier_indices == tuple(range(8))
    assert simple.metrics.inlier_ratio == pytest.approx(8 / 9)
    assert select_registration([affine, simple]) is simple


@pytest.mark.parametrize(("data", "model", "reason"), [
    (MatchData(), Model.HOMOGRAPHY, FailureReason.INSUFFICIENT_MATCHES),
    (MatchData((Correspondence((1, 0), (1, 0)), Correspondence((1, 0), (2, 0)))),
     Model.SIMILARITY, FailureReason.INVALID_CORRESPONDENCES),
    (MatchData((Correspondence((-1, 0), (1, 0)), Correspondence((1, 0), (2, 0)))),
     Model.SIMILARITY, FailureReason.INVALID_CORRESPONDENCES),
    (MatchData(tuple(Correspondence((i, i), (i, i)) for i in range(1, 6))),
     Model.AFFINE, FailureReason.DEGENERATE_POINTS),
])
def test_invalid_matches_fail(data, model, reason):
    result = estimate_registration(data, SIZE, SIZE, model, CONFIG)
    assert result.state is RegistrationState.FAILED and result.matrix is None
    assert result.reasons == (reason,)


@pytest.mark.parametrize("matrix", [
    [[1, 0, 0], [0, 0, 0], [0, 0, 1]],
    [[1, 0, float("nan")], [0, 1, 0], [0, 0, 1]],
    [[-1, 0, 190], [0, 1, 0], [0, 0, 1]],
    [[1, 0, 0], [0, 1, 0], [-.01, 0, 1]],
    [[1, 0, 0], [0, .01, 0], [0, 0, 1]],
])
def test_matrix_validation(matrix):
    with pytest.raises(ValueError):
        validate_transform(np.array(matrix), SIZE, SIZE)


def test_landmark_schema_and_held_out_overlap(tmp_path):
    path = tmp_path / "points.json"
    path.write_text('{"fit":[{"cad":[10,12],"real":[20,22],"label":"corner"}]}')
    assert load_landmarks(path).fit == (Correspondence((10, 12), (20, 22), "corner"),)
    path.write_text('{"fit":[{"cad":[10,12],"real":[20,false]}]}')
    with pytest.raises(ValueError, match="finite"):
        load_landmarks(path)
    data = matches(np.eye(3))
    rejected = estimate_registration(data, SIZE, SIZE, Model.AFFINE, CONFIG, held_out=data.points[:1])
    assert rejected.reasons == (FailureReason.INVALID_CORRESPONDENCES,)


def test_quality_gate_reports_held_out_error_and_alpha_coverage():
    valid = np.zeros(SIZE[::-1], dtype=bool)
    valid[:120, :] = True
    held_out = (Correspondence((65, 157), (110, 157)),)
    result = estimate_registration(matches(np.eye(3)), SIZE, SIZE, Model.AFFINE, CONFIG,
                                   held_out=held_out, valid_real=valid)
    assert result.state is RegistrationState.LOW_CONFIDENCE
    assert FailureReason.LARGE_HELD_OUT_ERROR in result.reasons
    assert FailureReason.LOW_VALID_COVERAGE in result.reasons
    assert result.metrics.held_out_error.rmse_px == pytest.approx(45)
    assert result.metrics.valid_projected_image_coverage == pytest.approx(.5)
    assert result.metrics.inlier_error.rmse_px == pytest.approx(0)


def test_coordinate_conjugation_and_reprojection():
    native = np.array([[1, 0, 20], [0, 1, -12], [0, 0, 1]], dtype=float)
    source = resize_coordinates((320, 240), (101, 76))
    target = resize_coordinates((300, 240), (113, 90))
    processed = target @ native @ np.linalg.inv(source)
    restored = np.linalg.inv(target) @ processed @ source
    np.testing.assert_allclose(restored, native, atol=1e-12)
    np.testing.assert_allclose(transform_points(np.array([[0, 0]]), source),
                               [[(101 / 320 - 1) / 2, (76 / 240 - 1) / 2]])
    points = np.array([[2., 3.], [8., 9.]])
    metrics = reprojection_errors(points, points + [[3, 4], [0, 0]], np.eye(3))
    assert metrics.mean_px == metrics.median_px == 2.5
    assert metrics.rmse_px == pytest.approx(5 / np.sqrt(2))


@pytest.mark.parametrize("method", ["sift", "orb"])
def test_downscaled_features_recover_native_translation(method):
    rng = np.random.default_rng(245)
    cad = np.zeros((384, 512, 4), dtype=np.uint8)
    gray = np.zeros(cad.shape[:2], dtype=np.uint8)
    for x, y in rng.integers([35, 35], [470, 341], (130, 2)):
        cv2.circle(gray, (int(x), int(y)), int(rng.integers(3, 11)),
                   int(rng.integers(90, 250)), -1)
    cad[:, :, :3] = gray[:, :, None]
    cad[:, :, 3] = 255
    expected = np.array([[1, 0, 12], [0, 1, 8], [0, 0, 1]], dtype=float)
    real = cv2.warpPerspective(cad, expected, cad.shape[1::-1])
    config = RegistrationConfig(feature_max_side=256, mutual=True, ransac_threshold_px=3,
                                gates=QualityGates(min_inliers=8))
    matching = feature_matches(cad, real, method, config)
    result = estimate_registration(matching, cad.shape[1::-1], real.shape[1::-1],
                                   Model.SIMILARITY, config, method=method)
    assert result.state is RegistrationState.ACCEPTED, result.detail
    assert result.metrics.cad_keypoints > 8 and result.metrics.candidate_matches >= len(matching.points)
    assert result.metrics.inlier_error.rmse_px < 1.5
    np.testing.assert_allclose(transform_points(POINTS, result.matrix),
                               transform_points(POINTS, expected), atol=2, rtol=0)


def test_transparent_texture_yields_no_real_keypoints():
    rng = np.random.default_rng(25)
    image = rng.integers(0, 256, (256, 256, 4), dtype=np.uint8)
    cad = image.copy()
    cad[:, :, 3] = 255
    image[:, :, 3] = 0
    data = feature_matches(cad, image, "sift", CONFIG)
    assert data.cad_keypoints > 0
    assert data.real_keypoints == 0
    assert data.points == ()


@pytest.mark.parametrize("registered", [True, False])
def test_cli_success_and_failure(dataset_files, tmp_path, registered):
    root, manifest, _, _, _ = dataset_files
    image = np.zeros((72, 96, 3), dtype=np.uint8)
    image[15:45, 20:60, 0] = 9
    Image.fromarray(image).save(root / "mask.bmp")
    Image.fromarray(image).save(root / "cad.png")
    Image.fromarray(image).save(root / "real.png")
    landmarks = tmp_path / "landmarks.json"
    coords = [(20, 15), (59, 15), (20, 44), (59, 44)] if registered else [(20, 15)]
    landmarks.write_text(json.dumps({"fit": [{"cad": xy, "real": xy} for xy in coords]}))
    out = tmp_path / "out"
    process = subprocess.run(
        [sys.executable, str(ROOT / "scripts/register_images.py"), "--manifest", str(manifest),
         "--assembly", "sample", "--method", "manual", "--model", "affine",
         "--landmarks", str(landmarks), "--output-dir", str(out), "--write-masks"],
        capture_output=True, text=True, check=False,
    )
    assert process.returncode == (0 if registered else 2), process.stderr
    folder = out / "sample"
    report = json.loads((folder / "registration.json").read_text())
    assert report["state"] == ("ACCEPTED" if registered else "FAILED")
    assert (folder / "landmark_matches.png").is_file()
    projections = json.loads((folder / "projected_components.json").read_text())["components"]
    assert len(projections) == (2 if registered else 0)
    if registered:
        with Image.open(folder / projections[0]["mask_path"]) as binary:
            assert binary.mode == "1"
        assert projections[1]["visibility"] == "NO_CAD_PIXELS"
    else:
        assert report["attempts"][1]["reasons"] == ["insufficient_matches"]
        assert not list(folder.glob("stencil_*_projected.png"))
