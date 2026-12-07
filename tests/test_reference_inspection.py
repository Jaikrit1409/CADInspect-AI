import json

import numpy as np
import pytest
from PIL import Image

from scripts.reference_inspection import inspect
from scripts.reference_visualization import annotate


def create_inputs(tmp_path):
    reference = np.full(
        (512, 512, 4), 100, dtype=np.uint8
    )
    reference[:, :, 3] = 255

    target = reference.copy()

    stencil = np.zeros(
        (512, 512, 3), dtype=np.uint8
    )

    stencil[200:260, 200:260, 0] = 1

    mapping = {
        "Mask.bmp": [
            {
                "NodeId": 1,
                "Name": "Synthetic component",
                "StencilValue": 1
            },
            {
                "NodeId": 2,
                "Name": "Invisible component",
                "StencilValue": 2
            }
        ]
    }

    paths = [
        tmp_path / "reference.png",
        tmp_path / "target.png",
        tmp_path / "Mask.bmp",
        tmp_path / "mapping.json"
    ]

    Image.fromarray(reference).save(paths[0])
    Image.fromarray(target).save(paths[1])
    Image.fromarray(stencil).save(paths[2])

    paths[3].write_text(
        json.dumps(mapping), encoding="utf-8"
    )

    return paths, reference, target, stencil


def test_identical_images(tmp_path):
    paths, _, _, _ = create_inputs(tmp_path)

    report, change = inspect(*paths)

    assert not change.any()

    rows = {
        row["id"]: row
        for row in report["variants"][0]["components"]
    }

    assert rows[1]["anomaly_status"] == "NO_CHANGE_DETECTED"
    assert rows[1]["presence_status"] == "UNCERTAIN"
    assert rows[2]["anomaly_status"] == "NOT_ASSESSABLE"


def test_localized_change(tmp_path):
    paths, _, target, _ = create_inputs(tmp_path)

    target[190:270, 190:270, :3] = 180

    Image.fromarray(target).save(paths[1])

    report, change = inspect(*paths)

    assert int(change.sum()) == 6400

    assert report["input_validation"]["translation_trials"] == 57

    row = next(
        row for row in report["variants"][0]["components"]
        if row["id"] == 1
    )

    assert row["identity_coverage_pct"] == 100
    assert row["presence_status"] == "UNCERTAIN"


def test_alpha_exclusion(tmp_path):
    paths, _, target, _ = create_inputs(tmp_path)

    target[200:220, 200:220, :3] = 200
    target[200:220, 200:220, 3] = 0

    Image.fromarray(target).save(paths[1])

    report, change = inspect(*paths)

    assert not change.any()
    assert report["input_validation"]["invalid_pixels"] == 400


def test_alignment_guard(tmp_path):
    paths, _, target, _ = create_inputs(tmp_path)

    target[:, :, :3] = 200

    Image.fromarray(target).save(paths[1])

    with pytest.raises(ValueError, match="correspondence"):
        inspect(*paths)


def test_dimension_mismatch(tmp_path):
    paths, _, target, _ = create_inputs(tmp_path)

    Image.fromarray(target[:100]).save(paths[1])

    with pytest.raises(ValueError, match="dimensions"):
        inspect(*paths)


def test_unknown_stencil(tmp_path):
    paths, _, _, stencil = create_inputs(tmp_path)

    stencil[10, 10, 0] = 99

    Image.fromarray(stencil).save(paths[2])

    with pytest.raises(ValueError, match="Unknown stencil"):
        inspect(*paths)


def test_visualization(tmp_path):
    _, reference, target, stencil = create_inputs(tmp_path)

    valid = np.ones((512, 512), dtype=bool)
    valid[0, 0] = False

    change = np.zeros((512, 512), dtype=bool)
    change[210:240, 210:240] = True

    records = [{
        "id": 1,
        "name": "Synthetic component",
        "anomaly_status": "SIGNIFICANT_CHANGE",
        "presence_status": "UNCERTAIN"
    }]

    cad, photo, highlighted = annotate(
        reference[:, :, :3],
        target[:, :, :3],
        stencil[:, :, 0],
        change,
        records,
        valid
    )

    assert cad.shape == (512, 512, 3)
    assert photo.shape == (512, 512, 3)

    assert len(highlighted) == 1
    assert highlighted[0]["id"] == 1

    assert highlighted[0]["presence_status"] == "UNCERTAIN"

    assert tuple(photo[0, 0]) == (217, 70, 239)

    assert not np.array_equal(
        cad, reference[:, :, :3]
    )


def test_disconnected_fragment_suppression():
    shape = (256, 256)

    cad = np.full(
        (*shape, 3), 100, dtype=np.uint8
    )

    photo = cad.copy()

    stencil = np.zeros(shape, dtype=np.uint8)

    stencil[40:100, 40:100] = 1
    stencil[160:200, 160:200] = 1

    change = np.zeros(shape, dtype=bool)
    change[45:95, 45:95] = True

    valid = np.ones(shape, dtype=bool)

    records = [{
        "id": 1,
        "name": "Disconnected component",
        "anomaly_status": "SIGNIFICANT_CHANGE",
        "presence_status": "UNCERTAIN"
    }]

    cad_result, photo_result, highlighted = annotate(
        cad, photo, stencil, change, records, valid
    )

    assert not np.array_equal(
        photo_result[50:90, 50:90],
        photo[50:90, 50:90]
    )

    assert np.array_equal(
        photo_result[160:200, 160:200],
        photo[160:200, 160:200]
    )

    assert not np.array_equal(
        cad_result[160:200, 160:200],
        cad[160:200, 160:200]
    )

    assert highlighted[0]["supported_photo_pixels"] == 3600
    assert highlighted[0]["suppressed_stencil_pixels"] == 1600
