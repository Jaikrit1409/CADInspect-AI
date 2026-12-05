"""Tests for optional feature geometry and compact JSON without model downloads."""

import numpy as np
import pytest

from cadinspect.deep_features import Embeddings, bounded_spatial_match, cosine_similarity, prepare_crop
from scripts.compact_qwen_diagnostic import validate


def test_preprocessing_keeps_aspect_and_alpha_out_of_patch_pooling():
    image = np.full((14, 28, 4), 255, dtype=np.uint8)
    image[:, 14:, 3] = 0
    target = np.ones(image.shape[:2], dtype=bool)
    result = prepare_crop(image, target)
    assert result.pixels.shape == (14, 28, 3)
    assert result.scale_xy == (1., 1.)
    np.testing.assert_array_equal(result.patch_valid, [[True, False]])
    np.testing.assert_array_equal(result.target_weights, [[1, 0]])


def test_small_crop_is_padded_without_upscaling_or_phantom_features():
    image = np.zeros((5, 7, 3), dtype=np.uint8)
    result = prepare_crop(image)
    assert result.scale_xy == (1., 1.)
    assert result.pixels.shape == (14, 14, 3)
    assert not result.patch_valid.any() and not result.target_weights.any()


def test_masked_global_and_bounded_patch_matching():
    base = np.eye(3, dtype=np.float32).reshape(1, 3, 3)
    reference = Embeddings(base[0, 0], base, np.ones((1, 3), bool), np.ones((1, 3)), (1., 1.))
    search = np.zeros((3, 8, 3), dtype=np.float32)
    search[1, 3:6] = base[0]
    candidate = Embeddings(base[0, 0], search, np.ones((3, 8), bool), np.zeros((3, 8)), (1., 1.))
    assert cosine_similarity(reference.masked_global(), reference.masked_global()) == pytest.approx(1)
    assert candidate.masked_global() is None
    result = bounded_spatial_match(reference, candidate, (2, 1), 2)
    assert result.offset_xy_patches == (1, 0)
    assert result.similarity == pytest.approx(1) and not result.ambiguous
    search[1, :3] = base[0]
    assert bounded_spatial_match(reference, candidate, (2, 1), 2).ambiguous


@pytest.mark.parametrize("invalid", [
    '{"status":"UNCERTAIN","evidence":"","limitation":"quality"}',
    '{"status":"UNCERTAIN","status":"ABSENT","evidence":"x","limitation":"quality"}',
    '{"status":"unknown","evidence":"x","limitation":"quality"}',
    '{"status":"UNCERTAIN","evidence":"x","limitation":"impossible"}',
])
def test_compact_schema_rejects_malformed_answers(invalid):
    with pytest.raises(ValueError):
        validate(invalid)


def test_compact_schema_preserves_provisional_observation():
    assert validate('{"status":"UNCERTAIN","evidence":"blurred edge","limitation":"quality"}')["status"] == "UNCERTAIN"
