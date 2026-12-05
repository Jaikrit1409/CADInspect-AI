from dataclasses import replace

import cv2
import numpy as np
import pytest

from cadinspect.components import CropPadding, extract_components
from cadinspect.projection import ProjectionVisibility, project_component
from cadinspect.registration import Model, QualityMetrics, RegistrationResult, RegistrationState
from cadinspect.schemas import ComponentDefinition


def reference():
    stencil = np.zeros((30, 40, 3), dtype=np.uint8)
    stencil[6:10, 5:8, 0] = 3
    stencil[15:19, 20:23, 0] = 3
    parts = [ComponentDefinition(0, "bracket", 3), ComponentDefinition(0, "hidden", 5)]
    return tuple(extract_components("fixture", stencil, stencil, parts, CropPadding(3)))


def accepted(matrix):
    return RegistrationResult("manual", Model.AFFINE, RegistrationState.ACCEPTED,
                              np.asarray(matrix, dtype=float), (40, 30), (40, 30), QualityMetrics())


def test_projection_with_crop_origin_matches_native_warp():
    ref, _ = reference()
    before = ref.mask_crop.copy()
    fit = accepted([[1, 0, 4], [0, 1, 3], [0, 0, 1]])
    projected = project_component(ref, fit)
    assert ref.crop_origin_xy == (2, 3)
    assert projected.origin_xy == (9, 9)
    assert projected.bbox_xyxy_exclusive == (9, 9, 27, 22)
    assert projected.centroid_xy == (17.5, 15)
    assert projected.area_px == 24
    assert projected.mask_crop.dtype == np.bool_
    assert projected.visibility is ProjectionVisibility.IN_FRAME
    native = cv2.warpPerspective(ref.reconstruct_mask().astype(np.uint8), fit.matrix,
                                 fit.real_size, flags=cv2.INTER_NEAREST)
    np.testing.assert_array_equal(projected.reconstruct_mask(), native != 0)
    np.testing.assert_array_equal(ref.mask_crop, before)
    assert cv2.connectedComponents(projected.mask_crop.astype(np.uint8))[0] == 3


def test_perspective_crop_projection_matches_full_warp():
    ref, _ = reference()
    fit = replace(accepted([[.95, .03, -1], [-.02, 1, 1], [.002, .0007, 1]]),
                  model=Model.HOMOGRAPHY)
    projected = project_component(ref, fit)
    native = cv2.warpPerspective(ref.reconstruct_mask().astype(np.uint8), fit.matrix,
                                 fit.real_size, flags=cv2.INTER_NEAREST)
    np.testing.assert_array_equal(projected.reconstruct_mask(), native != 0)


def test_projection_clipping_and_alpha_are_measured_separately():
    ref, _ = reference()
    fit = accepted([[1, 0, -6], [0, 1, 0], [0, 0, 1]])
    valid = np.ones((30, 40), dtype=bool)
    valid[6:10, 0] = False
    projected = project_component(ref, fit, valid)
    assert projected.clipped_px == 4
    assert projected.area_px == 20
    assert projected.invalid_alpha_px == 4
    assert projected.valid_area_px == 16
    assert projected.visibility is ProjectionVisibility.PARTIALLY_VISIBLE
    all_invalid = project_component(ref, fit, np.zeros_like(valid))
    assert all_invalid.visibility is ProjectionVisibility.NO_VALID_ALPHA
    assert all_invalid.area_px == 20 and all_invalid.valid_area_px == 0


def test_out_of_frame_and_zero_area_are_distinct():
    visible, hidden = reference()
    fit = accepted([[1, 0, 100], [0, 1, 0], [0, 0, 1]])
    outside = project_component(visible, fit)
    assert outside.visibility is ProjectionVisibility.OUT_OF_FRAME
    assert outside.clipped_px == 24 and outside.mask_crop is None
    zero = project_component(hidden, fit)
    assert zero.visibility is ProjectionVisibility.NO_CAD_PIXELS
    assert zero.clipped_px == 0 and zero.area_px == 0 and zero.bbox_xyxy_exclusive is None
    assert not zero.reconstruct_mask().any()


@pytest.mark.parametrize("state", [RegistrationState.LOW_CONFIDENCE, RegistrationState.FAILED])
def test_registration_failure_propagates(state):
    ref, _ = reference()
    with pytest.raises(ValueError, match="accepted"):
        project_component(ref, replace(accepted(np.eye(3)), state=state))


def test_half_pixel_ties_are_independent_of_crop_origin():
    stencil = np.zeros((8, 12, 3), dtype=np.uint8)
    stencil[3, [2, 3, 6], 0] = 3
    parts = [ComponentDefinition(0, "bracket", 3)]
    cad = stencil.copy()
    tight, = extract_components("fixture", cad, stencil, parts, CropPadding(0))
    padded, = extract_components("fixture", cad, stencil, parts, CropPadding(1))
    fit = replace(accepted([[1, 0, .5], [0, 1, 0], [0, 0, 1]]),
                  cad_size=(12, 8), real_size=(12, 8))
    expected = np.zeros((8, 12), dtype=bool)
    expected[3, [2, 3, 6, 7]] = True
    for item in (tight, padded):
        np.testing.assert_array_equal(project_component(item, fit).reconstruct_mask(), expected)
