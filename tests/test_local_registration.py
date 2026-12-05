import cv2
import numpy as np
import pytest

from cadinspect.local_registration import LocalConfig, refine, warp_stencil


ANCHOR = np.array([110, 110])
CONFIG = LocalConfig(radius_px=24)


def fixture(occupied, shift=(9, -7), scale=1.03):
    cad = np.full((221, 221), 45, np.uint8)
    cv2.rectangle(cad, (38, 44), (186, 177), 148, 3)
    cv2.line(cad, (51, 68), (92, 74), 220, 3)
    cv2.line(cad, (156, 143), (181, 119), 185, 3)
    cv2.circle(cad, (59, 153), 9, 208, 3)
    stencil = np.zeros_like(cad)
    cv2.circle(stencil, tuple(ANCHOR), 19, 1, -1)
    photo = cad.copy()
    cv2.circle(cad, tuple(ANCHOR), 19, 202, -1)
    cv2.circle(photo, tuple(ANCHOR), 19, 190 if occupied else 120, -1)
    if occupied:
        cv2.line(photo, (99, 110), (121, 110), 30, 3)
    else:
        cv2.circle(photo, tuple(ANCHOR), 15, 15, -1)
    center = ANCHOR + shift
    trans = center - scale * ANCHOR
    photo = cv2.warpAffine(photo, np.array([[scale, 0, trans[0]], [0, scale, trans[1]]]), cad.shape[::-1])
    photo = (photo * .72 + 23).astype(np.uint8)
    return cad, photo, stencil != 0, np.ones_like(stencil, bool), center


@pytest.mark.parametrize("occupied", [True, False])
def test_registers_from_context_with_or_without_fastener(occupied):
    cad, photo, stencil, valid, center = fixture(occupied)
    result = refine(cad, photo, stencil, valid, valid, ANCHOR, 38, hardware=True, config=CONFIG)
    assert result["reason"] == "accepted"
    assert np.linalg.norm(np.asarray(result["center_xy"]) - center) <= 2
    assert result["best"]["scale"] == pytest.approx(1.03, abs=.03)


def test_alpha_and_flat_photo_withhold_estimate():
    cad, photo, stencil, valid, _ = fixture(False)
    for image, alpha in ((photo, ~valid), (np.zeros_like(photo), valid)):
        result = refine(cad, image, stencil, valid, alpha, ANCHOR, 38, config=CONFIG)
        assert result["center_xy"] is None


def test_repeating_context_is_ambiguous():
    cad = np.full((221, 221), 20, np.uint8)
    photo = cad.copy()
    for y in range(25, 196, 25):
        for x in range(27, 195, 15):
            cv2.circle(photo, (x, y), 3, 230, -1)
            if 56 <= x <= 160 and 50 <= y <= 175:
                cv2.circle(cad, (x, y), 3, 230, -1)
    valid = np.ones_like(cad, bool)
    result = refine(cad, photo, ~valid, valid, valid, ANCHOR, 30,
                    config=LocalConfig(radius_px=24, scales=(1.,)))
    assert result["ambiguous"]
    assert result["center_xy"] is None


def test_warp_preserves_disconnected_islands():
    mask = np.zeros((35, 40), bool)
    mask[10, 10] = mask[20, 20] = True
    moved = warp_stencil(mask, (10, 10), (13, 8), 1.)
    assert {tuple(yx) for yx in np.argwhere(moved)} == {(8, 13), (18, 23)}
