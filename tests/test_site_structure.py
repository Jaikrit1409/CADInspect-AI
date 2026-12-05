import cv2
import numpy as np
import pytest

from cadinspect.site_structure import describe_site, polygon_fit


CENTER = (85, 85)


def scene():
    return np.full((171, 171), 150, np.uint8)


def inspect(image, valid=None):
    return describe_site(image, np.ones(image.shape[:2], bool) if valid is None else valid, CENTER, 68.)


@pytest.mark.parametrize("light_offset", [0, 25])
def test_structured_opening_and_moderate_lighting(light_offset):
    image = scene()
    cv2.circle(image, CENTER, 32, 180, -1)
    cv2.circle(image, CENTER, 29, 75, -1)
    result = inspect(image + light_offset)
    assert result["occupancy"] == "EMPTY"
    assert result["features"]["rim"]["edge_coverage"] > .5
    assert result["exact_component"] is None


def test_darkness_without_local_rim_is_uncertain():
    result = inspect(np.full_like(scene(), 30))
    assert result["occupancy"] == "UNCERTAIN"
    assert result["features"]["rim"] is None


def test_textured_raised_face_can_support_occupied_without_identity():
    image = scene()
    cv2.circle(image, CENTER, 31, 195, -1)
    for x, y in [(80, 82), (76, 96), (98, 84), (89, 69), (92, 96)]:
        cv2.circle(image, (x, y), 4, 65, -1)
    result = inspect(image)
    assert result["occupancy"] == "OCCUPIED"
    assert result["exact_component"] is None


def test_polygon_shape_alone_is_not_identity():
    contour = np.array([[53,85],[67,58],[101,57],[118,85],[101,114],[67,113]])
    edges = np.zeros_like(scene())
    cv2.polylines(edges, [contour], True, 1)
    assert len(polygon_fit(edges != 0, CENTER, 68.)["vertices_xy"]) == 6


def test_partial_rim_does_not_require_closed_contour():
    image = scene()
    cv2.circle(image, CENTER, 32, 70, -1)
    image[:, :75] = 150
    feature = inspect(image)["features"]["rim"]
    assert feature is not None
    assert .40 <= feature["edge_coverage"] < 1


def test_alpha_and_small_sites_abstain():
    image = scene()
    assert inspect(image, np.zeros(image.shape, bool))["features"] is None
    assert describe_site(image, np.ones(image.shape, bool), CENTER, 8.)["occupancy"] == "UNCERTAIN"
