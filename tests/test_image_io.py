import numpy as np
from PIL import Image
import pytest

from cadinspect.image_io import load_image, load_mask


@pytest.mark.parametrize(("mode", "color"), [("RGB", (91, 23, 8)), ("RGBA", (12, 90, 33, 55))])
def test_png_preserves_resolution_channels_and_alpha(mode, color, tmp_path):
    path = tmp_path / "input.png"
    Image.new(mode, (5, 2), color).save(path)
    pixels, metadata = load_image(path)
    assert pixels.shape == (2, 5, len(color))
    assert tuple(pixels[1, 4]) == color
    assert metadata.size == (5, 2)
    assert metadata.mode == mode
    assert metadata.dtype == "uint8"
    assert metadata.alpha_range == ((55, 55) if mode == "RGBA" else None)


def test_bmp_mask_preserves_rgb_values(tmp_path):
    path = tmp_path / "mask.bmp"
    expected = np.array([[[255, 0, 0], [1, 0, 0], [0, 0, 0]]], dtype=np.uint8)
    Image.fromarray(expected).save(path)
    pixels, metadata = load_mask(path)
    np.testing.assert_array_equal(pixels, expected)
    assert metadata.format == "BMP"


def test_wrong_mask_encoding(tmp_path):
    path = tmp_path / "mask.bmp"
    Image.new("RGB", (2, 2), (0, 0, 8)).save(path)
    with pytest.raises(ValueError, match="StencilValue"):
        load_mask(path)


def test_unreadable_image(tmp_path):
    path = tmp_path / "bad.png"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="bad.png"):
        load_image(path)


def test_unsupported_image_mode(tmp_path):
    path = tmp_path / "gray.png"
    Image.new("L", (1, 1)).save(path)
    with pytest.raises(ValueError, match="unsupported mode L"):
        load_image(path)
