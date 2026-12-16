"""F3 预处理流水线测试：解码、EXIF 方向、缩放与归一化。"""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image

from app.data_utils.preprocess import (
    denormalize_tensor,
    inspect_image,
    load_image_rgb,
    normalize_array,
    preprocess_bytes,
    preprocess_path,
    resize_square,
)
from app.errors import ValidationError


def make_image_bytes(
    size: tuple[int, int] = (40, 30),
    color: tuple[int, int, int] = (120, 60, 200),
    fmt: str = "PNG",
    exif_orientation: int | None = None,
) -> bytes:
    image = Image.new("RGB", size, color)
    buffer = io.BytesIO()
    if exif_orientation is not None:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        image.save(buffer, format=fmt, exif=exif)
    else:
        image.save(buffer, format=fmt)
    return buffer.getvalue()


def test_inspect_and_decode_image():
    data = make_image_bytes(size=(40, 30), fmt="PNG")
    meta = inspect_image(data)
    assert meta.width == 40
    assert meta.height == 30
    assert meta.source_width == 40
    assert meta.source_height == 30
    assert meta.image_format == "PNG"
    assert meta.orientation_corrected is False

    rgb, loaded_meta = load_image_rgb(data)
    assert rgb.shape == (30, 40, 3)
    assert rgb.dtype == np.uint8
    assert loaded_meta.width == 40
    assert tuple(rgb[0, 0]) == (120, 60, 200)


def test_exif_orientation_correction():
    data = make_image_bytes(size=(40, 20), fmt="JPEG", exif_orientation=6)
    meta = inspect_image(data)
    assert meta.orientation == 6
    assert meta.orientation_corrected is True
    assert meta.source_width == 40
    assert meta.source_height == 20
    # 方向 6 表示顺时针旋转 90 度展示，宽高互换
    assert meta.width == 20
    assert meta.height == 40

    result = preprocess_bytes(data, size=64)
    assert result.image.shape == (64, 64, 3)
    assert result.meta.orientation_corrected is True


def test_preprocess_output_shape_and_roundtrip():
    data = make_image_bytes(size=(100, 50), color=(10, 200, 30))
    result = preprocess_bytes(data, size=256)
    assert result.image.shape == (256, 256, 3)
    assert result.tensor.shape == (3, 256, 256)
    assert result.tensor.dtype == np.float32
    assert result.tensor_shape == (3, 256, 256)
    assert np.isfinite(result.tensor).all()

    restored = denormalize_tensor(result.tensor)
    assert restored.shape == (256, 256, 3)
    assert np.abs(restored.astype(np.int16) - result.image.astype(np.int16)).max() <= 1


def test_resize_and_normalize_helpers():
    rgb, _ = load_image_rgb(make_image_bytes(size=(32, 24)))
    resized = resize_square(rgb, 48)
    assert resized.shape == (48, 48, 3)
    same = resize_square(rgb, 32) if rgb.shape[:2] == (32, 32) else resize_square(rgb, 24)
    assert same.shape[0] == same.shape[1]

    tensor = normalize_array(resized)
    assert tensor.shape == (3, 48, 48)
    assert tensor.dtype == np.float32
    with pytest.raises(ValidationError):
        resize_square(rgb, 0)


def test_decode_failures_and_size_limits(tmp_path):
    with pytest.raises(ValidationError) as exc_info:
        preprocess_bytes(b"not-an-image")
    assert exc_info.value.error_code == "image_decode_error"

    with pytest.raises(ValidationError) as missing:
        preprocess_path(tmp_path / "missing.png")
    assert missing.value.error_code == "image_not_found"

    data = make_image_bytes(size=(40, 30))
    with pytest.raises(ValidationError) as too_large:
        inspect_image(data, max_pixels=100)
    assert too_large.value.error_code == "image_too_large"


def test_preprocess_path(tmp_path):
    path = tmp_path / "sample.png"
    path.write_bytes(make_image_bytes(size=(15, 25), fmt="PNG"))
    result = preprocess_path(path, size=32)
    assert result.image.shape == (32, 32, 3)
    assert result.meta.width == 15
    assert result.meta.height == 25
