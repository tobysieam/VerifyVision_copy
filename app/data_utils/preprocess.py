"""F3 图像预处理流水线：解码、EXIF 方向校正、统一缩放与归一化。

处理顺序与设计报告算法 5.1 一致：
1. 解码并校验图像（Pillow 读取并应用 EXIF 方向）；
2. 统一缩放至 size×size（默认 256×256，默认使用面积插值）；
3. 转为 RGB 浮点张量并按 ImageNet 均值/标准差归一化。
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.errors import ValidationError

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_SIZE = 256
MAX_IMAGE_PIXELS = 40_000_000
EXIF_ORIENTATION_TAG = 0x0112


@dataclass(frozen=True)
class ImageMetadata:
    """图片基础元数据（已完成方向校正）。"""

    width: int
    height: int
    source_width: int
    source_height: int
    image_format: str
    mode: str
    orientation: int
    orientation_corrected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "source_width": self.source_width,
            "source_height": self.source_height,
            "format": self.image_format,
            "mode": self.mode,
            "orientation": self.orientation,
            "orientation_corrected": self.orientation_corrected,
        }


@dataclass(frozen=True)
class PreprocessResult:
    """预处理结果：可视化 RGB 数组与模型输入张量。"""

    image: np.ndarray
    tensor: np.ndarray
    meta: ImageMetadata
    size: int

    @property
    def tensor_shape(self) -> tuple[int, ...]:
        return tuple(self.tensor.shape)


def _open_image(source: Any) -> Image.Image:
    """从字节、路径或 PIL 图像打开图片，统一抛出 ValidationError。"""
    try:
        if isinstance(source, Image.Image):
            return source.copy()
        if isinstance(source, (bytes, bytearray, memoryview)):
            return Image.open(io.BytesIO(bytes(source)))
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.exists():
                raise ValidationError(f"图片文件不存在: {path}", error_code="image_not_found")
            return Image.open(path)
        raise ValidationError("不支持的图片输入类型", error_code="image_input_invalid")
    except ValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValidationError(f"无法解码图片: {exc}", error_code="image_decode_error") from exc


def _apply_orientation(image: Image.Image) -> tuple[Image.Image, ImageMetadata]:
    """读取 EXIF 方向并校正，返回校正后的 RGB 图像与元数据。"""
    source_width, source_height = image.size
    try:
        exif = image.getexif()
        orientation = int(exif.get(EXIF_ORIENTATION_TAG, 1) or 1)
    except Exception:
        orientation = 1
    image_format = (image.format or "UNKNOWN").upper()
    mode = image.mode
    corrected = orientation not in (1, 0)
    if corrected:
        try:
            image = ImageOps.exif_transpose(image)
        except Exception:
            corrected = False
    if image.mode != "RGB":
        image = image.convert("RGB")
    width, height = image.size
    metadata = ImageMetadata(
        width=width,
        height=height,
        source_width=source_width,
        source_height=source_height,
        image_format=image_format,
        mode=mode,
        orientation=orientation if orientation > 0 else 1,
        orientation_corrected=corrected,
    )
    return image, metadata


def inspect_image(source: Any, *, max_pixels: int = MAX_IMAGE_PIXELS) -> ImageMetadata:
    """只读取头部信息完成解码校验与尺寸/方向统计，不保留像素数组。"""
    image = _open_image(source)
    try:
        if image.width * image.height > max_pixels:
            raise ValidationError(
                f"图片像素数超过上限（{max_pixels}）",
                error_code="image_too_large",
            )
        _, metadata = _apply_orientation(image)
        return metadata
    finally:
        image.close()


def load_image_rgb(
    source: Any,
    *,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> tuple[np.ndarray, ImageMetadata]:
    """解码图片为 RGB uint8 数组并完成 EXIF 方向校正。"""
    image = _open_image(source)
    try:
        if image.width * image.height > max_pixels:
            raise ValidationError(
                f"图片像素数超过上限（{max_pixels}）",
                error_code="image_too_large",
            )
        oriented, metadata = _apply_orientation(image)
        array = np.asarray(oriented, dtype=np.uint8)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValidationError("图片颜色通道异常，无法转换为 RGB", error_code="image_decode_error")
        return np.ascontiguousarray(array), metadata
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError(f"图片解码失败: {exc}", error_code="image_decode_error") from exc
    finally:
        image.close()


def resize_square(image_rgb: np.ndarray, size: int = DEFAULT_SIZE) -> np.ndarray:
    """把 RGB 图像缩放为 size×size 方形输入。"""
    size = int(size)
    if size <= 0:
        raise ValidationError("目标尺寸必须大于 0", details={"size": size})
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValidationError("输入图像必须是 H×W×3 的 RGB 数组")
    height, width = image_rgb.shape[:2]
    if height == size and width == size:
        return np.ascontiguousarray(image_rgb.copy())
    interpolation = cv2.INTER_AREA if (height >= size and width >= size) else cv2.INTER_LINEAR
    resized = cv2.resize(image_rgb, (size, size), interpolation=interpolation)
    return np.ascontiguousarray(resized)


def normalize_array(
    image_rgb: np.ndarray,
    *,
    mean: np.ndarray | tuple[float, float, float] = IMAGENET_MEAN,
    std: np.ndarray | tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """把 RGB uint8 数组转为 CHW 形状的归一化 float32 张量。"""
    array = np.asarray(image_rgb, dtype=np.float32) / 255.0
    mean_array = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_array = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    normalized = (array - mean_array) / std_array
    return np.ascontiguousarray(normalized.transpose(2, 0, 1))


def preprocess_image(
    source: Any,
    *,
    size: int = DEFAULT_SIZE,
    normalize: bool = True,
) -> PreprocessResult:
    """完整预处理：解码、方向校正、缩放、归一化。"""
    rgb, metadata = load_image_rgb(source)
    resized = resize_square(rgb, size)
    if normalize:
        tensor = normalize_array(resized)
    else:
        tensor = np.ascontiguousarray((resized.astype(np.float32) / 255.0).transpose(2, 0, 1))
    return PreprocessResult(image=resized, tensor=tensor, meta=metadata, size=int(size))


def preprocess_bytes(data: bytes, *, size: int = DEFAULT_SIZE) -> PreprocessResult:
    """针对上传字节流的预处理入口。"""
    return preprocess_image(data, size=size)


def preprocess_path(path: Path | str, *, size: int = DEFAULT_SIZE) -> PreprocessResult:
    """针对本地文件路径的预处理入口。"""
    return preprocess_image(path, size=size)


def denormalize_tensor(
    tensor: np.ndarray,
    *,
    mean: np.ndarray | tuple[float, float, float] = IMAGENET_MEAN,
    std: np.ndarray | tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """把 CHW 归一化张量还原为 HWC RGB uint8 图像，便于前端展示。"""
    array = np.asarray(tensor, dtype=np.float32)
    if array.ndim != 3 or array.shape[0] != 3:
        raise ValidationError("输入张量必须是 3×H×W 形状")
    mean_array = np.asarray(mean, dtype=np.float32).reshape(3, 1, 1)
    std_array = np.asarray(std, dtype=np.float32).reshape(3, 1, 1)
    restored = np.clip(array * std_array + mean_array, 0.0, 1.0)
    restored = (restored * 255.0).round().astype(np.uint8)
    return np.ascontiguousarray(restored.transpose(1, 2, 0))
