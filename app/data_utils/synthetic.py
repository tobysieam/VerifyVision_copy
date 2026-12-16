"""自建合成伪造图像数据集生成器。

真实底图由程序合成的渐变背景、平滑噪声、周期纹理与随机几何物体构成；
伪造样本在真实底图上施加以下四类篡改之一：
    copy   复制—移动：复制图内区域并粘贴到另一位置；
    splice 拼接：从另一张图像截取区域拼接进来；
    noise  局部噪声：在局部区域注入明显高于背景颗粒的噪声；
    color  局部调色：在局部区域改变色相、饱和度与亮度。
所有样本统一以 JPEG 格式保存，避免编码差异成为分类捷径。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

FORGERY_METHODS: tuple[str, ...] = ("copy", "splice", "noise", "color")
SPLITS: tuple[str, ...] = ("train", "val", "test")


def _random_color(rng: np.random.Generator, low: int = 10, high: int = 245) -> tuple[int, int, int]:
    values = rng.integers(low, high, size=3)
    return int(values[0]), int(values[1]), int(values[2])


def _smooth_field(rng: np.random.Generator, size: int) -> np.ndarray:
    """生成低频平滑噪声场，模拟自然背景的色彩起伏。"""
    grid = int(rng.integers(4, 10))
    coarse = rng.normal(0.0, 1.0, (grid, grid, 3)).astype(np.float32)
    field = cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)
    return field * float(rng.uniform(8.0, 22.0))


def generate_real_image(rng: np.random.Generator, size: int = 384) -> np.ndarray:
    """合成一张“真实”底图（RGB uint8）。"""
    size = int(size)
    height = width = size
    color_a = np.array(_random_color(rng, 35, 220), dtype=np.float32)
    color_b = np.array(_random_color(rng, 35, 220), dtype=np.float32)

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = xx / max(1, width - 1)
    ny = yy / max(1, height - 1)
    direction_x = float(rng.uniform(-1.0, 1.0))
    direction_y = float(rng.uniform(-1.0, 1.0))
    projection = nx * direction_x + ny * direction_y
    span = float(projection.max() - projection.min()) or 1.0
    weight = ((projection - projection.min()) / span)[..., None]
    canvas = color_a[None, None, :] * (1.0 - weight) + color_b[None, None, :] * weight
    canvas = canvas + _smooth_field(rng, size)

    # 周期纹理
    frequency = float(rng.uniform(0.02, 0.07))
    phase = float(rng.uniform(0.0, 6.283))
    wave = np.sin(xx * frequency + yy * frequency * 0.7 + phase) * float(rng.uniform(3.0, 9.0))
    canvas += wave[..., None]

    # 随机几何物体（低透明度叠加，保持自然背景的连续性）
    shape_count = int(rng.integers(4, 9))
    for _ in range(shape_count):
        kind = str(rng.choice(["ellipse", "rect", "triangle", "line"]))
        color = _random_color(rng)
        alpha = float(rng.uniform(0.22, 0.58))
        layer = np.zeros((height, width, 3), dtype=np.uint8)
        mask = np.zeros((height, width), dtype=np.uint8)
        if kind == "ellipse":
            center = (int(rng.integers(0, width)), int(rng.integers(0, height)))
            axes = (int(rng.integers(max(4, size // 16), max(6, size // 3))),
                    int(rng.integers(max(4, size // 16), max(6, size // 3))))
            angle = float(rng.uniform(0, 180))
            cv2.ellipse(layer, center, axes, angle, 0, 360, color, -1)
            cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1)
        elif kind == "rect":
            x0 = int(rng.integers(0, width - 8))
            y0 = int(rng.integers(0, height - 8))
            x1 = min(width - 1, x0 + int(rng.integers(size // 16, size // 3)))
            y1 = min(height - 1, y0 + int(rng.integers(size // 16, size // 3)))
            cv2.rectangle(layer, (x0, y0), (x1, y1), color, -1)
            cv2.rectangle(mask, (x0, y0), (x1, y1), 255, -1)
        elif kind == "triangle":
            points = rng.integers(0, max(2, size), size=(3, 2)).astype(np.int32)
            cv2.fillPoly(layer, [points], color)
            cv2.fillPoly(mask, [points], 255)
        else:
            start = (int(rng.integers(0, width)), int(rng.integers(0, height)))
            end = (int(rng.integers(0, width)), int(rng.integers(0, height)))
            thickness = int(rng.integers(1, max(2, size // 64)))
            cv2.line(layer, start, end, color, thickness)
            cv2.line(mask, start, end, 255, thickness)
        weight_mask = (mask.astype(np.float32) / 255.0 * alpha)[..., None]
        canvas = canvas * (1.0 - weight_mask) + layer.astype(np.float32) * weight_mask

    grain = rng.normal(0.0, float(rng.uniform(1.8, 3.6)), (height, width, 1)).astype(np.float32)
    canvas += grain

    # 轻微暗角
    radius = ((nx - 0.5) ** 2 + (ny - 0.5) ** 2).astype(np.float32)
    canvas *= (1.0 - radius[..., None] * float(rng.uniform(0.15, 0.35)))
    return np.clip(canvas, 0, 255).astype(np.uint8)


def _feathered_mask(shape: tuple[int, int], rng: np.random.Generator, *, min_frac: float = 0.20,
                    max_frac: float = 0.40) -> np.ndarray:
    """生成羽化后的矩形或椭圆局部区域掩膜。"""
    height, width = shape
    region_h = max(8, int(rng.uniform(min_frac, max_frac) * height))
    region_w = max(8, int(rng.uniform(min_frac, max_frac) * width))
    top = int(rng.integers(0, max(1, height - region_h + 1)))
    left = int(rng.integers(0, max(1, width - region_w + 1)))
    mask = np.zeros((height, width), dtype=np.uint8)
    if rng.random() < 0.5:
        center = (left + region_w // 2, top + region_h // 2)
        axes = (max(2, region_w // 2), max(2, region_h // 2))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    else:
        cv2.rectangle(mask, (left, top), (left + region_w, top + region_h), 255, -1)
    blur = max(1.0, min(region_h, region_w) * 0.05)
    mask_float = cv2.GaussianBlur(mask, (0, 0), sigmaX=blur).astype(np.float32) / 255.0
    return np.clip(mask_float, 0.0, 1.0)


def apply_copy_move(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """复制—移动篡改。"""
    result = image.astype(np.float32).copy()
    height, width = result.shape[:2]
    region_h = max(12, int(rng.uniform(0.16, 0.30) * height))
    region_w = max(12, int(rng.uniform(0.16, 0.30) * width))
    source_y = int(rng.integers(0, max(1, height - region_h)))
    source_x = int(rng.integers(0, max(1, width - region_w)))
    for _ in range(12):
        target_y = int(rng.integers(0, max(1, height - region_h)))
        target_x = int(rng.integers(0, max(1, width - region_w)))
        distance = ((target_x - source_x) ** 2 + (target_y - source_y) ** 2) ** 0.5
        if distance > 0.3 * min(height, width):
            break
    patch = result[source_y:source_y + region_h, source_x:source_x + region_w].copy()
    gain = float(rng.uniform(0.88, 1.15))
    offset = float(rng.uniform(-10.0, 10.0))
    patch = np.clip(patch * gain + offset, 0, 255)
    mask = np.zeros((region_h, region_w), dtype=np.float32)
    cv2.ellipse(
        mask,
        (region_w // 2, region_h // 2),
        (max(4, int(region_w * 0.44)), max(4, int(region_h * 0.44))),
        0, 0, 360, 1.0, -1,
    )
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=2.5)[..., None]
    region = result[target_y:target_y + region_h, target_x:target_x + region_w]
    result[target_y:target_y + region_h, target_x:target_x + region_w] = region * (1.0 - mask) + patch * mask
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_splice(image: np.ndarray, donor: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """拼接篡改：从另一张图像取块并融合到目标区域。"""
    result = image.astype(np.float32).copy()
    height, width = result.shape[:2]
    donor_resized = cv2.resize(donor, (width, height), interpolation=cv2.INTER_AREA) if donor.shape[:2] != (height, width) else donor
    region_h = max(12, int(rng.uniform(0.16, 0.30) * height))
    region_w = max(12, int(rng.uniform(0.16, 0.30) * width))
    source_y = int(rng.integers(0, max(1, height - region_h)))
    source_x = int(rng.integers(0, max(1, width - region_w)))
    target_y = int(rng.integers(0, max(1, height - region_h)))
    target_x = int(rng.integers(0, max(1, width - region_w)))
    patch = donor_resized[source_y:source_y + region_h, source_x:source_x + region_w].astype(np.float32)
    # 轻微色彩与对比度调整，使拼接块边界更清晰
    patch = patch * float(rng.uniform(0.86, 1.14)) + float(rng.uniform(-14.0, 14.0))
    patch = np.clip(patch, 0, 255)
    mask = np.zeros((region_h, region_w), dtype=np.float32)
    cv2.ellipse(
        mask,
        (region_w // 2, region_h // 2),
        (max(4, int(region_w * 0.45)), max(4, int(region_h * 0.45))),
        0, 0, 360, 1.0, -1,
    )
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=2.5)[..., None]
    region = result[target_y:target_y + region_h, target_x:target_x + region_w]
    result[target_y:target_y + region_h, target_x:target_x + region_w] = region * (1.0 - mask) + patch * mask
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_noise(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """局部噪声篡改。"""
    result = image.astype(np.float32)
    mask = _feathered_mask(result.shape[:2], rng)[..., None]
    sigma = float(rng.uniform(20.0, 38.0))
    noise = rng.normal(0.0, sigma, result.shape).astype(np.float32)
    result = result + noise * mask
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_color(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """局部调色篡改。"""
    result = image.astype(np.float32)
    mask = _feathered_mask(result.shape[:2], rng)[..., None]
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue_shift = float(rng.uniform(22.0, 42.0)) * float(rng.choice([-1.0, 1.0]))
    hsv[..., 0] = (hsv[..., 0] + hue_shift) % 180.0
    hsv[..., 1] = np.clip(hsv[..., 1] * float(rng.uniform(1.25, 1.6)), 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * float(rng.uniform(1.05, 1.2)), 0, 255)
    adjusted = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    result = result * (1.0 - mask) + adjusted * mask
    return np.clip(result, 0, 255).astype(np.uint8)


def apply_forgery(
    method: str,
    base: np.ndarray,
    rng: np.random.Generator,
    donor: np.ndarray | None = None,
) -> np.ndarray:
    """按指定方法对真实底图施加一次伪造。"""
    key = (method or "").lower()
    if key == "copy":
        return apply_copy_move(base, rng)
    if key == "splice":
        if donor is None:
            donor = generate_real_image(rng, size=base.shape[0])
        return apply_splice(base, donor, rng)
    if key == "noise":
        return apply_noise(base, rng)
    if key == "color":
        return apply_color(base, rng)
    raise ValueError(f"不支持的伪造方法: {method}")


def save_jpeg(path: Path, image_rgb: np.ndarray, quality: int = 92) -> None:
    """以指定 JPEG 质量保存 RGB 图像。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError(f"JPEG 编码失败: {path}")
    encoded.tofile(str(path))


def split_counts(per_class: int, val_split: float, test_split: float) -> dict[str, int]:
    """按验证/测试比例计算每类在训练/验证/测试集中的数量。"""
    per_class = int(per_class)
    if per_class < 3:
        raise ValueError("per_class 至少为 3")
    val_count = int(round(per_class * float(val_split)))
    test_count = int(round(per_class * float(test_split)))
    train_count = per_class - val_count - test_count
    if train_count <= 0:
        raise ValueError("划分比例过大，训练集为空")
    return {"train": train_count, "val": val_count, "test": test_count}


def generate_dataset(
    output_dir: Path | str,
    *,
    per_class: int = 300,
    size: int = 384,
    seed: int = 42,
    val_split: float = 0.15,
    test_split: float = 0.15,
    methods: Iterable[str] | None = None,
    jpeg_quality_range: tuple[int, int] = (88, 95),
    clear: bool = False,
    progress: Any | None = None,
    train_per_class: int | None = None,
    val_per_class: int | None = None,
    test_per_class: int | None = None,
) -> dict[str, Any]:
    """生成 train/val/test 三划分的 real/forged 图像目录与 manifest.json。"""
    method_list = [str(item).lower() for item in (methods or FORGERY_METHODS)]
    for method in method_list:
        if method not in FORGERY_METHODS:
            raise ValueError(f"不支持的伪造方法: {method}")
    if not method_list:
        raise ValueError("至少需要一种伪造方法")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    default_counts = split_counts(per_class, val_split, test_split)
    if any(value is not None for value in (train_per_class, val_per_class, test_per_class)):
        counts = {
            "train": int(train_per_class if train_per_class is not None else default_counts["train"]),
            "val": int(val_per_class if val_per_class is not None else default_counts["val"]),
            "test": int(test_per_class if test_per_class is not None else default_counts["test"]),
        }
        if counts["train"] <= 0 or counts["val"] <= 0 or counts["test"] <= 0:
            raise ValueError("每个划分的每类样本数必须大于 0")
    else:
        counts = default_counts
    rng = np.random.default_rng(int(seed))
    allowed_ext = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    if clear:
        for split in SPLITS:
            for label in ("real", "forged"):
                directory = output / split / label
                if directory.exists():
                    for item in directory.iterdir():
                        if item.is_file() and item.suffix.lower() in allowed_ext:
                            item.unlink()

    summary: dict[str, Any] = {
        "seed": int(seed),
        "size": int(size),
        "per_class_per_split": counts,
        "methods": method_list,
        "jpeg_quality_range": [int(jpeg_quality_range[0]), int(jpeg_quality_range[1])],
        "splits": {},
        "total_images": 0,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "source": "procedural-synthetic",
    }

    finished = 0
    total = sum(counts.values()) * 2
    for split in SPLITS:
        split_total = int(counts[split])
        real_count = 0
        forged_count = 0
        for index in range(split_total):
            quality = int(rng.integers(jpeg_quality_range[0], jpeg_quality_range[1] + 1))
            base = generate_real_image(rng, size=size)
            save_jpeg(output / split / "real" / f"real_{index:04d}.jpg", base, quality)
            real_count += 1

            method = method_list[index % len(method_list)]
            donor = generate_real_image(rng, size=size) if method == "splice" else None
            forged = apply_forgery(method, base, rng, donor=donor)
            forged_quality = int(rng.integers(jpeg_quality_range[0], jpeg_quality_range[1] + 1))
            save_jpeg(
                output / split / "forged" / f"forged_{index:04d}_{method}.jpg",
                forged,
                forged_quality,
            )
            forged_count += 1
            finished += 2
            if progress is not None:
                progress(finished, total, split)
        summary["splits"][split] = {
            "real": real_count,
            "forged": forged_count,
            "total": real_count + forged_count,
        }
        summary["total_images"] += real_count + forged_count

    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    summary["manifest_path"] = str(manifest_path)
    return summary
