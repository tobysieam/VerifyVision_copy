"""PyTorch 数据集与数据增强。

数据集目录约定：
    <root>/<split>/real/*.jpg
    <root>/<split>/forged/*.jpg
标签约定：real -> 0，forged -> 1（与 BCEWithLogitsLoss 的伪造概率对应）。
训练增强包括随机裁剪、水平翻转与 JPEG 重压缩，验证/测试阶段仅做缩放与归一化。
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from app.data_utils.preprocess import IMAGENET_MEAN, IMAGENET_STD
from app.errors import ValidationError

CLASS_NAMES: dict[int, str] = {0: "real", 1: "forged"}
LABEL_TO_INDEX: dict[str, int] = {"real": 0, "forged": 1}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass(frozen=True)
class AugmentationConfig:
    """训练增强开关与参数。"""

    use_random_crop: bool = True
    use_hflip: bool = True
    use_jpeg_recompress: bool = True
    crop_scale: tuple[float, float] = (0.75, 1.0)
    crop_ratio: tuple[float, float] = (0.85, 1.15)
    jpeg_quality_range: tuple[int, int] = (40, 95)
    jpeg_probability: float = 0.5

    @classmethod
    def full(cls) -> "AugmentationConfig":
        return cls()

    @classmethod
    def baseline(cls) -> "AugmentationConfig":
        """仅保留水平翻转，去掉随机裁剪与 JPEG 重压缩（用于 E3 对比）。"""
        return cls(use_random_crop=False, use_hflip=True, use_jpeg_recompress=False)

    @classmethod
    def none(cls) -> "AugmentationConfig":
        return cls(use_random_crop=False, use_hflip=False, use_jpeg_recompress=False)

    def describe(self) -> dict[str, Any]:
        return {
            "random_crop": self.use_random_crop,
            "hflip": self.use_hflip,
            "jpeg_recompress": self.use_jpeg_recompress,
            "crop_scale": list(self.crop_scale),
            "jpeg_quality_range": list(self.jpeg_quality_range),
            "jpeg_probability": self.jpeg_probability,
        }


@dataclass(frozen=True)
class ImageSample:
    """单张样本：图片路径、标签与相对路径。"""

    path: Path
    label: int
    relative_path: str = ""


class JPEGRecompress:
    """JPEG 重压缩增强：以概率 p 把 PIL 图像重新编码为随机质量 JPEG。"""

    def __init__(
        self,
        probability: float = 0.5,
        quality_range: tuple[int, int] = (40, 95),
    ) -> None:
        self.probability = float(probability)
        self.quality_range = (int(quality_range[0]), int(quality_range[1]))

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() >= self.probability:
            return image
        quality = random.randint(self.quality_range[0], self.quality_range[1])
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        reopened = Image.open(buffer)
        reopened.load()
        output = reopened.convert("RGB")
        reopened.close()
        return output

    def __repr__(self) -> str:
        return f"JPEGRecompress(p={self.probability}, quality={self.quality_range})"


def resolve_augmentation(augmentation: bool | AugmentationConfig | None) -> AugmentationConfig:
    """将布尔开关解析为增强配置对象。"""
    if isinstance(augmentation, AugmentationConfig):
        return augmentation
    if augmentation is None or augmentation is True:
        return AugmentationConfig.full()
    return AugmentationConfig.baseline()


def build_train_transform(
    img_size: int = 256,
    augmentation: bool | AugmentationConfig | None = True,
) -> transforms.Compose:
    """构建训练集变换流水线。"""
    config = resolve_augmentation(augmentation)
    operations: list[Any] = []
    if config.use_random_crop:
        operations.append(
            transforms.RandomResizedCrop(
                size=int(img_size),
                scale=tuple(config.crop_scale),
                ratio=tuple(config.crop_ratio),
            )
        )
    else:
        operations.append(transforms.Resize((int(img_size), int(img_size))))
    if config.use_hflip:
        operations.append(transforms.RandomHorizontalFlip(p=0.5))
    if config.use_jpeg_recompress:
        operations.append(JPEGRecompress(config.jpeg_probability, config.jpeg_quality_range))
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
        ]
    )
    return transforms.Compose(operations)


def build_eval_transform(img_size: int = 256) -> transforms.Compose:
    """构建验证/测试集变换流水线（确定性）。"""
    return transforms.Compose(
        [
            transforms.Resize((int(img_size), int(img_size))),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
        ]
    )


def scan_split(dataset_dir: Path | str, split: str) -> list[ImageSample]:
    """扫描指定划分下的 real/forged 目录并返回样本列表。"""
    base = Path(dataset_dir) / split
    if not base.exists() or not base.is_dir():
        raise ValidationError(
            f"数据集划分目录不存在: {base}",
            error_code="dataset_not_found",
        )
    samples: list[ImageSample] = []
    for label_name, label_index in LABEL_TO_INDEX.items():
        class_dir = base / label_name
        if not class_dir.exists():
            continue
        for file_path in sorted(class_dir.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
                relative = str(file_path.relative_to(base))
                samples.append(ImageSample(path=file_path, label=label_index, relative_path=relative))
    if not samples:
        raise ValidationError(
            f"数据集划分 {split} 中未找到有效图片: {base}",
            error_code="dataset_empty",
        )
    return samples


def split_summary(samples: Sequence[ImageSample]) -> dict[str, Any]:
    """统计样本数量与类别分布。"""
    real_count = sum(1 for sample in samples if sample.label == 0)
    forged_count = sum(1 for sample in samples if sample.label == 1)
    return {
        "total": len(samples),
        "real": real_count,
        "forged": forged_count,
        "class_names": dict(CLASS_NAMES),
    }


class ForgeryDataset(Dataset):
    """图像真伪二分类数据集。"""

    def __init__(
        self,
        samples: Sequence[ImageSample],
        *,
        img_size: int = 256,
        augmentation: bool | AugmentationConfig | None = False,
        transform: Any | None = None,
    ) -> None:
        if not samples:
            raise ValidationError("数据集样本为空", error_code="dataset_empty")
        self.samples = list(samples)
        self.img_size = int(img_size)
        self.augmentation = resolve_augmentation(augmentation) if augmentation else AugmentationConfig.none()
        if transform is not None:
            self.transform = transform
        elif augmentation:
            self.transform = build_train_transform(self.img_size, self.augmentation)
        else:
            self.transform = build_eval_transform(self.img_size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        try:
            with Image.open(sample.path) as image:
                rgb = image.convert("RGB")
                tensor = self.transform(rgb)
        except Exception as exc:
            raise RuntimeError(f"读取样本失败: {sample.path} ({exc})") from exc
        label = torch.tensor(float(sample.label), dtype=torch.float32)
        return tensor, label

    def class_weights(self) -> torch.Tensor:
        """返回与样本顺序对应的类别权重（正类样本数加权），供加权采样参考。"""
        labels = np.array([sample.label for sample in self.samples])
        positive = max(1, int(labels.sum()))
        negative = max(1, int(len(labels) - positive))
        weight_for_forged = len(labels) / (2.0 * positive)
        weight_for_real = len(labels) / (2.0 * negative)
        weights = np.where(labels == 1, weight_for_forged, weight_for_real)
        return torch.tensor(weights, dtype=torch.float64)


def _seed_worker(worker_id: int) -> None:
    """为 DataLoader 子进程设置随机种子，保证增强可复现。"""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed + worker_id)
    random.seed(worker_seed + worker_id)


def build_dataloader(
    samples: Sequence[ImageSample],
    *,
    img_size: int = 256,
    batch_size: int = 32,
    num_workers: int = 0,
    shuffle: bool = False,
    augmentation: bool | AugmentationConfig | None = False,
    seed: int = 42,
) -> DataLoader:
    """为给定样本构造 DataLoader。"""
    dataset = ForgeryDataset(samples, img_size=img_size, augmentation=augmentation)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    loader_kwargs: dict[str, Any] = {
        "batch_size": max(1, int(batch_size)),
        "shuffle": bool(shuffle),
        "num_workers": max(0, int(num_workers)),
        "pin_memory": False,
        "drop_last": False,
        "worker_init_fn": _seed_worker if int(num_workers) > 0 else None,
    }
    if shuffle:
        loader_kwargs["generator"] = generator
    if int(num_workers) > 0:
        loader_kwargs["persistent_workers"] = True
    return DataLoader(dataset, **loader_kwargs)


def build_dataloaders(
    dataset_dir: Path | str,
    *,
    img_size: int = 256,
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42,
    augmentation: bool | AugmentationConfig | None = True,
    include_test: bool = True,
) -> dict[str, Any]:
    """一次构造 train/val/test 三个 DataLoader 与汇总信息。"""
    directory = Path(dataset_dir)
    splits = ["train", "val"] + (["test"] if include_test and (directory / "test").exists() else [])
    loaders: dict[str, DataLoader] = {}
    summary: dict[str, Any] = {}
    for split in splits:
        samples = scan_split(directory, split)
        is_train = split == "train"
        loaders[split] = build_dataloader(
            samples,
            img_size=img_size,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=is_train,
            augmentation=augmentation if is_train else False,
            seed=seed,
        )
        summary[split] = split_summary(samples)
    return {"loaders": loaders, "summary": summary, "dataset_dir": str(directory)}
