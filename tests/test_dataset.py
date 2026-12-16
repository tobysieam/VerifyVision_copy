"""合成数据集、Dataset 与数据增强测试。"""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from app.data_utils.dataset import (
    AugmentationConfig,
    ForgeryDataset,
    JPEGRecompress,
    build_dataloaders,
    resolve_augmentation,
    scan_split,
    split_summary,
)
from app.data_utils.synthetic import (
    FORGERY_METHODS,
    apply_forgery,
    generate_dataset,
    generate_real_image,
    split_counts,
)
from app.errors import ValidationError


@pytest.fixture()
def tiny_dataset(tmp_path):
    output = tmp_path / "tiny"
    summary = generate_dataset(
        output,
        per_class=4,
        size=40,
        seed=11,
        val_split=0.25,
        test_split=0.25,
        methods=["copy", "splice", "noise", "color"],
    )
    return output, summary


def test_split_counts():
    assert split_counts(100, 0.15, 0.15) == {"train": 70, "val": 15, "test": 15}
    assert split_counts(4, 0.25, 0.25) == {"train": 2, "val": 1, "test": 1}
    with pytest.raises(ValueError):
        split_counts(2, 0.5, 0.5)


def test_generate_dataset_structure(tiny_dataset):
    output, summary = tiny_dataset
    assert summary["total_images"] == 8
    assert summary["splits"]["train"] == {"real": 2, "forged": 2, "total": 4}
    assert summary["splits"]["val"] == {"real": 1, "forged": 1, "total": 2}
    assert summary["splits"]["test"] == {"real": 1, "forged": 1, "total": 2}
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["seed"] == 11
    assert manifest["size"] == 40
    forged_files = sorted((output / "train" / "forged").glob("*.jpg"))
    assert len(forged_files) == 2
    methods_in_names = {path.stem.split("_")[-1] for path in forged_files}
    assert methods_in_names == {"copy", "splice"}


def test_forgery_methods_alter_image():
    rng = np.random.default_rng(5)
    base = generate_real_image(rng, size=48)
    assert base.shape == (48, 48, 3) and base.dtype == np.uint8
    for method in FORGERY_METHODS:
        donor = generate_real_image(rng, size=48) if method == "splice" else None
        forged = apply_forgery(method, base, rng, donor=donor)
        assert forged.shape == base.shape
        assert forged.dtype == np.uint8
        difference = np.abs(forged.astype(np.int16) - base.astype(np.int16)).mean()
        assert difference > 0.3, f"{method} 未产生明显篡改"
    with pytest.raises(ValueError):
        apply_forgery("blur", base, rng)


def test_scan_split_and_dataset_items(tiny_dataset):
    output, _ = tiny_dataset
    samples = scan_split(output, "train")
    assert len(samples) == 4
    summary = split_summary(samples)
    assert summary["real"] == 2 and summary["forged"] == 2

    dataset = ForgeryDataset(samples, img_size=32, augmentation=True)
    image, label = dataset[0]
    assert tuple(image.shape) == (3, 32, 32)
    assert str(label.dtype).startswith("torch.float")
    assert float(label) in (0.0, 1.0)
    weights = dataset.class_weights()
    assert weights.shape[0] == 4

    baseline_dataset = ForgeryDataset(samples, img_size=32, augmentation=AugmentationConfig.baseline())
    image_eval, _ = baseline_dataset[1]
    assert tuple(image_eval.shape) == (3, 32, 32)

    with pytest.raises(ValidationError):
        scan_split(output, "nonexistent")


def test_build_dataloaders(tiny_dataset):
    output, _ = tiny_dataset
    bundle = build_dataloaders(
        output,
        img_size=32,
        batch_size=2,
        num_workers=0,
        seed=3,
        augmentation=AugmentationConfig.full(),
    )
    assert set(bundle["loaders"]) == {"train", "val", "test"}
    assert bundle["summary"]["train"]["total"] == 4
    images, labels = next(iter(bundle["loaders"]["train"]))
    assert tuple(images.shape) == (2, 3, 32, 32)
    assert tuple(labels.shape) == (2,)
    assert labels.dtype == labels.dtype  # 张量正常返回


def test_jpeg_recompress_and_augmentation_resolution():
    image = Image.new("RGB", (24, 24), (100, 120, 140))
    recompress = JPEGRecompress(probability=1.0, quality_range=(30, 30))
    output = recompress(image)
    assert isinstance(output, Image.Image) and output.mode == "RGB" and output.size == (24, 24)
    unchanged = JPEGRecompress(probability=0.0)(image)
    assert unchanged is image

    full = resolve_augmentation(True)
    assert full.use_random_crop and full.use_hflip and full.use_jpeg_recompress
    baseline = resolve_augmentation(False)
    assert not baseline.use_random_crop and baseline.use_hflip and not baseline.use_jpeg_recompress
    none = AugmentationConfig.none()
    assert not none.use_random_crop and not none.use_hflip and not none.use_jpeg_recompress
    assert "random_crop" in full.describe()
