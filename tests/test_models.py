"""三种骨干网络与模型注册表测试。"""

from __future__ import annotations

import pytest
import torch

from app.errors import NotFoundError, ValidationError
from app.models.registry import (
    available_backbones,
    build_model,
    count_parameters,
    describe_backbones,
    load_checkpoint,
    save_checkpoint,
)


@pytest.mark.parametrize("backbone", ["efficientnet_b0", "resnet18", "xception"])
def test_backbone_forward_shape(backbone):
    model = build_model(backbone, pretrained=False)
    model.eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 3, 64, 64))
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()
    params = count_parameters(model)
    assert params["total"] > 1_000_000
    assert params["trainable"] == params["total"]


def test_available_backbones_and_descriptions():
    names = available_backbones()
    assert names == ["efficientnet_b0", "resnet18", "xception"]
    descriptions = describe_backbones(pretrained=False)
    assert len(descriptions) == 3
    by_name = {item["backbone"]: item for item in descriptions}
    assert by_name["xception"]["pretrained_available"] is False
    assert by_name["resnet18"]["display_name"] == "ResNet18"
    assert by_name["efficientnet_b0"]["parameters"] > 4_000_000


def test_unknown_backbone_rejected():
    with pytest.raises(ValidationError):
        build_model("vgg16", pretrained=False)


def test_checkpoint_save_and_load(tmp_path):
    model = build_model("resnet18", pretrained=False)
    model.eval()
    sample = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        expected = model(sample)
    path = tmp_path / "resnet18_unit.pt"
    save_checkpoint(
        path,
        model,
        metadata={"epoch": 3, "config": {"img_size": 64}, "threshold": 0.5},
    )
    assert path.exists()

    loaded, payload = load_checkpoint(path, device="cpu")
    assert payload["backbone"] == "resnet18"
    assert payload["metadata"]["epoch"] == 3
    with torch.no_grad():
        actual = loaded(sample)
    assert torch.allclose(expected, actual, atol=1e-6)


def test_checkpoint_missing_and_invalid(tmp_path):
    with pytest.raises(NotFoundError):
        load_checkpoint(tmp_path / "not-exist.pt")
    broken = tmp_path / "broken.pt"
    broken.write_bytes(b"not a torch file")
    with pytest.raises(ValidationError):
        load_checkpoint(broken)
