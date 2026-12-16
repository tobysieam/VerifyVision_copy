"""图像伪造检测骨干网络定义。

统一接口：输入 N×3×H×W 张量，输出 N 维 logits（sigmoid 后为“伪造”概率）。
包含三种骨干：
- EfficientNet-B0：torchvision ImageNet 预训练迁移学习，替换分类头为单输出；
- ResNet18：torchvision ImageNet 预训练迁移学习，替换全连接层为单输出；
- Xception：自实现深度可分离卷积残差结构，可选 ImageNet 权重（默认随机初始化）。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tv_models


class EfficientNetBinary(nn.Module):
    """基于 EfficientNet-B0 的二分类伪造检测模型。"""

    backbone_name = "efficientnet_b0"

    def __init__(self, *, pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        net = tv_models.efficientnet_b0(weights=weights)
        in_features = int(net.classifier[1].in_features)
        net.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, 1))
        self.feature_dim = in_features
        self.net = net

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs).squeeze(1)


class ResNet18Binary(nn.Module):
    """基于 ResNet18 的二分类伪造检测模型。"""

    backbone_name = "resnet18"

    def __init__(self, *, pretrained: bool = True, dropout: float = 0.2) -> None:
        super().__init__()
        weights = tv_models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = tv_models.resnet18(weights=weights)
        in_features = int(net.fc.in_features)
        net.fc = nn.Linear(in_features, 1)
        self.feature_dim = in_features
        self.dropout = nn.Dropout(p=dropout)
        self.net = net

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        net = self.net
        features = net.conv1(inputs)
        features = net.bn1(features)
        features = net.relu(features)
        features = net.maxpool(features)
        features = net.layer1(features)
        features = net.layer2(features)
        features = net.layer3(features)
        features = net.layer4(features)
        features = net.avgpool(features)
        features = torch.flatten(features, 1)
        return net.fc(self.dropout(features)).squeeze(1)


class SeparableConv2d(nn.Module):
    """深度可分离卷积：逐通道卷积后接 1×1 逐点卷积。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int | None = None,
    ) -> None:
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(inputs))


class XceptionResidualBlock(nn.Module):
    """Xception 残差块：可选跳跃投影 + 可分离卷积堆叠。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        repeats: int = 2,
        stride: int = 1,
        start_with_relu: bool = True,
        grow_first: bool = True,
    ) -> None:
        super().__init__()
        if out_channels != in_channels or stride != 1:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.skip = None

        layers: list[nn.Module] = []
        channels = in_channels
        if start_with_relu:
            layers.append(nn.ReLU(inplace=False))
        if grow_first:
            layers.append(SeparableConv2d(in_channels, out_channels, stride=stride))
            layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=False))
            channels = out_channels
            for _ in range(repeats - 1):
                layers.append(SeparableConv2d(channels, out_channels, stride=1))
                layers.append(nn.BatchNorm2d(out_channels))
                layers.append(nn.ReLU(inplace=False))
        else:
            for index in range(repeats):
                block_stride = stride if index == 0 else 1
                layers.append(SeparableConv2d(channels, out_channels, stride=block_stride))
                layers.append(nn.BatchNorm2d(out_channels))
                layers.append(nn.ReLU(inplace=False))
                channels = out_channels
        # 去掉最后一个 ReLU，残差相加后再激活
        if isinstance(layers[-1], nn.ReLU):
            layers.pop()
        self.sequence = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs if self.skip is None else self.skip(inputs)
        output = self.sequence(inputs)
        if output.shape[2:] != residual.shape[2:]:
            residual = F.adaptive_avg_pool2d(residual, output.shape[2:])
        return F.relu(output + residual)


class XceptionBinary(nn.Module):
    """自实现 Xception 二分类模型（Entry/Middle/Exit 三段式流）。"""

    backbone_name = "xception"
    pretrained_available = False

    def __init__(self, *, pretrained: bool = False, dropout: float = 0.2) -> None:
        super().__init__()
        # 说明：torchvision 未提供 Xception ImageNet 权重，pretrained 参数保留接口一致性
        self.pretrained_loaded = False
        self.entry_flow = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            XceptionResidualBlock(64, 128, repeats=2, stride=2, start_with_relu=False, grow_first=True),
            XceptionResidualBlock(128, 256, repeats=2, stride=2, start_with_relu=True, grow_first=True),
            XceptionResidualBlock(256, 728, repeats=2, stride=2, start_with_relu=True, grow_first=True),
        )
        self.middle_flow = nn.Sequential(
            *[
                XceptionResidualBlock(728, 728, repeats=3, stride=1, start_with_relu=True, grow_first=True)
                for _ in range(8)
            ]
        )
        self.exit_flow = nn.Sequential(
            XceptionResidualBlock(728, 1024, repeats=2, stride=2, start_with_relu=True, grow_first=False),
            SeparableConv2d(1024, 1536, kernel_size=3),
            nn.BatchNorm2d(1536),
            nn.ReLU(inplace=True),
            SeparableConv2d(1536, 2048, kernel_size=3),
            nn.BatchNorm2d(2048),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(2048, 1)
        self.feature_dim = 2048
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.entry_flow(inputs)
        features = self.middle_flow(features)
        features = self.exit_flow(features)
        features = F.adaptive_avg_pool2d(features, (1, 1))
        features = torch.flatten(features, 1)
        features = self.dropout(features)
        return self.classifier(features).squeeze(1)


BACKBONE_CLASSES: dict[str, type[nn.Module]] = {
    "efficientnet_b0": EfficientNetBinary,
    "resnet18": ResNet18Binary,
    "xception": XceptionBinary,
}

PRETRAINED_AVAILABLE: dict[str, bool] = {
    "efficientnet_b0": True,
    "resnet18": True,
    "xception": False,
}
