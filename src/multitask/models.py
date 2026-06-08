"""3헤드 멀티태스크 CNN 모델."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    EfficientNet_B0_Weights,
    ResNet50_Weights,
)


class MultiTaskHead(nn.Module):
    """crop / disease / risk 분류 헤드."""

    def __init__(
        self,
        in_features: int,
        num_crop_classes: int,
        num_disease_classes: int,
        num_risk_classes: int,
    ):
        super().__init__()
        self.crop_fc = nn.Linear(in_features, num_crop_classes)
        self.disease_fc = nn.Linear(in_features, num_disease_classes)
        self.risk_fc = nn.Linear(in_features, num_risk_classes)

    def forward(self, x):
        return {
            "crop": self.crop_fc(x),
            "disease": self.disease_fc(x),
            "risk": self.risk_fc(x),
        }


class MultiTaskModel(nn.Module):
    """공유 백본 + 3헤드."""

    def __init__(self, backbone: nn.Module, head: MultiTaskHead, extract_features):
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.extract_features = extract_features

    def forward(self, x):
        features = self.extract_features(self.backbone, x)
        return self.head(features)


def _extract_resnet(backbone, x):
    x = backbone.conv1(x)
    x = backbone.bn1(x)
    x = backbone.relu(x)
    x = backbone.maxpool(x)
    x = backbone.layer1(x)
    x = backbone.layer2(x)
    x = backbone.layer3(x)
    x = backbone.layer4(x)
    x = backbone.avgpool(x)
    return x.flatten(1)


def _extract_efficientnet(backbone, x):
    x = backbone.features(x)
    x = backbone.avgpool(x)
    return x.flatten(1)


def _extract_convnext(backbone, x):
    x = backbone.features(x)
    x = backbone.avgpool(x)
    return x.flatten(1)


def build_model(
    model_name: str,
    num_crop_classes: int,
    num_disease_classes: int,
    num_risk_classes: int,
) -> MultiTaskModel:
    """ResNet50 / EfficientNet-B0 / ConvNeXt-Tiny 멀티태스크 모델을 생성합니다."""
    name = model_name.lower()

    if name == "resnet50":
        backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        head = MultiTaskHead(in_features, num_crop_classes, num_disease_classes, num_risk_classes)
        return MultiTaskModel(backbone, head, _extract_resnet)

    if name == "efficientnet_b0":
        backbone = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
        head = MultiTaskHead(in_features, num_crop_classes, num_disease_classes, num_risk_classes)
        return MultiTaskModel(backbone, head, _extract_efficientnet)

    if name == "convnext_tiny":
        backbone = models.convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        in_features = backbone.classifier[2].in_features
        backbone.classifier = nn.Identity()
        head = MultiTaskHead(in_features, num_crop_classes, num_disease_classes, num_risk_classes)
        return MultiTaskModel(backbone, head, _extract_convnext)

    raise ValueError(f"지원하지 않는 모델: {model_name}. 사용 가능: resnet50, efficientnet_b0, convnext_tiny")
