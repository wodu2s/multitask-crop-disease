"""학습·추론에서 공통으로 사용하는 모델/전처리 유틸리티."""

from __future__ import annotations

import random
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import models, transforms
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    EfficientNet_B0_Weights,
    ResNet50_Weights,
)

# ImageNet 정규화 상수
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int = 42) -> None:
    """재현성을 위해 random seed를 고정합니다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_label(label: str) -> dict[str, str]:
    """라벨 문자열을 crop, disease, risk로 분리합니다."""
    parts = label.rsplit("_", 2)
    if len(parts) != 3:
        return {"crop": label, "disease": "", "risk": ""}
    crop, disease, risk = parts
    return {"crop": crop, "disease": disease, "risk": risk}


def resolve_image_path(
    image_name: str,
    image_dir: str,
    nested_train_dir: str | None = None,
    use_nested: bool = False,
) -> str:
    """이미지 파일명을 실제 경로로 변환합니다."""
    import os

    if not image_name.lower().endswith((".jpg", ".jpeg", ".png")):
        image_name = f"{image_name}.jpg"

    if use_nested and nested_train_dir:
        stem = os.path.splitext(image_name)[0]
        nested_path = os.path.join(nested_train_dir, stem, image_name)
        if os.path.exists(nested_path):
            return nested_path

    return os.path.join(image_dir, image_name)


def get_train_transform(image_size: int = 224) -> transforms.Compose:
    """학습용 데이터 증강 transform을 반환합니다."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_val_transform(image_size: int = 224) -> transforms.Compose:
    """검증/추론용 transform을 반환합니다 (증강 없음)."""
    resize_size = int(image_size * 256 / 224)
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_model(model_name: str, num_classes: int) -> nn.Module:
    """torchvision pretrained 모델의 classifier를 num_classes에 맞게 교체합니다."""
    model_name = model_name.lower()

    if model_name == "resnet50":
        model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif model_name == "convnext_tiny":
        model = models.convnext_tiny(weights=ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"지원하지 않는 모델입니다: {model_name}")

    return model


class CropDiseaseDataset(Dataset):
    """CSV 기반 작물 병해 이미지 Dataset."""

    def __init__(
        self,
        dataframe,
        image_col: str,
        label_col: str,
        image_dir: str,
        label_to_idx: dict[str, int],
        transform: Callable | None = None,
        nested_train_dir: str | None = None,
        use_nested: bool = False,
    ):
        self.df = dataframe.reset_index(drop=True)
        self.image_col = image_col
        self.label_col = label_col
        self.image_dir = image_dir
        self.label_to_idx = label_to_idx
        self.transform = transform
        self.nested_train_dir = nested_train_dir
        self.use_nested = use_nested

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        import os

        row = self.df.iloc[idx]
        image_name = str(row[self.image_col])
        label_name = str(row[self.label_col])

        image_path = resolve_image_path(
            image_name,
            self.image_dir,
            nested_train_dir=self.nested_train_dir,
            use_nested=self.use_nested,
        )

        if not os.path.exists(image_path):
            raise FileNotFoundError(f"이미지 파일을 찾을 수 없습니다: {image_path}")

        image = Image.open(image_path).convert("RGB")
        if self.transform:
            image = self.transform(image)

        label_idx = self.label_to_idx[label_name]
        return image, label_idx
