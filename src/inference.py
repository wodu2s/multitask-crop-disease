"""웹페이지 연동용 단일 이미지 추론 모듈."""

from __future__ import annotations

import json
import os
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

try:
    from .model_utils import build_model, get_val_transform, parse_label
except ImportError:
    from model_utils import build_model, get_val_transform, parse_label


def load_model_config(output_dir: str) -> tuple[dict[str, Any], list[str]]:
    """model_config.json과 class_names.json을 불러옵니다."""
    config_path = os.path.join(output_dir, "model_config.json")
    class_names_path = os.path.join(output_dir, "class_names.json")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"model_config.json을 찾을 수 없습니다: {config_path}")
    if not os.path.exists(class_names_path):
        raise FileNotFoundError(f"class_names.json을 찾을 수 없습니다: {class_names_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        model_config = json.load(f)

    with open(class_names_path, "r", encoding="utf-8") as f:
        class_names = json.load(f)

    return model_config, class_names


def load_model_for_inference(
    output_dir: str,
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, list[str], dict[str, Any], torch.device]:
    """저장된 best 모델 가중치와 설정을 불러옵니다."""
    model_config, class_names = load_model_config(output_dir)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_name = model_config["model_name"]
    num_classes = model_config["num_classes"]
    weight_path = os.path.join(output_dir, model_config["weight_path"])

    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"모델 가중치 파일을 찾을 수 없습니다: {weight_path}")

    model = build_model(model_name, num_classes)
    checkpoint = torch.load(weight_path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model, class_names, model_config, device


def _format_prediction(label: str, confidence: float) -> dict[str, Any]:
    """예측 결과를 웹 출력 형식으로 변환합니다."""
    parsed = parse_label(label)
    return {
        "label": label,
        "crop": parsed["crop"],
        "disease": parsed["disease"],
        "risk": parsed["risk"],
        "confidence": round(float(confidence), 4),
    }


def predict_top_k(
    image_path: str,
    output_dir: str = "outputs",
    k: int = 3,
    device: torch.device | None = None,
) -> list[dict[str, Any]]:
    """단일 이미지에 대해 top-k 예측 결과를 반환합니다."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"이미지 파일을 찾을 수 없습니다: {image_path}")

    model, class_names, model_config, device = load_model_for_inference(output_dir, device)
    transform = get_val_transform(model_config.get("image_size", 224))

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1)[0]
        top_probs, top_indices = torch.topk(probs, min(k, len(class_names)))

    results = []
    for prob, idx in zip(top_probs.cpu().tolist(), top_indices.cpu().tolist()):
        label = class_names[idx]
        results.append(_format_prediction(label, prob))

    return results


def predict_image(
    image_path: str,
    output_dir: str = "outputs",
    device: torch.device | None = None,
) -> dict[str, Any]:
    """단일 이미지 1장을 예측하고 top-3 결과를 함께 반환합니다."""
    top3 = predict_top_k(image_path, output_dir=output_dir, k=3, device=device)
    if not top3:
        raise RuntimeError("예측 결과가 비어 있습니다.")

    result = top3[0].copy()
    result["top3"] = top3
    return result
