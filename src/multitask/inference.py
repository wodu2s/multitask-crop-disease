"""웹 연동용 멀티태스크 추론."""

from __future__ import annotations

import os
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

from .models import build_model
from .transforms import get_val_transform
from .utils import load_json, parse_risk_value, to_display_name


def load_artifacts(output_dir: str, device: torch.device | None = None):
    """model_config.json, class_names.json, best_model.pth를 불러옵니다."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    config_path = os.path.join(output_dir, "model_config.json")
    class_path = os.path.join(output_dir, "class_names.json")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"model_config.json 없음: {config_path}")
    if not os.path.exists(class_path):
        raise FileNotFoundError(f"class_names.json 없음: {class_path}")

    model_config = load_json(config_path)
    class_names = load_json(class_path)

    model = build_model(
        model_config["model_name"],
        model_config["num_crop_classes"],
        model_config["num_disease_classes"],
        model_config["num_risk_classes"],
    )

    weight_path = os.path.join(output_dir, model_config["weight_path"])
    if not os.path.exists(weight_path):
        raise FileNotFoundError(f"가중치 없음: {weight_path}")

    checkpoint = torch.load(weight_path, map_location=device)
    state = checkpoint["model_state_dict"] if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    return model, model_config, class_names, device


def _softmax_prediction(logits: torch.Tensor, classes: list[str]) -> tuple[str, float, dict[str, float]]:
    probs = F.softmax(logits, dim=0)
    conf, idx = torch.max(probs, dim=0)
    label = classes[idx.item()]
    prob_dict = {cls: round(float(p.item()), 4) for cls, p in zip(classes, probs)}
    return label, round(float(conf.item()), 4), prob_dict


def predict_image(
    image_path: str,
    output_dir: str | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """
    단일 이미지 예측.

    반환 예:
    {
      "crop": "고추",
      "disease": "흰가루병",
      "risk": 1,
      "crop_confidence": 0.98,
      "disease_confidence": 0.95,
      "risk_confidence": 0.91,
      "crop_probabilities": {...},
      "disease_probabilities": {...},
      "risk_probabilities": {...},
      "crop_code": "3",
      "disease_code": "b7",
      "top3_disease": [...]
    }
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"이미지 없음: {image_path}")

    if output_dir is None:
        from .config import Config

        output_dir = Config.OUTPUT_DIR

    model, model_config, class_names, device = load_artifacts(output_dir, device)
    transform = get_val_transform(model_config.get("image_size", 224))

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)

    crop_code, crop_conf, crop_probs = _softmax_prediction(outputs["crop"][0], class_names["crop"])
    disease_code, disease_conf, disease_probs = _softmax_prediction(outputs["disease"][0], class_names["disease"])
    risk_code, risk_conf, risk_probs = _softmax_prediction(outputs["risk"][0], class_names["risk"])

    disease_probs_sorted = sorted(disease_probs.items(), key=lambda x: x[1], reverse=True)
    top3_disease = [
        {
            "label": to_display_name("disease", code),
            "code": code,
            "confidence": conf,
        }
        for code, conf in disease_probs_sorted[:3]
    ]

    return {
        "crop": to_display_name("crop", crop_code),
        "disease": to_display_name("disease", disease_code),
        "risk": parse_risk_value(risk_code),
        "crop_confidence": crop_conf,
        "disease_confidence": disease_conf,
        "risk_confidence": risk_conf,
        "crop_probabilities": crop_probs,
        "disease_probabilities": disease_probs,
        "risk_probabilities": risk_probs,
        "crop_code": crop_code,
        "disease_code": disease_code,
        "risk_code": risk_code,
        "top3_disease": top3_disease,
    }
