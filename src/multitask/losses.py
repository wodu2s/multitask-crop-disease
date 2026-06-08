"""멀티태스크 loss 함수."""

from __future__ import annotations

import torch
import torch.nn as nn


def multitask_loss(
    outputs: dict[str, torch.Tensor],
    crop_y: torch.Tensor,
    disease_y: torch.Tensor,
    risk_y: torch.Tensor,
    weight_crop: float = 1.0,
    weight_disease: float = 1.0,
    weight_risk: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    loss = crop_loss + disease_loss + risk_loss
    """
    ce = nn.CrossEntropyLoss()

    crop_loss = ce(outputs["crop"], crop_y)
    disease_loss = ce(outputs["disease"], disease_y)
    risk_loss = ce(outputs["risk"], risk_y)

    total = weight_crop * crop_loss + weight_disease * disease_loss + weight_risk * risk_loss

    parts = {
        "total": total.item(),
        "crop": crop_loss.item(),
        "disease": disease_loss.item(),
        "risk": risk_loss.item(),
    }
    return total, parts
