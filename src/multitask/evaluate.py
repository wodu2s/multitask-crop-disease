"""멀티태스크 평가 지표."""

from __future__ import annotations

from sklearn.metrics import accuracy_score, f1_score


def compute_task_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def compute_multitask_metrics(
    crop_true: list[int],
    crop_pred: list[int],
    disease_true: list[int],
    disease_pred: list[int],
    risk_true: list[int],
    risk_pred: list[int],
) -> dict:
    crop_m = compute_task_metrics(crop_true, crop_pred)
    disease_m = compute_task_metrics(disease_true, disease_pred)
    risk_m = compute_task_metrics(risk_true, risk_pred)

    avg_macro_f1 = (crop_m["macro_f1"] + disease_m["macro_f1"] + risk_m["macro_f1"]) / 3.0

    return {
        "crop": crop_m,
        "disease": disease_m,
        "risk": risk_m,
        "avg_macro_f1": avg_macro_f1,
    }
