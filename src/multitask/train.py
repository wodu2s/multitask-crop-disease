"""멀티태스크 학습 루프."""

from __future__ import annotations

import os
import time
from copy import deepcopy
from typing import Any

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import Config
from .evaluate import compute_multitask_metrics
from .losses import multitask_loss
from .models import build_model
from .utils import EarlyStopping, ensure_dir


def train_one_epoch(
    model,
    loader: DataLoader,
    optimizer,
    device: torch.device,
    cfg: Config,
) -> tuple[float, dict[str, float]]:
    model.train()
    running_total = 0.0
    parts_sum = {"crop": 0.0, "disease": 0.0, "risk": 0.0}
    n = len(loader.dataset)

    for images, crop_y, disease_y, risk_y in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        crop_y = crop_y.to(device)
        disease_y = disease_y.to(device)
        risk_y = risk_y.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss, parts = multitask_loss(
            outputs,
            crop_y,
            disease_y,
            risk_y,
            cfg.LOSS_WEIGHT_CROP,
            cfg.LOSS_WEIGHT_DISEASE,
            cfg.LOSS_WEIGHT_RISK,
        )
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        running_total += parts["total"] * batch_size
        for key in parts_sum:
            parts_sum[key] += parts[key] * batch_size

    return running_total / n, {k: v / n for k, v in parts_sum.items()}


@torch.no_grad()
def validate_epoch(
    model,
    loader: DataLoader,
    device: torch.device,
    cfg: Config,
) -> tuple[float, dict[str, float], dict, list[int], list[int]]:
    model.eval()
    running_total = 0.0
    parts_sum = {"crop": 0.0, "disease": 0.0, "risk": 0.0}
    n = len(loader.dataset)

    crop_true, crop_pred = [], []
    disease_true, disease_pred = [], []
    risk_true, risk_pred = [], []

    for images, crop_y, disease_y, risk_y in tqdm(loader, desc="Val", leave=False):
        images = images.to(device)
        crop_y = crop_y.to(device)
        disease_y = disease_y.to(device)
        risk_y = risk_y.to(device)

        outputs = model(images)
        _, parts = multitask_loss(
            outputs,
            crop_y,
            disease_y,
            risk_y,
            cfg.LOSS_WEIGHT_CROP,
            cfg.LOSS_WEIGHT_DISEASE,
            cfg.LOSS_WEIGHT_RISK,
        )

        batch_size = images.size(0)
        running_total += parts["total"] * batch_size
        for key in parts_sum:
            parts_sum[key] += parts[key] * batch_size

        crop_true.extend(crop_y.cpu().tolist())
        disease_true.extend(disease_y.cpu().tolist())
        risk_true.extend(risk_y.cpu().tolist())
        crop_pred.extend(outputs["crop"].argmax(dim=1).cpu().tolist())
        disease_pred.extend(outputs["disease"].argmax(dim=1).cpu().tolist())
        risk_pred.extend(outputs["risk"].argmax(dim=1).cpu().tolist())

    metrics = compute_multitask_metrics(
        crop_true, crop_pred, disease_true, disease_pred, risk_true, risk_pred
    )
    val_loss = running_total / n
    val_parts = {k: v / n for k, v in parts_sum.items()}
    return val_loss, val_parts, metrics, disease_true, disease_pred


def measure_inference_ms(model, loader: DataLoader, device: torch.device, num_batches: int = 10) -> float:
    model.eval()
    total_time, total_imgs = 0.0, 0
    with torch.no_grad():
        for i, (images, _, _, _) in enumerate(loader):
            if i >= num_batches:
                break
            images = images.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            _ = model(images)
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_time += time.time() - t0
            total_imgs += images.size(0)
    return (total_time / total_imgs * 1000) if total_imgs else 0.0


def train_model(
    model_name: str,
    cfg: Config,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_crop: int,
    num_disease: int,
    num_risk: int,
    device: torch.device,
) -> dict[str, Any]:
    """단일 모델 학습 후 best checkpoint와 로그를 반환합니다."""
    print(f"\n{'=' * 60}\n모델 학습: {model_name}\n{'=' * 60}")

    model = build_model(model_name, num_crop, num_disease, num_risk).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR, weight_decay=cfg.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS)
    early = EarlyStopping(patience=cfg.EARLY_STOPPING_PATIENCE)

    best_state = None
    best_epoch = 0
    best_metrics = None
    logs = []
    t0 = time.time()

    try:
        for epoch in range(1, cfg.EPOCHS + 1):
            print(f"\nEpoch {epoch}/{cfg.EPOCHS}")
            train_loss, train_parts = train_one_epoch(model, train_loader, optimizer, device, cfg)
            val_loss, val_parts, metrics, _, _ = validate_epoch(model, val_loader, device, cfg)
            scheduler.step()

            print(
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Avg F1: {metrics['avg_macro_f1']:.4f} | "
                f"crop acc/F1: {metrics['crop']['accuracy']:.4f}/{metrics['crop']['macro_f1']:.4f} | "
                f"disease acc/F1: {metrics['disease']['accuracy']:.4f}/{metrics['disease']['macro_f1']:.4f} | "
                f"risk acc/F1: {metrics['risk']['accuracy']:.4f}/{metrics['risk']['macro_f1']:.4f}"
            )

            logs.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "train_crop_loss": train_parts["crop"],
                    "train_disease_loss": train_parts["disease"],
                    "train_risk_loss": train_parts["risk"],
                    "val_crop_loss": val_parts["crop"],
                    "val_disease_loss": val_parts["disease"],
                    "val_risk_loss": val_parts["risk"],
                    "crop_accuracy": metrics["crop"]["accuracy"],
                    "disease_accuracy": metrics["disease"]["accuracy"],
                    "risk_accuracy": metrics["risk"]["accuracy"],
                    "crop_macro_f1": metrics["crop"]["macro_f1"],
                    "disease_macro_f1": metrics["disease"]["macro_f1"],
                    "risk_macro_f1": metrics["risk"]["macro_f1"],
                    "avg_macro_f1": metrics["avg_macro_f1"],
                    "lr": optimizer.param_groups[0]["lr"],
                }
            )

            if early.step(metrics["avg_macro_f1"]):
                best_epoch = epoch
                best_metrics = metrics
                best_state = {
                    "model_state_dict": deepcopy(model.state_dict()),
                    "model_name": model_name,
                    "num_crop_classes": num_crop,
                    "num_disease_classes": num_disease,
                    "num_risk_classes": num_risk,
                    "epoch": epoch,
                    "avg_macro_f1": metrics["avg_macro_f1"],
                }
                print(f"  -> Best updated (Avg Macro F1: {metrics['avg_macro_f1']:.4f})")

            if early.should_stop:
                print(f"Early stopping at epoch {epoch}")
                break

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("[OOM] Config.BATCH_SIZE를 16 또는 8로 줄이고 다시 실행하세요.")
        raise

    train_time = time.time() - t0
    infer_ms = measure_inference_ms(model, val_loader, device)

    weight_path = os.path.join(ensure_dir(cfg.OUTPUT_DIR), f"{model_name}_best.pth")
    if best_state:
        torch.save(best_state, weight_path)

    log_df = pd.DataFrame(logs)
    log_path = os.path.join(cfg.OUTPUT_DIR, f"{model_name}_log.csv")
    log_df.to_csv(log_path, index=False)

    return {
        "model_name": model_name,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "train_time_sec": round(train_time, 2),
        "avg_inference_ms": round(infer_ms, 3),
        "weight_path": weight_path,
        "log_df": log_df,
        "best_state": best_state,
    }


def train_all_models(
    cfg: Config,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_crop: int,
    num_disease: int,
    num_risk: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Config.MODELS에 정의된 모든 모델을 순차 학습합니다."""
    return [
        train_model(
            model_name,
            cfg,
            train_loader,
            val_loader,
            num_crop,
            num_disease,
            num_risk,
            device,
        )
        for model_name in cfg.MODELS
    ]
