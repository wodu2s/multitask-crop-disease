"""crop_disease_classification.ipynb 생성 스크립트."""
import json
from pathlib import Path

NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "crop_disease_classification.ipynb"

cells = []

def md(source: str):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)})

def code(source: str):
    cells.append({"cell_type": "code", "metadata": {}, "source": source.splitlines(keepends=True), "outputs": [], "execution_count": None})

md("""# 작물 병해 이미지 분류 (DACON)

데이콘 「농업 환경 변화에 따른 작물 병해 진단 AI 경진대회」 데이터로  
ResNet50 / EfficientNet-B0 / ConvNeXt-Tiny 3개 CNN 모델을 학습·비교합니다.

**실행 전 확인**
- 런타임 → GPU (T4) 선택
- `Config` 클래스에서 데이터 경로 확인
- OOM 발생 시 `BATCH_SIZE`를 16 또는 8로 줄이세요
""")

md("## 1. 환경 설정 및 GPU 확인")
code("""# 필요한 패키지 설치 (Colab 기본 환경에 없을 경우)
# !pip install -q torch torchvision scikit-learn pandas matplotlib tqdm

import os
import sys
import json
import time
import random
import shutil
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# GPU 사용 가능 여부 확인
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU device: {torch.cuda.get_device_name(0)}")
    device = torch.device("cuda")
else:
    print("GPU를 사용할 수 없습니다. CPU로 학습합니다 (속도가 느릴 수 있습니다).")
    device = torch.device("cpu")

# src 모듈 import 경로 추가 (Colab에서 프로젝트 루트 기준)
PROJECT_ROOT = Path("/content/Crops") if Path("/content/Crops").exists() else Path(".")
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from model_utils import (
    CropDiseaseDataset,
    build_model,
    get_train_transform,
    get_val_transform,
    parse_label,
    resolve_image_path,
    set_seed,
)
""")

md("## 2. Config 및 Random Seed")
code("""class Config:
    # ===== 데이터 경로 (필요 시 수정) =====
    DATA_DIR = "/content/data"
    TRAIN_CSV = "/content/data/train.csv"
    IMAGE_DIR = "/content/data/train_imgs"
    IMAGE_COL = "image"
    LABEL_COL = "label"

    # 원본 데이콘 중첩 폴더 구조 사용 여부 (train/{id}/{id}.jpg)
    USE_NESTED_IMAGE_PATH = False
    NESTED_TRAIN_DIR = "/content/data/train"

    # ===== 학습 하이퍼파라미터 =====
    IMAGE_SIZE = 224
    BATCH_SIZE = 32          # GPU OOM 발생 시 16 또는 8로 줄이세요
    EPOCHS = 5               # 성능 향상을 위해 30 등으로 변경 가능
    LR = 1e-4
    WEIGHT_DECAY = 1e-4
    VAL_RATIO = 0.2
    RANDOM_SEED = 42
    NUM_WORKERS = 2
    OUTPUT_DIR = "/content/outputs"

    EARLY_STOPPING_PATIENCE = 3
    MODELS = ["resnet50", "efficientnet_b0", "convnext_tiny"]

    # 이미지 존재 여부 샘플 검사 개수
    SAMPLE_CHECK_COUNT = 10


# 재현성을 위한 seed 고정
set_seed(Config.RANDOM_SEED)
os.makedirs(Config.OUTPUT_DIR, exist_ok=True)
print("Config 설정 완료")
print(f"  DATA_DIR   : {Config.DATA_DIR}")
print(f"  TRAIN_CSV  : {Config.TRAIN_CSV}")
print(f"  IMAGE_DIR  : {Config.IMAGE_DIR}")
print(f"  OUTPUT_DIR : {Config.OUTPUT_DIR}")
print(f"  EPOCHS     : {Config.EPOCHS}")
""")

md("""## 3. 데이터 준비 (선택 실행)

데이콘 원본 데이터는 `train/{id}/{id}.jpg` 중첩 구조입니다.  
평면 폴더 `train_imgs/`를 사용하려면 아래 셀을 실행하세요.
""")
code("""# Google Drive 마운트 (Drive에 데이터를 올려둔 경우)
# from google.colab import drive
# drive.mount("/content/drive")
# Config.DATA_DIR = "/content/drive/MyDrive/dacon_crop/data"
# Config.TRAIN_CSV = f"{Config.DATA_DIR}/train.csv"
# Config.IMAGE_DIR = f"{Config.DATA_DIR}/train_imgs"
# Config.NESTED_TRAIN_DIR = f"{Config.DATA_DIR}/train"

# zip 해제 예시
# !unzip -q /content/drive/MyDrive/dacon_crop/train.zip -d /content/data/

def flatten_train_images(nested_dir: str, output_dir: str) -> int:
    \"\"\"train/{id}/{id}.jpg 구조의 이미지를 train_imgs/ 평면 폴더로 복사합니다.\"\"\"
    os.makedirs(output_dir, exist_ok=True)
    copied = 0
    for folder_name in os.listdir(nested_dir):
        folder_path = os.path.join(nested_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue
        for file_name in os.listdir(folder_path):
            if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
                src = os.path.join(folder_path, file_name)
                dst = os.path.join(output_dir, file_name)
                if not os.path.exists(dst):
                    shutil.copy2(src, dst)
                copied += 1
    return copied

# 평면화가 필요할 때만 주석 해제
# copied_count = flatten_train_images(Config.NESTED_TRAIN_DIR, Config.IMAGE_DIR)
# print(f"평면화 완료: {copied_count}개 이미지 -> {Config.IMAGE_DIR}")
""")

md("## 4. CSV 로드 및 데이터 검증")
code("""def load_and_validate_csv(config: Config) -> pd.DataFrame:
    \"\"\"CSV를 로드하고 컬럼/경로 오류를 검사합니다.\"\"\"
    if not os.path.exists(config.TRAIN_CSV):
        raise FileNotFoundError(
            f"train.csv를 찾을 수 없습니다: {config.TRAIN_CSV}\\n"
            "Config.TRAIN_CSV 경로를 확인하세요."
        )

    df = pd.read_csv(config.TRAIN_CSV)
    print("=== CSV 기본 정보 ===")
    print(f"컬럼명: {list(df.columns)}")
    print(f"데이터 개수: {len(df):,}")

    missing_cols = [c for c in [config.IMAGE_COL, config.LABEL_COL] if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"CSV에 필요한 컬럼이 없습니다: {missing_cols}\\n"
            f"Config.IMAGE_COL='{config.IMAGE_COL}', Config.LABEL_COL='{config.LABEL_COL}' 확인"
        )

    df = df.dropna(subset=[config.IMAGE_COL, config.LABEL_COL]).copy()
    df[config.IMAGE_COL] = df[config.IMAGE_COL].astype(str)
    df[config.LABEL_COL] = df[config.LABEL_COL].astype(str)

    print(f"\\n라벨(클래스) 개수: {df[config.LABEL_COL].nunique()}")
    print("\\n=== 라벨 분포 (상위 10개) ===")
    print(df[config.LABEL_COL].value_counts().head(10))

    return df


def check_sample_images(df: pd.DataFrame, config: Config, sample_count: int = 10) -> None:
    \"\"\"무작위 샘플 이미지 파일 존재 여부를 확인합니다.\"\"\"
    sample_df = df.sample(min(sample_count, len(df)), random_state=config.RANDOM_SEED)
    missing = 0

    print(f"\\n=== 이미지 파일 샘플 검사 ({len(sample_df)}개) ===")
    for _, row in sample_df.iterrows():
        image_name = row[config.IMAGE_COL]
        image_path = resolve_image_path(
            image_name,
            config.IMAGE_DIR,
            nested_train_dir=config.NESTED_TRAIN_DIR,
            use_nested=config.USE_NESTED_IMAGE_PATH,
        )
        exists = os.path.exists(image_path)
        status = "OK" if exists else "MISSING"
        print(f"[{status}] {image_path}")
        if not exists:
            missing += 1

    missing_rate = missing / len(sample_df) * 100
    print(f"\\n샘플 누락률: {missing_rate:.1f}% ({missing}/{len(sample_df)})")
    if missing_rate > 0:
        print("경로 또는 평면화(flatten) 셀 실행 여부를 확인하세요.")


df = load_and_validate_csv(Config)
check_sample_images(df, Config, Config.SAMPLE_CHECK_COUNT)
""")

md("## 5. 라벨 인코딩 및 Train/Val 분리")
code("""# LabelEncoder로 문자열 라벨 -> 정수 인덱스 매핑
label_encoder = LabelEncoder()
df["label_idx"] = label_encoder.fit_transform(df[Config.LABEL_COL])

class_names = label_encoder.classes_.tolist()
label_to_idx = {name: idx for idx, name in enumerate(class_names)}
num_classes = len(class_names)

print(f"클래스 수: {num_classes}")
print(f"예시 라벨 파싱: {parse_label(class_names[0])}")

# stratify 기준 train/validation 분리
train_df, val_df = train_test_split(
    df,
    test_size=Config.VAL_RATIO,
    random_state=Config.RANDOM_SEED,
    stratify=df[Config.LABEL_COL],
)

print(f"\\nTrain: {len(train_df):,} / Val: {len(val_df):,}")

# class_names.json 저장
class_names_path = os.path.join(Config.OUTPUT_DIR, "class_names.json")
with open(class_names_path, "w", encoding="utf-8") as f:
    json.dump(class_names, f, ensure_ascii=False, indent=2)
print(f"class_names.json 저장: {class_names_path}")
""")

md("## 6. Dataset, Transform, DataLoader")
code("""train_transform = get_train_transform(Config.IMAGE_SIZE)
val_transform = get_val_transform(Config.IMAGE_SIZE)

train_dataset = CropDiseaseDataset(
    train_df,
    image_col=Config.IMAGE_COL,
    label_col=Config.LABEL_COL,
    image_dir=Config.IMAGE_DIR,
    label_to_idx=label_to_idx,
    transform=train_transform,
    nested_train_dir=Config.NESTED_TRAIN_DIR,
    use_nested=Config.USE_NESTED_IMAGE_PATH,
)

val_dataset = CropDiseaseDataset(
    val_df,
    image_col=Config.IMAGE_COL,
    label_col=Config.LABEL_COL,
    image_dir=Config.IMAGE_DIR,
    label_to_idx=label_to_idx,
    transform=val_transform,
    nested_train_dir=Config.NESTED_TRAIN_DIR,
    use_nested=Config.USE_NESTED_IMAGE_PATH,
)

g = torch.Generator()
g.manual_seed(Config.RANDOM_SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=Config.BATCH_SIZE,
    shuffle=True,
    num_workers=Config.NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
    generator=g,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=Config.BATCH_SIZE,
    shuffle=False,
    num_workers=Config.NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)

print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
""")

md("## 7. 학습/검증 함수 및 Early Stopping")
code("""def train_one_epoch(model, loader, criterion, optimizer, device):
    \"\"\"1 epoch 학습 후 평균 train loss를 반환합니다.\"\"\"
    model.train()
    running_loss = 0.0

    for images, labels in tqdm(loader, desc="Train", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(loader.dataset)


@torch.no_grad()
def validate(model, loader, criterion, device):
    \"\"\"검증 loss, accuracy, macro F1, 예측값을 반환합니다.\"\"\"
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for images, labels in tqdm(loader, desc="Val", leave=False):
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)

        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.cpu().numpy().tolist())

    val_loss = running_loss / len(loader.dataset)
    val_acc = accuracy_score(all_labels, all_preds)
    val_f1 = f1_score(all_labels, all_preds, average="macro")

    return val_loss, val_acc, val_f1, all_labels, all_preds


def measure_inference_time(model, loader, device, num_batches: int = 10) -> float:
    \"\"\"배치 단위 평균 추론 시간(ms/이미지)을 측정합니다.\"\"\"
    model.eval()
    total_images = 0
    total_time = 0.0

    with torch.no_grad():
        for i, (images, _) in enumerate(loader):
            if i >= num_batches:
                break
            images = images.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            start = time.time()
            _ = model(images)
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_time += time.time() - start
            total_images += images.size(0)

    if total_images == 0:
        return 0.0
    return (total_time / total_images) * 1000


class EarlyStopping:
    \"\"\"Validation Macro F1 기준 early stopping.\"\"\"

    def __init__(self, patience: int = 3):
        self.patience = patience
        self.best_score = -1.0
        self.counter = 0
        self.should_stop = False

    def step(self, score: float) -> bool:
        if score > self.best_score:
            self.best_score = score
            self.counter = 0
            return True
        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False
""")

md("## 8. 3개 모델 학습 및 비교")
code("""def train_model(model_name: str, config: Config):
    \"\"\"단일 모델을 학습하고 best checkpoint 및 로그를 저장합니다.\"\"\"
    print(f"\\n{'='*60}")
    print(f"모델 학습 시작: {model_name}")
    print(f"{'='*60}")

    model = build_model(model_name, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.EPOCHS)
    early_stopping = EarlyStopping(patience=config.EARLY_STOPPING_PATIENCE)

    best_state = None
    best_epoch = 0
    best_val_acc = 0.0
    best_val_f1 = 0.0
    logs = []

    start_time = time.time()

    try:
        for epoch in range(1, config.EPOCHS + 1):
            print(f"\\nEpoch {epoch}/{config.EPOCHS}")

            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc, val_f1, _, _ = validate(model, val_loader, criterion, device)
            scheduler.step()

            print(
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Acc: {val_acc:.4f} | "
                f"Val Macro F1: {val_f1:.4f}"
            )

            logs.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "val_macro_f1": val_f1,
                    "lr": optimizer.param_groups[0]["lr"],
                }
            )

            improved = early_stopping.step(val_f1)
            if improved:
                best_epoch = epoch
                best_val_acc = val_acc
                best_val_f1 = val_f1
                best_state = {
                    "model_state_dict": deepcopy(model.state_dict()),
                    "model_name": model_name,
                    "num_classes": num_classes,
                    "epoch": epoch,
                    "val_macro_f1": val_f1,
                    "val_accuracy": val_acc,
                }
                print(f"  -> Best model updated (Macro F1: {val_f1:.4f})")

            if early_stopping.should_stop:
                print(f"Early stopping at epoch {epoch}")
                break

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("\\n[OOM] GPU 메모리 부족입니다. Config.BATCH_SIZE를 16 또는 8로 줄이고 다시 실행하세요.")
        raise

    train_time = time.time() - start_time
    avg_infer_ms = measure_inference_time(model, val_loader, device)

    # 모델별 best weight 저장
    weight_path = os.path.join(config.OUTPUT_DIR, f"{model_name}_best.pth")
    if best_state is not None:
        torch.save(best_state, weight_path)
        print(f"Best weight 저장: {weight_path}")

    # 학습 로그 저장
    log_df = pd.DataFrame(logs)
    log_path = os.path.join(config.OUTPUT_DIR, f"{model_name}_log.csv")
    log_df.to_csv(log_path, index=False)
    print(f"학습 로그 저장: {log_path}")

    return {
        "model_name": model_name,
        "best_val_accuracy": best_val_acc,
        "best_val_macro_f1": best_val_f1,
        "best_epoch": best_epoch,
        "train_time_sec": round(train_time, 2),
        "avg_inference_ms": round(avg_infer_ms, 3),
        "weight_path": weight_path,
        "log_df": log_df,
        "best_state": best_state,
    }


# 3개 모델 순차 학습
all_results = []
for model_name in Config.MODELS:
    result = train_model(model_name, Config)
    all_results.append(result)

comparison_df = pd.DataFrame(
    [
        {
            "model_name": r["model_name"],
            "best_val_accuracy": r["best_val_accuracy"],
            "best_val_macro_f1": r["best_val_macro_f1"],
            "best_epoch": r["best_epoch"],
            "train_time_sec": r["train_time_sec"],
            "avg_inference_ms": r["avg_inference_ms"],
        }
        for r in all_results
    ]
).sort_values("best_val_macro_f1", ascending=False)

comparison_path = os.path.join(Config.OUTPUT_DIR, "model_comparison.csv")
comparison_df.to_csv(comparison_path, index=False)

print("\\n=== 모델 비교 결과 ===")
display(comparison_df)
print(f"\\n비교 결과 저장: {comparison_path}")
""")

md("## 9. 학습 곡선 및 Confusion Matrix 시각화")
code("""# 학습 곡선 시각화
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for result in all_results:
    log_df = result["log_df"]
    axes[0].plot(log_df["epoch"], log_df["train_loss"], marker="o", label=f"{result['model_name']} train")
    axes[0].plot(log_df["epoch"], log_df["val_loss"], marker="x", linestyle="--", label=f"{result['model_name']} val")

axes[0].set_title("Loss Curve")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend(fontsize=8)
axes[0].grid(True, alpha=0.3)

for result in all_results:
    log_df = result["log_df"]
    axes[1].plot(log_df["epoch"], log_df["val_macro_f1"], marker="o", label=result["model_name"])

axes[1].set_title("Validation Macro F1")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Macro F1")
axes[1].legend(fontsize=8)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# Best 모델 선택 및 confusion matrix
best_result = max(all_results, key=lambda x: x["best_val_macro_f1"])
best_model_name = best_result["model_name"]
print(f"\\n최종 선택 모델: {best_model_name} (Macro F1: {best_result['best_val_macro_f1']:.4f})")

# best_model.pth 저장
best_model_path = os.path.join(Config.OUTPUT_DIR, "best_model.pth")
shutil.copy2(best_result["weight_path"], best_model_path)
print(f"best_model.pth 저장: {best_model_path}")

# model_config.json 저장
model_config = {
    "model_name": best_model_name,
    "num_classes": num_classes,
    "image_size": Config.IMAGE_SIZE,
    "class_names_path": "class_names.json",
    "weight_path": "best_model.pth",
}
model_config_path = os.path.join(Config.OUTPUT_DIR, "model_config.json")
with open(model_config_path, "w", encoding="utf-8") as f:
    json.dump(model_config, f, ensure_ascii=False, indent=2)
print(f"model_config.json 저장: {model_config_path}")

# Confusion matrix (best model)
best_model = build_model(best_model_name, num_classes).to(device)
best_model.load_state_dict(best_result["best_state"]["model_state_dict"])
_, _, _, y_true, y_pred = validate(best_model, val_loader, nn.CrossEntropyLoss(), device)

cm = confusion_matrix(y_true, y_pred)
figsize = max(8, num_classes * 0.3)
plt.figure(figsize=(figsize, figsize))
sns.heatmap(cm, cmap="Blues", xticklabels=False, yticklabels=False)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()

cm_path = os.path.join(Config.OUTPUT_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150, bbox_inches="tight")
plt.show()
print(f"confusion_matrix.png 저장: {cm_path}")
""")

md("## 10. 추론 코드 (웹 연동용)")
code("""# inference.py를 사용한 단일 이미지 예측
from inference import predict_image, predict_top_k

# validation 샘플 1장으로 테스트
sample_row = val_df.iloc[0]
sample_image_path = resolve_image_path(
    sample_row[Config.IMAGE_COL],
    Config.IMAGE_DIR,
    nested_train_dir=Config.NESTED_TRAIN_DIR,
    use_nested=Config.USE_NESTED_IMAGE_PATH,
)

print(f"테스트 이미지: {sample_image_path}")
print(f"실제 라벨: {sample_row[Config.LABEL_COL]}")
print(f"파싱 결과: {parse_label(sample_row[Config.LABEL_COL])}")

# predict_image: top-1 + top-3 포함
prediction = predict_image(sample_image_path, output_dir=Config.OUTPUT_DIR)
print("\\n=== predict_image() 결과 ===")
print(json.dumps(prediction, ensure_ascii=False, indent=2))

# top-3만 따로 출력
print("\\n=== Top-3 예측 ===")
for i, item in enumerate(predict_top_k(sample_image_path, output_dir=Config.OUTPUT_DIR, k=3), start=1):
    print(
        f"{i}. {item['label']} | crop={item['crop']} | "
        f"disease={item['disease']} | risk={item['risk']} | conf={item['confidence']}"
    )
""")

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.10.0",
        },
        "colab": {"provenance": []},
    },
    "cells": cells,
}

NOTEBOOK_PATH.parent.mkdir(parents=True, exist_ok=True)
with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=1)

print(f"Notebook created: {NOTEBOOK_PATH}")
