"""multitask_crop_disease.ipynb 생성."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "multitask_crop_disease.ipynb"
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.splitlines(keepends=True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "source": s.splitlines(keepends=True), "outputs": [], "execution_count": None})


md("""# 멀티태스크 작물 병해 진단 (JPG + JSON)

crop / disease / risk 3헤드 CNN (ResNet50, EfficientNet-B0, ConvNeXt-Tiny)

**VS Code + Google Colab 실행**
1. VS Code에서 이 노트북 열기 → **Colab** 확장으로 GPU 런타임 연결 (T4)
2. 학습 데이터: 프로젝트 `data/train/{id}/{id}.jpg`, `{id}.json`
3. 경로는 `Config`가 프로젝트 루트 기준으로 자동 설정 (`data/train`, `outputs`)
4. OOM 시 `Config.BATCH_SIZE` 16 또는 8
""")

md("## 1. 경로 설정 및 import")
code("""import os
import sys
import json
import shutil
from pathlib import Path

import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# 프로젝트 루트 자동 탐지 (notebooks/ 기준 상위 또는 src/multitask/config.py 기준)
NOTEBOOK_DIR = Path.cwd()
if (NOTEBOOK_DIR / ".." / "src" / "multitask").resolve().exists():
    PROJECT_ROOT = (NOTEBOOK_DIR / "..").resolve()
elif Path("/content/Crops/src/multitask").exists():
    PROJECT_ROOT = Path("/content/Crops")
else:
    PROJECT_ROOT = NOTEBOOK_DIR

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from multitask.config import Config
from multitask.utils import set_seed, ensure_dir, save_json
from multitask.dataset import (
    scan_samples,
    records_to_dataframe,
    validate_samples,
    fit_label_encoders,
    encode_dataframe,
    stratified_split,
    save_class_names,
    create_dataloaders,
)
from multitask.transforms import get_train_transform, get_val_transform
from multitask.train import train_all_models, validate_epoch
from multitask.models import build_model
from multitask.inference import predict_image

print("PyTorch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("PROJECT_ROOT:", PROJECT_ROOT)
""")

md("## 2. Config")
code("""# data/train, outputs 경로는 Config에서 프로젝트 루트 기준 자동 설정
set_seed(Config.RANDOM_SEED)
ensure_dir(Config.OUTPUT_DIR)
Config.show_paths()
print("MODELS:", Config.MODELS)
""")

md("## 3. 데이터 스캔")
code("""records = scan_samples(Config.DATA_ROOT)
df = records_to_dataframe(records)

print(f"샘플 수: {len(df):,}")
print(f"crop: {df['crop'].nunique()} | disease: {df['disease'].nunique()} | risk: {df['risk'].nunique()}")
print(df['disease'].value_counts().head())
validate_samples(df, Config.SAMPLE_CHECK_COUNT, Config.RANDOM_SEED)
""")

md("## 4. LabelEncoder 및 split")
code("""crop_enc, disease_enc, risk_enc = fit_label_encoders(df)
df = encode_dataframe(df, crop_enc, disease_enc, risk_enc)
train_df, val_df = stratified_split(df, Config.VAL_RATIO, Config.RANDOM_SEED)

num_crop = len(crop_enc.classes_)
num_disease = len(disease_enc.classes_)
num_risk = len(risk_enc.classes_)

save_class_names(Config.OUTPUT_DIR, crop_enc, disease_enc, risk_enc)
print(f"Train {len(train_df):,} / Val {len(val_df):,}")
print(f"classes: crop={num_crop}, disease={num_disease}, risk={num_risk}")
""")

md("## 5. DataLoader")
code("""train_loader, val_loader = create_dataloaders(
    train_df, val_df,
    get_train_transform(Config.IMAGE_SIZE),
    get_val_transform(Config.IMAGE_SIZE),
    Config.BATCH_SIZE,
    Config.NUM_WORKERS,
    Config.RANDOM_SEED,
)
print("train batches:", len(train_loader), "val batches:", len(val_loader))
""")

md("## 6. 3모델 학습")
code("""all_results = train_all_models(
    Config, train_loader, val_loader,
    num_crop, num_disease, num_risk, device,
)

comparison_df = pd.DataFrame([
    {
        "model_name": r["model_name"],
        "best_epoch": r["best_epoch"],
        "avg_macro_f1": r["best_metrics"]["avg_macro_f1"] if r["best_metrics"] else 0,
        "crop_f1": r["best_metrics"]["crop"]["macro_f1"] if r["best_metrics"] else 0,
        "disease_f1": r["best_metrics"]["disease"]["macro_f1"] if r["best_metrics"] else 0,
        "risk_f1": r["best_metrics"]["risk"]["macro_f1"] if r["best_metrics"] else 0,
        "train_time_sec": r["train_time_sec"],
        "avg_inference_ms": r["avg_inference_ms"],
    }
    for r in all_results
]).sort_values("avg_macro_f1", ascending=False)

comparison_df.to_csv(os.path.join(Config.OUTPUT_DIR, "model_comparison.csv"), index=False)
display(comparison_df)
""")

md("## 7. Best 모델 저장 및 Confusion Matrix")
code("""best = max(all_results, key=lambda r: r["best_metrics"]["avg_macro_f1"] if r["best_metrics"] else 0)
print("Best model:", best["model_name"])

shutil.copy2(best["weight_path"], os.path.join(Config.OUTPUT_DIR, "best_model.pth"))

model_config = {
    "model_name": best["model_name"],
    "image_size": Config.IMAGE_SIZE,
    "num_crop_classes": num_crop,
    "num_disease_classes": num_disease,
    "num_risk_classes": num_risk,
    "weight_path": "best_model.pth",
    "class_names_path": "class_names.json",
}
save_json(model_config, os.path.join(Config.OUTPUT_DIR, "model_config.json"))

best_model = build_model(best["model_name"], num_crop, num_disease, num_risk).to(device)
best_model.load_state_dict(best["best_state"]["model_state_dict"])
_, _, _, y_true, y_pred = validate_epoch(best_model, val_loader, device, Config)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, cmap="Blues")
plt.title(f"Disease CM - {best['model_name']}")
plt.savefig(os.path.join(Config.OUTPUT_DIR, "confusion_matrix_disease.png"), dpi=150, bbox_inches="tight")
plt.show()
""")

md("## 8. 추론 데모")
code("""sample_path = val_df.iloc[0]["image_path"]
print("이미지:", sample_path)
print("정답:", val_df.iloc[0]["crop"], val_df.iloc[0]["disease"], val_df.iloc[0]["risk"])

result = predict_image(sample_path, output_dir=Config.OUTPUT_DIR, device=device)
print(json.dumps(result, ensure_ascii=False, indent=2))
print("disease prob sum:", round(sum(result["disease_probabilities"].values()), 4))
""")

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
        "colab": {"provenance": []},
    },
    "cells": cells,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)
print("Created", OUT)
