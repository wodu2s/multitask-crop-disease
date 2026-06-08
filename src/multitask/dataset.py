"""JPG + JSON 멀티태스크 Dataset."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Callable

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset

from .utils import ensure_dir, save_json


@dataclass
class SampleRecord:
    sample_id: str
    image_path: str
    json_path: str
    crop: str
    disease: str
    risk: str


def parse_json_annotations(json_path: str) -> dict[str, str]:
    """JSON annotations에서 crop, disease, risk를 추출합니다."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "annotations" not in data:
        raise KeyError(f"annotations 키가 없습니다: {json_path}")

    ann = data["annotations"]
    for key in ("crop", "disease", "risk"):
        if key not in ann:
            raise KeyError(f"'{key}' 키가 없습니다: {json_path}")

    return {
        "crop": str(ann["crop"]),
        "disease": str(ann["disease"]),
        "risk": str(ann["risk"]),
    }


def scan_samples(data_root: str) -> list[SampleRecord]:
    """{id}/{id}.jpg + {id}.json 쌍을 스캔합니다."""
    if not os.path.isdir(data_root):
        raise FileNotFoundError(f"DATA_ROOT를 찾을 수 없습니다: {data_root}")

    records: list[SampleRecord] = []
    for name in sorted(os.listdir(data_root)):
        folder = os.path.join(data_root, name)
        if not os.path.isdir(folder):
            continue

        json_path = os.path.join(folder, f"{name}.json")
        if not os.path.exists(json_path):
            continue

        labels = parse_json_annotations(json_path)
        image_path = None
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
            candidate = os.path.join(folder, f"{name}{ext}")
            if os.path.exists(candidate):
                image_path = candidate
                break
        if image_path is None:
            continue

        records.append(
            SampleRecord(
                sample_id=name,
                image_path=image_path,
                json_path=json_path,
                crop=labels["crop"],
                disease=labels["disease"],
                risk=labels["risk"],
            )
        )
    return records


def records_to_dataframe(records: list[SampleRecord]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "sample_id": r.sample_id,
                "image_path": r.image_path,
                "json_path": r.json_path,
                "crop": r.crop,
                "disease": r.disease,
                "risk": r.risk,
            }
            for r in records
        ]
    )


def validate_samples(df: pd.DataFrame, sample_count: int = 10, random_seed: int = 42) -> None:
    sample_df = df.sample(min(sample_count, len(df)), random_state=random_seed)
    print(f"\n=== 샘플 검사 ({len(sample_df)}개) ===")
    missing = 0
    for _, row in sample_df.iterrows():
        ok = os.path.exists(row["image_path"]) and os.path.exists(row["json_path"])
        print(
            f"[{'OK' if ok else 'MISSING'}] id={row['sample_id']} "
            f"crop={row['crop']} disease={row['disease']} risk={row['risk']}"
        )
        if not ok:
            missing += 1
    if missing:
        print(f"누락 샘플: {missing}/{len(sample_df)}")


def fit_label_encoders(df: pd.DataFrame):
    crop_enc = LabelEncoder().fit(df["crop"])
    disease_enc = LabelEncoder().fit(df["disease"])
    risk_enc = LabelEncoder().fit(df["risk"])
    return crop_enc, disease_enc, risk_enc


def encode_dataframe(df: pd.DataFrame, crop_enc, disease_enc, risk_enc) -> pd.DataFrame:
    out = df.copy()
    out["crop_idx"] = crop_enc.transform(out["crop"])
    out["disease_idx"] = disease_enc.transform(out["disease"])
    out["risk_idx"] = risk_enc.transform(out["risk"])
    return out


def stratified_split(df: pd.DataFrame, val_ratio: float, random_seed: int):
    return train_test_split(
        df,
        test_size=val_ratio,
        random_state=random_seed,
        stratify=df["disease"],
    )


def save_class_names(output_dir: str, crop_enc, disease_enc, risk_enc) -> str:
    class_names = {
        "crop": crop_enc.classes_.tolist(),
        "disease": disease_enc.classes_.tolist(),
        "risk": risk_enc.classes_.tolist(),
    }
    path = os.path.join(ensure_dir(output_dir), "class_names.json")
    save_json(class_names, path)
    return path


class MultiTaskDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, transform: Callable | None = None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        if not os.path.exists(row["image_path"]):
            raise FileNotFoundError(f"이미지 없음: {row['image_path']}")

        image = Image.open(row["image_path"]).convert("RGB")
        if self.transform:
            image = self.transform(image)

        return (
            image,
            int(row["crop_idx"]),
            int(row["disease_idx"]),
            int(row["risk_idx"]),
        )


def create_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    train_transform,
    val_transform,
    batch_size: int,
    num_workers: int,
    random_seed: int,
):
    import torch

    train_ds = MultiTaskDataset(train_df, transform=train_transform)
    val_ds = MultiTaskDataset(val_df, transform=val_transform)

    g = torch.Generator().manual_seed(random_seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader
