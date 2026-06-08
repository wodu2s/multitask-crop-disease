"""공통 유틸리티."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def get_project_root() -> Path:
    """프로젝트 루트(Crops/) 경로를 반환합니다."""
    # src/multitask/utils.py -> parents[2] == Crops
    return Path(__file__).resolve().parents[2]


def resolve_data_paths(project_root: Path | None = None) -> tuple[str, str]:
    """data/train, outputs 경로를 반환합니다."""
    root = project_root or get_project_root()
    return str(root / "data" / "train"), str(root / "outputs")


def set_seed(seed: int = 42) -> None:
    """재현성을 위해 random seed를 고정합니다."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> str:
    """디렉터리가 없으면 생성합니다."""
    os.makedirs(path, exist_ok=True)
    return path


def save_json(data: Any, path: str) -> None:
    """JSON 파일을 저장합니다."""
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> Any:
    """JSON 파일을 불러옵니다."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class EarlyStopping:
    """Validation score 기준 early stopping."""

    def __init__(self, patience: int = 3):
        self.patience = patience
        self.best_score = float("-inf")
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


# 웹 표시용 한글 이름 (코드 → 표시명). 없으면 원본 코드를 그대로 사용합니다.
CROP_DISPLAY_NAMES = {
    "1": "토마토",
    "2": "딸기",
    "3": "오이",
    "4": "포도",
    "5": "참외",
    "6": "파프리카",
}

DISEASE_DISPLAY_NAMES = {
    "00": "정상",
    "a5": "세균성점무늬병",
    "a7": "흰가루병",
    "a9": "잎마름병",
    "b3": "노균병",
    "b4": "시들음병",
    "b6": "모자이크바이러스",
    "b7": "흰가루병",
    "b8": "탄저병",
    "a12": "잿빛곰팡이병",
}


def to_display_name(task: str, label: str) -> str:
    """task별 표시 이름을 반환합니다."""
    if task == "crop":
        return CROP_DISPLAY_NAMES.get(str(label), str(label))
    if task == "disease":
        return DISEASE_DISPLAY_NAMES.get(str(label), str(label))
    return str(label)


def parse_risk_value(label: str) -> int | str:
    """risk 라벨을 int로 변환 가능하면 int를 반환합니다."""
    try:
        return int(label)
    except (TypeError, ValueError):
        return label
