"""멀티태스크 학습 설정."""

from pathlib import Path

from .utils import get_project_root, resolve_data_paths

_PROJECT_ROOT = get_project_root()
_DATA_ROOT, _OUTPUT_DIR = resolve_data_paths(_PROJECT_ROOT)


class Config:
    # ===== 프로젝트 경로 (VS Code / Colab 공통) =====
    PROJECT_ROOT = str(_PROJECT_ROOT)
    DATA_ROOT = _DATA_ROOT       # {PROJECT_ROOT}/data/train
    OUTPUT_DIR = _OUTPUT_DIR     # {PROJECT_ROOT}/outputs

    # ===== 학습 하이퍼파라미터 =====
    IMAGE_SIZE = 224
    BATCH_SIZE = 32              # GPU OOM 시 16 또는 8
    EPOCHS = 5                   # 필요 시 30 등으로 변경
    LR = 1e-4
    WEIGHT_DECAY = 1e-4
    VAL_RATIO = 0.2
    RANDOM_SEED = 42
    NUM_WORKERS = 2

    LOSS_WEIGHT_CROP = 1.0
    LOSS_WEIGHT_DISEASE = 1.0
    LOSS_WEIGHT_RISK = 1.0

    EARLY_STOPPING_PATIENCE = 3
    MODELS = ["resnet50", "efficientnet_b0", "convnext_tiny"]

    SAMPLE_CHECK_COUNT = 10

    @classmethod
    def show_paths(cls) -> None:
        """현재 사용 중인 경로를 출력합니다."""
        print(f"PROJECT_ROOT: {cls.PROJECT_ROOT}")
        print(f"DATA_ROOT   : {cls.DATA_ROOT}")
        print(f"OUTPUT_DIR  : {cls.OUTPUT_DIR}")
        print(f"DATA exists : {Path(cls.DATA_ROOT).is_dir()}")
