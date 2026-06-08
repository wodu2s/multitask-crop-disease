# 작물 병해 멀티태스크 CNN (DACON)

JPG + JSON 기반 **crop / disease / risk** 3헤드 멀티태스크 학습 프로젝트입니다.

## 실행 환경

**VS Code + Google Colab** (Colab 확장으로 GPU 연결)  
학습 데이터: **`data/train/{id}/{id}.jpg`**, **`{id}/{id}.json`**

경로는 [`src/multitask/config.py`](src/multitask/config.py)에서 프로젝트 루트 기준으로 자동 설정됩니다.

| 항목 | 경로 |
|------|------|
| 학습 데이터 | `{PROJECT_ROOT}/data/train` |
| 산출물 | `{PROJECT_ROOT}/outputs` |

## VS Code + Colab 실행 순서

1. VS Code에서 [`notebooks/multitask_crop_disease.ipynb`](notebooks/multitask_crop_disease.ipynb) 열기
2. **Colab** 확장으로 Google Colab GPU 런타임 연결 (T4)
3. `data/train/`에 학습 데이터가 있는지 확인 (zip 해제 완료 상태)
4. 노트북 셀 순서대로 실행 (Run All)

셀 2에서 `Config.show_paths()` 출력 예:

```
PROJECT_ROOT: c:\dev\Crops
DATA_ROOT   : c:\dev\Crops\data\train
OUTPUT_DIR  : c:\dev\Crops\outputs
DATA exists : True
```

## 프로젝트 구조

```
Crops/
├── data/train/{id}/{id}.jpg, {id}.json
├── notebooks/multitask_crop_disease.ipynb
├── src/multitask/
├── outputs/          # best_model.pth, class_names.json, model_config.json
└── README.md
```

## Config 조정

[`src/multitask/config.py`](src/multitask/config.py):

```python
EPOCHS = 5        # 30 등으로 변경 가능
BATCH_SIZE = 32   # OOM 시 16/8
```

## 추론 (웹 연동)

```python
from multitask.inference import predict_image

result = predict_image("data/train/10027/10027.jpg")
# output_dir 생략 시 Config.OUTPUT_DIR (outputs/) 사용
```

## Legacy 트랙

`train.csv` 단일 분류: [`crop_disease_classification.ipynb`](notebooks/crop_disease_classification.ipynb)
# multitask-crop-disease
