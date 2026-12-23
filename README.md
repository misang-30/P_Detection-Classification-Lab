# Computer Vision Experiments — Object Detection & Image Classification

컴퓨터비전 연구실 학부연구생 과정에서 진행한 객체 검출 및 이미지 분류 프로젝트입니다. 사전학습된 YOLO 모델의 추론 실험과 PyTorch 기반 CNN 학습 파이프라인 구현을 통해 모델의 성능, 연산량, 학습 조건 및 일반화 성능을 비교했습니다.

## 1. YOLO 객체 검출

YOLO26n/s/m 모델을 이용해 이미지, 영상 및 웹캠에서 객체를 검출합니다. Confidence threshold, 입력 해상도, 모델 크기, CPU/GPU에 따른 검출 수와 처리 속도를 비교했습니다.

<p align="center">
  <img src="img/YOLO_webcam.png" width="48%" alt="Webcam detection">
  <img src="img/video.png" width="48%" alt="Video detection">
</p>

879프레임 영상에서 YOLO26n, 입력 크기 640, confidence 0.5 조건의 CPU/GPU 비교 기록입니다.

| Device | FPS | 프레임당 평균 사람 검출 수 |
| --- | ---: | ---: |
| GTX 1080 Ti | 58.7 | 4.50 |
| CPU | 19.9 | 4.78 |

FPS는 영상 처리 전체 시간 기준이며, 검출 수는 정답과 대조한 정확도가 아닙니다. 자세한 조건별 결과는 [YOLO 실험](docs/04_yolo_demo.md)을 참고하세요.

### 검출 조건 및 실패 사례 분석

| 입력 해상도 320 | 입력 해상도 1280 |
| --- | --- |
| ![Low resolution](img/2_test1.jpg) | ![High resolution](img/2_test3.jpg) |
| 사람 3명 검출 | 사람 13명 검출 |

같은 이미지에서 YOLO26n의 입력 해상도만 변경한 기존 결과입니다. 검출 수의 증가와 실제 검출 정확도는 구분합니다. 모델 크기 및 confidence 비교, CPU/CUDA 처리 시간, 형태 혼동·반사·가림에 의한 오검출/미검출 사례는 [YOLO 정지 이미지 및 영상 실험](docs/04_yolo_demo.md)에 그림과 함께 정리했습니다.

## 2. CIFAR-10 이미지 분류

PyTorch의 `Dataset`, `DataLoader`, `nn.Module`을 사용해 SmallCNN과 학습 루프를 구현했습니다. SGD, CrossEntropyLoss, learning rate scheduler, early stopping, checkpoint, CSV 및 W&B 실험 기록을 구성했습니다.

```mermaid
flowchart LR
    A[CIFAR-10] --> B[Train / Validation Split]
    B --> C[DataLoader]
    C --> D[SmallCNN / ResNet18]
    D --> E[Training & Validation]
    E --> F[Best Checkpoint]
    E --> G[CSV / W&B]
    F --> H[Test Evaluation]
```

SmallCNN은 3개의 convolution block과 global average pooling, 10-class linear classifier로 구성됩니다. 기본 width는 32이며 16/32/64를 비교했습니다.

<p align="center">
  <img src="img/train_plt2.png" width="80%" alt="Training and validation curves">
</p>

### 학습 실험 결과

| 실험 변수 | 비교 조건 | 기록된 Best Val Accuracy |
| --- | --- | --- |
| Train data | 500 → 45,000 | 41.7% → 80.5% |
| Model width | 16 / 32 / 64 | 78.3% / 78.9% / 86.28% |
| Augmentation | None / Crop / Crop+Flip | 79.6% / 83.32% / 85.18% |
| Scheduler | None / Cosine | 80.2% / 82.8% |

과적합 유도, seed별 편차, 데이터 누수, validation/test 성능 차이, SmallCNN과 ResNet18의 학습 비교도 수행했습니다.

<p align="center">
  <img src="img/overfitting_plot2.png" width="80%" alt="Overfitting experiment">
</p>

위 수치는 기존 실험 기록이며 현재 코드로 재측정한 값은 아닙니다. 기존 코드의 검증 데이터 증강, dropout 미적용, test 정규화 차이 등의 한계와 결과 해석은 [실험 결과](docs/06_experiments.md)에 정리했습니다.

## 3. 개발 환경

| 항목 | 환경 |
| --- | --- |
| OS | Ubuntu 20.04 LTS |
| GPU | NVIDIA GTX 1080 Ti |
| Python | 3.11 |
| PyTorch / torchvision | 2.6.0+cu124 / 0.21.0+cu124 |
| CUDA | 12.4 |
| Object detection | Ultralytics YOLO26 |

## 4. 설치 및 실행

저장소 최상위 폴더에서 실행합니다. Conda 및 NVIDIA 드라이버 설정은 [설치 가이드](docs/INSTALLATION.md)를 참고하세요.

```bash
conda env create -f environment.yml
conda activate cv-onboarding
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt -c constraints.txt
python src/check_env.py
```

이미지 검출:

```bash
python src/yolo/predict_image.py --source img/test.png --device 0
```

웹캠 검출:

```bash
python src/yolo/webcam_demo.py --device 0
```

CIFAR-10 학습:

```bash
cd src/train
python train.py
```

CPU 사용 시 YOLO의 `--device 0`을 `--device cpu`로 변경합니다. CNN은 CUDA 사용 가능 여부에 따라 자동 선택합니다. CIFAR-10 및 사전학습 가중치는 최초 실행 시 다운로드됩니다.

## 5. 문서

| 문서 | 내용 |
| --- | --- |
| [Installation](docs/INSTALLATION.md) | 드라이버, Conda, PyTorch 및 의존성 설치 |
| [User Guide](docs/USER_GUIDE.md) | YOLO 실행 및 학습 실험 방법 |
| [YOLO Experiments](docs/04_yolo_demo.md) | 모델, confidence, 해상도, CPU/GPU 비교 |
| [Training Pipeline](docs/05_training_basic.md) | 데이터, CNN 구조, 학습 루프 |
| [Experiment Results](docs/06_experiments.md) | 통제 실험, 과적합, 데이터 누수 및 모델 비교 |
| [Development Environment](docs/DEVELOPMENT_ENVIRONMENT.md) | 기존 개발 환경 및 버전 |

## 6. 저장소 구조

```text
Computer-Vision-Experiments/
├── README.md
├── environment.yml
├── requirements.txt
├── constraints.txt
├── docs/
├── img/                     # 기존 실험 이미지 및 그래프
├── results/original/        # 기존 CSV 실험 기록
└── src/
    ├── check_env.py
    ├── yolo/
    │   ├── predict_image.py
    │   ├── predict_video.py
    │   └── webcam_demo.py
    └── train/
        ├── configs/
        ├── data.py
        ├── model.py
        ├── train.py
        ├── plot_curves.py
        ├── overfit.py
        ├── dataleak.py
        ├── labC.py
        └── labD.py
```

## 7. References

- [PyTorch](https://pytorch.org/) / [torchvision](https://github.com/pytorch/vision)
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)
- [Weights & Biases](https://wandb.ai/)

외부 모델 및 데이터셋은 각각의 라이선스와 이용 조건을 따릅니다.
