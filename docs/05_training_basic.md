# Training Pipeline

## 1. Dataset 및 DataLoader

CIFAR-10의 학습용 50,000장과 독립 test 10,000장을 사용합니다. 기본 설정에서는 학습용 데이터에서 train 45,000장, validation 5,000장을 seed 기반으로 분리합니다. 학습에는 `shuffle=True`, 검증에는 `shuffle=False`를 적용합니다. 입력은 RGB 32×32, batch 텐서는 `(N, 3, 32, 32)`입니다. 기본 정규화는 채널별 mean/std 0.5입니다. 학습 증강은 none, crop, crop_flip을 지원하며 검증/test에는 증강을 적용하지 않습니다.

![CIFAR-10 samples](../img/cifar10_samples.png)

## 2. SmallCNN

각 block은 3×3 convolution 2개, 각 convolution 뒤 BatchNorm과 ReLU, 마지막 2×2 MaxPool로 구성됩니다. width를 C로 두면 다음과 같습니다.

| 단계 | 출력 (batch 제외) |
| --- | --- |
| Input | 3 × 32 × 32 |
| Block 1 | C × 16 × 16 |
| Block 2 | 2C × 8 × 8 |
| Block 3 | 4C × 4 × 4 |
| Adaptive Average Pool / Flatten | 4C |
| Dropout / Linear | 10 logits |

width 16/32/64에서 기존 기록의 학습 가능 파라미터는 각각 73,178 / 289,194 / 1,149,770개입니다. Dropout은 파라미터를 추가하지 않습니다.

## 3. 학습 루프

`train.py`는 epoch마다 train/validation을 순회합니다. 학습에서는 `model.train()`, forward, CrossEntropyLoss, gradient 초기화, backward, SGD update를 수행합니다. 검증에서는 `model.eval()` 및 `torch.no_grad()`를 사용합니다. Loss는 sample 수로 가중 평균하고 accuracy는 정답 개수를 전체 sample 수로 나눕니다.

Validation loss가 감소할 때 checkpoint를 저장하며 기본 patience는 10입니다. 마지막에 best loss checkpoint를 복원합니다. CosineAnnealingLR을 선택하면 epoch마다 learning rate를 조정합니다. CSV와 선택적 W&B로 학습 곡선을 기록합니다.

## 4. 비교 모델

ResNet18 scratch는 torchvision의 기본 ResNet18을 무작위 초기화하고 FC를 10-class로 교체합니다. Fine-tuning 모델은 ImageNet pretrained weights를 사용하고 FC를 교체한 후 전체 모델을 학습합니다. `labD.py`는 같은 원본 train/validation 인덱스를 사용하지만 입력 크기와 정규화, batch size가 다릅니다. 따라서 모델 구조 또는 사전학습 효과만 분리한 엄밀한 비교는 아닙니다.

## 5. 코드 구성

| 파일 | 역할 |
| --- | --- |
| `data.py` | YAML, seed, split, transforms, DataLoader |
| `model.py` | SmallCNN 및 ResNet18 wrappers |
| `train.py` | 학습/검증, SGD, checkpoint, early stopping, CSV/W&B |
| `plot_curves.py` | 학습/검증 loss 및 accuracy 시각화 |
| `overfit.py` | 소량 데이터 과적합 실험 |
| `dataleak.py` | split 전/후 증강 비교 |
| `labC.py` | validation 및 test 비교 |
| `labD.py` | SmallCNN / ResNet18 비교 |
