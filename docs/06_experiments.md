# CIFAR-10 Experiment Results

기존 학습 실험에서 기록한 수치와 그래프입니다. 아래 결과는 현재 배포 코드로 다시 측정한 값이 아닙니다. CSV 원본은 [results/original](../results/original/)에 보관했습니다.

## 1. Baseline

| 설정 | 값 |
| --- | --- |
| Train / validation | 45,000 / 5,000 |
| Width / batch size | 32 / 128 |
| Epochs | 30 |
| Learning rate / momentum | 0.005 / 0.9 |
| Weight decay / dropout | 0 / 0 |
| Scheduler / augmentation | None / None |
| Seed | 42 |

| 기존 학습 곡선 | Baseline 실험 노트에 수록된 곡선 |
| --- | --- |
| ![Training curves, additional run](../img/train_plt.png) | ![Baseline training curves](../img/train_plt2.png) |

두 그림에서 train loss는 감소하고 train accuracy는 상승하지만 validation loss와 accuracy는 중간부터 변동합니다. 학습 데이터에서의 성능 개선이 검증 데이터에서 같은 폭의 개선으로 이어지지 않는 모습을 보여줍니다. `train_plt.png`의 정확한 설정과 CSV 대응은 기존 기록에서 확인되지 않아 별도의 참고 곡선으로 제시합니다. `train_plt2.png`는 기존 baseline 설명에 포함된 그림입니다.

## 2. 과적합 유도

Train 500장, validation 5,000장, width 64, 최대 100 epoch 조건에서 train accuracy가 100%에 접근하는 반면 validation accuracy는 낮게 유지되는 현상을 관찰했습니다. 기록상 validation loss는 epoch 37에서 1.6825, 최대 validation accuracy는 epoch 87/96에서 46.90%였습니다. Cross entropy는 오답에 높은 확신을 부여할수록 증가할 수 있으므로 accuracy와 loss가 서로 다른 양상을 보일 수 있습니다.

| 기존 과적합 곡선 (추가 기록) | 100 epoch 과적합 실험 |
| --- | --- |
| ![Additional overfitting curve](../img/overfitting_plot.png) | ![100 epoch overfitting curve](../img/overfitting_plot2.png) |

왼쪽에서도 train accuracy가 거의 1에 도달하지만 validation accuracy는 약 0.4 수준에 머뭅니다. 오른쪽에서는 이 차이가 장기간 유지됩니다. `overfitting_plot.png`의 정확한 학습 설정은 확인되지 않으므로 위 100 epoch 실험의 수치와 직접 연결하지 않습니다.

## 3. 통제 실험

한 요소씩 변경한 실험 기록의 Best Val Accuracy입니다. 서로 다른 비교군의 baseline은 별도 실행 결과이므로 수치가 일치하지 않습니다.

| 변수 | 조건 | 기록된 Best Val Accuracy | Best loss epoch |
| --- | --- | ---: | ---: |
| Baseline | 기본 설정 | 80.1% | 12 |
| Train size | 500 | 41.7% | 19 |
| Train size | 2,000 | 50.8% | 12 |
| Train size | 10,000 | 63.1% | 6 |
| Train size | 45,000 | 80.5% | 14 |
| Width | 16 | 78.3% | 19 |
| Width | 32 | 78.9% | 12 |
| Width | 64 | 86.28% | 22 |
| Augmentation | None | 79.6% | 7 |
| Augmentation | Crop | 83.32% | 21 |
| Augmentation | Crop + Flip | 85.18% | 29 |
| Weight decay | 0 | 79.42% | 11 |
| Weight decay | 1e-4 | 81.48% | 15 |
| Weight decay | 5e-4 | 79.2% | 9 |
| Weight decay | 5e-3 | 79.1% | 13 |
| Dropout 설정값 | 0 | 81.1% | 15 |
| Dropout 설정값 | 0.3 | 79.6% | 14 |
| Dropout 설정값 | 0.5 | 79.4% | 9 |
| Learning rate | 0.5 | 79.0% | 15 |
| Learning rate | 0.05 | 83.0% | 9 |
| Learning rate | 0.005 | 81.2% | 14 |
| Learning rate | 0.0005 | 76.1% | 30 |
| Scheduler | None | 80.2% | 7 |
| Scheduler | Cosine | 82.8% | 21 |
| Batch size | 32 | 83.1% | 10 |
| Batch size | 128 | 80.2% | 7 |
| Batch size | 512 | 76.6% | 18 |

Width 64의 기록은 86.28%, Crop+Flip의 기록은 85.18%였습니다. 모델 width 증가에는 파라미터 및 학습 시간 증가가 수반됩니다. 기존 기록에서 width 32는 약 100초, width 64는 약 224.5초였습니다. 다만 아래 한계 때문에 augmentation 및 dropout 효과는 재실험이 필요합니다.

![Learning rate settings](../img/lr4graph.png)

*Learning rate 설정 비교:* 0.5, 0.05, 0.005, 0.0005의 학습률 기록입니다. 정확도 그래프가 아니라 학습률 자체를 기록한 그림입니다.

![Validation loss by learning rate](../img/lrvalloss.png)

*Validation loss 비교:* 네 학습률에서 epoch별 검증 손실의 변화입니다. 기존 기록에서 0.05는 가장 높은 Best Val Accuracy(83.0%)를 보였고, 0.0005는 30 epoch까지 진행되었습니다. 이 결과만으로 다른 데이터나 모델에서도 0.05가 최적이라고 일반화할 수는 없습니다.

## 4. Seed 비교 (Lab A)

| Seed | Best Val Accuracy |
| ---: | ---: |
| 0 | 79.84% |
| 1 | 77.08% |
| 2 | 80.60% |

평균 79.17%, 표본 표준편차 약 1.85%p입니다. 3회 측정의 기술 통계이며 통계적 유의성 기준은 아닙니다. seed 변경 시 split과 모델 초기화 등이 함께 달라질 수 있습니다.

## 5. 데이터 누수 (Lab B)

500개 원본 이미지로 다음 두 방법을 비교했습니다.

- Proper: 원본을 400/100으로 먼저 분리한 후 train만 3배 증강 (train 1,200 / val 100).
- Wrong: 원본 500개를 3배 증강한 후 분리 (train 1,200 / val 300). 같은 원본의 변형이 두 집합에 포함될 수 있습니다.

| 방식 | Best Val Loss | Best Val Accuracy | Test Accuracy |
| --- | ---: | ---: | ---: |
| Proper | 1.50 | 48.00% | 25.08% |
| Wrong | 0.51 | 82.66% | 24.20% |

잘못된 split에서 높은 validation accuracy가 기록되었으나 독립 test 성능은 높아지지 않았습니다. 기존 test 정규화가 학습과 달랐고 validation 크기도 다르므로 이 수치를 순수한 데이터 누수 효과의 정량 추정으로 사용하지 않습니다.

## 6. Validation / Test (Lab C)

| Split | Loss | Accuracy |
| --- | ---: | ---: |
| Validation | 0.5800 | 81.10% |
| Test | 1.0653 | 70.91% |

기록상 정확도 차이는 10.19%p입니다. 기존 코드의 train/val과 test 정규화가 달랐으므로 이 차이를 validation 과적합만으로 설명할 수 없습니다.

## 7. SmallCNN / ResNet18 (Lab D)

Train 500장, validation 100장으로 비교한 기록입니다. 아래 값은 기록된 선택 epoch의 지표이며 최고 accuracy를 의미하지 않습니다.

| Model | Epoch | Val loss | Val acc | Train acc |
| --- | ---: | ---: | ---: | ---: |
| SmallCNN | 22 | 1.85 | 38% | 88% |
| ResNet18 scratch | 5 | 2.14 | 29% | 83.2% |
| ResNet18 pretrained | 6 | 1.88 | 36% | 99% |

| SmallCNN | ResNet scratch | ResNet pretrained |
| --- | --- | --- |
| ![SmallCNN](../img/labD_smallCNN.png) | ![Scratch](../img/labD_resnetScratch.png) | ![Pretrained](../img/labD_resnetPretrain.png) |

세 그래프는 각 모델의 train/validation loss 및 accuracy 기록입니다. SmallCNN은 validation accuracy가 크게 변동하며, ResNet18 scratch와 pretrained도 train 성능 개선에 비해 validation 성능이 제한적입니다. 사전학습 모델은 입력 크기, 정규화, batch size가 다르므로 모델 구조 및 사전학습 효과만을 분리한 비교는 아닙니다.

## 8. 결과 해석 및 재실험 조건

기존 코드에는 다음과 같은 실험상 제약이 있었습니다.

- 학습과 검증에 같은 augmentation transform을 적용했습니다. 현재는 validation에 기본 정규화만 적용합니다.
- SmallCNN의 dropout 설정이 실제 forward에 연결되지 않았습니다. 기존 dropout 수치는 dropout 효과를 입증하지 않습니다. 현재는 classifier 앞에 Dropout을 적용합니다.
- Test 정규화가 train/validation과 달랐습니다. 현재는 동일하게 적용합니다.
- Train size 및 seed 변경 시 validation split도 바뀔 수 있습니다. 엄밀한 통제 실험에는 고정 validation 인덱스와 반복 측정이 필요합니다.
- 기존 best CSV의 accuracy는 early stopping 시점의 값일 수 있습니다. 현재는 best loss epoch의 accuracy를 기록합니다. 기존 문서의 수치와 일부 CSV는 실행 조건을 일대일로 연결할 수 없습니다.

따라서 기존 수치는 학습 과정에서 관찰한 결과로 보관하며, 수정된 코드의 성능을 주장하는 수치로 사용하지 않습니다.
