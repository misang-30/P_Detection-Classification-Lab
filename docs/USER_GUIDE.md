# User Guide

## 1. YOLO

모든 YOLO 명령은 저장소 최상위 폴더에서 실행합니다.

```bash
python src/yolo/predict_image.py --source img/test.png --model yolo26n.pt --conf 0.5 --imgsz 640 --device 0
python src/yolo/webcam_demo.py --camera 0 --device 0
python src/yolo/predict_video.py --source /path/to/video.mp4 --model yolo26n.pt --conf 0.5 --imgsz 640 --device 0 --show
```

영상은 직접 준비합니다. 웹캠 종료는 `q` 키입니다. 이미지 및 영상 결과는 `results/generated/yolo/` 아래에 저장됩니다. `--no-save`는 영상 결과 저장을 끕니다. `--show`는 영상 표시를 활성화합니다. CPU 실행은 `--device cpu`를 사용합니다.

### 비교 실험

한 번에 한 조건만 변경합니다. 예를 들어 confidence 비교:

```bash
for conf in 0.1 0.25 0.5 0.8; do
  python src/yolo/predict_video.py --source /path/to/video.mp4 --model yolo26n.pt --conf "$conf" --imgsz 640 --device 0 --show
done
```

모델은 `yolo26n.pt`, `yolo26s.pt`, `yolo26m.pt`, 해상도는 320/640/1280, 장치는 `0`/`cpu`로 변경할 수 있습니다. FPS 비교 시 동일한 영상과 표시·저장 옵션을 사용합니다. FPS에는 전처리, 추론, 후처리, 출력 및 저장 시간이 포함될 수 있습니다.

## 2. CIFAR-10

학습 관련 명령은 모두 `src/train/`에서 실행합니다.

```bash
cd src/train
python model.py
python train.py
```

`configs/baseline.yaml`의 기본값은 train 45,000 / val 5,000, width 32, batch 128, lr 0.005, 최대 30 epoch입니다. 학습 결과는 `training_log.csv`, `best_training_log.csv`, `checkpoints/best.pt`, `../../results/generated/train_plt.png`에 저장됩니다. CSV accuracy는 0~1 비율입니다. best CSV는 validation loss가 가장 낮았던 epoch의 accuracy를 기록합니다.

빠른 실행 확인은 YAML에서 `train_num: 500`, `val_num: 100`, `epochs: 1`로 임시 변경하여 진행할 수 있습니다. 실험 후 원래 값을 복원합니다.

### 통제 실험

`configs/baseline.yaml`의 `concept`와 실험 변수 하나를 변경한 뒤 `python train.py`를 실행합니다. 실행할 때 같은 CSV 및 checkpoint를 덮어쓰므로 결과를 별도로 보관합니다. `concept`는 `train`, `width`, `augmentation`, `weight_decay`, `dropout`, `lr`, `scheduler`, `batch_size`, `seed` 등을 사용합니다.

### 과적합 실험

```bash
python overfit.py
```

`baseline_overfit.yaml`의 train 500, width 64, 최대 100 epoch 조건을 사용합니다. 과적합 곡선을 관찰하기 위해 patience를 100으로 설정했습니다. 결과는 `training_log_overfit.csv` 및 `../../results/generated/overfitting_plot.png`에 저장됩니다.

### 데이터 누수 실험

`configs/baseline_dataleak.yaml`의 `concept`를 `DataLeak_Proper`로 설정하고 실행한 후 `DataLeak_Wrong`으로 바꾸어 다시 실행합니다.

```bash
python dataleak.py
```

두 실험은 서로 다른 CSV와 checkpoint에 저장됩니다. 의도적으로 잘못된 split은 교육용 비교에만 사용합니다. `dataleak.py`는 best validation loss checkpoint를 별도 test set에서 평가합니다.

### Validation / Test 비교

```bash
python train.py
python labC.py
```

`labC.py`는 baseline의 `checkpoints/best.pt`를 불러옵니다. 학습 때 사용한 YAML을 유지해야 같은 split을 평가할 수 있습니다.

### SmallCNN / ResNet18 비교

```bash
python labD.py
```

동일한 500 train / 100 val 원본 이미지 인덱스로 SmallCNN, ResNet18 scratch, ImageNet pretrained ResNet18 fine-tuning을 순차 실행합니다. 사전학습 모델은 224×224 입력과 작은 batch를 사용합니다. 각 모델의 CSV와 checkpoint는 분리됩니다.

## 3. 기존 실험 결과

`results/original/`은 기존 학습 CSV의 보관 위치입니다. 새로운 실험에서 덮어쓰지 않습니다. 그래프 및 결과 해석은 [실험 결과](06_experiments.md)를 참고하세요.
