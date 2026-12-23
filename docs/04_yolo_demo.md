# YOLO Experiments

GTX 1080 Ti, Ubuntu 20.04, CUDA 12.4 환경에서 YOLO26n/s/m의 confidence, 모델 크기, 입력 해상도, 장치별 추론 결과를 비교했습니다. 이미지 및 영상 검출 수와 FPS는 기존 실험 기록입니다.

## 1. 이미지 검출

YOLO26n의 confidence threshold에 따른 사람 검출 수:

| Confidence | 검출 수 |
| ---: | ---: |
| 0.1 | 24 |
| 0.25 | 16 |
| 0.5 | 4 |
| 0.8 | 2 |

| Confidence 0.1 | Confidence 0.8 |
| --- | --- |
| ![0.1](../img/0_test1.jpg) | ![0.8](../img/0_test4.jpg) |

높은 threshold는 낮은 confidence의 검출을 제거합니다. 작은 객체가 많을 경우 검출 수가 크게 감소할 수 있습니다. 정답 annotation이 없으므로 precision, recall 또는 mAP를 계산한 실험은 아닙니다.

## 2. 웹캠 검출

OpenCV로 프레임을 읽고 YOLO 추론 결과를 bounding box로 표시합니다.

![Webcam](../img/YOLO_webcam.png)

## 3. 영상 검출 및 FPS

879프레임 영상에서 프레임별 사람 검출 수와 처리 시간을 기록했습니다. 다음 각 표는 독립 실행의 결과입니다. 같은 설정이라도 실행별 FPS 및 검출 수가 다를 수 있습니다.

### Confidence 비교

YOLO26n, 640, CUDA 고정.

| Confidence | FPS | 전체 검출 수 | 평균/frame | 최대/frame |
| ---: | ---: | ---: | ---: | ---: |
| 0.1 | 56.0 | 13,831 | 15.73 | 32 |
| 0.25 | 63.4 | 8,755 | 9.96 | 20 |
| 0.5 | 66.0 | 4,383 | 4.99 | 13 |
| 0.8 | 70.1 | 137 | 0.156 | 3 |

### 모델 비교

Confidence 0.5, 640, CUDA 고정.

| Model | FPS | 전체 검출 수 | 평균/frame | 최대/frame |
| --- | ---: | ---: | ---: | ---: |
| YOLO26n | 62.0 | 4,383 | 4.99 | 13 |
| YOLO26s | 65.8 | 7,260 | 8.26 | 16 |
| YOLO26m | 50.3 | 7,688 | 8.75 | 18 |

### 입력 크기 비교

YOLO26n, confidence 0.5, CUDA 고정.

| Image size | FPS | 전체 검출 수 | 평균/frame | 최대/frame |
| ---: | ---: | ---: | ---: | ---: |
| 320 | 62.0 | 562 | 0.64 | 3 |
| 640 | 66.3 | 3,959 | 4.50 | 13 |
| 1280 | 48.2 | 5,335 | 6.07 | 18 |

### 장치 비교

YOLO26n, confidence 0.5, 640 고정.

| Device | FPS | 전체 검출 수 | 평균/frame | 최대/frame |
| --- | ---: | ---: | ---: | ---: |
| CUDA | 58.7 | 3,959 | 4.50 | 13 |
| CPU | 19.9 | 4,204 | 4.78 | 13 |

![Video detection](../img/video.png)

입력 해상도 증가 및 큰 모델 사용 시 검출 수가 늘어나는 경향을 관찰했습니다. 단, 검출 수는 실제 정확도와 다르며 전체 처리 FPS는 영상 디코딩, 표시, 저장, 콘솔 출력 등의 영향을 받습니다. 재실험 시 동일한 영상 및 실행 옵션을 사용해야 합니다.

실행 명령은 [User Guide](USER_GUIDE.md)를 참고하세요.
