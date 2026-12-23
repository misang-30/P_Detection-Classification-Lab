# Installation

Ubuntu 및 Conda 기반 설치 방법입니다. 기존 개발 환경은 Ubuntu 20.04, GTX 1080 Ti, Python 3.11, PyTorch 2.6.0+cu124입니다. 아래는 동일한 PyTorch 버전을 기준으로 구성한 설치 절차입니다.

## 1. NVIDIA 드라이버 확인 (GPU 사용 시)

```bash
nvidia-smi
```

GPU와 Driver Version이 출력되고 드라이버가 CUDA 12.4 런타임을 지원해야 합니다. 드라이버가 없는 Ubuntu 환경에서는 GPU에 적합한 드라이버를 확인하고 설치합니다.

```bash
ubuntu-drivers devices
sudo ubuntu-drivers install
sudo reboot
```

재부팅 후 `nvidia-smi`를 다시 확인합니다. PyTorch의 CUDA wheel에는 필요한 CUDA 런타임이 포함되므로 이 프로젝트를 실행하기 위해 별도로 `nvcc` 또는 CUDA Toolkit을 설치할 필요는 없습니다. `nvidia-smi`의 CUDA Version은 드라이버가 지원하는 버전이며 PyTorch 빌드 버전과 다를 수 있습니다.

CPU만 사용할 경우 이 단계는 생략합니다.

## 2. 시스템 패키지

Ubuntu에서 OpenCV GUI 및 영상 처리를 위한 라이브러리를 설치합니다.

```bash
sudo apt update
sudo apt install -y git curl wget libgl1 libglib2.0-0 ffmpeg
```

웹캠 및 `--show` 옵션은 그래픽 데스크톱과 카메라 접근 권한이 필요합니다.

## 3. Conda 설치 및 환경 생성

Conda가 없다면 [Miniconda](https://docs.anaconda.com/miniconda/)를 설치합니다. 이미 Conda를 사용하는 경우 바로 다음 명령을 실행합니다. 저장소를 다운로드한 뒤 최상위 폴더에서 진행합니다.

```bash
conda env create -f environment.yml
conda activate cv-onboarding
python --version
python -m pip --version
```

Python 3.11.x가 출력되어야 합니다. `environment.yml`은 Python과 pip 환경만 생성하며 PyTorch는 다음 단계에서 설치합니다.

## 4. PyTorch 설치

### NVIDIA GPU (CUDA 12.4)

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
```

### CPU 전용 (위 GPU 설치 대신 실행)

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
```

설치 확인:

```bash
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.is_available())"
```

GPU 환경의 예상 출력: `2.6.0+cu124 0.21.0+cu124 12.4 True`. CPU 환경에서는 CUDA 사용 가능 여부가 `False`인 것이 정상입니다.

## 5. Python 라이브러리 설치

```bash
python -m pip install -r requirements.txt -c constraints.txt
python -m pip check
python src/check_env.py
```

`constraints.txt`는 의존성 설치 중 PyTorch와 torchvision 버전이 바뀌는 것을 방지합니다. NumPy, OpenCV 등은 PyTorch 2.6 환경을 위한 배포용 버전으로 지정했습니다. 기존 개발 환경의 전체 패키지 버전과는 다릅니다.

검사 스크립트에서 패키지 버전, CUDA 여부, 행렬 곱셈 및 NumPy 변환 결과가 출력됩니다. GPU를 사용하려는데 CUDA가 `False`이면 Conda 환경, 드라이버 및 설치한 PyTorch 빌드를 확인합니다.

## 6. 모델 및 데이터 다운로드

- YOLO: `yolo26n.pt`, `yolo26s.pt`, `yolo26m.pt`는 Ultralytics에서 최초 사용 시 다운로드합니다.
- CIFAR-10: `torchvision.datasets.CIFAR10`에서 최초 학습 시 자동 다운로드합니다. 저장 위치는 `src/train/data/`입니다.
- ResNet18: ImageNet pretrained weights는 `labD.py`의 사전학습 모델 실행 시 다운로드합니다.
- 기존 학습 checkpoint는 포함하지 않습니다. `train.py`를 실행해 `checkpoints/best.pt`를 생성합니다.

첫 실행에는 인터넷 연결과 충분한 디스크 공간이 필요합니다.

## 7. W&B (선택)

기본 실행은 로컬 CSV만 저장합니다. W&B를 사용하려면 다음과 같이 설정합니다.

```bash
wandb login
export CV_WANDB=1
```

온라인 계정 없이 로컬 W&B 로그를 저장하려면 `export WANDB_MODE=offline`을 추가합니다. W&B를 사용하지 않으려면 `unset CV_WANDB`를 실행합니다.

## 8. 실행 확인

```bash
python src/yolo/predict_image.py --source img/test.png --device cpu
cd src/train
python model.py
```

SmallCNN의 출력은 width에 관계없이 `(2, 10)`입니다. 학습과 나머지 실험은 [사용 가이드](USER_GUIDE.md)를 참고하세요.

## 9. 문제 해결

| 증상 | 확인 사항 |
| --- | --- |
| `ModuleNotFoundError` | `conda activate cv-onboarding`, `which python`, `python -m pip check` |
| CUDA unavailable | `nvidia-smi`, PyTorch CUDA 빌드 및 GPU 지원 여부 |
| OpenCV `libGL` 오류 | 시스템 패키지 설치 확인 |
| 웹캠이 열리지 않음 | `--camera 1` 등 카메라 번호와 접근 권한 확인 |
| `configs/baseline.yaml`을 찾지 못함 | `src/train/`으로 이동 후 실행 |
| `checkpoints/best.pt` 없음 | `train.py`를 먼저 실행 |
| GPU 메모리 부족 | `imgsz`, YOLO 모델 크기 또는 YAML의 `batch_size` 감소 |

새 Conda 환경에서 전체 의존성 설치 및 GPU 추론·학습은 별도 검증이 필요합니다.
