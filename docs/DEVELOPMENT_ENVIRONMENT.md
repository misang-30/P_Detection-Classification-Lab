# Development Environment

기존 개발 환경 기록에 포함된 주요 버전입니다.

| 항목 | 버전 |
| --- | --- |
| Ubuntu | 20.04 LTS |
| GPU | NVIDIA GeForce GTX 1080 Ti |
| NVIDIA Driver | 570 계열 |
| CUDA | 12.4 |
| Python | 3.11.15 |
| PyTorch (pip) | 2.6.0+cu124 |
| torchvision (pip) | 0.21.0+cu124 |
| Ultralytics | 8.4.115 |
| NumPy | 2.4.6 |
| OpenCV | 5.0.0.93 |
| pandas | 3.0.5 |
| matplotlib | 3.11.1 |
| PyYAML | 6.0.3 |

기존 Conda export에는 CPU libtorch와 pip CUDA PyTorch 패키지가 함께 기록되어 있었습니다. 설치 환경은 이를 그대로 복제하지 않고 Python 3.11 및 PyTorch 2.6.0을 기준으로 구성합니다. W&B 버전은 기존 export에 명시되어 있지 않아 배포용 버전을 지정했습니다.

실제 설치 방법은 [Installation](INSTALLATION.md)을 참고하세요.
