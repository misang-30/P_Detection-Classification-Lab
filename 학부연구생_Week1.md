# 학부연구생 TODO — Week 1–2

> **2주 뒤에 이렇게 되어 있어야 합니다.**
> 내 PC에 우분투를 직접 설치하고, GPU 드라이버와 CUDA를 올리고, VS Code에서 PyTorch 코드를 작성해 GPU로 YOLO를 돌린다. 그리고 그 과정 전체를 **본인의 GitHub 저장소에 마크다운 문서로 남긴다.**

---

## 이 과정의 목적

우분투를 설치하고 드라이버를 잡는 일은 그 자체가 연구는 아닙니다. 하지만 **연구실에서 하는 거의 모든 일이 이 위에서 돌아갑니다.** 대학원에 들어와서 "환경이 안 돼서 실험을 못 하는" 상태로 첫 학기를 보내는 경우가 실제로 많습니다.

그리고 이 2주의 진짜 목표는 따로 있습니다. **막혔을 때 스스로 빠져나오는 훈련**입니다. 드라이버 설치는 거의 반드시 한 번은 실패합니다. 그때 에러 메시지를 읽고, 검색하고, 시도하고, 그 과정을 기록하는 것 — 그게 연구자가 매일 하는 일입니다.

그래서 **기록(마크다운 문서)이 이 과정의 핵심 산출물**입니다. 설치가 한 번에 성공했다면 오히려 배운 게 적은 것입니다.

---

## 1. 우분투 설치

### 1-1. 어떤 버전을 설치하는가

**Ubuntu 24.04 LTS (Noble Numbat)를 설치합니다.**

최신 LTS는 26.04이지만, 24.04를 쓰는 이유는 이렇습니다. 학부연구생이 인터넷에서 찾게 될 거의 모든 설치 문서·에러 해결책이 24.04 기준으로 쓰여 있고, 딥러닝 라이브러리들의 호환성 검증도 24.04가 가장 두껍습니다. 26.04는 Wayland 전용으로 바뀌는 등 변화가 있어 초보자가 예상 밖의 문제를 만날 확률이 높습니다. **연구 환경에서는 최신보다 검증된 것이 낫습니다** — 이것도 배워야 할 감각 중 하나입니다.

### 1-2. 설치 USB 만들기

1. <https://releases.ubuntu.com/24.04/> 에서 Desktop 이미지(`.iso`) 다운로드
2. **Rufus** (<https://rufus.ie>) 또는 **balenaEtcher**로 USB(8GB 이상)에 굽기
3. Rufus 설정: 파티션 방식 **GPT**, 대상 시스템 **UEFI** (0-1에서 확인한 부팅 방식에 맞춤)

### 1-3. 설치 진행

1. 재부팅 → 부팅 시 `F2`/`F10`/`F12`/`Del` (제조사마다 다름)로 BIOS 진입
2. **Secure Boot를 Disabled로 변경** — 나중에 NVIDIA 드라이버 설치할 때 문제를 크게 줄여줍니다 (이유는 Day 2에서 설명)
3. 부팅 순서에서 USB를 최우선으로
4. "Try or Install Ubuntu" 선택
5. 설치 유형 선택:
   - **듀얼 부팅**: "Install Ubuntu alongside Windows Boot Manager" 선택 후 슬라이더로 우분투에 100GB 이상 할당
   - **우분투만**: "Erase disk and install Ubuntu" (윈도우가 완전히 지워집니다)
6. 설치 중 "Install third-party software..." 항목은 **체크**합니다
7. 사용자 계정 생성 — **비밀번호를 반드시 기억하세요.** `sudo` 명령마다 물어봅니다.

### 1-4. 설치 직후 첫 작업

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y build-essential git curl wget vim htop
```

`build-essential`은 컴파일러 모음으로, 나중에 드라이버 빌드에 필요합니다.

### ✅ 확인 지점 1

- [ ] 우분투 데스크탑으로 부팅된다
- [ ] (듀얼 부팅이라면) 재부팅 시 GRUB 메뉴에서 윈도우도 선택할 수 있다
- [ ] `lspci | grep -i nvidia` 실행 시 내 그래픽카드 이름이 출력된다

---

## 2. NVIDIA 드라이버 설치

### 2-1. 개념 정리 (설치 전에 이해할 것)

이 세 가지를 헷갈리면 이후 계속 고생합니다.

| 구성 요소 | 역할 | 없으면 |
|---|---|---|
| **드라이버(Driver)** | OS가 GPU와 대화하게 해주는 커널 모듈 | GPU를 아예 못 씀 |
| **CUDA 툴킷(Toolkit)** | GPU용 프로그램을 **컴파일**하기 위한 도구 모음 (`nvcc` 등) | 직접 CUDA 코드를 짜거나 빌드할 수 없음 |
| **PyTorch의 CUDA 런타임** | pip으로 설치되는 PyTorch에 **이미 포함**되어 있음 | — |

**중요**: PyTorch를 pip으로 설치하면 필요한 CUDA 런타임이 함께 딸려옵니다. 즉 **PyTorch만 쓸 거라면 드라이버만 있으면 되고 CUDA 툴킷은 필수가 아닙니다.** 그래도 우리가 CUDA 툴킷을 설치하는 이유는, 연구를 하다 보면 커스텀 CUDA 연산자를 빌드해야 하는 논문 코드를 반드시 만나게 되고(3D 비전 쪽은 특히 흔합니다) 그때 `nvcc`가 필요하기 때문입니다.

### 2-2. 설치

```bash
# 1. 내 GPU에 권장되는 드라이버 확인
ubuntu-drivers devices

# 2. 권장 버전 자동 설치
sudo ubuntu-drivers install

# 3. 재부팅 (필수)
sudo reboot
```

### 2-3. ⚠️ Secure Boot와 MOK — 가장 많이 막히는 지점

Day 1에서 Secure Boot를 껐다면 넘어가도 됩니다. 켜둔 채로 설치했다면, 재부팅 시 **파란 화면(MOK Management)** 이 뜹니다. 여기서 그냥 Enter로 넘기면 드라이버가 로드되지 않아 `nvidia-smi`가 실패합니다.

- `Enroll MOK` → `Continue` → `Yes` → 설치 중 입력했던 비밀번호 입력 → `Reboot`

이 화면은 딱 한 번, 짧게 뜨고 지나갑니다. 놓쳤다면 `sudo ubuntu-drivers install`을 다시 실행하면 됩니다.

### 2-4. 검증

```bash
nvidia-smi
```

GPU 이름, 드라이버 버전, 우측 상단의 **CUDA Version**(이 드라이버가 지원하는 최대 CUDA 버전)이 표 형태로 나오면 성공입니다.

### ✅ 확인 지점 2

- [ ] `nvidia-smi` 출력이 정상적으로 나온다
- [ ] 출력에서 **드라이버 버전**과 **CUDA Version**이 각각 무엇을 의미하는지 설명할 수 있다
- [ ] 설치 중 겪은 문제를 메모해 둔다

---

## 3. CUDA 툴킷 설치

### 3-1. 설치

NVIDIA 공식 저장소를 사용합니다. **버전 번호는 반드시 공식 페이지에서 최신 명령을 확인하세요** (아래는 형태 예시입니다).

<https://developer.nvidia.com/cuda-downloads> → Linux → x86_64 → Ubuntu → 24.04 → deb (network)

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update

# ⚠️ 'cuda' 가 아니라 'cuda-toolkit-XX-X' 를 설치할 것
sudo apt install -y cuda-toolkit-12-8
```

> **왜 `cuda`가 아니라 `cuda-toolkit-*`인가**: `cuda` 메타패키지는 드라이버까지 함께 설치하려 들어서, 2에서 이미 설치한 드라이버와 충돌해 화면이 안 켜지는 사고가 자주 납니다. 툴킷만 콕 집어 설치하세요.

### 3-2. 환경 변수 등록

설치만 하면 `nvcc` 명령을 찾지 못합니다. 경로를 셸에 알려줘야 합니다.

```bash
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc

nvcc --version
```

> **생각해볼 것**: `nvidia-smi`가 보여주는 CUDA 버전과 `nvcc --version`이 보여주는 버전이 다를 수 있습니다. 왜 그럴까요? (힌트: 하나는 드라이버가 **지원 가능한 최대치**, 하나는 실제 설치된 **툴킷 버전**입니다. 이 차이를 문서에 정리하세요.)

### ✅ 확인 지점 3

- [ ] `nvcc --version`이 정상 출력된다
- [ ] `nvidia-smi`와 `nvcc --version`의 CUDA 버전이 왜 다를 수 있는지 문서에 정리했다

---

## 4. Python 환경과 VS Code

### 4-1. Miniconda 설치

```bash
cd ~
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
# 라이선스 동의 → 경로 기본값 → conda init: yes
exec $SHELL
```

```bash
conda create -n cv python=3.11 -y
conda activate cv
```

> **철칙 1: base 환경에는 아무것도 설치하지 않습니다.**
> **철칙 2: 프로젝트 하나에 환경 하나.** 나중에 두 프로젝트가 서로 다른 버전의 라이브러리를 요구할 때, 환경을 분리해두지 않았다면 둘 다 망가집니다. 이건 언젠가 반드시 겪습니다.

### 4-2. PyTorch 설치

<https://pytorch.org/get-started/locally/> 에서 내 환경(Linux / Pip / Python / CUDA 버전)에 맞는 명령을 **복사해서** 실행합니다. 여기에 명령을 적어두지 않는 이유는 버전에 따라 계속 바뀌기 때문입니다. **공식 페이지에서 확인하는 습관 자체가 배울 내용입니다.**

선택할 CUDA 버전은 `nvidia-smi`가 보여준 값보다 **작거나 같아야** 합니다.

### 4-3. 검증

`~/workspace/check_env.py`:

```python
import torch

print("torch version :", torch.__version__)
print("built with cuda:", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu name      :", torch.cuda.get_device_name(0))
    x = torch.randn(4096, 4096, device="cuda")
    print("matmul ok     :", (x @ x).shape)
else:
    print("GPU를 사용할 수 없습니다. 멘토에게 이 출력 전체를 보여주세요.")
```

`cuda available: False`가 나오면 **넘어가지 말고** 여기서 해결합니다. 이 상태로 진행하면 이후 모든 실습이 CPU로 돌아 수십 배 느려집니다.

### 4-4. VS Code 설치

```bash
sudo snap install code --classic
```

또는 <https://code.visualstudio.com> 에서 `.deb` 파일을 받아 설치합니다.

### 4-5. 필수 확장 프로그램

`Ctrl+Shift+X`로 확장 탭을 열고 설치합니다.

| 확장 | 용도 |
|---|---|
| **Python** (Microsoft) | 필수. 실행·디버깅·인터프리터 선택 |
| **Pylance** | 자동완성, 타입 힌트 |
| **Jupyter** | `.ipynb` 노트북을 VS Code 안에서 실행 |
| **GitLens** | 각 줄을 누가 언제 왜 바꿨는지 표시 |
| **Ruff** | 코드 스타일 자동 정리 |
| **Markdown All in One** | 마크다운 미리보기·목차 자동 생성 (문서 작성에 필수) |
| **Error Lens** | 에러를 코드 옆에 바로 표시 |

### 4-6. 인터프리터 선택 — 여기서 90%가 헤맵니다

`Ctrl+Shift+P` → `Python: Select Interpreter` → **`cv` 환경**을 선택합니다.

`ModuleNotFoundError: No module named 'torch'`가 뜨는 원인의 대부분은 코드가 잘못된 게 아니라 **VS Code가 다른 파이썬을 보고 있는 것**입니다. 좌측 하단 상태바에 현재 선택된 환경이 표시되니 항상 확인하세요.

### 4-7. print 대신 디버거 쓰기 (이 항목이 실은 가장 중요합니다)

`check_env.py`를 열고, 줄 번호 왼쪽을 클릭해 **빨간 점(중단점)** 을 찍은 뒤 `F5`로 실행해보세요.

- `F10` 한 줄 실행 / `F11` 함수 안으로 들어가기 / `F5` 계속
- 좌측 **VARIABLES** 패널에서 그 시점의 모든 변수 값을 볼 수 있습니다
- 하단 **DEBUG CONSOLE**에서 `x.shape`, `x.dtype`처럼 직접 쳐볼 수 있습니다

딥러닝 코드는 텐서의 shape과 dtype이 안 맞아서 터지는 경우가 대부분인데, `print`를 넣었다 지웠다 하는 것보다 중단점을 찍고 shape을 직접 들여다보는 쪽이 압도적으로 빠릅니다. **이 습관 하나가 대학원 첫 학기 속도를 가릅니다.**

### ✅ 확인 지점 4

- [ ] `check_env.py`가 VS Code 안에서 실행되고 GPU 이름이 출력된다
- [ ] 중단점을 찍고 디버거로 변수 값을 확인해봤다
- [ ] `conda env export > environment.yml`로 환경을 파일로 저장할 수 있다

---

## 5. Git과 GitHub

### 5-1. 왜 배우는가

git은 백업 도구가 아니라 **실험 기록 장치**입니다. 대학원에 들어오면 "2주 전 그 설정에서 성능이 얼마였지?"라는 질문을 계속 받게 되는데, 커밋이 없으면 답할 수 없습니다.

### 5-2. 최소 개념 6개

| 용어 | 뜻 |
|---|---|
| repository | 프로젝트 폴더 + 변경 이력 전체 |
| commit | 특정 시점의 스냅샷 (메시지와 함께 저장) |
| branch | 독립적인 작업 줄기. `main`은 항상 정상 동작 상태 유지 |
| remote | GitHub에 있는 사본 |
| push / pull | 내 것을 올리기 / 남의 것을 받아오기 |
| pull request | "내 브랜치를 main에 합쳐 주세요"라는 리뷰 요청 |

### 5-3. GitHub 계정과 SSH 키

계정 이름은 나중에 이력서에 쓸 수 있는 것으로 정하세요.

```bash
git config --global user.name  "[이름]"
git config --global user.email "[GitHub에 등록한 이메일]"
git config --global init.defaultBranch main

# SSH 키 생성
ssh-keygen -t ed25519 -C "[이메일]"
cat ~/.ssh/id_ed25519.pub
```

출력된 공개키 전체를 복사 → GitHub → Settings → SSH and GPG keys → New SSH key에 붙여넣기.

```bash
ssh -T git@github.com   # "Hi [아이디]! You've successfully authenticated" 가 나오면 성공
```

> GitHub는 비밀번호 방식 인증을 지원하지 않습니다. SSH 키 또는 Personal Access Token을 써야 합니다.

### 5-4. 내 저장소 만들기

GitHub에서 `cv-onboarding` (또는 `[이름]-cv-study`) 저장소를 **Public**으로 생성합니다. 공개로 만드는 이유는, 이게 나중에 대학원 지원이나 취업 때 보여줄 수 있는 첫 번째 결과물이기 때문입니다.

```bash
cd ~/workspace
git clone git@github.com:[내아이디]/cv-onboarding.git
cd cv-onboarding
```

### 5-5. 저장소 구조 (이대로 만드세요)

```
cv-onboarding/
├── README.md                  # 저장소 소개 + 목차 (제일 중요)
├── .gitignore
├── environment.yml            # conda 환경 기록
├── docs/
│   ├── 01-ubuntu-install.md   # 우분투 설치 기록
│   ├── 02-nvidia-cuda.md      # 드라이버·CUDA 설치 기록
│   ├── 03-vscode-setup.md     # VS Code 설정 기록
│   └── 04-yolo-demo.md        # YOLO 실습 기록
├── images/                    # 문서에 넣을 캡처 이미지
└── src/
    ├── check_env.py
    └── yolo/
        ├── predict_image.py
        ├── predict_video.py
        └── webcam_demo.py
```

### 5-6. 기본 작업 흐름

```bash
git checkout -b docs/ubuntu-install    # 브랜치 생성 + 이동
# ... 작업 ...
git status                             # 무엇이 바뀌었는지 항상 먼저 확인
git add docs/01-ubuntu-install.md      # 'git add .' 는 되도록 쓰지 않기
git commit -m "docs: 우분투 24.04 설치 과정 정리"
git push -u origin docs/ubuntu-install
```

### 5-7. 규칙

1. **`main`에 직접 push 금지.** 반드시 브랜치 → PR → 리뷰.
2. **브랜치 이름**: `docs/내용`, `feat/내용`, `fix/내용`
3. **커밋 메시지**: `docs:` `feat:` `fix:` 중 하나로 시작하는 한 줄 요약. "수정", "ㅇㅇ", "asdf" 금지.
4. **커밋은 작게, 자주.** 이틀치 작업을 하나로 몰아 커밋하지 않습니다.

### 5-8. 절대 커밋하면 안 되는 것

데이터셋, 모델 가중치(`.pt`, `.pth`), 로그, 캐시, 그리고 **비밀번호나 API 키**. 한 번 올라가면 이력에서 지우기가 매우 번거롭고, 공개 저장소에 키가 올라가면 몇 분 안에 자동으로 수집됩니다.

`.gitignore`:

```gitignore
# python
__pycache__/
*.py[cod]
.ipynb_checkpoints/
.venv/

# data & weights
data/
datasets/
*.pt
*.pth
*.onnx
*.mp4
*.zip

# results
runs/
outputs/
*.log

# env & editor
.env
.vscode/
.DS_Store
```

> 단, 문서에 넣을 **캡처 이미지는 커밋합니다** (`images/` 폴더). 용량이 큰 원본 영상만 제외하는 것입니다.

### ✅ 확인 지점 5

- [ ] `ssh -T git@github.com` 인증 성공
- [ ] 위 구조대로 저장소를 만들고 README.md를 작성해 첫 PR을 올렸다
- [ ] `.gitignore`의 각 줄이 왜 필요한지 설명할 수 있다

---

## 6. YOLO 데모

여기서부터가 재미있는 부분입니다. **원리는 아직 몰라도 됩니다.**

### 6-1. 설치

```bash
conda activate cv
pip install ultralytics
```

### 6-2. 첫 추론

`src/yolo/predict_image.py`:

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")               # 처음 실행 시 가중치 자동 다운로드
results = model("test.jpg", save=True)   # 결과가 runs/detect/predict/ 에 저장됨

for box in results[0].boxes:
    cls  = model.names[int(box.cls)]
    conf = float(box.conf)
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    print(f"{cls:12s} conf={conf:.2f}  box=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")
```

> 모델 이름 뒤의 `n`은 nano(가장 작고 빠름)이고 `s`, `m`, `l`, `x` 순으로 커집니다. `yolo26n.pt`가 받아지지 않으면 `yolo11n.pt`로 대체해도 실습에는 지장이 없습니다.

### 6-3. 웹캠 실시간 데모

**내 PC이므로 화면 출력이 됩니다.** 서버였다면 불가능한 부분입니다.

`src/yolo/webcam_demo.py`:

```python
import cv2
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
cap = cv2.VideoCapture(0)          # 웹캠이 여러 개면 1, 2로 바꿔보기

while True:
    ok, frame = cap.read()
    if not ok:
        break

    results = model(frame, conf=0.25, verbose=False)
    annotated = results[0].plot()   # 박스가 그려진 이미지 반환

    cv2.imshow("YOLO webcam (press q to quit)", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
```

자기 얼굴과 주변 물체가 실시간으로 박스에 잡히는 것을 보는 순간이 이 2주의 보상입니다. 캡처해서 문서에 넣으세요.

### 6-4. 영상 파일 + FPS 측정

`src/yolo/predict_video.py`:

```python
import time
from ultralytics import YOLO

model = YOLO("yolo26n.pt")

t0, n = time.time(), 0
for result in model.predict(source="myvideo.mp4", stream=True, conf=0.25, verbose=False):
    n += 1
    persons = [b for b in result.boxes if model.names[int(b.cls)] == "person"]
    print(f"frame {n:4d}: person {len(persons)}명")

print(f"평균 {n / (time.time() - t0):.1f} FPS")
```

`stream=True`가 핵심입니다. 이걸 빼면 모든 프레임 결과를 메모리에 쌓아 긴 영상에서 메모리가 터집니다.

### 6-5. 실험 과제 — 이게 진짜 과제입니다

돌리는 것으로 끝내지 말고, 아래 질문에 **직접 실험해서 숫자로** 답하세요. 검색해서 답을 적으면 의미가 없습니다.

| # | 실험 | 기록할 것 |
|---|---|---|
| 1 | `conf`를 0.1 / 0.25 / 0.5 / 0.8로 변경 | 검출 박스 개수, 늘어난 오류와 줄어든 오류의 종류 |
| 2 | `yolo26n` vs `yolo26s` vs `yolo26m` | 같은 영상에서 FPS와 검출 개수 |
| 3 | `imgsz=320` / `640` / `1280` | 작은 객체 검출 수와 FPS |
| 4 | `device="cuda"` vs `device="cpu"` | FPS 차이가 몇 배인지 |
| 5 | 직접 촬영한 영상 | **틀린 사례 3장**을 캡처하고 왜 틀렸을지 가설 세우기 |

5번이 가장 중요합니다. 모델이 잘 되는 경우를 보는 것보다 **깨지는 경우를 관찰하는 것**이 연구의 출발점입니다. 사람이 겹쳐 있을 때, 아주 작을 때, 역광일 때, 잘렸을 때 — 어떤 조건에서 실패하는지 직접 찾아보세요.

### ✅ 확인 지점 6

- [ ] 웹캠 실시간 데모가 동작하고 캡처를 남겼다
- [ ] 실험 1~4 결과를 표로 정리했다
- [ ] 실패 사례 3장과 가설을 정리했다
- [ ] 코드가 PR로 올라갔다 (`runs/` 폴더가 커밋되지 않았는지 확인!)

---

## 7. 문서 정리와 발표

이 2주의 **최종 산출물은 코드가 아니라 문서**입니다. 아래 기준으로 `docs/` 아래 네 개 문서를 완성하세요.

### 7-1. 좋은 기록 문서의 기준

- **다른 사람이 이 문서만 보고 똑같이 재현할 수 있는가?** 이게 유일한 기준입니다.
- 성공한 명령만 나열하지 말고 **실패한 것과 그 해결 과정**을 남기세요. 성공 로그는 검색하면 나오지만, 실패 기록은 여러분만 갖고 있습니다.
- 에러 메시지는 요약하지 말고 **그대로 붙여넣습니다.** 나중에 같은 에러를 검색할 사람이 찾을 수 있어야 합니다.
- 버전을 반드시 적습니다 (우분투, 드라이버, CUDA, PyTorch, GPU 모델명).

### 7-2. 문서 템플릿

각 문서를 이 틀로 쓰세요.

```markdown
# [제목: 예) NVIDIA 드라이버 및 CUDA 설치]

## 환경
- GPU: RTX 4060 Laptop
- OS: Ubuntu 24.04 LTS
- 드라이버: 570.xx / CUDA Toolkit: 12.8
- 작성일: 2026-XX-XX

## 목표
이 문서에서 무엇을 하려 했는지 두 줄로.

## 진행 과정
1. 실행한 명령과 그 결과를 순서대로.
   ```bash
   ubuntu-drivers devices
   ```
2. 중간 화면은 캡처해서 `images/` 에 넣고 삽입.

## 막혔던 부분
### 문제 1: nvidia-smi 가 실행되지 않음
- **증상**: (에러 메시지 원문 그대로)
- **원인**: Secure Boot가 켜져 있어 서명되지 않은 커널 모듈이 로드되지 않음
- **해결**: BIOS에서 Secure Boot 비활성화 후 드라이버 재설치
- **참고한 링크**: ...

## 검증
```bash
nvcc --version
```
(출력 결과 붙여넣기)

## 배운 것 / 다음에 할 것
- 드라이버와 CUDA 툴킷은 별개라는 것을 알게 됨
- nvidia-smi의 CUDA 버전은 "지원 가능한 최대치"라는 점

### 7-3. README.md

저장소 첫 화면입니다. 여기에 각 문서로 가는 링크를 목차 형태로 정리하세요.

```markdown
# CV 온보딩 기록 — [이름]

[학교/학과] 컴퓨터비전 연구실 학부연구생 온보딩 과정 기록입니다.

## 환경
- Ubuntu 24.04 LTS / RTX xxxx / CUDA 12.x / PyTorch 2.x

## 목차
1. [우분투 설치](docs/01-ubuntu-install.md)
2. [NVIDIA 드라이버 · CUDA 설치](docs/02-nvidia-cuda.md)
3. [VS Code 개발 환경 설정](docs/03-vscode-setup.md)
4. [YOLO 데모 및 실험](docs/04-yolo-demo.md)

## 실행 방법
```bash
conda env create -f environment.yml
conda activate cv
python src/yolo/webcam_demo.py
```

### 7-4. 마크다운 문법 최소 지식

| 문법 | 결과 |
|---|---|
| `# 제목` `## 소제목` | 제목 단계 |
| `**굵게**` `` `코드` `` | **굵게**, `코드` |
| ` ```bash ... ``` ` | 코드 블록 (언어명을 꼭 적기) |
| `- 항목` / `1. 항목` | 목록 |
| `![설명](../images/a.png)` | 이미지 (경로는 상대 경로) |
| `[텍스트](https://...)` | 링크 |
| `> 인용` | 인용 블록 |

VS Code에서 `Ctrl+Shift+V`를 누르면 미리보기가 뜹니다. 커밋 전에 반드시 미리보기로 확인하세요 — **특히 이미지 경로가 깨지지 않았는지.**

### 7-5. 최종 제출물

1. **GitHub 저장소 링크** — 문서 4편 + 코드 + README
2. **PR 최소 4건**이 merge된 이력
3. **랩 세미나 5분 발표** — 슬라이드 3장이면 충분합니다
   - 1장: 무엇을 구축했는가 (환경 구성도)
   - 2장: 실험 결과 표
   - 3장: 가장 오래 막혔던 문제 하나와 해결 과정

### 7-6. 발표에서 받게 될 질문 (미리 생각해 올 것)

- 드라이버와 CUDA 툴킷의 차이는? PyTorch만 쓸 거면 툴킷이 꼭 필요한가?
- confidence threshold를 낮추면 왜 박스가 늘어나는가? 그때 무엇이 나빠지는가?
- nano 모델이 빠른 대신 무엇을 잃는가?
- 검출이 실패한 3장의 공통점은 무엇인가?

---

## 자주 막히는 곳 (FAQ)

| 증상 | 원인과 해결 |
|---|---|
| 설치 후 화면이 안 켜지거나 로그인 루프 | 드라이버 충돌. `Ctrl+Alt+F3`으로 콘솔 진입 → `sudo apt purge '^nvidia-.*'` → 재부팅 → 다시 설치 |
| `nvidia-smi` 명령 없음 / 통신 실패 | 드라이버 미설치 또는 MOK 미등록. Secure Boot 확인 후 재설치 |
| `nvcc: command not found` | PATH 미등록. Day 3-2의 `.bashrc` 설정 확인 |
| `torch.cuda.is_available()` → False | ① CPU 버전 torch를 설치했음 ② 드라이버 CUDA 버전보다 높은 torch 선택. `torch.version.cuda` 출력으로 구분 |
| `ModuleNotFoundError` | `conda activate cv` 안 함, 또는 VS Code 인터프리터가 다른 환경. 좌측 하단 확인 |
| `CUDA out of memory` | 배치·이미지 크기 축소. 노트북 GPU는 메모리가 작습니다 |
| 웹캠이 안 열림 | `ls /dev/video*`로 장치 확인. `VideoCapture(0)` 대신 1, 2 시도 |
| 듀얼 부팅에서 윈도우가 안 보임 | `sudo update-grub` 실행 후 재부팅 |
| GitHub push 시 인증 실패 | 비밀번호 인증 불가. SSH 키 등록 확인 (`ssh -T git@github.com`) |
| 저장소 용량이 갑자기 수백 MB | 가중치·영상을 커밋함. 멘토에게 즉시 알릴 것 (혼자 고치려다 이력이 꼬입니다) |

---

## 참고 자료

**이번 2주**
- Ubuntu 설치 공식 안내 — <https://ubuntu.com/tutorials/install-ubuntu-desktop>
- PyTorch 설치 — <https://pytorch.org/get-started/locally/>
- Ultralytics 문서 — <https://docs.ultralytics.com/>
- Pro Git 한국어판 (무료) — <https://git-scm.com/book/ko/v2> (1~3장만)
- VS Code Python 튜토리얼 — <https://code.visualstudio.com/docs/python/python-tutorial>

**3주차부터**
- Andrew Ng, Deep Learning Specialization — Course 1, 2, 4
- Andrej Karpathy, *Neural Networks: Zero to Hero* (YouTube)
- Szeliski, *Computer Vision: Algorithms and Applications* (저자 홈페이지 PDF 무료 공개) — 2장, 6장

