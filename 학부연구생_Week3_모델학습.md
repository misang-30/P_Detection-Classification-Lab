# 학부연구생 TODO — Week 3: 모델을 직접 학습시키기

> **1주 뒤에 이렇게 되어 있어야 합니다.**
> CIFAR-10으로 CNN을 **직접 짜서** 학습시키고, 과적합이 일어나는 순간을 학습 곡선에서 **직접 눈으로 확인**한다. 그리고 "왜 이 epoch에서 멈췄는가"를 곡선을 가리키며 설명할 수 있다. 20개 이상의 실험이 기록으로 남아 있고, 각 실험에 **내 해석 한 줄**이 붙어 있다.

---

## 이 과정의 목적

지난 2주는 **모델을 쓰는 사람**의 경험이었습니다. YOLO는 누가 이미 학습시켜 놓은 것이었죠. 이번 주는 **모델을 만드는 사람**의 첫 경험입니다.

그런데 진짜 목표는 CNN을 짜는 게 아닙니다. 이번 주의 목표는 이 한 문장입니다.

> **학습 곡선을 보고 "다음에 무엇을 할지" 결정할 수 있게 되는 것.**

대학원에 들어오면 여러분이 하루에 가장 많이 하는 일이 이겁니다. 실험을 돌려놓고, 곡선을 보고, 다음 실험을 정하는 것. 이 판단이 느리면 하루에 실험 2번, 빠르면 하루에 실험 20번입니다. 1년이면 따라잡을 수 없는 차이가 됩니다.

강의(Andrew Ng Course 2)에서 train/dev/test와 bias-variance를 들었을 겁니다. **들어서 아는 것과 내 GPU에서 그 곡선을 만들어 본 것은 완전히 다릅니다.** 이번 주는 그 강의 내용을 손으로 재현하는 주간이라고 생각하세요. 아직 Course 2를 안 봤다면 1~2주차만이라도 먼저 보고 시작하시길 권합니다.

### 이번 주의 철칙

1. **데이터를 보기 전에 학습을 돌리지 않는다.**
2. **한 번에 하나만 바꾼다.**
3. **test set은 마지막 날 딱 한 번 연다.**
4. **실험 하나가 10분을 넘지 않게 설계한다.** (반복 속도가 곧 학습 속도입니다)

---

## 저장소 준비

지난번 `cv-onboarding` 저장소를 그대로 이어서 씁니다.

```
cv-onboarding/
├── docs/
│   ├── 01-ubuntu-install.md
│   ├── ...
│   ├── 05-training-basics.md     # 이번 주 문서 1: 학습 파이프라인 구축 기록
│   └── 06-experiments.md         # 이번 주 문서 2: 실험 노트 (핵심 산출물)
└── src/
    └── train/
        ├── data.py               # Dataset / DataLoader / split
        ├── model.py              # 직접 구현한 CNN
        ├── train.py              # 학습 루프
        ├── plot_curves.py        # CSV → 곡선 그리기 (Day 1~2용)
        └── configs/
            └── baseline.yaml
```

`.gitignore`에 아래를 추가하세요. CIFAR-10 원본과 체크포인트가 올라가면 저장소가 수백 MB가 됩니다.

```gitignore
data/
checkpoints/
*.ckpt
wandb/
```

---

## 1. 데이터 (Day 1)

### 1-1. CIFAR-10 불러오기

```bash
conda activate cv
pip install matplotlib pyyaml
```

`torchvision.datasets.CIFAR10`을 쓰면 자동으로 다운로드됩니다 (약 170MB).

```python
from torchvision import datasets, transforms

train_full = datasets.CIFAR10(root="./data", train=True,  download=True)
test_set   = datasets.CIFAR10(root="./data", train=False, download=True)
print(len(train_full), len(test_set))   # 50000 10000
```

### 1-2. 먼저 눈으로 보세요 (건너뛰지 마세요)

**학습 코드를 짜기 전에** 이미지 격자를 그려서 저장하세요.

- 클래스별로 5장씩, 총 50장을 5×10 격자로 그려 `images/cifar10_samples.png`로 저장
- 각 이미지 위에 클래스 이름을 표시
- 클래스별 개수를 세서 균형이 맞는지 확인

이걸 시키는 이유가 있습니다. 딥러닝에서 가장 흔한 사고는 모델이 잘못된 게 아니라 **데이터와 라벨이 어긋나 있는데 아무도 안 본 것**입니다. 라벨이 밀려 있거나, 채널 순서가 뒤집혀 있거나(RGB vs BGR), 정규화를 두 번 했거나. 이런 건 곡선을 아무리 들여다봐도 안 보이고, 이미지를 한 번 그려보면 3초 만에 보입니다.

> **32×32가 이렇게 작았나?** 하는 놀라움을 느끼는 것도 중요합니다. 여러분이 이 이미지를 보고 개인지 고양이인지 헷갈린다면, 모델이 100%를 못 맞히는 것도 당연한 겁니다. **사람의 성능이 대략 어느 정도인지 감을 잡는 것**은 나중에 "우리 모델 93%면 좋은 건가?"를 판단하는 기준이 됩니다.

### 1-3. Split — 이번 주 내내 지킬 규칙

| 이름 | 크기 | 용도 | 접근 규칙 |
|---|---|---|---|
| **train** | 45,000 | 파라미터를 학습 | 자유롭게 |
| **val** | 5,000 | 하이퍼파라미터 선택, 언제 멈출지 결정 | 매 epoch 확인 |
| **test** | 10,000 | 최종 성능 보고 | **Day 5에 딱 한 번** |

`train_full` 50,000장을 45,000 / 5,000으로 나눕니다. `torch.utils.data.random_split`에 **generator에 seed를 넣어서** 매번 같은 split이 나오게 하세요. split이 실험마다 달라지면 실험끼리 비교가 불가능해집니다.

> **왜 val과 test를 굳이 나누는가?** 지금은 "그냥 그렇게 하라니까" 정도로 넘어가도 됩니다. Day 5에 직접 당해보면 이해하게 됩니다.

**test set 봉인 서약**: `docs/06-experiments.md` 맨 위에 이렇게 적고 시작하세요.

```markdown
> test set은 2026-XX-XX (Day 5)에 최초 1회만 열었습니다.
> 그 이전의 모든 판단은 val set만으로 내렸습니다.
```

Day 5 전에 test를 열어보고 싶어질 겁니다. 참으세요. 그 참는 경험 자체가 이번 주 과제입니다.

### 1-4. 정규화

```python
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD  = (0.2470, 0.2435, 0.2616)
```

- 이 값은 **train set에서만** 계산된 통계입니다. (직접 계산해서 위 값과 비슷하게 나오는지 확인해보세요 — 좋은 연습입니다)
- **val/test 통계를 섞어서 계산하면 그것도 데이터 누수입니다.** 미묘해서 실무에서도 자주 나는 실수입니다.
- 지금은 augmentation을 **끕니다**. `ToTensor()` + `Normalize()`만. augmentation은 Day 4에 통제 실험으로 켤 겁니다.

### 1-5. DataLoader

```python
DataLoader(train_set, batch_size=128, shuffle=True,
           num_workers=4, pin_memory=True, drop_last=False)
```

- **train은 `shuffle=True`, val/test는 `shuffle=False`.** val을 섞을 이유가 없습니다.
- `num_workers`는 CPU 코어 수에 맞춰 4~8. 0이면 데이터 로딩이 병목이 되어 GPU가 놀게 됩니다.
- 배치 하나를 꺼내서 `x.shape`, `x.dtype`, `x.min()`, `x.max()`, `y[:10]`을 출력해보세요. 정규화 후라면 min/max가 대략 -2~+2 범위여야 합니다. 0~1이 나온다면 정규화가 안 걸린 겁니다.

### ✅ 확인 지점 1

- [ ] `images/cifar10_samples.png`에 클래스명이 붙은 이미지 격자가 저장되었다
- [ ] train 45,000 / val 5,000 / test 10,000으로 나뉘었고, seed 고정으로 **매번 같은 split**이 나온다
- [ ] 배치 하나의 shape·dtype·값 범위를 문서에 적었다
- [ ] test set을 이번 주에 언제 열 것인지 문서에 명시했다

---

## 2. 모델 직접 구현 (Day 2 오전)

### 2-1. 왜 `torchvision.models.resnet18()`을 안 쓰는가

한 줄이면 될 걸 왜 직접 짜느냐고 생각할 수 있습니다. 두 가지 이유입니다.

1. **기성품을 쓰면 `nn.Module`이 통째로 블랙박스로 남습니다.** 나중에 논문 코드를 열면 첫 화면이 모델 정의인데, 거기서 막히면 아무것도 못 합니다.
2. **직접 짠 모델은 크기를 마음대로 조절할 수 있습니다.** 이번 주에 과적합을 인위적으로 만들어야 하는데, 채널 수 하나만 바꿔서 모델 용량을 조절할 수 있어야 합니다. ResNet18로는 이게 안 됩니다.

Day 5에 pretrained ResNet18과 비교할 기회가 있으니, 기성품을 안 써보고 넘어가는 건 아닙니다.

### 2-2. 스펙 (코드는 주지 않습니다)

`src/train/model.py`에 `SmallCNN(nn.Module)`을 만드세요.

| 단계 | 구성 | 입력 → 출력 |
|---|---|---|
| Block 1 | `Conv3x3(pad=1) → BN → ReLU → Conv3x3(pad=1) → BN → ReLU → MaxPool2x2` | `3×32×32` → `C×16×16` |
| Block 2 | 위와 동일 구조 | `C×16×16` → `2C×8×8` |
| Block 3 | 위와 동일 구조 | `2C×8×8` → `4C×4×4` |
| Head | `AdaptiveAvgPool2d(1) → Flatten → Linear(4C, 10)` | `4C×4×4` → `10` |

- 기본값 `C=32`. `width` 인자로 받아서 16, 32, 64로 바꿀 수 있게 만드세요 (Day 4에 씁니다).
- `dropout_p` 인자도 미리 받아두세요. 기본 0.0, Head 직전에 적용 (Day 4에 씁니다).
- 각 블록은 반복 구조이므로 헬퍼 함수나 `nn.Sequential`로 묶으면 훨씬 짧아집니다.

### 2-3. 만들고 나서 반드시 확인할 것

```python
model = SmallCNN(width=32)
x = torch.randn(2, 3, 32, 32)
print(model(x).shape)                                              # (2, 10) 이어야 함
print(sum(p.numel() for p in model.parameters() if p.requires_grad))
```

- 출력이 `(2, 10)`이 아니면 다음으로 넘어가지 마세요.
- 학습 가능한 파라미터 수를 **문서에 기록**하세요. `width=32`면 대략 30만 개 근처가 나옵니다. width를 16/32/64로 바꿨을 때 파라미터 수가 각각 몇 배가 되는지도 적어보세요. (선형이 아닙니다 — 왜 그럴까요?)
- **마지막 Linear 뒤에 softmax를 붙이지 마세요.** `nn.CrossEntropyLoss`가 내부에서 log-softmax를 이미 적용합니다. 두 번 적용하면 학습이 아주 느려지거나 아예 안 됩니다. **매년 반드시 한 명은 여기서 하루를 씁니다.**

### 2-4. shape이 안 맞을 때 — print 대신 디버거

지난주에 배운 중단점을 여기서 씁니다. `forward` 안에 중단점을 찍고 `F10`으로 한 줄씩 넘기면서 DEBUG CONSOLE에 `x.shape`를 쳐보세요. 어느 레이어에서 크기가 예상과 달라졌는지 즉시 보입니다. `print`를 넣었다 지웠다 하는 것보다 5배는 빠릅니다.

### ✅ 확인 지점 2

- [ ] `SmallCNN(width=32)(torch.randn(2,3,32,32)).shape == (2, 10)`
- [ ] width 16/32/64의 파라미터 수를 표로 정리했다
- [ ] 각 블록을 지날 때 텐서 크기가 어떻게 변하는지 문서에 적었다

---

## 3. 학습 루프 직접 구현 (Day 2 오후)

**사실 이번 주에서 가장 중요한 코드는 모델이 아니라 이겁니다.** 그리고 여러분은 여기서 반드시 버그를 냅니다. 그게 정상이고, 그 버그 목록이 오늘의 진짜 수확입니다.

### 3-1. 뼈대 (채워 넣으세요)

`src/train/train.py`

```python
for epoch in range(1, epochs + 1):
    # ---------- train ----------
    # 1) 모델을 학습 모드로
    # 2) for x, y in train_loader:
    #      a) 데이터를 device로 옮기기
    #      b) 순전파 → 예측
    #      c) loss 계산
    #      d) 이전 기울기 초기화
    #      e) 역전파
    #      f) 파라미터 갱신
    #      g) loss와 정확도를 "스칼라로" 누적
    # 3) epoch 평균 train_loss, train_acc 계산

    # ---------- validate ----------
    # 4) 모델을 평가 모드로
    # 5) 기울기 계산을 끈 상태로 val_loader 전체 순회
    # 6) val_loss, val_acc 계산

    # ---------- 기록 ----------
    # 7) epoch, lr, train_loss, train_acc, val_loss, val_acc 를 CSV 한 줄로 append
    # 8) 콘솔에도 한 줄 출력
```

기본 설정 (baseline):

| 항목 | 값 |
|---|---|
| optimizer | SGD (lr=0.05, momentum=0.9, weight_decay=0) |
| loss | CrossEntropyLoss |
| batch size | 128 |
| epochs | 30 |
| augmentation | 없음 |
| scheduler | 없음 (Day 4에 실험) |

> RTX 4060 기준으로 1 epoch에 10~20초, 30 epoch에 5~10분이면 끝나야 정상입니다. 훨씬 오래 걸린다면 GPU를 안 쓰고 있거나 `num_workers=0`입니다. **먼저 이걸 해결하고 진행하세요.** 실험 하나에 1시간이 걸리면 이번 주 과제는 불가능합니다.

### 3-2. 함정 체크리스트 — 안 되면 여기부터 보세요

**정답 코드를 찾아보지 말고 이 표를 먼저 보세요.** 대부분 이 안에 있습니다.

| 증상 | 흔한 원인 |
|---|---|
| loss가 줄었다 늘었다 요동친다 | `optimizer.zero_grad()` 누락 → 기울기가 계속 누적됨 |
| val 성능이 train보다 이상하게 나쁘다/불안정하다 | `model.eval()` 누락 → BatchNorm이 val 배치 통계를 쓰고 있음 |
| 몇 epoch 뒤 `CUDA out of memory` | val 루프에 `torch.no_grad()` 누락 |
| epoch이 지날수록 메모리가 계속 는다 | `total_loss += loss` — `.item()` 없이 텐서를 누적해 그래프가 쌓임 |
| 정확도가 10%에서 꿈쩍도 안 한다 | ① lr이 너무 큼/작음 ② 모델 끝에 softmax를 넣음 ③ 라벨과 입력이 어긋남 |
| loss가 몇 step 만에 `nan` | lr 과다. 1/10로 줄여보기 |
| epoch마다 val 정확도가 크게 튄다 | lr이 크거나, val이 너무 작거나, 아직 수렴 전 |
| 두 번 돌렸는데 결과가 다르다 | seed 미고정 (정상입니다 — Day 5에서 다룹니다) |
| train 정확도가 val보다 **낮다** | 정상일 수 있음. dropout/augmentation은 train에만 적용됨 |

> 막혔을 때 **에러 메시지 원문과 해결 과정을 `docs/05-training-basics.md`에 그대로** 남기세요. 지난 2주와 같은 규칙입니다. 성공한 코드는 어디서든 구할 수 있지만, 여러분이 낸 버그의 기록은 여러분만 갖고 있습니다.

### 3-3. 곡선을 손으로 그려보기

`src/train/plot_curves.py`를 만들어 CSV를 읽고 matplotlib으로 그립니다.

- **그림 1개에 2개 곡선**: train_loss와 val_loss를 같은 축에 (x축은 epoch)
- **그림 하나 더**: train_acc와 val_acc
- 범례, 축 이름, 제목(설정 요약)을 반드시 넣기
- `images/`에 저장하고 문서에 삽입

> **왜 로깅 도구를 안 쓰고 직접 그리게 하는가**: 도구를 먼저 쓰면 곡선이 "자동으로 나오는 예쁜 그림"이 되어버립니다. 한 번은 직접 그려봐야 두 곡선을 겹쳐 그리는 것의 의미, 축의 스케일, 스무딩이 무엇을 감추는지를 알게 됩니다. 내일부터는 도구를 쓸 겁니다.

### 3-4. 첫 곡선을 보고 답할 것

baseline 30 epoch을 돌린 뒤, 곡선을 보고 아래에 답해서 문서에 적으세요.

- train loss와 val loss가 **갈라지기 시작하는 지점**이 몇 epoch쯤인가?
- val accuracy가 가장 높았던 epoch은? 마지막 epoch의 accuracy와 몇 %p 차이인가?
- **마지막 epoch의 모델이 최고의 모델이 아니라면, 우리는 지금까지 무엇을 저장하고 있었던 걸까?**

### ✅ 확인 지점 3

- [ ] baseline 30 epoch이 10분 이내에 완주된다
- [ ] val accuracy가 최소 70% 이상 나온다 (아니라면 함정 체크리스트로)
- [ ] 손으로 그린 loss 곡선·accuracy 곡선이 문서에 들어갔다
- [ ] 내가 겪은 버그를 **최소 2개** 문서에 기록했다

---

## 4. 과적합 제조하기 (Day 3 오전)

### 4-1. 왜 "제조"인가

45,000장으로 30 epoch을 돌리면 train과 val이 조금 벌어지긴 하지만, "음 좀 벌어졌네" 하고 끝납니다. 그래서는 배운 게 없습니다.

**과적합이 교과서 그림처럼 명확하게 나타나는 상황을 일부러 만들어야 합니다.**

### 4-2. 설정

| 항목 | 값 | 이유 |
|---|---|---|
| train 크기 | **500장** (클래스당 50장) | 데이터가 적을수록 과적합이 극적으로 나타남 |
| val 크기 | 5,000 (그대로) | val은 줄이지 않습니다 — 왜일까요? |
| augmentation | 없음 | 정규화 효과 제거 |
| width | 64 | 모델 용량 증가 |
| epochs | 100 | 끝까지 밀어붙임 |

500장이면 1 epoch에 1초도 안 걸립니다. 100 epoch도 2분이면 끝납니다.

### 4-3. 이 곡선을 볼 때까지 다음으로 넘어가지 마세요

- train accuracy가 **100%에 도달**한다
- train loss가 0에 가깝게 떨어진다
- **val loss가 어느 지점에서 바닥을 찍고 다시 올라간다** ← 이게 핵심입니다. 명확한 U자.
- val accuracy는 그보다 훨씬 낮은 곳에서 정체한다

이 그림을 캡처해서 문서에 넣고, 그 아래에 **여러분의 말로** 과적합을 정의해 적으세요. 강의 자막을 옮겨 적지 말고요.

### 4-4. loss와 accuracy가 어긋나는 구간 — 여기가 진짜 배울 곳

곡선을 자세히 보면 이런 구간이 있을 겁니다.

> **val loss는 올라가는데, val accuracy는 아직 조금씩 오르고 있다.**

처음 보면 모순 같습니다. 이걸 설명할 수 있어야 합니다.

- 힌트: CrossEntropy는 **틀린 정도**까지 반영합니다. accuracy는 맞았는지 아닌지만 봅니다.
- 모델이 맞히던 건 계속 맞히면서 **확신만 점점 세지고**, 틀리는 것들은 **더 자신 있게 틀리기** 시작하면 어떻게 될까요?

그리고 여기서 실전 질문이 나옵니다.

> **그럼 나는 val_loss를 기준으로 멈춰야 하는가, val_accuracy를 기준으로 멈춰야 하는가?**

정답은 "최종적으로 보고할 지표를 기준으로"입니다. 논문에 accuracy를 쓸 거면 accuracy로 고르는 게 맞습니다. 다만 accuracy는 loss보다 훨씬 noisy해서 그 판단이 흔들린다는 점도 함께 확인하세요. **두 기준으로 각각 best epoch을 골라 몇 epoch 차이가 나는지 기록해보세요.**

### 4-5. Early stopping과 checkpoint 직접 구현

이제 `train.py`에 아래를 추가합니다. 라이브러리를 쓰지 말고 직접 짜세요. 20줄이면 됩니다.

- 매 epoch 뒤 val 지표가 **역대 최고**면 `checkpoints/best.pt`에 `model.state_dict()`를 저장
- `patience` epoch 동안 갱신이 없으면 학습 중단 (기본 `patience=10`)
- 종료 시 `best_epoch`, `best_val_metric`을 출력하고 CSV/로그에 남기기

> **`torch.save(model)`이 아니라 `torch.save(model.state_dict())`입니다.** 모델 객체를 통째로 저장하면 클래스 정의 위치가 바뀌는 순간 못 불러옵니다. 나중에 남의 코드에서 `state_dict`만 배포하는 이유가 이겁니다.

**한 가지 더**: early stopping은 "학습을 멈추는 것"이 아니라 사실상 **"어느 시점의 모델을 채택할 것인가"**의 문제입니다. patience를 크게 잡고 끝까지 돌린 뒤 best checkpoint를 고르는 것과, 일찍 멈추는 것 중 무엇이 나을까요? GPU 시간이 무한하다면? 유한하다면? 문서에 여러분의 생각을 적어보세요.

### ✅ 확인 지점 4

- [ ] val loss가 U자로 꺾이는 곡선을 캡처해 문서에 넣었다
- [ ] val_loss 기준 best epoch과 val_acc 기준 best epoch을 각각 기록했다
- [ ] early stopping + best checkpoint 저장이 동작하고, 저장된 가중치를 다시 불러와 같은 성능이 재현된다
- [ ] "val loss는 오르는데 val accuracy는 오르는" 현상을 내 말로 설명했다

---

## 5. 실험 관리 도구 (Day 3 오후)

### 5-1. 왜 지금인가

어제까지는 실험이 2~3개라 CSV로 충분했습니다. 오늘부터 20개가 됩니다. 폴더에 CSV 20개를 쌓아놓고 matplotlib으로 하나씩 그려서 비교하는 건 불가능합니다. **불편함을 먼저 겪었기 때문에 도구의 필요성이 이해되는 겁니다.**

### 5-2. Weights & Biases

```bash
pip install wandb
wandb login          # wandb.ai 에서 무료 계정 생성 후 API key 붙여넣기
```

코드에 추가할 건 사실상 세 곳입니다.

```python
import wandb

wandb.init(project="cifar10-onboarding", name=run_name, config=cfg)
...
wandb.log({"epoch": epoch, "train/loss": ..., "train/acc": ...,
           "val/loss": ..., "val/acc": ..., "lr": ...})
...
wandb.summary["best_val_acc"]   = best_val_acc
wandb.summary["best_epoch"]     = best_epoch
wandb.finish()
```

`wandb.log`는 그대로 두고, 기존 CSV 기록도 **지우지 말고 함께 남기세요.** 인터넷이 끊기거나 계정에 문제가 생겨도 실험 결과가 사라지지 않습니다. 실험 기록을 한 군데에만 두지 않는 것도 배워야 할 습관입니다.

> TensorBoard를 쓸 줄 알아 두는 것도 좋지만(랩 서버에서는 이걸 더 자주 봅니다), 이번 주처럼 **run 20개를 겹쳐 비교하는 작업**에는 W&B가 압도적으로 편합니다. 그리고 **결과를 링크 하나로 멘토에게 보여줄 수 있다**는 게 큽니다. 캡처를 모아 보내지 마세요.

### 5-3. config 파일 — 이게 없으면 이번 주가 무의미해집니다

**코드 안의 숫자를 고쳐가며 실험하지 마세요.** 사흘 뒤에 "그때 lr이 뭐였지?"에 답할 수 없게 됩니다.

- 모든 하이퍼파라미터는 `configs/*.yaml`이나 `argparse`로 뺍니다
- 실행 예: `python train.py --config configs/baseline.yaml --lr 0.01 --seed 0`
- 최종 config 전체를 `wandb.init(config=...)`에 넘깁니다 → W&B가 자동으로 표를 만들어 줍니다
- run 이름 규칙을 정하세요: `base_w32_lr0.05_s0`, `aug_w32_lr0.05_s0` 처럼 **이름만 봐도 뭘 바꿨는지 알게**

> 이건 지난주에 배운 **"git은 실험 기록 장치"**와 정확히 같은 이야기입니다. 코드 상태(commit) + 설정(config) + 결과(run)가 서로 연결되어 있어야 재현이 됩니다. 실험을 시작할 때 현재 commit hash를 config에 함께 기록해두면 완벽합니다.

### 5-4. seed 고정

```python
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
```

seed를 고정해도 GPU 연산 순서 때문에 결과가 완전히 같지는 않습니다(완전 재현하려면 `torch.use_deterministic_algorithms(True)`가 필요하고 대신 느려집니다). 이 사실 자체가 Day 5의 주제로 이어집니다.

### ✅ 확인 지점 5

- [ ] W&B 프로젝트에 run이 쌓이고, 웹에서 여러 run의 곡선을 겹쳐 볼 수 있다
- [ ] 모든 하이퍼파라미터가 config로 빠져 있고, 코드 수정 없이 실험을 바꿀 수 있다
- [ ] run 이름만 보고 무엇을 바꾼 실험인지 알 수 있다
- [ ] W&B 프로젝트 링크를 문서에 넣었다

---

## 6. 통제 실험 (Day 4)

### 6-1. 규칙

**baseline에서 한 번에 하나만 바꿉니다.** 두 개를 동시에 바꾸면 무엇 때문에 좋아졌는지 영원히 알 수 없습니다. 이 규칙을 어기는 것이 초보 연구자의 가장 흔한 실수입니다.

모든 실험은 **train 500장 설정**(과적합이 잘 보이는 조건)과 **train 45,000장 설정** 두 가지 중 하나로 돌립니다. 정규화 관련 실험은 500장에서 훨씬 극적으로 보입니다.

### 6-2. 실험 목록

| # | 바꾸는 것 | 값 | 무엇을 볼 것인가 |
|---|---|---|---|
| 0 | — | baseline | 기준선 |
| 1 | train 크기 | 500 / 2,000 / 10,000 / 45,000 | 데이터가 늘면 train-val 간격이 어떻게 되는가 |
| 2 | 모델 width | 16 / 32 / 64 | 용량이 크면 항상 좋은가 |
| 3 | augmentation | 없음 / RandomCrop(32,pad=4) / +HorizontalFlip | 간격이 좁아지는가, train acc는 어떻게 되는가 |
| 4 | weight decay | 0 / 1e-4 / 5e-4 / 5e-3 | 너무 크면 무슨 일이 일어나는가 |
| 5 | dropout | 0.0 / 0.3 / 0.5 | augmentation과 비교하면 어느 쪽이 효과적인가 |
| 6 | learning rate | 0.5 / 0.05 / 0.005 / 0.0005 | 각각의 곡선 **모양**이 어떻게 다른가 |
| 7 | scheduler | 없음 / CosineAnnealingLR | 평평해진 곡선이 다시 내려가는가 |
| 8 | batch size | 32 / 128 / 512 | 같은 epoch 수에서 성능과 소요 시간 |

> **6번은 특히 중요합니다.** lr이 너무 클 때, 적당할 때, 너무 작을 때의 곡선 **모양**을 눈에 익혀두세요. 앞으로 여러분이 볼 이상한 곡선의 절반은 lr 문제입니다.
>
> **7번의 관찰**: loss가 평평해졌다고 해서 "수렴했다"는 뜻이 아닙니다. lr을 낮췄더니 뚝 떨어지는 걸 보면, 평평함의 의미를 다시 생각하게 됩니다.

### 6-3. 실험 노트 형식

`docs/06-experiments.md`에 **이 표를 채우는 것이 이번 주의 핵심 산출물**입니다.

| # | run 이름 | 바꾼 것 | best val acc | best epoch | 소요 | 해석 (한 줄) |
|---|---|---|---|---|---|---|
| 0 | `base_w32_lr0.05_s0` | baseline | 73.2% | 24 | 6분 | 18 epoch부터 val loss 상승, 과적합 시작 |
| 1 | `aug_crop_w32_s0` | +RandomCrop | 78.5% | 41 | 8분 | 간격이 크게 줄고 best epoch이 뒤로 밀림 |
| ... | | | | | | |

**"해석 (한 줄)"이 비어 있으면 그 실험은 안 한 것과 같습니다.** 숫자를 표에 적는 건 컴퓨터도 합니다. 그 숫자가 무슨 뜻인지 쓰는 게 여러분의 일입니다.

### ✅ 확인 지점 6

- [ ] 실험 8종을 모두 돌렸고 표가 채워졌다 (총 20 run 이상)
- [ ] 모든 행에 해석이 한 줄씩 적혀 있다
- [ ] lr 4종의 곡선을 한 그림에 겹쳐 그렸다
- [ ] "정규화 기법 중 이 설정에서 가장 효과가 컸던 것"과 그 이유에 대한 내 생각을 적었다

---

## 7. 함정 체험 (Day 5)

오늘이 이번 주에서 가장 중요한 날입니다. **여기서 배우는 것들은 강의에서 안 가르쳐 주는데, 실제 연구실에서 사고가 나는 건 거의 항상 이쪽입니다.**

### 7-1. 실험 A — 같은 설정, seed만 3개

baseline을 `seed=0,1,2`로 세 번 돌립니다.

- 세 번의 best val accuracy를 적고 **평균과 표준편차**를 계산하세요
- 세 곡선을 한 그림에 겹쳐 그리세요

그리고 이 질문에 답하세요.

> **어제 실험에서 "0.4%p 좋아졌다"고 적은 것이 있는가? 그 차이는 지금 계산한 표준편차보다 큰가?**

여기서 규칙을 하나 만들어 문서에 적으세요. 예: "이 설정에서 seed 간 편차는 ±0.6%p이므로, 이보다 작은 차이는 개선이라고 주장하지 않는다."

**이 문장 하나가 이번 주에 배우는 것 중 가장 값어치 있는 것일지도 모릅니다.** 대학원생이 되어 "제 방법이 0.3% 높습니다"라고 발표했다가 무너지는 경우를 정말 많이 봅니다.

### 7-2. 실험 B — 데이터 누수 만들어보기

일부러 잘못된 split을 만들어서 무슨 일이 일어나는지 봅니다.

**잘못된 방법 (B)**:
1. train에서 500장을 뽑는다
2. 각 이미지를 flip/crop으로 3배 증강해 **1,500장**을 만든다
3. 이 1,500장을 랜덤하게 1,200 / 300으로 train/val split 한다
4. 학습시키고 val accuracy를 본다

**올바른 방법 (A)**:
1. train에서 500장을 뽑아 **먼저** 400 / 100으로 split 한다
2. 그 다음에 train쪽 400장만 3배 증강한다
3. 학습시키고 val accuracy를 본다

두 실험의 **val accuracy**를 비교하고, 그 다음 **둘 다 봉인된 진짜 test set으로 재보세요**(오늘은 test를 열어도 되는 날입니다).

예상되는 결과: B의 val accuracy는 비현실적으로 높지만, test accuracy는 A와 비슷하거나 오히려 낮습니다.

> 여기서 얻어야 할 문장: **val 점수는 모델의 성능이 아니라, 내가 만든 split이 만들어낸 숫자다.**
>
> 실제 연구에서 이 사고가 나는 전형적인 형태들: 같은 영상에서 뽑은 연속 프레임을 랜덤 split, 같은 사람의 사진이 train과 val에 나뉘어 들어감, 중복 이미지 제거를 안 함, 정규화 통계를 전체 데이터로 계산. **BEV 사람 검출이나 head pose 같은 주제는 특히 "같은 시퀀스가 나뉘는" 사고가 나기 쉽습니다.** 이런 데이터는 프레임 단위가 아니라 **시퀀스/피험자 단위로 split**해야 합니다.

### 7-3. 실험 C — val set도 닳는다

어제 20개가 넘는 실험을 돌리고 그중 val accuracy가 가장 높은 설정을 골랐습니다. 이제 그 설정의 best checkpoint를 **test set으로 딱 한 번** 평가하세요.

| | val accuracy | test accuracy | 차이 |
|---|---|---|---|
| 최종 선택 모델 | | | |

대개 test가 val보다 낮게 나옵니다. 그 차이를 기록하고 왜 그런지 적으세요.

> 힌트: val set을 20번 들여다보고 그중 최고를 골랐다는 것은, 그 val 점수에 **"운 좋게 이 val set과 잘 맞았던 정도"가 섞여 있다**는 뜻입니다. val을 선택에 쓰는 순간, val 점수는 더 이상 공정한 추정치가 아닙니다. **그래서 test set이 따로 있는 겁니다.** Day 1에 "지금은 그냥 그렇게 하라니까"라고 넘어갔던 그 질문의 답입니다.
>
> 그리고 이것이 **test set을 여러 번 열면 안 되는 이유**이기도 합니다. 열어보고 설정을 바꾸는 순간 test도 똑같이 닳아버리고, 그때부터는 여러분의 논문 숫자가 부풀려집니다.

### 7-4. 실험 D — 기성품과 비교

같은 500장 조건에서 세 가지를 비교합니다.

| 모델 | 설정 |
|---|---|
| 내가 만든 SmallCNN | scratch 학습 |
| ResNet18 (weights=None) | scratch 학습 |
| ResNet18 (ImageNet pretrained) | 파인튜닝 |

- `torchvision.models.resnet18(weights="IMAGENET1K_V1")`, 마지막 `fc`를 10 클래스로 교체
- ImageNet 모델은 224×224를 기대하므로 resize가 필요합니다. 느려지고 메모리를 더 쓰니 batch size를 줄이세요.
- ImageNet 정규화 통계를 써야 합니다 (CIFAR 통계가 아니라)

**500장에서 pretrained의 성능 차이가 얼마나 큰지 숫자로 확인하세요.** 이건 앞으로 여러분이 하게 될 거의 모든 실험의 기본 전제입니다. 왜 이런 일이 생기는지 문서에 생각을 적어보세요.

> **추가 질문 (생각해볼 것)**: ResNet18의 첫 레이어는 7×7 conv에 stride 2, 그 뒤에 maxpool이 또 있습니다. 32×32 이미지에 이걸 그대로 적용하면 몇 픽셀이 남을까요? CIFAR용 ResNet 구현들이 stem을 3×3 stride 1로 바꾸는 이유가 여기 있습니다.

### ✅ 확인 지점 7

- [ ] seed 3개의 평균±표준편차를 구하고, "유의미한 차이"의 기준선을 문서에 정했다
- [ ] 누수 실험 A/B의 val과 test 점수를 표로 비교했다
- [ ] test set을 **딱 한 번** 열었고, val과의 차이를 기록하고 설명했다
- [ ] pretrained 비교 결과를 표로 정리했다

---

## 8. 졸업 시험 — 곡선 진단

**이번 주의 최종 평가는 코드가 아니라 이겁니다.** 아래 각 상황에서 **다음에 무엇을 하겠는지, 그리고 왜인지**를 각각 2~3줄로 답해 `docs/06-experiments.md` 마지막에 적으세요. 검색해서 답하지 말고, 이번 주에 여러분이 직접 만든 곡선을 근거로 답하세요.

| # | 상황 | 답할 것 |
|---|---|---|
| 1 | train loss는 계속 떨어지고 train acc는 99%, val loss는 8 epoch째 상승 중 | 다음 행동은? |
| 2 | train loss도 val loss도 높은 채로 5 epoch째 평평함 | 다음 행동은? |
| 3 | 학습 시작 3 step 만에 loss가 `nan` | 무엇부터 확인? |
| 4 | val accuracy 98%, test accuracy 62% | 무엇을 의심? |
| 5 | 설정 A는 91.2%, 설정 B는 91.5%. 팀에 "B가 더 좋다"고 보고해도 되는가 | 판단과 근거는? |
| 6 | val loss는 오르는데 val accuracy도 같이 오르는 중 | 어느 쪽을 믿고 멈출 것인가? |
| 7 | loss 곡선이 계단처럼 뚝 떨어졌다가 다시 평평 | 무엇 때문일 가능성이 높은가? |
| 8 | 어제 돌린 실험을 같은 코드로 오늘 돌렸더니 결과가 1.5%p 다름 | 원인 후보와 확인 방법은? |

> 각 문항에 정답이 하나만 있는 건 아닙니다. **답보다 근거를 봅니다.** "곡선의 이 부분이 이러니까 이걸 먼저 해보겠다"라는 형태로 쓰세요.

---

## 9. 산출물과 발표

### 9-1. 문서 2편

**`docs/05-training-basics.md`** — 파이프라인 구축 기록

지난 2주와 같은 템플릿(환경 / 목표 / 진행 과정 / 막혔던 부분 / 검증 / 배운 것)을 씁니다. 여기서 중요한 건 **막혔던 부분**입니다. 에러 메시지는 요약하지 말고 원문 그대로 붙여넣으세요.

**`docs/06-experiments.md`** — 실험 노트 (이번 주의 핵심)

```markdown
# CIFAR-10 학습 실험 노트

> test set은 2026-XX-XX (Day 5)에 최초 1회만 열었습니다.

## 환경
- GPU / PyTorch 버전 / 데이터 split 방식 / commit hash
- W&B 프로젝트: https://wandb.ai/...

## Baseline 설정
(표)

## 실험 표
(6-3의 표 — 해석 열 필수)

## 관찰 1: 과적합 곡선
(U자 그림 + 내 말로 쓴 설명)

## 관찰 2: seed 편차와 "유의미한 차이"의 기준
(평균 ± 표준편차, 내가 정한 기준선)

## 관찰 3: 잘못된 split이 만든 가짜 성능
(A/B 비교표 + 실제 연구에서 이게 나타나는 형태)

## 관찰 4: val과 test의 차이
(표 + 왜 차이가 나는가)

## 곡선 진단 8문항
(내 답)

## 다음에 하고 싶은 것
```

### 9-2. 최종 제출물

1. **PR 최소 3건** merge (`feat/training-loop`, `feat/wandb-logging`, `docs/experiments`)
2. **W&B 프로젝트 링크** — run 20개 이상
3. **랩 세미나 5분 발표** — 슬라이드 3장
   - 1장: 과적합 U자 곡선 한 장 (이번 주 대표 그림)
   - 2장: 실험 표 요약 + 가장 효과가 컸던 설정
   - 3장: seed 편차 또는 누수 실험 — "내가 속을 뻔했던 것"

### 9-3. 발표에서 받게 될 질문

- val set은 왜 필요한가? test set만 있으면 안 되는 이유는?
- val loss가 오르기 시작했는데 val accuracy는 오르고 있다. 멈춰야 하나?
- 성능이 0.3%p 올랐다. 개선이라고 말할 수 있는 근거는?
- augmentation은 왜 train에만 적용하는가? val에도 적용하면 어떻게 되는가?
- BatchNorm이 있는 모델에서 `model.eval()`을 빼먹으면 정확히 무슨 일이 일어나는가?
- 데이터를 10배 늘리는 것과 정규화를 세게 거는 것 중 무엇이 먼저인가?
- 500장에서 pretrained가 압도적이었다. 그럼 scratch 학습은 언제 하는가?

---

## 자주 막히는 곳 (FAQ)

| 증상 | 원인과 해결 |
|---|---|
| 1 epoch에 몇 분씩 걸린다 | ① `device`로 안 옮김 (`nvidia-smi`로 GPU 사용률 확인) ② `num_workers=0` ③ ResNet18+224 resize를 쓰고 있음 |
| 정확도가 10%에서 안 움직인다 | 모델 끝에 softmax를 넣었는지 확인. lr을 1/10, 10배로 각각 바꿔보기 |
| `loss.backward()`에서 두 번째 호출 시 에러 | 그래프를 재사용하고 있음. loss 누적에 `.item()`을 쓰고 있는지 확인 |
| epoch마다 GPU 메모리가 계속 는다 | val 루프의 `torch.no_grad()`, loss 누적의 `.item()` |
| `CUDA out of memory` | batch size 축소. resize 224를 쓴다면 batch 32 이하로 |
| val이 train보다 성능이 좋다 | dropout/augmentation이 train에만 걸려서 생기는 정상 현상일 수 있음. 격차가 너무 크면 누수 의심 |
| 곡선이 첫 epoch부터 평평 | lr이 너무 작거나, optimizer에 파라미터를 안 넘겼거나(`model.parameters()`), 라벨이 어긋남 |
| 저장한 checkpoint를 불러오니 성능이 다르다 | `model.eval()` 안 함, 또는 `state_dict` 대신 optimizer 상태를 섞어 저장함 |
| W&B에 run이 안 올라간다 | `wandb login` 확인. 오프라인 환경이면 `WANDB_MODE=offline` 후 나중에 `wandb sync` |
| 같은 seed인데 결과가 미세하게 다르다 | GPU 연산 비결정성. 정상입니다. 완전 재현은 `torch.use_deterministic_algorithms(True)` |
| 저장소 용량이 갑자기 커짐 | `data/`, `checkpoints/`, `wandb/`가 커밋됨. 멘토에게 즉시 알릴 것 |

---

## 참고 자료

**이번 주에 맞춰 볼 것**

- Andrew Ng, *Deep Learning Specialization* **Course 2, Week 1~2** — train/dev/test, bias-variance, 정규화. 이번 주 내용과 정확히 대응됩니다. 아직 안 봤다면 Day 1~2에 병행하세요.
- Andrej Karpathy, *A Recipe for Training Neural Networks* — <http://karpathy.github.io/2019/04/25/recipe/> (짧습니다. 반드시 읽으세요. 이번 주 내용의 절반이 여기 있습니다)
- PyTorch 공식 튜토리얼 *Training a Classifier* — <https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html> (막혔을 때만 참고. 먼저 보고 베끼지 마세요)
- Weights & Biases 문서 — <https://docs.wandb.ai/quickstart>

**여유가 있으면**

- Andrej Karpathy, *Neural Networks: Zero to Hero* (YouTube) — 역전파를 직접 구현합니다
- First Principles of Computer Vision — 계속 진행

**다음 주 예고**

이번 주에 만든 학습 루프와 실험 관리 습관 위에, 직접 촬영/수집한 데이터로 YOLO를 파인튜닝하게 됩니다. 그때 mAP라는 새로운 지표가 나오고, "이 지표는 왜 accuracy처럼 단순하지 않은가"가 주제가 될 겁니다. 이번 주에 익힌 split·곡선·early stopping은 그대로 쓰입니다.
