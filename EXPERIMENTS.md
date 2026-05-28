# Heterogeneous Autonomous Vehicle Federated Learning - 실험 기록

## 1. 프로젝트 개요

7개의 이질적(heterogeneous) 자율주행 모델에 대해 **Imitation Learning(IL) baseline**을 학습한 뒤,
**5가지 Federated Learning(FL) 전략**을 적용하여 모델 간 지식 공유의 효과를 비교 분석한 실험.

### 모델 구성

| 모델 | 파라미터 | Backbone | 공유 Tier |
|------|---------|----------|-----------|
| TCP | 21.8M | ResNet-34 | resnet34_backbone |
| TransFuser | 37.0M | ResNet-34 (multiscale) | resnet34_backbone, bev_encoder |
| InterFuser | 42.7M | ResNet-50 | resnet50_backbone, bev_encoder |
| LAV | 35.5M | ResNet-34 | resnet34_backbone, bev_encoder |
| ReasonNet | 40.2M | ResNet-50 | resnet50_backbone, bev_encoder |
| VAD | 36.4M | ResNet-50 | resnet50_backbone, bev_lift |
| UniAD | 35.1M | ResNet-50 | resnet50_backbone, bev_lift |

### 공유 Tier 구조

- **resnet34_backbone**: TCP, TransFuser, LAV (3개 모델, 216 keys, 21.3M params)
- **resnet50_backbone**: InterFuser, ReasonNet, VAD, UniAD (4개 모델, 318 keys, 23.6M params)
- **bev_encoder**: TransFuser, InterFuser, LAV, ReasonNet (4개 모델, 120 keys)
- **bev_lift**: VAD, UniAD (2개 모델, 30 keys, 5.9M params)

---

## 2. 실험 1: Imitation Learning (IL) Baseline

### 설정
- 데이터: CARLA 0.9.16 시뮬레이터에서 수집한 driving dataset
  - Train: episodes 0-11 (23,580 samples)
  - Val: episodes 12-14 (5,895 samples)
- Optimizer: Adam, lr=1e-4, weight_decay=1e-4
- Early stopping: patience 10 epochs
- Loss: waypoint L1 loss
- GPU: RTX 4060 8GB (순차 학습)

### 결과

| 모델 | Best ADE (m) | Best Epoch | 총 Epoch | 학습 시간 |
|------|-------------|------------|----------|----------|
| TCP | 1.70 | 6 | 16 | 34.4분 |
| TransFuser | 1.72 | 9 | 19 | 69.1분 |
| InterFuser | 1.27 | 12 | 22 | 210.6분 |
| LAV | 2.09 | 5 | 15 | 36.6분 |
| ReasonNet | 1.30 | 11 | 21 | 194.6분 |
| VAD | 1.55 | 9 | 19 | 73.4분 |
| UniAD | 1.44 | 10 | 20 | 83.3분 |

- **Best**: InterFuser (1.27m), ReasonNet (1.30m) - ResNet-50 + BEV 기반 모델
- **Worst**: LAV (2.09m) - ResNet-34 기반

---

## 3. 실험 2: Federated Learning (FL)

### 공통 설정
- 시작점: IL baseline 가중치
- Rounds: 10
- Local Epochs: 2 (per round)
- Optimizer: Adam, lr=5e-5, weight_decay=1e-4
- 총 학습 시간: 3,579분 (≈ 59.7시간)

### 3.1 FedAvg (Partial Backbone Averaging)

동일 tier에 속한 모델들의 공유 backbone 가중치를 단순 평균하여 동기화.

| 모델 | IL ADE | FedAvg Best ADE | Best Round | Delta |
|------|--------|----------------|------------|-------|
| TCP | 1.70 | 3.17 | R10 | +1.47 |
| TransFuser | 1.72 | 2.54 | R5 | +0.82 |
| InterFuser | 1.27 | **1.33** | R3 | **+0.06** |
| LAV | 2.09 | 2.63 | R8 | +0.54 |
| ReasonNet | 1.30 | **1.35** | R9 | **+0.05** |
| VAD | 1.55 | 2.42 | R10 | +0.87 |
| UniAD | 1.44 | **1.57** | R10 | **+0.13** |

학습 시간: 656.8분 (≈ 10.9시간)

### 3.2 FedProx (Proximal Regularization, mu=0.01)

FedAvg + proximal term `(mu/2) * ||w - w_global||^2`으로 local update가 global에서 너무 벗어나지 않도록 제약.

| 모델 | IL ADE | FedProx Best ADE | Best Round | Delta |
|------|--------|-----------------|------------|-------|
| TCP | 1.70 | 3.04 | R10 | +1.34 |
| TransFuser | 1.72 | 2.57 | R3 | +0.85 |
| InterFuser | 1.27 | **1.34** | R9 | **+0.07** |
| LAV | 2.09 | 2.67 | R3 | +0.58 |
| ReasonNet | 1.30 | **1.35** | R2 | **+0.05** |
| VAD | 1.55 | **2.31** | R10 | +0.76 |
| UniAD | 1.44 | 1.64 | R10 | +0.20 |

학습 시간: 674.9분 (≈ 11.2시간)

### 3.3 SCAFFOLD (Control Variate Variance Reduction)

Server/client control variate를 사용하여 client drift를 보정.
Gradient correction: `g += (c_server - c_client)`

| 모델 | IL ADE | SCAFFOLD Best ADE | Best Round | Delta |
|------|--------|------------------|------------|-------|
| TCP | 1.70 | **2.39** | R4 | +0.69 |
| TransFuser | 1.72 | **2.30** | R5 | +0.58 |
| InterFuser | 1.27 | 2.25 | R3 | +0.98 |
| LAV | 2.09 | **2.46** | R9 | +0.37 |
| ReasonNet | 1.30 | 2.06 | R1 | +0.76 |
| VAD | 1.55 | 5.55 | R4 | +4.00 |
| UniAD | 1.44 | 2.25 | R9 | +0.81 |

학습 시간: 733.9분 (≈ 12.2시간)

### 3.4 FedMD (Model-Agnostic Knowledge Distillation)

모든 모델이 public data에서 예측 → consensus(평균) 계산 → 각 모델이 consensus를 타겟으로 KD 학습.
가중치 공유 없이 순수 KD만 사용.

| 모델 | IL ADE | FedMD Best ADE | Best Round | Delta |
|------|--------|---------------|------------|-------|
| TCP | 1.70 | 4.19 | R2 | +2.49 |
| TransFuser | 1.72 | 2.68 | R1 | +0.96 |
| InterFuser | 1.27 | 1.69 | R1 | +0.42 |
| LAV | 2.09 | 3.03 | R1 | +0.94 |
| ReasonNet | 1.30 | 3.15 | R1 | +1.85 |
| VAD | 1.55 | 5.75 | R3 | +4.20 |
| UniAD | 1.44 | 2.80 | R1 | +1.36 |

학습 시간: 727.0분 (≈ 12.1시간)

### 3.5 FedDF (Confidence-Weighted Ensemble Distillation)

FedMD + validation loss 기반 confidence weighting으로 성능 좋은 모델에 더 높은 가중치 부여.
`softmax(1/loss / temperature)` weighting.

| 모델 | IL ADE | FedDF Best ADE | Best Round | Delta |
|------|--------|---------------|------------|-------|
| TCP | 1.70 | 3.26 | R1 | +1.56 |
| TransFuser | 1.72 | 2.32 | R1 | +0.60 |
| InterFuser | 1.27 | 2.26 | R1 | +0.99 |
| LAV | 2.09 | 3.04 | R2 | +0.95 |
| ReasonNet | 1.30 | 2.77 | R1 | +1.47 |
| VAD | 1.55 | 4.41 | R2 | +2.86 |
| UniAD | 1.44 | 2.34 | R1 | +0.90 |

학습 시간: 786.3분 (≈ 13.1시간)

---

## 4. 종합 비교

### 모델별 최적 FL 전략

| 모델 | IL ADE | Best FL ADE | Best 전략 | IL 대비 차이 |
|------|--------|------------|-----------|-------------|
| TCP | 1.70m | 2.39m | SCAFFOLD | +0.69m |
| TransFuser | 1.72m | 2.30m | SCAFFOLD | +0.58m |
| InterFuser | 1.27m | 1.33m | FedAvg | **+0.06m** |
| LAV | 2.09m | 2.46m | SCAFFOLD | +0.37m |
| ReasonNet | 1.30m | 1.35m | FedAvg/FedProx | **+0.05m** |
| VAD | 1.55m | 2.31m | FedProx | +0.76m |
| UniAD | 1.44m | 1.57m | FedAvg | **+0.13m** |

### 전략별 성능 분석

**가중치 공유 기반 (FedAvg, FedProx, SCAFFOLD)**
- **FedAvg**: ResNet-50 모델(InterFuser, ReasonNet, UniAD)에서 IL에 근접. 가장 안정적.
- **FedProx**: VAD에서 최고 성능 (2.31m). proximal term이 bev_lift 공유 안정화에 기여.
- **SCAFFOLD**: ResNet-34 모델(TCP, TransFuser, LAV)에서 최고. 하지만 VAD에서 불안정 (5.55m).

**KD 기반 (FedMD, FedDF)**
- 가중치 직접 공유 없이 KD만으로는 이질적 모델 간 지식 전달 효과 제한적.
- FedDF가 FedMD보다 약간 우수 (confidence weighting 효과).
- Best ADE가 대부분 R1 (= IL baseline 직후)에서 기록 → 이후 오히려 성능 하락.

### 핵심 발견

1. **Heterogeneous FL에서 partial backbone sharing이 효과적**: 같은 backbone을 공유하는 모델 간 가중치 평균이 가장 좋은 결과.
2. **ResNet-50 backbone 공유가 ResNet-34보다 안정적**: InterFuser/ReasonNet은 IL 대비 +0.05~0.06m만 차이.
3. **FL은 IL baseline을 넘기 어려움**: 이질적 모델 간 backbone averaging이 모델별 head를 교란시키는 근본적 한계.
4. **전략 선택은 모델 아키텍처에 의존**: 단일 최적 전략은 없으며, backbone/tier 구성에 따라 달라짐.

---

## 5. 파일 구조

```
results/
├── il_baseline_training_summary.csv    # IL 학습 요약
├── fl_fedavg_training.csv              # FedAvg 라운드별 로그
├── fl_fedavg_summary.csv               # FedAvg 최종 요약
├── fl_fedprox_training.csv
├── fl_fedprox_summary.csv
├── fl_scaffold_training.csv
├── fl_scaffold_summary.csv
├── fl_fedmd_training.csv
├── fl_fedmd_summary.csv
├── fl_feddf_training.csv
├── fl_feddf_summary.csv
├── comparison_il_vs_fl.csv             # IL vs FL 전체 비교
├── comparison_rounds.csv               # 라운드별 ADE 추적
└── fl_training.log                     # 전체 학습 로그

weights/{model_name}/
├── il_baseline.pth                     # IL baseline 가중치
├── fl_fedavg.pth                       # FedAvg best 가중치
├── fl_fedprox.pth
├── fl_scaffold.pth
├── fl_fedmd.pth
└── fl_feddf.pth
```

---

## 6. 환경

- GPU: NVIDIA RTX 4060 8GB
- Python: 3.12.12 (conda: hete_fl)
- PyTorch: 2.6.0+cu124
- CARLA: 0.9.16
- 학습 기간: 2026-03-03 ~ 2026-03-06
