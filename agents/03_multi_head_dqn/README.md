# 03. Multi-Head DQN

## 아이디어

Two DQN의 "에이전트 분리" 아이디어를 유지하면서, **하나의 네트워크에 두 개의 출력 헤드**를 붙이는 방식.
backbone(공유 레이어)은 물리 시스템의 일반적인 특징을 학습하고,
각 헤드는 fine control(balancing)과 coarse control(swing-up)에 특화된 Q값을 출력.

## 구조

```
State (4차원)
    └── FC(128) → FC(128)
                    ├── fine_head  → Q값 7개 → PWM [-35, -25, -15, 0, 15, 25, 35]  (balancing)
                    └── coarse_head → Q값 7개 → PWM [-80, -50, -20, 0, 20, 50, 80] (swing-up)
```

**헤드 선택 기준:** `cos(pend_angle) < cos(156°)` → fine head (balancing)

replay memory에 `head_used` 필드를 추가해 어떤 헤드가 사용됐는지 기록,
학습 시 fine/coarse 샘플을 분리해 각 헤드의 loss를 독립적으로 계산.

## 한계 및 다음 단계로 넘어간 이유

네트워크 구조 자체는 합리적이었으나, 실제 학습에서 두 헤드 간의 **gradient 간섭** 문제가 있었음.
특히 swing-up 중에는 fine head가 전혀 사용되지 않아 fine head의 학습이 거의 이루어지지 않는 문제가 있었음.

또한 구조 복잡도에 비해 학습 안정성이 Two DQN보다 크게 나아지지 않아,
**별도 네트워크 + 비동기 학습(thread)**를 사용하는 **MA DQN**으로 전환.

## 파일

| 파일 | 설명 |
|------|------|
| [multi_head_dqn.py](multi_head_dqn.py) | Multi-Head DQN 에이전트 및 학습 루프 |
| [rip_env.py](rip_env.py) | 시리얼 통신 환경 (텍스트 기반, v3 — 각가속도 추가) |
