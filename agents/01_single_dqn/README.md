# 01. Single DQN

## 아이디어

하나의 DQN으로 swing-up과 balancing을 모두 처리하려는 첫 번째 시도.
별도의 모드 구분 없이 단일 네트워크가 모든 상황에서 최적의 PWM을 선택하도록 학습.

## 구조

```
State (6차원) → DQN (128-128-FC) → Q값 → argmax → Action (PWM)
```

**State:**
- `cos(motor_angle)`, `sin(motor_angle)` — 모터 각도
- `motor_angle_speed` — 모터 각속도 (정규화)
- `cos(pend_angle)`, `sin(pend_angle)` — 펜듈럼 각도
- `pend_angle_speed` — 펜듈럼 각속도 (정규화)

**Action space:** `[-200, -100, -50, 0, 50, 100, 200]` (PWM 7단계)

**Reward:**
```
r = -cos(pend_angle) - 0.1 * pend_speed² - 0.01 * motor_speed²
```

## 한계 및 다음 단계로 넘어간 이유

swing-up과 balancing은 요구하는 제어 특성이 완전히 달라서 하나의 네트워크로 두 태스크를 동시에 학습시키기가 어려웠음.
- swing-up: 큰 PWM으로 에너지를 빠르게 공급해야 함
- balancing: 작은 PWM으로 섬세하게 균형을 잡아야 함

단일 action space로는 이 두 가지를 동시에 잘 커버하기 어렵다고 판단해 **Two DQN**으로 전환.

## 파일

| 파일 | 설명 |
|------|------|
| [dqn.py](dqn.py) | DQN 에이전트 및 학습 루프 |
| [rip_env.py](rip_env.py) | 시리얼 통신 환경 (텍스트 기반, v1) |
