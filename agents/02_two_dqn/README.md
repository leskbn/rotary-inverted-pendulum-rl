# 02. Two DQN

## 아이디어

swing-up과 balancing을 **완전히 분리된 두 개의 DQN**으로 처리.
펜듈럼 각도(cos값)를 기준으로 현재 어떤 모드인지 판단하고, 해당 에이전트가 action을 선택.

## 구조

```
State → [cos(pend_angle) < threshold?]
         ├── Yes → Balance Agent (DQN) → fine PWM [-35, -25, -15, 0, 15, 25, 35]
         └── No  → Swingup Agent (DQN) → coarse PWM [-80, -50, -20, 0, 20, 50, 80]
```

**전환 기준:** `cos(pend_angle) < cos(156°)` → balancing 모드

각 에이전트는 독립적인 replay memory와 network를 가지며, 자신이 활성화된 스텝에서만 학습.

**State (4차원, 모터각 제거):**
- `motor_angle_speed`
- `cos(pend_angle)`, `sin(pend_angle)`
- `pend_angle_speed`

## 한계 및 다음 단계로 넘어간 이유

에이전트 분리 자체는 좋은 방향이었으나, 두 네트워크가 **공유하는 표현(representation)이 없어** 비효율적이었음.
같은 물리 시스템을 보는데 네트워크 backbone을 공유하면 더 효율적일 것이라는 생각에 **Multi-Head DQN**으로 전환.

## 파일

| 파일 | 설명 |
|------|------|
| [two_dqn.py](two_dqn.py) | Two DQN 에이전트 및 학습 루프 |
| [rip_env.py](rip_env.py) | 시리얼 통신 환경 (텍스트 기반, v2 — 모터각 제거) |
