# 04. MA DQN (Multi-Agent DQN)

## 아이디어

Two DQN으로 돌아가되, **비동기 학습 스레드**를 도입한 버전.
실제 환경과 상호작용하는 메인 루프는 빠르게 유지하면서,
네트워크 학습(`optimize_model`)은 별도 스레드에서 병렬로 처리.

## 구조

```
Main Thread:
  State → 에이전트 선택 → action → env.step() → memory에 transition 저장 → learn 요청

Learner Threads (각 에이전트마다 1개):
  Queue에서 요청 받음 → optimize_model() → soft_update()
```

**에이전트 전환 조건 (MA_DQN_e 기준):**
```python
if cos(pend_angle) < cos(165°) and abs(pend_speed) < 0.5:
    → balance agent
else:
    → swingup agent
```
각속도 조건을 추가해서 각도는 맞지만 여전히 빠르게 움직이는 상태에서
balance agent로 전환되는 오작동을 방지.

**Reward:**
- Swingup: `-cos(pend) - gain * pend_speed²`
  - 목표 근처(cos < threshold)면 gain=0.5, 아니면 gain=0.2 (근처에서 더 안정적으로)
- Balance: `-cos(pend) - pend_speed² + 0.1 * pend_acc`

**State (5차원, v4 환경):**
- `motor_angle_speed`
- `cos(pend_angle)`, `sin(pend_angle)`
- `pend_angle_speed`
- `pend_angle_acceleration`

## v3와의 차이 (주요 버그 수정)

MA_DQN_v3(MA_DQN_d)에 치명적인 버그가 있었음:
```python
actual_action = mapping[3]  # 항상 PWM=0 (하드코딩)
```
테스트 중에 하드코딩한 코드를 실수로 그대로 두고 학습을 돌린 것.
v4(MA_DQN_e)에서 `mapping[action.item()]`으로 수정.

## 파일

| 파일 | 설명 |
|------|------|
| [ma_dqn.py](ma_dqn.py) | MA DQN 에이전트 및 비동기 학습 루프 |
| [rip_env.py](rip_env.py) | 시리얼 통신 환경 (바이너리 패킷, v4 — 최종) |
