# Two DQN

swing-up과 balancing을 **완전히 분리된 두 개의 DQN**으로 처리한 시도.
Single DQN에서 하나의 action space로 두 태스크를 커버하기 어렵다는 판단 하에 전환.

## 파일

### `RIPEnv_two_DQN.py`
Two DQN용으로 설계된 환경. 이 시점부터 **모터 각도를 state에서 제거하고 모터 각속도만 사용**.
Single DQN 테스트에서 모터 각도 포함/제외 비교를 해봤을 때 제외한 쪽이 더 안정적으로 학습됐기 때문.

### `Two_DQN.py`
두 에이전트(swingup / balance)를 `two_DQN` 클래스로 감싸서 관리.

```
cos(pend_angle) < cos(156°)  →  balance agent  →  PWM [-35, -25, -15, 0, 15, 25, 35]
그 외                         →  swingup agent  →  PWM [-80, -50, -20, 0, 20, 50, 80]
```

각 에이전트는 자신이 활성화된 step에서만 memory에 저장하고 학습.
State는 4차원: `motor_angle_speed`, `cos(pend_angle)`, `sin(pend_angle)`, `pend_angle_speed`.

## 한계

에이전트를 분리한 방향 자체는 맞았는데,
두 네트워크가 같은 물리 시스템을 보면서 공유하는 표현이 전혀 없어서 비효율적으로 느껴졌음.
backbone을 공유하면 더 효율적으로 학습할 수 있을 것이라는 생각에 **Multi-Head DQN**으로 전환.
