# Single DQN

DQN으로 전환한 첫 번째 시도. 하나의 DQN으로 swing-up과 balancing을 모두 처리하려 했음.

## 파일 흐름

### `DQN.py`
처음에 참고한 외부 코드([sweetice/Deep-reinforcement-learning-with-pytorch](https://github.com/sweetice/Deep-reinforcement-learning-with-pytorch)) 기반 구현.
네트워크 구조가 단순하고(`Net` 클래스), transition을 numpy array로 직접 이어붙여서 저장하는 방식 (`np.hstack`).
그런데 CartPole에서 이 코드로 테스트해봤더니 학습이 되지 않는 문제가 있었음 (이유 불명).
그래서 PyTorch 공식 코드로 갈아탔음.

### `DQN_GYM.py`
`DQN.py`와 거의 동일하지만, gymnasium의 `env.step()` 인터페이스에 맞게 구조를 정리한 버전.
환경을 명시적으로 클래스로 분리.

### `DQN_v2.py`
**PyTorch 공식 DQN 코드** ([pytorch.org 튜토리얼](https://pytorch.org/tutorials/intermediate/reinforcement_q_learning.html))를 기반으로 CartPole-v1에서 먼저 검증하던 파일.
이 코드로는 CartPole에서 학습이 잘 됐음.
모델 파라미터 저장 기능도 이 버전에서 추가 — 에피소드마다 일정 주기로 `.pth` 파일에 저장.

### `DQN_v2_a.py`
`DQN_v2` 구조를 RIP 하드웨어 환경(`RIPEnv_DQN_c`)에 연결한 버전.
**N-step replay buffer** (`NStepReplayMemory`) 도입 — 더 먼 미래의 reward를 반영하려는 시도.

## 학습하면서 겪은 것들

- 막대가 계속 빠르게 회전만 하는 문제 → epsilon decay 조정, 각속도 패널티 가중치 증가 등 여러 시도를 해봤음
- 하이퍼파라미터를 바꾸면서 돌려봤는데 100에피소드에 약 2시간 걸렸음. epsilon이 0.56 수준에서 탐험 확률이 너무 높아 학습이 느렸음
- 130 에피소드 정도면 세우는 건 어느정도 터득하는데, 이후 균형 유지에서 문제가 생겼음
- 타임스텝을 0.05초 → 0.025초로 줄였더니 에이전트가 더 바쁘게 움직이고 세밀한 제어가 가능할 것 같아 보였음
- 모터 각도를 state에 포함 vs 제외 비교 테스트를 해봤는데, **제외했을 때** 오히려 더 안정적으로 학습됐음 → 이후 버전부터 모터 각도 제거

## 한계

action space가 하나여서 swing-up용 큰 PWM과 balancing용 작은 PWM을 동시에 커버하기 어려웠음.
1000에피소드까지 학습한 모델을 테스트해봤더니 10에피소드 모두 세우지 못하고 회전만 했음.
두 태스크의 요구 특성이 완전히 달라서 단일 네트워크로는 한계가 있다고 판단해 **Two DQN**으로 전환.
