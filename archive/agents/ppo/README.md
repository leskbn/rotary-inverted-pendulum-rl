# PPO (코드만, 실제 학습 안 함)

하드웨어 셋업과 병행해서 PPO 코드를 먼저 작성했음.
실제로 RIP에서 돌려보진 않고, DQN으로 전환하기 전까지 코드 준비와 알고리즘 공부 단계에서 머물렀음.

## 파일 흐름

### `PPO.py`
외부 레포([nikhilbarhate99/PPO-PyTorch](https://github.com/nikhilbarhate99/PPO-PyTorch))에서 가져온 PPO 기본 구현체.
RolloutBuffer 기반의 on-policy 알고리즘. 알고리즘 흐름 공부용으로 참고했음.

### `PPO_GAE.py`
PPO에 **Generalized Advantage Estimation(GAE)** 을 직접 구현해서 추가한 버전.
advantage 추정의 분산을 줄여 학습을 안정화시키는 기법인데, TD error부터 공부하면서 구현했음.

### `train_a.py`
첫 번째 학습 코드 시도. 환경(`RIPEnv`)이 `train` 파일 안에 인라인으로 정의되어 있고,
시리얼 읽기를 **별도 스레드**로 처리함. reward 함수는 아직 미정 상태(`reward = 0`).

### `train_b.py`
환경을 gymnasium `spaces` 기반으로 다듬음. reward 함수를 정의하기 시작.

### `train_c.py` / `train_d.py`
`PPO` → `PPO_GAE`로 교체. reward 함수를 계속 조정하던 시기.

### `train_d_manual.py`
action을 랜덤이 아닌 수동으로 넣어서 환경 자체가 제대로 작동하는지 테스트하던 파일.
환경 디버깅 용도로 step 함수, 시리얼 통신, 상태값 수신이 맞게 동작하는지 확인하기 위해 만들었음.

### `train_e.py`
PPO 코드 중 가장 완성된 버전. 환경을 별도 클래스로 분리하고 state 설계도 정리됨.
이 상태에서 DQN으로 전환 결정.

### `train_manual_action_test.py` / `train_manual_action_test_DQN.py`
PPO 포기 직전, 수동 action으로 모터 반응을 테스트하는 디버깅 파일들.
`_manual_action_test_DQN.py`는 DQN 코드 틀로 변경하면서 동작 여부를 확인하는 단계.

