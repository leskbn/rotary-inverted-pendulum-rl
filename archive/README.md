# Archive

개발 과정에서 거쳐간 모든 파일들을 보존한 폴더.
각 에이전트/환경 폴더마다 README에 파일별 흐름을 정리해뒀음.

---

## 전체 개발 흐름

### PPO (3월 초 — 코드만, 실제 학습은 안 함)

하드웨어 셋업과 병행하면서 PPO 코드를 먼저 작성했음.
Gymnasium 인터페이스를 참고해서 환경을 구성하고, 세미나 준비하면서 GAE도 공부했음.
코드는 있었지만 실제로 RIP에서 돌려보진 않았음.

---

### Single DQN (3월 말)

DQN으로 바꾸면서 PyTorch 공식 DQN 코드를 기반으로 RIP 환경에 맞게 수정했음.
처음에 참고한 다른 코드는 CartPole에서도 학습이 안 돼서 (이유 불명),
PyTorch 튜토리얼 코드로 갈아탄 것.

state는 모터 각도, 모터 각속도, 펜듈럼 각도(cos/sin), 펜듈럼 각속도 6차원.
action space는 `[-200, -100, -50, 0, 50, 100, 200]` 7단계 PWM.

학습을 돌려보니 막대가 빠르게 회전만 하는 문제가 계속 생겼음.
epsilon decay 조정, 각속도 패널티 가중치 증가 등 여러 시도를 했는데
결국 문제는 swing-up이랑 balancing에서 필요한 PWM 크기가 너무 다르다는 것이었음.
- swing-up: 에너지를 빠르게 공급해야 하니까 큰 PWM 필요
- balancing: 섬세하게 균형 잡아야 하니까 작은 PWM 필요

하나의 action space로 이 둘을 동시에 커버하기가 어렵다고 판단해서
두 태스크를 아예 분리하는 방향으로 전환.

비교 테스트에서 흥미로운 결과도 있었음.
모터 각도를 state에 포함하는 것과 제외하는 것을 비교했을 때,
모터 각도를 제외한 쪽이 오히려 더 안정적으로 학습됐음.
어떤 모터 각도에서도 펜듈럼 각도와 각속도에 따라서만 행동하면 된다는 판단으로,
이후 버전부터 모터 각도를 state에서 제거함.

---

### Two DQN (4월 초)

swing-up 전용 에이전트와 balancing 전용 에이전트를 완전히 분리.
`cos(pend_angle) < cos(156°)` 조건으로 현재 어느 모드인지 판단해서 에이전트를 전환.

각 에이전트가 독립적인 replay memory와 network를 갖고,
자기가 활성화된 스텝에서만 학습하도록 구성했음.

에이전트를 분리한 것 자체는 맞는 방향이었는데,
두 네트워크가 같은 물리 시스템을 보면서 공유하는 표현이 전혀 없어서 비효율적이라는 생각이 들었음.
backbone을 공유하면 더 효율적으로 학습할 수 있을 것 같아서 Multi-Head DQN을 시도.

---

### Multi-Head DQN

하나의 네트워크에 두 개의 출력 헤드를 붙이는 구조.
backbone(FC 128→128)은 물리 시스템의 공통 특징을 학습하고,
fine head는 balancing용 작은 PWM, coarse head는 swing-up용 큰 PWM을 담당.

replay memory에 `head_used` 필드를 추가해서 어떤 헤드를 썼는지 기록하고,
학습 시 fine/coarse 샘플을 분리해 각 헤드의 loss를 독립적으로 계산했음.

실제로 돌려보니 두 헤드 간 gradient 간섭 문제가 있었음.
swing-up 중에는 fine head가 전혀 사용되지 않아 fine head 학습이 거의 안 된 것.
구조 복잡도에 비해 Two DQN보다 학습 안정성이 크게 나아지지 않아서
다시 별도 네트워크로 돌아가되, 대신 비동기 학습 스레드를 붙이는 방향으로 전환.

---

### MA DQN

Two DQN의 "별도 네트워크" 아이디어를 유지하면서 **비동기 학습 스레드** 도입.
실제 환경과 상호작용하는 메인 루프는 빠르게 유지하고,
`optimize_model()`은 별도 스레드에서 Queue를 통해 병렬로 처리.

그리고 개발 과정에서 치명적인 버그도 발견됨.
MA_DQN_d에서 `actual_action = mapping[3]` — 항상 PWM=0을 내도록 하드코딩되어 있었던 것.
테스트용으로 잠깐 고정해둔 코드를 실수로 그대로 학습을 돌린 것이었는데,
MA_DQN_e에서 `mapping[action.item()]`으로 수정하면서 해결.

에이전트 전환 조건도 개선했음.
각도 조건만으로는 막대가 빠르게 움직이는 상태에서도 balance agent로 전환되는 오작동이 있어서,
각속도 조건(`abs(pend_speed) < 0.5`)을 추가해 안정적인 상태에서만 전환되도록 수정.

---

## 폴더 구조

```
archive/
├── agents/
│   ├── ppo/              ← PPO, PPO_GAE, train_a~e
│   ├── single_dqn/       ← DQN, DQN_GYM, DQN_v2, DQN_v2_a
│   ├── two_dqn/          ← Two_DQN, RIPEnv_two_DQN
│   ├── multi_head_dqn/   ← Multi_Head_DQN ~ b, graph 버전들, c2f_dqn, TEST
│   └── ma_dqn/           ← MA_DQN ~ e, graph_test 버전들, model_test, load_model
└── environments/         ← RIPEnv_DQN.py ~ g (텍스트 통신 → 바이너리 통신으로 진화)
```

각 폴더의 README에서 파일별 변경 내용과 이유를 확인할 수 있음.
