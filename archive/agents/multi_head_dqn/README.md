# Multi-Head DQN

하나의 네트워크에 두 개의 출력 헤드를 달아서,
backbone은 공유하되 fine(balancing)과 coarse(swing-up) 제어를 각 헤드가 담당하게 만든 시도.
Two DQN에서 "두 네트워크가 같은 물리 시스템을 보면서 왜 표현을 공유 못 하나"는 생각에서 출발.

## 파일 흐름

### `Multi_Head_DQN.py`
Multi-Head DQN 최초 구현. epsilon을 **에피소드 단위**로 감소시키는 방식이었는데,
에피소드 길이에 따라 exploration이 불규칙해지는 문제가 있었음.

### `Multi_Head_DQN_a.py`
epsilon 계산을 **스텝 단위**로 변경. reward 함수 조정.

### `Multi_Head_DQN_b.py`
최종적으로 사용한 버전. 스텝 시간 측정 코드 추가 (`step_start` / `step_end`).
→ [agents/03_multi_head_dqn](../../../agents/03_multi_head_dqn/)에 올라간 파일.

### `c2f_dqn.py`
Multi-Head 이전에 실험한 **Coarse-to-Fine DQN**.
coarse action으로 큰 방향을 먼저 결정하고, 그 다음 fine action으로 세밀하게 조정하는 2단계 방식.
구현이 복잡해서 Multi-Head 방식으로 대체했음.

### `Multi_Head_DQN_graph.py` / `Multi_Head_DQN_graph_b.py` / `Multi_Head_DQN_graph_nowindow.py`
학습 중 reward를 **실시간으로 시각화**하기 위해 `pyqtgraph`를 추가한 버전들.
숫자만 보다가 그래프로 보니 학습 흐름을 파악하기 훨씬 편해서 이후 버전들에도 계속 유지됨.
- `graph.py`: 기본 실시간 그래프
- `graph_b.py`: 그래프 레이아웃 개선
- `graph_nowindow.py`: 별도 창 없이 터미널에서 출력

### `multi_head_DQN_TEST.py`
학습된 모델을 로드해서 실제 환경에서 테스트만 하는 파일. inference 전용.

## 한계

구조 자체는 합리적이었는데 실제로 돌려보니 두 헤드 사이의 **gradient 간섭** 문제가 있었음.
swing-up 중에는 fine head가 거의 사용되지 않아 fine head 파라미터가 제대로 학습되지 않는 문제도 있었음.
복잡도에 비해 Two DQN보다 학습 안정성이 크게 나아지지 않아서,
다시 별도 네트워크로 돌아가되 **비동기 학습 스레드**를 추가하는 방향인 **MA DQN**으로 전환.
