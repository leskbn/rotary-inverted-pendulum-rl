# MA DQN

Two DQN 구조로 돌아가되, **비동기 학습 스레드**를 추가한 버전들.
메인 루프는 빠르게 환경과 상호작용하고, 네트워크 학습은 별도 스레드에서 Queue를 통해 병렬로 처리.

## 파일 흐름

### `MA_DQN.py`
최초 구현. Two DQN과 동일한 구조에서 시작. 학습은 메인 루프에서 동기적으로 처리 (스레드 없음).

### `MA_DQN_a.py`
epsilon 값을 매 에피소드마다 출력하는 디버깅 코드 추가.
학습 진행 상황을 눈으로 확인하기 위한 용도.

### `MA_DQN_b.py`
**`AgentLearnerThread` 도입** — 처음으로 학습을 별도 스레드로 분리.
Queue에 학습 요청을 넣으면 스레드가 비동기로 처리.
코드 규모가 가장 크게 늘어난 버전(440줄).

### `MA_DQN_b_w_graph.py`
`MA_DQN_b`에 `pyqtgraph` 실시간 시각화를 추가한 버전.
reward 곡선을 실시간으로 보면서 학습 진행을 모니터링.

### `MA_DQN_c.py`
스레드 구조를 유지하면서 코드 정리. `Lock`을 추가해 네트워크 파라미터 접근 시 thread-safety 확보.

### `MA_DQN_d.py`
**치명적인 버그 포함.** 테스트 중에 action을 하드코딩해뒀던 코드를 실수로 그대로 두고 학습을 돌린 것:
```python
actual_action = mapping[3]  # 항상 PWM=0만 전송됨
```
에이전트가 어떤 action을 선택해도 실제로는 항상 PWM=0이 나가고 있었음.
이 상태로 학습이 돌아간 버전 — 의미 있는 결과가 나올 수 없었음.

### `MA_DQN_d_load_model.py`
`MA_DQN_d`에서 저장된 모델을 불러와 이어서 학습하거나 테스트하기 위한 버전.

### `MA_DQN_e.py`
하드코딩 버그 수정 (`mapping[action.item()]`).
에이전트 전환 조건에 **각속도 임계값** 추가 — 각도는 맞아도 여전히 빠르게 움직이면 balance agent로 전환되지 않도록.
reward에 **gain 분기** 추가 — 목표 각도 근처에서는 gain을 높여 더 안정적으로 수렴하도록.
→ [agents/04_ma_dqn](../../../agents/04_ma_dqn/)에 올라간 파일.

### `MA_DQN_graph_test.py` / `MA_DQN_graph_test_a.py` / `MA_DQN_graph_test_b.py`
`pyqtgraph` 실시간 시각화 실험 버전들. reward와 epsilon을 실시간으로 플롯.
- `graph_test.py`: 기본 그래프
- `graph_test_a.py`: 그래프 항목 추가 (스텝별 reward 등)
- `graph_test_b.py`: 윈도우 레이아웃 개선

### `MA_DQN_model_test.py`
학습된 모델을 로드해서 실제 환경에서 inference만 수행하는 파일. 학습 코드 없이 테스트 전용.
