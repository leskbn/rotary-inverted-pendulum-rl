# Rotary Inverted Pendulum — RL 실험 기록

실제 하드웨어로 제작한 Rotary Inverted Pendulum(RIP)을 강화학습으로 제어하는 실험 프로젝트.
시뮬레이터 없이 처음부터 실물 환경에서 학습을 돌렸음.

swing-up(바닥에서 위로 올리기)과 balancing(세운 상태 유지)을 동시에 해결하는 게 목표.

---

## 하드웨어

- 모터: 서보 모터 (PWM으로 토크 제어)
- 엔코더: 모터/펜듈럼 각도 측정 (풀업 저항 회로)
- 슬립링: 모터 회전 시 엔코더 케이블 꼬임 방지
- 제어: Arduino → 시리얼 통신으로 Python과 연결

---

## 프로젝트 구조

```
agents/           ← 최종 에이전트 버전들 (접근 방식별)
  01_single_dqn/  ← 단일 DQN
  02_two_dqn/     ← 에이전트 분리 (swing-up / balance)
  03_multi_head_dqn/ ← 공유 backbone + 두 출력 헤드
  04_ma_dqn/      ← 비동기 학습 스레드 + 버그 수정 (최종)

environments/     ← RIP 환경 클래스 (v1~v4)
arduino/          ← 아두이노 코드 (모터 제어, 엔코더)
utils/            ← N-step replay buffer 등 유틸리티

archive/          ← 개발 과정에서 거쳐간 모든 파일
```

---

## 접근 방식 흐름

**PPO** → 코드만 작성, 실제 학습은 하지 않음. on-policy라 실제 하드웨어에서 샘플 효율이 너무 낮을 것으로 판단.

**Single DQN** → 하나의 action space로 swing-up + balancing을 모두 커버하려 했으나, 두 태스크가 요구하는 PWM 크기가 너무 달라서 한계.

**Two DQN** → swing-up / balance 에이전트를 완전히 분리. 방향은 맞았지만 두 네트워크가 같은 물리 시스템을 보면서 표현을 공유하지 않아 비효율적.

**Multi-Head DQN** → 하나의 backbone에 두 출력 헤드. 두 헤드 간 gradient 간섭 문제와 swing-up 중 fine head 미학습 문제 발생.

**MA DQN** → 별도 네트워크로 돌아가되 비동기 학습 스레드 도입. 하드코딩 버그 수정(MA_DQN_d → e), 에이전트 전환 조건 개선. **최종 버전.**

---

## 환경 (environments/)

시리얼 통신 방식이 텍스트 → 바이너리로 발전했음.

| 파일 | 통신 방식 | 주요 변경 |
|------|-----------|-----------|
| v1_rip_env.py | 텍스트 | 기본 구현 |
| v2_rip_env.py | 텍스트 | 모터 각도 제거 |
| v3_rip_env.py | 텍스트 | 각가속도 추가 |
| v4_rip_env.py | 바이너리 struct | 25ms 타임스텝, 안정적인 reset 감지 (최종) |

자세한 흐름은 [archive/](archive/README.md) 참고.
하드웨어 문제와 해결 과정은 [archive/HARDWARE.md](archive/HARDWARE.md) 참고.
