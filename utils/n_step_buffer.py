import random
import torch
from collections import deque, namedtuple

# 단일 전이를 나타내는 Transition 튜플 (state, action, next_state, reward)
Transition = namedtuple("Transition", ("state", "action", "next_state", "reward"))


class NStepReplayMemory:
    def __init__(self, capacity, n_step, gamma):
        """
        capacity: 메모리 최대 크기
        n_step: 몇 스텝의 누적 보상을 계산할지
        gamma: 할인율
        """
        self.capacity = capacity
        self.memory = deque(maxlen=capacity)
        self.n_step = n_step
        self.gamma = gamma
        self.n_step_buffer = deque(maxlen=n_step)

    def push(self, state, action, next_state, reward):
        """
        새로운 단일 전이를 n_step_buffer에 추가.
        만약 n_step_buffer가 n_step 전이를 모으면, 누적 보상 R을 계산하여
        하나의 n‑step 전이(Transition)를 메모리에 저장
        """
        # 새 전이 생성 및 버퍼에 추가
        transition = Transition(state, action, next_state, reward)
        self.n_step_buffer.append(transition)

        # n 스텝 전이가 모이면 누적 보상 계산 후 메모리에 저장
        if len(self.n_step_buffer) == self.n_step:
            R = 0.0
            # n 스텝 동안의 누적 보상 계산: R = r_t + γ r_{t+1} + ... + γ^(n-1) r_{t+n-1}
            for i, trans in enumerate(self.n_step_buffer):
                r = (
                    trans.reward.item()
                    if isinstance(trans.reward, torch.Tensor)
                    else trans.reward
                )
                R += (self.gamma**i) * r

            # n-step 전이: 첫 상태, 첫 행동, 마지막 전이의 next_state, 누적 보상 R
            n_step_transition = Transition(
                self.n_step_buffer[0].state,
                self.n_step_buffer[0].action,
                self.n_step_buffer[-1].next_state,
                torch.tensor([R], dtype=torch.float32, device=state.device),
            )
            self.memory.append(n_step_transition)
            #가장 오래된 전이 제거
            self.n_step_buffer.popleft()

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

    def reset(self):
        self.n_step_buffer.clear()
