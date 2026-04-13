import os
import math
import random
from collections import namedtuple, deque
from itertools import count

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import gymnasium as gym
import serial
import time
import matplotlib.pyplot as plt
import numpy as np

from RIPEnv_DQN_d import RIPEnv

# ============================ #
#       1. Config & Setup      #
# ============================ #
ENV_NAME = "RIPEnv"
DEVICE = torch.device("cpu")

# 하이퍼파라미터
BATCH_SIZE = 128
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.1
EPS_DECAY = 450_000
TAU = 0.005
LR = 1e-4
MEMORY_CAPACITY = 100_000
NUM_EPISODES = 2000
MAX_EP_STEPS = 1000
NETWORK_SIZE = 128
THRESHOLD_DEG = 156

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"


# ============================ #
#   2. MultiHead DQN Model     #
# ============================ #


class MultiHeadDQN(nn.Module):
    def __init__(self, n_observations, fine_action_dim, coarse_action_dim):
        super().__init__()

        self.fc1 = nn.Linear(n_observations, NETWORK_SIZE)
        self.fc2 = nn.Linear(NETWORK_SIZE, NETWORK_SIZE)
        # 두 헤드: fine control과 coarse control
        self.fine_head = nn.Linear(NETWORK_SIZE, fine_action_dim)
        self.coarse_head = nn.Linear(NETWORK_SIZE, coarse_action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        fine_q = self.fine_head(x)
        coarse_q = self.coarse_head(x)
        return fine_q, coarse_q


# ============================ #
# 3. 액션 매핑                  #
# ============================ #

fine_mapping = [-35, -25, -15, 0, 15, 25, 35]
coarse_mapping = [-80, -50, -20, 0, 20, 50, 80]


def map_fine_action(action_index):
    return fine_mapping[action_index]


def map_coarse_action(action_index):
    return coarse_mapping[action_index]


# ============================ #
#      4. Replay Memory        #
# ============================ #
# head_used 필드 추가: 'fine' 또는 'coarse'
Transition = namedtuple(
    "Transition", ("state", "action", "next_state", "reward", "head_used")
)


class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
        self.memory.append(Transition(*args))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


# ============================ #
#        5. DQN Agent         #
# ============================ #
# 최적화 시 각 헤드별 손실을 분리해 계산
class DQNAgent:
    def __init__(self, env, policy_net, target_net, optimizer, memory):
        self.env = env
        self.policy_net = policy_net
        self.target_net = target_net
        self.optimizer = optimizer
        self.memory = memory
        self.steps_done = 0
        self.threshold = np.cos(np.deg2rad(THRESHOLD_DEG))

    def select_action(self, state):
        eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(
            -self.steps_done / EPS_DECAY
        )
        self.steps_done += 1
        with torch.no_grad():
            cos_pend_angle = state[0, 1]
            # 현재 각도가 threshold 보다 높다면 fine head에서 출력
            if cos_pend_angle.item() < self.threshold:
                head_used = "fine"
                q_values, _ = self.policy_net(state)
                action_dim = len(fine_mapping)
            else:
                head_used = "coarse"
                _, q_values = self.policy_net(state)
                action_dim = len(coarse_mapping)

        if random.random() > eps_threshold:
            action_index = q_values.max(1)[1].view(1, 1)
        else:
            action_index = torch.tensor(
                [[random.randrange(action_dim)]], device=DEVICE, dtype=torch.long
            )
        return action_index, head_used

    def optimize_model(self):
        if len(self.memory) < BATCH_SIZE:
            return

        transitions = self.memory.sample(BATCH_SIZE)
        batch = Transition(*zip(*transitions))

        # 각 배치 텐서 결합
        batch_state = torch.cat(batch.state)  # (BATCH_SIZE, n_observations)
        batch_action = torch.cat(batch.action)  # (BATCH_SIZE, 1)
        batch_reward = torch.cat(batch.reward)  # (BATCH_SIZE,)

        # 각 head에 해당하는 인덱스 분리
        fine_indices = [i for i, head in enumerate(batch.head_used) if head == "fine"]
        coarse_indices = [
            i for i, head in enumerate(batch.head_used) if head == "coarse"
        ]

        fine_loss = 0
        coarse_loss = 0

        # --- Fine Head에 대한 처리 ---
        if fine_indices:
            # 인덱스 텐서로 변환
            fine_idx_tensor = torch.tensor(
                fine_indices, device=DEVICE, dtype=torch.long
            )
            fine_states = batch_state.index_select(0, fine_idx_tensor)
            fine_actions = batch_action.index_select(0, fine_idx_tensor)
            fine_rewards = batch_reward.index_select(0, fine_idx_tensor)

            # 정책 네트워크를 통해 fine head Q값 계산
            fine_q, _ = self.policy_net(fine_states)
            chosen_fine_q = fine_q.gather(1, fine_actions)

            # fine head에 해당하는 non-terminal 샘플 인덱스를 구함
            fine_valid_indices = [
                i for i in fine_indices if batch.next_state[i] is not None
            ]

            # Target Q값 계산
            target_fine_q = torch.zeros(len(fine_indices), device=DEVICE)
            if fine_valid_indices:
                non_final_fine_states = torch.cat(
                    [batch.next_state[i] for i in fine_valid_indices], dim=0
                )
                # target 네트워크의 fine head 호출
                computed_fine = self.target_net(non_final_fine_states)[0].max(1)[0]
                j = 0
                for rel_idx in range(len(fine_indices)):
                    # 만약 해당 fine 경험이 non-terminal이면, computed_fine 값을 대입
                    if fine_indices[rel_idx] in fine_valid_indices:
                        target_fine_q[rel_idx] = computed_fine[j]
                        j += 1
                    else:
                        target_fine_q[rel_idx] = 0.0
            expected_fine_q = fine_rewards + GAMMA * target_fine_q
            fine_loss = F.mse_loss(chosen_fine_q, expected_fine_q.unsqueeze(1))

        # --- Coarse Head에 대한 처리 ---
        if coarse_indices:
            coarse_idx_tensor = torch.tensor(
                coarse_indices, device=DEVICE, dtype=torch.long
            )
            coarse_states = batch_state.index_select(0, coarse_idx_tensor)
            coarse_actions = batch_action.index_select(0, coarse_idx_tensor)
            coarse_rewards = batch_reward.index_select(0, coarse_idx_tensor)

            _, coarse_q = self.policy_net(coarse_states)
            chosen_coarse_q = coarse_q.gather(1, coarse_actions)

            coarse_valid_indices = [
                i for i in coarse_indices if batch.next_state[i] is not None
            ]

            target_coarse_q = torch.zeros(len(coarse_indices), device=DEVICE)
            if coarse_valid_indices:
                coarse_valid_rel_idx = [
                    coarse_indices.index(i) for i in coarse_valid_indices
                ]
                non_final_coarse_states = torch.cat(
                    [batch.next_state[i] for i in coarse_valid_indices], dim=0
                )
                computed_coarse = self.target_net(non_final_coarse_states)[1].max(1)[0]
                j = 0
                for rel_idx in range(len(coarse_indices)):
                    if coarse_indices[rel_idx] in coarse_valid_indices:
                        target_coarse_q[rel_idx] = computed_coarse[j]
                        j += 1
                    else:
                        target_coarse_q[rel_idx] = 0.0
            expected_coarse_q = coarse_rewards + GAMMA * target_coarse_q
            coarse_loss = F.mse_loss(chosen_coarse_q, expected_coarse_q.unsqueeze(1))

        loss = fine_loss + coarse_loss
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()

    def soft_update(self):
        target_params = self.target_net.state_dict()
        policy_params = self.policy_net.state_dict()
        for key in policy_params:
            # in-place 연산 사용: target = (1-τ)*target + τ*policy
            target_params[key].data.mul_(1.0 - TAU).add_(TAU * policy_params[key].data)
        self.target_net.load_state_dict(target_params)


# ============================ #
#         6. Main Train       #
# ============================ #
def main():
    env = RIPEnv(maxsteps=MAX_EP_STEPS)
    n_observations = env.observation_space.shape[0]

    fine_action_dim = len(fine_mapping)
    coarse_action_dim = len(coarse_mapping)

    # 정책 네트워크와 타겟 네트워크 생성 (멀티헤드)
    policy_net = MultiHeadDQN(n_observations, fine_action_dim, coarse_action_dim).to(
        DEVICE
    )
    target_net = MultiHeadDQN(n_observations, fine_action_dim, coarse_action_dim).to(
        DEVICE
    )
    target_net.load_state_dict(policy_net.state_dict())

    optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
    memory = ReplayMemory(MEMORY_CAPACITY)
    agent = DQNAgent(env, policy_net, target_net, optimizer, memory)

    rewards_per_episode = []

    # 모델 저장 경로 설정
    save_dir = os.path.join("DQN_preTrained/multi-head", ENV_NAME)
    os.makedirs(save_dir, exist_ok=True)
    run_id = len(next(os.walk(save_dir))[2])
    checkpoint_path = os.path.join(save_dir, f"Multi-Head_DQN_{ENV_NAME}_{run_id}.pth")
    print(f"모델 저장 경로: {checkpoint_path}")

    while True:
        user_input = input("Enter 'o' to start : ")
        if user_input.strip() == "o":
            env.ser.write(b"o\n")
            time.sleep(0.05)
            print("Sent 'o' to Arduino. Exiting loop.")
            break

    for i_episode in range(NUM_EPISODES):
        state = env.reset()
        eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(
            -(MAX_EP_STEPS * i_episode) / EPS_DECAY
        )
        print(f"\n[Episode {i_episode}], eps_threshold: {eps_threshold}")
        state = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        episode_reward = 0

        for t in count():

            step_start = time.time()  # 스텝 시작 시간 기록
            action, head_used = agent.select_action(state)
            # 선택한 헤드에 따라 별도의 액션 적용
            if head_used == "fine":
                actual_action = map_fine_action(action.item())
            else:
                actual_action = map_coarse_action(action.item())

            observation, reward, done = env.step(actual_action)
            reward_tensor = torch.tensor([reward], device=DEVICE, dtype=torch.float32)

            next_state = None
            if not done:
                next_state = torch.tensor(
                    observation, dtype=torch.float32, device=DEVICE
                ).unsqueeze(0)

            memory.push(state, action, next_state, reward_tensor, head_used)
            state = next_state if next_state is not None else state

            agent.optimize_model()
            agent.soft_update()

            episode_reward += reward
            step_end = time.time()  # 스텝 종료 시간 기록

            etime = step_end - step_start
            print("step time : " + str(etime))

            if done:
                break

        rewards_per_episode.append(episode_reward)
        print("-" * 40)
        print(f"Episode {i_episode} finished after {t+1} steps")
        print(
            f"Total reward: {episode_reward}, Mean reward per step: {episode_reward / MAX_EP_STEPS}"
        )
        print("-" * 40)

        if i_episode % 10 == 0:
            torch.save(policy_net.state_dict(), checkpoint_path)
            print(f"Checkpoint 저장 완료: {checkpoint_path}")

    env.reset()


if __name__ == "__main__":
    main()
