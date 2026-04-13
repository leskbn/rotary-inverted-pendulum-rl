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
import numpy as np

from threading import Thread, Event, Lock
from queue import Queue


from RIPEnv_DQN_g import RIPEnv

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
EPS_DECAY = 140_000
TAU = 0.005
LR = 1e-4
MEMORY_CAPACITY = 100_000
NUM_EPISODES = 5000
MAX_EP_STEPS = 1000
NETWORK_SIZE = 128
THRESHOLD_DEG = 170
COS_THRESHOLD = np.cos(np.deg2rad(THRESHOLD_DEG))
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

balance_mapping = [-35, -25, -15, 0, 15, 25, 35]
swingup_mapping = [-80, -50, -20, 0, 20, 50, 80]


# ============================ #
#         2. DQN Model         #
# ============================ #
class DQN(nn.Module):
    def __init__(self, n_observations, n_actions):
        super().__init__()
        self.fc1 = nn.Linear(n_observations, NETWORK_SIZE)
        self.fc2 = nn.Linear(NETWORK_SIZE, NETWORK_SIZE)
        self.fc3 = nn.Linear(NETWORK_SIZE, n_actions)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# ============================ #
#        5. Main Train         #
# ============================ #
def main():
    env = RIPEnv(maxsteps=MAX_EP_STEPS)
    n_actions = env.action_space.n
    n_obs = env.observation_space.shape[0]

    run_id_s = 9
    run_id_b = run_id_s

    # 모델 저장 경로 설정
    save_dir = os.path.join("MA_DQN_preTrained", ENV_NAME)
    save_dir_s = os.path.join(save_dir, "Swingup_Agent")
    save_dir_b = os.path.join(save_dir, "Balance_Agent")

    swingup_path = os.path.join(save_dir_s, f"Swingup_DQN_{ENV_NAME}_{run_id_s}.pth")
    balance_path = os.path.join(save_dir_b, f"Balance_DQN_{ENV_NAME}_{run_id_b}.pth")

    # 스윙업 에이전트
    policy_net_swingup = DQN(n_obs, len(swingup_mapping)).to(DEVICE)
    policy_net_swingup.load_state_dict(torch.load(swingup_path))
    policy_net_swingup.eval()
    # 밸런스 에이전트
    policy_net_balance = DQN(n_obs, len(balance_mapping)).to(DEVICE)
    policy_net_balance.load_state_dict(torch.load(balance_path))
    policy_net_balance.eval()
    NUM_TEST_EPISODES = 10

    # 학습 루프
    while True:
        user_input = input("Enter 'o' to start : ")
        if user_input.strip() == "o":
            env.ser.write(b"o\n")
            time.sleep(0.05)
            print("Sent 'o' to Arduino. Exiting loop.")
            break

    for i_episode in range(NUM_TEST_EPISODES):
        state = env.reset()
        state = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        episode_reward = 0

        for t in count():
            # 에이전트 선택: state의 두번째 요소(pendulum cos)가 일정 값보다 작으면 밸런스
            # 아니면 스윙업 에이전트 사용
            # step_start_time = time.time()

            state_np = state.numpy()[0]
            if state_np[1] < COS_THRESHOLD:
                mapping = balance_mapping
                with torch.no_grad():
                    action = policy_net_balance(state).max(1).indices.view(1, 1)
            else:
                mapping = swingup_mapping
                with torch.no_grad():
                    action = policy_net_swingup(state).max(1).indices.view(1, 1)

            actual_action = mapping[action.item()]
            # actual_action = mapping[3]

            obs, done = env.step(actual_action)

            if state_np[1] >= COS_THRESHOLD:
                reward = -obs[1] - 0.1 * (obs[3]) ** 2
            else:
                reward = -obs[1] - (obs[3]) ** 2 + 0.1 * (obs[4])

            reward_tensor = torch.tensor([reward], device=DEVICE)

            next_state = (
                None
                if done
                else torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            )

            state = next_state if next_state is not None else state

            episode_reward += reward
            if done:
                break
        print("------------------------")
        print(f"Episode {i_episode} finished after {t+1} steps ")
        print(
            f"total reward: {episode_reward}, reward mean per step: {episode_reward/MAX_EP_STEPS}"
        )
        print("------------------------")

    env.reset()


if __name__ == "__main__":
    main()
