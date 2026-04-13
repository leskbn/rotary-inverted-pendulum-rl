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
from RIPEnv_DQN_a import RIPEnv
import numpy as np

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

ENV_NAME = "RIPEnv"
run_id = 1
NETWORK_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

THRESHOLD_DEG = 156
THRESHOLD = np.cos(np.deg2rad(THRESHOLD_DEG))


# DQN 모델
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


# 환경 생성
from RIPEnv_DQN_d import RIPEnv

env = RIPEnv(maxsteps=500)
state = env.reset()
n_observations = len(state)
fine_mapping = [-35, -25, -15, 0, 15, 25, 35]
coarse_mapping = [-80, -50, -20, 0, 20, 50, 80]

fine_action_dim = len(fine_mapping)
coarse_action_dim = len(coarse_mapping)
save_dir = os.path.join("DQN_preTrained/multi-head", ENV_NAME)
checkpoint_path = os.path.join(save_dir, f"Multi-Head_DQN_{ENV_NAME}_{run_id}.pth")

# 모델 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
n_observations = env.observation_space.shape[0]
n_actions = env.action_space.n

policy_net = MultiHeadDQN(n_observations, fine_action_dim, coarse_action_dim).to(DEVICE)
policy_net.load_state_dict(torch.load(checkpoint_path, map_location=device))
policy_net.eval()


def map_fine_action(action_index):
    return fine_mapping[action_index]


def map_coarse_action(action_index):
    print(coarse_mapping[action_index])
    return coarse_mapping[action_index]


def select_action(state):
    with torch.no_grad():
        # state: shape (1, n_observations)
        angle = state[0, 1]  # 각도가 state[0,1]에 있다고 가정
        fine_q, coarse_q = policy_net(state)
        if angle.item() < THRESHOLD:
            head_used = "fine"
            action_index = fine_q.max(1)[1].view(1, 1)
        else:
            head_used = "coarse"
            print(angle)
            action_index = coarse_q.max(1)[1].view(1, 1)
    return action_index, head_used


# 테스트 에피소드 실행
NUM_TEST_EPISODES = 10
MAX_EP_STEPS = 1000

# 시작 전 Arduino로 시작 신호 전송 (필요시)
while True:
    user_input = input("Enter 'o' to start: ")
    if user_input.strip() == "o":
        env.ser.write(b"o\n")
        time.sleep(0.05)
        print("Sent 'o' to Arduino. Exiting start loop.")
        break

for ep in range(NUM_TEST_EPISODES):
    print(f"\n[ 테스트 에피소드 {ep+1} 시작 ]")
    state = env.reset()
    # state를 tensor로 변환 (모양: (1, n_observations))
    state = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)

    ep_total_reward = 0
    for t in range(MAX_EP_STEPS):
        action, head_used = select_action(state)
        # 선택한 헤드에 따라 실제 액션 매핑 적용
        if head_used == "fine":
            actual_action = map_fine_action(action.item())
        else:
            actual_action = map_coarse_action(action.item())

        # 실제 환경에 액션 적용 (actual_action을 전달)
        next_state, reward, done = env.step(actual_action)
        ep_total_reward += reward

        # 다음 상태를 tensor로 변환
        next_state = torch.tensor(
            next_state, dtype=torch.float32, device=DEVICE
        ).unsqueeze(0)
        state = next_state

        if done:
            break

    print(f"에피소드 {ep+1} 총 리워드: {ep_total_reward:.2f}")

env.close()
