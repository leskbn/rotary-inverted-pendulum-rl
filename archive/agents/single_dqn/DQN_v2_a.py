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

# from RIPEnv_DQN_a import RIPEnv

# from RIPEnv_DQN_b import RIPEnv
from RIPEnv_DQN_c import RIPEnv
from n_step_buffer import NStepReplayMemory

# ============================ #
#       1. Config & Setup      #
# ============================ #
ENV_NAME = "RIPEnv"
DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)

# 하이퍼파라미터
# BATCH_SIZE = 128
# GAMMA = 0.99
# EPS_START = 1.0
# EPS_END = 0.1
# EPS_DECAY = 140_000
# TAU = 0.005
# LR = 1e-4
# MEMORY_CAPACITY = 100_000
# NUM_EPISODES = 2000
# MAX_EP_STEPS = 1000
# NETWORK_SIZE = 128

BATCH_SIZE = 128
GAMMA = 0.99
EPS_START = 1.0
EPS_END = 0.1
EPS_DECAY = 400_000
TAU = 0.005
LR = 1e-4
MEMORY_CAPACITY = 200_000
NUM_EPISODES = 2000
MAX_EP_STEPS = 1000
NETWORK_SIZE = 128

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"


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
#      3. Replay Memory        #
# ============================ #
Transition = namedtuple("Transition", ("state", "action", "next_state", "reward"))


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
#        4. DQN Agent          #
# ============================ #
class DQNAgent:
    def __init__(self, env, policy_net, target_net, optimizer, memory):
        self.env = env
        self.policy_net = policy_net
        self.target_net = target_net
        self.optimizer = optimizer
        self.memory = memory
        self.steps_done = 0

    def select_action(self, state):
        eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(
            -1.0 * self.steps_done / EPS_DECAY
        )
        self.steps_done += 1
        if random.random() > eps_threshold:
            with torch.no_grad():
                return self.policy_net(state).max(1).indices.view(1, 1)
        else:
            return torch.tensor(
                [[self.env.action_space.sample()]], device=DEVICE, dtype=torch.long
            )

    def optimize_model(self):
        if len(self.memory) < BATCH_SIZE:
            return

        transitions = self.memory.sample(BATCH_SIZE)
        batch = Transition(*zip(*transitions))

        non_final_mask = torch.tensor(
            tuple(map(lambda s: s is not None, batch.next_state)),
            device=DEVICE,
            dtype=torch.bool,
        )
        non_final_next_states = torch.cat(
            [s for s in batch.next_state if s is not None]
        )
        state_batch = torch.cat(batch.state)
        action_batch = torch.cat(batch.action)
        reward_batch = torch.cat(batch.reward)

        state_action_values = self.policy_net(state_batch).gather(1, action_batch)

        next_state_values = torch.zeros(BATCH_SIZE, device=DEVICE)
        with torch.no_grad():
            next_state_values[non_final_mask] = (
                self.target_net(non_final_next_states).max(1).values
            )

        expected_q_values = reward_batch + (next_state_values * GAMMA)
        criterion = nn.SmoothL1Loss()
        loss = criterion(state_action_values, expected_q_values.unsqueeze(1))

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()

    def soft_update(self):
        target_params = self.target_net.state_dict()
        policy_params = self.policy_net.state_dict()
        for key in policy_params:
            target_params[key] = policy_params[key] * TAU + target_params[key] * (
                1.0 - TAU
            )
        self.target_net.load_state_dict(target_params)


# ============================ #
#        5. Main Train         #
# ============================ #
def main():
    env = RIPEnv(maxsteps=MAX_EP_STEPS)

    n_actions = env.action_space.n
    n_observations = env.observation_space.shape[0]

    policy_net = DQN(n_observations, n_actions).to(DEVICE)
    target_net = DQN(n_observations, n_actions).to(DEVICE)
    target_net.load_state_dict(policy_net.state_dict())

    optimizer = optim.AdamW(policy_net.parameters(), lr=LR, amsgrad=True)
    memory = ReplayMemory(MEMORY_CAPACITY)

    agent = DQNAgent(env, policy_net, target_net, optimizer, memory)
    rewards_per_episode = []
    # 모델 저장 경로 설정
    save_dir = os.path.join("DQN_preTrained", ENV_NAME)
    os.makedirs(save_dir, exist_ok=True)
    run_id = len(next(os.walk(save_dir))[2])
    checkpoint_path = os.path.join(save_dir, f"DQN_{ENV_NAME}_{run_id}.pth")
    print(f"모델 저장 경로: {checkpoint_path}")

    # 학습 루프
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
            (-1.0 * MAX_EP_STEPS * i_episode) / EPS_DECAY
        )
        print(f"\n[Episode {i_episode}], eps_threshold : {eps_threshold}")
        state = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        episode_reward = 0
        for t in count():
            action = agent.select_action(state)
            observation, reward, done = env.step(action.item())

            reward_tensor = torch.tensor([reward], device=DEVICE)

            next_state = (
                None
                if done
                else torch.tensor(
                    observation, dtype=torch.float32, device=DEVICE
                ).unsqueeze(0)
            )

            memory.push(state, action, next_state, reward_tensor)
            state = next_state

            agent.optimize_model()
            agent.soft_update()
            episode_reward += reward

            if done:
                break
        rewards_per_episode.append(episode_reward)
        print("------------------------")
        print(f"Episode {i_episode} finished after {t+1} steps ")
        print(
            f"total reward: {episode_reward}, reward mean per step: {episode_reward/MAX_EP_STEPS}"
        )
        print("------------------------")

        if i_episode % 10 == 0:
            torch.save(policy_net.state_dict(), checkpoint_path)
            print(f"Checkpoint 저장 완료: {checkpoint_path}")
    env.reset()


if __name__ == "__main__":
    main()
