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
#      3. Replay Memory        #
# ============================ #
Transition = namedtuple(
    "Transition", ("state", "action", "next_state", "reward", "agent_type")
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
#        4. DQN Agent          #
# ============================ #
class DQNAgent:
    def __init__(self, env, policy_net, target_net, optimizer, memory, agent_type):
        self.env = env
        self.policy_net = policy_net
        self.target_net = target_net
        self.optimizer = optimizer
        self.memory = memory
        self.agent_type = agent_type  # "swingup" 또는 "balance"
        self.steps_done = 0
        self.network_lock = Lock()

    def select_action(self, state):
        eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(
            -1.0 * self.steps_done / EPS_DECAY
        )
        self.steps_done += 1
        if random.random() > eps_threshold:
            with self.network_lock:
                with torch.no_grad():
                    q_values = self.policy_net(state)
                    action = q_values.max(1)[1].view(1, 1)
        else:
            if self.agent_type == "swingup":
                action = torch.tensor(
                    [[random.randrange(len(swingup_mapping))]],
                    device=DEVICE,
                    dtype=torch.long,
                )
            else:
                action = torch.tensor(
                    [[random.randrange(len(balance_mapping))]],
                    device=DEVICE,
                    dtype=torch.long,
                )
        return action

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
        ).to(DEVICE)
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


class AgentLearnerThread:
    def __init__(self, agent):
        self.agent = agent
        self.queue = Queue()
        self.thread = Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while True:
            _ = self.queue.get()
            self.agent.optimize_model()
            self.agent.soft_update()

    def request_learn(self):
        self.queue.put(1)


# ============================ #
#        5. Main Train         #
# ============================ #
def main():
    env = RIPEnv(maxsteps=MAX_EP_STEPS)
    n_actions = env.action_space.n
    n_obs = env.observation_space.shape[0]
    load_id_s = 0
    load_id_b = 0
    # 모델 저장 경로 설정
    save_dir = os.path.join("MA_DQN_preTrained", ENV_NAME)
    os.makedirs(save_dir, exist_ok=True)
    save_dir_s = os.path.join(save_dir, "Swingup_Agent")
    os.makedirs(save_dir_s, exist_ok=True)
    save_dir_b = os.path.join(save_dir, "Balance_Agent")
    os.makedirs(save_dir_b, exist_ok=True)
    run_id_s = len(next(os.walk(save_dir_s))[2])
    run_id_b = len(next(os.walk(save_dir_b))[2])

    swingup_path = os.path.join(save_dir_s, f"Swingup_DQN_{ENV_NAME}_{run_id_s}.pth")

    balance_path = os.path.join(save_dir_b, f"Balance_DQN_{ENV_NAME}_{run_id_b}.pth")

    swingup_load_path = os.path.join(
        save_dir_s, f"Swingup_DQN_{ENV_NAME}_{load_id_s}.pth"
    )
    balance_load_path = os.path.join(
        save_dir_b, f"Balance_DQN_{ENV_NAME}_{load_id_b}.pth"
    )

    # 스윙업 에이전트
    policy_net_swingup = DQN(n_obs, len(swingup_mapping)).to(DEVICE)
    policy_net_swingup.load_state_dict(swingup_load_path)
    target_net_swingup = DQN(n_obs, len(swingup_mapping)).to(DEVICE)
    target_net_swingup.load_state_dict(swingup_load_path)
    optimizer_swingup = optim.AdamW(
        policy_net_swingup.parameters(), lr=LR, amsgrad=True
    )
    memory_swingup = ReplayMemory(MEMORY_CAPACITY)
    agent_swingup = DQNAgent(
        env,
        policy_net_swingup,
        target_net_swingup,
        optimizer_swingup,
        memory_swingup,
        "swingup",
    )

    # 밸런스 에이전트
    policy_net_balance = DQN(n_obs, len(balance_mapping)).to(DEVICE)
    policy_net_balance.load_state_dict(balance_load_path)
    target_net_balance = DQN(n_obs, len(balance_mapping)).to(DEVICE)
    target_net_balance.load_state_dict(balance_load_path)
    optimizer_balance = optim.AdamW(
        policy_net_balance.parameters(), lr=LR, amsgrad=True
    )
    memory_balance = ReplayMemory(MEMORY_CAPACITY)
    agent_balance = DQNAgent(
        env,
        policy_net_balance,
        target_net_balance,
        optimizer_balance,
        memory_balance,
        "balance",
    )
    swingup_learner = AgentLearnerThread(agent_swingup)
    balance_learner = AgentLearnerThread(agent_balance)

    rewards_per_episode = []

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
        state = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        episode_reward = 0
        print(
            "swingup agent epsilon : "
            + str(
                EPS_END
                + (EPS_START - EPS_END)
                * math.exp(-1.0 * agent_swingup.steps_done / EPS_DECAY)
            )
        )
        print(
            "balance agent epsilon : "
            + str(
                EPS_END
                + (EPS_START - EPS_END)
                * math.exp(-1.0 * agent_balance.steps_done / EPS_DECAY)
            )
        )
        for t in count():
            # 에이전트 선택: state의 두번째 요소(pendulum cos)가 일정 값보다 작으면 밸런스
            # 아니면 스윙업 에이전트 사용
            # step_start_time = time.time()

            state_np = state.numpy()[0]
            if state_np[1] < COS_THRESHOLD:
                agent = agent_balance
                mapping = balance_mapping
            else:
                agent = agent_swingup
                mapping = swingup_mapping

            action = agent.select_action(state)

            actual_action = mapping[action.item()]

            obs, done = env.step(actual_action)

            if agent.agent_type == "swingup":
                reward = -obs[1] - 0.1 * (obs[3]) ** 2
            else:
                reward = -obs[1] - (obs[3]) ** 2 + 0.1 * (obs[4])

            reward_tensor = torch.tensor([reward], device=DEVICE)

            next_state = (
                None
                if done
                else torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            )

            agent.memory.push(
                state, action, next_state, reward_tensor, agent.agent_type
            )
            state = next_state if next_state is not None else state

            if agent.agent_type == "swingup":
                swingup_learner.request_learn()
            else:
                balance_learner.request_learn()

            episode_reward += reward

            # time_to_sleep = STEP_TIME - elapsed
            # if time_to_sleep > 0:
            #     time.sleep(time_to_sleep)
            # print(time.time() - step_start_time)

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
            torch.save(
                agent_swingup.policy_net.state_dict(),
                swingup_path,
            )
            torch.save(
                agent_balance.policy_net.state_dict(),
                balance_path,
            )
            print("Checkpoint saved")
    env.reset()
    torch.save(
        agent_swingup.policy_net.state_dict(),
        swingup_path,
    )
    torch.save(
        agent_balance.policy_net.state_dict(),
        balance_path,
    )
    print("Checkpoint saved")


if __name__ == "__main__":
    main()
