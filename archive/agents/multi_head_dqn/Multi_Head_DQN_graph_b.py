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
import pyqtgraph as pg
from pyqtgraph.Qt import QtGui, QtCore, QtWidgets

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

        batch_state = torch.cat(batch.state)
        batch_action = torch.cat(batch.action)
        batch_reward = torch.cat(batch.reward)

        # head_used 정보를 이용해 fine와 coarse 샘플의 인덱스 분리
        fine_indices = [i for i, head in enumerate(batch.head_used) if head == "fine"]
        coarse_indices = [
            i for i, head in enumerate(batch.head_used) if head == "coarse"
        ]

        fine_loss = 0
        coarse_loss = 0

        # fine head 손실 계산
        if fine_indices:
            fine_states = batch_state[fine_indices]
            fine_actions = batch_action[fine_indices]
            fine_rewards = batch_reward[fine_indices]

            fine_q, _ = self.policy_net(fine_states)
            chosen_fine_q = fine_q.gather(1, fine_actions)

            target_fine_q = torch.zeros(len(fine_indices), device=DEVICE)
            with torch.no_grad():
                for j, i in enumerate(fine_indices):
                    if batch.next_state[i] is not None:
                        next_state_sample = batch.next_state[i]
                        # 다음 상태에 대해 fine head 사용 기준: 상태의 첫 번째 값으로 선택
                        fine_next, _ = self.target_net(next_state_sample)
                        target_fine_q[j] = fine_next.max(1)[0]
            expected_fine_q = fine_rewards + GAMMA * target_fine_q
            fine_loss = F.mse_loss(chosen_fine_q, expected_fine_q.unsqueeze(1))

        # coarse head 손실 계산
        if coarse_indices:
            coarse_states = batch_state[coarse_indices]
            coarse_actions = batch_action[coarse_indices]
            coarse_rewards = batch_reward[coarse_indices]

            _, coarse_q = self.policy_net(coarse_states)
            chosen_coarse_q = coarse_q.gather(1, coarse_actions)

            target_coarse_q = torch.zeros(len(coarse_indices), device=DEVICE)
            with torch.no_grad():
                for j, i in enumerate(coarse_indices):
                    if batch.next_state[i] is not None:
                        next_state_sample = batch.next_state[i]
                        _, coarse_next = self.target_net(next_state_sample)
                        target_coarse_q[j] = coarse_next.max(1)[0]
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
            target_params[key] = policy_params[key] * TAU + target_params[key] * (
                1.0 - TAU
            )
        self.target_net.load_state_dict(target_params)


# ---------------------------- #
#   Training Worker (QThread)  #
# ---------------------------- #
class TrainingWorker(QtCore.QThread):
    update_plots_signal = QtCore.pyqtSignal(list, list, list, list, list, list, list)
    episode_finished_signal = QtCore.pyqtSignal(str)

    def __init__(self, env, agent, num_episodes, max_steps, window_size, parent=None):
        super().__init__(parent)
        self.env = env
        self.agent = agent
        self.num_episodes = num_episodes
        self.max_steps = max_steps
        self.window_size = window_size

    def run(self):
        steps = []
        s0_hist = []
        s1_hist = []
        s2_hist = []
        s3_hist = []
        a_hist = []
        r_hist = []
        global_step = 0
        while True:
            user_input = input("Enter 'o' to start : ")
            if user_input.strip() == "o":
                self.env.ser.write(b"o\n")
                time.sleep(0.05)
                print("Sent 'o' to Arduino. Exiting loop.")
                break
        for i_episode in range(self.num_episodes):
            episode_reward = 0
            state = self.env.reset()
            state = torch.tensor(state, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            for t in count():
                step_start = time.time()  # 스텝 시작 시간 기록

                action, head_used = self.agent.select_action(state)
                if head_used == "fine":
                    actual_action = map_fine_action(action.item())
                else:
                    actual_action = map_coarse_action(action.item())
                observation, reward, done = self.env.step(actual_action)
                reward_tensor = torch.tensor(
                    [reward], device=DEVICE, dtype=torch.float32
                )
                next_state = None
                if not done:
                    next_state = torch.tensor(
                        observation, dtype=torch.float32, device=DEVICE
                    ).unsqueeze(0)
                self.agent.memory.push(
                    state, action, next_state, reward_tensor, head_used
                )
                state = next_state if next_state is not None else state
                self.agent.optimize_model()
                self.agent.soft_update()
                episode_reward += reward
                global_step += 1

                # record data from current state
                state_np = state.cpu().numpy()[0]
                steps.append(global_step)
                s0_hist.append(state_np[0])
                s1_hist.append(state_np[1])
                s2_hist.append(state_np[2])
                s3_hist.append(state_np[3])
                a_hist.append(actual_action)
                r_hist.append(reward)
                # keep sliding window by limiting list lengths automatically (deque also works)
                if len(steps) > self.window_size:
                    steps = steps[-self.window_size :]
                    s0_hist = s0_hist[-self.window_size :]
                    s1_hist = s1_hist[-self.window_size :]
                    s2_hist = s2_hist[-self.window_size :]
                    s3_hist = s3_hist[-self.window_size :]
                    a_hist = a_hist[-self.window_size :]
                    r_hist = r_hist[-self.window_size :]
                # 업데이트 빈도: 매 20 스텝마다 최신 데이터 emit
                # if global_step % 20 == 0:
                self.update_plots_signal.emit(
                    steps.copy(),
                    s0_hist.copy(),
                    s1_hist.copy(),
                    s2_hist.copy(),
                    s3_hist.copy(),
                    a_hist.copy(),
                    r_hist.copy(),
                )
                step_end = time.time()  # 스텝 종료 시간 기록

                etime = step_end - step_start
                print("step time : " + str(etime))
                if done:
                    break
            self.episode_finished_signal.emit(
                f"Episode {i_episode} finished with reward: {episode_reward}"
            )
        self.update_plots_signal.emit(
            steps.copy(),
            s0_hist.copy(),
            s1_hist.copy(),
            s2_hist.copy(),
            s3_hist.copy(),
            a_hist.copy(),
            r_hist.copy(),
        )


# ---------------------------- #
#       Update Plots Function  #
# ---------------------------- #
def update_plots(steps, s0_hist, s1_hist, s2_hist, s3_hist, a_hist, r_hist):
    # 고정 윈도우 크기는 이미 반영되어 있음
    xdata = np.array(steps)
    y0 = np.array(s0_hist)
    y1 = np.array(s1_hist)
    y2 = np.array(s2_hist)
    y3 = np.array(s3_hist)
    a_data = np.array(a_hist)
    r_data = np.array(r_hist)
    curves[0].setData(xdata, y0)
    curves[1].setData(xdata, y1)
    curves[2].setData(xdata, y2)
    curves[3].setData(xdata, y3)
    curves[4].setData(xdata, a_data)
    curves[5].setData(xdata, r_data)
    for p in plots:
        if len(xdata) > 0:
            p.setXRange(xdata[0], xdata[-1], padding=0)
    if len(y0) > 0:
        plots[0].setTitle(f"State[0]: {y0[-1]:.4f}")
    if len(y1) > 0:
        plots[1].setTitle(f"State[1]: {y1[-1]:.4f}")
    if len(y2) > 0:
        plots[2].setTitle(f"State[2]: {y2[-1]:.4f}")
    if len(y3) > 0:
        plots[3].setTitle(f"State[3]: {y3[-1]:.4f}")
    if len(a_data) > 0:
        plots[4].setTitle(f"Action: {a_data[-1]}")
    if len(r_data) > 0:
        plots[5].setTitle(f"Reward: {r_data[-1]:.4f}")
    app.processEvents()


# ---------------------------- #
#            Main              #
# ---------------------------- #
def main():
    env = RIPEnv(maxsteps=MAX_EP_STEPS)
    n_observations = env.observation_space.shape[0]

    # PyQtGraph 윈도우 생성 및 플롯 구성
    global app, win, plots, curves  # 전역에서 사용하기 위해 선언
    app = QtWidgets.QApplication([])
    win = pg.GraphicsLayoutWidget(show=True, title="Real-time Training Monitoring")
    win.resize(1000, 800)

    p1 = win.addPlot(title="State[0] (Motor Angular Speed)")
    p2 = win.addPlot(title="State[1] (Pendulum cosθ)")
    win.nextRow()
    p3 = win.addPlot(title="State[2] (Pendulum sinθ)")
    p4 = win.addPlot(title="State[3] (Pendulum Angular Speed)")
    win.nextRow()
    p5 = win.addPlot(title="Action")
    p6 = win.addPlot(title="Reward")
    plots = [p1, p2, p3, p4, p5, p6]
    # y축 범위 설정 (예시, 필요에 따라 조정)
    p1.setYRange(-1, 1, padding=0)
    p2.setYRange(-1, 1, padding=0)
    p3.setYRange(-1, 1, padding=0)
    p4.setYRange(-1, 1, padding=0)
    p5.setYRange(min(coarse_mapping), max(coarse_mapping), padding=0)
    p6.setYRange(-2.0, 1.0, padding=0)
    curve1 = p1.plot(pen="b")
    curve2 = p2.plot(pen="g")
    curve3 = p3.plot(pen="r")
    curve4 = p4.plot(pen="m")
    curve5 = p5.plot(pen="c")
    curve6 = p6.plot(pen="y")
    curves = [curve1, curve2, curve3, curve4, curve5, curve6]

    window_size = 100

    fine_action_dim = len(fine_mapping)
    coarse_action_dim = len(coarse_mapping)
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

    # Training worker QThread 생성
    training_worker = TrainingWorker(
        env, agent, NUM_EPISODES, MAX_EP_STEPS, window_size
    )
    training_worker.update_plots_signal.connect(update_plots)
    training_worker.episode_finished_signal.connect(lambda msg: print(msg))
    training_worker.start()

    win.show()
    app.exec()


if __name__ == "__main__":
    main()
