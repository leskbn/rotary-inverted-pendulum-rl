import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
import copy
import time
import os
import serial
import math
import random
from RIPEnv_DQN import RIPEnv

# if GPU is to be used
device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
# hyper-parameters
BATCH_SIZE = 128
LR = 0.001
GAMMA = 0.99

MAX_EP_STEPS = 500
TOTAL_EP = 3000

EPS_START = 0.9  # 초기 epsilon
EPS_END = 0.01  # 최종(최소) epsilon
EPS_DECAY = 300_000

MEMORY_CAPACITY = 300_000
START_UPDATE = 10000
Q_NETWORK_ITERATION = 2000

NET_SIZE = 64

env = RIPEnv(maxsteps=MAX_EP_STEPS)
NUM_ACTIONS = env.action_space.n
NUM_STATES = env.observation_space.shape[0]


class Net(nn.Module):
    """docstring for Net"""

    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(NUM_STATES, NET_SIZE)
        self.fc2 = nn.Linear(NET_SIZE, NET_SIZE)
        self.out = nn.Linear(NET_SIZE, NUM_ACTIONS)
        with torch.no_grad():
            self.fc1.weight.normal_(0, 0.1)
            self.fc2.weight.normal_(0, 0.1)
            self.out.weight.normal_(0, 0.1)

    def forward(self, x):
        x = self.fc1(x)
        x = F.relu(x)
        x = self.fc2(x)
        x = F.relu(x)
        action_prob = self.out(x)
        return action_prob


class DQN:
    """docstring for DQN"""

    def __init__(self):
        super(DQN, self).__init__()
        self.eval_net, self.target_net = Net(), Net()
        self.epsilon = EPS_START
        self.learn_step_counter = 0
        self.memory_counter = 0
        self.memory = np.zeros((MEMORY_CAPACITY, NUM_STATES * 2 + 2))
        # why the NUM_STATE*2 +2
        # When we store the memory, we put the state, action, reward and next_state in the memory
        # here reward and action is a number, state is a ndarray
        self.optimizer = torch.optim.Adam(self.eval_net.parameters(), lr=LR)
        self.loss_func = nn.MSELoss()

    def choose_action(self, state):
        global steps_done
        sample = random.random()
        eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(
            -1.0 * steps_done / EPS_DECAY
        )
        steps_done += 1
        if sample > eps_threshold:
            with torch.no_grad():
                # t.max(1) will return the largest column value of each row.
                # second column on max result is index of where max element was
                # found, so we pick action with the larger expected reward.
                return self.eval_net(state).max(1).indices.view(1, 1)
        else:
            return torch.tensor(
                [[env.action_space.sample()]], device=device, dtype=torch.long
            )

    def store_transition(self, state, action, reward, next_state):
        transition = np.hstack((state, [action, reward], next_state))
        index = self.memory_counter % MEMORY_CAPACITY
        self.memory[index, :] = transition
        self.memory_counter += 1

    def learn(self):
        # update the parameters
        if self.learn_step_counter % Q_NETWORK_ITERATION == 0:
            self.target_net.load_state_dict(self.eval_net.state_dict())
        self.learn_step_counter += 1

        # sample batch from memory
        sample_index = np.random.choice(MEMORY_CAPACITY, BATCH_SIZE)
        batch_memory = self.memory[sample_index, :]
        batch_state = torch.FloatTensor(batch_memory[:, :NUM_STATES])
        batch_action = torch.LongTensor(
            batch_memory[:, NUM_STATES : NUM_STATES + 1].astype(int)
        )
        batch_reward = torch.FloatTensor(
            batch_memory[:, NUM_STATES + 1 : NUM_STATES + 2]
        )
        batch_next_state = torch.FloatTensor(batch_memory[:, -NUM_STATES:])

        # q_eval
        q_eval = self.eval_net(batch_state).gather(1, batch_action)
        q_next = self.target_net(batch_next_state).detach()
        q_target = batch_reward + GAMMA * q_next.max(1)[0].view(BATCH_SIZE, 1)
        loss = self.loss_func(q_eval, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()


def main():
    dqn = DQN()
    episodes = TOTAL_EP

    print("Collecting Experience....")
    reward_list = []
    while True:
        user_input = input("Enter 'o' to start : ")
        if user_input.strip() == "o":
            env.ser.write(b"o\n")
            time.sleep(0.05)
            print("Sent 'o' to Arduino. Exiting loop.")
            break

    for i in range(TOTAL_EP):
        state = env.reset()
        ep_reward = 0
        print(f"EPISODE {i}")
        for t in range(MAX_EP_STEPS):
            action = dqn.choose_action(state)

            next_state, reward, done = env.step(action)

            dqn.store_transition(state, action, reward, next_state)
            ep_reward += reward

            if dqn.memory_counter >= START_UPDATE:
                dqn.learn()
                if done:
                    print(
                        "episode: {} , the episode reward is {}".format(
                            i, round(ep_reward, 3)
                        )
                    )
            if done:
                break
            state = next_state

        if dqn.epsilon > EPSILON_END:
            dqn.epsilon -= EPSILON_DECAY
            dqn.epsilon = max(dqn.epsilon, EPSILON_END)

        reward_list.append(ep_reward)


if __name__ == "__main__":
    main()
