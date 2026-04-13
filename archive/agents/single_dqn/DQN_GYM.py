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
from itertools import count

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

MAX_EP_STEPS = 10000
TOTAL_EP = 3000000

EPS_START = 0.9
EPS_END = 0.05
EPS_DECAY = 1000

MEMORY_CAPACITY = 2000
START_UPDATE = 2000
Q_NETWORK_ITERATION = 100

NET_SIZE = 128

env_name = "CartPole-v1"
env = gym.make(env_name, render_mode="human")
NUM_ACTIONS = env.action_space.n
NUM_STATES = env.observation_space.shape[0]
save_model_freq = 100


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
        self.eval_net, self.target_net = Net().to(device), Net().to(device)

        self.learn_step_counter = 0
        self.memory_counter = 0
        self.memory = np.zeros((MEMORY_CAPACITY, NUM_STATES * 2 + 2))
        # why the NUM_STATE*2 +2
        # When we store the memory, we put the state, action, reward and next_state in the memory
        # here reward and action is a number, state is a ndarray
        self.optimizer = torch.optim.Adam(self.eval_net.parameters(), lr=LR)
        self.loss_func = nn.MSELoss()

    def choose_action(self, state):
        if not isinstance(state, torch.Tensor):
            state = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        state = state.to(device)

        sample = random.random()
        eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(
            -1.0 * self.memory_counter / EPS_DECAY
        )
        # print(f"Steps : { self.memory_counter}, EPS : {eps_threshold}")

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
        batch_state = torch.FloatTensor(batch_memory[:, :NUM_STATES]).to(device)
        batch_action = torch.LongTensor(
            batch_memory[:, NUM_STATES : NUM_STATES + 1].astype(int)
        ).to(device)
        batch_reward = torch.FloatTensor(
            batch_memory[:, NUM_STATES + 1 : NUM_STATES + 2]
        ).to(device)
        batch_next_state = torch.FloatTensor(batch_memory[:, -NUM_STATES:]).to(device)

        # q_eval
        q_eval = self.eval_net(batch_state).gather(1, batch_action)
        q_next = self.target_net(batch_next_state).detach()
        q_target = batch_reward + GAMMA * q_next.max(1)[0].view(BATCH_SIZE, 1)
        loss = self.loss_func(q_eval, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def save(self, checkpoint_path):
        torch.save(self.eval_net.state_dict(), checkpoint_path)


def main():
    run_num_pretrained = (
        0  #### change this to prevent overwriting weights in same env_name folder
    )
    directory = "DQN_preTrained"
    if not os.path.exists(directory):
        os.makedirs(directory)

    directory = directory + "/" + env_name + "/"
    if not os.path.exists(directory):
        os.makedirs(directory)

    current_num_files = next(os.walk(directory))[2]
    run_num_pretrained = len(current_num_files)

    checkpoint_path = directory + "DQN_{}_{}.pth".format(env_name, run_num_pretrained)
    print("save checkpoint path : " + checkpoint_path)
    dqn = DQN()
    episodes = TOTAL_EP

    print("Collecting Experience....")
    reward_list = []

    for i in range(TOTAL_EP):
        state, _ = env.reset()
        ep_reward = 0
        print(f"EP {i}")
        for t in count():
            action = dqn.choose_action(state).item()

            next_state, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated  # 에피소드 종료 플래그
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

            state = next_state

            # save model weights
            if i % save_model_freq == 0:
                print(
                    "--------------------------------------------------------------------------------------------"
                )
                print("saving model at : " + checkpoint_path)
                dqn.save(checkpoint_path)
                print("model saved")
                print(
                    "--------------------------------------------------------------------------------------------"
                )
            if done:
                break

        reward_list.append(ep_reward)


if __name__ == "__main__":
    main()
