import os
import glob
import time
from datetime import datetime

import torch
import numpy as np

import gymnasium as gym

from PPO_GAE import PPO

import gymnasium as gym
import numpy as np
import serial
import time
from gymnasium import spaces


class RIPEnv:

    def __init__(self, port="COM3", baudrate=115200):
        super(RIPEnv, self).__init__()

        self.ser = serial.Serial(port, baudrate, timeout=1)
        time.sleep(2)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        self.initial_state = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.max_m_angle_speed = 400
        self.max_p_angle_speed = 6000

    def _get_obs(self):
        self.ser.write(f"s\n".encode())

        response = self.ser.readline().decode("utf-8", errors="ignore").strip()

        motor_angle, motor_angle_spd, pend_angle, pend_angle_spd = map(
            float, response.split(",")
        )

        # cos, sin 변환
        cos_motor_angle, sin_motor_angle = np.cos(np.radians(motor_angle)), np.sin(
            np.radians(motor_angle)
        )
        cos_pend_angle, sin_pend_angle = np.cos(np.radians(pend_angle)), np.sin(
            np.radians(pend_angle)
        )

        if motor_angle_spd > 400:
            motor_angle_spd = 400
        elif motor_angle_spd < -400:
            motor_angle_spd = -400

        if pend_angle_spd > 6000:
            pend_angle_spd = 6000
        elif pend_angle_spd < -6000:
            pend_angle_spd = -6000

        state = [
            cos_motor_angle,
            sin_motor_angle,
            motor_angle_spd / self.max_m_angle_speed,
            cos_pend_angle,
            sin_pend_angle,
            pend_angle_spd / self.max_p_angle_speed,
        ]

        reset_state = [motor_angle, motor_angle_spd, pend_angle, pend_angle_spd]

        return state, reset_state

    def step(self, action):
        """한 스텝 진행"""
        done = False
        # 행동을 PWM으로 변환 (-1~1 -> -255~255)
        sent_PWM = int(action[0] * 255)
        if sent_PWM > 255:
            sent_PWM = 255
        if sent_PWM < -255:
            sent_PWM = -255
        # print(sent_PWM)
        self.ser.write(f"t{sent_PWM}\n".encode())
        time.sleep(0.1)  # 0.05초 대기

        state, ori_state = self._get_obs()
        print("angle: " + str(ori_state[0]) + ", pendulum angle: " + str(ori_state[2]))
        if abs(ori_state[0]) >= 180:
            done = True

        # reward = -np.cos(state[2]) - 0.1 * (state[3] ** 2) - 0.01 * (state[1] ** 2)
        reward = (
            -state[3]  # cos(pend_ang)
            - 0.1 * (state[5] ** 2)  # pend_angle_speed
            - 0.01 * (state[2] ** 2)  # motor angel speed
            # - 0.001 * (state[0] ** 2)  # cos(motor_ang)
        )
        # reward =
        print("reward : " + str(reward))

        return state, reward, done

    def reset(self):
        """환경 초기화"""
        self.ser.write(f"r\n".encode())
        while True:
            state, ori_state = self._get_obs()
            print(
                "angle: "
                + str(ori_state[0])
                + ", "
                + "pendulum angle: "
                + str(ori_state[2])
            )
            if (
                abs(ori_state[0]) <= 0.05  # 모터각
                and abs(ori_state[2]) <= 5.0  # 펜듈럼각
                and np.allclose(
                    [ori_state[1], ori_state[3]], 0.0, atol=1e-8
                )  # 각속도 값들
            ):
                print(
                    f"Arm Angle: {ori_state[0]}, Arm Angel Speed: {ori_state[1]}, Pendulum Angle: {ori_state[2]}, Pendulum Angle Speed: {ori_state[3]}"
                )
                return state

    def close(self):
        """환경 종료"""
        self.ser.close()


################################### Training ###################################
def train():
    print(
        "============================================================================================"
    )

    ####### initialize environment hyperparameters ######
    env_name = "RIPEnv"

    has_continuous_action_space = True  # continuous action space; else discrete

    max_ep_len = 1000  # max timesteps in one episode
    max_training_timesteps = int(
        3e6
    )  # break training loop if timeteps > max_training_timesteps

    print_freq = max_ep_len * 10  # print avg reward in the interval (in num timesteps)
    log_freq = max_ep_len * 2  # log avg reward in the interval (in num timesteps)
    save_model_freq = int(1e5)  # save model frequency (in num timesteps)

    action_std = 0.6  # starting std for action distribution (Multivariate Normal)
    action_std_decay_rate = 0.05  # linearly decay action_std (action_std = action_std - action_std_decay_rate)
    min_action_std = (
        0.1  # minimum action_std (stop decay after action_std <= min_action_std)
    )
    action_std_decay_freq = int(2.5e5)  # action_std decay frequency (in num timesteps)
    #####################################################

    ## Note : print/log frequencies should be > than max_ep_len

    ################ PPO hyperparameters ################
    network_size = 64
    update_timestep = max_ep_len * 4  # update policy every n timesteps
    K_epochs = 20  # update policy for K epochs in one PPO update

    eps_clip = 0.2  # clip parameter for PPO
    gamma = 0.99  # discount factor

    lr_actor = 0.0003  # learning rate for actor network
    lr_critic = 0.001  # learning rate for critic network

    random_seed = 0  # set random seed if required (0 = no random seed)
    #####################################################

    print("training environment name : " + env_name)

    env = RIPEnv()

    # state space dimension
    state_dim = env.observation_space.shape[0]

    # action space dimension
    if has_continuous_action_space:
        action_dim = env.action_space.shape[0]
    else:
        action_dim = env.action_space.n

    ###################### logging ######################
    # region
    #### log files for multiple runs are NOT overwritten
    log_dir = "PPO_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_dir = log_dir + "/" + env_name + "/"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    #### get number of log files in log directory
    run_num = 0
    current_num_files = next(os.walk(log_dir))[2]
    run_num = len(current_num_files)

    #### create new log file for each run
    log_f_name = log_dir + "/PPO_" + env_name + "_log_" + str(run_num) + ".csv"

    print("current logging run number for " + env_name + " : ", run_num)
    print("logging at : " + log_f_name)
    #####################################################

    ################### checkpointing ###################
    run_num_pretrained = (
        0  #### change this to prevent overwriting weights in same env_name folder
    )

    directory = "PPO_preTrained"
    if not os.path.exists(directory):
        os.makedirs(directory)

    directory = directory + "/" + env_name + "/"
    if not os.path.exists(directory):
        os.makedirs(directory)

    checkpoint_path = directory + "PPO_{}_{}_{}.pth".format(
        env_name, random_seed, run_num_pretrained
    )
    print("save checkpoint path : " + checkpoint_path)
    #####################################################
    # endregion

    # region
    ############# print all hyperparameters #############
    print(
        "--------------------------------------------------------------------------------------------"
    )
    print("max training timesteps : ", max_training_timesteps)
    print("max timesteps per episode : ", max_ep_len)
    print("model saving frequency : " + str(save_model_freq) + " timesteps")
    print("log frequency : " + str(log_freq) + " timesteps")
    print(
        "printing average reward over episodes in last : "
        + str(print_freq)
        + " timesteps"
    )
    print(
        "--------------------------------------------------------------------------------------------"
    )
    print("state space dimension : ", state_dim)
    print("action space dimension : ", action_dim)
    print(
        "--------------------------------------------------------------------------------------------"
    )
    if has_continuous_action_space:
        print("Initializing a continuous action space policy")
        print(
            "--------------------------------------------------------------------------------------------"
        )
        print("starting std of action distribution : ", action_std)
        print("decay rate of std of action distribution : ", action_std_decay_rate)
        print("minimum std of action distribution : ", min_action_std)
        print(
            "decay frequency of std of action distribution : "
            + str(action_std_decay_freq)
            + " timesteps"
        )
    else:
        print("Initializing a discrete action space policy")
    print(
        "--------------------------------------------------------------------------------------------"
    )
    print("PPO update frequency : " + str(update_timestep) + " timesteps")
    print("PPO K epochs : ", K_epochs)
    print("PPO epsilon clip : ", eps_clip)
    print("discount factor (gamma) : ", gamma)
    print(
        "--------------------------------------------------------------------------------------------"
    )
    print("optimizer learning rate actor : ", lr_actor)
    print("optimizer learning rate critic : ", lr_critic)
    if random_seed:
        print(
            "--------------------------------------------------------------------------------------------"
        )
        print("setting random seed to ", random_seed)
        torch.manual_seed(random_seed)
        env.seed(random_seed)
        np.random.seed(random_seed)
    #####################################################

    print(
        "============================================================================================"
    )
    # endregion

    ################# training procedure ################

    # initialize a PPO agent
    ppo_agent = PPO(
        network_size,
        state_dim,
        action_dim,
        lr_actor,
        lr_critic,
        gamma,
        K_epochs,
        eps_clip,
        has_continuous_action_space,
        action_std,
    )

    # track total training time
    start_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)

    print(
        "============================================================================================"
    )

    # logging file
    log_f = open(log_f_name, "w+")
    log_f.write("episode,timestep,reward\n")

    # printing and logging variables
    print_running_reward = 0
    print_running_episodes = 0

    log_running_reward = 0
    log_running_episodes = 0

    time_step = 0
    i_episode = 0

    while True:
        user_input = input("Enter 'o' to start : ")
        if user_input.strip() == "o":
            env.ser.write(b"o\n")
            time.sleep(0.05)
            print("Sent 'o' to Arduino. Exiting loop.")
            break

    # training loop
    while time_step <= max_training_timesteps:

        state = env.reset()
        print("==NEW EPISODE==")
        time.sleep(0.05)
        current_ep_reward = 0
        # while True:
        #     user_input = input("Enter 's' to start new episode : ")
        #     if user_input.strip() == "s":

        #         break

        for t in range(1, max_ep_len + 1):
            # select action with policy
            print("steps : " + str(time_step))
            action = ppo_agent.select_action(state)
            state, reward, done = env.step(action)
            if t == max_ep_len:
                done = True
            # saving reward and is_terminals
            ppo_agent.buffer.rewards.append(reward)
            ppo_agent.buffer.is_terminals.append(done)

            time_step += 1
            current_ep_reward += reward

            # update PPO agent
            if time_step % update_timestep == 0:
                ppo_agent.update()

            # if continuous action space; then decay action std of ouput action distribution
            if has_continuous_action_space and time_step % action_std_decay_freq == 0:
                ppo_agent.decay_action_std(action_std_decay_rate, min_action_std)

            # log in logging file
            if time_step % log_freq == 0:

                # log average reward till last episode
                log_avg_reward = log_running_reward / log_running_episodes
                log_avg_reward = round(log_avg_reward, 4)

                log_f.write("{},{},{}\n".format(i_episode, time_step, log_avg_reward))
                log_f.flush()

                log_running_reward = 0
                log_running_episodes = 0

            # printing average reward
            if time_step % print_freq == 0:

                # print average reward till last episode
                print_avg_reward = print_running_reward / print_running_episodes
                print_avg_reward = round(print_avg_reward, 2)

                print(
                    "Episode : {} \t\t Timestep : {} \t\t Average Reward : {}".format(
                        i_episode, time_step, print_avg_reward
                    )
                )

                print_running_reward = 0
                print_running_episodes = 0

            # save model weights
            if time_step % save_model_freq == 0:
                print(
                    "--------------------------------------------------------------------------------------------"
                )
                print("saving model at : " + checkpoint_path)
                ppo_agent.save(checkpoint_path)
                print("model saved")
                print(
                    "Elapsed Time  : ",
                    datetime.now().replace(microsecond=0) - start_time,
                )
                print(
                    "--------------------------------------------------------------------------------------------"
                )

            # break; if the episode is over
            if done:
                break

        print_running_reward += current_ep_reward
        print_running_episodes += 1

        log_running_reward += current_ep_reward
        log_running_episodes += 1

        i_episode += 1

    log_f.close()
    env.close()

    # print total training time
    print(
        "============================================================================================"
    )
    end_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)
    print("Finished training at (GMT) : ", end_time)
    print("Total training time  : ", end_time - start_time)
    print(
        "============================================================================================"
    )


if __name__ == "__main__":

    train()
