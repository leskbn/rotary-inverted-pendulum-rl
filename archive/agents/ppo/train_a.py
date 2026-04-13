import os
import glob
import time
from datetime import datetime
import threading
import serial

import torch
import numpy as np

from PPO import PPO

class RIPEnv:
    def __init__(self, port='COM3', baudrate=115200):
        self.ser = serial.Serial(port, baudrate, timeout=1)
        time.sleep(2)
        self.ser.flushInput()
        self.state = [0.0, 0.0, 0.0, 0.0]  # 초기 상태
        self.done = False
        self.read_thread = threading.Thread(target=self._read_serial, daemon=True)
        self.read_thread.start()
        self.lock = threading.Lock()  # 상태 동기화


    def reset(self):
        # 0도로 위치
        # 펜듈럼 각도, 각속도 0인지 체크
        return 

    def step(self, action):
        # 액션 -> 상태 수신 -> 리워드 계산, done 여부 계산 -> 리턴
        # done 정의 state 확정, reward 함수 정의
        # action: cmd_PWM (PPO 출력, -255 ~ 255 범위로 가정)
        cmd_PWM = int(action[0] * 255)  # -1 ~ 1 -> -255 ~ 255
        cmd_PWM = max(-255, min(255, cmd_PWM))
        self.ser.write(f"t{cmd_PWM}\n".encode())
        time.sleep(0.05)  # 아두이노 처리 대기
        try:
            self.ser.reset_input_buffer()  # 버퍼 비우기
            self.ser.write(b"s\n")  # 상태 요청 (아두이노에서 추가 필요)
            response = self.ser.readline().decode('utf-8', errors='ignore').strip()
            if response:  # 응답이 비어있지 않은지 확인
                M_angle, M_angSpeed, P_angle, P_angSpeed = map(float, response.split(','))
            else:
                print("No response received")
        except Exception as e:
            print(f"Error: {e}", flush=True)

        self.state = [M_angle, P_angle, M_angSpeed, P_angSpeed]

        reward = 0
        
        return self.state, reward, self.done

    def close(self):
        self.ser.write(b"o\n")  # 모터 비활성화
        self.ser.close()

def train():
    print("============================================================================================")

    ####### 환경 설정 ######
    env_name = "RIP"
    has_continuous_action_space = True

    max_ep_len = 1000
    max_training_timesteps = int(3e6)

    print_freq = max_ep_len * 10
    log_freq = max_ep_len * 2
    save_model_freq = int(1e5)

    action_std = 0.6
    action_std_decay_rate = 0.05
    min_action_std = 0.1
    action_std_decay_freq = int(2.5e5)

    ################ PPO 하이퍼파라미터 ################
    update_timestep = max_ep_len * 4
    K_epochs = 10
    eps_clip = 0.2
    gamma = 0.99

    lr_actor = 0.0003
    lr_critic = 0.001

    random_seed = 0
    #####################################################

    print("training environment name : " + env_name)

    # RIP 환경 생성
    env = RIPEnv()

    state_dim = 4  # [angle, Rangle, angSpeed, pendSpeed]
    action_dim = 1  # cmd_torque

    ###################### 로깅 ######################
    log_dir = "PPO_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    log_dir = log_dir + '/' + env_name + '/'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    run_num = len(next(os.walk(log_dir))[2])
    log_f_name = log_dir + '/PPO_' + env_name + "_log_" + str(run_num) + ".csv"
    print("logging at : " + log_f_name)

    ################### 체크포인팅 ###################
    directory = "PPO_preTrained"
    if not os.path.exists(directory):
        os.makedirs(directory)

    directory = directory + '/' + env_name + '/'
    if not os.path.exists(directory):
        os.makedirs(directory)

    checkpoint_path = directory + "PPO_{}_{}_{}.pth".format(env_name, random_seed, 0)
    print("save checkpoint path : " + checkpoint_path)

    ############# 하이퍼파라미터 출력 #############
    # (기존 출력 코드 유지, 생략)
    print("state space dimension : ", state_dim)
    print("action space dimension : ", action_dim)

    if random_seed:
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)

    print("============================================================================================")

    # PPO 에이전트 초기화
    ppo_agent = PPO(state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip, 
                    has_continuous_action_space, action_std)

    start_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)

    # 로깅 파일
    log_f = open(log_f_name, "w+")
    log_f.write('episode,timestep,reward\n')

    # 변수 초기화
    print_running_reward = 0
    print_running_episodes = 0
    log_running_reward = 0
    log_running_episodes = 0
    time_step = 0
    i_episode = 0
    print("Waiting for 'o' to start torque cycling...")
    while True:
        user_input = input("Enter 'o' to start: ")
        if user_input == 'o':
            env.ser.write(b"o\n")
            break   
    # 학습 루프
    while time_step <= max_training_timesteps:
        state = env.reset()
        current_ep_reward = 0
        for t in range(1, max_ep_len + 1):
            action = ppo_agent.select_action(state)
            state, reward, done = env.step(action)

            ppo_agent.buffer.rewards.append(reward)
            ppo_agent.buffer.is_terminals.append(done)

            time_step += 1
            current_ep_reward += reward

            if time_step % update_timestep == 0:
                ppo_agent.update()

            if has_continuous_action_space and time_step % action_std_decay_freq == 0:
                ppo_agent.decay_action_std(action_std_decay_rate, min_action_std)

            if time_step % log_freq == 0:
                log_avg_reward = log_running_reward / log_running_episodes
                log_avg_reward = round(log_avg_reward, 4)
                log_f.write('{},{},{}\n'.format(i_episode, time_step, log_avg_reward))
                log_f.flush()
                log_running_reward = 0
                log_running_episodes = 0

            if time_step % print_freq == 0:
                print_avg_reward = print_running_reward / print_running_episodes
                print_avg_reward = round(print_avg_reward, 2)
                print(f"Episode : {i_episode} \t Timestep : {time_step} \t Average Reward : {print_avg_reward}")
                print_running_reward = 0
                print_running_episodes = 0

            if time_step % save_model_freq == 0:
                print("saving model at : " + checkpoint_path)
                ppo_agent.save(checkpoint_path)
                print("model saved")
                print("Elapsed Time  : ", datetime.now().replace(microsecond=0) - start_time)

            if done:
                break

        print_running_reward += current_ep_reward
        print_running_episodes += 1
        log_running_reward += current_ep_reward
        log_running_episodes += 1
        i_episode += 1

    log_f.close()
    env.close()

    end_time = datetime.now().replace(microsecond=0)
    print("Started training at (GMT) : ", start_time)
    print("Finished training at (GMT) : ", end_time)
    print("Total training time  : ", end_time - start_time)

if __name__ == '__main__':
    train()