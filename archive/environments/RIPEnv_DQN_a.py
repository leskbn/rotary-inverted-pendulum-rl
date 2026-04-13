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


class RIPEnv:
    def __init__(self, port="COM3", baudrate=115200, maxsteps=1000):
        super(RIPEnv, self).__init__()

        self.ser = serial.Serial(port, baudrate, timeout=1)
        time.sleep(2)

        self.initial_state = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
        )
        # 값 정하기
        self.pwm = [-50, -20, -10, 0, 10, 20, 30]
        # self.pwm = [-80, -50, -20, 0, 20, 50, 80]
        # self.pwm = np.arange(-250, 251, 50)
        self.action_space = spaces.Discrete(len(self.pwm))

        self.max_m_angle_speed = 400
        self.max_p_angle_speed = 6000
        self.prev_angle = 0
        self.max_steps = maxsteps  # 에피소드 최대 타임스텝
        self.current_step = 0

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

        ori_state = [motor_angle, motor_angle_spd, pend_angle, pend_angle_spd]

        return state, ori_state

    def step(self, action):
        """한 스텝 진행"""
        sent_PWM = self.pwm[action]

        self.ser.write(f"t{sent_PWM}\n".encode())
        time.sleep(0.05)  # 0.05초 대기

        state, ori_state = self._get_obs()  # next state

        reward = (
            -state[3]  # cos(pend_ang)
            - (state[5] ** 2)  # pend_angle_speed
            - 0.001 * (state[2] ** 2)  # motor angel speed
        )
        if abs(ori_state[2]) > 170:
            reward += (abs(ori_state[2]) - abs(self.prev_angle)) / 180

        # pend_angSpd = state[5]
        # if pend_angSpd < 0:
        #     pend_angSpd = -pend_angSpd
        # reward = (
        #     -state[3]  # cos(pend_ang)
        #     - 0.8 * (pend_angSpd)  # pend_angle_speed
        #     - 0.01 * (state[2] ** 2)  # motor angel speed
        # )
        # reward = int(abs(pend_angle) > 168.5) # 어느정도 수직이면 +1 아니면 0
        # print("reward : " + str(reward))

        self.current_step += 1

        done = self.current_step >= self.max_steps
        self.prev_angle = ori_state[2]

        return state, reward, done

    def reset(self):
        """환경 초기화"""
        self.ser.write(f"t0\n".encode())

        same_count = 0
        last_pendulum_angle = None

        while True:
            state, ori_state = self._get_obs()
            motor_angle = ori_state[0]
            pendulum_angle = ori_state[2]

            # 첫 번째 읽기거나 각도가 이전과 크게 다르면 카운트 초기화
            if (
                last_pendulum_angle is None
                or abs(pendulum_angle - last_pendulum_angle) > 1e-6
            ):
                same_count = 1
                last_pendulum_angle = pendulum_angle
            else:
                same_count += 1
            # time.sleep(0.1)
            # 100번 이상 같은 각도면 안정적이라고 판단
            if same_count >= 100:
                print(
                    "angle: "
                    + str(motor_angle)
                    + ", pendulum angle: "
                    + str(pendulum_angle)
                )
                print(
                    "Pendulum angle is stable for 100 consecutive readings:",
                    pendulum_angle,
                )
                self.current_step = 0
                self.prev_angle = 0
                self.ser.write(f"r\n".encode())
                time.sleep(0.5)
                state, ori_state = self._get_obs()
                print(
                    "RESET | "
                    "angle: "
                    + str(ori_state[0])
                    + ", pendulum angle: "
                    + str(ori_state[2])
                )
                return state

    def close(self):
        """환경 종료"""
        self.ser.close()
