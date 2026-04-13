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

#############################
## N MOTOR ANGLE IN STATE  ##
## Y PENDULUM ACCELEATION  ##
#############################


class RIPEnv:
    def __init__(self, port="COM3", baudrate=115200, maxsteps=1000):
        super(RIPEnv, self).__init__()

        self.ser = serial.Serial(port, baudrate, timeout=1)
        time.sleep(2)

        self.initial_state = [0.0, 0.0, 0.0, 0.0]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(len(self.initial_state),), dtype=np.float32
        )
        # 값 정하기
        # self.pwm = [-20, -15, -10, 0, 10, 15, 20]
        # self.pwm = [-60, -30, -15, 0, 15, 30, 60]
        self.pwm = [-80, -50, -20, 0, 20, 50, 80]
        # self.pwm = np.arange(-250, 251, 50)
        self.action_space = spaces.Discrete(len(self.pwm))

        self.max_m_angle_speed = 400
        self.max_p_angle_speed = 3000
        self.max_p_angle_acc = 3_000
        self.prev_angle = 0
        self.max_steps = maxsteps  # 에피소드 최대 타임스텝
        self.current_step = 0

    def _get_obs(self):
        self.ser.write(f"s\n".encode())

        response = self.ser.readline().decode("utf-8", errors="ignore").strip()

        motor_angle_spd, pend_angle, pend_angle_spd, pend_angle_acc = map(
            float, response.split(",")
        )

        cos_pend_angle, sin_pend_angle = np.cos(np.radians(pend_angle)), np.sin(
            np.radians(pend_angle)
        )

        if motor_angle_spd > self.max_m_angle_speed:
            motor_angle_spd = self.max_m_angle_speed
        elif motor_angle_spd < -self.max_m_angle_speed:
            motor_angle_spd = -self.max_m_angle_speed

        if pend_angle_spd > self.max_p_angle_speed:
            pend_angle_spd = self.max_p_angle_speed
        elif pend_angle_spd < -self.max_p_angle_speed:
            pend_angle_spd = -self.max_p_angle_speed

        state = [
            motor_angle_spd / self.max_m_angle_speed,  # 모터 각속도
            cos_pend_angle,  # 펜듈럼 각도 cos
            sin_pend_angle,  # 펜듈럼 각도 sin
            pend_angle_spd / self.max_p_angle_speed,  # 펜듈럼 각속도
            # pend_angle_acc / self.max_p_angle_acc
        ]

        ori_state = [motor_angle_spd, pend_angle, pend_angle_spd, pend_angle_acc]

        return state, ori_state

    def step(self, action):
        """한 스텝 진행"""
        sent_PWM = self.pwm[action]

        self.ser.write(f"t{sent_PWM}\n".encode())
        time.sleep(0.025)  # 0.05초 대기
        # time.sleep(0.01)  # 0.05초 대기

        state, ori_state = self._get_obs()  # next state

        reward = (
            -state[1]  # 펜듈럼 각도
            - (state[3] ** 2)  # 펜듈럼 각속도
            - 0.001 * (state[0] ** 2)  # 모터 각속도
            + (
                1.5 * (abs(ori_state[1]) - abs(self.prev_angle)) / 180
                if abs(ori_state[1]) > 170
                else 0
            )  # 170도 이상에서의 각도 변화량
            - 0.4 * (ori_state[3] / self.max_p_angle_acc)  # 각가속도
        )
        # reward = 10 * ((1 - state[1]) / 2) ** 2  # 펜듈럼 각도
        self.current_step += 1

        done = self.current_step >= self.max_steps

        return state, reward, done, ori_state

    def reset(self):
        """환경 초기화"""
        self.ser.write(f"t0\n".encode())

        same_count = 0
        last_pendulum_angle = None

        while True:
            state, ori_state = self._get_obs()

            pendulum_angle = ori_state[1]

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
                print("pendulum angle: " + str(pendulum_angle))
                print(
                    "Pendulum angle is stable for 100 consecutive readings:",
                    pendulum_angle,
                )
                self.current_step = 0
                self.prev_angle = 0
                self.ser.write(f"r\n".encode())
                time.sleep(0.5)
                state, ori_state = self._get_obs()
                print("RESET | " + str(ori_state[1]))
                return state

    def close(self):
        """환경 종료"""
        self.ser.close()
