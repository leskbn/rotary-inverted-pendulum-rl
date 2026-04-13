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

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        self.initial_state = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.max_m_angle_speed = 400
        self.max_p_angle_speed = 6000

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

        reset_state = [motor_angle, motor_angle_spd, pend_angle, pend_angle_spd]

        return state, reset_state

    def step(self, action):
        """한 스텝 진행"""
        # 행동을 PWM으로 변환 (-1~1 -> -255~255)
        sent_PWM = int(action[0] * 255)
        if sent_PWM > 255:
            sent_PWM = 255
        if sent_PWM < -255:
            sent_PWM = -255

        self.ser.write(f"t{sent_PWM}\n".encode())
        time.sleep(0.05)  # 0.05초 대기

        state, ori_state = self._get_obs()  # next state

        reward = (
            -state[3]  # cos(pend_ang)
            - 0.1 * (state[5] ** 2)  # pend_angle_speed
            - 0.01 * (state[2] ** 2)  # motor angel speed
            # - 0.001 * (state[0] ** 2)  # cos(motor_ang)
        )
        # reward = int(abs(pend_angle) > 168.5) # 어느정도 수직이면 +1 아니면 0
        # print("reward : " + str(reward))

        self.current_step += 1
        done = self.current_step >= self.max_steps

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
                self.current_step = 0
                return state

    def close(self):
        """환경 종료"""
        self.ser.close()
