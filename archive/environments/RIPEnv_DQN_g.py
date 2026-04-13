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
from threading import Thread, Event, Lock
import math
import struct


class RIPEnv:
    def __init__(self, port="COM3", baudrate=115200, maxsteps=1000):
        super(RIPEnv, self).__init__()

        self.ser = serial.Serial(port, baudrate, timeout=0.01)
        time.sleep(0.5)
        self.pwm = [0, 0, 0, 0, 0, 0, 0]
        self.initial_state = [0.0, 0.0, 0.0, 0.0, 0.0]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(len(self.initial_state),), dtype=np.float32
        )

        self.action_space = spaces.Discrete(len(self.pwm))

        self.max_m_angle_speed = 400
        self.max_p_angle_speed = 4_000
        self.max_p_angle_acc = 900_000
        self.prev_pend_angle = 0
        self.max_steps = maxsteps  # 에피소드 최대 타임스텝
        self.current_step = 0

    def quantize(self, value, resolution):
        return round(round(value / resolution) * resolution, 6)

    def _get_obs(self):
        self.ser.reset_input_buffer()

        self.ser.write(b"s\n")

        while self.ser.in_waiting < 16:
            time.sleep(0.0001)

        data = self.ser.read(16)

        if len(data) == 16:
            motor_angle_spd, pend_angle, pend_angle_spd, pend_angle_acc = struct.unpack(
                "<ffff", data
            )
            motor_angle_spd = round(motor_angle_spd, 2)
            pend_angle = self.quantize(pend_angle, 0.45)
            pend_angle_spd = self.quantize(pend_angle_spd, 450)
            pend_angle_acc = self.quantize(pend_angle_acc, 450000)
            # print(
            #     f"motor_angle_spd: {motor_angle_spd},  pend_angle: {pend_angle},  "
            #     f"pend_angle_spd: {pend_angle_spd},  pend_angle_acc: {pend_angle_acc}"
            # )
        else:
            print("⚠️ Incomplete packet:", data)

        cos_pend_angle, sin_pend_angle = math.cos(math.radians(pend_angle)), math.sin(
            math.radians(pend_angle)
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
            pend_angle_acc / self.max_p_angle_acc,  # 펜듈럼 각가속도
        ]

        ori_state = [
            motor_angle_spd,
            pend_angle,
            pend_angle_spd,
            pend_angle_acc,
        ]

        return state, ori_state

    def step(self, action):
        """한 스텝 진행"""
        self.ser.write(f"t{action}\n".encode())
        time.sleep(0.025)  # 0.05초 대기
        # time.sleep(0.03)  # 0.05초 대기

        state, _ = self._get_obs()  # next state

        self.current_step += 1

        done = self.current_step >= self.max_steps

        return state, done

    def reset(self):
        """환경 초기화"""
        self.ser.write(f"t0\n".encode())
        while True:
            self.ser.write(f"t0\n".encode())
            obs, _ = self._get_obs()
            if obs[0] <= 1e-6:
                break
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
