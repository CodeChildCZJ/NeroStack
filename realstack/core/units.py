"""SI 单位常数与换算 (关节 rad, 夹爪 m)。

对标: ros2 REP-103 (SI 单位约定, 关节 rad / 长度 m)。
差异: 常数与旧 vla 代码逐位一致 (DEG2RAD=pi/180, MM2M=1/1000), 保证 parity。
"""
import math

import numpy as np

DEG2RAD = math.pi / 180
RAD2DEG = 180 / math.pi
MM2M = 1 / 1000
M2MM = 1000


def deg2rad(x):
    return np.asarray(x) * DEG2RAD


def rad2deg(x):
    return np.asarray(x) * RAD2DEG


def mm2m(x):
    return np.asarray(x) * MM2M


def m2mm(x):
    return np.asarray(x) * M2MM
