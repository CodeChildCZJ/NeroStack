"""流式后端的重力下垂补偿 (前馈): 下发 q_send = q + clip(slope · tau_g(q) + offset) 。

2026-11-11 上机发现: streaming_js (move_js) 是柔顺伺服, 静止 / 慢速时 j2 / j4 会被重力拉低一个稳态偏差
(实测 命令-实际: 回放静止帧 j2 与重力矩相关 0.98, 斜率 0.084 deg/(N·m); 采集数据 主-从 j2 相关 0.99 / j4 0.91)。
推理时模型 (ref 约定 = 从臂实测 [t+1]) 每次只命令"再抬几毫米", 正好被这个偏差吃掉 -> 夹住方块后抬不起来
(kick_on: 命令高度比实际高 4.2 mm, 53 s 只抬 2 mm; movej 后端命令-实际 ≈ 0)。

对标: 机器人伺服里的重力前馈 / 柔顺补偿 (Franka / UR 的 gravity compensation 前馈, ros2_control 的 feed-forward
     effort); 这里位置接口拿不到力矩口, 所以按实测柔顺系数 (deg/N·m) 把重力矩换算成位置偏置加在命令上。
差异: 系数由数据标定 (calib/streaming_sag.yaml), 不是电机刚度手册值; 只补静态部分 (动态跟随滞后不管);
     每关节补偿量钳在 ±max_abs_deg; 启动后 ramp_s 内补偿从 0 线性升到 1 (避免第一发跳 ~1 deg);
     重力矩函数由 apps 注入 (control 层不 import dynamics, 同 safety 的分层约定)。
     默认关 (control.streaming.sag_comp_file = None): 采集 (collect_software_fast) 也用 streaming_js, 开了会改变
     从臂实测轨迹 = 改变训练数据分布, 所以只在推理 profile 里开。
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from realstack.core.clock import Clock
from realstack.core.errors import ConfigError


class SagCompensator:
    def __init__(self, slope_deg_per_nm, offset_deg, torque_fn: Callable[[np.ndarray], np.ndarray], clock: Clock,
                 *, max_abs_deg: float = 2.0, ramp_s: float = 0.5):
        self.slope = np.asarray(slope_deg_per_nm, np.float64).reshape(7)
        self.offset = np.asarray(offset_deg, np.float64).reshape(7)
        if not (np.isfinite(self.slope).all() and np.isfinite(self.offset).all()):
            raise ConfigError("sag 补偿系数必须是有限数")
        self.max_abs = float(max_abs_deg)
        if not (0 < self.max_abs <= 5):
            raise ConfigError(f"sag 补偿 max_abs_deg 应在 (0, 5], 得到 {max_abs_deg}")
        self.torque_fn = torque_fn
        self.clock = clock
        self.ramp_s = max(0.0, float(ramp_s))
        self._t0: float | None = None
        self.last_comp_deg = np.zeros(7)

    def reset(self) -> None:
        """后端 start() 时调: 重新从 0 爬升。"""
        self._t0 = None

    def gain(self) -> float:
        now = self.clock.now()
        if self._t0 is None:
            self._t0 = now
        if self.ramp_s <= 0:
            return 1.0
        return float(min(1.0, max(0.0, (now - self._t0) / self.ramp_s)))

    def comp_deg(self, q_rad) -> np.ndarray:
        tau = np.asarray(self.torque_fn(np.asarray(q_rad, np.float64)), np.float64).reshape(7)
        c = np.clip(self.slope * tau + self.offset, -self.max_abs, self.max_abs)
        return c * self.gain()

    def __call__(self, q_rad) -> np.ndarray:
        c = self.comp_deg(q_rad)
        self.last_comp_deg = c
        return np.asarray(q_rad, np.float64) + np.radians(c)


def load_sag_comp(path: Path | str, torque_fn, clock: Clock) -> SagCompensator:
    p = Path(path)
    try:
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"读不了 sag 补偿文件 {p}: {e}") from e
    try:
        return SagCompensator(d["slope_deg_per_nm"], d["offset_deg"], torque_fn, clock,
                              max_abs_deg=float(d.get("max_abs_deg", 2.0)), ramp_s=float(d.get("ramp_s", 0.5)))
    except (KeyError, TypeError, ValueError) as e:
        raise ConfigError(f"sag 补偿文件 {p} 格式不对 (要 slope_deg_per_nm / offset_deg 各 7 个): {e}") from e
