"""时钟抽象, 便于测试注入。

对标: ros2 rclcpp::Clock (可替换时间源, sim time)。
差异: 仅 now/sleep_until 两个方法; FakeClock.sleep_until 直接跳时, 不回退。
      MonotonicClock 用 time.perf_counter (单调, 系统级; Windows 上 time.monotonic=GetTickCount64
      只有 15.6 ms 粒度, 会把 loop_dt / 延迟探针 / 速率检查量化成 15.6 ms 台阶)。
      grid_due: 纯函数节拍网格 (策略步时钟 / 录像闸门 / 导出重采样共用同一规则, 保证三处选中的拍一致);
      迟到 >= 1 周期时从 now 重起算 (不补拍), 同 ControlLoop 定拍与 openpi Runtime max_hz 的"落后不追"。
"""
import time
from typing import Protocol


class Clock(Protocol):
    def now(self) -> float: ...

    def sleep_until(self, t: float) -> None: ...


class MonotonicClock:
    def now(self) -> float:
        return time.perf_counter()

    def sleep_until(self, t: float) -> None:
        dt = t - time.perf_counter()
        if dt > 0:
            time.sleep(dt)


GRID_EPS_S = 1e-6  # 节拍网格比较容差 (浮点累加 0.01 s × n 会差 1e-16 级, 不能让它丢一拍)


def grid_due(next_t: float | None, now: float, period: float) -> tuple[bool, float | None]:
    """固定周期节拍网格 (policy.action_hz 与控制环解耦时共用: 策略步时钟 / 录像闸门 / 导出重采样)。

    -> (本时刻是否到拍, 新的下一拍时刻)。next_t=None = 尚未开始 -> 立即到拍。到拍后下一拍 = next_t + period;
    若本次已迟到 >= 1 个周期 (控制环超时 / 同步推理阻塞), 不补拍也不连发, 从 now 重新起算 (= ControlLoop 定拍
    "超时则 next_tick = now" 的同一约定): 步号绝不跳, 只是整体推后。"""
    if next_t is not None and now < next_t - GRID_EPS_S:
        return False, next_t
    if next_t is None or now - next_t >= period - GRID_EPS_S:
        return True, now + period
    return True, next_t + period


class FakeClock:
    def __init__(self, start: float = 0.0):
        self._t = float(start)

    def now(self) -> float:
        return self._t

    def advance(self, dt: float) -> None:
        self._t += dt

    def sleep_until(self, t: float) -> None:
        if t > self._t:
            self._t = float(t)
