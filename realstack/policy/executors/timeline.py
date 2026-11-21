"""动作块时间轴对齐 (延迟补偿): 新块按"请求时刻的观测"对齐到全局 tick, 推理期间已执行的步作废。

对标: VLA-RAIL 的延迟补偿索引 (按推理延迟跳过块首若干步); LeRobot async_inference 客户端按 timestep 聚合动作队列
      (timestep <= 最近已执行 timestep 的动作直接丢弃)。
差异: 只是一个纯函数 (Task 4 BlendExecutor / Task 5 RtcExecutor 共用), 不持状态; 过期步数 = 推理期间**真正执行过**
      的步数 = now - request - held (held = 期间没执行任何步的拍数, 如旧块用完后的饥饿 HOLD、冷启动等首块) —— 与
      LeRobot 一致 (队列空时最近已执行 timestep 不前进), 而非单纯墙钟拍差; 不外推, 不改动作数值。
      Task 5: 锚点参数改名 anchor_tick (旧名 request_tick 关键字兼容), 允许未来锚点 (stale=0, start=anchor)。
"""
from __future__ import annotations

import dataclasses

from realstack.core.errors import PolicyError
from realstack.core.types import ActionChunk


def align_chunk(chunk: ActionChunk, anchor_tick: int | None = None, now_tick: int | None = None, held_ticks: int = 0,
                *, request_tick: int | None = None) -> tuple[ActionChunk, int]:
    """-> (对齐后的块, 过期步数 stale)。对齐后 tick t 执行 index = t - start_tick; 在 now_tick 恰好是 index stale。

    anchor_tick = 块第 0 步对应的拍 (Task 4 blend / Task 5 rtc 都传请求拍: 块的第 0 步 = 请求那一拍的动作)。
    旧关键字名 request_tick 仍可用 (Task 4 原签名; 位置参数顺序不变)。held_ticks = 0 时 start_tick = anchor_tick;
    held_ticks > 0 时起点后移 min(held, now-anchor) 拍 (那几拍臂停着, 对应步不算过期, = LeRobot 约定)。
    未来锚点 (now_tick < anchor_tick): 块从 anchor 才开始, stale = 0, start = anchor (held 不起作用)。"""
    if request_tick is not None:
        if anchor_tick is not None and int(anchor_tick) != int(request_tick):
            raise PolicyError(f"align_chunk: anchor_tick {anchor_tick} != request_tick {request_tick}")
        anchor_tick = request_tick
    if anchor_tick is None or now_tick is None:
        raise PolicyError("align_chunk: anchor_tick and now_tick are required")
    anchor_tick, now_tick, held_ticks = int(anchor_tick), int(now_tick), int(held_ticks)
    if held_ticks < 0:
        raise PolicyError(f"align_chunk: held_ticks {held_ticks} < 0")
    if now_tick < anchor_tick:  # 未来锚点: 一步都没过期
        return dataclasses.replace(chunk, start_tick=anchor_tick), 0
    stale = max(0, now_tick - anchor_tick - held_ticks)
    return dataclasses.replace(chunk, start_tick=now_tick - stale), stale
