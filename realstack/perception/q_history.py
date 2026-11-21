"""关节读数历史区间 (§10 第 2 步, 接口规格 v1.1 §1 q_history; 8f #33 / #35 P2; Codex 08)。

给 8f 的腕部外参 / 图像时刻夹住判定用: 图像 t_capture 落在某区间 [t_first, t_last] 里, 说明这段时间臂读数没变。

区间 = (seq_first, seq_last, q, t_first, t_last, chain):
  * 只收**新的 proven 样本** (hub 门控开时 status.freshness == "proven"; 每个新样本 seq+1)。q **逐元素完全相同**
    才并进同一区间 (编码器 ±1 LSB 抖动会把静止切成多段, 相邻段之间的量化容差由消费者按 #33 处理)。
  * chain = 无缝链编号。同一 chain 里相邻区间首尾相接 (seq_last + 1 == 下一段 seq_first, 中间没有断流),
    消费者**只能在同一 chain 的相邻区间之间**做量化容差桥接; chain 不同 = 中间断过, 不得桥接。
  * 断链 (下一个 proven 样本开新 chain), 任一即断:
      - 沿用样本 (freshness "held:<原因>", 含 no_new_frame / read_failed / unproven 的 reason) —— 8f #35 P2;
      - 非 proven 的新样本 (unproven / unknown / 没有 freshness);
      - 接收流换了 (RxEvidence.stream_id 不同 = 重连 / 重挂监视器) —— Codex 08: 不跨重连拼接;
      - seq 不连续, 或相邻两个新样本 t_capture 相差 > max_gap_s (控制环卡顿, 中间读数没看到)。
  * 时刻 = 样本 t_capture (= RxEvidence.t_rx: SDK 解析该组帧的主机时刻, realstack Clock / perf_counter,
    晚于物理采集, 排队延迟未测)。端点相同**不**代表区间之间物理连续静止 (Codex 08) —— 只有 chain 能说明没断过。
  * 只保留最近 retention_s (按最新样本 t_capture 算) 的区间; 当前区间总保留。
线程: hub (控制环线程) feed, get_robot_state (RPC 线程) 读 intervals() —— 一把锁, 读返回不可变拷贝。
max_gap_s / retention_s 为暂定值, 待上机 (控制环 30 Hz -> 相邻新样本约 33 ms)。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np

from realstack.core.types import RxEvidence


@dataclass(frozen=True)
class QInterval:
    seq_first: int
    seq_last: int
    q: tuple[float, ...]
    t_first: float
    t_last: float
    chain: int

    def as_dict(self) -> dict:
        return {"seq_first": self.seq_first, "seq_last": self.seq_last, "q": list(self.q),
                "t_first": self.t_first, "t_last": self.t_last, "chain": self.chain}


class QHistory:
    def __init__(self, retention_s: float = 2.0, max_gap_s: float = 0.1):
        for name, v in (("retention_s", retention_s), ("max_gap_s", max_gap_s)):
            if isinstance(v, bool) or not np.isfinite(float(v)) or float(v) <= 0:
                raise ValueError(f"QHistory.{name} 必须是有限正数, 得到 {v!r}")
        self.retention_s = float(retention_s)
        self.max_gap_s = float(max_gap_s)
        self._lock = threading.Lock()
        self._iv: list[QInterval] = []
        self._chain = 0
        self._broken: str | None = "start"   # 非 None = 下一个 proven 样本开新 chain (值 = 原因, 诊断用)
        self._last_seq: int | None = None
        self._last_t: float | None = None
        self._last_stream: int | None = None
        self.breaks: dict[str, int] = {}     # 断链原因计数 (诊断)

    def _break_locked(self, reason: str) -> None:
        if self._broken is None:
            self.breaks[reason] = self.breaks.get(reason, 0) + 1
        self._broken = reason

    def feed(self, sample) -> None:
        """sample = Stamped[ArmState] (hub 门控开时的当拍样本)。"""
        status = sample.value.status if isinstance(sample.value.status, dict) else {}
        fr = status.get("freshness")
        ev = status.get("rx")
        with self._lock:
            if fr != "proven":  # 沿用样本 / 未证明 / 未知: 断链, 不入历史
                self._break_locked(str(fr).split(":", 1)[0] if isinstance(fr, str) else "no_freshness")
                return
            seq, t = int(sample.seq), float(sample.t_capture)
            if self._last_seq is not None and seq == self._last_seq:
                return  # 同一个样本又喂了一次 (如启动期快照): 不是新信息, 也不算断
            stream = ev.stream_id if isinstance(ev, RxEvidence) else None
            if stream is None:
                self._break_locked("no_stream_id")
            elif self._last_seq is not None and self._broken is None:
                if stream != self._last_stream:
                    self._break_locked("stream_changed")
                elif seq != self._last_seq + 1:
                    self._break_locked("seq_gap")
                elif not (0.0 < t - self._last_t <= self.max_gap_s):
                    self._break_locked("time_gap")
            q = tuple(float(x) for x in np.asarray(sample.value.q, dtype=np.float64))
            if stream is None:  # 没有流编号就无法证明连续: 每个样本单独成链
                self._chain += 1
                self._iv.append(QInterval(seq, seq, q, t, t, self._chain))
                self._broken = "no_stream_id"
            elif self._broken is None and self._iv and self._iv[-1].q == q:
                last = self._iv[-1]
                self._iv[-1] = QInterval(last.seq_first, seq, q, last.t_first, t, last.chain)
            else:
                if self._broken is not None:
                    self._chain += 1
                self._iv.append(QInterval(seq, seq, q, t, t, self._chain))
                if stream is not None:
                    self._broken = None
            self._last_seq, self._last_t, self._last_stream = seq, t, stream
            cut = t - self.retention_s
            while len(self._iv) > 1 and self._iv[0].t_last < cut:
                self._iv.pop(0)

    def intervals(self) -> tuple[QInterval, ...]:
        with self._lock:
            return tuple(self._iv)
