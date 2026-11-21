"""NERO 反馈帧接收证据 (r5, 2026-11-13; SDK-REUSE-20261113-03/08, 接口规格 v1.1 §0/§1)。

经 SDK **公开**回调入口 `robot.get_context().register_parser_packet_fun(cb)`, 记录每个反馈帧 ID 被 SDK 解析时的
主机时刻 (realstack Clock)。

对标: ROS message_filters / ros2 消息 header.stamp (消费者按时间戳判新鲜); leoboynju/nero_deploy 的 recover
     ("每组反馈帧 <=0.25 s 且彼此相差 <=0.1 s 才信", 不单信 motion_status)。
差异 / 为什么要这一层:
  * pyAgxArm 1.0.0 的 get_joint_angles() / get_flange_pose() 把多组帧拼成一个向量, 只把**最后一组**的 timestamp
    赋给整体 (nero/default/driver.py:196-256 / 285-312), 而且 getter 不管数据多旧都返回缓存 (core/table_driven.py:57
    只在收帧时更新)。上游 master 该段与 1.0.0 逐行相同 (2026-11-13 核对), 厂家未修。
  * 所以这里**逐帧 ID** 记接收时刻, 一组的 t_rx 取各 ID 里最旧的那个 (保守: 任何一组停更都会让整组变旧)。
  * 只用公开入口; 不读私有 parser 字段; 不重写解析 (SDK 仍是唯一接收者和解码者)。
  * 用主机 clock, 不碰 python-can 帧 timestamp (其时基随后端而变, agx_cando 未核对)。
  * 回调在 SDK 收帧线程里**同步**执行, 按**注册顺序**依次调用 (driver_context.py:114-119)。SDK 自己的解码器也是
    这条链上的回调: 臂的在 SDK 构造时注册 (arm_driver_abstract.py:54), 夹爪的到 init_effector() 才注册
    (submodel_driver_context_abstract.py:18)。所以**监视器必须在对应解码器之后注册**, 回调触发时新值才已进缓存;
    夹爪组只在 attach 时 effector 已存在才跟踪 (由 sdk_arm 传 groups), 否则该组 unproven 原因 not_monitored。
    回调只做 int 比较 + 赋值, 异常全部吞掉并把监视器判为不可信。
  * SDK 没有注销接口: 每个 robot 实例只 attach 一次; deactivate() 后回调直接返回; 重连 = 新监视器新状态
    (不跨连接延续, 08: 不跨断流 / 重连拼接)。
  * SDK 版本锁定 PINNED_SDK_VERSION; 不符 / 装不上 / 注册失败 / 回调异常 -> 该监视器所有组恒为 unproven
    (08: 不用缓存或 enable 兜底)。
帧 ID (pyAgxArm 1.0.0 nero/default/parser.py, 测试里对已安装源码锁死): 关节 joint_12/34/56/7 = 0x2A5/6/7/9,
法兰 end_pose_xy/zrx/ryrz = 0x2A2/3/4, 夹爪状态 = 0x2A8。
"""
from __future__ import annotations

import itertools
import threading
from typing import Any

from realstack.core.clock import Clock
from realstack.core.types import RxEvidence

NERO_FEEDBACK_IDS: dict[str, tuple[int, ...]] = {
    "joint": (0x2A5, 0x2A6, 0x2A7, 0x2A9),
    "flange": (0x2A2, 0x2A3, 0x2A4),
    "gripper": (0x2A8,),
}
PINNED_SDK_VERSION = "1.0.0"
_AUTO = object()
_STREAM_IDS = itertools.count(1)  # 每个监视器一个编号 (进程内单调): 重连 = 新编号, q_history 据此断开


def installed_sdk_version() -> str | None:
    try:
        from importlib.metadata import version
        return version("pyAgxArm")
    except Exception:
        return None


class RxMonitor:
    def __init__(self, clock: Clock, groups: dict[str, tuple[int, ...]] | None = None):
        self.clock = clock
        self.stream_id = next(_STREAM_IDS)
        self._groups = {g: tuple(int(i) for i in ids) for g, ids in (groups or NERO_FEEDBACK_IDS).items()}
        self._ids = frozenset(i for ids in self._groups.values() for i in ids)
        self._lock = threading.Lock()
        self._t: dict[int, float] = {}
        self._n: dict[int, int] = {i: 0 for i in self._ids}
        self._active = False
        self._reason: str | None = "not_attached"
        self.callback_errors = 0

    # ---- 注册 (连接时调一次) ----
    def attach(self, robot: Any, *, sdk_version: Any = _AUTO) -> bool:
        """在 SDK 公开回调链上注册 on_frame。成功 True; 否则 False 且之后所有组恒为 unproven (reason 说明原因)。"""
        v = installed_sdk_version() if sdk_version is _AUTO else sdk_version
        if v != PINNED_SDK_VERSION:
            self._reason = f"sdk_version:{v}!={PINNED_SDK_VERSION}"
            return False
        try:
            ctx = robot.get_context()
            ctx.register_parser_packet_fun(self.on_frame)
        except Exception as e:
            self._reason = f"register_failed:{e!r}"
            return False
        self._active = True
        self._reason = None
        return True

    def deactivate(self) -> None:
        """SDK 不能注销回调: 置停用, 之后回调直接返回, 证据恒为 unproven。"""
        self._active = False
        if self._reason is None:
            self._reason = "deactivated"

    # ---- SDK 收帧线程 ----
    def on_frame(self, msg: Any) -> None:
        if not self._active:
            return
        try:
            aid = int(msg.arbitration_id)
            if aid not in self._ids:
                return
            t = self.clock.now()
            with self._lock:
                self._t[aid] = t
                self._n[aid] += 1
        except Exception as e:  # 绝不往 SDK 收帧线程里抛; 出过一次错就不再可信
            self.callback_errors += 1
            self._reason = f"callback_error:{e!r}"

    # ---- 读 (hub / 驱动线程) ----
    def evidence(self, group: str) -> RxEvidence:
        if group not in self._groups:  # 本监视器不跟踪这组 (如 attach 时夹爪解码器还没注册)
            return RxEvidence(group=group, state="unproven", t_rx=None, reason="not_monitored",
                              stream_id=self.stream_id)
        ids = self._groups[group]
        with self._lock:
            ts = [self._t.get(i) for i in ids]
            ns = tuple(self._n[i] for i in ids)
        reason = self._reason
        if reason is None and not self._active:
            reason = "deactivated"
        if reason is None:
            miss = [f"0x{i:X}" for i, t in zip(ids, ts) if t is None]
            if miss:
                reason = "never_received:" + ",".join(miss)
        if reason is not None:
            return RxEvidence(group=group, state="unproven", t_rx=None, counts=ns, reason=reason,
                              stream_id=self.stream_id)
        return RxEvidence(group=group, state="proven", t_rx=float(min(ts)), counts=ns, stream_id=self.stream_id)
