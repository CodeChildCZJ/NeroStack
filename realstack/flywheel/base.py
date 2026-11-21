"""飞轮接口: 干预源协议 (实现在 Plan 2)。

对标: HG-DAgger (Kelly et al. 2019) 的 human-gated 接管信号 + π*0.6 RECAP 的 rollout 标注。
差异: 协议与事件类型定义在 core/events.py (ruling R2, 让 policy/loop 不依赖 flywheel), 此处只 re-export。
"""
from realstack.core.events import InterventionEvent, InterventionSource, NullInterventionSource

__all__ = ["InterventionEvent", "InterventionSource", "NullInterventionSource"]
