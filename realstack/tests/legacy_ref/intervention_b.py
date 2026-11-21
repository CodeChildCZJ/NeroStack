"""冻结参照: client_b 干预块 (多轴 bias ramp + force_grip 覆盖), 纯函数化。

来源: experiments/agilex_route/client_b.py (主 checkout 工作区版本, 第 236-311 行, 含未提交的 mp4 改动;
      干预逻辑本身与 commit 3387cdc6555b831245dcbccc5418cc6cdce89a2a 中的一字不差)。
复制时 realstack 分支 HEAD = 5bd76995535b96ede8a076bbb1420f224a8dc3a9。
只做机械改写: 去掉 env / viz / print / traj 记录; 按键从 cv2 waitKey 码改成单字符 press(key)。
时序: 旧代码在第 k 拍下发之后才读键, 键在第 k+1 拍生效 —— 本类 press() 之后的下一次 apply() 即生效。
永不修改。
"""
from __future__ import annotations

import numpy as np

AX = {"j2": 1, "j4": 3, "j7": 6}           # 名 -> 关节 index (1-indexed jN)
KEYMAP = {'j': ("j7", -5.0), 'k': ("j7", +5.0),
          'u': ("j4", -5.0), 'i': ("j4", +5.0),
          'n': ("j2", -5.0), 'm': ("j2", +5.0)}


class LegacyInterventionB:
    def __init__(self):
        self.bias_tgt = {k: 0.0 for k in AX}   # 按键改的目标 bias (deg)
        self.bias_app = {k: 0.0 for k in AX}   # 实际叠加 (每帧朝 tgt ramp<=3°/帧, czj 限速)
        self.force_grip = None                 # c=0.0(闭) / o=76.0(张) / r=None(还原)

    def press(self, key: str):
        label = None
        if key in KEYMAP:
            _nm, _stp = KEYMAP[key]; self.bias_tgt[_nm] += _stp
            label = f"{_nm}_bias {_stp:+.0f} (tgt {self.bias_tgt[_nm]:+.0f})"
        elif key == 'c': self.force_grip = 0.0;  label = "FORCE CLOSE 0mm"
        elif key == 'o': self.force_grip = 76.0; label = "FORCE OPEN 76mm"
        elif key == 'r':
            for _nm in self.bias_tgt: self.bias_tgt[_nm] = 0.0
            self.force_grip = None; label = "RESET all intervention"
        return label

    def apply(self, raw8, state_grip, safety_filter, intervention: bool = True):
        """raw8 = 模型原始绝对 8 维 (deg/mm); 返回 (safe8, bias_app 拷贝, force_grip)。"""
        raw8 = np.asarray(raw8, dtype=np.float32)
        # ── intervention: 多轴 bias (各轴 ramp<=3°/帧) 叠加到 raw 再过 safety; force_grip 覆盖夹爪 ──
        work = raw8.copy()
        if intervention:
            for _nm, _idx in AX.items():
                _db = float(np.clip(self.bias_tgt[_nm] - self.bias_app[_nm], -3.0, 3.0))
                self.bias_app[_nm] += _db
                work[_idx] += self.bias_app[_nm]
        safe8 = safety_filter.filter(work, state_gripper_mm=state_grip)
        if intervention and self.force_grip is not None:
            safe8[7] = float(self.force_grip)               # 夹爪覆盖 (force close/open)
        return safe8, dict(self.bias_app), self.force_grip
