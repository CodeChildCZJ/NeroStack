"""realstack doctor: 上机前 / 出问题时一键体检 (只读), 每项给出结论 + 修复指令。可选修复: --fix-leader / --reset-can。

2026-11-19 czj: 一天里 CAN 掉线 3 次、适配器坏状态让进程直接崩、主臂卡在受控模式、相机反复掉 / 消失、
     推理 server 隧道断 —— 每次都要人肉排查。这里把当天验证过的判断方法固化下来 (见 docs/TUNING_ON_ROBOT.md §12)。
检查项:
  1. CAN 总线    子进程里跑 can_detect.scan (适配器坏状态时 agx_cando 打开通道会让进程 0xc0000374 堆崩溃, 放子进程里
                 才不会把 doctor 自己带走)。判: 正常 (一主一从) / 主臂卡在受控 (两条都是从臂帧) / 无帧 / 适配器坏。
  2. 主臂身份    两条都是从臂帧时, 按固件 j7 上限认主臂 (主臂 90 / 从臂 98, 11-19 实测), 只读。
  3. 相机        Windows 枚举到几台 Orbbec (VID_2BC5 PID_0559) + 常驻相机服务各路帧率。
  4. 推理 server --port 给了才查: 127.0.0.1:<port> 取 metadata (经 ssh 隧道)。
  5. USB 选择性暂停 (powercfg; 11-19 已关)。
修复:
  --fix-leader  对认出的主臂通道发 set_leader_mode (切回零力拖动)。只在 "两条都是从臂帧" 且按 j7 上限认得出主臂时才发。
                11-21: 主臂有关节在它自己的限位外时先 10% 速度收回限位内 3 deg 再切 (否则固件不认)。
  --reset-can   弹 UAC, 用 pnputil 重启所有 candleLight 适配器 (适配器坏状态 / 打开即崩时)。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

CRASH_CODES = {3221226356: "0xc0000374 堆损坏", -1073740940: "0xc0000374 堆损坏", 3221225477: "0xc0000005 访问违例",
               -1073741819: "0xc0000005 访问违例"}
LEADER_J7_MAX = 90.0
FOLLOWER_J7_MAX = 98.0

_SCAN = "from realstack.hw.nero.can_detect import scan; import json; print('SCAN=' + json.dumps(scan(listen_s=1.0)))"
_J7 = """
import math, sys, time, json
from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config
out = {}
for ch in sys.argv[1:]:
    r = AgxArmFactory.create_arm(create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=NeroFW.V112,
                                                       interface='agx_cando', channel=ch))
    r.connect(); time.sleep(0.4)
    m = r.get_joint_angle_vel_limits(7, timeout=1.0)
    out[ch] = None if m is None or m.msg is None else round(math.degrees(m.msg.max_angle_limit), 1)
    try: r.disconnect()
    except Exception: pass
print('J7=' + json.dumps(out))
"""
_FIX = """
import sys, time, math, json
from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config
r = AgxArmFactory.create_arm(create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=NeroFW.V112,
                                                   interface='agx_cando', channel=sys.argv[1]))
r.connect(); time.sleep(0.4)
# 11-21: 主臂关节停在它自己的固件限位外时 (镜像断线后可能), 固件拒绝 set_leader_mode, 断电重启也切不回 ->
#   先在受控模式下 10% 速度只把超限关节收回限位内 3 deg, 再切。没超限就直接切 (同旧行为)。
MARGIN = math.radians(3.0)
lim = [r.get_joint_angle_vel_limits(j, timeout=1.0) for j in range(1, 8)]
ja = r.get_joint_angles()
if ja is not None and all(l is not None and l.msg is not None for l in lim):
    q = list(ja.msg)
    lo = [l.msg.min_angle_limit for l in lim]; hi = [l.msg.max_angle_limit for l in lim]
    tgt = [min(max(x, a + MARGIN), b - MARGIN) if (x < a or x > b) else x for x, a, b in zip(q, lo, hi)]
    over = [i + 1 for i, (x, t) in enumerate(zip(q, tgt)) if abs(x - t) > 1e-9]
    if over:
        print('OVER_LIMIT=' + json.dumps(', '.join('j%d %.1f->%.1f' % (j, math.degrees(q[j - 1]), math.degrees(tgt[j - 1])) for j in over)))
        t0 = time.time()
        while not r.enable() and time.time() - t0 < 5: time.sleep(0.2)
        r.set_speed_percent(10); r.set_motion_mode(r.OPTIONS.MOTION_MODE.J)
        t0 = time.time()
        while time.time() - t0 < 15:
            r.move_j(tgt); time.sleep(0.1)
            cur = r.get_joint_angles()
            if cur is not None and max(abs(c - t) for c, t in zip(cur.msg, tgt)) < math.radians(1.0): break
        print('MOVED_IN=' + str([round(math.degrees(x), 1) for x in r.get_joint_angles().msg]))
else:
    print('LIMITS_UNKNOWN (查不到限位或关节角, 直接切)')
r.set_leader_mode()
ok = False
for _ in range(15):
    time.sleep(0.2)
    if r.get_leader_joint_angles() is not None: ok = True; break
print('LEADER_BACK=' + str(ok))
"""


def _py(code: str, args=(), timeout=40) -> tuple[int | None, str]:
    """子进程跑一段 python (同解释器, 仓库根在 cwd)。-> (退出码 / None=超时, 输出)。"""
    try:
        p = subprocess.run([sys.executable, "-B", "-c", code, *args], capture_output=True, text=True,
                           timeout=timeout, encoding="utf-8", errors="replace",
                           env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return None, "超时"


def _tagged(out: str, tag: str):
    for line in out.splitlines():
        if line.startswith(tag + "="):
            return json.loads(line[len(tag) + 1:])
    return None


def classify_can(rc: int | None, scan: dict | None) -> tuple[str, dict]:
    """-> (状态, 细节)。状态: ok / leader_stuck_controlled / no_frames / adapter_bad / partial / timeout / error。"""
    if rc is None:
        return "timeout", {}
    if rc != 0 or scan is None:
        return ("adapter_bad" if rc in CRASH_CODES else "error"), {"rc": rc, "crash": CRASH_CODES.get(rc)}
    roles = {}
    for ch, c in scan.items():
        f, ld = int(c.get("follower", 0)), int(c.get("leader", 0))
        roles[ch] = "leader" if ld > 50 and f == 0 else "follower" if f > 50 and ld == 0 else "silent" if f + ld == 0 \
            else "mixed"
    vals = sorted(roles.values())
    if vals == ["follower", "leader"]:
        return "ok", roles
    if vals == ["follower", "follower"]:
        return "leader_stuck_controlled", roles
    if all(v == "silent" for v in vals):
        return "no_frames", roles
    return "partial", roles


def pick_leader_by_j7(j7: dict | None) -> str | None:
    if not j7:
        return None
    hits = [ch for ch, v in j7.items() if v is not None and abs(v - LEADER_J7_MAX) < 1.0]
    others = [ch for ch, v in j7.items() if v is not None and abs(v - FOLLOWER_J7_MAX) < 1.0]
    return hits[0] if len(hits) == 1 and len(others) == len(j7) - 1 else None


def _ps(cmd: str, timeout=30) -> str:
    try:
        return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True,
                              timeout=timeout, encoding="utf-8", errors="replace").stdout
    except Exception as e:  # noqa: BLE001
        return f"ERR {e!r}"


def _say(ok: bool | None, title: str, msg: str = "", fix: str = ""):
    mark = {True: "[ OK ]", False: "[FAIL]", None: "[WARN]"}[ok]
    print(f"{mark} {title}" + (f": {msg}" if msg else ""))
    if fix:
        for line in fix.strip().splitlines():
            print(f"         -> {line}")


def check_can(fix_leader: bool) -> bool:
    rc, out = _py(_SCAN)
    st, d = classify_can(rc, _tagged(out, "SCAN"))
    if st == "ok":
        lead = [c for c, r in d.items() if r == "leader"][0]
        global FOLLOWER_CH
        FOLLOWER_CH = [c for c, r in d.items() if r == "follower"][0]
        _say(True, "CAN", f"主臂 ch{lead} (零力拖动) / 从臂 ch{[c for c, r in d.items() if r == 'follower'][0]}")
        return True
    if st == "adapter_bad":
        _say(False, "CAN", f"打开通道时进程崩溃 ({d.get('crash')}) = USB-CAN 适配器卡在坏状态",
             "python -m realstack doctor --reset-can   (弹 UAC 点是; 软件重启适配器)\n不行就物理拔插两个适配器")
        return False
    if st == "no_frames":
        _say(False, "CAN", "两个通道都打得开但一帧都没有 (掉线或主臂静默后常见)",
             "先 python -m realstack doctor --reset-can; 仍无帧 -> 物理拔插两个适配器\n"
             "若单路主臂静默: 主臂断电 30 s 再上电等 1 分钟; 还不行检查指示灯 / 急停 / CAN 线")
        return False
    if st == "leader_stuck_controlled":
        rc2, out2 = _py(_J7, list(d.keys()))
        lead = pick_leader_by_j7(_tagged(out2, "J7"))
        if lead is None:
            _say(False, "CAN", f"两条都是从臂帧 (主臂卡在受控模式), 但按 j7 上限认不出主臂 ({_tagged(out2, 'J7')})",
                 "主臂断电重上电 (回到主臂模式)")
            return False
        if not fix_leader:
            _say(False, "CAN", f"主臂卡在受控模式 (ch{lead}, j7 上限 90 认出); 镜像 / 探针中途断线会留下这个状态",
                 "python -m realstack doctor --fix-leader   (对 ch%s 发 set_leader_mode)" % lead)
            return False
        rc3, out3 = _py(_FIX, [lead])
        ok = "LEADER_BACK=True" in out3
        moved = _tagged(out3, "OVER_LIMIT")
        note = f" (先把超限关节收回限位内: {moved})" if moved else ""
        _say(ok, "CAN", f"已对 ch{lead} 发 set_leader_mode{note} -> {'主臂回到零力拖动' if ok else '没切回: ' + out3[-300:]}",
             "" if ok else "主臂断电重启后再跑一次 --fix-leader; 还不行看主臂指示灯 / 急停")
        return ok
    _say(False, "CAN", f"状态 {st}: {d} {'' if rc == 0 else out[-300:]}",
         "拔插两个适配器后重跑 doctor")
    return False


FOLLOWER_CH: str | None = None
_GRIP = """
import sys, time, json
from pyAgxArm import AgxArmFactory, ArmModel, NeroFW, create_agx_arm_config
r = AgxArmFactory.create_arm(create_agx_arm_config(robot=ArmModel.NERO, firmeware_version=NeroFW.V112,
                                                   interface='agx_cando', channel=sys.argv[1]))
r.connect(); time.sleep(0.5)
e = r.init_effector(r.OPTIONS.EFFECTOR.AGX_GRIPPER)
g = None
for _ in range(10):
    time.sleep(0.2); g = e.get_gripper_status()
    if g is not None: break
if g is None: print('GRIP=null')
else:
    f = g.msg.foc_status
    k = ('driver_enable_status', 'driver_error_status', 'motor_overheating', 'driver_overheating', 'driver_overcurrent', 'voltage_too_low')
    d = {x: bool(getattr(f, x, False)) for x in k}; d['width_mm'] = round(1000 * g.msg.value, 1)
    print('GRIP=' + json.dumps(d))
"""


def classify_gripper(d: dict | None) -> tuple[bool | None, str]:
    """-> (ok, 文本)。只读: 有驱动报错 = FAIL (开合命令会被忽略); 未使能但无报错 = OK (第一次下发命令会使能)。"""
    if d is None:
        return None, "读不到夹爪状态"
    bad = [k for k in ("driver_error_status", "motor_overheating", "driver_overheating", "driver_overcurrent",
                       "voltage_too_low") if d.get(k)]
    if bad:
        return False, f"驱动报错 {bad}, 使能={d.get('driver_enable_status')}, 开口 {d.get('width_mm')} mm"
    return True, f"无报错, 使能={d.get('driver_enable_status')}, 开口 {d.get('width_mm')} mm"


def check_gripper() -> bool:
    if FOLLOWER_CH is None:
        return True   # CAN 没过, 已经报了
    rc, out = _py(_GRIP, [FOLLOWER_CH])
    ok, msg = classify_gripper(_tagged(out, "GRIP") if rc == 0 else None)
    _say(ok, "从臂夹爪", msg, "" if ok is not False else
         "python -m realstack gripper reset   (清驱动报错; 过热的话先凉 10 分钟)\n"
         "清完 python -m realstack gripper 1 试开合; 反复过热 = 夹爪长时间夹着东西使劲, 别让它夹着停")
    return ok is not False


def check_cameras() -> bool:
    out = _ps("(Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match 'VID_2BC5&PID_0559\\\\' }).InstanceId")
    serials = [s.strip().split("\\")[-1] for s in out.splitlines() if s.strip()]
    ok_enum = len(serials) >= 2
    _say(ok_enum, "相机枚举", f"Windows 认到 {len(serials)} 台 Orbbec {serials}",
         "" if ok_enum else "少的那台 USB 线两头重插 (有时需重插 2-3 次); 若开了 cam-service 请重启")
    try:
        from realstack.hw.cameras.shm import probe_segment, segment_alive
        s0 = {c: probe_segment(c) for c in ("high", "wrist")}
        if not all(segment_alive(i) for i in s0.values()):
            _say(None, "相机服务", "常驻 cam-service 未启动 (直连相机采数 / probe 可忽略)",
                 "如需多进程共享画面再启: python -m realstack cam-service --profile collect_software")
            return ok_enum
        time.sleep(2.0)
        fps = {c: round((probe_segment(c).latest_seq - s0[c].latest_seq) / 2.0, 1) for c in s0}
        bad = [c for c, v in fps.items() if v < 20]
        _say(not bad, "相机服务", f"帧率 {fps}",
             "" if not bad else f"{bad} 不出帧: 拔插过 USB 后常见 -> 关掉 cam-service 重开; 还不行看相机枚举")
        return ok_enum and not bad
    except Exception as e:  # noqa: BLE001
        _say(False, "相机服务", repr(e))
        return False


def check_server(port: int, host: str = "127.0.0.1") -> bool:
    code = ("from openpi_client import websocket_client_policy as w; import json, sys;"
            "print('META=' + json.dumps(w.WebsocketClientPolicy(host=sys.argv[1], port=int(sys.argv[2])).get_server_metadata()))")
    os.environ["NO_PROXY"] = f"{host},127.0.0.1,localhost," + os.environ.get("NO_PROXY", "")
    rc, out = _py(code, args=[host, str(port)], timeout=30)
    meta = _tagged(out, "META") if rc == 0 else None
    _say(meta is not None, f"推理 server {host}:{port}", meta.get("config_name", meta) if meta else "连不上",
         "" if meta else f"若走隧道: ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 "
                         f"-L 127.0.0.1:{port}:127.0.0.1:{port} <user>@<gpu-host>\n"
                         f"确认服务端已启动且监听 {port} 端口，并检查 NO_PROXY 包含 {host}")
    return meta is not None


def check_usb_suspend() -> None:
    out = _ps("powercfg /query SCHEME_CURRENT 2a737441-1930-4402-8d77-b2bebba308a3 "
              "48e6b7a6-50f5-4782-a5d4-53bb8f07e226")
    import re
    idx = re.findall(r"0x[0-9a-fA-F]{8}", out)[-2:]   # 输出末两项 = 当前交流 / 直流设置索引 (中文系统输出 GBK, 不靠文字匹配)
    off = len(idx) == 2 and all(int(v, 16) == 0 for v in idx)
    _say(True if off else None, "USB 选择性暂停", "已关" if off else f"未关或读不到 ({idx})",
         "" if off else "管理员 powercfg 关掉 (见 TUNING_ON_ROBOT §12)")


def reset_can() -> None:
    ids = [s.strip() for s in _ps("(Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match "
                                  "'^USB\\\\VID_1D50&PID_606F\\\\' }).InstanceId").splitlines() if s.strip()]
    if not ids:
        _say(False, "reset-can", "没找到 candleLight 适配器 (VID_1D50 PID_606F)", "物理拔插两个适配器")
        return
    log = os.path.join(os.environ.get("TEMP", "."), "realstack_canrst.txt")
    inner = "; ".join(f"pnputil /restart-device '{i}' *>> '{log}'" for i in ids)
    import base64
    enc = base64.b64encode(inner.encode("utf-16-le")).decode()
    if os.path.exists(log):
        os.remove(log)
    _ps(f"Start-Process powershell -Verb RunAs -Wait -ArgumentList '-NoProfile -EncodedCommand {enc}'", timeout=120)
    txt = open(log, encoding="utf-16", errors="replace").read() if os.path.exists(log) else ""
    n = txt.count("成功") + txt.lower().count("success")
    _say(n == len(ids), "reset-can", f"重启 {n}/{len(ids)} 个适配器",
         "" if n == len(ids) else "UAC 没点是 / 失败 -> 物理拔插")


def doctor_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="python -m realstack doctor", description="上机体检 (只读) + 常见修复; 详见 TUNING_ON_ROBOT §12")
    ap.add_argument("--host", default=None, help="推理 server 地址 (默认 NERO_POLICY_HOST 或 127.0.0.1)")
    ap.add_argument("--port", type=int, default=None, help="顺带查推理 server 端口")
    ap.add_argument("--fix-leader", action="store_true", help="主臂卡在受控模式时发 set_leader_mode 切回零力拖动")
    ap.add_argument("--reset-can", action="store_true", help="UAC 软件重启所有 candleLight 适配器, 然后再体检")
    a = ap.parse_args(argv)
    if a.reset_can:
        reset_can()
        time.sleep(2.0)
    ok = check_can(a.fix_leader)
    ok = check_gripper() and ok
    ok = check_cameras() and ok
    if a.port:
        host = a.host or os.environ.get("NERO_POLICY_HOST") or "127.0.0.1"
        ok = check_server(a.port, host=host) and ok
    check_usb_suspend()
    print("\n体检通过, 可以上机" if ok else "\n有 FAIL 项: 按 -> 后面的指令处理, 处理完重跑 python -m realstack doctor")
    return 0 if ok else 1
