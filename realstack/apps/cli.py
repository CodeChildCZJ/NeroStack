"""realstack 命令行总入口: run / probe / home / recover / replay / cam-service 等子命令分发。

对标: LeRobot lerobot-record / lerobot-replay CLI + ros2 run <pkg> <node> (一个入口多个动词)。
差异: 子命令各自解析参数 (argv 透传), 便于 run.main / ops 直接注入测试; 帮助文本只用 ASCII + 中文
      (GBK 终端打不出特殊符号, 历史: vla.client --help 崩)。退出码: 0 成功, 非 0 失败。
"""
from __future__ import annotations

import sys

USAGE = """用法: python -m realstack <命令> [参数]

命令:
  run      推理上机 (--profile --tag --dry-run --max-steps --set --live-viz)
  probe    只读体检: 不使能, 不动臂
  home     使能并回 SAFE_HOME
  recover  清错 + 解抱闸 + 回 SAFE_HOME
  replay   离线回放旧 traj npz, 校验与旧版逐帧一致
  eval     评测协议: new / run / report
  analyze  运行分析 (时序/冻结占比/交接跳变/漂移/安全触发)
  latency-probe  相机延迟探针 (屏幕时钟二维码, 写 calib/camera_latency.yaml)
  align-check    多流时间对齐检查 (各流偏移/相机间差/图像陈旧率)
  collect  采集 (--profile collect_linkage|collect_software --dataset-dir; space/s/backspace/esc)
  export   rollout 导出 (--runs --out --format --convention --segments --task)
  gravity-check  重力模型上机验证 (从臂慢速走安全姿态, 采静态力矩对比 URDF 模型; --fake 演练 / --compare 离线)
  rlt-collect  DAgger+RLT 合一采集 (= nero_rlt.collect): rlt-collect t1 --port 9246; 1 抓成 / 2 插成 / f 失败
  rlt      RLT actor 推理 (= nero_rlt.rlt_run): rlt --mode held-shadow | evaluation (先开 18505 隧道)
  gripper  只动夹爪: 0 闭 / 1 开 / 0~1 比例 / 40mm (不动臂; home 会把夹爪闭上, 夹着东西时先 open)
  zero-g   MIT + 重力前馈: 自检前馈/阻尼方向后逐档降刚度到零重力手拖 (--fake 演练)
  leader-probe  主臂 零力拖动<->受控 切换探针 (主臂镜像可行性; 每步 Enter 确认, 从臂只读)
  doctor   上机体检: CAN / 主臂模式 / 相机 / server / USB 暂停, 每项给修复指令 (--fix-leader --reset-can --port)
  can-enum 枚举主臂/从臂 USB-CAN 通道 (只读)
  cam-map  枚举本机摄像头并生成 cam_mapping.json (--scan | --set high=0 wrist=1)
  fw-limits 只读查询从臂固件限位与速度表
  cam-service  常驻相机服务: 独占相机 + 预览窗口, 其他命令自动从它取帧 (--profile --no-view; 互斥, 只能起一个)
  calib-preview 棋盘格实时检测预览 (标定前检查视野与清晰度)
  calib-auto    自动采集手眼标定序列 (--plan-only 离线预览计划)
  calib-chain   离线闭链手眼/内参标定解算
  hover-check   手眼标定悬停验收 (接受 --calibration-root / NERO_CALIBRATION_ROOT)
  dagger   DAgger 采集: tag 自动编号 + 任务预设 + z 撤销接管段 + 结束问保留/丢 (dagger s1 [--task socket|block --port])
  dagger-export 一键导出 DAgger 接管段 (跳过 z 撤销段)
  view-raw 看原始采集数据 (两路相机 + 夹爪/高度), 标坏条/裁剪; --apply [--yes] 挪到 <批次>__rejected/

用 python -m realstack <命令> --help 查看各命令参数。"""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(USAGE)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "run":
        from realstack.apps.run import main as run_main
        return 0 if run_main(rest) == "ok" else 1  # interrupted / error / fault / hold 都非 0 (R16)
    if cmd == "probe":
        from realstack.apps.ops import probe_main
        return probe_main(rest)
    if cmd == "home":
        from realstack.apps.ops import home_main
        return home_main(rest)
    if cmd in ("rlt-collect", "rlt"):   # 可选扩展包 nero_rlt (优先直接 import 已安装包, 否则读 NERO_RLT_ROOT)
        import importlib
        import os as _os
        import sys as _sys
        from pathlib import Path as _P
        mod_name = "nero_rlt.collect" if cmd == "rlt-collect" else "nero_rlt.rlt_run"
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError as exc:
            if exc.name not in ("nero_rlt", mod_name):
                raise
            env_root = _os.environ.get("NERO_RLT_ROOT")
            if env_root:
                nr = _P(env_root).expanduser().resolve()
                if (nr / "nero_rlt").is_dir() and str(nr) not in _sys.path:
                    _sys.path.insert(0, str(nr))
                    mod = importlib.import_module(mod_name)
                else:
                    print(f"[{cmd}] NERO_RLT_ROOT 未包含 nero_rlt 包: {nr}", file=sys.stderr)
                    return 2
            else:
                print(
                    f"[{cmd}] 未安装可选扩展包 nero_rlt。请先 pip install -e <nero_rlt> 或设置 NERO_RLT_ROOT。",
                    file=sys.stderr,
                )
                return 2
        return mod.main(rest)
    if cmd == "gripper":
        from realstack.apps.ops import gripper_main
        return gripper_main(rest)
    if cmd == "recover":
        from realstack.apps.ops import recover_main
        return recover_main(rest)
    if cmd == "doctor":
        from realstack.apps.doctor import doctor_main
        return doctor_main(rest)
    if cmd == "can-enum":
        from realstack.apps.can_enum import main as can_enum_main
        return can_enum_main(rest)
    if cmd == "cam-map":
        from realstack.apps.cam_map import main as cam_map_main
        return cam_map_main(rest)
    if cmd == "fw-limits":
        from realstack.apps.fw_limits import main as fw_limits_main
        return int(fw_limits_main(rest) or 0)
    if cmd == "calib-preview":
        from realstack.apps.calib_preview import main as calib_preview_main
        return calib_preview_main(rest)
    if cmd == "calib-auto":
        from realstack.apps.calib_auto import main as calib_auto_main
        return calib_auto_main(rest)
    if cmd == "calib-chain":
        from realstack.apps.calib_chain import main as calib_chain_main
        return calib_chain_main(rest)
    if cmd == "hover-check":
        from realstack.apps.hover_check import main as hover_check_main
        return hover_check_main(rest)
    if cmd == "dagger-export":
        from realstack.apps.dagger_export import main as dagger_export_main
        return dagger_export_main(rest)
    if cmd == "replay":
        from realstack.apps.replay import replay_main
        return replay_main(rest)
    if cmd == "eval":
        from realstack.apps.eval_cli import eval_main
        return eval_main(rest)
    if cmd == "analyze":
        from realstack.apps.analyze_cli import analyze_main
        return analyze_main(rest)
    if cmd == "latency-probe":
        from realstack.apps.latency_probe import latency_probe_main
        return latency_probe_main(rest)
    if cmd == "align-check":
        from realstack.apps.analyze_cli import align_check_main
        return align_check_main(rest)
    if cmd == "collect":
        from realstack.apps.collect import collect_main
        return collect_main(rest)
    if cmd == "dagger":
        from realstack.apps.dagger_run import main as dagger_main
        return dagger_main(rest)
    if cmd == "export":
        from realstack.apps.export_cli import export_main
        return export_main(rest)
    if cmd == "gravity-check":
        from realstack.apps.gravity_check import gravity_check_main
        return gravity_check_main(rest)
    if cmd == "zero-g":
        from realstack.apps.zero_g import zero_g_main
        return zero_g_main(rest)
    if cmd == "leader-probe":
        from realstack.apps.leader_probe import leader_probe_main
        return leader_probe_main(rest)
    if cmd == "cam-service":
        from realstack.apps.cam_service import cam_service_main
        return cam_service_main(rest)
    if cmd == "view-raw":
        from realstack.apps.view_raw import view_raw_main
        return view_raw_main(rest)
    print(f"未知命令: {cmd}\n\n{USAGE}", file=sys.stderr)
    return 2
