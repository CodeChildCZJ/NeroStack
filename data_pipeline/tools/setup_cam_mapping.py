"""相机标定 — 给每个 cv2 cam index 打标签 (wrist / high / skip),存 cam_mapping.json.

用法:
  python setup_cam_mapping.py [--out <项目>/nero_data/cam_mapping.json] [--max_idx 5]

默认输出路径:
  1. 命令行 --out 优先
  2. 环境变量 NERO_DATA_DIR / cam_mapping.json
  3. 项目根 nero_data/cam_mapping.json(项目根 = data_pipeline 的父目录)

每个 cam 拍一张预览,弹 cv2 窗口,按键:
  W = wrist (腕部相机)
  H = high  (第三视角)
  S = skip  (笔记本内置 / 不用)
  Q = quit

结果保存到 cam_mapping.json:
  {"cam_wrist": 1, "cam_high": 0}

collect.py 默认读这个 json,允许命令行 --cam_wrist/--cam_high 覆盖.
"""
import argparse, io, json, os, sys
from pathlib import Path
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import cv2
import numpy as np


def _default_cam_mapping_path() -> str:
    """避免跨包依赖 nero_data_ui — inline 同样的逻辑(3 行)."""
    env = os.environ.get("NERO_DATA_DIR")
    if env:
        return str(Path(env) / "cam_mapping.json")
    # 项目根 = setup_cam_mapping.py 所在 data_pipeline/tools/ 的 ../..
    project_root = Path(__file__).resolve().parent.parent.parent
    return str(project_root / "nero_data" / "cam_mapping.json")


def grab_one(idx: int):
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        return None
    for _ in range(5):
        cap.grab(); cap.retrieve()
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=_default_cam_mapping_path())
    p.add_argument("--max_idx", type=int, default=5)
    args = p.parse_args()

    mapping = {}
    print("=" * 60)
    print("每张照片:")
    print("  W = 腕部相机 (wrist)")
    print("  H = 第三视角 (high)")
    print("  S = 跳过 (笔记本/不用)")
    print("  Q = 退出")
    print("=" * 60)

    for idx in range(args.max_idx):
        frame = grab_one(idx)
        if frame is None:
            print(f"cam[{idx}] 打不开,跳")
            continue
        # overlay
        annotated = frame.copy()
        cv2.putText(annotated, f"cam_index = {idx}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(annotated, "W=wrist  H=high  S=skip  Q=quit", (10, frame.shape[0]-15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow(f"cam[{idx}] - press W/H/S/Q", annotated)
        print(f"\ncam[{idx}] 显示中,按键标注...", end="", flush=True)

        while True:
            key = cv2.waitKey(20) & 0xFFFF
            if key == ord('w') or key == ord('W'):
                mapping["cam_wrist"] = idx
                print(" -> WRIST")
                break
            elif key == ord('h') or key == ord('H'):
                mapping["cam_high"] = idx
                print(" -> HIGH")
                break
            elif key == ord('s') or key == ord('S'):
                print(" -> skip")
                break
            elif key == ord('q') or key == 27:
                print(" -> quit")
                cv2.destroyAllWindows()
                _maybe_save(mapping, args.out)
                return
        cv2.destroyAllWindows()

    _maybe_save(mapping, args.out)


def _maybe_save(mapping, out):
    if not mapping:
        print("\n[no mapping recorded, nothing saved]")
        return
    print(f"\n=== mapping ===")
    for k, v in mapping.items():
        print(f"  {k} = {v}")
    if "cam_wrist" not in mapping:
        print("[WARN] cam_wrist not set")
    if "cam_high" not in mapping:
        print("[WARN] cam_high not set")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(mapping, f, indent=2)
    print(f"\n→ saved to {out}")


if __name__ == "__main__":
    main()
