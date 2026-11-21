# Configs

按 YAML/JSON 放任务/录制/相机/标定参数。

例子：
- `recording.yaml` — 哪些话题录、采样率、压缩参数
- `camera.yaml` — 相机分辨率、曝光 (现实中相机配置在 realstack profile 的 hardware.cameras / hardware.depth)
- `nero_workspace.yaml` — 工作空间限位、急停阈值
- `tasks/<task_name>.yaml` — 单个 VLA 任务的描述 / prompt / 成功判定
