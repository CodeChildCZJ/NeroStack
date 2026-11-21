# legacy_ref
来源: vla/protocol.py, vla/safety.py (工作区版本, 含未提交改动), experiments/agilex_route/client_b.py:101-121 (build_b_obs)。
复制时 git rev-parse HEAD = 43804e8fd7efe97f45b5f8f9a2a3a559c1e00ea1
这些文件只作测试参照, 永不修改。

## Plan 3 Task 1 — 旧采集参照 (2026-11-09)
来源全部取自 commit 3f3693e532ad6b5c2bb10b70e4dcd397fc079df5 的 git 树 (不是工作区); 这 4 个源文件在 3f3693e
与复制时 HEAD 0aa802a22df4b05c6646f773bc4e10b8aa025864 之间无改动, 主工作区版本与之内容相同 (can_streamer.py /
record_b_raw.py 仅行尾 CRLF 不同), 即不含 czj 未提交改动。
- `can_streamer.py`      = data_pipeline/core/can_streamer.py 原样 (头部加 7 行注释, 其后逐字节相同)
- `lerobot_recorder.py`  = data_pipeline/core/recorder.py 原样 (头部加 8 行注释, 其后逐字节相同; 无包内 import, 改写 0 行)
- `raw_episode_writer.py`= experiments/agilex_route/record_b_raw.py 中 norm_grip (L123-130) + RawEpisodeWriter (L134-172) 机械摘取
- `record_tick.py`       = nero_data_ui/controllers/recorder_controller.py `_RecordThread._run_loop` L188-238 改写为纯函数
  `legacy_record_tick(...)`; 判定/阈值/组帧逐行不改, 差异见其 docstring

## Plan 2a Task 8 — 旧 profile 快照 (2026-11-09)
- `plan1_profile_snapshots.json` = `profile_snapshot(load_profile(name))` 对 9 个旧 profile, 取自 `git archive 3f3693e realstack` 解包后运行 (Plan 1 合入 exp 的 commit); 路径归一为 `<PKG>` / `<ROOT>`。test_profiles_plan2a 用它守 "旧 profile 不漂, 新字段只取默认值"。
