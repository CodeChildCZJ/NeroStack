"""文档守卫: 上机调参清单必须登记每个 "需上机标定" 的配置键, README 必须有 Plan 2a/2b 各节。

对标: 文档即契约 (docs-as-tests, 如 Django 的 docs 链接检查)。
差异: 只查键名/章节是否出现, 不查内容正确性 (内容由评审把关)。
"""
from realstack.config.loader import PKG


def test_tuning_doc_exists_and_mentions_every_required_key():
    doc = (PKG / "docs" / "TUNING_ON_ROBOT.md").read_text(encoding="utf-8")
    for key in ("control.streaming.rate_hz", "control.mit.rate_hz", "control.mit.kp", "control.mit.kd",
                "safety.torque.thresholds_nm", "policy.executor_params.prefetch_lead",
                "policy.executor_params.blend_lead", "policy.executor_params.rtc_delay_steps",
                "policy.executor_params.rtc_prefix_atol", "stale_s", "safety.fault_hold_after",
                "hardware.sdk_joint_limits_from_safety", "safety.joint_limits_file",
                "hardware.camera_latency_file", "teleop.leader_gripper_scale",
                "teleop.align_tol_gripper_mm", "teleop.align_tol_deg", "teleop.blend_s",
                "collect.linkage_check_tol_deg", "hardware.leader.stale_s", "固件联动仍关闭",
                "collect.linkage_watch_tol_deg", "collect.linkage_watch_frames", "h…g"):
        assert key in doc, key


def test_readme_has_plan2a_and_plan2b_sections():
    doc = (PKG / "README.md").read_text(encoding="utf-8")
    for sec in ("执行方式", "运控后端", "动作插件", "干预键位", "延迟标定", "对齐检查", "评测协议", "运行分析",
                "bench_ref_prefetch", "bench_ref_blend", "bench_ref_latch", "bench_ref_streaming", "bench_ref_mit",
                "TUNING_ON_ROBOT.md"):
        assert sec in doc, sec


def test_tuning_doc_has_plan3_onrobot_items():
    doc = (PKG / "docs" / "TUNING_ON_ROBOT.md").read_text(encoding="utf-8")
    for key in ("teleop.pending_ttl_s", "hardware.leader.enabled", "hardware.leader.source",
                "check_grip_lead", "nero_data_collector_realstack", "follower_gripper_missing",
                "0x15X", "混训", "转发频率"):
        assert key in doc, key


def test_readme_has_plan3_sections():
    doc = (PKG / "README.md").read_text(encoding="utf-8")
    for sec in ("采集 (两种模式)", "DAgger 接管", "导出 (三种动作约定)", "UI 后端切换",
                "collect_linkage", "collect_software", "bench_ref_dagger", "handback_waiting",
                "commanded_t", "follower_t1", "leader_t", "segment_kind", "run_outcome", "is_run_tail",
                "tail_dropped", "run_video_mp4v", "video_ticks.npy", "ds[0]", "NERO_UI_BACKEND",
                "nero_data_collector_realstack", "robot.disconnect", "init_effector_once",
                "P3-R1", "P3-R2", "P3-R3", "P3-R4", "P3-R5"):
        assert sec in doc, sec
