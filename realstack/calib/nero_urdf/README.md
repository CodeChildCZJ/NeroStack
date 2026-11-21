# NERO URDF (vendored)

来源: https://github.com/agilexrobotics/agx_arm_urdf  (AgileX 官方 URDF 汇总仓, **MIT License**, 见同目录 `LICENSE`)
commit: `680fa925cd00db7e2628563d2edc5540963045de` (2026-10-15), 取于 2026-11-10。

| 文件 | 原路径 | 改动 |
|---|---|---|
| `nero_description.urdf` | `nero/urdf/nero_description.urdf` | 无 (原样; mesh 路径保留但没带 mesh, 重力计算不需要) |
| `nero_with_flange_description.xacro` | `nero/urdf/nero_with_flange_description.xacro` | 无 (法兰转接盘 0.0477 kg) |
| `nero_with_gripper_description.xacro` | `nero/urdf/nero_with_gripper_description.xacro` | 无 (AgileX 夹爪: base 0.45 kg + 两指各 0.025 kg) |
| `LICENSE` | `LICENSE` | 无 |

用途: `realstack/dynamics/gravity.py` 只读 `nero_description.urdf`; 两个 xacro 只用来核对
`DEFAULT_GRIPPER_PAYLOAD` (见 `tests/test_dynamics_gravity.py::test_default_gripper_payload_matches_xacro`)。

与重力补偿官方示例 https://github.com/agilexrobotics/agilex-arm-gravity-compensation (分支 `imp`,
commit `8e2545c`, **无 LICENSE, 未收录**) 里的 `nero/nero/urdf/nero_description.urdf` 比较: 运动学与各 link 质量/质心
完全相同, 只差 (1) mesh 路径 (2) joint6 limit (0.95 vs 0.8727 rad) (3) link7 质量 1e-6 vs 1e-3 kg。
