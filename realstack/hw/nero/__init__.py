"""realstack.hw.nero 层包 (见 test_layering.py 的依赖约束); 导入即注册 "nero_sdk" (arm/gripper) 与 "nero_can" (leader)。"""
from realstack.hw.nero import can_sniffer, sdk_arm  # noqa: F401
