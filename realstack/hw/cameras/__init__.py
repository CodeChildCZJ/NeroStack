"""realstack.hw.cameras 层包 (见 test_layering.py 的依赖约束)。

相机来源: opencv (直连设备) / service (常驻相机服务的共享内存, 见 shm.py / service_cam.py);
统一入口 make_cameras / make_camera (factory.py) 按 hardware.camera_source 选。
"""
from realstack.hw.cameras import opencv_cam  # noqa: F401  注册 "opencv"
from realstack.hw.cameras import orbbec_cam  # noqa: F401  注册 "orbbec_v1" (只在 open 时 import SDK)
from realstack.hw.cameras import service_cam  # noqa: F401  注册 "service"
from realstack.hw.cameras.factory import make_camera, make_cameras, resolve_camera_source  # noqa: F401
