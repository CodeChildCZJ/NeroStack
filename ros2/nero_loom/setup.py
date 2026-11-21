# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Install the small ROS launch and sensor adapter package."""

from glob import glob

from setuptools import setup

setup(
    name="nero_loom",
    version="0.1.0",
    packages=["nero_loom"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/nero_loom"]),
        ("share/nero_loom", ["package.xml"]),
        ("share/nero_loom/launch", glob("launch/*.launch.py")),
        ("share/nero_loom/config", glob("config/*.yaml")),
    ],
    entry_points={
        "console_scripts": [
            "runtime = nero_loom.runtime:main",
            "rectified_info = nero_loom.camera_info:main",
            "command_gate = nero_loom.command_gate:main",
            "vendor_feedback = nero_loom.vendor_feedback:main",
            "camera_tf = nero_loom.camera_tf:main",
        ]
    },
    license="Apache-2.0",
)
