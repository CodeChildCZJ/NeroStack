#!/usr/bin/env bash
set -euo pipefail
runtime="${NERO_ROS_RUNTIME:-$HOME/nero_ros2_runtime}"
vendor="$runtime/pyAgxArm"
revision=d90e234ba8e408cfa964b38aa9120b3131fc9f85
if [ ! -d "$vendor/.git" ]; then
  git -c http.version=HTTP/1.1 clone --depth 1 https://github.com/agilexrobotics/pyAgxArm.git "$vendor"
fi
if [ -n "$(git -C "$vendor" status --porcelain)" ]; then
  echo 'SDK source is modified; choose another runtime.' >&2
  exit 1
fi
if [ "$(git -C "$vendor" rev-parse HEAD)" != "$revision" ]; then
  git -C "$vendor" fetch origin "$revision"
  git -C "$vendor" checkout --detach "$revision"
fi
"$runtime/venv/bin/python" -m pip install --no-build-isolation "$vendor"
# Imports only: do not construct a driver or open a CAN device.
"$runtime/venv/bin/python" -c 'from pyAgxArm import resolve_firmware_profile; import pyAgxArm; print(pyAgxArm.__file__)'
