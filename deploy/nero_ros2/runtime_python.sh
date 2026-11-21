#!/usr/bin/env bash
# ROS uses the system interpreter; expose packages from its dedicated runtime.
nero_use_runtime_python() {
  local python="${NERO_ROS_RUNTIME:-$HOME/nero_ros2_runtime}/venv/bin/python"
  if [ ! -x "$python" ]; then
    echo "Build the NERO ROS runtime before launching its nodes." >&2
    return 1
  fi
  local site bootstrap
  site="$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" || return
  bootstrap="$(cd "$(dirname "${BASH_SOURCE[0]}")/python_site" && pwd)" || return
  export NERO_RUNTIME_SITE="$site"
  export PYTHONPATH="$bootstrap:$site:${PYTHONPATH:-}"
}
