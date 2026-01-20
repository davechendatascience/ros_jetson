#!/bin/bash
set -e

echo "[Entrypoint] Starting ROS Jetson Container..."

# 1. Build/Convert/Check Models
if [ -f "/scripts/build_engines.py" ]; then
    echo "[Entrypoint] Checking models..."
    python3 /scripts/build_engines.py
else
    echo "[Entrypoint] Warning: /scripts/build_engines.py not found"
fi

# 2. Source ROS System
if [ -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]; then
    source /opt/ros/${ROS_DISTRO}/setup.bash
    echo "[Entrypoint] Sourced ROS ${ROS_DISTRO}"
else
    echo "[Entrypoint] Error: ROS setup.bash not found in /opt/ros/${ROS_DISTRO}/"
fi

# 3. Source Workspace if built
if [ -f "/workspace/ros_jetson/install/setup.bash" ]; then
    source /workspace/ros_jetson/install/setup.bash
    echo "[Entrypoint] Sourced Workspace: /workspace/ros_jetson/install/setup.bash"
else
    echo "[Entrypoint] Workspace not yet built (install/setup.bash not found). You may need to run 'colcon build'."
fi

# 4. Execute Command
exec "$@"
