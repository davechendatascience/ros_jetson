# Base image for Jetson with ROS 2 Jazzy (ROS Base)
# Validate tag compatibility with your specific JetPack version (JP6+ for Jazzy usually)
FROM dustynv/ros:jazzy-ros-base-r36.4.0-cu128-24.04

# Set environment variables
ENV ROS_DISTRO=jazzy
ENV SHELL=/bin/bash

# Install system dependencies
# Note: Some packages might be pre-installed in the base image, but being explicit is good.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-${ROS_DISTRO}-vision-msgs \
    ros-${ROS_DISTRO}-cv-bridge \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies for model wrapper (ONNX Runtime)
# We do NOT install PyTorch/Ultralytics as requested.
RUN pip3 install --no-cache-dir \
    onnx \
    onnxsim

# Create workspace directory
WORKDIR /workspace/ros_jetson

# Copy scripts
COPY docker/scripts/ /scripts/
RUN chmod +x /scripts/*.py /scripts/*.sh

# Set entrypoint
ENTRYPOINT ["/scripts/entrypoint.sh"]
CMD ["bash"]
