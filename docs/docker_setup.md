# Docker Environment and TensorRT Optimization Plan

## 1. Overview
This document outlines the strategy for containerizing the `ros_jetson` project using Docker on NVIDIA Jetson. It specifically addresses:
- Hosting and running ROS 2 nodes in a container.
- Automatically converting and building TensorRT engines (`.trt`) for both PyTorch (`.pt`) and ONNX (`.onnx`) models.

## 2. Docker Architecture

### Base Image
We will leverage the [dustynv/ros](https://github.com/dusty-nv/jetson-containers) container images which come pre-installed with ROS 2, PyTorch, and TensorRT libraries optimized for Jetson (L4T).

**Recommended Image Tag**: `dustynv/ros:jazzy-ros-base-l4t-r36.2.0` (Or `r36.3.0` / `r36.4.0` depending on your JetPack version).
> [!NOTE]
> This image does **not** include PyTorch. You must provide `.onnx` files directly. `.pt` files will be ignored by the builder script.

### File Structure
We propose adding a `docker/` directory to the project root:

```text
ros_jetson/
├── docker/
│   ├── Dockerfile             # Extends base image, installs project deps
│   └── scripts/
│       ├── build_engines.py   # Python script to convert .pt -> .onnx -> .trt
│       └── entrypoint.sh      # Wraps engine build + ros2 launch
├── docs/
├── models/
│   ├── test_model.onnx
│   └── yolo_model_finetuned/
│       └── best.pt
└── src/
```

### Dockerfile Plan
The `Dockerfile` will:
1.  Start from the base `dustynv/ros` image.
2.  Install system dependencies (`ros-humble-vision-msgs`, etc.).
3.  Install Python dependencies needed for model export (e.g., `ultralytics` for YOLO export).
4.  Copy the `docker/scripts/` into the container.
5.  Set `entrypoint.sh` as the container entrypoint.

## 3. Automatic TensorRT Build Strategy

To ensure optimal performance, we will automate the conversion of models to TensorRT engines at container startup (or via a specific build command) if the engine files are missing.

### The `build_engines.py` Script
This script will:
1.  **Detect Models**: Scan the `/ros_jetson/models` directory.
3.  **Handle ONNX (`.onnx`) Models**:
    -   Identify `test_model.onnx` and any other `.onnx` files.
    -   **Note**: `.pt` files (PyTorch) are **not** automatically converted in this container because PyTorch is excluded to save space. You must export them to `.onnx` beforehand.
3.  **Handle ONNX (`.onnx`) Models**:
    -   Identify `test_model.onnx`.
4.  **Build Engines**:
    -   For every `.onnx` file, check if a corresponding `.trt` file exists.
    -   If missing, run `trtexec`:
        ```bash
        /usr/src/tensorrt/bin/trtexec --onnx=model.onnx --saveEngine=model.trt --fp16
        ```
    -   We enable `--fp16` for better performance on Jetson.

### The Entrypoint
The `entrypoint.sh` will:
1.  Run `python3 /scripts/build_engines.py` to ensure engines are ready.
2.  Source ROS 2 workspace (`source /opt/ros/humble/setup.bash`).
3.  Execute the passed command (e.g., `ros2 launch ...`).

## 4. Hosting and Starting Nodes

### Building the Image
```bash
cd ~/Documents/ros_jetson
docker build -t ros_jetson:latest -f docker/Dockerfile .
```

### Running the Container
We must mount the source code and models to allow for development and persistence. We also need access to the GPU and runtime.

```bash
docker run -it --rm --net=host --runtime=nvidia \
    -v ~/Documents/ros_jetson:/workspace/ros_jetson \
    -w /workspace/ros_jetson \
    ros_jetson:latest \
    ros2 launch vision_inference image_client.launch.py
```

**Key Flags**:
-   `--runtime=nvidia`: Grants access to GPU/TensorRT.
-   `--net=host`: Allows ROS 2 nodes to communicate with host ROS nodes readily.
-   `-v ...`: Mounts your local code so changes are reflected immediately and generated `.trt` files are saved back to your host disk.

## 5. Next Steps
1.  Create the `docker/` directory and scripts.
2.  Verify the `ultralytics` export works inside the container.
3.  Test `trtexec` on the generated ONNX models.
