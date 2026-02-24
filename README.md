# ROS Jetson Vision Inference

This project implements a ROS 2 node for vision model inference on Jetson devices using ONNX Runtime.

## Project Structure

- `src/vision_inference`: Contains the ROS 2 package for inference.
- `models`: Directory containing ONNX models (e.g., `test_model.onnx`).
- `docker`: Docker configuration files (if applicable based on repo structure).

## Prerequisites

- **ROS 2** (Humble or Jazzy).
- **Python 3** with `onnxruntime`, `opencv-python`, `torch`, and `ultralytics`.
- **Jetson Inference Dependencies** (TensorRT, CUDA) if running on hardware.

**ROS 2 Distro Note:** The instructions in this README are the same for Humble and Jazzy. Just make sure you source the correct ROS 2 setup for your distro before building or running, for example:

```bash
# Humble
source /opt/ros/humble/setup.bash

# Jazzy
source /opt/ros/jazzy/setup.bash
```

## Installation

1.  Clone the repository:
    ```bash
    git clone <repo_url>
    cd ros_jetson
    ```

2.  Install dependencies:
    ```bash
    rosdep install --from-paths src --ignore-src -r -y
    pip install onnxruntime torch ultralytics
    ```

3.  Build the workspace:
    ```bash
    colcon build --symlink-install
    ```

4.  Source the workspace:
    ```bash
    source install/setup.bash
    ```

## Usage

### Spawning the Inference Node

### Spawning the Inference Node

The main inference node can be launched using the provided launch file. You can specify the path to your **Main Model** and optionally a **Segmentation YOLO Model** using the `model_path` and `seg_model_path` arguments.

**Basic Usage:**

```bash
ros2 launch vision_inference inference.launch.py \
    model_path:=$(pwd)/models/test_model.onnx \
    seg_model_path:=$(pwd)/models/yolo_model_finetuned/best.onnx
```

**Arguments:**

-   `model_path`: Absolute path to the Main ONNX model file.
    -   *Default*: `/home/ubuntu/Documents/ros_jetson/models/test_model.onnx`
-   `seg_model_path`: (Optional) Absolute path to the Segmentation YOLO ONNX model file.
    -   *Default*: Empty (Segmentation disabled if not provided).

### Spawning the PyTorch Inference Node

The PyTorch inference node uses a TorchScript `.pt` file for the main model and an Ultralytics YOLO `.pt` file for segmentation. Segmentation is **required** for this pipeline.

**Basic Usage:**

```bash
ros2 run vision_inference inference_pytorch_node \
    --ros-args \
    -p model_path:=/path/to/main_model.pt \
    -p seg_model_path:=/path/to/yolo_seg_model.pt \
    -p device:=cuda
```

**Arguments:**

-   `model_path` (Required): Absolute path to the Main PyTorch model file (`.pt`).
-   `seg_model_path` (Required): Absolute path to the Segmentation Ultralytics YOLO model file (`.pt`).
-   `device` (Optional): `cuda` or `cpu`. Defaults to `cuda` if available.
-   `seg_device` (Optional): Override device for segmentation (`cuda` or `cpu`). Defaults to `device`.
-   `seg_imgsz` (Optional): Segmentation input size. Default: `640`.
-   `seg_conf` (Optional): Segmentation confidence threshold. Default: `0.25`.
-   `seg_half` (Optional): Use FP16 for segmentation. Default: `false`.
-   `main_input_h` / `main_input_w` (Optional): Main model input size. Defaults: `560` x `560`.

### Verifying the Node

Check if the node is running:

```bash
ros2 node list
# Should show: /vision_inference_node
```

Check the topics:

### Spawning the Image Client Node

The `image_client` node reads an image, sends it to the inference node, and saves the resulting segmentation map.

**Basic Usage:**

```bash
ros2 run vision_inference image_client \
    --ros-args \
    -p image_path:=/path/to/your/image.jpg \
    -p output_dir:=$(pwd)/results
```

**Arguments:**

-   `image_path` (Required): Absolute path to the input image file.
-   `output_dir` (Required): Directory where the output prediction will be saved. The node will create it if it doesn't exist.

**Example Flow:**

1.  Start the inference node (in one terminal).
2.  Run the client node (in another terminal).
3.  The client will publish the image, the inference node will process it, and the client will receive and save the result (e.g., `results/prediction_<timestamp>.png`).

## Troubleshooting

### PyTorch / Ultralytics CUDA Mismatch

If CUDA inference fails (e.g., `CUBLAS_STATUS_INVALID_VALUE`), make sure you are running ROS with the same Python/torch environment you used to export and test the `.pt` models, then rebuild:

```bash
source /opt/ros/<distro>/setup.bash
source /path/to/your/venv/bin/activate
export COLCON_PYTHON_EXECUTABLE=$(which python3)
export AMENT_PYTHON_EXECUTABLE=$(which python3)
rm -rf build install log
colcon build --symlink-install
source install/setup.bash
```

### Build Issues

If you encounter errors like `[Errno 17] File exists` during build, or if you need to perform a clean build:

```bash
rm -rf build install log
colcon build --symlink-install
source install/setup.bash
```

