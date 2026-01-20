# Vision Inference ROS 2 套件

此 ROS 2 套件專為 Jetson 平台設計，提供基於 ONNX 模型的視覺推論功能。它包含兩個主要節點：推論節點與影像客戶端節點。

## 環境需求

- **ROS 2 Humble**
- **JetPack 6.2**
- **onnxruntime-gpu** (支援 CUDA 加速)
- `numpy < 2`

## 安裝與建置

請在您的 workspace 中執行以下指令來編譯套件：

```bash
# 1. 回到 workspace 根目錄
cd /path/to/your/workspace

# 2. 安裝依賴 (如果需要)
pip install onnxruntime-gpu (從 jetpack 6.2 pypi 安裝 wheel)

# 3. 編譯套件
colcon build --packages-select vision_inference

# 4. 載入環境變數
source install/setup.bash
```

## 使用方法

### 1. 啟動推論節點 (Inference Node)

此節點負責載入 ONNX 模型並進行推論。

```bash
ros2 launch vision_inference inference.launch.py
```

**參數：**
- `model_path`: ONNX 模型的絕對路徑 (預設為 `models/test_model.onnx`)

### 2. 執行影像客戶端 (Image Client)

此節點用於測試推論功能。它會讀取一張圖片，發送給推論節點，並將回傳的預測結果儲存下來。結果會自動調整回原始圖片的大小。

```bash
ros2 run vision_inference image_client --ros-args -p image_path:=<圖片路徑> -p output_dir:=<輸出目錄>
```

**範例：**

```bash
ros2 run vision_inference image_client --ros-args -p image_path:=images/sample.png -p output_dir:=results
```

**參數：**
- `image_path`: 輸入圖片的完整路徑。
- `output_dir`: 儲存推論結果（預測圖）的目錄。

## 節點通訊

- **Subscribe (訂閱):** `image_raw` (sensor_msgs/Image) - 接收原始影像
- **Publish (發布):** `model_output` (sensor_msgs/Image) - 發布推論結果 (Mask)
