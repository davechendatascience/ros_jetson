import os

import cv2
import numpy as np
import rclpy
import torch
from ultralytics import YOLO
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class InferencePytorchNode(Node):
    def __init__(self):
        super().__init__('inference_pytorch_node')

        # Declare and get parameters
        self.declare_parameter('model_path', '')
        self.declare_parameter('seg_model_path', '')
        self.declare_parameter('device', 'cuda')
        self.declare_parameter('seg_imgsz', 640)
        self.declare_parameter('seg_conf', 0.25)
        self.declare_parameter('seg_half', False)
        self.declare_parameter('seg_device', '')
        self.declare_parameter('main_input_h', 560)
        self.declare_parameter('main_input_w', 560)
        self.model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.seg_model_path = self.get_parameter('seg_model_path').get_parameter_value().string_value
        device_pref = self.get_parameter('device').get_parameter_value().string_value
        self.seg_imgsz = int(self.get_parameter('seg_imgsz').get_parameter_value().integer_value)
        self.seg_conf = float(self.get_parameter('seg_conf').get_parameter_value().double_value)
        self.seg_half = bool(self.get_parameter('seg_half').get_parameter_value().bool_value)
        self.seg_device = self.get_parameter('seg_device').get_parameter_value().string_value
        self.main_input_h = int(self.get_parameter('main_input_h').get_parameter_value().integer_value)
        self.main_input_w = int(self.get_parameter('main_input_w').get_parameter_value().integer_value)

        if not self.model_path:
            self.get_logger().error('No model_path parameter provided!')
            return

        if not os.path.exists(self.model_path):
            self.get_logger().error(f'Model file not found at: {self.model_path}')
            return

        self.device = self._resolve_device(device_pref)
        self.get_logger().info(f'Using device: {self.device}')

        self.get_logger().info(f'Loading Main Model from: {self.model_path}')
        self.model = self.load_torch_model(self.model_path, 'Main')
        if self.model is None:
            self.get_logger().error('Failed to initialize Main model')
            return

        if not self.seg_model_path:
            self.get_logger().error('No seg_model_path parameter provided!')
            return

        if not os.path.exists(self.seg_model_path):
            self.get_logger().error(f'Segmentation model file not found at: {self.seg_model_path}')
            return

        self.get_logger().info(f'Loading Segmentation Model from: {self.seg_model_path}')
        self.seg_model = self.load_ultralytics_model(self.seg_model_path, 'Seg')
        if self.seg_model is None:
            self.get_logger().error('Failed to initialize Segmentation model')
            return

        self.bridge = CvBridge()

        self.subscription = self.create_subscription(
            Image,
            'image_raw',
            self.image_callback,
            10,
        )

        self.publisher = self.create_publisher(Image, 'model_output', 10)
        self.get_logger().info('PyTorch Inference Node Initialized.')

    def _resolve_device(self, device_pref):
        if device_pref == 'cuda' and torch.cuda.is_available():
            return torch.device('cuda')
        return torch.device('cpu')

    def load_torch_model(self, path, name):
        try:
            model = torch.jit.load(path, map_location=self.device)
            model.eval()
            try:
                model = model.to(self.device)
            except Exception:
                pass
            self.get_logger().info(f'{name} TorchScript model loaded.')
            return model
        except Exception as e:
            self.get_logger().warn(f'{name} TorchScript load failed: {e}')

        try:
            model = torch.load(path, map_location=self.device)
            if isinstance(model, torch.nn.Module):
                model.eval()
                model = model.to(self.device)
                self.get_logger().info(f'{name} PyTorch model loaded.')
                return model
            self.get_logger().error(
                f'{name} model is not a torch.nn.Module. Please export a TorchScript .pt file.'
            )
        except Exception as e:
            self.get_logger().error(f'{name} Failed to load model: {e}')
        return None

    def load_ultralytics_model(self, path, name):
        try:
            model = YOLO(path)
            self.get_logger().info(f'{name} Ultralytics model loaded.')
            return model
        except Exception as e:
            self.get_logger().error(f'{name} Failed to load Ultralytics model: {e}')
        return None

    def process_segmentation(self, img_bgr):
        yolo_h, yolo_w = self.seg_imgsz, self.seg_imgsz
        img_yolo = cv2.resize(img_bgr, (yolo_w, yolo_h))

        try:
            device_str = self.seg_device if self.seg_device else self.device.type
            results = self.seg_model.predict(
                source=img_yolo,
                imgsz=self.seg_imgsz,
                conf=self.seg_conf,
                device=device_str,
                half=self.seg_half,
                verbose=False,
            )
            result = results[0]
        except Exception as e:
            self.get_logger().error(f'Seg Inference Failed: {e}')
            return cv2.resize(img_bgr, (self.main_input_w, self.main_input_h))

        final_mask = np.zeros((yolo_h, yolo_w), dtype=np.uint8)

        if result.masks is not None and result.boxes is not None:
            masks = result.masks.data  # (n, h, w) on device
            class_ids = result.boxes.cls

            masks = masks.detach().cpu().numpy()
            class_ids = class_ids.detach().cpu().numpy().astype(int)

            allowed_classes = [1]
            for mask, cls_id in zip(masks, class_ids):
                if cls_id not in allowed_classes:
                    continue
                mask_resized = cv2.resize(mask, (yolo_w, yolo_h))
                final_mask = cv2.bitwise_or(
                    final_mask,
                    (mask_resized > 0.5).astype(np.uint8) * 255,
                )

        masked_img = img_yolo.copy()
        masked_img[final_mask == 0] = 0
        final_img = cv2.resize(masked_img, (self.main_input_w, self.main_input_h))
        return final_img

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

            processed_img = self.process_segmentation(cv_image)

            img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
            img_transposed = img_rgb.transpose(2, 0, 1)
            img_batch = np.expand_dims(img_transposed, axis=0)
            input_tensor = torch.from_numpy(img_batch).float() / 255.0
            input_tensor = input_tensor.contiguous()
            input_tensor = input_tensor.to(self.device)

            with torch.no_grad():
                outputs = self.model(input_tensor)

            if isinstance(outputs, (list, tuple)):
                outputs = outputs[0]

            if isinstance(outputs, torch.Tensor):
                output_tensor = outputs
            else:
                raise RuntimeError('Main model output is not a tensor')

            output_tensor = output_tensor.detach().cpu()
            if output_tensor.ndim == 4:
                output_map = output_tensor[0, 0].numpy()
            elif output_tensor.ndim == 3:
                output_map = output_tensor[0].numpy()
            else:
                output_map = output_tensor.numpy()

            output_map = np.clip(output_map, 0.0, 1.0)
            output_image = (output_map * 255).astype(np.uint8)

            out_msg = self.bridge.cv2_to_imgmsg(output_image, encoding='mono8')
            out_msg.header = msg.header
            self.publisher.publish(out_msg)

        except Exception as e:
            self.get_logger().error(f'Inference failed: {str(e)}')


def main(args=None):
    rclpy.init(args=args)
    node = InferencePytorchNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
