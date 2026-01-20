import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import onnxruntime
import numpy as np
import cv2
import os

class InferenceNode(Node):
    def __init__(self):
        super().__init__('inference_node')
        
        # Declare and get parameters
        self.declare_parameter('model_path', '')
        self.declare_parameter('seg_model_path', '')
        self.model_path = self.get_parameter('model_path').get_parameter_value().string_value
        self.seg_model_path = self.get_parameter('seg_model_path').get_parameter_value().string_value
        
        if not self.model_path:
            self.get_logger().error('No model_path parameter provided!')
            return

        if not os.path.exists(self.model_path):
             self.get_logger().error(f'Model file not found at: {self.model_path}')
             return

        self.get_logger().info(f'Loading Main Model from: {self.model_path}')
        
        # Initialize Sessions
        self.session = self.load_onnx_session(self.model_path, "Main")
        if self.session:
             self.input_name = self.session.get_inputs()[0].name
             self.output_name = self.session.get_outputs()[0].name
        else:
             self.get_logger().error("Failed to initialize Main Session")
             return
        
        self.seg_session = None
        if self.seg_model_path:
             if os.path.exists(self.seg_model_path):
                 self.get_logger().info(f'Loading Segmentation Model from: {self.seg_model_path}')
                 self.seg_session = self.load_onnx_session(self.seg_model_path, "Seg")
             else:
                 self.get_logger().warn(f'Segmentation model path provided but file not found: {self.seg_model_path}')
        else:
             self.get_logger().info('No segmentation model provided. Skipping segmentation.')

        # Initialize CV Bridge
        self.bridge = CvBridge()

        # Subscribers and Publishers
        self.subscription = self.create_subscription(
            Image,
            'image_raw',
            self.image_callback,
            10)
        
        self.publisher = self.create_publisher(Image, 'model_output', 10)
        self.get_logger().info('Inference Node Initialized.')

    def load_onnx_session(self, path, name):
         try:
            available_providers = onnxruntime.get_available_providers()
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
            if 'CUDAExecutionProvider' not in available_providers:
                 self.get_logger().warn(f'{name}: CUDAExecutionProvider not found! Inference will be slow.')
            
            session = onnxruntime.InferenceSession(path, providers=providers)
            input_name = session.get_inputs()[0].name
            input_shape = session.get_inputs()[0].shape
            self.get_logger().info(f'{name} Model loaded. Input: {input_name}, Shape: {input_shape}')
            
            for output in session.get_outputs():
                 self.get_logger().info(f'{name} Output: {output.name}, Shape: {output.shape}')
            return session
         except Exception as e:
            self.get_logger().error(f'{name} Failed to load model: {str(e)}')
            return None

    def process_segmentation(self, img_bgr):
        # YOLO Input Size
        yolo_h, yolo_w = 640, 640
        img_yolo = cv2.resize(img_bgr, (yolo_w, yolo_h))
        
        # Preprocess: HWC->CHW, Normalize 0-1 (if float32 needed)
        # Note: YOLOv8 usually expects 0-255 inputs but normalized in 0-1 logic inside typical exporters.
        # But 'ultralytics' export usually includes normalization.
        # However, check if 'blobFromImage' with scalefactor=1/255 is correct. 
        # Most ONNX exports from Ultralytics expect 0-1 inputs.
        blob = cv2.dnn.blobFromImage(img_yolo, 1/255.0, (yolo_w, yolo_h), swapRB=True, crop=False)
        
        # Inference
        try:
             # get_inputs()[0].name is used.
             inputs = {self.seg_session.get_inputs()[0].name: blob}
             outputs = self.seg_session.run(None, inputs)
             # outputs[0]: output0 (boxes+classes+masks), outputs[1]: output1 (protos)
        except Exception as e:
             self.get_logger().error(f'Seg Inference Failed: {e}')
             return cv2.resize(img_bgr, (560, 560)) # Fallback
        
        preds = outputs[0][0] # [39, 8400]
        preds = preds.transpose() # [8400, 39]
        protos = outputs[1][0] # [32, 160, 160]
        
        # Parse Channels
        # 0-3: Box (cx, cy, w, h)
        # 4-6: Classes (0, 1, 2)
        # 7-38: Masks (32 coeffs)
        
        scores = np.max(preds[:, 4:7], axis=1)
        class_ids = np.argmax(preds[:, 4:7], axis=1)
        
        CONF_THRESH = 0.25
        mask_indices = scores > CONF_THRESH
        
        preds = preds[mask_indices]
        scores = scores[mask_indices]
        class_ids = class_ids[mask_indices]
        
        ALLOWED_CLASSES = [1]
        
        final_mask = np.zeros((yolo_h, yolo_w), dtype=np.uint8)
        
        if len(preds) > 0:
            # NMS
            boxes_cxcywh = preds[:, :4]
            boxes_xywh = boxes_cxcywh.copy()
            boxes_xywh[:, 0] = boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2]/2
            boxes_xywh[:, 1] = boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3]/2
            
            indices = cv2.dnn.NMSBoxes(boxes_xywh.tolist(), scores.tolist(), CONF_THRESH, 0.45)
            
            if len(indices) > 0:
                indices = indices.flatten()
                
                # Reshape protos for MatMul: [32, 160*160]
                protos_flat = protos.reshape(32, -1)
                
                for i in indices:
                    cls_id = class_ids[i]
                    if cls_id not in ALLOWED_CLASSES:
                        continue
                        
                    mask_coeffs = preds[i, 7:] # [32]
                    
                    # Generate Mask: (1, 32) @ (32, 25600) -> (1, 25600)
                    mask_raw = np.matmul(mask_coeffs, protos_flat)
                    mask = 1 / (1 + np.exp(-mask_raw)) # Sigmoid
                    mask = mask.reshape(160, 160)
                    
                    # Resize locally (to 640x640)
                    mask_resized = cv2.resize(mask, (yolo_w, yolo_h))
                    
                    # Crop to Box (Optional but good practice)
                    # For now, simplistic threshold accumulation as per reference
                    
                    final_mask = cv2.bitwise_or(final_mask, (mask_resized > 0.5).astype(np.uint8) * 255)

        # Apply Mask
        # If no sheet found (final_mask is all 0), image becomes black. 
        # This matches "set non-fitted_sheet regions to black".
        masked_img = img_yolo.copy()
        masked_img[final_mask == 0] = 0
        
        # Resize to Target (560, 560)
        final_img = cv2.resize(masked_img, (560, 560))
        return final_img

    def image_callback(self, msg):
        try:
            # Convert ROS Image to OpenCV
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            
            # Preprocessing
            if self.seg_session:
                processed_img = self.process_segmentation(cv_image)
            else:
                target_h, target_w = 560, 560
                processed_img = cv2.resize(cv_image, (target_w, target_h))
            
            # HWC to CHW
            img_rgb = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)
            img_transposed = img_rgb.transpose(2, 0, 1)
            
            # Expand dims to add batch size: (1, 3, 560, 560)
            img_batch = np.expand_dims(img_transposed, axis=0)
            
            # Normalize to 0-1 and Float32
            input_tensor = img_batch.astype(np.float32) / 255.0
            
            # Inference
            outputs = self.session.run([self.output_name], {self.input_name: input_tensor})
            
            # Postprocessing
            # Output inspection: [batch, 1, H, W] (Sigmoidoutput) 
            # We assume it's a probability map.
            output_map = outputs[0][0][0] # Get (H, W) array
            
            # Scale to 0-255 for visualization/output
            output_image = (output_map * 255).astype(np.uint8)
            
            # Publish result
            out_msg = self.bridge.cv2_to_imgmsg(output_image, encoding='mono8')
            out_msg.header = msg.header # Preserve timestamp
            self.publisher.publish(out_msg)
            
        except Exception as e:
            self.get_logger().error(f'Inference failed: {str(e)}')

def main(args=None):
    rclpy.init(args=args)
    node = InferenceNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
