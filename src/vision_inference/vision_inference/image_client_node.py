import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import os
import time

class ImageClientNode(Node):
    def __init__(self):
        super().__init__('image_client_node')
        
        # Parameters
        self.declare_parameter('image_path', '')
        self.declare_parameter('output_dir', '')
        
        self.image_path = self.get_parameter('image_path').get_parameter_value().string_value
        self.output_dir = self.get_parameter('output_dir').get_parameter_value().string_value
        
        if not self.image_path or not os.path.exists(self.image_path):
            self.get_logger().error(f'Invalid image_path: {self.image_path}')
            return # spin will continue but do nothing useful, or we could raise system exit
            
        if not self.output_dir:
            self.get_logger().error('No output_dir provided.')
            return
            
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

        self.bridge = CvBridge()
        
        # Publisher to send image to inference node
        self.publisher = self.create_publisher(Image, 'image_raw', 10)
        
        # Subscriber to receive inference result
        self.subscription = self.create_subscription(
            Image,
            'model_output',
            self.result_callback,
            10)
            
        # Give some time for connections to establish, then publish
        # Using a timer to publish once
        self.timer = self.create_timer(1.0, self.publish_image)
        self.image_published = False
        self.original_size = None # (width, height)

    def publish_image(self):
        if self.image_published:
            return
            
        self.get_logger().info(f'Reading image from: {self.image_path}')
        cv_image = cv2.imread(self.image_path)
        if cv_image is None:
            self.get_logger().error('Failed to read image via OpenCV')
            return
            
        h, w = cv_image.shape[:2]
        self.original_size = (w, h)
        self.get_logger().info(f'Original image size: {w}x{h}')

        msg = self.bridge.cv2_to_imgmsg(cv_image, encoding='bgr8')
        # Fill header
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera' # arbitrary
        
        self.publisher.publish(msg)
        self.get_logger().info('Image published to image_raw')
        self.image_published = True
        # Cancel timer
        self.timer.cancel()

    def result_callback(self, msg):
        self.get_logger().info('Received model output')
        try:
            # Convert back to CV2
            # Inference node sends mono8
            cv_result = self.bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
            
            # Resize if we have original dimensions
            if self.original_size:
                self.get_logger().info(f'Resizing result to {self.original_size}')
                cv_result = cv2.resize(cv_result, self.original_size, interpolation=cv2.INTER_NEAREST)
            
            # Save to file
            filename = f"prediction_{int(time.time())}.png"
            save_path = os.path.join(self.output_dir, filename)
            cv2.imwrite(save_path, cv_result)
            
            self.get_logger().info(f'Saved prediction to: {save_path}')
            
            # We are done, we can exit
            rclpy.shutdown()
            
        except Exception as e:
            self.get_logger().error(f'Failed to process result: {e}')

def main(args=None):
    rclpy.init(args=args)
    node = ImageClientNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(e)
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()

if __name__ == '__main__':
    main()
