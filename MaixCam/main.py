"""Main entry point for rescue robot control system"""
import sys
import threading
from maix import camera, display, nn, app, gpio, pinmap, time
from control_servo import cam_servo_ctrl

sys.path.append("/root/script/")

from config import (
    YOLOConfig, CameraConfig, DebugConfig, GPIOConfig,
    RobotState, LocationConfig
)
from vision import YOLODetector, ZoneColorRatioCalculator, ColorDetector
from sensor import imu_manager, uart_manager
from control import motion_controller, RobotStateMachine, BallFindingStrategy
from utils import check_timeout

class RescueRobot:
    """Main rescue robot controller"""
    
    def __init__(self):
        self.is_debug = DebugConfig.IS_DEBUG
        self.stop_event = threading.Event()
        
        self._init_hardware()
        self._init_detector()
        self._init_controllers()
        
        self.my_color = 'blue'
    
    def _init_hardware(self):
        """Initialize hardware components"""
        pinmap.set_pin_function("A18", GPIOConfig.START_BUTTON_FUNCTION)
        self.start_button = gpio.GPIO(GPIOConfig.START_BUTTON_PIN, gpio.Mode.IN)
        
        self.cam = camera.Camera(
            YOLOConfig.MODEL_PATH.split('.')[0],
            CameraConfig.WIDTH,
            CameraConfig.HEIGHT,
            nn.YOLOv8().input_format()
        )
        self.disp = display.Display()
    
    def _init_detector(self):
        """Initialize YOLO detector"""
        try:
            self.detector = nn.YOLOv8(
                model=YOLOConfig.MODEL_PATH,
                dual_buff=False
            )
            
            camera_width = self.detector.input_width()
            camera_height = self.detector.input_height()
            camera_format = self.detector.input_format()
            
            self.cam = camera.Camera(camera_width, camera_height, camera_format)
            
            self.yolo_detector = YOLODetector(
                self.detector,
                self.cam,
                self.disp,
                self.is_debug
            )
            
            self.yolo_detector.set_angle_callback(imu_manager.get_angle)
            
        except Exception as e:
            print(f"Error initializing YOLO detector: {e}")
            raise
    
    def _init_controllers(self):
        """Initialize motion and state controllers"""
        motion_controller.set_angle_callback(imu_manager.get_angle)
        
        self.zone_calculator = ZoneColorRatioCalculator()
        
        self.state_machine = RobotStateMachine(
            self.yolo_detector,
            self.zone_calculator
        )
        
        self.finding_strategy = BallFindingStrategy(self.yolo_detector)
        
        self.finding_strategy.set_ball_found_callback(self._on_ball_found)
        self.state_machine.set_ball_found_callback(self._on_ball_found)
    
    def _on_ball_found(self, ball):
        """Callback when ball is found"""
        print(f"Ball found: {ball.color} at ({ball.center.x}, {ball.center.y})")
    
    def determine_team_color(self) -> str:
        """Determine team color from camera"""
        from vision.color import ColorDetector
        
        color_detector = ColorDetector()
        cam_servo_ctrl(25)
        time.sleep_ms(500)
        
        initbox = (CameraConfig.CENTER_X, CameraConfig.CENTER_Y, 50, 50)
        img = self.cam.read()
        if img:
            detected_color = color_detector.detect_color(img, initbox)
            self.my_color = detected_color if detected_color in ['red', 'blue'] else 'blue'
            print(f"Detected team color: {self.my_color}")
        
        return self.my_color
    
    def wait_for_start(self):
        """Wait for start button press"""
        print("Waiting for start button...")
        while not app.need_exit():
            if self.start_button.value() == 0:
                print("Start button pressed!")
                time.sleep_ms(50)
                return True
            time.sleep_ms(100)
        return False
    
    def run(self):
        """Main run loop"""
        print("Rescue Robot Starting...")
        
        imu_manager.start_reading()
        
        if not self.wait_for_start():
            print("Exiting...")
            return
        
        self.determine_team_color()
        self.state_machine.set_team_color(self.my_color)
        
        cam_servo_ctrl(39)
        
        initial_forward = [
            (0, 70, 0, 0, 1500)
        ]
        motion_controller.execute_command_sequence(initial_forward)
        
        detection_thread = threading.Thread(
            target=self.yolo_detector.detect_loop,
            args=(self.stop_event,),
            daemon=True
        )
        detection_thread.start()
        
        self.state_machine.set_state(RobotState.FINDING_BALL)
        self.state_machine.reset_find_timer()
        
        self._main_control_loop()
    
    def _main_control_loop(self):
        """Main control loop"""
        from utils.dataclass import DetectedBall
        
        while not app.need_exit() and not self.stop_event.is_set():
            time.sleep_ms(100)
            
            current_state = self.state_machine.get_state()
            
            if current_state == RobotState.FINDING_BALL:
                self._handle_finding_state()
            elif current_state == RobotState.CHASING_BALL:
                self._handle_chasing_state()
            elif current_state == RobotState.DELIVERING:
                pass
    
    def _handle_finding_state(self):
        """Handle finding ball state"""
        nearest_ball = self.state_machine.find_nearest_ball()
        
        if nearest_ball:
            self.state_machine.set_state(RobotState.CHASING_BALL)
            self._chase_ball(nearest_ball)
        elif self.state_machine.check_find_timeout():
            print("Timeout finding ball, starting search pattern")
            self.state_machine.reset_find_timer()
            self.finding_strategy.systematic_search()
    
    def _handle_chasing_state(self):
        """Handle chasing ball state"""
        nearest_ball = self.state_machine.find_nearest_ball()
        
        if nearest_ball:
            self._chase_ball(nearest_ball)
        else:
            print("Ball lost, returning to finding state")
            self.state_machine.set_state(RobotState.FINDING_BALL)
            self.state_machine.reset_find_timer()
    
    def _chase_ball(self, ball):
        """Chase and capture ball"""
        from utils.geometry import clamp
        
        error_x = ball.center.x - CameraConfig.CENTER_X
        error_y = ball.center.y - CameraConfig.CENTER_Y
        
        vx = clamp(int(error_x * 0.5), -80, 80)
        vy = clamp(int(error_y * 0.8), -60, 60)
        
        rz = motion_controller.pid_rz(0)
        
        motion_controller.move(vx, vy, int(rz), 0)
        
        if abs(error_x) < 20 and abs(error_y) < 20 and self.state_machine.has_ball() >= 2:
            print("Ball captured!")
            self.state_machine.deliver_to_safearea()
    
    def cleanup(self):
        """Cleanup resources"""
        print("Cleaning up...")
        self.stop_event.set()
        imu_manager.stop_reading()
        motion_controller.stop()
        uart_manager.stop()

def main():
    """Main function"""
    robot = None
    try:
        robot = RescueRobot()
        robot.run()
    except KeyboardInterrupt:
        print("Interrupted by user")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if robot:
            robot.cleanup()

if __name__ == "__main__":
    main()
