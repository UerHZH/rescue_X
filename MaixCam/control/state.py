"""Robot state machine"""
from enum import IntEnum
from typing import Optional, Callable
from ..config import RobotState
from ..sensor.uart import uart_manager
from ..sensor.imu import imu_manager
from ..control.motion import motion_controller
from ..vision.detector import YOLODetector
from ..vision.color import ZoneColorRatioCalculator
from ..utils.dataclass import DetectedBall, DetectedSafeArea
from ..utils.geometry import Point, check_timeout
from ..config import SafeAreaConfig, FindingBallConfig, CameraConfig, COLOR_WEIGHT_MAP
from maix import time

class RobotStateMachine:
    """Main robot state machine controller"""
    
    def __init__(self, detector: YOLODetector, zone_calculator: ZoneColorRatioCalculator):
        self.detector = detector
        self.zone_calculator = zone_calculator
        self.state = RobotState.INIT
        
        self.my_color = 'blue'
        self.against_color = 'red'
        self.my_ball = {self.my_color}
        self.against_ball = {self.against_color, 'black', 'yellow'}
        
        self.is_first = True
        self.begin_to_find_ball = 0
        
        self.on_ball_found_callback: Optional[Callable] = None
    
    def set_ball_found_callback(self, callback: Callable):
        """Set callback when ball is found"""
        self.on_ball_found_callback = callback
    
    def set_team_color(self, color: str):
        """Set team color"""
        self.my_color = color
        self.against_color = 'red' if color == 'blue' else 'blue'
        self.my_ball = {self.my_color}
        self.against_ball = {self.against_color, 'black', 'yellow'}
        self.zone_calculator.set_color(color)
    
    def get_state(self) -> int:
        """Get current state"""
        return self.state
    
    def set_state(self, state: int):
        """Set robot state"""
        self.state = state
    
    def find_nearest_ball(self) -> Optional[DetectedBall]:
        """Find nearest eligible ball"""
        balls = self.detector.get_detected_balls()
        safeareas = self.detector.get_detected_safeareas()
        
        if not balls:
            return None
        
        nearest_distance = float('inf')
        nearest_ball = None
        
        image_center = Point(CameraConfig.CENTER_X, CameraConfig.CENTER_Y)
        
        for ball in balls:
            if self.is_first and ball.color != self.my_color:
                continue
            
            if ball.color not in (self.my_ball | {'unknown'}):
                continue
            
            if safeareas:
                safearea = safeareas[0]
                if safearea.bbox.contains(ball.center):
                    continue
            
            distance = ball.distance_squared(image_center)
            
            if ball.color != self.my_color:
                weight = COLOR_WEIGHT_MAP.get(ball.color, 1)
                distance = distance / weight
            
            if distance < nearest_distance:
                nearest_distance = distance
                nearest_ball = ball
        
        return nearest_ball
    
    def has_ball(self) -> int:
        """Count visible balls not in safe area"""
        balls = self.detector.get_detected_balls()
        safeareas = self.detector.get_detected_safeareas()
        
        count = 0
        
        if balls:
            if safeareas:
                for ball in balls:
                    if ball.color in self.my_ball:
                        if not safeareas[0].bbox.contains(ball.center):
                            count += 1
            else:
                for ball in balls:
                    if ball.color in self.my_ball:
                        count += 1
        
        return count
    
    def reset_find_timer(self):
        """Reset find ball timer"""
        self.begin_to_find_ball = time.ticks_ms()
    
    def check_find_timeout(self, timeout_ms: int = FindingBallConfig.TIMEOUT_MS) -> bool:
        """Check if find ball timeout reached"""
        current_time = time.ticks_ms()
        cost_time = time.ticks_diff(current_time, self.begin_to_find_ball)
        return abs(cost_time) > timeout_ms
    
    def deliver_to_safearea(self):
        """Deliver ball to safe area"""
        print("Starting delivery sequence")
        
        self.state = RobotState.DELIVERING
        self.zone_calculator.enable_calculation(True)
        
        if self._find_and_align_safearea():
            self._enter_safearea()
        
        self._release_ball()
        
        self.zone_calculator.enable_calculation(False)
        self.state = RobotState.FINDING_BALL
        self.reset_find_timer()
        self.is_first = False
    
    def _find_and_align_safearea(self) -> bool:
        """Find and align to safe area"""
        from control_servo import cam_servo_ctrl
        
        cam_servo_ctrl(45)
        
        initial_angle = imu_manager.get_initial_angle()
        target_angle = (initial_angle - 90) % 360
        current_angle = imu_manager.get_angle()
        
        direction, angle_diff = get_rotation_direction(target_angle, current_angle)
        
        begin_time = time.ticks_ms()
        
        while True:
            safeareas = self.detector.get_detected_safeareas()
            
            if safeareas and safeareas[0].color == self.my_color:
                center_x = safeareas[0].center.x
                error = CameraConfig.CENTER_X - center_x
                
                if abs(error) < 20:
                    motion_controller.stop()
                    return True
                
                rz = int(error * MotionConfig.ALIGN_SPEED) * (1 if error > 0 else -1)
                if abs(rz) < 30:
                    rz = 30 * (1 if rz > 0 else -1)
                
                motion_controller.move(0, 0, rz, 180)
            
            else:
                cost_time = time.ticks_diff(begin_time, time.ticks_ms())
                location = self.detector.get_my_location()
                
                if abs(cost_time) > SafeAreaConfig.TIMEOUT_FIND_MS or location in (3, 4):
                    print("Timeout finding safe area")
                    return self._handle_find_timeout()
                
                rz = 60 * direction
                motion_controller.move(0, 0, rz, 180)
            
            time.sleep_ms(50)
    
    def _handle_find_timeout(self) -> bool:
        """Handle safe area find timeout"""
        location = self.detector.get_my_location()
        initial_angle = imu_manager.get_initial_angle()
        
        if location == 3:
            direction = -1
        elif location == 4:
            direction = 1
        else:
            direction = -1
        
        target_angle = (initial_angle - 90) % 360
        
        motion_controller.rotate_to(target_angle, tolerance=5, timeout_ms=2000)
        
        for _ in range(10):
            motion_controller.move(0, 70, 0, 180)
            time.sleep_ms(200)
        
        return False
    
    def _enter_safearea(self):
        """Enter and position in safe area"""
        from control_servo import cam_servo_ctrl
        
        cam_servo_ctrl(39)
        
        motion_controller.stop()
        time.sleep_ms(50)
        
        print("Entering safe area")
        
        in_position = False
        begin_time = time.ticks_ms()
        
        while not in_position:
            if check_timeout(begin_time, time.ticks_ms(), SafeAreaConfig.TIMEOUT_ENTER_MS):
                print("Timeout entering safe area")
                return
            
            safeareas = self.detector.get_detected_safeareas()
            
            if safeareas:
                area = safeareas[0].area
                if area > SafeAreaConfig.MIN_AREA:
                    in_position = True
                else:
                    motion_controller.move(0, 80, 0, 180)
            else:
                motion_controller.move(0, 80, 0, 180)
            
            time.sleep_ms(100)
        
        self._align_in_safearea()
        self._position_in_safearea()
    
    def _align_in_safearea(self):
        """Align robot in safe area"""
        current_angle = imu_manager.get_angle()
        initial_angle = imu_manager.get_initial_angle()
        
        target_angles = [
            initial_angle,
            (initial_angle - 90) % 360,
            (initial_angle - 180) % 360
        ]
        
        diffs = []
        for ang in target_angles:
            diff = abs(ang - current_angle)
            if diff > 180:
                diff = 360 - diff
            diffs.append(diff)
        
        weights = [1, 1.3, 1]
        angle_weight = [x * y for x, y in zip(diffs, weights)]
        optimal_angle = target_angles[diffs.index(min(angle_weight))]
        
        motion_controller.rotate_to(optimal_angle, tolerance=7, timeout_ms=5000)
        motion_controller.stop()
        time.sleep_ms(50)
    
    def _position_in_safearea(self):
        """Position robot in safe area using color ratio"""
        from control_servo import cam_servo_ctrl
        
        in_position = False
        begin_time = time.ticks_ms()
        
        while not in_position:
            ratio = self.zone_calculator.get_ratio()
            print(f"ratio={ratio}")
            
            vy = int((1 - ratio) * 60)
            
            if ratio > SafeAreaConfig.COLOR_RATIO_THRESHOLD:
                print("Send in!")
                in_position = True
                vy = 0
            
            motion_controller.move(0, vy, 0, 180)
            time.sleep_ms(50)
            
            if check_timeout(begin_time, time.ticks_ms(), 4000):
                print("Timeout positioning")
                in_position = True
    
    def _release_ball(self):
        """Release ball in safe area"""
        print("Releasing ball")
        
        commands = [
            (0, 30, 0, 0, 500),
            (0, -30, 0, 0, 500),
            (0, -60, 0, 0, 1300),
            (0, 0, 60, 0, 1500)
        ]
        
        motion_controller.execute_command_sequence(commands)
        self.reset_find_timer()
    
    def update(self):
        """Update state machine"""
        if self.state == RobotState.INIT:
            self._handle_init()
        elif self.state == RobotState.FINDING_BALL:
            self._handle_finding()
        elif self.state == RobotState.CHASING_BALL:
            self._handle_chasing()
    
    def _handle_init(self):
        """Handle initialization state"""
        self.state = RobotState.FINDING_BALL
        self.reset_find_timer()
    
    def _handle_finding(self):
        """Handle finding ball state"""
        nearest_ball = self.find_nearest_ball()
        
        if nearest_ball:
            self.state = RobotState.CHASING_BALL
            if self.on_ball_found_callback:
                self.on_ball_found_callback(nearest_ball)
        elif self.check_find_timeout():
            print("Timeout finding ball")
            self.reset_find_timer()
    
    def _handle_chasing(self):
        """Handle chasing ball state"""
        balls = self.detector.get_detected_balls()
        
        if not balls:
            self.state = RobotState.FINDING_BALL
            self.reset_find_timer()
        else:
            nearest_ball = self.find_nearest_ball()
            if nearest_ball and self.on_ball_found_callback:
                self.on_ball_found_callback(nearest_ball)
