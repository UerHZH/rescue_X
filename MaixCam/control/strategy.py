"""Ball finding strategies"""
import random
from typing import Optional, Callable
from ..sensor.imu import imu_manager
from ..control.motion import motion_controller
from ..vision.detector import YOLODetector
from ..config import FindingBallConfig, LocationConfig
from ..utils.geometry import get_rotation_direction, check_timeout
from maix import time

class BallFindingStrategy:
    """Strategy for finding balls"""
    
    def __init__(self, detector: YOLODetector):
        self.detector = detector
        self.on_ball_found_callback: Optional[Callable] = None
    
    def set_ball_found_callback(self, callback: Callable):
        """Set callback when ball is found"""
        self.on_ball_found_callback = callback
    
    def random_search(self, max_iterations: int = 10):
        """Random search pattern"""
        for _ in range(max_iterations):
            if self._check_ball_found():
                return True
            
            rz_val = random.randint(-60, 60)
            vy_val = 60
            vx_val = 0
            
            safeareas = self.detector.get_detected_safeareas()
            if safeareas and safeareas[0].color != self.my_color:
                self._adjust_for_enemy_safearea(safeareas[0], vx_val, vy_val)
            
            motion_controller.move(vx_val, vy_val, rz_val, 0)
            time.sleep_ms(random.randint(100, 200))
        
        return False
    
    def systematic_search(self):
        """Systematic search pattern"""
        initial_angle = imu_manager.get_initial_angle()
        
        pattern = [
            (initial_angle, 2000),
            ((initial_angle + 90) % 360, 3000),
            ((initial_angle - 135) % 360, 5000),
            ((initial_angle - 45) % 360, 5000),
            ((initial_angle + 90) % 360, 3000)
        ]
        
        for target_angle, duration in pattern:
            if self._execute_search_leg(target_angle, duration):
                return True
        
        return False
    
    def _execute_search_leg(self, target_angle: int, duration_ms: int) -> bool:
        """Execute one leg of search pattern"""
        from control_servo import cam_servo_ctrl
        
        cam_servo_ctrl(39)
        
        if motion_controller.rotate_to(target_angle, check_ball_callback=self._check_ball_found):
            time.sleep_ms(20)
        
        begin_time = time.ticks_ms()
        while not check_timeout(begin_time, time.ticks_ms(), duration_ms):
            if self._check_ball_found():
                motion_controller.stop()
                return True
            
            current_angle = imu_manager.get_angle()
            direction, angle_diff = get_rotation_direction(target_angle, current_angle)
            func_rz = -(angle_diff * direction) * 6.0
            rz = int(motion_controller.pid_rz(func_rz))
            
            if abs(rz) < 40:
                rz = 40 * direction
            
            safeareas = self.detector.get_detected_safeareas()
            vx = 0
            if safeareas:
                vx = self._calculate_safearea_adjustment(safeareas[0], target_angle)
            
            motion_controller.move(int(vx), 100, int(rz), 0)
            time.sleep_ms(50)
        
        motion_controller.stop()
        
        if self._check_ball_found():
            return True
        
        return self._roll_to_find()
    
    def _roll_to_find(self) -> bool:
        """Roll forward to find balls"""
        begin_time = time.ticks_ms()
        while not check_timeout(begin_time, time.ticks_ms(), FindingBallConfig.ROLL_TIMEOUT_MS):
            motion_controller.move(0, 0, -80, 0)
            time.sleep_ms(50)
            if self._check_ball_found():
                motion_controller.stop()
                return True
        return False
    
    def _calculate_safearea_adjustment(self, safearea, target_angle: int) -> float:
        """Calculate adjustment based on safe area position"""
        center = safearea.center.x
        if center < 160:
            return (safearea.bbox.x + safearea.bbox.width) * 0.5
        else:
            return (safearea.bbox.x - 320) * 0.5
    
    def _adjust_for_enemy_safearea(self, safearea, vx: int, vy: int):
        """Adjust movement for enemy safe area"""
        center = safearea.center.x
        if center < 160:
            if (safearea.bbox.x + safearea.bbox.width) > 130:
                vx = 40
        else:
            if safearea.bbox.x < 190:
                vx = -40
        
        area = safearea.area
        if area > 50000:
            vy = -30
    
    def _check_ball_found(self) -> bool:
        """Check if any ball is found"""
        balls = self.detector.get_detected_balls()
        if balls and self.on_ball_found_callback:
            return True
        return False
