"""Motion control module with PID controllers"""
from simple_pid import PID
from typing import Callable, Optional
from ..sensor.uart import uart_manager
from ..sensor.imu import imu_manager
from ..utils.dataclass import MotionCommand
from ..utils.geometry import get_rotation_direction, check_timeout
from ..config import PIDConfig, MotionConfig
from maix import time

class MotionController:
    """Motion controller with PID feedback"""
    
    def __init__(self):
        self.pid_x = PID(Kp=PIDConfig.KP_X, Ki=PIDConfig.KI_X, Kd=PIDConfig.KD_X, setpoint=0.0)
        self.pid_y = PID(Kp=PIDConfig.KP_Y, Ki=PIDConfig.KI_Y, Kd=PIDConfig.KD_Y, setpoint=0.0)
        self.pid_rz = PID(Kp=PIDConfig.KP_RZ, Ki=PIDConfig.KI_RZ, Kd=PIDConfig.KD_RZ, setpoint=0.0)
        
        self.pid_x.output_limits = PIDConfig.OUTPUT_LIMIT_X
        self.pid_y.output_limits = PIDConfig.OUTPUT_LIMIT_Y
        self.pid_rz.output_limits = PIDConfig.OUTPUT_LIMIT_RZ
        
        self.pid_x.sample_time = PIDConfig.SAMPLE_TIME
        self.pid_y.sample_time = PIDConfig.SAMPLE_TIME
        self.pid_rz.sample_time = PIDConfig.SAMPLE_TIME
        
        self.current_angle_callback = None
    
    def set_angle_callback(self, callback: Callable[[], int]):
        """Set callback to get current angle"""
        self.current_angle_callback = callback
    
    def get_current_angle(self) -> int:
        """Get current angle from callback or IMU"""
        if self.current_angle_callback:
            return self.current_angle_callback()
        return imu_manager.get_angle()
    
    def rotate_to(self, target_angle: int, 
                  tolerance: int = MotionConfig.ROTATION_TOLERANCE,
                  timeout_ms: int = None,
                  check_ball_callback: Callable[[], bool] = None) -> bool:
        """
        Rotate to target angle
        
        Args:
            target_angle: Target angle in degrees
            tolerance: Angle tolerance in degrees
            timeout_ms: Timeout in milliseconds
            check_ball_callback: Optional callback to check for ball
        
        Returns:
            True if rotation completed, False if ball found during rotation
        """
        start_time = time.ticks_ms()
        
        while True:
            current_angle = self.get_current_angle()
            direction, angle_diff = get_rotation_direction(target_angle, current_angle)
            
            if abs(angle_diff) <= tolerance:
                uart_manager.send_command(0, 0, 0, 0)
                return True
            
            if check_ball_callback and check_ball_callback():
                uart_manager.send_command(0, 0, 0, 0)
                return False
            
            if timeout_ms and check_timeout(start_time, time.ticks_ms(), timeout_ms):
                uart_manager.send_command(0, 0, 0, 0)
                return True
            
            func_rz = -(angle_diff * direction) * 6.0
            rz = int(self.pid_rz(func_rz))
            
            if abs(rz) < 40:
                rz = 40 * direction
            
            uart_manager.send_command(0, 0, rz, 0)
            time.sleep_ms(50)
    
    def move(self, vx: int, vy: int, rz: int = 0, servo: int = 0):
        """Send movement command"""
        uart_manager.send_command(vx, vy, rz, servo)
    
    def stop(self):
        """Stop all motion"""
        uart_manager.stop()
    
    def rotate_with_speed(self, rz: int, duration_ms: int):
        """Rotate with fixed speed for duration"""
        start_time = time.ticks_ms()
        while check_timeout(start_time, time.ticks_ms(), duration_ms):
            self.move(0, 0, rz, 0)
            time.sleep_ms(50)
        self.stop()
    
    def move_forward(self, vy: int, duration_ms: int, vx: int = 0):
        """Move forward for duration"""
        start_time = time.ticks_ms()
        while check_timeout(start_time, time.ticks_ms(), duration_ms):
            self.move(vx, vy, 0, 0)
            time.sleep_ms(50)
        self.stop()
    
    def move_backward(self, vy: int, duration_ms: int):
        """Move backward for duration"""
        self.move_forward(-vy, duration_ms)
    
    def execute_command_sequence(self, commands: list):
        """
        Execute a sequence of motion commands
        
        Args:
            commands: List of tuples (vx, vy, rz, servo, duration_ms)
        """
        for vx, vy, rz, servo, duration_ms in commands:
            start_time = time.ticks_ms()
            while check_timeout(start_time, time.ticks_ms(), duration_ms):
                self.move(vx, vy, rz, servo)
                time.sleep_ms(50)
        self.stop()

motion_controller = MotionController()
