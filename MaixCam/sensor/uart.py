"""UART communication module"""
import time
import threading
from typing import Optional
from ..utils.dataclass import MotionCommand

class UARTManager:
    """Manage UART communication"""
    
    def __init__(self):
        self._lock = threading.Lock()
        self._enabled = True
    
    def send_command(self, vx: int, vy: int, rz: int, servo: int):
        """Send motion command via UART"""
        with self._lock:
            if not self._enabled:
                return
            self._send_uart_command(vx, vy, rz, servo)
    
    def send_motion_command(self, command: MotionCommand):
        """Send motion command object"""
        self.send_command(command.vx, command.vy, command.rz, command.servo)
    
    def stop(self):
        """Stop all motion"""
        self.send_command(0, 0, 0, 0)
    
    def emergency_stop(self):
        """Emergency stop"""
        with self._lock:
            self._send_uart_command(0, 0, 0, 0)
            self._enabled = False
    
    def enable(self):
        """Enable UART communication"""
        with self._lock:
            self._enabled = True
    
    def _send_uart_command(self, vx: int, vy: int, rz: int, servo: int):
        """Internal method to send UART command (delegates to external module)"""
        from uartCommand import send_uart_command
        send_uart_command(vx, vy, rz, servo)

uart_manager = UARTManager()
