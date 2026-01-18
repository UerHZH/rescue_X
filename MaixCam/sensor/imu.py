"""IMU sensor module"""
import threading
from maix import time
from typing import Optional
from ..utils.dataclass import SensorData
from ..config import LocationConfig

class IMUManager:
    """Manage IMU sensor readings"""
    
    def __init__(self):
        self._lock = threading.Lock()
        self._data = SensorData(
            angle=LocationConfig.INITIAL_ANGLE,
            rz=0.0,
            x_accl=0.0,
            y_accl=0.0,
            timestamp=0
        )
        self._enabled = False
        self._thread = None
        self._stop_event = threading.Event()
        self._initial_angle = LocationConfig.INITIAL_ANGLE
    
    def start_reading(self):
        """Start sensor reading thread"""
        if self._enabled:
            return
        
        self._enabled = True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
    
    def stop_reading(self):
        """Stop sensor reading thread"""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        self._enabled = False
    
    def get_angle(self) -> int:
        """Get current angle (normalized)"""
        with self._lock:
            return int(self._data.angle)
    
    def get_data(self) -> SensorData:
        """Get complete sensor data"""
        with self._lock:
            return SensorData(
                angle=self._data.angle,
                rz=self._data.rz,
                x_accl=self._data.x_accl,
                y_accl=self._data.y_accl,
                timestamp=self._data.timestamp
            )
    
    def set_initial_angle(self, angle: int):
        """Set initial reference angle"""
        with self._lock:
            self._initial_angle = angle
    
    def get_initial_angle(self) -> int:
        """Get initial reference angle"""
        return self._initial_angle
    
    def _read_loop(self):
        """Main sensor reading loop"""
        while not self._stop_event.is_set():
            try:
                self._read_sensors()
                time.sleep_ms(50)
            except Exception as e:
                print(f"IMU read error: {e}")
                time.sleep_ms(100)
    
    def _read_sensors(self):
        """Read and update sensor data"""
        from uartCommand import read_and_process, jy60_reader
        
        read_and_process()
        
        with self._lock:
            self._data.angle = jy60_reader.yaw + 180
            self._data.rz = jy60_reader.gyro_z
            self._data.x_accl = jy60_reader.accel_x
            self._data.y_accl = jy60_reader.accel_y
            self._data.timestamp = time.ticks_ms()

imu_manager = IMUManager()
