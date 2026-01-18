"""Utility data classes and structures"""
from dataclasses import dataclass
from typing import List, Optional

@dataclass
class Point:
    """2D Point"""
    x: float
    y: float

@dataclass
class BoundingBox:
    """Bounding box for detected objects"""
    x: int
    y: int
    width: int
    height: int
    
    @property
    def center(self) -> Point:
        """Get center point of bounding box"""
        return Point(self.x + self.width/2, self.y + self.height/2)
    
    @property
    def area(self) -> int:
        """Calculate area of bounding box"""
        return self.width * self.height
    
    @property
    def aspect_ratio(self) -> float:
        """Calculate aspect ratio (width/height)"""
        if self.height == 0:
            return float('inf')
        return self.width / self.height
    
    def contains(self, point: Point) -> bool:
        """Check if point is inside bounding box"""
        return (self.x <= point.x <= self.x + self.width and 
                self.y <= point.y <= self.y + self.height)

@dataclass
class DetectedBall:
    """Detected ball information"""
    bbox: BoundingBox
    color: str
    confidence: float
    
    @property
    def center(self) -> Point:
        """Get center point of ball"""
        return self.bbox.center
    
    def distance_squared(self, from_point: Optional[Point] = None) -> float:
        """Calculate squared distance from point (default: image center)"""
        if from_point is None:
            from_point = Point(160, 112)
        dx = from_point.x - self.center.x
        dy = from_point.y - self.center.y
        return dx*dx + dy*dy

@dataclass
class DetectedSafeArea:
    """Detected safe area information"""
    bbox: BoundingBox
    color: str
    zone: int
    
    @property
    def center(self) -> Point:
        """Get center point of safe area"""
        return self.bbox.center
    
    @property
    def area(self) -> int:
        """Get area of safe area"""
        return self.bbox.area

@dataclass
class DetectedStartZone:
    """Detected start zone information"""
    bbox: BoundingBox
    color: str

@dataclass
class SensorData:
    """Sensor readings"""
    angle: float
    rz: float
    x_accl: float
    y_accl: float
    timestamp: int

@dataclass
class MotionCommand:
    """Motion command for robot"""
    vx: int
    vy: int
    rz: int
    servo: int
    
    @staticmethod
    def stop():
        """Create stop command"""
        return MotionCommand(0, 0, 0, 0)

@dataclass
class PIDGains:
    """PID controller gains"""
    kp: float
    ki: float
    kd: float

class ColorZoneInfo:
    """Color zone ratio information"""
    def __init__(self):
        self.color: str = 'blue'
        self.if_get_ratio: bool = False
        self.ratio: float = 0.0
    
    def set_color(self, color: str):
        """Set target color"""
        self.color = color
    
    def enable_calculation(self, enable: bool = True):
        """Enable/disable ratio calculation"""
        self.if_get_ratio = enable
    
    def get_ratio(self) -> float:
        """Get current ratio"""
        return self.ratio
    
    def update_ratio(self, ratio: float):
        """Update ratio value"""
        self.ratio = ratio
