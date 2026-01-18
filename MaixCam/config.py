"""Configuration constants for rescue robot"""
from dataclasses import dataclass

@dataclass
class CameraConfig:
    """Camera configuration"""
    WIDTH: int = 320
    HEIGHT: int = 224
    CENTER_X: int = 160
    CENTER_Y: int = 112

@dataclass
class YOLOConfig:
    """YOLO detection configuration"""
    MODEL_PATH: str = "/root/models/new_ball_v2_int8.mud"
    CONF_THRESHOLD: float = 0.7
    IOU_THRESHOLD: float = 0.7
    BALL_ASPECT_RATIO_MIN: float = 1/1.4
    BALL_ASPECT_RATIO_MAX: float = 1.4

@dataclass
class MotionConfig:
    """Motion control configuration"""
    MAX_SPEED_X: int = 100
    MAX_SPEED_Y: int = 80
    MAX_ROTATION: int = 100
    ROTATION_GAIN: float = 0.8
    ALIGN_SPEED: float = 0.7
    ROTATION_TOLERANCE: int = 7

@dataclass
class PIDConfig:
    """PID controller configuration"""
    KP_X: float = 0.60
    KI_X: float = 0.0
    KD_X: float = 0.05
    
    KP_Y: float = 0.75
    KI_Y: float = 0.0
    KD_Y: float = 0.05
    
    KP_RZ: float = 0.35
    KI_RZ: float = 0.0
    KD_RZ: float = 0.05
    
    SAMPLE_TIME: float = 1/20
    
    OUTPUT_LIMIT_X: tuple = (-100, 100)
    OUTPUT_LIMIT_Y: tuple = (-80, 80)
    OUTPUT_LIMIT_RZ: tuple = (-100, 100)

@dataclass
class SafeAreaConfig:
    """Safe area configuration"""
    AREA_THRESHOLD: int = 67000
    MIN_AREA: int = 60*224
    COLOR_RATIO_THRESHOLD: float = 0.58
    SAFE_THRESHOLD_X: int = 40
    SAFE_THRESHOLD_Y: int = 200
    TIMEOUT_FIND_MS: int = 4000
    TIMEOUT_ALIGN_MS: int = 5000
    TIMEOUT_ENTER_MS: int = 10000

@dataclass
class FindingBallConfig:
    """Finding ball configuration"""
    TIMEOUT_MS: int = 4000
    FORWARD_TIME_MS: int = 2000
    SWING_TIMEOUT_MS: int = 5000
    ROLL_TIMEOUT_MS: int = 4000

@dataclass
class GPIOConfig:
    """GPIO pin configuration"""
    START_BUTTON_PIN: str = "GPIOA18"
    START_BUTTON_FUNCTION: str = "GPIOA18"

@dataclass
class DebugConfig:
    """Debug configuration"""
    IS_DEBUG: bool = True
    SHOW_FRAME: bool = True

@dataclass
class LocationConfig:
    """Location zone configuration"""
    INITIAL_ANGLE: int = 120
    ZONE_DIFF_THRESHOLD: int = 15
    LOCATION_TIMEOUT_MS: int = 4000

class ColorWeight:
    """Color weight for ball selection"""
    YELLOW = 20
    BLACK = 10
    UNKNOWN = 1

COLOR_WEIGHT_MAP = {
    'yellow': ColorWeight.YELLOW,
    'black': ColorWeight.BLACK,
    'unknown': ColorWeight.UNKNOWN
}

COLOR_MAP = {
    'red': (255, 0, 0),
    'blue': (0, 0, 255),
    'yellow': (255, 255, 0),
    'black': (0, 0, 0),
    'unknown': (255, 255, 255)
}

class RobotState:
    """Robot state enumeration"""
    INIT = 0
    FINDING_BALL = 1
    CHASING_BALL = 2
    DELIVERING = 3
    COMPLETED = 4
    ERROR = 5

class Zone:
    """Zone enumeration"""
    INITIAL = 0
    FRONT = 1
    BACK = 2
    LEFT = 3
    RIGHT = 4
