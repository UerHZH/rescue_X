"""Geometry and calculation utilities"""
import math
from typing import Tuple, Optional
from ..config import LocationConfig, Zone
from ..utils.dataclass import Point

def calculate_distance(point1: Point, point2: Point) -> float:
    """Calculate Euclidean distance between two points"""
    return math.sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2)

def get_rotation_direction(target_deg: int, current_deg: int) -> Tuple[int, int]:
    """
    Calculate optimal rotation direction
    Returns:
        (direction, angle_diff) where direction is -1 (clockwise) or 1 (counterclockwise)
    """
    diff = (current_deg - target_deg + 360) % 360
    if diff > 180:
        return (1, 360 - diff)
    return (-1, diff)

def normalize_angle(angle: int) -> int:
    """Normalize angle to 0-359 range"""
    return angle % 360

def angle_difference(angle1: int, angle2: int) -> int:
    """Calculate minimum angle difference between two angles"""
    diff = abs(angle1 - angle2) % 360
    return diff if diff <= 180 else 360 - diff

def get_zone(current_deg: int, initial_angle: Optional[int] = None) -> int:
    """
    Determine which zone current angle belongs to
    Returns:
        Zone number (1-4)
        1: Initial direction zone
        2: Opposite direction zone
        3: Left direction
        4: Right direction
    """
    if initial_angle is None:
        initial_angle = LocationConfig.INITIAL_ANGLE
    
    diff = LocationConfig.ZONE_DIFF_THRESHOLD
    angle_diff = (current_deg - initial_angle) % 360
    
    if angle_diff > diff and angle_diff < 180 - diff:
        return Zone.LEFT
    elif angle_diff > 180 - diff and angle_diff < 180 + diff:
        return Zone.BACK
    elif angle_diff > 180 + diff and angle_diff < 360 - diff:
        return Zone.RIGHT
    else:
        return Zone.FRONT

def get_my_location_zone(safe_area_color: str, zone: int, my_color: str) -> int:
    """Get robot location based on safe area color and zone"""
    if safe_area_color == my_color:
        if zone == Zone.FRONT:
            return Zone.FRONT
        elif zone == Zone.BACK:
            return Zone.BACK
        else:
            return Zone.INITIAL
    else:
        if zone == Zone.FRONT:
            return Zone.RIGHT
        elif zone == Zone.BACK:
            return Zone.LEFT
        else:
            return Zone.INITIAL

def calculate_weighted_distance(base_distance: float, color: str, weight_map: dict) -> float:
    """Calculate weighted distance based on color"""
    weight = weight_map.get(color, 1)
    return base_distance / weight

def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp value to range"""
    return max(min_val, min(max_val, value))

def normalize_to_range(value: float, in_min: float, in_max: float, 
                       out_min: float, out_max: float) -> float:
    """Normalize value from input range to output range"""
    in_range = in_max - in_min
    if in_range == 0:
        return out_min
    return ((value - in_min) / in_range) * (out_max - out_min) + out_min

def is_point_in_rect(point: Point, rect_x: int, rect_y: int, 
                    rect_width: int, rect_height: int) -> bool:
    """Check if point is inside rectangle"""
    return (rect_x <= point.x <= rect_x + rect_width and 
            rect_y <= point.y <= rect_y + rect_height)

def calculate_angle_from_center(point: Point, center: Optional[Point] = None) -> float:
    """Calculate angle from center point to given point in degrees"""
    if center is None:
        center = Point(0, 0)
    dx = point.x - center.x
    dy = point.y - center.y
    angle = math.atan2(dy, dx) * 180 / math.pi
    return normalize_angle(int(angle))

def check_timeout(start_time: int, current_time: int, timeout_ms: int) -> bool:
    """Check if timeout has been reached"""
    return abs(current_time - start_time) > timeout_ms
