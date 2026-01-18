"""Color detection and analysis module"""
import cv2
import numpy as np
from typing import Optional, Tuple
from ..utils.dataclass import BoundingBox
from ..config import COLOR_MAP

class ColorDetector:
    """Color detection using HSV color space"""
    
    def __init__(self):
        self.color_ranges = {
            'red': [
                [(0, 43, 46), (10, 255, 255)],
                [(156, 43, 46), (180, 255, 255)]
            ],
            'blue': [[(100, 43, 46), (124, 255, 255)]],
            'yellow': [[(26, 43, 46), (34, 255, 255)]],
            'black': [[(0, 0, 0), (180, 255, 46)]]
        }
    
    def detect_color(self, image, bbox: Tuple[int, int, int, int]) -> str:
        """
        Detect dominant color in bounding box
        
        Args:
            image: MaixPy image object
            bbox: Bounding box tuple (x, y, w, h)
        
        Returns:
            Detected color name ('red', 'blue', 'yellow', 'black', 'unknown')
        """
        x, y, w, h = bbox
        
        ball_region = image.crop(x, y, w, h)
        ball_region_bytes = ball_region.to_bytes()
        ball_region_np = np.frombuffer(ball_region_bytes, dtype=np.uint8)
        ball_region_np = ball_region_np.reshape((h, w, 3))
        
        hsv = cv2.cvtColor(ball_region_np, cv2.COLOR_RGB2HSV)
        
        max_count = 0
        detected_color = "unknown"
        
        for color, ranges in self.color_ranges.items():
            for lower, upper in ranges:
                mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                non_zero_count = cv2.countNonZero(mask)
                if non_zero_count > max_count:
                    max_count = non_zero_count
                    detected_color = color
        
        return detected_color
    
    def compare_color_dominance(self, image, bbox: BoundingBox, 
                                 visual_debug: bool = False) -> str:
        """
        Compare red vs blue color dominance in bounding box
        
        Args:
            image: MaixPy image object
            bbox: BoundingBox object
            visual_debug: Enable debug visualization
        
        Returns:
            'blue' if blue dominates, 'red' otherwise
        """
        x, y, w, h = int(bbox.x), int(bbox.y), int(bbox.width), int(bbox.height)
        
        img_width, img_height = image.width(), image.height()
        x = max(0, min(x, img_width-1))
        y = max(0, min(y, img_height-1))
        w = max(10, min(w, img_width - x))
        h = max(10, min(h, img_height - y))
        
        roi = image.crop(x, y, w, h)
        roi_bytes = roi.to_bytes()
        roi_np = np.frombuffer(roi_bytes, dtype=np.uint8)
        roi_np = roi_np.reshape((h, w, 3))
        
        hsv = cv2.cvtColor(roi_np, cv2.COLOR_RGB2HSV)
        
        red_lower1 = np.array([0, 43, 46])
        red_upper1 = np.array([10, 255, 255])
        red_lower2 = np.array([156, 43, 46])
        red_upper2 = np.array([180, 255, 255])
        blue_lower = np.array([100, 43, 46])
        blue_upper = np.array([124, 255, 255])
        
        red_mask1 = cv2.inRange(hsv, red_lower1, red_upper1)
        red_mask2 = cv2.inRange(hsv, red_lower2, red_upper2)
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        blue_mask = cv2.inRange(hsv, blue_lower, blue_upper)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
        blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)
        
        total_pixels = w * h
        red_ratio = cv2.countNonZero(red_mask) / total_pixels
        blue_ratio = cv2.countNonZero(blue_mask) / total_pixels
        
        if visual_debug:
            from maix import image as maix_image
            image.draw_rect(x, y, w, h, color=maix_image.COLOR_GREEN, thickness=2)
            image.draw_string(x+5, y+5, f"R:{red_ratio:.1%} B:{blue_ratio:.1%}", 
                             color=maix_image.COLOR_WHITE, scale=0.8)
        
        return "blue" if red_ratio < blue_ratio else "red"

class ZoneColorRatioCalculator:
    """Calculate color ratio in vertical zone"""
    
    def __init__(self):
        self.color = 'blue'
        self.if_get_ratio = False
        self.ratio = 0.0
    
    def set_color(self, color: str):
        """Set target color"""
        self.color = color
    
    def enable_calculation(self, enable: bool = True):
        """Enable/disable ratio calculation"""
        self.if_get_ratio = enable
    
    def get_ratio(self) -> float:
        """Get current ratio"""
        return self.ratio
    
    def calculate_zone_color_ratio(self, img, x_start: int, y_start: int, 
                                   color_type: str = 'red', 
                                   visual_debug: bool = False) -> float:
        """
        Calculate color ratio in specified vertical zone
        
        Args:
            img: MaixPy image object
            x_start: Start x coordinate for ROI
            y_start: Start y coordinate for ROI
            color_type: Color to detect ('red' or 'blue')
            visual_debug: Enable debug visualization
        
        Returns:
            Color ratio (0.0 to 1.0)
        """
        img_height = img.height()
        img_width = img.width()
        
        y_end = img_height
        x_end = img_width - x_start
        
        roi = img.crop(x_start, y_start, x_end, y_end - y_start)
        roi_bytes = roi.to_bytes()
        roi_np = np.frombuffer(roi_bytes, dtype=np.uint8)
        roi_np = roi_np.reshape((y_end-y_start, 230, 3))
        
        hsv = cv2.cvtColor(roi_np, cv2.COLOR_RGB2HSV)
        
        red_lower1 = np.array([0, 43, 46])
        red_upper1 = np.array([10, 255, 255])
        red_lower2 = np.array([156, 43, 46])
        red_upper2 = np.array([180, 255, 255])
        blue_lower = np.array([100, 43, 46])
        blue_upper = np.array([124, 255, 255])
        
        if color_type == 'red':
            mask1 = cv2.inRange(hsv, red_lower1, red_upper1)
            mask2 = cv2.inRange(hsv, red_lower2, red_upper2)
            color_mask = cv2.bitwise_or(mask1, mask2)
        else:
            color_mask = cv2.inRange(hsv, blue_lower, blue_upper)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        processed_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)
        
        total_pixels = (y_end - y_start) * img_width
        color_pixels = cv2.countNonZero(processed_mask)
        ratio = color_pixels / total_pixels if total_pixels > 0 else 0.0
        
        self.ratio = ratio
        
        if visual_debug:
            from maix import image as maix_image
            img.draw_rect(0, y_start, img_width, y_end-y_start, 
                         color=maix_image.COLOR_GREEN, thickness=2)
            text = f"{color_type.upper()}:{ratio:.1%}"
            img.draw_string(5, y_start+5, text, 
                           color=maix_image.COLOR_WHITE, scale=0.8)
        
        return ratio
