"""YOLO detection module"""
import threading
from typing import List, Optional
from ..utils.dataclass import DetectedBall, DetectedSafeArea, DetectedStartZone, BoundingBox
from ..vision.color import ColorDetector
from ..config import YOLOConfig, CameraConfig, COLOR_MAP, Zone
from ..utils.geometry import get_zone, get_my_location_zone

class YOLODetector:
    """YOLO object detector for balls, safe areas, and start zones"""
    
    def __init__(self, detector, camera, display, is_debug: bool = False):
        """
        Initialize YOLO detector
        
        Args:
            detector: YOLOv8 detector instance
            camera: Camera instance
            display: Display instance
            is_debug: Enable debug output
        """
        self.detector = detector
        self.camera = camera
        self.display = display
        self.is_debug = is_debug
        self.color_detector = ColorDetector()
        
        self._lock = threading.Lock()
        self._detected_balls: List[DetectedBall] = []
        self._detected_safeareas: List[DetectedSafeArea] = []
        self._detected_starts: List[DetectedStartZone] = []
        
        self.my_location = Zone.INITIAL
        self.location_timestamp = 0
        
        self.current_angle_callback = None
        
    def set_angle_callback(self, callback):
        """Set callback to get current angle"""
        self.current_angle_callback = callback
    
    def get_current_angle(self) -> int:
        """Get current angle from callback"""
        if self.current_angle_callback:
            return self.current_angle_callback()
        return CameraConfig.CENTER_X
    
    def get_detected_balls(self) -> List[DetectedBall]:
        """Get list of detected balls"""
        with self._lock:
            return self._detected_balls.copy()
    
    def get_detected_safeareas(self) -> List[DetectedSafeArea]:
        """Get list of detected safe areas"""
        with self._lock:
            return self._detected_safeareas.copy()
    
    def get_detected_starts(self) -> List[DetectedStartZone]:
        """Get list of detected start zones"""
        with self._lock:
            return self._detected_starts.copy()
    
    def get_my_location(self) -> int:
        """Get current robot location"""
        import time
        time_diff = time.time_diff(self.location_timestamp, time.ticks_ms())
        if abs(time_diff) > 4000:
            return Zone.INITIAL
        return self.my_location
    
    def detect_loop(self, stop_event: threading.Event):
        """Main detection loop (run in separate thread)"""
        from maix import time, image as maix_image
        
        while not stop_event.is_set():
            img = self.camera.read()
            if not img:
                print("ERROR: Lost camera")
                continue
            
            objs = self.detector.detect(img, conf_th=YOLOConfig.CONF_THRESHOLD, 
                                       iou_th=YOLOConfig.IOU_THRESHOLD)
            
            balls = []
            safeareas = []
            starts = []
            
            for obj in objs:
                bbox = (obj.x, obj.y, obj.w, obj.h)
                
                if obj.class_id == 0:
                    color_name = 'red'
                    if self._is_valid_ball(obj.w, obj.h):
                        ball = self._create_ball(obj.x, obj.y, obj.w, obj.h, color_name, obj.score)
                        balls.append(ball)
                        self._draw_detection(img, obj, color_name, 'ball')
                
                elif obj.class_id == 1:
                    color_name = 'blue'
                    if self._is_valid_ball(obj.w, obj.h):
                        ball = self._create_ball(obj.x, obj.y, obj.w, obj.h, color_name, obj.score)
                        balls.append(ball)
                        self._draw_detection(img, obj, color_name, 'ball')
                
                elif obj.class_id == 2:
                    color_name = 'black'
                    if self._is_valid_ball(obj.w, obj.h):
                        ball = self._create_ball(obj.x, obj.y, obj.w, obj.h, color_name, obj.score)
                        balls.append(ball)
                        self._draw_detection(img, obj, color_name, 'ball')
                
                elif obj.class_id == 3:
                    color_name = 'yellow'
                    if self._is_valid_ball(obj.w, obj.h):
                        ball = self._create_ball(obj.x, obj.y, obj.w, obj.h, color_name, obj.score)
                        balls.append(ball)
                        self._draw_detection(img, obj, color_name, 'ball')
                
                elif obj.class_id == 4:
                    color_name = 'red'
                    start = DetectedStartZone(
                        BoundingBox(obj.x, obj.y, obj.w, obj.h), 
                        color_name
                    )
                    starts.append(start)
                    self._draw_detection(img, obj, color_name, 'start')
                
                elif obj.class_id == 5:
                    color_name = 'blue'
                    start = DetectedStartZone(
                        BoundingBox(obj.x, obj.y, obj.w, obj.h), 
                        color_name
                    )
                    starts.append(start)
                    self._draw_detection(img, obj, color_name, 'start')
                
                elif obj.class_id == 6:
                    color_name = 'red'
                    self._process_safe_area(img, obj, color_name, safeareas)
                
                elif obj.class_id == 7:
                    color_name = 'blue'
                    self._process_safe_area(img, obj, color_name, safeareas)
            
            with self._lock:
                self._detected_balls = balls
                self._detected_safeareas = safeareas
                self._detected_starts = starts
            
            if self.is_debug:
                self.display.show(img)
    
    def _is_valid_ball(self, width: int, height: int) -> bool:
        """Check if ball dimensions are valid"""
        aspect_ratio = width / height if height > 0 else float('inf')
        return (YOLOConfig.BALL_ASPECT_RATIO_MIN <= aspect_ratio <= 
                YOLOConfig.BALL_ASPECT_RATIO_MAX)
    
    def _create_ball(self, x: int, y: int, w: int, h: int, 
                     color: str, score: float) -> DetectedBall:
        """Create detected ball object"""
        bbox = BoundingBox(x, y, w, h)
        return DetectedBall(bbox, color, score)
    
    def _process_safe_area(self, img, obj, color_name: str, safeareas: list):
        """Process detected safe area"""
        from maix import image as maix_image, time
        
        bbox = BoundingBox(obj.x, obj.y, obj.w, obj.h)
        safearea = DetectedSafeArea(bbox, color_name, Zone.INITIAL)
        safeareas.append(safearea)
        
        current_angle = self.get_current_angle()
        zone = get_zone(current_angle)
        
        from ..config import Config
        self.my_location = get_my_location_zone(color_name, zone, Config.MY_COLOR)
        self.location_timestamp = time.ticks_ms()
        
        if self.is_debug:
            msg = f'{self.detector.labels[obj.class_id]}: zone={zone} color={color_name} my_location={self.my_location}'
            color = COLOR_MAP.get(color_name, maix_image.COLOR_WHITE)
            img.draw_rect(obj.x, obj.y, obj.w, obj.h, color=color)
            img.draw_string(obj.x, obj.y, msg, color=color)
    
    def _draw_detection(self, img, obj, color_name: str, obj_type: str):
        """Draw detection box and label on image"""
        from maix import image as maix_image
        
        color = COLOR_MAP.get(color_name, maix_image.COLOR_WHITE)
        img.draw_rect(obj.x, obj.y, obj.w, obj.h, color=color)
        msg = f'{color_name} {self.detector.labels[obj.class_id]}: {obj.score:.2f}'
        img.draw_string(obj.x, obj.y, msg, color=color)
