# Refactored Rescue Robot Code Structure

## Overview
This is a refactored version of the rescue robot control system with improved code organization, modularity, and maintainability.

## Project Structure

```
MaixCam/
├── config.py              # Configuration constants and settings
├── main.py                # Main entry point
├── automode.py            # Original code (kept for reference)
├── __init__.py            # Package initialization
├── vision/                # Vision detection modules
│   ├── __init__.py
│   ├── detector.py        # YOLO object detector
│   └── color.py           # Color detection and analysis
├── control/               # Motion control modules
│   ├── __init__.py
│   ├── motion.py          # PID motion controller
│   ├── state.py           # State machine
│   └── strategy.py        # Ball finding strategies
├── sensor/                # Sensor modules
│   ├── __init__.py
│   ├── imu.py             # IMU sensor manager
│   └── uart.py            # UART communication
└── utils/                 # Utility modules
    ├── __init__.py
    ├── dataclass.py       # Data structures
    └── geometry.py        # Geometric calculations
```

## Key Improvements

### 1. **Modular Architecture**
- Separated concerns into distinct modules
- Each module has a single responsibility
- Clear interfaces between modules

### 2. **Configuration Management**
- All constants centralized in `config.py`
- Easy to tune parameters without touching code
- Type-safe configuration using dataclasses

### 3. **Data Structures**
- Defined clear data classes for detected objects
- Type hints for better code understanding
- Immutable configuration where appropriate

### 4. **State Machine**
- Explicit state management with `RobotStateMachine`
- Clear state transitions
- Callback-based event handling

### 5. **Motion Control**
- Unified `MotionController` class
- PID-based feedback control
- Reusable motion primitives

### 6. **Thread Safety**
- Proper locking for shared resources
- Safe concurrent access to sensor data
- Stop event pattern for clean shutdown

### 7. **Error Handling**
- Exception handling in main loop
- Cleanup in finally block
- Graceful shutdown

### 8. **Code Readability**
- Removed 200+ lines of commented code
- Clear function and variable names
- Comprehensive docstrings

## Configuration

All configurable parameters are in `config.py`:

- **Camera**: Resolution, center point
- **YOLO**: Model path, confidence thresholds
- **Motion**: Speed limits, PID gains, tolerance
- **Safe Area**: Area thresholds, color ratios, timeouts
- **Debug**: Debug flags and display settings

## Usage

### Running the Refactored Code

```bash
cd /root/MaixCam/
python main.py
```

### Key Components

1. **RescueRobot**: Main controller class
2. **YOLODetector**: Object detection
3. **RobotStateMachine**: State management
4. **MotionController**: Motion control
5. **IMUManager**: Sensor readings
6. **UARTManager**: Communication

## Migration Notes

### From Original Code

The original `automode.py` is preserved for reference. Key changes:

1. **Global Variables**: Replaced with class instances
2. **Magic Numbers**: Moved to config.py
3. **Large Functions**: Split into smaller methods
4. **Commented Code**: Removed
5. **State Management**: Explicit state machine

### External Dependencies

The refactored code maintains compatibility with:
- `maix` SDK
- `cv2` (OpenCV)
- `numpy`
- `simple_pid`
- `uartCommand.py` (keep in `/root/script/`)
- `control_servo.py` (keep in `/root/script/`)

## Testing

To verify the refactored code:

1. Check imports resolve correctly
2. Verify PID values match original
3. Test motion commands
4. Validate YOLO detection
5. Test state transitions

## Contributing

When making changes:

1. Update `config.py` for parameter changes
2. Add docstrings for new functions
3. Follow existing naming conventions
4. Maintain thread safety
5. Test on hardware before committing

## Troubleshooting

### Import Errors
Ensure all modules are in the correct paths and `__init__.py` files exist.

### PID Tuning
Adjust PID gains in `PIDConfig` if robot behavior changes.

### Camera Issues
Check camera initialization in `_init_hardware()` method.

### Timeout Issues
Adjust timeout values in `SafeAreaConfig` and `FindingBallConfig`.
