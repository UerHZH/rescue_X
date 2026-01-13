# rescue_X
## 工创赛救援小车
### car_control
car_control包含救援小车的控制代码，救援小车使用esp32作为主控。
#### 关于esp32与电机驱动板tb6612接线
MOTOR_*_PWM设定的引脚接tb6612的4个PWM引脚，MOTOR_*_IN1/2设定的引脚接编码器引脚，及tb6612的IN引脚，同理EA/EB接tb6612的EA/EB引脚
### MaixCam
MaixCam包含MaixCam的小车识别小球与安全区的代码，以及小车整体的控制逻辑。uartCommand.py和control_servo.py请放置在MaixCam的/root/models/文件下
### model
model包含MaixCam做yolo识别需要使用的模型文件。模型文件请放在/model/scripts/文件下。
# TODO
完善README