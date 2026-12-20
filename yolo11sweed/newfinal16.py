# WeedBot - YOLOv11s + LiDAR + Servo Arm + Cutter Relay
# ------------------------------------------------------
# This program runs on a Raspberry Pi. It:
# - Uses a YOLOv11s model to detect weeds
# - Maps detected weeds onto a virtual 7x7 floor grid
# - Controls two servo motors to point toward the weed
# - Uses a VL53L0X LiDAR to estimate distance from camera to ground
# - Activates a relay to cut the weed after targeting

import cv2
import numpy as np
import math
import RPi.GPIO as GPIO
import time
import os
import sys
import board
import busio
import adafruit_vl53l0x
from ultralytics import YOLO

# ---- Configuration ----
SHOW_GRID = False              # Flag to toggle grid overlay
highlight_cell = None         # The currently active grid cell (highlighted)
model_path = 'fullweedyolo11n_ncnn_model'     # Path to YOLOv8 model file (.pt)
#model = YOLO(model_path)      # Load YOLOv8 model
if (not os.path.exists(model_path)):
    print('ERROR: Model path is invalid or model was not found.')
    sys.exit()  


model = YOLO(model_path, task='detect')
CLASS_NAMES = model.names     # Get class labels from the model

# ---- Initialize LiDAR ----
i2c = busio.I2C(board.SCL, board.SDA)             # I2C connection for VL53L0X
vl53 = adafruit_vl53l0x.VL53L0X(i2c)              # Initialize LiDAR sensor

# ---- Initialize GPIO for Servos and Relay ----
GPIO.setmode(GPIO.BCM)
SERVO1_PIN = 17
SERVO2_PIN = 18
RELAY_PIN = 23
GPIO.setup(SERVO1_PIN, GPIO.OUT)
GPIO.setup(SERVO2_PIN, GPIO.OUT)
GPIO.setup(RELAY_PIN, GPIO.OUT)
GPIO.output(RELAY_PIN, GPIO.LOW)                 # Start with cutter OFF
pwm1 = GPIO.PWM(SERVO1_PIN, 50)                  # 50Hz PWM for servo 1
pwm2 = GPIO.PWM(SERVO2_PIN, 50)                  # 50Hz PWM for servo 2
pwm1.start(0)
pwm2.start(0)

# ---- Helper: Rotate servo to angle ----
def set_angle(pwm, angle):

    duty = max(0, min(100, 2 + (angle / 18)))
    pwm.ChangeDutyCycle(duty)
    time.sleep(0.5)
    pwm.ChangeDutyCycle(0)

# ---- Grid Settings ----
GRID_SIZE = 5                     # Grid is 5x5 cells
GRID_IMG_SIZE = 500              # Size of the grid image in pixels
CELL_CM = 5.0                    # Each cell represents 6cm in real world
cell_size = GRID_IMG_SIZE // GRID_SIZE

# ---- Arm Geometry ----
L1 = 10.0                        # Length of servo arm 1 (cm)
L2 = 12.0                        # Length of servo arm 2 (cm)
# ---- Servo Safe Limits (degrees) ----
SERVO1_MIN = 80      # Leftmost rotation limit for base servo
SERVO1_MAX = 140     # Rightmost rotation limit for base servo
SERVO2_MIN = 10      # Downward tilt limit for second servo
SERVO2_MAX = 140     # Upward tilt limit for second servo

# ---- Perspective Warp (for floor grid) ----
dst_w, dst_h = 1200, 800          # Output display resolution
depth_lift = 0.3                 # Grid lean effect
bottom_offset = 0.15             # Where the grid touches the bottom of screen

src_pts = np.float32([
    [0, GRID_IMG_SIZE],
    [GRID_IMG_SIZE, GRID_IMG_SIZE],
    [GRID_IMG_SIZE, 0],
    [0, 0]
])

bottom_y = int(dst_h * (1.0 - bottom_offset))
top_y = int(dst_h * depth_lift)
dst_pts = np.float32([
    [0, bottom_y],
    [dst_w - 1, bottom_y],
    [int(dst_w * 0.90), top_y],
    [int(dst_w * 0.10), top_y]
])

M = cv2.getPerspectiveTransform(src_pts, dst_pts)     # Grid warp
Minv = cv2.getPerspectiveTransform(dst_pts, src_pts)  # Inverse warp for mapping detections

# ---- Video + Grid Initialization ----
grid_img = np.zeros((GRID_IMG_SIZE, GRID_IMG_SIZE, 3), dtype=np.uint8)
cap = cv2.VideoCapture(0)                               # Open camera
if not cap.isOpened():
    print("Camera not accessible")
    exit()

# ---- Variables for Relay Logic ----
manual_cutter = False  # Manual control for relay (toggled by 'c')
last_detection = None
cutting_active = False
cut_start_time = 0
CUT_DURATION = 4.0  # seconds

fps_start = time.time()
fps_counter = 0
fps_display = ""

# ---- Main Loop ----
while True:
    z_depth_cm = vl53.range / 10.0     # Read ground depth in cm
    ret, frame = cap.read()
    if not ret:
        break
    
    # Apply brightness/contrast fix
    alpha = 0.85  # contrast
    beta = 25     # brightness
    frame = cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)

    frame = cv2.resize(frame, (dst_w, dst_h))      # Resize to fit window
    highlight_cell = None

    results = model(frame, imgsz=640, conf=0.3)[0]     # Detect weeds using YOLO
    boxes = results.boxes

    # ---- Process Each Detected Box ----
    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        class_id = int(box.cls[0])
        label = CLASS_NAMES[class_id]

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Convert to grid coordinates
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        pt = np.array([[[cx, cy]]], dtype='float32')
        grid_pt = cv2.perspectiveTransform(pt, Minv)[0][0]
        grid_x, grid_y = grid_pt

        col = int(grid_x // cell_size)
        row = int(grid_y // cell_size)

        # ---- If object is inside the grid ----
        if 0 <= col < GRID_SIZE and 0 <= row < GRID_SIZE:
            highlight_cell = (row, col)
            rel_x = (col - GRID_SIZE // 2) * CELL_CM
            rel_y = (GRID_SIZE - 1 - row) * CELL_CM
            D = math.sqrt(rel_x ** 2 + rel_y ** 2)
            if D <= (L1 + L2):
                # Inverse kinematics for servo angles
                cos_theta2 = (D**2 - L1**2 - L2**2) / (2 * L1 * L2)
                theta2 = math.acos(np.clip(cos_theta2, -1.0, 1.0))
                theta1 = math.atan2(rel_y, rel_x) - math.atan2(L2 * math.sin(theta2), L1 + L2 * math.cos(theta2))
                deg1 = math.degrees(theta1)
                deg2 = math.degrees(theta2)
                # ---- Global Clamp for Servo Angles ----
                deg1 = max(SERVO1_MIN, min(SERVO1_MAX, deg1))
                deg2 = max(SERVO2_MIN, min(SERVO2_MAX, deg2))

                set_angle(pwm1, deg1)
                set_angle(pwm2, deg2)
                time.sleep(2)
                # Trigger cutter relay
                current_detection = (class_id, col, row)
                if current_detection != last_detection:
                    last_detection = current_detection
                    cutting_active = True
                    cut_start_time = time.time()
                    GPIO.output(RELAY_PIN, GPIO.HIGH)
                    print(f"[INFO] Cutter activated on {label} @ {col},{row}")


    # ---- Draw Grid Image ----
    grid_img.fill(0)
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            x1, y1 = col * cell_size, row * cell_size
            x2, y2 = x1 + cell_size, y1 + cell_size
            color = (0, 255, 255)
            if highlight_cell == (row, col):
                color = (0, 0, 255)
            cv2.rectangle(grid_img, (x1, y1), (x2, y2), color, 1)
            label = f"{chr(65 + col)}{GRID_SIZE - row}"
            cv2.putText(grid_img, label, (x1 + 5, y1 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
    # ---- Auto Deactivate Cutter ----
    if cutting_active and (time.time() - cut_start_time > CUT_DURATION):
        GPIO.output(RELAY_PIN, GPIO.LOW)
        cutting_active = False
        print("[INFO] Cutter deactivated")

    # ---- On-screen cutter status ----
    if manual_cutter or cutting_active:
        cv2.putText(frame, "CUTTER ON", (dst_w//2 - 100, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 3)
    else:
        cv2.putText(frame, "CUTTER OFF", (dst_w//2 - 100, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 3)    


    if SHOW_GRID:
        warped_grid = cv2.warpPerspective(grid_img, M, (dst_w, dst_h))
        frame = cv2.addWeighted(frame, 1.0, warped_grid, 1.0, 0)

    # ---- FPS Display ----
    fps_counter += 1
    if time.time() - fps_start >= 1.0:
        fps_display = f"FPS: {fps_counter}"
        fps_counter = 0
        fps_start = time.time()

    cv2.putText(frame, fps_display, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("WeedBot YOLOv11", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('g'):
        SHOW_GRID = not SHOW_GRID
    elif key == ord('c'):
        manual_cutter = not manual_cutter
        GPIO.output(RELAY_PIN, GPIO.HIGH if manual_cutter else GPIO.LOW)
        print(f"[INFO] Manual cutter {'ON' if manual_cutter else 'OFF'}")

# ---- Cleanup on Exit ----
cap.release()
pwm1.stop()
pwm2.stop()
GPIO.output(RELAY_PIN, GPIO.LOW)
GPIO.cleanup()
cv2.destroyAllWindows()
