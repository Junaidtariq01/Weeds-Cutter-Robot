import cv2
import numpy as np
import math
import RPi.GPIO as GPIO
import time
import board
import busio
import adafruit_vl53l0x
import os
import sys
import argparse
import glob
from ultralytics import YOLO

# Show grid overlay (toggle with variable or keypress)
SHOW_GRID = False
highlight_cell = None

# Initialize Ultralytics YOLOv8 model
#model = YOLO("yolo11n.ncnn.pt")  # Replace with path to your .pt model
model = 'newyolo11n_ncnn_model'

# Initialize VL53L0X LiDAR
i2c = busio.I2C(board.SCL, board.SDA)
vl53 = adafruit_vl53l0x.VL53L0X(i2c)

# Initialize GPIO for servos
GPIO.setmode(GPIO.BCM)
SERVO1_PIN = 17
SERVO2_PIN = 18
GPIO.setup(SERVO1_PIN, GPIO.OUT)
GPIO.setup(SERVO2_PIN, GPIO.OUT)

pwm1 = GPIO.PWM(SERVO1_PIN, 50)
pwm2 = GPIO.PWM(SERVO2_PIN, 50)
pwm1.start(0)
pwm2.start(0)

def set_angle(pwm, angle):
    duty = 2 + (angle / 18)
    pwm.ChangeDutyCycle(duty)
    time.sleep(0.5)
    pwm.ChangeDutyCycle(0)

GRID_SIZE = 5
GRID_IMG_SIZE = 500
CELL_CM = 5.0
cell_size = GRID_IMG_SIZE // GRID_SIZE

L1 = 10.0
L2 = 13.0

dst_w, dst_h = 800, 600
depth_lift = 0.3
bottom_offset = 0.15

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

M = cv2.getPerspectiveTransform(src_pts, dst_pts)
Minv = cv2.getPerspectiveTransform(dst_pts, src_pts)

grid_img = np.zeros((GRID_IMG_SIZE, GRID_IMG_SIZE, 3), dtype=np.uint8)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not accessible")
    exit()

while True:
    z_depth_cm = vl53.range / 10.0
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (dst_w, dst_h))
    highlight_cell = None

    results = model.predict(source=frame, conf=0.3, verbose=False)[0]
    boxes = results.boxes

    for box in boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        conf = float(box.conf[0])
        class_id = int(box.cls[0])
        label = model.names[class_id]

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if label.startswith("weed"):
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            pt = np.array([[[cx, cy]]], dtype='float32')
            grid_pt = cv2.perspectiveTransform(pt, Minv)[0][0]
            grid_x, grid_y = grid_pt

            col = int(grid_x // cell_size)
            row = int(grid_y // cell_size)

            if 0 <= col < GRID_SIZE and 0 <= row < GRID_SIZE:
                highlight_cell = (row, col)
                rel_x = (col - GRID_SIZE // 2) * CELL_CM
                rel_y = (GRID_SIZE - 1 - row) * CELL_CM
                D = math.sqrt(rel_x ** 2 + rel_y ** 2)
                if D <= (L1 + L2):
                    cos_theta2 = (D**2 - L1**2 - L2**2) / (2 * L1 * L2)
                    theta2 = math.acos(np.clip(cos_theta2, -1.0, 1.0))
                    theta1 = math.atan2(rel_y, rel_x) - math.atan2(L2 * math.sin(theta2), L1 + L2 * math.cos(theta2))
                    deg1 = math.degrees(theta1)
                    deg2 = math.degrees(theta2)
                    set_angle(pwm1, deg1)
                    set_angle(pwm2, deg2)

    # Redraw grid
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

    if SHOW_GRID:
        warped_grid = cv2.warpPerspective(grid_img, M, (dst_w, dst_h))
        origin = (dst_w // 2, bottom_y)
        x_axis_end = (origin[0] + 60, origin[1])
        y_axis_end = (origin[0], origin[1] - 60)
        z_axis_end = (origin[0] - 40, origin[1] - 40)
        cv2.arrowedLine(warped_grid, origin, x_axis_end, (0, 0, 255), 2, tipLength=0.1)
        cv2.putText(warped_grid, 'X', (x_axis_end[0] + 5, x_axis_end[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.arrowedLine(warped_grid, origin, y_axis_end, (0, 255, 0), 2, tipLength=0.1)
        cv2.putText(warped_grid, 'Y', (y_axis_end[0] - 20, y_axis_end[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.arrowedLine(warped_grid, origin, z_axis_end, (255, 0, 0), 2, tipLength=0.1)
        cv2.putText(warped_grid, 'Z', (z_axis_end[0] - 15, z_axis_end[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        frame = cv2.addWeighted(frame, 1.0, warped_grid, 1.0, 0)

    cv2.imshow("WeedBot with YOLOv8", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('g'):
        SHOW_GRID = not SHOW_GRID

cap.release()
pwm1.stop()
pwm2.stop()
GPIO.cleanup()
cv2.destroyAllWindows()
