import cv2
import numpy as np
import math
import RPi.GPIO as GPIO
import time
import board
import busio
import adafruit_vl53l0x
import ncnn

# Show grid overlay (toggle with variable or keypress)
SHOW_GRID = False
highlight_cell = None

# Custom YOLO class for NCNN Python
class YOLO:
    def __init__(self, param_path, bin_path, input_size=(800, 600)):
        self.input_size = input_size
        self.net = ncnn.Net()
        self.net.load_param(param_path)
        self.net.load_model(bin_path)

    def detect(self, image, score_threshold=0.5):
        img = cv2.resize(image, self.input_size)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mat = ncnn.Mat.from_pixels(rgb, ncnn.Mat.PixelType.PIXEL_RGB, self.input_size[0], self.input_size[1])

        ex = self.net.create_extractor()
        ex.input("in0", mat)  # Change 'input.1' if your blob name is different

        ret, out = ex.extract("output")
        detections = []

        for i in range(out.h):
            values = out.row(i)
            class_id = int(values[0])
            score = values[1]
            x1, y1, x2, y2 = [int(values[j]) for j in range(2, 6)]
            if score > score_threshold:
                detections.append({
                    "class_id": class_id,
                    "score": score,
                    "bbox": (x1, y1, x2, y2)
                })
        return detections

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
L2 = 12.0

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

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera not accessible")
    exit()

# Load YOLO11n model
yolo = YOLO("yolo11n.ncnn.param", "yolo11n.ncnn.bin", input_size=(420, 320))

while True:
    z_depth_cm = vl53.range / 10.0
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (dst_w, dst_h))
    highlight_cell = None

    detections = yolo.detect(frame)

    for det in detections:
        class_id = det["class_id"]
        score = det["score"]
        x1, y1, x2, y2 = det["bbox"]

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"weed{class_id + 1} ({score:.2f})"
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        if 0 <= class_id <= 14:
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

    # Redraw grid with highlight if enabled
    grid_img = np.zeros((GRID_IMG_SIZE, GRID_IMG_SIZE, 3), dtype=np.uint8)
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

    cv2.imshow("Projected Grid with LiDAR Z", frame)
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
