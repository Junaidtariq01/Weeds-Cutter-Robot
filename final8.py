import cv2
import numpy as np
import math
import RPi.GPIO as GPIO
import time
import board
import busio
import adafruit_vl53l0x
import ncnn

SHOW_GRID = False
highlight_cell = None

CLASS_NAMES = [f"weed{i+1}" for i in range(25)]

class YOLO_NCNN:
    def __init__(self, param_path, bin_path, input_size=(800, 600), num_classes=25):
        self.input_size = input_size
        self.num_classes = num_classes
        self.net = ncnn.Net()
        self.net.load_param(param_path)
        self.net.load_model(bin_path)

    def detect(self, image, score_threshold=0.4):
        img_resized = cv2.resize(image, self.input_size)
        rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        mat = ncnn.Mat.from_pixels(rgb, ncnn.Mat.PixelType.PIXEL_RGB, self.input_size[0], self.input_size[1])

        ex = self.net.create_extractor()
        ex.input("in0", mat)

        ret, out = ex.extract("out0")
        print(">> Output shape:", out.w, out.h, out.c)

        detections = []
        try:
            flat = np.array(out, copy=False).reshape((-1, 5 + self.num_classes))
        except Exception as e:
            print("[ERROR] Cannot reshape NCNN output:", e)
            return []

        for row_data in flat:
            x_center, y_center, w, h = row_data[0:4]
            obj_conf = row_data[4]
            class_scores = row_data[5:5+self.num_classes]

            if np.isnan(obj_conf) or obj_conf < score_threshold:
                continue

            class_id = int(np.argmax(class_scores))
            class_conf = class_scores[class_id]
            confidence = obj_conf * class_conf

            if confidence < score_threshold:
                continue

            x1 = int((x_center - w / 2) * self.input_size[0])
            y1 = int((y_center - h / 2) * self.input_size[1])
            x2 = int((x_center + w / 2) * self.input_size[0])
            y2 = int((y_center + h / 2) * self.input_size[1])

            # Skip invalid or out-of-frame boxes
            if x1 >= x2 or y1 >= y2 or x1 < 0 or y1 < 0 or x2 > self.input_size[0] or y2 > self.input_size[1]:
                continue

            x1 = int((x_center - w / 2) * self.input_size[0])
            y1 = int((y_center - h / 2) * self.input_size[1])
            x2 = int((x_center + w / 2) * self.input_size[0])
            y2 = int((y_center + h / 2) * self.input_size[1])

            detections.append({
                "class_id": class_id,
                "score": confidence,
                "bbox": (x1, y1, x2, y2)
            })

        print(f"[DEBUG] Returned {len(detections)} detections")
        return detections

model = YOLO_NCNN("yolo11n.ncnn.param", "yolo11n.ncnn.bin", input_size=(800, 600), num_classes=25)

# Init LiDAR
i2c = busio.I2C(board.SCL, board.SDA)
vl53 = adafruit_vl53l0x.VL53L0X(i2c)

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
    duty = max(0, min(100, 2 + (angle / 18)))
    pwm.ChangeDutyCycle(duty)
    time.sleep(0.5)
    pwm.ChangeDutyCycle(0)
    pwm.ChangeDutyCycle(0)

GRID_SIZE = 7
GRID_IMG_SIZE = 700
CELL_CM = 6.0
cell_size = GRID_IMG_SIZE // GRID_SIZE

L1 = 10.0
L2 = 10.0

dst_w, dst_h = 800, 600
depth_lift = 0.4
bottom_offset = 0.02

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

import time
start_time = time.time()
fps_counter = 0

while True:
    z_depth_cm = vl53.range / 10.0
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (dst_w, dst_h))
    highlight_cell = None

    detections = model.detect(frame, score_threshold=0.1)
    print(f"[MAIN] Got {len(detections)} detections")

    if len(detections) > 0:
        print(f"[VISUAL] Drawing {len(detections)} boxes")
    else:
        print("[VISUAL] No valid boxes to draw")

    for det in detections[:10]:  # limit drawing to 10 boxes
        x1, y1, x2, y2 = det["bbox"]
        class_id = det["class_id"]
        score = det["score"]
        label = CLASS_NAMES[class_id] if 0 <= class_id < len(CLASS_NAMES) else str(class_id)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {score:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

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

    # Add FPS and Servo Overlay
    fps_counter += 1
    elapsed_time = time.time() - start_time
    if elapsed_time >= 1.0:
        fps_text = f"FPS: {fps_counter}"
        fps_counter = 0
        start_time = time.time()
    else:
        fps_text = ""

    cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    if highlight_cell is not None:
        cv2.putText(frame, f"Target: {chr(65 + highlight_cell[1])}{GRID_SIZE - highlight_cell[0]}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)

    cv2.imshow("WeedBot NCNN", frame)
    cv2.waitKey(1)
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
