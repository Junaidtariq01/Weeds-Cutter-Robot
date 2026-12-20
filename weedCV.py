import cv2
import numpy as np
import RPi.GPIO as GPIO
import os
import time

# =======================
# SERVO SETUP
# =======================
servo_pin_1 = 17
servo_pin_2 = 18
GPIO.setmode(GPIO.BCM)
GPIO.setup(servo_pin_1, GPIO.OUT)
GPIO.setup(servo_pin_2, GPIO.OUT)
pwm1 = GPIO.PWM(servo_pin_1, 50)
pwm2 = GPIO.PWM(servo_pin_2, 50)
pwm1.start(0)
pwm2.start(0)

def set_servo_angle(pwm, angle):
    duty = 2 + (angle / 18)
    pwm.ChangeDutyCycle(duty)
    time.sleep(0.25)
    pwm.ChangeDutyCycle(0)

def move_servo_to_center():
    """Simulate arm moving to center weed position"""
    print("🌀 Moving servo to weed...")
    set_servo_angle(pwm1, 90)
    set_servo_angle(pwm2, 90)
    time.sleep(0.8)
    print("✂️ Weed cut done.\n")

# =======================
# LOAD REFERENCE WEED IMAGES
# =======================
ref_folder = "weeds"  # folder containing weed reference images
ref_images = []
orb = cv2.ORB_create(nfeatures=300)

for file in os.listdir(ref_folder):
    if file.lower().endswith((".jpg", ".png", ".jpeg")):
        path = os.path.join(ref_folder, file)
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is not None:
            img = cv2.resize(img, (200, 200))
            kp, des = orb.detectAndCompute(img, None)
            ref_images.append((file, des))
print(f"Loaded {len(ref_images)} weed reference images.")

# =======================
# CAMERA SETUP
# =======================
cap = cv2.VideoCapture(0)
cap.set(3, 320)
cap.set(4, 240)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_small = cv2.resize(frame, (320, 240))
    gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
    kp2, des2 = orb.detectAndCompute(gray, None)

    detected = False
    if des2 is not None:
        for name, des1 in ref_images:
            if des1 is None:
                continue

            matches = bf.match(des1, des2)
            matches = sorted(matches, key=lambda x: x.distance)
            good_matches = [m for m in matches if m.distance < 50]

            if len(good_matches) > 20:  # similarity threshold
                detected = True
                cv2.putText(frame_small, f"Weed Matched: {name}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                print(f"🌿 Weed detected similar to '{name}' ({len(good_matches)} matches)")
                move_servo_to_center()
                break

    if not detected:
        cv2.putText(frame_small, "No Weed Detected", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow("Live Weed Detection", frame_small)
    key = cv2.waitKey(100)
    if key == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()
pwm1.stop()
pwm2.stop()
GPIO.cleanup()
print("✅ Detection stopped, system cleaned up.")
