import RPi.GPIO as GPIO
import time

# --- Setup GPIO pins for your two servos ---
SERVO1_PIN = 17
SERVO2_PIN = 18

GPIO.setmode(GPIO.BCM)
GPIO.setup(SERVO1_PIN, GPIO.OUT)
GPIO.setup(SERVO2_PIN, GPIO.OUT)

# --- Initialize PWM for each servo (50 Hz) ---
pwm1 = GPIO.PWM(SERVO1_PIN, 50)
pwm2 = GPIO.PWM(SERVO2_PIN, 50)
pwm1.start(0)
pwm2.start(0)

# --- Helper function to move a servo to a given angle ---
def set_angle(pwm, angle):
    """
    Moves the servo to the desired angle (0–180°).
    Adjust duty cycle formula if servo is off-center.
    """
    angle = max(0, min(180, angle))  # Clamp to safe range
    duty = 2 + (angle / 18)          # Convert angle to duty cycle
    pwm.ChangeDutyCycle(duty)
    print(f"→ Moving to {angle:.1f}° (Duty: {duty:.2f})")
    time.sleep(0.5)
    pwm.ChangeDutyCycle(0)

# --- Interactive control loop ---
try:
    print("\n🌀 Servo Angle Tester")
    print("Enter angles between 0–180 degrees.")
    print("Type 'q' to quit.\n")

    while True:
        cmd = input("Enter angle for Servo1 and Servo2 (e.g. 90 45): ")

        if cmd.lower() == 'q':
            break

        try:
            # Support single or dual input
            values = [float(x) for x in cmd.split()]
            if len(values) == 1:
                servo1_angle = values[0]
                servo2_angle = values[0]
            elif len(values) == 2:
                servo1_angle, servo2_angle = values
            else:
                print("⚠️ Enter one or two angle values (e.g., 60 or 90 120).")
                continue

            # Move both servos
            set_angle(pwm1, servo1_angle)
            set_angle(pwm2, servo2_angle)

        except ValueError:
            print("⚠️ Invalid input. Please enter numbers or 'q' to quit.")

except KeyboardInterrupt:
    pass

finally:
    # Cleanup on exit
    pwm1.stop()
    pwm2.stop()
    GPIO.cleanup()
    print("\n✅ GPIO cleaned up. Program exited safely.")
