"""
Analyze a high-frame-rate tennis-ball video for launch speed and angle.

The program detects the ball by color, calibrates pixels-to-meters while the
ball is stationary, and records measurements after a sudden increase in speed.
"""

from collections import deque
import math
import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np

# Ask the operating system for a video instead of hard-coding a file path.
root = tk.Tk()
root.withdraw()
video_path = filedialog.askopenfilename(
    title="Select your 240 fps iPhone video",
    filetypes=[
        ("Video files", "*.MOV *.mov *.mp4 *.avi"),
        ("All files", "*.*"),
    ],
)

if not video_path:
    print("No video selected. Exiting.")
    exit()

# OpenCV uses HSV color channels for the mask.  The values below isolate
# yellow-green tennis balls while rejecting most dark pixels.
GREEN_LOWER = (27, 75, 95)
GREEN_UPPER = (45, 255, 255)

# Measurement and calibration constants.
BALL_DIAMETER_M = 0.067  # Standard tennis-ball diameter.
TRUE_FPS = 240.0  # iPhone metadata may report 30 fps despite recording 240 fps.
FRAME_STRIDE = 4  # Compare spaced-out positions to reduce pixel-jitter noise.
STILL_SPEED_MPS = 0.50  # Speeds below this are used for scale calibration.
LAUNCH_SPEED_MPS = 2.00  # Speeds above this transition to the launch state.
MAX_JUMP_PX = 60 # Maximum distance between frames to avoid false jumps in position.



# Track recent positions and radii.  The short, bounded deques prevent memory
# growth and provide a stable sample of only the latest measurements.
pts = deque(maxlen=64)
history = deque(maxlen=FRAME_STRIDE + 1)
radii = deque(maxlen=15)

# The scale is recalculated while the ball is stationary.  This default is
# used until enough radius samples have been collected.
meters_per_pixel = 0.002

state = "WAITING"
locked = False
launch_angle = 0.0
peak_speed_mps = 0.0
launch_samples = 0
est_distance = 0.0

def estimate_distance_m(speed_mps, angle_deg, launch_height_m=1.0):
    if speed_mps <= 0:
        return 0.0
    g, rho, cd, mass = 9.81, 1.225, 0.55, 0.0575
    area = math.pi * (0.0335 ** 2)
    k = (rho * cd * area) / (2.0 * mass)

    rad = math.radians(angle_deg)
    vx, vy = speed_mps * math.cos(rad), speed_mps * math.sin(rad)
    x, y, dt = 0.0, launch_height_m, 0.005

    while y > 0:
        v = math.hypot(vx, vy)
        vx += (-k * v * vx) * dt
        vy += (-g - k * v * vy) * dt
        x += vx * dt
        y += vy * dt
        if x > 200:
            break
    return max(0.0, x)

# VideoCapture owns the file and must be released even if processing stops.
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("ERROR: Could not open the selected video file.")
    exit()

frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        # Keep the final frame visible so results can be read after playback.
        # Press p to replay the video or q to close it.
        key = cv2.waitKey(0) & 0xFF
        if key == ord("p"):
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame_idx = 0
            locked = False
            state = "WAITING"
            launch_angle = 0.0
            peak_speed_mps = 0.0
            launch_samples = 0
            radii.clear()
            history.clear()
            pts.clear()
            continue
        break

    frame_idx += 1

    # Resize proportionally: neither orientation is stretched.
    h, w = frame.shape[:2]
    scale = 720.0 / max(h, w)
    frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

    # Blurring limits noise, while HSV improves color detection over RGB.
    blurred = cv2.GaussianBlur(frame, (11, 11), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # Morphological operations remove tiny mask specks and close small gaps.
    mask = cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    # Only external contours are needed; holes inside the ball are irrelevant.
    contours, _ = cv2.findContours(
        mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    center = None

    best_contour = None
    best_area = 0

    # Reject clearly too-large, too-small, or irregular regions.  Among the
    # remaining candidates, retain the largest one that resembles a circle.
    for c in contours:
        area = cv2.contourArea(c)
        if area < 80 or area > 4000:
            continue

        perimeter = cv2.arcLength(c, True)
        if perimeter == 0:
            continue
        circularity = 4 * math.pi * (area / (perimeter * perimeter))

        if circularity >= 0.65 and area > best_area:
            best_area = area
            best_contour = c

    if best_contour is not None:
        ((x, y), radius) = cv2.minEnclosingCircle(best_contour)
        M = cv2.moments(best_contour)

        if M["m00"] > 0 and radius > 5:
            # A moments-based centroid is usually more stable than the circle
            # center when the detected contour is slightly irregular.
            center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
            cv2.circle(frame, (int(x), int(y)), int(radius), (255, 0, 0), 2)
            cv2.circle(frame, center, 5, (0, 0, 255), -1)

            if len(history) > 0:
                last_idx, last_center = history[-1]
                frame_gap = frame_idx - last_idx
                jump_dist = math.hypot(
                    center[0] - last_center[0], center[1] - last_center[1]
                )

                if jump_dist > MAX_JUMP_PX * frame_gap:
                    history.clear()
                    pts.clear()
                    if not locked:
                        state = "WAITING"

            history.append((frame_idx, center))

            if len(history) == history.maxlen:
                old_idx, old_center = history[0]
                dt = (frame_idx - old_idx) / TRUE_FPS

                if dt > 0:
                    dx = center[0] - old_center[0]
                    # Invert the image Y axis so positive Y means upward.
                    dy = old_center[1] - center[1]

                    speed_mps = (math.hypot(dx, dy) * meters_per_pixel) / dt
                    angle_deg = math.degrees(math.atan2(dy, dx))

                    # State 1: stationary -> estimate scale and arm detection.
                    if not locked and speed_mps < STILL_SPEED_MPS:
                        radii.append(radius)
                        meters_per_pixel = BALL_DIAMETER_M / (
                            2.0 * (sum(radii) / len(radii))
                        )
                        state = "ARMED"
                        launch_samples = 0

                    # State 2: armed -> a sudden speed increase starts launch capture.
                    elif state == "ARMED" and speed_mps >= LAUNCH_SPEED_MPS:
                        state = "LAUNCHED"
                        launch_angle = angle_deg
                        peak_speed_mps = speed_mps
                        launch_samples = 1

                    # State 3: collect a short stable sample, then lock the readout.
                    # This avoids retaining a noisy, isolated first speed value.
                    elif state == "LAUNCHED":
                        launch_samples += 1
                        peak_speed_mps = max(peak_speed_mps, speed_mps)
                        if launch_samples == 6:
                            launch_angle = angle_deg
                        if launch_samples >= 12:
                            state = "LOCKED (Press 'r' to reset)"
                            locked = True
                            est_distance = estimate_distance_m(peak_speed_mps, launch_angle)
    else:
        history.clear()
        if not locked:
            state = "WAITING"

    pts.appendleft(center)

    # Draw trajectory trail
    for i in range(1, len(pts)):
        if pts[i - 1] is None or pts[i] is None:
            continue
        thickness = int(np.sqrt(64 / float(i + 1)) * 2.0)
        cv2.line(frame, pts[i - 1], pts[i], (0, 0, 255), thickness)

    # HUD Overlay
    status_color = (0, 255, 0) if state.startswith("ARMED") else (0, 200, 255)
    cv2.putText(
        frame,
        f"Status: {state}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        status_color,
        2,
    )
    cv2.putText(
        frame,
        f"Angle: {launch_angle:.1f} deg",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        f"Speed: {peak_speed_mps:.2f} m/s ({peak_speed_mps * 3.6:.1f} km/h)",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        "Keys: [Space] Pause  [R] Reset  [P] Replay  [Q] Quit",
        (20, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 200, 200),
        1,
    )

    cv2.putText(
        frame,
        f"Estimated Distance: {est_distance:.2f} m",
        (20, 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )

    cv2.imshow("240fps iPhone Launch Monitor", frame)

    key = cv2.waitKey(10) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("r"):
        locked = False
        state = "WAITING"
        launch_angle = 0.0
        peak_speed_mps = 0.0
        launch_samples = 0
        est_distance = 0.0
        radii.clear()
        history.clear()
        pts.clear()
    elif key == ord("p"):
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_idx = 0
        locked = False
        state = "WAITING"
        launch_angle = 0.0
        peak_speed_mps = 0.0
        launch_samples = 0
        est_distance = 0.0
        radii.clear()
        history.clear()
        pts.clear()
    elif key == ord(" "):
        cv2.waitKey(0)

cap.release()
cv2.destroyAllWindows()