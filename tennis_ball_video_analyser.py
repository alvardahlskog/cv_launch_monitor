from collections import deque
import math
import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np

# 1. Open a native file-selection window to pick your iPhone Slo-Mo video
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

# 2. HSV color range for a tennis ball (tweak if outdoor/indoor lighting shifts hue)
GREEN_LOWER = (22, 50, 90)   # H: 22-45 (yellow-green), S >= 50, V >= 90 (ignores dark clothes!)
GREEN_UPPER = (45, 255, 255)

# 3. Physics & Calibration Constants
BALL_DIAMETER_M = 0.067  # Standard tennis ball (6.7 cm)
TRUE_FPS = 240.0  # Force 240 fps (iPhone .MOV metadata often reports 30 fps)
FRAME_STRIDE = 4  # Compare 4 frames apart to smooth out 1-pixel jitter
STILL_SPEED_MPS = 0.50  # Below this = stationary (calibrates scale)
LAUNCH_SPEED_MPS = 2.00  # Above this = launch triggered

pts = deque(maxlen=64)
history = deque(maxlen=FRAME_STRIDE + 1)
radii = deque(maxlen=15)

meters_per_pixel = 0.002  # Auto-updates if ball starts still; or set manually
state = "WAITING"  # Change to "ARMED" if the ball is already moving at frame 1
locked = False
launch_angle = 0.0
peak_speed_mps = 0.0
launch_samples = 0

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("ERROR: Could not open the selected video file.")
    exit()

frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        # Pause on the final frame when video ends so you can read the numbers,
        # press 'p' to replay or 'q' to quit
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

    # Resize proportionally so vertical or horizontal iPhone video is not stretched
    h, w = frame.shape[:2]
    scale = 720.0 / max(h, w)
    frame = cv2.resize(frame, (int(w * scale), int(h * scale)))

    blurred = cv2.GaussianBlur(frame, (11, 11), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(
        mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    center = None

    best_contour = None
    best_area = 0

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
            center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
            cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 255), 2)
            cv2.circle(frame, center, 5, (0, 0, 255), -1)

            history.append((frame_idx, center))

            if len(history) == history.maxlen:
                old_idx, old_center = history[0]
                dt = (frame_idx - old_idx) / TRUE_FPS

                if dt > 0:
                    dx = center[0] - old_center[0]
                    dy = old_center[1] - center[1]  # Inverted Y axis

                    speed_mps = (math.hypot(dx, dy) * meters_per_pixel) / dt
                    angle_deg = math.degrees(math.atan2(dy, dx))

                    # 1. Stationary -> calibrate pixel-to-meter scale & arm detector
                    if not locked and speed_mps < STILL_SPEED_MPS:
                        radii.append(radius)
                        meters_per_pixel = BALL_DIAMETER_M / (
                            2.0 * (sum(radii) / len(radii))
                        )
                        state = "ARMED"
                        launch_samples = 0

                    # 2. Sudden acceleration -> launch triggered
                    elif state == "ARMED" and speed_mps >= LAUNCH_SPEED_MPS:
                        state = "LAUNCHED"
                        launch_angle = angle_deg
                        peak_speed_mps = speed_mps
                        launch_samples = 1

                    # 3. Sample first 12 frames (~50ms at 240fps) then lock readout
                    elif state == "LAUNCHED":
                        launch_samples += 1
                        peak_speed_mps = max(peak_speed_mps, speed_mps)
                        if launch_samples == 6:
                            launch_angle = angle_deg
                        if launch_samples >= 12:
                            state = "LOCKED (Press 'r' to reset)"
                            locked = True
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
        radii.clear()
        history.clear()
        pts.clear()
    elif key == ord(" "):
        cv2.waitKey(0)

cap.release()
cv2.destroyAllWindows()