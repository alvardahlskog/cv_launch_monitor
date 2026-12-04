## This is a sample code for a computer vision detector using OpenCV.

from collections import deque
import cv2
import numpy as np
import math
import time

# Calibration & Launch Detection Constants
BALL_DIAMETER_M = 0.067  # Standard tennis ball (6.7 cm)
STILL_SPEED_MPS = 0.15  # Below this = holding still
LAUNCH_SPEED_MPS = 0.40  # Above this = launched

radii = deque(maxlen=10)
prev_center = None
prev_time = None
meters_per_pixel = 0.002  # Auto-updates when you hold the ball still

state = "WAITING"
locked = False
launch_angle = 0.0
peak_speed_mps = 0.0
launch_frames = 0

# 1. Define the HSV color range for a standard optic-yellow tennis ball
# Note: You may need to tweak these values depending on your lighting conditions
GREEN_LOWER = (29, 86, 6)
GREEN_UPPER = (64, 255, 255)

# 2. Initialize a deque to store the ball's past center coordinates for the trail
MAX_TRAIL_LENGTH = 32
pts = deque(maxlen=MAX_TRAIL_LENGTH)

# 3. Start video capture (use 0 for webcam, or replace with "tennis_video.mp4")
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize frame for faster processing (optional)
    frame = cv2.resize(frame, (800, 600))

    # Get the current timestamp for speed calculations
    now = time.time()

    # Blur the frame to reduce high-frequency noise, then convert to HSV color space
    blurred = cv2.GaussianBlur(frame, (11, 11), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # Create a binary mask for the tennis ball color, then clean up small specks
    mask = cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    # Find contours in the mask
    contours, _ = cv2.findContours(
        mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    center = None

    # Proceed only if at least one contour was found
    if len(contours) > 0:
        # Find the largest contour (assumed to be the tennis ball)
        largest_contour = max(contours, key=cv2.contourArea)

        # Compute the minimum enclosing circle and centroid
        ((x, y), radius) = cv2.minEnclosingCircle(largest_contour)
        M = cv2.moments(largest_contour)

        if M["m00"] > 0:
            center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))

            # Only draw if the detected object meets a minimum size threshold
            if radius > 10:
                # Draw the outer circle and center dot on the frame
                cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 255), 2)
                cv2.circle(frame, center, 5, (0, 0, 255), -1)

    # Calculate angle and speed if we have a previous center and time
    if center is not None and prev_center is not None and prev_time is not None:
        dt = now - prev_time
        if dt > 0:
            dx = center[0] - prev_center[0]
            dy = prev_center[1] - center[1]  # Inverted Y axis

            speed_mps = (math.hypot(dx, dy) * meters_per_pixel) / dt
            angle_deg = math.degrees(math.atan2(dy, dx))

            # 1. Hold still -> auto-calibrate scale & arm detector (only if not locked)
            if not locked and speed_mps < STILL_SPEED_MPS:
                radii.append(radius)
                meters_per_pixel = BALL_DIAMETER_M / (2.0 * (sum(radii) / len(radii)))
                state = "ARMED"
                launch_frames = 0

            # 2. Start moving -> trigger launch
            elif state == "ARMED" and speed_mps >= LAUNCH_SPEED_MPS:
                state = "LAUNCHED"
                launch_angle = angle_deg
                peak_speed_mps = speed_mps
                launch_frames = 1

            # 3. Capture peak speed & steady angle, then lock results
            elif state == "LAUNCHED":
                launch_frames += 1
                peak_speed_mps = max(peak_speed_mps, speed_mps)
                if launch_frames == 3:
                    launch_angle = angle_deg
                    state = "LOCKED (Press 'r' to reset)"
                    locked = True

            # 4. Reset when the ball leaves the screen
            else:
                prev_center = None
                prev_time = None
                state = "WAITING"

    prev_center = center
    prev_time = now

    # Update the points queue with the new center
    pts.appendleft(center)

    # Loop over the set of tracked points to draw the trajectory trail
    for i in range(1, len(pts)):
        if pts[i - 1] is None or pts[i] is None:
            continue

        # Compute dynamic thickness so the trail tapers off
        thickness = int(np.sqrt(MAX_TRAIL_LENGTH / float(i + 1)) * 2.5)
        cv2.line(frame, pts[i - 1], pts[i], (0, 0, 255), thickness)

    # Display the current state, speed, and angle on the frame
    cv2.putText(
    frame,
    f"Status: {state}",
    (20, 35),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.75,
    (0, 255, 0),
    2,
    )

    cv2.putText(
        frame,
        f"Angle: {launch_angle:.1f} deg",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
    )

    cv2.putText(
        frame,
        f"Speed: {peak_speed_mps:.2f} m/s",
        (20, 105),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
    )
    
    # Display the output frame
    cv2.imshow("Tennis Ball Tracker", frame)

    # Press 'q' to exit, or 'r' to reset the state
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("r"):
        locked = False
        state = "WAITING"
        launch_angle = 0.0
        peak_speed_mps = 0.0
        launch_frames = 0
        radii.clear()
        pts.clear()

cap.release()
cv2.destroyAllWindows()