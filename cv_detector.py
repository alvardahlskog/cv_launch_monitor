## This is a sample code for a computer vision detector using OpenCV.

from collections import deque
import cv2
import numpy as np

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

    # Update the points queue with the new center
    pts.appendleft(center)

    # Loop over the set of tracked points to draw the trajectory trail
    for i in range(1, len(pts)):
        if pts[i - 1] is None or pts[i] is None:
            continue

        # Compute dynamic thickness so the trail tapers off
        thickness = int(np.sqrt(MAX_TRAIL_LENGTH / float(i + 1)) * 2.5)
        cv2.line(frame, pts[i - 1], pts[i], (0, 0, 255), thickness)

    # Display the output frame
    cv2.imshow("Tennis Ball Tracker", frame)

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()