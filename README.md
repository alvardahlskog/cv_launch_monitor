# Tennis Ball Launch Monitor

A Python computer vision application that detects and tracks a tennis ball in either real-time using camera attatched to computer or 240 fps slow-motion video (such as iPhone Slo-Mo footage) to measure launch angle, peak launch speed, and estimated carry distance with aerodynamic drag.

## Features

- **Color & Shape Filtering:** Uses HSV color thresholding, area bounds, circularity filtering, and a maximum frame-to-frame jump threshold to isolate the tennis ball and ignore background false positives.
- **Automatic Scale Calibration:** Samples the ball's pixel radius while stationary to calculate a real-world meters-per-pixel ratio based on a standard 6.7 cm tennis ball diameter.
- **240 fps Physics Tracking:** Computes launch angle and peak velocity across multi-frame strides using true high-speed frame intervals rather than playback speed.
- **Aerodynamic Carry Estimation:** Runs a numerical Euler trajectory simulation accounting for gravity and quadratic air drag to estimate total carry distance.
- **Interactive Playback Controls:** Includes real-time trajectory trail visualization, metric locking upon launch, and keyboard controls for pausing, resetting, and replaying clips.

## Requirements

- Python 3.8 or higher
- OpenCV (`opencv-python`)
- NumPy (`numpy`)
- Tkinter (`tkinter`, included with standard Python installations on Windows and macOS)

## Installation

1. Clone the repository:
   ```bash
   git clone <your-repository-url>
   cd <repository-folder>
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install opencv-python numpy
   ```

## Usage

1. Run the detector script:
   ```bash
   python cv_detector.py
   ```
2. Select a `.MOV` or `.mp4` video file using the file dialog prompt.
3. For automatic scale calibration, ensure the ball is held stationary in the frame briefly before launch. If the ball is already in motion at the start of the clip, set `state = "ARMED"` and configure `meters_per_pixel` manually in the script.

### Keyboard Controls

| Key | Action |
| :--- | :--- |
| `Space` | Pause or resume video playback |
| `R` | Reset locked launch metrics and clear the trajectory trail |
| `P` | Replay the video from the beginning |
| `Q` | Quit the application |

## Configuration

Key parameters at the top of `cv_detector.py` can be adjusted for different filming environments:

- `GREEN_LOWER` / `GREEN_UPPER`: HSV color bounds for the tennis ball. Adjust saturation and value minimums if indoor lighting or shadows affect detection.
- `TRUE_FPS`: Set to `240.0` by default to override compressed metadata frame rates on iPhone slow-motion files.
- `FRAME_STRIDE`: Number of frames between position samples (default `4`) to smooth out sub-pixel contour jitter.
- `MAX_JUMP_PX`: Maximum allowed pixel displacement per frame to prevent false tracking jumps across background objects.
- `launch_height_m`: Initial release height in meters passed to `estimate_distance_m()` (default `1.0` m).

## Limitations

- **2D Camera Plane:** Speed and distance measurements assume the ball travels roughly parallel to the camera sensor. Movement directly toward or away from the lens introduces perspective foreshortening.
- **Spin (Magnus Effect):** The carry distance simulation models gravity and quadratic air drag ($C_d = 0.55$) but does not account for lift or downward force caused by heavy backspin or topspin.