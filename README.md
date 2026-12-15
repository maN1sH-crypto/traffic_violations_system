# Traffic Violation Detection Dashboard

A Python desktop prototype that analyzes traffic images and video to identify selected vehicle violations. It displays annotated frames in a Tkinter dashboard, saves an image for each detected violation, and records violation details to CSV and (when configured) MySQL.

> This is a computer-vision prototype. Detection depends on camera angle, image quality, model accuracy, and manually configured image coordinates. Treat its results as review candidates, not automated legal findings.

## Features

- Process a live webcam, a video file, or a still image.
- Detect and track vehicles with YOLO; identify red or green traffic lights using HSV color thresholds.
- Flag red-light movement beyond a configured stop line, movement through a configured zebra-crossing zone while the light is red, and a heuristic wrong-way movement pattern.
- Estimate vehicle speed in streaming mode using Ultralytics' `SpeedEstimator`.
- Attempt license-plate detection and OCR for flagged vehicles.
- Annotate the preview, show per-category counts, save proof snapshots in `violation_proofs/`, and append records to `traffic_violations.csv` and MySQL.

## Technology

| Area | Technology |
| --- | --- |
| Language and interface | Python, Tkinter |
| Image/video processing | OpenCV, Pillow |
| Object detection and tracking | Ultralytics YOLO (`yolov8n.pt`) |
| Plate detection | Ultralytics YOLO (`license_plate_detector.pt`) |
| Plate text recognition | EasyOCR |
| Numerical/image operations | NumPy |
| Local persistence | CSV files and JPEG proof images |
| Optional database | MySQL via `mysql-connector-python` |

The repository also contains `yolo26n.pt`; the current source initializes `yolov8n.pt` for vehicle/light detection and does not reference `yolo26n.pt`.

## Repository layout

```text
main_ui.py                  Tkinter dashboard and camera/video/image input
detection_modules.py        Detection, tracking, violation rules, OCR, proof capture
config.py                   Zone coordinates, in-memory metrics, CSV/MySQL logging
database.txt                MySQL schema setup script
yolov8n.pt                  Vehicle and traffic-light model weights
license_plate_detector.pt   License-plate model weights
yolo26n.pt                  Additional model file (not currently used by source)
traffic_violations.csv      Local violation log (created/updated at runtime)
violation_proofs/           Saved violation snapshots
```

## Requirements

- Python 3.9 or later
- A webcam for live mode (optional; video and image modes can be used instead)
- MySQL server only if database logging is needed
- The model weight files included in this repository

Install the Python packages:

```bash
python -m pip install opencv-python pillow numpy ultralytics easyocr mysql-connector-python
```

EasyOCR may download model data on first use. The application initializes OCR and both YOLO models at startup.

## Run

From the repository directory:

```bash
python main_ui.py
```

Use the dashboard buttons to open a webcam, upload a video, or process an image. Stop the current feed to release the camera and reset the in-memory counters. Video and webcam modes perform tracking and speed estimation; a still image is processed without persistent tracking.

## MySQL setup (optional)

Run the SQL in `database.txt` against your MySQL server to create the database and `violations` table. Configure the connection with environment variables before starting the app:

```powershell
$env:TRAFFIC_DB_HOST = "localhost"
$env:TRAFFIC_DB_USER = "root"
$env:TRAFFIC_DB_PASSWORD = "your-local-password"
$env:TRAFFIC_DB_NAME = "traffic_system"
python main_ui.py
```

The password defaults to an empty value, and the other defaults are `localhost`, `root`, and `traffic_system`. Keep real credentials out of source control.

If MySQL is unavailable or its settings are incorrect, CSV logging and proof-image saving still run; the connection error is printed in the console.

## Configuration and behavior

`config.py` defines the stop-line and crossing-zone positions as pixel Y coordinates (`STOP_LINE_Y`, `ZEBRA_TOP_Y`, and `ZEBRA_BOTTOM_Y`). Adjust these values for the framing and resolution of the camera/video being used. The wrong-lane rule is a directional heuristic based on tracked vertical movement and the right half of the frame, so it is scene-specific and should be calibrated before use.

Violation counts and vehicle tracking state are kept in memory and reset when a feed is stopped or ends. The CSV and MySQL records are persistent. Proof images are written to `violation_proofs/` with filenames based on tracked vehicle ID and violation type; repeated events with the same filename may replace an earlier image.

## Current limitations

- Stop-line and zebra-crossing geometry are fixed horizontal bands, not learned from the scene.
- Traffic-light state uses color thresholds on the first detected traffic light and can be affected by lighting, reflections, occlusion, and small detections.
- The wrong-lane detector is a simple frame-motion heuristic, not lane geometry or map-aware direction analysis.
- Plate recognition can return `UNKNOWN` or an incorrect result; image quality and plate visibility matter.
- Vehicle IDs and violation counts are session-level tracking results, not persistent identities.
- The database connection settings are currently hard-coded in `config.py`; configure them for your environment and avoid committing credentials.

## License

No license file is currently included. Add a license before redistributing this project or its model weights.
