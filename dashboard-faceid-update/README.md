# Safe Driving System (existing Shiny app)

This project keeps its Python camera pipeline and its existing R Shiny interface. Start the app from this folder, which contains `config/` and `dms/`.

## What was added

- Look-away direction from the existing MediaPipe head-pose output: left, right, up, and down. The direction appears in the camera frame immediately; the CSV/Shiny warning is raised after `look_away_s` seconds.
- Camera overlays: green face outline and landmark dots, a readable state banner, and confidence-labeled boxes for supported objects.
- Optional pretrained YOLO detection for cell phones and a small set of COCO food classes, plus COCO pose wrists. A phone near the face is flagged after its duration; a possible eating flag requires food near the face and a wrist near the face for the configured duration.
- CSV fields `look_direction`, `phone_detected`, and `eating_detected`. Existing fields and session CSV behavior remain available.

## Setup

1. Install Python 3.11 or newer and R. Keep the supplied `data/models/face_landmarker.task` file in place.
2. From this project folder, create a Python environment and install the base computer-vision packages:

   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

3. Install the local FastAPI backend in the same Python environment:

   ```powershell
   python -m pip install -r requirements-backend.txt
   ```

4. For phone/food detection and the eating heuristic, also run `python -m pip install -r requirements-objects.txt`. Ultralytics/PyTorch can be a large install. On the first run it may download `yolov8n.pt` and `yolov8n-pose.pt`; alternatively place them at the paths in `config/settings.toml`.
5. For Face ID enrollment/login, run `python -m pip install -r requirements-faceid.txt` in the same Python environment as Shiny. The first use downloads the InsightFace `buffalo_l` model package.
6. In R, install the GUI and HTTP-client packages once:

   ```r
   install.packages(c("shiny", "bslib", "DT", "RcppTOML", "processx", "httr2"))
   ```

7. In the R console, set the working directory to this project folder, then launch:

   ```r
   shiny::runApp("dms")
   ```

The Shiny app searches for `.venv` automatically. If Python is installed elsewhere, set `DMS_PYTHON` to its executable before starting Shiny. You can also run the Python camera pipeline directly from the project folder with `python -m dms`; use `--source 1` for another camera or `--source path/to/video.mp4` for a video.

Shiny starts the backend on `127.0.0.1:8765` when it launches and stops the process it started when Shiny closes. Backend startup details are written to `data/logs/backend.out`. Do not expose this development backend to a public network.

## How the new pieces fit in

`dms/app.py` already reads each camera image, sends it to `FaceTracker`, and updates `EyeMonitor`. The new `dms/safety.py` reuses yaw and pitch for head direction, draws preview annotations, and optionally detects objects and wrists. `dms/backend.py` serves local FastAPI routes for accounts, sign-in, Face ID, and user-scoped analytics. Both the API and the Python monitoring process use `dms/storage.py` to write sessions and behavior rows into `data/dms.sqlite3`; CSV logs remain as a backup/export. Shiny sends account and dashboard requests to FastAPI over HTTP. `dms/eyes.py` remains unchanged, including its eye threshold and decision logic.

Existing CSV files are retained but are not automatically imported into the new database. The dashboard starts collecting per-account analytics from sessions started after this version is launched.

## Account and Face ID flow

1. Start the Shiny app and create a username and password (username 3–64 characters, password at least 8 characters; confirm the password in the second box).
   If signup says the username already exists, use **Log in** with that username. The API returns a clear duplicate-account message and reports database errors separately.
2. After signing in, stop monitoring and choose **Enroll / update Face ID**. Keep one face centered in the camera during enrollment.
3. Log out and use **Face ID login**, or sign in with the username and password.
4. Start and stop a session. Choose **Open analysis dashboard** in the left sidebar. The dashboard is a separate page: select any saved session to review its duration, warning time, look-away time, phone flags, possible eating flags, drowsy time, warning chart, and recorded event rows. Use **Refresh sessions** if a session you just stopped has not appeared yet.

### Face ID setup on Windows

Face ID is optional. Install it into the same project Python environment used by Shiny, from the project folder:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-faceid.txt
```

Restart Shiny after installation. Keep the camera available and stop monitoring before choosing **Enroll / update Face ID**. The first enrollment may download the InsightFace `buffalo_l` model package. This project uses the InsightFace 0.7 API; Python 3.11 or 3.12 is recommended for this optional Windows dependency. If installation fails, password sign-in and all monitoring/dashboard features remain usable.

The enrollment error now gives this install command when the optional packages are missing. The duplicate error prefix has also been removed.

FastAPI is the application backend and uses SQLite at `data/dms.sqlite3` for local persistence. This package does not synchronize data between computers. New sessions go to SQLite and the existing CSV files. Existing CSV history is not imported automatically.

## Limits to keep in mind

- Head pose is a proxy for looking direction. Eye gaze can move while the head stays forward, and camera placement or a driver's natural posture may require adjusting `yaw_limit_deg`, `pitch_up_deg`, and `pitch_down_deg` in `config/settings.toml`.
- The default YOLO weights are trained on general COCO objects. They can detect a `cell phone` and a limited food list (apple, banana, orange, sandwich, hot dog, pizza, donut, cake), but do not cover every phone, drink, or food item.
- A phone near the face is **not proof of phone use**. The eating signal is a rough rule: a supported food object and a detected wrist both near the face for a short interval. It can miss eating and can flag unrelated movement; it is not validated behavior recognition.
- Face ID uses optional InsightFace/ArcFace embeddings stored in the local SQLite database. Install it with `python -m pip install -r requirements-faceid.txt`; its pretrained model downloads on first use. Face login needs a working camera and is optional; password login remains available. Face embeddings are sensitive biometric data, so protect the project folder and database file. This prototype does not encrypt face vectors, detect presentation attacks, or provide account recovery; do not rely on Face ID as high-security authentication.
- If the optional detector is unavailable, startup continues and the terminal log reports that object detection is disabled. Look-away and drowsiness remain available.
- The live frame shows whether the phone/food and wrist models loaded. Install the object requirements and allow the first-run model downloads before expecting those detections.
- Create a user account, sign in, enroll Face ID while monitoring is stopped, then try Face ID login. Run a short session and check that the dashboard only shows that account's events.
- Treat this as an educational prototype. Verify alerts with the target camera, lighting, and recorded examples before demonstrating; it is not a vehicle safety device.

## Quick checks

- Start the Shiny screen and confirm the preview shows green face marks and a status label.
- Turn your head left/right/up/down and confirm the label changes; hold the pose for the configured interval and check the warning and CSV row.
- If the optional weights are installed, test visible phone and food examples at different positions. Check the CSV values and note false detections/misses.
- Compare the existing eye closure behavior before and after. The eye monitor source and its thresholds were not modified.
