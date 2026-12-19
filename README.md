# FaceWatch

A local, software-only AI layer for any CCTV, IP camera, webcam, or video stream. FaceWatch detects people (YOLOv8n) and faces (MediaPipe), checks anti-spoofing liveness (Silent-Face-Anti-Spoofing), recognizes enrolled individuals (InsightFace / `face_recognition`), logs visitors and daily attendance to SQLite, sends Telegram photo alerts, and provides a password-protected Streamlit dashboard.

## Project Structure

```text
FaceWatch/
  config.py          # .env configuration loader and rotating-file logging
  frame_source.py    # Webcam, IP, video file, and RTSP reader with reconnect
  detector.py        # YOLOv8n person detection + MediaPipe face detection
  recognizer.py      # Face embeddings, cosine matching, and 5-frame smoothing
  liveness.py        # Silent-Face-Anti-Spoofing liveness check
  alerts.py          # Telegram sendPhoto alerts with cooldown and offline queue
  db.py              # SQLite visitors, daily attendance, and CSV export
  pipeline.py        # End-to-end process_frame() orchestration
  main.py            # Continuous camera loop with graceful Ctrl+C shutdown
  enroll.py          # CLI for directory/webcam enrollment and deletion
  app.py             # Streamlit dashboard (Setup, Live view, Logs, Attendance, People)
  evaluate.py        # Accuracy/FAR/FRR evaluation and pipeline FPS load test
  tests/             # Pytest unit and integration test suite
  docs/              # Install, camera setup, backup/restore, privacy templates
  known/             # Input photos for batch enrollment: known/<PersonName>/*.jpg
  snapshots/         # Saved detection snapshots
  Dockerfile
  docker-compose.yml
  .env.example
  requirements.txt
```

## Quick Start (< 30 Minutes)

### 1. Install Dependencies

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

**Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

### 2. Configure `.env`

Edit `.env` and set at minimum:
- `CAMERA_SOURCE` (`0` for webcam, video path, `http://...`, or `rtsp://...`)
- `TELEGRAM_TOKEN` and `TELEGRAM_CHAT_ID`
- `DASHBOARD_PASSWORD`

### 3. Enroll Known People

Place photos under `known/<PersonName>/*.jpg` (one face per image) and run:
```bash
python enroll.py build
# Or capture 5 photos directly from webcam:
python enroll.py add "Alice"
```

### 4. Run FaceWatch

```bash
# Terminal 1: Camera detector & alerting loop
python main.py

# Terminal 2: Streamlit dashboard (http://localhost:8501)
streamlit run app.py
```

Open `http://localhost:8501`, sign in, and use the **Setup → Test Camera Connection** button on first run to verify your stream.

### 5. Docker Deployment (Optional)

```bash
mkdir -p data known snapshots logs alert_queue
docker compose up -d --build
```

## Verification & Evaluation

```bash
python -c "from config import settings; print(settings.log_level)"
pytest -v
python evaluate.py eval path/to/labelled_test_dir --out-csv eval_results.csv
python evaluate.py benchmark --frames 30
```

## Documentation

- [Installation & Auto-Start Guide (Windows Task Scheduler, Linux systemd, Docker)](docs/INSTALL.md)
- [Camera Setup Guide (RTSP URLs, Phone IP Camera, go2rtc for Cloud Cameras)](docs/CAMERA_SETUP.md)
- [Backup and Restore Guide](docs/BACKUP_RESTORE.md)
- [Privacy & Consent Notice Template](docs/PRIVACY_CONSENT.md)
