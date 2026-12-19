# FaceWatch Installation & Auto-Start Guide

## 1. System Requirements

- **OS:** Windows 10/11 (64-bit) or Ubuntu/Debian Linux (64-bit)
- **Python:** 3.10–3.12 (recommended: 3.12)
- **RAM:** 4 GB minimum (8 GB recommended)
- **Optional (Docker):** Docker Engine + Docker Compose v2

> **Windows Note for InsightFace / dlib:** Installing `insightface==0.7.3` from PyPI compiles a Cython extension on Windows and requires [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (Desktop development with C++), or a prebuilt wheel / Docker.

---

## 2. Option A — Local Python Install (Windows)

```powershell
git clone <your-repo-url> FaceWatch
cd FaceWatch
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` to set `CAMERA_SOURCE`, `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID`, and `DASHBOARD_PASSWORD`.

### Verify & Enroll

```powershell
python -c "from config import settings; print(settings.camera_source)"
pytest
python enroll.py build
```

### Start Services Manually

```powershell
# Terminal 1: detector loop
.venv\Scripts\python.exe main.py

# Terminal 2: Streamlit dashboard (http://localhost:8501)
.venv\Scripts\python.exe -m streamlit run app.py --server.headless true
```

---

## 3. Option B — Local Python Install (Linux)

```bash
sudo apt-get update && sudo apt-get install -y python3-venv python3-pip build-essential libgl1 libglib2.0-0
git clone <your-repo-url> FaceWatch && cd FaceWatch
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`, run `pytest`, enroll people (`python enroll.py build`), and start `main.py` + `streamlit run app.py`.

---

## 4. Option C — Docker Compose (Recommended for Production)

```bash
cp .env.example .env
# Edit .env with your CAMERA_SOURCE, TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, DASHBOARD_PASSWORD
mkdir -p data known snapshots logs alert_queue
docker compose up -d --build
```

Both `facewatch-detector` and `facewatch-dashboard` (`http://localhost:8501`) have `restart: unless-stopped`, so Docker automatically restarts them after crashes or system reboots.

---

## 5. Auto-Start on Boot (Windows Task Scheduler)

Create two scheduled tasks that run at system startup (and restart on failure):

1. Open **Task Scheduler** (`taskschd.msc`) → **Create Task...**
2. **General:** Name `FaceWatch-Detector`, check **Run whether user is logged on or not** and **Run with highest privileges**.
3. **Triggers:** New → **At startup**.
4. **Actions:** New → Start a program:
   - Program/script: `C:\Path\To\FaceWatch\.venv\Scripts\python.exe`
   - Arguments: `main.py`
   - Start in: `C:\Path\To\FaceWatch`
5. **Settings:** Check **If the task fails, restart every: 1 minute**, **Attempt to restart up to: 999 times**, and uncheck **Stop the task if it runs longer than**.
6. Repeat for `FaceWatch-Dashboard` with Arguments:
   `-m streamlit run app.py --server.port 8501 --server.headless true`

Or create via PowerShell (Run as Administrator):

```powershell
$Dir = "C:\Path\To\FaceWatch"
$Py  = "$Dir\.venv\Scripts\python.exe"
schtasks /Create /TN "FaceWatch-Detector" /SC ONSTART /RU SYSTEM /F /TR "`"$Py`" `"$Dir\main.py`""
schtasks /Create /TN "FaceWatch-Dashboard" /SC ONSTART /RU SYSTEM /F /TR "`"$Py`" -m streamlit run `"$Dir\app.py`" --server.port 8501 --server.headless true"
```

---

## 6. Auto-Start on Boot (Linux systemd)

Create `/etc/systemd/system/facewatch-detector.service`:

```ini
[Unit]
Description=FaceWatch AI Camera Detector
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=facewatch
WorkingDirectory=/opt/FaceWatch
ExecStart=/opt/FaceWatch/.venv/bin/python /opt/FaceWatch/main.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Create `/etc/systemd/system/facewatch-dashboard.service`:

```ini
[Unit]
Description=FaceWatch Streamlit Dashboard
After=network-online.target facewatch-detector.service

[Service]
Type=simple
User=facewatch
WorkingDirectory=/opt/FaceWatch
ExecStart=/opt/FaceWatch/.venv/bin/python -m streamlit run /opt/FaceWatch/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

Enable and start both services:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now facewatch-detector facewatch-dashboard
sudo systemctl status facewatch-detector facewatch-dashboard
```
