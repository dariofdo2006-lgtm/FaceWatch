# FaceWatch Camera Setup Guide

FaceWatch reads `CAMERA_SOURCE` from `.env` with zero code edits.

---

## 1. Local USB Webcam

Set the numeric device index in `.env`:

```env
CAMERA_SOURCE=0
```

Use `1`, `2`, etc. if multiple cameras are attached.

---

## 2. Finding Your CCTV / IP Camera RTSP Link

Most IP cameras expose an RTSP stream on port `554`. Common URL formats:

| Brand | Example RTSP URL |
|---|---|
| Hikvision | `rtsp://USER:PASS@192.168.1.64:554/Streaming/Channels/101` |
| Dahua / Amcrest | `rtsp://USER:PASS@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0` |
| Reolink | `rtsp://USER:PASS@192.168.1.50:554/h264Preview_01_main` |
| TP-Link Tapo | `rtsp://USER:PASS@192.168.1.70:554/stream1` |
| Generic ONVIF | `rtsp://USER:PASS@192.168.1.80:554/stream1` |

Tips:
- Enable RTSP and create a dedicated camera account in your camera/NVR web UI.
- Prefer the sub-stream (`subtype=1` or `stream2`, e.g. 640x480 or 1280x720) for faster CPU FPS.
- Verify the URL in VLC (**Media → Open Network Stream**) or with FaceWatch's **Setup → Test Camera Connection** button in the dashboard.

---

## 3. Phone as an IP Camera

1. Install **IP Webcam** (Android) or **DroidCam** on your phone connected to the same Wi-Fi network.
2. Start the server in the app and copy the HTTP MJPEG/video URL, e.g.:
   ```env
   CAMERA_SOURCE=http://192.168.1.45:8080/video
   ```

---

## 4. Cloud-Only Cameras via `go2rtc` (Ring, Eufy, Wyze, Tapo, etc.)

Cloud-only cameras do not provide direct RTSP URLs. Use [go2rtc](https://github.com/AlexxIT/go2rtc) to bridge them into a local RTSP stream:

1. Download or run `go2rtc` on the same PC/server.
2. Create `go2rtc.yaml` next to the binary:
   ```yaml
   streams:
     front_door:
       - "ring://..." # or eufy / homekit / tapo / rtsp source supported by go2rtc
   ```
3. Start `go2rtc` (`./go2rtc`) — it exposes every stream locally on port `8554`.
4. Point FaceWatch `.env` to the local `go2rtc` RTSP endpoint:
   ```env
   CAMERA_SOURCE=rtsp://127.0.0.1:8554/front_door
   ```

---

## 5. Testing Connectivity

- **Dashboard UI:** Open `http://localhost:8501` → **Setup** → **Test Camera Connection**.
- **CLI preview:** `python frame_source.py` (press `q` to quit).
