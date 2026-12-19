# FaceWatch Backup and Restore Guide

Keep regular backups of your SQLite database (`facewatch.db`), face embeddings (`encodings.pkl`), and configuration (`.env`).

---

## 1. What to Back Up

| Item | Default Path | Purpose |
|---|---|---|
| SQLite database | `facewatch.db` (or `data/facewatch.db` in Docker) | Visitor log, attendance records, unknown sighting counts |
| Face embeddings | `encodings.pkl` | Enrolled people vectors (no raw photos required) |
| Configuration | `.env` | Camera URL, thresholds, Telegram & dashboard credentials |
| Snapshots (optional) | `snapshots/` | Saved alert images |

---

## 2. Creating a Safe Backup

### Online SQLite Backup (Safe While Running)

Never copy `facewatch.db` directly with `cp` while `main.py` is writing; use SQLite's online `.backup` API:

**Linux / macOS:**
```bash
BACKUP_DIR="backups/$(date +%Y-%m-%d)"
mkdir -p "$BACKUP_DIR"
python -c "import sqlite3; src=sqlite3.connect('facewatch.db'); dst=sqlite3.connect('$BACKUP_DIR/facewatch.db'); src.backup(dst); dst.close(); src.close()"
cp encodings.pkl "$BACKUP_DIR/"
cp .env "$BACKUP_DIR/.env.backup"
```

**Windows (PowerShell):**
```powershell
$BackupDir = "backups\$(Get-Date -Format yyyy-MM-dd)"
New-Item -ItemType Directory -Force -Path $BackupDir | Out-Null
.\.venv\Scripts\python.exe -c "import sqlite3; src=sqlite3.connect('facewatch.db'); dst=sqlite3.connect('$BackupDir\facewatch.db'); src.backup(dst); dst.close(); src.close()"
Copy-Item encodings.pkl "$BackupDir\encodings.pkl"
Copy-Item .env "$BackupDir\.env.backup"
```

Store backups off-machine (encrypted USB drive or private cloud storage) because `.env` contains secrets.

---

## 3. Restoring from a Backup

1. **Stop FaceWatch** (`Ctrl+C`, `systemctl stop facewatch-detector facewatch-dashboard`, or `docker compose down`).
2. **Restore files:**
   ```bash
   cp backups/YYYY-MM-DD/facewatch.db ./facewatch.db
   cp backups/YYYY-MM-DD/encodings.pkl ./encodings.pkl
   cp backups/YYYY-MM-DD/.env.backup ./.env
   ```
3. **Verify integrity before restarting:**
   ```bash
   python -c "import sqlite3; c=sqlite3.connect('facewatch.db'); print(c.execute('PRAGMA integrity_check;').fetchone())"
   python enroll.py list
   ```
4. **Restart FaceWatch** (`main.py` + `streamlit run app.py`, `systemctl start ...`, or `docker compose up -d`).
