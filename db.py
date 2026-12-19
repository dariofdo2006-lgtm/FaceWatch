"""SQLite persistence for visitors, daily attendance, and unknown faces."""

from __future__ import annotations

from contextlib import contextmanager
import csv
from datetime import date, datetime, timedelta
import hashlib
import io
import logging
from pathlib import Path
import sqlite3
from typing import Any, Iterator

import numpy as np

from config import settings

logger = logging.getLogger("facewatch.db")

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS visitors (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        ts TEXT NOT NULL,
        image_path TEXT NOT NULL,
        is_known INTEGER NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS attendance (
        name TEXT NOT NULL,
        date TEXT NOT NULL,
        first_seen TEXT NOT NULL,
        last_seen TEXT NOT NULL,
        PRIMARY KEY (name, date)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS unknown_faces (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        embedding_key TEXT NOT NULL,
        ts TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_visitors_ts ON visitors(ts)",
    "CREATE INDEX IF NOT EXISTS idx_visitors_name ON visitors(name)",
    "CREATE INDEX IF NOT EXISTS idx_attendance_name ON attendance(name)",
    "CREATE INDEX IF NOT EXISTS idx_unknown_faces_ts ON unknown_faces(ts)",
    (
        "CREATE INDEX IF NOT EXISTS idx_unknown_faces_key "
        "ON unknown_faces(embedding_key)"
    ),
)


def _normalize_ts(ts: datetime | str) -> datetime:
    if isinstance(ts, datetime):
        return ts
    if isinstance(ts, str) and ts.strip():
        return datetime.fromisoformat(ts.strip())
    raise ValueError(f"Invalid timestamp: {ts!r}")


def _normalize_date_str(value: date | datetime | str) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str) and value.strip():
        return date.fromisoformat(value.strip()).isoformat()
    raise ValueError(f"Invalid date: {value!r}")


def make_embedding_key(embedding: np.ndarray, *, precision: int = 1) -> str:
    """Derive a coarse, stable hash key for grouping repeated unknown faces."""
    arr = np.asarray(embedding, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("embedding cannot be empty.")
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    quantized = np.round(arr, decimals=precision).astype(np.float32)
    return hashlib.sha256(quantized.tobytes()).hexdigest()[:16]


def init_db(
    db_path: str | Path | None = None,
    *,
    conn: sqlite3.Connection | None = None,
) -> sqlite3.Connection:
    """Create FaceWatch tables and indexes if they do not already exist."""
    if conn is not None:
        for stmt in _SCHEMA_STATEMENTS:
            conn.execute(stmt)
        conn.commit()
        return conn

    target = str(settings.db_path if db_path is None else db_path)
    if target != ":memory:":
        Path(target).parent.mkdir(parents=True, exist_ok=True)
    new_conn = sqlite3.connect(target, check_same_thread=False)
    new_conn.row_factory = sqlite3.Row
    for stmt in _SCHEMA_STATEMENTS:
        new_conn.execute(stmt)
    new_conn.commit()
    return new_conn


@contextmanager
def _get_connection(
    *,
    conn: sqlite3.Connection | None = None,
    db_path: str | Path | None = None,
) -> Iterator[sqlite3.Connection]:
    if conn is not None:
        init_db(conn=conn)
        yield conn
        return

    new_conn = init_db(db_path=db_path)
    try:
        yield new_conn
    finally:
        new_conn.close()


def log_visit(
    name: str,
    ts: datetime | str,
    image_path: str | Path,
    is_known: bool,
    *,
    conn: sqlite3.Connection | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert a visitor detection event and return its row ID."""
    clean_name = name.strip() or "Unknown"
    ts_iso = _normalize_ts(ts).isoformat()
    img_str = str(image_path)
    known_flag = 1 if is_known else 0

    with _get_connection(conn=conn, db_path=db_path) as active_conn:
        cursor = active_conn.execute(
            "INSERT INTO visitors (name, ts, image_path, is_known) "
            "VALUES (?, ?, ?, ?)",
            (clean_name, ts_iso, img_str, known_flag),
        )
        active_conn.commit()
        row_id = int(cursor.lastrowid or 0)
    return row_id


def mark_attendance(
    name: str,
    ts: datetime | str,
    *,
    conn: sqlite3.Connection | None = None,
    db_path: str | Path | None = None,
) -> bool:
    """Mark daily attendance once per person per day, updating last_seen.

    Returns:
        True if a new attendance row was created for `(name, date)`, False if
        an entry already existed today (whose `last_seen` is updated).
    """
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Attendance name cannot be empty.")

    dt = _normalize_ts(ts)
    date_str = dt.date().isoformat()
    ts_iso = dt.isoformat()

    with _get_connection(conn=conn, db_path=db_path) as active_conn:
        row = active_conn.execute(
            "SELECT first_seen, last_seen FROM attendance "
            "WHERE name = ? AND date = ?",
            (clean_name, date_str),
        ).fetchone()

        if row is None:
            active_conn.execute(
                "INSERT INTO attendance (name, date, first_seen, last_seen) "
                "VALUES (?, ?, ?, ?)",
                (clean_name, date_str, ts_iso, ts_iso),
            )
            active_conn.commit()
            return True

        existing_first = str(row[0])
        existing_last = str(row[1])
        new_first = min(existing_first, ts_iso)
        new_last = max(existing_last, ts_iso)
        active_conn.execute(
            "UPDATE attendance SET first_seen = ?, last_seen = ? "
            "WHERE name = ? AND date = ?",
            (new_first, new_last, clean_name, date_str),
        )
        active_conn.commit()
        return False


def record_unknown_face(
    embedding_key: str,
    ts: datetime | str,
    *,
    conn: sqlite3.Connection | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Insert an unknown-face sighting keyed by `embedding_key`."""
    clean_key = embedding_key.strip()
    if not clean_key:
        raise ValueError("embedding_key cannot be empty.")
    ts_iso = _normalize_ts(ts).isoformat()

    with _get_connection(conn=conn, db_path=db_path) as active_conn:
        cursor = active_conn.execute(
            "INSERT INTO unknown_faces (embedding_key, ts) VALUES (?, ?)",
            (clean_key, ts_iso),
        )
        active_conn.commit()
        return int(cursor.lastrowid or 0)


def unknown_seen_count(
    embedding_key: str,
    days: int = 7,
    *,
    reference_ts: datetime | None = None,
    conn: sqlite3.Connection | None = None,
    db_path: str | Path | None = None,
) -> int:
    """Count sightings for `embedding_key` over the trailing `days` days."""
    if days < 1:
        raise ValueError(f"days must be >= 1, got {days}.")
    clean_key = embedding_key.strip()
    if not clean_key:
        return 0

    ref = datetime.now() if reference_ts is None else reference_ts
    cutoff_iso = (ref - timedelta(days=days)).isoformat()

    with _get_connection(conn=conn, db_path=db_path) as active_conn:
        row = active_conn.execute(
            "SELECT COUNT(*) FROM unknown_faces "
            "WHERE embedding_key = ? AND ts >= ? "
            "GROUP BY embedding_key",
            (clean_key, cutoff_iso),
        ).fetchone()
        return int(row[0]) if row is not None else 0


def export_attendance_csv(
    start_date: date | datetime | str,
    end_date: date | datetime | str,
    output_path: str | Path | None = None,
    *,
    conn: sqlite3.Connection | None = None,
    db_path: str | Path | None = None,
) -> str:
    """Export attendance rows between `start_date` and `end_date` as CSV."""
    start_str = _normalize_date_str(start_date)
    end_str = _normalize_date_str(end_date)
    if start_str > end_str:
        raise ValueError(
            f"start_date ({start_str}) must be <= end_date ({end_str})."
        )

    with _get_connection(conn=conn, db_path=db_path) as active_conn:
        rows = active_conn.execute(
            "SELECT name, date, first_seen, last_seen FROM attendance "
            "WHERE date >= ? AND date <= ? ORDER BY date ASC, name ASC",
            (start_str, end_str),
        ).fetchall()

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["name", "date", "first_seen", "last_seen"])
    for row in rows:
        writer.writerow([row[0], row[1], row[2], row[3]])

    csv_text = buffer.getvalue()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(csv_text, encoding="utf-8")
    return csv_text


def get_visitors(
    *,
    target_date: date | datetime | str | None = None,
    limit: int = 200,
    conn: sqlite3.Connection | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Query recent visitor log entries, optionally filtered by date."""
    with _get_connection(conn=conn, db_path=db_path) as active_conn:
        if target_date is not None:
            day_prefix = f"{_normalize_date_str(target_date)}%"
            rows = active_conn.execute(
                "SELECT id, name, ts, image_path, is_known FROM visitors "
                "WHERE ts LIKE ? ORDER BY ts DESC, id DESC LIMIT ?",
                (day_prefix, limit),
            ).fetchall()
        else:
            rows = active_conn.execute(
                "SELECT id, name, ts, image_path, is_known FROM visitors "
                "ORDER BY ts DESC, id DESC LIMIT ?",
                (limit,),
            ).fetchall()

    return [
        {
            "id": int(r[0]),
            "name": str(r[1]),
            "ts": str(r[2]),
            "image_path": str(r[3]),
            "is_known": bool(r[4]),
        }
        for r in rows
    ]


def get_attendance(
    *,
    start_date: date | datetime | str | None = None,
    end_date: date | datetime | str | None = None,
    conn: sqlite3.Connection | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Query attendance rows optionally bounded by `start_date`/`end_date`."""
    clauses: list[str] = []
    params: list[Any] = []
    if start_date is not None:
        clauses.append("date >= ?")
        params.append(_normalize_date_str(start_date))
    if end_date is not None:
        clauses.append("date <= ?")
        params.append(_normalize_date_str(end_date))

    where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
    query = (
        "SELECT name, date, first_seen, last_seen FROM attendance "
        f"{where}ORDER BY date DESC, name ASC"
    )
    with _get_connection(conn=conn, db_path=db_path) as active_conn:
        rows = active_conn.execute(query, tuple(params)).fetchall()

    return [
        {
            "name": str(r[0]),
            "date": str(r[1]),
            "first_seen": str(r[2]),
            "last_seen": str(r[3]),
        }
        for r in rows
    ]
