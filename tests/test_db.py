"""Unit tests for SQLite persistence and attendance tracking in db.py."""

from __future__ import annotations

import csv
from datetime import date, datetime, timedelta
import io
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from config import Settings
import db


@pytest.fixture()
def mem_conn() -> sqlite3.Connection:
    conn = db.init_db(":memory:")
    yield conn
    conn.close()


def test_init_db_creates_tables_and_indexes(
    mem_conn: sqlite3.Connection,
) -> None:
    tables = {
        row[0]
        for row in mem_conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    assert {"visitors", "attendance", "unknown_faces"}.issubset(tables)

    indexes = {
        row[0]
        for row in mem_conn.execute(
            "SELECT name FROM sqlite_master WHERE type='index'"
        ).fetchall()
    }
    assert {
        "idx_visitors_ts",
        "idx_visitors_name",
        "idx_attendance_name",
        "idx_unknown_faces_ts",
        "idx_unknown_faces_key",
    }.issubset(indexes)


def test_log_visit_and_parameterized_queries(
    mem_conn: sqlite3.Connection,
) -> None:
    ts = datetime(2026, 12, 12, 9, 0, 0)
    tricky_name = "Alice'); DROP TABLE visitors;--"
    row_id_1 = db.log_visit(
        tricky_name, ts, "snapshots/a.jpg", True, conn=mem_conn
    )
    row_id_2 = db.log_visit(
        "Unknown",
        ts + timedelta(minutes=5),
        "snapshots/u.jpg",
        False,
        conn=mem_conn,
    )

    assert row_id_1 == 1
    assert row_id_2 == 2

    rows = db.get_visitors(conn=mem_conn)
    assert len(rows) == 2
    assert rows[0]["name"] == "Unknown"
    assert rows[0]["is_known"] is False
    assert rows[1]["name"] == tricky_name
    assert rows[1]["is_known"] is True


def test_mark_attendance_once_per_day_and_updates_last_seen(
    mem_conn: sqlite3.Connection,
) -> None:
    day1_morning = datetime(2026, 12, 12, 8, 45, 0)
    day1_noon = datetime(2026, 12, 12, 12, 15, 0)
    day1_evening = datetime(2026, 12, 12, 17, 30, 0)
    day2_morning = datetime(2026, 12, 13, 9, 0, 0)

    assert db.mark_attendance("Alice", day1_morning, conn=mem_conn) is True
    assert db.mark_attendance("Alice", day1_noon, conn=mem_conn) is False
    assert db.mark_attendance("Alice", day1_evening, conn=mem_conn) is False
    assert db.mark_attendance("Bob", day1_noon, conn=mem_conn) is True
    assert db.mark_attendance("Alice", day2_morning, conn=mem_conn) is True

    rows = mem_conn.execute(
        "SELECT name, date, first_seen, last_seen FROM attendance "
        "WHERE name = 'Alice' ORDER BY date ASC"
    ).fetchall()
    assert len(rows) == 2
    assert tuple(rows[0]) == (
        "Alice",
        "2026-12-12",
        day1_morning.isoformat(),
        day1_evening.isoformat(),
    )
    assert tuple(rows[1]) == (
        "Alice",
        "2026-12-13",
        day2_morning.isoformat(),
        day2_morning.isoformat(),
    )


def test_unknown_seen_count_groups_by_embedding_key_and_window(
    mem_conn: sqlite3.Connection,
) -> None:
    key_a = db.make_embedding_key(
        np.array([0.8, 0.2, 0.0], dtype=np.float32)
    )
    key_b = db.make_embedding_key(
        np.array([0.0, 0.2, 0.8], dtype=np.float32)
    )
    now = datetime(2026, 12, 12, 15, 0, 0)

    # Older sighting outside 7-day window should not be counted.
    db.record_unknown_face(key_a, now - timedelta(days=10), conn=mem_conn)
    # 3 sightings for key_a within 7 days.
    db.record_unknown_face(key_a, now - timedelta(days=3), conn=mem_conn)
    db.record_unknown_face(key_a, now - timedelta(days=1), conn=mem_conn)
    db.record_unknown_face(key_a, now, conn=mem_conn)
    # 1 sighting for a different stranger key_b.
    db.record_unknown_face(key_b, now, conn=mem_conn)

    assert (
        db.unknown_seen_count(key_a, 7, reference_ts=now, conn=mem_conn) == 3
    )
    assert (
        db.unknown_seen_count(key_b, 7, reference_ts=now, conn=mem_conn) == 1
    )
    assert (
        db.unknown_seen_count(
            "nonexistent", 7, reference_ts=now, conn=mem_conn
        )
        == 0
    )


def test_export_attendance_csv_date_range_and_file_output(
    mem_conn: sqlite3.Connection, tmp_path: Path
) -> None:
    db.mark_attendance("Alice", datetime(2026, 12, 10, 9, 0, 0), conn=mem_conn)
    db.mark_attendance(
        "Alice", datetime(2026, 12, 11, 9, 15, 0), conn=mem_conn
    )
    db.mark_attendance("Bob", datetime(2026, 12, 11, 10, 0, 0), conn=mem_conn)
    db.mark_attendance("Bob", datetime(2026, 12, 12, 10, 5, 0), conn=mem_conn)

    out_csv = tmp_path / "exports" / "attendance.csv"
    csv_text = db.export_attendance_csv(
        date(2026, 12, 11),
        "2026-12-12",
        output_path=out_csv,
        conn=mem_conn,
    )

    assert out_csv.is_file()
    assert out_csv.read_text(encoding="utf-8") == csv_text

    parsed = list(csv.reader(io.StringIO(csv_text)))
    assert parsed[0] == ["name", "date", "first_seen", "last_seen"]
    assert len(parsed) == 4  # header + 3 rows in [Dec 11, Dec 12]
    assert parsed[1][0:2] == ["Alice", "2026-12-11"]
    assert parsed[2][0:2] == ["Bob", "2026-12-11"]
    assert parsed[3][0:2] == ["Bob", "2026-12-12"]


def test_file_backed_db_uses_settings_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_file = tmp_path / "data" / "facewatch.db"
    monkeypatch.setattr(db, "settings", Settings(db_path=str(db_file)))

    ts = datetime(2026, 12, 12, 18, 0, 0)
    assert db.mark_attendance("Charlie", ts) is True
    assert db.mark_attendance("Charlie", ts + timedelta(hours=1)) is False
    visit_id = db.log_visit("Charlie", ts, "snapshots/c.jpg", True)
    assert visit_id == 1
    assert db_file.is_file()

    today_visitors = db.get_visitors(target_date="2026-12-12")
    assert len(today_visitors) == 1
    assert today_visitors[0]["name"] == "Charlie"

    att = db.get_attendance(start_date="2026-12-12", end_date="2026-12-12")
    assert len(att) == 1
    assert att[0]["name"] == "Charlie"
