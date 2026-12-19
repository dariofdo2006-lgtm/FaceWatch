"""Unit tests for Stage 5 recognition matching and temporal smoothing."""

from __future__ import annotations

import logging
import math
from pathlib import Path
import pickle
from typing import Any

import cv2
import numpy as np
import pytest

import recognizer


@pytest.fixture(autouse=True)
def _clear_recognizer_caches() -> None:
    recognizer.reset_embedder()
    recognizer.reset_encodings_cache()
    yield
    recognizer.reset_embedder()
    recognizer.reset_encodings_cache()


def _write_encodings(
    path: Path, people: dict[str, list[np.ndarray]]
) -> Path:
    payload: dict[str, Any] = {
        "version": 1,
        "backend": "insightface",
        "people": {},
    }
    for name, vecs in people.items():
        normed = [v / np.linalg.norm(v) for v in vecs]
        centroid = np.mean(normed, axis=0)
        centroid = (centroid / np.linalg.norm(centroid)).astype(np.float32)
        payload["people"][name] = {
            "embedding": centroid,
            "embeddings": [v.astype(np.float32) for v in normed],
            "count": len(normed),
        }
    with path.open("wb") as handle:
        pickle.dump(payload, handle)
    return path


def _unit_vec_at_cosine_distance(dist: float) -> np.ndarray:
    """Return a 2D unit vector at cosine distance `dist` from [1, 0]."""
    cos_sim = 1.0 - dist
    sin_val = math.sqrt(max(0.0, 1.0 - cos_sim * cos_sim))
    return np.array([cos_sim, sin_val], dtype=np.float32)


def test_match_exact_and_closest_person(tmp_path: Path) -> None:
    enc_path = _write_encodings(
        tmp_path / "encodings.pkl",
        {
            "Alice": [np.array([1.0, 0.0, 0.0], dtype=np.float32)],
            "Bob": [np.array([0.0, 1.0, 0.0], dtype=np.float32)],
        },
    )

    name, score = recognizer.match(
        np.array([2.0, 0.0, 0.0], dtype=np.float32),
        threshold=0.45,
        encodings_path=enc_path,
    )
    assert name == "Alice"
    assert score == pytest.approx(0.0, abs=1e-6)

    near_bob = np.array([0.1, 0.99, 0.0], dtype=np.float32)
    name2, score2 = recognizer.match(
        near_bob, threshold=0.45, encodings_path=enc_path
    )
    assert name2 == "Bob"
    assert 0.0 < score2 < 0.05


def test_match_returns_unknown_when_above_threshold(tmp_path: Path) -> None:
    enc_path = _write_encodings(
        tmp_path / "encodings.pkl",
        {"Alice": [np.array([1.0, 0.0], dtype=np.float32)]},
    )

    stranger = np.array([0.0, 1.0], dtype=np.float32)  # cosine distance = 1.0
    name, score = recognizer.match(
        stranger, threshold=0.45, encodings_path=enc_path
    )
    assert name == "Unknown"
    assert score == pytest.approx(1.0, abs=1e-6)


def test_match_threshold_boundary_edge_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from config import Settings

    enc_path = _write_encodings(
        tmp_path / "encodings.pkl",
        {"Alice": [np.array([1.0, 0.0], dtype=np.float32)]},
    )

    # Distance strictly below and slightly above config threshold (0.45).
    monkeypatch.setattr(recognizer, "settings", Settings(match_threshold=0.45))

    below_vec = _unit_vec_at_cosine_distance(0.449)
    name_in, score_in = recognizer.match(below_vec, encodings_path=enc_path)
    assert name_in == "Alice"
    assert score_in == pytest.approx(0.449, abs=1e-5)

    exact_vec = _unit_vec_at_cosine_distance(0.5)
    name_exact, score_exact = recognizer.match(
        exact_vec, threshold=0.5, encodings_path=enc_path
    )
    assert name_exact == "Alice"
    assert score_exact == pytest.approx(0.5, abs=1e-6)

    above_vec = _unit_vec_at_cosine_distance(0.451)
    name_out, score_out = recognizer.match(above_vec, encodings_path=enc_path)
    assert name_out == "Unknown"
    assert score_out == pytest.approx(0.451, abs=1e-5)


def test_match_missing_empty_and_mismatched_encodings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    missing_path = tmp_path / "missing.pkl"
    assert recognizer.match(
        np.array([1.0, 0.0], dtype=np.float32), encodings_path=missing_path
    ) == ("Unknown", 1.0)

    empty_path = _write_encodings(tmp_path / "empty.pkl", {})
    assert recognizer.match(
        np.array([1.0, 0.0], dtype=np.float32), encodings_path=empty_path
    ) == ("Unknown", 1.0)

    mismatch_path = _write_encodings(
        tmp_path / "mismatch.pkl",
        {"Alice": [np.array([1.0, 0.0, 0.0], dtype=np.float32)]},
    )
    with caplog.at_level(logging.WARNING, logger="facewatch.recognizer"):
        res = recognizer.match(
            np.array([1.0, 0.0], dtype=np.float32),
            encodings_path=mismatch_path,
        )
    assert res == ("Unknown", 1.0)
    assert "mismatched dim" in caplog.text

    with pytest.raises(ValueError, match="Match threshold"):
        recognizer.match(
            np.array([1.0, 0.0], dtype=np.float32),
            threshold=0.0,
            encodings_path=empty_path,
        )


def test_match_cache_refreshes_when_encodings_file_changes(
    tmp_path: Path,
) -> None:
    enc_path = _write_encodings(
        tmp_path / "encodings.pkl",
        {"Alice": [np.array([1.0, 0.0], dtype=np.float32)]},
    )
    query = np.array([0.0, 1.0], dtype=np.float32)

    assert recognizer.match(
        query, threshold=0.45, encodings_path=enc_path
    ) == ("Unknown", pytest.approx(1.0, abs=1e-6))

    # Rewrite encodings with Bob matching `query` and bump mtime explicitly.
    _write_encodings(
        enc_path,
        {"Bob": [np.array([0.0, 1.0], dtype=np.float32)]},
    )
    stat = enc_path.stat()
    import os

    os.utime(
        enc_path,
        ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000),
    )

    name, score = recognizer.match(
        query, threshold=0.45, encodings_path=enc_path
    )
    assert name == "Bob"
    assert score == pytest.approx(0.0, abs=1e-6)


def test_temporal_smoother_majority_vote_and_box_tracking() -> None:
    smoother = recognizer.TemporalSmoother(window_size=5, max_missed_frames=2)

    # Single-frame flicker suppressed by majority over last 5 frames.
    assert smoother.update(1, "Alice") == "Alice"
    assert smoother.update(1, "Alice") == "Alice"
    assert smoother.update(1, "Unknown") == "Alice"
    assert smoother.update(1, "Alice") == "Alice"
    assert smoother.update(1, "Bob") == "Alice"

    # Sliding window drops older Alice votes; tie prefers most recent vote.
    assert smoother.update(1, "Bob") == "Bob"
    assert smoother.update(1, "Bob") == "Bob"

    # Multi-face IoU tracking keeps two tracks separate.
    box_left = (10, 10, 60, 60)
    box_right = (200, 10, 250, 60)
    out1 = smoother.smooth_boxes([(box_left, "Alice"), (box_right, "Unknown")])
    out2 = smoother.smooth_boxes(
        [((12, 12, 62, 62), "Unknown"), ((202, 12, 252, 62), "Unknown")]
    )
    assert out1[0][0] == out2[0][0]
    assert out1[1][0] == out2[1][0]
    assert out1[0][0] != out1[1][0]


def test_evaluate_folder_and_cli_prints_names_and_scores(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    img_dir = tmp_path / "test_imgs"
    img_dir.mkdir()
    img_known = img_dir / "alice.jpg"
    img_stranger = img_dir / "stranger.jpg"
    assert cv2.imwrite(
        str(img_known), np.full((100, 100, 3), 50, dtype=np.uint8)
    )
    assert cv2.imwrite(
        str(img_stranger), np.full((100, 100, 3), 200, dtype=np.uint8)
    )

    enc_path = _write_encodings(
        tmp_path / "encodings.pkl",
        {"Alice": [np.array([1.0, 0.0], dtype=np.float32)]},
    )

    monkeypatch.setattr(recognizer, "setup_logging", lambda *a, **kw: None)
    monkeypatch.setattr(
        recognizer,
        "detect_faces",
        lambda img: [(10, 10, 90, 90, 0.99)],
    )
    monkeypatch.setattr(
        recognizer,
        "embed",
        lambda crop: (
            np.array([1.0, 0.0], dtype=np.float32)
            if int(crop.mean()) < 100
            else np.array([0.0, 1.0], dtype=np.float32)
        ),
    )

    exit_code = recognizer.main(
        [
            str(img_dir),
            "--encodings",
            str(enc_path),
            "--threshold",
            "0.45",
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "alice.jpg\tface#0\tAlice\t0.0000" in captured.out
    assert "stranger.jpg\tface#0\tUnknown\t1.0000" in captured.out
