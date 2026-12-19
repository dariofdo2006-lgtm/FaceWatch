"""Unit tests for recognizer.embed() and enroll.py."""

from __future__ import annotations

import logging
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

import enroll
import recognizer


@pytest.fixture(autouse=True)
def _reset_recognizer_state() -> None:
    recognizer.reset_embedder()
    yield
    recognizer.reset_embedder()


def _write_dummy_image(
    path: Path, width: int = 120, height: int = 120
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((height, width, 3), 180, dtype=np.uint8)
    assert cv2.imwrite(str(path), img)


def test_embed_validates_input() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        recognizer.embed(np.empty((0, 0, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="HxWx3"):
        recognizer.embed(np.zeros((32, 32), dtype=np.uint8))


def test_embed_uses_insightface_singleton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_calls = 0
    raw_vec = np.array([3.0, 4.0] + [0.0] * 510, dtype=np.float32)

    class _FakeFaceAnalysis:
        def __init__(self, **kwargs: Any) -> None:
            nonlocal init_calls
            init_calls += 1
            self.models = {}

        def prepare(self, **kwargs: Any) -> None:
            pass

        def get(self, img: np.ndarray) -> list[Any]:
            return [
                SimpleNamespace(
                    bbox=[10, 10, 90, 90],
                    normed_embedding=raw_vec,
                )
            ]

    fake_module = SimpleNamespace(FaceAnalysis=_FakeFaceAnalysis)
    monkeypatch.setitem(
        sys.modules, "insightface", SimpleNamespace(app=fake_module)
    )
    monkeypatch.setitem(sys.modules, "insightface.app", fake_module)

    face = np.zeros((64, 64, 3), dtype=np.uint8)
    emb1 = recognizer.embed(face)
    emb2 = recognizer.embed(face)

    assert init_calls == 1
    assert emb1.shape == (512,)
    assert emb1.dtype == np.float32
    assert np.linalg.norm(emb1) == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(emb1, emb2)
    assert recognizer.get_backend_name() == "insightface"


def test_embed_falls_back_to_face_recognition(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fail_insightface() -> Any:
        raise ImportError("No module named 'insightface'")

    monkeypatch.setattr(recognizer, "_load_insightface_app", fail_insightface)

    fake_fr = SimpleNamespace(
        face_encodings=lambda rgb, known_face_locations=None: [
            np.ones(128, dtype=np.float64)
        ]
    )
    monkeypatch.setitem(sys.modules, "face_recognition", fake_fr)

    face = np.zeros((64, 64, 3), dtype=np.uint8)
    with caplog.at_level(logging.WARNING, logger="facewatch.recognizer"):
        emb = recognizer.embed(face)

    assert emb.shape == (128,)
    assert emb.dtype == np.float32
    assert np.linalg.norm(emb) == pytest.approx(1.0, abs=1e-5)
    assert recognizer.get_backend_name() == "face_recognition"
    assert "face_recognition" in caplog.text


def test_embed_raises_when_no_backend_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_insightface() -> Any:
        raise ImportError("No module named 'insightface'")

    monkeypatch.setattr(recognizer, "_load_insightface_app", fail_insightface)
    monkeypatch.setitem(sys.modules, "face_recognition", None)

    with pytest.raises(RuntimeError, match="Neither insightface"):
        recognizer.embed(np.zeros((64, 64, 3), dtype=np.uint8))


def test_enroll_from_directory_skips_bad_photos_and_saves_embeddings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    known_dir = tmp_path / "known"
    _write_dummy_image(known_dir / "Alice" / "good1.jpg")
    _write_dummy_image(known_dir / "Alice" / "good2.jpg")
    _write_dummy_image(known_dir / "Alice" / "noface.jpg")
    _write_dummy_image(known_dir / "Alice" / "twofaces.jpg")
    corrupt = known_dir / "Alice" / "corrupt.jpg"
    corrupt.write_bytes(b"not-an-image")
    _write_dummy_image(known_dir / "Bob" / "only_zero.jpg")

    def fake_detect_faces(
        image: np.ndarray,
    ) -> list[tuple[int, int, int, int, float]]:
        # Use image dimensions or intensity markers? Patch imread or size:
        h, w = image.shape[:2]
        if w == 121:
            return []
        if w == 122:
            return [(10, 10, 40, 40, 0.9), (60, 10, 90, 40, 0.85)]
        return [(20, 20, 80, 80, 0.98)]

    # Recreate noface / twofaces / only_zero with distinct widths.
    _write_dummy_image(known_dir / "Alice" / "noface.jpg", width=121)
    _write_dummy_image(known_dir / "Alice" / "twofaces.jpg", width=122)
    _write_dummy_image(known_dir / "Bob" / "only_zero.jpg", width=121)

    monkeypatch.setattr(enroll, "detect_faces", fake_detect_faces)
    monkeypatch.setattr(
        enroll,
        "embed",
        lambda crop: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    )
    monkeypatch.setattr(enroll, "get_backend_name", lambda: "insightface")

    encodings_path = tmp_path / "encodings.pkl"
    with caplog.at_level(logging.WARNING, logger="facewatch.enroll"):
        store = enroll.enroll_from_directory(known_dir, encodings_path)

    assert encodings_path.is_file()
    with encodings_path.open("rb") as handle:
        raw_pickle = pickle.load(handle)

    assert raw_pickle["version"] == enroll.ENCODINGS_VERSION
    assert raw_pickle["backend"] == "insightface"
    assert list(store["people"].keys()) == ["Alice"]
    alice = store["people"]["Alice"]
    assert alice["count"] == 2
    assert alice["embedding"].shape == (4,)
    assert len(alice["embeddings"]) == 2
    assert "no face detected" in caplog.text
    assert "expected exactly 1 face, found 2" in caplog.text
    assert "unreadable image file" in caplog.text
    assert "person not enrolled" in caplog.text


def test_add_person_from_webcam_stores_embeddings_only_and_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frames = [np.full((120, 160, 3), i * 10, dtype=np.uint8) for i in range(6)]

    class _FakeFrameSource:
        def __init__(self, source: Any = None) -> None:
            self.is_live = True
            self._idx = 0

        def read(self) -> tuple[bool, np.ndarray]:
            if self._idx >= len(frames):
                return False, np.empty((0, 0, 3), dtype=np.uint8)
            frame = frames[self._idx]
            self._idx += 1
            return True, frame

        def release(self) -> None:
            pass

        def __enter__(self) -> _FakeFrameSource:
            return self

        def __exit__(self, *_: object) -> None:
            self.release()

    monkeypatch.setattr(enroll, "FrameSource", _FakeFrameSource)
    monkeypatch.setattr(
        enroll,
        "detect_faces",
        lambda frame: [(30, 20, 90, 90, 0.99)],
    )
    monkeypatch.setattr(
        enroll,
        "embed",
        lambda crop: np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    )
    monkeypatch.setattr(enroll, "get_backend_name", lambda: "insightface")

    encodings_path = tmp_path / "encodings.pkl"
    count = enroll.add_person_from_webcam(
        "Charlie",
        num_photos=5,
        encodings_path=encodings_path,
        show_preview=False,
    )

    assert count == 5
    assert enroll.list_enrolled(encodings_path) == ["Charlie"]
    # Verify only encodings.pkl was written (no extra photo copies).
    assert [p.name for p in tmp_path.iterdir()] == ["encodings.pkl"]

    assert enroll.delete_person(
        "Charlie", encodings_path=encodings_path
    ) is True
    assert enroll.list_enrolled(encodings_path) == []
    assert (
        enroll.delete_person("Charlie", encodings_path=encodings_path) is False
    )


def test_embed_insightface_tight_crop_uses_rec_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeRecModel:
        def get_feat(self, aligned: np.ndarray) -> np.ndarray:
            assert aligned.shape == (112, 112, 3)
            return np.full((1, 512), 2.0, dtype=np.float32)

    class _FakeApp:
        def __init__(self) -> None:
            self.models = {"recognition": _FakeRecModel()}

        def get(self, img: np.ndarray) -> list[Any]:
            return []

    monkeypatch.setattr(
        recognizer, "_load_insightface_app", lambda: _FakeApp()
    )
    emb = recognizer.embed(np.zeros((40, 40, 3), dtype=np.uint8))

    assert emb.shape == (512,)
    assert np.linalg.norm(emb) == pytest.approx(1.0, abs=1e-5)


def test_enroll_cli_build_list_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    known_dir = tmp_path / "known"
    _write_dummy_image(known_dir / "Dana" / "face1.jpg")
    encodings_path = tmp_path / "encodings.pkl"

    monkeypatch.setattr(enroll, "setup_logging", lambda *a, **kw: None)
    monkeypatch.setattr(
        enroll, "detect_faces", lambda img: [(10, 10, 90, 90, 0.99)]
    )
    monkeypatch.setattr(
        enroll,
        "embed",
        lambda crop: np.array([1.0, 0.0, 0.0], dtype=np.float32),
    )
    monkeypatch.setattr(enroll, "get_backend_name", lambda: "insightface")

    assert (
        enroll.main(
            [
                "--encodings",
                str(encodings_path),
                "build",
                "--known-dir",
                str(known_dir),
            ]
        )
        == 0
    )
    assert enroll.main(["--encodings", str(encodings_path), "list"]) == 0
    assert (
        enroll.main(
            ["--encodings", str(encodings_path), "delete", "Dana"]
        )
        == 0
    )
    assert (
        enroll.main(
            ["--encodings", str(encodings_path), "delete", "Dana"]
        )
        == 1
    )
