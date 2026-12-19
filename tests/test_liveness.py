"""Unit and model tests for FaceWatch liveness / anti-spoofing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from config import Settings
import liveness

FIXTURES_DIR = Path(__file__).parent / "fixtures"
REAL_FACE_IMAGE = FIXTURES_DIR / "image_T1.jpg"
SPOOF_SCREEN_IMAGE = FIXTURES_DIR / "image_F1.jpg"


@pytest.fixture(autouse=True)
def _reset_liveness_state() -> None:
    liveness.reset_models()
    yield
    liveness.reset_models()


def test_real_face_passes_liveness() -> None:
    image = cv2.imread(str(REAL_FACE_IMAGE))
    assert image is not None, f"Missing fixture: {REAL_FACE_IMAGE}"

    live, score = liveness.predict_liveness(image)
    assert live is True
    assert score > 0.7
    assert liveness.is_live(image) is True


def test_photo_of_screen_fails_and_logs_spoof(
    caplog: pytest.LogCaptureFixture,
) -> None:
    image = cv2.imread(str(SPOOF_SCREEN_IMAGE))
    assert image is not None, f"Missing fixture: {SPOOF_SCREEN_IMAGE}"

    with caplog.at_level(logging.WARNING, logger="facewatch.liveness"):
        live, score = liveness.predict_liveness(image)

    assert live is False
    assert score < 0.5
    assert "Spoof attempt detected" in caplog.text
    assert liveness.is_live(image) is False


def test_liveness_skippable_via_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        liveness, "settings", Settings(liveness_enabled=False)
    )

    def fail_if_loaded(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Models must not load when liveness is disabled")

    monkeypatch.setattr(liveness, "_get_models", fail_if_loaded)

    spoof_img = cv2.imread(str(SPOOF_SCREEN_IMAGE))
    assert spoof_img is not None
    assert liveness.is_live(spoof_img) is True
    assert liveness.predict_liveness(spoof_img) == (True, 1.0)


def test_liveness_models_load_once_singleton(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    load_count = 0
    real_loader = liveness._load_single_model

    def counting_loader(weight_path: Path) -> Any:
        nonlocal load_count
        load_count += 1
        return real_loader(weight_path)

    monkeypatch.setattr(liveness, "_load_single_model", counting_loader)

    image = cv2.imread(str(REAL_FACE_IMAGE))
    assert image is not None
    assert liveness.is_live(image) is True
    assert liveness.is_live(image) is True

    expected_files = len(list(liveness.DEFAULT_MODEL_DIR.glob("*.pth")))
    assert expected_files >= 1
    assert load_count == expected_files


def test_crop_with_margin_preserves_output_shape_and_bounds() -> None:
    image = np.zeros((200, 300, 3), dtype=np.uint8)
    image[40:120, 100:180] = 255

    patch = liveness.crop_with_margin(
        image, (100, 40, 80, 80), scale=2.7, out_w=80, out_h=80
    )
    assert patch.shape == (80, 80, 3)

    corner_patch = liveness.crop_with_margin(
        image, (0, 0, 40, 40), scale=2.7, out_w=80, out_h=80
    )
    assert corner_patch.shape == (80, 80, 3)


def test_liveness_validates_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(liveness, "settings", Settings(liveness_enabled=True))

    with pytest.raises(ValueError, match="HxWx3"):
        liveness.is_live(np.empty((0, 0, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="HxWx3"):
        liveness.is_live(np.zeros((80, 80), dtype=np.uint8))
