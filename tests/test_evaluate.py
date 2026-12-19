"""Unit and load tests for Stage 11 evaluation and FPS benchmarking."""

from __future__ import annotations

import csv
from pathlib import Path
import pickle

import cv2
import numpy as np
import pytest

import evaluate
import recognizer


def _write_image(path: Path, tag: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((80, 80, 3), tag, dtype=np.uint8)
    assert cv2.imwrite(str(path), img)


def _write_encodings(path: Path) -> Path:
    alice = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    bob = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    payload = {
        "version": 1,
        "backend": "insightface",
        "people": {
            "Alice": {"embedding": alice, "embeddings": [alice], "count": 1},
            "Bob": {"embedding": bob, "embeddings": [bob], "count": 1},
        },
    }
    with path.open("wb") as handle:
        pickle.dump(payload, handle)
    return path


def test_infer_condition_tags() -> None:
    assert evaluate.infer_condition(Path("a/low_light_1.jpg")) == "low_light"
    assert evaluate.infer_condition(Path("a/side_angle_2.jpg")) == "side_angle"
    assert evaluate.infer_condition(Path("a/glasses_3.jpg")) == "glasses"
    assert evaluate.infer_condition(Path("a/mask_4.jpg")) == "mask"
    assert evaluate.infer_condition(Path("a/distance_5.jpg")) == "distance"
    assert evaluate.infer_condition(Path("a/normal.jpg")) == "general"


def test_evaluate_dataset_conditions_csv_and_threshold_tuning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recognizer.reset_encodings_cache()
    enc_path = _write_encodings(tmp_path / "encodings.pkl")
    test_dir = tmp_path / "test_dataset"

    # Known images across the 5 challenging conditions (tag selects vector).
    _write_image(test_dir / "Alice" / "low_light_1.jpg", 20)
    _write_image(test_dir / "Alice" / "side_angle_1.jpg", 20)
    _write_image(test_dir / "Alice" / "glasses_1.jpg", 20)
    _write_image(test_dir / "Bob" / "mask_1.jpg", 80)
    _write_image(test_dir / "Bob" / "distance_1.jpg", 80)
    # Borderline known sample (cosine distance ~0.35 from Alice).
    _write_image(test_dir / "Alice" / "distance_hard.jpg", 140)
    # Unknown strangers across conditions.
    _write_image(test_dir / "Unknown" / "low_light_u.jpg", 220)
    _write_image(test_dir / "Unknown" / "glasses_u.jpg", 220)

    def fake_embed(crop: np.ndarray) -> np.ndarray:
        mean_val = int(crop.mean())
        if mean_val < 50:
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if mean_val < 110:
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if mean_val < 170:
            # Cosine distance to [1,0,0] is 1 - 0.65 = 0.35.
            return np.array([0.65, 0.0, 0.76], dtype=np.float32)
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)

    monkeypatch.setattr(evaluate.recognizer, "embed", fake_embed)

    out_csv = tmp_path / "report" / "results.csv"
    report = evaluate.evaluate_dataset(
        test_dir,
        encodings_path=enc_path,
        threshold=0.45,
        output_csv=out_csv,
        cropped=True,
    )

    overall = report["overall"]
    assert overall.total == 8
    assert overall.known_accuracy >= 0.90
    assert overall.accuracy == pytest.approx(1.0)
    assert overall.far == pytest.approx(0.0)
    assert overall.frr == pytest.approx(0.0)

    assert set(report["by_condition"].keys()) == {
        "low_light",
        "side_angle",
        "glasses",
        "mask",
        "distance",
    }

    assert out_csv.is_file()
    with out_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0][0:4] == ["image_path", "expected", "condition", "predicted"]
    assert len(rows) == 9

    assert "Threshold Sweep" in report["summary_table"]
    assert "Recommended Thresholds" in report["summary_table"]
    assert 0.35 <= report["recommendations"]["balanced"] <= 0.60


def test_benchmark_pipeline_fps_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(evaluate, "setup_logging", lambda *a, **kw: None)
    monkeypatch.setattr(
        evaluate.pipeline, "process_frame", lambda frame: []
    )

    stats = evaluate.benchmark_pipeline_fps(
        num_frames=10, frame_shape=(120, 160, 3), warmup=1
    )
    assert stats["frames"] == 10.0
    assert stats["fps"] > 0.0
    assert stats["avg_ms"] >= 0.0

    exit_code = evaluate.main(["benchmark", "--frames", "5"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Pipeline FPS:" in captured.out
