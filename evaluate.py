"""Recognition evaluation, threshold tuning, and pipeline FPS benchmark."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import logging
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import cv2
import numpy as np

from config import settings, setup_logging
from detector import detect_faces
from frame_source import FrameSource
import pipeline
import recognizer

logger = logging.getLogger("facewatch.evaluate")

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})
DEFAULT_THRESHOLDS: tuple[float, ...] = (
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
)
CONDITIONS: tuple[str, ...] = (
    "low_light",
    "side_angle",
    "glasses",
    "mask",
    "distance",
)


@dataclass(frozen=True)
class SamplePrediction:
    """Single evaluated test image record."""

    image_path: str
    expected: str
    condition: str
    predicted: str
    distance: float
    embedding: np.ndarray


@dataclass(frozen=True)
class ThresholdMetrics:
    """Aggregate evaluation metrics at one cosine distance threshold."""

    threshold: float
    total: int
    known_total: int
    unknown_total: int
    accuracy: float
    known_accuracy: float
    far: float
    frr: float


def infer_condition(path: Path) -> str:
    """Infer lighting/pose condition tag from image path or filename."""
    normalized = str(path).lower().replace("-", "_").replace(" ", "_")
    for cond in CONDITIONS:
        if cond in normalized:
            return cond
    if "lowlight" in normalized or "dark" in normalized:
        return "low_light"
    if "side" in normalized or "profile" in normalized:
        return "side_angle"
    return "general"


def _crop_face(
    image: np.ndarray, box: tuple[int, int, int, int, float]
) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2, _ = box
    pad_x = int(round((x2 - x1) * 0.15))
    pad_y = int(round((y2 - y1) * 0.15))
    y_start = max(0, y1 - pad_y)
    y_end = min(height, y2 + pad_y)
    x_start = max(0, x1 - pad_x)
    x_end = min(width, x2 + pad_x)
    return image[y_start:y_end, x_start:x_end]


def collect_test_samples(
    test_dir: str | Path,
    *,
    encodings_path: str | Path = recognizer.DEFAULT_ENCODINGS_PATH,
    threshold: float | None = None,
    cropped: bool = False,
) -> list[SamplePrediction]:
    """Load labelled images `<test_dir>/<PersonName>/*.jpg` and embed them."""
    root = Path(test_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Test dataset folder not found: {root}")

    samples: list[SamplePrediction] = []
    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        expected = person_dir.name.strip()
        if not expected or expected.startswith("."):
            continue
        if expected.lower() == "unknown":
            expected = "Unknown"

        images = sorted(
            p
            for p in person_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in images:
            image = cv2.imread(str(img_path))
            if image is None or image.size == 0:
                logger.warning("Skipping unreadable test image: %s", img_path)
                continue

            if cropped:
                crop = image
            else:
                boxes = detect_faces(image)
                if not boxes:
                    logger.warning(
                        "No face detected in %s; skipping.", img_path
                    )
                    continue
                best = max(
                    boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1])
                )
                crop = _crop_face(image, best)

            if crop.size == 0:
                continue

            emb = recognizer.embed(crop)
            predicted, dist = recognizer.match(
                emb, threshold=threshold, encodings_path=encodings_path
            )
            samples.append(
                SamplePrediction(
                    image_path=str(img_path),
                    expected=expected,
                    condition=infer_condition(img_path),
                    predicted=predicted,
                    distance=float(dist),
                    embedding=emb,
                )
            )
    return samples


def compute_metrics(
    samples: Sequence[SamplePrediction],
    *,
    threshold: float,
    encodings_path: str | Path = recognizer.DEFAULT_ENCODINGS_PATH,
) -> ThresholdMetrics:
    """Evaluate accuracy, FAR, and FRR on `samples` at `threshold`."""
    total = len(samples)
    if total == 0:
        return ThresholdMetrics(
            threshold=threshold,
            total=0,
            known_total=0,
            unknown_total=0,
            accuracy=0.0,
            known_accuracy=0.0,
            far=0.0,
            frr=0.0,
        )

    known_total = 0
    unknown_total = 0
    correct_total = 0
    known_correct = 0
    false_accepts = 0
    false_rejects = 0

    for sample in samples:
        predicted, _ = recognizer.match(
            sample.embedding,
            threshold=threshold,
            encodings_path=encodings_path,
        )
        is_expected_known = sample.expected != "Unknown"
        if is_expected_known:
            known_total += 1
            if predicted == sample.expected:
                known_correct += 1
                correct_total += 1
            elif predicted == "Unknown":
                false_rejects += 1
            else:
                false_accepts += 1
        else:
            unknown_total += 1
            if predicted == "Unknown":
                correct_total += 1
            else:
                false_accepts += 1

    impostor_denom = unknown_total if unknown_total > 0 else total
    return ThresholdMetrics(
        threshold=threshold,
        total=total,
        known_total=known_total,
        unknown_total=unknown_total,
        accuracy=correct_total / float(total),
        known_accuracy=(
            known_correct / float(known_total) if known_total > 0 else 0.0
        ),
        far=false_accepts / float(impostor_denom),
        frr=false_rejects / float(known_total) if known_total > 0 else 0.0,
    )


def compute_condition_breakdown(
    samples: Sequence[SamplePrediction],
    *,
    threshold: float,
    encodings_path: str | Path = recognizer.DEFAULT_ENCODINGS_PATH,
) -> dict[str, ThresholdMetrics]:
    """Compute per-condition accuracy, FAR, and FRR."""
    grouped: dict[str, list[SamplePrediction]] = {}
    for sample in samples:
        grouped.setdefault(sample.condition, []).append(sample)
    return {
        cond: compute_metrics(
            items, threshold=threshold, encodings_path=encodings_path
        )
        for cond, items in sorted(grouped.items())
    }


def suggest_thresholds(
    sweep: Sequence[ThresholdMetrics],
) -> dict[str, float]:
    """Recommend balanced, high-security, and convenience thresholds."""
    if not sweep:
        return {
            "balanced": settings.match_threshold,
            "high_security": settings.match_threshold,
            "high_recall": settings.match_threshold,
        }

    balanced = min(
        sweep,
        key=lambda m: (m.far + m.frr, -m.accuracy, abs(m.threshold - 0.45)),
    )
    high_sec = min(sweep, key=lambda m: (m.far, -m.accuracy, m.threshold))
    high_rec = min(sweep, key=lambda m: (m.frr, m.far, -m.threshold))
    return {
        "balanced": balanced.threshold,
        "high_security": high_sec.threshold,
        "high_recall": high_rec.threshold,
    }


def write_evaluation_csv(
    samples: Sequence[SamplePrediction],
    output_csv: str | Path,
    *,
    threshold: float,
    encodings_path: str | Path = recognizer.DEFAULT_ENCODINGS_PATH,
) -> Path:
    """Write per-image evaluation results to a CSV file."""
    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "image_path",
                "expected",
                "condition",
                "predicted",
                "distance",
                "correct",
                "false_accept",
                "false_reject",
            ]
        )
        for sample in samples:
            predicted, dist = recognizer.match(
                sample.embedding,
                threshold=threshold,
                encodings_path=encodings_path,
            )
            correct = predicted == sample.expected
            is_fa = (
                (sample.expected == "Unknown" and predicted != "Unknown")
                or (
                    sample.expected != "Unknown"
                    and predicted != "Unknown"
                    and predicted != sample.expected
                )
            )
            is_fr = sample.expected != "Unknown" and predicted == "Unknown"
            writer.writerow(
                [
                    sample.image_path,
                    sample.expected,
                    sample.condition,
                    predicted,
                    f"{dist:.4f}",
                    str(correct),
                    str(is_fa),
                    str(is_fr),
                ]
            )
    return out_path


def format_summary_table(
    overall: ThresholdMetrics,
    by_condition: dict[str, ThresholdMetrics],
    sweep: Sequence[ThresholdMetrics],
    recommendations: dict[str, float],
) -> str:
    """Render a Markdown report summary table for evaluation results."""
    lines = [
        (
            "## FaceWatch Recognition Evaluation "
            f"(threshold={overall.threshold:.2f})"
        ),
        "",
        "| Segment | Samples | Known Acc | Overall Acc | FAR | FRR |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| Overall | {overall.total} | "
            f"{overall.known_accuracy * 100:.1f}% | "
            f"{overall.accuracy * 100:.1f}% | "
            f"{overall.far * 100:.1f}% | "
            f"{overall.frr * 100:.1f}% |"
        ),
    ]
    for cond, metrics in by_condition.items():
        lines.append(
            f"| {cond} | {metrics.total} | "
            f"{metrics.known_accuracy * 100:.1f}% | "
            f"{metrics.accuracy * 100:.1f}% | "
            f"{metrics.far * 100:.1f}% | "
            f"{metrics.frr * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "### Threshold Sweep",
            "",
            "| Threshold | Overall Acc | Known Acc | FAR | FRR |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sweep:
        lines.append(
            f"| {row.threshold:.2f} | "
            f"{row.accuracy * 100:.1f}% | "
            f"{row.known_accuracy * 100:.1f}% | "
            f"{row.far * 100:.1f}% | "
            f"{row.frr * 100:.1f}% |"
        )

    lines.extend(
        [
            "",
            "### Recommended Thresholds",
            f"- Balanced (`min FAR+FRR`): `{recommendations['balanced']:.2f}`",
            (
                "- High security (`min FAR`): "
                f"`{recommendations['high_security']:.2f}`"
            ),
            (
                "- High recall (`min FRR`): "
                f"`{recommendations['high_recall']:.2f}`"
            ),
        ]
    )
    return "\n".join(lines)


def evaluate_dataset(
    test_dir: str | Path,
    *,
    encodings_path: str | Path = recognizer.DEFAULT_ENCODINGS_PATH,
    threshold: float | None = None,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    output_csv: str | Path | None = None,
    cropped: bool = False,
) -> dict[str, Any]:
    """Run recognition evaluation, threshold sweep, and optional CSV."""
    active_thresh = (
        settings.match_threshold if threshold is None else float(threshold)
    )
    samples = collect_test_samples(
        test_dir,
        encodings_path=encodings_path,
        threshold=active_thresh,
        cropped=cropped,
    )
    overall = compute_metrics(
        samples, threshold=active_thresh, encodings_path=encodings_path
    )
    by_condition = compute_condition_breakdown(
        samples, threshold=active_thresh, encodings_path=encodings_path
    )
    sweep = [
        compute_metrics(samples, threshold=t, encodings_path=encodings_path)
        for t in thresholds
    ]
    recommendations = suggest_thresholds(sweep)
    summary_table = format_summary_table(
        overall, by_condition, sweep, recommendations
    )

    csv_path: Path | None = None
    if output_csv is not None:
        csv_path = write_evaluation_csv(
            samples,
            output_csv,
            threshold=active_thresh,
            encodings_path=encodings_path,
        )

    return {
        "overall": overall,
        "by_condition": by_condition,
        "sweep": sweep,
        "recommendations": recommendations,
        "summary_table": summary_table,
        "csv_path": csv_path,
    }


def benchmark_pipeline_fps(
    *,
    num_frames: int = 30,
    source: int | str | Path | None = None,
    frame_shape: tuple[int, int, int] = (480, 640, 3),
    warmup: int = 2,
) -> dict[str, float]:
    """Measure pipeline throughput (FPS) over `num_frames` frames."""
    if num_frames < 1:
        raise ValueError("num_frames must be >= 1.")

    frames: list[np.ndarray] = []
    if source is not None:
        with FrameSource(source) as reader:
            while len(frames) < num_frames + warmup:
                ok, frame = reader.read()
                if not ok:
                    break
                frames.append(frame)
        if not frames:
            raise RuntimeError(f"No frames read from source: {source}")
    else:
        synthetic = np.full(frame_shape, 128, dtype=np.uint8)
        frames = [synthetic] * (num_frames + warmup)

    for idx in range(min(warmup, len(frames))):
        pipeline.process_frame(frames[idx])

    measured = 0
    t_start = time.perf_counter()
    for idx in range(num_frames):
        frame = frames[(warmup + idx) % len(frames)]
        pipeline.process_frame(frame)
        measured += 1
    elapsed = max(1e-6, time.perf_counter() - t_start)

    fps = measured / elapsed
    avg_ms = (elapsed * 1000.0) / measured
    logger.info(
        "Pipeline load test: %d frames in %.3fs -> %.2f FPS (%.2f ms/frame).",
        measured,
        elapsed,
        fps,
        avg_ms,
    )
    return {
        "frames": float(measured),
        "elapsed_sec": elapsed,
        "fps": fps,
        "avg_ms": avg_ms,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FaceWatch recognition evaluation and FPS load test."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    eval_cmd = sub.add_parser(
        "eval", help="Evaluate accuracy, FAR, FRR on labelled test images."
    )
    eval_cmd.add_argument("test_dir", help="Folder with <PersonName>/*.jpg.")
    eval_cmd.add_argument(
        "--encodings",
        default=str(recognizer.DEFAULT_ENCODINGS_PATH),
        help="Path to encodings.pkl.",
    )
    eval_cmd.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Primary threshold to report.",
    )
    eval_cmd.add_argument(
        "--out-csv",
        default="evaluation_results.csv",
        help="Output CSV path.",
    )
    eval_cmd.add_argument(
        "--cropped",
        action="store_true",
        help="Treat images as already cropped faces.",
    )

    bench_cmd = sub.add_parser("benchmark", help="Run pipeline FPS load test.")
    bench_cmd.add_argument(
        "--frames", type=int, default=30, help="Number of frames to process."
    )
    bench_cmd.add_argument(
        "--source", default=None, help="Optional video/camera source."
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for dataset evaluation and FPS benchmarking."""
    setup_logging(settings)
    args = _build_parser().parse_args(argv)

    if args.command == "eval":
        report = evaluate_dataset(
            args.test_dir,
            encodings_path=args.encodings,
            threshold=args.threshold,
            output_csv=args.out_csv,
            cropped=args.cropped,
        )
        sys.stdout.write(report["summary_table"] + "\n")
        return 0

    if args.command == "benchmark":
        stats = benchmark_pipeline_fps(
            num_frames=args.frames, source=args.source
        )
        sys.stdout.write(
            f"Pipeline FPS: {stats['fps']:.2f} "
            f"({stats['avg_ms']:.2f} ms/frame over "
            f"{int(stats['frames'])} frames)\n"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
