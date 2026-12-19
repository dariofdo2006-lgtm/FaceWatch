"""Face embedding, matching, and temporal smoothing for FaceWatch."""

from __future__ import annotations

import argparse
from collections import Counter, deque
import logging
from pathlib import Path
import pickle
import sys
import threading
from typing import Any, Hashable, Sequence

import cv2
import numpy as np

from config import settings, setup_logging
from detector import detect_faces

logger = logging.getLogger("facewatch.recognizer")

DEFAULT_ENCODINGS_PATH = Path("encodings.pkl")
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})

_EMBED_LOCK = threading.Lock()
_CACHE_LOCK = threading.Lock()
_backend_name: str | None = None
_insightface_app: Any = None
_encodings_cache: tuple[Path, int, dict[str, list[np.ndarray]]] | None = None


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return a float32 L2-normalized 1D embedding vector."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Computed embedding vector is empty.")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        raise ValueError("Computed embedding vector has zero norm.")
    return (arr / norm).astype(np.float32)


def _validate_face_image(face_img: np.ndarray | None) -> np.ndarray:
    """Validate that `face_img` is a non-empty 3-channel BGR image."""
    if face_img is None or not isinstance(face_img, np.ndarray):
        raise ValueError("face_img must be a non-empty numpy ndarray.")
    if face_img.size == 0 or face_img.ndim != 3 or face_img.shape[2] != 3:
        raise ValueError(
            "face_img must be a non-empty HxWx3 BGR image, "
            f"got shape {getattr(face_img, 'shape', None)}."
        )
    return face_img


def _load_insightface_app() -> Any:
    """Load and cache the singleton InsightFace FaceAnalysis app."""
    global _insightface_app
    if _insightface_app is None:
        from insightface.app import FaceAnalysis

        logger.info("Loading InsightFace embedding model (buffalo_l).")
        app = FaceAnalysis(
            name="buffalo_l", providers=["CPUExecutionProvider"]
        )
        app.prepare(ctx_id=-1, det_size=(320, 320))
        _insightface_app = app
    return _insightface_app


def _embed_with_insightface(face_img: np.ndarray) -> np.ndarray:
    """Compute a normalized face embedding using InsightFace."""
    app = _load_insightface_app()
    height, width = face_img.shape[:2]
    pad_y = max(16, int(round(height * 0.35)))
    pad_x = max(16, int(round(width * 0.35)))
    padded = cv2.copyMakeBorder(
        face_img,
        pad_y,
        pad_y,
        pad_x,
        pad_x,
        cv2.BORDER_REPLICATE,
    )
    faces = app.get(padded)
    if faces:
        best = max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )
        vec = getattr(best, "normed_embedding", None)
        if vec is None:
            vec = best.embedding
        return _l2_normalize(np.asarray(vec, dtype=np.float32))

    rec_model = (
        app.models.get("recognition") if hasattr(app, "models") else None
    )
    if rec_model is None or not hasattr(rec_model, "get_feat"):
        raise ValueError(
            "InsightFace could not detect or embed the face crop."
        )

    aligned = cv2.resize(face_img, (112, 112), interpolation=cv2.INTER_LINEAR)
    feat = rec_model.get_feat(aligned)
    return _l2_normalize(np.asarray(feat, dtype=np.float32))


def _embed_with_face_recognition(face_img: np.ndarray) -> np.ndarray:
    """Compute a normalized 128-d embedding using face_recognition fallback."""
    import face_recognition

    height, width = face_img.shape[:2]
    rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(
        rgb, known_face_locations=[(0, width, height, 0)]
    )
    if not encodings:
        raise ValueError("face_recognition failed to compute face embedding.")
    return _l2_normalize(np.asarray(encodings[0], dtype=np.float32))


def get_backend_name() -> str:
    """Return the active embedding backend name."""
    with _EMBED_LOCK:
        if _backend_name is not None:
            return _backend_name
        try:
            _load_insightface_app()
            return "insightface"
        except Exception:
            try:
                import face_recognition  # noqa: F401

                return "face_recognition"
            except ImportError:
                return "unavailable"


def reset_embedder() -> None:
    """Reset cached embedder state (intended for unit tests)."""
    global _backend_name, _insightface_app
    with _EMBED_LOCK:
        _backend_name = None
        _insightface_app = None


def embed(face_img: np.ndarray) -> np.ndarray:
    """Compute an L2-normalized face embedding from a cropped BGR face image.

    Uses InsightFace as the primary backend and falls back to
    `face_recognition` if InsightFace cannot be imported or initialized.

    Args:
        face_img: Cropped BGR face image (`np.ndarray` of shape HxWx3).

    Returns:
        1D `np.float32` unit-norm embedding vector.
    """
    valid_face = _validate_face_image(face_img)
    global _backend_name

    with _EMBED_LOCK:
        if _backend_name == "face_recognition":
            return _embed_with_face_recognition(valid_face)

        try:
            vector = _embed_with_insightface(valid_face)
            _backend_name = "insightface"
            return vector
        except Exception as exc:
            if _backend_name == "insightface":
                raise
            logger.warning(
                "InsightFace unavailable (%s); trying face_recognition.",
                exc,
            )
            try:
                vector = _embed_with_face_recognition(valid_face)
                _backend_name = "face_recognition"
                return vector
            except ImportError as fb_exc:
                raise RuntimeError(
                    "Neither insightface nor face_recognition is available."
                ) from fb_exc


def reset_encodings_cache() -> None:
    """Clear the cached encodings store (intended for tests/re-enrollment)."""
    global _encodings_cache
    with _CACHE_LOCK:
        _encodings_cache = None


def _load_reference_embeddings(
    encodings_path: str | Path = DEFAULT_ENCODINGS_PATH,
) -> dict[str, list[np.ndarray]]:
    """Load normalized per-person embeddings from `encodings.pkl`."""
    global _encodings_cache
    path = Path(encodings_path)
    if not path.is_file():
        return {}

    resolved = path.resolve()
    mtime_ns = path.stat().st_mtime_ns
    with _CACHE_LOCK:
        if (
            _encodings_cache is not None
            and _encodings_cache[0] == resolved
            and _encodings_cache[1] == mtime_ns
        ):
            return _encodings_cache[2]

        with path.open("rb") as handle:
            data = pickle.load(handle)

        if not isinstance(data, dict) or "people" not in data:
            raise ValueError(f"Invalid encodings file format: {path}")

        parsed: dict[str, list[np.ndarray]] = {}
        for name, record in data["people"].items():
            if not isinstance(record, dict):
                continue
            raw_list = record.get("embeddings")
            if raw_list:
                vecs = [_l2_normalize(np.asarray(v)) for v in raw_list]
            elif record.get("embedding") is not None:
                vecs = [_l2_normalize(np.asarray(record["embedding"]))]
            else:
                continue
            parsed[str(name)] = vecs

        _encodings_cache = (resolved, mtime_ns, parsed)
        return parsed


def cosine_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine distance (1 - cosine_similarity) in [0.0, 2.0]."""
    norm_a = _l2_normalize(vec_a)
    norm_b = _l2_normalize(vec_b)
    if norm_a.shape != norm_b.shape:
        raise ValueError(
            f"Embedding dimension mismatch: {norm_a.shape} vs {norm_b.shape}."
        )
    similarity = float(np.clip(np.dot(norm_a, norm_b), -1.0, 1.0))
    return float(1.0 - similarity)


def match(
    embedding: np.ndarray,
    *,
    threshold: float | None = None,
    encodings_path: str | Path = DEFAULT_ENCODINGS_PATH,
) -> tuple[str, float]:
    """Match a face embedding against enrolled encodings via cosine distance.

    Args:
        embedding: 1D face embedding vector.
        threshold: Optional cosine distance threshold override. Defaults to
            `settings.match_threshold`. Distances `<= threshold` match.
        encodings_path: Path to `encodings.pkl`.

    Returns:
        `(name, score)` where `score` is the lowest cosine distance found,
        or `("Unknown", score)` when no enrolled person is within threshold.
    """
    query = _l2_normalize(embedding)
    cutoff = (
        settings.match_threshold if threshold is None else float(threshold)
    )
    if not (0.0 < cutoff <= 2.0):
        raise ValueError(
            f"Match threshold must be in (0.0, 2.0], got {cutoff}."
        )

    people = _load_reference_embeddings(encodings_path)
    if not people:
        return "Unknown", 1.0

    best_name: str | None = None
    best_distance = float("inf")

    for name, ref_vectors in people.items():
        for ref in ref_vectors:
            if ref.shape != query.shape:
                logger.warning(
                    "Skipping %r embedding with mismatched dim %s != %s.",
                    name,
                    ref.shape,
                    query.shape,
                )
                continue
            dist = cosine_distance(query, ref)
            if dist < best_distance:
                best_distance = dist
                best_name = name

    if best_name is None:
        return "Unknown", 1.0

    if best_distance <= cutoff:
        return best_name, float(best_distance)
    return "Unknown", float(best_distance)


def _box_iou(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = float((ix2 - ix1) * (iy2 - iy1))
    area_a = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
    area_b = float(max(0, bx2 - bx1) * max(0, by2 - by1))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


class TemporalSmoother:
    """Stabilize predicted names by majority vote over the last N frames."""

    def __init__(
        self,
        window_size: int = 5,
        *,
        iou_threshold: float = 0.3,
        max_missed_frames: int = 10,
    ) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}.")
        if not (0.0 < iou_threshold <= 1.0):
            raise ValueError("iou_threshold must be in (0.0, 1.0].")
        if max_missed_frames < 1:
            raise ValueError("max_missed_frames must be >= 1.")

        self.window_size = window_size
        self.iou_threshold = iou_threshold
        self.max_missed_frames = max_missed_frames
        self._histories: dict[Hashable, deque[str]] = {}
        self._tracks: dict[int, tuple[tuple[int, int, int, int], int]] = {}
        self._next_track_id = 1

    def update(self, track_id: Hashable, name: str) -> str:
        """Record `name` for `track_id` and return the majority-voted name."""
        history = self._histories.get(track_id)
        if history is None:
            history = deque(maxlen=self.window_size)
            self._histories[track_id] = history
        history.append(name)

        counts = Counter(history)
        top_count = max(counts.values())
        tied = {label for label, count in counts.items() if count == top_count}
        for label in reversed(history):
            if label in tied:
                return label
        return name

    def smooth_boxes(
        self,
        detections: Sequence[tuple[tuple[int, int, int, int], str]],
    ) -> list[tuple[int, tuple[int, int, int, int], str]]:
        """Associate face boxes by IoU and smooth names per tracked face."""
        matched_tracks: set[int] = set()
        results: list[tuple[int, tuple[int, int, int, int], str]] = []

        for box, raw_name in detections:
            best_tid: int | None = None
            best_iou = 0.0
            for tid, (prev_box, _) in self._tracks.items():
                if tid in matched_tracks:
                    continue
                iou = _box_iou(box, prev_box)
                if iou >= self.iou_threshold and iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_track_id
                self._next_track_id += 1

            matched_tracks.add(best_tid)
            self._tracks[best_tid] = (box, 0)
            stable_name = self.update(best_tid, raw_name)
            results.append((best_tid, box, stable_name))

        expired: list[int] = []
        for tid, (prev_box, missed) in list(self._tracks.items()):
            if tid in matched_tracks:
                continue
            if missed + 1 >= self.max_missed_frames:
                expired.append(tid)
            else:
                self._tracks[tid] = (prev_box, missed + 1)

        for tid in expired:
            self._tracks.pop(tid, None)
            self._histories.pop(tid, None)

        return results

    def reset(self, track_id: Hashable | None = None) -> None:
        """Clear history for one track or reset all tracked state."""
        if track_id is None:
            self._histories.clear()
            self._tracks.clear()
            self._next_track_id = 1
        else:
            self._histories.pop(track_id, None)
            self._tracks.pop(track_id, None)


def _crop_face_box(
    image: np.ndarray,
    box: tuple[int, int, int, int, float],
    *,
    margin: float = 0.15,
) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2, _ = box
    pad_x = int(round((x2 - x1) * margin))
    pad_y = int(round((y2 - y1) * margin))
    y_start = max(0, y1 - pad_y)
    y_end = min(height, y2 + pad_y)
    x_start = max(0, x1 - pad_x)
    x_end = min(width, x2 + pad_x)
    return image[y_start:y_end, x_start:x_end]


def evaluate_folder(
    folder: str | Path,
    *,
    encodings_path: str | Path = DEFAULT_ENCODINGS_PATH,
    threshold: float | None = None,
    cropped: bool = False,
) -> list[tuple[Path, int, str, float]]:
    """Recognize faces in `folder`, returning `(path, idx, name, score)`."""
    root = Path(folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Test image folder not found: {root}")

    image_paths = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    results: list[tuple[Path, int, str, float]] = []

    for img_path in image_paths:
        image = cv2.imread(str(img_path))
        if image is None or image.size == 0:
            logger.warning("Skipping unreadable image: %s", img_path)
            continue

        if cropped:
            crops = [image]
        else:
            boxes = detect_faces(image)
            crops = [_crop_face_box(image, box) for box in boxes]

        if not crops:
            logger.info("No faces detected in %s.", img_path)
            continue

        for face_idx, crop in enumerate(crops):
            if crop.size == 0:
                continue
            vec = embed(crop)
            name, score = match(
                vec, threshold=threshold, encodings_path=encodings_path
            )
            results.append((img_path, face_idx, name, score))

    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recognize faces in a folder of test images."
    )
    parser.add_argument("folder", help="Folder containing test images.")
    parser.add_argument(
        "--encodings",
        default=str(DEFAULT_ENCODINGS_PATH),
        help="Path to encodings.pkl.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional cosine distance threshold override.",
    )
    parser.add_argument(
        "--cropped",
        action="store_true",
        help="Treat each image as an already-cropped face.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint printing recognized name and score for a folder."""
    setup_logging(settings)
    args = _build_parser().parse_args(argv)
    rows = evaluate_folder(
        args.folder,
        encodings_path=args.encodings,
        threshold=args.threshold,
        cropped=args.cropped,
    )
    for img_path, face_idx, name, score in rows:
        sys.stdout.write(
            f"{img_path}\tface#{face_idx}\t{name}\t{score:.4f}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
