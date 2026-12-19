"""Face enrollment CLI and encoding store management for FaceWatch."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import pickle
from typing import Any, Sequence

import cv2
import numpy as np

from config import settings, setup_logging
from detector import detect_faces
from frame_source import FrameSource
from recognizer import embed, get_backend_name

logger = logging.getLogger("facewatch.enroll")

ENCODINGS_VERSION = 1
DEFAULT_ENCODINGS_PATH = Path("encodings.pkl")
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})


def _crop_face(
    image: np.ndarray,
    box: tuple[int, int, int, int, float],
    *,
    margin: float = 0.15,
) -> np.ndarray:
    """Crop a detected face box with optional relative margin."""
    height, width = image.shape[:2]
    x1, y1, x2, y2, _ = box
    pad_x = int(round((x2 - x1) * margin))
    pad_y = int(round((y2 - y1) * margin))
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(width, x2 + pad_x)
    cy2 = min(height, y2 + pad_y)
    return image[cy1:cy2, cx1:cx2]


def _average_embeddings(vectors: list[np.ndarray]) -> np.ndarray:
    """Compute an L2-normalized centroid from a non-empty list of vectors."""
    stacked = np.vstack([np.asarray(v, dtype=np.float32) for v in vectors])
    mean = stacked.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm <= 0.0:
        raise ValueError("Averaged embedding has zero norm.")
    return (mean / norm).astype(np.float32)


def load_encodings(
    encodings_path: str | Path = DEFAULT_ENCODINGS_PATH,
) -> dict[str, Any]:
    """Load enrolled face encodings from disk, or return an empty store."""
    path = Path(encodings_path)
    if not path.is_file():
        return {
            "version": ENCODINGS_VERSION,
            "backend": "unknown",
            "people": {},
        }
    with path.open("rb") as handle:
        data = pickle.load(handle)
    if not isinstance(data, dict) or "people" not in data:
        raise ValueError(f"Invalid encodings file format: {path}")
    return data


def save_encodings(
    people: dict[str, dict[str, Any]],
    encodings_path: str | Path = DEFAULT_ENCODINGS_PATH,
    *,
    backend: str | None = None,
) -> Path:
    """Persist embeddings-only enrollment data with a version field."""
    path = Path(encodings_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": ENCODINGS_VERSION,
        "backend": backend or get_backend_name(),
        "people": people,
    }
    with path.open("wb") as handle:
        pickle.dump(payload, handle)
    logger.info(
        "Saved %d enrolled person(s) to %s (version=%d).",
        len(people),
        path,
        ENCODINGS_VERSION,
    )
    return path


def _build_person_record(vectors: list[np.ndarray]) -> dict[str, Any]:
    return {
        "embedding": _average_embeddings(vectors),
        "embeddings": [np.asarray(v, dtype=np.float32) for v in vectors],
        "count": len(vectors),
    }


def _extract_single_face_embedding(
    image: np.ndarray,
    label: str,
) -> np.ndarray | None:
    """Detect faces, require exactly one face, and return its embedding."""
    faces = detect_faces(image)
    if len(faces) == 0:
        logger.warning("Skipping %s: no face detected.", label)
        return None
    if len(faces) > 1:
        logger.warning(
            "Skipping %s: expected exactly 1 face, found %d.",
            label,
            len(faces),
        )
        return None
    face_crop = _crop_face(image, faces[0])
    if face_crop.size == 0:
        logger.warning("Skipping %s: cropped face region is empty.", label)
        return None
    try:
        return embed(face_crop)
    except Exception as exc:
        logger.warning("Skipping %s: embedding failed (%s).", label, exc)
        return None


def enroll_from_directory(
    known_dir: str | Path | None = None,
    encodings_path: str | Path = DEFAULT_ENCODINGS_PATH,
) -> dict[str, Any]:
    """Enroll all people from `known/<PersonName>/*.jpg` into `encodings.pkl`.

    Requires exactly one detected face per photo; skips and logs invalid files.
    Stores embeddings only (no extra photo copies).
    """
    root = Path(settings.known_dir if known_dir is None else known_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Known faces directory not found: {root}")

    people: dict[str, dict[str, Any]] = {}
    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        person_name = person_dir.name.strip()
        if not person_name or person_name.startswith("."):
            continue

        image_paths = sorted(
            p
            for p in person_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_paths:
            logger.warning("Skipping %s: no image files found.", person_dir)
            continue

        vectors: list[np.ndarray] = []
        for img_path in image_paths:
            image = cv2.imread(str(img_path))
            if image is None or image.size == 0:
                logger.warning("Skipping %s: unreadable image file.", img_path)
                continue
            vec = _extract_single_face_embedding(image, str(img_path))
            if vec is not None:
                vectors.append(vec)

        if not vectors:
            logger.warning(
                "No valid single-face photos for %r; person not enrolled.",
                person_name,
            )
            continue

        people[person_name] = _build_person_record(vectors)
        logger.info(
            "Enrolled %r from %d/%d valid photo(s).",
            person_name,
            len(vectors),
            len(image_paths),
        )

    save_encodings(people, encodings_path)
    return load_encodings(encodings_path)


def add_person_from_webcam(
    name: str,
    *,
    num_photos: int = 5,
    source: int | str | Path | None = None,
    encodings_path: str | Path = DEFAULT_ENCODINGS_PATH,
    show_preview: bool = True,
    max_attempts: int = 150,
) -> int:
    """Capture `num_photos` webcam frames and store embeddings only.

    Returns the number of embeddings captured and saved for `name`.
    """
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Person name cannot be empty.")
    if num_photos < 1:
        raise ValueError("num_photos must be >= 1.")

    store = load_encodings(encodings_path)
    people: dict[str, dict[str, Any]] = dict(store.get("people", {}))
    existing = list(people.get(clean_name, {}).get("embeddings", []))

    captured: list[np.ndarray] = []
    window_name = f"FaceWatch Enroll - {clean_name} (press 'q' to cancel)"

    with FrameSource(source) as reader:
        attempts = 0
        while len(captured) < num_photos and attempts < max_attempts:
            attempts += 1
            ok, frame = reader.read()
            if not ok:
                if not reader.is_live:
                    break
                continue

            vec = _extract_single_face_embedding(
                frame, f"webcam:{clean_name}#{attempts}"
            )
            if vec is not None:
                captured.append(vec)
                logger.info(
                    "Captured sample %d/%d for %r.",
                    len(captured),
                    num_photos,
                    clean_name,
                )

            if show_preview:
                overlay = frame.copy()
                cv2.putText(
                    overlay,
                    f"Enrolling {clean_name}: {len(captured)}/{num_photos}",
                    (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(window_name, overlay)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    logger.info("Webcam enrollment cancelled by user.")
                    break

    if show_preview:
        cv2.destroyAllWindows()

    if not captured:
        logger.warning(
            "No valid single-face samples captured for %r; store unchanged.",
            clean_name,
        )
        return 0

    combined = existing + captured
    people[clean_name] = _build_person_record(combined)
    save_encodings(people, encodings_path)
    return len(captured)


def delete_person(
    name: str,
    *,
    encodings_path: str | Path = DEFAULT_ENCODINGS_PATH,
) -> bool:
    """Remove an enrolled person from `encodings.pkl`."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Person name cannot be empty.")

    path = Path(encodings_path)
    if not path.is_file():
        logger.warning("Encodings file not found: %s", path)
        return False

    store = load_encodings(path)
    people: dict[str, dict[str, Any]] = dict(store.get("people", {}))
    if clean_name not in people:
        logger.warning("Person %r not found in %s.", clean_name, path)
        return False

    del people[clean_name]
    save_encodings(people, path, backend=store.get("backend"))
    logger.info("Deleted %r from %s.", clean_name, path)
    return True


def list_enrolled(
    encodings_path: str | Path = DEFAULT_ENCODINGS_PATH,
) -> list[str]:
    """Return sorted names of all enrolled people in `encodings.pkl`."""
    store = load_encodings(encodings_path)
    return sorted(store.get("people", {}).keys())


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FaceWatch enrollment tool (embeddings only)."
    )
    parser.add_argument(
        "--encodings",
        default=str(DEFAULT_ENCODINGS_PATH),
        help="Path to encodings.pkl output file.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build_cmd = sub.add_parser(
        "build", help="Enroll all people from known/<PersonName>/*.jpg."
    )
    build_cmd.add_argument(
        "--known-dir",
        default=None,
        help="Directory containing <PersonName> subfolders.",
    )

    add_cmd = sub.add_parser(
        "add", help="Capture 5 webcam photos and enroll a person."
    )
    add_cmd.add_argument("name", help="Person name to enroll.")
    add_cmd.add_argument(
        "--count", type=int, default=5, help="Number of photos to capture."
    )
    add_cmd.add_argument(
        "--source", default=None, help="Optional camera source override."
    )
    add_cmd.add_argument(
        "--no-preview",
        action="store_true",
        help="Disable OpenCV preview window.",
    )

    del_cmd = sub.add_parser(
        "delete", help="Delete an enrolled person from encodings.pkl."
    )
    del_cmd.add_argument("name", help="Person name to delete.")

    sub.add_parser("list", help="List enrolled people in encodings.pkl.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for enrollment operations."""
    setup_logging(settings)
    args = _build_parser().parse_args(argv)

    if args.command == "build":
        data = enroll_from_directory(args.known_dir, args.encodings)
        logger.info("Enrolled people: %s", sorted(data["people"].keys()))
        return 0

    if args.command == "add":
        count = add_person_from_webcam(
            args.name,
            num_photos=args.count,
            source=args.source,
            encodings_path=args.encodings,
            show_preview=not args.no_preview,
        )
        return 0 if count > 0 else 1

    if args.command == "delete":
        deleted = delete_person(args.name, encodings_path=args.encodings)
        return 0 if deleted else 1

    if args.command == "list":
        names = list_enrolled(args.encodings)
        logger.info("Enrolled (%d): %s", len(names), names)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
