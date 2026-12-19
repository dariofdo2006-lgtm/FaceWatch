"""Configuration and logging setup for FaceWatch."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
from typing import Mapping, Sequence

from dotenv import dotenv_values, load_dotenv

DEFAULT_REQUIRED_KEYS: tuple[str, ...] = (
    "CAMERA_SOURCE",
    "TELEGRAM_TOKEN",
    "TELEGRAM_CHAT_ID",
    "DB_PATH",
    "LOG_LEVEL",
)

VALID_LOG_LEVELS: frozenset[str] = frozenset(
    {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
)

_TRUE_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})


class ConfigError(ValueError):
    """Raised when configuration loading or validation fails."""


def _parse_bool(raw: str, key: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ConfigError(
        f"Invalid boolean for {key}: {raw!r}. "
        "Expected true/false, 1/0, yes/no, or on/off."
    )


def _parse_int(raw: str, key: str, *, minimum: int | None = None) -> int:
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"Invalid integer for {key}: {raw!r}.") from exc
    if minimum is not None and value < minimum:
        raise ConfigError(f"{key} must be >= {minimum}, got {value}.")
    return value


def _parse_float(
    raw: str,
    key: str,
    *,
    min_exclusive: float | None = None,
    max_inclusive: float | None = None,
) -> float:
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"Invalid float for {key}: {raw!r}.") from exc
    if min_exclusive is not None and value <= min_exclusive:
        raise ConfigError(f"{key} must be > {min_exclusive}, got {value}.")
    if max_inclusive is not None and value > max_inclusive:
        raise ConfigError(f"{key} must be <= {max_inclusive}, got {value}.")
    return value


def _get_non_empty(
    values: Mapping[str, str | None],
    key: str,
    default: str | None = None,
) -> str:
    raw = values.get(key)
    if raw is None:
        if default is None:
            raise ConfigError(f"Missing required configuration key: {key}.")
        return default
    stripped = raw.strip()
    if not stripped:
        raise ConfigError(f"Configuration key {key} cannot be empty.")
    return stripped


def _get_optional(
    values: Mapping[str, str | None],
    key: str,
    default: str = "",
) -> str:
    raw = values.get(key)
    if raw is None:
        return default
    return raw.strip()


@dataclass(frozen=True)
class Settings:
    """Validated FaceWatch application configuration."""

    camera_source: str = "0"
    telegram_token: str = ""
    telegram_chat_id: str = ""
    match_threshold: float = 0.45
    alert_cooldown_sec: int = 60
    process_every_n_frames: int = 2
    quiet_mode: bool = False
    unknown_repeat_limit: int = 3
    db_path: str = "facewatch.db"
    log_level: str = "INFO"
    log_file: str = "logs/facewatch.log"
    known_dir: str = "known"
    snapshots_dir: str = "snapshots"
    frame_width: int = 640
    detection_confidence: float = 0.5
    liveness_enabled: bool = True
    dashboard_password: str = ""

    def __post_init__(self) -> None:
        if not self.camera_source.strip():
            raise ConfigError("CAMERA_SOURCE cannot be empty.")
        if not self.db_path.strip():
            raise ConfigError("DB_PATH cannot be empty.")
        if self.log_level.upper() not in VALID_LOG_LEVELS:
            raise ConfigError(
                f"Invalid LOG_LEVEL {self.log_level!r}. "
                f"Expected one of: {', '.join(sorted(VALID_LOG_LEVELS))}."
            )
        if not (0.0 < self.match_threshold <= 1.0):
            raise ConfigError(
                "MATCH_THRESHOLD must be in (0.0, 1.0], "
                f"got {self.match_threshold}."
            )
        if self.alert_cooldown_sec < 0:
            raise ConfigError(
                "ALERT_COOLDOWN_SEC must be >= 0, "
                f"got {self.alert_cooldown_sec}."
            )
        if self.process_every_n_frames < 1:
            raise ConfigError(
                "PROCESS_EVERY_N_FRAMES must be >= 1, "
                f"got {self.process_every_n_frames}."
            )
        if self.unknown_repeat_limit < 1:
            raise ConfigError(
                "UNKNOWN_REPEAT_LIMIT must be >= 1, "
                f"got {self.unknown_repeat_limit}."
            )
        if self.frame_width < 0:
            raise ConfigError(
                f"FRAME_WIDTH must be >= 0, got {self.frame_width}."
            )
        if not (0.0 < self.detection_confidence <= 1.0):
            raise ConfigError(
                "DETECTION_CONFIDENCE must be in (0.0, 1.0], "
                f"got {self.detection_confidence}."
            )

    @property
    def parsed_camera_source(self) -> int | str:
        """Return webcam index as int if numeric, else the stream URL/path."""
        if self.camera_source.isdigit():
            return int(self.camera_source)
        return self.camera_source

    def validate_required(
        self, keys: Sequence[str] = DEFAULT_REQUIRED_KEYS
    ) -> None:
        """Verify that every specified configuration key is populated."""
        missing: list[str] = []
        for key in keys:
            attr = key.lower()
            if not hasattr(self, attr):
                raise ConfigError(
                    f"Unknown required configuration key: {key}."
                )
            value = getattr(self, attr)
            if value is None or (isinstance(value, str) and not value.strip()):
                missing.append(key)
        if missing:
            raise ConfigError(
                f"Missing required configuration key(s): {', '.join(missing)}."
            )


def _read_env_mapping(
    env_path: str | Path | None,
    include_os_env: bool,
) -> dict[str, str | None]:
    if env_path is not None:
        path = Path(env_path)
        if not path.is_file():
            raise ConfigError(f"Configuration file not found: {path}")
        file_values = dotenv_values(path)
        if include_os_env:
            merged: dict[str, str | None] = dict(os.environ)
            merged.update(file_values)
            return merged
        return dict(file_values)

    default_env = Path(".env")
    if default_env.is_file():
        load_dotenv(dotenv_path=default_env, override=False)
    return dict(os.environ)


def _check_required_raw(
    values: Mapping[str, str | None],
    required_keys: Sequence[str],
) -> None:
    missing = [
        key
        for key in required_keys
        if values.get(key) is None or not str(values.get(key)).strip()
    ]
    if missing:
        raise ConfigError(
            f"Missing required configuration key(s): {', '.join(missing)}. "
            "Check your .env file or environment variables."
        )


def load_settings(
    env_path: str | Path | None = None,
    *,
    strict: bool = False,
    required_keys: Sequence[str] | None = None,
    include_os_env: bool = True,
) -> Settings:
    """Load and validate FaceWatch settings from .env and env vars.

    Args:
        env_path: Optional path to a .env file. When omitted, reads `.env` in
            the working directory (if present) alongside `os.environ`.
        strict: When True, requires all keys in `DEFAULT_REQUIRED_KEYS` to be
            explicitly provided and non-empty.
        required_keys: Optional explicit list of keys that must be present and
            non-empty. Implies validation of those keys.
        include_os_env: When `env_path` is provided, whether to include
            `os.environ` for keys absent from `env_path`.

    Returns:
        A validated `Settings` instance.

    Raises:
        ConfigError: If the env file is missing, required keys are absent, or
            any value fails type or range validation.
    """
    values = _read_env_mapping(env_path, include_os_env=include_os_env)

    keys_to_require: Sequence[str] = ()
    if required_keys is not None:
        keys_to_require = required_keys
    elif strict:
        keys_to_require = DEFAULT_REQUIRED_KEYS

    if keys_to_require:
        _check_required_raw(values, keys_to_require)

    log_level = _get_non_empty(values, "LOG_LEVEL", default="INFO").upper()

    return Settings(
        camera_source=_get_non_empty(values, "CAMERA_SOURCE", default="0"),
        telegram_token=_get_optional(values, "TELEGRAM_TOKEN", default=""),
        telegram_chat_id=_get_optional(values, "TELEGRAM_CHAT_ID", default=""),
        match_threshold=_parse_float(
            _get_non_empty(values, "MATCH_THRESHOLD", default="0.45"),
            "MATCH_THRESHOLD",
            min_exclusive=0.0,
            max_inclusive=1.0,
        ),
        alert_cooldown_sec=_parse_int(
            _get_non_empty(values, "ALERT_COOLDOWN_SEC", default="60"),
            "ALERT_COOLDOWN_SEC",
            minimum=0,
        ),
        process_every_n_frames=_parse_int(
            _get_non_empty(values, "PROCESS_EVERY_N_FRAMES", default="2"),
            "PROCESS_EVERY_N_FRAMES",
            minimum=1,
        ),
        quiet_mode=_parse_bool(
            _get_non_empty(values, "QUIET_MODE", default="false"),
            "QUIET_MODE",
        ),
        unknown_repeat_limit=_parse_int(
            _get_non_empty(values, "UNKNOWN_REPEAT_LIMIT", default="3"),
            "UNKNOWN_REPEAT_LIMIT",
            minimum=1,
        ),
        db_path=_get_non_empty(values, "DB_PATH", default="facewatch.db"),
        log_level=log_level,
        log_file=_get_non_empty(
            values, "LOG_FILE", default="logs/facewatch.log"
        ),
        known_dir=_get_non_empty(values, "KNOWN_DIR", default="known"),
        snapshots_dir=_get_non_empty(
            values, "SNAPSHOTS_DIR", default="snapshots"
        ),
        frame_width=_parse_int(
            _get_non_empty(values, "FRAME_WIDTH", default="640"),
            "FRAME_WIDTH",
            minimum=0,
        ),
        detection_confidence=_parse_float(
            _get_non_empty(values, "DETECTION_CONFIDENCE", default="0.5"),
            "DETECTION_CONFIDENCE",
            min_exclusive=0.0,
            max_inclusive=1.0,
        ),
        liveness_enabled=_parse_bool(
            _get_non_empty(values, "LIVENESS_ENABLED", default="true"),
            "LIVENESS_ENABLED",
        ),
        dashboard_password=_get_optional(
            values, "DASHBOARD_PASSWORD", default=""
        ),
    )


def setup_logging(
    app_settings: Settings | None = None,
    *,
    logger_name: str = "facewatch",
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 5,
) -> logging.Logger:
    """Configure console and rotating-file logging for FaceWatch.

    Args:
        app_settings: Optional settings with `log_level` and `log_file`.
            Defaults to the module-level `settings`.
        logger_name: Logger name to configure.
        max_bytes: Maximum size in bytes before log rotation.
        backup_count: Number of rotated log files to retain.

    Returns:
        Configured `logging.Logger` instance.
    """
    active = app_settings or settings
    level = getattr(logging, active.log_level.upper(), logging.INFO)

    log_path = Path(active.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        filename=log_path,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger


settings: Settings = load_settings(strict=False)
