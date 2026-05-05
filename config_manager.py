
"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye LPR )
* -==============================================================================
* Name    :config_manager.py
*
*Change History
* 19-01-2026 Subrat Kumar Nayak	created to This file manages multiple camera-specific SORT tracking instances
and routes detections per camera to maintain consistent object tracking across all video streams..
*
***********************************************************************************
"""
from __future__ import annotations

import configparser
import logging
import os
from functools import cached_property
from pathlib import Path
from typing import Optional

_RAISE = object()

logger = logging.getLogger(__name__)


def _find_config_file() -> Path:
    env_path = os.environ.get("ZONE_CONFIG")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        logger.warning("[Config] ZONE_CONFIG points to missing file: %s", env_path)

    cwd_path = Path.cwd() / "config.ini"
    if cwd_path.is_file():
        return cwd_path

    repo_path = Path(__file__).resolve().parent.parent.parent / "config.ini"
    if repo_path.is_file():
        return repo_path

    local_path = Path(__file__).resolve().parent / "config.ini"
    if local_path.is_file():
        return local_path

    raise FileNotFoundError(
        "config.ini not found. Searched:\n"
        f"  ZONE_CONFIG env  : {env_path}\n"
        f"  CWD              : {cwd_path}\n"
        f"  Repo root        : {repo_path}\n"
        f"  utility/         : {local_path}"
    )


class ConfigManager:
    def __init__(self, config_path: Optional[str | Path] = None):
        self._path: Path = Path(config_path) if config_path else _find_config_file()
        self._cp = configparser.ConfigParser(interpolation=None)
        self._cp.read(str(self._path))
        logger.info("[Config] Loaded from: %s", self._path)

    # ------------------------------------------------------------------ #
    # Raw ConfigParser pass-throughs
    # ------------------------------------------------------------------ #

    def get(self, section: str, key: str, *, fallback=_RAISE) -> str:
        if fallback is _RAISE:
            return self._cp.get(section, key)
        return self._cp.get(section, key, fallback=fallback)

    def getint(self, section: str, key: str, *, fallback=_RAISE) -> int:
        if fallback is _RAISE:
            return self._cp.getint(section, key)
        return self._cp.getint(section, key, fallback=fallback)

    def getfloat(self, section: str, key: str, *, fallback=_RAISE) -> float:
        if fallback is _RAISE:
            return self._cp.getfloat(section, key)
        return self._cp.getfloat(section, key, fallback=fallback)

    def getboolean(self, section: str, key: str, *, fallback=_RAISE) -> bool:
        if fallback is _RAISE:
            return self._cp.getboolean(section, key)
        return self._cp.getboolean(section, key, fallback=fallback)

    # ------------------------------------------------------------------ #
    # [database]
    # ------------------------------------------------------------------ #

    @cached_property
    def db_server(self) -> str:
        return self.get("database", "server", fallback="ITDT23")

    @cached_property
    def db_database(self) -> str:
        return self.get("database", "database", fallback="ZONE_DB")

    @cached_property
    def db_user(self) -> str:
        return self.get("database", "user", fallback="sa")

    @cached_property
    def db_password(self) -> str:
        return self.get("database", "password", fallback="root1234")

    @cached_property
    def db_queue_size(self) -> int:
        return self.getint("database", "queue_size", fallback=200)

    # ------------------------------------------------------------------ #
    # [paths]
    # ------------------------------------------------------------------ #

    @cached_property
    def base_path_override(self) -> str:
        return self.get("paths", "base_path", fallback="").strip()

    # ------------------------------------------------------------------ #
    # [camera]
    # ------------------------------------------------------------------ #

    @cached_property
    def reconnect_interval(self) -> float:
        return self.getfloat("camera", "reconnect_interval", fallback=3.0)

    @cached_property
    def max_reconnect_interval(self) -> float:
        return self.getfloat("camera", "max_reconnect_interval", fallback=30.0)

    @cached_property
    def target_fps(self) -> float:
        return self.getfloat("camera", "target_fps", fallback=25.0)

    @cached_property
    def capture_backend_str(self) -> str:
        return self.get("camera", "capture_backend", fallback="ffmpeg").lower()

    @cached_property
    def capture_backend(self) -> int:
        import cv2
        _MAP = {
            "ffmpeg":    cv2.CAP_FFMPEG,
            "gstreamer": cv2.CAP_GSTREAMER,
            "v4l2":      cv2.CAP_V4L2,
            "dshow":     cv2.CAP_DSHOW,
            "any":       cv2.CAP_ANY,
        }
        backend = _MAP.get(self.capture_backend_str, cv2.CAP_FFMPEG)
        if self.capture_backend_str not in _MAP:
            logger.warning(
                "[Config] Unknown capture_backend '%s' -- falling back to CAP_FFMPEG",
                self.capture_backend_str,
            )
        return backend

    @cached_property
    def max_drain_grabs(self) -> int:
        return self.getint("camera", "max_drain_grabs", fallback=60)

    @cached_property
    def monitor_interval(self) -> float:
        return self.getfloat("camera", "monitor_interval", fallback=10.0)

    # ------------------------------------------------------------------ #
    # [display]
    # ------------------------------------------------------------------ #

    @cached_property
    def no_signal_width(self) -> int:
        return self.getint("display", "no_signal_width", fallback=1280)

    @cached_property
    def no_signal_height(self) -> int:
        return self.getint("display", "no_signal_height", fallback=720)

    @cached_property
    def win_w(self) -> int:
        return self.getint("display", "win_w", fallback=440)

    @cached_property
    def win_h(self) -> int:
        return self.getint("display", "win_h", fallback=220)

    @cached_property
    def grid_cols(self) -> int:
        return self.getint("display", "grid_cols", fallback=4)

    @cached_property
    def gap_x(self) -> int:
        return self.getint("display", "gap_x", fallback=4)

    @cached_property
    def gap_y(self) -> int:
        return self.getint("display", "gap_y", fallback=30)

    @cached_property
    def offset_x(self) -> int:
        return self.getint("display", "offset_x", fallback=0)

    @cached_property
    def offset_y(self) -> int:
        return self.getint("display", "offset_y", fallback=0)

    # ------------------------------------------------------------------ #
    # [detection]
    # ------------------------------------------------------------------ #

    @cached_property
    def model_path(self) -> str:
        return self.get("detection", "model_path", fallback="yolo11m.pt")

    @cached_property
    def conf_threshold(self) -> float:
        return self.getfloat("detection", "conf_threshold", fallback=0.4)

    @cached_property
    def input_size(self) -> int:
        return self.getint("detection", "input_size", fallback=640)

    @cached_property
    def detect_every_n_frames(self) -> int:
        return self.getint("detection", "detect_every_n_frames", fallback=4)

    @cached_property
    def max_concurrent_infer(self) -> int:
        return self.getint("detection", "max_concurrent_infer", fallback=2)

    # ------------------------------------------------------------------ #
    # [tracking]
    # ------------------------------------------------------------------ #

    @cached_property
    def tracking_max_age(self) -> int:
        return self.getint("tracking", "max_age", fallback=15)

    @cached_property
    def tracking_min_hits(self) -> int:
        return self.getint("tracking", "min_hits", fallback=2)

    @cached_property
    def tracking_iou_threshold(self) -> float:
        return self.getfloat("tracking", "iou_threshold", fallback=0.3)

    # ------------------------------------------------------------------ #
    # [events]
    # ------------------------------------------------------------------ #

    # @cached_property
    # def event_cooldown_sec(self) -> float:
    #     return self.getfloat("events", "event_cooldown_sec", fallback=10.0)

    @cached_property
    def stale_threshold(self) -> float:
        return self.getfloat("events", "stale_threshold", fallback=5.0)

    @cached_property
    def jpeg_quality(self) -> int:
        return self.getint("events", "jpeg_quality", fallback=75)

    # ------------------------------------------------------------------ #
    # [logging]
    # ------------------------------------------------------------------ #

    @cached_property
    def stats_interval(self) -> float:
        return self.getfloat("logging", "stats_interval", fallback=30.0)

    @cached_property
    def idle_sleep_ms(self) -> int:
        return self.getint("logging", "idle_sleep_ms", fallback=4)

    @cached_property
    def log_drive(self) -> str:
        """
        Single drive letter from config.ini [logging] log_drive, e.g. 'D'.
        Only the first alphabetic character is used; any trailing colon or
        slash supplied by the user is automatically stripped.
        Falls back to 'C' if the key is absent, blank, or not a valid letter.

        LogHandler converts this to the final folder:
            <drive>:\\Log Message\\
        """
        raw = self.get("logging", "log_drive", fallback="").strip()
        letter = next((ch for ch in raw if ch.isalpha()), "")
        if not letter:
            logger.warning(
                "[Config] [logging] log_drive is missing or invalid ('%s') -- defaulting to C", raw
            )
            return "C"
        return letter.upper()

    @cached_property
    def log_max_bytes(self) -> int:
        """Maximum size per log file before rotation (bytes). Default 10 MB."""
        return self.getint("logging", "log_max_bytes", fallback=10 * 1024 * 1024)

    @cached_property
    def log_backup_count(self) -> int:
        """Number of rotated log files to keep. Default 5."""
        return self.getint("logging", "log_backup_count", fallback=5)

    # ================================================================ #
    # [object_confidence] -- Per-object-subtype confidence thresholds
    # ================================================================ #

    def get_object_confidence(self, object_subtype: str) -> Optional[float]:
        """
        Returns the per-subtype confidence threshold from [object_confidence],
        or None if the section/key does not exist (caller falls back to
        global conf_threshold).

        Logic:
          1. If section [object_confidence] exists AND key exists -> return value
          2. If section exists but key missing -> return None (fallback)
          3. If section missing entirely -> return None (fallback)
        """
        normalized = object_subtype.lower().strip()

        if not self._cp.has_section("object_confidence"):
            return None

        if not self._cp.has_option("object_confidence", normalized):
            return None

        try:
            return self._cp.getfloat("object_confidence", normalized)
        except (ValueError, configparser.Error) as exc:
            logger.warning(
                "[Config] Invalid value for [object_confidence] %s: %s -- using global threshold",
                normalized, exc,
            )
            return None


# --------------------------------------------------------------------------- #
# Module-level singleton
# --------------------------------------------------------------------------- #

cfg = ConfigManager()