
"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye LPR )
* -==============================================================================
* Name    :camera_manager.py
*
*Change History
* 19-01-2025 Subrat Kumar Nayak	Created to manage camera streams—connecting, capturing frames, handling reconnections, and ensuring smooth real-time video flow.
*
***********************************************************************************
"""

import os
import cv2
import threading
import time
import logging
from collections import deque
from typing import Optional

from modules.utils.config_manager import cfg

logger = logging.getLogger(__name__)

MAX_DRAIN_GRABS = cfg.max_drain_grabs

# ── Timeout constants (ms) ─────────────────────────────────────────────────
_OPEN_TIMEOUT_MS: int  = 5_000
_READ_TIMEOUT_MS: int  = 3_000

_WARMUP_SLEEP_S: float = 1.0
_WARMUP_FRAMES:  int   = 5

_FFMPEG_OPTIONS: dict = {
    "rtsp_transport": "tcp",
    "fflags":         "nobuffer+genpts",
    "flags":          "low_delay",
    "stimeout":       "5000000",
}


def _apply_ffmpeg_options() -> None:
    options_str = "|".join(f"{k}|{v}" for k, v in _FFMPEG_OPTIONS.items())
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = options_str
    # os.environ['FFMPEG_OPTIONS']=options_str


class CameraManager:
    def __init__(
        self,
        cam_id:                 int,
        source:                 str,
        name:                   str   = None,
        reconnect_interval:     float = None,
        max_reconnect_interval: float = None,
        capture_backend:        int   = None,
        target_fps:             float = None,
        sn_manager                    = None,
    ):
        self.cam_id  = cam_id
        self.source  = source
        self.name    = name or f"Camera-{cam_id}"

        self.reconnect_interval = (
            reconnect_interval if reconnect_interval is not None
            else cfg.reconnect_interval
        )
        self.max_reconnect_interval = (
            max_reconnect_interval if max_reconnect_interval is not None
            else cfg.max_reconnect_interval
        )
        self._target_fps = (
            target_fps if target_fps is not None else cfg.target_fps
        )
        self._min_frame_interval = 1.0 / max(self._target_fps, 1.0)

        self._sn_manager           = sn_manager
        self._stream_was_connected = False

        self._cap            = None
        self._stop_event     = threading.Event()
        self._thread         = None
        self._frame          = None
        self._frame_ts       = 0.0
        self._frame_counter  = 0
        self._lock           = threading.Lock()

        # True after we successfully decode at least one frame on this
        # connection. Drain is skipped until this is set so we never
        # discard the IDR frame that carries VPS/SPS/PPS.
        self._first_frame_received: bool = False

        self.frames_captured = 0
        self.frames_dropped  = 0
        self._fps_times: deque = deque(maxlen=30)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _connect(self) -> bool:
        self._release_cap()
        self._first_frame_received = False  # reset so drain skips on reconnect too

        logger.info("[%s] Opening stream (HEVC/TCP) -> %s", self.name, self.source)

        # Inject FFmpeg options before open so OpenCV reads them
        _apply_ffmpeg_options()

        cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, _OPEN_TIMEOUT_MS)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, _READ_TIMEOUT_MS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            logger.error("[%s] Connection failed -> %s", self.name, self.source)
            cap.release()
            return False

        # ── RTSP warm-up ───────────────────────────────────────────────
        # The RTSP server needs a moment after the TCP handshake to start
        # sending RTP packets. Without this pause the very first grab()
        # returns False and triggers an immediate reconnect loop even
        # though the connection itself succeeded.
        #
        # 1. Sleep _WARMUP_SLEEP_S to let the server begin streaming.
        # 2. Discard _WARMUP_FRAMES dummy grab()s to flush any partial
        #    data that accumulated during the sleep so the next real
        #    retrieve() gets a complete, decodable frame.
        logger.info(
            "[%s] Warming up stream (%.1fs sleep + %d dummy grabs)...",
            self.name, _WARMUP_SLEEP_S, _WARMUP_FRAMES,
        )
        time.sleep(_WARMUP_SLEEP_S)
        for _ in range(_WARMUP_FRAMES):
            cap.grab()  # discard — just priming the buffer

        self._cap = cap
        logger.info("[%s] Connected and warmed up", self.name)
        return True

    def _release_cap(self):
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None

    # ── Notification helpers ───────────────────────────────────────────

    def _notify_disconnected(self):
        if self._sn_manager is not None and self._stream_was_connected:
            try:
                self._sn_manager.on_camera_disconnected(self.cam_id, self.name)
            except Exception as exc:
                logger.warning(
                    "[%s] sn_manager.on_camera_disconnected raised: %s", self.name, exc
                )
        self._stream_was_connected = False

    def _notify_connected(self):
        if self._sn_manager is not None:
            try:
                self._sn_manager.on_camera_connected(self.cam_id, self.name)
            except Exception as exc:
                logger.warning(
                    "[%s] sn_manager.on_camera_connected raised: %s", self.name, exc
                )
        self._stream_was_connected = True

    # ------------------------------------------------------------------ #
    # RTSP buffer drain — skipped until first IDR is decoded
    # ------------------------------------------------------------------ #

    def _drain_rtsp_buffer(self) -> bool:
        """
        Drain stale frames from the RTSP/FFmpeg buffer to reach the live edge.

        HEVC / IDR safety:
          On the very first call after a (re)connect, _first_frame_received is
          False. We do a single grab() without the drain loop so the very next
          retrieve() gets the IDR frame intact. The HEVC decoder needs the
          VPS/SPS/PPS that are embedded in that IDR before it can decode
          anything else. Draining past the IDR is what caused the
          "VPS 0 does not exist" and "PPS id out of range" errors.

        After the first frame succeeds, normal drain resumes so we stay at
        the live edge and do not accumulate latency.

        Returns True if ready to retrieve(), False if stream is dead.
        """
        if not self._first_frame_received:
            # First frame after connect: single grab only — do NOT drain
            return self._cap.grab()

        # Subsequent frames: drain to live edge
        if not self._cap.grab():
            return False

        for _ in range(MAX_DRAIN_GRABS - 1):
            t0         = time.monotonic()
            ok         = self._cap.grab()
            elapsed_ms = (time.monotonic() - t0) * 1000
            if not ok:
                return False
            if elapsed_ms > 1.0:
                break   # buffer empty — we are at live edge

        return True

    # ------------------------------------------------------------------ #
    # Capture loop
    # ------------------------------------------------------------------ #

    def _capture_loop(self):
        interval       = self.reconnect_interval
        last_loop_time = 0.0

        while not self._stop_event.is_set():

            # ── Reconnect if needed ────────────────────────────────────
            if self._cap is None or not self._cap.isOpened():
                self._notify_disconnected()
                logger.warning("[%s] Reconnecting in %.1fs ...", self.name, interval)
                if self._stop_event.wait(timeout=interval):
                    break
                if not self._connect():
                    interval = min(interval * 2, self.max_reconnect_interval)
                    continue
                interval = self.reconnect_interval
                self._notify_connected()
                continue

            # ── Frame-rate throttle ────────────────────────────────────
            now     = time.monotonic()
            elapsed = now - last_loop_time
            if elapsed < self._min_frame_interval:
                time.sleep(self._min_frame_interval - elapsed)
                continue

            last_loop_time = time.monotonic()

            # ── Grab (+ drain after first IDR) ─────────────────────────
            if not self._drain_rtsp_buffer():
                logger.warning("[%s] grab() failed -- stream lost", self.name)
                self.frames_dropped += 1
                self._release_cap()
                self._notify_disconnected()
                continue

            ret, frame = self._cap.retrieve()
            if not ret or frame is None:
                logger.warning("[%s] retrieve() failed", self.name)
                self.frames_dropped += 1
                continue

            # Mark first frame received — drain enabled from next iteration
            if not self._first_frame_received:
                self._first_frame_received = True
                logger.info(
                    "[%s] First HEVC frame decoded OK — drain enabled", self.name
                )

            # ── Store frame ───────────────────────────────────────────
            with self._lock:
                self._frame          = frame
                self._frame_ts       = time.monotonic()
                self._frame_counter += 1
                self.frames_captured += 1
                self._fps_times.append(self._frame_ts)

        self._release_cap()
        logger.info("[%s] Capture loop exited", self.name)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def start(self):
        if self._thread and self._thread.is_alive():
            logger.warning("[%s] Already running", self.name)
            return
        self._stop_event.clear()

        if self._connect():
            self._notify_connected()
        else:
            self._notify_disconnected()

        self._thread = threading.Thread(
            target = self._capture_loop,
            name   = f"capture-{self.name}",
            daemon = True,
        )
        self._thread.start()
        logger.info("[%s] Started", self.name)

    def stop(self, timeout: float = 5.0):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=timeout)
        logger.info(
            "[%s] Stopped | captured=%d dropped=%d",
            self.name, self.frames_captured, self.frames_dropped,
        )

    def get_frame(self):
        """Returns (frame, timestamp, frame_counter)."""
        with self._lock:
            return self._frame, self._frame_ts, self._frame_counter

    @property
    def capture_fps(self) -> float:
        with self._lock:
            times = self._fps_times
            if len(times) < 2:
                return 0.0
            span = times[-1] - times[0]
            return (len(times) - 1) / span if span > 0 else 0.0

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()