
"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye LPR )
* -==============================================================================
* Name    :frame_utils.py
*
*Change History
* 19-01-2026 Subrat Kumar Nayak	created to This file manages multiple camera-specific SORT tracking instances
and routes detections per camera to maintain consistent object tracking across all video streams..
*
***********************************************************************************
"""

from __future__ import annotations

import base64
import time
from collections import deque

import cv2
import numpy as np

from modules.utils.config_manager import cfg

_JPEG_QUALITY: int = cfg.jpeg_quality


# ── JPEG / base-64 encoding ────────────────────────────────────────────────

def frame_to_base64(frame: np.ndarray, quality: int = _JPEG_QUALITY) -> str:
    """
    JPEG-encode *frame* and return a UTF-8 base-64 string.
    Returns an empty string if encoding fails.
    """
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("utf-8") if ok else ""


# ── Rolling-window display FPS tracker ────────────────────────────────────

class DisplayFPSTracker:
    """
    Measures the display-loop frame rate using a 30-sample rolling window.

    Previously this was the _display_fps() closure created inside main().
    Extracting it into a class makes it easy to inject or reset.

    Usage:
        fps_tracker = DisplayFPSTracker()
        ...
        fps = fps_tracker.tick()   # call once per display-loop iteration
    """

    def __init__(self, window: int = 30):
        self._deque: deque = deque(maxlen=window)

    def tick(self) -> float:
        """Record the current timestamp and return the current FPS estimate."""
        t = time.monotonic()
        self._deque.append(t)
        if len(self._deque) < 2:
            return 0.0
        span = self._deque[-1] - self._deque[0]
        return (len(self._deque) - 1) / span if span > 0 else 0.0