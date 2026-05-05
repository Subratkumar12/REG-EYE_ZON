
"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye LPR )
* -==============================================================================
* Name    :track_timer.py
*
*Change History
* 19-01-2026 Subrat Kumar Nayak	created to This file manages multiple camera-specific SORT tracking instances
and routes detections per camera to maintain consistent object tracking across all video streams..
*
***********************************************************************************
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from threading import Lock
from typing import Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# ── Thresholds (seconds) ───────────────────────────────────────────────────
THRESHOLD_NORMAL     = 10.0
THRESHOLD_SUSPICIOUS = 30.0
THRESHOLD_CRITICAL   = 50.0

# LABEL_NORMAL     = "Normal Activity"
# LABEL_SUSPICIOUS = "Suspicious Activity"
# LABEL_CRITICAL   = "Critical Alert"

LABEL_NORMAL     = "Safe"
LABEL_SUSPICIOUS = "Warning"
LABEL_CRITICAL   = "Critical"


def _label_for(elapsed: float) -> Optional[str]:
    if elapsed >= THRESHOLD_CRITICAL:
        return LABEL_CRITICAL
    if elapsed >= THRESHOLD_SUSPICIOUS:
        return LABEL_SUSPICIOUS
    if elapsed >= THRESHOLD_NORMAL:
        return LABEL_NORMAL
    return None


@dataclass
class TrackTimerResult:
    cam_id:        int
    track_id:      int
    elapsed_sec:   float
    current_label: Optional[str]  # None if below 10 s
    prev_label:    Optional[str]  # None on first update
    just_started:  bool           # True on the very first update for this track
    label_changed: bool           # True when tier upgraded this call


class _TrackState:
    __slots__ = ("start_time", "last_label")

    def __init__(self, start_time: float):
        self.start_time: float         = start_time
        self.last_label: Optional[str] = None


class TrackTimer:
    """Thread-safe dwell-time tracker for all (cam_id, track_id) pairs."""

    def __init__(self):
        self._states: Dict[Tuple[int, int], _TrackState] = {}
        self._lock = Lock()

    # ------------------------------------------------------------------ #

    def update(self, cam_id: int, track_id: int,
               now: Optional[float] = None) -> TrackTimerResult:
        """
        Record that (cam_id, track_id) is alive at `now`.
        Returns TrackTimerResult describing current state and any tier change.
        """
        if now is None:
            now = time.monotonic()

        key = (int(cam_id), int(track_id))

        with self._lock:
            state        = self._states.get(key)
            just_started = state is None
            if just_started:
                state = _TrackState(start_time=now)
                self._states[key] = state
                logger.debug("[TrackTimer] NEW  cam_id=%d  track_id=%d", cam_id, track_id)

            elapsed    = now - state.start_time
            prev_label = state.last_label
            curr_label = _label_for(elapsed)

            # Only mark label_changed when the tier actually upgrades
            label_changed = (curr_label is not None) and (curr_label != prev_label)
            if label_changed:
                state.last_label = curr_label
                logger.info(
                    "[TrackTimer] UPGRADE  cam_id=%d  track_id=%d  %.1fs  %s -> %s",
                    cam_id, track_id, elapsed, prev_label, curr_label,
                )

        return TrackTimerResult(
            cam_id        = cam_id,
            track_id      = track_id,
            elapsed_sec   = elapsed,
            current_label = curr_label,
            prev_label    = prev_label,
            just_started  = just_started,
            label_changed = label_changed,
        )

    # ------------------------------------------------------------------ #

    def remove(self, cam_id: int, track_id: int):
        """Explicitly remove a track when SORT drops it."""
        key = (int(cam_id), int(track_id))
        with self._lock:
            removed = self._states.pop(key, None)
        if removed:
            logger.debug("[TrackTimer] REMOVED  cam_id=%d  track_id=%d", cam_id, track_id)

    def purge_stale(self, cam_id: int, active_track_ids: set):
        """
        Remove tracked states for cam_id whose track_id is no longer active.
        Call after each frame's tracking update.
        """
        cam_id = int(cam_id)
        with self._lock:
            stale = [
                k for k in self._states
                if k[0] == cam_id and k[1] not in active_track_ids
            ]
            for k in stale:
                del self._states[k]
        if stale:
            logger.debug(
                "[TrackTimer] PURGED %d stale track(s) for cam_id=%d", len(stale), cam_id
            )

    def get_elapsed(self, cam_id: int, track_id: int,
                    now: Optional[float] = None) -> float:
        """Return elapsed seconds for a track, or 0.0 if not found."""
        if now is None:
            now = time.monotonic()
        key = (int(cam_id), int(track_id))
        with self._lock:
            state = self._states.get(key)
        return (now - state.start_time) if state else 0.0