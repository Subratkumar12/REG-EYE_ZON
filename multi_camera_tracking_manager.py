
"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye LPR )
* -==============================================================================
* Name    :multi_camera_tracking_manager.py
*
*Change History
* 19-01-2026 Subrat Kumar Nayak	created to This file manages multiple camera-specific SORT tracking instances
and routes detections per camera to maintain consistent object tracking across all video streams..
*
***********************************************************************************
"""

import logging
import threading
from typing import Dict, List, Optional

import numpy as np

from modules.tracking.tracking_manager import TrackingManager, TrackBox
from modules.utils.config_manager import cfg

logger = logging.getLogger(__name__)


class MultiCameraTrackingManager:

    def __init__(
        self,
        cam_ids:       List[int],
        max_age:       int   = None,
        min_hits:      int   = None,
        iou_threshold: float = None,
    ):
        self._lock    = threading.Lock()
        self._trackers: Dict[int, TrackingManager] = {}

        max_age       = max_age       if max_age       is not None else cfg.tracking_max_age
        min_hits      = min_hits      if min_hits      is not None else cfg.tracking_min_hits
        iou_threshold = iou_threshold if iou_threshold is not None else cfg.tracking_iou_threshold

        for cam_id in cam_ids:
            self._trackers[cam_id] = TrackingManager(
                cam_name      = f"Cam-{cam_id}",
                max_age       = max_age,
                min_hits      = min_hits,
                iou_threshold = iou_threshold,
            )

        logger.info(
            "[MultiTrack] Initialised %d tracker(s)  max_age=%d  min_hits=%d  iou=%.2f",
            len(self._trackers), max_age, min_hits, iou_threshold,
        )

    # ------------------------------------------------------------------ #
    # Core update
    # ------------------------------------------------------------------ #

    def update(
        self,
        cam_id:   int,
        result,
        frame_id: int,
        run_track: bool = True,
    ) -> List[TrackBox]:
        """
        Build a detection array from result.detections, pass it (and the
        raw Detection objects) to the per-camera TrackingManager so SORT
        can assign labels correctly via IoU matching.

        Always calls tracker.update() — even with an empty array — so
        SORT advances age counters and ghost tracks expire on schedule.

        Returns the list of confirmed TrackBox objects for this frame.
        """
        with self._lock:
            tracker = self._trackers.get(cam_id)

        if tracker is None:
            logger.warning("[MultiTrack] No tracker for cam_id=%d", cam_id)
            return []

        # ── Build (N, 5) det array [x1, y1, x2, y2, conf] ─────────────
        detections = getattr(result, "detections", []) if result is not None else []

        if detections:
            det_array = np.array(
                [[*det.bbox, det.confidence] for det in detections],
                dtype=np.float32,
            )
        else:
            det_array = np.empty((0, 5), dtype=np.float32)

        # ── Always call update so SORT ages tracks correctly ────────────
        tracks = tracker.update(
            det_array  = det_array,
            frame_id   = frame_id,
            detections = detections,   # ← pass raw detections for label resolution
        )

        return tracks

    # ------------------------------------------------------------------ #
    # Get last confirmed tracks without running SORT again
    # ------------------------------------------------------------------ #

    def get_last_tracks(self, cam_id: int) -> List[TrackBox]:
        """
        Return the cached confirmed tracks from the last update() call
        for this camera WITHOUT advancing SORT.

        Only used by the display loop on frames where no new detection
        result arrived — update() must have been called at least once
        this display cycle so tracks are not permanently stale.
        """
        with self._lock:
            tracker = self._trackers.get(cam_id)
        if tracker is None:
            return []
        return tracker.get_last_tracks()

    # ------------------------------------------------------------------ #
    # Accessors
    # ------------------------------------------------------------------ #

    def get_tracker(self, cam_id: int) -> Optional[TrackingManager]:
        with self._lock:
            return self._trackers.get(cam_id)

    def get_tracker_ids(self) -> List[int]:
        with self._lock:
            return sorted(self._trackers.keys())

    def reset(self, cam_id: int = None):
        """
        Reset one or all trackers — preserves track ID counter so IDs
        never recycle within a session.
        """
        with self._lock:
            if cam_id is not None:
                tracker = self._trackers.get(cam_id)
                if tracker:
                    tracker.reset()
                    logger.info("[MultiTrack] Reset tracker for cam_id=%d", cam_id)
            else:
                for tracker in self._trackers.values():
                    tracker.reset()
                logger.info("[MultiTrack] Reset all %d tracker(s)", len(self._trackers))

    # ------------------------------------------------------------------ #
    # Stats
    # ------------------------------------------------------------------ #

    def print_stats(self):
        with self._lock:
            trackers = list(self._trackers.items())
        for cam_id, tracker in trackers:
            logger.info(
                "[MultiTrack] cam_id=%d  updates=%d  dets=%d  tracks_out=%d",
                cam_id,
                tracker._n_updates,
                tracker._n_dets,
                tracker._n_tracks_out,
            )