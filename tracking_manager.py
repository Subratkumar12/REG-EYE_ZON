"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye LPR )
* -==============================================================================
* Name    :tracking_manager.py
*
*Change History
* 19-01-2026 Subrat Kumar Nayak	created to It implements object tracking using SORT to assign consistent IDs to detections across video frames.
*
***********************************************************************************
"""

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from modules.tracking.sort import Sort

logger = logging.getLogger(__name__)

# Match threshold for best-confidence lookup
_IOU_MATCH_THRESH: float = 0.2


@dataclass
class TrackBox:
    track_id:   int
    bbox:       Tuple[int, int, int, int]
    confidence: float
    class_id:   int
    label:      str
    confirmed:  bool = True   # always True now — only confirmed tracks emitted


class TrackingManager:
    def __init__(
        self,
        cam_name:      str,
        max_age:       int   = 30,
        min_hits:      int   = 2,
        iou_threshold: float = 0.3,
    ):
        self.cam_name      = cam_name
        self.max_age       = max_age
        self.min_hits      = min_hits
        self.iou_threshold = iou_threshold

        self._sort = Sort(
            max_age       = max_age,
            min_hits      = min_hits,
            iou_threshold = iou_threshold,
        )

        # Last confirmed output — returned as-is on non-new frames
        self._last_tracks: List[TrackBox] = []

        self._n_updates    = 0
        self._n_dets       = 0
        self._n_tracks_out = 0
        self._last_log     = time.monotonic()

        logger.info(
            "[Tracker][%s] ready  max_age=%d  min_hits=%d  iou=%.2f",
            cam_name, max_age, min_hits, iou_threshold,
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def update(self, det_array: np.ndarray, frame_id: int, detections=None) -> List[TrackBox]:
        self._n_updates += 1
        n_dets = len(det_array) if det_array is not None else 0
        self._n_dets += n_dets

        if det_array is None or len(det_array) == 0:
            safe_dets = np.empty((0, 5), dtype=float)
        else:
            safe_dets = det_array.astype(float)

        confirmed_array, _ = self._sort.update(safe_dets)

        output: List[TrackBox] = []
        for row in confirmed_array:
            x1, y1, x2, y2, tid = row
            tid = int(tid)
            bbox = (int(x1), int(y1), int(x2), int(y2))
            conf = self._best_conf(bbox, safe_dets)

            # ── Resolve label and class_id from detections by best IoU ──
            label = "Unknown"
            class_id = -1
            if detections:
                tb = np.array(bbox, dtype=float)
                best_iou = -1.0
                for det in detections:
                    dx1, dy1, dx2, dy2 = det.bbox
                    ix1 = max(tb[0], dx1);
                    iy1 = max(tb[1], dy1)
                    ix2 = min(tb[2], dx2);
                    iy2 = min(tb[3], dy2)
                    iw = max(0.0, ix2 - ix1)
                    ih = max(0.0, iy2 - iy1)
                    inter = iw * ih
                    area_t = max(0.0, (tb[2] - tb[0]) * (tb[3] - tb[1]))
                    area_d = max(0.0, (dx2 - dx1) * (dy2 - dy1))
                    union = area_t + area_d - inter + 1e-7
                    iou = inter / union
                    if iou > best_iou:
                        best_iou = iou
                        if iou >= _IOU_MATCH_THRESH:
                            label = det.object_sub_type
                            class_id = det.class_id

            output.append(TrackBox(
                track_id=tid,
                bbox=bbox,
                confidence=conf,
                class_id=class_id,
                label=label,
                confirmed=True,
            ))

        self._last_tracks = output
        self._n_tracks_out += len(output)

        now = time.monotonic()
        if now - self._last_log >= 10.0:
            logger.info(
                "[Tracker][%s] frame=%d  updates=%d  dets=%d  tracks_out=%d  confirmed=%d",
                self.cam_name, frame_id,
                self._n_updates, self._n_dets, self._n_tracks_out, len(output),
            )
            self._last_log = now

        return output

    def get_last_tracks(self) -> List[TrackBox]:
        """
        Return the last confirmed output WITHOUT calling sort.update().
        Only used for display on frames where no new detection result
        arrived — callers must ensure update() was called at least once
        this display cycle so tracks are not permanently stale.
        """
        return self._last_tracks

    def reset(self):
        """
        Full reset — new Sort instance with id counter preserved so
        track IDs never recycle within a camera session.
        """
        saved_counter = self._sort._id_counter
        self._sort = Sort(
            max_age       = self.max_age,
            min_hits      = self.min_hits,
            iou_threshold = self.iou_threshold,
        )
        self._sort._id_counter = saved_counter
        self._last_tracks = []
        logger.info(
            "[Tracker][%s] reset (id counter preserved at %d)",
            self.cam_name, saved_counter[0],
        )

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    @staticmethod
    def _best_conf(
        track_bbox: Tuple[int, int, int, int],
        det_array:  np.ndarray,
    ) -> float:
        """
        Return the confidence of the detection most overlapping with
        track_bbox.  Falls back to 0.0 if det_array is empty.
        """
        if det_array is None or len(det_array) == 0:
            return 0.0

        tb = np.array(track_bbox, dtype=float)
        best_iou = -1.0
        best_c   = 0.0

        for row in det_array:
            dx1, dy1, dx2, dy2 = row[0], row[1], row[2], row[3]
            ix1 = max(tb[0], dx1);  iy1 = max(tb[1], dy1)
            ix2 = min(tb[2], dx2);  iy2 = min(tb[3], dy2)
            iw   = max(0.0, ix2 - ix1)
            ih   = max(0.0, iy2 - iy1)
            inter = iw * ih
            area_t = max(0.0, (tb[2] - tb[0]) * (tb[3] - tb[1]))
            area_d = max(0.0, (dx2 - dx1) * (dy2 - dy1))
            union  = area_t + area_d - inter + 1e-7
            iou    = inter / union
            if iou > best_iou:
                best_iou = iou
                best_c   = float(row[4]) if len(row) > 4 else 0.0

        return best_c if best_iou >= _IOU_MATCH_THRESH else 0.0