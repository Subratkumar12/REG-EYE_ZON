"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye ZON )
* Name    : event_processor.py
*
* Change History
* 19-01-2026 Subrat Kumar Nayak  Created
* 27-04-2025                     Insert once per track_id per camera. If the
*                                same track_id is seen again, skip the insert.
***********************************************************************************
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import List, Set, Tuple

from modules.drawing.drawing import draw_event_frame
from modules.utils.log_handler import log_exception
from modules.zone.zone_service import find_zones_for_track

logger = logging.getLogger(__name__)


class _FilteredResult:
    __slots__ = ("_orig", "detections")

    def __init__(self, original, filtered_detections: list):
        object.__setattr__(self, "_orig", original)
        object.__setattr__(self, "detections", filtered_detections)

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, "_orig"), name)


def resolve_object_type(trk, detections) -> Tuple[str, str]:
    tx1, ty1, tx2, ty2 = trk.bbox
    cx, cy = (tx1 + tx2) / 2.0, (ty1 + ty2) / 2.0
    best_det, best_dist = None, float("inf")

    for det in detections:
        dx1, dy1, dx2, dy2 = det.bbox
        dist = (
            (((dx1 + dx2) / 2.0) - cx) ** 2 +
            (((dy1 + dy2) / 2.0) - cy) ** 2
        ) ** 0.5
        if dist < best_dist:
            best_dist, best_det = dist, det

    if best_det is not None and best_dist < 80.0:
        return best_det.object_type, best_det.object_sub_type

    return "Others", trk.label


class EventProcessor:

    def __init__(self, db_manager, count_manager, sn_manager, track_timer):
        self._db          = db_manager
        self._count       = count_manager
        self._sn          = sn_manager
        self._track_timer = track_timer

        # Tracks already inserted — key is (cam_id, track_id)
        self._inserted: Set[Tuple[int, int]] = set()

    def process(
        self,
        tracks:   list,
        result,
        cam_id:   int,
        cam_name: str,
        zones:    List[dict],
        now:      float,
    ) -> None:

        for trk in tracks:
            object_type, object_sub_type = resolve_object_type(trk, result.detections)

            policy     = self._db.get_type_specific_policy(cam_id, object_type)
            save_event = policy["event"]
            save_alarm = policy["alarm"]
            count_only = policy["count"] and not save_event and not save_alarm

            if not save_event and not save_alarm and not count_only:
                continue

            # Count once per track
            self._count.increment(
                camera_id       = cam_id,
                object_sub_type = object_sub_type,
                track_id        = trk.track_id,
            )

            if count_only:
                continue

            # If already inserted for this track_id, skip
            key = (cam_id, trk.track_id)
            if key in self._inserted:
                continue

            # Mark as inserted
            self._inserted.add(key)

            # Read detection type from track timer
            state = self._track_timer._states.get((int(cam_id), int(trk.track_id)))
            detection_type = state.last_label if state and state.last_label else "Safe"

            # Build snapshot
            matched_zones = find_zones_for_track(trk.bbox, zones)
            zone_name     = matched_zones[0]["name"] if matched_zones else "Default Zone"
            event_frame   = draw_event_frame(result.raw_frame, trk, matched_zones, cam_name)
            img_b64       = _frame_to_base64(event_frame)

            if not img_b64:
                logger.error("[EventProcessor] JPEG encode failed cam_id=%d", cam_id)
                continue

            # Save to DB
            try:
                self._db.save_to_db_queue(
                    object_id       = trk.track_id,
                    image_base64    = img_b64,
                    timestamp       = datetime.now(),
                    object_type     = object_type,
                    object_sub_type = object_sub_type,
                    camera_name     = cam_name,
                    camera_id       = cam_id,
                    gender          = "",
                    video_path      = None,
                    zone_name       = zone_name,
                    detection_type  = detection_type,
                )
            except Exception:
                log_exception(
                    f"save_to_db_queue failed cam_id={cam_id} track_id={trk.track_id}"
                )


import base64
import cv2 as _cv2
from modules.utils.config_manager import cfg as _cfg

_JPEG_QUALITY: int = _cfg.jpeg_quality


def _frame_to_base64(frame, quality: int = _JPEG_QUALITY) -> str:
    ok, buf = _cv2.imencode(".jpg", frame, [_cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode("utf-8") if ok else ""