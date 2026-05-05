"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye ZON )
* Name    : frame_orchestrator.py
* Change History
* 19-01-2026 Subrat Kumar Nayak  Created
* 27-04-2025                     Removed last_event_time dict and cooldown
*                                argument from process() call.
***********************************************************************************
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List

import cv2

from modules.drawing.drawing import draw_tracks, make_no_signal, MIN_DRAW_CONF
from modules.event.event_processor import EventProcessor, _FilteredResult
from modules.utils.config_manager import cfg
from modules.utils.frame_utils import DisplayFPSTracker
from modules.zone.zone_service import get_pixel_zones, filter_detections_by_roi

logger = logging.getLogger(__name__)

STALE_THRESHOLD: float = cfg.stale_threshold

_IDLE_SLEEP_S: float = max(cfg.idle_sleep_ms / 1000.0, 0.005)
_WAIT_KEY_MS:  int   = 5


class FrameOrchestrator:

    def __init__(self,
        cam_ids:         List[int],
        cam_id_to_name:  Dict[int, str],
        raw_zones:       Dict[int, List[dict]],
        det_manager,
        track_manager,
        event_processor: EventProcessor,
        windows:         Dict[int, str],
    ):
        self._cam_ids         = cam_ids
        self._cam_id_to_name  = cam_id_to_name
        self._raw_zones       = raw_zones
        self._det_manager     = det_manager
        self._track_manager   = track_manager
        self._event_processor = event_processor
        self._windows         = windows

        self._last_frame_index: Dict[int, int]  = {cid: -1   for cid in cam_ids}
        self._last_display:     Dict[int, None]  = {cid: None for cid in cam_ids}

        # last_event_time dict removed — no cooldown tracking needed

        self._no_signal: Dict[int, object] = {
            cid: make_no_signal(f"Cam-{cid}") for cid in cam_ids
        }

        self._fps_tracker = DisplayFPSTracker()

    def run_once(self) -> bool:
        now = time.monotonic()
        fps = self._fps_tracker.tick()

        all_results = self._det_manager.get_all_results()
        any_new     = False

        for cam_id in self._cam_ids:
            result = all_results.get(cam_id)
            win    = self._windows[cam_id]

            if result is None or (now - result.timestamp) > STALE_THRESHOLD:
                cv2.imshow(win, self._no_signal[cam_id])
                self._last_display[cam_id] = None
                continue

            is_new = result.frame_index != self._last_frame_index[cam_id]

            if is_new:
                self._last_frame_index[cam_id] = result.frame_index
                any_new = True

                fh, fw = result.raw_frame.shape[:2]
                zones  = get_pixel_zones(
                    cam_id, self._raw_zones.get(cam_id, []), fw, fh
                )
                roi_dets    = filter_detections_by_roi(result.detections, zones)
                filt_result = _FilteredResult(result, roi_dets)

                tracks = self._track_manager.update(
                    cam_id    = cam_id,
                    result    = filt_result,
                    frame_id  = result.frame_index,
                    run_track = True,
                )

                cam_name = self._cam_id_to_name.get(cam_id)
                if cam_name is None:
                    logger.error(
                        "[Orchestrator] cam_id=%d missing from Camera_Details", cam_id
                    )
                else:
                    live = [t for t in tracks if t.confidence >= MIN_DRAW_CONF]

                    self._handle_track_timers(cam_id, cam_name, live, now)

                    if live:
                        self._event_processor.process(
                            tracks   = live,
                            result   = result,
                            cam_id   = cam_id,
                            cam_name = cam_name,
                            zones    = zones,
                            now      = now,
                        )

                self._last_display[cam_id] = draw_tracks(
                    frame        = result.raw_frame,
                    tracks       = tracks,
                    zones        = zones,
                    cam_name     = f"Cam-{cam_id}",
                    fps          = fps,
                    inference_ms = result.inference_ms,
                    n_dets       = len(result.detections),
                    n_roi_dets   = len(roi_dets),
                )

            if self._last_display[cam_id] is not None:
                cv2.imshow(win, self._last_display[cam_id])

        key = cv2.waitKey(_WAIT_KEY_MS) & 0xFF
        if key in (27, ord("q")):
            return False

        if not any_new:
            time.sleep(_IDLE_SLEEP_S)

        return True

    def _handle_track_timers(
        self,
        cam_id:   int,
        cam_name: str,
        live:     list,
        now:      float,
    ) -> None:
        track_timer = self._event_processor._track_timer
        db          = self._event_processor._db

        for trk in live:
            timer_result = track_timer.update(cam_id, trk.track_id, now)

            if timer_result.label_changed:
                db.update_detection_type(
                    cam_id         = cam_id,
                    track_id       = trk.track_id,
                    detection_type = timer_result.current_label,
                    camera_name    = cam_name,
                )

        active_ids = {t.track_id for t in live}
        track_timer.purge_stale(cam_id, active_ids)