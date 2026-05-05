
"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye LPR )
* -==============================================================================
* Name    :multi_camera_manager.py
*
*Change History
* 19-01-2025 Subrat Kumar Nayak	Created to manage multiple cameras by starting, monitoring, and restarting camera streams while providing access to their frames.
*
***********************************************************************************
"""


import logging
import threading
import time
from typing import Optional

from modules.camera.camera_manager import CameraManager
from modules.database.database_manager import DatabaseManager
from modules.utils.config_manager import cfg

logger = logging.getLogger(__name__)

# ── Window / grid config — read from config.ini ────────────────────────────
WIN_W     = cfg.win_w
WIN_H     = cfg.win_h
GRID_COLS = cfg.grid_cols
GAP_X     = cfg.gap_x
GAP_Y     = cfg.gap_y
OFFSET_X  = cfg.offset_x
OFFSET_Y  = cfg.offset_y


def window_position(index: int) -> tuple:
    col = index % GRID_COLS
    row = index // GRID_COLS
    x = OFFSET_X + col * (WIN_W + GAP_X)
    y = OFFSET_Y + row * (WIN_H + GAP_Y)
    return x, y


class MultiCameraManager:
    """
    Manages one CameraManager per active camera.

    Parameters
    ----------
    db_manager        : shared DatabaseManager instance
    monitor_interval  : seconds between health-check sweeps
                        (default from config.ini -> camera.monitor_interval)
    sn_manager        : optional SystemNotificationManager; forwarded to
                        each CameraManager for connect/disconnect events
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        monitor_interval: float = None,
        sn_manager=None,                    # ← SystemNotificationManager
    ):
        self._db              = db_manager
        self._sn_manager      = sn_manager  # ← stored for forwarding
        self._cameras: dict   = {}
        self._lock            = threading.Lock()
        self._monitor_interval = (
            monitor_interval if monitor_interval is not None else cfg.monitor_interval
        )
        self._monitor_thread  = None
        self._stop_monitor    = threading.Event()

    # ------------------------------------------------------------------ #
    # Camera config from DB
    # ------------------------------------------------------------------ #

    def _get_camera_config(self) -> list:
        cameras = self._db.fetch_all_cameras()
        config  = []
        for cam in cameras:
            if not cam.url:
                # logger.warning(
                #     "[MultiCamMgr] Cam-%-3d '%s' has no URL — skipped",
                #     cam.camera_id, cam.camera_name,
                # )
                continue
            config.append({
                "id":     cam.camera_id,
                "name":   cam.camera_name,
                "source": cam.url,
            })
        # logger.info(
        #     "[MultiCamMgr] Loaded %d camera(s) from DB (active with URL)",
        #     len(config),
        # )
        return config

    # ------------------------------------------------------------------ #
    # Add / remove
    # ------------------------------------------------------------------ #

    def add_camera(
        self,
        cam_id: int,
        source: str,
        name:   str = None,
        index:  int = 0,
    ):
        with self._lock:
            if cam_id in self._cameras:
                # logger.warning("[MultiCamMgr] Camera %d already registered", cam_id)
                return
            cam = CameraManager(
                cam_id     = cam_id,
                source     = source,
                name       = name,
                sn_manager = self._sn_manager,   # ← forwarded here
            )
            cam.start()
            self._cameras[cam_id] = cam
        # logger.info("[MultiCamMgr] Camera %d (%s) added", cam_id, name or source)

    def remove_camera(self, cam_id: int):
        with self._lock:
            cam = self._cameras.pop(cam_id, None)
        if cam:
            cam.stop()
            # logger.info("[MultiCamMgr] Camera %d removed", cam_id)

    # ------------------------------------------------------------------ #
    # Bulk
    # ------------------------------------------------------------------ #

    def load_cameras(self):
        config = self._get_camera_config()
        with self._lock:
            existing = set(self._cameras.keys())
        for idx, cam_data in enumerate(config):
            if cam_data["id"] not in existing:
                self.add_camera(
                    cam_id = cam_data["id"],
                    source = cam_data["source"],
                    name   = cam_data["name"],
                    index  = idx,
                )

    def start_all(self):
        self.load_cameras()
        self._start_monitor()
        with self._lock:
            total = len(self._cameras)
        # logger.info("[MultiCamMgr] Total cameras running: %d", total)

    def stop_all(self):
        self._stop_monitor.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5.0)
        with self._lock:
            cams = list(self._cameras.values())
        for cam in cams:
            cam.stop()
        # logger.info("[MultiCamMgr] All cameras stopped")

    # ------------------------------------------------------------------ #
    # Health monitor
    # ------------------------------------------------------------------ #

    def _monitor_loop(self):
        while not self._stop_monitor.wait(timeout=self._monitor_interval):
            with self._lock:
                cams = list(self._cameras.values())
            for cam in cams:
                if not cam.is_alive:
                    # logger.warning("[MONITOR] %s dead — restarting", cam.name)
                    cam.start()

    def _start_monitor(self):
        self._stop_monitor.clear()
        self._monitor_thread = threading.Thread(
            target = self._monitor_loop,
            name   = "cam-monitor",
            daemon = True,
        )
        self._monitor_thread.start()

    # ------------------------------------------------------------------ #
    # Frame access
    # ------------------------------------------------------------------ #

    def get_frame(self, cam_id: int) -> tuple:
        with self._lock:
            cam = self._cameras.get(cam_id)
        return cam.get_frame() if cam else (None, 0.0, 0)

    def get_all_frames(self) -> dict:
        with self._lock:
            items = list(self._cameras.items())
        return {cid: cam.get_frame() for cid, cam in items}

    def get_camera_ids(self) -> list:
        with self._lock:
            return sorted(self._cameras.keys())

    def get_cameras(self) -> dict:
        with self._lock:
            return dict(self._cameras)

    # ------------------------------------------------------------------ #
    # Stats
    # ------------------------------------------------------------------ #

    def print_stats(self):
        with self._lock:
            cams = list(self._cameras.values())
        # for cam in cams:
        #     logger.info(
        #         "[STATS] %s | captured=%d | dropped=%d | alive=%s",
        #         cam.name, cam.frames_captured, cam.frames_dropped, cam.is_alive,
        #     )
        #     print(
        #         "Frames Captured: %d" % cam.frames_captured,
        #         "Frames Dropped: %d"  % cam.frames_dropped,
        #     )