"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye LPR )
* -==============================================================================
* Name    :multi_camera_detection_manager.py
*
*Change History
* 19-01-2026 Subrat Kumar Nayak	Manages multiple camera streams by loading configurations,
 starting detection pipelines for each camera, and providing centralized control and monitoring of all active cameras.


*
***********************************************************************************
"""

import logging
import threading

import numpy as np

from modules.camera.multi_camera_manager import MultiCameraManager
from modules.detection.detection_manager import DetectionManager, DetectionResult
from modules.utils.config_manager import cfg

logger = logging.getLogger(__name__)

# ── Detection config from config.ini ─────────────────────────────────────
MODEL_PATH     = cfg.model_path
CONF_THRESHOLD = cfg.conf_threshold
INPUT_SIZE     = cfg.input_size


class MultiCameraDetectionManager:

    def __init__(self, camera_manager: MultiCameraManager, db_manager=None):  # ← db_manager added
        self._cam_manager = camera_manager
        self.db_manager = db_manager  # ← NEW
        self._detectors: dict = {}
        self._lock = threading.Lock()
        self._model = None

    # ------------------------------------------------------------------ #
    # Model loading
    # ------------------------------------------------------------------ #
    def _load_model(self):
        try:
            from ultralytics import YOLO
        except ImportError:
            logger.error("ultralytics not installed — run: pip install ultralytics")
            raise

        logger.info("Loading YOLO model: %s", MODEL_PATH)
        model = YOLO(MODEL_PATH)

        dummy = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        model(dummy, imgsz=INPUT_SIZE, verbose=False)
        logger.info("Model ready (warmed up)")
        return model

    # ------------------------------------------------------------------ #
    # Start / stop
    # ------------------------------------------------------------------ #
    def start(self):
        self._model = self._load_model()

        cameras = self._cam_manager.get_cameras()
        logger.info("Starting %d DetectionManagers", len(cameras))

        for cam_id, cam in cameras.items():
            det = DetectionManager(
                cam_manager=cam,
                model=self._model,
                conf_threshold=CONF_THRESHOLD,
                input_size=INPUT_SIZE,
                db_manager=self.db_manager,  # ←←← ADD THIS LINE
            )
            det.start()
            with self._lock:
                self._detectors[cam_id] = det

    def stop(self):
        with self._lock:
            dets = list(self._detectors.values())
        for det in dets:
            det.stop()
        logger.info("All detectors stopped")

    # ------------------------------------------------------------------ #
    # Result access
    # ------------------------------------------------------------------ #
    def get_result(self, cam_id: int):
        with self._lock:
            det = self._detectors.get(cam_id)
        return det.get_result() if det else None

    def get_all_results(self) -> dict:
        with self._lock:
            items = list(self._detectors.items())
        return {cid: det.get_result() for cid, det in items}

    def get_detector_ids(self) -> list:
        with self._lock:
            return sorted(self._detectors.keys())

    # ------------------------------------------------------------------ #
    # Stats
    # ------------------------------------------------------------------ #
    def print_stats(self):
        with self._lock:
            dets = list(self._detectors.values())
        for det in dets:
            result = det.get_result()
            infer_str = f"{result.inference_ms:.1f} ms" if result else "N/A"
            logger.info(
                "[DET] %s | processed=%d | inferred=%d | last_infer=%s | alive=%s",
                det.cam_name,
                det.frames_processed,
                det.frames_inferred,
                infer_str,
                det.is_alive,
            )