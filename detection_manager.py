
"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye LPR )
* -==============================================================================
* Name    :detection_manager.py
*
*Change History
* 19-01-2026 Subrat Kumar Nayak	Performs real-time object detection on camera frames using a YOLO model, with filtering, NMS, and dynamic class control from the database..
*
***********************************************************************************
"""




import threading
import time
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict

import numpy as np

from modules.utils.config_manager import cfg

logger = logging.getLogger(__name__)

# ── Tunable constants from config ─────────────────────────────────────────
DETECT_EVERY_N_FRAMES = cfg.detect_every_n_frames
MAX_CONCURRENT_INFER  = cfg.max_concurrent_infer

# ── How often (seconds) to refresh the enabled-class list from DB ─────────
# Set to 0 to disable periodic refresh (classes fixed at startup).
CLASS_CACHE_TTL: float = 60.0

# ── NMS / quality filter constants ────────────────────────────────────────
NMS_IOU    = 0.45   # suppress boxes overlapping by more than this
MIN_BOX_PX = 20     # drop boxes smaller than 20×20 px
MAX_ASPECT = 5.0    # drop boxes where w/h > 5 or h/w > 5

# ── Object Type to Subtype Mapping ────────────────────────────────────────
OBJECT_TYPE_MAPPING = {
    "person": {
        "object_type": "Person",
        "object_sub_type": "Person",
        "label": "person",
        "class_id": 0,
    },
    "bicycle": {
        "object_type": "Vehicle",
        "object_sub_type": "Bicycle",
        "label": "bicycle",
        "class_id": 1,
    },
    "car": {
        "object_type": "Vehicle",
        "object_sub_type": "Car",
        "label": "car",
        "class_id": 2,
    },
    "motorcycle": {
        "object_type": "Vehicle",
        "object_sub_type": "Motorcycle",
        "label": "motorcycle",
        "class_id": 3,
    },
    "bus": {
        "object_type": "Vehicle",
        "object_sub_type": "Bus",
        "label": "bus",
        "class_id": 5,
    },
    "truck": {
        "object_type": "Vehicle",
        "object_sub_type": "Truck",
        "label": "truck",
        "class_id": 7,
    },
    "dog": {
        "object_type": "Animal",
        "object_sub_type": "Dog",
        "label": "dog",
        "class_id": 16,
    },
    "cat": {
        "object_type": "Animal",
        "object_sub_type": "Cat",
        "label": "cat",
        "class_id": 17,
    },
    "bird": {
        "object_type": "Animal",
        "object_sub_type": "Bird",
        "label": "bird",
        "class_id": 14,
    },
    "horse": {
        "object_type": "Animal",
        "object_sub_type": "Horse",
        "label": "horse",
        "class_id": 19,
    },
    "sheep": {
        "object_type": "Animal",
        "object_sub_type": "Sheep",
        "label": "sheep",
        "class_id": 20,
    },
    "cow": {
        "object_type": "Animal",
        "object_sub_type": "Cow",
        "label": "cow",
        "class_id": 21,
    },
    "elephant": {
        "object_type": "Animal",
        "object_sub_type": "Elephant",
        "label": "elephant",
        "class_id": 22,
    },
    "knife": {
        "object_type": "Others",
        "object_sub_type": "Knife",
        "label": "knife",
        "class_id": 43,
    },
    "cell phone": {
        "object_type": "Others",
        "object_sub_type": "Cell phone",
        "label": "cellphone",
        "class_id": 67,
    },
}

_INFER_SEMAPHORE = threading.Semaphore(MAX_CONCURRENT_INFER)


# ── Data classes ───────────────────────────────────────────────────────────

@dataclass
class Detection:
    bbox:            Tuple[int, int, int, int]
    label:           str
    confidence:      float
    class_id:        int
    object_type:     str
    object_sub_type: str


@dataclass
class DetectionResult:
    cam_id:       int
    raw_frame:    np.ndarray
    detections:   List[Detection]
    inference_ms: float
    timestamp:    float
    frame_index:  int


# ── FPS tracker ────────────────────────────────────────────────────────────

class _FPSTracker:
    def __init__(self, window: int = 30):
        self._times: deque = deque(maxlen=window)
        self.fps: float = 0.0

    def tick(self):
        self._times.append(time.monotonic())
        if len(self._times) >= 2:
            span = self._times[-1] - self._times[0]
            self.fps = (len(self._times) - 1) / span if span > 0 else 0.0


# ── Pure-numpy NMS ─────────────────────────────────────────────────────────

def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0];  y1 = boxes[:, 1]
    x2 = boxes[:, 2];  y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep  = []

    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break
        rest = order[1:]
        ix1  = np.maximum(x1[i], x1[rest])
        iy1  = np.maximum(y1[i], y1[rest])
        ix2  = np.minimum(x2[i], x2[rest])
        iy2  = np.minimum(y2[i], y2[rest])
        iw   = np.maximum(0.0, ix2 - ix1)
        ih   = np.maximum(0.0, iy2 - iy1)
        inter = iw * ih
        union = areas[i] + areas[rest] - inter + 1e-7
        iou   = inter / union
        order = rest[iou <= iou_threshold]

    return keep


# ── DetectionManager ───────────────────────────────────────────────────────

class DetectionManager:
    def __init__(
        self,
        cam_manager,
        model,
        conf_threshold: float = None,
        input_size:     int   = None,
        db_manager            = None,
    ):
        self.cam_manager    = cam_manager
        self.cam_id         = cam_manager.cam_id
        self.cam_name       = cam_manager.name
        self.model          = model
        self.conf_threshold = conf_threshold if conf_threshold is not None else cfg.conf_threshold
        self.input_size     = input_size     if input_size     is not None else cfg.input_size
        self.db_manager     = db_manager

        # ── Enabled-class cache ────────────────────────────────────────
        # Populated once at start(); refreshed every CLASS_CACHE_TTL seconds
        # inside the detect loop (no DB call on every inference).
        self.enabled_class_ids: Optional[List[int]] = None
        self._class_cache_ts:   float               = 0.0   # monotonic timestamp of last load

        self._stop_event   = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock         = threading.Lock()
        self._result: Optional[DetectionResult] = None

        self._frame_counter:      int   = 0
        self._last_detections:    List[Detection] = []
        self._last_inference_ms:  float = 0.0
        self._fps = _FPSTracker()

        self.frames_processed: int = 0
        self.frames_inferred:  int = 0

    # ------------------------------------------------------------------ #
    # Enabled-class management
    # ------------------------------------------------------------------ #

    def _load_enabled_classes(self) -> None:
        """
        Fetch the enabled YOLO class list from DB and cache it.
        Called ONCE at start() and then periodically (CLASS_CACHE_TTL)
        inside the detect loop — never on every inference frame.
        """
        if not self.db_manager:
            self.enabled_class_ids = None
            self._class_cache_ts   = time.monotonic()
            return
        try:
            self.enabled_class_ids = self.db_manager.get_enabled_yolo_class_ids(self.cam_id)
            # logger.info(
            #     "[%s] Enabled YOLO classes loaded: %s",
            #     self.cam_name, self.enabled_class_ids,
            # )
        except Exception as exc:
            logger.error("[%s] Failed to load enabled classes: %s", self.cam_name, exc)
            # Keep existing cache on error; push TTL forward so we back off
        self._class_cache_ts = time.monotonic()

    def _maybe_refresh_classes(self) -> None:
        """
        Refresh the cached enabled-class list if CLASS_CACHE_TTL has elapsed.
        This is a cheap monotonic compare — no DB call unless TTL expired.
        Called from inside _detect_loop (NOT on every inference frame).
        """
        if CLASS_CACHE_TTL <= 0:
            return   # refresh disabled — use startup value forever
        if time.monotonic() - self._class_cache_ts >= CLASS_CACHE_TTL:
            # logger.debug("[%s] Class cache TTL expired — refreshing from DB", self.cam_name)
            self._load_enabled_classes()

    # ------------------------------------------------------------------ #
    # Core detect loop
    # ------------------------------------------------------------------ #

    def _detect_loop(self):
        last_cam_counter: int = -1

        while not self._stop_event.is_set():
            raw_frame, ts, cam_counter = self.cam_manager.get_frame()

            if raw_frame is None:
                time.sleep(0.005)
                continue
            if cam_counter == last_cam_counter:
                time.sleep(0.002)
                continue

            last_cam_counter     = cam_counter
            self._frame_counter += 1
            self._fps.tick()

            # ── Periodic class-list refresh (TTL check, not DB call) ───
            # Cheap monotonic compare — no DB round-trip unless TTL fired
            self._maybe_refresh_classes()

            if self._frame_counter % DETECT_EVERY_N_FRAMES == 0:
                _INFER_SEMAPHORE.acquire()
                try:
                    t0 = time.monotonic()

                    # Use the cached class list — NO DB call here
                    classes_param = (
                        self.enabled_class_ids
                        if self.enabled_class_ids is not None
                        else None
                    )

                    results = self.model(
                        raw_frame,
                        imgsz   = self.input_size,
                        conf    = self.conf_threshold,
                        classes = classes_param,
                        verbose = False,
                    )
                    self._last_detections   = self._parse(results)
                    self._last_inference_ms = (time.monotonic() - t0) * 1000
                    self.frames_inferred   += 1

                except Exception as exc:
                    logger.error("[%s] Inference error: %s", self.cam_name, exc)
                finally:
                    _INFER_SEMAPHORE.release()

            with self._lock:
                self._result = DetectionResult(
                    cam_id       = self.cam_id,
                    raw_frame    = raw_frame,
                    detections   = list(self._last_detections),
                    inference_ms = self._last_inference_ms,
                    timestamp    = ts,
                    frame_index  = cam_counter,
                )
            self.frames_processed += 1

        # logger.info(
        #     "[%s] Detection stopped | processed=%d | inferred=%d",
        #     self.cam_name, self.frames_processed, self.frames_inferred,
        # )

    # ------------------------------------------------------------------ #
    # Parse YOLO output
    # ------------------------------------------------------------------ #

    def _parse(self, results) -> List[Detection]:
        if not results:
            return []
        r = results[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []

        raw_boxes:   List[List[float]] = []
        raw_scores:  List[float]       = []
        raw_classes: List[int]         = []
        raw_labels:  List[str]         = []

        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])

            yolo_label       = r.names.get(cls_id, "unknown") if hasattr(r, "names") else f"class_{cls_id}"
            yolo_label_lower = yolo_label.lower().strip()

            subtype_conf = cfg.get_object_confidence(yolo_label_lower)
            if subtype_conf is None:
                subtype_conf = self.conf_threshold

            if conf < subtype_conf:
                continue

            x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
            w = x2 - x1;  h = y2 - y1

            if w < MIN_BOX_PX or h < MIN_BOX_PX:
                continue
            aspect = w / h if h > 0 else float("inf")
            if aspect > MAX_ASPECT or aspect < (1.0 / MAX_ASPECT):
                continue

            raw_boxes.append([x1, y1, x2, y2])
            raw_scores.append(conf)
            raw_classes.append(cls_id)
            raw_labels.append(yolo_label_lower)

        if not raw_boxes:
            return []

        boxes_arr  = np.array(raw_boxes,  dtype=np.float32)
        scores_arr = np.array(raw_scores, dtype=np.float32)
        keep       = _nms(boxes_arr, scores_arr, NMS_IOU)
        detections: List[Detection] = []

        for idx in keep:
            x1, y1, x2, y2 = boxes_arr[idx]
            yolo_label = raw_labels[idx]
            cls_id     = raw_classes[idx]
            conf       = float(scores_arr[idx])

            if yolo_label in OBJECT_TYPE_MAPPING:
                mapping         = OBJECT_TYPE_MAPPING[yolo_label]
                object_type     = mapping["object_type"]
                object_sub_type = mapping["object_sub_type"]
                label           = mapping["label"]
            else:
                object_type     = "Others"
                object_sub_type = yolo_label.title()
                label           = yolo_label

            detections.append(Detection(
                bbox            = (int(x1), int(y1), int(x2), int(y2)),
                label           = label,
                confidence      = conf,
                class_id        = cls_id,
                object_type     = object_type,
                object_sub_type = object_sub_type,
            ))

        # if len(raw_boxes) != len(detections):
        #     logger.debug(
        #         "[%s] NMS: %d raw boxes -> %d after suppression",
        #         self.cam_name, len(raw_boxes), len(detections),
        #     )
        return detections

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()

        # ── Load enabled classes ONCE before the loop starts ──────────
        # This is the only eager DB call. The loop only does cheap TTL checks.
        self._load_enabled_classes()

        self._thread = threading.Thread(
            target = self._detect_loop,
            name   = f"detect-{self.cam_name}",
            daemon = True,
        )
        self._thread.start()
        # logger.info(
        #     "[%s] Detection started — infer every %d frames (max %d concurrent)",
        #     self.cam_name, DETECT_EVERY_N_FRAMES, MAX_CONCURRENT_INFER,
        # )

    def stop(self, timeout: float = 5.0):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=timeout)

    def get_result(self) -> Optional[DetectionResult]:
        with self._lock:
            return self._result

    @property
    def capture_fps(self) -> float:
        return self._fps.fps

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()