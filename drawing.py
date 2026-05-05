"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye LPR )
* -==============================================================================
* Name    :drawing.py
*
*Change History
* 19-01-2026 Subrat Kumar Nayak Created to Handles visualization of detection results by drawing zones,
tracks, event highlights, and camera status frames for real-time display..
*
***********************************************************************************
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import cv2
import numpy as np

from modules.detection.detection_manager import DETECT_EVERY_N_FRAMES
from modules.utils.config_manager import cfg

logger = logging.getLogger(__name__)

# ── Drawing constants (previously in main.py) ─────────────────────────────
MIN_DRAW_CONF: float = 0.15
FRAME_W: int = cfg.no_signal_width
FRAME_H: int = cfg.no_signal_height

_TRACK_COLORS: List[Tuple[int, int, int]] = [(56, 182, 255)]


def _track_color(track_id: int) -> Tuple[int, int, int]:
    return _TRACK_COLORS[track_id % len(_TRACK_COLORS)]


# ── Public drawing functions ───────────────────────────────────────────────

def draw_tracks(
    frame: np.ndarray,
    tracks: list,
    zones: List[dict],
    cam_name: str,
    fps: float,
    inference_ms: float,
    n_dets: int,
    n_roi_dets: int,
) -> np.ndarray:
    out = frame.copy()

    for zone in zones:
        pts = zone.get("points", [])
        if len(pts) < 3:
            continue
        poly = np.array(
            [
                [int(p["x"]), int(p["y"])] if isinstance(p, dict)
                else [int(p[0]), int(p[1])]
                for p in pts
            ],
            dtype=np.int32,
        ).reshape((-1, 1, 2))   # <-- fix here

        overlay = out.copy()
        cv2.fillPoly(overlay, [poly], (0, 255, 180))
        cv2.addWeighted(overlay, 0.08, out, 0.92, 0, out)
        cv2.polylines(out, [poly], isClosed=True, color=(0, 255, 180), thickness=2)
        cv2.putText(
            out, zone["name"], tuple(poly[0][0]),   # <-- poly[0][0] not poly[0]
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 2, cv2.LINE_AA,
        )

    for trk in tracks:
        if trk.confidence < MIN_DRAW_CONF:
            continue
        x1, y1, x2, y2 = trk.bbox
        color = _track_color(trk.track_id)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        text = f"ID:{trk.track_id}  {trk.label}"
        (tw, th), bl = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (x1, y1 - th - bl - 4), (x1 + tw + 4, y1), color, cv2.FILLED)
        cv2.putText(
            out, text, (x1 + 2, y1 - bl - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA,
        )

    return out


def draw_event_frame(
    frame: np.ndarray,
    track,
    matched_zones: List[dict] = None,
    cam_name: str = "",
) -> np.ndarray:
    """
    Draw a highlighted bounding box and label for a single event track.
    Used for the snapshot image saved alongside each DB event row.
    """
    out = frame.copy()
    x1, y1, x2, y2 = track.bbox
    color = _track_color(track.track_id)

    cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)

    zone_name = matched_zones[0]["name"] if matched_zones else "Default Zone"
    label = (
        f"{track.label} {zone_name}"
    )
    (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)
    label_top    = max(y1 - th - bl - 8, 0)
    label_bottom = max(y1, th + bl + 8)
    cv2.rectangle(out, (x1, label_top), (x1 + tw + 8, label_bottom), color, cv2.FILLED)
    cv2.putText(
        out, label, (x1 + 4, label_bottom - bl - 4),
        cv2.FONT_HERSHEY_SIMPLEX, 0.60, (0, 0, 0), 2, cv2.LINE_AA,
    )

    if cam_name:
        cv2.putText(
            out, cam_name, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA,
        )
    return out


def make_no_signal(cam_name: str) -> np.ndarray:
    """Return a dark placeholder frame shown when a camera has no signal."""
    img = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    cv2.putText(
        img, cam_name, (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 1.4, (160, 160, 160), 2, cv2.LINE_AA,
    )
    cv2.putText(
        img, "NO SIGNAL", (FRAME_W // 2 - 160, FRAME_H // 2),
        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 60, 200), 3, cv2.LINE_AA,
    )
    return img


def create_windows(cam_ids: List[int]) -> Dict[int, str]:
    """
    Create one OpenCV named window per camera, positioned in a grid.
    Returns a dict mapping cam_id → window name string.
    """
    from modules.camera.multi_camera_manager import (
        WIN_W, WIN_H, GRID_COLS, GAP_X, GAP_Y, OFFSET_X, OFFSET_Y,
    )
    windows: Dict[int, str] = {}
    for idx, cam_id in enumerate(cam_ids):
        win_name = f"Cam-{cam_id}"
        col, row = idx % GRID_COLS, idx // GRID_COLS
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, WIN_W, WIN_H)
        cv2.moveWindow(
            win_name,
            OFFSET_X + col * (WIN_W + GAP_X),
            OFFSET_Y + row * (WIN_H + GAP_Y),
        )
        windows[cam_id] = win_name
    return windows