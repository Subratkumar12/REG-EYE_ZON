
"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye LPR )
* -==============================================================================
* Name    :zone_service.py
*
*Change History
* 19-01-2026 Subrat Kumar Nayak	created to This file manages multiple camera-specific SORT tracking instances
and routes detections per camera to maintain consistent object tracking across all video streams..
*
***********************************************************************************
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# Module-level cache  (same semantics as the old main.py cache)
_zone_pixel_cache: Dict[int, dict] = {}


# ── Scale helpers ──────────────────────────────────────────────────────────

def _scale_zones(
    raw_zones: List[dict],
    frame_w: int,
    frame_h: int,
    cam_id: int,
) -> List[dict]:
    """
    Convert normalised percentage coordinates [0–100] to pixel coordinates.
    Zones with fewer than 3 points are discarded (not a valid polygon).
    """
    out = []
    for zone in raw_zones:
        pts = []
        for p in zone.get("points", []):
            nx = p.get("x", 0.0) if isinstance(p, dict) else float(p[0])
            ny = p.get("y", 0.0) if isinstance(p, dict) else float(p[1])
            pts.append({
                "x": (max(0.0, min(100.0, nx)) / 100.0) * frame_w,
                "y": (max(0.0, min(100.0, ny)) / 100.0) * frame_h,
            })
        if len(pts) >= 3:
            out.append({"id": zone["id"], "name": zone["name"], "points": pts})
        else:
            logger.warning(
                "[ZoneService] cam_id=%d zone '%s' has fewer than 3 points — skipped",
                cam_id, zone.get("name", "?"),
            )
    return out


def get_pixel_zones(
    cam_id: int,
    raw_zones: List[dict],
    frame_w: int,
    frame_h: int,
) -> List[dict]:
    """
    Return pixel-space zones for this camera.
    Rebuilds the cache only when the frame resolution changes.
    Identical behaviour to the old main.py get_pixel_zones().
    """
    cached = _zone_pixel_cache.get(cam_id)
    if cached and cached["w"] == frame_w and cached["h"] == frame_h:
        return cached["zones"]
    zones = _scale_zones(raw_zones, frame_w, frame_h, cam_id)
    _zone_pixel_cache[cam_id] = {"w": frame_w, "h": frame_h, "zones": zones}
    return zones


def clear_zone_pixel_cache(cam_id: Optional[int] = None) -> None:
    """Invalidate cached zones — call if DB zones are reloaded at runtime."""
    if cam_id is not None:
        _zone_pixel_cache.pop(cam_id, None)
    else:
        _zone_pixel_cache.clear()


# ── Geometry helpers ───────────────────────────────────────────────────────

def _bbox_centre(bbox: Tuple) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _point_in_polygon(px: float, py: float, polygon: List) -> bool:
    """
    Ray-casting point-in-polygon test.
    polygon entries may be dicts {"x": float, "y": float} or (x, y) tuples.
    """
    if not polygon or len(polygon) < 3:
        return False
    pts = [
        (float(p["x"]), float(p["y"])) if isinstance(p, dict)
        else (float(p[0]), float(p[1]))
        for p in polygon
    ]
    inside, j = False, len(pts) - 1
    for i, (xi, yi) in enumerate(pts):
        xj, yj = pts[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


# ── Public query helpers ───────────────────────────────────────────────────

def find_zones_for_track(
    bbox: Tuple[int, int, int, int],
    zones: List[dict],
) -> List[dict]:
    """Return all zones whose polygon contains the centre of bbox."""
    cx, cy = _bbox_centre(bbox)
    return [z for z in zones if _point_in_polygon(cx, cy, z.get("points", []))]


def filter_detections_by_roi(detections: list, zones: List[dict]) -> list:
    """
    Return only those detections whose centre lies inside at least one zone.
    If no zones are defined, all detections pass through unchanged.
    """
    if not zones:
        return detections
    kept = []
    for det in detections:
        cx, cy = _bbox_centre(det.bbox)
        if any(_point_in_polygon(cx, cy, z.get("points", [])) for z in zones):
            kept.append(det)
    return kept