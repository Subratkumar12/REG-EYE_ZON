
"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye LPR )
* -==============================================================================
* Name    :system_notification_manager.py
*
*Change History
* 19-01-2026 Subrat Kumar Nayak	created to This file manages multiple camera-specific SORT tracking instances
and routes detections per camera to maintain consistent object tracking across all video streams..
*
***********************************************************************************
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple

import pyodbc

from modules.utils.config_manager import cfg

logger = logging.getLogger(__name__)

_CONN_TIMEOUT = 10
_RETRY_DELAY  = 2.0
_MAX_RETRIES  = 3

EVENT_CAMERA_DISCONNECTED = "Camera Disconnected"
EVENT_CAMERA_RECONNECTED  = "Camera Reconnected"

# ── Only these labels may be inserted via notify() ────────────────────────
# "Normal Activity" is deliberately excluded — it is not an alarm event.
ALLOWED_DETECTION_EVENTS: Set[str] = {
    "Suspicious Activity",
    "Critical Alert",
}

# Camera-status labels — blocked from notify() to prevent cross-contamination
_CAMERA_STATUS_EVENTS: Set[str] = {
    EVENT_CAMERA_DISCONNECTED,
    EVENT_CAMERA_RECONNECTED,
}

_STATUS_TRACK_ID = 0
_DEDUP_COOLDOWN_SEC: float = 30.0


# ── Public data class ──────────────────────────────────────────────────────

@dataclass
class SystemNotification:
    id:               int
    camera_id:        int
    camera_name:      str
    event_type:       str
    event_time:       datetime
    duration_seconds: float
    track_id:         int
    is_read:          bool


# ── Internal queue payloads ────────────────────────────────────────────────

@dataclass
class _InsertPayload:
    camera_id:        int
    camera_name:      str
    event_type:       str
    event_time:       datetime
    duration_seconds: float
    track_id:         int
    # Writer stores SCOPE_IDENTITY() here after INSERT (for Disconnected rows)
    id_store:         object = field(default=None, repr=False)  # _IdStore | None
    id_store_key:     object = field(default=None, repr=False)  # cam_id   | None


@dataclass
class _UpdateByIdPayload:
    """UPDATE Duration_Seconds WHERE [Id] = row_id  (exact row, zero fan-out)."""
    row_id:           int
    duration_seconds: float


@dataclass
class _UpdateDurationPayload:
    """Broad UPDATE for detection-event duration upgrades (safe: few rows)."""
    camera_id:        int
    track_id:         int
    duration_seconds: float
    event_type:       Optional[str] = None


# ── Thread-safe Id store ───────────────────────────────────────────────────

class _IdStore:
    """Maps cam_id -> IDENTITY Id of the most recent Disconnected row."""
    def __init__(self):
        self._data: Dict[int, int] = {}
        self._lock = threading.Lock()

    def set(self, cam_id: int, row_id: int):
        with self._lock:
            self._data[cam_id] = row_id

    def pop(self, cam_id: int) -> Optional[int]:
        with self._lock:
            return self._data.pop(cam_id, None)


# ══════════════════════════════════════════════════════════════════════════════

class SystemNotificationManager:

    _STOP_SENTINEL = object()

    def __init__(self, db_manager, queue_size=None, dedup_cooldown_sec=_DEDUP_COOLDOWN_SEC):
        self._dsn            = db_manager._dsn
        self._queue_size     = queue_size if queue_size is not None else cfg.db_queue_size
        self._dedup_cooldown = dedup_cooldown_sec

        self._write_queue   = queue.Queue(maxsize=self._queue_size)
        self._stop_writer   = threading.Event()
        self._writer_thread = threading.Thread(
            target=self._process_queue, name="sn-writer", daemon=True
        )

        # Dedup cache key: (cam_id, track_id, event_type)
        # Each (cam_id, track_id, event_type) triple is independently
        # rate-limited so tier upgrades don't bypass the cooldown.
        self._dedup_cache: Dict[Tuple, float] = {}
        self._dedup_lock  = threading.Lock()

        self._disconnect_time: Dict[int, float] = {}
        self._status_lock = threading.Lock()

        # Stores IDENTITY Id of each camera's most recent Disconnected row
        self._disconnect_id_store = _IdStore()

        self._ensure_table()
        self._writer_thread.start()
        logger.info(
            "[SysNotif] Ready  queue_size=%d  dedup=%.0fs",
            self._queue_size, self._dedup_cooldown,
        )

    # ── DB helpers ─────────────────────────────────────────────────────────

    def _get_conn(self):
        return pyodbc.connect(self._dsn, timeout=_CONN_TIMEOUT, autocommit=True)

    def _execute(self, sql, params=(), fetch="none"):
        for attempt in range(1, _MAX_RETRIES + 1):
            conn = None
            try:
                conn = self._get_conn()
                cur  = conn.cursor()
                cur.execute(sql, params)
                if fetch == "one":  return cur.fetchone()
                if fetch == "all":  return cur.fetchall()
                return None
            except pyodbc.Error as exc:
                logger.error("[SysNotif] _execute attempt %d/%d  %s: %s",
                             attempt, _MAX_RETRIES,
                             exc.args[0] if exc.args else "?",
                             exc.args[1] if len(exc.args) > 1 else str(exc))
                if attempt < _MAX_RETRIES:
                    time.sleep(_RETRY_DELAY)
            finally:
                if conn:
                    try: conn.close()
                    except Exception: pass
        return None

    # ── Table bootstrap ────────────────────────────────────────────────────

    def _ensure_table(self):
        conn = None
        try:
            conn = self._get_conn()
            cur  = conn.cursor()
            cur.execute("""
                SELECT COUNT(*) FROM INFORMATION_SCHEMA.TABLES
                WHERE TABLE_NAME = 'System_Notification'
            """)
            if cur.fetchone()[0] == 0:
                cur.execute("""
                    CREATE TABLE [dbo].[System_Notification] (
                        [Id]               INT          IDENTITY(1,1) PRIMARY KEY,
                        [Camera_Id]        INT          NOT NULL,
                        [Camera_Name]      VARCHAR(100) NOT NULL,
                        [Event_Type]       VARCHAR(100) NOT NULL,
                        [Event_Time]       DATETIME     NOT NULL DEFAULT GETDATE(),
                        [Duration_Seconds] FLOAT        NOT NULL DEFAULT 0,
                        [Track_Id]         INT          NOT NULL DEFAULT 0,
                        [Is_Read]          BIT          NOT NULL DEFAULT 0
                    )
                """)
                logger.info("[SysNotif] Table created")
                return

            cur.execute("""
                SELECT COLUMNPROPERTY(OBJECT_ID('dbo.System_Notification'),'Id','IsIdentity')
            """)
            row = cur.fetchone()
            if row and row[0]:
                logger.info("[SysNotif] Table OK (IDENTITY confirmed)")
                return

            # Repair missing IDENTITY
            logger.warning("[SysNotif] Repairing table (no IDENTITY) ...")
            cur.execute("EXEC sp_rename 'dbo.System_Notification','System_Notification_old'")
            cur.execute("""
                CREATE TABLE [dbo].[System_Notification] (
                    [Id]               INT          IDENTITY(1,1) PRIMARY KEY,
                    [Camera_Id]        INT          NOT NULL,
                    [Camera_Name]      VARCHAR(100) NOT NULL,
                    [Event_Type]       VARCHAR(100) NOT NULL,
                    [Event_Time]       DATETIME     NOT NULL DEFAULT GETDATE(),
                    [Duration_Seconds] FLOAT        NOT NULL DEFAULT 0,
                    [Track_Id]         INT          NOT NULL DEFAULT 0,
                    [Is_Read]          BIT          NOT NULL DEFAULT 0
                )
            """)
            cur.execute("""
                INSERT INTO [dbo].[System_Notification]
                    ([Camera_Id],[Camera_Name],[Event_Type],
                     [Event_Time],[Duration_Seconds],[Track_Id],[Is_Read])
                SELECT [Camera_Id],[Camera_Name],[Event_Type],
                       [Event_Time],[Duration_Seconds],[Track_Id],[Is_Read]
                FROM   [dbo].[System_Notification_old] ORDER BY [Id]
            """)
            cur.execute("DROP TABLE [dbo].[System_Notification_old]")
            logger.info("[SysNotif] Repair complete")
        except Exception as exc:
            logger.error("[SysNotif] _ensure_table error: %s", exc, exc_info=True)
        finally:
            if conn:
                try: conn.close()
                except Exception: pass

    # ── Camera-status API ──────────────────────────────────────────────────

    def on_camera_disconnected(self, cam_id: int, cam_name: str) -> None:
        now_mono = time.monotonic()
        now_wall = datetime.now()

        with self._status_lock:
            if cam_id in self._disconnect_time:
                logger.debug(
                    "[SysNotif] cam_id=%d disconnect already recorded — skipped", cam_id
                )
                return
            self._disconnect_time[cam_id] = now_mono

        logger.warning(
            "[SysNotif] DISCONNECTED  cam_id=%d  '%s'  at=%s",
            cam_id, cam_name, now_wall.strftime("%H:%M:%S"),
        )

        # id_store / id_store_key tell the writer to save SCOPE_IDENTITY()
        # into self._disconnect_id_store after the INSERT succeeds.
        self._enqueue(_InsertPayload(
            camera_id        = cam_id,
            camera_name      = cam_name,
            event_type       = EVENT_CAMERA_DISCONNECTED,
            event_time       = now_wall,
            duration_seconds = 0.0,
            track_id         = _STATUS_TRACK_ID,
            id_store         = self._disconnect_id_store,
            id_store_key     = cam_id,
        ))

    def on_camera_connected(self, cam_id: int, cam_name: str) -> None:
        now_mono = time.monotonic()
        now_wall = datetime.now()

        with self._status_lock:
            disconnect_mono = self._disconnect_time.pop(cam_id, None)

        if disconnect_mono is None:
            # First-ever connect at startup — nothing to reconnect from.
            # Do NOT insert a row; only disconnects + reconnects are recorded.
            logger.info(
                "[SysNotif] cam_id=%d initial connect — no row inserted", cam_id
            )
            return

        outage_sec = now_mono - disconnect_mono

        logger.info(
            "[SysNotif] RECONNECTED  cam_id=%d  '%s'  outage=%.1fs  at=%s",
            cam_id, cam_name, outage_sec, now_wall.strftime("%H:%M:%S"),
        )

        # Insert the Reconnected row
        self._enqueue(_InsertPayload(
            camera_id        = cam_id,
            camera_name      = cam_name,
            event_type       = EVENT_CAMERA_RECONNECTED,
            event_time       = now_wall,
            duration_seconds = outage_sec,
            track_id         = _STATUS_TRACK_ID,
        ))

        # Back-fill the specific Disconnected row by its stored Id
        disconnected_row_id = self._disconnect_id_store.pop(cam_id)
        if disconnected_row_id is not None:
            self._enqueue(_UpdateByIdPayload(
                row_id           = disconnected_row_id,
                duration_seconds = outage_sec,
            ))
            logger.debug(
                "[SysNotif] Queued back-fill  Id=%d  duration=%.1fs",
                disconnected_row_id, outage_sec,
            )
        else:
            logger.warning(
                "[SysNotif] cam_id=%d — Disconnected row Id not yet available "
                "(INSERT still in queue); back-fill skipped. "
                "Duration on Disconnected row will remain 0.", cam_id
            )

    # ── Detection-event API ────────────────────────────────────────────────

    def notify(
        self,
        camera_id:        int,
        camera_name:      str,
        event_type:       str,
        track_id:         int,
        duration_seconds: float = 0.0,
        event_time:       datetime = None,
    ) -> bool:
        """
        Insert a detection-event notification (Suspicious Activity / Critical Alert).

        Guards:
          1. event_type must be in ALLOWED_DETECTION_EVENTS.
             "Normal Activity" and camera-status strings are rejected.
          2. Per (cam_id, track_id, event_type) dedup cooldown prevents
             flood-inserts from the detection loop calling this every frame.
        """
        event_type = str(event_type).strip()

        # ── Guard 1: only known detection labels ───────────────────────
        if event_type not in ALLOWED_DETECTION_EVENTS:
            if event_type in _CAMERA_STATUS_EVENTS:
                logger.error(
                    "[SysNotif] notify() called with camera-status label '%s' "
                    "for cam_id=%d track_id=%d — REJECTED. "
                    "Use on_camera_disconnected/on_camera_connected instead.",
                    event_type, camera_id, track_id,
                )
            else:
                logger.debug(
                    "[SysNotif] notify() label '%s' not in ALLOWED_DETECTION_EVENTS "
                    "— skipped (cam_id=%d track_id=%d)",
                    event_type, camera_id, track_id,
                )
            return False

        # ── Guard 2: per-(cam, track, event_type) dedup cooldown ───────
        if self._dedup_cooldown > 0:
            key      = (int(camera_id), int(track_id), event_type)
            now_mono = time.monotonic()
            with self._dedup_lock:
                last_t = self._dedup_cache.get(key, 0.0)
                if now_mono - last_t < self._dedup_cooldown:
                    logger.debug(
                        "[SysNotif] Dedup suppressed  cam_id=%d  track_id=%d  "
                        "type='%s'  cooldown_remaining=%.1fs",
                        camera_id, track_id, event_type,
                        self._dedup_cooldown - (now_mono - last_t),
                    )
                    return False
                self._dedup_cache[key] = now_mono

        logger.info(
            "[SysNotif] Detection event  cam_id=%d  track_id=%d  type='%s'  "
            "duration=%.1fs",
            camera_id, track_id, event_type, duration_seconds,
        )

        return self._enqueue(_InsertPayload(
            camera_id        = int(camera_id),
            camera_name      = str(camera_name),
            event_type       = event_type,
            event_time       = event_time or datetime.now(),
            duration_seconds = float(duration_seconds),
            track_id         = int(track_id),
        ))

    def update_duration(self, camera_id: int, track_id: int, duration_seconds: float) -> None:
        """Update Duration_Seconds for an existing detection-event row."""
        self._enqueue(_UpdateDurationPayload(
            camera_id        = int(camera_id),
            track_id         = int(track_id),
            duration_seconds = float(duration_seconds),
        ))

    # ── Read helpers ───────────────────────────────────────────────────────

    def fetch_unread(self, camera_id=None, limit=1000):
        if camera_id is not None:
            rows = self._execute("""
                SELECT TOP (?) [Id],[Camera_Id],[Camera_Name],[Event_Type],
                               [Event_Time],[Duration_Seconds],[Track_Id],[Is_Read]
                FROM  [ZONE_DB].[dbo].[System_Notification]
                WHERE [Is_Read]=0 AND [Camera_Id]=?
                ORDER BY [Event_Time] DESC
            """, (limit, int(camera_id)), fetch="all")
        else:
            rows = self._execute("""
                SELECT TOP (?) [Id],[Camera_Id],[Camera_Name],[Event_Type],
                               [Event_Time],[Duration_Seconds],[Track_Id],[Is_Read]
                FROM  [ZONE_DB].[dbo].[System_Notification]
                WHERE [Is_Read]=0
                ORDER BY [Event_Time] DESC
            """, (limit,), fetch="all")
        return self._rows_to_dataclass(rows or [])

    def fetch_recent(self, camera_id=None, limit=1000):
        if camera_id is not None:
            rows = self._execute("""
                SELECT TOP (?) [Id],[Camera_Id],[Camera_Name],[Event_Type],
                               [Event_Time],[Duration_Seconds],[Track_Id],[Is_Read]
                FROM  [ZONE_DB].[dbo].[System_Notification]
                WHERE [Camera_Id]=?
                ORDER BY [Event_Time] DESC
            """, (limit, int(camera_id)), fetch="all")
        else:
            rows = self._execute("""
                SELECT TOP (?) [Id],[Camera_Id],[Camera_Name],[Event_Type],
                               [Event_Time],[Duration_Seconds],[Track_Id],[Is_Read]
                FROM  [ZONE_DB].[dbo].[System_Notification]
                ORDER BY [Event_Time] DESC
            """, (limit,), fetch="all")
        return self._rows_to_dataclass(rows or [])

    def fetch_status_events(self, camera_id=None, limit=500):
        """Fetch only camera connect/disconnect events."""
        st = (EVENT_CAMERA_DISCONNECTED, EVENT_CAMERA_RECONNECTED)
        ph = ",".join("?" * len(st))
        if camera_id is not None:
            rows = self._execute(f"""
                SELECT TOP (?) [Id],[Camera_Id],[Camera_Name],[Event_Type],
                               [Event_Time],[Duration_Seconds],[Track_Id],[Is_Read]
                FROM  [ZONE_DB].[dbo].[System_Notification]
                WHERE [Event_Type] IN ({ph}) AND [Camera_Id]=?
                ORDER BY [Event_Time] DESC
            """, (limit, *st, int(camera_id)), fetch="all")
        else:
            rows = self._execute(f"""
                SELECT TOP (?) [Id],[Camera_Id],[Camera_Name],[Event_Type],
                               [Event_Time],[Duration_Seconds],[Track_Id],[Is_Read]
                FROM  [ZONE_DB].[dbo].[System_Notification]
                WHERE [Event_Type] IN ({ph})
                ORDER BY [Event_Time] DESC
            """, (limit, *st), fetch="all")
        return self._rows_to_dataclass(rows or [])

    def fetch_detection_events(self, camera_id=None, limit=500):
        """Fetch only detection-tier events (Suspicious / Critical)."""
        dt = tuple(ALLOWED_DETECTION_EVENTS)
        ph = ",".join("?" * len(dt))
        if camera_id is not None:
            rows = self._execute(f"""
                SELECT TOP (?) [Id],[Camera_Id],[Camera_Name],[Event_Type],
                               [Event_Time],[Duration_Seconds],[Track_Id],[Is_Read]
                FROM  [ZONE_DB].[dbo].[System_Notification]
                WHERE [Event_Type] IN ({ph}) AND [Camera_Id]=?
                ORDER BY [Event_Time] DESC
            """, (limit, *dt, int(camera_id)), fetch="all")
        else:
            rows = self._execute(f"""
                SELECT TOP (?) [Id],[Camera_Id],[Camera_Name],[Event_Type],
                               [Event_Time],[Duration_Seconds],[Track_Id],[Is_Read]
                FROM  [ZONE_DB].[dbo].[System_Notification]
                WHERE [Event_Type] IN ({ph})
                ORDER BY [Event_Time] DESC
            """, (limit, *dt), fetch="all")
        return self._rows_to_dataclass(rows or [])

    # ── Mark-read ──────────────────────────────────────────────────────────

    def mark_read(self, notification_id: int) -> bool:
        self._execute("""
            UPDATE [ZONE_DB].[dbo].[System_Notification]
            SET [Is_Read]=1 WHERE [Id]=?
        """, (int(notification_id),))
        return True

    def mark_all_read(self, camera_id=None) -> bool:
        if camera_id is not None:
            self._execute("""
                UPDATE [ZONE_DB].[dbo].[System_Notification]
                SET [Is_Read]=1 WHERE [Is_Read]=0 AND [Camera_Id]=?
            """, (int(camera_id),))
        else:
            self._execute("""
                UPDATE [ZONE_DB].[dbo].[System_Notification]
                SET [Is_Read]=1 WHERE [Is_Read]=0
            """)
        return True

    # ── Cleanup ────────────────────────────────────────────────────────────

    def cleanup_old_records(self, retention_days: int = 30) -> None:
        self._execute("""
            DELETE FROM [ZONE_DB].[dbo].[System_Notification]
            WHERE [Event_Time] < DATEADD(DAY, -?, GETDATE())
        """, (int(retention_days),))

    # ── Lifecycle ──────────────────────────────────────────────────────────

    def close(self) -> None:
        self._stop_writer.set()
        try:
            self._write_queue.put_nowait(self._STOP_SENTINEL)
        except queue.Full:
            pass
        self._write_queue.join()
        self._writer_thread.join(timeout=5.0)
        logger.info("[SysNotif] Closed")

    # ── Enqueue ────────────────────────────────────────────────────────────

    def _enqueue(self, payload) -> bool:
        try:
            self._write_queue.put_nowait(payload)
            return True
        except queue.Full:
            logger.warning("[SysNotif] Queue full — %s dropped", type(payload).__name__)
            return False

    # ── Writer thread ──────────────────────────────────────────────────────

    def _process_queue(self) -> None:
        while True:
            try:
                item = self._write_queue.get(timeout=0.5)
                if item is self._STOP_SENTINEL:
                    self._write_queue.task_done()
                    break
                try:
                    if isinstance(item, _InsertPayload):
                        self._do_insert(item)
                    elif isinstance(item, _UpdateByIdPayload):
                        self._do_update_by_id(item)
                    elif isinstance(item, _UpdateDurationPayload):
                        self._do_update_duration(item)
                    else:
                        logger.warning("[SysNotif] Unknown payload: %s", type(item))
                except Exception as exc:
                    logger.error("[SysNotif] Worker error: %s", exc, exc_info=True)
                finally:
                    self._write_queue.task_done()
            except queue.Empty:
                if self._stop_writer.is_set():
                    break

    def _do_insert(self, p: _InsertPayload) -> None:
        for attempt in range(1, _MAX_RETRIES + 1):
            conn = None
            try:
                conn = self._get_conn()
                cur  = conn.cursor()
                cur.execute("""
                    INSERT INTO [ZONE_DB].[dbo].[System_Notification]
                        ([Camera_Id],[Camera_Name],[Event_Type],
                         [Event_Time],[Duration_Seconds],[Track_Id],[Is_Read])
                    VALUES (?,?,?,?,?,?,0)
                """, p.camera_id, p.camera_name, p.event_type,
                    p.event_time, p.duration_seconds, p.track_id)

                # Capture IDENTITY Id
                cur.execute("SELECT SCOPE_IDENTITY()")
                row    = cur.fetchone()
                new_id = int(row[0]) if (row and row[0] is not None) else None

                # Store Id if this is a Disconnected row (for precise back-fill)
                if new_id is not None and p.id_store is not None:
                    p.id_store.set(p.id_store_key, new_id)
                    logger.debug(
                        "[SysNotif] Stored Disconnected Id=%d  cam_id=%d",
                        new_id, p.id_store_key,
                    )

                logger.info(
                    "[SysNotif] INSERT  Id=%s  cam_id=%d  type='%s'  "
                    "duration=%.1fs  time=%s",
                    new_id, p.camera_id, p.event_type,
                    p.duration_seconds, p.event_time.strftime("%H:%M:%S"),
                )
                return
            except pyodbc.Error as exc:
                logger.error(
                    "[SysNotif] INSERT attempt %d/%d  cam_id=%d  %s: %s",
                    attempt, _MAX_RETRIES, p.camera_id,
                    exc.args[0] if exc.args else "?",
                    exc.args[1] if len(exc.args) > 1 else str(exc),
                )
                if attempt < _MAX_RETRIES:
                    time.sleep(_RETRY_DELAY)
            finally:
                if conn:
                    try: conn.close()
                    except Exception: pass

    def _do_update_by_id(self, p: _UpdateByIdPayload) -> None:
        """Back-fill a single Disconnected row by primary key — zero fan-out."""
        for attempt in range(1, _MAX_RETRIES + 1):
            conn = None
            try:
                conn = self._get_conn()
                cur  = conn.cursor()
                cur.execute("""
                    UPDATE [ZONE_DB].[dbo].[System_Notification]
                    SET    [Duration_Seconds] = ?
                    WHERE  [Id] = ?
                """, p.duration_seconds, p.row_id)
                logger.info(
                    "[SysNotif] BACKFILL  Id=%d  duration=%.1fs  rows=%d",
                    p.row_id, p.duration_seconds, cur.rowcount,
                )
                return
            except pyodbc.Error as exc:
                logger.error(
                    "[SysNotif] UPDATE-by-Id attempt %d/%d  Id=%d  %s: %s",
                    attempt, _MAX_RETRIES, p.row_id,
                    exc.args[0] if exc.args else "?",
                    exc.args[1] if len(exc.args) > 1 else str(exc),
                )
                if attempt < _MAX_RETRIES:
                    time.sleep(_RETRY_DELAY)
            finally:
                if conn:
                    try: conn.close()
                    except Exception: pass

    def _do_update_duration(self, p: _UpdateDurationPayload) -> None:
        """Broad UPDATE for detection tier upgrades (few rows — safe)."""
        for attempt in range(1, _MAX_RETRIES + 1):
            conn = None
            try:
                conn = self._get_conn()
                cur  = conn.cursor()
                if p.event_type is not None:
                    cur.execute("""
                        UPDATE [ZONE_DB].[dbo].[System_Notification]
                        SET    [Duration_Seconds]=?
                        WHERE  [Camera_Id]=? AND [Track_Id]=? AND [Event_Type]=?
                    """, p.duration_seconds, p.camera_id, p.track_id, p.event_type)
                else:
                    cur.execute("""
                        UPDATE [ZONE_DB].[dbo].[System_Notification]
                        SET    [Duration_Seconds]=?
                        WHERE  [Camera_Id]=? AND [Track_Id]=?
                    """, p.duration_seconds, p.camera_id, p.track_id)
                logger.debug(
                    "[SysNotif] UPDATE duration  cam_id=%d  track=%d  %.1fs  rows=%d",
                    p.camera_id, p.track_id, p.duration_seconds, cur.rowcount,
                )
                return
            except pyodbc.Error as exc:
                logger.error(
                    "[SysNotif] UPDATE-duration attempt %d/%d  cam_id=%d  %s: %s",
                    attempt, _MAX_RETRIES, p.camera_id,
                    exc.args[0] if exc.args else "?",
                    exc.args[1] if len(exc.args) > 1 else str(exc),
                )
                if attempt < _MAX_RETRIES:
                    time.sleep(_RETRY_DELAY)
            finally:
                if conn:
                    try: conn.close()
                    except Exception: pass

    @staticmethod
    def _rows_to_dataclass(rows) -> List[SystemNotification]:
        out = []
        for row in rows:
            try:
                out.append(SystemNotification(
                    id               = int(row[0]),
                    camera_id        = int(row[1]),
                    camera_name      = str(row[2] or ""),
                    event_type       = str(row[3] or ""),
                    event_time       = row[4] if isinstance(row[4], datetime) else datetime.now(),
                    duration_seconds = float(row[5] or 0),
                    track_id         = int(row[6] or 0),
                    is_read          = bool(row[7]),
                ))
            except Exception as exc:
                logger.warning("[SysNotif] Could not parse row %r: %s", row, exc)
        return out