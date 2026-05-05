
"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye LPR )
* -==============================================================================
* Name    :event_count_manager.py
*
*Change History
* 19-01-2026 Subrat Kumar Nayak	created to This file manages multiple camera-specific SORT tracking instances
and routes detections per camera to maintain consistent object tracking across all video streams..
*
***********************************************************************************
"""


import logging
from datetime import date
from queue import Empty, Queue
from threading import Event, Lock, Thread
from typing import Optional

import pyodbc

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Singleton Handler  (mirrors old EventCountHandler exactly)
# ══════════════════════════════════════════════════════════════════════════════

class EventCountHandler:
    _instance = None
    _lock = Lock()

    def __new__(cls, *args, **kwargs):
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
        return cls._instance

    # dsn is passed only on the very first construction call
    def __init__(self, dsn: str = None):
        if self._initialized:
            return

        if dsn is None:
            raise ValueError(
                "EventCountHandler first call requires dsn= argument. "
                "Pass db_manager._dsn from main.py."
            )

        self._dsn = dsn
        self.camera_list = {}
        self.object_subtype_map = {}   # {Id: {"obj_type": ..., "subtype": ...}}
        self._initialized = True

        self.fetch_camera_list()
        self.fetch_object_subtypes()
        self.ensure_event_count_table()
        self.initialize_counts_for_today()

    # ── connection ─────────────────────────────────────────────────────────
    def _get_connection(self):
        return pyodbc.connect(self._dsn, autocommit=True)

    # ── fetch cameras ───────────────────────────────────────────────────────
    def fetch_camera_list(self):
        try:
            conn = self._get_connection()
            cur  = conn.cursor()
            cur.execute(
                "SELECT Camera_Id, Camera_Name FROM [ZONE_DB].[dbo].[Camera_Details]"
            )
            self.camera_list = {
                row.Camera_Id: {"Cam_Name": row.Camera_Name}
                for row in cur.fetchall()
            }
            cur.close()
            conn.close()
            # logger.info("[EventCount] Loaded %d camera(s)", len(self.camera_list))
        except Exception as exc:
            logger.error("fetch_camera_list error")

    # ── fetch ObjectTypes ───────────────────────────────────────────────────
    def fetch_object_subtypes(self):
        try:
            conn = self._get_connection()
            cur  = conn.cursor()
            cur.execute(
                "SELECT Id, Object_Type, Object_Sub_Type "
                "FROM [ZONE_DB].[dbo].[ObjectTypes]"
            )
            self.object_subtype_map = {
                row.Id: {
                    "obj_type": row.Object_Type,
                    "subtype":  row.Object_Sub_Type,
                }
                for row in cur.fetchall()
            }
            cur.close()
            conn.close()
            # logger.info(
            #     "[EventCount] Loaded %d object subtype(s)", len(self.object_subtype_map)
            # )
            for oid, info in sorted(self.object_subtype_map.items()):
                print("")
                # logger.debug(
                #     "[EventCount]   Id=%-3d  type=%-10s  subtype=%s",
                #     oid, info["obj_type"], info["subtype"],
                # )
        except Exception as exc:
            logger.error("[EventCount] fetch_object_subtypes error: %s", exc)

    # ── ensure table exists ─────────────────────────────────────────────────
    def ensure_event_count_table(self):
        try:
            conn = self._get_connection()
            cur  = conn.cursor()
            cur.execute("""
                IF NOT EXISTS (
                    SELECT * FROM INFORMATION_SCHEMA.TABLES
                    WHERE TABLE_NAME = 'Event_Count'
                )
                BEGIN
                    CREATE TABLE [dbo].[Event_Count] (
                        Id              INT IDENTITY PRIMARY KEY,
                        Event_Date      DATE,
                        Camera_Id       INT,
                        Object_Sub_Type INT,
                        Count           INT DEFAULT 0,
                        Last_Updated    DATETIME DEFAULT GETDATE()
                    )
                END
            """)
            cur.close()
            conn.close()
            # logger.info("[EventCount] Event_Count table verified / created")
        except Exception as exc:
            logger.error("[EventCount] ensure_event_count_table error: %s", exc)

    # ── seed today's rows (CROSS JOIN, skip existing) ───────────────────────
    def initialize_counts_for_today(self):
        """
        Insert a zero-count row for every (Camera_Id x ObjectTypes.Id)
        combination that does not yet exist for today.
        Identical to the old code's CROSS JOIN INSERT pattern.
        """
        try:
            conn = self._get_connection()
            cur  = conn.cursor()
            cur.execute("""
                INSERT INTO [dbo].[Event_Count]
                    (Event_Date, Camera_Id, Object_Sub_Type, Count)
                SELECT
                    CAST(GETDATE() AS DATE),
                    c.Camera_Id,
                    o.Id,
                    0
                FROM [dbo].[Camera_Details] c
                CROSS JOIN [dbo].[ObjectTypes] o
                WHERE NOT EXISTS (
                    SELECT 1
                    FROM [dbo].[Event_Count] ec
                    WHERE ec.Event_Date      = CAST(GETDATE() AS DATE)
                      AND ec.Camera_Id       = c.Camera_Id
                      AND ec.Object_Sub_Type = o.Id
                )
            """)
            cur.close()
            conn.close()
            # logger.info("[EventCount] Today's rows initialised (CROSS JOIN seed)")
        except Exception as exc:
            logger.error("[EventCount] initialize_counts_for_today error: %s", exc)

    # ── increment count ─────────────────────────────────────────────────────
    def update_event_count_for_today(self, camera_id: int, object_sub_type):
        """
        Accepts either:
          - a string subtype name  e.g. "Car", "Person"  (looked up in object_subtype_map)
          - an int ObjectTypes.Id  e.g. 3                (used directly)

        Mirrors the old code's loop-based lookup exactly.
        """
        try:
            # ── resolve to ObjectTypes.Id ──────────────────────────────
            if isinstance(object_sub_type, int):
                obj_id = object_sub_type
            else:
                obj_id = 0
                subtype_str = str(object_sub_type).strip().lower()
                for data_id, info in self.object_subtype_map.items():
                    if info["subtype"].strip().lower() == subtype_str:
                        obj_id = data_id
                        break

            if obj_id == 0:
                logger.warning(
                    "[EventCount] Unknown subtype '%s' for cam_id=%d — skipped",
                    object_sub_type, camera_id,
                )
                return

            today = date.today()
            conn  = self._get_connection()
            cur   = conn.cursor()
            cur.execute("""
                UPDATE [dbo].[Event_Count]
                SET    Count        = Count + 1,
                       Last_Updated = GETDATE()
                WHERE  Camera_Id       = ?
                  AND  Object_Sub_Type = ?
                  AND  Event_Date      = ?
            """, camera_id, obj_id, today)
            cur.close()
            conn.close()

            # logger.debug(
            #     "[EventCount] +1  cam_id=%d  subtype='%s'  obj_id=%d  date=%s",
            #     camera_id, object_sub_type, obj_id, today,
            # )
        except Exception as exc:
            logger.error(
                "update_event_count_for_today error ")


# ══════════════════════════════════════════════════════════════════════════════
# Worker Thread  (mirrors old EventCountWorker exactly)
# ══════════════════════════════════════════════════════════════════════════════

class EventCountWorker(Thread):


    def __init__(self, handler: EventCountHandler, queue: Queue):
        super().__init__(daemon=True, name="event-count-worker")
        self.handler      = handler
        self.queue        = queue
        self.stop_event   = Event()
        self.current_date = date.today()

    def run(self):
        # logger.info("[EventCount] Worker started")
        self.handler.initialize_counts_for_today()

        while not self.stop_event.is_set():

            # ── date rollover ──────────────────────────────────────────
            if date.today() != self.current_date:
                self.current_date = date.today()
                # logger.info("[EventCount] Date rolled over — seeding new rows")
                self.handler.initialize_counts_for_today()

            try:
                camera_id, object_sub_type = self.queue.get(timeout=0.5)
                self.handler.update_event_count_for_today(camera_id, object_sub_type)
                self.queue.task_done()
            except Empty:
                pass
            except Exception as exc:
                logger.error("[EventCount] Worker loop error: %s", exc)

        # logger.info("[EventCount] Worker stopped")

    def stop(self):
        self.stop_event.set()


# ══════════════════════════════════════════════════════════════════════════════
# Public facade — used by main.py
# ══════════════════════════════════════════════════════════════════════════════

class EventCountManager:
    def __init__(self, db_manager):
        self._queue   = Queue()
        self._handler = EventCountHandler(dsn=db_manager._dsn)

        # ── seen-track guard ───────────────────────────────────────────
        # Key: (camera_id, track_id)  Value: not used — set membership only
        self._seen_tracks: set = set()
        self._seen_lock = Lock()
        # ──────────────────────────────────────────────────────────────

        self._worker  = EventCountWorker(self._handler, self._queue, self)  # pass self
        self._worker.start()
        # logger.info("[EventCount] EventCountManager ready")

    # ── called by the worker on date rollover ──────────────────────────
    def clear_seen_tracks(self):
        """Reset the seen-track set at midnight so a new day starts fresh."""
        with self._seen_lock:
            n = len(self._seen_tracks)
            self._seen_tracks.clear()
        logger.info("[EventCount] Seen-track set cleared (%d entries) for new day", n)

    # ── public increment ───────────────────────────────────────────────
    def increment(self, camera_id: int, object_sub_type, track_id: Optional[int] = None):
        if track_id is not None:
            key = (int(camera_id), int(track_id))
            with self._seen_lock:
                if key in self._seen_tracks:
                    # Already counted today — skip silently
                    logger.debug(
                        "[EventCount] Already counted cam_id=%d track_id=%d — skipped",
                        camera_id, track_id,
                    )
                    return
                self._seen_tracks.add(key)
            logger.debug(
                "[EventCount] New track counted cam_id=%d track_id=%d subtype=%s",
                camera_id, track_id, object_sub_type,
            )

        self._queue.put((int(camera_id), object_sub_type))

    def close(self):
        """Drain the queue then stop the worker. Call on shutdown."""
        # logger.info(
        #     "[EventCount] Shutting down — draining queue (%d item(s))",
        #     self._queue.qsize(),
        # )
        self._queue.join()
        self._worker.stop()
        self._worker.join(timeout=5.0)
        logger.info("[EventCount] EventCountManager closed")


# ══════════════════════════════════════════════════════════════════════════════
# Worker — updated to call manager.clear_seen_tracks() on date rollover
# ══════════════════════════════════════════════════════════════════════════════

class EventCountWorker(Thread):

    def __init__(self, handler: EventCountHandler, queue: Queue, manager: "EventCountManager"):
        super().__init__(daemon=True, name="event-count-worker")
        self.handler      = handler
        self.queue        = queue
        self.manager      = manager          # ← NEW: back-reference to clear seen set
        self.stop_event   = Event()
        self.current_date = date.today()

    def run(self):
        # logger.info("[EventCount] Worker started")
        self.handler.initialize_counts_for_today()

        while not self.stop_event.is_set():

            # ── date rollover ──────────────────────────────────────────
            if date.today() != self.current_date:
                self.current_date = date.today()
                # logger.info("[EventCount] Date rolled over — seeding new rows")
                self.handler.initialize_counts_for_today()
                self.manager.clear_seen_tracks()             # ← NEW: reset seen set

            try:
                camera_id, object_sub_type = self.queue.get(timeout=0.5)
                self.handler.update_event_count_for_today(camera_id, object_sub_type)
                self.queue.task_done()
            except Empty:
                pass
            except Exception as exc:
                logger.error("[EventCount] Worker loop error: %s", exc)

        # logger.info("[EventCount] Worker stopped")

    def stop(self):
        self.stop_event.set()