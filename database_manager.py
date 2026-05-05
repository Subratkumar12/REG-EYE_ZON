"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye ZON )
* -==============================================================================
* Name    :database_manager.py
*
*Change History
* 19-01-2025 Subrat Kumar Nayak	Manages database operations including camera/zone data, event storage, policy handling, and asynchronous writing with caching and cleanup.
* 23-04-2025 Fix               	generate_composite_track_id now uses microsecond precision (%H%M%S%f)
*                              	to prevent PRIMARY KEY collisions when the same track fires
*                              	multiple inserts within the same second.
*                              	_save_to_db now uses IF NOT EXISTS guards on both
*                              	Event_Details and Notification_Details inserts so that
*                              	any residual duplicate is silently skipped instead of
*                              	raising a fatal SQLSTATE=23000 error.
* 23-04-2025 Fix               	Detection_Type labels unified with track_timer.py:
*                              	"Normal Activity" -> "Safe"
*                              	"Suspicious Activity" -> "Warning"
*                              	"Critical Alert" -> "Critical"
*
***********************************************************************************
"""

import base64
import json
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pyodbc

from modules.utils.config_manager import cfg

logger = logging.getLogger(__name__)

_CONN_TIMEOUT = 10
_RETRY_DELAY  = 2.0
_MAX_RETRIES  = 3

# ── Detection-type priority — must match track_timer.py labels exactly ── #
# Safe (1) < Warning (2) < Critical (3)
# We never downgrade — update_detection_type only upgrades to a higher tier.
_DETECTION_TYPE_PRIORITY = {
    "Safe":     1,
    "Warning":  2,
    "Critical": 3,
}


@dataclass
class CameraConfig:
    camera_id:   int
    camera_name: str
    url:         str
    username:    str
    ip_address:  str
    password:    str
    port:        Optional[str]
    substream:   Optional[str]
    is_active:   bool


@dataclass
class ZoneConfig:
    zone_id:    int
    camera_id:  int
    zone_name:  str
    points:     list


class DatabaseManager:
    _STOP_SENTINEL = object()

    def __init__(self, server=None, database=None, user=None, password=None, queue_size=None):
        _server     = server     if server     is not None else cfg.db_server
        _database   = database   if database   is not None else cfg.db_database
        _user       = user       if user       is not None else cfg.db_user
        _password   = password   if password   is not None else cfg.db_password
        _queue_size = queue_size if queue_size is not None else cfg.db_queue_size

        self._dsn = (
            f"DRIVER={{ODBC Driver 17 for SQL Server}};"
            f"SERVER={_server};"
            f"DATABASE={_database};"
            f"UID={_user};"
            f"PWD={_password};"
        )

        self._db_queue   = queue.Queue(maxsize=_queue_size)
        self._stop_writer = threading.Event()
        self._writer_thread = threading.Thread(
            target=self._process_db_queue, name="db-writer", daemon=True
        )
        self._writer_thread.start()

        self._zone_cache      = {}
        self._zone_cache_lock = threading.Lock()

        self._policy_cache      = {}
        self._policy_cache_lock = threading.Lock()

        self.base_path       = self._get_base_path()
        self.base_image_path = os.path.join(self.base_path, "ZONE_IMAGES")
        self.base_video_path = os.path.join(self.base_path, "ZONE_VIDEOS")
        self._create_storage_directories()
        self._ensure_columns()

    # ================================================================ #
    # Connection
    # ================================================================ #

    def _get_conn(self):
        return pyodbc.connect(self._dsn, timeout=_CONN_TIMEOUT, autocommit=True)

    def _execute(self, sql, params=(), fetch="none"):
        for attempt in range(1, _MAX_RETRIES + 1):
            conn = None
            try:
                conn = self._get_conn()
                cur  = conn.cursor()
                cur.execute(sql, params)
                if fetch == "one":
                    return cur.fetchone()
                elif fetch == "all":
                    return cur.fetchall()
                return None
            except pyodbc.Error as exc:
                sqlstate = exc.args[0] if exc.args else "unknown"
                msg      = exc.args[1] if len(exc.args) > 1 else str(exc)
                logger.error("[DB] _execute attempt %d/%d SQLSTATE=%s: %s",
                             attempt, _MAX_RETRIES, sqlstate, msg)
                if attempt < _MAX_RETRIES:
                    time.sleep(_RETRY_DELAY)
            finally:
                if conn:
                    try:
                        conn.close()
                    except Exception:
                        pass
        return None

    # ================================================================ #
    # Config / path
    # ================================================================ #

    def _get_config_value(self, key, default=""):
        row = self._execute(
            "SELECT Value FROM [ZONE_DB].[dbo].[Config_Details] WHERE ConfigKey = ?",
            (key,), fetch="one",
        )
        return row[0].strip() if row and row[0] else default

    def _get_base_path(self):
        ini_path = cfg.base_path_override
        if ini_path:
            return ini_path
        db_path = self._get_config_value("BasePath")
        if db_path:
            return db_path
        default = r"D:\ZONE_DATA"
        logger.warning("[DB] No BasePath configured — using default: %s", default)
        return default

    def get_retention_days(self):
        try:
            return int(self._get_config_value("RetentionDays", "30"))
        except ValueError:
            return 30

    def _create_storage_directories(self):
        for path in (self.base_path, self.base_image_path, self.base_video_path):
            os.makedirs(path, exist_ok=True)

    def _ensure_columns(self):
        for table, col, col_def in [
            ("Event_Details",        "Gender",          "VARCHAR(50) NULL"),
            ("Event_Details",        "Object_Sub_Type", "VARCHAR(50) NULL"),
            ("Event_Details",        "Detection_Type",  "VARCHAR(50) NULL"),
            ("Notification_Details", "Gender",          "VARCHAR(50) NULL"),
            ("Notification_Details", "Object_Sub_Type", "VARCHAR(50) NULL"),
            ("Notification_Details", "Detection_Type",  "VARCHAR(50) NULL"),
        ]:
            try:
                self._execute(f"""
                    IF NOT EXISTS (
                        SELECT 1 FROM INFORMATION_SCHEMA.COLUMNS
                        WHERE TABLE_NAME = '{table}' AND COLUMN_NAME = '{col}'
                    )
                    BEGIN
                        ALTER TABLE [dbo].[{table}] ADD [{col}] {col_def}
                    END
                """)
            except Exception as exc:
                logger.warning("[DB] _ensure_columns skipped %s.%s: %s", table, col, exc)

    # ================================================================ #
    # Camera queries
    # ================================================================ #

    def fetch_all_cameras(self) -> List[CameraConfig]:
        rows = self._execute("""
            SELECT [Camera_Id], [Camera_Name], [URL], [Camera_UserName],
                   [Camera_IpAddress], [Camera_Password], [Camera_Port], [Camera_Substream]
            FROM [ZONE_DB].[dbo].[Camera_Details]
            WHERE [Is_Active] = 1
            ORDER BY [Camera_Id]
        """, fetch="all") or []
        cameras = []
        for row in rows:
            cameras.append(CameraConfig(
                camera_id   = int(row[0]),
                camera_name = (row[1] or f"Camera-{row[0]}").strip(),
                url         = (row[2] or "").strip(),
                username    = (row[3] or "").strip(),
                ip_address  = (row[4] or "").strip(),
                password    = (row[5] or "").strip(),
                port        = row[6],
                substream   = row[7],
                is_active   = True,
            ))
        return cameras

    def get_active_cameras(self):
        return self.fetch_all_cameras()

    def get_camera_id_by_name(self, camera_name):
        row = self._execute(
            "SELECT Camera_Id FROM [ZONE_DB].[dbo].[Camera_Details] WHERE Camera_Name = ?",
            (camera_name,), fetch="one",
        )
        if row:
            return int(row[0])
        logger.error("[DB] No Camera_Details row for name='%s'", camera_name)
        return None

    # ================================================================ #
    # Zone queries
    # ================================================================ #

    @staticmethod
    def _parse_points(points_json):
        if not points_json:
            return []
        try:
            pts = json.loads(points_json)
            validated = []
            for p in pts:
                if isinstance(p, dict) and "x" in p and "y" in p:
                    validated.append({"x": float(p["x"]), "y": float(p["y"])})
                elif isinstance(p, (list, tuple)) and len(p) >= 2:
                    validated.append({"x": float(p[0]), "y": float(p[1])})
            return validated
        except Exception:
            return []

    def get_all_zones_for_camera(self, camera_id):
        with self._zone_cache_lock:
            if camera_id in self._zone_cache:
                return [z.copy() for z in self._zone_cache[camera_id]]
        rows = self._execute("""
            SELECT [Id], [Name], [Points]
            FROM [ZONE_DB].[dbo].[Camera_ROI]
            WHERE [CameraId] = ?
            ORDER BY [Id]
        """, (camera_id,), fetch="all") or []
        zones = []
        for row in rows:
            zone_id, zone_name, points_json = row
            zones.append({
                "id":     int(zone_id),
                "name":   (zone_name or f"Zone_{zone_id}").strip(),
                "points": self._parse_points(points_json),
            })
        with self._zone_cache_lock:
            self._zone_cache[camera_id] = zones
        return [z.copy() for z in zones]

    def get_all_zones_all_cameras(self):
        cam_rows = self._execute(
            "SELECT Camera_Id FROM [ZONE_DB].[dbo].[Camera_Details] WHERE Is_Active = 1",
            fetch="all",
        ) or []
        cam_ids = [int(r[0]) for r in cam_rows]

        rows = self._execute("""
            SELECT [Id], [CameraId], [Name], [Points]
            FROM [ZONE_DB].[dbo].[Camera_ROI]
            ORDER BY [CameraId], [Id]
        """, fetch="all") or []

        result = {cid: [] for cid in cam_ids}
        for row in rows:
            zone_id, cam_id, zone_name, points_json = row
            cam_id = int(cam_id)
            zone = {
                "id":     int(zone_id),
                "name":   (zone_name or f"Zone_{zone_id}").strip(),
                "points": self._parse_points(points_json),
            }
            result.setdefault(cam_id, []).append(zone)

        with self._zone_cache_lock:
            for cid, zones in result.items():
                self._zone_cache[cid] = zones

        return result

    def clear_zone_cache(self, camera_id=None):
        with self._zone_cache_lock:
            if camera_id is not None:
                self._zone_cache.pop(camera_id, None)
            else:
                self._zone_cache.clear()

    # ================================================================ #
    # Zone Policy queries
    # ================================================================ #

    def fetch_all_policy_rows(self) -> List[Tuple]:
        rows = self._execute("""
            SELECT [Cam_Id], [Type], [Event], [Alarm], [Count]
            FROM [ZONE_DB].[dbo].[ZonePolicy]
            ORDER BY [Cam_Id], [Type]
        """, fetch="all") or []
        return [(int(r[0]), str(r[1]).strip() if r[1] else "", bool(r[2]), bool(r[3]), bool(r[4]))
                for r in rows]

    def get_type_specific_policy(self, camera_id: int, object_type: str) -> dict:
        cam_id_int = int(camera_id)
        type_key   = object_type.lower().strip()
        cache_key  = (cam_id_int, type_key)

        with self._policy_cache_lock:
            if cache_key in self._policy_cache:
                return self._policy_cache[cache_key].copy()

        row = self._execute("""
            SELECT [Event], [Alarm], [Count]
            FROM [ZONE_DB].[dbo].[ZonePolicy]
            WHERE [Cam_Id] = ?
              AND LOWER(TRIM([Type])) = LOWER(TRIM(?))
        """, (cam_id_int, object_type.strip()), fetch="one")

        if row is not None:
            ev    = bool(row[0])
            alarm = bool(row[1])
            cnt   = bool(row[2])
            policy = {"event": ev, "alarm": alarm, "count": cnt,
                      "any_enabled": ev or alarm or cnt}
            logger.debug(
                "[Policy] DB HIT  cam_id=%d  type='%s'  event=%s  alarm=%s  count=%s",
                cam_id_int, object_type, ev, alarm, cnt,
            )
        else:
            policy = {"event": False, "alarm": False, "count": False, "any_enabled": False}
            logger.debug(
                "[Policy] DB MISS  cam_id=%d  type='%s'  -> no ZonePolicy row, all disabled",
                cam_id_int, object_type,
            )

        with self._policy_cache_lock:
            self._policy_cache[cache_key] = policy

        return policy.copy()

    def get_zone_policy_for_camera(self, camera_id: int) -> dict:
        cam_id_int = int(camera_id)
        cache_key  = (cam_id_int, None)

        with self._policy_cache_lock:
            if cache_key in self._policy_cache:
                return self._policy_cache[cache_key].copy()

        rows = self._execute("""
            SELECT [Event], [Alarm], [Count]
            FROM [ZONE_DB].[dbo].[ZonePolicy]
            WHERE [Cam_Id] = ?
        """, (cam_id_int,), fetch="all") or []

        if not rows:
            policy = {"event": False, "alarm": False, "count": False, "any_enabled": False}
        else:
            ev    = any(bool(r[0]) for r in rows)
            alarm = any(bool(r[1]) for r in rows)
            cnt   = any(bool(r[2]) for r in rows)
            policy = {"event": ev, "alarm": alarm, "count": cnt,
                      "any_enabled": ev or alarm or cnt}

        with self._policy_cache_lock:
            self._policy_cache[cache_key] = policy
        return policy.copy()

    def get_all_camera_policies(self) -> Dict[int, dict]:
        rows = self._execute("""
            SELECT [Cam_Id], [Event], [Alarm], [Count]
            FROM [ZONE_DB].[dbo].[ZonePolicy]
            ORDER BY [Cam_Id]
        """, fetch="all") or []
        camera_policies = {}
        for cam_id, event, alarm, count in rows:
            p = camera_policies.setdefault(
                int(cam_id),
                {"event": False, "alarm": False, "count": False, "any_enabled": False},
            )
            if bool(event): p["event"] = True
            if bool(alarm): p["alarm"] = True
            if bool(count): p["count"] = True
        for p in camera_policies.values():
            p["any_enabled"] = p["event"] or p["alarm"] or p["count"]
        with self._policy_cache_lock:
            for cid, p in camera_policies.items():
                self._policy_cache[(cid, None)] = p
        logger.info("[DB] get_all_camera_policies -> %d camera(s)", len(camera_policies))
        return camera_policies

    def get_enabled_yolo_class_ids(self, camera_id: int) -> List[int]:
        cam_id_int = int(camera_id)
        rows = self._execute("""
            SELECT [Type]
            FROM [ZONE_DB].[dbo].[ZonePolicy]
            WHERE [Cam_Id] = ?
              AND ([Event] = 1 OR [Alarm] = 1 OR [Count] = 1)
        """, (cam_id_int,), fetch="all") or []

        enabled_types = {str(r[0]).strip().lower() for r in rows if r[0]}
        type_to_ids = {
            "person":  [0],
            "vehicle": [1, 2, 3, 5, 7],
            "animal":  [14, 16, 17, 19, 20, 21, 22],
            "others":  [43, 67],
        }
        class_ids = []
        for t in enabled_types:
            class_ids.extend(type_to_ids.get(t, []))
        enabled = sorted(set(class_ids))
        logger.debug("[Policy] cam_id=%d enabled YOLO classes: %s", cam_id_int, enabled)
        return enabled

    def clear_policy_cache(self, camera_id: int = None):
        with self._policy_cache_lock:
            if camera_id is not None:
                cam_id_int = int(camera_id)
                keys_to_del = [k for k in self._policy_cache if k[0] == cam_id_int]
                for k in keys_to_del:
                    del self._policy_cache[k]
            else:
                n = len(self._policy_cache)
                self._policy_cache.clear()
                logger.debug("[Policy] Full cache cleared (%d entries removed)", n)

    def should_save_to_event_details(self, camera_id, object_type):
        return self.get_type_specific_policy(camera_id, object_type)["event"]

    def should_save_to_notification_details(self, camera_id, object_type):
        return self.get_type_specific_policy(camera_id, object_type)["alarm"]

    def should_count_only(self, camera_id, object_type):
        p = self.get_type_specific_policy(camera_id, object_type)
        return p["count"] and not p["event"] and not p["alarm"]

    def check_any_policy_enabled(self, camera_id):
        return self.get_zone_policy_for_camera(camera_id)["any_enabled"]

    # ================================================================ #
    # Event ID
    # ================================================================ #

    @staticmethod
    def generate_composite_track_id(camera_name, track_id, timestamp=None):
        safe = (camera_name.replace(" ", "_").replace(":", "_")
                .replace("\\", "_").replace("/", "_"))
        if timestamp is None:
            timestamp = datetime.now()
        ms = timestamp.strftime('%f')[:3]
        return f"{safe}_{timestamp.strftime('%H%M%S')}{ms}_{track_id}"

    # ================================================================ #
    # Image helpers
    # ================================================================ #

    def save_image_to_disk(self, image_base64, camera_name, timestamp):
        if not image_base64:
            logger.error("[DB] save_image_to_disk: empty base64 for cam '%s'", camera_name)
            return None
        try:
            image_data = base64.b64decode(image_base64)
            date_str   = timestamp.strftime("%d-%m-%Y")
            safe_name  = (camera_name.replace(" ", "_").replace(":", "_")
                                     .replace("\\", "_").replace("/", "_"))
            dir_path   = os.path.join(self.base_image_path, date_str, safe_name)
            os.makedirs(dir_path, exist_ok=True)
            filename  = timestamp.strftime("%Y%m%d_%H%M%S_%f") + ".jpg"
            full_path = os.path.join(dir_path, filename)
            with open(full_path, "wb") as f:
                f.write(image_data)
            return os.path.join(date_str, safe_name, filename)
        except Exception as exc:
            logger.error("[DB] save_image_to_disk failed for '%s': %s", camera_name, exc)
            return None

    def get_full_image_path(self, relative):
        return os.path.join(self.base_image_path, relative) if relative else None

    def get_full_video_path(self, relative):
        return os.path.join(self.base_video_path, relative) if relative else None

    def update_video_path(self, video_path, event_id):
        conn = None
        try:
            conn = self._get_conn()
            cur  = conn.cursor()
            cur.execute(
                "UPDATE [ZONE_DB].[dbo].[Event_Details] SET [Link]=? WHERE [Event_Id]=?",
                (video_path, event_id))
            cur.execute(
                "UPDATE [ZONE_DB].[dbo].[Notification_Details] SET [Link]=? WHERE [Event_Id]=?",
                (video_path, event_id))
            return True
        except pyodbc.Error as exc:
            logger.error("[DB] update_video_path failed SQLSTATE=%s: %s",
                         exc.args[0] if exc.args else "?",
                         exc.args[1] if len(exc.args) > 1 else str(exc))
            return False
        finally:
            if conn:
                try:
                    conn.close()
                except Exception:
                    pass

    # ================================================================ #
    # Detection_Type update — called by TrackTimer tier upgrades
    # ================================================================ #

    def update_detection_type(
        self,
        cam_id:         int,
        track_id:       int,
        detection_type: str,
        camera_name:    str,
    ):
        new_priority = _DETECTION_TYPE_PRIORITY.get(detection_type, 0)
        if new_priority == 0:
            logger.warning("[DB] update_detection_type: unknown label '%s'", detection_type)
            return

        # Build list of labels that should be replaced (lower tier only)
        old_labels = [
            lbl for lbl, pri in _DETECTION_TYPE_PRIORITY.items()
            if pri < new_priority
        ]
        if not old_labels:
            return  # Already at highest tier

        placeholders = ",".join("?" * len(old_labels))

        conn = None
        try:
            conn = self._get_conn()
            cur  = conn.cursor()

            # Event_Details
            cur.execute(f"""
                UPDATE [ZONE_DB].[dbo].[Event_Details]
                SET    [Detection_Type] = ?
                WHERE  [Camera_Id] = ?
                  AND  [Event_Id]   LIKE ?
                  AND  ([Detection_Type] IN ({placeholders})
                        OR [Detection_Type] IS NULL)
            """, detection_type, int(cam_id),
                f"%\_{track_id}",
                *old_labels)

            rows_event = cur.rowcount

            # Notification_Details
            cur.execute(f"""
                UPDATE [ZONE_DB].[dbo].[Notification_Details]
                SET    [Detection_Type] = ?
                WHERE  [Camera_Id] = ?
                  AND  [Event_Id]   LIKE ?
                  AND  ([Detection_Type] IN ({placeholders})
                        OR [Detection_Type] IS NULL)
            """, detection_type, int(cam_id),
                f"%\_{track_id}",
                *old_labels)

            rows_notif = cur.rowcount

            if rows_event or rows_notif:
                logger.info(
                    "[DB] Detection_Type -> '%s'  cam_id=%d  track_id=%d  "
                    "event_rows=%d  notif_rows=%d",
                    detection_type, cam_id, track_id, rows_event, rows_notif,
                )

        except pyodbc.Error as exc:
            sqlstate = exc.args[0] if exc.args else "unknown"
            msg      = exc.args[1] if len(exc.args) > 1 else str(exc)
            logger.error(
                "[DB] update_detection_type failed  cam_id=%d  track_id=%d  "
                "SQLSTATE=%s: %s",
                cam_id, track_id, sqlstate, msg,
            )
        except Exception as exc:
            logger.error("[DB] Unexpected error in update_detection_type: %s",
                         exc, exc_info=True)
        finally:
            if conn:
                try:
                    conn.close()
                except Exception:
                    pass

    # ================================================================ #
    # Async write queue
    # ================================================================ #

    def save_to_db_queue(self, object_id, image_base64, timestamp, object_type,
                         object_sub_type, camera_name, camera_id,
                         gender="", video_path=None, zone_name="",
                         detection_type="Safe"):   # <- default is now "Safe"

        try:
            self._db_queue.put_nowait((
                object_id, image_base64, timestamp, object_type,
                object_sub_type, camera_name, int(camera_id), gender, video_path,
                zone_name, detection_type,
            ))
            logger.debug(
                "[DB] Enqueued  cam='%s' (id=%d)  type=%s  subtype=%s  "
                "zone='%s'  detection_type=%s  qsize~%d",
                camera_name, camera_id, object_type, object_sub_type,
                zone_name, detection_type, self._db_queue.qsize(),
            )
        except queue.Full:
            logger.warning("[DB] Write queue full — event dropped (cam=%s)", camera_name)

    def _process_db_queue(self):
        while True:
            try:
                item = self._db_queue.get(timeout=0.5)
                if item is self._STOP_SENTINEL:
                    self._db_queue.task_done()
                    break
                try:
                    self._save_to_db(item)
                except Exception as exc:
                    logger.error("[DB] _save_to_db error: %s", exc, exc_info=True)
                finally:
                    self._db_queue.task_done()
            except queue.Empty:
                if self._stop_writer.is_set():
                    break

    def _save_to_db(self, item):
        (object_id, image_base64, timestamp, object_type, object_sub_type,
         camera_name, camera_id, gender, video_path, zone_name,
         detection_type) = item

        zone_name      = zone_name or "Default Zone"
        video_path     = "None"
        # FIX: fallback is now "Safe" — never inserts old label strings
        detection_type = detection_type or "Safe"

        # ── Safety-net policy re-check ──────────────────────────────────
        policy     = self.get_type_specific_policy(camera_id, object_type)
        save_event = policy["event"]
        save_alarm = policy["alarm"]
        count_only = policy["count"] and not save_event and not save_alarm

        if not save_event and not save_alarm and not count_only:
            logger.debug(
                "[DB] Safety-net skip  cam_id=%d  type=%s  all flags=0",
                camera_id, object_type,
            )
            return

        if count_only:
            logger.info("[DB] Count-only  cam=%s  type=%s  zone=%s",
                        camera_name, object_type, zone_name)
            return

        img_relative = self.save_image_to_disk(image_base64, camera_name, timestamp)
        if img_relative is None:
            logger.error("[DB] Image save failed — event not saved (cam=%s)", camera_name)
            return

        event_id = self.generate_composite_track_id(camera_name, object_id, timestamp)

        conn = None
        try:
            conn = self._get_conn()
            cur  = conn.cursor()

            if save_event:
                # IF NOT EXISTS guard prevents PK violation on any residual duplicate
                cur.execute("""
                    IF NOT EXISTS (
                        SELECT 1 FROM [ZONE_DB].[dbo].[Event_Details]
                        WHERE [Event_Id] = ?
                    )
                    INSERT INTO [ZONE_DB].[dbo].[Event_Details]
                        ([Event_Id], [Event_Time], [Camera_Id], [Camera_Name], [Img],
                         [Object_Type], [Object_Sub_Type], [Zone_Name], [Gender],
                         [Link], [Detection_Type])
                    VALUES (?, GETDATE(), ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    event_id,                                    # EXISTS check
                    event_id, camera_id, camera_name, img_relative,
                    object_type, object_sub_type, zone_name, gender,
                    video_path, detection_type)

                if cur.rowcount:
                    logger.info(
                        "[DB] Event saved  id=%s  cam=%s  type=%s  subtype=%s  "
                        "zone=%s  detection_type=%s",
                        event_id, camera_name, object_type, object_sub_type,
                        zone_name, detection_type,
                    )
                else:
                    logger.warning(
                        "[DB] Event skipped (duplicate key)  id=%s  cam=%s",
                        event_id, camera_name,
                    )

            if save_alarm:
                # IF NOT EXISTS guard for Notification_Details
                cur.execute("""
                    IF NOT EXISTS (
                        SELECT 1 FROM [ZONE_DB].[dbo].[Notification_Details]
                        WHERE [Event_Id] = ?
                    )
                    INSERT INTO [ZONE_DB].[dbo].[Notification_Details]
                        ([Event_Id], [Img], [Event_Time], [Object_Type], [Camera_Id],
                         [Camera_Name], [Link], [Gender], [Object_Sub_Type], [Zone_Name],
                         [Ack_Message], [Ack_By], [Ack_Time], [Email], [Detection_Type])
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, 0, ?)
                """,
                    event_id,                                    # EXISTS check
                    event_id, img_relative, timestamp, object_type,
                    camera_id, camera_name, video_path, gender,
                    object_sub_type, zone_name, detection_type)

                if cur.rowcount:
                    logger.info(
                        "[DB] Alarm saved  id=%s  cam=%s  type=%s  subtype=%s  "
                        "zone=%s  detection_type=%s",
                        event_id, camera_name, object_type, object_sub_type,
                        zone_name, detection_type,
                    )
                else:
                    logger.warning(
                        "[DB] Alarm skipped (duplicate key)  id=%s  cam=%s",
                        event_id, camera_name,
                    )

        except pyodbc.Error as exc:
            sqlstate = exc.args[0] if exc.args else "unknown"
            msg      = exc.args[1] if len(exc.args) > 1 else str(exc)
            logger.error("[DB] Insert failed (id=%s cam=%s) SQLSTATE=%s: %s",
                         event_id, camera_name, sqlstate, msg)
        except Exception as exc:
            logger.error("[DB] Unexpected error in _save_to_db: %s", exc, exc_info=True)
        finally:
            if conn:
                try:
                    conn.close()
                except Exception:
                    pass

    # ================================================================ #
    # Acknowledge
    # ================================================================ #

    def acknowledge_notification(self, event_id, ack_message, ack_by, ack_time, email=False):
        try:
            self._execute("""
                UPDATE [ZONE_DB].[dbo].[Notification_Details]
                SET Ack_Message = ?, Ack_By = ?, Ack_Time = ?, Email = ?
                WHERE Event_Id = ?
            """, (ack_message, ack_by, ack_time, 1 if email else 0, event_id))
            logger.info("[DB] Acknowledged  id=%s  by=%s", event_id, ack_by)
            return True
        except pyodbc.Error as exc:
            logger.error("[DB] acknowledge_notification failed: %s", exc)
            return False

    # ================================================================ #
    # Retention / cleanup
    # ================================================================ #

    def cleanup_old_records(self):
        retention_days = self.get_retention_days()
        old_rows = self._execute("""
            SELECT [Event_Id], [Img], [Link]
            FROM [ZONE_DB].[dbo].[Event_Details]
            WHERE [Event_Time] < DATEADD(DAY, -?, GETDATE())
        """, (retention_days,), fetch="all") or []

        images_deleted = videos_deleted = 0
        for _, img_path, video_path in old_rows:
            for full in (self.get_full_image_path(img_path),
                         self.get_full_video_path(video_path)):
                if full and os.path.exists(full):
                    try:
                        os.remove(full)
                        if "IMAGES" in full:
                            images_deleted += 1
                        else:
                            videos_deleted += 1
                    except Exception as exc:
                        logger.warning("[DB] Could not delete %s: %s", full, exc)

        self._execute(
            "DELETE FROM [ZONE_DB].[dbo].[Notification_Details] "
            "WHERE [Event_Time] < DATEADD(DAY, -?, GETDATE())",
            (retention_days,),
        )
        self._execute(
            "DELETE FROM [ZONE_DB].[dbo].[Event_Details] "
            "WHERE [Event_Time] < DATEADD(DAY, -?, GETDATE())",
            (retention_days,),
        )
        self._cleanup_empty_directories()
        logger.info("[DB] Cleanup done  retention=%d days  events=%d  images=%d  videos=%d",
                    retention_days, len(old_rows), images_deleted, videos_deleted)
        return len(old_rows)

    def _cleanup_empty_directories(self):
        for base in (self.base_image_path, self.base_video_path):
            if not os.path.exists(base):
                continue
            for date_dir in os.listdir(base):
                date_path = os.path.join(base, date_dir)
                if not os.path.isdir(date_path):
                    continue
                for cam_dir in os.listdir(date_path):
                    cam_path = os.path.join(date_path, cam_dir)
                    if os.path.isdir(cam_path) and not os.listdir(cam_path):
                        try:
                            os.rmdir(cam_path)
                        except Exception:
                            pass
                if os.path.isdir(date_path) and not os.listdir(date_path):
                    try:
                        os.rmdir(date_path)
                    except Exception:
                        pass

    # ================================================================ #
    # Lifecycle
    # ================================================================ #

    def close(self):
        logger.info("[DB] Flushing write queue ...")
        self._stop_writer.set()
        try:
            self._db_queue.put_nowait(self._STOP_SENTINEL)
        except queue.Full:
            pass
        self._db_queue.join()
        self._writer_thread.join(timeout=5.0)
        logger.info("[DB] DatabaseManager closed")