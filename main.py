"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye ZON )
* -==============================================================================
* Name    : main.py
*
* Change History
* 19-01-2025 Subrat Kumar Nayak    Created to run the whole system—getting camera
*                                   video, detecting and tracking people, checking
*                                   zones, and sending alerts.
* 28-04-2025 Subrat Kumar Nayak    Added PolicyValidator to check if cameras have
*                                   enabled object detection policies. Displays
*                                   warning window if no objects are enabled.
* 30-04-2025 Fix                   Moved PolicyValidator check BEFORE cam_manager
*                                   .start_all() so no threads or detection code
*                                   runs when validation fails. Only DB is needed
*                                   to perform the policy check.
*
***********************************************************************************
"""

import logging
import time

import cv2

from modules.camera.multi_camera_manager import MultiCameraManager
from modules.database.database_manager import DatabaseManager
from modules.detection.multi_camera_detection_manager import MultiCameraDetectionManager
from modules.drawing.drawing import create_windows
from modules.event.event_processor import EventProcessor
from modules.orchestrator.frame_orchestrator import FrameOrchestrator
from modules.tracking.multi_camera_tracking_manager import MultiCameraTrackingManager
from modules.utils.config_manager import cfg
from modules.utils.event_count_manager import EventCountManager
from modules.utils.log_handler import LogHandler
from modules.utils.policy_validator import PolicyValidator
from modules.utils.system_notification_manager import SystemNotificationManager
from modules.utils.track_timer import TrackTimer

logger = logging.getLogger(__name__)

STATS_INTERVAL: float = cfg.stats_interval
POLICY_REFRESH_INTERVAL: float = 30.0


def _log_config_summary() -> None:
    """Print a structured config overview to stdout at startup."""
    from modules.drawing.drawing import MIN_DRAW_CONF
    sep = "=" * 64
    rows = [
        ("Config file", str(cfg._path)),
        ("", ""),
        ("[database]  server", cfg.db_server),
        ("           database", cfg.db_database),
        ("           user", cfg.db_user),
        ("           queue_size", cfg.db_queue_size),
        ("", ""),
        ("[camera]    target_fps", cfg.target_fps),
        ("           backend", cfg.capture_backend_str),
        ("           max_drain", cfg.max_drain_grabs),
        ("", ""),
        ("[detection] model", cfg.model_path),
        ("           conf_threshold", cfg.conf_threshold),
        ("           every_n_frames", cfg.detect_every_n_frames),
        ("", ""),
        ("[events]    cooldown_sec", cfg.event_cooldown_sec),
        ("           min_draw_conf", MIN_DRAW_CONF),
    ]
    lines = [sep, "  CONFIG SUMMARY", sep]
    for k, v in rows:
        lines.append("" if not k and not v else f"  {k:<32} {v}")
    lines.append(sep)
    print("\n".join(lines), flush=True)


def main() -> None:
    """
    Main entry point for VisionAI system.

    Flow:
    1. Initialize database manager only
    2. Load camera list from DB
    3. *** Validate policies BEFORE starting any threads ***
    4. If validation fails → show popup and exit cleanly (nothing else runs)
    5. If validation passes → start all managers and run detection pipeline
    6. Run main display loop
    7. Graceful shutdown
    """

    logger.info("="*70)
    logger.info("VisionAI System Starting...")
    logger.info("="*70)

    # ── 1. Database only — minimal init needed for policy check ───────
    db_manager = DatabaseManager(
        server=cfg.db_server,
        database=cfg.db_database,
        user=cfg.db_user,
        password=cfg.db_password,
        queue_size=cfg.db_queue_size,
    )
    logger.info("[Main] DatabaseManager initialized")

    # ── 2. Fetch camera list (DB read only, no threads started yet) ───
    all_db_cameras = db_manager.fetch_all_cameras()
    cam_id_to_name = {cam.camera_id: cam.camera_name for cam in all_db_cameras}
    cam_ids_from_db = [cam.camera_id for cam in all_db_cameras]

    logger.info("[Main] Loaded %d camera(s) from database", len(all_db_cameras))

    # ── 3. POLICY VALIDATION — before anything else starts ────────────
    logger.info("[Main] Validating camera object detection policies...")

    policy_validator = PolicyValidator(db_manager)
    all_cameras_valid = policy_validator.validate(cam_ids_from_db)

    if not all_cameras_valid:
        logger.critical(
            "[Main]  POLICY VALIDATION FAILED: "
            "No cameras have any enabled objects. "
            "Please configure ZonePolicy table and restart."
        )
        # Only DB was started — close it cleanly and exit.
        # No camera threads, detection, or tracking were ever started.
        db_manager.close()
        logger.info("[Main] System exit due to policy validation failure.")
        return  # ← nothing else runs

    logger.info("[Main] ✓ POLICY VALIDATION PASSED - proceeding with full startup")

    # ── 4. Now safe to start all remaining managers ────────────────────
    count_manager = EventCountManager(db_manager)
    logger.info("[Main] EventCountManager initialized")

    track_timer = TrackTimer()
    logger.info("[Main] TrackTimer initialized")

    sn_manager = SystemNotificationManager(db_manager)
    logger.info("[Main] SystemNotificationManager initialized")

    cam_manager = MultiCameraManager(
        db_manager=db_manager,
        monitor_interval=cfg.monitor_interval,
        sn_manager=sn_manager,
    )
    cam_manager.start_all()
    cam_ids = cam_manager.get_camera_ids()
    raw_zones = db_manager.get_all_zones_all_cameras()

    logger.info("[Main] MultiCameraManager started with %d camera(s)", len(cam_ids))

    # ── 5. Detection + tracking ────────────────────────────────────────
    det_manager = MultiCameraDetectionManager(cam_manager, db_manager=db_manager)
    det_manager.start()
    logger.info("[Main] MultiCameraDetectionManager started")

    track_manager = MultiCameraTrackingManager(
        cam_ids=cam_ids,
        max_age=cfg.tracking_max_age,
        min_hits=cfg.tracking_min_hits,
        iou_threshold=cfg.tracking_iou_threshold,
    )
    logger.info("[Main] MultiCameraTrackingManager initialized")

    # ── 6. Event processor + display windows ──────────────────────────
    event_processor = EventProcessor(
        db_manager=db_manager,
        count_manager=count_manager,
        sn_manager=sn_manager,
        track_timer=track_timer,
    )
    logger.info("[Main] EventProcessor initialized")

    windows = create_windows(cam_ids)
    logger.info("[Main] OpenCV display windows created")

    # ── 7. Orchestrator ────────────────────────────────────────────────
    orchestrator = FrameOrchestrator(
        cam_ids=cam_ids,
        cam_id_to_name=cam_id_to_name,
        raw_zones=raw_zones,
        det_manager=det_manager,
        track_manager=track_manager,
        event_processor=event_processor,
        windows=windows,
    )
    logger.info("[Main] FrameOrchestrator initialized")

    logger.info("="*70)
    logger.info("VisionAI System Running - Press 'Q' or 'ESC' to exit")
    logger.info("="*70)

    # ── 8. Main loop ───────────────────────────────────────────────────
    last_policy_ref = time.monotonic()
    last_stats = time.monotonic()
    frame_count = 0

    try:
        while True:
            now = time.monotonic()
            frame_count += 1

            # Periodic policy cache refresh
            if now - last_policy_ref >= POLICY_REFRESH_INTERVAL:
                db_manager.clear_policy_cache()
                last_policy_ref = now

            # One display-loop iteration — returns False when user quits
            if not orchestrator.run_once():
                logger.info("[Main] User quit signal received")
                break

            # Periodic stats
            if now - last_stats >= STATS_INTERVAL:
                cam_manager.print_stats()
                det_manager.print_stats()
                logger.info("[Main] Frame count: %d", frame_count)
                last_stats = now

    except KeyboardInterrupt:
        logger.info("[Main] Keyboard interrupt received")
    except Exception as exc:
        logger.error("[Main] Unexpected error in main loop: %s", exc, exc_info=True)

    # ── 9. Graceful shutdown ───────────────────────────────────────────
    logger.info("="*70)
    logger.info("VisionAI System Shutting Down...")
    logger.info("="*70)

    logger.info("[Main] Stopping detection manager...")
    det_manager.stop()

    logger.info("[Main] Stopping camera manager...")
    cam_manager.stop_all()

    logger.info("[Main] Closing event count manager...")
    count_manager.close()

    logger.info("[Main] Closing system notification manager...")
    sn_manager.close()

    logger.info("[Main] Closing database manager...")
    db_manager.close()

    logger.info("[Main] Destroying OpenCV windows...")
    cv2.destroyAllWindows()

    logger.info("="*70)
    logger.info("VisionAI System Exited Cleanly")
    logger.info("="*70)


if __name__ == "__main__":
    main()