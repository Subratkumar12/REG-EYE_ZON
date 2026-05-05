"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye ZON )
* ==============================================================================
* Name    : policy_validator.py
*
* Change History
* 28-04-2025 Subrat Kumar Nayak    Created to validate zone policies and detect
*                                   when no enabled objects exist for cameras.
*                                   Displays styled warning window centered on
*                                   screen. Closes on button click or any key.
* 30-04-2025 Update                Replaced OpenCV warning window with a clean
*                                   professional Tkinter-based popup (white bg).
*                                   Logic changed: show warning only when ALL
*                                   cameras have every flag = 0.
*
***********************************************************************************
"""

import logging
import tkinter as tk
from tkinter import font as tkfont
from typing import List, Tuple

logger = logging.getLogger(__name__)


# ── Warning window ─────────────────────────────────────────────────────────────

def display_warning_window(cameras_without_objects: List[int]) -> None:
    import tkinter as tk
    root = tk.Tk()
    root.title("VisionAI – Policy Warning")
    root.configure(bg="#FFFFFF")
    root.resizable(False, False)
    root.overrideredirect(True)
    WIN_W, WIN_H = 480, 260
    root.withdraw()
    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    x = int((screen_width / 2) - (WIN_W / 2))
    y = int((screen_height / 2) - (WIN_H / 2))
    root.geometry(f"{WIN_W}x{WIN_H}+{x}+{y}")
    root.deiconify()
    root.attributes("-topmost", True)

    def close_window(event=None):
        root.destroy()

    root.bind("<Escape>", close_window)
    root.bind("<Key>", close_window)

    # UI
    top_bar = tk.Frame(root, bg="#D32F2F", height=5)
    top_bar.pack(fill="x", side="top")

    content = tk.Frame(root, bg="#FFFFFF", padx=36, pady=24)
    content.pack(fill="both", expand=True)

    tk.Label(content, text="🥺", font=("Segoe UI", 28), fg="#D32F2F", bg="#FFFFFF").pack(pady=(0, 8))
    tk.Label(
        content,
        text="No Active Objects Detected",
        font=("Segoe UI", 13, "bold"),
        fg="#1A1A1A",
        bg="#FFFFFF",
    ).pack()
    tk.Label(
        content,
        text="Please enable at least one object type to begin detection.\n"
             "Configure the ZonePolicy table and restart the system.",
        font=("Segoe UI", 9),
        fg="#666666",
        bg="#FFFFFF",
        justify="center",
        wraplength=400,
    ).pack(pady=(6, 0))

    tk.Frame(content, bg="#E0E0E0", height=1).pack(fill="x", pady=(18, 14))

    # ── 3D Button ──────────────────────────────────────────────────────
    btn = tk.Button(
        content,
        text="Close",
        command=close_window,
        font=("Segoe UI", 9, "bold"),
        bg="#D32F2F",
        fg="white",
        activebackground="#B71C1C",
        activeforeground="white",
        relief="raised",        # gives the 3D raised look
        bd=3,                   # border depth — thicker = more 3D
        padx=20,
        pady=7,
        cursor="hand2",
        overrelief="sunken",    # presses in on hover
    )
    btn.pack()

    # Simulate press-down effect on click
    def on_press(event):
        btn.config(relief="sunken", bg="#B71C1C")

    def on_release(event):
        btn.config(relief="raised", bg="#D32F2F")
        close_window()

    btn.bind("<ButtonPress-1>", on_press)
    btn.bind("<ButtonRelease-1>", on_release)

    root.mainloop()

    # Close button
    def on_close():
        logger.info("[PolicyValidator] Warning window closed.")
        root.destroy()

    close_btn = tk.Button(
        content,
        text="Close",
        command=on_close,
        font=("Segoe UI", 9, "bold"),
        fg="#FFFFFF",
        bg="#D32F2F",
        activebackground="#B71C1C",
        activeforeground="#FFFFFF",
        relief="flat",
        cursor="hand2",
        padx=28,
        pady=7,
        bd=0,
    )
    close_btn.pack()

    # ── Bottom red accent bar ──────────────────────────────────────────
    bottom_bar = tk.Frame(root, bg="#D32F2F", height=5)
    bottom_bar.pack(fill="x", side="bottom")

    # Close on Escape or any key
    root.bind("<Escape>", lambda e: on_close())
    root.bind("<Key>",    lambda e: on_close())

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()


# ── Validation logic ───────────────────────────────────────────────────────────

def check_enabled_objects(
    db_manager,
    cam_ids: List[int],
) -> Tuple[bool, List[int]]:
    """
    For each camera call ``get_zone_policy_for_camera`` (existing DB method).
    Returns (any_enabled, cameras_without_objects).

    Shows warning only when NO camera has any flag enabled.
    """
    cameras_without_objects: List[int] = []

    logger.info(
        "[PolicyValidator] Checking enabled objects for %d camera(s)", len(cam_ids)
    )

    for cam_id in cam_ids:
        policy = db_manager.get_zone_policy_for_camera(cam_id)

        if policy["any_enabled"]:
            logger.info(
                "[PolicyValidator] Camera %d – OK  "
                "(event=%s  alarm=%s  count=%s)",
                cam_id, policy["event"], policy["alarm"], policy["count"],
            )
        else:
            logger.warning(
                "[PolicyValidator] Camera %d – ALL object types have "
                "Event=0, Alarm=0, Count=0.",
                cam_id,
            )
            cameras_without_objects.append(cam_id)

    # Pass as long as at least ONE camera has any flag enabled
    any_enabled = len(cameras_without_objects) < len(cam_ids)
    return any_enabled, cameras_without_objects


# ── Public class ───────────────────────────────────────────────────────────────

class PolicyValidator:
    """
    Validates that at least one camera has a ZonePolicy row with
    Event=1, Alarm=1, or Count=1 across any object type.

    Shows a warning popup only when ALL cameras have every flag = 0.
    Uses only existing DatabaseManager methods — no schema changes required.
    """

    def __init__(self, db_manager):
        self._db = db_manager
        logger.info("[PolicyValidator] Initialized.")

    def validate(self, cam_ids: List[int]) -> bool:
        """
        Returns True if at least one camera has an enabled object.
        Returns False and shows warning popup if ALL cameras have all flags = 0.
        """
        logger.info(
            "[PolicyValidator] Starting validation for %d camera(s).", len(cam_ids)
        )

        any_enabled, cameras_without_objects = check_enabled_objects(
            self._db, cam_ids
        )

        if not any_enabled:
            logger.critical(
                "[PolicyValidator] FAILED – NO camera has any enabled object."
            )
            display_warning_window(cameras_without_objects)
            return False

        if cameras_without_objects:
            logger.warning(
                "[PolicyValidator] %d camera(s) have all flags = 0, "
                "but detection will continue for enabled cameras: %s",
                len(cameras_without_objects),
                [c for c in cam_ids if c not in cameras_without_objects],
            )

        logger.info(
            "[PolicyValidator] PASSED – at least one camera has enabled objects."
        )
        return True