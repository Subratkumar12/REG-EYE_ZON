"""
modules/utils/license_manager.py

Validates the license at startup and once every 24 hours.
Exits the process immediately if validation fails.
"""

import ctypes
import logging
import os
import sys
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_DLL_NAME    = "visionai.dll"
_MODULE_ID   = 4
_CUSTOMER_ID = 12345
_LICENSE_KEY = "E15DA4CD-0B13C2D0-A1F46083-6C55C265-E933EDF9-D7B68962-96054E3B-544CDE71"


class LicenseManager:

    def __init__(self):
        dll_path = Path(os.getcwd()) / _DLL_NAME

        if not dll_path.is_file():
            print(f"[License] {_DLL_NAME} not found.")
            sys.exit(1)

        self._lib = ctypes.CDLL(str(dll_path))

        self._lib.initialize.argtypes      = [ctypes.c_int, ctypes.c_int]
        self._lib.validateLicense.argtypes = [ctypes.c_char_p]
        self._lib.getLicenseData.argtypes  = None
        self._lib.getError.argtypes        = None

        self._lib.initialize.restype       = ctypes.c_int
        self._lib.validateLicense.restype  = ctypes.c_int
        self._lib.getLicenseData.restype   = ctypes.c_char_p
        self._lib.getError.restype         = ctypes.c_char_p

    def validate(self) -> bool:
        self._lib.initialize(_MODULE_ID, _CUSTOMER_ID)
        ret = self._lib.validateLicense(_LICENSE_KEY.encode("utf-8"))

        if ret == 1:
            info = self._lib.getLicenseData()
            logger.info("[License] Valid — %s", info)
            return True
        else:
            err = self._lib.getError()
            logger.error("[License] Invalid — %s", err)
            print(f"[License] Invalid. Error: {err.decode() if err else 'unknown'}")
            return False

    def validate_or_exit(self):
        if not self.validate():
            sys.exit(1)

    def start_daily_check(self):
        def _loop():
            while True:
                time.sleep(24 * 60 * 60)
                if not self.validate():
                    logger.critical("[License] Daily check failed — exiting.")
                    os._exit(1)

        t = threading.Thread(target=_loop, name="license-daily", daemon=True)
        t.start()
