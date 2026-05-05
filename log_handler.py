
"""
*********************************************************************************
* SYSTEM  : VisionAI-Product( REG-Eye LPR )
* -==============================================================================
* Name    :log_handler.py
*
*Change History
* 19-01-2026 Subrat Kumar Nayak	created to This file manages multiple camera-specific SORT tracking instances
and routes detections per camera to maintain consistent object tracking across all video streams..
*
***********************************************************************************
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional
from html import escape

LOG_FOLDER_NAME = "Log Message"


# ── ANSI color codes ───────────────────────────────────────────────────────

class Colors:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    RED     = "\033[31m"
    GREEN   = "\033[32m"
    YELLOW  = "\033[33m"
    BLUE    = "\033[34m"
    CYAN    = "\033[36m"
    WHITE   = "\033[37m"
    BG_RED  = "\033[41m"


# ── HTML level styles ──────────────────────────────────────────────────────

HTML_STYLES = {
    "DEBUG":    '<span style="color:#00BFFF;font-weight:bold;">◆ DEBUG</span>',
    "INFO":     '<span style="color:#00DD00;font-weight:bold;">● INFO</span>',
    "WARNING":  '<span style="color:#FFD700;font-weight:bold;">▲ WARNING</span>',
    "ERROR":    '<span style="color:#FF3333;font-weight:bold;">✕ ERROR</span>',
    "CRITICAL": '<span style="background:#FF0000;color:#FFF;font-weight:bold;padding:2px 4px;">⚠ CRITICAL</span>',
}


# ── Console formatter ──────────────────────────────────────────────────────

class _ConsoleFormatter(logging.Formatter):
    LEVEL_COLORS = {
        "DEBUG":    Colors.CYAN,
        "INFO":     Colors.GREEN,
        "WARNING":  Colors.YELLOW + Colors.BOLD,
        "ERROR":    Colors.RED    + Colors.BOLD,
        "CRITICAL": Colors.BG_RED + Colors.WHITE + Colors.BOLD,
    }
    LEVEL_SYMBOLS = {
        "DEBUG": "◆", "INFO": "●", "WARNING": "▲", "ERROR": "✕", "CRITICAL": "⚠",
    }

    def format(self, record: logging.LogRecord) -> str:
        level_name = record.levelname
        color      = self.LEVEL_COLORS.get(level_name, Colors.RESET)
        symbol     = self.LEVEL_SYMBOLS.get(level_name, "•")

        colored_level = f"{color}{symbol} {level_name:<8}{Colors.RESET}"
        colored_name  = f"{Colors.BOLD}{Colors.BLUE}{record.name}{Colors.RESET}"

        # ← getMessage() performs %-substitution of record.args into record.msg
        message       = record.getMessage()
        colored_msg   = f"{color}{message}{Colors.RESET}"

        asctime = self.formatTime(record, "%Y-%m-%d %H:%M:%S")
        text    = f"{asctime} │ {colored_level} │ {colored_name}\n              └─ {colored_msg}"
        return text.encode("ascii", errors="replace").decode("ascii")


# ── HTML formatter ─────────────────────────────────────────────────────────

class _HTMLFormatter(logging.Formatter):
    """
    Formats log records as HTML table rows.

    FIX: record.getMessage() is used instead of record.msg.
         record.msg holds the raw format string (e.g. "fetch %d cameras").
         record.getMessage() substitutes args and returns the final string
         (e.g. "fetch 5 cameras").  Without this, every log line in the
         HTML file shows the literal %d / %s placeholders.
    """

    def __init__(self, datefmt: str = None):
        super().__init__(datefmt=datefmt)
        self._log_lines: list = []

    def format(self, record: logging.LogRecord) -> str:
        level_name = record.levelname
        html_level = HTML_STYLES.get(level_name, f"<span>{level_name}</span>")

        asctime = self.formatTime(record, "%Y-%m-%d %H:%M:%S")
        module  = escape(record.name)

        # ← KEY FIX: getMessage() does the %-substitution
        message = escape(record.getMessage())

        return (
            f'<tr style="border-bottom:1px solid #ddd;">'
            f'<td style="padding:8px;font-family:monospace;color:#666;width:180px;">{asctime}</td>'
            f'<td style="padding:8px;font-weight:bold;width:110px;">{html_level}</td>'
            f'<td style="padding:8px;color:#0066cc;font-weight:bold;">{module}</td>'
            f'<td style="padding:8px;color:#333;">{message}</td>'
            f'</tr>'
        )

    # ── HTML page template ─────────────────────────────────────────────

    def get_html_header(self) -> str:
        return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>System Logs</title>
    <style>
        * { margin:0; padding:0; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg,#1e3c72 0%,#2a5298 100%);
            color: #333; padding: 20px; min-height: 100vh;
        }
        .container {
            max-width: 1200px; margin: 0 auto; background: white;
            border-radius: 8px; box-shadow: 0 4px 20px rgba(0,0,0,.2); overflow: hidden;
        }
        .header {
            background: linear-gradient(135deg,#667eea 0%,#764ba2 100%);
            color: white; padding: 30px; text-align: center;
        }
        .header h1 { font-size: 28px; margin-bottom: 8px; }
        .header p  { font-size: 14px; opacity: .9; }
        .stats {
            display: flex; justify-content: space-around;
            padding: 20px; background: #f5f5f5; border-bottom: 2px solid #e0e0e0;
        }
        .stat { text-align: center; }
        .stat-value { font-size: 24px; font-weight: bold; color: #667eea; }
        .stat-label { font-size: 12px; color: #999; margin-top: 4px; }
        table { width: 100%; border-collapse: collapse; }
        th {
            background: #f5f5f5; padding: 12px 8px; text-align: left;
            font-weight: bold; border-bottom: 2px solid #ddd; color: #333;
        }
        tr:hover { background-color: #f9f9f9; }
        .footer { padding: 20px; background: #f5f5f5; text-align: center; color: #999; font-size: 12px; }
    </style>
</head>
<body>
<div class="container">
    <div class="header">
        <h1>📊 System Logs</h1>
        <p>Centralized Logging System — ZONE Detection</p>
    </div>
    <div class="stats">
        <div class="stat"><div class="stat-value" id="total-logs">0</div><div class="stat-label">Total Logs</div></div>
        <div class="stat"><div class="stat-value" id="error-count" style="color:#FF3333;">0</div><div class="stat-label">Errors</div></div>
        <div class="stat"><div class="stat-value" id="warning-count" style="color:#FFD700;">0</div><div class="stat-label">Warnings</div></div>
    </div>
    <table>
        <thead><tr><th>Timestamp</th><th>Level</th><th>Module</th><th>Message</th></tr></thead>
        <tbody>
"""

    def get_html_footer(self) -> str:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"""        </tbody>
    </table>
    <div class="footer">
        <p>Generated on {ts}</p>
        <p>© ZONE Detection System</p>
    </div>
</div>
<script>
    const rows = document.querySelectorAll('tbody tr');
    document.getElementById('total-logs').textContent = rows.length;
    let errors = 0, warnings = 0;
    rows.forEach(row => {{
        const t = row.cells[1].textContent;
        if (t.includes('ERROR') || t.includes('CRITICAL')) errors++;
        if (t.includes('WARNING')) warnings++;
    }});
    document.getElementById('error-count').textContent   = errors;
    document.getElementById('warning-count').textContent = warnings;
</script>
</body>
</html>"""


# ── Custom rotating handler that also writes HTML ─────────────────────────

class _HTMLRotatingFileHandler(logging.handlers.RotatingFileHandler):
    def __init__(self, filename: str, html_formatter: _HTMLFormatter, **kwargs):
        self._html_formatter = html_formatter
        self._html_filename  = filename.replace(".log", ".html")
        self._log_lines: list = []
        super().__init__(filename, **kwargs)

    def emit(self, record: logging.LogRecord) -> None:
        try:
            super().emit(record)                              # plain .log
            html_row = self._html_formatter.format(record)   # styled HTML row
            self._log_lines.append(html_row)
            self._write_html()
        except Exception:
            self.handleError(record)

    def _write_html(self) -> None:
        try:
            with open(self._html_filename, "w", encoding="utf-8") as f:
                f.write(self._html_formatter.get_html_header())
                for line in self._log_lines:
                    f.write(line + "\n")
                f.write(self._html_formatter.get_html_footer())
        except Exception:
            pass

    def doRollover(self) -> None:
        super().doRollover()
        self._html_filename = self.baseFilename.replace(".log", ".html")
        self._log_lines.clear()


# ── Public API ─────────────────────────────────────────────────────────────

class LogHandler:
    """
    Call LogHandler.setup() exactly once at the top of main.py.
    All modules that use logging.getLogger(__name__) write to the same files.
    """

    _installed: bool           = False
    _log_file:  Optional[Path] = None

    @classmethod
    def setup(
        cls,
        log_drive:    str  = "D",
        max_bytes:    int  = 10_485_760,
        backup_count: int  = 5,
        use_colors:   bool = True,
    ) -> None:
        if cls._installed:
            return

        log_dir  = cls._resolve_log_dir(log_drive)
        log_file = log_dir / f"Logs_{datetime.now().strftime('%Y-%m-%d')}.log"
        cls._log_file = log_file

        html_fmt    = _HTMLFormatter(datefmt="%Y-%m-%d %H:%M:%S")
        console_fmt = _ConsoleFormatter(datefmt="%Y-%m-%d %H:%M:%S")

        # File handler — DEBUG and above
        fh = _HTMLRotatingFileHandler(
            filename       = str(log_file),
            html_formatter = html_fmt,
            mode           = "a",
            maxBytes       = max_bytes,
            backupCount    = backup_count,
            encoding       = "utf-8",
            errors         = "replace",
        )
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s"))

        # Console handler — INFO and above
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        ch.setFormatter(console_fmt)

        root = logging.getLogger()
        root.setLevel(logging.DEBUG)
        root.handlers.clear()
        root.addHandler(fh)
        root.addHandler(ch)

        cls._installed = True

        html_path = str(log_file).replace(".log", ".html")
        print(f"\n{Colors.GREEN}{Colors.BOLD}✓ Logging initialised{Colors.RESET}")
        print(f"  📄 Plain text : {log_file}")
        print(f"  🌐 HTML styled: {html_path}")
        print(f"  💡 Open the HTML file in a browser for colours & formatting\n")

    @classmethod
    def _resolve_log_dir(cls, log_drive: str) -> Path:
        primary = Path(f"{log_drive}:\\") / LOG_FOLDER_NAME
        try:
            primary.mkdir(parents=True, exist_ok=True)
            return primary
        except OSError:
            fallback = Path.cwd() / LOG_FOLDER_NAME
            fallback.mkdir(parents=True, exist_ok=True)
            print(
                f"{Colors.YELLOW}{Colors.BOLD}[LogHandler] WARNING:{Colors.RESET} "
                f"Cannot create '{primary}'. Falling back to '{fallback}'."
            )
            return fallback

    @classmethod
    def get_log_file(cls) -> Optional[Path]:
        return cls._log_file


# ── Exception helper ───────────────────────────────────────────────────────

def log_exception(context: str) -> None:
    """
    Write a structured ERROR entry with full traceback.
    Call from inside an except block.

        try:
            risky_call()
        except Exception:
            log_exception("Brief description of what failed")
    """
    logger = logging.getLogger("exceptions")
    lines  = traceback.format_exc().splitlines()
    safe   = [ln.encode("ascii", errors="replace").decode("ascii") for ln in lines]

    logger.error("╔" + "=" * 78)
    logger.error("║ EXCEPTION CAUGHT: %s", context)
    logger.error("╠" + "=" * 78)
    for line in safe:
        if line.strip():
            logger.error("║ %s", line)
    logger.error("╚" + "=" * 78)