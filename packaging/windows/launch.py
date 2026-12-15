"""Windowed shortcuts have no console. Show diagnostics and keep a copy."""

from contextlib import redirect_stderr, redirect_stdout
import ctypes
from io import StringIO
import os
from pathlib import Path
import sys
import traceback


def main():
    log = Path(os.environ["LOCALAPPDATA"]) / "MAR2300" / "startup.txt"
    output = StringIO()
    with redirect_stderr(output), redirect_stdout(output):
        try:
            from mar_spots.gui import main as gui
            gui()
            return 0
        except SystemExit as exc:
            print(exc)
        except Exception:
            traceback.print_exc()
    report = output.getvalue()
    try:
        log.parent.mkdir(exist_ok=True)
        log.write_text(report, encoding="utf-8")
        report += f"\nОтчёт сохранён в {log}"
    except OSError:
        pass
    ctypes.windll.user32.MessageBoxW(None, report, "MAR2300", 0x10)
    return 1


if __name__ == "__main__":
    sys.exit(main())
