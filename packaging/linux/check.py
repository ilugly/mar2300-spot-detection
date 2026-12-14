"""Exercise the installed desktop application under X11."""

import json
from pathlib import Path
import sys
import tempfile
import time
import tkinter as tk
from unittest.mock import patch

from PIL import ImageGrab

from mar_spots.drx import DrxFile
from mar_spots.gui import App, EXAMPLE_FRAME
from mar_spots.gui_tools import run_command


def wait_ready():
    deadline = time.monotonic() + 120
    while app.busy:
        if time.monotonic() > deadline:
            raise TimeoutError(app.status.get())
        root.update()
        time.sleep(0.02)
    root.update()


root = tk.Tk(className="MAR2300")
app = App(root, None)
with patch("tkinter.messagebox.showerror") as errors, tempfile.TemporaryDirectory() as folder:
    app.example_button.invoke()
    wait_ready()
    assert app.preview is not None, errors.call_args
    app.detect_button.invoke()
    wait_ready()
    assert app.drx is not None, errors.call_args
    assert len(app.drx.reflections) == 13
    app.table.selection_set("0")
    root.update()
    if len(sys.argv) > 1:
        x, y = root.winfo_rootx(), root.winfo_rooty()
        ImageGrab.grab((x, y, x + root.winfo_width(), y + root.winfo_height())).save(sys.argv[1])
    path = Path(folder) / "example.drx"
    with patch("tkinter.filedialog.asksaveasfilename", return_value=str(path)):
        app.save_button.invoke()
    assert len(DrxFile.read(path).reflections) == 13
    report = json.loads(run_command(["inspect-drx", str(EXAMPLE_FRAME.parent), str(path), "--verify-pixels"]))
    assert report["intensity_mismatches"] == []
    errors.assert_not_called()
root.destroy()
print("MAR2300 GUI and DRX export OK")
