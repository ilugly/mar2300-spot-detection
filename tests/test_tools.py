"""Regression tests for the desktop workflows and their shared commands."""

from concurrent.futures import CancelledError
from importlib.util import find_spec
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from mar_spots.cli import build_parser, execute
from mar_spots.dataset import load_manifest
from mar_spots.drx import DrxFile

try:
    import tkinter as tk
    from mar_spots.gui import App, DEFAULT_MODEL, EXAMPLE_FRAME
    from mar_spots.gui_tools import OFFSET, OPERATIONS, POINTS, field_arguments, run_command
except ModuleNotFoundError as exc:
    if exc.name not in ("tkinter", "_tkinter"):
        raise
    tk = None


@unittest.skipIf(tk is None, "Tk is optional")
class CommandTest(unittest.TestCase):
    def test_numeric_fields(self):
        self.assertEqual(field_arguments(OFFSET, "0 −1,5", None), ["--offset-mm", "0.0", "-1.5"])
        self.assertEqual(field_arguments(POINTS, "1 5\n\n7 3", None), ["--point", "1", "5", "--point", "7", "3"])
        for field, text in ((OFFSET, "nan 0"), (POINTS, "1 0"), (POINTS, "2.5 2")):
            with self.assertRaises(ValueError):
                field_arguments(field, text, None)

    def test_import_through_symlink_and_cancel_before_write(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            series = root / "data" / "test"
            series.mkdir(parents=True)
            out = root / "deep" / "output"
            out.mkdir(parents=True)
            link = root / "link"
            try:
                link.symlink_to(out, target_is_directory=True)
            except OSError:
                self.skipTest("Directory symlinks unavailable")
            image = series / "example.mar2300"
            copyfile(EXAMPLE_FRAME, image)
            run_command(["export-drx", str(image), str(series / "ref.DRX"), "--point", "32", "33"])
            manifest = link / "frames.jsonl"
            args = build_parser().parse_args(["import-drx", str(series.parent), str(manifest), "--train", "test"])

            def cancel_on_write(label, done, total):
                if done == total:
                    raise CancelledError

            with self.assertRaises(CancelledError):
                execute(args, cancel_on_write)
            self.assertFalse(manifest.exists())
            execute(args)
            frame, = load_manifest(manifest)
            self.assertEqual(frame.image, image)
            self.assertEqual(json.loads(run_command(["validate", str(manifest)]))["points"], 1)


@unittest.skipIf(tk is None, "Tk is optional")
class ToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.root = tk.Tk()
        except tk.TclError as exc:
            raise unittest.SkipTest(f"Tk display unavailable: {exc}")
        cls.addClassCleanup(cls.root.destroy)
        cls.app = App(cls.root, None)
        cls.tools = cls.app.tools
        cls.notebook = cls.app.pages
        cls.notebook.select(1)
        cls.root.geometry("950x690")
        cls.root.update()

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.tools.last_manifest = self.tools.last_model = ""
        self.tools.command = None
        self.tools.drafts.clear()

    def select(self, command):
        self.tools.operation.set(next(name for name, op in OPERATIONS.items() if op[0] == command))
        self.tools.operation.event_generate("<<ComboboxSelected>>")
        self.root.update()
        self.assertEqual(self.tools.command, command)

    def fill(self, index, text):
        _, value, widget = self.tools.fields[index]
        if isinstance(widget, tk.Text):
            widget.delete("1.0", "end")
            widget.insert("1.0", str(text))
        else:
            value.set(str(text))

    def wait(self):
        deadline = time.monotonic() + 60
        while self.app.busy:
            self.assertLess(time.monotonic(), deadline)
            self.root.update()
            time.sleep(0.01)
        self.root.update()

    def submit(self):
        self.tools.run_button.invoke()
        self.wait()
        self.assertTrue(self.tools.report, self.tools.message)
        self.assertFalse(self.tools.save.instate(["disabled"]))
        return json.loads(self.tools.report)

    def test_all_forms_fit_and_keep_input(self):
        for command, _, _ in OPERATIONS.values():
            self.select(command)
            self.assertTrue(self.tools.run_button.winfo_ismapped(), command)
            last = self.tools.fields[-1][2]
            self.tools.reveal(last)
            self.root.update()
            bottom = last.winfo_rooty() + last.winfo_height()
            self.assertLessEqual(bottom, self.tools.canvas.winfo_rooty() + self.tools.canvas.winfo_height())
        self.select("evaluate")
        self.fill(5, "0,75")
        self.select("inspect")
        self.select("evaluate")
        self.assertEqual(self.tools.fields[5][1].get(), "0,75")

    def test_frame_to_drx_and_calibration(self):
        self.notebook.select(0)
        self.app.example_button.invoke()
        self.wait()
        self.notebook.select(1)
        self.select("inspect")
        self.assertEqual(self.submit()["width"], 512)
        self.tools.toggle.invoke()
        self.assertEqual(json.loads(self.tools.output.get("1.0", "end"))["height"], 512)
        self.select("export-drx")
        drx = self.folder / "result.drx"
        self.fill(1, drx)
        self.fill(2, "101 201\n222 333")
        self.fill(4, "0 -1,5")
        report = self.submit()
        self.assertEqual(report["points"][0]["xy"], [100, 311])
        self.assertEqual(len(DrxFile.read(drx).reflections), 2)
        original = drx.read_bytes()
        self.tools.run_button.invoke()
        self.assertTrue(self.tools.save.instate(["disabled"]))
        self.assertEqual(drx.read_bytes(), original)
        self.select("calibrate-offset")
        self.fill(1, drx)
        self.fill(2, "101 201\n222 333")
        self.assertEqual(self.submit()["offset_mm"], [0, -1.5])
        calibration = self.folder / "calibration.json"
        with patch("tkinter.filedialog.asksaveasfilename", return_value=str(calibration)):
            self.tools.save.invoke()
        self.select("inspect-drx")
        self.fill(1, drx)
        self.fill(2, calibration)
        self.assertEqual(self.submit()["intensity_mismatches"], [])
        self.fill(3, "0 0")
        self.tools.run_button.invoke()
        self.assertFalse(self.tools.report)

    @unittest.skipUnless(find_spec("torch"), "PyTorch is optional")
    def test_selected_pixel_and_invalidated_report(self):
        self.notebook.select(0)
        self.app.example_button.invoke()
        self.wait()
        self.app.detect_button.invoke()
        self.wait()
        self.app.table.selection_set("0")
        self.root.update()
        self.notebook.select(1)
        self.select("inspect")
        text = self.tools.fields[1][2]
        self.tools.copy_pixels(text)
        pixel, = self.submit()["pixels"]
        candidate = self.app.visible_points()[0]
        self.assertEqual(pixel["xy"], [candidate["x"], candidate["y"]])
        self.assertEqual(pixel["mvview"], [candidate["x"] + 1, 512 - candidate["y"]])
        self.assertEqual(pixel["intensity"], self.app.drx.reflections[0].intensity)
        self.notebook.select(0)
        self.notebook.select(1)
        self.root.update()
        self.assertTrue(self.tools.report)
        self.fill(1, "512 0")
        self.root.update()
        self.assertFalse(self.tools.report)
        self.tools.run_button.invoke()
        self.wait()
        self.assertIn("границы", self.tools.message)
        self.assertTrue(self.tools.save.instate(["disabled"]))

    @unittest.skipUnless(find_spec("torch"), "PyTorch is optional")
    def test_import_train_cancel_and_evaluate(self):
        for series in ("one", "two"):
            directory = self.folder / series
            directory.mkdir()
            image = directory / "frame.mar2300"
            copyfile(EXAMPLE_FRAME, image)
            run_command(["export-drx", str(image), str(directory / "ref.drx"), "--point", "123", "125"])
        manifest = self.folder / "dataset.jsonl"
        self.select("import-drx")
        self.fill(0, self.folder)
        self.fill(1, manifest)
        self.fill(2, "one")
        self.fill(3, "two")
        self.fill(5, "one; 0; 1,5")
        self.submit()
        self.select("validate")
        self.assertEqual(self.submit()["frames_per_split"], {"train": 1, "validation": 1})
        self.select("train")
        weights = self.folder / "weights.pt"
        self.fill(1, weights)
        self.fill(3, DEFAULT_MODEL)
        self.fill(4, 1)
        self.tools.run_button.invoke()
        self.app.cancel_button.invoke()
        self.wait()
        self.assertFalse(weights.exists())
        self.assertIn("отменена", self.tools.message)
        self.assertEqual(self.submit()["epochs"], 1)
        self.select("evaluate")
        self.assertEqual(self.tools.arguments().checkpoint, weights)
        self.fill(8, 1)
        result = self.submit()
        self.assertEqual(len(result["frame_results"]), 1)
        self.assertIn("Без полной разметки", self.tools.message)
