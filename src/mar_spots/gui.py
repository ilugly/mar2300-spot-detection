"""Desktop workflow for inspecting MAR2300 frames and exporting detections."""

import argparse
from collections.abc import Callable
from concurrent.futures import CancelledError
from importlib.resources import files
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from . import DEVICES
from .cli import detector_offset, scan_reflections, series_frames
from .gui_tools import Tools
from .image import DEFAULT_CENTER_RADIUS_PX, read_mar2300

BACKGROUND = "#11161f"
SURFACE = "#1b2330"
INPUT = "#141c28"
INK = "#edf2fa"
MUTED = "#aabacf"
DISABLED = "#8292a8"
BORDER = "#38465b"
CONTROL = "#273448"
HOVER = "#32435b"
HIGHLIGHT = "#304d73"
FOCUS = "#8cb3ff"
ACCENT = "#2759b8"
VIEW = "#0b1018"
MARK = "#4ce0ed"
SELECTED = "#ffd26b"

RANKINGS = {"Модель + контраст": "contrast", "Только модель": "cnn"}
DEFAULT_MODEL = Path(__file__).with_name("spotcnn.pt")
EXAMPLE_FRAME = Path(__file__).with_name("example.mar2300")


def configure_styles(root):
    style = ttk.Style(root)
    style.theme_use("clam")
    root.configure(background=BACKGROUND)
    style.configure(".", font=("TkDefaultFont", -14), background=SURFACE, foreground=INK,
                    bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, troughcolor=INPUT,
                    selectbackground=HIGHLIGHT, selectforeground=INK, focuscolor=FOCUS, arrowcolor=INK)
    style.map(".", background=[("disabled", SURFACE), ("active", HOVER)],
              foreground=[("disabled", DISABLED)],
              selectbackground=[("!focus", HIGHLIGHT)], selectforeground=[("!focus", INK)])

    style.configure("App.TFrame", background=BACKGROUND)
    style.configure("Card.TFrame", background=SURFACE, borderwidth=1, relief="solid")
    style.configure("Hero.TLabel", background=BACKGROUND, font=("TkDefaultFont", -29, "bold"))
    style.configure("Subtitle.TLabel", background=BACKGROUND, foreground=MUTED)
    style.configure("Title.TLabel", font=("TkDefaultFont", -18, "bold"))
    style.configure("Field.TLabel", font=("TkDefaultFont", -13, "bold"))
    style.configure("Muted.TLabel", foreground=MUTED, font=("TkDefaultFont", -13))
    style.configure("Status.TLabel", background=BACKGROUND, foreground=MUTED)
    style.configure("Error.TLabel", background=BACKGROUND, foreground="#ff9aab")

    style.configure("TNotebook", background=BACKGROUND, borderwidth=0)
    style.configure("TNotebook.Tab", padding=(18, 9), background=BACKGROUND, foreground=MUTED)
    style.map("TNotebook.Tab", padding=[], lightcolor=[],
              background=[("selected", SURFACE), ("active", HOVER)],
              foreground=[("selected", INK), ("active", INK)])

    style.configure("TButton", padding=(10, 6), background=CONTROL, relief="flat")
    style.map("TButton", background=[("disabled", SURFACE), ("pressed", HIGHLIGHT), ("active", HOVER)],
              bordercolor=[("focus", FOCUS)], lightcolor=[], darkcolor=[])
    style.configure("Primary.TButton", background=ACCENT, bordercolor=ACCENT,
                    font=("TkDefaultFont", -14, "bold"))
    style.map("Primary.TButton", background=[("disabled", CONTROL), ("pressed", "#204b9d"), ("active", "#3067c8")])

    for name in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(name, padding=5, fieldbackground=INPUT, background=CONTROL,
                        insertcolor=INK, arrowsize=13)
        style.map(name, background=[("disabled", SURFACE), ("active", HOVER)],
                  fieldbackground=[("disabled", SURFACE)], foreground=[("disabled", DISABLED)],
                  bordercolor=[("focus", FOCUS)], lightcolor=[("focus", FOCUS)],
                  arrowcolor=[("disabled", DISABLED)])
    style.configure("TCheckbutton", indicatorbackground=INPUT, indicatorforeground=INK)
    style.map("TCheckbutton", background=[("active", SURFACE)],
              indicatorbackground=[("disabled", SURFACE), ("selected", ACCENT)],
              indicatorforeground=[("disabled", DISABLED)])

    style.configure("Treeview", rowheight=25, borderwidth=0, background=INPUT,
                    fieldbackground=INPUT, stripedbackground=INPUT)
    style.configure("Treeview.Heading", background=CONTROL, relief="flat", font=("TkDefaultFont", -13, "bold"))
    style.configure("Treeview.Separator", background=BORDER)
    style.map("Treeview", background=[("selected", HIGHLIGHT)], foreground=[("selected", INK)],
              bordercolor=[("focus", FOCUS)])
    style.configure("TScrollbar", background=CONTROL)
    style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=INPUT, borderwidth=0)

    # Tk also uses classic widgets for text fields and popup lists.
    for name in ("Text", "Listbox", "Menu"):
        root.option_add(f"*{name}.background", INPUT)
        root.option_add(f"*{name}.foreground", INK)
        root.option_add(f"*{name}.selectBackground", HIGHLIGHT)
        root.option_add(f"*{name}.selectForeground", INK)
        root.option_add(f"*{name}.highlightBackground", BORDER)
        root.option_add(f"*{name}.highlightColor", FOCUS)
    root.option_add("*Text.insertBackground", INK)
    root.option_add("*Menu.activeBackground", HIGHLIGHT)
    root.option_add("*Menu.activeForeground", INK)
    root.option_add("*Menu.disabledForeground", DISABLED)

    if root.tk.call("tk", "windowingsystem") == "x11":
        # Tk 8.6 gives its file dialog canvas and filenames fixed colors.
        root.tk.eval("""
            if {![llength [info commands ::tk::IconList]]} {auto_load ::tk::IconList}
            if {[info object isa class ::tk::IconList] && ![info object isa class ::marSpotsFileColors]} {
                oo::class create ::marSpotsFileColors {
                    method Create {} {
                        next
                        my variable canvas fill
                        $canvas configure -background [ttk::style lookup Treeview -background]
                        set fill [ttk::style lookup Treeview -foreground]
                    }
                }
                oo::define ::tk::IconList mixin ::marSpotsFileColors
            }
        """)


def image_preview(path):
    counts = read_mar2300(path).counts
    values = np.log1p(counts.astype(np.float32))
    sample = values[::4, ::4]
    sample = sample[sample > 0]
    if sample.size:
        low, high = np.percentile(sample, (2, 99.8))
        values = (values - low) / max(high - low, 1.0)
    gray = (np.clip(values, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(gray)


def open_folder(path):
    if sys.platform == "win32":
        from os import startfile
        startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])


class App:
    def __init__(self, root, checkpoint):
        self.root = root
        root.title("MAR2300 — Поиск пятен")
        root.minsize(950, 690)
        width = min(1240, root.winfo_screenwidth() - 60)
        height = min(820, root.winfo_screenheight() - 85)
        x = max(0, (root.winfo_screenwidth() - width) // 2)
        root.geometry(f"{width}x{height}+{x}+36")
        root.protocol("WM_DELETE_WINDOW", self.close)
        configure_styles(root)

        self.source = None
        self.series = []
        self.frames = []
        self.candidates = {}
        self.drx = None
        self.saved_to = None
        self.preview = None
        self.photo = None
        self.markers = {}
        self.show_markers = True
        self.selection = None
        self.busy = False
        self.cancel_event = None
        self.controls = []

        self.frame_name = tk.StringVar()
        self.frame_info = tk.StringVar(value="Выберите кадр или папку серии")
        self.result_info = tk.StringVar(value="Кандидаты появятся после поиска")
        self.source_name = tk.StringVar(value="Источник не выбран")
        self.model_name = tk.StringVar(value=str(checkpoint) if checkpoint else "")
        self.limit = tk.StringVar(value="25")
        self.min_score = tk.StringVar(value="0.9")
        self.center_radius = tk.StringVar(value=str(DEFAULT_CENTER_RADIUS_PX))
        self.ranking = tk.StringVar(value=next(iter(RANKINGS)))
        self.device = tk.StringVar(value="cpu")
        self.calibration = tk.StringVar()
        self.zoom = tk.BooleanVar()
        self.status = tk.StringVar(value="Выберите кадр .mar2300 или папку с одной серией.")

        app = ttk.Frame(root, style="App.TFrame", padding=(22, 15, 22, 12))
        app.pack(fill="both", expand=True)
        ttk.Label(app, text="MAR2300", style="Hero.TLabel").pack(anchor="w")
        ttk.Label(app, text="Поиск дифракционных пятен и выгрузка отражений",
                  style="Subtitle.TLabel").pack(anchor="w", pady=(2, 14))

        footer = ttk.Frame(app, style="App.TFrame")
        footer.pack(side="bottom", fill="x", pady=(7, 0))
        self.status_label = ttk.Label(footer, textvariable=self.status, style="Status.TLabel", wraplength=750)
        self.status_label.bind("<Configure>", lambda e: self.status_label.configure(wraplength=max(1, e.width - 6)))
        self.progress = ttk.Progressbar(footer, length=152)
        self.progress.pack(side="right")
        self.cancel_button = ttk.Button(footer, text="Отменить прогон", command=self.cancel_detection)
        self.cancel_button.pack(side="right", padx=(0, 8))
        self.status_label.pack(side="left", fill="x", expand=True)

        self.pages = pages = ttk.Notebook(app)
        pages.pack(fill="both", expand=True)
        pages.enable_traversal()
        detect_page = ttk.Frame(pages, padding=12, style="App.TFrame")
        tools_page = ttk.Frame(pages, padding=12, style="App.TFrame")
        pages.add(detect_page, text="Поиск пятен")
        pages.add(tools_page, text="Инструменты")
        self.build_detection(detect_page)
        self.tools = Tools(tools_page, self.task, self.set_status, self.controls, self.tool_defaults,
                           DEFAULT_MODEL, EXAMPLE_FRAME, self.tool_progress)
        pages.bind("<<NotebookTabChanged>>", lambda _: self.tools.refresh_defaults()
                   if pages.select() == str(tools_page) else None)
        for setting in (self.model_name, self.limit, self.min_score, self.center_radius,
                        self.ranking, self.device, self.calibration):
            setting.trace_add("write", self.settings_changed)

        def run_selected(_event):
            if pages.select() == str(detect_page):
                self.detect_button.invoke()
            else:
                self.tools.run_button.invoke()
            return "break"

        root.bind("<Control-Return>", run_selected)

    def tool_defaults(self):
        index = self.preview_choice.current()
        image = self.frames[index] if 0 <= index < len(self.frames) else None
        points = self.visible_points()
        if self.selection is not None:
            points = [points[self.selection]]
        return {
            "pixels": "\n".join(f'{p["x"]} {p["y"]}' for p in points),
            "image": str(image) if image else "",
            "directory": str(image.parent) if image else "",
            "reference": str(self.saved_to) if self.saved_to else "",
            "model": self.model_name.get(), "--device": self.device.get(),
            "--calibration": self.calibration.get(), "--ranking": RANKINGS[self.ranking.get()],
            "--min-score": self.min_score.get(), "--center-radius-px": self.center_radius.get(),
        }

    def build_detection(self, page):
        page.columnconfigure(0, weight=1)
        page.columnconfigure(1, minsize=362)
        page.rowconfigure(0, weight=1)

        viewer = ttk.Frame(page, style="Card.TFrame", padding=14)
        viewer.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        preview_bar = ttk.Frame(viewer)
        preview_bar.pack(fill="x")
        ttk.Label(preview_bar, text="Кадр детектора", style="Title.TLabel").pack(side="left")
        self.crop = ttk.Checkbutton(preview_bar, text="Фрагмент", variable=self.zoom, command=self.draw)
        self.crop.pack(side="right")
        self.crop.state(["disabled"])
        self.markers_button = ttk.Button(preview_bar, text="Скрыть метки", command=self.toggle_markers)
        self.markers_button.pack(side="right", padx=(0, 8))

        frame_navigation = ttk.Frame(viewer)
        frame_navigation.pack(fill="x", pady=(9, 7))
        self.previous_frame = ttk.Button(frame_navigation, text="←", width=3, command=lambda: self.step_frame(-1))
        self.previous_frame.pack(side="left", padx=(0, 5))
        self.next_frame = ttk.Button(frame_navigation, text="→", width=3, command=lambda: self.step_frame(1))
        self.next_frame.pack(side="right", padx=(5, 0))
        self.preview_choice = ttk.Combobox(frame_navigation, textvariable=self.frame_name, state="disabled", width=25)
        self.preview_choice.pack(fill="x", expand=True)
        self.preview_choice.bind("<<ComboboxSelected>>", self.select_frame)

        self.range_row = ttk.Frame(viewer)
        self.range_fields = []
        for label in ("С кадра", "По кадр"):
            ttk.Label(self.range_row, text=label).pack(side="left", padx=(0, 4))
            box = ttk.Combobox(self.range_row, width=12, state="readonly")
            box.pack(side="left", fill="x", expand=True, padx=(0, 4))
            box.bind("<<ComboboxSelected>>", self.select_range)
            self.range_fields.append(box)

        self.canvas = tk.Canvas(viewer, background=VIEW, highlightthickness=0, width=1, height=1)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.draw)
        self.canvas.bind("<Button-1>", self.select_marker)

        ttk.Label(viewer, textvariable=self.frame_info, style="Muted.TLabel").pack(anchor="w", pady=(8, 0))
        ttk.Label(viewer, text="Бирюзовые метки — кандидаты. Координаты отсчитываются от верхнего левого пикселя (0, 0).",
                  style="Muted.TLabel", wraplength=485).pack(anchor="w", pady=(2, 0))

        side = ttk.Frame(page, style="App.TFrame")
        side.grid(row=0, column=1, sticky="nsew")
        form = ttk.Frame(side, style="Card.TFrame", padding=12)
        form.pack(fill="x")
        heading = ttk.Frame(form)
        heading.pack(fill="x", pady=(0, 7))
        ttk.Label(heading, text="Поиск", style="Title.TLabel").pack(side="left")
        self.example_button = ttk.Button(heading, text="Открыть пример", command=lambda: self.set_source(EXAMPLE_FRAME))
        self.example_button.pack(side="right")
        self.controls.append((self.example_button, "normal"))
        ttk.Label(form, textvariable=self.source_name, wraplength=332).pack(anchor="w")
        source_buttons = ttk.Frame(form)
        source_buttons.pack(fill="x", pady=(5, 8))
        for title, command in (("Открыть кадр…", self.choose_image), ("Открыть папку…", self.choose_series)):
            button = ttk.Button(source_buttons, text=title, command=command)
            button.pack(side="left", padx=(0, 6))
            self.controls.append((button, "normal"))

        search_actions = ttk.Frame(form)
        search_actions.pack(fill="x", pady=(3, 0))
        self.settings_button = ttk.Button(search_actions, text="Параметры…", command=self.configure_search)
        self.settings_button.pack(side="left", padx=(0, 8))
        self.controls.append((self.settings_button, "normal"))
        self.detect_button = ttk.Button(search_actions, text="Найти пятна", style="Primary.TButton", command=self.detect)
        self.detect_button.pack(side="left", fill="x", expand=True)

        results = ttk.Frame(side, style="Card.TFrame", padding=12)
        results.pack(fill="both", expand=True, pady=(10, 0))
        ttk.Label(results, text="Результаты", style="Title.TLabel").pack(anchor="w")
        ttk.Label(results, textvariable=self.result_info, style="Muted.TLabel", wraplength=334).pack(anchor="w", pady=(2, 6))
        actions = ttk.Frame(results)
        actions.pack(side="bottom", fill="x", pady=(8, 0))
        self.save_button = ttk.Button(actions, text="Сохранить DRX…", command=self.save)
        self.save_button.pack(side="left")
        self.folder_button = ttk.Button(actions, text="Папка результата", command=self.open_result)
        self.folder_button.pack(side="right")

        table = ttk.Frame(results)
        table.pack(fill="both", expand=True)
        self.table = ttk.Treeview(table, columns=("x", "y", "score"), show="headings",
                                  selectmode="browse", height=3)
        for column, heading, width in (("x", "X", 61), ("y", "Y", 61), ("score", "Оценка", 84)):
            self.table.heading(column, text=heading)
            self.table.column(column, width=width, minwidth=40, anchor="center")
        scroll = ttk.Scrollbar(table, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.table.bind("<<TreeviewSelect>>", self.select_candidate)
        self.table.bind("<Double-1>", self.show_crop)

        self.update_actions()

    def parameter(self, parent, row, column, title, value, choices=(), *, use_radios=False):
        ttk.Label(parent, text=title, style="Field.TLabel").grid(
            row=row, column=column, sticky="w", padx=(0, 8), pady=(0, 2))
        if choices and use_radios:
            # Avoid Aqua's deferred native menu callback (TkInvokeMenu)
            # when Apply destroys the settings dialog.
            widget = ttk.Frame(parent)
            for choice in choices:
                ttk.Radiobutton(widget, text=choice, value=choice, variable=value).pack(side="left", padx=(0, 8))
        elif choices:
            widget = ttk.Combobox(parent, textvariable=value, values=choices, state="readonly", width=16)
        else:
            widget = ttk.Entry(parent, textvariable=value, width=16)
        widget.grid(row=row + 1, column=column, sticky="ew", padx=(0, 8), pady=(0, 6))

    def path_entry(self, parent, value, filetypes):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(3, 8))
        entry = ttk.Entry(row, textvariable=value, width=24)
        entry.pack(side="left", fill="x", expand=True)
        entry.after_idle(lambda: entry.xview_moveto(1))

        def browse():
            path = filedialog.askopenfilename(parent=parent.winfo_toplevel(), filetypes=filetypes)
            if path:
                value.set(path)
                entry.xview_moveto(1)

        button = ttk.Button(row, text="Обзор…", command=browse)
        button.pack(side="right", padx=(6, 0))
        return (entry, "normal"), (button, "normal")

    def configure_search(self):
        aqua_panel = tk.TkVersion >= 9 and self.root.tk.call("tk", "windowingsystem") == "aqua"
        if aqua_panel:
            # Transient child windows stutter when dragged on macOS. A floating
            # panel stays above the main window without that parent linkage.
            self.root.tk.call("wm", "attributes", ".settings", "-class", "nspanel")
            dialog = tk.Toplevel(self.root, name="settings")
        else:
            dialog = tk.Toplevel(self.root)
            dialog.transient(self.root)
        dialog.title("Параметры поиска")
        dialog.resizable(False, False)
        form = ttk.Frame(dialog, padding=16)
        form.pack(fill="both", expand=True)

        fields = (
            (self.limit, "Кандидатов на кадр", ()),
            (self.min_score, "Мин. оценка (0–1)", ()),
            (self.ranking, "Ранжирование", tuple(RANKINGS)),
            (self.device, "Устройство", DEVICES),
            (self.center_radius, "Радиус исключения центра, пикс.", ()),
        )
        values = [tk.StringVar(dialog, value=setting.get()) for setting, _, _ in fields]
        limit, min_score, _, _, center_radius = values
        settings = ttk.Frame(form)
        settings.pack(fill="x")
        for column in range(2):
            settings.columnconfigure(column, weight=1)
        for index, ((_, title, choices), value) in enumerate(zip(fields, values)):
            self.parameter(settings, 2 * (index // 2), index % 2, title, value, choices, use_radios=aqua_panel)

        ttk.Label(form, text="Веса SpotCNN (оставьте пустым для встроенной модели)", style="Field.TLabel").pack(anchor="w")
        model = tk.StringVar(dialog, value=self.model_name.get())
        self.path_entry(form, model, (("Веса PyTorch", "*.pt *.pth"), ("Все файлы", "*")))
        ttk.Label(form, text="Калибровка детектора (JSON, если есть)", style="Field.TLabel").pack(anchor="w")
        calibration = tk.StringVar(dialog, value=self.calibration.get())
        self.path_entry(form, calibration, (("Калибровка", "*.json"), ("Все файлы", "*")))

        def apply(_event=None):
            try:
                self.search_numbers(limit.get(), min_score.get(), center_radius.get())
            except ValueError as exc:
                messagebox.showerror("Проверьте параметры поиска", str(exc), parent=dialog)
                return
            for setting, edit in zip([field[0] for field in fields] + [self.calibration, self.model_name],
                                     values + [calibration, model]):
                if setting.get() != edit.get():
                    setting.set(edit.get())
            dialog.destroy()

        actions = ttk.Frame(form)
        actions.pack(fill="x", pady=(4, 0))
        ttk.Button(actions, text="Применить", style="Primary.TButton", command=apply).pack(side="right")
        ttk.Button(actions, text="Отмена", command=dialog.destroy).pack(side="right", padx=(0, 8))
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.bind("<Return>", apply)
        dialog.wait_visibility()
        dialog.grab_set()
        dialog.focus_set()

    def choose_image(self):
        path = filedialog.askopenfilename(parent=self.root,
                                          filetypes=(("Кадры MAR2300", "*.mar2300 *.MAR2300"), ("Все файлы", "*")))
        if path:
            self.set_source(Path(path))

    def choose_series(self):
        path = filedialog.askdirectory(parent=self.root, mustexist=True)
        if path:
            self.set_source(Path(path))

    def set_source(self, path):
        try:
            frames = series_frames(path) if path.is_dir() else [path] if path.is_file() else []
            if not frames:
                raise ValueError("В выбранном источнике нет кадров .mar2300.")
            if frames[0].suffix.lower() != ".mar2300":
                raise ValueError("Выберите файл с расширением .mar2300.")
        except (OSError, ValueError) as exc:
            self.error("Не удалось открыть источник", exc)
            return
        self.source = path
        self.series = frames
        self.range_row.pack_forget()
        for box, index in zip(self.range_fields, (0, len(frames) - 1)):
            box.configure(values=[frame.name for frame in frames])
            box.current(index)
        if path.is_dir():
            self.range_row.pack(before=self.canvas, fill="x", pady=(0, 6))
        suffix = f"  •  кадров в серии: {len(frames)}" if path.is_dir() else ""
        self.source_name.set(path.name + suffix)
        self.select_range()

    def select_range(self, event=None):
        start, end = self.range_fields
        if start.current() > end.current():
            if event is None or event.widget is start:
                end.current(start.current())
            else:
                start.current(end.current())
        self.frames = self.series[start.current():end.current() + 1]
        self.clear_results("Кандидаты появятся после поиска")
        self.preview_choice.configure(values=[frame.name for frame in self.frames])
        self.preview_choice.current(0)
        self.select_frame()

    def clear_results(self, message):
        self.drx = self.saved_to = None
        self.candidates = {}
        self.zoom.set(False)
        self.update_table()
        self.draw()
        self.result_info.set(message)
        self.update_actions()

    def settings_changed(self, *_):
        if self.drx is not None:
            self.clear_results("Параметры изменились. Запустите поиск заново.")
            self.set_status("Запустите поиск с новыми параметрами.")

    def step_frame(self, step):
        target = self.preview_choice.current() + step
        if not self.busy and 0 <= target < len(self.frames):
            self.preview_choice.current(target)
            self.select_frame()

    def select_frame(self, _event=None):
        index = self.preview_choice.current()
        if index < 0:
            return
        path = self.frames[index]
        self.preview = None
        self.zoom.set(False)
        self.update_table()
        self.frame_info.set(f"Чтение {path.name}…")
        self.draw()

        def loaded(preview):
            self.preview = preview
            self.frame_info.set(f"{path.name}  •  {preview.width} × {preview.height} пикс.")
            self.set_status("Кадр открыт." if self.drx is not None else "Кадр открыт. Нажмите «Найти пятна».")
            self.draw()

        def failed():
            self.frame_info.set(f"Не удалось открыть {path.name}")
            self.draw()

        self.task(lambda _post: image_preview(path), loaded, "Чтение кадра…", failed)

    def update_table(self):
        self.selection = None
        self.crop.state(["disabled"])
        self.table.delete(*self.table.get_children())
        for index, point in enumerate(self.visible_points()):
            self.table.insert("", "end", iid=str(index), values=(point["x"], point["y"], f'{point["score"]:.4f}'))

    def visible_points(self):
        index = self.preview_choice.current()
        return self.candidates.get(self.frames[index], []) if 0 <= index < len(self.frames) else []

    def select_candidate(self, _event=None):
        selected = self.table.selection()
        if selected:
            self.selection = int(selected[0])
            self.crop.state(["!disabled"])
            self.draw()

    def select_marker(self, event):
        if self.markers:
            def distance(index):
                x, y = self.markers[index]
                return (x - event.x) ** 2 + (y - event.y) ** 2

            index = min(self.markers, key=distance)
            if distance(index) <= 100:
                self.table.selection_set(str(index))
                self.table.see(str(index))
                self.table.focus(str(index))

    def show_crop(self, _event=None):
        if self.selection is not None:
            self.zoom.set(True)
            self.draw()

    def toggle_markers(self):
        self.show_markers = not self.show_markers
        self.markers_button.configure(text="Скрыть метки" if self.show_markers else "Показать метки")
        self.draw()

    def draw(self, _event=None):
        canvas = self.canvas
        width, height = canvas.winfo_width(), canvas.winfo_height()
        canvas.delete("all")
        self.markers.clear()
        if self.preview is None:
            canvas.create_text(width / 2, height / 2, text="Предпросмотр кадра", fill=MUTED,
                               font=("TkDefaultFont", -16))
            return

        points = self.visible_points()
        zoom = self.zoom.get() and self.selection is not None
        left, top = 0, 0
        preview = self.preview
        if zoom:
            center = points[self.selection]
            left = max(0, min(center["x"] - 32, preview.width - 65))
            top = max(0, min(center["y"] - 32, preview.height - 65))
            preview = preview.crop((left, top, min(left + 65, preview.width), min(top + 65, preview.height)))

        scale = min(max(1, width - 20) / preview.width, max(1, height - 20) / preview.height)
        target = (max(1, round(preview.width * scale)), max(1, round(preview.height * scale)))
        resized = preview.resize(target, Image.Resampling.NEAREST if zoom else Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(resized, master=self.root)
        x0, y0 = (width - target[0]) / 2, (height - target[1]) / 2
        canvas.create_image(x0, y0, image=self.photo, anchor="nw")
        for index, point in enumerate(points if self.show_markers else ()):
            local_x, local_y = point["x"] - left, point["y"] - top
            if not (0 <= local_x < preview.width and 0 <= local_y < preview.height):
                continue
            x = x0 + (local_x + 0.5) * target[0] / preview.width
            y = y0 + (local_y + 0.5) * target[1] / preview.height
            self.markers[index] = x, y
            selected = index == self.selection
            radius = 7 if selected else 4
            canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                               outline=SELECTED if selected else MARK, width=2 if selected else 1.5)
        if zoom:
            note = f"Фрагмент  •  X {left}–{left + preview.width - 1}  ·  Y {top}–{top + preview.height - 1}"
            canvas.create_rectangle(0, height - 26, width, height, fill=VIEW, outline="")
            canvas.create_text(12, height - 13, text=note, fill=INK, anchor="w")

    @staticmethod
    def search_numbers(limit, min_score, center_radius):
        try:
            limit = int(limit)
            min_score = float(min_score.replace(",", "."))
            center_radius = int(center_radius)
            if center_radius < 0 or limit < 1 or not 0 <= min_score <= 1:
                raise ValueError
        except ValueError:
            raise ValueError("Лимит должен быть целым числом от 1, оценка — числом от 0 до 1, "
                             "радиус — целым числом от 0.") from None
        return limit, min_score, center_radius

    def detect(self):
        if self.busy or not self.frames:
            return
        paths = self.frames.copy()
        try:
            limit, min_score, center_radius = self.search_numbers(
                self.limit.get(), self.min_score.get(), self.center_radius.get())
        except ValueError as exc:
            self.error("Проверьте параметры поиска", exc)
            return
        model_name = self.model_name.get().strip()
        checkpoint = Path(model_name).expanduser() if model_name else DEFAULT_MODEL
        if not checkpoint.is_file():
            self.error("Нужен файл весов", "Проверьте путь к весам SpotCNN в параметрах поиска.")
            return
        calibration_name = self.calibration.get().strip()
        calibration = Path(calibration_name).expanduser() if calibration_name else None
        ranking = RANKINGS[self.ranking.get()]
        device = self.device.get()
        total = len(paths)
        cancel_event = Event()

        def check_cancelled():
            if cancel_event.is_set():
                raise CancelledError

        def work(post):
            check_cancelled()
            try:
                from . import learning
            except ModuleNotFoundError as exc:
                if exc.name != "torch":
                    raise
                raise ValueError("Установите зависимости модели командой python -m pip install '.[ml]'.") from exc
            check_cancelled()
            if device == "mps" and not learning.torch.backends.mps.is_available():
                raise ValueError(f"Устройство {device} недоступно. Выберите cpu.")
            offset = detector_offset(argparse.Namespace(calibration=calibration, offset_mm=(0, 0)))
            check_cancelled()
            model = learning.load_model(checkpoint, device)
            candidates = {}

            def on_frame(path, points):
                candidates[path] = points
                done = len(candidates)
                post(lambda: self.show_progress(done, total, path.name))

            drx, frames = scan_reflections(
                paths, offset,
                lambda counts: learning.predict(model, counts, limit, min_score=min_score, ranking=ranking,
                                                center_radius_px=center_radius, check_cancelled=check_cancelled),
                on_frame=on_frame, check_cancelled=check_cancelled,
            )
            return drx, frames, candidates

        def finished(result):
            if cancel_event.is_set():
                cancelled()
                return
            self.drx, frames, self.candidates = result
            self.saved_to = None
            self.zoom.set(False)
            self.update_table()
            self.draw()
            count = len(self.drx.reflections)
            self.result_info.set(f"Обработано кадров: {len(frames)}  •  Кандидатов: {count}")
            self.set_status("Поиск завершён. Сохраните результат в DRX." if count else
                            "Кандидатов нет. DRX будет содержать только длину волны.")

        def cancelled():
            self.result_info.set("Поиск отменён. Можно запустить его заново.")
            self.set_status("Поиск отменён.")

        self.clear_results("Поиск пятен…")
        self.task(work, finished, "Загрузка модели…",
                  lambda: self.result_info.set("Поиск не завершён. Запустите его заново."),
                  cancel_event=cancel_event, on_cancel=cancelled)

    def cancel_detection(self):
        if self.cancel_event is not None and not self.cancel_event.is_set():
            self.cancel_event.set()
            self.update_actions()
            self.set_status("Остановка операции…")

    def tool_progress(self, label, done, total):
        self.progress.stop()
        self.progress.configure(mode="determinate", value=done, maximum=total)
        self.set_status(f"{label}   ·   {min(done + 1, total)} из {total}")

    def show_progress(self, done, total, name):
        self.progress.stop()
        self.progress.configure(mode="determinate", value=done, maximum=total)
        self.set_status(f"Обработано кадров: {done} из {total}  •  {name}")

    def save(self):
        if self.drx is None:
            return
        name = self.source.name if self.source.is_dir() else self.source.stem
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".drx",
                                            filetypes=(("Файлы DRX", "*.drx"),),
                                            initialfile=f"{name}-detected.drx", confirmoverwrite=False)
        if not path:
            return
        try:
            self.drx.write(Path(path))
        except FileExistsError:
            self.error("Файл уже существует", "Укажите другое имя для нового результата.")
            return
        except OSError as exc:
            self.error("Не удалось сохранить DRX", exc)
            return
        self.saved_to = Path(path)
        self.update_actions()
        self.set_status(f"DRX сохранён  •  {self.saved_to.name}")

    def open_result(self):
        try:
            open_folder(self.saved_to.parent)
        except OSError as exc:
            self.error("Не удалось открыть папку", exc)

    def set_status(self, text, error=False):
        self.status.set(text)
        self.status_label.configure(style="Error.TLabel" if error else "Status.TLabel")

    def error(self, title, exc):
        details = str(exc).strip() or type(exc).__name__
        self.set_status(title, error=True)
        messagebox.showerror(title, details, parent=self.root)

    def update_actions(self):
        for box in self.range_fields:
            box.configure(state="disabled" if self.busy else "readonly")
        can_browse = bool(self.frames) and not self.busy
        index = self.preview_choice.current()
        self.preview_choice.configure(state="readonly" if can_browse else "disabled")
        self.previous_frame.configure(state="normal" if can_browse and index > 0 else "disabled")
        self.next_frame.configure(state="normal" if can_browse and 0 <= index < len(self.frames) - 1 else "disabled")
        can_toggle_markers = self.preview is not None and bool(self.visible_points())
        self.markers_button.configure(state="normal" if can_toggle_markers else "disabled")
        can_cancel = self.cancel_event is not None and not self.cancel_event.is_set()
        self.cancel_button.configure(state="normal" if can_cancel else "disabled")
        for button, ready in ((self.detect_button, self.source),
                              (self.save_button, self.drx), (self.folder_button, self.saved_to)):
            button.configure(state="normal" if ready is not None and not self.busy else "disabled")

    def task(self, work, success, status, failure=None, *, on_error=None,
             cancel_event: Event | None = None, on_cancel: Callable[[], None] | None = None):
        if self.busy:
            return
        self.busy = True
        self.cancel_event = cancel_event
        self.update_actions()
        for widget, _state in self.controls:
            widget.configure(state="disabled")
        self.set_status(status)
        self.progress.configure(mode="indeterminate")
        self.progress.start(13)
        messages = Queue()

        def run():
            try:
                result = work(lambda action: messages.put(("progress", action)))
            except Exception as exc:
                messages.put(("error", exc))
            else:
                messages.put(("done", result))

        def poll():
            while True:
                try:
                    kind, payload = messages.get_nowait()
                except Empty:
                    self.root.after(45, poll)
                    return
                cancelled = cancel_event is not None and cancel_event.is_set()
                if kind == "progress":
                    if not cancelled:
                        payload()
                    continue
                self.progress.stop()
                self.progress.configure(mode="determinate", value=0)
                self.busy = False
                self.cancel_event = None
                for widget, state in self.controls:
                    widget.configure(state=state)
                # Tool writes may already be committed when a late cancellation arrives.
                if kind == "error" and isinstance(payload, CancelledError):
                    if on_cancel is not None:
                        on_cancel()
                elif kind == "error":
                    if failure is not None:
                        failure()
                    if on_error is not None:
                        on_error(payload)
                    else:
                        self.error("Операция не выполнена", payload)
                else:
                    success(payload)
                self.update_actions()
                return

        Thread(target=run, daemon=True).start()
        self.root.after(45, poll)

    def close(self):
        if self.busy:
            messagebox.showinfo("Операция выполняется", "Дождитесь завершения текущей операции.", parent=self.root)
        else:
            self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Графический интерфейс MAR2300")
    parser.add_argument("source", nargs="?", type=Path, help="Кадр или папка серии")
    parser.add_argument("--checkpoint", type=Path, help="Файл весов SpotCNN")
    args = parser.parse_args(argv)
    root = tk.Tk(className="MAR2300")
    if sys.platform != "darwin" or os.environ.get("MAR_SPOTS_NATIVE_ICON") != "1":
        with files(__package__).joinpath("app-icon.png").open("rb") as asset, Image.open(asset) as icon:
            icons = [
                ImageTk.PhotoImage(icon.resize((size, size), Image.Resampling.LANCZOS), master=root)
                for size in (128, 32)
            ]
        root.iconphoto(True, *icons)
    app = App(root, args.checkpoint)
    if args.source:
        root.after_idle(lambda: app.set_source(args.source.expanduser()))
    root.mainloop()


if __name__ == "__main__":
    main()
