"""Forms for the remaining MAR2300 command-line workflows."""

import argparse
from concurrent.futures import CancelledError
from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
from threading import Event
from time import monotonic
import tkinter as tk
from tkinter import filedialog, ttk

from . import DEVICES
from .cli import build_parser, execute
from .gui_reports import GUIDES, summary
from .image import DEFAULT_CENTER_RADIUS_PX


@dataclass(frozen=True)
class Field:
    label: str
    kind: str
    flag: str = ""
    suffix: str = ""
    default: str = ""
    choices: tuple[str, ...] = ()
    optional: bool = False


IMAGE = Field("Кадр MAR2300", "file", suffix=".mar2300")
MANIFEST = Field("Манифест разметки", "file", suffix=".jsonl")
REFERENCE = Field("Файл DRX", "file", suffix=".drx")
CHECKPOINT = Field("Веса SpotCNN (пусто — встроенная модель)", "file", suffix=".pt")
DEVICE = Field("Устройство", "choice", "--device", default="cpu", choices=DEVICES)
DIRECTORY = Field("Папка одной серии", "folder")
PIXELS = Field("Пиксели X Y для сверки (необязательно)", "points", "--pixel", optional=True)
POINTS = Field("Точки MVView (X Y, по одной на строку)", "points", "--point")
CALIBRATION = Field("Калибровка детектора (JSON, если есть)", "file", "--calibration", ".json", optional=True)
OFFSET = Field("Или поправки X Y, мм (например, 0 −1,5)", "offset", "--offset-mm", optional=True)
ALLOW_MISSING = Field("Пропускать записи без исходного кадра", "check", "--allow-missing")

OPERATIONS = {
    "Сведения о кадре": (
        "inspect", "Показывает геометрию съёмки, диапазон интенсивности и заголовок кадра.", (IMAGE, PIXELS),
    ),
    "Проверка файла DRX": (
        "inspect-drx", "Сопоставляет отражения с кадрами одной серии по углу φ.",
        (DIRECTORY, REFERENCE, CALIBRATION, OFFSET, ALLOW_MISSING,
         Field("Сверять интенсивность с пикселем кадра", "check", "--verify-pixels", default="1")),
    ),
    "Экспорт точек MVView": (
        "export-drx", "Введите координаты из MVView. Точка 1 1 — нижний левый пиксель.",
        (IMAGE, Field("Новый файл DRX", "save", suffix=".drx"), POINTS, CALIBRATION, OFFSET),
    ),
    "Калибровка детектора": (
        "calibrate-offset", "Введите точки в порядке строк в контрольном DRX, затем сохраните отчёт JSON.",
        (IMAGE, REFERENCE, POINTS),
    ),
    "Импорт разметки из DRX": (
        "import-drx", "Укажите папку с сериями. В каждой подпапке нужен один DRX. Обязательна только обучающая выборка.",
        (Field("Общая папка серий", "folder"),
         Field("Новый манифест разметки", "save", suffix=".jsonl"),
         Field("Обучающие серии (через запятую)", "list", "--train"),
         Field("Валидационные серии (через запятую)", "list", "--validation", optional=True),
         Field("Тестовые серии (через запятую)", "list", "--test", optional=True),
         Field("Диапазоны φ (серия, от, до)", "series-values", "--phi-range", optional=True),
         Field("Поправки, мм (серия, X, Y)", "series-values", "--series-offset-mm", optional=True),
         ALLOW_MISSING),
    ),
    "Проверка манифеста": (
        "validate", "Проверяет чтение кадров, границы точек и разбиение по экспериментам.", (MANIFEST,),
    ),
    "Обучение модели": (
        "train", "Обучает SpotCNN по манифесту и сохраняет новый файл весов.",
        (MANIFEST, Field("Новый файл весов", "save", suffix=".pt"), DEVICE,
         Field("Начальные веса для дообучения", "file", "--init-checkpoint", ".pt", optional=True),
         Field("Эпохи", "entry", "--epochs", default="12"),
         Field("Скорость обучения", "entry", "--learning-rate", default="0.001"),
         Field("Зерно генератора (seed)", "entry", "--seed", default="17")),
    ),
    "Оценка модели": (
        "evaluate", "Проверяет первые 25 и 100 кандидатов на кадр. Выберите серию, которую модель не видела при обучении.",
        (MANIFEST, CHECKPOINT, DEVICE,
         Field("Выборка", "choice", "--split", default="validation", choices=("validation", "test")),
         Field("Ранжирование", "choice", "--ranking", default="contrast", choices=("contrast", "cnn")),
         Field("Мин. оценка (0–1)", "entry", "--min-score", default="0.9"),
         Field("Радиус центра, пикс.", "entry", "--center-radius-px", default=str(DEFAULT_CENTER_RADIUS_PX)),
         Field("Допуск совпадения, пикс.", "entry", "--match-radius-px", default="5"),
         Field("Показать детали по кадрам", "check", "--details")),
    ),
}


class ToolParser(argparse.ArgumentParser):
    def exit(self, status=0, message=None):
        raise ValueError(message or "Проверьте параметры операции.")

    def error(self, message):
        raise ValueError(message)


def run_command(arguments):
    """Run a tool without a Tk event loop and return its full JSON report."""
    args = build_parser(ToolParser).parse_args(arguments)
    return json.dumps(execute(args), indent=2, ensure_ascii=False) + "\n"


def numbers(text, count, integer=False):
    parts = text.replace("−", "-").replace(",", ".").split()
    if len(parts) != count:
        raise ValueError
    parsed = [int(x) if integer else float(x) for x in parts]
    if not all(map(isfinite, parsed)):
        raise ValueError
    return [str(x) for x in parsed]


def field_arguments(field, value, model):
    if field.kind == "check":
        return [field.flag] if value == "1" else []
    if not value and field == CHECKPOINT:
        value = str(model)
    if not value:
        if field.optional:
            return []
        raise ValueError(f"Заполните поле «{field.label}».")
    if field.kind in ("file", "folder", "save"):
        path = Path(value).expanduser().absolute()
        if field.kind == "file" and not path.is_file():
            raise ValueError(f"Файл не найден. Проверьте поле «{field.label}».\n{path}")
        if field.kind == "folder" and not path.is_dir():
            raise ValueError(f"Папка не найдена.\n{path}")
        if field.kind == "save":
            if not path.suffix:
                path = path.with_suffix(field.suffix)
            if path.exists():
                raise ValueError(f"Файл уже существует. Укажите другое имя.\n{path}")
            if not path.parent.is_dir():
                raise ValueError(f"Папка для сохранения не найдена.\n{path.parent}")
        value = str(path)
    if field.kind == "list":
        names = [name.strip() for name in value.split(",") if name.strip()]
        if not names or any(name.startswith("-") for name in names):
            raise ValueError(f"Проверьте названия серий в поле «{field.label}».")
        return [field.flag, *names]
    if field.kind in ("points", "series-values"):
        args = []
        for index, line in enumerate(value.splitlines(), 1):
            if not line.strip():
                continue
            try:
                if field.kind == "points":
                    coords = numbers(line, 2, integer=True)
                    if min(map(int, coords)) < (0 if field == PIXELS else 1):
                        raise ValueError
                    args.extend((field.flag, *coords))
                else:
                    name, x, y = [part.strip() for part in line.split(";" if ";" in line else ",")]
                    if not name or name.startswith("-"):
                        raise ValueError
                    args.extend((field.flag, name, *numbers(f"{x} {y}", 2)))
            except (ValueError, OverflowError):
                hint = "Введите два целых числа от 1." if field == POINTS else "Пример строки — серия; 0; 1,5."
                if field == PIXELS:
                    hint = "Введите два целых числа от 0."
                raise ValueError(f"Строка {index} в поле «{field.label}». {hint}") from None
        return args
    if field.kind in ("entry", "offset"):
        try:
            if field == OFFSET:
                return [field.flag, *numbers(value, 2)]
            integer = field.flag in ("--epochs", "--seed", "--center-radius-px")
            value, = numbers(value, 1, integer=integer)
            n = float(value)
            if (n < 0 or (n == 0 and field.flag in ("--epochs", "--learning-rate"))
                    or (field.flag == "--min-score" and n > 1)
                    or (field.flag == "--seed" and int(value) >= 2**64)):
                raise ValueError
        except (ValueError, OverflowError):
            raise ValueError(f"Проверьте число в поле «{field.label}».") from None
    return [field.flag, value] if field.flag else [value]


class Tools:
    def __init__(self, page, task, set_status, controls, defaults, model, example, show_progress):
        self.root = page.winfo_toplevel()
        self.task = task
        self.set_status = set_status
        self.controls = controls
        self.defaults = defaults
        self.model = model
        self.example = example
        self.show_progress = show_progress
        self.fields = []
        self.form_controls = []
        self.drafts = {}
        self.command = None
        self.last_manifest = self.last_model = ""
        self.previous = {}
        self.report = ""

        page.columnconfigure((0, 1), weight=1, uniform="panels")
        page.rowconfigure(0, weight=1)
        panel = ttk.Frame(page, style="Card.TFrame", padding=14)
        panel.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        ttk.Label(panel, text="Операция", style="Title.TLabel").pack(anchor="w")
        self.operation = ttk.Combobox(panel, values=tuple(OPERATIONS), state="readonly")
        self.operation.current(0)
        self.prevent_wheel_change(self.operation)
        self.operation.pack(fill="x", pady=(7, 6))
        self.operation.bind("<<ComboboxSelected>>", self.build_fields)
        controls.append((self.operation, "readonly"))
        self.intro = ttk.Label(panel, style="Muted.TLabel", wraplength=380)
        self.intro.pack(fill="x", pady=(0, 9))
        self.intro.bind("<Configure>", lambda e: self.intro.configure(wraplength=max(1, e.width - 4)))
        self.run_button = ttk.Button(panel, text="Выполнить", style="Primary.TButton", command=self.run)
        self.run_button.pack(fill="x", side="bottom", pady=(9, 0))
        controls.append((self.run_button, "normal"))

        self.canvas = tk.Canvas(panel, width=1, height=1, highlightthickness=0, yscrollincrement=16,
                                background=ttk.Style().lookup("TFrame", "background"))
        self.scroll = ttk.Scrollbar(panel, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scroll.set)
        self.canvas.pack(fill="both", expand=True)
        self.form = ttk.Frame(self.canvas)
        self.window = self.canvas.create_window(0, 0, window=self.form, anchor="nw")
        self.canvas.bind("<Configure>", self.layout)
        self.form.bind("<Configure>", self.layout)
        self.root.bind("<MouseWheel>", self.wheel, add="+")
        for event in ("<Button-4>", "<Button-5>"):
            self.root.bind(event, self.wheel, add="+")

        output = ttk.Frame(page, style="Card.TFrame", padding=14)
        output.grid(row=0, column=1, sticky="nsew")
        top = ttk.Frame(output)
        top.pack(fill="x", pady=(0, 9))
        self.heading = ttk.Label(top, text="Отчёт", style="Title.TLabel")
        self.heading.pack(side="left")
        self.save = ttk.Button(top, text="Сохранить JSON…", command=self.save_report, state="disabled")
        self.save.pack(side="right")
        self.raw = tk.BooleanVar()
        self.toggle = ttk.Checkbutton(top, text="JSON", variable=self.raw, command=self.render)
        self.toggle.pack(side="right", padx=(0, 8))
        text_frame = ttk.Frame(output)
        text_frame.pack(fill="both", expand=True)
        self.output = tk.Text(text_frame, width=1, height=1, wrap="word", state="disabled", relief="flat",
                              highlightthickness=1, padx=12, pady=10, spacing3=4)
        scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.output.yview)
        self.output.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.output.pack(side="left", fill="both", expand=True)
        self.build_fields()

    def layout(self, _event=None):
        self.canvas.itemconfigure(self.window, width=self.canvas.winfo_width())
        height = self.form.winfo_reqheight()
        self.canvas.configure(scrollregion=(0, 0, self.canvas.winfo_width(), height))
        if height > self.canvas.winfo_height():
            self.scroll.pack(side="right", fill="y", before=self.canvas)
        else:
            self.scroll.pack_forget()
            self.canvas.yview_moveto(0)

    def prevent_wheel_change(self, box):
        def scroll(event):
            self.wheel(event)
            return "break"
        for event in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            box.bind(event, scroll)

    def wheel(self, event):
        if not str(event.widget).startswith(str(self.canvas)) or not self.scroll.winfo_ismapped():
            return
        if isinstance(event.widget, tk.Text) and event.widget.yview() != (0.0, 1.0):
            return
        direction = -1 if event.num == 4 or event.delta > 0 else 1
        self.canvas.yview_scroll(direction * 2, "units")

    def reveal(self, widget):
        self.canvas.update_idletasks()
        top = widget.winfo_rooty() - self.canvas.winfo_rooty()
        bottom = top + widget.winfo_height()
        height = self.canvas.winfo_height()
        if top < 18 or bottom > height:
            shift = top - 22 if top < 18 else bottom - height + 12
            self.canvas.yview_moveto((self.canvas.canvasy(0) + shift) / max(1, self.form.winfo_height()))

    def refresh_defaults(self):
        context = self.defaults()
        defaults = {IMAGE: context["image"], DIRECTORY: context["directory"],
                    MANIFEST: self.last_manifest, CHECKPOINT: self.last_model or context["model"]}
        if self.command == "inspect-drx":
            defaults[REFERENCE] = context["reference"]
        for field, value, widget in self.fields:
            default = defaults.get(field, context.get(field.flag, field.default))
            if (field.kind not in ("points", "series-values") and value.get() != default
                    and value.get() == self.previous.get(field, field.default)):
                value.set(default)
                if isinstance(widget, ttk.Entry):
                    widget.xview_moveto(1)
            self.previous[field] = default

    def build_fields(self, _event=None):
        if self.command:
            self.drafts[self.command] = self.values(), self.previous
        for control in self.form_controls:
            self.controls.remove(control)
        self.form_controls.clear()
        self.fields.clear()
        for widget in self.form.winfo_children():
            widget.destroy()
        self.report = ""
        self.command, description, fields = OPERATIONS[self.operation.get()]
        self.intro.configure(text=description)
        draft, self.previous = self.drafts.get(self.command, ({}, {}))
        for field in fields:
            self.build_field(field, draft.get(field, field.default))
        self.controls.extend(self.form_controls)
        self.refresh_defaults()
        self.canvas.yview_moveto(0)
        self.set_report(GUIDES[self.command])
        self.heading.configure(text="Подсказка")

    def build_field(self, field, initial):
        row = ttk.Frame(self.form)
        row.pack(fill="x", pady=(0, 7), padx=(0, 5))
        value = tk.StringVar(value=initial)
        if field.kind == "check":
            widget = ttk.Checkbutton(row, text=field.label, variable=value, onvalue="1", offvalue="0")
            widget.pack(anchor="w")
        else:
            label = ttk.Label(row, text=field.label, style="Field.TLabel")
            if field.kind in ("choice", "entry"):
                label.pack(side="left", padx=(0, 8))
            else:
                label.pack(anchor="w", pady=(0, 2))
            if field.kind == "choice":
                widget = ttk.Combobox(row, textvariable=value, values=field.choices, state="readonly", width=10)
                self.prevent_wheel_change(widget)
            elif field.kind in ("points", "series-values"):
                widget = tk.Text(row, height=5 if field.kind == "points" else 2, width=1, relief="flat",
                                 highlightthickness=1, undo=True, padx=5, pady=3)
                widget.insert("1.0", initial)
                widget.edit_modified(False)
                widget.bind("<<Modified>>", self.text_changed)
                widget.bind("<Tab>", self.next_field)
                scroll = ttk.Scrollbar(row, orient="vertical", command=widget.yview)
                widget.configure(yscrollcommand=scroll.set)
                scroll.pack(side="right", fill="y")
            else:
                widget = ttk.Entry(row, textvariable=value, width=10)
                if field.kind in ("file", "save", "folder", "list"):
                    def show_filename(*_):
                        if not widget.instate(["focus"]):
                            self.root.after_idle(lambda: widget.winfo_exists() and widget.xview_moveto(1))
                    value.trace_add("write", show_filename)
                widget.xview_moveto(1)
            if field.kind in ("choice", "entry"):
                widget.pack(side="right", ipadx=10)
            else:
                widget.pack(side="left", fill="x", expand=True)
            if field.kind in ("file", "folder", "save", "list"):
                label = "+ Серия…" if field.kind == "list" else "Обзор…"
                button = ttk.Button(row, text=label, width=8, command=lambda: self.browse(field, value))
                button.pack(side="right", padx=(5, 0))
                self.form_controls.append((button, "normal"))
            if field == IMAGE and self.command == "inspect" and self.example.is_file():
                button = ttk.Button(row, text="Пример", width=7, command=lambda: value.set(str(self.example)))
                button.pack(side="right", padx=(5, 0))
                self.form_controls.append((button, "normal"))
        if field == PIXELS:
            bar = ttk.Frame(self.form)
            bar.pack(fill="x", padx=(0, 5))
            button = ttk.Button(bar, text="Из поиска", command=lambda: self.copy_pixels(widget))
            button.pack(side="right")
            self.form_controls.append((button, "normal"))
            ttk.Label(bar, text="По одной паре на строку.\nНачало (0, 0) слева сверху.", style="Muted.TLabel").pack(side="left")
        widget.bind("<FocusIn>", lambda e: self.reveal(e.widget))
        self.form_controls.append((widget, "readonly" if field.kind == "choice" else "normal"))
        self.fields.append((field, value, widget))
        value.trace_add("write", self.invalidate_report)

    def text_changed(self, event):
        if event.widget.edit_modified():
            event.widget.edit_modified(False)
            self.invalidate_report()

    def invalidate_report(self, *_):
        if self.report:
            self.set_report("Параметры изменились. Нажмите «Выполнить», чтобы обновить отчёт.")
            self.set_status("Параметры операции изменились.")


    @staticmethod
    def next_field(event):
        event.widget.tk_focusNext().focus_set()
        return "break"

    def copy_pixels(self, widget):
        context = self.defaults()
        if not context["pixels"]:
            self.set_status("Сначала найдите пятна на вкладке «Поиск пятен».", error=True)
            return
        image = self.fields[0][1]
        if image.get() and Path(image.get()).expanduser().resolve() != Path(context["image"]).resolve():
            self.set_status("Выбран другой кадр. Очистите поле кадра для переноса из поиска.", error=True)
            return
        image.set(context["image"])
        existing = widget.get("1.0", "end-1c").strip().splitlines()
        extra = [line for line in context["pixels"].splitlines() if line not in existing]
        if extra:
            widget.insert("end", ("\n" if existing else "") + "\n".join(extra))
            widget.see("end")
        self.set_status("Координаты из поиска добавлены. Нажмите «Выполнить».")

    def browse(self, field, value):
        if field.kind == "list":
            root = self.fields[0][1]
            path = filedialog.askdirectory(parent=self.root, initialdir=root.get() or None, mustexist=True)
            if path:
                parent = Path(path).parent
                if root.get() and Path(root.get()).expanduser().resolve() != parent.resolve():
                    self.set_report("Выберите подпапку внутри общей папки серий.", error=True)
                    return
                root.set(str(parent))
                names = [s.strip() for s in value.get().split(",") if s.strip()]
                if Path(path).name not in names:
                    value.set(", ".join([*names, Path(path).name]))
            return
        if field.kind == "folder":
            path = filedialog.askdirectory(parent=self.root, mustexist=True)
        else:
            pattern = "*.pt *.pth" if field.suffix == ".pt" else f"*{field.suffix} *{field.suffix.upper()}"
            options = {"parent": self.root, "filetypes": ((pattern, pattern), ("Все файлы", "*"))}
            if field.kind == "save":
                path = filedialog.asksaveasfilename(**options, defaultextension=field.suffix, confirmoverwrite=False)
            else:
                path = filedialog.askopenfilename(**options)
        if path:
            value.set(path)

    def values(self):
        return {field: widget.get("1.0", "end-1c") if isinstance(widget, tk.Text) else value.get()
                for field, value, widget in self.fields}

    def arguments(self):
        values = self.values()
        if values.get(CALIBRATION, "").strip() and values.get(OFFSET, "").strip():
            raise ValueError("Выберите JSON калибровки или задайте поправки вручную. Оставьте одно поле пустым.")
        arguments = [self.command]
        for field, _, widget in self.fields:
            try:
                arguments.extend(field_arguments(field, values[field].strip(), self.model))
            except (ValueError, OSError, RuntimeError):
                widget.focus_set()
                self.reveal(widget)
                raise
        return build_parser(ToolParser).parse_args(arguments)

    def run(self):
        try:
            args = self.arguments()
        except (ValueError, OSError, RuntimeError) as exc:
            self.set_report(str(exc), error=True)
            self.set_status("Проверьте поля операции.", error=True)
            return
        self.set_report(f"{self.operation.get()}…")
        cancel = Event() if self.command in ("train", "evaluate", "validate", "inspect-drx", "import-drx") else None

        def work(post):
            last = 0

            def progress(label, done, total):
                nonlocal last
                if cancel and cancel.is_set():
                    raise CancelledError
                now = monotonic()
                if now - last >= 0.1:
                    last = now
                    post(lambda: self.show_progress(label, done, total))

            result = execute(args, progress)
            if args.command in ("inspect-drx", "evaluate", "validate") and cancel.is_set():
                raise CancelledError
            return summary(args, result), json.dumps(result, indent=2, ensure_ascii=False) + "\n", result

        def finished(data):
            message, report, result = data
            if args.command == "import-drx":
                self.last_manifest = result["manifest"]
            elif args.command == "train":
                self.last_model = result["checkpoint"]
            warning = bool(result.get("intensity_mismatches") or result.get("missing_reflections"))
            self.set_report(message, report, warning=warning)
            self.set_status("Есть расхождения. Проверьте отчёт." if warning else "Операция завершена.",
                            error=warning)

        def failed(exc):
            self.set_report(error_message(exc), error=True)
            self.set_status("Операция не выполнена. Проверьте отчёт.", error=True)

        def cancelled():
            self.set_report("Операция отменена. Можно изменить параметры и повторить запуск.")
            self.set_status("Операция отменена.")

        self.task(work, finished, f"{self.operation.get()}…", on_error=failed, cancel_event=cancel, on_cancel=cancelled)

    def set_report(self, message, report="", *, error=False, warning=False):
        self.message = message
        self.report = report
        self.heading.configure(text="Ошибка" if error else "Сверка" if warning else "Отчёт")
        self.raw.set(False)
        for widget in (self.save, self.toggle):
            widget.configure(state="normal" if report else "disabled")
        self.render()

    def render(self):
        raw = self.raw.get()
        self.output.configure(state="normal", font=("TkFixedFont", -13) if raw else ("TkDefaultFont", -14),
                              spacing3=0 if raw else 4)
        self.output.delete("1.0", "end")
        self.output.insert("1.0", self.report if raw else self.message)
        self.output.configure(state="disabled")
        self.output.yview_moveto(0)

    def save_report(self):
        if not self.report:
            return
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".json",
                                            initialfile=f"{self.command}.json", filetypes=(("Отчёты JSON", "*.json"),))
        if path:
            try:
                if Path(path).suffix.lower() != ".json":
                    self.set_status("Укажите расширение .json для отчёта.", error=True)
                    return
                Path(path).write_text(self.report, encoding="utf-8")
            except OSError as exc:
                self.set_status(f"Не удалось сохранить отчёт. {exc}", error=True)
                return
            self.set_status(f"Отчёт сохранён  •  {path}")


def error_message(exc):
    details = str(exc).strip() or type(exc).__name__
    if isinstance(exc, json.JSONDecodeError):
        return f"Ошибка в JSON. Проверьте строку {exc.lineno}, столбец {exc.colno}."
    if isinstance(exc, FileNotFoundError):
        return f"Не найден файл или папка.\n{exc.filename or details}"
    for fragment, hint in (
        ("No frame for reflection", "Проверьте серию или разрешите пропуск записей без кадра."),
        ("No .mar2300", "В выбранной папке нет кадров .mar2300."),
        ("Cannot identify a unique frame", "В папке несколько кадров с одинаковым углом φ. Выберите одну серию."),
        ("Expected one DRX", "В каждой выбранной серии должен быть один файл DRX."),
        ("unique series", "Укажите каждую серию только один раз и только в одной выборке."),
        ("intensities disagree", "Интенсивности не совпадают. Проверьте DRX и поправки для этой серии."),
        ("No annotated frames", "В выбранной выборке нет подходящих размеченных кадров."),
        ("Reference row", "Проверьте контрольный кадр и порядок точек в DRX."),
        ("one MVView point", "Число точек должно совпадать с числом отражений в DRX."),
        ("outside", "Проверьте границы кадра и систему координат точек."),
        ("offset_mm", "В JSON калибровки нужны две числовые поправки offset_mm в миллиметрах."),
        ("CHI and OMEGA", "Пересчёт в DRX поддерживает только нулевые χ и ω."),
        ("unavailable", "Устройство недоступно. Выберите cpu."),
        ("PyTorch", "Для работы с моделью установите зависимости проекта с опцией [ml]."),
        ("state_dict", "Проверьте совместимость файла весов со SpotCNN."),
    ):
        if fragment in details:
            return f"{hint}\n\n{details}"
    return details
