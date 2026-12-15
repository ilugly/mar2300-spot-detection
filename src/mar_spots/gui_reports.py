"""Readable summaries for the tools tab. Full data stays available as JSON."""

from pathlib import Path


SPLITS = {"train": "Обучение", "validation": "Валидация", "test": "Тест"}


GUIDES = {
    "inspect": (
        "Для быстрой проверки нажмите «Пример», затем «Выполнить». Для своего кадра используйте «Обзор…».\n\n"
        "Чтобы проверить интенсивность, введите координаты пикселя из таблицы поиска, например 100 200. "
        "Кнопка «Из поиска» добавит выделенного кандидата или все точки текущего кадра, если строка не выбрана."
    ),
    "inspect-drx": (
        "Укажите папку исходных кадров и файл .drx. После сохранения результатов поиска пути подставятся автоматически.\n\n"
        "Если для съёмки известны поправки, укажите JSON или два числа в миллиметрах. "
        "При сверке интенсивностей каждая запись сравнивается с пикселем исходного кадра."
    ),
    "export-drx": (
        "Выберите исходный кадр и новое имя файла .drx. Введите пары X Y в системе MVView, например 100 200.\n\n"
        "Координаты из таблицы поиска можно перевести в MVView через «Сведения о кадре». "
        "Для выгрузки всех кандидатов серии используйте «Сохранить DRX…» на вкладке поиска."
    ),
    "calibrate-offset": (
        "Нужны один контрольный кадр, его DRX и точные координаты MVView. На каждое отражение укажите одну пару X Y. "
        "Отсчёт начинается с 1 1 слева снизу.\n\n"
        "После проверки сохраните отчёт кнопкой «Сохранить JSON…». Поправки относятся к этой геометрии съёмки."
    ),
    "import-drx": (
        "Кнопкой «+ Серия…» выберите папку с кадрами и разметкой DRX. Родительская папка подставится автоматически. "
        "Укажите новое имя файла .jsonl. Каждая серия должна попасть только в одну выборку.\n\n"
        "Диапазоны φ и поправки необязательны. Пример диапазона в градусах — Co, 0, 20. "
        "Для дробных значений подойдёт запись Co; 0; −1,5."
    ),
    "validate": (
        "Укажите файл .jsonl, созданный при импорте разметки. Проверка прочитает каждый кадр и сверит границы точек.\n\n"
        "Если манифеста ещё нет, начните с «Импорта разметки из DRX»."
    ),
    "train": (
        "Выберите проверенный манифест .jsonl и новое имя для весов .pt. Для обучения с нуля оставьте начальные веса пустыми. "
        "Для дообучения укажите существующие веса SpotCNN.\n\n"
        "В обучении участвуют только кадры train. Для оценки отложите другие серии при импорте."
    ),
    "evaluate": (
        "Выберите манифест .jsonl и выборку validation для подбора параметров или test для итоговой проверки.\n\n"
        "Режим contrast учитывает локальный контраст, cnn использует только модель. Включите детали, чтобы увидеть "
        "координаты пропусков. Число ложных срабатываний можно определить только на полностью размеченных кадрах."
    ),
}


def _frame_info(result):
    h = result["header"]
    yield f'{result["width"]} × {result["height"]} пикс.   ·   {result["dtype"]}'
    yield f'Интенсивность от {result["min"]} до {result["max"]}'
    yield ""
    if "pixels" in result:
        yield "Пиксель → MVView    ·    интенсивность"
        for p in result["pixels"]:
            yield f'{p["xy"]} → {p["mvview"]}    I = {p["intensity"]}'
        yield ""
    if "PHI_START" in h and "PHI_END" in h:
        try:
            phi = (float(h["PHI_START"]) + float(h["PHI_END"])) / 2
            yield f'Средний угол φ = {phi:g}°   ({h["PHI_START"]}° … {h["PHI_END"]}°)'
        except (TypeError, ValueError):
            yield "Не удалось определить средний угол φ."
    for key, label, unit in (
        ("TWOTHETA", "Угол детектора 2θ", "°"), ("DISTANCE", "Расстояние", " мм"),
        ("WAVELENGTH", "Длина волны", " Å"), ("PIXEL_LENGTH", "Ширина пикселя", " мкм"),
        ("PIXEL_HEIGHT", "Высота пикселя", " мкм"), ("TIME", "Экспозиция", " с"),
        ("CHI", "χ", "°"), ("OMEGA_START", "Начальный ω", "°"), ("OMEGA_END", "Конечный ω", "°"),
    ):
        if key in h:
            yield f"{label}   {h[key]}{unit}"
    if "CENTER_X" in h and "CENTER_Y" in h:
        yield f'Центр   ({h["CENTER_X"]}, {h["CENTER_Y"]})'
    yield "\nПолный заголовок доступен в JSON."


def _drx(result):
    frames = result["frames"]
    missing = result.get("missing_reflections", [])
    total = result["reflection_count"]
    yield f'Сопоставлено отражений   {total - len(missing)} из {total}'
    yield f'Кадров с отражениями   {sum(bool(f["points"]) for f in frames)} из {len(frames)}'
    if total > len(missing):
        yield f'Максимальная ошибка вектора   {result["max_vector_error_inverse_angstrom"]:.3g} Å⁻¹'
    if "intensity_mismatches" not in result:
        yield "Сверка интенсивностей отключена."
    else:
        count = len(result["intensity_mismatches"])
        yield f"Расхождений интенсивности   {count}"
        if count:
            yield "Проверьте поправки детектора и соответствие серии файлу DRX."
    if missing:
        yield f"\nБез кадра осталось отражений   {len(missing)}"
        for point in missing[:10]:
            yield f'№ {point["reflection"]}    φ = {point["phi"]:g}°'
    yield "\nКоординаты от верхнего левого пикселя (0, 0)"
    for frame in frames:
        if frame["points"]:
            yield f'\n{frame["image"]}    φ = {frame["phi"]:g}°'
            for p in frame["points"]:
                x, y = p["xy"]
                delta = f'   ≠   пиксель {p["pixel_intensity"]}' if "pixel_intensity" in p else ""
                yield f'№ {p["reflection"]}   ({x:g}, {y:g})   I = {p["intensity"]}{delta}'


def _percent(value):
    return "нет данных" if value is None else f"{value:.1%}".replace(".", ",")


def _evaluation(result):
    total = result["overall"]
    yield f'{SPLITS[result["split"]]}   ·   кадров {total["frames"]}   ·   отметок {total["points"]}'
    yield f'Порог {result["min_score"]:g}   ·   допуск {result["match_radius_px"]:g} пикс.'
    if not total["candidates_at_100"]:
        yield "Кандидатов нет. Проверьте порог оценки и радиус исключения центра."
    for limit in (25, 100):
        matched = total[f"matched_at_{limit}"]
        yield f'\nСреди первых {limit} кандидатов на кадр'
        yield f'Найдено отметок   {matched} из {total["points"]}   ({_percent(total[f"recall_at_{limit}"])})'
        yield f'Пропущено   {total["points"] - matched}'
        if total.get("complete_frames"):
            precision = total[f"precision_on_complete_frames_at_{limit}"]
            yield f'На полностью размеченных кадрах ({total["complete_frames"]})'
            yield f'Точность   {_percent(precision)}    Ложных меток   {total[f"false_positives_at_{limit}"]}'
    if not total.get("complete_frames"):
        yield "\nБез полной разметки нельзя оценить точность и число ложных срабатываний."
    yield "\nНайдено по сериям среди первых 25 и 100"
    for name, stats in result["experiments"].items():
        yield f'{name}    {stats["matched_at_25"]} и {stats["matched_at_100"]} из {stats["points"]}'
    if "frame_results" in result:
        yield "\nОшибки среди первых 100, отсчёт от (0, 0) слева сверху"
        for frame in result["frame_results"]:
            if frame["missed"] or frame.get("false_positives"):
                yield f'\n{frame["experiment"]} / {Path(frame["image"]).name}'
                for key, label in (("missed", "Пропуски"), ("false_positives", "Ложные метки")):
                    if frame.get(key):
                        points = "  ".join(f'({p["x"]:g}, {p["y"]:g})' for p in frame[key])
                        yield f"{label}   {points}"


def _lines(args, result):
    if args.command == "inspect":
        yield args.image.name
        yield from _frame_info(result)
    elif args.command == "inspect-drx":
        yield args.reference.name
        yield from _drx(result)
    elif args.command == "calibrate-offset":
        dx, dy = result["offset_mm"]
        yield f'Поправки для {args.image.name}'
        yield f"X = {dx:g} мм       Y = {dy:g} мм"
        yield f"Проверено точек   {len(args.point)}"
        yield "\nСохраните JSON и выберите его в параметрах поиска или при проверке и экспорте DRX для этой съёмки."
    elif args.command == "export-drx":
        yield f'Записано отражений   {result["reflections"]}'
        yield result["output"]
        yield "\nMVView → пиксель от (0, 0) слева сверху"
        for point in result["points"]:
            yield f'{point["mvview"]} → {point["xy"]}    I = {point["intensity"]}'
            yield "q = (" + ", ".join(f"{v:.7f}" for v in point["q"]) + ") Å⁻¹"
    elif args.command == "import-drx":
        series = result["series"]
        yield f'Серий   {len(series)}    Кадров в разметке   {sum(s["annotated_frames"] for s in series.values())}'
        yield result["manifest"]
        yield "\nВключены только кадры с отметками. Полнота разметки неизвестна."
        for name, stats in series.items():
            yield f'\n{name}   ·   {SPLITS[stats["split"]]}'
            yield f'С отметками   {stats["annotated_frames"]} из {stats["frames"]} кадров'
            if stats["missing_reflections"]:
                yield f'Без кадра пропущено отражений   {len(stats["missing_reflections"])}'
    elif args.command == "validate":
        yield f'Проверено кадров   {result["frames"]}    Точек   {result["points"]}'
        yield "Координаты в границах кадров. Серии не пересекаются между выборками.\n"
        for key, label in SPLITS.items():
            yield f'{label}   {result["frames_per_split"].get(key, 0)}'
    elif args.command == "train":
        yield f'Обработано кадров   {result["frames"]}    Фрагментов   {result["patches"]}'
        yield f'Эпох   {result["epochs"]}    Устройство   {result["device"]}'
        yield f'\nСохранены веса\n{result["checkpoint"]}'
        yield "\nПроверьте модель на отдельной серии в «Оценке модели»."
        yield "\nФункция потерь по эпохам"
        for epoch, loss in enumerate(result["training_loss"], 1):
            yield f"{epoch}    {loss:.6g}"
    elif args.command == "evaluate":
        yield from _evaluation(result)


def summary(args, result):
    lines = []
    for line in _lines(args, result):
        if len(lines) >= 500:
            lines.append("\nОстальные данные доступны в JSON.")
            break
        lines.append(line)
    return "\n".join(lines)
