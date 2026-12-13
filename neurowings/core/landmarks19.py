"""Геометрия крыла и обмен табличными разметками из 19 точек."""

import csv
import io
import math
import os
import re
import shutil
import tempfile
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .calculations import calculate_indices
from .tps_io import MIRRORED_TPS_COMMENT
from .licensing import require_tps19_write_access


Point = Tuple[float, float]
LANDMARK_19_COUNT = 19
LANDMARK_19_NAMES_RU = (
    "Дальний узел третьей кубитальной ячейки",
    "Средний узел третьей кубитальной ячейки",
    "Дальний верхний узел третьей кубитальной ячейки",
    "Ближний нижний узел третьей кубитальной ячейки",
    "Нижняя развилка дискоидальной ячейки",
    "Дальний узел второй кубитальной ячейки",
    "Ближний конец радиальной ячейки",
    "Нижний узел второй кубитальной ячейки",
    "Дальний верхний узел первой кубитальной ячейки",
    "Дальний узел дискоидальной ячейки",
    "Нижний узел поперечной жилки дискоидальной ячейки",
    "Развилка средней и кубитальной жилок",
    "Задний узел кубитальной жилки",
    "Ближняя отметка радиальной жилки у птеростигмы",
    "Ближний верхний узел первой кубитальной ячейки",
    "Ближняя развилка средней жилки",
    "Ближняя развилка радиальной жилки",
    "Ближний узел задней жилки",
    "Вершина радиальной ячейки",
)

# Нумерация рисунка IdentiFly: Nawrocka et al., doi:10.1007/s13592-017-0538-y.
# Порядок WingsDig P1-P8 сопоставлен с рисунками 1-3 (doi:10.52578/2305-9397-2025-2-5-207-217).
# Номера IdentiFly от единицы: 7/19 (ось радиальной ячейки), 3/6 (верхние
# развилки), 4/2/1 (отрезки кубитального индекса), 5 (нижняя развилка).
WINGSDIG8_IN_19PT = (6, 18, 2, 5, 3, 1, 0, 4)


def _shape_array(points, count=None) -> np.ndarray:
    coordinates = np.asarray(points, dtype=float)
    if (
        coordinates.ndim != 2 or coordinates.shape[1] != 2 or not len(coordinates)
        or (count is not None and len(coordinates) != count)
        or not np.isfinite(coordinates).all()
    ):
        raise ValueError("Ожидаются конечные пары координат X и Y в заданном количестве")
    return coordinates


def extract_8pt_from_19pt(points_19) -> List[Point]:
    points = _shape_array(points_19, LANDMARK_19_COUNT)
    return [tuple(map(float, points[index])) for index in WINGSDIG8_IN_19PT]


def _center_and_size(shape):
    centered = shape - shape.mean(axis=0)
    size = math.hypot(*centered.ravel())
    return centered, size


def centroid_size(shape: np.ndarray) -> float:
    """Корень из суммы квадратов расстояний от точек до их центра."""
    return _center_and_size(_shape_array(shape))[1]


def _unit_shape(shape):
    centered, size = _center_and_size(shape)
    if not 0 < size < math.inf:
        raise ValueError("Для выравнивания нужен ненулевой конечный размер крыла")
    return centered / size, size


def _rotate_to(shape, reference):
    left, _, right = np.linalg.svd(shape.T @ reference)
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    return shape @ (left @ right)


def procrustes_align_pair(shape, reference) -> np.ndarray:
    """Совместить фигуры переносом, масштабом и поворотом без отражения."""
    source = _shape_array(shape)
    target = _shape_array(reference, len(source))
    return _rotate_to(_unit_shape(source)[0], _unit_shape(target)[0])


def procrustes_superimpose(
    shapes: Sequence[Sequence[Point]], max_iter: int = 20, tol: float = 1e-7,
    *, reference=None,
) -> Dict[str, Any]:
    """Выровнять крылья и вернуть отклонения XY от единичного консенсуса.

    Передайте reference, чтобы применить консенсус обучающей выборки к новым
    крыльям. Без него базу для сравнения задаёт средняя форма текущей выборки.
    """
    if max_iter < 1 or not math.isfinite(tol) or tol <= 0:
        raise ValueError("Нужны положительные max_iter и tol")
    normalized = [_unit_shape(_shape_array(shape, LANDMARK_19_COUNT)) for shape in shapes]
    if not normalized:
        raise ValueError("Для выравнивания нужно хотя бы одно крыло")
    unit_shapes, sizes = zip(*normalized)
    if reference is None:
        consensus = unit_shapes[0]
        for _ in range(max_iter):
            aligned = np.array([_rotate_to(shape, consensus) for shape in unit_shapes])
            next_consensus, _ = _unit_shape(aligned.mean(axis=0))
            change = np.linalg.norm(next_consensus - consensus)
            consensus = next_consensus
            if change <= tol:
                break
    else:
        consensus, _ = _unit_shape(_shape_array(reference, LANDMARK_19_COUNT))

    aligned = np.array([_rotate_to(shape, consensus) for shape in unit_shapes])
    deviations = (aligned - consensus).reshape(len(aligned), -1)
    return {
        "aligned_shapes": aligned,
        "consensus_shape": consensus,
        "centroid_sizes": np.array(sizes),
        "procrustes_distances": np.linalg.norm(deviations, axis=1),
        "tangent_coords": deviations,
    }


def calculate_19pt_indices(points_19, invert_y_if_needed=False) -> Dict[str, float]:
    """Классические индексы и дополнительные промеры заданных узлов.

    PcI в этой схеме - отношение отрезков 2-8 и 6-10.
    RI - отношение плеч оси 7-19, разделённых проекцией точки 3.
    Длина и ширина измеряются по размаху точек вдоль и поперёк оси
    от ближней радиальной развилки (17) до вершины (19).
    """
    points = _shape_array(points_19, LANDMARK_19_COUNT)
    points_8 = extract_8pt_from_19pt(points)
    if invert_y_if_needed:
        points_8 = [(x, -y) for x, y in points_8]
    indices = calculate_indices(points_8)

    def distance(first, second):
        return math.dist(points[first - 1], points[second - 1])

    def ratio(numerator, denominator):
        return numerator / denominator if denominator > 0 else math.nan

    # Классические формулы используют ноль как запасное значение при делении на ноль.
    # В научном расчёте такой индекс является неопределённым.
    if distance(1, 2) <= 1e-12:
        indices["CI"] = math.nan
    if distance(3, 6) <= 1e-12:
        indices["HI"] = math.nan

    radial_axis = points[18] - points[6]
    radial_length = math.hypot(*radial_axis)
    radial_index = math.nan
    if radial_length > 0:
        projection = float((points[2] - points[6]) @ (radial_axis / radial_length))
        arm1, arm2 = abs(projection), abs(radial_length - projection)
        if min(arm1, arm2) > math.ulp(radial_length):
            radial_index = arm1 / arm2
    else:
        indices["DsA"] = math.nan

    axis = points[18] - points[16]
    axis_length = math.hypot(*axis)
    length = width = math.nan
    if axis_length > 0:
        longitudinal = axis / axis_length
        transverse = np.array([-longitudinal[1], longitudinal[0]])
        relative = points - points[16]
        length = float(np.ptp(relative @ longitudinal))
        width = float(np.ptp(relative @ transverse))

    measurements = {
        **indices,
        "precubital_index": ratio(distance(2, 8), distance(6, 10)),
        "radial_index": radial_index,
        "wing_length_px": length,
        "wing_width_px": width,
        "aspect_ratio": ratio(length, width),
    }
    measurements["is_valid"] = all(math.isfinite(value) for value in measurements.values())
    return measurements


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1251")


def _tps_image_name(line):
    key, sep, value = line.partition("=")
    if sep and key.strip().upper() == "IMAGE":
        return PureWindowsPath(value.strip().strip('"')).name.casefold()
    return ""


def tps_image_names(path):
    """Прочитать имена сканов из всех блоков TPS без изменения файла."""
    return {name for line in _read_text(path).splitlines() if (name := _tps_image_name(line))}


def _number(field: str) -> float:
    value = float(field.replace(",", "."))
    if not math.isfinite(value):
        raise ValueError("Координата должна быть конечным числом")
    return value


def _record(points, id_=None, image=""):
    return {"points_19": points, "points_8": extract_8pt_from_19pt(points),
            "id": id_, "image": image}


def _tps_blocks(tps_path):
    lines = [line.strip() for line in _read_text(Path(tps_path)).splitlines() if line.strip()]
    start = 0
    while start < len(lines):
        key, separator, value = lines[start].partition("=")
        start += 1
        if key.strip().upper() != "LM" or not separator:
            continue
        count = int(value)
        if count < 0 or count > len(lines) - start:
            raise ValueError("TPS: неверное число координат в блоке LM")
        coords = [line.split() for line in lines[start:start + count]]
        if any(len(pair) != 2 for pair in coords):
            raise ValueError("TPS: ожидается пара координат в каждой строке блока LM")
        start += count
        footer = {}
        footer_lines = []
        while start < len(lines):
            line = lines[start]
            key, _, value = line.partition("=")
            key = key.strip().upper()
            if key == "LM":
                break
            if key in ("ID", "IMAGE") and "=" in line:
                footer[key] = value.strip()
            footer_lines.append(line)
            start += 1
        yield count, coords, footer, footer_lines


def inspect_tps_landmarks(tps_path) -> Dict[str, Any]:
    """Показать размер первого блока, число блоков и поля заголовка TPS."""
    blocks = list(_tps_blocks(tps_path))
    fields = [value for _, coords, _, _ in blocks for pair in coords for value in pair]
    return {
        "landmark_count": blocks[0][0] if blocks else None,
        "blocks": len(blocks),
        "decimal_sep": "," if any("," in value for value in fields)
        and not any("." in value for value in fields) else ".",
        "has_id": any("ID" in footer for _, _, footer, _ in blocks),
        "extra_footer": [line for _, _, _, lines in blocks for line in lines
                         if line.partition("=")[0].strip().upper() not in ("ID", "IMAGE")],
    }


def load_tps19(
    tps_path, image_height: Optional[int] = None, *, invert_y_to_screen: bool = False,
    block_footers=None,
) -> List[Dict[str, Any]]:
    """Разбить TPS на крылья. По умолчанию Y растёт вверх (y_origin='bottom').

    С высотой возвращает height - Y, с invert_y_to_screen без высоты - просто -Y.
    В обоих случаях y_origin='top', для расчёта индексов нужно обратить Y.
    """
    screen = image_height is not None or invert_y_to_screen
    records = []
    for block, (count, coords, footer, lines) in enumerate(_tps_blocks(tps_path)):
        if block_footers is not None:
            block_footers.append(lines)
        if count == 0:
            continue
        if count % LANDMARK_19_COUNT:
            raise ValueError("TPS: LM должен быть кратным 19")
        points = [(_number(x), _number(y)) for x, y in coords]
        if screen:
            points = [(x, (image_height or 0) - y) for x, y in points]
        for offset in range(0, count, LANDMARK_19_COUNT):
            record = _record(
                points[offset:offset + LANDMARK_19_COUNT],
                footer.get("ID"), footer.get("IMAGE", ""),
            )
            record["y_origin"] = "top" if screen else "bottom"
            record["is_mirrored"] = MIRRORED_TPS_COMMENT in lines
            if block_footers is not None:
                record["tps19_block"] = block
            records.append(record)
    return records


def _atomic_write(path, content, create_backup, encoding="utf-8", *, check_access=None):
    if check_access is not None:
        check_access()
    path = Path(path)
    temporary = backup_tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="wb") as stream:
            temporary = Path(stream.name)
            stream.write(content.encode(encoding))
            stream.flush()
            os.fsync(stream.fileno())

        if create_backup and path.exists():
            backup = path.with_name(path.name + ".bak")
            if not os.path.lexists(backup):
                if check_access is not None:
                    check_access()
                with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                    backup_tmp = Path(stream.name)
                shutil.copy2(path, backup_tmp)
                if check_access is not None:
                    check_access()
                try:
                    os.link(backup_tmp, backup)
                except FileExistsError:
                    pass

        if check_access is not None:
            check_access()
        os.replace(temporary, path)
    finally:
        for item in (temporary, backup_tmp):
            if item is not None:
                item.unlink(missing_ok=True)
    return path


def _export_fields(record, image_height):
    if isinstance(record, dict):
        points, origin = record["points_19"], record.get("y_origin")
        id_, image = record.get("id"), record.get("image")
    else:
        points, origin, id_, image = record, None, None, None
    points = _shape_array(points, LANDMARK_19_COUNT)
    if origin == "top" or (image_height is not None and origin != "bottom"):
        points = points.copy()
        points[:, 1] = (image_height or 0) - points[:, 1]
        if not np.isfinite(points[:, 1]).all():
            raise ValueError("Координата Y должна быть конечной")
    return points, id_, image


def _text_field(value):
    return "" if value is None else str(value)


def save_tps19(
    wings_19, tps_path, image_name="", image_height: Optional[int] = None,
    decimal_sep=".", create_backup=False, source_format=None, *, is_mirrored=False,
) -> Path:
    """Записать крылья в исходных блоках TPS или создать блок LM=19 для каждого."""
    if decimal_sep not in (".", ","):
        raise ValueError("TPS: десятичный разделитель должен быть точкой или запятой")
    fmt = source_format or {}
    if not isinstance(fmt, dict):
        raise ValueError("TPS: неверное описание исходного формата")
    encoding = fmt.get("encoding", "utf-8")
    newline = fmt.get("newline", "\n")
    if encoding not in ("utf-8", "utf-8-sig", "cp1251") or newline not in ("\n", "\r\n", "\r"):
        raise ValueError("TPS: неверный формат текста")
    # Сохраняем поля каждого блока, включая пустые LM=0 и блоки из нескольких крыльев.
    footers = fmt.get("footers", [])
    if not isinstance(footers, list) or not all(
        isinstance(footer, list) and all(isinstance(line, str) and len(line.splitlines()) == 1 for line in footer)
        for footer in footers
    ):
        raise ValueError("TPS: неверные строки описания блока")
    blocks = [([], footer) for footer in footers]
    original_blocks = len(blocks)
    for index, record in enumerate(wings_19):
        points, id_, image = _export_fields(record, image_height)
        image = _text_field(image or image_name)
        id_ = _text_field(index if id_ is None else id_)
        if any(char in value for value in (image, id_) for char in ("\n", "\r")):
            raise ValueError("TPS: IMAGE и ID должны занимать одну строку")
        block = record.get("tps19_block") if isinstance(record, dict) else None
        if block is None:
            coordinates = []
            blocks.append((coordinates, [f"IMAGE={image}", f"ID={id_}"]))
        elif isinstance(block, int) and 0 <= block < original_blocks:
            coordinates = blocks[block][0]
        else:
            raise ValueError("TPS: неизвестный блок крыла")
        for x, y in points:
            coordinates.append(f"{x:.17g} {y:.17g}".replace(".", decimal_sep))
    lines = []
    for coordinates, footer in blocks or [([], [])]:
        footer = [line for line in footer if line != MIRRORED_TPS_COMMENT]
        if fmt.get("scan_name") and image_name != fmt["scan_name"]:
            old_name = fmt["scan_name"].casefold()
            old_names = {old_name, Path(old_name).stem}
            footer = [f"IMAGE={image_name}" if _tps_image_name(line) in old_names else line for line in footer]
        if is_mirrored:
            footer.append(MIRRORED_TPS_COMMENT)
        lines.extend([f"LM={len(coordinates)}", *coordinates, *footer])
    return _atomic_write(tps_path, newline.join(lines) + newline, create_backup, encoding,
                         check_access=require_tps19_write_access)


_COORD_COLUMNS = tuple(f"{axis}{i}" for i in range(1, 20) for axis in "xy")
_ZERO_BASED_COLUMNS = tuple(f"{axis}{i}" for i in range(19) for axis in "xy")
_DELIMITERS = (";", ",", "\t")


def _coordinate_table(content):
    for delimiter in (*_DELIMITERS, " "):
        rows = csv.reader(io.StringIO(content, newline=""), delimiter=delimiter,
                          skipinitialspace=delimiter == " ")
        header = next((row for row in rows if any(field.strip() for field in row)
                       and not row[0].lstrip().startswith("#")), [])
        names = [field.strip().lower().replace("_", "") for field in header]
        columns = next((columns for columns in (_ZERO_BASED_COLUMNS, _COORD_COLUMNS)
                        if set(columns).issubset(names)), None)
        if columns is not None:
            break
    else:
        return None

    if len(names) != len(set(names)):
        raise ValueError("CSV: имена колонок повторяются")
    records = []
    for row in rows:
        if not row or not any(field.strip() for field in row) or row[0].lstrip().startswith("#"):
            continue
        if len(row) != len(names):
            raise ValueError(f"CSV: неверное число полей в строке {rows.line_num}")
        values = dict(zip(names, row))
        coords = [_number(values[name]) for name in columns]
        points = list(zip(coords[::2], coords[1::2]))
        image = next((values[key] for key in ("file", "image", "name", "filename")
                      if values.get(key)), "")
        records.append(_record(points, values.get("id") or None, image))
    return records


def load_identifly_csv(csv_path) -> List[Dict[str, Any]]:
    """Прочитать таблицу с индексами точек от 0 или 1, либо строки без шапки."""
    return load_drawwing_dw(csv_path)


def save_identifly_csv(records, csv_path, delimiter=";", create_backup=False, image_height=None) -> Path:
    """Записать таблицу IdentiFly с чередующимися колонками X и Y."""
    if delimiter not in _DELIMITERS:
        raise ValueError("CSV: поддерживаются точка с запятой, запятая и табуляция")
    output = io.StringIO(newline="")
    writer = csv.writer(output, delimiter=delimiter, lineterminator="\r\n")
    writer.writerow(("file", "id", *_COORD_COLUMNS))
    for record in records:
        points, id_, image = _export_fields(record, image_height)
        writer.writerow((image, id_, *points.ravel()))
    return _atomic_write(csv_path, output.getvalue(), create_backup)


def _dw_coordinates(fields):
    if len(fields) == 38:
        return [_number(value) for value in fields]
    if len(fields) == 19:
        coords = []
        for field in fields:
            pair = field.strip().strip("()[]").replace(";", " ").split()
            if len(pair) == 1:
                pair = pair[0].split(",")
            if len(pair) != 2:
                raise ValueError("DrawWing: каждая пара должна содержать X и Y")
            coords.extend(_number(value) for value in pair)
        return coords
    raise ValueError("DrawWing: ожидаются 19 пар или 38 координат")


def _read_coordinate_rows(content):
    table = _coordinate_table(content)
    if table is not None:
        return table
    records = []
    for line_number, line in enumerate(content.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        for delimiter in ("\t", ";", " ", ","):
            name, *fields = next(csv.reader([line], delimiter=delimiter, skipinitialspace=True))
            if len(fields) == 1:
                fields = fields[0].split()
            try:
                coords = _dw_coordinates(fields)
            except ValueError:
                continue
            break
        else:
            raise ValueError(f"Строка {line_number}: нужны имя и 19 пар координат "
                             "или заголовок x0/y0 ... x18/y18 либо x1/y1 ... x19/y19")
        records.append(_record(list(zip(coords[::2], coords[1::2])), image=name))
    return records


def _identifly_png_record(value, path, width, height):
    """IdentiFly пишет в PNG экранные координаты, в CSV отсчёт Y идёт снизу."""
    fields = {}
    for item in value.split(";"):
        name, sep, raw = item.partition(":")
        key = name.strip().casefold()
        if sep and key in ("landmarks", "resolution"):
            if key in fields:
                raise ValueError(f"IdentiFly: повторяется поле {key}")
            fields[key] = raw.strip()
    if "landmarks" not in fields:
        return None
    tokens = fields["landmarks"].split()
    if len(tokens) != 38:
        raise ValueError("IdentiFly: ожидаются 19 пар координат в блоке landmarks")
    coords = [_number(token) for token in tokens]
    points = []
    for x, y in zip(coords[::2], coords[1::2]):
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("IdentiFly: точка за пределами снимка")
        points.append((x, height - y))
    record = _record(points, image=path.name)
    if fields.get("resolution"):
        # В метаданных хранится число пикселей на метр.
        resolution = _number(fields["resolution"])
        if resolution > 0:
            record["dpi"] = resolution * 0.0254
    return record


def _load_drawwing_png(path):
    from PIL import Image

    with Image.open(path) as image:
        image.load()  # В PNG текстовые блоки могут идти после пикселей.
        for key, value in image.info.items():
            if key.casefold() == "identifly" and isinstance(value, str):
                embedded = _identifly_png_record(value, path, image.width, image.height)
                if embedded is not None:
                    return [embedded], [path]
        for key, value in image.info.items():
            if not isinstance(value, str):
                continue
            if key.casefold() not in ("landmarks", "coordinates", "drawwing", "identifly",
                                      "description", "comment"):
                continue
            try:
                records = _read_coordinate_rows(value)
                if records:
                    return records, [path]
            except ValueError:
                pass
            # Отдельный текстовый блок может хранить только пары X/Y.
            fields = re.split(r"[\s,;()\[\]]+", value.strip())
            fields = [field for field in fields if field]
            try:
                coords = _dw_coordinates(fields)
            except ValueError:
                continue
            return [_record(list(zip(coords[::2], coords[1::2])), image=path.name)], [path]

    stems = [path.stem]
    if path.stem.lower().endswith(".dw"):
        stems.append(path.stem[:-3])
    names = {f"{stem}{suffix}".casefold() for stem in stems for suffix in (".dw", ".txt", ".csv")}
    if len(stems) == 2:
        names.add(path.stem.casefold())
    for neighbor in sorted(path.parent.iterdir()):
        if neighbor.name.casefold() in names and neighbor.is_file():
            records = _read_coordinate_rows(_read_text(neighbor))
            if records:
                return records, [path, neighbor]
    return [], [path]


def drawwing_source_paths(path) -> List[Path]:
    """Вернуть источники разметки в порядке чтения, включая внешнюю таблицу PNG."""
    path = Path(path)
    if path.suffix.lower() == ".png":
        _, sources = _load_drawwing_png(path)
        return sources
    return [path]


def load_drawwing_dw(dw_path) -> List[Dict[str, Any]]:
    """Прочитать таблицу DrawWing или разметку из текстового блока PNG."""
    path = Path(dw_path)
    if path.suffix.lower() == ".png":
        records, _ = _load_drawwing_png(path)
        if not records:
            raise ValueError("Файл .dw.png является изображением; для импорта координат выберите "
                             "экспортированную таблицу .txt/.csv/.dw из DrawWing/IdentiFly")
        return records
    return _read_coordinate_rows(_read_text(path))


def save_drawwing_dw(records, dw_path, create_backup=False, image_height=None) -> Path:
    """Записать имя и 38 координат с табуляцией между полями."""
    output = io.StringIO(newline="")
    writer = csv.writer(output, delimiter="\t", lineterminator="\r\n")
    for index, record in enumerate(records):
        points, id_, image = _export_fields(record, image_height)
        name = _text_field(image or (id_ if id_ is not None else index))
        if "\n" in name or "\r" in name or name.lstrip().startswith("#"):
            raise ValueError("DrawWing: нужно имя в одной строке без начального #")
        writer.writerow((name, *points.ravel()))
    return _atomic_write(dw_path, output.getvalue(), create_backup)
