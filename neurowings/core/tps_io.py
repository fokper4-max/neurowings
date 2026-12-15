"""Чтение и сохранение разметки в формате TPSDig2/WingsDig."""
from contextlib import suppress
from pathlib import Path
import ctypes
import errno
import hashlib
import math, os, tempfile
import stat
import sys
import numpy as np
from .data_models import Wing, WingPoint
from .image_io import image_size
from .image_orientation import backup_once
from .licensing import require_tps19_write_access

try:
    import fcntl
except ImportError:
    fcntl = None


MIRRORED_TPS_COMMENT = "COMMENT=NeuroWings:is_mirrored=1"
_TPS_CHANGED = "Файл TPS был изменён извне во время сохранения"


def inspect_tps_format(tps_path):
    """Определить формат существующего .tps без изменения файла (разделитель, ID=0, доп. строки)."""
    try:
        raw = Path(tps_path).read_bytes()
    except FileNotFoundError:
        raw = b""
    return _inspect_tps_bytes(raw)


def _inspect_tps_bytes(raw: bytes):
    encoding = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
    try:
        text = raw.decode(encoding)
    except UnicodeDecodeError:
        encoding = "cp1251"
        text = raw.decode(encoding, errors="ignore")
    info = _inspect_tps_lines([line.strip() for line in text.splitlines() if line.strip()])
    info["encoding"] = "cp1251" if raw.isascii() else encoding
    return info


def _inspect_tps_lines(lines):
    info = {
        "decimal_sep": ",",
        "has_id0": False,
        "id_line": None,
        "has_dot_coords": False,
        "has_comma_coords": False,
        "extra_footer": [],
    }
    counts = []
    i = 0
    extra = []
    while i < len(lines):
        up = lines[i].upper()
        if up.startswith("LM="):
            try:
                cnt = int(lines[i].split("=", 1)[1])
            except ValueError:
                i += 1
                continue
            if cnt > 100000:
                raise ValueError("TPS: слишком много координат в блоке LM")
            counts.append(cnt)
            i += 1
            for _ in range(max(0, cnt)):
                if i >= len(lines):
                    break
                for tok in lines[i].split():
                    if "." in tok:
                        info["has_dot_coords"] = True
                    elif "," in tok:
                        info["has_comma_coords"] = True
                i += 1
            while i < len(lines) and not lines[i].upper().startswith("LM="):
                ln = lines[i]
                lu = ln.upper()
                if lu.startswith("ID="):
                    if info["id_line"] is None:
                        info["id_line"] = ln
                    info["has_id0"] |= lu == "ID=0"
                elif not lu.startswith("IMAGE="):
                    extra.append(ln)
                i += 1
            continue
        i += 1
    if info["has_dot_coords"] and not info["has_comma_coords"]:
        info["decimal_sep"] = "."
    elif info["has_comma_coords"] and not info["has_dot_coords"]:
        info["decimal_sep"] = ","
    elif info["has_dot_coords"]:
        info["decimal_sep"] = "."
    info["extra_footer"] = extra
    info["landmark_mode"] = _grouped_landmark_count(lines, counts)
    return info


def _load_tps8_wings(lines, height):
    wings=[]; i=0
    found_block = False
    while i < len(lines):
        if not lines[i].upper().startswith('LM='):
            i+=1; continue
        found_block = True
        count=int(lines[i].split('=',1)[1]); i+=1
        if count < 0 or count % 8 or count > 100000: raise ValueError('TPS: LM должен быть неотрицательным кратным 8')
        points=[]
        for _ in range(count):
            if i >= len(lines): raise ValueError('TPS: недостаточно координат')
            fields=lines[i].replace(',','.').split(); i+=1
            if len(fields)!=2: raise ValueError('TPS: повреждённая строка координат')
            x,y=map(float,fields)
            if not math.isfinite(x) or not math.isfinite(y): raise ValueError('TPS: недопустимые координаты')
            points.append(WingPoint(x,height-y))
        while i<len(lines) and not lines[i].upper().startswith('LM='):
            i+=1
        wings.extend(
            Wing(
                points=[WingPoint(p.x, p.y) for p in points[j:j+8]],
                points_gt=[WingPoint(p.x, p.y) for p in points[j:j+8]],
                point_sources=['gt'] * 8,
            )
            for j in range(0, count, 8)
        )
    if not found_block:
        raise ValueError("TPS: отсутствует строка LM=")
    return wings


def _layout_structure_score(coordinates, steps, group_size):
    chunks = coordinates.reshape(-1, group_size, 2)
    # Последний шаг каждой строки ведёт к следующему крылу.
    step_rows = steps.reshape(-1, group_size)
    inner = step_rows[:, :-1]
    boundary_mean = step_rows[:-1, -1].mean()
    inner_mean = inner.mean()
    # Ограничиваем влияние одного скачка: (ratio - 1) / (ratio + 1).
    total = boundary_mean + inner_mean
    jump = (boundary_mean - inner_mean) / total if total else 0.0

    offsets = chunks - chunks.mean(axis=1, keepdims=True)
    radii = np.sqrt(np.square(offsets).sum(axis=2).mean(axis=1))
    upper_radius = np.percentile(radii, 90)
    compactness = np.median(radii) / upper_radius if upper_radius else 0.0

    means = inner.mean(axis=1, keepdims=True)
    profiles = np.divide(inner, means, out=np.zeros_like(inner), where=means > 0)
    variance = profiles.var()
    periodicity = 1.0 - profiles.var(axis=0).mean() / variance if variance > 1e-9 else 0.0
    return periodicity + jump + 0.5 * compactness


def _grouped_landmark_count(lines, counts):
    non_zero = [count for count in counts if count > 0]
    if any(count % 19 == 0 and count % 8 for count in non_zero):
        return 19
    if not non_zero or not all(count % 152 == 0 for count in non_zero):
        return 8

    from .calculations import measure_kausche_angle
    from .landmarks19 import extract_8pt_from_19pt

    def wing_score(points):
        if len(set(points)) != 8:
            return 0.0
        angle = measure_kausche_angle(points)
        if angle is None or angle >= 178:
            return 0.0
        return max(0.0, 1.0 - abs(angle - 151) / 35)

    scores = {8: 0.0, 19: 0.0}
    starts = (i + 1 for i, line in enumerate(lines) if line.upper().startswith("LM="))
    for start, count in zip(starts, counts):
        if count == 0:
            continue
        block = lines[start:start + count]
        if len(block) != count:
            raise ValueError("TPS: недостаточно координат")
        points = [tuple(map(float, line.replace(",", ".").split())) for line in block]
        if any(len(point) != 2 or not all(map(math.isfinite, point)) for point in points):
            raise ValueError("TPS: повреждённая строка координат")
        coordinates = np.asarray(points)
        # Единый масштаб сохраняет отношения и защищает квадрат радиуса от переполнения.
        scale = np.abs(coordinates).max()
        if scale:
            coordinates = coordinates / scale
        dx, dy = np.diff(coordinates, axis=0).T
        steps = np.append(np.hypot(dx, dy), 0.0)  # Заполнитель после последней точки.
        for group_size in scores:
            chunks = (points[i:i + group_size] for i in range(0, count, group_size))
            if group_size == 19:
                chunks = map(extract_8pt_from_19pt, chunks)
            angle_score = sum(map(wing_score, chunks)) / (count // group_size)
            structure = _layout_structure_score(coordinates, steps, group_size)
            scores[group_size] += count * (structure + 0.25 * angle_score)
    # По умолчанию оставляем 8 точек. Угол помогает только при близких оценках структуры.
    return 19 if scores[19] - scores[8] > 0.1 * sum(non_zero) else 8


def load_tps_into_image(img_data, tps_path):
    path = Path(tps_path)
    if not path.exists():
        return
    width, height = (img_data.width, img_data.height) if img_data.height else image_size(img_data.path)
    raw = path.read_bytes()
    encoding = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
    try:
        text = raw.decode(encoding)
    except UnicodeDecodeError:
        encoding = "cp1251"
        text = raw.decode(encoding)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    fmt = _inspect_tps_lines(lines)
    landmark_mode = fmt["landmark_mode"]
    if landmark_mode == 19:
        from .landmarks19 import load_tps19

        footers = []
        wings = [
            Wing(
                points=[WingPoint(x, y) for x, y in record["points_8"]],
                points_gt=[WingPoint(x, y) for x, y in record["points_8"]],
                point_sources=["gt"] * 8,
                points_19=[WingPoint(x, y) for x, y in record["points_19"]],
                tps19_block=record["tps19_block"],
                y_origin=record["y_origin"],
            )
            for record in load_tps19(path, image_height=height, block_footers=footers)
        ]
        newline = "\r\n" if "\r\n" in text else "\r" if "\r" in text else "\n"
        img_data.tps19_format = {"encoding": encoding, "newline": newline, "footers": footers,
                                 "scan_name": img_data.path.name}
    else:
        wings = _load_tps8_wings(lines, height)

    img_data.is_mirrored = MIRRORED_TPS_COMMENT in lines
    for idx, wing in enumerate(wings):
        wing.external_tps_row = idx
        wing.is_mirrored = img_data.is_mirrored
    img_data.width = width
    img_data.height = height
    img_data.wings = wings
    img_data.landmark_mode = landmark_mode
    if hasattr(img_data, "tps_decimal_sep"):
        img_data.tps_decimal_sep = fmt["decimal_sep"]
    if hasattr(img_data, "tps_extra_footer"):
        img_data.tps_extra_footer = list(fmt["extra_footer"])
    if hasattr(img_data, "tps_id_line"):
        img_data.tps_id_line = fmt["id_line"]


def save_tps_from_image(
    img_data,
    tps_path,
    integer_pixels=True,
    decimal_sep=None,
    extra_footer=None,
    create_backup=False,
    *,
    expected_fingerprint=None,
):
    path = Path(tps_path)
    if getattr(img_data, "landmark_mode", 8) == 19:
        from .landmarks19 import save_tps19

        exported = [wing for wing in img_data.wings if wing.is_enabled and not wing.template_points_pending]
        if any(len(wing.points_19) != 19 for wing in exported):
            raise ValueError("Для записи в TPS нужны все 19 точек каждого крыла.")
        records = [
            {"points_19": [(point.x, point.y) for point in wing.points_19],
             "y_origin": getattr(wing, "y_origin", None),
             "tps19_block": wing.tps19_block, "id": getattr(wing, "landmark_id", None)}
            for wing in exported
        ]
        if expected_fingerprint is not None:
            try:
                current_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            except FileNotFoundError:
                raise OSError(_TPS_CHANGED) from None
            if current_hash != expected_fingerprint:
                raise OSError(_TPS_CHANGED)
        save_tps19(records, tps_path, image_name=img_data.path.name, image_height=img_data.height,
                   decimal_sep=decimal_sep or img_data.tps_decimal_sep, create_backup=create_backup,
                   source_format=img_data.tps19_format, is_mirrored=img_data.is_mirrored)
        return
    try:
        fd = os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0))
    except FileNotFoundError:
        if expected_fingerprint is not None:
            raise OSError(_TPS_CHANGED) from None
        payload = _tps8_payload(img_data, integer_pixels, decimal_sep, extra_footer, None)
        _publish_new_tps(path, payload)
        return

    temp = None
    try:
        _lock_fd(fd)
        initial = os.fstat(fd)
        _verify_tps_identity(path, initial)
        raw = _read_tps_fd(fd)
        if expected_fingerprint is not None and hashlib.sha256(raw).hexdigest() != expected_fingerprint:
            raise OSError(_TPS_CHANGED)
        existing_fmt = _inspect_tps_bytes(raw)
        replaces_tps19 = existing_fmt["landmark_mode"] == 19
        if replaces_tps19:
            require_tps19_write_access()
        if create_backup:
            backup = backup_once(path, raw=raw, check_access=require_tps19_write_access if replaces_tps19 else None)
            if os.path.samestat(backup.lstat(), initial):
                raise OSError("TPS и его резервная копия указывают на один файл")

        payload = _tps8_payload(img_data, integer_pixels, decimal_sep, extra_footer, existing_fmt)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".tmp",
                                         mode="wb", delete=False) as staged:
            temp = Path(staged.name)
            staged.write(payload)
            staged.flush()
            if hasattr(os, "fchmod"):
                os.fchmod(staged.fileno(), stat.S_IMODE(initial.st_mode))
            os.fsync(staged.fileno())

        # Проверяем отложенные ошибки записи исходного файла, не меняя его байты.
        _write_and_sync(fd, b"")
        # Windows не разрешает замену при открытом дескрипторе. На POSIX держим
        # блокировку исходного файла до завершения замены.
        if sys.platform == "win32":
            os.close(fd)
            fd = None
            try:
                current_raw = path.read_bytes()
            except FileNotFoundError:
                raise OSError(_TPS_CHANGED) from None
        else:
            current_raw = _read_tps_fd(fd)
        if current_raw != raw:
            _check_conflicting_tps(path, current_raw)
            raise OSError(_TPS_CHANGED)
        if replaces_tps19:
            require_tps19_write_access()

        _verify_tps_identity(path, initial)
        os.replace(temp, path)
        temp = None
    finally:
        try:
            if fd is not None:
                _unlock_fd(fd)
                os.close(fd)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


def _lock_fd(fd):
    if fcntl is not None:
        with suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_EX)


def _unlock_fd(fd):
    if fcntl is not None:
        with suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)


def _check_conflicting_tps(path, raw=None):
    if raw is None:
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return
    try:
        fmt = _inspect_tps_bytes(raw)
    except ValueError:
        # Сохранение прервётся и для повреждённого файла.
        return
    if fmt["landmark_mode"] == 19:
        require_tps19_write_access()


def _verify_tps_identity(path, initial):
    try:
        current = os.lstat(path)
    except FileNotFoundError:
        current = None
    if current is None or not os.path.samestat(current, initial):
        _check_conflicting_tps(path)
        raise OSError(_TPS_CHANGED)
    return current


def _read_tps_fd(fd):
    os.lseek(fd, 0, os.SEEK_SET)
    with os.fdopen(fd, "rb", closefd=False) as source:
        return source.read()


def _write_and_sync(fd, payload):
    remaining = memoryview(payload)
    while remaining:
        written = os.write(fd, remaining)
        if written == 0:
            raise OSError("Не удалось записать все байты TPS")
        remaining = remaining[written:]
    os.fsync(fd)


def _rename_noreplace(src, dst):
    """Опубликовать готовый файл. Вернуть False, если операция недоступна."""
    if sys.platform == "win32":
        # На Windows rename отказывается заменять уже занятое имя.
        os.rename(src, dst)
        return True
    if sys.platform not in ("darwin", "linux"):
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        if sys.platform == "darwin":
            rename = libc.renamex_np
            rename.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
            args = (os.fsencode(src), os.fsencode(dst), 0x00000004)  # RENAME_EXCL
        else:
            rename = libc.renameat2
            rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
            at_fdcwd = -100
            args = (at_fdcwd, os.fsencode(src), at_fdcwd, os.fsencode(dst), 1)  # RENAME_NOREPLACE
    except (AttributeError, OSError):
        return False
    rename.restype = ctypes.c_int
    if rename(*args) == 0:
        return True
    error = ctypes.get_errno()
    if error in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL):
        return False
    raise OSError(error, os.strerror(error), dst)


def _publish_new_tps(path, payload):
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        try:
            _write_and_sync(fd, payload)
        finally:
            os.close(fd)
        try:
            os.link(temp, path)
            return
        except FileExistsError:
            _check_conflicting_tps(path)
            raise
        except OSError:
            pass

        try:
            if _rename_noreplace(temp, path):
                temp = None  # Временное имя уже освободилось.
                return
            flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_BINARY", 0)
            fd = os.open(path, flags, 0o666)
        except FileExistsError:
            _check_conflicting_tps(path)
            raise
        try:
            _lock_fd(fd)
            initial = os.fstat(fd)
            if initial.st_size != 0:
                _check_conflicting_tps(path, _read_tps_fd(fd))
                raise OSError(_TPS_CHANGED)
            _write_and_sync(fd, payload)
            _verify_tps_identity(path, initial)
        finally:
            _unlock_fd(fd)
            os.close(fd)
    finally:
        if temp is not None:
            Path(temp).unlink(missing_ok=True)


def _tps8_payload(img_data, integer_pixels, decimal_sep, extra_footer, existing_fmt):
    if decimal_sep in (".", ","):
        eff_sep = decimal_sep
    elif existing_fmt is not None and existing_fmt.get("has_dot_coords") and not existing_fmt.get("has_comma_coords"):
        eff_sep = "."
    else:
        eff_sep = "." if getattr(img_data, "tps_decimal_sep", ",") == "." else ","

    eff_extra = list(extra_footer) if extra_footer is not None else list(getattr(img_data, "tps_extra_footer", []) or [])
    if not eff_extra and existing_fmt is not None and existing_fmt.get("extra_footer"):
        eff_extra = list(existing_fmt["extra_footer"])

    enabled_wings = [w for w in img_data.wings if w.is_enabled and not w.template_points_pending]
    lines=[f'LM={len(enabled_wings)*8}']
    for wing in enabled_wings:
        points=wing.get_active_points()
        if len(points)!=8: raise ValueError('TPS: требуется 8 точек на крыло')
        for x,y in points:
            if not math.isfinite(x) or not math.isfinite(y): raise ValueError('TPS: недопустимые координаты')
            y_tps=img_data.height-y
            if integer_pixels:
                x_out=float(int(round(x)))
                y_out=float(int(round(y_tps)))
            else:
                x_out=float(x)
                y_out=float(y_tps)
            coord_line = f'{x_out:.5f} {y_out:.5f}'
            if eff_sep == ",":
                coord_line = coord_line.replace('.', ',')
            lines.append(coord_line)
    lines.append(f'IMAGE={img_data.path.name}')
    id_line = existing_fmt.get("id_line") if existing_fmt is not None else None
    id_line = id_line or getattr(img_data, "tps_id_line", None)
    if id_line:
        lines.append(id_line)
    elif eff_sep == ",":
        lines.append("ID=0")
    for extra_ln in eff_extra:
        if extra_ln and extra_ln != MIRRORED_TPS_COMMENT and extra_ln not in lines:
            lines.append(extra_ln)
    if img_data.is_mirrored:
        lines.append(MIRRORED_TPS_COMMENT)
    text='\r\n'.join(lines)+'\r\n'
    try:
        return text.encode((existing_fmt or {}).get("encoding", "cp1251"))
    except UnicodeEncodeError:
        return text.encode("utf-8")
