"""Локальные примеры, явно проверенные пользователем. При открытии скана не вызывается."""

from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import stat

from PIL import Image

from .constants import ALLOWED_IMAGE_EXTENSIONS, APP_VERSION
from .data_models import Wing, WingPoint
from .project_io import scan_unchanged


@dataclass(frozen=True)
class CorrectionResult:
    added: int
    duplicates: int
    skipped: int
    path: Path


_APP_ID = int.from_bytes(b"NWC8", "big")
_VERSION = 1
_SCHEMA = (
    """CREATE TABLE scans (
        sha256 TEXT PRIMARY KEY NOT NULL,
        original BLOB NOT NULL,
        width INTEGER NOT NULL, height INTEGER NOT NULL,
        exif_orientation INTEGER NOT NULL,
        group_code TEXT NOT NULL, caste TEXT NOT NULL
    )""",
    """CREATE TABLE corrections (
        id INTEGER PRIMARY KEY,
        scan_sha256 TEXT NOT NULL REFERENCES scans(sha256),
        wing_number INTEGER NOT NULL,
        active_points TEXT NOT NULL, point_sources TEXT NOT NULL,
        automatic_points TEXT, auto_source TEXT, manual_mask TEXT NOT NULL,
        p4_style TEXT NOT NULL, p4_anchor TEXT,
        mirrored INTEGER NOT NULL, recovery_method TEXT NOT NULL,
        confirmed INTEGER NOT NULL CHECK (confirmed = 1),
        app_version TEXT NOT NULL,
        saved_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(scan_sha256, active_points)
    )""",
)


def _reserve(path):
    """Не открывать чужую или пустую базу на запись, даже если имя совпало."""
    if path.parent.is_symlink():
        raise ValueError("Каталог базы оказался ссылкой. Проверьте путь.")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    for suffix in ("-journal", "-wal", "-shm"):
        if os.path.lexists(str(path) + suffix):
            raise ValueError("База занята или требует восстановления. Проверьте её перед записью.")
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Вместо файла базы обнаружена ссылка или папка.")
        with path.open("rb") as stream:
            header = stream.read(72)
        if (not header.startswith(b"SQLite format 3\x00")
                or int.from_bytes(header[68:72], "big") != _APP_ID
                or int.from_bytes(header[60:64], "big") != _VERSION):
            raise ValueError("На месте базы примеров уже есть другой файл или другая версия базы.")
        return None
    with os.fdopen(fd, "wb") as stream:
        return os.fstat(stream.fileno())


@contextmanager
def _transaction(path):
    created = _reserve(path)
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True)) as db, db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            if created is not None:
                db.execute(f"PRAGMA application_id={_APP_ID}")
                db.execute(f"PRAGMA user_version={_VERSION}")
                for statement in _SCHEMA:
                    db.execute(statement)
            else:
                schema = {row[0] for row in db.execute("SELECT sql FROM sqlite_master WHERE sql IS NOT NULL")}
                if schema != set(_SCHEMA):
                    raise ValueError("Структура базы примеров изменилась. Запись отменена.")
            yield db
    except BaseException:
        if created is not None and path.exists() and os.path.samestat(created, path.lstat()):
            path.unlink()
        raise


def _coordinates(pairs, image):
    """Те же границы и правила геометрии, что при расчёте промеров, без правки крыла."""
    if len(pairs) != 8:
        return None
    try:
        points = [WingPoint(float(x), float(y)) for x, y in pairs]
    except (ValueError, TypeError, OverflowError):
        return None
    probe = Wing(points=points)
    probe.analyze(image.height, image.width, rounding_offsets=image.rounding_offsets)
    if not probe.analysis.is_valid:
        return None
    return json.dumps(probe.get_points_tuple(), allow_nan=False, separators=(",", ":"))


def _example(wing, number, image):
    if (not wing.is_enabled or wing.template_points_pending or wing.points_19
            or wing.y_origin == "bottom" or len(wing.points) != 8 or len(wing.point_sources) != 8):
        return None
    active = _coordinates(wing.get_active_points(), image)
    if active is None:
        return None

    # В проекте стиль P4 может сдвинуть и саму копию stage2. YOLO остаётся исходным.
    stage2 = [(p.x, p.y) for p in wing.points_stage2]
    anchor = wing.p4_balanced_anchor
    finite_anchor = anchor is not None and all(map(math.isfinite, anchor))
    if len(stage2) == 8 and finite_anchor:
        stage2[3] = anchor
    auto = _coordinates(stage2, image)
    source = "stage2" if auto else None
    if auto is None:
        auto = _coordinates([(p.x, p.y) for p in wing.points_yolo], image)
        if auto:
            source = "yolo"
    manual = [s == "manual" or (p.is_manual and s not in ("gt", "stage2", "stage1", "yolo"))
              for p, s in zip(wing.points, wing.point_sources)]
    anchor_json = json.dumps(anchor, allow_nan=False) if finite_anchor else None
    return (
        number, active, json.dumps(wing.point_sources), auto, source, json.dumps(manual),
        wing.p4_style_applied, anchor_json,
        int(wing.is_mirrored), wing.recovery_method, APP_VERSION,
    )


def _store_scan(db, image, group, caste):
    """Одна копия оригинала на все крылья и все версии правок."""
    if not scan_unchanged(image):
        raise ValueError(f"Снимок «{image.path.name}» изменился. Откройте его заново.")
    original = image.path.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    prior = getattr(image, "_scan_digest_record", None)
    if not scan_unchanged(image) or (prior and prior[0] == image._opened_scan and prior[1] != digest):
        raise ValueError(f"Снимок «{image.path.name}» изменился. Откройте его заново.")
    with Image.open(io.BytesIO(original)) as source:
        orientation = source.getexif().get(274)
        if orientation in (None, 0, 1):
            orientation = 1
        size = source.size[::-1] if orientation in (5, 6, 7, 8) else source.size
    if orientation not in range(1, 9) or size != (image.width, image.height):
        raise ValueError(f"Размер или поворот снимка «{image.path.name}» не совпадает с разметкой.")
    existing = db.execute("SELECT group_code, caste FROM scans WHERE sha256=?", (digest,)).fetchone()
    if existing is None:
        db.execute("INSERT INTO scans VALUES (?, ?, ?, ?, ?, ?, ?)",
                   (digest, original, *size, orientation, group, caste))
    elif existing != (group, caste):
        raise ValueError(f"Снимок «{image.path.name}» уже записан с другим кодом семьи или другой кастой.")
    return digest


def save_corrections(images, paths, *, group: str, caste: str, root=None,
                     progress=None) -> CorrectionResult:
    """Записать явное подтверждение разметки. Координаты в пикселях после EXIF, Y вниз.

    Учитываются только выбранные сканы. Пропуски относятся к крыльям. Новая правка
    добавляется отдельно, при обучении версии одного снимка нельзя разделять.
    """
    if not isinstance(group, str) or not 1 <= len(group.strip()) <= 80 or not group.isprintable():
        raise ValueError("Укажите код семьи длиной от 1 до 80 знаков в одну строку.")
    if caste not in ("worker", "drone"):
        raise ValueError("Выберите рабочих пчёл или трутней.")
    path = (Path(root) if root is not None else Path.home() / ".neurowings") / "corrections.sqlite3"
    added = duplicates = skipped = 0
    selected = list(dict.fromkeys(paths))
    with ExitStack() as stack:
        db = None
        for index, key in enumerate(selected):
            if progress is not None:
                progress(index)
            image = images.get(key)
            if image is None:
                continue
            if (image.landmark_mode != 8 or image.path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS
                    or not getattr(image, "_opened_scan", None) or Path(key) != image.path
                    or not image.width or not image.height):
                skipped += len(image.wings)
                continue
            rows = [_example(wing, i, image) for i, wing in enumerate(image.wings, 1)]
            skipped += rows.count(None)
            if not any(rows):
                continue
            if db is None:
                db = stack.enter_context(_transaction(path))
            digest = _store_scan(db, image, group.strip(), caste)
            for row in rows:
                if row is None:
                    continue
                result = db.execute("""
                    INSERT INTO corrections (
                        scan_sha256, wing_number, active_points, point_sources, automatic_points,
                        auto_source, manual_mask, p4_style, p4_anchor, mirrored, recovery_method,
                        app_version, confirmed
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    ON CONFLICT(scan_sha256, active_points) DO NOTHING
                """, (digest, *row))
                added += result.rowcount
                duplicates += 1 - result.rowcount
        if progress is not None:
            progress(len(selected))
    return CorrectionResult(added, duplicates, skipped, path)
