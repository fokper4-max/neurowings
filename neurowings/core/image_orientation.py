"""Поворот и отражение скана вместе с разметкой."""

import io
import math
import os
import shutil
import stat

from PIL import Image, ImageOps


TRANSFORMS = {
    "ccw90": (Image.Transpose.ROTATE_90, "_rot270", "повёрнут влево"),
    "cw90": (Image.Transpose.ROTATE_270, "_rot90", "повёрнут вправо"),
    "rot180": (Image.Transpose.ROTATE_180, "_rot180", "повёрнут на 180°"),
    "fliph": (Image.Transpose.FLIP_LEFT_RIGHT, "_mirror", "отражён"),
}


def unused_copy_path(source, suffix):
    stem = source.stem + suffix
    candidate = source.with_stem(stem)
    number = 2
    while (candidate.exists()
           or candidate.with_suffix(".nw.json").exists()
           or any(candidate.with_suffix(ext).exists() for ext in (".tps", ".TPS", ".Tps"))):
        candidate = source.with_stem(f"{stem}_{number}")
        number += 1
    return candidate


def backup_once(path, *, check_access=None, raw=None):
    """Сохранить первую копию из прочитанных байтов или из файла по пути."""
    if raw is None and not path.exists():
        return
    if check_access is not None:
        check_access()
    backup = path.with_name(path.name + ".bak")
    try:
        with (path.open("rb") if raw is None else io.BytesIO(raw)) as source, backup.open("xb") as target:
            try:
                shutil.copyfileobj(source, target)
                target.flush()
                os.fsync(target.fileno())
                if check_access is not None:
                    check_access()
            except OSError:
                target.close()
                backup.unlink(missing_ok=True)
                raise
    except FileExistsError:
        if not stat.S_ISREG(backup.lstat().st_mode):
            raise OSError(f"Нельзя создать резервную копию «{backup.name}»")
    return backup


def stage_orientation(image, source, destination, mode):
    transpose, _, _ = TRANSFORMS[mode]
    with Image.open(source) as original, ImageOps.exif_transpose(original) as upright:
        width, height = upright.size
        with upright.transpose(transpose) as oriented:
            image.width, image.height = oriented.size
            options = {}
            if source.suffix.lower() in (".jpg", ".jpeg"):
                options["quality"] = 95
            dpi = upright.info.get("dpi")
            if dpi and source.suffix.lower() != ".webp":
                options["dpi"] = dpi[::-1] if mode in ("ccw90", "cw90") else dpi
            for key in ("icc_profile", "exif"):
                if upright.info.get(key):
                    options[key] = upright.info[key]
            oriented.save(destination, **options)

    def map_point(x, y):
        if not (math.isfinite(x) and math.isfinite(y)):
            return x, y
        if mode == "ccw90":
            return y, width - 1 - x
        if mode == "cw90":
            return height - 1 - y, x
        if mode == "rot180":
            return width - 1 - x, height - 1 - y
        return width - 1 - x, y

    ox, oy = image.rounding_offsets or (0, height % 2)
    width_parity, height_parity = (width - 1) % 2, (height - 1) % 2
    image.rounding_offsets = {
        "cw90": (oy ^ height_parity, ox),
        "ccw90": (oy, ox ^ width_parity),
        "rot180": (ox ^ width_parity, oy ^ height_parity),
        "fliph": (ox ^ width_parity, oy),
    }[mode]
    if mode == "fliph":
        image.is_mirrored = not image.is_mirrored
    for wing in image.wings:
        for name in ("points", "points_yolo", "points_stage1", "points_stage2", "points_gt", "points_19"):
            for point in getattr(wing, name):
                point.x, point.y = map_point(point.x, point.y)
        if wing.p4_balanced_anchor is not None:
            wing.p4_balanced_anchor = map_point(*wing.p4_balanced_anchor)
        if wing.bbox is not None:
            x1, y1 = map_point(wing.bbox.x1, wing.bbox.y1)
            x2, y2 = map_point(wing.bbox.x2, wing.bbox.y2)
            wing.bbox.x1, wing.bbox.x2 = sorted((x1, x2))
            wing.bbox.y1, wing.bbox.y2 = sorted((y1, y2))
    image.analyze_all_wings()


def install_orientation(files, staging, *, preserve_originals, check_access=None):
    """Подготовить восстановление всех файлов перед заменой любого из них."""
    restore = {}
    for index, (_, target) in enumerate(files):
        if target.exists():
            if not preserve_originals:
                raise FileExistsError(f"Файл «{target.name}» уже существует")
            snapshot = staging / f"restore-{index}"
            shutil.copy2(target, snapshot)
            restore[target] = snapshot
    installed = []
    try:
        for staged, target in files:
            if check_access is not None:
                check_access()
            if preserve_originals:
                os.replace(staged, target)
            else:
                os.link(staged, target)
            installed.append(target)
    except OSError:
        for target in reversed(installed):
            if target in restore:
                os.replace(restore[target], target)
            else:
                target.unlink(missing_ok=True)
        raise
