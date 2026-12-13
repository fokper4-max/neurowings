"""Повторный поиск одиночного крыла без записи временных изображений."""
from __future__ import annotations

from typing import Callable

import cv2
import numpy as np

from ..core.data_models import BBox, Wing

# Ограничить объём временных массивов на слабых компьютерах и листах с сотнями крыльев.
_MAX_PIXELS = 12_000_000


def _to_original(wing: Wing, w: int, h: int, margin: int) -> bool:
    """Вернуть все источники разметки, включая отключённые в интерфейсе."""
    flip = margin == 0
    seen = set()
    for points in (wing.points, wing.points_yolo, wing.points_stage1, wing.points_stage2):
        for p in points:
            if id(p) in seen:
                continue
            seen.add(id(p))
            p.x = w - 1 - p.x if flip else p.x - margin
            p.y -= margin
            if not (0 <= p.x < w and 0 <= p.y < h):
                return False
    box = wing.bbox
    if box:
        # В отличие от координат точек, правая и нижняя границы среза исключающие.
        x1, x2 = ((w - box.x2, w - box.x1) if flip else
                  (max(0, box.x1 - margin), min(w, box.x2 - margin)))
        y1, y2 = max(0, box.y1 - margin), min(h, box.y2 - margin)
        if x1 >= x2 or y1 >= y2:
            return False
        wing.bbox = BBox(x1, y1, x2, y2)
    wing.is_mirrored = flip
    wing.recovery_method = "mirror" if flip else "padding"
    wing.analyze(image_width=w, image_height=h)
    return wing.analysis.is_valid


def scan_with_retries(frame: np.ndarray, detect: Callable[[np.ndarray], list[Wing]],
                      should_stop: Callable[[], bool] = lambda: False,
                      notify: Callable[[str], None] = lambda msg: None) -> list[Wing]:
    """При пустом результате проверить ориентацию и тесную обрезку отдельно."""
    if should_stop():
        return []
    direct = detect(frame)
    h, w = frame.shape[:2]
    if should_stop():
        return []
    if direct or w < 1.5 * h or w > 6 * h or h < 32 or w * h > _MAX_PIXELS:
        return direct
    if not np.any(cv2.meanStdDev(frame)[1] > 0):
        return []
    for mirror in (True, False):
        if should_stop():
            break
        if mirror:
            notify("Проверяю отражённое крыло")
            margin = 0
            alternate = cv2.flip(frame, 1)
        else:
            margin = round(w * 0.12)
            if (w + 2 * margin) * (h + 2 * margin) > _MAX_PIXELS:
                break
            notify("Проверяю крыло с полями по краям")
            border = np.vstack((frame[0], frame[-1], frame[:, 0], frame[:, -1]))
            color = tuple(int(x) for x in np.median(border, axis=0))
            alternate = cv2.copyMakeBorder(frame, margin, margin, margin, margin,
                                           cv2.BORDER_CONSTANT, value=color)
        found = detect(alternate)
        del alternate
        if should_stop():
            break
        if len(found) == 1 and _to_original(found[0], w, h, margin):
            return found
    return []
