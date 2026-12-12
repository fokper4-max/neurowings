"""Замер скутума живой матки по фото и круглой опалитовой метке."""

from dataclasses import asdict, dataclass
import math
import os
from typing import Optional, Tuple

import cv2
import numpy as np


OPALITH_DEFAULT_MM = 2.0
OPALITH_YEAR_COLORS = {
    "white": "Белый (годы на 1, 6)",
    "yellow": "Жёлтый (годы на 2, 7)",
    "red": "Красный (годы на 3, 8)",
    "green": "Зелёный (годы на 4, 9)",
    "blue": "Голубой (годы на 5, 0)",
}

Point = Tuple[float, float]
_HSV_RANGES = {
    "white": [((0, 0, 185), (179, 65, 255))],
    "yellow": [((18, 95, 100), (38, 255, 255))],
    "red": [((0, 100, 80), (10, 255, 255)),
            ((170, 100, 80), (179, 255, 255))],
    "green": [((39, 75, 70), (88, 255, 255))],
    "blue": [((89, 80, 70), (135, 255, 255))],
}


@dataclass
class OpalithDetection:
    center_x: float
    center_y: float
    radius_px: float
    color_code: str
    confidence: float


@dataclass
class ScutumMeasurement:
    queen_number: str
    opalith_color: str
    opalith_diameter_mm: float
    opalith_radius_px: float
    px_per_mm: float
    left_point: Point
    right_point: Point
    scutum_width_px: float
    scutum_width_mm: float
    quality_grade: str
    quality_label_ru: str
    advice_ru: str
    auto_detected: bool

    def to_dict(self) -> dict:
        """Снимок замера для карточки матки, без записи файлов."""
        return asdict(self)


def _valid_image(image) -> bool:
    return (isinstance(image, np.ndarray) and image.dtype == np.uint8
            and image.ndim == 3 and image.shape[2] == 3
            and min(image.shape[:2]) > 2)


def detect_opalith_disc(
    bgr_image: np.ndarray, expected_color: Optional[str] = None,
) -> Optional[OpalithDetection]:
    """Найти цветной диск; при отсутствии подходящего круга вернуть None."""
    if not _valid_image(bgr_image):
        return None
    if expected_color is not None and expected_color not in _HSV_RANGES:
        raise ValueError("Неизвестный цвет метки")
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    frame_area = float(bgr_image.shape[0] * bgr_image.shape[1])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    best, best_score = None, -1.0
    for color in ([expected_color] if expected_color else _HSV_RANGES):
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in _HSV_RANGES[color]:
            mask |= cv2.inRange(hsv, np.array(lower), np.array(upper))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        # CCOMP видит белый диск даже внутри светлого фона вокруг тёмной грудки.
        # Контуры отверстий пропускаем, чтобы тёмный круг не стал белой меткой.
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for index, contour in enumerate(contours):
            if hierarchy[0, index, 3] != -1:
                continue
            area = cv2.contourArea(contour)
            if not 0.0005 * frame_area <= area <= 0.15 * frame_area:
                continue
            perimeter = cv2.arcLength(contour, True)
            if perimeter <= 0:
                continue
            circularity = 4.0 * math.pi * area / perimeter ** 2
            if circularity < 0.68:
                continue
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            if radius <= 1.0:
                continue
            # Маленькие пятна и большие участки фона менее правдоподобны.
            fraction = area / frame_area
            size_prior = math.exp(-0.15 * math.log(fraction / 0.02) ** 2)
            score = circularity * size_prior
            if score > best_score:
                best_score = score
                best = OpalithDetection(float(cx), float(cy), float(radius),
                                        color, float(min(1.0, score)))
    return best


def estimate_scutum_span(
    bgr_image: np.ndarray, opalith_center: Point, opalith_radius_px: float,
) -> Tuple[Point, Point]:
    """Предложить границы грудки. Их нужно проверить на фото сверху."""
    if not _valid_image(bgr_image):
        raise ValueError("Нужно цветное фото BGR с 8-битными каналами")
    cx, cy = map(float, opalith_center)
    radius = float(opalith_radius_px)
    height, width = bgr_image.shape[:2]
    if (not all(math.isfinite(v) for v in (cx, cy, radius)) or radius <= 1
            or not (0 <= cx < width and 0 <= cy < height)):
        raise ValueError("Проверьте центр и радиус метки")
    x0, x1 = max(0, int(cx - 3.2 * radius)), min(width, int(cx + 3.2 * radius) + 1)
    half_band = max(1, int(round(0.3 * radius)))
    y0, y1 = max(0, int(cy) - half_band), min(height, int(cy) + half_band + 1)
    gray = cv2.cvtColor(bgr_image[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    profile = gray.mean(axis=0).astype(np.float32)
    profile = cv2.GaussianBlur(profile.reshape(1, -1), (0, 0),
                               sigmaX=max(1.0, radius * 0.06)).ravel()
    gradient = np.gradient(profile)
    xs = np.arange(x0, x1, dtype=float)
    result = []
    for side in (-1, 1):
        fallback = float(np.clip(cx + side * 2.1 * radius, 0, width - 1))
        distance = side * (xs - cx)
        indices = np.flatnonzero((distance >= 1.25 * radius)
                                 & (distance <= 3.1 * radius))
        if indices.size:
            outward_slope = gradient[indices] * side
            index = int(indices[np.argmax(outward_slope)])
            step = max(2, int(round(radius * 0.2)))
            inner = int(np.clip(index - side * step, 0, len(profile) - 1))
            outer = int(np.clip(index + side * step, 0, len(profile) - 1))
            contrast = float(profile[outer] - profile[inner])
            if outward_slope.max() >= 1.2 and contrast >= 15:
                fallback = float(xs[index])
        result.append((fallback, cy))
    return result[0], result[1]


def compute_scutum_measurement(
    left_point: Point, right_point: Point, opalith_radius_px: float,
    opalith_diameter_mm: float = OPALITH_DEFAULT_MM, queen_number: str = "",
    opalith_color: str = "", auto_detected: bool = False,
) -> ScutumMeasurement:
    """Перевести пиксели в мм. Категория описывает только размер грудки."""
    radius, diameter = float(opalith_radius_px), float(opalith_diameter_mm)
    if not math.isfinite(radius) or radius <= 1.0:
        raise ValueError("Радиус метки должен быть больше 1 пикселя")
    if not math.isfinite(diameter) or diameter <= 0.2:
        raise ValueError("Диаметр метки должен быть больше 0.2 мм")
    left, right = tuple(map(float, left_point)), tuple(map(float, right_point))
    if len(left) != 2 or len(right) != 2 or not all(map(math.isfinite, left + right)):
        raise ValueError("Нужны две точки с конечными координатами")
    width_px = math.hypot(right[0] - left[0], right[1] - left[1])
    if width_px <= 0:
        raise ValueError("Раздвиньте точки по краям грудки")
    px_per_mm = 2 * radius / diameter
    width_mm = width_px / px_per_mm
    if width_mm >= 4.60:
        grade, label = "elite", "Элитная крупная матка"
        advice = "Грудка крупная. Проверьте ровность расплода и яйцекладку."
    elif width_mm >= 4.30:
        grade, label = "good", "Хорошая полноценная матка"
        advice = "Размер хороший. Дальше наблюдайте за яйцекладкой и расплодом."
    elif width_mm >= 4.00:
        grade, label = "borderline", "Пограничный размер (нужен контроль яйцекладки)"
        advice = "Проверьте яйцекладку и повторите замер на чётком фото сверху."
    else:
        grade = "small"
        label = "Мелкая матка (возможен вывод из старой личинки, риск выбраковки)"
        advice = "Повторите замер и оцените расплод перед решением о выбраковке."
    advice += (" Это оценка размера по фото, а не проверка племенного качества. "
               "Снимайте сверху без наклона, метка и грудка должны быть в фокусе.")
    return ScutumMeasurement(
        str(queen_number), str(opalith_color), diameter, radius, px_per_mm,
        left, right, width_px, width_mm, grade, label, advice, bool(auto_detected),
    )


def analyze_queen_photo(
    image_path_or_bgr, expected_color=None, opalith_diameter_mm=OPALITH_DEFAULT_MM,
    queen_number="",
) -> Optional[ScutumMeasurement]:
    """Прочитать фото без изменения оригинала и предложить замер."""
    if isinstance(image_path_or_bgr, (str, os.PathLike)):
        try:
            data = np.fromfile(os.fspath(image_path_or_bgr), dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
        except (OSError, ValueError, cv2.error):
            return None
    else:
        image = image_path_or_bgr
    detection = detect_opalith_disc(image, expected_color)
    if detection is None:
        return None
    left, right = estimate_scutum_span(
        image, (detection.center_x, detection.center_y), detection.radius_px,
    )
    return compute_scutum_measurement(
        left, right, detection.radius_px, opalith_diameter_mm,
        queen_number, detection.color_code, auto_detected=True,
    )
