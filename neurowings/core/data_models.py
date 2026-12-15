#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Модели данных
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict
from pathlib import Path
from enum import Enum

from .calculations import (
    calculate_indices, identify_breed, get_problem_points,
    calculate_dsa_excel, dist, check_wing_orientation,
    measure_kausche_angle, is_kausche_outlier, Point,
    P4_STYLE_BALANCED, normalize_p4_style, apply_p4_style_to_points, valid_p4_inputs,
)


@dataclass
class WingAnalysis:
    """Результаты анализа крыла"""
    is_valid: bool = False
    invalid_reason: str = ""
    CI: float = 0
    DsA: float = 0
    HI: float = 0
    breeds: List[str] = field(default_factory=list)
    index_valid: Dict[str, bool] = field(default_factory=dict)
    problem_points: List[int] = field(default_factory=list)
    is_identified: bool = False
    projection: Tuple[float, float] = (0, 0)
    orientation_warning: str = ""
    kausche_angle: float = 0.0
    kausche_warning: str = ""
    wing_span_px: float = 0.0
    wing_span_mm: Optional[float] = None
    # None для готовых промеров без сведений о проверке отрезков.
    kausche_angle_measured: Optional[bool] = None


def wing_span_to_mm(wing_span_px: float, image_dpi: Optional[float]) -> Optional[float]:
    """Перевести расстояние между точками 1 и 2 в миллиметры."""
    if image_dpi is None:
        return None
    try:
        dpi = float(image_dpi)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (150.0 <= dpi <= 20000.0 and wing_span_px > 0):
        return None
    span_mm = float(wing_span_px) * 25.4 / dpi
    return span_mm if 1.5 <= span_mm <= 12.0 else None


def _measure_wing(analysis: WingAnalysis, points: List[Point], image_dpi: Optional[float]) -> None:
    angle = measure_kausche_angle(points)
    analysis.kausche_angle_measured = angle is not None
    analysis.kausche_angle = angle if angle is not None else 0.0
    analysis.kausche_warning = (
        f"Угол Кауше {angle:.1f}° (норма 145-157°): проверьте точки 5-7 или дефект крыла"
        if angle is not None and is_kausche_outlier(angle, allow_zero=True) else ""
    )
    analysis.wing_span_px = dist(points[0], points[1])
    analysis.wing_span_mm = wing_span_to_mm(analysis.wing_span_px, image_dpi)


def rounded_scan_points(points: List[Point], height: int,
                        rounding_offsets: Optional[Tuple[int, int]] = None) -> List[Point]:
    """Округлить до пикселей с учётом исходной ориентации скана."""
    ox, oy = rounding_offsets or (0, height % 2)
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in points):
        raise ValueError("Координаты точек должны быть конечными числами")
    return [(float(round(x + ox) - ox), float(round(y + oy) - oy)) for x, y in points]


@dataclass
class WingPoint:
    """Точка крыла"""
    x: float
    y: float
    is_manual: bool = False


@dataclass
class BBox:
    """Ограничивающая рамка"""
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass 
class Wing:
    """Крыло с точками и анализом"""
    points: List[WingPoint] = field(default_factory=list)
    analysis: Optional[WingAnalysis] = None
    bbox: Optional[BBox] = None
    points_yolo: List[WingPoint] = field(default_factory=list)
    points_stage1: List[WingPoint] = field(default_factory=list)
    points_stage2: List[WingPoint] = field(default_factory=list)
    points_gt: List[WingPoint] = field(default_factory=list)
    is_enabled: bool = True
    # Выбранная модель для каждой точки: 'yolo', 'stage1', 'stage2'
    point_sources: List[str] = field(default_factory=lambda: ['stage2'] * 8)
    # Базовый якорь автоматической точки P4 (в режиме balanced) для обратимого переключения школ
    p4_balanced_anchor: Optional[Tuple[float, float]] = None
    p4_style_applied: str = P4_STYLE_BALANCED

    template_points_pending: List[int] = field(default_factory=list)
    external_tps_row: Optional[int] = None
    is_mirrored: bool = False
    points_19: List[WingPoint] = field(default_factory=list)
    tps19_block: Optional[int] = None
    y_origin: Optional[str] = None
    recovery_method: str = ""
    # В старом проекте рабочая P4 хранится в points даже в режиме баланса.
    p4_raw_sources: bool = True

    def can_apply_p4_style(self) -> bool:
        """Проверить, была ли точка 4 (P4) поставлена автоматически (не вручную и не из эталонного .tps)."""
        if len(self.points) != 8:
            return False
        if getattr(self.points[3], "is_manual", False):
            return False
        src3 = self.point_sources[3] if len(self.point_sources) > 3 else "manual"
        if src3 in ("manual", "gt"):
            return False
        return True

    def apply_p4_style(self, style: str, force: bool = False) -> bool:
        """
        Обратимо применить выбранный стиль постановки точки 4 (P4) к автоматическому крылу.
        Ручные правки и импортированные эталоны (.tps / gt) не затрагиваются.
        """
        norm = normalize_p4_style(style)
        if len(self.points) != 8:
            return False
        if not force and not self.can_apply_p4_style():
            return False

        active = self.get_active_points()
        if len(active) != 8:
            return False

        src3 = self.point_sources[3] if len(self.point_sources) > 3 else "manual"
        raw = {"yolo": self.points_yolo, "stage1": self.points_stage1}.get(src3)
        anchor_pts = list(active)
        new_anchor = None
        if raw and len(raw) > 3:
            # Исходные прогнозы остаются доступны для сравнения и возврата в баланс.
            # Якорь финальной модели нельзя переносить на другую модель.
            anchor_pts[3] = (float(raw[3].x), float(raw[3].y))
        else:
            if self.p4_balanced_anchor is None:
                if not all(map(math.isfinite, active[3])):
                    return False
                new_anchor = (float(active[3][0]), float(active[3][1]))
                anchor_pts[3] = new_anchor
            else:
                anchor_pts[3] = self.p4_balanced_anchor
        if not valid_p4_inputs(anchor_pts):
            return False
        if new_anchor is not None:
            self.p4_balanced_anchor = new_anchor
        shifted = apply_p4_style_to_points(anchor_pts, norm)
        nx, ny = float(shifted[3][0]), float(shifted[3][1])

        old_x, old_y = float(active[3][0]), float(active[3][1])
        self.points[3].x = nx
        self.points[3].y = ny
        if src3 == "stage2" and len(self.points_stage2) > 3:
            self.points_stage2[3].x = nx
            self.points_stage2[3].y = ny
        self.p4_style_applied = norm
        self.p4_raw_sources = True
        if not (math.isfinite(old_x) and math.isfinite(old_y)):
            return True
        return math.hypot(nx - old_x, ny - old_y) > 1e-6
    
    def get_center(self) -> Tuple[float, float]:
        """Получить центр крыла"""
        points = [(x, y) for x, y in self.get_active_points() if math.isfinite(x) and math.isfinite(y) and not (x == 0 and y == 0)]
        if not points:
            if self.bbox:
                return ((self.bbox.x1 + self.bbox.x2) / 2.0, (self.bbox.y1 + self.bbox.y2) / 2.0)
            return (0, 0)
        cx = sum(p[0] for p in points) / len(points)
        cy = sum(p[1] for p in points) / len(points)
        return (cx, cy)
    
    def get_points_tuple(self) -> List[Tuple[float, float]]:
        """Получить точки как список кортежей"""
        return [(p.x, p.y) for p in self.points]
    
    def get_active_points(self) -> List[Tuple[float, float]]:
        """Получить координаты точек согласно выбранным источникам"""
        result = []
        for i in range(min(8, len(self.points))):
            source = self.point_sources[i] if i < len(self.point_sources) else 'manual'
            if (i == 3 and source in ("yolo", "stage1")
                    and (not self.p4_raw_sources or (
                        self.p4_style_applied != P4_STYLE_BALANCED and self.can_apply_p4_style()))):
                # Рабочая P4 старого проекта или поправка к исходному прогнозу.
                result.append((self.points[i].x, self.points[i].y))
            elif source == 'yolo' and i < len(self.points_yolo):
                result.append((self.points_yolo[i].x, self.points_yolo[i].y))
            elif source == 'stage1' and i < len(self.points_stage1):
                result.append((self.points_stage1[i].x, self.points_stage1[i].y))
            elif source == 'stage2' and i < len(self.points_stage2):
                result.append((self.points_stage2[i].x, self.points_stage2[i].y))
            elif source == 'gt' and i < len(self.points_gt):
                result.append((self.points_gt[i].x, self.points_gt[i].y))
            elif i < len(self.points):
                result.append((self.points[i].x, self.points[i].y))
            else:
                result.append((0, 0))
        return result
    
    def analyze(self, image_height: Optional[int] = None, image_width: Optional[int] = None,
                round_coords: bool = True, invert_y: Optional[bool] = None,
                rounding_offsets: Optional[Tuple[int, int]] = None,
                image_dpi: Optional[float] = None):
        """
        Выполнить анализ крыла
        
        Args:
            image_height: Высота изображения для преобразования координат из экранной системы (Y сверху)
                         в систему WingsDig (Y снизу). Если None, используются координаты как есть
                         (или инвертируется Y, если invert_y=True).
            image_width: Ширина изображения для проверки границ.
            round_coords: Округлять ли 8-точечную разметку скана до пикселей. Для 19 точек сохраняются дроби.
            invert_y: Принудительно инвертировать Y -> -Y при image_height=None (для .aek без картинки).
            image_dpi: Число точек на дюйм для перевода отрезка между точками 1 и 2 в миллиметры.
        """
        points = self.get_active_points()
        # У таблицы без растра отражённые координаты X могут отсчитываться от нуля влево.
        signed_x = not image_width and len(self.points_19) == 19
        bottom_origin = self.y_origin == "bottom"
        def check_points(points):
            if bottom_origin and image_height:
                # В TPS экранным строкам [0, height) соответствуют значения (0, height].
                outside_y = any(not 0 < y <= image_height for _, y in points)
            else:
                outside_y = any(y < 0 or (image_height and y >= image_height) for _, y in points)
            reason = ""
            if self.template_points_pending:
                reason = "Шаблон: поставьте все 8 точек на пересечения жилок"
            elif len(points) != 8 or not all(math.isfinite(x) and math.isfinite(y) for x, y in points):
                reason = "Не все 8 точек расставлены на крыле"
            elif outside_y or any((x < 0 and not signed_x) or (image_width and x >= image_width)
                                  for x, _ in points):
                reason = "Точка вышла за пределы изображения"
            elif any(math.hypot(x - u, y - v) < 1e-6 for i, (x, y) in enumerate(points) for u, v in points[i + 1:]):
                reason = "Совпавшие точки (проверьте разметку 8 точек)"
            elif max(abs((x - points[0][0]) * (v - points[0][1]) - (y - points[0][1]) * (u - points[0][0])) for x, y in points[1:] for u, v in points[1:]) < 1e-6:
                reason = "Вырожденная геометрия (точки лежат на одной прямой)"
            elif dist(points[0], points[1]) < 1.0 or dist(points[2], points[3]) < 1.0 or dist(points[5], points[6]) < 0.5:
                reason = "Слишком короткий отрезок жилки (точки стоят вплотную друг к другу)"
            return reason

        reason = check_points(points)
        if (not reason and not bottom_origin and image_height and image_height > 0
                and round_coords and len(self.points_19) != 19):
            # Округление может совместить точки или вывести их за край скана.
            points = rounded_scan_points(points, image_height, rounding_offsets)
            reason = check_points(points)
        if reason:
            self.analysis = WingAnalysis(invalid_reason=reason, problem_points=list(range(8)))
            return
        
        # Преобразование координат из экранной системы в WingsDig формат для правильных расчетов
        # В WingsDig/tpsDig2/Excel ось Y направлена вверх.
        if not bottom_origin and image_height is not None and image_height > 0:
            points = [(float(px), float(image_height) - float(py)) for px, py in points]
        elif not bottom_origin and invert_y:
            points = [(float(px), -float(py)) for px, py in points]
        
        indices = calculate_indices(points)
        # Зеркальный показ скана меняет знак угла на экране, но не анатомию крыла.
        if self.is_mirrored:
            indices["DsA"] = -indices["DsA"]
        breeds, index_valid = identify_breed(indices['CI'], indices['DsA'], indices['HI'])
        problem_points = get_problem_points(index_valid)
        _, projection = calculate_dsa_excel(points)
        orient = check_wing_orientation(points)
        
        self.analysis = WingAnalysis(
            is_valid=True,
            CI=indices['CI'],
            DsA=indices['DsA'],
            HI=indices['HI'],
            breeds=breeds,
            index_valid=index_valid,
            problem_points=problem_points,
            is_identified=len(breeds) > 0,
            projection=projection,
            orientation_warning=str(orient.get("warning", ""))
        )
        _measure_wing(self.analysis, points, image_dpi)


@dataclass
class ImageData:
    """Данные изображения"""
    path: Path
    wings: List[Wing] = field(default_factory=list)
    width: int = 0
    height: int = 0
    is_processed: bool = False
    is_modified: bool = False
    source_format: str = ""
    queen_number: str = ""
    tergite_color: str = ""
    is_external_tps: bool = False
    ignore_external_tps: bool = False
    tps_decimal_sep: str = ","
    tps_extra_footer: List[str] = field(default_factory=list)
    analysis_results: Dict = field(default_factory=dict)

    apiary: str = ""
    notes: str = ""
    external_tps_fingerprint: Optional[str] = None
    tps_id_line: Optional[str] = None
    tps_load_warning: str = ""
    tps_preserve_precision: bool = False
    is_mirrored: bool = False
    rounding_offsets: Optional[Tuple[int, int]] = None
    comb_age: str = ""
    dpi: Optional[float] = None
    caste: str = "worker"
    landmark_mode: int = 8
    hamuli_counts: List[int] = field(default_factory=list)
    extra_venation_flags: List[bool] = field(default_factory=list)
    scutum_width_mm: Optional[float] = None
    tps19_format: Dict = field(default_factory=dict)
    measurement_source: Optional[Tuple[Path, str]] = None

    def apply_p4_style_all_wings(self, style: str) -> int:
        """Применить стиль точки 4 ко всем автоматическим крыльям изображения и пересчитать индексы."""
        norm = normalize_p4_style(style)
        changed = 0
        for wing in self.wings:
            if wing.apply_p4_style(norm):
                changed += 1
        if changed > 0:
            self.analyze_all_wings(force=True)
        return changed

    def analyze_all_wings(self, force: bool = False, image_dpi: Optional[float] = None):
        """Анализировать все крылья"""
        self.analysis_results = {}
        effective_dpi = self.dpi if image_dpi is None else image_dpi
        is_aek = (self.source_format == "aek") or (str(self.path).lower().endswith(".aek"))
        for wing in self.wings:
            wing.is_mirrored = self.is_mirrored
            if is_aek:
                if not force and not self.is_modified and wing.analysis is not None:
                    # Размер и угол сохраняются при сдвиге и отражении координат AEK.
                    if wing.analysis.is_valid and len(wing.points) == 8:
                        _measure_wing(wing.analysis, wing.get_active_points(), effective_dpi)
                    continue
                wing.analyze(round_coords=False, invert_y=True, image_dpi=effective_dpi)
            else:
                wing.analyze(
                    image_height=self.height if self.height > 0 else None,
                    image_width=self.width if self.width > 0 else None,
                    rounding_offsets=self.rounding_offsets,
                    image_dpi=effective_dpi,
                )

    def reidentify_all_wings(self):
        """Перепроверить породную принадлежность всех крыльев по актуальному справочнику BREEDS."""
        self.analysis_results = {}
        for wing in self.wings:
            a = wing.analysis
            if a is not None and a.is_valid:
                breeds, index_valid = identify_breed(a.CI, a.DsA, a.HI)
                a.breeds = breeds
                a.index_valid = index_valid
                a.problem_points = get_problem_points(index_valid)
                a.is_identified = len(breeds) > 0
            else:
                is_aek = (self.source_format == "aek") or (str(self.path).lower().endswith(".aek"))
                if is_aek:
                    wing.analyze(round_coords=False, invert_y=True, image_dpi=self.dpi)
                else:
                    wing.analyze(
                        image_height=self.height if self.height > 0 else None,
                        image_width=self.width if self.width > 0 else None,
                        rounding_offsets=self.rounding_offsets,
                        image_dpi=self.dpi,
                    )


class EditMode(Enum):
    """Режимы редактирования"""
    VIEW = "Просмотр"
    EDIT = "Редактирование"
    ADD = "Оцифровка"
    BBOX = "Добавить рамку"
    SPLIT = "Ножницы (разбить на семьи)"
