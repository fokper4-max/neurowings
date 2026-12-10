#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Воркер обработки изображений (v2.4.0)

Оптимизации под любое железо (от слабых ноутбуков до мощных станций):
- Интеграция с HardwareProfiler и ComputeProfile (4 режима мощности)
- Параллельная предзагрузка сканов в ОЗУ через ThreadPoolExecutor во время работы нейросети
- Динамический размер батча model_pose (от 4 до 64 кропов за проход)
- Test-Time Augmentation (TTA / Multi-Crop Pose Ensemble) в режиме «Ультра-точность» и «Авто» на мощных ПК
- Адаптивная полосовая/2D-детекция с правилом владения Voronoi Home-Zone и защитой от мёртвой зоны масштаба
- Каскад точности Var D-rayP4 (Reinhard нормализация для Stage2/SubPixel, консенсус Portable и привязка P4 по осям жилок)
- Распознавание одиночного крыла внутри пользовательской рамки (recognize_wing_in_bbox)
"""

from concurrent.futures import ThreadPoolExecutor
import gc
import logging
import math
from pathlib import Path
from typing import List, Optional, Tuple, Union
import numpy as np
import cv2

# Важно: загружаем torch (через core.models) строго ДО PyQt5 и core.constants (импортирует QColor)
from ..core.models import TORCH_AVAILABLE, TORCH_IMPORT_ERROR
if TORCH_AVAILABLE:
    import torch

from PyQt5.QtCore import QThread, pyqtSignal

from ..core.image_io import image_size, read_rgb
from ..core.constants import (
    YOLO_TO_WINGSDIG, YOLO_DET_IMAGE_SIZE, YOLO_DET_CONFIDENCE,
    YOLO_POSE_IMAGE_SIZE, YOLO_POSE_CONFIDENCE, BBOX_MARGIN,
    STAGE2_CROP_SIZE, SUBPIXEL_CROP_SIZE,
    STAGE2_PORTABLE_CROP_HALF, STAGE2_PORTABLE_CROP_SIZE,
    STAGE2_PORTABLE_ITERATIONS, STAGE2_PORTABLE_MAX_OFFSET
)
from ..core.data_models import Wing, WingPoint, BBox
from ..core.hardware_profiler import HardwareProfiler, ComputeProfile

logger = logging.getLogger("NeuroWings")

# Сохранено для обратной совместимости (в каскаде v2.4.0 не применяется)
KP_Y_CORRECTION = {0: -3.0, 1: -3.0}
POSE_BATCH_SIZE = 16

BEST_PIPELINE = ['portable', 'portable', 'mac', 'portable', 'mac', 'mac', 'mac', 'mac']


class ProcessingWorker(QThread):
    """Воркер для обработки изображений в фоновом потоке с адаптацией под железо"""

    progress = pyqtSignal(int, int, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(
        self,
        image_paths,
        model_det,
        model_pose,
        model_stage2,
        device,
        model_subpixel=None,
        model_stage2_portable=None,
        enable_refinement=True,
        compute_profile: Optional[ComputeProfile] = None,
    ):
        super().__init__()
        self.image_paths = [Path(p) for p in image_paths]
        self.model_det = model_det
        self.model_pose = model_pose
        self.enable_refinement = bool(enable_refinement)
        self.model_stage2 = model_stage2 if self.enable_refinement else None
        self.model_subpixel = model_subpixel if self.enable_refinement else None
        self.model_stage2_portable = model_stage2_portable if self.enable_refinement else None
        self.device = device
        self.compute_profile = compute_profile or HardwareProfiler.get_active_profile()
        self._stop = False

    @property
    def is_running(self) -> bool:
        """Флаг продолжения работы воркера (False после вызова stop())."""
        return not self._stop

    @staticmethod
    def _run_pose_batch(
        model_pose,
        crops_list,
        imgsz: int = YOLO_POSE_IMAGE_SIZE,
        half: bool = False,
        device=None,
    ):
        """Запустить model_pose батчем с безопасным fallback на одиночный вызов."""
        if not crops_list:
            return []
        use_device = device is not None and str(device) != "cpu"
        # На Apple Silicon (MPS) батчи > 1 для model_pose вызывают таймаут NMS
        # ("NMS time limit 2.400s exceeded") и потерю крыльев; прогоняем по 1 кропу.
        if use_device and str(device).lower().startswith("mps") and len(crops_list) > 1:
            single_out = []
            for single_crop in crops_list:
                single_out.extend(
                    ProcessingWorker._run_pose_batch(
                        model_pose,
                        [single_crop],
                        imgsz=imgsz,
                        half=half,
                        device=device,
                    )
                )
            return single_out
        try:
            kwargs = {
                "imgsz": imgsz,
                "conf": YOLO_POSE_CONFIDENCE,
                "verbose": False,
            }
            if half:
                kwargs["half"] = True
            if use_device:
                kwargs["device"] = str(device)
            res = model_pose(crops_list, **kwargs)
            if isinstance(res, (list, tuple)) and len(res) == len(crops_list):
                return [[r] for r in res]
        except Exception:
            if use_device:
                try:
                    kwargs_no_dev = {
                        "imgsz": imgsz,
                        "conf": YOLO_POSE_CONFIDENCE,
                        "verbose": False,
                    }
                    if half:
                        kwargs_no_dev["half"] = True
                    res = model_pose(crops_list, **kwargs_no_dev)
                    if isinstance(res, (list, tuple)) and len(res) == len(crops_list):
                        return [[r] for r in res]
                except Exception:
                    pass

        out = []
        for crop in crops_list:
            if use_device:
                try:
                    out.append(
                        model_pose(
                            crop,
                            imgsz=imgsz,
                            conf=YOLO_POSE_CONFIDENCE,
                            verbose=False,
                            device=str(device),
                        )
                    )
                    continue
                except Exception:
                    pass
            out.append(
                model_pose(
                    crop,
                    imgsz=imgsz,
                    conf=YOLO_POSE_CONFIDENCE,
                    verbose=False,
                )
            )
        return out

    @staticmethod
    def _extract_det_boxes_with_conf(det_results) -> List[Tuple[float, float, float, float, float]]:
        """Извлечь список (x1, y1, x2, y2, conf) из ответа model_det (совместимо с моками)."""
        extracted: List[Tuple[float, float, float, float, float]] = []
        if not det_results:
            return extracted
        for det in det_results:
            boxes = getattr(det, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                xyxy_raw = box.xyxy[0]
                if hasattr(xyxy_raw, "cpu"):
                    xyxy_vals = xyxy_raw.cpu().numpy()
                else:
                    xyxy_vals = np.asarray(xyxy_raw)
                x1 = float(xyxy_vals[0])
                y1 = float(xyxy_vals[1])
                x2 = float(xyxy_vals[2])
                y2 = float(xyxy_vals[3])

                conf_val = 1.0
                conf_raw = getattr(box, "conf", None)
                if conf_raw is not None:
                    try:
                        c0 = conf_raw[0] if hasattr(conf_raw, "__getitem__") else conf_raw
                        if hasattr(c0, "cpu"):
                            c0 = c0.cpu().numpy()
                        conf_val = float(np.asarray(c0).reshape(-1)[0])
                    except Exception:
                        conf_val = 1.0
                extracted.append((x1, y1, x2, y2, conf_val))
        return extracted

    @staticmethod
    def _run_det_single(model_det, img_bgr: np.ndarray, det_kwargs: dict):
        """Одиночный вызов model_det с безопасным fallback на базовые аргументы."""
        try:
            return model_det(img_bgr, **det_kwargs)
        except Exception:
            try:
                return model_det(
                    img_bgr,
                    imgsz=det_kwargs.get("imgsz", YOLO_DET_IMAGE_SIZE),
                    conf=det_kwargs.get("conf", YOLO_DET_CONFIDENCE),
                    verbose=False,
                )
            except Exception:
                return model_det(
                    img_bgr,
                    imgsz=YOLO_DET_IMAGE_SIZE,
                    conf=YOLO_DET_CONFIDENCE,
                    verbose=False,
                )

    @staticmethod
    def _make_even_spans(
        length: int,
        max_tile: int,
        min_overlap: int,
    ) -> Tuple[List[Tuple[int, int]], float]:
        """
        Разбить [0, length] на минимальное число равных перекрывающихся интервалов <= max_tile
        с перекрытием >= min_overlap (без крошечного хвостового тайла).
        Возвращает (spans, actual_overlap).
        """
        if length <= max_tile:
            return [(0, length)], 0.0
        tile = max(1, int(max_tile))
        min_ov = max(0, min(int(min_overlap), tile // 2))
        effective_stride = max(1, tile - min_ov)
        n_tiles = max(2, math.ceil((length - min_ov) / float(effective_stride)))
        stride = (length - tile) / float(n_tiles - 1)
        spans: List[Tuple[int, int]] = []
        for i in range(n_tiles):
            if i == n_tiles - 1:
                start = max(0, length - tile)
                end = length
            else:
                start = int(round(i * stride))
                end = min(length, start + tile)
            spans.append((start, end))
        actual_ov = max(0.0, tile - stride)
        return spans, actual_ov

    @classmethod
    def _run_tiled_detect(
        cls,
        model_det,
        img: np.ndarray,
        max_tw: int,
        max_th: int,
        min_ov_x: int,
        min_ov_y: int,
        tile_det_kwargs: dict,
        should_stop=None,
    ) -> List[Tuple[float, float, float, float, float]]:
        """
        Последовательный проход по равномерным тайлам (по 1 тайлу, без батчинга на MPS)
        с фильтрацией внутренних швов по правилу владения центром тайла (Voronoi Home-Zone)
        и жёсткому отступу 12 px от внутренних границ тайла.
        """
        h, w = img.shape[:2]
        xs, ov_x = cls._make_even_spans(w, max_tw, min_ov_x)
        ys, ov_y = cls._make_even_spans(h, max_th, min_ov_y)

        pad_x = min(40.0, ov_x * 0.08) if len(xs) > 1 else 0.0
        pad_y = min(40.0, ov_y * 0.08) if len(ys) > 1 else 0.0
        hard_edge = 12.0

        raw: List[Tuple[float, float, float, float, float]] = []
        for iy, (y0, y1) in enumerate(ys):
            hy_lo = -1.0 if iy == 0 else (0.5 * (ys[iy - 1][1] + y0) - pad_y)
            hy_hi = float(h) + 1.0 if iy == len(ys) - 1 else (0.5 * (y1 + ys[iy + 1][0]) + pad_y)
            for ix, (x0, x1) in enumerate(xs):
                if should_stop is not None and should_stop():
                    return []

                hx_lo = -1.0 if ix == 0 else (0.5 * (xs[ix - 1][1] + x0) - pad_x)
                hx_hi = float(w) + 1.0 if ix == len(xs) - 1 else (0.5 * (x1 + xs[ix + 1][0]) + pad_x)

                tw, th = x1 - x0, y1 - y0
                if x0 == 0 and x1 == w and y0 == 0 and y1 == h:
                    tile = img
                else:
                    tile = np.ascontiguousarray(img[y0:y1, x0:x1])

                tile_res = cls._run_det_single(model_det, tile, tile_det_kwargs)
                for lx1, ly1, lx2, ly2, c_val in cls._extract_det_boxes_with_conf(tile_res):
                    if x0 > 0 and lx1 <= hard_edge:
                        continue
                    if x1 < w and lx2 >= (tw - hard_edge):
                        continue
                    if y0 > 0 and ly1 <= hard_edge:
                        continue
                    if y1 < h and ly2 >= (th - hard_edge):
                        continue

                    gx1 = max(0.0, min(float(w), lx1 + x0))
                    gy1 = max(0.0, min(float(h), ly1 + y0))
                    gx2 = max(0.0, min(float(w), lx2 + x0))
                    gy2 = max(0.0, min(float(h), ly2 + y0))
                    if gx2 <= gx1 or gy2 <= gy1:
                        continue

                    gcx = 0.5 * (gx1 + gx2)
                    gcy = 0.5 * (gy1 + gy2)
                    if not (hx_lo <= gcx <= hx_hi and hy_lo <= gcy <= hy_hi):
                        continue

                    raw.append((gx1, gy1, gx2, gy2, c_val))
        return raw

    @staticmethod
    def _nms_boxes(
        boxes: List[Tuple[float, float, float, float, float]],
        iou_threshold: float = 0.45,
        contain_threshold: float = 0.75,
    ) -> List[Tuple[float, float, float, float, float]]:
        """Class-agnostic NMS по IoU и подавление вложенных дублей (inter / min_area)."""
        if len(boxes) <= 1:
            return list(boxes)

        ordered = sorted(boxes, key=lambda b: b[4], reverse=True)
        kept: List[Tuple[float, float, float, float, float]] = []

        for cand in ordered:
            cx1, cy1, cx2, cy2, _cc = cand
            c_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
            if c_area <= 0.0:
                continue

            suppressed = False
            for kx1, ky1, kx2, ky2, _kc in kept:
                ix1 = max(cx1, kx1)
                iy1 = max(cy1, ky1)
                ix2 = min(cx2, kx2)
                iy2 = min(cy2, ky2)
                iw = max(0.0, ix2 - ix1)
                ih = max(0.0, iy2 - iy1)
                inter = iw * ih
                if inter <= 0.0:
                    continue

                k_area = max(0.0, kx2 - kx1) * max(0.0, ky2 - ky1)
                union = c_area + k_area - inter
                iou = inter / union if union > 0.0 else 0.0
                min_area = min(c_area, k_area)
                contain = inter / min_area if min_area > 0.0 else 0.0
                if iou > iou_threshold or contain > contain_threshold:
                    suppressed = True
                    break

            if not suppressed:
                kept.append(cand)

        return kept

    @classmethod
    def _detect_wings_boxes(
        cls,
        model_det,
        img: np.ndarray,
        imgsz: int = YOLO_DET_IMAGE_SIZE,
        conf: float = YOLO_DET_CONFIDENCE,
        use_fp16: bool = False,
        device=None,
        max_det: int = 600,
        should_stop=None,
    ) -> List[Tuple[int, int, int, int]]:
        """
        Обнаружить рамки крыльев на BGR-изображении (алгоритм Voronoi Home-Zone + Band-2/Band-1).

        Три ветки по геометрии скана (устраняют мёртвую зону масштаба 62-145 px детектора):
        1. long_side < 3000: одиночный проход imgsz, fallback imgsz=640 при 0 детекций.
        2. long_side >= 3000 и aspect >= 2.1: 1D-тайлы вдоль длинной стороны (Voronoi) при <=640
           + глобальный контекстный проход <=960; fallback на 2D 3400x3400 @ 1280 при 0 или <5 на >=15 МП.
        3. long_side >= 3000 и aspect < 2.1: одиночный проход 5000x5000 @ 1600 (если обе стороны <=5000)
           либо полосы 5000x3800 / 3800x5000 (min_ov=900, Voronoi) @ 1600 + Dead-Zone / Low-DPI Safety Net
           (пробы 480 + 896 и адаптивный Band-2 2D-тайлинг 1200-2400 @ 1280).
        """
        if img is None or img.size == 0:
            return []
        if should_stop is not None and should_stop():
            return []

        h, w = img.shape[:2]

        def _make_kwargs(target_imgsz: int, target_max_det: int = max_det) -> dict:
            kw = {
                "imgsz": int(target_imgsz),
                "conf": conf,
                "max_det": int(target_max_det),
                "verbose": False,
            }
            if use_fp16:
                kw["half"] = True
            if device is not None and str(device) != "cpu":
                kw["device"] = str(device)
            return kw

        def _run_full_clamped(target_imgsz: int) -> List[Tuple[float, float, float, float, float]]:
            det_res = cls._run_det_single(model_det, img, _make_kwargs(target_imgsz, max_det))
            out_boxes: List[Tuple[float, float, float, float, float]] = []
            for fx1, fy1, fx2, fy2, fc in cls._extract_det_boxes_with_conf(det_res):
                gx1 = max(0.0, min(float(w), fx1))
                gy1 = max(0.0, min(float(h), fy1))
                gx2 = max(0.0, min(float(w), fx2))
                gy2 = max(0.0, min(float(h), fy2))
                if gx2 > gx1 and gy2 > gy1:
                    out_boxes.append((gx1, gy1, gx2, gy2, fc))
            return out_boxes

        long_side = max(w, h)
        short_side = max(1, min(w, h))
        aspect = long_side / float(short_side)
        mp = (w * h) / 1e6

        # Ветка 1: обычные / малые кадры (long_side < 3000)
        if long_side < 3000:
            raw = _run_full_clamped(imgsz)
            if not raw and int(imgsz) != 640 and not (should_stop is not None and should_stop()):
                raw.extend(_run_full_clamped(640))
            merged = cls._nms_boxes(raw, iou_threshold=0.45, contain_threshold=0.75)
            return [(int(x1), int(y1), int(x2), int(y2)) for x1, y1, x2, y2, _c in merged]

        try:
            # Ветка 2: вытянутые ленты и семейные полосы (long_side >= 3000, aspect >= 2.1)
            if aspect >= 2.1:
                tile_len = max(1, int(round(short_side * 1.35)))
                min_ov = int(round(short_side * 0.35))
                tile_imgsz = max(320, min(int(imgsz), 640))
                full_imgsz = max(320, min(int(imgsz), 960))
                tile_kw = _make_kwargs(tile_imgsz, min(max_det, 400))

                if h >= w:
                    raw = cls._run_tiled_detect(
                        model_det, img, w, tile_len, 0, min_ov, tile_kw, should_stop=should_stop
                    )
                else:
                    raw = cls._run_tiled_detect(
                        model_det, img, tile_len, h, min_ov, 0, tile_kw, should_stop=should_stop
                    )

                if should_stop is not None and should_stop():
                    return []

                # Глобальный контекстный проход (imgsz <= 960) страхует стыки тайлов и крупные крылья
                try:
                    raw.extend(_run_full_clamped(full_imgsz))
                except Exception as full_exc:
                    logger.debug("Контекстный проход детектора пропущен: %s", full_exc)

                merged = cls._nms_boxes(raw, iou_threshold=0.45, contain_threshold=0.75)

                # Страховочный fallback на 2D 3400x3400 @ 1280 при 0 или подозрительно малом числе крыльев
                if (len(merged) == 0 or (mp >= 15.0 and len(merged) < 5)) and not (
                    should_stop is not None and should_stop()
                ):
                    raw_2d = cls._run_tiled_detect(
                        model_det,
                        img,
                        3400,
                        3400,
                        800,
                        800,
                        _make_kwargs(1280, min(max_det, 400)),
                        should_stop=should_stop,
                    )
                    if should_stop is not None and should_stop():
                        return []
                    merged = cls._nms_boxes(raw + raw_2d, iou_threshold=0.45, contain_threshold=0.75)

                return [(int(x1), int(y1), int(x2), int(y2)) for x1, y1, x2, y2, _c in merged]

            # Ветка 3: крупные 2D-сканы и листы (long_side >= 3000, aspect < 2.1)
            if long_side <= 5000 and short_side <= 5000:
                max_tw, max_th = 5000, 5000
                tile_max_det = max_det
            elif h >= w:
                max_tw, max_th = 5000, 3800
                tile_max_det = min(max_det, 400)
            else:
                max_tw, max_th = 3800, 5000
                tile_max_det = min(max_det, 400)

            strip_imgsz = max(1280, min(1600, int(round(max(imgsz, 1600)))))
            raw = cls._run_tiled_detect(
                model_det,
                img,
                max_tw,
                max_th,
                900,
                900,
                _make_kwargs(strip_imgsz, tile_max_det),
                should_stop=should_stop,
            )
            if should_stop is not None and should_stop():
                return []

            merged = cls._nms_boxes(raw, iou_threshold=0.45, contain_threshold=0.75)

            # Dead-Zone / Low-DPI Safety Net (активируется только при 0 / <5 на >=8 МП / попадании в мёртвую зону)
            need_fallback = False
            if len(merged) == 0:
                need_fallback = True
            elif mp >= 8.0 and len(merged) < 5:
                need_fallback = True
            else:
                actual_tile_long = max(min(w, max_tw), min(h, max_th))
                eff_scale = strip_imgsz / float(max(1, actual_tile_long))
                med_net_w = float(np.median([b[2] - b[0] for b in merged])) * eff_scale
                med_conf = float(np.median([b[4] for b in merged]))
                if (60.0 <= med_net_w <= 152.0) and med_conf < 0.78:
                    need_fallback = True

            if need_fallback and not (should_stop is not None and should_stop()):
                raw_b1 = _run_full_clamped(480)
                if should_stop is not None and should_stop():
                    return []
                raw_b1.extend(_run_full_clamped(896))
                merged_b1 = cls._nms_boxes(raw + raw_b1, iou_threshold=0.45, contain_threshold=0.75)
                if len(merged_b1) > len(merged):
                    merged = merged_b1

                if len(merged) >= 5 and not (should_stop is not None and should_stop()):
                    med_w = float(np.median([b[2] - b[0] for b in merged]))
                    if med_w < 420.0:
                        fine_tile = max(1200, min(2400, int(round(med_w * 5.8))))
                        fine_ov = max(300, int(round(fine_tile * 0.28)))
                        raw_fine = cls._run_tiled_detect(
                            model_det,
                            img,
                            fine_tile,
                            fine_tile,
                            fine_ov,
                            fine_ov,
                            _make_kwargs(1280, min(max_det, 400)),
                            should_stop=should_stop,
                        )
                        if should_stop is not None and should_stop():
                            return []
                        merged = cls._nms_boxes(
                            raw + raw_b1 + raw_fine, iou_threshold=0.45, contain_threshold=0.75
                        )

            return [(int(x1), int(y1), int(x2), int(y2)) for x1, y1, x2, y2, _c in merged]
        except Exception as exc:
            logger.warning("Ошибка тайлинга детектора, откат на одиночный проход: %s", exc)
            if should_stop is not None and should_stop():
                return []
            fallback_boxes = _run_full_clamped(imgsz)
            merged_fb = cls._nms_boxes(fallback_boxes, iou_threshold=0.45, contain_threshold=0.75)
            return [(int(x1), int(y1), int(x2), int(y2)) for x1, y1, x2, y2, _c in merged_fb]

    @staticmethod
    def _subpixel_vein_snap(
        img_bgr: np.ndarray,
        x: float,
        y: float,
        radius: int = 2,
        max_shift: float = 1.5,
    ) -> Tuple[float, float]:
        """
        Мягкое субпиксельное уточнение координаты точки к центру тёмного перекрёстка жилок.
        Срабатывает только при достаточном локальном контрасте жилки (>= 18 ед. яркости)
        и сдвигает точку не более чем на max_shift пикселей от предсказания YOLO.
        """
        h, w = img_bgr.shape[:2]
        ix, iy = int(round(x)), int(round(y))
        r = radius + 1
        if ix - r < 0 or iy - r < 0 or ix + r >= w or iy + r >= h:
            return float(x), float(y)

        patch = img_bgr[iy - r : iy + r + 1, ix - r : ix + r + 1]
        if patch.size == 0:
            return float(x), float(y)

        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        contrast = float(np.max(gray) - np.min(gray))
        if contrast < 18.0:
            # На синтетических или однородных участках не меняем координату
            return float(x), float(y)

        # Инвертируем яркость (жилка тёмная -> вес выше) и накладываем гауссово окно вокруг (x, y)
        darkness = float(np.max(gray)) - gray
        yy, xx = np.mgrid[-r : r + 1, -r : r + 1].astype(np.float32)
        dx0 = float(x - ix)
        dy0 = float(y - iy)
        gauss = np.exp(-((xx - dx0) ** 2 + (yy - dy0) ** 2) / (2.0 * (1.35 ** 2)))
        weights = (darkness ** 1.5) * gauss
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-6:
            return float(x), float(y)

        shift_x = float(np.sum(weights * xx) / w_sum) - dx0
        shift_y = float(np.sum(weights * yy) / w_sum) - dy0
        # Демпфируем сдвиг (0.45) и жёстко ограничиваем радиусом max_shift
        shift_x = float(np.clip(shift_x * 0.45, -max_shift, max_shift))
        shift_y = float(np.clip(shift_y * 0.45, -max_shift, max_shift))
        return float(x + shift_x), float(y + shift_y)

    @staticmethod
    def _validate_pose_keypoints(
        kpt: np.ndarray,
        confs: Optional[np.ndarray],
        crop_w: int,
        crop_h: int,
    ) -> Tuple[bool, str]:
        """
        Проверить 8 ключевых точек крыла и их уверенность.

        Допускается ровно 1 точка с уверенностью в диапазоне [0.02, 0.5)
        (например, кончик радиальной ячейки kp1 на светлых слайд-сканах),
        если остальные 7 точек имеют conf >= 0.5, средняя уверенность >= 0.70,
        а сама низкоуверенная точка не сидит в (0, 0) и лежит строго внутри кропа
        (1 <= x <= crop_w - 2 и 1 <= y <= crop_h - 2).
        """
        if len(kpt) != 8 or not np.isfinite(kpt).all():
            return False, "missing/non-finite"
        if any(px <= 0 or py <= 0 or px >= crop_w or py >= crop_h for px, py in kpt):
            return False, "out-of-crop"

        if confs is not None:
            if len(confs) != 8 or not np.isfinite(confs).all():
                return False, "low-confidence"
            high_conf_count = int(np.sum(confs >= 0.5))
            mean_conf = float(np.mean(confs))
            if high_conf_count < 7 or mean_conf < 0.70 or bool(np.any(confs < 0.02)):
                return False, "low-confidence"
            if high_conf_count < 8:
                low_indices = np.where(confs < 0.5)[0]
                for idx in low_indices:
                    lx = float(kpt[idx][0])
                    ly = float(kpt[idx][1])
                    if not (1.0 <= lx <= (crop_w - 2.0) and 1.0 <= ly <= (crop_h - 2.0)):
                        return False, "low-confidence-edge"

        return True, "ok"

    @staticmethod
    def _extract_FirstValidPose(pose_results, crop_w: int, crop_h: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Извлечь (kpt_xy [8, 2], conf [8]) из ответа model_pose для одного кропа."""
        for pose in pose_results:
            if getattr(pose, "keypoints", None) is None:
                continue
            kpts = pose.keypoints.xy.cpu().numpy()
            if len(kpts) == 0:
                continue
            confs = pose.keypoints.conf
            confs_np = confs.cpu().numpy() if confs is not None else None
            for pose_idx, kpt in enumerate(kpts):
                c_vec = confs_np[pose_idx] if confs_np is not None else None
                is_valid_pose, _reason = ProcessingWorker._validate_pose_keypoints(kpt, c_vec, crop_w, crop_h)
                if not is_valid_pose:
                    continue
                if c_vec is None:
                    c_vec = np.ones(8, dtype=np.float32)
                return kpt.astype(np.float64), c_vec.astype(np.float64)
        return None

    @classmethod
    def recognize_wing_in_bbox(
        cls,
        image_path_or_rgb: Union[str, Path, np.ndarray],
        bbox: BBox,
        model_pose,
        device=None,
        model_stage2=None,
        model_subpixel=None,
        model_stage2_portable=None,
    ) -> Optional[Wing]:
        """
        Распознать 8 точек крыла внутри указанной пользователем рамки BBox.
        Использует активный профиль мощности (включая TTA, если включён) и, при наличии
        рефайнеров (model_stage2 / model_subpixel / model_stage2_portable), полный каскад Var D-rayP4.
        """
        if model_pose is None:
            return None
        try:
            if isinstance(image_path_or_rgb, np.ndarray):
                img_rgb = image_path_or_rgb
            else:
                img_rgb = read_rgb(image_path_or_rgb)
            if img_rgb is None or img_rgb.size == 0:
                return None

            h, w = img_rgb.shape[:2]
            x1 = int(round(min(bbox.x1, bbox.x2)))
            y1 = int(round(min(bbox.y1, bbox.y2)))
            x2 = int(round(max(bbox.x1, bbox.x2)))
            y2 = int(round(max(bbox.y1, bbox.y2)))

            profile = HardwareProfiler.get_active_profile()
            scales = profile.tta_scales if (profile and profile.use_tta) else (1.0,)

            crops_bgr = []
            crop_offsets = []
            for scale in scales:
                margin = int(round(BBOX_MARGIN * scale))
                x1m, y1m = max(0, x1 - margin), max(0, y1 - margin)
                x2m, y2m = min(w, x2 + margin), min(h, y2 + margin)
                if x2m - x1m < 10 or y2m - y1m < 10:
                    continue
                c_bgr = cv2.cvtColor(img_rgb[y1m:y2m, x1m:x2m], cv2.COLOR_RGB2BGR)
                crops_bgr.append(c_bgr)
                crop_offsets.append((x1m, y1m, c_bgr.shape[1], c_bgr.shape[0]))

            if not crops_bgr:
                return None

            ctx = torch.inference_mode() if TORCH_AVAILABLE else None
            if ctx is not None:
                ctx.__enter__()
            try:
                pose_device = str(device) if (device is not None and str(device) != "cpu") else None
                pose_batches = cls._run_pose_batch(model_pose, crops_bgr, device=pose_device)
            finally:
                if ctx is not None:
                    ctx.__exit__(None, None, None)

            scale_preds = []
            for (x1m, y1m, cw, ch), pose_res in zip(crop_offsets, pose_batches):
                extracted = cls._extract_FirstValidPose(pose_res, cw, ch)
                if extracted is not None:
                    kpt_crop, conf_vec = extracted
                    global_xy = np.column_stack([kpt_crop[:, 0] + x1m, kpt_crop[:, 1] + y1m])
                    scale_preds.append((global_xy, conf_vec))

            if not scale_preds:
                return None

            base_xy, base_conf = scale_preds[0]
            if len(scale_preds) > 1:
                ensemble_xy = np.zeros_like(base_xy)
                for kp_i in range(8):
                    pts_i = [base_xy[kp_i]]
                    wts_i = [float(base_conf[kp_i]) * 1.25]  # Базовый кроп имеет приоритетный вес
                    for aug_xy, aug_conf in scale_preds[1:]:
                        dist = float(np.hypot(aug_xy[kp_i, 0] - base_xy[kp_i, 0], aug_xy[kp_i, 1] - base_xy[kp_i, 1]))
                        if dist <= 10.0:
                            pts_i.append(aug_xy[kp_i])
                            wts_i.append(float(aug_conf[kp_i]))
                    wts_arr = np.asarray(wts_i, dtype=np.float64)[:, None]
                    pts_arr = np.asarray(pts_i, dtype=np.float64)
                    ensemble_xy[kp_i] = np.sum(pts_arr * wts_arr, axis=0) / np.sum(wts_arr)
            else:
                ensemble_xy = base_xy

            yolo_points = [(float(ensemble_xy[i, 0]), float(ensemble_xy[i, 1])) for i in range(8)]
            yolo_wing_points = [yolo_points[YOLO_TO_WINGSDIG[i]] for i in range(8)]
            has_refiners = (
                (model_stage2 is not None or model_stage2_portable is not None)
                and TORCH_AVAILABLE
                and crops_bgr[0].size > 0
            )
            stage1_points = []
            stage2_points = []
            if has_refiners:
                base_x1m, base_y1m = crop_offsets[0][0], crop_offsets[0][1]
                yolo_points_crop = [
                    (float(ensemble_xy[i, 0] - base_x1m), float(ensemble_xy[i, 1] - base_y1m))
                    for i in range(8)
                ]
                ref_device = device if device is not None else "cpu"
                with torch.inference_mode():
                    refined_pts, stage1_wd = cls._assemble_var_d_ray_p4_points(
                        crop_bgr=crops_bgr[0],
                        yolo_points_crop=yolo_points_crop,
                        x1m=base_x1m,
                        y1m=base_y1m,
                        model_stage2=model_stage2,
                        model_subpixel=model_subpixel,
                        model_stage2_portable=model_stage2_portable,
                        device=ref_device,
                    )
                snapped_pts = [(float(round(pt[0])), float(round(pt[1]))) for pt in refined_pts]
                snapped_s1 = [(float(round(pt[0])), float(round(pt[1]))) for pt in stage1_wd]
                if model_stage2 is not None:
                    stage1_points = [WingPoint(x=pt[0], y=pt[1]) for pt in snapped_s1]
                stage2_points = [WingPoint(x=pt[0], y=pt[1]) for pt in snapped_pts]
            else:
                calibrated_pts = cls._apply_kartashov_vein_axis_calibration(yolo_wing_points)
                snapped_pts = [(float(round(pt[0])), float(round(pt[1]))) for pt in calibrated_pts]

            snapped_yolo = [(float(round(pt[0])), float(round(pt[1]))) for pt in yolo_wing_points]
            wing = Wing(
                points=[WingPoint(x=pt[0], y=pt[1]) for pt in snapped_pts],
                bbox=BBox(x1, y1, x2, y2),
                points_yolo=[WingPoint(x=pt[0], y=pt[1]) for pt in snapped_yolo],
                points_stage1=stage1_points,
                points_stage2=stage2_points,
                point_sources=['bbox'] * 8,
            )
            wing.analyze(image_height=h, image_width=w)
            return wing
        except Exception as exc:
            logger.warning("Не удалось распознать крыло в рамке: %s", exc)
        return None

    def run(self):
        """Основной метод обработки с адаптацией под вычислительный профиль ПК"""
        if not TORCH_AVAILABLE:
            detail = TORCH_IMPORT_ERROR or "unknown import error"
            self.error.emit(f"Нейросетевой движок недоступен: {detail}")
            return

        try:
            profile = self.compute_profile or HardwareProfiler.get_active_profile()
            batch_size = max(1, int(getattr(profile, "pose_batch_size", POSE_BATCH_SIZE)))
            if str(self.device).lower().startswith("mps"):
                # На MPS батчи > 1 для model_pose вызывают таймаут NMS ("NMS time limit 2.400s exceeded")
                # и потерю крыльев; batch_size = 1 работает быстрее и без пропусков.
                batch_size = 1
            use_tta = bool(getattr(profile, "use_tta", False))
            tta_scales = tuple(getattr(profile, "tta_scales", (1.0,))) if use_tta else (1.0,)
            use_fp16 = bool(getattr(profile, "use_fp16", False)) and (str(self.device).startswith("cuda"))
            det_conf = float(getattr(profile, "det_conf", YOLO_DET_CONFIDENCE))
            profile_det_imgsz = int(getattr(profile, "det_imgsz", YOLO_DET_IMAGE_SIZE))
            pose_imgsz = int(getattr(profile, "pose_imgsz", YOLO_POSE_IMAGE_SIZE))

            results = {}
            file_errors = []
            total = len(self.image_paths)

            # Параллельный предзагрузчик следующего скана с диска во время работы GPU/CPU.
            # Ограничиваем предзагрузку по площади кадра (<= 60 МП), чтобы сверхбольшие сканы
            # (например, 432 МП) не загружались одновременно по 5 штук в ОЗУ.
            def _can_prefetch(p: Path) -> bool:
                try:
                    w_img, h_img = image_size(p)
                    return (w_img * h_img) <= 60_000_000
                except Exception:
                    return False

            prefetch_pool = None
            prefetch_futures = {}
            prefetch_checked = set()
            if total > 1 and getattr(profile, "io_workers", 1) > 1 and not getattr(profile, "aggressive_gc", False):
                workers = min(4, int(profile.io_workers), total)
                prefetch_pool = ThreadPoolExecutor(max_workers=workers)
                for p in self.image_paths[: workers + 1]:
                    if p not in prefetch_checked:
                        prefetch_checked.add(p)
                        if _can_prefetch(p):
                            prefetch_futures[p] = prefetch_pool.submit(read_rgb, p)

            try:
                with torch.inference_mode():
                    for i, path in enumerate(self.image_paths):
                        if self._stop:
                            break

                        # Запускаем предзагрузку следующих файлов в очереди
                        if prefetch_pool is not None:
                            lookahead_idx = i + 2
                            if lookahead_idx < total:
                                next_p = self.image_paths[lookahead_idx]
                                if next_p not in prefetch_futures and next_p not in prefetch_checked:
                                    prefetch_checked.add(next_p)
                                    if _can_prefetch(next_p):
                                        prefetch_futures[next_p] = prefetch_pool.submit(read_rgb, next_p)

                        try:
                            mode_badge = " [TTA]" if len(tta_scales) > 1 else ""
                            self.progress.emit(i + 1, total, f"Обработка{mode_badge}: {path.name}")

                            if path in prefetch_futures:
                                img_rgb = prefetch_futures.pop(path).result()
                            else:
                                img_rgb = read_rgb(path)

                            if img_rgb is None or img_rgb.size == 0:
                                continue
                            h, w = img_rgb.shape[:2]
                            img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

                            # На сверхбольших сканах (>3200 px) используем повышенное разрешение детектора из профиля
                            effective_det_imgsz = (
                                profile_det_imgsz if max(w, h) >= 3200 else YOLO_DET_IMAGE_SIZE
                            )

                            wings = []
                            raw_boxes = self._detect_wings_boxes(
                                self.model_det,
                                img,
                                imgsz=effective_det_imgsz,
                                conf=det_conf,
                                use_fp16=use_fp16,
                                device=self.device,
                                max_det=600,
                                should_stop=lambda: not self.is_running,
                            )

                            # Собираем боксы крыльев
                            detected_boxes = []
                            for x1, y1, x2, y2 in raw_boxes:
                                x1m, y1m = max(0, x1 - BBOX_MARGIN), max(0, y1 - BBOX_MARGIN)
                                x2m, y2m = min(w, x2 + BBOX_MARGIN), min(h, y2 + BBOX_MARGIN)
                                base_crop = img[y1m:y2m, x1m:x2m]
                                if base_crop.size == 0:
                                    continue
                                detected_boxes.append((x1, y1, x2, y2, x1m, y1m, x2m, y2m, base_crop))

                            # Формируем общий список кропов (с учётом TTA-масштабов, если включён ансамбль)
                            # Каждый элемент flat_tasks: (box_idx, scale_idx, x1m_s, y1m_s, crop_s)
                            flat_tasks = []
                            for box_idx, (x1, y1, x2, y2, x1m, y1m, x2m, y2m, base_crop) in enumerate(detected_boxes):
                                flat_tasks.append((box_idx, 0, x1m, y1m, base_crop))
                                if len(tta_scales) > 1:
                                    for s_idx, scale in enumerate(tta_scales[1:], start=1):
                                        margin_s = max(4, int(round(BBOX_MARGIN * scale)))
                                        sx1 = max(0, x1 - margin_s)
                                        sy1 = max(0, y1 - margin_s)
                                        sx2 = min(w, x2 + margin_s)
                                        sy2 = min(h, y2 + margin_s)
                                        scrop = img[sy1:sy2, sx1:sx2]
                                        if scrop.size > 0 and scrop.shape[0] >= 16 and scrop.shape[1] >= 16:
                                            flat_tasks.append((box_idx, s_idx, sx1, sy1, scrop))

                            # Прогоняем все кропы через model_pose крупными батчами
                            box_predictions = {b_idx: [] for b_idx in range(len(detected_boxes))}
                            for batch_start in range(0, len(flat_tasks), batch_size):
                                if self._stop:
                                    break
                                batch_slice = flat_tasks[batch_start : batch_start + batch_size]
                                batch_crops = [t[4] for t in batch_slice]
                                pose_batches = self._run_pose_batch(
                                    self.model_pose,
                                    batch_crops,
                                    imgsz=pose_imgsz,
                                    half=use_fp16,
                                    device=self.device,
                                )
                                for (b_idx, s_idx, sx1, sy1, scrop), pose_res in zip(batch_slice, pose_batches):
                                    box_predictions[b_idx].append((s_idx, sx1, sy1, scrop, pose_res))

                            # Собираем итоговые точки по каждому крылу
                            for b_idx, (x1, y1, x2, y2, x1m, y1m, x2m, y2m, crop) in enumerate(detected_boxes):
                                preds_for_box = box_predictions.get(b_idx, [])
                                if not preds_for_box:
                                    continue

                                crop_h, crop_w = crop.shape[:2]

                                # Базовый кроп (scale_idx == 0)
                                base_pose_results = preds_for_box[0][4]
                                aug_entries = preds_for_box[1:]

                                # Собираем ансамбль TTA, если есть дополнительные масштабы
                                aug_valid_global = []
                                for _s_idx, sx1, sy1, scrop, s_pose_res in aug_entries:
                                    sh, sw = scrop.shape[:2]
                                    ext = self._extract_FirstValidPose(s_pose_res, sw, sh)
                                    if ext is not None:
                                        s_kpt, s_conf = ext
                                        g_xy = np.column_stack([s_kpt[:, 0] + sx1, s_kpt[:, 1] + sy1])
                                        aug_valid_global.append((g_xy, s_conf))

                                for pose in base_pose_results:
                                    if pose.keypoints is None:
                                        continue

                                    kpts = pose.keypoints.xy.cpu().numpy()
                                    if len(kpts) == 0:
                                        continue

                                    confidences = pose.keypoints.conf
                                    confidences = confidences.cpu().numpy() if confidences is not None else None
                                    for pose_idx, kpt in enumerate(kpts):
                                        if len(kpt) != 8:
                                            continue

                                        c_vec = confidences[pose_idx] if confidences is not None else None
                                        is_valid_pose, reject_reason = self._validate_pose_keypoints(
                                            kpt, c_vec, crop_w, crop_h
                                        )
                                        if not is_valid_pose:
                                            if reject_reason in ("missing/non-finite", "out-of-crop"):
                                                logger.warning("Rejected missing/out-of-crop landmarks for %s", path)
                                            else:
                                                logger.warning(
                                                    "Rejected low-confidence landmarks (%s) for %s",
                                                    reject_reason,
                                                    path,
                                                )
                                            continue
                                        if c_vec is not None and int(np.sum(c_vec >= 0.5)) < 8:
                                            logger.debug(
                                                "Accepted 7/8 high-conf pose for %s (min_conf=%.3f, mean=%.3f)",
                                                path.name,
                                                float(np.min(c_vec)),
                                                float(np.mean(c_vec)),
                                            )

                                        base_conf_vec = (
                                            c_vec
                                            if c_vec is not None
                                            else np.ones(8, dtype=np.float32)
                                        )

                                        # Если есть валидные TTA-предсказания, усредняем с весами уверенности
                                        if aug_valid_global:
                                            yolo_points_crop = []
                                            for kp_i in range(8):
                                                bx_g = float(kpt[kp_i][0] + x1m)
                                                by_g = float(kpt[kp_i][1] + y1m)
                                                pts_x = [bx_g]
                                                pts_y = [by_g]
                                                wts = [float(base_conf_vec[kp_i]) * 1.35]
                                                for aug_xy, aug_c in aug_valid_global:
                                                    ax_g = float(aug_xy[kp_i, 0])
                                                    ay_g = float(aug_xy[kp_i, 1])
                                                    if np.hypot(ax_g - bx_g, ay_g - by_g) <= 9.0:
                                                        pts_x.append(ax_g)
                                                        pts_y.append(ay_g)
                                                        wts.append(float(aug_c[kp_i]))
                                                w_sum = sum(wts)
                                                ens_gx = sum(px_v * w_v for px_v, w_v in zip(pts_x, wts)) / w_sum
                                                ens_gy = sum(py_v * w_v for py_v, w_v in zip(pts_y, wts)) / w_sum
                                                yolo_points_crop.append((ens_gx - x1m, ens_gy - y1m))
                                        else:
                                            yolo_points_crop = [(float(px), float(py)) for px, py in kpt]

                                        # Масштабно-инвариантное уточнение Var D-rayP4:
                                        # Reinhard BGR нормализация для 2-pass Stage2 + SubPixel,
                                        # консенсус с Portable на P1/P3/P6, калибровка «Порода по крыльям» v.2.5
                                        # и привязка пересечения осей жилок на P4.
                                        yolo_points = [(px + x1m, py + y1m) for px, py in yolo_points_crop]
                                        yolo_wing_points = [yolo_points[YOLO_TO_WINGSDIG[i]] for i in range(8)]

                                        has_refiners = (
                                            self.model_stage2 is not None
                                            or self.model_stage2_portable is not None
                                        )
                                        if has_refiners and crop.size > 0:
                                            final_points, mac_stage1_wing_points = (
                                                self._assemble_var_d_ray_p4_points(
                                                    crop_bgr=crop,
                                                    yolo_points_crop=yolo_points_crop,
                                                    x1m=x1m,
                                                    y1m=y1m,
                                                    model_stage2=self.model_stage2,
                                                    model_subpixel=self.model_subpixel,
                                                    model_stage2_portable=self.model_stage2_portable,
                                                    device=self.device,
                                                )
                                            )
                                        else:
                                            mac_stage1_wing_points = list(yolo_wing_points)
                                            yolo_wing_points = self._apply_kartashov_vein_axis_calibration(
                                                yolo_wing_points
                                            )
                                            final_points = list(yolo_wing_points)

                                        # Округление до целых пикселей для 100% сквозной синхронизации с tpsDig2 и Excel «Порода по крыльям» v.2.5 в. 2.5
                                        final_points = [(float(round(pt[0])), float(round(pt[1]))) for pt in final_points]
                                        yolo_wing_points = [(float(round(pt[0])), float(round(pt[1]))) for pt in yolo_wing_points]
                                        mac_stage1_wing_points = [(float(round(pt[0])), float(round(pt[1]))) for pt in mac_stage1_wing_points]

                                        active_pts = final_points if has_refiners else yolo_wing_points
                                        active_src = 'stage2' if has_refiners else 'yolo'
                                        stage1_points = [WingPoint(x=pt[0], y=pt[1]) for pt in mac_stage1_wing_points] if self.model_stage2 else []

                                        wing = Wing(
                                            points=[WingPoint(x=pt[0], y=pt[1]) for pt in active_pts],
                                            bbox=BBox(x1, y1, x2, y2),
                                            points_yolo=[WingPoint(x=pt[0], y=pt[1]) for pt in yolo_wing_points],
                                            points_stage1=stage1_points,
                                            points_stage2=[WingPoint(x=pt[0], y=pt[1]) for pt in final_points] if has_refiners else [],
                                            point_sources=[active_src] * 8
                                        )
                                        wing.analyze(image_height=h, image_width=w)
                                        if wing.analysis.is_valid and all(
                                            np.isfinite(p.x) and np.isfinite(p.y) and 0 <= p.x < w and 0 <= p.y < h
                                            for p in wing.points
                                        ):
                                            wings.append(wing)
                                        else:
                                            logger.warning("Rejected invalid landmarks for %s", path)

                            results[str(path)] = wings

                            if getattr(profile, "aggressive_gc", False):
                                del img
                                del img_rgb
                                gc.collect()

                        except Exception as exc:
                            file_errors.append(f"{path.name}: {exc}")
                            logger.exception("Image processing failed: %s", path)
            finally:
                if prefetch_pool is not None:
                    prefetch_pool.shutdown(wait=False)

            self.finished.emit(results)
            if file_errors:
                self.error.emit("Часть файлов не обработана:\n" + "\n".join(file_errors))

            if TORCH_AVAILABLE and torch.cuda.is_available():
                torch.cuda.empty_cache()
                logger.debug("GPU память очищена")

        except Exception as e:
            import traceback
            logger.error(f"Ошибка обработки: {e}", exc_info=True)
            self.error.emit(f"{str(e)}\n{traceback.format_exc()}")

    def _extract_patch(self, img, cx, cy, size, w, h):
        """
        Extract patch centered at (cx, cy).

        Returns:
            patch: The extracted patch (resized to size x size)
            (center_x, center_y): The actual center of the patch in image coordinates
        """
        half = size // 2
        left, top = int(round(cx)) - half, int(round(cy)) - half
        right, bottom = left + size, top + size
        patch = img[max(0, top):min(h, bottom), max(0, left):min(w, right)]
        if not patch.size:
            raise ValueError("Точка уточнения вне изображения")
        patch = cv2.copyMakeBorder(
            patch, max(0, -top), max(0, bottom - h),
            max(0, -left), max(0, right - w), cv2.BORDER_CONSTANT
        )
        return patch, (left + half, top + half)

    @staticmethod
    def _prepare_chw_array(image: np.ndarray) -> np.ndarray:
        """Convert an image patch to normalized CHW float32 array without torchvision."""
        arr = np.ascontiguousarray(image).astype(np.float32) * (1.0 / 255.0)
        arr = np.transpose(arr, (2, 0, 1))
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
        return (arr - mean) / std

    def _prepare_tensor(self, image):
        """
        Convert an RGB image patch to normalized NCHW tensor without torchvision.
        """
        arr = self._prepare_chw_array(image)
        return torch.from_numpy(arr).unsqueeze(0).to(self.device)

    def _refine_point_stage2_only(self, img_rgb, x, y, w, h, skip_stage2=False):
        cx, cy = x, y

        if self.model_stage2 is not None and not skip_stage2:
            patch, (patch_cx, patch_cy) = self._extract_patch(img_rgb, cx, cy, STAGE2_CROP_SIZE, w, h)

            with torch.inference_mode():
                inp = self._prepare_tensor(patch)
                offset = self.model_stage2(inp)[0].cpu().numpy()

            cx = patch_cx + offset[0]
            cy = patch_cy + offset[1]

        return float(cx), float(cy)

    def _refine_point_full(self, img_rgb, x, y, w, h, skip_stage2=False):
        cx, cy = x, y

        if self.model_stage2 is not None and not skip_stage2:
            patch, (patch_cx, patch_cy) = self._extract_patch(img_rgb, cx, cy, STAGE2_CROP_SIZE, w, h)

            with torch.inference_mode():
                inp = self._prepare_tensor(patch)
                offset = self.model_stage2(inp)[0].cpu().numpy()

            cx = patch_cx + offset[0]
            cy = patch_cy + offset[1]

        if self.model_subpixel is not None:
            patch, (patch_cx, patch_cy) = self._extract_patch(img_rgb, cx, cy, SUBPIXEL_CROP_SIZE, w, h)

            with torch.inference_mode():
                inp = self._prepare_tensor(patch)
                offset = self.model_subpixel(inp)[0].cpu().numpy()

            cx = patch_cx + offset[0]
            cy = patch_cy + offset[1]

        return float(cx), float(cy)

    @staticmethod
    def _normalize_crop_for_stage2(crop_bgr: np.ndarray) -> np.ndarray:
        """
        Доменно-гейтированная Reinhard нормализация цвета (BGR mean/std-матчинг)
        для копии кропа Stage2 + SubPixel. На тёплых планшетных сканах (высокий R-B)
        гейт alpha == 0.0 и исходный кроп возвращается без изменений.
        """
        if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim != 3 or crop_bgr.shape[2] < 3:
            return crop_bgr
        f = crop_bgr[:, :, :3].astype(np.float32)
        b, g, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
        rb_diff = float(r.mean() - b.mean())
        gray = 0.114 * b + 0.587 * g + 0.299 * r
        p30 = float(np.percentile(gray, 30))
        dark_m = gray <= p30
        dark_rb = float(r[dark_m].mean() - b[dark_m].mean()) if dark_m.any() else rb_diff

        alpha_rb = float(np.clip((42.0 - rb_diff) / 14.0, 0.0, 1.0))
        alpha_dark = float(np.clip((55.0 - dark_rb) / 20.0, 0.0, 1.0))
        alpha = max(alpha_rb, alpha_dark)
        if alpha <= 1e-4:
            return crop_bgr

        target_mean = (142.0, 189.0, 202.0)
        target_std = (62.0, 46.0, 38.0)
        out = f.copy()
        for ci in range(3):
            ch = f[:, :, ci]
            cm = float(ch.mean())
            cs = float(ch.std())
            ratio = float(np.clip(target_std[ci] / max(cs, 12.0), 0.70, 1.35))
            mapped = (ch - cm) * ratio + target_mean[ci]
            out[:, :, ci] = (1.0 - alpha) * ch + alpha * mapped
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def _snap_vein_ray_intersection(
        crop_bgr: np.ndarray,
        x: float,
        y: float,
        r_in: float = 5.0,
        r_out: float = 17.0,
        min_sep_deg: float = 22.0,
        max_shift: float = 7.0,
        blend: float = 0.65,
    ) -> Tuple[float, float]:
        """
        Геометрическая привязка точки к пересечению осей жилок по Рис. 15 «Порода по крыльям» v.2.5
        (применяется на острой Y-развилке P4 в каноническом масштабе 640 px):
        - Blackhat-карта тёмных жилок (инвариантна к оттенку и освещению).
        - Поиск доминирующих лучей жилок в кольце r in [r_in, r_out] (min_sep_deg=22).
        - Взвешенный PCA для оси каждой жилки и МНК-пересечение осей.
        - Безопасна на границах кропа и на пустых/синтетических изображениях.
        """
        try:
            if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim < 2:
                return float(x), float(y)
            if not (np.isfinite(x) and np.isfinite(y)):
                return float(x), float(y)

            h, w = crop_bgr.shape[:2]
            ix, iy = int(round(x)), int(round(y))
            R = int(np.ceil(r_out)) + 2
            pad = R + 10
            if ix - pad < 0 or iy - pad < 0 or ix + pad >= w or iy + pad >= h:
                return float(x), float(y)

            patch = crop_bgr[iy - pad : iy + pad + 1, ix - pad : ix + pad + 1]
            if patch.size == 0:
                return float(x), float(y)

            if patch.ndim == 3 and patch.shape[2] >= 3:
                gray = cv2.cvtColor(patch[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
            else:
                gray = patch.astype(np.float32)

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
            bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
            bh = np.clip(bg - gray, 0.0, 255.0)

            sub = bh[pad - R : pad + R + 1, pad - R : pad + R + 1]
            if sub.size == 0 or float(sub.max()) < 18.0:
                return float(x), float(y)

            n_ang = 90
            angles = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False)
            radii = np.arange(r_in + 1.0, r_out, 1.0)
            if radii.size == 0:
                return float(x), float(y)

            prof = np.zeros(n_ang, dtype=np.float32)
            for ai, th in enumerate(angles):
                xs = np.clip(np.round(R + radii * np.cos(th)).astype(int), 0, 2 * R)
                ys = np.clip(np.round(R + radii * np.sin(th)).astype(int), 0, 2 * R)
                prof[ai] = float(sub[ys, xs].mean())

            prof_sm = np.convolve(np.pad(prof, 2, mode="wrap"), [0.1, 0.2, 0.4, 0.2, 0.1], mode="valid")
            med_p = float(np.median(prof_sm))

            min_bins = max(3, int(round(min_sep_deg / (360.0 / n_ang))))
            peaks: List[int] = []
            for idx in np.argsort(prof_sm)[::-1]:
                if prof_sm[idx] < max(12.0, med_p * 1.35):
                    break
                if all(min(abs(int(idx) - p), n_ang - abs(int(idx) - p)) >= min_bins for p in peaks):
                    peaks.append(int(idx))
                    if len(peaks) == 3:
                        break

            if len(peaks) < 2:
                return float(x), float(y)

            yy, xx = np.mgrid[-R : R + 1, -R : R + 1].astype(np.float32)
            rr = np.hypot(xx, yy)
            ang_map = np.mod(np.arctan2(yy, xx), 2.0 * np.pi)

            A_rows = []
            b_rows = []
            half_wedge = float(np.deg2rad(15.0))
            for p_idx in peaks:
                th = float(angles[p_idx])
                p_strength = float(prof_sm[p_idx])
                dth = np.abs(np.arctan2(np.sin(ang_map - th), np.cos(ang_map - th)))
                mask = (rr >= r_in) & (rr <= r_out) & (dth <= half_wedge)
                if int(mask.sum()) < 5:
                    continue
                vals = sub[mask]
                wts = np.maximum(vals - 0.35 * float(vals.max()), 0.0) ** 2
                wsum = float(wts.sum())
                if wsum <= 1e-4:
                    continue
                pxs, pys = xx[mask], yy[mask]
                mx = float((wts * pxs).sum() / wsum)
                my = float((wts * pys).sum() / wsum)
                dx, dy = pxs - mx, pys - my
                cxx = float((wts * dx * dx).sum() / wsum)
                cyy = float((wts * dy * dy).sum() / wsum)
                cxy = float((wts * dx * dy).sum() / wsum)
                evals, evecs = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]], dtype=np.float64))
                elong = float(evals[1] / max(evals[0], 0.4))
                if elong < 1.8:
                    continue
                nx, ny = float(evecs[0, 0]), float(evecs[1, 0])
                wt_line = float(np.sqrt(min(elong, 20.0)) * (p_strength / 50.0))
                A_rows.append([wt_line * nx, wt_line * ny])
                b_rows.append(wt_line * (nx * mx + ny * my))

            if len(A_rows) < 2:
                return float(x), float(y)

            A = np.array(A_rows, dtype=np.float64)
            b_vec = np.array(b_rows, dtype=np.float64)
            ATA = A.T @ A
            evals_a = np.linalg.eigvalsh(ATA)
            if evals_a[0] <= 1e-3 or (evals_a[1] / max(evals_a[0], 1e-9)) > 55.0:
                return float(x), float(y)
            sol = np.linalg.solve(ATA, A.T @ b_vec)
            if not np.isfinite(sol).all():
                return float(x), float(y)

            dx0, dy0 = float(x - ix), float(y - iy)
            sx, sy = float(sol[0]) - dx0, float(sol[1]) - dy0
            nrm = float(np.hypot(sx, sy))
            if not np.isfinite(nrm) or nrm > max_shift * 1.65:
                return float(x), float(y)
            if nrm > max_shift and nrm > 1e-9:
                sx *= max_shift / nrm
                sy *= max_shift / nrm
            return float(x + sx * blend), float(y + sy * blend)
        except Exception:
            return float(x), float(y)

    @staticmethod
    def _apply_kartashov_vein_axis_calibration(
        pts: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        """
        Масштабно- и поворотно-инвариантная геометрическая доводка точек 1-8
        на пересечение осевых линий жилок согласно Инструкции А.Б. «Порода по крыльям» v.2.5 (Рис. 15, стр. 13),
        откалиброванная по рецепту Var D-rayP4 (нейтральная по CI на P5-P8).
        """
        if len(pts) != 8:
            return pts
        out = [(float(x), float(y)) for x, y in pts]
        p1x, p1y = out[0]
        p2x, p2y = out[1]
        span = float(np.hypot(p2x - p1x, p2y - p1y))
        if span < 30.0:
            return out

        p3x, p3y = out[2]
        p4x, p4y = out[3]
        p5x, p5y = out[4]
        p6x, p6y = out[5]
        p7x, p7y = out[6]
        p8x, p8y = out[7]

        # Единичный вектор вдоль жилки P4 -> P3
        v43x, v43y = p3x - p4x, p3y - p4y
        n43 = float(np.hypot(v43x, v43y))
        if n43 > 1e-3:
            u43x, u43y = v43x / n43, v43y / n43
        else:
            u43x, u43y = (p2x - p1x) / span, (p2y - p1y) / span

        # Единичный вектор вдоль жилки P4 -> P5
        v45x, v45y = p5x - p4x, p5y - p4y
        n45 = float(np.hypot(v45x, v45y))
        if n45 > 1e-3:
            u45x, u45y = v45x / n45, v45y / n45
        else:
            u45x, u45y = u43x, u43y

        # Единичный вектор базовой оси крыла P1 -> P2 и нормаль к ней
        u12x, u12y = (p2x - p1x) / span, (p2y - p1y) / span
        n12x, n12y = -u12y, u12x  # Нормаль вниз (поперёк крыла)

        # Центрирование базовых точек P1 и P2 (Var D-rayP4)
        out[0] = (p1x - 0.0025 * span * n12x, p1y - 0.0025 * span * n12y)
        out[1] = (p2x - 0.0018 * span * n12x, p2y - 0.0018 * span * n12y)

        # Биссектриса развилки жилок в точке 4 (P4 -> пересечение осей жилок по Рис. 15)
        bx, by = u43x + u45x, u43y + u45y
        nb = float(np.hypot(bx, by))
        if nb > 1e-3:
            bx /= nb
            by /= nb
            shift_p4 = 0.0205 * span
            out[3] = (p4x + shift_p4 * bx, p4y + shift_p4 * by)

        # Проекция точки 3 вдоль оси радиальной жилки P4 -> P3 на пересечение осей (Рис. 15)
        shift_p3 = 0.0022 * span
        out[2] = (p3x + shift_p3 * u43x, p3y + shift_p3 * u43y)

        # Минимальная CI-нейтральная поправка точки 5
        out[4] = (
            p5x + 0.0001 * span * u12x - 0.0004 * span * n12x,
            p5y + 0.0001 * span * u12y - 0.0004 * span * n12y,
        )

        # Минимальная поправка точки 6 вдоль отрезка кубитальной жилки P6 -> P7
        v67x, v67y = p7x - p6x, p7y - p6y
        n67 = float(np.hypot(v67x, v67y))
        if n67 > 1e-3:
            shift_p6 = 0.0004 * span
            out[5] = (p6x + shift_p6 * (v67x / n67), p6y + shift_p6 * (v67y / n67))

        # Минимальная CI-нейтральная поправка точки 7
        out[6] = (
            p7x + 0.0001 * span * u12x + 0.0004 * span * n12x,
            p7y + 0.0001 * span * u12y + 0.0004 * span * n12y,
        )

        # Минимальная поправка точки 8 (дискоидальное смещение DsA)
        out[7] = (
            p8x - 0.0002 * span * u12x - 0.0004 * span * n12x,
            p8y - 0.0002 * span * u12y - 0.0004 * span * n12y,
        )

        return out

    @staticmethod
    def _extract_zero_padded_patch_exact(img_bgr: np.ndarray, cx: float, cy: float, size: int):
        """Точное воспроизведение обучающего кропа для stage2_best.pth и subpixel_best.pth (BGR)."""
        height, width = img_bgr.shape[:2]
        half = size // 2
        x1 = int(max(0, cx - half))
        y1 = int(max(0, cy - half))
        x2 = int(min(width, cx + half))
        y2 = int(min(height, cy + half))
        if x2 <= x1 or y2 <= y1:
            return np.zeros((size, size, 3), dtype=np.uint8), (float(x1 + half), float(y1 + half))
        patch = img_bgr[y1:y2, x1:x2]
        if patch.shape[0] < size or patch.shape[1] < size:
            padded = np.zeros((size, size, 3), dtype=np.uint8)
            ph, pw = patch.shape[:2]
            padded[:ph, :pw] = patch
            patch = padded
        if patch.shape[:2] != (size, size):
            patch = cv2.resize(patch, (size, size))
        return patch, (float(x1 + half), float(y1 + half))

    @classmethod
    def _refine_wing_scale_normalized_models(
        cls,
        crop_bgr: np.ndarray,
        yolo_points_crop: List[Tuple[float, float]],
        x1m: int,
        y1m: int,
        model_stage2=None,
        model_subpixel=None,
        model_stage2_portable=None,
        device="cpu",
    ) -> Tuple[
        List[Tuple[float, float]],
        List[Tuple[float, float]],
        List[Tuple[float, float]],
        List[Tuple[float, float]],
        float,
        np.ndarray,
    ]:
        """
        Масштабно-инвариантное уточнение 8 точек крыла по схеме Var D-rayP4:
        - Нормализация масштаба к канонической длине dist(P0, P1) = 640 px.
        - Для Stage2 (2 итерации, шаговый guard 40 px) + SubPixel (1 проход, guard 40 px)
          применяется доменно-гейтированная Reinhard нормализация цвета (без KP_Y_CORRECTION).
        - Для Stage2Portable (2 итерации) используется оригинальный RGB кроп,
          сохраняются оба состояния: portable1 (guard 38 px) и portable2 (guard 22 px).
        Возвращает (stage1, stage2, portable1, portable2, scale, c_bgr_s).
        """
        ch, cw = crop_bgr.shape[:2]
        p0x, p0y = yolo_points_crop[0]
        p1x, p1y = yolo_points_crop[1]
        span = float(np.hypot(p1x - p0x, p1y - p0y))
        scale = float(np.clip(640.0 / max(span, 120.0), 0.35, 3.2))

        if abs(scale - 1.0) > 0.04:
            sw = max(32, int(round(cw * scale)))
            sh = max(32, int(round(ch * scale)))
            interp = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
            c_bgr_s = cv2.resize(crop_bgr, (sw, sh), interpolation=interp)
        else:
            scale = 1.0
            sw, sh = cw, ch
            c_bgr_s = crop_bgr

        pts_s = np.array([(px * scale, py * scale) for px, py in yolo_points_crop], dtype=np.float64)
        stage1_s = pts_s.copy()
        stage2_s = pts_s.copy()
        portable1_s = pts_s.copy()
        portable2_s = pts_s.copy()

        # 1. Каскад Stage2 (2 итерации, 256x256 BGR) + SubPixel (1 проход, 64x64 BGR) на c_bgr_norm
        if model_stage2 is not None:
            c_bgr_norm = cls._normalize_crop_for_stage2(c_bgr_s)
            s2_indices = list(range(1, 8))  # Точка KP0 пропускается в Stage2 по контракту обучения
            for _ in range(2):
                patches_chw = []
                centers = []
                for idx in s2_indices:
                    patch, center = cls._extract_zero_padded_patch_exact(
                        c_bgr_norm, stage1_s[idx, 0], stage1_s[idx, 1], STAGE2_CROP_SIZE
                    )
                    patches_chw.append(cls._prepare_chw_array(patch))
                    centers.append(center)
                with torch.inference_mode():
                    inp = torch.from_numpy(np.stack(patches_chw)).to(device)
                    offsets = model_stage2(inp).detach().cpu().numpy()
                for idx, center, offset in zip(s2_indices, centers, offsets):
                    nx = center[0] + float(offset[0])
                    ny = center[1] + float(offset[1])
                    if np.hypot(nx - pts_s[idx, 0], ny - pts_s[idx, 1]) <= 40.0:
                        stage1_s[idx, 0] = nx
                        stage1_s[idx, 1] = ny

            stage2_s = stage1_s.copy()
            if model_subpixel is not None:
                sp_patches_chw = []
                sp_centers = []
                for idx in range(8):
                    patch, center = cls._extract_zero_padded_patch_exact(
                        c_bgr_norm, stage2_s[idx, 0], stage2_s[idx, 1], SUBPIXEL_CROP_SIZE
                    )
                    sp_patches_chw.append(cls._prepare_chw_array(patch))
                    sp_centers.append(center)
                with torch.inference_mode():
                    sp_inp = torch.from_numpy(np.stack(sp_patches_chw)).to(device)
                    sp_offsets = model_subpixel(sp_inp).detach().cpu().numpy()
                for idx, center, offset in zip(range(8), sp_centers, sp_offsets):
                    nx = center[0] + float(offset[0])
                    ny = center[1] + float(offset[1])
                    if np.hypot(nx - pts_s[idx, 0], ny - pts_s[idx, 1]) <= 40.0:
                        stage2_s[idx, 0] = nx
                        stage2_s[idx, 1] = ny

        # 2. Каскад Portable (256x256 оригинальный RGB, 2 итерации с сохранением portable1 и portable2)
        if model_stage2_portable is not None:
            c_rgb_s = cv2.cvtColor(c_bgr_s, cv2.COLOR_BGR2RGB)
            half = STAGE2_PORTABLE_CROP_HALF
            size = STAGE2_PORTABLE_CROP_SIZE
            n_iters = max(2, int(STAGE2_PORTABLE_ITERATIONS))
            portable_cur = pts_s.copy()
            for it_idx in range(n_iters):
                p_patches_chw = []
                for idx in range(8):
                    cx, cy = portable_cur[idx, 0], portable_cur[idx, 1]
                    x1 = int(cx) - half
                    y1 = int(cy) - half
                    x2 = int(cx) + half
                    y2 = int(cy) + half
                    pad_l, pad_t = max(0, -x1), max(0, -y1)
                    pad_r, pad_b = max(0, x2 - sw), max(0, y2 - sh)
                    x1c, y1c = max(0, x1), max(0, y1)
                    x2c, y2c = min(sw, x2), min(sh, y2)
                    if x2c > x1c and y2c > y1c:
                        crop_p = c_rgb_s[y1c:y2c, x1c:x2c].copy()
                        if any((pad_l, pad_t, pad_r, pad_b)):
                            crop_p = cv2.copyMakeBorder(
                                crop_p, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101
                            )
                    else:
                        crop_p = np.zeros((size, size, 3), dtype=np.uint8)
                    if crop_p.shape[:2] != (size, size):
                        crop_p = cv2.resize(crop_p, (size, size))
                    p_patches_chw.append(cls._prepare_chw_array(crop_p))
                with torch.inference_mode():
                    p_inp = torch.from_numpy(np.stack(p_patches_chw)).to(device)
                    p_out = model_stage2_portable(p_inp).detach().cpu().numpy()
                for idx, out_vec in enumerate(p_out):
                    dx = float(np.clip(out_vec[0] * half, -STAGE2_PORTABLE_MAX_OFFSET, STAGE2_PORTABLE_MAX_OFFSET))
                    dy = float(np.clip(out_vec[1] * half, -STAGE2_PORTABLE_MAX_OFFSET, STAGE2_PORTABLE_MAX_OFFSET))
                    portable_cur[idx, 0] = np.clip(portable_cur[idx, 0] + dx, 0, sw - 1)
                    portable_cur[idx, 1] = np.clip(portable_cur[idx, 1] + dy, 0, sh - 1)
                if it_idx == 0:
                    portable1_s = portable_cur.copy()
            portable2_s = portable_cur.copy()

        # Анатомические предохранители в каноническом масштабе 640 px от грубой точки YOLO
        max_canonical_shift = 38.0
        max_portable2_shift = 22.0
        out_stage1 = []
        out_stage2 = []
        out_portable1 = []
        out_portable2 = []
        for idx in range(8):
            bx, by = pts_s[idx]

            s1x, s1y = stage1_s[idx]
            if np.hypot(s1x - bx, s1y - by) > max_canonical_shift:
                s1x, s1y = bx, by
            out_stage1.append((float(s1x / scale + x1m), float(s1y / scale + y1m)))

            s2x, s2y = stage2_s[idx]
            if np.hypot(s2x - bx, s2y - by) > max_canonical_shift:
                s2x, s2y = bx, by
            out_stage2.append((float(s2x / scale + x1m), float(s2y / scale + y1m)))

            p1x, p1y = portable1_s[idx]
            if np.hypot(p1x - bx, p1y - by) > max_canonical_shift:
                p1x, p1y = bx, by
            out_portable1.append((float(p1x / scale + x1m), float(p1y / scale + y1m)))

            p2x, p2y = portable2_s[idx]
            if np.hypot(p2x - bx, p2y - by) > max_portable2_shift:
                p2x, p2y = bx, by
            out_portable2.append((float(p2x / scale + x1m), float(p2y / scale + y1m)))

        return out_stage1, out_stage2, out_portable1, out_portable2, scale, c_bgr_s

    def _refine_wing_scale_normalized(
        self,
        crop_bgr: np.ndarray,
        yolo_points_crop: List[Tuple[float, float]],
        x1m: int,
        y1m: int,
    ) -> Tuple[
        List[Tuple[float, float]],
        List[Tuple[float, float]],
        List[Tuple[float, float]],
        List[Tuple[float, float]],
        float,
        np.ndarray,
    ]:
        """Обёртка над _refine_wing_scale_normalized_models для моделей текущего воркера."""
        return self._refine_wing_scale_normalized_models(
            crop_bgr=crop_bgr,
            yolo_points_crop=yolo_points_crop,
            x1m=x1m,
            y1m=y1m,
            model_stage2=self.model_stage2,
            model_subpixel=self.model_subpixel,
            model_stage2_portable=self.model_stage2_portable,
            device=self.device,
        )

    @classmethod
    def _assemble_var_d_ray_p4_points(
        cls,
        crop_bgr: np.ndarray,
        yolo_points_crop: List[Tuple[float, float]],
        x1m: int,
        y1m: int,
        model_stage2=None,
        model_subpixel=None,
        model_stage2_portable=None,
        device="cpu",
    ) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
        """
        Сборка финальных 8 точек крыла по алгоритму Var D-rayP4:
        - P2, P5, P7, P8: stage2_refined
        - P1: консенсус 0.50*portable1 + 0.50*stage2_refined при dist <= 12/sc
        - P3: консенсус 0.55*stage2_refined + 0.45*portable2 при dist <= 12/sc
        - P6: консенсус 0.65*stage1_refined + 0.35*portable1 при dist <= 9/sc (иначе stage1_refined)
        - P4: stage2_refined -> калибровка «Порода по крыльям» v.2.5 -> _snap_vein_ray_intersection на P4.
        Возвращает (final_points_wd, stage1_points_wd).
        """
        stage1_ref, stage2_ref, port1_ref, port2_ref, sc, c_bgr_s = (
            cls._refine_wing_scale_normalized_models(
                crop_bgr=crop_bgr,
                yolo_points_crop=yolo_points_crop,
                x1m=x1m,
                y1m=y1m,
                model_stage2=model_stage2,
                model_subpixel=model_subpixel,
                model_stage2_portable=model_stage2_portable,
                device=device,
            )
        )

        s1_wd = [stage1_ref[YOLO_TO_WINGSDIG[i]] for i in range(8)]
        s2_wd = [stage2_ref[YOLO_TO_WINGSDIG[i]] for i in range(8)]
        pr1_wd = [port1_ref[YOLO_TO_WINGSDIG[i]] for i in range(8)]
        pr2_wd = [port2_ref[YOLO_TO_WINGSDIG[i]] for i in range(8)]

        if model_stage2 is not None:
            final_points = list(s2_wd)
            final_points[5] = s1_wd[5]
            if model_stage2_portable is not None:
                if np.hypot(pr1_wd[0][0] - s2_wd[0][0], pr1_wd[0][1] - s2_wd[0][1]) <= (12.0 / sc):
                    final_points[0] = (
                        0.50 * pr1_wd[0][0] + 0.50 * s2_wd[0][0],
                        0.50 * pr1_wd[0][1] + 0.50 * s2_wd[0][1],
                    )
                if np.hypot(pr2_wd[2][0] - s2_wd[2][0], pr2_wd[2][1] - s2_wd[2][1]) <= (12.0 / sc):
                    final_points[2] = (
                        0.55 * s2_wd[2][0] + 0.45 * pr2_wd[2][0],
                        0.55 * s2_wd[2][1] + 0.45 * pr2_wd[2][1],
                    )
                if np.hypot(pr1_wd[5][0] - s1_wd[5][0], pr1_wd[5][1] - s1_wd[5][1]) <= (9.0 / sc):
                    final_points[5] = (
                        0.65 * s1_wd[5][0] + 0.35 * pr1_wd[5][0],
                        0.65 * s1_wd[5][1] + 0.35 * pr1_wd[5][1],
                    )
        elif model_stage2_portable is not None:
            final_points = list(pr2_wd)
        else:
            final_points = list(s2_wd)

        final_points = cls._apply_kartashov_vein_axis_calibration(final_points)

        if c_bgr_s is not None and c_bgr_s.size > 0 and sc > 0.0:
            lx4 = (final_points[3][0] - x1m) * sc
            ly4 = (final_points[3][1] - y1m) * sc
            nx4, ny4 = cls._snap_vein_ray_intersection(
                c_bgr_s,
                lx4,
                ly4,
                r_in=5.0,
                r_out=17.0,
                min_sep_deg=22.0,
                max_shift=7.0,
                blend=0.65,
            )
            final_points[3] = (float(nx4 / sc + x1m), float(ny4 / sc + y1m))

        return final_points, s1_wd

    def stop(self):
        """Остановить обработку"""
        self._stop = True

    def _refine_point_portable(self, img_rgb, x, y, w, h):
        if self.model_stage2_portable is None:
            return float(x), float(y)

        cx, cy = float(x), float(y)
        for _ in range(STAGE2_PORTABLE_ITERATIONS):
            x1 = int(cx) - STAGE2_PORTABLE_CROP_HALF
            y1 = int(cy) - STAGE2_PORTABLE_CROP_HALF
            x2 = int(cx) + STAGE2_PORTABLE_CROP_HALF
            y2 = int(cy) + STAGE2_PORTABLE_CROP_HALF

            pad_l, pad_t = max(0, -x1), max(0, -y1)
            pad_r, pad_b = max(0, x2 - w), max(0, y2 - h)

            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(w, x2), min(h, y2)

            crop = img_rgb[y1c:y2c, x1c:x2c].copy()
            if any([pad_l, pad_t, pad_r, pad_b]):
                crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REFLECT_101)

            if crop.shape[:2] != (STAGE2_PORTABLE_CROP_SIZE, STAGE2_PORTABLE_CROP_SIZE):
                crop = cv2.resize(crop, (STAGE2_PORTABLE_CROP_SIZE, STAGE2_PORTABLE_CROP_SIZE))

            with torch.inference_mode():
                inp = self._prepare_tensor(crop)
                out = self.model_stage2_portable(inp).cpu().numpy()[0]

            offset_x = np.clip(out[0] * STAGE2_PORTABLE_CROP_HALF, -STAGE2_PORTABLE_MAX_OFFSET, STAGE2_PORTABLE_MAX_OFFSET)
            offset_y = np.clip(out[1] * STAGE2_PORTABLE_CROP_HALF, -STAGE2_PORTABLE_MAX_OFFSET, STAGE2_PORTABLE_MAX_OFFSET)

            cx = np.clip(cx + offset_x, 0, w - 1)
            cy = np.clip(cy + offset_y, 0, h - 1)

        return float(cx), float(cy)
