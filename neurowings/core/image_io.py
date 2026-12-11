"""Canonical EXIF-normalized RGB pixels shared by display and inference."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import math
from numbers import Real
from pathlib import Path
import threading
from typing import TYPE_CHECKING, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None

if TYPE_CHECKING:
    from PyQt5.QtGui import QPixmap

_CACHE_LOCK = threading.RLock()
_PIXMAP_CACHE = OrderedDict()
_RGB_CACHE = OrderedDict()
_DISPLAY_PIXMAP_CACHE = OrderedDict()
_DISPLAY_TILES_CACHE: OrderedDict = OrderedDict()
_PIXMAP_CACHE_MAX = 8
_RGB_CACHE_MAX = 4
_DISPLAY_TILES_CACHE_MAX_ITEMS = 6
_DISPLAY_TILES_CACHE_MAX_PIXELS = 200_000_000

_RGB_CACHE_MAX_PIXELS = 80_000_000
_PRELOAD_MAX_PIXELS = 60_000_000


def _get_qt_gui():
    """Ленивый импорт PyQt5.QtGui, чтобы не нарушать порядок импорта torch -> PyQt5."""
    from PyQt5.QtGui import QImage, QPixmap
    return QImage, QPixmap


def set_pixmap_cache_max_items(max_items: int) -> None:
    """Установить максимальный размер LRU-кэша сканов в зависимости от объёма ОЗУ компьютера."""
    global _PIXMAP_CACHE_MAX, _RGB_CACHE_MAX
    with _CACHE_LOCK:
        _PIXMAP_CACHE_MAX = max(1, int(max_items))
        _RGB_CACHE_MAX = max(1, min(12, _PIXMAP_CACHE_MAX // 2))
        while len(_PIXMAP_CACHE) > _PIXMAP_CACHE_MAX:
            _PIXMAP_CACHE.popitem(last=False)
        while len(_RGB_CACHE) > _RGB_CACHE_MAX:
            _RGB_CACHE.popitem(last=False)
        while len(_DISPLAY_PIXMAP_CACHE) > _PIXMAP_CACHE_MAX:
            _DISPLAY_PIXMAP_CACHE.popitem(last=False)
        max_tiles_items = min(_DISPLAY_TILES_CACHE_MAX_ITEMS, _PIXMAP_CACHE_MAX)
        while len(_DISPLAY_TILES_CACHE) > max_tiles_items:
            _DISPLAY_TILES_CACHE.popitem(last=False)


def _file_cache_key(path):
    p = Path(path)
    try:
        st = p.stat()
        return (str(p.resolve()), st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def evict_image_cache(path) -> None:
    """Безопасно удалить все кэшированные записи для указанного файла изображения."""
    p = Path(path)
    targets = {str(p)}
    try:
        targets.add(str(p.resolve()))
    except OSError:
        pass

    with _CACHE_LOCK:
        for cache in (_PIXMAP_CACHE, _RGB_CACHE, _DISPLAY_TILES_CACHE):
            stale_keys = [
                k for k in cache.keys()
                if isinstance(k, tuple) and len(k) >= 1 and k[0] in targets
            ]
            for k in stale_keys:
                cache.pop(k, None)

        stale_display_keys = [
            k for k in _DISPLAY_PIXMAP_CACHE.keys()
            if (
                isinstance(k, tuple)
                and len(k) >= 1
                and isinstance(k[0], tuple)
                and len(k[0]) >= 1
                and k[0][0] in targets
            )
        ]
        for k in stale_display_keys:
            _DISPLAY_PIXMAP_CACHE.pop(k, None)


def clear_image_cache() -> None:
    """Полностью очистить все кэши изображений (RGB, полные, прокси и тайловые QPixmap)."""
    with _CACHE_LOCK:
        _PIXMAP_CACHE.clear()
        _RGB_CACHE.clear()
        _DISPLAY_PIXMAP_CACHE.clear()
        _DISPLAY_TILES_CACHE.clear()


def read_image_dpi(path: Union[str, Path]) -> Optional[float]:
    """Прочитать DPI из заголовка изображения без загрузки пикселей."""
    try:
        with Image.open(path) as image:
            dpi = image.info.get("dpi")
        # Pillow уже возвращает плотность JFIF с единицей 1 в точках на дюйм.
        if isinstance(dpi, tuple):
            xdpi, ydpi = dpi
            if not (isinstance(xdpi, Real) and isinstance(ydpi, Real) and xdpi > 0 and ydpi > 0):
                return None
            if abs(xdpi - ydpi) / max(xdpi, ydpi) > 0.05:
                return None
            dpi = (float(xdpi) + float(ydpi)) / 2.0
        if isinstance(dpi, Real) and 150.0 <= dpi <= 20000.0:
            return float(dpi)
    except Exception:
        return None
    return None


def read_rgb(path) -> np.ndarray:
    key = _file_cache_key(path)
    if key is not None:
        with _CACHE_LOCK:
            if key in _RGB_CACHE:
                _RGB_CACHE.move_to_end(key)
                return _RGB_CACHE[key]

    with Image.open(str(path)) as image:
        orient = image.getexif().get(274, 1)
        if orient != 1:
            image = ImageOps.exif_transpose(image)
        if image.mode != "RGB":
            image = image.convert("RGB")
        rgb = np.array(image)

    if (
        key is not None
        and rgb is not None
        and rgb.size > 0
        and (rgb.shape[0] * rgb.shape[1]) <= _RGB_CACHE_MAX_PIXELS
    ):
        with _CACHE_LOCK:
            _RGB_CACHE[key] = rgb
            while len(_RGB_CACHE) > _RGB_CACHE_MAX:
                _RGB_CACHE.popitem(last=False)
    return rgb


def read_preview_rgb(path, max_side: int = 2400) -> Tuple[np.ndarray, int, int]:
    """Быстро прочитать уменьшенную EXIF-нормализованную RGB-версию изображения.

    Возвращает кортеж (preview_rgb, orig_w, orig_h), где длинная сторона preview_rgb
    не превышает max_side. Для крупных JPEG используется image.draft для ускорения.
    """
    target_side = max(1, int(max_side))
    resampling = getattr(getattr(Image, "Resampling", Image), "BILINEAR")

    with Image.open(str(path)) as image:
        raw_w, raw_h = image.size
        orient = image.getexif().get(274, 1)
        orig_w, orig_h = (raw_h, raw_w) if orient in (5, 6, 7, 8) else (raw_w, raw_h)

        if image.format == "JPEG" and max(orig_w, orig_h) > target_side:
            try:
                image.draft("RGB", (target_side, target_side))
            except Exception:
                pass

        if orient != 1:
            image = ImageOps.exif_transpose(image)

        if max(image.size) > target_side:
            image.thumbnail((target_side, target_side), resampling)

        if image.mode != "RGB":
            image = image.convert("RGB")

        preview_rgb = np.ascontiguousarray(np.asarray(image, dtype=np.uint8))

    return preview_rgb, int(orig_w), int(orig_h)


def read_pixmap(path) -> "QPixmap":
    key = _file_cache_key(path)
    if key is not None:
        with _CACHE_LOCK:
            if key in _PIXMAP_CACHE:
                _PIXMAP_CACHE.move_to_end(key)
                return _PIXMAP_CACHE[key]

    rgb = read_rgb(path)
    h, w = rgb.shape[:2]
    QImage, QPixmap = _get_qt_gui()
    pixmap = QPixmap.fromImage(QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy())

    if key is not None and not pixmap.isNull():
        with _CACHE_LOCK:
            _PIXMAP_CACHE[key] = pixmap
            while len(_PIXMAP_CACHE) > _PIXMAP_CACHE_MAX:
                _PIXMAP_CACHE.popitem(last=False)

    return pixmap


def read_pixmap_for_display(
    path,
    max_display_side: int = 6000,
    megapixels_threshold: int = 45_000_000,
) -> Tuple["QPixmap", int, int, float, float]:
    """Прочитать QPixmap для отображения на холсте с прокси-масштабированием гигантских сканов.

    Для обычных изображений (<= megapixels_threshold и <= max_display_side) возвращает
    обычный read_pixmap и масштаб (1.0, 1.0) со 100% обратной совместимостью.
    Для гигантских сканов возвращает уменьшенный QPixmap, оригинальные размеры (orig_w, orig_h)
    и коэффициенты пересчёта (scale_x, scale_y) из пикселей прокси в пиксели оригинала.
    """
    max_side = max(1, int(max_display_side))
    orig_w, orig_h = image_size(path)

    if (orig_w * orig_h) <= megapixels_threshold and max(orig_w, orig_h) <= max_side:
        pm = read_pixmap(path)
        return pm, pm.width(), pm.height(), 1.0, 1.0

    file_key = _file_cache_key(path)
    cache_key = (file_key, max_side) if file_key is not None else None
    if cache_key is not None:
        with _CACHE_LOCK:
            if cache_key in _DISPLAY_PIXMAP_CACHE:
                _DISPLAY_PIXMAP_CACHE.move_to_end(cache_key)
                cached_pm, cached_w, cached_h = _DISPLAY_PIXMAP_CACHE[cache_key]
                return (
                    cached_pm,
                    cached_w,
                    cached_h,
                    cached_w / max(1, cached_pm.width()),
                    cached_h / max(1, cached_pm.height()),
                )

    preview_rgb, orig_w, orig_h = read_preview_rgb(path, max_side=max_side)
    ph, pw = preview_rgb.shape[:2]
    QImage, QPixmap = _get_qt_gui()
    pixmap = QPixmap.fromImage(
        QImage(preview_rgb.data, pw, ph, preview_rgb.strides[0], QImage.Format_RGB888).copy()
    )

    if cache_key is not None and not pixmap.isNull():
        with _CACHE_LOCK:
            _DISPLAY_PIXMAP_CACHE[cache_key] = (pixmap, orig_w, orig_h)
            while len(_DISPLAY_PIXMAP_CACHE) > _PIXMAP_CACHE_MAX:
                _DISPLAY_PIXMAP_CACHE.popitem(last=False)

    return (
        pixmap,
        orig_w,
        orig_h,
        orig_w / max(1, pixmap.width()),
        orig_h / max(1, pixmap.height()),
    )


def _read_exif_orientation(image: Image.Image) -> int:
    try:
        return int(image.getexif().get(274, 1))
    except Exception:
        return 1


def _slice_pil_to_tiles(
    image: Image.Image,
    tile_size: int,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> Tuple[List[Tuple[float, float, "QPixmap"]], int]:
    """Нарезать RGB PIL.Image на тайлы QPixmap напрямую без np.asarray()."""
    QImage, QPixmap = _get_qt_gui()
    dw, dh = image.size
    step = max(1, int(tile_size))
    tiles: List[Tuple[float, float, "QPixmap"]] = []
    decoded_pixels = 0

    for y0 in range(0, dh, step):
        y1 = min(dh, y0 + step)
        ch = y1 - y0
        for x0 in range(0, dw, step):
            x1 = min(dw, x0 + step)
            cw = x1 - x0
            crop = image.crop((x0, y0, x1, y1))
            try:
                raw = crop.tobytes("raw", "RGB")
            finally:
                crop.close()
            qimg = QImage(raw, cw, ch, cw * 3, QImage.Format_RGB888)
            pm = QPixmap.fromImage(qimg)
            del qimg, raw
            tiles.append((float(x0) * scale_x, float(y0) * scale_y, pm))
            decoded_pixels += cw * ch

    return tiles, decoded_pixels


def _store_display_tiles_cache(
    cache_key,
    tiles: List[Tuple[float, float, "QPixmap"]],
    orig_w: int,
    orig_h: int,
    scale_x: float,
    scale_y: float,
    decoded_pixels: int,
) -> None:
    if cache_key is None or not tiles:
        return
    if any(pm.isNull() for _, _, pm in tiles):
        return

    pix_count = max(0, int(decoded_pixels))
    with _CACHE_LOCK:
        _DISPLAY_TILES_CACHE.pop(cache_key, None)
        max_items = min(_DISPLAY_TILES_CACHE_MAX_ITEMS, max(1, _PIXMAP_CACHE_MAX))
        total_pixels = sum(entry[5] for entry in _DISPLAY_TILES_CACHE.values())
        while _DISPLAY_TILES_CACHE and (
            len(_DISPLAY_TILES_CACHE) >= max_items
            or (total_pixels + pix_count) > _DISPLAY_TILES_CACHE_MAX_PIXELS
        ):
            _, evicted = _DISPLAY_TILES_CACHE.popitem(last=False)
            total_pixels -= evicted[5]

        if pix_count <= _DISPLAY_TILES_CACHE_MAX_PIXELS:
            _DISPLAY_TILES_CACHE[cache_key] = (
                list(tiles),
                int(orig_w),
                int(orig_h),
                float(scale_x),
                float(scale_y),
                pix_count,
            )


def read_display_tiles(
    path: Path,
    native_max_pixels: int = 100_000_000,
    proxy_target_pixels: int = 36_000_000,
    tile_size: int = 4096,
) -> Tuple[List[Tuple[float, float, "QPixmap"]], int, int, float, float]:
    """Прочитать изображение как список тайлов QPixmap для четкого отображения на холсте.

    Возвращает кортеж (tiles, orig_w, orig_h, scale_x, scale_y), где
    tiles = [(x_orig, y_orig, QPixmap), ...].
    - Обычные фото (<= native_max_pixels и <= tile_size): 1 тайл 1:1 через read_pixmap.
    - Крупные сканы и длинные ленты (<= native_max_pixels, сторона > tile_size):
      нативные 1:1 тайлы напрямую из PIL.Image без промежуточного numpy-массива.
    - Сверхгигантские сканы (> native_max_pixels): равномерный прокси-масштаб по бюджету
      площади proxy_target_pixels (с ускорением JPEG draft) и нарезка на тайлы <= tile_size.
    """
    p = Path(path)
    native_limit = max(1, int(native_max_pixels))
    proxy_target = max(1, int(proxy_target_pixels))
    tile_px = min(32767, max(1, int(tile_size)))

    try:
        import psutil  # type: ignore
        if psutil.virtual_memory().total < 8 * (1024 ** 3):
            native_limit = min(native_limit, 50_000_000)
            proxy_target = min(proxy_target, 24_000_000)
    except Exception:
        pass

    file_key = _file_cache_key(p)
    cache_key = (
        (file_key[0], file_key[1], file_key[2], native_limit, proxy_target, tile_px)
        if file_key is not None
        else None
    )
    if cache_key is not None:
        with _CACHE_LOCK:
            if cache_key in _DISPLAY_TILES_CACHE:
                _DISPLAY_TILES_CACHE.move_to_end(cache_key)
                cached_tiles, cw, ch, sx, sy, _pix = _DISPLAY_TILES_CACHE[cache_key]
                return list(cached_tiles), cw, ch, sx, sy

    Image.MAX_IMAGE_PIXELS = None
    resampling = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
    use_native_single = False

    try:
        with Image.open(str(p)) as raw_im:
            raw_w, raw_h = raw_im.size
            orient = _read_exif_orientation(raw_im)
            swapped = orient in (5, 6, 7, 8)
            orig_w, orig_h = (raw_h, raw_w) if swapped else (raw_w, raw_h)
            total_pixels = orig_w * orig_h

            if total_pixels <= native_limit and max(orig_w, orig_h) <= tile_px:
                use_native_single = True
            elif total_pixels <= native_limit:
                # Ветка B: крупные сканы и длинные ленты до native_limit в нативном 1:1 по тайлам
                work_im = ImageOps.exif_transpose(raw_im) if orient != 1 else raw_im
                try:
                    if work_im.mode != "RGB":
                        converted = work_im.convert("RGB")
                        if work_im is not raw_im:
                            work_im.close()
                        work_im = converted
                    orig_w, orig_h = work_im.size
                    tiles, decoded_pixels = _slice_pil_to_tiles(work_im, tile_px, 1.0, 1.0)
                finally:
                    if work_im is not raw_im:
                        work_im.close()

                _store_display_tiles_cache(
                    cache_key, tiles, orig_w, orig_h, 1.0, 1.0, decoded_pixels
                )
                return tiles, int(orig_w), int(orig_h), 1.0, 1.0
            else:
                # Ветка C: сверхгигантские сканы (> native_limit) - равномерный прокси + тайлы
                k = min(1.0, math.sqrt(float(proxy_target) / float(max(1, total_pixels))))
                disp_w = max(1, int(round(orig_w * k)))
                disp_h = max(1, int(round(orig_h * k)))

                if raw_im.format == "JPEG":
                    raw_dw, raw_dh = (disp_h, disp_w) if swapped else (disp_w, disp_h)
                    if k <= 0.32 and max(orig_w, orig_h) > 10000:
                        draft_w = min(raw_dw, max(1, raw_w // 4))
                        draft_h = min(raw_dh, max(1, raw_h // 4))
                    else:
                        draft_w, draft_h = raw_dw, raw_dh
                    try:
                        raw_im.draft("RGB", (max(1, draft_w), max(1, draft_h)))
                    except Exception:
                        pass

                work_im = ImageOps.exif_transpose(raw_im) if orient != 1 else raw_im
                try:
                    cur_w, cur_h = work_im.size
                    draft_shrunk = (cur_w < orig_w) or (cur_h < orig_h)
                    if not (draft_shrunk and (cur_w * cur_h) <= int(proxy_target * 1.15)):
                        if (cur_w, cur_h) != (disp_w, disp_h):
                            resized = work_im.resize((disp_w, disp_h), resampling)
                            if work_im is not raw_im:
                                work_im.close()
                            work_im = resized
                    if work_im.mode != "RGB":
                        converted = work_im.convert("RGB")
                        if work_im is not raw_im:
                            work_im.close()
                        work_im = converted
                    dw, dh = work_im.size
                    scale_x = float(orig_w) / float(max(1, dw))
                    scale_y = float(orig_h) / float(max(1, dh))
                    tiles, decoded_pixels = _slice_pil_to_tiles(
                        work_im, tile_px, scale_x, scale_y
                    )
                finally:
                    if work_im is not raw_im:
                        work_im.close()

                _store_display_tiles_cache(
                    cache_key, tiles, orig_w, orig_h, scale_x, scale_y, decoded_pixels
                )
                return tiles, int(orig_w), int(orig_h), float(scale_x), float(scale_y)
    except Exception:
        pm, orig_w, orig_h, sx, sy = read_pixmap_for_display(p)
        return [(0.0, 0.0, pm)], int(orig_w), int(orig_h), float(sx), float(sy)

    if use_native_single:
        # Ветка A: обычные изображения через существующий read_pixmap
        pm = read_pixmap(p)
        pw, ph = pm.width(), pm.height()
        tiles = [(0.0, 0.0, pm)]
        _store_display_tiles_cache(cache_key, tiles, pw, ph, 1.0, 1.0, pw * ph)
        return tiles, int(pw), int(ph), 1.0, 1.0

    pm, orig_w, orig_h, sx, sy = read_pixmap_for_display(p)
    return [(0.0, 0.0, pm)], int(orig_w), int(orig_h), float(sx), float(sy)


def validate_image(path) -> Tuple[int, int]:
    """Проверить, что скан целиком читается, до добавления в рабочий список."""
    if Path(path).stat().st_size == 0:
        raise ValueError("файл пуст")
    try:
        with Image.open(path) as image:
            width, height = image.size
            orientation = image.getexif().get(274, 1)
            if image.format == "JPEG" and width * height > 4_000_000:
                # Проверяем весь поток JPEG с меньшим пиксельным буфером.
                image.draft("RGB", (max(1, width // 8), max(1, height // 8)))
            image.load()
    except ImportError as exc:
        # Ultralytics 8.4+ патчит PIL.Image.open и при битом файле пробует импортировать pi_heif.
        raise ValueError("повреждённый или неподдерживаемый формат изображения") from exc
    return (height, width) if orientation in (5, 6, 7, 8) else (width, height)


def image_size(path) -> Tuple[int, int]:
    try:
        with Image.open(str(path)) as image:
            w, h = image.size
            return (h, w) if image.getexif().get(274, 1) in (5, 6, 7, 8) else (w, h)
    except ImportError as exc:
        raise ValueError("повреждённый или неподдерживаемый формат изображения") from exc


def preload_rgb_parallel(paths, max_workers: int = 4):
    """Параллельная предзагрузка RGB-растров в фоновых потоках для максимальной скорости."""
    target_paths = list(paths or [])[:max(1, _RGB_CACHE_MAX)]
    if not target_paths:
        return
    workers = max(1, min(int(max_workers), len(target_paths)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_safe_preload_rgb, target_paths))


def _safe_preload_rgb(path):
    try:
        w, h = image_size(path)
        if w * h > _PRELOAD_MAX_PIXELS:
            return None
        return read_rgb(path)
    except Exception:
        return None


def _safe_read_rgb(path):
    try:
        return read_rgb(path)
    except Exception:
        return None
