"""Уточнение только автоматических точек. Пороги заданы при масштабе каскада 640."""
import math


def _blend(point, candidate, scale, limit, weight):
    if not math.dist(point, candidate) * scale <= limit:
        return point
    return tuple(a + weight * (b - a) for a, b in zip(point, candidate))


def refine_points(points, stage1, stage2, first, second, raw, crop, offset, scale, snap):
    """Сопоставить готовые проходы без дополнительного вызова нейросетей."""
    if not math.isfinite(scale) or scale <= 0 or any(
        len(row) != 8 for row in (points, stage1, stage2, first, second, raw)
    ):
        return points
    if not all(math.isfinite(v) for row in (points, stage1, stage2, first, second, raw)
               for pt in row for v in pt):
        return points

    def refined(candidate, index):
        return tuple(map(round, candidate[index])) != tuple(map(round, raw[index]))

    result = list(points)
    # При отказе одного из уточнений каскад возвращает исходную точку.
    # Такое совпадение с грубой оценкой не является вторым голосом.
    if (math.dist(first[0], second[0]) * scale <= 6
            and all(refined(q, 0) for q in (first, second))):
        result[0] = _blend(points[0], second[0], scale, 14, .75)

    # У P4 оставляем основной вес за пересечением жилок, но ограничиваем
    # систематический сдвиг от геометрической калибровки на острой развилке.
    for i, limit, weight in ((2, 5, .5), (3, 18, .25)):
        if refined(stage2, i):
            result[i] = _blend(points[i], stage2[i], scale, limit, weight)
    for i in (4, 5, 6, 7):
        if refined(stage1, i):
            result[i] = _blend(points[i], stage1[i], scale, 6, .7)

    # Уточняем развилку P5 только при согласии двух радиусов поиска.
    # Пустой или краевой фрагмент возвращает исходное предположение.
    x, y = ((v - origin) * scale for v, origin in zip(points[4], offset))
    near = snap(crop, x, y, r_in=5., r_out=17., max_shift=5., blend=1.)
    far = snap(crop, x, y, r_in=7., r_out=21., max_shift=5., blend=1.)
    if (math.dist(near, far) <= 1.5 and math.dist((x, y), near) > 1e-6
            and math.dist((x, y), far) > 1e-6):
        fork = tuple(o + (a + b) / (2 * scale) for a, b, o in zip(near, far, offset))
        result[4] = _blend(result[4], fork, scale, 4, .35)

    h, w = crop.shape[:2]
    for i, (px, py) in enumerate(result):
        if not (0 <= (px - offset[0]) * scale < w and 0 <= (py - offset[1]) * scale < h):
            result[i] = points[i]
    if len({(round(x), round(y)) for x, y in result}) != 8:
        return points
    return result
