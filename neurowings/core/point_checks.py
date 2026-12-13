"""Подсказки для проверки автоматической разметки. На промеры не влияют."""
import math


def review_points(wing):
    """Вернуть номера с нуля и подсказки, если два этапа заметно расходятся."""
    if (not wing.is_enabled or wing.template_points_pending or wing.points_19
            or len(wing.points_stage1) != 8 or len(wing.points_stage2) != 8):
        return {}
    early = [(p.x, p.y) for p in wing.points_stage1]
    final = [(p.x, p.y) for p in wing.points_stage2]
    if wing.p4_balanced_anchor is not None:
        final[3] = wing.p4_balanced_anchor
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in early + final):
        return {}
    span = math.dist(final[0], final[1])
    if span < 30:
        return {}
    # P1 на первом проходе не уточняется. У P4 есть штатная поправка по осям.
    limits = (12, 4, 4, 18, 4, 3, 3, 4)
    flags = {}
    for i, (a, b, limit) in enumerate(zip(early, final, limits)):
        if (i >= len(wing.point_sources) or wing.point_sources[i] not in ("stage1", "stage2")
                or i >= len(wing.points) or wing.points[i].is_manual):
            continue
        delta = math.dist(a, b)
        if delta * 640 > limit * span:
            flags[i] = (f"Проверьте точку {i + 1}. Два этапа распознавания расходятся "
                        f"на {delta:.1f} пикс. Сверьте точку с пересечением жилок.")
    return flags
