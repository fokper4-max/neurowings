"""Показания масштаба скана для экрана, печати и локального разбора."""


def mean_segment_text(value_mm: float) -> str:
    value = f"{value_mm:.2f}".replace(".", ",")
    return f"Среднее расстояние между точками 1 и 2 по масштабу скана - {value} мм."
