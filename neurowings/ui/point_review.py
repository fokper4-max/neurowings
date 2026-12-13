"""Сопоставление двух разметок в исходных пикселях без изменения проекта."""
import math
from statistics import median

from ..core.point_checks import review_points

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView, QDialog, QDialogButtonBox, QHeaderView, QLabel,
    QTableWidget, QTableWidgetItem, QVBoxLayout,
)


def _ci(points):
    denominator = math.dist(points[5], points[6])
    if denominator > 0:
        return math.dist(points[4], points[5]) / denominator
    return None


def compare_points(images, paths):
    """Сравнить активные точки с сохранённым вторым этапом распознавания."""
    rows = []
    missing = 0
    for path in paths:
        image = images.get(path)
        if image is None:
            continue
        for index, wing in enumerate(image.wings):
            if not wing.is_enabled:
                continue
            auto = [(p.x, p.y) for p in wing.points_stage2]
            active = wing.get_active_points()
            if (wing.template_points_pending or len(active) != 8 or len(auto) != 8
                    or not all(math.isfinite(x) and math.isfinite(y) for x, y in auto + active)):
                missing += 1
                continue
            distances = [math.dist(a, b) for a, b in zip(auto, active)]
            before, after = _ci(auto), _ci(active)
            delta = abs(before / after - 1) * 100 if before and after else None
            rows.append((path, index, image.path.name, before, after, delta, distances, review_points(wing)))
    # В начале списка невычислимые промеры, затем самые большие расхождения.
    rows.sort(key=lambda r: (float("inf") if r[5] is None else r[5], len(r[7])), reverse=True)
    return rows, missing


class PointReviewDialog(QDialog):
    def __init__(self, rows, missing, parent):
        super().__init__(parent)
        self.setWindowTitle("Сравнить с авторазметкой")
        self.resize(min(960, max(550, parent.width() - 80)), min(580, max(340, parent.height() - 90)))
        layout = QVBoxLayout(self)
        changes = sum(max(r[6]) > 0 for r in rows)
        large = sum(r[5] is not None and r[5] > 10 for r in rows)
        summary = QLabel(f"Сравнили крыльев: {len(rows)}. Изменены точки у {changes}. "
                         f"Без пары разметок: {missing}. Кубитальный индекс отличается больше чем на 10% у {large}.")
        summary.setWordWrap(True)
        summary.setStyleSheet("font-weight: bold; padding: 8px; background: #e6f1fa; color: #143854")
        layout.addWidget(summary)
        info = QLabel(
            "КИ - отношение длин между точками 5-6 и 6-7. Разницу считаем от текущего промера. "
            "10% - подсказка для проверки. Это не оценка породы. В сравнении учитывается и выбранный стиль точки 4."
        )
        info.setWordWrap(True)
        layout.addWidget(info)
        shifts = [median(group) for group in zip(*(r[6] for r in rows))]
        overview = QLabel("Медиана сдвига в пикселях по точкам\n" +
                          "    ".join(f"№{i} · {value:.1f}" for i, value in enumerate(shifts, 1)))
        overview.setWordWrap(True)
        layout.addWidget(overview)
        self.table = QTableWidget(len(rows), 8)
        self.table.setHorizontalHeaderLabels(["Снимок", "Крыло", "КИ авто", "КИ сейчас",
                                              "Точка¹", "Сдвиг, пикс.", "Разница КИ", "Проверить"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        for i, (_, index, name, before, after, delta, shifts, review) in enumerate(rows):
            values = [name, str(index + 1), f"{before:.3f}" if before else "-",
                      f"{after:.3f}" if after else "-", str(shifts.index(max(shifts)) + 1) if max(shifts) else "-",
                      f"{max(shifts):.1f}", f"{delta:.1f}%" if delta is not None else "Проверить",
                      ", ".join(str(k + 1) for k in review) or "-"]
            hint = "\n".join(f"Точка {k} · {v:.1f} пикс." for k, v in enumerate(shifts, 1))
            if review:
                hint += "\n" + "\n".join(review.values())
            for j, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(name + "\n" + hint)
                if j:
                    item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(i, j, item)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.selectRow(0)
        self.table.cellDoubleClicked.connect(self.accept)
        layout.addWidget(self.table)
        legend = QLabel("¹ Точка с наибольшим сдвигом. В столбце «Проверить» и знаком ? на снимке отмечены точки, где расходятся этапы распознавания. Наведите мышь для подробностей.")
        legend.setWordWrap(True)
        layout.addWidget(legend)
        buttons = QDialogButtonBox()
        self.open_photo = buttons.addButton("Перейти к крылу", QDialogButtonBox.AcceptRole)
        buttons.addButton("Закрыть", QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
