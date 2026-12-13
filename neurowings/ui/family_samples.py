"""Сопоставление проб без объединения крыльев и без записи в проекты."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QHBoxLayout,
                             QHeaderView, QLabel, QMessageBox, QPushButton,
                             QTableWidget, QTableWidgetItem, QVBoxLayout)

from ..core.colony_analysis import ColonyAnalysisResult, ColonyAnalysisService, MIN_ADVICE_WINGS
from ..core.constants import BREEDS, format_breed_ru
from ..core.sample_stats import OVERLAP_NOTE, SAMPLING_NOTE, sample_match


@dataclass(frozen=True)
class Sample:
    path: Path
    queen: str
    apiary: str
    result: ColonyAnalysisResult

    def conflicts(self, other):
        return any(a and b and a.casefold() != b.casefold()
                   for a, b in ((self.queen, other.queen), (self.apiary, other.apiary)))


def collect_samples(images):
    samples = []
    skipped = []
    for image in images:
        if image.caste != "worker" or not image.wings:
            skipped.append(image.path.name)
            continue
        # Не затрагивать разметку, кеш вкладок или расчёт объединённой пробы.
        data = deepcopy(image)
        data.analyze_all_wings()
        data.reidentify_all_wings()
        result = ColonyAnalysisService.analyze_wings(data.wings)
        if not result.assessment_count:
            skipped.append(image.path.name)
            continue
        samples.append(Sample(image.path, (image.queen_number or "").strip(),
                              (image.apiary or "").strip(), result))
    return samples, skipped


def compare_family_samples(window):
    title = "Сравнить пробы одной семьи"
    if any(job is not None and job.isRunning() for job in
           (getattr(window, "worker", None), getattr(window, "split_worker", None))):
        QMessageBox.warning(window, title, "Дождитесь окончания обработки крыльев.")
        return
    if window.caste != "worker":
        QMessageBox.information(window, title, "Сравнение доступно для проб рабочих пчёл.")
        return
    paths = list(dict.fromkeys(window._get_checked_file_paths()))
    if len(paths) < 2:
        QMessageBox.information(
            window, title, "Отметьте слева два или больше сканов одной семьи. "
            "Каждый файл должен содержать отдельную пробу рабочих пчёл с готовыми промерами.")
        return
    samples, skipped = collect_samples(window.images[p] for p in paths if p in window.images)
    if len(samples) < 2 or not BREEDS:
        QMessageBox.information(
            window, title, f"Пригодных проб рабочих пчёл: {len(samples)}. Нужны эталон и минимум "
            "две пробы с полными промерами. Проверьте режим, разметку и галочки крыльев.")
        return
    dialog = FamilySamplesDialog(samples, skipped, window.target_breed, window)
    try:
        dialog.exec_()
    finally:
        dialog.deleteLater()


class FamilySamplesDialog(QDialog):
    def __init__(self, samples, skipped, target, parent=None):
        super().__init__(parent)
        self.samples = samples
        self.setWindowTitle("Сравнить пробы одной семьи")
        self.resize(1000, 455)
        layout = QVBoxLayout(self)
        intro = QLabel("Один файл - одна проба. Сравнивайте разные отборы при той же матке. "
                       "Проверьте номера маток и пасеки. Программа не объединяет крылья.")
        intro.setWordWrap(True)
        layout.addWidget(intro)
        settings = QHBoxLayout()
        self.breed = QComboBox()
        for key in BREEDS:
            self.breed.addItem(format_breed_ru(key), key)
        initial = target if target in BREEDS else samples[0].result.eval_breed
        self.breed.setCurrentIndex(max(0, self.breed.findData(initial)))
        settings.addWidget(QLabel("Общий эталон"))
        settings.addWidget(self.breed, 1)
        self.reference = QComboBox()
        for i, sample in enumerate(samples):
            self.reference.addItem(f"{i+1}. {sample.path.name}")
            self.reference.setItemData(i, str(sample.path), Qt.ToolTipRole)
        settings.addWidget(QLabel("Базовая проба"))
        settings.addWidget(self.reference, 1)
        layout.addLayout(settings)
        self.warning = QLabel()
        self.warning.setWordWrap(True)
        self.warning.setStyleSheet("color: #7c4200; background: #fff4d6; padding: 6px;")
        layout.addWidget(self.warning)
        self.table = QTableWidget(len(samples), 7)
        self.table.setHorizontalHeaderLabels([
            "Проба", "Матка", "В эталоне", "Доля", "Уилсон 95%", "Перекрытие", "Разница долей",
        ])
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.Stretch)
        header.setSectionResizeMode(1, QHeaderView.Interactive)
        header.resizeSection(1, 85)
        header.setMinimumSectionSize(65)
        layout.addWidget(self.table)
        notes = QLabel("Доля - по всем трём промерам без дополнительных допусков. Разница с базовой "
                       "пробой дана в процентных пунктах. " + SAMPLING_NOTE + " " + OVERLAP_NOTE)
        notes.setWordWrap(True)
        layout.addWidget(notes)
        if skipped:
            hint = QLabel(f"Пропущено файлов без полных промеров или с трутнями: {len(skipped)}.")
            hint.setToolTip("\n".join(skipped))
            layout.addWidget(hint)
        self.close_button = QPushButton("Закрыть")
        self.close_button.clicked.connect(self.accept)
        layout.addWidget(self.close_button, alignment=Qt.AlignRight)
        self.breed.currentIndexChanged.connect(self._refresh)
        self.reference.currentIndexChanged.connect(self._refresh)
        self._refresh()

    def _refresh(self):
        key = self.breed.currentData()
        reference = self.reference.currentIndex()
        base = self.samples[reference]
        matches = [sample_match(s.result, key) for s in self.samples]
        warnings = []
        if any(s.conflicts(base) for s in self.samples):
            warnings.append("Пасеки или номера маток различаются. Для таких пар разницу не считаем.")
        if any(not s.queen or not s.apiary for s in self.samples):
            warnings.append("Часть данных о матке или пасеке не заполнена. Проверьте принадлежность проб.")
        if any(m and m.n < MIN_ADVICE_WINGS for m in matches):
            warnings.append(f"В пробах менее {MIN_ADVICE_WINGS} крыльев вывод предварительный.")
        self.warning.setText(" ".join(warnings))
        self.warning.setVisible(bool(warnings))
        for i, (sample, match) in enumerate(zip(self.samples, matches)):
            cells = [f"{i+1}. {sample.path.name}", sample.queen or "-"]
            if match is not None:
                delta = "-"
                if i == reference:
                    delta = "База"
                elif matches[reference] and not sample.conflicts(base):
                    delta = f"{match.pct - matches[reference].pct:+.1f} п.п."
                cells += [f"{match.matched} из {match.n}", f"{match.pct:.1f}%",
                          f"{match.low:.1f}-{match.high:.1f}%", f"{match.overlap:.1f}%", delta]
            else:
                cells += ["-"] * 5
            for j, value in enumerate(cells):
                item = QTableWidgetItem(value)
                item.setToolTip(f"{sample.path}\nПасека: {sample.apiary or '-'}\nМатка: {sample.queen or '-'}")
                if j > 1:
                    item.setTextAlignment(Qt.AlignCenter)
                if i == reference:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                self.table.setItem(i, j, item)
