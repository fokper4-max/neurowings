"""Явное подтверждение точек для локальной коллекции, вне сохранения проекта."""

from pathlib import Path
import sqlite3

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel,
    QLineEdit, QMessageBox, QProgressBar, QVBoxLayout,
)

from ..core.correction_store import save_corrections


_TITLE = "Сохранить проверенные точки"
_BUSY = "Дождитесь завершения распознавания или разделения скана."


def _busy(window):
    return getattr(window, "_recognition_pending", False) or any(
        job is not None and job.isRunning()
        for job in (getattr(window, "worker", None), getattr(window, "split_worker", None))
    )


class _StoreThread(QThread):
    progress = pyqtSignal(int)

    def __init__(self, parent, images, paths, group, caste):
        super().__init__(parent)
        self.images = images
        self.paths = paths
        self.group = group
        self.caste = caste
        self.result = self.error = None

    def _report(self, count):
        if self.isInterruptionRequested():
            raise InterruptedError()
        self.progress.emit(count)

    def run(self):
        try:
            self.result = save_corrections(
                self.images, self.paths, group=self.group, caste=self.caste, progress=self._report,
            )
        except InterruptedError:
            pass
        except (OSError, ValueError, sqlite3.Error) as exc:
            self.error = str(exc)
        except Exception:
            self.error = "Не удалось прочитать снимок или разметку. Проверьте выбранные файлы."


class CorrectionDialog(QDialog):
    def __init__(self, window, current, checked):
        super().__init__(window)
        self.setWindowTitle(_TITLE)
        self.setMinimumWidth(405)
        self.resize(520, 390)
        self.job = None
        self.selection = {"current": current, "checked": checked}
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Выберите снимки одной семьи. Программа сохранит оригиналы вместе с данными камеры, "
            "проверенные точки и авторазметку, если она есть. Копии останутся на этом компьютере. "
            "Исходные файлы не изменятся."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)
        form = QFormLayout()
        self.scope = QComboBox()
        if checked:
            self.scope.addItem(f"Отмеченные снимки ({len(checked)})", "checked")
        if current:
            name = self.fontMetrics().elidedText(Path(current[0]).name, Qt.ElideMiddle, 215)
            self.scope.addItem(f"Текущий снимок - {name}", "current")
        form.addRow("Сохранить", self.scope)
        self.group = QLineEdit()
        self.group.setPlaceholderText("Например, П03-С18. Без имён и адресов")
        form.addRow("Код пасеки и семьи", self.group)
        self.caste = QComboBox()
        self.caste.addItem("Рабочие пчёлы", "worker")
        self.caste.addItem("Трутни", "drone")
        self.caste.setCurrentIndex(max(0, self.caste.findData(window.caste)))
        form.addRow("Каста", self.caste)
        layout.addLayout(form)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.confirm = QCheckBox("Все 8 точек на каждом включённом крыле проверены")
        layout.addWidget(self.confirm)
        privacy = QLabel(
            "Сохранение не запускает обучение. Проверенная авторазметка без правок "
            "будет отличаться от ручных исправлений в базе."
        )
        privacy.setWordWrap(True)
        layout.addWidget(privacy)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        buttons = QDialogButtonBox()
        self.save_button = buttons.addButton("Сохранить", QDialogButtonBox.AcceptRole)
        self.cancel_button = buttons.addButton("Отмена", QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self._start)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.scope.currentIndexChanged.connect(self._refresh)
        self.caste.currentIndexChanged.connect(self._reset_confirmation)
        self.group.textChanged.connect(self._reset_confirmation)
        self.confirm.toggled.connect(self._validate)
        self._refresh()

    def _refresh(self):
        self.paths = self.selection[self.scope.currentData()]
        images = [self.parent().images[p] for p in self.paths]
        count = sum(wing.is_enabled and not wing.points_19 and not wing.template_points_pending
                    and len(wing.points) == 8 for image in images
                    if image.landmark_mode == 8 and image.width > 0 and image.height > 0
                    for wing in image.wings)
        self.summary.setText(
            f"Выбрано снимков: {len(images)}. Включено крыльев с 8 точками: {count}. "
            "Повторы, выключенные крылья и неполные разметки пропускаются."
        )
        self.confirm.setEnabled(bool(count))
        self._reset_confirmation()

    def _reset_confirmation(self):
        self.confirm.setChecked(False)
        self._validate()

    def _validate(self):
        self.save_button.setEnabled(self.confirm.isChecked() and 1 <= len(self.group.text().strip()) <= 80)

    def _start(self):
        if self.job is not None or not self.save_button.isEnabled():
            return
        if _busy(self.parent()):
            QMessageBox.warning(self, _TITLE, _BUSY)
            return
        for field in (self.group, self.scope, self.caste, self.confirm, self.save_button):
            field.setEnabled(False)
        self.progress.setRange(0, len(self.paths))
        self.progress.setValue(0)
        self.progress.show()
        self.summary.setText("Сохраняем копии. При отмене весь выбор останется без изменений.")
        self.job = _StoreThread(self, self.parent().images, self.paths, self.group.text(), self.caste.currentData())
        self.job.progress.connect(self.progress.setValue)
        self.job.finished.connect(self.accept)
        self.job.start()

    def reject(self):
        if self.job is None:
            super().reject()
        else:
            self.job.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.summary.setText("Отменяем сохранение после текущего снимка...")

    def closeEvent(self, event):
        if self.job is not None:
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)


def save_reviewed_points(window):
    """Сохранить только текущий скан либо явно отмеченные в левой панели."""
    if _busy(window):
        QMessageBox.warning(window, _TITLE, _BUSY)
        return None
    current = [str(window.current_image.path)] if window.current_image is not None else []
    checked = [p for p in window._get_checked_file_paths() if p in window.images]
    if current and current[0] not in window.images:
        current = []
    if not (current or checked):
        QMessageBox.information(window, _TITLE, "Откройте снимки с разметкой по 8 точкам.")
        return None
    dialog = CorrectionDialog(window, current, checked)
    try:
        if dialog.exec_() != QDialog.Accepted or dialog.job is None or getattr(window, "_closing", False):
            return None
        if dialog.job.error:
            QMessageBox.warning(window, _TITLE, "Запись отменена. " + dialog.job.error)
            return None
        result = dialog.job.result
        if result is None:
            window.statusBar().showMessage("Сохранение проверенных точек отменено.", 7000)
            return None
        info = (f"Добавлено крыльев: {result.added}. Повторов: {result.duplicates}. "
                f"Пропущено: {result.skipped}.")
        if result.added or result.duplicates:
            info += f"\n\nФайл на этом компьютере\n{result.path}"
        else:
            info += "\n\nПроверьте выбор снимков, наличие оригиналов и все 8 точек."
        QMessageBox.information(window, _TITLE, info)
        return result
    finally:
        if dialog.job is not None:
            dialog.job.wait()
        dialog.deleteLater()
