#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Диалоговые окна
"""

from PyQt5.QtWidgets import (
    QApplication, QDialog, QFormLayout, QSpinBox, QPushButton, QDialogButtonBox, QColorDialog
)
from PyQt5.QtCore import QLibraryInfo, QTranslator, Qt
from PyQt5.QtGui import QColor


class _RussianDialogButtons(QTranslator):
    """Русские подписи стандартных кнопок независимо от языка системы."""

    _texts = {
        "OK": "ОК",
        "Cancel": "Отмена",
        "Save": "Сохранить",
        "Save All": "Сохранить всё",
        "Open": "Открыть",
        "&Yes": "Да",
        "&No": "Нет",
        "Yes": "Да",
        "No": "Нет",
        "Yes to &All": "Да для всех",
        "N&o to All": "Нет для всех",
        "Close": "Закрыть",
        "Discard": "Не сохранять",
        "Apply": "Применить",
        "Retry": "Повторить",
        "Reset": "Сбросить",
        "Restore Defaults": "Вернуть настройки",
        "Abort": "Прервать",
        "Ignore": "Пропустить",
        "Help": "Справка",
    }

    def isEmpty(self):
        return False

    def translate(self, context, source_text, disambiguation=None, n=-1):
        if context == "QPlatformTheme":
            return self._texts.get(source_text)
        return None


def install_russian_dialog_buttons():
    app = QApplication.instance()
    if app is None or hasattr(app, "_neurowings_dialog_buttons"):
        return
    qt_translator = QTranslator(app)
    translations_path = QLibraryInfo.location(QLibraryInfo.TranslationsPath)
    if qt_translator.load("qtbase_ru", translations_path):
        app.installTranslator(qt_translator)
    button_translator = _RussianDialogButtons(app)
    app.installTranslator(button_translator)
    app.setAttribute(Qt.AA_DontUseNativeDialogs)
    app._neurowings_dialog_buttons = button_translator


class PointSettingsDialog(QDialog):
    """Диалог настроек отображения точек"""
    
    def __init__(self, current_radius, current_color, parent=None):
        install_russian_dialog_buttons()
        super().__init__(parent)
        self.setWindowTitle("Настройки точек")
        self.setModal(True)
        
        layout = QFormLayout(self)
        
        self.spin_radius = QSpinBox()
        self.spin_radius.setRange(1, 20)
        self.spin_radius.setValue(current_radius)
        layout.addRow("Радиус точки (px):", self.spin_radius)
        
        self.btn_color = QPushButton()
        self.selected_color = current_color
        self._update_color_button()
        self.btn_color.clicked.connect(self._choose_color)
        layout.addRow("Цвет точки:", self.btn_color)
        
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
    
    def _update_color_button(self):
        """Обновить цвет кнопки"""
        self.btn_color.setStyleSheet(
            f"background-color: {self.selected_color.name()}; min-width: 60px; min-height: 25px;"
        )
    
    def _choose_color(self):
        """Выбрать цвет"""
        color = QColorDialog.getColor(self.selected_color, self)
        if color.isValid():
            self.selected_color = color
            self._update_color_button()
    
    def get_settings(self):
        """Получить настройки"""
        return self.spin_radius.value(), self.selected_color
