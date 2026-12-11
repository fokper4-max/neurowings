#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Диалоговые окна
"""

import struct

from PyQt5.QtWidgets import (
    QApplication, QDialog, QFormLayout, QSpinBox, QPushButton, QDialogButtonBox, QColorDialog
)
from PyQt5.QtCore import QLibraryInfo, QTranslator
from PyQt5.QtGui import QColor


_RUSSIAN_BUTTON_TEXTS = {
    "OK": "ОК",
    "&OK": "ОК",
    "Cancel": "Отмена",
    "&Cancel": "Отмена",
    "Save": "Сохранить",
    "&Save": "Сохранить",
    "Save All": "Сохранить всё",
    "Save &All": "Сохранить всё",
    "Open": "Открыть",
    "&Open": "Открыть",
    "&Yes": "Да",
    "Yes": "Да",
    "&No": "Нет",
    "No": "Нет",
    "Yes to &All": "Да для всех",
    "Yes to All": "Да для всех",
    "N&o to All": "Нет для всех",
    "No to All": "Нет для всех",
    "Close": "Закрыть",
    "&Close": "Закрыть",
    "Discard": "Не сохранять",
    "&Discard": "Не сохранять",
    "Apply": "Применить",
    "&Apply": "Применить",
    "Retry": "Повторить",
    "&Retry": "Повторить",
    "Reset": "Сбросить",
    "&Reset": "Сбросить",
    "Restore Defaults": "Вернуть настройки",
    "Abort": "Прервать",
    "&Abort": "Прервать",
    "Ignore": "Пропустить",
    "&Ignore": "Пропустить",
    "Help": "Справка",
    "&Help": "Справка",
}


def _qt_elf_hash(data: bytes) -> int:
    """Стандартный ELF-хеш Qt для таблиц .qm."""
    h = 0
    for b in data:
        h = ((h << 4) + b) & 0xFFFFFFFF
        g = h & 0xF0000000
        if g:
            h ^= g >> 24
        h &= (~g) & 0xFFFFFFFF
    return h or 1


def _build_russian_buttons_qm() -> bytes:
    """Собрать компактный бинарный .qm для нативного C++ QTranslator (без Python-коллбэков)."""
    contexts = ("QPlatformTheme", "QDialogButtonBox", "QMessageBox")
    messages = bytearray()
    hashes = []
    for ctx in contexts:
        ctx_bytes = ctx.encode("utf-8")
        for src, tr in _RUSSIAN_BUTTON_TEXTS.items():
            offset = len(messages)
            src_bytes = src.encode("utf-8")
            tr_bytes = tr.encode("utf-16-be")
            messages += b"\x03" + struct.pack(">I", len(tr_bytes)) + tr_bytes
            messages += b"\x06" + struct.pack(">I", len(src_bytes)) + src_bytes
            messages += b"\x07" + struct.pack(">I", len(ctx_bytes)) + ctx_bytes
            messages += b"\x01"
            hashes.append((_qt_elf_hash(src_bytes), offset))
    hashes.sort(key=lambda pair: (pair[0], pair[1]))
    hash_section = b"".join(struct.pack(">II", h, off) for h, off in hashes)
    magic = b"\x3c\xb8\x64\x18\xca\xef\x9c\x95\xcd\x21\x1c\xbf\x60\xa1\xbd\xdd"
    return (
        magic
        + b"\x42" + struct.pack(">I", len(hash_section)) + hash_section
        + b"\x69" + struct.pack(">I", len(messages)) + bytes(messages)
    )


_RUSSIAN_BUTTONS_QM: bytes = _build_russian_buttons_qm()


def install_russian_dialog_buttons():
    app = QApplication.instance()
    if app is None or hasattr(app, "_neurowings_dialog_buttons"):
        return
    installed = []
    qt_translator = QTranslator(app)
    translations_path = QLibraryInfo.location(QLibraryInfo.TranslationsPath)
    if qt_translator.load("qtbase_ru", translations_path):
        app.installTranslator(qt_translator)
        installed.append(qt_translator)
    button_translator = QTranslator(app)
    # QTranslator.loadFromData не копирует буфер, поэтому держим _RUSSIAN_BUTTONS_QM живым весь сеанс.
    if button_translator.loadFromData(_RUSSIAN_BUTTONS_QM):
        app.installTranslator(button_translator)
        installed.append(button_translator)
    app._neurowings_dialog_buttons = (_RUSSIAN_BUTTONS_QM, *installed)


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
