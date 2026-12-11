#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
NeuroWings - Диалог просмотра и редактирования справочника эталонов пород пчёл.
"""

from __future__ import annotations

from typing import Any, Dict, List

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QDialog,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.breed_standards import (
    CUSTOM_BREED_PALETTE,
    apply_breed_entries,
    get_all_breed_entries,
    get_cbeewing_preset_entries,
    get_default_breed_entries,
    reset_breed_standards_to_defaults,
    validate_breed_entry,
)


class BreedStandardsDialog(QDialog):
    """Окно просмотра, редактирования, добавления и удаления эталонов пород."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("📚 Эталоны пород пчёл (просмотр и редактирование)")
        self.setMinimumSize(940, 480)
        self.resize(1040, 520)
        self._entries: List[Dict[str, Any]] = get_all_breed_entries()
        self._did_change = False
        self._setup_ui()
        self._populate_table()

    @property
    def did_change(self) -> bool:
        return self._did_change

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        info = QLabel(
            "Здесь собраны эталонные границы трёх промеров крыла (CI, DsA и HI), по которым программа определяет породу каждого крыла. "
            "Можно смотреть стандарты «Порода по крыльям» v.2.5, подправлять границы, отключать лишние породы галочкой или добавлять свои линии и породы."
        )
        info.setWordWrap(True)
        info.setStyleSheet(
            "background-color: #f0f6fc; color: #1b4965; border: 1px solid #bcd4eb; "
            "border-radius: 6px; padding: 8px 10px; font-size: 12px;"
        )
        layout.addWidget(info)

        self.table = QTableWidget()
        self.table.setColumnCount(10)
        self.table.setHorizontalHeaderLabels([
            "Вкл.",
            "Порода (название)",
            "CI от",
            "CI до",
            "DsA от (°)",
            "DsA до (°)",
            "HI от",
            "HI до",
            "Цвет",
            "Тип",
        ])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)

        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        for col in range(2, 8):
            hh.setSectionResizeMode(col, QHeaderView.Fixed)
            self.table.setColumnWidth(col, 86)
        hh.setSectionResizeMode(8, QHeaderView.Fixed)
        self.table.setColumnWidth(8, 56)
        hh.setSectionResizeMode(9, QHeaderView.ResizeToContents)

        layout.addWidget(self.table, 1)

        # Нижняя панель действий
        actions_row = QHBoxLayout()
        actions_row.setSpacing(8)

        self.btn_add = QPushButton("➕ Добавить")
        self.btn_add.setToolTip("Добавить новую породу или линию со своими границами CI, DsA и HI")
        self.btn_add.clicked.connect(self._on_add_breed)
        actions_row.addWidget(self.btn_add)

        self.btn_delete = QPushButton("🗑 Удалить")
        self.btn_delete.setToolTip("Удалить добавленную породу (стандартные породы можно просто отключить галочкой)")
        self.btn_delete.clicked.connect(self._on_delete_selected)
        actions_row.addWidget(self.btn_delete)

        self.btn_cbeewing = QPushButton("🇩🇪 СР: CBeeWing (Кай)")
        self.btn_cbeewing.setToolTip(
            "Подставить для Среднерусской (Mellifera) строгие немецкие границы CBeeWing / nordbiene.de "
            "(CBeeWing: CI 1.00-1.90, DsA -12..0°, HI 0.600-0.923)"
        )
        self.btn_cbeewing.clicked.connect(self._on_apply_cbeewing_preset)
        actions_row.addWidget(self.btn_cbeewing)

        self.btn_reset = QPushButton("↺ Сброс (v.2.5)")
        self.btn_reset.setToolTip("Вернуть исходные заводские эталоны «Порода по крыльям» v.2.5")
        self.btn_reset.clicked.connect(self._on_reset_defaults)
        actions_row.addWidget(self.btn_reset)

        actions_row.addStretch()

        self.btn_save = QPushButton("💾 Сохранить и пересчитать")
        self.btn_save.setDefault(True)
        self.btn_save.setStyleSheet(
            "QPushButton { background-color: #2b8a3e; color: white; font-weight: bold; "
            "padding: 6px 14px; border-radius: 5px; border: none; }"
            "QPushButton:hover { background-color: #237032; }"
        )
        self.btn_save.clicked.connect(self._on_save)
        actions_row.addWidget(self.btn_save)

        self.btn_cancel = QPushButton("Отмена")
        self.btn_cancel.clicked.connect(self.reject)
        actions_row.addWidget(self.btn_cancel)

        layout.addLayout(actions_row)

    def _make_spin(self, val: float, lo: float, hi: float, decimals: int, step: float) -> QDoubleSpinBox:
        sp = QDoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setDecimals(decimals)
        sp.setSingleStep(step)
        sp.setValue(float(val))
        sp.setAlignment(Qt.AlignRight)
        return sp

    def _set_color_btn_style(self, btn: QPushButton, color_hex: str):
        btn.setProperty("breed_color", color_hex)
        btn.setStyleSheet(
            f"QPushButton {{ background-color: {color_hex}; border: 1px solid #444444; "
            f"border-radius: 4px; min-height: 22px; min-width: 34px; }}"
        )
        btn.setToolTip(f"Цвет породы на графиках: {color_hex} (нажмите, чтобы сменить)")

    def _pick_color(self, btn: QPushButton):
        cur = str(btn.property("breed_color") or "#1971c2")
        col = QColorDialog.getColor(QColor(cur), self, "Выберите цвет породы для графиков")
        if col.isValid():
            self._set_color_btn_style(btn, col.name())

    def _append_row(self, entry: Dict[str, Any]):
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setRowHeight(row, 34)

        # 0: чекбокс «Вкл.»
        chk_wrap = QWidget()
        chk_lay = QHBoxLayout(chk_wrap)
        chk_lay.setContentsMargins(0, 0, 0, 0)
        chk_lay.setAlignment(Qt.AlignCenter)
        chk = QCheckBox()
        chk.setChecked(bool(entry.get("enabled", True)))
        chk.setProperty("breed_key", str(entry.get("key") or ""))
        chk.setProperty("breed_builtin", bool(entry.get("builtin", False)))
        chk_lay.addWidget(chk)
        self.table.setCellWidget(row, 0, chk_wrap)

        # 1: название породы
        name_edit = QLineEdit(str(entry.get("name_ru") or ""))
        name_edit.setPlaceholderText("Например: Бакфаст (Buckfast)")
        self.table.setCellWidget(row, 1, name_edit)

        # 2-7: CI, DsA, HI
        ci_lo, ci_hi = entry.get("ci", [2.0, 3.0])
        dsa_lo, dsa_hi = entry.get("dsa", [0.0, 8.0])
        hi_lo, hi_hi = entry.get("hi", [0.900, 1.150])

        self.table.setCellWidget(row, 2, self._make_spin(ci_lo, 0.10, 15.00, 2, 0.05))
        self.table.setCellWidget(row, 3, self._make_spin(ci_hi, 0.10, 15.00, 2, 0.05))
        self.table.setCellWidget(row, 4, self._make_spin(dsa_lo, -30.00, 30.00, 2, 0.25))
        self.table.setCellWidget(row, 5, self._make_spin(dsa_hi, -30.00, 30.00, 2, 0.25))
        self.table.setCellWidget(row, 6, self._make_spin(hi_lo, 0.100, 3.000, 3, 0.005))
        self.table.setCellWidget(row, 7, self._make_spin(hi_hi, 0.100, 3.000, 3, 0.005))

        # 8: цвет
        col_wrap = QWidget()
        col_lay = QHBoxLayout(col_wrap)
        col_lay.setContentsMargins(6, 3, 6, 3)
        col_lay.setAlignment(Qt.AlignCenter)
        btn_col = QPushButton("")
        self._set_color_btn_style(btn_col, str(entry.get("color") or "#1971c2"))
        btn_col.clicked.connect(lambda _checked=False, b=btn_col: self._pick_color(b))
        col_lay.addWidget(btn_col)
        self.table.setCellWidget(row, 8, col_wrap)

        # 9: тип
        is_builtin = bool(entry.get("builtin", False))
        type_item = QTableWidgetItem("Стандарт" if is_builtin else "Своя")
        type_item.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
        type_item.setTextAlignment(Qt.AlignCenter)
        type_item.setForeground(QColor("#495057" if is_builtin else "#2b8a3e"))
        self.table.setItem(row, 9, type_item)

    def _populate_table(self):
        self.table.setRowCount(0)
        for entry in self._entries:
            self._append_row(entry)

    def _collect_entries_from_table(self) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        for row in range(self.table.rowCount()):
            chk_wrap = self.table.cellWidget(row, 0)
            chk = chk_wrap.findChild(QCheckBox) if chk_wrap else None
            name_edit = self.table.cellWidget(row, 1)
            ci_lo_w = self.table.cellWidget(row, 2)
            ci_hi_w = self.table.cellWidget(row, 3)
            dsa_lo_w = self.table.cellWidget(row, 4)
            dsa_hi_w = self.table.cellWidget(row, 5)
            hi_lo_w = self.table.cellWidget(row, 6)
            hi_hi_w = self.table.cellWidget(row, 7)
            col_wrap = self.table.cellWidget(row, 8)
            col_btn = col_wrap.findChild(QPushButton) if col_wrap else None

            name_ru = name_edit.text().strip() if isinstance(name_edit, QLineEdit) else ""
            short_ru = name_ru.split("(")[0].strip() or name_ru
            key = str(chk.property("breed_key") or "") if chk is not None else ""
            builtin = bool(chk.property("breed_builtin")) if chk is not None else False
            color = str(col_btn.property("breed_color") or "#1971c2") if col_btn is not None else "#1971c2"

            entries.append({
                "key": key,
                "name_ru": name_ru,
                "short_ru": short_ru,
                "color": color,
                "ci": [float(ci_lo_w.value()), float(ci_hi_w.value())],
                "dsa": [float(dsa_lo_w.value()), float(dsa_hi_w.value())],
                "hi": [float(hi_lo_w.value()), float(hi_hi_w.value())],
                "enabled": bool(chk.isChecked()) if chk is not None else True,
                "builtin": builtin,
            })
        return entries

    def _on_add_breed(self):
        idx = self.table.rowCount()
        color = CUSTOM_BREED_PALETTE[idx % len(CUSTOM_BREED_PALETTE)]
        new_entry = {
            "key": "",
            "name_ru": f"Новая порода {idx + 1}",
            "short_ru": f"Новая порода {idx + 1}",
            "color": color,
            "ci": [2.00, 3.00],
            "dsa": [-1.00, 5.00],
            "hi": [0.880, 1.150],
            "enabled": True,
            "builtin": False,
        }
        self._append_row(new_entry)
        new_row = self.table.rowCount() - 1
        self.table.selectRow(new_row)
        name_w = self.table.cellWidget(new_row, 1)
        if isinstance(name_w, QLineEdit):
            name_w.setFocus()
            name_w.selectAll()

    def _on_delete_selected(self):
        row = self.table.currentRow()
        if row < 0:
            QMessageBox.information(self, "Удаление породы", "Сначала выделите строку породы в таблице.")
            return
        chk_wrap = self.table.cellWidget(row, 0)
        chk = chk_wrap.findChild(QCheckBox) if chk_wrap else None
        is_builtin = bool(chk.property("breed_builtin")) if chk is not None else False
        if is_builtin:
            QMessageBox.information(
                self,
                "Стандартная порода",
                "Встроенную породу «Порода по крыльям» v.2.5 удалить нельзя, чтобы не потерять стандарт.\n"
                "Просто снимите галочку «Вкл.» в первом столбце - она перестанет участвовать в расчётах.",
            )
            return
        self.table.removeRow(row)

    def _on_apply_cbeewing_preset(self):
        current = self._collect_entries_from_table()
        self._entries = get_cbeewing_preset_entries(current)
        self._populate_table()

    def _on_reset_defaults(self):
        ans = QMessageBox.question(
            self,
            "Сбросить эталоны",
            "Вернуть все породы и границы CI / DsA / HI к заводским стандартам «Порода по крыльям» v.2.5?\n"
            "(Добавленные вручную породы будут удалены.)",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans != QMessageBox.Yes:
            return
        self._entries = get_default_breed_entries()
        self._populate_table()

    def _on_save(self):
        entries = self._collect_entries_from_table()
        for entry in entries:
            ok, err = validate_breed_entry(entry)
            if not ok:
                QMessageBox.warning(self, "Проверьте данные", err)
                return
        if not any(e["enabled"] for e in entries):
            QMessageBox.warning(
                self,
                "Нет активных пород",
                "Оставьте включённой хотя бы одну породу, иначе программа не сможет определять крылья.",
            )
            return

        try:
            # Если точно совпадает с заводскими, аккуратно чистим файл настроек
            defaults = get_default_breed_entries()
            is_exact_default = len(entries) == len(defaults) and all(
                e["key"] == d["key"]
                and e["enabled"] == d["enabled"]
                and e["name_ru"] == d["name_ru"]
                and e["color"].lower() == d["color"].lower()
                and abs(e["ci"][0] - d["ci"][0]) < 1e-6
                and abs(e["ci"][1] - d["ci"][1]) < 1e-6
                and abs(e["dsa"][0] - d["dsa"][0]) < 1e-6
                and abs(e["dsa"][1] - d["dsa"][1]) < 1e-6
                and abs(e["hi"][0] - d["hi"][0]) < 1e-6
                and abs(e["hi"][1] - d["hi"][1]) < 1e-6
                for e, d in zip(entries, defaults)
            )
            if is_exact_default:
                reset_breed_standards_to_defaults(save=True)
            else:
                apply_breed_entries(entries, save=True)
            self._did_change = True
            self.accept()
        except Exception as exc:
            QMessageBox.critical(self, "Ошибка сохранения эталонов", str(exc))
