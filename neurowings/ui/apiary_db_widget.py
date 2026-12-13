"""Компактная карточка пасеки. Все записи идут только в выбранную базу."""
from __future__ import annotations

from datetime import date
from pathlib import Path
import sqlite3
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QFormLayout,
    QListWidget, QListWidgetItem, QPushButton, QTabWidget, QLineEdit,
    QComboBox, QSpinBox, QDoubleSpinBox, QLabel, QTableWidget, QTableWidgetItem,
    QScrollArea, QAbstractItemView)
from ..core.apiary_db import ApiaryDB, compute_bonitation_360
from ..core.licensing import LicenseManager


class ApiaryDbWidget(QWidget):
    """Сигналы экспорта и скана обрабатывает окно приложения."""
    save_current_morphometry_requested = pyqtSignal(int)
    open_scutum_caliper_requested = pyqtSignal(int)
    export_passport_360_requested = pyqtSignal(int)

    def __init__(self, parent=None, db_path: Path | None = None, *, access_checker=None,
                 license_manager=None, enforce_license: bool = True):
        super().__init__(parent)
        self._access_checker = access_checker
        self._license_manager = license_manager
        self._enforce_license = enforce_license
        self._db_path = db_path
        read_only = not self._is_writable_allowed()
        self.db = ApiaryDB(self._db_path, read_only=read_only)
        self.current_colony_id = None
        self._bonitation_loaded_id = None
        root = QHBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        left = QVBoxLayout()
        self.colony_list = QListWidget()
        self.colony_list.setMaximumWidth(225)
        self.colony_list.currentItemChanged.connect(self._select_colony)
        self.add_button = QPushButton('Добавить семью')
        self.add_button.clicked.connect(self.add_colony)
        left.addWidget(self.colony_list)
        left.addWidget(self.add_button)
        root.addLayout(left)
        right = QVBoxLayout()
        self.tabs = QTabWidget()
        right.addWidget(self.tabs)
        self.status_label = QLabel('Выберите семью или добавьте новую')
        self.status_label.setWordWrap(True)
        right.addWidget(self.status_label)
        root.addLayout(right, 1)
        card, form = self._form_tab('Матка и родословная')
        self.name_edit = QLineEdit()
        self.queen_number_edit = QLineEdit()
        self.queen_year_spin = QSpinBox()
        self.queen_year_spin.setRange(0, 9999)
        self.queen_year_spin.setSpecialValueText('Не указан')
        self.opalith_color_edit = QLineEdit()
        self.scutum_spin = QDoubleSpinBox()
        self.scutum_spin.setRange(0, 20)
        self.scutum_spin.setDecimals(3)
        self.scutum_spin.setSpecialValueText('Нет замера')
        self.mother_combo = QComboBox()
        self.father_line_edit = QLineEdit()
        self.father_line_edit.setPlaceholderText('Название линии или id:номер семьи')
        self.mating_combo = QComboBox()
        for label, key in [('Свободное', 'free_mated'), ('Островное', 'island'),
                           ('Искусственное: один трутень', 'iom_sdi'),
                           ('Искусственное: несколько трутней', 'iom_mdi')]:
            self.mating_combo.addItem(label, key)
        self.generation_spin = QSpinBox()
        self.generation_spin.setRange(1, 1000)
        self.notes_edit = QLineEdit()
        for label, widget in [('Название семьи', self.name_edit), ('Номер матки', self.queen_number_edit),
                              ('Год матки', self.queen_year_spin), ('Цвет метки', self.opalith_color_edit),
                              ('Скутум, мм', self.scutum_spin), ('Мать', self.mother_combo),
                              ('Отцовская линия', self.father_line_edit), ('Спаривание', self.mating_combo),
                              ('Поколение', self.generation_spin), ('Заметки', self.notes_edit)]:
            form.addRow(label, widget)
        self.save_colony_button = QPushButton('Сохранить карточку')
        self.save_colony_button.clicked.connect(self.save_colony)
        form.addRow(self.save_colony_button)
        self.scutum_button = QPushButton('Скутум-калибр...')
        self.scutum_button.clicked.connect(lambda: self._emit(self.open_scutum_caliper_requested))
        form.addRow(self.scutum_button)
        page = QWidget()
        layout = QVBoxLayout(page)
        self.history_table = QTableWidget(0, 7)
        self.history_table.setHorizontalHeaderLabels(['Год', 'N', 'Порода', 'Балл', 'CI', 'DsA', 'HI'])
        self.history_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.history_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.history_table)
        self.save_scan_button = QPushButton('Записать текущий скан в БД')
        self.save_scan_button.clicked.connect(lambda: self._emit(self.save_current_morphometry_requested))
        layout.addWidget(self.save_scan_button)
        self.tabs.addTab(page, 'История по годам')
        _, form = self._form_tab('Бонитировка и VSH')
        self.season_spin = QSpinBox()
        self.season_spin.setRange(1900, 9999)
        self.season_spin.setValue(date.today().year)
        form.addRow('Сезон', self.season_spin)
        self.bonitation_inputs = {}
        labels = [('honey_kg', 'Мёд семьи, кг'), ('apiary_avg_honey_kg', 'Среднее пасеки, кг'),
                  ('wintering_score', 'Зимовка, 1-5'), ('spring_dev_score', 'Развитие весной, 1-5'),
                  ('egg_laying_score', 'Яйцекладка, 1-5'), ('non_swarming_score', 'Неройливость, 1-5'),
                  ('gentleness_score', 'Миролюбие, 1-5'), ('breed_score_5', 'Порода, 1-5'),
                  ('varroa_wash_pct', 'Смыв клеща, %'), ('pin_test_6h_pct', 'Очистка 50 ячеек за 6 ч, %'),
                  ('vsh_smr_pct', 'Подавление клеща VSH/SMR, %'),
                  ('recapping_inf_pct', 'Повторное запечатывание, %'), ('brood_spotted_pct', 'Пестрота расплода, %')]
        for key, label in labels:
            edit = QLineEdit()
            edit.setPlaceholderText('Нет данных')
            form.addRow(label, edit)
            self.bonitation_inputs[key] = edit
        self.bonitation_notes_edit = QLineEdit()
        form.addRow('Заметки сезона', self.bonitation_notes_edit)
        self.save_bonitation_button = QPushButton('Сохранить бонитировку')
        self.save_bonitation_button.clicked.connect(self.save_bonitation)
        form.addRow(self.save_bonitation_button)
        _, form = self._form_tab('Риски и паспорт')
        self.risk_label = QLabel()
        self.risk_label.setWordWrap(True)
        self.risk_label.setTextFormat(Qt.PlainText)
        self.plateau_label = QLabel()
        self.plateau_label.setWordWrap(True)
        self.plateau_label.setTextFormat(Qt.PlainText)
        self.bonitation_label = QLabel()
        self.bonitation_label.setWordWrap(True)
        form.addRow(self.risk_label)
        form.addRow(self.plateau_label)
        form.addRow(self.bonitation_label)
        self.export_button = QPushButton('Племенной паспорт 360° (PDF)...')
        self.export_button.clicked.connect(lambda: self._emit(self.export_passport_360_requested))
        form.addRow(self.export_button)
        self._apply_read_only_state(read_only)
        self.refresh_colonies()

    def _form_tab(self, title):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        page = QWidget()
        form = QFormLayout(page)
        form.setContentsMargins(8, 8, 8, 8)
        form.setVerticalSpacing(5)
        scroll.setWidget(page)
        self.tabs.addTab(scroll, title)
        return page, form

    def _emit(self, signal):
        if self._ensure_apiary_access() and self.current_colony_id is not None:
            signal.emit(self.current_colony_id)

    def _is_writable_allowed(self) -> bool:
        if not self._enforce_license:
            return True
        if self._license_manager is None and self._access_checker is not None:
            return bool(self._access_checker())
        manager = self._license_manager or LicenseManager()
        return manager.check_feature('apiary_db')[0]

    def _apply_read_only_state(self, read_only):
        for field in (self.name_edit, self.queen_number_edit, self.opalith_color_edit,
                      self.father_line_edit, self.notes_edit, self.bonitation_notes_edit,
                      self.queen_year_spin, self.scutum_spin, self.generation_spin,
                      self.season_spin, *self.bonitation_inputs.values()):
            field.setReadOnly(read_only)
        self.mother_combo.setEnabled(not read_only)
        self.mating_combo.setEnabled(not read_only)

    def _set_database_mode(self, read_only):
        if self.db.read_only != read_only:
            self.db.close()
            self.db = ApiaryDB(self._db_path, read_only=read_only)
            self._apply_read_only_state(read_only)
            self.refresh_colonies()

    def sync_license_state(self):
        self._set_database_mode(not self._is_writable_allowed())

    def _ensure_apiary_access(self) -> bool:
        if not self._enforce_license:
            return True
        if self._access_checker is not None:
            allowed = bool(self._access_checker())
            message = self.status_label.text()
        else:
            manager = self._license_manager or LicenseManager()
            allowed, message = manager.check_feature('apiary_db')
        self._set_database_mode(not allowed)
        if not allowed:
            self.status_label.setText(message)
        return allowed

    def add_colony(self):
        if not self._ensure_apiary_access():
            return
        try:
            cid = self.db.upsert_colony(name=f'Семья {len(self.db.list_colonies()) + 1}')
            self.refresh_colonies(cid)
            self.status_label.setText('Семья добавлена. Заполните карточку и сохраните.')
        except (ValueError, sqlite3.Error) as exc:
            self.status_label.setText(str(exc))

    def refresh_colonies(self, select_id=None):
        select_id = select_id if select_id is not None else self.current_colony_id
        self.colony_list.blockSignals(True)
        self.colony_list.clear()
        selected = None
        for row in self.db.list_colonies():
            item = QListWidgetItem(row['name'])
            item.setData(Qt.UserRole, row['id'])
            self.colony_list.addItem(item)
            if row['id'] == select_id:
                selected = item
        self.colony_list.blockSignals(False)
        if selected is not None:
            self.colony_list.setCurrentItem(selected)
        elif self.colony_list.count():
            self.colony_list.setCurrentRow(0)
        else:
            self._select_colony(None)

    def _select_colony(self, item, previous=None):
        self.current_colony_id = item.data(Qt.UserRole) if item else None
        self.tabs.setEnabled(self.db.read_only or item is not None)
        if item is None:
            return
        self.reload_current_colony()

    def reload_current_colony(self):
        """Вызывать после записи скана или замера скутума внешним окном."""
        row = self.db.get_colony(self.current_colony_id)
        if row is None:
            return
        for edit, key in [(self.name_edit, 'name'), (self.queen_number_edit, 'queen_number'),
                          (self.opalith_color_edit, 'opalith_color'), (self.father_line_edit, 'father_line'),
                          (self.notes_edit, 'notes')]:
            edit.setText(row[key] or '')
        self.queen_year_spin.setValue(row['queen_year'] or 0)
        self.scutum_spin.setValue(row['scutum_width_mm'] or 0)
        self.generation_spin.setValue(row['generation_num'] or 1)
        self.mating_combo.setCurrentIndex(max(0, self.mating_combo.findData(row['mating_type'])))
        self.mother_combo.clear()
        self.mother_combo.addItem('Неизвестна', None)
        for candidate in self.db.list_colonies():
            if candidate['id'] != row['id']:
                self.mother_combo.addItem(f'{candidate["name"]} (№{candidate["id"]})', candidate['id'])
        self.mother_combo.setCurrentIndex(max(0, self.mother_combo.findData(row['mother_colony_id'])))
        history = self.db.list_morphometry_history(row['id'])
        self.history_table.setRowCount(len(history))
        for index, record in enumerate(history):
            values = [record['measured_year'], record['sample_size'], record['eval_breed'],
                      'Трутни' if record['caste'] == 'drone' else f'{record["total_score"]}/{record["max_score"]}',
                      record['ci_mean'], record['dsa_mean'], record['hi_mean']]
            for col, value in enumerate(values):
                self.history_table.setItem(index, col, QTableWidgetItem(str(value)))
        bonitations = self.db.list_bonitation_history(row['id'])
        b = bonitations[0] if bonitations else {}
        self._bonitation_loaded_id = b.get('id')
        self.season_spin.setValue(b.get('season_year', date.today().year))
        for key, edit in self.bonitation_inputs.items():
            edit.setText('' if b.get(key) is None else str(b[key]))
        self.bonitation_notes_edit.setText(b.get('notes') or '')
        risk = self.db.assess_inbreeding(row['id'])
        self.risk_label.setText(f'Приближённый F: {risk["F_est"]}%. Пестрота: {risk["brood_spotted_pct"]}%.\n'
                                + '\n'.join(risk['alerts']) + '\n' + risk['advice_ru'])
        self.plateau_label.setText(self.db.assess_selection_plateau(row['id'])['advice_ru'])
        result = compute_bonitation_360(b, history[0] if history else None)
        self.bonitation_label.setText(f'Малков: {result["malkov_score"]}/35. {result["malkov_class"]}. Борнус: {result["bornus_score"]}/100.\n' + '\n'.join(result['alerts']))
        self.status_label.setText(f'Выбрана семья №{row["id"]}')

    def save_colony(self):
        if not self._ensure_apiary_access() or self.current_colony_id is None:
            return
        try:
            self.db.upsert_colony(colony_id=self.current_colony_id, name=self.name_edit.text(),
                queen_number=self.queen_number_edit.text(), queen_year=self.queen_year_spin.value() or None,
                opalith_color=self.opalith_color_edit.text(), scutum_width_mm=self.scutum_spin.value() or None,
                mother_colony_id=self.mother_combo.currentData(), father_line=self.father_line_edit.text(),
                mating_type=self.mating_combo.currentData(), generation_num=self.generation_spin.value(),
                notes=self.notes_edit.text())
            self.refresh_colonies()
            self.status_label.setText('Карточка сохранена')
        except (ValueError, sqlite3.Error) as exc:
            self.status_label.setText(str(exc))

    def save_bonitation(self):
        if not self._ensure_apiary_access() or self.current_colony_id is None:
            return
        try:
            values = {}
            for key, edit in self.bonitation_inputs.items():
                text = edit.text().strip().replace(',', '.')
                values[key] = float(text) if text else None
            self.db.add_bonitation_record(self.current_colony_id, self.season_spin.value(),
                **values, notes=self.bonitation_notes_edit.text())
            self.reload_current_colony()
            self.status_label.setText('Бонитировка сохранена в истории')
        except (ValueError, sqlite3.Error) as exc:
            self.status_label.setText(f'Проверьте значения: {exc}')

    def closeEvent(self, event):
        self.db.close()
        super().closeEvent(event)
