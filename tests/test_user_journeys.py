"""Действия пчеловода в настоящем окне. Все данные создаются в каталоге теста."""
import hashlib
from pathlib import Path
from unittest.mock import patch

from test_v300_ui_smoke import UiSmokeCase, Qt, QTest, QMessageBox, QFileDialog, QApplication
from PyQt5.QtCore import QTimer, QPoint
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtTest import QSignalSpy
from PyQt5.QtWidgets import QCheckBox, QDialog, QToolBar, QScrollArea


class UserJourneys(UiSmokeCase):
    def setUp(self):
        super().setUp()
        self._activate_lab()
        self.w = self._window()
        self.w.resize(1560, 960)
        self.tps = self._open_sample(self.w, 2)
        self.folder = self.tps.parent
        self.before = self.originals()
        self.addCleanup(self.check_originals)
        self.info = self.enterContext(patch.object(QMessageBox, "information", return_value=QMessageBox.Ok))
        self.browser = self.enterContext(patch.object(QDesktopServices, "openUrl", return_value=True))

    def originals(self):
        return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.folder.iterdir()
                if p.suffix.lower() in (".tps", ".jpg")}

    def check_originals(self):
        now = self.originals()
        self.assertEqual(self.before, {p: now.get(p) for p in self.before})

    def events(self):
        self.app.processEvents()
        self.assertFalse(self.qt_errors, self.qt_errors)

    def visit(self, widget, tabs=None):
        tabs = tabs or self.w.tab_widget
        i = tabs.indexOf(widget) if not isinstance(widget, int) else widget
        self.assertGreaterEqual(i, 0)
        bar = tabs.tabBar()
        QTest.mouseClick(bar, Qt.LeftButton, pos=bar.tabRect(i).center())
        self.events()
        self.assertEqual(tabs.currentIndex(), i, bar.tabText(i))

    def click(self, b):
        if isinstance(b, str):
            candidates = [bar.widgetForAction(a) for bar in self.w.findChildren(QToolBar)
                          for a in bar.actions() if a.text() == b]
            self.assertEqual(len(candidates), 1, b)
            b = candidates[0]
        parent = b.parentWidget()
        while parent:
            if isinstance(parent, QScrollArea):
                parent.ensureWidgetVisible(b)
            parent = parent.parentWidget()
        self.events()
        self.assertTrue(b.isVisible() and b.isEnabled(), (b.text(), b.toolTip()))
        signal = QSignalSpy(b.clicked)
        pos = QPoint(7, b.height() // 2) if isinstance(b, QCheckBox) else b.rect().center()
        QTest.mouseClick(b, Qt.LeftButton, pos=pos)
        self.events()
        self.assertEqual(len(signal), 1, b.text())

    def menu(self, text):
        action = self._action(self.w, text)
        popup = next(a.menu() for a in self.w.menuBar().actions() if action in a.menu().actions())
        popup.popup(self.w.mapToGlobal(QPoint(10, 10)))
        self.events()
        spy = QSignalSpy(action.triggered)
        QTest.mouseClick(popup, Qt.LeftButton, pos=popup.actionGeometry(action).center())
        self.events()
        self.assertEqual(len(spy), 1, text)

    def dialog(self, open_dialog):
        seen = []
        def close_dialog():
            modal = QApplication.activeModalWidget()
            if isinstance(modal, QDialog):
                seen.append(modal.windowTitle())
                QTest.keyClick(modal, Qt.Key_Escape)
        timer = QTimer()
        timer.timeout.connect(close_dialog)
        timer.start(50)
        try:
            open_dialog()
            close_dialog()
        finally:
            timer.stop()
        self.assertTrue(seen, "Окно не открылось")
        self.assertIsNone(QApplication.activeModalWidget())

    def cycle(self, combo):
        before = combo.currentIndex()
        self.assertTrue(combo.isVisible() and combo.isEnabled(), combo.currentText())
        step = Qt.Key_Down if before < combo.count() - 1 else Qt.Key_Up
        QTest.keyClick(combo, step)
        self.events()
        self.assertNotEqual(combo.currentIndex(), before)
        QTest.keyClick(combo, Qt.Key_Up if step == Qt.Key_Down else Qt.Key_Down)
        self.events()
        self.assertEqual(combo.currentIndex(), before)

    def export(self, button, name):
        dest = self.home / name
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(dest), "")) as chooser:
            self.click(button)
        chooser.assert_called_once()
        self.assertTrue(dest.is_file(), name)
        self.assertGreater(dest.stat().st_size, 400)
        if dest.suffix == ".xlsx":
            from openpyxl import load_workbook
            book = load_workbook(dest)
            try:
                self.assertGreater(book.active.max_row, 1)
            finally:
                book.close()
        elif dest.suffix == ".png":
            from PIL import Image
            with Image.open(dest) as im:
                im.verify()
        else:
            import fitz
            with fitz.open(dest) as pdf:
                self.assertGreater(len(pdf), 0)
                self.assertTrue(pdf[0].get_text().strip())

    def test_analysis_charts_reports_and_copy(self):
        w = self.w
        a, g, batch, interp = w.analysis_widget, w.graphs_widget, w.batch_widget, w.interpretation_widget
        self.visit(a)
        self.assertEqual(a.results_table.rowCount(), 2)
        for combo in (a.score_mode_combo, a.p4_style_combo, a.caste_combo, a.tergite_color_combo, a.comb_age_combo):
            self.cycle(combo)
        self.click(a.science_mode_checkbox)
        self.click(a.science_mode_checkbox)
        self.dialog(lambda: self.click(a.btn_breed_standards))
        self.click(a.btn_best_bees)
        self.export(a.btn_export, "Анализ.xlsx")
        self.export(a.btn_pdf, "Семья.pdf")
        self.visit(g)
        for combo in (g.combo_excel_breed, g.combo_2d_mode, g.combo_chart_style):
            self.cycle(combo)
        self.export(g.btn_save_png, "Графики.png")
        self.visit(batch)
        self.click(batch.btn_refresh)
        self.assertTrue(batch.batch_results)
        self.cycle(batch.combo_breed_filter)
        batch.spin_min_score.setValue(batch.spin_min_score.maximum())
        self.click(batch.btn_reset_filters)
        self.assertEqual(batch.spin_min_score.value(), batch.spin_min_score.minimum())
        self.export(batch.btn_export_all, "Все.xlsx")
        self.export(batch.btn_export_png, "Сводка.png")
        with patch.object(QMessageBox, "exec_", return_value=0), patch.object(
            QMessageBox, "clickedButton", lambda box: next(b for b in box.buttons() if "сборник" in b.text())
        ):
            self.export(batch.btn_export_pdf_book, "Пасека.pdf")
        self.visit(interp)
        for combo in (interp.mating_combo, interp.score_mode_combo, interp.breed_combo):
            self.cycle(combo)
        self.export(interp.btn_pdf, "Интерпретация.pdf")
        for pane in (interp, w.global_interpretation_widget):
            self.visit(pane)
            with patch.object(QApplication, "clipboard") as cb:
                self.click(pane.btn_copy)
                text = pane.text_edit.toPlainText().strip()
                self.assertTrue(text)
                cb.return_value.setText.assert_called_once_with(text)
        self.assertEqual(a.results_table.rowCount(), 2)

    def test_files_display_modes_and_help(self):
        w = self.w
        for button, method in (("📂 Открыть", "getOpenFileNames"), ("📁 Папка", "getExistingDirectory")):
            value = ([], "") if method == "getOpenFileNames" else ""
            with patch.object(QFileDialog, method, return_value=value) as choose:
                self.click(button)
                choose.assert_called_once()
            self.assertEqual(w.current_image.path, self.tps.with_suffix(".jpg"))
        self.click("▶")
        self.assertEqual(w.file_list.currentRow(), 1)
        self.click("◀")
        self.assertEqual(w.file_list.currentRow(), 0)
        for btn, value in ((w.btn_select_none, Qt.Unchecked), (w.btn_select_all, Qt.Checked)):
            self.click(btn)
            self.assertEqual([w.file_list.item(i).checkState() for i in range(2)], [value, value])
        self.click(w.chk_single_wing)
        self.assertTrue(w.single_wing_mode)
        self.click(w.chk_single_wing)
        self.assertFalse(w.single_wing_mode)
        self.cycle(w.combo_power_mode)
        for word, panel in (("⬅ панель", w.left_panel), ("панель ➡", w.right_panel)):
            old = panel.isVisible()
            self.click(word)
            self.assertNotEqual(panel.isVisible(), old)
            self.click(word)
            self.assertEqual(panel.isVisible(), old)
        self.click("🗺 Обзор")
        self.click("🗺 Обзор")
        self.menu("Режим сравнения моделей")
        self.assertTrue(w.expert_mode)
        for b in (w.chk_bbox, w.chk_measurement, w.chk_gt, w.chk_yolo_raw, w.chk_stage1, w.chk_stage2):
            old = b.isChecked()
            self.click(b)
            self.assertNotEqual(b.isChecked(), old)
            self.click(b)
            self.assertEqual(b.isChecked(), old)
        self.menu("Режим сравнения моделей")
        self.assertFalse(w.expert_mode)
        for act in (w.act_mode_edit, w.act_mode_add, w.act_mode_bbox, w.act_mode_view):
            self.click(act.text())
            self.assertTrue(act.isChecked(), act.text())
        self.menu("1:1")
        self.assertAlmostEqual(w.view.transform().m11(), 1.)
        for arrow in (w.view.btn_up, w.view.btn_left, w.view.btn_down, w.view.btn_right):
            self.click(arrow)
        self.click("🔍+")
        self.assertGreater(w.view.transform().m11(), 1.)
        self.click("🔍-")
        self.assertAlmostEqual(w.view.transform().m11(), 1.)
        self.menu("По размеру")
        self.assertLess(w.view.transform().m11(), 1.)
        self.dialog(lambda: self.click("❓ Помощь"))
        self.dialog(lambda: self.click(w.wing_guide.btn_help))
        self.dialog(lambda: self.menu("Настройки точек"))
        self.dialog(lambda: self.menu("О программе"))
        self.dialog(lambda: self.menu("Тариф и лицензия"))
        self.menu("Открыть папку с журналом")
        self.assertEqual(Path(self.browser.call_args.args[0].toLocalFile()), w._get_logs_dir())
        self.export("📄 PDF-Паспорт", "Верхняя панель.pdf")
        self.click(w.btn_select_none)
        self.click(w.btn_remove_file)
        self.assertEqual(w.file_list.count(), 1)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            self.menu("Очистить список файлов")
        self.assertEqual(w.file_list.count(), 0)

    def test_apiary_record_and_history(self):
        apiary = self.w.apiary_db_widget
        self.visit(apiary)
        self.assertEqual(apiary.db.db_path.parent, self.home)
        self.click(apiary.add_button)
        cid = apiary.current_colony_id
        self.assertIsNotNone(cid)
        self.click(apiary.save_colony_button)
        self.assertEqual(apiary.current_colony_id, cid)
        self.dialog(lambda: self.click(apiary.scutum_button))
        self.visit(1, apiary.tabs)
        self.click(apiary.save_scan_button)
        self.assertEqual(apiary.db.list_morphometry_history(cid)[0]["sample_size"], 2)
        self.visit(2, apiary.tabs)
        self.click(apiary.save_bonitation_button)
        self.visit(3, apiary.tabs)
        self.export(apiary.export_button, "История.pdf")

    def test_scissors_and_rotation_on_copies(self):
        w = self.w
        start = w.current_image
        for button in ("↺ -90°", "↻ 90°", "🔄 180°", "↔ Отразить"):
            with patch.object(QMessageBox, "exec_", return_value=0), patch.object(
                QMessageBox, "clickedButton", lambda box: next(b for b in box.buttons() if "копию" in b.text())
            ):
                self.click(button)
            self.assertNotEqual(w.current_image.path, start.path)
            self.assertTrue(w.current_image.path.is_file())
            actual = (w.current_image.width, w.current_image.height)
            self.assertEqual(actual, (1800, 3000) if "90°" in button else (3000, 1800))
            self.assertEqual(len(w.current_image.wings), 2)
            w.file_list.setCurrentRow(0)
            self.events()
            self.assertEqual(w.current_image.path, start.path)
        self.click(w.act_mode_split.text())
        self.click(w.btn_split_auto)
        self.assertTrue(w.split_regions)
        self.click(w.btn_split_clear)
        self.assertFalse(w.split_regions)
        w.spin_split_count.setValue(2)
        for btn in (w.btn_split_grid_h, w.btn_split_grid_v):
            self.click(btn)
            self.assertEqual(len(w.split_regions), 2)
        self.cycle(w.combo_split_rotation)
        self.click(w.btn_split_close)
        self.assertFalse(w.split_bar.isVisible())
        self.click(w.act_mode_split.text())
        self.click(w.btn_split_grid_h)
        if w.chk_split_auto_process.isChecked():
            self.click(w.chk_split_auto_process)
        before = w.file_list.count()
        self.click(w.btn_split_apply)
        for _ in range(500):
            if w.split_worker is None:
                break
            QTest.qWait(20)
        self.assertIsNone(w.split_worker)
        self.events()
        self.assertEqual(w.file_list.count(), before + 2)

    def test_edit_delete_and_undo(self):
        w = self.w
        table = w.wings_table
        cell = table.model().index(0, 1)
        QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=table.visualRect(cell).center())
        self.events()
        self.assertEqual(w.selected_wing_idx, 0)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes):
            self.click(w.btn_delete_wing)
        self.assertEqual(len(w.current_image.wings), 1)
        for name, count in (("Отменить изменение", 2), ("Повторить изменение", 1), ("Отменить изменение", 2)):
            self.menu(name)
            self.assertEqual(len(w.current_image.wings), count)
        QTest.mouseClick(table.viewport(), Qt.LeftButton, pos=table.visualRect(cell).center())
        self.click(w.btn_reset_wing)
        self.assertEqual(len(w.current_image.wings[0].get_active_points()), 8)
        self.check_originals()
        w.current_image.is_modified = False

    def test_file_copies_review_and_tools(self):
        w = self.w
        self.click(w.btn_select_all)
        self.dialog(lambda: self.menu("Сравнить пробы одной семьи"))
        self.menu("Сравнить с авторазметкой")
        self.assertIn("автоматическими", self.info.call_args.args[2])
        self.dialog(lambda: self.menu("Сохранить проверенные точки"))
        self.dialog(lambda: self.menu("Скутум-калибр матки"))
        self.dialog(lambda: self.menu("ИИ-расшифровка (настройки)"))
        self.click(w.btn_select_none)
        copy = self.home / "Проверка 1.tps"
        with patch.object(QMessageBox, "exec_", return_value=0), patch.object(
            QMessageBox, "clickedButton", lambda box: next(b for b in box.buttons() if "копию" in b.text())
        ), patch.object(QFileDialog, "getSaveFileName", return_value=(str(copy), "")):
            self.click("💾 Сохранить")
        self.assertEqual(copy.read_bytes().splitlines()[0], b"LM=16")
        self.assertIn(copy.name, w.statusBar().currentMessage())
        file = self.home / "Пчёлы.aek"
        with patch.object(QFileDialog, "getSaveFileName", return_value=(str(file), "")):
            self.menu("Экспорт в .aek")
        self.assertTrue(file.is_file())
        body = file.read_bytes()
        self.assertTrue(body)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(file), "")):
            self.menu("Импорт разметки .aek")
        self.assertEqual(len(w.current_image.wings), 2)
        self.assertEqual(file.read_bytes(), body)
        self.check_originals()
