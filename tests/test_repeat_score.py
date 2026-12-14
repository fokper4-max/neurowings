"""Повторный расчёт п. 6, выбор координат и соответствие графика таблице."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QPushButton

from neurowings.core.calculations import (
    P4_STYLE_BALANCED, P4_STYLE_KARTASHOV, apply_p4_style_to_points,
)
from neurowings.core.data_models import ImageData, Wing, WingPoint
from neurowings.ui.main_window import MainWindow


def coordinates(dx):
    return [(100, 200), (740, 200), (420, 230), (260 + dx, 235),
            (425, 340), (510, 380), (565, 375), (410, 500)]


def wing_from(source):
    def points(dx):
        return [WingPoint(x, y) for x, y in coordinates(dx)]

    return Wing(
        points=points({"stage2": 0, "stage1": 5, "yolo": -7}[source]),
        points_yolo=points(-7), points_stage1=points(5), points_stage2=points(0),
        point_sources=[source] * 8,
    )


class TestRepeatScore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_p4_axes_effective_for_each_active_source_and_reversible(self):
        for source in ("stage2", "yolo", "stage1"):
            with self.subTest(source=source):
                wing = wing_from(source)
                start = wing.get_active_points()
                expected = apply_p4_style_to_points(start, P4_STYLE_KARTASHOV)
                self.assertTrue(wing.apply_p4_style(P4_STYLE_KARTASHOV))
                self.assertEqual(wing.get_active_points(), expected)
                if source != "stage2":
                    raw = getattr(wing, "points_" + source)
                    self.assertEqual([(p.x, p.y) for p in raw], start)
                self.assertFalse(wing.apply_p4_style(P4_STYLE_KARTASHOV))
                self.assertTrue(wing.apply_p4_style(P4_STYLE_BALANCED))
                self.assertEqual(wing.get_active_points(), start)

    def window(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        home = Path(tmp.name)
        for override in (
            patch("pathlib.Path.home", return_value=home),
            patch.object(MainWindow, "_load_models"),
            patch.object(MainWindow, "_check_for_updates"),
            patch.object(MainWindow, "_load_gpt_config"),
            patch.object(MainWindow, "_auto_save_tps"),
        ):
            override.start()
            self.addCleanup(override.stop)
        window = MainWindow()
        image = ImageData(
            home / "repeat.jpg", width=1200, height=800, is_processed=True,
            wings=[wing_from("stage2")],
        )
        self.addCleanup(window.close)
        self.addCleanup(setattr, image, "is_modified", False)
        window.images = {str(image.path): image}
        window.current_image = image
        image.analyze_all_wings()
        window.resize(1440, 960)
        window.show()
        window.act_expert_mode.trigger()
        window._update_display()
        window._update_analysis_widget()
        window._update_interpretation_widgets()
        self.app.processEvents()
        self.assertTrue(window.point_selection_group.isVisible())
        return window

    def click_tab(self, win, widget):
        bar = win.tab_widget.tabBar()
        QTest.mouseClick(bar, Qt.LeftButton, pos=bar.tabRect(win.tab_widget.indexOf(widget)).center())
        self.app.processEvents()
        self.assertIs(win.tab_widget.currentWidget(), widget)

    def test_repeat_apply_current_does_not_change_effective_model(self):
        win = self.window()
        wing = win.current_image.wings[0]
        before = wing.get_active_points()
        button = next(b for b in win.point_selection_group.findChildren(QPushButton)
                      if b.text() == "К фото")
        QTest.mouseClick(button, Qt.LeftButton)
        self.assertEqual(wing.get_active_points(), before)
        self.assertEqual(wing.point_sources, ["stage2"] * 8)
        win._auto_save_tps.assert_not_called()

    def test_click_p4_source_switch_preserves_axes_and_score(self):
        win = self.window()
        wing = win.current_image.wings[0]
        a = win.analysis_widget
        self.click_tab(win, a)
        self.assertEqual(a.score_mode_combo.currentData(), "excel_strict")
        QTest.keyClick(a.p4_style_combo, Qt.Key_Down)
        self.assertEqual(a.p4_style_combo.currentData(), P4_STYLE_KARTASHOV)
        reference = (a.last_result.breed_match_pct, a.last_result.hi.mean)
        for key in (Qt.Key_Down, Qt.Key_Up):
            QTest.keyClick(a.score_mode_combo, key)
            self.assertEqual((a.last_result.breed_match_pct, a.last_result.hi.mean), reference)
        self.click_tab(win, win.tab_widget.widget(0))
        for source, dx in (("yolo", -7), ("stage1", 5), ("stage2", 0)):
            button = next(b for b in win.point_model_groups[3].buttons()
                          if b.property("model_type") == source)
            QTest.mouseClick(button, Qt.LeftButton)
            self.assertEqual(wing.point_sources[3], source)
            expected = apply_p4_style_to_points(coordinates(dx), P4_STYLE_KARTASHOV)
            self.assertEqual(wing.get_active_points(), expected)
            self.assertEqual(a.last_result.hi.values, win.graphs_widget._pending_data[2])
            self.assertEqual(a.last_result.hi.values, win.interpretation_widget._last_result.hi.values)
        self.assertEqual((a.last_result.breed_match_pct, a.last_result.hi.mean), reference)

    def test_reset_after_manual_edit_recovers_refined_points_not_raw_detector(self):
        win = self.window()
        wing = win.current_image.wings[0]
        win._on_p4_style_changed(P4_STYLE_KARTASHOV)
        before = wing.get_active_points()
        win.view.point_moved.emit(0, 3, 244., 242.)
        self.assertNotEqual(wing.get_active_points(), before)
        win.wings_table.selectRow(0)
        QTest.mouseClick(win.btn_reset_wing, Qt.LeftButton)
        self.assertEqual(wing.get_active_points(), before)

    def test_graph_auto_uses_analysis_reference_and_respects_manual_comparison(self):
        win = self.window()
        a, graph = win.analysis_widget, win.graphs_widget
        for breed in ("Carnica", "Mellifera"):
            a.update_statistics(win.current_image, target_breed=breed)
            self.assertEqual(a.last_result.eval_breed, breed)
            self.assertEqual(graph._resolve_active_breed(*graph._pending_data[:3]), breed)
        graph.set_target_breed("Carnica")
        a.update_statistics(win.current_image, target_breed="Mellifera")
        self.assertEqual(graph._resolve_active_breed(*graph._pending_data[:3]), "Carnica")
