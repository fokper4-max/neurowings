"""Смена пробы, настройки анализа и сохранение графиков и сводной."""
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

from openpyxl import load_workbook
from PIL import Image
from PyQt5.QtCore import QPoint, QPointF, Qt
from PyQt5.QtGui import QPixmap, QWheelEvent
from PyQt5.QtTest import QSignalSpy, QTest
from PyQt5.QtWidgets import QFileDialog, QMessageBox, QScrollArea

from neurowings.core.breed_standards import (
    apply_breed_entries, get_all_breed_entries, get_default_breed_entries,
)
from neurowings.core.colony_analysis import analyze_colony
from neurowings.core.data_models import ImageData
from neurowings.ui.analysis_widget import AnalysisWidget
from neurowings.ui.batch_widget import BatchResultsWidget
from neurowings.ui.graphs_widget import GraphsWidget
from neurowings.ui.interpretation_widget import GlobalInterpretationWidget
from test_range_batch import wing
from test_sample_stats import measured
from test_v300_ui_smoke import UiSmokeCase


class WidgetTests(UiSmokeCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(apply_breed_entries, get_all_breed_entries(), save=False)
        apply_breed_entries(get_default_breed_entries(), save=False)

    def widget(self, cls):
        view = cls()
        self.addCleanup(self._close, view)
        return view

    def test_hidden_graphs_discard_previous_sample_even_on_resize(self):
        graph = self.widget(GraphsWidget)
        panels = (graph.graph_map_2d, graph.graph_ci, graph.graph_dsa, graph.graph_hi, graph.graph_pies)
        old = ([1.6] * 36, [-3.] * 36, [.8] * 36)
        new = ([1.6] * 31 + [4.4] * 5, old[1], old[2])
        labels = []
        encode = graph._encode_figure

        def capture(fig, *args, **kwargs):
            labels.extend(text.get_text() for text in fig.axes[0].texts)
            return encode(fig, *args, **kwargs)

        with patch.object(graph, "_encode_figure", capture):
            graph.update_graphs(*old)
        self.assertIn("100,0%", labels)
        graph.graph_pies.setPixmap(QPixmap(20, 20))
        graph.schedule_update(*new)
        for panel in panels:
            panel._update_scaled_pixmap()
            self.assertIsNone(panel.pixmap())
        self.assertTrue(graph._graphs_dirty)
        labels.clear()
        with patch.object(graph, "_encode_figure", capture):
            graph.flush_pending()
        self.assertIn("31 из 36", labels)
        self.assertIn("86,1%", labels)
        self.assertIsNotNone(graph.graph_ci.pixmap())
        graph._graphs_dirty = True
        graph.schedule_update(*new)
        self.assertIsNone(graph.graph_ci.pixmap())
        graph.flush_pending()
        self.assertIsNotNone(graph.graph_ci.pixmap())

    def test_auto_distinguishes_missing_reference_from_legacy_call(self):
        graph = self.widget(GraphsWidget)
        columns = ([1.6], [-3.], [.8])
        graph.schedule_update(*columns)
        self.assertEqual(graph._resolve_active_breed(*columns), "Mellifera")
        graph.schedule_update(*columns, analysis_breed="")
        self.assertFalse(graph._resolve_active_breed(*columns))
        graph.set_target_breed("Carnica")
        self.assertEqual(graph._resolve_active_breed(*columns), "Carnica")

    def test_update_graphs_forwards_reference_and_caste(self):
        graph = self.widget(GraphsWidget)
        with patch.object(graph, "schedule_update") as schedule:
            graph.update_graphs([1.6], [-3.], [.8], analysis_breed="Carnica", caste="drone")
        schedule.assert_called_once_with([1.6], [-3.], [.8], None, force=True,
                                         analysis_breed="Carnica", caste="drone")

    def test_drone_charts_and_png_have_no_worker_standards(self):
        graph = self.widget(GraphsWidget)
        columns = ([1.6, 1.9], [-3., -2.], [.8, .82])
        graph.set_target_breed("Mellifera")
        graph.schedule_update(*columns, caste="drone")
        self.assertFalse(graph._resolve_active_breed(*columns))
        titles = []
        encode = graph._encode_figure

        def capture(fig, *args, **kwargs):
            titles.extend(t.get_text() for t in fig.texts)
            for ax in fig.axes:
                titles.append(ax.get_title())
                titles.extend(ax.get_legend_handles_labels()[1])
            return encode(fig, *args, **kwargs)

        with patch.object(graph, "_encode_figure", capture):
            graph.flush_pending()
            self.assertIsNotNone(graph.graph_ci.pixmap(), graph.graph_ci.text())
            graph.combo_chart_style.setCurrentIndex(3)
            graph.combo_2d_mode.setCurrentIndex(1)
            graph.save_visible_graphs_png(self.home / "трутни.png", dpi=72)
        text = " ".join(titles)
        self.assertIn("трут", text.lower())
        self.assertNotRegex(text, "Среднерусская|Границы породы|Mellifera")
        graph.schedule_update(*columns, caste="worker")
        self.assertEqual(graph._resolve_active_breed(*columns), "Mellifera")

    def test_save_dialog_keeps_original_data_and_options(self):
        graph = self.widget(GraphsWidget)
        graph.schedule_update([1.6], [-3.], [.8], [7], analysis_breed="Caucasica")
        graph.combo_2d_mode.setCurrentIndex(3)
        graph._remember_dialog_dir = Mock()
        output = self.home / "проба.png"
        block = BytesIO()
        Image.new("RGB", (10, 10)).save(block, "PNG")

        def choose(*args):
            graph._pending_data[0][0] = 9.
            graph.schedule_update([2.5], [1.], [.9], [8], analysis_breed="Carnica", caste="drone")
            graph.combo_chart_style.setCurrentIndex(0)
            graph.combo_2d_mode.setCurrentIndex(1)
            graph.set_target_breed("Mellifera")
            return str(output), ""

        with (patch.object(QFileDialog, "getSaveFileName", side_effect=choose),
              patch.object(QMessageBox, "information"),
              patch.object(graph, "_render_2d_map", return_value=block.getvalue()) as draw_map,
              patch.object(graph, "_render_classic_or_kde_histogram", return_value=block.getvalue()),
              patch.object(graph, "_render_excel_kartashov_chart", return_value=block.getvalue()) as draw):
            QTest.mouseClick(graph.btn_save_png, Qt.LeftButton)
        self.assertEqual(draw.call_count, 3)
        self.assertEqual([list(col) for col in draw.call_args_list[0].args[:2]], [[1.6], [7]])
        self.assertEqual(draw.call_args_list[0].args[8], "Caucasica")
        draw_map.assert_not_called()
        self.assertEqual(graph._pending_data[0], [2.5])
        self.assertEqual(graph.combo_chart_style.currentIndex(), 0)
        self.assertTrue(output.read_bytes().startswith(b"\x89PNG"))
        graph._remember_dialog_dir.assert_called_once_with(self.home)

    def test_suffix_overwrite_can_be_declined(self):
        graph = self.widget(GraphsWidget)
        graph.schedule_update([1.6], [-3.], [.8])
        batch = self.widget(BatchResultsWidget)
        batch.update_batch_results({"1.jpg": ImageData(Path("1.jpg"), [wing()])})
        for widget, button, method, ext in (
            (graph, graph.btn_save_png, "save_visible_graphs_png", ".png"),
            (batch, batch.btn_export_png, "export_summary_to_png", ".png"),
            (batch, batch.btn_export_all, "export_batch_to_excel", ".xlsx"),
        ):
            base = self.home / "проба"
            existing = base.with_suffix(ext)
            existing.write_bytes(b"original")
            for chosen, answer in ((base, QMessageBox.No), (base, QMessageBox.Yes), (existing, None)):
                with (self.subTest(method=method, answer=answer),
                      patch.object(QFileDialog, "getSaveFileName", return_value=(str(chosen), "")),
                      patch.object(QMessageBox, "question", return_value=answer) as ask,
                      patch.object(QMessageBox, "information"),
                      patch.object(widget, method, return_value=existing) as save):
                    QTest.mouseClick(button, Qt.LeftButton)
                    self.assertEqual(ask.call_count, int(chosen != existing))
                    if answer == QMessageBox.No:
                        save.assert_not_called()
                        self.assertEqual(existing.read_bytes(), b"original")
                    else:
                        save.assert_called_once()
                        self.assertEqual(save.call_args.args[0], existing)

    def test_wheel_scrolls_analysis_without_changing_options(self):
        analysis = self.widget(AnalysisWidget)
        analysis.resize(900, 320)
        analysis.show()
        self.app.processEvents()
        scroll = analysis.findChild(QScrollArea).verticalScrollBar()
        for combo in (analysis.p4_style_combo, analysis.score_mode_combo, analysis.caste_combo,
                      analysis.tergite_color_combo, analysis.comb_age_combo):
            with self.subTest(option=combo.currentText()):
                combo.clearFocus()
                scroll.setValue(0)
                changed = QSignalSpy(combo.currentIndexChanged)
                event = QWheelEvent(QPointF(5, 5), QPointF(combo.mapToGlobal(QPoint(5, 5))),
                                    QPoint(), QPoint(0, -120), Qt.NoButton, Qt.NoModifier,
                                    Qt.NoScrollPhase, False)
                self.app.sendEvent(combo, event)
                self.assertEqual(len(changed), 0)
                self.assertGreater(scroll.value(), 0)
        QTest.keyClick(analysis.score_mode_combo, Qt.Key_Down)
        self.assertEqual(analysis.score_mode_combo.currentIndex(), 1)

    def test_excel_keeps_denominators_except_score(self):
        analysis = self.widget(AnalysisWidget)
        for wings, expected in (
            ([measured() for _ in range(23)], {"В эталоне по трём промерам": "23 из 23"}),
            ([measured() for _ in range(27)] + [measured(2.25), measured(4.4), measured(4.4)],
             {"В эталоне по трём промерам": "27 из 30", "С допуском режима": "28 из 30"}),
        ):
            analysis.update_statistics(wings, target_breed="Mellifera", mating_mode="free_mated")
            output = self.home / f"{len(wings)}.xlsx"
            analysis._do_export(output)
            wb = load_workbook(output)
            self.addCleanup(wb.close)
            rows = list(wb["Анализ"].values)
            expected["ИТОГО БАЛЛОВ"] = analysis.last_result.total_score
            for label, value in expected.items():
                with self.subTest(label=label, n=len(wings)):
                    self.assertEqual(next(r[2] for r in rows if label in str(r[1])), value)

    def test_mode_signal_refreshes_once_in_main_window(self):
        window = self._window()
        self._open_sample(window)
        for view, method, key in (
            (window.analysis_widget, "update_statistics", Qt.Key_Down),
            (window.interpretation_widget, "update_interpretation", Qt.Key_Up),
        ):
            with self.subTest(method=method), patch.object(view, method, wraps=getattr(view, method)) as refresh:
                QTest.keyClick(view.score_mode_combo, key)
                self.assertEqual(refresh.call_count, 1)

    def test_empty_sample_refreshes_once(self):
        analysis = self.widget(AnalysisWidget)
        analysis.update_statistics([])
        analysis.caste_changed.connect(lambda _: analysis.update_statistics([]))
        with patch.object(analysis, "update_statistics", wraps=analysis.update_statistics) as refresh:
            QTest.keyClick(analysis.caste_combo, Qt.Key_Down)
            self.assertEqual(refresh.call_count, 1)

    def test_best_bees_preserve_missed_index_and_drone_colors(self):
        analysis = self.widget(AnalysisWidget)
        analysis.update_statistics([measured(2.45, 2.1, .96), measured(3.282, .712, .922)],
                                   target_breed="Carnica")
        table = analysis.results_table
        with (patch("neurowings.core.colony_analysis.find_best_bees", return_value=[0, 1]) as best,
              patch.object(QMessageBox, "information")):
            self.assertEqual(table.item(1, 4).background().color().name(), "#ffc9c9")
            QTest.mouseClick(analysis.btn_best_bees, Qt.LeftButton)
            with self.subTest(caste="worker"):
                self.assertEqual(table.item(0, 1).background().color().name(), "#fff3bf")
                self.assertEqual(table.item(1, 4).background().color().name(), "#ffc9c9")
            analysis.set_caste("drone")
            best.return_value = [0]
            QTest.mouseClick(analysis.btn_best_bees, Qt.LeftButton)
            for row in (0, 1):
                self.assertEqual(table.item(row, 4).background().color().name(), "#e7f5ff")

    def test_analysis_passes_explicit_unknown_and_caste(self):
        analysis = self.widget(AnalysisWidget)
        graph = Mock()
        analysis.set_graphs_widget(graph)
        analysis.update_statistics([measured(.75, -15, .40)], target_breed="auto")
        self.assertIsNone(analysis.last_result.eval_breed)
        for caste in ("worker", "drone"):
            with self.subTest(caste=caste):
                analysis.set_caste(caste)
                self.assertEqual(graph.schedule_update.call_args.kwargs,
                                 {"analysis_breed": "", "caste": caste})

    def test_global_shows_fraction_for_selected_reference(self):
        view = self.widget(GlobalInterpretationWidget)
        wings = [measured() for _ in range(19)] + [measured(1.84, -2) for _ in range(4)]
        image = ImageData(Path("1.aek"), wings, source_format="aek")
        view.update_global({"1.aek": image}, target_breed="Caucasica")
        text = view.text_edit.toPlainText()
        self.assertIn("4 из 23 (17.4%)", text)
        self.assertNotIn("в стандарте 100.0%", text)

    def test_drone_families_do_not_compare_missing_worker_metrics(self):
        view = self.widget(GlobalInterpretationWidget)
        images = {name: ImageData(Path(name), [measured(ci) for _ in range(24)],
                                  caste="drone", source_format="aek")
                  for name, ci in (("1.aek", 2.7), ("2.aek", 1.6))}
        results = [analyze_colony(img, target_breed="Mellifera") for img in images.values()]
        results[0].breed_match_pct = None
        with patch("neurowings.ui.interpretation_widget.analyze_colony", side_effect=results):
            view.update_global(images, target_breed="Mellifera")
        self.assertEqual([s["name"] for s in view._last_payload["drone_families"]], list(images))
        self.assertFalse(view._last_payload["top_best"])

    def test_batch_blank_overlap_is_distinct_from_zero(self):
        batch = self.widget(BatchResultsWidget)
        image = ImageData(Path("1.jpg"), [wing(298, 370)])
        batch.update_batch_results({"1.jpg": image}, target_breed="auto")
        wb = load_workbook(batch.export_batch_to_excel(self.home / "auto.xlsx"))
        self.addCleanup(wb.close)
        for sheet in wb.worksheets[:2]:
            with self.subTest(target="auto", sheet=sheet.title):
                self.assertEqual([sheet[c].value for c in ("D2", "K2")], [0, 0])
                self.assertIn('"-"', sheet["D2"].number_format)
                self.assertIsNotNone(sheet["D2"].comment)
                self.assertIsNone(sheet["D3"].value)
        self.assertNotIn("Крылья в эталоне", wb.sheetnames)

        batch.update_batch_results({"1.jpg": image}, target_breed="Caucasica")
        wb_c = load_workbook(batch.export_batch_to_excel(self.home / "Caucasica.xlsx"))
        self.addCleanup(wb_c.close)
        for sheet in wb_c.worksheets[:2]:
            with self.subTest(target="Caucasica", sheet=sheet.title):
                self.assertEqual([sheet[c].value for c in ("D2", "K2")], [0, 0])
                self.assertNotIn('"-"', sheet["D2"].number_format)
                self.assertIsNone(sheet["D2"].comment)
        self.assertEqual(wb_c["Крылья в эталоне"]["H2"].value, 0.0)

        batch.update_batch_results({})
        batch.batch_results["old.jpg"] = dict(filename="old.jpg", total=23, identified=23,
                                              breed_match_pct=92.2)
        wb = load_workbook(batch.export_batch_to_excel(self.home / "old.xlsx"))
        self.addCleanup(wb.close)
        self.assertEqual(wb.active["D2"].value, 92.2)

    def test_batch_reference_matches_overlap_in_table_excel_and_png(self):
        from matplotlib.axes import Axes
        batch = self.widget(BatchResultsWidget)
        image = ImageData(Path("1.jpg"), [wing() for _ in range(24)])
        batch.update_batch_results({"1.jpg": image}, {"wings": image.wings}, target_breed="Caucasica")
        wb = load_workbook(batch.export_batch_to_excel(self.home / "сводная.xlsx"))
        self.addCleanup(wb.close)
        for row in (0, 1):
            with self.subTest(row=row):
                self.assertIn("Caucasica", batch.batch_table.item(row, 8).text())
                self.assertIn("Caucasica", wb.active.cell(row + 2, 9).value)
                self.assertAlmostEqual(wb.active.cell(row + 2, 4).value,
                                       wb["Крылья в эталоне"].cell(row + 2, 8).value, places=2)
        with patch.object(Axes, "table", autospec=True, side_effect=Axes.table) as table:
            batch.export_summary_to_png(self.home / "сводная.png", dpi=72)
        row = table.call_args.kwargs["cellText"][0]
        self.assertEqual(row[9], "Кавказская")
        self.assertEqual(row[4], batch.batch_table.item(1, 3).text())
