"""Доли по эталонам на экране и в PNG рассчитываются независимо."""

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from neurowings.core.breed_standards import (
    apply_breed_entries, get_all_breed_entries, get_default_breed_entries,
)
from neurowings.core.calculations import calculate_breed_probability
from neurowings.ui.graphs_widget import GraphsWidget
from PyQt5.QtWidgets import QApplication


class TestRangeGraphs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.addCleanup(apply_breed_entries, get_all_breed_entries(), save=False)
        apply_breed_entries(get_default_breed_entries(), save=False)
        self.widget = GraphsWidget()
        self.addCleanup(self.widget.close)

    def test_shared_wing_counts_once_for_each_matching_standard(self):
        # Все 23 крыла подходят Mellifera, последние четыре также подходят Caucasica.
        columns = ([1.6] * 19 + [1.9] * 4, [-3.0] * 19 + [-2.0] * 4, [.82] * 23)
        for render, args in (
            (self.widget._render_kartashov_2x2_matrix, ()),
            (self.widget._render_poroda_pchel_pies, (None,)),
        ):
            with self.subTest(chart=render.__name__):
                labels = []
                encode = self.widget._encode_figure

                def capture(fig, *args, **kwargs):
                    labels.extend(text.get_text() for text in fig.axes[0].texts)
                    return encode(fig, *args, **kwargs)

                with patch.object(self.widget, "_encode_figure", capture):
                    png = render(*columns, *args, dpi=72, apply_to_widget=False)
                self.assertTrue(png.startswith(b"\x89PNG"))
                self.assertIn("23 из 23", labels)
                self.assertIn("4 из 23", labels)
                self.assertIn("100,0%", labels)
                self.assertIn("17,4%", labels)
                for key in ("Mellifera", "Caucasica"):
                    expected = 100.0 * calculate_breed_probability(*columns, key)
                    self.assertIn(f"{expected:.1f}%".replace(".", ","), labels)

    def test_skip_incomplete_triples_without_renumbering_wings(self):
        self.widget.schedule_update(
            [1.6, 1.2, 0., 1.8, 1.9], [-3., None, -2., 0., -2.],
            [.8, .9, .7, float("nan"), .8], [3, 4, 7, 8, 9],
        )
        self.assertEqual(
            self.widget._pending_data, ([1.6, 1.9], [-3., -2.], [.8, .8], [3, 9])
        )
        self.widget.schedule_update([0.], [0.], [.8], [8])
        self.assertFalse(self.widget.btn_save_png.isEnabled())

    def test_long_standard_name_does_not_cover_counts(self):
        columns = ([1.5, 1.8], [-2., -1.], [.8, .8])
        long_name = "Среднерусская линия с очень длинным названием 12345"
        encode = self.widget._encode_figure

        def check(fig, *args, **kwargs):
            fig.canvas.draw()
            texts = fig.axes[0].texts
            label = next(t for t in texts if t.get_text().startswith("Средн"))
            count = next(t for t in texts if t.get_text() == "2 из 2")
            self.assertLess(label.get_window_extent().x1, count.get_window_extent().x0)
            return encode(fig, *args, **kwargs)

        with (
            patch.dict("neurowings.ui.graphs_widget.BREED_SHORT_NAMES_RU", {"Mellifera": long_name}),
            patch.object(self.widget, "_encode_figure", check),
        ):
            self.widget._render_kartashov_2x2_matrix(*columns, dpi=72, apply_to_widget=False)
