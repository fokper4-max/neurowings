"""Раздельные проверки уточнения, подсказок на снимке и двух окон сравнения."""
from test_v300_ui_smoke import QTest, Qt, UiSmokeCase
from unittest import TestCase
from unittest.mock import Mock

import numpy as np
from PyQt5.QtCore import QTimer

from neurowings.core.data_models import WingPoint
from neurowings.core.point_checks import review_points
from neurowings.workers.point_consensus import refine_points


class PrecisionTests(TestCase):
    def setUp(self):
        self.q = [(100, 40), (740, 50), (340, 100), (180, 70),
                  (350, 230), (460, 275), (500, 270), (330, 400)]
        self.raw = [(x + 9, y + 3) for x, y in self.q]
        self.crop = np.zeros((460, 800, 3), dtype=np.uint8)

    def apply(self, snap, **kw):
        fields = dict(stage1=self.q, stage2=self.q, first=self.q, second=self.q,
                      raw=self.raw, crop=self.crop, offset=(0, 0), scale=1.)
        fields.update(kw)
        return refine_points(self.q, snap=snap, **fields)

    def test_snap_requires_two_supporting_views_and_preserves_input(self):
        near = Mock(side_effect=[(352., 230.), (353., 230.)])
        new = self.apply(near)
        self.assertEqual(self.q[4], (350, 230))
        self.assertAlmostEqual(new[4][0], 350.875)
        self.assertEqual(near.call_count, 2)
        for other in [(350, 230), (355, 230), (340, 230)]:
            self.assertEqual(self.apply(Mock(side_effect=[(352., 230.), other])), self.q)
        scaled = self.apply(Mock(side_effect=[(126., 90.), (126., 90.)]),
                            offset=(100, 50), scale=.5)
        self.assertAlmostEqual(scaled[4][0], 350.7)

    def test_disagreement_or_fallback_is_not_a_vote(self):
        snap = lambda _, x, y, **kw: (x, y)
        a = [(101, 40)] + self.q[1:]
        b = [(105, 40)] + self.q[1:]
        self.assertAlmostEqual(self.apply(snap, first=a, second=b)[0][0], 103.75)
        self.assertEqual(self.apply(snap, first=a, second=b, raw=b), self.q)
        self.assertEqual(self.apply(snap, first=a, second=self.raw), self.q)
        self.assertEqual(self.apply(snap, stage1=[(500, 400)] * 8), self.q)
        self.assertEqual(self.apply(snap, second=[(float("nan"), 5)] * 8), self.q)
        self.assertEqual(self.apply(snap, scale=0), self.q)
        self.assertEqual(self.apply(snap, second=[]), self.q)


class PointCheckWindowTests(UiSmokeCase):
    def test_marks_only_automatic_disagreement_and_keeps_manual_edit(self):
        w = self._window()
        tps = self._open_sample(w)
        content = tps.read_bytes()
        wing = w.current_image.wings[0]
        pts = wing.get_active_points()
        for attr in ("points", "points_stage1", "points_stage2"):
            setattr(wing, attr, [WingPoint(x, y) for x, y in pts])
        wing.point_sources = ["stage2"] * 8
        wing.points_stage1[5].x += 35
        self.assertEqual(list(review_points(wing)), [5])
        w._update_display()
        marked = next(i for i in w.point_items if i.wing_idx == 0 and i.point_idx == 5)
        self.assertIn("Проверьте точку 6", marked.toolTip())
        self.assertEqual(marked.label.text(), "6?")
        results = []

        def inspect():
            modal = self.app.activeModalWidget()
            if modal is not None:
                try:
                    results.append(modal.table.item(0, 7).text())
                    QTest.mouseClick(modal.open_photo, Qt.LeftButton)
                finally:
                    modal.close()

        QTimer.singleShot(0, inspect)
        self._action(w, "Сравнить с авторазметкой").trigger()
        self.assertEqual(results, ["6"])
        wing.point_sources[5] = "manual"
        wing.points[5].is_manual = True
        self.assertEqual(review_points(wing), {})
        w._update_display()
        item = next(i for i in w.point_items if i.wing_idx == 0 and i.point_idx == 5)
        self.assertEqual(item.label.text(), "6")
        self.assertEqual(tps.read_bytes(), content)
