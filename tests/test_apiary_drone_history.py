"""История семьи хранит отдельные промеры для рабочих пчёл и трутней."""

import json

from test_v300_ui_smoke import QTest, Qt, UiSmokeCase


class ApiaryDroneHistoryTests(UiSmokeCase):
    def test_drone_history_uses_drone_measurements_without_worker_score(self):
        self._activate_lab()
        window = self._window()
        self._open_sample(window)
        apiary = window.apiary_db_widget
        self.assertEqual(apiary.db.db_path.parent, self.home)
        window.tab_widget.setCurrentWidget(apiary)
        QTest.mouseClick(apiary.add_button, Qt.LeftButton)
        cid = apiary.current_colony_id
        apiary.tabs.setCurrentIndex(1)
        QTest.mouseClick(apiary.save_scan_button, Qt.LeftButton)
        worker, = apiary.db.list_morphometry_history(cid)
        self.assertGreater(worker["max_score"], 0)

        widget = window.analysis_widget
        window.tab_widget.setCurrentWidget(widget)
        QTest.keyClick(widget.caste_combo, Qt.Key_Down)
        self.assertEqual(window.caste, "drone")
        window.tab_widget.setCurrentWidget(apiary)
        QTest.mouseClick(apiary.save_scan_button, Qt.LeftButton)
        drone = widget.last_result.drone_result
        current, previous = apiary.db.list_morphometry_history(cid)
        self.assertEqual(current["caste"], "drone")
        self.assertEqual((current["total_score"], current["max_score"]), (0, 0))
        self.assertEqual(current["sample_size"], drone.valid_count)
        self.assertEqual(current["breed_match_pct"], drone.breed_fit_pct)
        payload = json.loads(current["payload_json"])
        self.assertEqual(payload["score"], 0)
        self.assertEqual(payload["breed_match_pct"], drone.breed_fit_pct)
        for key in ("ci", "dsa", "hi"):
            stats = getattr(drone, key)
            for metric in ("mean", "std"):
                self.assertAlmostEqual(current[f"{key}_{metric}"], getattr(stats, metric))
                self.assertAlmostEqual(payload[f"{metric}_{key}"], getattr(stats, metric))
        self.assertEqual(previous, worker)
        self.assertEqual(apiary.history_table.item(0, 3).text(), "Трутни")
        self.assertEqual(apiary.history_table.item(1, 3).text(),
                         f'{worker["total_score"]}/{worker["max_score"]}')

    def test_old_and_new_drone_records_do_not_change_worker_trend(self):
        from neurowings.core.apiary_db import ApiaryDB

        with ApiaryDB(self.home / "пасека.sqlite") as db:
            cid = db.upsert_colony("Семья", generation_num=5)
            for year, score in [(2023, 10), (2024, 12), (2025, 14)]:
                db.add_morphometry_record(cid, year, caste="worker", total_score=score)
            baseline = db.assess_selection_plateau(cid)
            self.assertEqual(baseline["trends"]["morphometry"]["delta"], 4)
            db.add_morphometry_record(cid, 2025, caste="drone", total_score=18)
            db.add_morphometry_record(cid, 2026, caste="drone", total_score=0, max_score=0)
            rows = db.list_morphometry_history(cid)
            self.assertEqual(db.assess_selection_plateau(cid), baseline)
            self.assertEqual(db.list_morphometry_history(cid), rows)
