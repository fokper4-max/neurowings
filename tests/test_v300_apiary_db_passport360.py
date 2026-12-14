"""Пасека в отдельной базе, живые сигналы формы и безопасный PDF."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import ast
from contextlib import closing
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from neurowings.core.apiary_db import ApiaryDB, compute_bonitation_360
from neurowings.core.breeding_passport import generate_breeding_passport_360_pdf


class ApiaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / 'пасека.sqlite3'
        self.db = ApiaryDB(self.path)
        self.cid = self.db.upsert_colony('Семья 1')

    def tearDown(self):
        self.db.close()
        self.temp.cleanup()

    def test_crud_persistence_and_foreign_keys(self):
        aid = self.db.ensure_apiary('Лес', region='Урал')
        self.assertEqual(aid, self.db.ensure_apiary('Лес'))
        self.db.upsert_colony(colony_id=self.cid, apiary_id=aid, queen_number='42', scutum_width_mm=4.6)
        self.assertEqual(self.db.list_colonies(aid)[0]['queen_number'], '42')
        self.assertEqual(self.db.get_colony(self.cid)['name'], 'Семья 1')
        self.assertEqual(self.db.connection.execute('PRAGMA journal_mode').fetchone()[0], 'wal')
        self.assertEqual(self.db.connection.execute('PRAGMA foreign_keys').fetchone()[0], 1)
        self.db.add_morphometry_record(self.cid, 2024, total_score=12, payload_json={'режим': 'тест'})
        self.db.add_morphometry_record(self.cid, 2025, total_score=15)
        last = self.db.add_morphometry_record(self.cid, 2025, total_score=16)
        self.assertEqual(self.db.list_morphometry_history(self.cid)[0]['id'], last)
        self.db.add_bonitation_record(self.cid, 2024, honey_kg=10)
        self.db.add_bonitation_record(self.cid, 2025, honey_kg=20)
        self.assertEqual(self.db.list_bonitation_history(self.cid)[0]['honey_kg'], 20)
        self.db.close()
        self.db.close()
        with self.assertRaises(RuntimeError):
            self.db.list_colonies()
        self.db = ApiaryDB(self.path)
        self.assertEqual(self.db.get_colony(self.cid)['scutum_width_mm'], 4.6)
        with self.assertRaises(ValueError):
            self.db.upsert_colony(colony_id=99999, name='Нет')
        with self.assertRaises(Exception):
            self.db.add_bonitation_record(99999, 2026)

    def test_pedigree_five_generations_and_cycle(self):
        parent = self.cid
        for generation in range(2, 6):
            parent = self.db.upsert_colony(f'Семья {generation}', mother_colony_id=parent,
                                          father_line='Линия А', generation_num=generation)
        tree = self.db.get_pedigree_tree(parent)
        self.assertEqual(len(tree['generations']), 5)
        self.assertFalse(tree['cycles'])
        self.db.upsert_colony(colony_id=self.cid, mother_colony_id=parent)
        tree = self.db.get_pedigree_tree(parent, 7)
        self.assertTrue(tree['cycles'])
        self.assertLessEqual(len(tree['generations']), 8)
        self.assertEqual(self.db.assess_inbreeding(parent)['risk_level'], 'high')

    def test_inbreeding_same_parents_and_spotted_boundaries(self):
        self.db.upsert_colony(colony_id=self.cid, mother_colony_id=self.cid, father_line=f'id:{self.cid}')
        self.assertGreater(self.db.assess_inbreeding(self.cid)['F_est'], 0)
        unrelated = self.db.upsert_colony('Независимая')
        for value, risk in [(9.9, 'low'), (10, 'medium'), (24.9, 'medium'), (25, 'high')]:
            self.db.add_bonitation_record(unrelated, 2026, brood_spotted_pct=value)
            result = self.db.assess_inbreeding(unrelated)
            self.assertEqual(result['risk_level'], risk)
            self.assertEqual(result['brood_spotted_pct'], value)
        self.db.add_bonitation_record(unrelated, 2027, honey_kg=10)
        self.assertEqual(self.db.assess_inbreeding(unrelated)['brood_spotted_pct'], 25)
        r = self.db.assess_inbreeding(self.cid)
        self.assertAlmostEqual(r['honey_loss_kg_est'], .4 * r['F_est'])

    def test_repeated_father_and_resolved_common_ancestor(self):
        self.db.upsert_colony(colony_id=self.cid, father_line='Линия А')
        child = self.db.upsert_colony('Дочь', mother_colony_id=self.cid, father_line='Линия А')
        self.assertEqual(self.db.assess_inbreeding(child)['risk_level'], 'medium')
        self.db.upsert_colony(colony_id=child, father_line=f'id:{self.cid}')
        self.assertEqual(self.db.assess_inbreeding(child)['F_est'], 12.5)

    def test_plateau_and_outcross_and_annual_trends(self):
        for generation, status in [(1, 'active'), (3, 'warning'), (5, 'plateau')]:
            self.db.upsert_colony(colony_id=self.cid, generation_num=generation)
            self.assertEqual(self.db.assess_selection_plateau(self.cid)['status'], status)
        self.db.upsert_colony(colony_id=self.cid, father_line='Старая')
        daughter = self.db.upsert_colony('Новая', generation_num=8, mother_colony_id=self.cid, father_line='Новая линия')
        self.assertEqual(self.db.assess_selection_plateau(daughter)['status'], 'active')
        for year in (2023, 2024, 2025):
            self.db.add_morphometry_record(self.cid, year, total_score=15)
            self.db.add_bonitation_record(self.cid, year, honey_kg=20)
        self.db.add_morphometry_record(self.cid, 2025, total_score=15)
        trend = self.db.assess_selection_plateau(self.cid)['trends']
        self.assertTrue(trend['morphometry']['flat_or_declining'])
        self.assertEqual(trend['morphometry']['years'], 3)

    @staticmethod
    def full_bonitation(score=5):
        return dict(wintering_score=score, spring_dev_score=score, egg_laying_score=score,
                    non_swarming_score=score, gentleness_score=score,
                    honey_kg=60, apiary_avg_honey_kg=50)

    def test_bonitation_scales_and_missing(self):
        result = compute_bonitation_360(self.full_bonitation(), {'total_score': 18})
        self.assertEqual(result['malkov_score'], 35)
        self.assertEqual(result['malkov_class'], 'Суперэлита')
        self.assertEqual(result['bornus_score'], 100)
        self.assertEqual(compute_bonitation_360({}, {'total_score': 0})['scores']['breed_score_5'], 1)
        self.assertIsNone(compute_bonitation_360({})['malkov_score'])
        for score, honey, label in [(1, 0, 'Выбраковка'), (3, 50, 'Пользовательная / контроль'),
                                     (4, 50, 'Племенная (элита)')]:
            b = self.full_bonitation(score)
            b.update(honey_kg=honey, breed_score_5=score)
            self.assertEqual(compute_bonitation_360(b)['malkov_class'], label)
        for value in (0, 6, 2.5, float('nan')):
            with self.assertRaises(ValueError):
                self.db.add_bonitation_record(self.cid, 2026, wintering_score=value)

    def test_negative_morphometry_score_is_preserved_in_passport_360(self):
        import fitz

        for fields in ({"total_score": -101}, {"total_score": -1.5},
                       {"total_score": 11, "max_score": 10}, {"sample_size": -1},
                       {"max_score": -1}, {"landmark_mode": -1}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.db.add_morphometry_record(self.cid, **fields)
        self.db.add_morphometry_record(self.cid, total_score=-16, sample_size=24)
        record, = self.db.list_morphometry_history(self.cid)
        self.assertEqual(record["total_score"], -16)
        self.db.add_bonitation_record(self.cid, **self.full_bonitation())
        rating = compute_bonitation_360(self.full_bonitation(), record)
        self.assertEqual(rating["scores"]["breed_score_5"], 1)
        path = self.path.with_suffix(".pdf")
        generate_breeding_passport_360_pdf(self.db, self.cid, path)
        with fitz.open(path) as pdf:
            self.assertIn("-16/18", "".join(page.get_text() for page in pdf))

    def test_vsh_boundaries_and_anti_one_sided(self):
        b = self.full_bonitation()
        b.update(varroa_wash_pct=3, pin_test_6h_pct=90, vsh_smr_pct=75, wintering_score=2)
        r = compute_bonitation_360(b, {'total_score': 15})
        self.assertEqual(list(r['resistance'].values()), [True, False, False])
        self.assertTrue(r['anti_one_sided'])
        b.update(varroa_wash_pct=3.01, pin_test_6h_pct=90.1, vsh_smr_pct=75.1, wintering_score=5)
        r = compute_bonitation_360(b, {'total_score': 18})
        self.assertEqual(list(r['resistance'].values()), [False, True, True])
        self.assertFalse(r['anti_one_sided'])
        b['honey_kg'] = 39
        self.assertTrue(compute_bonitation_360(b, {'total_score': 18})['anti_one_sided'])

    def test_pdf_qr_uses_canonical_id_and_matches_site_schema(self):
        import cv2
        import fitz
        import numpy as np
        from datetime import date
        from urllib.parse import parse_qs, urlsplit
        from neurowings.core import passport_verify
        from neurowings.core.constants import APP_VERSION

        measured = '2024-02-29'
        self.db.add_morphometry_record(self.cid, measured_date=measured, eval_breed='  ', total_score=16,
                                       sample_size=30, ci_mean=2.34567, ci_std=.12345,
                                       dsa_mean=-2.345, dsa_std=.987, hi_mean=.98765, hi_std=.04567)
        path = self.path.with_suffix('.pdf')
        for stored_id, day in [('legacy-id', measured), ('legacy-id', '2026-12-13'),
                               ('legacy-id', '2026-12-14'),
                               ('NW-20240229-AbCd1234', date.today().isoformat())]:
            with self.subTest(stored_id=stored_id, day=day):
                with self.db.connection:
                    self.db.connection.execute(
                        'UPDATE morphometry_records SET passport_id=?, measured_date=?',
                        (stored_id, day if stored_id == 'legacy-id' else '2025-02-30'))
                generate_breeding_passport_360_pdf(self.db, self.cid, path)
                with fitz.open(path) as doc:
                    page = doc[1]
                    image, = page.get_images()
                    bounds, = page.get_image_rects(image)
                    pix = page.get_pixmap(dpi=720, colorspace=fitz.csGRAY,
                                          clip=bounds + (-4, -4, 4, 4))
                    pixels = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
                link, _, _ = cv2.QRCodeDetector().detectAndDecode(pixels)
                self.assertTrue(link.startswith('https://pchelovodam.ru/verify?t='), link)
                token, = parse_qs(urlsplit(link).query)['t']
                payload = passport_verify.decode_passport_token(token)
                expected = dict(v=1, ver=str(APP_VERSION), dt=day, fam='Семья 1', br='Hybrid',
                                sc=16, mx=18, n=30, ci=[2.346, .123], dsa=[-2.35, .99], hi=[.988, .046])
                self.assertRegex(payload['id'], r'^NW-[0-9]{8}-[0-9A-F]{8}$')
                suffix = hashlib.sha256(passport_verify._canonical_bytes(expected)).hexdigest()[:8].upper()
                expected['id'] = f"NW-{day.replace('-', '')}-{suffix}"
                self.assertEqual(payload, expected)
                for key, value in expected.items():
                    self.assertIs(type(payload[key]), type(value), key)
                    if isinstance(value, list):
                        self.assertTrue(all(type(number) is float for number in payload[key]), key)

    def test_reissued_360_qr_against_registered_passport(self):
        try:
            from app.modules.passports import register_passport, verify_passport_request
        except ModuleNotFoundError as exc:
            if exc.name not in ('app', 'app.modules', 'app.modules.passports'):
                raise
            self.skipTest('Для проверки реестра добавьте каталог сайта seo-api в PYTHONPATH')
        from app.db import db_session, init_db
        from neurowings.core.breeding_passport import _qr_payload
        from neurowings.core.passport_verify import encode_passport_token

        self.db.add_morphometry_record(self.cid, measured_date='2024-02-29', eval_breed='Hybrid',
                                       total_score=-16, sample_size=30, ci_mean=2.3, ci_std=.1,
                                       dsa_mean=-2.3, dsa_std=.9, hi_mean=.98, hi_std=.04)

        def current_payload():
            return _qr_payload(self.db.get_colony(self.cid), self.db.list_morphometry_history(self.cid)[0])

        original = current_payload()
        with self.db.connection:
            self.db.connection.execute('UPDATE morphometry_records SET passport_id=? WHERE colony_id=?',
                                       (original['id'], self.cid))
        with db_session(init_db(Path(self.temp.name) / 'registry.sqlite3')) as registry:
            register_passport(registry, encode_passport_token(original))
            unchanged = current_payload()
            self.assertEqual(unchanged, original)
            checked = verify_passport_request(registry, encode_passport_token(unchanged))
            self.assertEqual(checked['status'], 'valid_registered')
            self.assertEqual(checked['payload']['sc'], -16)
            self.db.upsert_colony(colony_id=self.cid, name='Семья 2')
            renamed = current_payload()
            checked = verify_passport_request(registry, encode_passport_token(renamed))
            self.assertEqual(checked['status'], 'valid_offline')
            self.assertRegex(renamed['id'], r'^NW-20240229-[0-9A-F]{8}$')
            self.assertNotEqual(renamed['id'], original['id'])
            self.assertEqual(checked['payload']['fam'], 'Семья 2')

    def test_pdf_two_pages_and_protected_files(self):
        import fitz
        self.db.add_morphometry_record(self.cid, 2026, total_score=18, eval_breed='Среднерусская', sample_size=30)
        self.db.add_bonitation_record(self.cid, 2026, **self.full_bonitation())
        path = Path(self.temp.name) / 'паспорт.pdf'
        for qr in (False, True):
            self.assertEqual(generate_breeding_passport_360_pdf(self.db, self.cid, path, qr), path)
            self.assertTrue(path.read_bytes().startswith(b'%PDF-'))
            self.assertGreater(path.stat().st_size, 5000)
            with fitz.open(path) as doc:
                self.assertEqual(len(doc), 2)
                self.assertAlmostEqual(doc[0].rect.width, 595.28, places=1)
                text = ''.join(page.get_text() for page in doc)
                self.assertIn('Племенной паспорт семьи', text)
                self.assertIn('Малков', text)
                self.assertNotIn(chr(0x2014), text)
                self.assertNotIn(chr(0x2013), text)
        for name in ('original.tps', 'fake.pdf'):
            source = Path(self.temp.name) / name
            source.write_bytes(b'LM=8\n1.25 2.50\nSCALE=1\nID=0\n')
            before = hashlib.sha256(source.read_bytes()).digest()
            with self.assertRaises(FileExistsError):
                generate_breeding_passport_360_pdf(self.db, self.cid, source)
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), before)

    def test_real_tps_reference_unchanged(self):
        source = Path(__file__).parent / 'fixtures' / 'tpsdig2_manual_sample.tps'
        before = hashlib.sha256(source.read_bytes()).digest()
        self.db.add_morphometry_record(self.cid, 2026, source_path=str(source))
        self.db.list_morphometry_history(self.cid)
        generate_breeding_passport_360_pdf(self.db, self.cid, Path(self.temp.name) / 'reference.pdf')
        self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), before)

    def test_pdf_empty_and_large_history(self):
        import fitz
        for year in range(2000, 2026):
            self.db.add_morphometry_record(self.cid, year, eval_breed='Длинная порода ' * 20)
        path = Path(self.temp.name) / 'long.pdf'
        generate_breeding_passport_360_pdf(self.db, self.cid, path)
        with fitz.open(path) as doc:
            self.assertEqual(len(doc), 2)
        empty = self.db.upsert_colony('Без данных')
        generate_breeding_passport_360_pdf(self.db, empty, path)
        with fitz.open(path) as doc:
            self.assertEqual(len(doc), 2)
            self.assertIn('Недостаточно данных', doc[1].get_text())


class WidgetTests(unittest.TestCase):
    def test_clicks_check_current_apiary_license_before_writing(self):
        from PyQt5.QtCore import Qt
        from PyQt5.QtTest import QTest
        from PyQt5.QtWidgets import QApplication, QMessageBox
        from neurowings.core.licensing import LicenseManager, sign_license_key
        from neurowings.ui.apiary_db_widget import ApiaryDbWidget

        app = QApplication.instance() or QApplication([])
        secret = os.urandom(32).hex()
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(Path, 'home', return_value=Path(temp)),
            patch.dict(os.environ, {'NEUROWINGS_LICENSE_SECRET': secret}),
            patch.object(QMessageBox, 'exec_') as modal,
            patch.object(QMessageBox, 'show') as message,
            closing(ApiaryDbWidget(db_path=Path(temp) / 'test.sqlite3')) as widget,
        ):
            widget.resize(1366, 768)
            widget.show()
            app.processEvents()
            self.assertTrue(widget.isEnabled())
            QTest.mouseClick(widget.add_button, Qt.LeftButton)
            self.assertEqual(widget.db.list_colonies(), [])
            self.assertIsNone(widget.current_colony_id)
            self.assertIn('Pro', widget.status_label.text())

            manager = LicenseManager()
            key = sign_license_key({'v': 1, 'tier': 'pro', 'owner': 'Тест', 'id': 'NWK-apiary',
                                    'issued': '2020-01-01', 'expires': None}, secret)
            self.assertTrue(manager.activate_key(key)[0])
            QTest.mouseClick(widget.add_button, Qt.LeftButton)
            colony, = widget.db.list_colonies()
            cid = widget.current_colony_id
            self.assertEqual(cid, colony['id'])

            manager.clear_key()
            widget.name_edit.setText('Новое имя')
            QTest.mouseClick(widget.save_colony_button, Qt.LeftButton)
            self.assertEqual(widget.db.get_colony(cid)['name'], colony['name'])
            self.assertIn('Pro', widget.status_label.text())
            widget.tabs.setCurrentIndex(2)
            widget.bonitation_inputs['honey_kg'].setText('25')
            QTest.mouseClick(widget.save_bonitation_button, Qt.LeftButton)
            self.assertEqual(widget.db.list_bonitation_history(cid), [])
            self.assertIn('Pro', widget.status_label.text())
            modal.assert_not_called()
            message.assert_not_called()

    def test_real_clicks_signals_and_database_restart(self):
        from PyQt5.QtWidgets import QApplication, QMessageBox
        from PyQt5.QtTest import QTest, QSignalSpy
        from PyQt5.QtCore import Qt
        from neurowings.ui.apiary_db_widget import ApiaryDbWidget
        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as temp, patch.object(QMessageBox, 'exec_', side_effect=AssertionError('Модальный диалог запрещён')), patch.object(QMessageBox, 'show', side_effect=AssertionError('Диалог запрещён')):
            path = Path(temp) / 'test.sqlite3'
            widget = ApiaryDbWidget(db_path=path, enforce_license=False)
            widget.resize(1100, 650)
            widget.show()
            app.processEvents()
            QTest.mouseClick(widget.add_button, Qt.LeftButton)
            cid = widget.current_colony_id
            self.assertIsNotNone(cid)
            widget.name_edit.setText('Матка 42')
            widget.scutum_spin.setValue(4.65)
            widget.mating_combo.setCurrentIndex(1)
            QTest.mouseClick(widget.save_colony_button, Qt.LeftButton)
            for index in range(widget.tabs.count()):
                QTest.mouseClick(widget.tabs.tabBar(), Qt.LeftButton, pos=widget.tabs.tabBar().tabRect(index).center())
                app.processEvents()
            self.assertLessEqual(widget.minimumSizeHint().width(), 1366)
            self.assertLessEqual(widget.minimumSizeHint().height(), 768)
            for button, signal, index in [(widget.scutum_button, widget.open_scutum_caliper_requested, 0),
                                          (widget.save_scan_button, widget.save_current_morphometry_requested, 1),
                                          (widget.export_button, widget.export_passport_360_requested, 3)]:
                widget.tabs.setCurrentIndex(index)
                spy = QSignalSpy(signal)
                QTest.mouseClick(button, Qt.LeftButton)
                self.assertEqual(list(spy[0]), [cid])
            widget.tabs.setCurrentIndex(2)
            widget.bonitation_inputs['honey_kg'].setText('25,5')
            widget.save_bonitation_button.click()
            self.assertEqual(widget.db.list_bonitation_history(cid)[0]['honey_kg'], 25.5)
            widget.close()
            reopened = ApiaryDbWidget(db_path=path, enforce_license=False)
            self.assertEqual(reopened.current_colony_id, cid)
            self.assertEqual(reopened.name_edit.text(), 'Матка 42')
            self.assertEqual(reopened.scutum_spin.value(), 4.65)
            self.assertEqual(reopened.mating_combo.currentData(), 'island')
            reopened.close()


class SourceTests(unittest.TestCase):
    def test_typography_and_self_calls(self):
        root = Path(__file__).resolve().parents[1]
        for relative in ('neurowings/core/apiary_db.py', 'neurowings/core/breeding_passport.py',
                         'neurowings/ui/apiary_db_widget.py', 'tests/test_v300_apiary_db_passport360.py'):
            text = (root / relative).read_text(encoding='utf-8')
            for code in (0x2014, 0x2013):
                self.assertNotIn(chr(code), text, relative)
            tree = ast.parse(text)
            if relative.endswith('apiary_db.py'):
                for cls in (n for n in tree.body if isinstance(n, ast.ClassDef)):
                    methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
                    for node in ast.walk(cls):
                        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == 'self':
                            self.assertIn(node.func.attr, methods)


class ReadOnlyApiaryTests(unittest.TestCase):
    def test_free_without_database_or_schema_is_empty(self):
        with tempfile.TemporaryDirectory() as temp:
            profile = Path(temp) / 'новый профиль'
            path = profile / '.neurowings_apiary.sqlite3'
            for existing in (False, True):
                with self.subTest(existing=existing):
                    if existing:
                        profile.mkdir()
                        path.touch()
                    with patch.object(Path, 'home', return_value=profile), ApiaryDB(read_only=True) as db:
                        self.assertEqual(db.list_colonies(), [])
                        self.assertIsNone(db.get_colony(1))
                        self.assertEqual(db.list_morphometry_history(1), [])
                        self.assertEqual(db.list_bonitation_history(1), [])
                        self.assertIsNone(db.get_pedigree_tree(1)['root'])
                        self.assertFalse(db.assess_inbreeding_risk(1))
                        self.assertFalse(db.detect_selection_plateau(1))
                        for write, args in (
                            (db.ensure_apiary, ('Лес',)), (db.upsert_colony, ('Семья',)),
                            (db.add_morphometry_record, (1,)), (db.add_bonitation_record, (1,)),
                        ):
                            with self.subTest(write=write.__name__), self.assertRaisesRegex(
                                PermissionError, 'База пасеки открыта только для чтения на тарифе Free'
                            ):
                                write(*args)
                        self.assertEqual(profile.exists(), existing)
                        if existing:
                            self.assertEqual(list(profile.iterdir()), [path])
                            self.assertEqual(path.read_bytes(), b'')

    def test_free_reads_existing_families_without_creating_journal(self):
        import sqlite3
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'пасека #1.sqlite3'
            with ApiaryDB(path) as writer:
                cid = writer.upsert_colony('Семья с историей')
                writer.add_morphometry_record(cid, 2025, sample_size=17)
                with ApiaryDB(path, read_only=True) as concurrent:
                    self.assertEqual(concurrent.get_colony(cid)['name'], 'Семья с историей')
            before = path.read_bytes()
            with ApiaryDB(path, read_only=True) as db:
                self.assertEqual(db.list_colonies()[0]['name'], 'Семья с историей')
                self.assertEqual(db.list_morphometry_history(cid)[0]['sample_size'], 17)
                self.assertEqual(db.connection.execute('PRAGMA query_only').fetchone()[0], 1)
                with self.assertRaises(sqlite3.OperationalError):
                    db.connection.execute('DELETE FROM colonies')
                with self.assertRaises(PermissionError):
                    db.upsert_colony(colony_id=cid, name='Изменено')
                self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(path.read_bytes(), before)

    def test_free_refresh_sees_a_later_commit_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'пасека.sqlite3'
            with ApiaryDB(path) as writer:
                writer.upsert_colony('Семья 1')
            with ApiaryDB(path, read_only=True) as db:
                self.assertEqual(len(db.list_colonies()), 1)
                with ApiaryDB(path) as writer:
                    cid = writer.upsert_colony('Семья 2')
                self.assertEqual(db.get_colony(cid)['name'], 'Семья 2')
                self.assertEqual(list(path.parent.iterdir()), [path])
                with ApiaryDB(path) as writer:
                    cid = writer.upsert_colony('Семья 3')
                    self.assertEqual(db.get_colony(cid)['name'], 'Семья 3')
                self.assertEqual(len(db.list_colonies()), 3)


if __name__ == '__main__':
    unittest.main()
