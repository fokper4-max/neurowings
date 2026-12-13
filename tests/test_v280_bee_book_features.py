"""Проверки книги пчеловода v2.8.0 без сети и изменения файлов владельца."""

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import re
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
# Импорт библиотек тоже изолирован: matplotlib и YOLO могут создать свои кэши.
_IMPORT_HOME = tempfile.TemporaryDirectory(prefix='neurowings-v280-import-')
with patch.object(Path, 'home', return_value=Path(_IMPORT_HOME.name)), patch.dict(os.environ, {
    'HOME': _IMPORT_HOME.name, 'USERPROFILE': _IMPORT_HOME.name,
    'LOCALAPPDATA': _IMPORT_HOME.name, 'APPDATA': _IMPORT_HOME.name,
    'MPLCONFIGDIR': _IMPORT_HOME.name, 'YOLO_CONFIG_DIR': _IMPORT_HOME.name,
    'QT_QPA_PLATFORM': 'offscreen', 'YOLO_OFFLINE': 'true',
    'YOLO_AUTOINSTALL': 'false', 'NEUROWINGS_DISABLE_AUTO_AI': '1',
}):
    # На Windows torch должен импортироваться раньше Qt.
    from neurowings.core import ai_interpreter, project_io
    from neurowings.core.breed_standards import (
        apply_breed_entries, get_all_breed_entries, get_default_breed_entries,
    )
    from neurowings.core.calculations import (
        analyze_ruttner_ci_distribution, identify_breed, is_kausche_outlier,
        KARTASHOV_CI_BOUNDS, KAUSCHE_MIN_DEG, KAUSCHE_MAX_DEG,
    )
    from neurowings.core.colony_analysis import ColonyAnalysisService
    from neurowings.core.constants import APP_VERSION, BREED_BIOLOGY_NOTES, format_comb_age_ru
    from neurowings.core.data_models import ImageData, Wing, WingAnalysis, WingPoint
    from neurowings.core.image_io import read_image_dpi
    from neurowings.core.pdf_passport import (
        export_apiary_pdf_folder, generate_apiary_pdf_book, generate_pdf_passport,
    )
    from neurowings import batch_cli
    from neurowings.ui.batch_widget import BatchResultsWidget
    from neurowings.ui.graphs_widget import GraphsWidget, CI_CLASS_BOUNDS
    from PIL import Image
    from matplotlib.axes import Axes
    from PyQt5.QtWidgets import QApplication


def geometric_wing(angle=151.0, ci=2.7):
    """Восемь настоящих точек с заданным углом P5-P6-P7 и длинами жилок."""
    points = [(48, 144), (243, 126), (129, 123), (72, 126),
              (126, 87), (153, 72), (168, 75), (120, 33)]
    direction = math.atan2(15, -27) - math.radians(angle)
    radius = math.hypot(27, 15) / ci
    points[6] = (153 + radius * math.cos(direction), 72 + radius * math.sin(direction))
    wing = Wing(points=[WingPoint(x, y, is_manual=True) for x, y in points],
                point_sources=['manual'] * 8)
    wing.analyze(image_height=200, round_coords=False, image_dpi=600.0)
    return wing


def indexed_wings(values):
    """Готовые промеры для изолированных проверок статистики и экспорта."""
    wings = []
    for ci in values:
        breeds, valid = identify_breed(ci, 3.5, 1.06)
        wings.append(Wing(analysis=WingAnalysis(
            is_valid=True, CI=ci, DsA=3.5, HI=1.06, breeds=breeds,
            index_valid=valid, is_identified=bool(breeds), kausche_angle=151.0,
        )))
    return wings


def pdf_pages(path):
    """Настоящий парсер, либо число объектов Page в PDF matplotlib."""
    try:
        from pypdf import PdfReader
    except ImportError:
        return len(re.findall(rb'/Type\s*/Page\b', Path(path).read_bytes()))
    with Path(path).open('rb') as stream:
        return len(PdfReader(stream).pages)


class SandboxTest(unittest.TestCase):
    _app = None

    def setUp(self):
        sandbox = tempfile.TemporaryDirectory(prefix='neurowings-v280-')
        self.addCleanup(sandbox.cleanup)
        self.home = Path(sandbox.name)
        self.enterContext(patch.object(Path, 'home', return_value=self.home))
        self.enterContext(patch.dict(os.environ, {
            'HOME': str(self.home), 'USERPROFILE': str(self.home),
            'APPDATA': str(self.home), 'LOCALAPPDATA': str(self.home),
            'XDG_CONFIG_HOME': str(self.home), 'XDG_CACHE_HOME': str(self.home),
            'QT_QPA_PLATFORM': 'offscreen', 'NEUROWINGS_DISABLE_AUTO_AI': '1',
            'YOLO_OFFLINE': 'true', 'YOLO_AUTOINSTALL': 'false',
            'NEUROWINGS_OPEN_FOLDER': '',
        }))
        SandboxTest._app = QApplication.instance() or QApplication([])
        self.app = SandboxTest._app
        # Не наследуем изменённые эталоны от других тестовых модулей.
        previous = get_all_breed_entries()
        self.addCleanup(apply_breed_entries, previous, save=False)
        apply_breed_entries(get_default_breed_entries(), save=False)
        self.enterContext(patch.object(ai_interpreter, '_AI_RESPONSE_CACHE', OrderedDict()))
        self.enterContext(patch.object(ai_interpreter, '_AI_CACHE_PATH', None))
        self.enterContext(patch.object(ai_interpreter, '_AI_CACHE_CLEARED', False))
        self.enterContext(patch.object(project_io, '_MERGED_CACHE_READS', {}))


class TestBeeBookCalculations(SandboxTest):
    def test_kausche_reference_and_both_outlier_directions(self):
        wings = []
        for angle, outlier in ((151, False), (130, True), (169, True)):
            with self.subTest(angle=angle):
                wing = geometric_wing(angle)
                wings.append(wing)
                self.assertTrue(wing.analysis.is_valid)
                self.assertAlmostEqual(wing.analysis.kausche_angle, angle, places=7)
                self.assertEqual(is_kausche_outlier(wing.analysis.kausche_angle), outlier)
                self.assertEqual(bool(wing.analysis.kausche_warning), outlier)
        result = ColonyAnalysisService.analyze_wings(wings)
        self.assertEqual(result.kausche_outliers, [2, 3])

    def test_kausche_accepted_145_to_157_degree_boundary(self):
        self.assertEqual((KAUSCHE_MIN_DEG, KAUSCHE_MAX_DEG), (145.0, 157.0))
        angles = (144.9, 145.0, 151.0, 157.0, 157.1)
        self.assertEqual([is_kausche_outlier(a) for a in angles],
                         [True, False, False, False, True])

    def test_kausche_zero_angle_with_nonzero_segments_is_an_outlier(self):
        wing = geometric_wing()
        # Два ненулевых вектора одного направления дают ровно 0.0 градусов.
        wing.points[4:7] = [WingPoint(126, 72), WingPoint(153, 72), WingPoint(144, 72)]
        wing.analyze(image_height=200, round_coords=False, image_dpi=600.0)
        for start, end in ((4, 5), (5, 6)):
            self.assertGreater(math.hypot(wing.points[start].x - wing.points[end].x,
                                         wing.points[start].y - wing.points[end].y), 0.0)
        self.assertTrue(wing.analysis.is_valid)
        self.assertEqual(wing.analysis.kausche_angle, 0.0)
        self.assertTrue(wing.analysis.kausche_warning)
        result = ColonyAnalysisService.analyze_wings([geometric_wing(), wing])
        self.assertEqual(result.kausche_outliers, [2])

    def test_ruttner_unimodal_carnica_has_no_warning(self):
        result = analyze_ruttner_ci_distribution([2.67, 2.69, 2.71, 2.73] * 5, 'Carnica')
        self.assertEqual(result['n'], 20)
        self.assertEqual(sum(result['counts']), 20)
        self.assertFalse(result['is_bimodal'])
        self.assertFalse(result['carnica_border_warning'])

    def test_ruttner_mixed_sample_has_two_peaks(self):
        result = analyze_ruttner_ci_distribution([1.64, 1.65, 1.66] * 4 + [2.73, 2.74, 2.75] * 4)
        self.assertEqual(result['n'], 24)
        self.assertTrue(result['is_bimodal'])
        self.assertGreaterEqual(len(result['peaks']), 2)
        self.assertTrue(result['summary_ru'].strip())
        self.assertEqual(sum(result['counts']), 24)

    def test_ruttner_carnica_border_classes_are_25_percent(self):
        result = analyze_ruttner_ci_distribution(
            [2.7] * 14 + [2.0, 2.01, 2.05, 2.16, 2.17, 2.33], 'Carnica')
        self.assertEqual(result['border_16_17_pct'], 25.0)
        self.assertEqual(result['counts'][16:18], [3, 2])
        self.assertEqual(result['le_200_pct'], 5.0)
        self.assertTrue(result['carnica_border_warning'])
        for ci, expected in ((2.0, 0.0), (2.0001, 100.0), (2.33, 100.0), (2.3301, 0.0)):
            with self.subTest(ci=ci):
                distribution = analyze_ruttner_ci_distribution([ci], 'Carnica')
                self.assertEqual(distribution['border_16_17_pct'], expected)

    def test_ruttner_peak_class_numbers_match_graph_classes(self):
        result = analyze_ruttner_ci_distribution([1.65] * 12 + [2.74] * 12)
        self.assertTrue(result['is_bimodal'])
        # На графике класс 1 имеет верхнюю границу CI_CLASS_BOUNDS[0].
        self.assertEqual([peak['class_num'] for peak in result['peaks']], [13, 19])
        for peak in result['peaks']:
            self.assertEqual(peak['ci_bound'], KARTASHOV_CI_BOUNDS[peak['class_num']])
            self.assertEqual(peak['ci_bound'], CI_CLASS_BOUNDS[peak['class_num'] - 1])

    def test_anisotropic_image_dpi_is_rejected(self):
        path = self.home / 'anisotropic.png'
        Image.new('RGB', (300, 200), 'white').save(path, dpi=(600, 300))
        self.assertIsNone(read_image_dpi(path))

    def test_real_dpi_wing_millimetres_and_dark_comb_warning(self):
        high, low = self.home / '600.png', self.home / '72.png'
        Image.new('RGB', (300, 200), 'white').save(high, dpi=(600, 600))
        Image.new('RGB', (300, 200), 'white').save(low, dpi=(72, 72))
        # PNG хранит целое число пикселей на метр: 600 DPI читается как 599.9988.
        self.assertAlmostEqual(read_image_dpi(high), 600.0, delta=0.01)
        self.assertIsNone(read_image_dpi(low))
        wing = geometric_wing()
        self.assertTrue(wing.analysis.is_valid)
        expected_mm = math.hypot(243 - 48, 126 - 144) * 25.4 / 600
        self.assertAlmostEqual(wing.analysis.wing_span_mm, expected_mm, places=7)
        self.assertGreater(wing.analysis.wing_span_mm, 1.5)
        self.assertLess(wing.analysis.wing_span_mm, 12.0)
        dark = ColonyAnalysisService.analyze_wings([wing], comb_age='dark', image_dpi=600)
        light = ColonyAnalysisService.analyze_wings([wing], comb_age='light', image_dpi=600)
        self.assertTrue(dark.wing_size_warning)
        self.assertFalse(light.wing_size_warning)

    def test_biology_notes_cover_all_six_breeds(self):
        expected = {'Mellifera', 'Carnica', 'Caucasica', 'Ligustica', 'Carpatica', 'Macedonica'}
        self.assertEqual(set(BREED_BIOLOGY_NOTES), expected)
        for breed in expected:
            with self.subTest(breed=breed):
                for field in ('winter_temp', 'forage_pollination', 'management_tip'):
                    self.assertTrue(BREED_BIOLOGY_NOTES[breed][field].strip())


class TestBeeBookExports(SandboxTest):
    def families(self):
        return [{'name': name, 'data': indexed_wings([2.82, 2.86, 2.9] * 4),
                 'queen_number': str(i), 'comb_age': 'dark'}
                for i, name in enumerate(('Улей/28', 'Улей:28', 'Улей/28'), 1)]

    def test_pie_overlap_preserves_total_weight_and_renders_png(self):
        widget = GraphsWidget()
        self.addCleanup(widget.close)
        active = ['Carnica', 'Ligustica', 'Carpatica']
        found, _ = identify_breed(2.25, 1.0, 0.95)
        self.assertGreaterEqual(len(set(active) & set(found)), 2)
        observed = []
        original_pie = Axes.pie

        def capture(ax, values, *args, **kwargs):
            observed.append(list(values))
            return original_pie(ax, values, *args, **kwargs)

        # Меняем только набор активных пород; расчёт и рендер остаются настоящими.
        with patch('neurowings.ui.graphs_widget.get_active_primary_breeds', return_value=active), \
                patch.object(Axes, 'pie', capture):
            png = widget._render_poroda_pchel_pies(
                [2.25] * 8 + [8.0] * 2, [1.0] * 10, [0.95] * 10,
                None, dpi=72, apply_to_widget=False)
        self.assertTrue(png.startswith(b'\x89PNG\r\n\x1a\n'))
        with Image.open(io.BytesIO(png)) as image:
            image.load()
            self.assertGreater(image.width, 100)
        self.assertEqual(len(observed), 2)
        # Axes получает проценты; переводим их обратно в число крыльев.
        weights = [value * 10 / 100 for value in observed[0]]
        self.assertAlmostEqual(sum(weights), 10.0, places=7)
        hits = len(set(active) & set(found))
        self.assertEqual(len(weights), hits + 1)
        self.assertAlmostEqual(weights[-1], 2.0)
        for weight in weights[:-1]:
            self.assertAlmostEqual(weight, 8 / hits)
        self.assertAlmostEqual(sum(observed[1]), 100.0, places=2)

    def test_passport_two_pages_and_apiary_book_five_pages(self):
        families = self.families()[:2]
        pdf = generate_pdf_passport(families[0]['data'], self.home / 'passport.pdf',
                                   sample_name='Паспорт семьи', comb_age='dark')
        book = generate_apiary_pdf_book(families, self.home / 'book.pdf')
        for path, count in ((pdf, 2), (book, 5)):
            with self.subTest(path=path.name):
                self.assertTrue(path.read_bytes().startswith(b'%PDF-'))
                self.assertGreater(path.stat().st_size, 5000)
                self.assertEqual(pdf_pages(path), count)

    def test_apiary_book_small_sample_is_not_elite(self):
        from matplotlib.backends.backend_pdf import PdfPages
        captured = []
        original_savefig = PdfPages.savefig

        def capture(pdf, figure, *args, **kwargs):
            axes = figure.axes
            captured.append({
                'texts': [text.get_text() for ax in axes for text in ax.texts],
                'tables': [
                    {key: cell.get_text().get_text() for key, cell in table.get_celld().items()}
                    for ax in axes for table in ax.tables
                ],
            })
            return original_savefig(pdf, figure, *args, **kwargs)

        entries = []
        for count in (14, 15):
            wings = indexed_wings([2.7] * count)
            result = ColonyAnalysisService.analyze_wings(wings)
            self.assertGreaterEqual(result.total_score, 17)
            entries.append({'name': f'Семья {count}', 'data': wings})
        with patch.object(PdfPages, 'savefig', capture):
            path = generate_apiary_pdf_book(entries, self.home / 'sample_sizes.pdf')
        self.assertEqual(pdf_pages(path), 5)
        summary = captured[0]
        table = summary['tables'][0]
        self.assertEqual(table[(1, 0)], 'Семья 14')
        self.assertEqual(table[(1, 5)], 'Мало крыльев')
        # 15 крыльев достаточно для сравнения баллов, но не для племенного вывода.
        self.assertEqual(table[(2, 5)], 'Предварительно')
        summary_text = '\n'.join(summary['texts'])
        self.assertNotIn('Элита: 1', summary_text)
        self.assertIn('Предварительно: 1', summary_text)
        self.assertIn('Мало крыльев: 1', summary_text)

    def test_pdf_folder_sanitizes_collisions_without_overwriting(self):
        folder = self.home / 'pdf'
        folder.mkdir()
        original = folder / 'Улей_28.pdf'
        original.write_bytes(b'existing user PDF sentinel')
        before = original.read_bytes()
        paths = export_apiary_pdf_folder(self.families(), folder)
        self.assertEqual(len(paths), 3)
        self.assertEqual(len({p.name.casefold() for p in paths}), 3)
        self.assertEqual(original.read_bytes(), before)
        for path in paths:
            self.assertEqual(path.parent, folder)
            self.assertNotRegex(path.name, r'[<>:"/\\|?*]')
            self.assertEqual(pdf_pages(path), 2)
            self.assertGreater(path.stat().st_size, 5000)

    def test_excel_summary_has_13_columns_and_details_has_17(self):
        import openpyxl
        widget = BatchResultsWidget()
        self.addCleanup(widget.close)
        image = ImageData(self.home / 'Семья.png', width=300, height=200,
                          wings=[geometric_wing(), geometric_wing(130)],
                          queen_number='28', tergite_color='dark', comb_age='dark')
        widget.update_batch_results({str(image.path): image})
        path = widget.export_batch_to_excel(self.home / 'apiary.xlsx')
        workbook = openpyxl.load_workbook(path)
        self.addCleanup(workbook.close)
        self.assertEqual(workbook['Сводная таблица'].max_column, 13)
        details = workbook['Детали пасеки']
        self.assertEqual(details.max_column, 17)
        self.assertEqual([details.cell(1, col).value for col in range(14, 18)],
                         ['№ матки', 'Окрас брюшка', 'Возраст сота', 'Аномалий Кауше'])
        self.assertEqual([details.cell(2, col).value for col in range(14, 18)],
                         ['28', 'dark', format_comb_age_ru('dark'), 1])

    def test_excel_details_queen_number_preserves_formula_as_text(self):
        import openpyxl
        widget = BatchResultsWidget()
        self.addCleanup(widget.close)
        image = ImageData(self.home / '=1+1.png', width=300, height=200,
                          wings=[geometric_wing()], queen_number='=1+1',
                          tergite_color='=1+1')
        widget.update_batch_results({str(image.path): image})
        path = widget.export_batch_to_excel(self.home / 'safe_queen.xlsx')
        with path.open('rb') as stream:
            workbook = openpyxl.load_workbook(stream, data_only=False)
            self.addCleanup(workbook.close)
            details = workbook['Детали пасеки']
            for coordinate in ('N2', 'O2'):
                with self.subTest(cell=coordinate):
                    self.assertEqual(details[coordinate].value, '=1+1')
                    self.assertEqual(details[coordinate].data_type, 's')
            for name in ('Сводная таблица', 'Детали пасеки'):
                self.assertEqual(workbook[name]['A2'].value, '=1+1.png')
                self.assertEqual(workbook[name]['A2'].data_type, 's')

    def test_excel_all_text_columns_preserve_injection_prefixes(self):
        import openpyxl
        widget = BatchResultsWidget()
        self.addCleanup(widget.close)
        for payload in ('=1+1', '+1+1', '-1+1', '@SUM(A1)', '\t=1+1', '\r=1+1',
                        '  =1+1', '\tplain', '\rplain', 'Обычный текст'):
            with self.subTest(payload=repr(payload)):
                row = {'filename': payload, 'breed': payload, 'queen_number': payload,
                       'tergite_color': payload, 'total': 15, 'identified': 15,
                       'mean_dsa': -2.5}
                # Проверяем оба пути: отдельную семью и объединённую строку.
                with patch.object(widget, '_collect_export_rows', return_value=(row, [row])):
                    path = widget.export_batch_to_excel(self.home / 'safe_columns.xlsx')
                workbook = openpyxl.load_workbook(path, data_only=False)
                try:
                    for name in ('Сводная таблица', 'Детали пасеки'):
                        ws = workbook[name]
                        columns = (1, 9, 14, 15) if name == 'Детали пасеки' else (1, 9)
                        for row_index in (2, 3):
                            for col in columns:
                                cell = ws.cell(row_index, col)
                                self.assertIn(cell.value, (payload, payload.replace('\r', '\n')))
                                self.assertEqual(cell.data_type, 's')
                            self.assertEqual(ws.cell(row_index, 7).value, -2.5)
                            self.assertEqual(ws.cell(row_index, 7).data_type, 'n')
                            for cell in ws[row_index]:
                                if isinstance(cell.value, str):
                                    self.assertEqual(cell.data_type, 's')
                finally:
                    workbook.close()


class TestBeeBookCacheAndCli(SandboxTest):
    def test_ai_cache_survives_ram_reset_without_persisting_api_key(self):
        secret = 'sk-test-only-neurowings-v280-no-real-key'
        key = ai_interpreter._make_cache_key('colony', 'https://example.invalid',
                                             'test-model', '', {'sample': 'Семья 28'})
        ai_interpreter._cache_put(key, {'text': 'Проверочный ответ', 'model_used': 'test-model',
                                       'api_key': secret, 'provider_used': 'test'})
        path = self.home / '.neurowings_ai_cache.json'
        self.assertTrue(path.is_file())
        self.assertNotIn(secret, path.read_text(encoding='utf-8'))
        document = json.loads(path.read_text(encoding='utf-8'))
        self.assertEqual(len(document['items']), 1)
        ai_interpreter._AI_RESPONSE_CACHE.clear()
        self.assertFalse(ai_interpreter._AI_RESPONSE_CACHE)
        loaded = ai_interpreter._cache_get(key)
        self.assertTrue(loaded['from_cache'])
        self.assertEqual(loaded['text'], 'Проверочный ответ')
        self.assertEqual(loaded['model_used'], 'test-model')
        ai_interpreter.clear_ai_cache()
        self.assertFalse(path.exists())
        self.assertIsNone(ai_interpreter._cache_get(key))

    def test_cli_parses_extended_options_without_starting_models(self):
        class Parsed(Exception):
            pass
        captured = []
        real_parse = argparse.ArgumentParser.parse_args

        def capture(parser, args=None, namespace=None):
            captured.append(real_parse(parser, args, namespace))
            raise Parsed()

        with patch.object(argparse.ArgumentParser, 'parse_args', capture):
            with self.assertRaises(Parsed):
                batch_cli.main(['--recognize', str(self.home / 'scans'), '--output', str(self.home / 'out'),
                                '--pdf', '--xlsx', '--p4-style', 'kartashov_axes',
                                '--mating-mode', 'free_mated', '--score-mode', 'threshold_90'])
        opts = captured[0]
        self.assertTrue(opts.pdf)
        self.assertTrue(opts.xlsx)
        self.assertEqual(opts.p4_style, 'kartashov_axes')
        self.assertEqual(opts.mating_mode, 'free_mated')
        self.assertEqual(opts.score_mode, 'threshold_90')
        self.assertEqual(opts.recognize, self.home / 'scans')
        self.assertEqual(opts.output, self.home / 'out')

    def test_run_smoke_export_produces_readable_pdf_book_and_excel(self):
        import openpyxl
        output = self.home / 'smoke'
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = batch_cli.run_smoke_export(str(output))
        self.assertEqual(code, 0, stream.getvalue())
        result = json.loads(stream.getvalue().strip().splitlines()[-1])
        self.assertTrue(result['ok'])
        self.assertEqual(result['total_score'], 18)
        self.assertEqual(pdf_pages(output / 'smoke_passport.pdf'), 2)
        self.assertEqual(pdf_pages(output / 'smoke_apiary_passports.pdf'), 5)
        workbook = openpyxl.load_workbook(output / 'smoke_analysis.xlsx')
        self.addCleanup(workbook.close)
        self.assertEqual(workbook['Анализ']['B1'].value, 18)
        self.assertEqual(workbook['Анализ']['C1'].value, 18)


class TestBeeBookReleaseInvariants(SandboxTest):
    def test_license_and_removed_duplicate_score_calculator(self):
        self.assertIn('MIT License', (ROOT / 'LICENSE').read_text(encoding='utf-8'))
        self.assertFalse(hasattr(BatchResultsWidget, '_calc_score'))

    def test_version_280_is_synchronized(self):
        patterns = {
            'neurowings/core/constants.py': r'^APP_VERSION\s*=\s*[\"\']([^\"\']+)[\"\']',
            'run.py': r'RUN\s*\(v([^\)]+)\)',
            'installer/installer.nsi': r'^!define\s+PRODUCT_VERSION\s+"([^"]+)"',
            'installer/installer_simple.nsi': r'^!define\s+PRODUCT_VERSION\s+"([^"]+)"',
            'CHANGELOG.md': r'^##\s+\[(\d+\.\d+\.\d+)\]',
        }
        for filename, pattern in patterns.items():
            with self.subTest(filename=filename):
                source = (ROOT / filename).read_text(encoding='utf-8')
                match = re.search(pattern, source, re.MULTILINE)
                self.assertIsNotNone(match, f'В {filename} не найдена версия')
                self.assertEqual(match.group(1), APP_VERSION)

    def test_test_source_uses_only_short_hyphens(self):
        source = Path(__file__).read_text(encoding='utf-8')
        for forbidden in (chr(8211), chr(8212)):
            self.assertNotIn(forbidden, source)

class TestBeeBookMainWindow(SandboxTest):
    """Живые сигналы Qt, перезапуск и защита ручного файла TPSDig2."""

    def setUp(self):
        super().setUp()
        from neurowings.ui.main_window import MainWindow
        from PyQt5.QtWidgets import QFileDialog, QMessageBox
        self.MainWindow = MainWindow
        self.qt_errors = []
        self.enterContext(patch('sys.excepthook', side_effect=lambda *exc: self.qt_errors.append(exc)))
        self.addCleanup(self.assertEqual, self.qt_errors, [], 'Ошибка в обработчике сигнала Qt')
        self.enterContext(patch.object(MainWindow, '_load_models'))
        self.enterContext(patch.object(MainWindow, '_load_gpt_config'))
        self.enterContext(patch.object(MainWindow, '_auto_check_for_updates'))
        self.enterContext(patch.object(QMessageBox, 'show', side_effect=AssertionError('Диалог show запрещён')))
        self.enterContext(patch.object(QMessageBox, 'exec_', return_value=QMessageBox.Cancel))
        for method in ('information', 'warning', 'critical'):
            self.enterContext(patch.object(QMessageBox, method, return_value=QMessageBox.Ok))
        self.enterContext(patch.object(QMessageBox, 'question', return_value=QMessageBox.Discard))
        self.enterContext(patch.object(QFileDialog, 'getSaveFileName', return_value=('', '')))
        self.enterContext(patch.object(QFileDialog, 'getExistingDirectory', return_value=''))

    def new_window(self):
        window = self.MainWindow()
        self.addCleanup(window.close)
        return window

    def manual_sample(self):
        import shutil
        path = self.home / 'sample_tpsdig2.jpg'
        Image.new('RGB', (3200, 4000), 'white').save(path)
        tps = path.with_suffix('.tps')
        shutil.copyfile(ROOT / 'tests/fixtures/tpsdig2_manual_sample.tps', tps)
        return path, tps

    @staticmethod
    def measured_wing(angle, ci):
        from neurowings.core.data_models import Wing, WingPoint
        points = [(48, 144), (243, 126), (129, 123), (72, 126),
                  (126, 87), (153, 72), (168, 75), (120, 33)]
        direction = math.atan2(15, -27) - math.radians(angle)
        radius = math.hypot(27, 15) / ci
        points[6] = (153 + radius * math.cos(direction), 72 + radius * math.sin(direction))
        return Wing(points=[WingPoint(x, y, is_manual=True) for x, y in points],
                    point_sources=['manual'] * 8)

    def test_kausche_click_recalculates_undo_redo_without_touching_external_tps(self):
        window = self.new_window()
        image, tps = self.manual_sample()
        digest = hashlib.sha256(tps.read_bytes()).hexdigest()
        window._load_file_paths([image])
        self.assertTrue(window.current_image.is_external_tps)
        self.assertEqual(len(window.current_image.wings), 2)
        self.assertEqual(hashlib.sha256(tps.read_bytes()).hexdigest(), digest)
        # Контролируемые аномалии подставляются только в RAM поверх копии эталона.
        window.current_image.wings = [self.measured_wing(a, ci) for a, ci in
                                      ((151, 2.7), (130, 1.1), (169, 5.5))]
        window._update_display()
        window._update_analysis_widget()
        before = window.analysis_widget.last_result
        self.assertEqual(before.kausche_outliers, [2, 3])
        self.assertEqual(before.total, 3)
        window.analysis_widget.btn_disable_kausche.click()
        self.app.processEvents()
        after = window.analysis_widget.last_result
        self.assertEqual([w.is_enabled for w in window.current_image.wings], [True, False, False])
        self.assertEqual(after.total, 1)
        self.assertEqual(after.disabled_wings_count, 2)
        self.assertEqual(after.kausche_outliers, [])
        self.assertNotEqual(after.total_score, before.total_score)
        from neurowings.core.colony_analysis import ColonyAnalysisService
        expected = ColonyAnalysisService.analyze_wings(window.current_image.wings)
        self.assertEqual(after.total_score, expected.total_score)
        self.assertEqual(hashlib.sha256(tps.read_bytes()).hexdigest(), digest)
        window._undo_edit()
        self.assertEqual([w.is_enabled for w in window.current_image.wings], [True, True, True])
        self.assertEqual(window.analysis_widget.last_result.total_score, before.total_score)
        self.assertEqual(window.analysis_widget.last_result.kausche_outliers, [2, 3])
        self.assertEqual(hashlib.sha256(tps.read_bytes()).hexdigest(), digest)
        window._redo_edit()
        self.assertEqual([w.is_enabled for w in window.current_image.wings], [True, False, False])
        self.assertEqual(window.analysis_widget.last_result.total_score, after.total_score)
        self.assertEqual(window.analysis_widget.last_result.total, 1)
        self.assertEqual(hashlib.sha256(tps.read_bytes()).hexdigest(), digest)
        self.assertTrue(window.close())
        self.assertEqual(hashlib.sha256(tps.read_bytes()).hexdigest(), digest)

    def test_merged_metadata_and_comb_age_survive_cold_window_restart(self):
        from neurowings.core.project_io import load_merged_meta_cache, make_merged_paths_key
        from neurowings.core.constants import TERGITE_COLOR_OPTIONS
        import shutil
        first, tps = self.manual_sample()
        second = first.with_name('sample_second.jpg')
        shutil.copyfile(first, second)
        shutil.copyfile(tps, second.with_suffix('.tps'))
        paths = [first, second]
        original = {p.with_suffix('.tps'): hashlib.sha256(p.with_suffix('.tps').read_bytes()).hexdigest()
                    for p in paths}
        window = self.new_window()
        from PyQt5.QtWidgets import QFileDialog
        with patch.object(QFileDialog, 'getExistingDirectory', return_value=str(first.parent)):
            window._open_folder()
        window.chk_single_wing.click()
        self.assertTrue(window.single_wing_mode)
        widget = window.analysis_widget
        widget.queen_number_edit.setText('Матка-28')
        color = next(code for code, _label in TERGITE_COLOR_OPTIONS if code)
        widget.tergite_color_combo.setCurrentIndex(widget.tergite_color_combo.findData(color))
        widget.apiary_edit.setText('Пасека у леса')
        widget.notes_edit.setText('Объединены два скана')
        widget.notes_edit.editingFinished.emit()
        widget.comb_age_combo.setCurrentIndex(widget.comb_age_combo.findData('dark'))
        self.app.processEvents()
        expected = {'queen_number': 'Матка-28', 'tergite_color': color,
                    'apiary': 'Пасека у леса', 'notes': 'Объединены два скана', 'comb_age': 'dark'}
        key = make_merged_paths_key(paths)
        self.assertEqual(load_merged_meta_cache(key), expected)
        self.assertEqual(widget.get_comb_age(), 'dark')
        self.assertTrue(widget.last_result.wing_size_warning)
        self.assertTrue(window.close())
        # Новый экземпляр не получает поля старого объекта; данные читаются с диска.
        reopened = self.new_window()
        self.assertEqual(reopened.current_folder, first.parent)
        reopened._load_file_paths(paths)
        reopened.chk_single_wing.click()
        self.app.processEvents()
        self.assertEqual(load_merged_meta_cache(key), expected)
        self.assertEqual(reopened._get_merged_family_meta(), expected)
        self.assertEqual(reopened.analysis_widget.get_comb_age(), 'dark')
        self.assertEqual(reopened.analysis_widget.queen_number_edit.text(), expected['queen_number'])
        self.assertEqual(reopened.analysis_widget.tergite_color_combo.currentData(), color)
        self.assertEqual(reopened.analysis_widget.apiary_edit.text(), expected['apiary'])
        self.assertEqual(reopened.analysis_widget.notes_edit.text(), expected['notes'])
        self.assertEqual(reopened.analysis_widget.last_result.comb_age, 'dark')
        for source, digest in original.items():
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), digest)

    def test_main_window_fits_1366_screen(self):
        window = self.new_window()
        window.ensurePolished()
        self.assertLessEqual(window.minimumSizeHint().width(), 1280)


if __name__ == '__main__':
    unittest.main()
