"""Регрессии по отзыву А. Б. Карташёва для NeuroWings 2.8.1."""

import base64
import html
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
_IMPORT_HOME = tempfile.TemporaryDirectory(prefix='neurowings-v281-import-')
with patch.object(Path, 'home', return_value=Path(_IMPORT_HOME.name)), patch.dict(os.environ, {
    'HOME': _IMPORT_HOME.name, 'USERPROFILE': _IMPORT_HOME.name,
    'APPDATA': _IMPORT_HOME.name, 'LOCALAPPDATA': _IMPORT_HOME.name,
    'XDG_CONFIG_HOME': _IMPORT_HOME.name, 'XDG_CACHE_HOME': _IMPORT_HOME.name,
    'MPLCONFIGDIR': _IMPORT_HOME.name, 'YOLO_CONFIG_DIR': _IMPORT_HOME.name,
    'QT_QPA_PLATFORM': 'offscreen', 'PYTHONUTF8': '1',
    'YOLO_OFFLINE': 'true', 'YOLO_AUTOINSTALL': 'false',
    'NEUROWINGS_DISABLE_AUTO_AI': '1',
}):
    # На Windows PyTorch загружается до Qt, как в самом приложении.
    import torch  # noqa: F401
    from neurowings.core import ai_interpreter, pdf_passport, update_manager
    from neurowings.core.breed_standards import (
        apply_breed_entries, get_all_breed_entries, get_default_breed_entries,
    )
    from neurowings.core.calculations import analyze_ruttner_ci_distribution, identify_breed
    from neurowings.core.colony_analysis import ColonyAnalysisService
    from neurowings.core.constants import APP_VERSION
    from neurowings.core.data_models import ImageData, Wing, WingAnalysis
    from neurowings.ui import interpretation_widget
    from neurowings.ui.batch_widget import BatchResultsWidget
    from PyQt5.QtWidgets import QApplication, QMessageBox


def mellifera_wings(count=23):
    """Два отрицательных угла около нуля, остальные ниже -0.5 градуса."""
    angles = [-0.17, -0.044] + [-2.0 - (i % 5) * 0.2 for i in range(count - 2)]
    wings = []
    for angle in angles:
        breeds, valid = identify_breed(1.73, angle, 0.85)
        wings.append(Wing(analysis=WingAnalysis(
            is_valid=True, CI=1.73, DsA=angle, HI=0.85,
            breeds=breeds, index_valid=valid, is_identified=bool(breeds),
            kausche_angle=151.0,
        )))
    return wings


def plain_text(markup):
    return ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', markup)).split())


class IsolatedFeedbackTest(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory(prefix='neurowings-v281-')
        self.addCleanup(sandbox.cleanup)
        self.home = Path(sandbox.name)
        self.enterContext(patch.object(Path, 'home', return_value=self.home))
        self.enterContext(patch.dict(os.environ, {
            'HOME': str(self.home), 'USERPROFILE': str(self.home),
            'APPDATA': str(self.home), 'LOCALAPPDATA': str(self.home),
            'XDG_CONFIG_HOME': str(self.home), 'XDG_CACHE_HOME': str(self.home),
            'MPLCONFIGDIR': str(self.home), 'YOLO_CONFIG_DIR': str(self.home),
            'QT_QPA_PLATFORM': 'offscreen', 'NEUROWINGS_DISABLE_AUTO_AI': '1',
            'YOLO_OFFLINE': 'true', 'YOLO_AUTOINSTALL': 'false',
            'NEUROWINGS_OPEN_FOLDER': '',
        }))
        previous = get_all_breed_entries()
        self.addCleanup(apply_breed_entries, previous, save=False)
        apply_breed_entries(get_default_breed_entries(), save=False)

    def colony(self, count=23):
        wings = mellifera_wings(count)
        result = ColonyAnalysisService.analyze_wings(wings, target_breed='Mellifera')
        self.assertEqual(result.valid_count, count)
        self.assertEqual(result.total, count)
        self.assertEqual(result.eval_breed, 'Mellifera')
        return result, wings


class TestVersionedExeUpdate(IsolatedFeedbackTest):
    def assert_script_path(self, script, name, expected):
        assignments = re.findall(rf'^\${name} = (.+)$', script, re.MULTILINE)
        self.assertEqual(len(assignments), 1)
        expression = assignments[0]
        encoded = re.fullmatch(
            r"\[System.Text.Encoding\]::UTF8.GetString\("
            r"\[System.Convert\]::FromBase64String\('([A-Za-z0-9+/=]*)'\)\)",
            expression,
        )
        if encoded:
            actual = base64.b64decode(encoded.group(1), validate=True).decode('utf-8')
        else:
            # Допускаем и безопасную строку PowerShell с удвоением кавычек.
            self.assertRegex(expression, r"^'(?:[^'\u2018\u2019]|''|\u2018\u2018|\u2019\u2019)*'$", name)
            actual = expression[1:-1].replace("''", "'").replace('\u2018\u2018', '\u2018').replace('\u2019\u2019', '\u2019')
        self.assertEqual(actual, str(expected))

    def test_update_paths_escape_straight_and_typographic_apostrophes(self):
        for surname in ("O'Connor", 'O\u2019Connor', "O'Connor\u2019s"):
            with self.subTest(surname=surname):
                folder = self.home / surname
                paths = {
                    'source': folder / 'downloads' / 'NeuroWings-2.8.1.exe',
                    'target': folder / 'NeuroWings-2.8.1.exe',
                    'oldExe': folder / 'NeuroWings-2.7.2.exe',
                }
                with patch.object(update_manager.tempfile, 'gettempdir', return_value=str(self.home)):
                    script_path = update_manager.create_windows_update_script(
                        paths['source'], paths['target'], 11111,
                        old_exe_to_remove=paths['oldExe'],
                    )
                script = script_path.read_text(encoding='utf-8-sig')
                for name, path in paths.items():
                    self.assert_script_path(script, name, path)

    def test_launch_update_script_uses_file_for_tilde_and_encoded_for_smart_apostrophe(self):
        from unittest.mock import patch

        paths = (
            (r'C:\Users\RUNNER~1\dir with spaces\apply update.ps1', '-File "', True),
            (r'C:\Users\Тест\dir with spaces\apply update.ps1', '-EncodedCommand ', False),
            (r'C:\Users\O’Connor\apply update.ps1', '-EncodedCommand ', False),
        )
        for raw_path, expected, is_file in paths:
            with self.subTest(path=raw_path):
                with patch.object(update_manager, '_is_directory_writable', return_value=False), \
                     patch.object(update_manager.subprocess, 'run') as mock_run:
                    update_manager.launch_windows_update_script(Path(raw_path), Path('C:/target/app.exe'))
                command = ' '.join(str(part) for part in mock_run.call_args.args[0])
                self.assertIn(expected, command)
                if is_file:
                    self.assertIn(raw_path, command)
                    self.assertNotIn('-EncodedCommand', command)
                else:
                    self.assertNotIn('-File "', command)

    def test_failed_launch_restores_target_from_backup(self):
        with patch.object(update_manager.tempfile, 'gettempdir', return_value=str(self.home)):
            script_path = update_manager.create_windows_update_script(
                self.home / 'download.exe', self.home / 'NeuroWings.exe', 11111,
            )
        script = script_path.read_text(encoding='utf-8-sig')
        guard = re.search(r'if\s*\(\$started\)\s*\{', script)
        self.assertIsNotNone(guard)
        depth, end = 1, guard.end()
        while depth and end < len(script):
            depth += (script[end] == '{') - (script[end] == '}')
            end += 1
        self.assertEqual(depth, 0)
        failure = script[end:]
        if re.search(r'^Restore-PreviousExe\s*$', failure, re.MULTILINE):
            restore = re.search(r'function\s+Restore-PreviousExe\s*\{', script)
            self.assertIsNotNone(restore)
            depth, restore_end = 1, restore.end()
            while depth and restore_end < len(script):
                depth += (script[restore_end] == '{') - (script[restore_end] == '}')
                restore_end += 1
            self.assertEqual(depth, 0)
            rollback = script[restore.end():restore_end - 1]
        else:
            rollback = failure
        self.assertRegex(rollback, r'if\s*\(\$backedUp\b')
        restored = re.search(
            r'(?:Copy|Move)-Item\s+-LiteralPath\s+\$backup\s+-Destination\s+\$(target|backupOrigin)\b',
            rollback,
        )
        self.assertIsNotNone(restored)
        if restored.group(1) == 'backupOrigin':
            self.assertRegex(script, r'\$backupOrigin\s*=\s*if\s*\(\$targetExisted\)\s*\{\s*\$target\s*\}')
        self.assertRegex(script, r'Copy-Item\s+-LiteralPath\s+\$(?:target|backupOrigin)\s+-Destination\s+\$backup\b')
        self.assertNotRegex(failure, r'Remove-Item\s+-LiteralPath\s+\$(?:oldExe|source)\b')

    def test_versioned_and_unversioned_exe_paths(self):
        cases = (
            ('C:/Apps/NeuroWings-2.7.2.exe', 'C:/Apps/NeuroWings-2.8.1.exe'),
            ('C:/Apps/NeuroWings.exe', 'C:/Apps/NeuroWings.exe'),
        )
        for current, expected in cases:
            with self.subTest(current=current):
                self.assertEqual(
                    update_manager.resolve_updated_exe_path(Path(current), '2.8.1'),
                    Path(expected),
                )

    def test_script_waits_for_old_parent_and_removes_old_exe_only_after_start(self):
        source = self.home / 'downloads' / 'NeuroWings-2.8.1.exe'
        target = self.home / 'Apps' / 'NeuroWings-2.8.1.exe'
        old = target.with_name('NeuroWings-2.7.2.exe')
        # Генератор пишет в системный temp, поэтому изолируем и его.
        with patch.object(update_manager.tempfile, 'gettempdir', return_value=str(self.home)):
            script_path = update_manager.create_windows_update_script(
                source, target, 11111, parent_pid_to_wait=22222, old_exe_to_remove=old,
            )
        self.assertTrue(script_path.is_relative_to(self.home))
        script = script_path.read_text(encoding='utf-8-sig')
        for name, path in (('source', source), ('target', target), ('oldExe', old)):
            self.assert_script_path(script, name, path)
        self.assertIn('$pidToWait = 11111', script)
        self.assertIn('$parentPidToWait = 22222', script)
        self.assertIn('$removeOldExe = $true', script)
        self.assertRegex(script, r'\$expectedParentExe\s*=\s*if\s*\(\$oldExe\)\s*'
                                 r'\{\s*\$oldExe\s*\}\s*else\s*\{\s*\$target\s*\}')
        self.assertIn('[System.IO.Path]::GetFullPath($expectedParentExe)', script)
        self.assertIn('$normParent -eq $normExpectedParent', script)
        launch = script.index('Start-Process -FilePath $target ')
        confirmed = script.index('$started = $true', launch)
        guard = re.search(r'if\s*\(\$started\)\s*\{', script)
        self.assertIsNotNone(guard)
        self.assertLess(confirmed, guard.start())
        # Проверяем вложенность удаления, а не только порядок строк.
        depth, end = 1, guard.end()
        while depth and end < len(script):
            depth += (script[end] == '{') - (script[end] == '}')
            end += 1
        self.assertEqual(depth, 0)
        success = script[guard.end():end - 1]
        self.assertIn('if ($removeOldExe)', success)
        self.assertIn('foreach ($obsoleteExe in @($source, $oldExe))', success)
        removals = list(re.finditer(
            r'Remove-Item\s+-LiteralPath\s+\$(?:obsoleteExe|oldExe)\b', script,
        ))
        self.assertTrue(removals, 'Скрипт должен удалять старый EXE после запуска нового')
        for removal in removals:
            self.assertGreater(removal.start(), guard.end())
            self.assertLess(removal.end(), end)

    def test_three_argument_update_script_call_remains_supported(self):
        with patch.object(update_manager.tempfile, 'gettempdir', return_value=str(self.home)):
            script_path = update_manager.create_windows_update_script(
                self.home / 'download.exe', self.home / 'NeuroWings.exe', 99999,
            )
        self.assertTrue(script_path.is_relative_to(self.home))
        script = script_path.read_text(encoding='utf-8-sig')
        self.assertIn('$pidToWait = 99999', script)
        self.assertIn('$parentPidToWait = 0', script)
        self.assert_script_path(script, 'oldExe', '')
        self.assertIn('$removeOldExe = $false', script)


class TestGlobalInterpretationFamilies(IsolatedFeedbackTest):
    _app = None

    def setUp(self):
        super().setUp()
        self.enterContext(patch.object(
            QMessageBox, 'show', side_effect=AssertionError('Показ QMessageBox запрещён'),
        ))
        TestGlobalInterpretationFamilies._app = QApplication.instance() or QApplication([])
        self.app = TestGlobalInterpretationFamilies._app
        self.widget = interpretation_widget.GlobalInterpretationWidget()
        self.addCleanup(self.widget.close)
        # ИИ включён, но запуск и сеть перехвачены: проверяется именно число семей.
        self.widget.llm_client = object()
        self.widget.llm_enabled = True
        self.widget.auto_ai_enabled = True
        self.schedule = self.enterContext(patch.object(self.widget, '_schedule_auto_ai'))
        self.request = self.enterContext(patch.object(interpretation_widget, 'request_ai_interpretation'))
        self.start = self.enterContext(patch.object(interpretation_widget, 'start_interpretation'))
        self.manual = self.enterContext(patch.object(self.widget, 'request_llm'))
        self.enterContext(patch.object(interpretation_widget, '_is_auto_ai_blocked', return_value=False))

    def family(self, name):
        # AEK сохраняет готовые промеры, расчёт семьи и рендер виджета настоящие.
        return ImageData(path=self.home / name, wings=mellifera_wings(), source_format='aek')

    def assert_single_family(self, family):
        expected = ColonyAnalysisService.analyze_wings(family.wings, target_breed='Mellifera')
        self.assertIsNone(self.widget._last_payload)
        self.assertFalse(self.widget.btn_ai_refresh.isEnabled())
        self.assertFalse(self.widget._auto_ai_timer.isActive())
        text = self.widget.text_edit.toPlainText()
        self.assertIn(f'{expected.total_score}/18', text)
        self.assertIn(expected.verdict_title, text)
        self.assertIn('сравнивает', text.lower())
        self.assertRegex(text, r'(?:от\s+2\s+и\s+более|2\+|2\s+и\s+более)')
        self.assertIn('сем', text.lower())
        self.widget.btn_ai_refresh.click()
        self.app.processEvents()
        self.schedule.assert_not_called()
        self.request.assert_not_called()
        self.start.assert_not_called()
        self.manual.assert_not_called()

    def test_one_family_has_score_and_verdict_without_second_ai(self):
        family = self.family('Семья 1.aek')
        self.widget.update_global({str(family.path): family}, target_breed='Mellifera')
        self.assert_single_family(family)

    def test_switch_one_two_one_families_reenables_and_clears_ai(self):
        first, second = self.family('Семья 1.aek'), self.family('Семья 2.aek')
        one = {str(first.path): first}
        self.widget.update_global(one, target_breed='Mellifera')
        self.assert_single_family(first)
        self.widget.update_global({**one, str(second.path): second}, target_breed='Mellifera')
        self.assertIsNotNone(self.widget._last_payload)
        self.assertEqual(self.widget._last_payload['colonies_count'], 2)
        self.assertTrue(self.widget.btn_ai_refresh.isEnabled())
        self.schedule.assert_called_once_with()
        self.widget.btn_ai_refresh.click()
        self.manual.assert_called_once_with(force_refresh=True)
        self.request.assert_not_called()
        self.start.assert_not_called()
        self.schedule.reset_mock()
        self.manual.reset_mock()
        self.widget.update_global(one, target_breed='Mellifera')
        self.assert_single_family(first)

    def test_two_mellifera_families_do_not_have_false_ci_splitting(self):
        families = [self.family(f'Семья {i}.aek') for i in (1, 2)]
        for family in families:
            for wing, ci in zip(family.wings, [1.40] * 7 + [1.73] * 16):
                wing.analysis.CI = ci
                wing.analysis.breeds, wing.analysis.index_valid = identify_breed(
                    ci, wing.analysis.DsA, wing.analysis.HI,
                )
        self.widget.update_global({str(f.path): f for f in families}, target_breed='Mellifera')
        self.assertNotIn('CI:', self.widget.text_edit.toPlainText())
        self.assertNotIn('CI:', str(self.widget._last_payload['shape_issues']))

    def test_global_ci_uses_bimodality_summary_and_fallback(self):
        families = [self.family(f'Семья {i}.aek') for i in (1, 2)]
        result, _ = self.colony()
        for summary in ('Межпородные пики CI', ''):
            with self.subTest(summary=summary):
                result.bimodality = {'is_bimodal': True, 'summary_ru': summary}
                with patch.object(interpretation_widget, 'analyze_colony', return_value=result):
                    self.widget.update_global({str(f.path): f for f in families})
                expected = 'CI: ' + (summary or 'два пика распределения CI')
                self.assertIn(expected, self.widget.text_edit.toPlainText())
                self.assertIn(expected, str(self.widget._last_payload['shape_issues']))

    def test_batch_incomplete_tooltip_recommends_24_to_30(self):
        family = self.family('Малая проба.aek')
        family.wings = mellifera_wings(14)
        batch = BatchResultsWidget()
        self.addCleanup(batch.close)
        batch.update_batch_results({str(family.path): family}, target_breed='Mellifera')
        tooltips = [batch.batch_table.item(row, 8).toolTip()
                    for row in range(batch.batch_table.rowCount())]
        self.assertTrue(any('Соберите 24-30 крыльев' in tip for tip in tooltips))

    def test_sample_warning_boundaries_preserve_15_wing_ranking(self):
        for count in (14, 15, 17, 23, 24, 30):
            with self.subTest(count=count):
                first = self.family('Проверяемая семья.aek')
                first.wings = mellifera_wings(count)
                second = self.family('Семья для сравнения.aek')
                second.wings = mellifera_wings(30)
                self.widget.update_global(
                    {str(f.path): f for f in (first, second)}, target_breed='Mellifera',
                )
                text = self.widget.text_edit.toPlainText()
                if count < 24:
                    self.assertIn('24-30 крыльев (минимум 24 по Н. И. Кривцову)', text)
                self.assertEqual('предварительн' in text.lower(), 15 <= count < 24)
                top_names = [item['name'] for item in self.widget._last_payload['top_best']]
                self.assertEqual(first.path.name in top_names, count >= 15)


class TestKartashovMorphometry(IsolatedFeedbackTest):
    def test_three_peaks_keep_interbreed_peak(self):
        result = analyze_ruttner_ci_distribution([1.40] * 11 + [1.73] * 10 + [2.75] * 6, 'Mellifera')
        self.assertEqual(result['n'], 27)
        self.assertTrue(result['is_bimodal'])
        self.assertTrue(any(peak['ci_bound'] >= 2.75 for peak in result['peaks']))

    def missing_dsa_colony(self):
        wings = mellifera_wings(24)
        wings[-1].analysis.DsA = float('nan')
        result = ColonyAnalysisService.analyze_wings(wings, target_breed='Mellifera')
        self.assertEqual(result.valid_count, 24)
        self.assertEqual(result.ruttner['total'], 23)
        self.assertEqual(result.ruttner['zero'], 2)
        self.assertAlmostEqual(result.ruttner['pct_zero'], 100 * 2 / 23)
        return result, wings

    def test_ruttner_payload_total_excludes_wing_without_dsa(self):
        result, wings = self.missing_dsa_colony()
        payload = ai_interpreter.build_colony_ai_payload(result, wings)
        self.assertEqual(payload['ruttner']['total'], 23)
        self.assertAlmostEqual(payload['ruttner']['pct_zero'], round(100 * 2 / 23, 1))

    def test_pdf_denominator_excludes_wing_without_dsa(self):
        result, _ = self.missing_dsa_colony()
        figure = pdf_passport._build_plain_language_page(
            res=result, title_str='Проверка DsA', date_str='11.12.2026',
            queen_clean='', tergite_clean='', family_details=(),
            eff_p4_style='balanced', bg_hex='#ffffff', border_hex='#cccccc',
        )
        self.addCleanup(figure.clear)
        text = ' '.join(' '.join(item.get_text().split())
                        for axis in figure.axes for item in axis.texts)
        self.assertRegex(text, r'в зоне ±0\.5° 2 из 23 \(8\.7%\)')
        self.assertNotIn('в зоне ±0.5° 2 из 24', text)

    def test_mellifera_classes_10_and_13_are_not_interbreed_bimodality(self):
        result = analyze_ruttner_ci_distribution([1.40] * 7 + [1.73] * 16, eval_breed='Mellifera')
        self.assertEqual(result['n'], 23)
        self.assertEqual((result['counts'][10], result['counts'][13]), (7, 16))
        self.assertFalse(result['is_bimodal'])
        self.assertEqual(result['peaks'], [])

    def test_real_mellifera_carnica_mix_remains_bimodal(self):
        result = analyze_ruttner_ci_distribution(
            [1.64, 1.65, 1.66] * 4 + [2.73, 2.74, 2.75] * 4, eval_breed='Mellifera',
        )
        self.assertEqual(result['n'], 24)
        self.assertTrue(result['is_bimodal'])
        self.assertEqual(len(result['peaks']), 2)

    def test_payload_separates_negative_angles_from_ruttner_zero_band(self):
        result, wings = self.colony()
        payload = ai_interpreter.build_colony_ai_payload(result, wings, sample_name='Среднерусская')
        self.assertEqual(payload['dsa_strict_pos_count'], 0)
        self.assertEqual(payload['dsa_strict_zero_count'], 0)
        self.assertEqual(payload['dsa_strict_neg_count'], 23)
        self.assertEqual(payload['ruttner']['zero'], 2)
        self.assertEqual(payload['ruttner']['minus'], 21)
        self.assertIn('-0.5°..+0.5°', payload['ruttner']['zero_band'])

    def test_offline_explanation_does_not_call_small_negative_angles_zero_or_admixture(self):
        result, wings = self.colony()
        text = plain_text(ai_interpreter.build_offline_human_explanation(result, wings))
        self.assertNotIn('нулевых значений', text.lower())
        self.assertNotIn('намекают на примесь', text.lower())
        self.assertIn('-0.5..+0.5°', text)
        self.assertRegex(text, r'околонулевой зоне\s*\(-0\.5\.\.\+0\.5°\):\s*2 из 23')

    def test_23_wings_require_seven_more_to_reach_30(self):
        result, wings = self.colony(23)
        text = plain_text(ai_interpreter.build_offline_human_explanation(result, wings)).lower()
        self.assertRegex(text, r'добрать\s+(?:ещё\s+)?7 крыльев')
        self.assertRegex(text, r'(?:стало|до)\s+30 крыльев')

    def test_25_wings_are_sufficient_above_krivtsov_minimum(self):
        result, wings = self.colony(25)
        text = plain_text(ai_interpreter.build_offline_human_explanation(result, wings)).lower()
        self.assertIn('25 крыльев', text)
        self.assertIn('проба уже статистически достаточна', text)
        self.assertRegex(text, r'минимум\s+24\s+по\s+н\.\s*и\.\s*кривцову')
        self.assertNotIn('результат предварительный', text)


class TestFeedbackSourceConsistency(IsolatedFeedbackTest):
    def test_sample_guidance_has_no_old_ranges(self):
        for filename in (
            'neurowings/core/ai_interpreter.py', 'neurowings/core/pdf_passport.py',
            'neurowings/ui/wing_guide_widget.py', 'docs/ПАМЯТКА_ПЧЕЛОВОДА.md',
            'neurowings/ui/batch_widget.py',
            'installer/USER_GUIDE.md', 'tests/test_v281_kartashov_feedback.py',
        ):
            with self.subTest(filename=filename):
                source = (ROOT / filename).read_text(encoding='utf-8')
                self.assertNotIn('30' + '-50', source)
                self.assertNotIn('-20' + ' крыльев', source)

    def test_batch_and_guide_recommend_24_to_30_wings(self):
        source = (ROOT / 'neurowings/ui/batch_widget.py').read_text(encoding='utf-8')
        self.assertIn('Соберите 24-30 крыльев', source)
        guide = (ROOT / 'installer/USER_GUIDE.md').read_text(encoding='utf-8')
        self.assertIn('24-30 передних крыльев', guide)

    def test_release_287_is_current_in_all_five_files(self):
        self.assertEqual(APP_VERSION, '2.8.7')
        patterns = {
            'neurowings/core/constants.py': r'^APP_VERSION\s*=\s*[\"\']([^\"\']+)[\"\']',
            'run.py': r'RUN\s*\(v([^\)]+)\)',
            'installer/installer.nsi': r'^!define\s+PRODUCT_VERSION\s+"([^"]+)"',
            'installer/installer_simple.nsi': r'^!define\s+PRODUCT_VERSION\s+"([^"]+)"',
            'CHANGELOG.md': r'^##\s+\[(\d+\.\d+\.\d+)\]',
        }
        for filename, pattern in patterns.items():
            with self.subTest(filename=filename):
                match = re.search(pattern, (ROOT / filename).read_text(encoding='utf-8'), re.MULTILINE)
                self.assertIsNotNone(match)
                self.assertEqual(match.group(1), APP_VERSION)

    def test_changed_sources_contain_only_short_hyphens(self):
        for filename in (
            'neurowings/ui/interpretation_widget.py', 'neurowings/ui/batch_widget.py',
            'installer/USER_GUIDE.md', 'tests/test_v281_kartashov_feedback.py',
        ):
            source = (ROOT / filename).read_text(encoding='utf-8')
            for codepoint in (0x2013, 0x2014):
                with self.subTest(filename=filename, codepoint=codepoint):
                    self.assertEqual(source.count(chr(codepoint)), 0)


if __name__ == '__main__':
    unittest.main()
