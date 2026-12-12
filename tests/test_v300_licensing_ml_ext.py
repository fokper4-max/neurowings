"""Проверки тарифов и безопасных точек расширения v3.0."""
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from neurowings.core import licensing as lic
from neurowings.core import models

ROOT = Path(__file__).resolve().parents[1]
BASE_HASHES = {
    'stage2_portable.pth': '52b1b6fcd9aa11bfd10ad2d76d9c164f13976bdc0a6e083fc35012f545a409d8',
    'stage2_best.pth': 'ff33f68df300b6ea2138c4679019a3d40560a927ec079c9cabcca318570795f3',
    'yolo_detect_best.pt': 'd73499bcdbae85a2c7b39e50c3990340c78c7ed42040c76f0aa03a4306090359',
    'subpixel_best.pth': '995969d3bba55ff0c19382a46cffddb6e8f3e66ed0ed22db5d8a2874d74d598b',
    'yolo_pose_best.pt': '640c68ca3204b3ab46e2b89947ae39757e49180af17869741ee2735b34733b82',
}
# Только тестовый секрет, создаётся заново и не имеет отношения к боевым ключам.
TEST_SECRET = os.urandom(32)


def payload(tier='pro', expires=None):
    return {'v': 1, 'tier': tier, 'owner': 'Тестовая пасека', 'issued': '2020-01-01',
            'expires': expires, 'id': 'NWK-test'}


class KeyTests(unittest.TestCase):
    def test_valid_tiers_and_canonical_payload(self):
        for tier in ('pro', 'lab'):
            key = lic.sign_license_key(payload(tier), TEST_SECRET)
            self.assertEqual(key, lic.sign_license_key(dict(reversed(list(payload(tier).items()))), TEST_SECRET))
            status = lic.verify_license_key(key, TEST_SECRET, '2026-12-11')
            self.assertTrue(status['valid'])
            self.assertEqual(status['tier'], tier)

    def test_tampered_payload_and_signature(self):
        key = lic.sign_license_key(payload(), TEST_SECRET)
        prefix, encoded, signature = key.split('.')
        changed = json.loads(base64.urlsafe_b64decode(encoded + '=' * (-len(encoded) % 4)))
        changed['tier'] = 'lab'
        encoded = base64.urlsafe_b64encode(json.dumps(changed).encode()).decode().rstrip('=')
        self.assertEqual(lic.verify_license_key(f'{prefix}.{encoded}.{signature}', TEST_SECRET)['reason'], 'invalid_signature')
        self.assertFalse(lic.verify_license_key(key, b'wrong-test-secret')['valid'])

    def test_expired_inclusive_end_and_future_issue(self):
        key = lic.sign_license_key(payload(expires='2026-12-11'), TEST_SECRET)
        self.assertTrue(lic.verify_license_key(key, TEST_SECRET, date(2026, 12, 11))['active'])
        status = lic.verify_license_key(key, TEST_SECRET, '2026-12-12')
        self.assertTrue(status['expired'])
        self.assertEqual(status['tier'], 'free')
        self.assertEqual(status['reason'], 'expired')
        self.assertEqual(lic.verify_license_key(key, TEST_SECRET, '2019-01-01')['reason'], 'not_yet_valid')

    def test_missing_secret_and_env(self):
        key = lic.sign_license_key(payload(), TEST_SECRET)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(lic.verify_license_key(key)['reason'], 'missing_signing_secret')
            with self.assertRaises(ValueError):
                lic.sign_license_key(payload())
        with patch.dict(os.environ, {'NEUROWINGS_LICENSE_SECRET': 'temporary-test-value'}):
            self.assertTrue(lic.verify_license_key(lic.sign_license_key(payload()))['valid'])
            self.assertEqual(lic.verify_license_key(key, secret='')['reason'], 'missing_signing_secret')

    def test_malformed_input(self):
        for key in (None, '', 'a.b.c', 'NWLIC1.###.bad', 'NWLIC2.a.' + '0' * 24):
            self.assertFalse(lic.verify_license_key(key, TEST_SECRET)['active'])
        for changes in ({'tier': 'free'}, {'v': True}, {'issued': '2026-02-30'}, {'id': 'x'}, {'expires': '2010-01-01'}):
            with self.assertRaises(ValueError):
                lic.sign_license_key(dict(payload(), **changes), TEST_SECRET)


class ManagerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manager = lic.LicenseManager(self.root / 'license.json', self.root / 'usage.json', TEST_SECRET)

    def test_free_matrix_and_no_write_on_read(self):
        self.assertEqual(self.manager.get_status()['tier'], 'free')
        for feature, tier in lic.FEATURE_TIERS.items():
            allowed, message = self.manager.check_feature(feature)
            self.assertEqual(allowed, tier == 'free')
            if not allowed:
                self.assertIn('Базовый режим остаётся бесплатным', message)
        self.assertFalse(self.manager.check_feature('unknown')[0])
        self.assertFalse(self.manager.license_path.exists())
        self.assertFalse(self.manager.usage_path.exists())

    def test_paid_matrix(self):
        for tier in ('pro', 'lab'):
            self.assertTrue(self.manager.activate_key(lic.sign_license_key(payload(tier), TEST_SECRET))[0])
            for feature, required in lic.FEATURE_TIERS.items():
                self.assertEqual(self.manager.check_feature(feature)[0], tier == 'lab' or required != 'lab')

    def test_quota_limits_and_month_rollover(self):
        for tier, limit in lic.TIER_AI_MONTHLY_QUOTA.items():
            with self.subTest(tier=tier):
                self.manager.clear_key()
                if tier != 'free':
                    self.manager.activate_key(lic.sign_license_key(payload(tier), TEST_SECRET))
                month = {'free': '2026-01', 'pro': '2026-02', 'lab': '2026-03'}[tier]
                self.assertEqual(self.manager.check_ai_quota(month)[:3], (True, 0, limit))
                self.assertEqual(self.manager.consume_ai_quota(limit, month), (True, limit, limit))
                before = self.manager.usage_path.read_bytes()
                self.assertEqual(self.manager.consume_ai_quota(1, month), (False, limit, limit))
                self.assertEqual(self.manager.usage_path.read_bytes(), before)
                self.assertFalse(self.manager.check_ai_quota(month)[0])
                self.assertEqual(self.manager.check_ai_quota('2027-01')[1], 0)

    def test_cold_restart_clear_and_failed_activation(self):
        self.manager.activate_key(lic.sign_license_key(payload(), TEST_SECRET))
        self.manager.consume_ai_quota(3)
        other = lic.LicenseManager(self.manager.license_path, self.manager.usage_path, TEST_SECRET)
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (other.license_path, other.usage_path)}
        self.assertEqual(other.get_status()['ai_used_month'], 3)
        self.assertEqual(other.get_status()['ai_remaining'], 297)
        self.assertFalse(other.activate_key('invalid')[0])
        for path, digest in before.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        other.clear_key()
        self.assertEqual(other.get_status()['tier'], 'free')
        self.assertEqual(other.get_status()['ai_used_month'], 3)
        other.clear_key()

    def test_expiration_and_missing_secret_fallback(self):
        key = lic.sign_license_key(payload(expires='2026-12-11'), TEST_SECRET)
        self.assertTrue(self.manager.activate_key(key, '2026-12-11')[0])
        status = self.manager.get_status('2026-12-12')
        self.assertEqual((status['tier'], status['ai_quota_limit']), ('free', 15))
        self.manager.secret = ''
        self.assertEqual(self.manager.get_status()['reason'], 'missing_signing_secret')
        self.assertTrue(self.manager.check_feature('excel_export')[0])

    def test_corrupt_storage_is_not_rewritten(self):
        for path in (self.manager.license_path, self.manager.usage_path):
            path.write_bytes(b'broken')
        self.assertEqual(self.manager.get_status()['tier'], 'free')
        self.assertEqual(self.manager.check_ai_quota()[1], 0)
        for path in (self.manager.license_path, self.manager.usage_path):
            self.assertEqual(path.read_bytes(), b'broken')

    def test_invalid_counts_months_and_failed_atomic_write(self):
        for value in (0, -1, True, 1.5, '1'):
            with self.assertRaises(ValueError):
                self.manager.consume_ai_quota(value)
        with self.assertRaises(ValueError):
            self.manager.check_ai_quota('2026-13')
        with patch.object(lic.os, 'replace', side_effect=OSError('test')):
            self.assertEqual(self.manager.consume_ai_quota(), (False, 0, 15))
            self.assertFalse(self.manager.activate_key(lic.sign_license_key(payload(), TEST_SECRET))[0])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_concurrent_threads_do_not_overspend(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: self.manager.consume_ai_quota(), range(30)))
        self.assertEqual(sum(result[0] for result in results), 15)
        self.assertEqual(self.manager.get_status()['ai_used_month'], 15)


class ModelTests(unittest.TestCase):
    def test_base_manifest_unchanged_and_optional_specs(self):
        manifest = json.loads((ROOT / 'neurowings/core/model_manifest.json').read_text(encoding='utf-8'))
        self.assertEqual({name: manifest[name] for name in BASE_HASHES}, BASE_HASHES)
        self.assertEqual(set(manifest['optional_v3']), set(models.OPTIONAL_V3_MODEL_SPECS))
        for spec in models.get_optional_model_manifest().values():
            self.assertEqual(spec['sha256'], '')
            self.assertEqual(spec['status'], 'planned')

    def test_empty_directory_and_planned_files(self):
        with tempfile.TemporaryDirectory() as folder:
            status = models.get_optional_model_status(Path(folder))
            self.assertEqual(len(status), 3)
            for name, item in status.items():
                self.assertFalse(item['installed'])
                self.assertFalse(item['verified'])
                self.assertTrue(item['description'])
                path = Path(folder) / name
                self.assertFalse(models.verify_optional_model(path)[0])
                path.write_bytes(b'not executable weights')
                self.assertEqual(models.verify_optional_model(path), (False, 'Веса модели ещё не выпущены в релизном манифесте'))
            for loader in (models.load_pose19_model, models.load_hamuli_model, models.load_caste_quality_model):
                self.assertIsNone(loader(folder))
            for item in models.get_optional_model_status(Path(folder)).values():
                self.assertTrue(item['installed'])
                self.assertFalse(item['verified'])
        with tempfile.TemporaryDirectory() as empty:
            for loader in (models.load_pose19_model, models.load_hamuli_model, models.load_caste_quality_model):
                self.assertIsNone(loader(empty))

    def test_optional_hash_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'renamed.pt'
            path.write_bytes(b'fixture')
            name = models.OPTIONAL_V3_MODEL_SPECS[0]
            for sha, expected in ((hashlib.sha256(b'fixture').hexdigest(), True), ('0' * 64, False), ('bad', False), (None, False)):
                with patch.object(models, 'get_optional_model_manifest', return_value={name: {'sha256': sha}}):
                    self.assertEqual(models.verify_optional_model(path, name)[0], expected)
            self.assertFalse(models.verify_optional_model(path)[0])

    def test_legacy_verifier_still_accepts_matching_hash(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'stage2_best.pth'
            path.write_bytes(b'fixture')
            manifest_path = ROOT / 'neurowings/core/model_manifest.json'
            original_read_text = Path.read_text
            expected_hash = hashlib.sha256(path.read_bytes()).hexdigest()

            def read_manifest_with_windows_default(target, encoding=None, errors=None):
                if target == manifest_path:
                    manifest = json.loads(original_read_text(target, encoding or 'cp1252', errors))
                    manifest[path.name] = expected_hash
                    return json.dumps(manifest)
                return original_read_text(target, encoding, errors)

            with patch.object(Path, 'read_text', new=read_manifest_with_windows_default):
                self.assertIsNone(models.verify_model(path))
                path.write_bytes(b'changed')
                with self.assertRaises(ValueError):
                    models.verify_model(path)

    def test_no_forbidden_dashes(self):
        for relative in ('neurowings/core/licensing.py', 'neurowings/core/models.py',
                         'neurowings/core/model_manifest.json', 'docs/ML_DATASETS_V3.md',
                         'tests/test_v300_licensing_ml_ext.py'):
            text = (ROOT / relative).read_text(encoding='utf-8')
            self.assertNotIn(chr(0x2014), text, relative)
            self.assertNotIn(chr(0x2013), text, relative)


if __name__ == '__main__':
    unittest.main()
