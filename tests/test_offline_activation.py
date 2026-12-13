"""Офлайн-активация на чистом компьютере. Только временные ключи."""
import base64
from contextlib import redirect_stderr, redirect_stdout
from datetime import date, timedelta
from io import StringIO
import json
import os
from pathlib import Path
import runpy
from unittest.mock import patch

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from test_v300_ui_smoke import QTest, Qt, UiSmokeCase

from installer.license_build import prepare_issuer
from neurowings.core import licensing
from neurowings.ui.dialogs import LicenseDialog
from tools import license_owner


def _encode(value):
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _test_key(signer, **changes):
    payload = dict(v=2, tier="lab", owner="Проверка", id="NWK-test",
                   issued="2020-01-01", expires=None)
    payload.update(changes)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    message = "NWLIC2." + _encode(raw.encode())
    return message + "." + _encode(signer.sign(message.encode()))


class OfflineActivationTests(UiSmokeCase):
    def setUp(self):
        super().setUp()
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("NEUROWINGS_LICENSE_SECRET", None)
        os.environ.pop("NEUROWINGS_LICENSE_PUBLIC_KEY", None)
        self.signer = Ed25519PrivateKey.generate()
        self.public = self.signer.public_key().public_bytes_raw()
        self.enterContext(patch.object(licensing, "_ISSUER_PUBLIC_KEY", self.public))

    def test_activate_and_reopen_on_clean_machine(self):
        window = self._window()
        self._action(window, "Тариф и лицензия").trigger()
        dialog = window.findChild(LicenseDialog)
        self.assertIn("Free", dialog.tier_label.text())
        self.assertIn("NWLIC2", dialog.activation_hint.text())
        dialog.key_edit.setText(_test_key(self.signer))
        QTest.mouseClick(dialog.activate_button, Qt.LeftButton)
        self.assertIn("Lab", dialog.tier_label.text(), dialog.status_label.text())
        self.assertIn("1000", dialog.quota_label.text())
        self.assertEqual(dialog.key_edit.text(), "")
        self.assertFalse(window.apiary_db_widget.db.read_only)
        QTest.mouseClick(dialog.close_button, Qt.LeftButton)
        self._close(window)
        window = self._window()
        self.assertFalse(window.apiary_db_widget.db.read_only)
        self._action(window, "Тариф и лицензия").trigger()
        dialog = window.findChild(LicenseDialog)
        self.assertIn("Lab", dialog.tier_label.text())
        QTest.mouseClick(dialog.reset_button, Qt.LeftButton)
        self.assertIn("Free", dialog.tier_label.text())
        self.assertTrue(window.apiary_db_widget.db.read_only)

    def test_pro_tier_expiry_and_bad_replacement(self):
        dialog = LicenseDialog()
        self.addCleanup(self._close, dialog)
        dialog.show()
        expiry = date.today() + timedelta(days=7)
        key = _test_key(self.signer, tier="pro", expires=expiry.isoformat())
        dialog.key_edit.setText(key[:20] + "\n " + key[20:])
        QTest.mouseClick(dialog.activate_button, Qt.LeftButton)
        self.assertIn("Pro", dialog.tier_label.text())
        self.assertIn(expiry.strftime("%d.%m.%Y"), dialog.tier_label.text())
        self.assertIn("300", dialog.quota_label.text())
        manager = dialog.license_manager
        self.assertFalse(manager.check_feature("landmarks_19")[0])
        self.assertTrue(manager.get_status(expiry)["active"])
        self.assertTrue(manager.get_status(expiry + timedelta(days=1))["expired"])
        stored = manager.license_path.read_bytes()
        dialog.key_edit.setText(_test_key(Ed25519PrivateKey.generate()))
        QTest.mouseClick(dialog.activate_button, Qt.LeftButton)
        self.assertIn("проверить ключ", dialog.status_label.text())
        self.assertIn("Pro", dialog.tier_label.text())
        self.assertEqual(manager.license_path.read_bytes(), stored)

    def test_cannot_change_issuer_or_use_old_key_in_public_build(self):
        other = Ed25519PrivateKey.generate()
        os.environ["NEUROWINGS_LICENSE_PUBLIC_KEY"] = "NWPK2." + _encode(other.public_key().public_bytes_raw())
        os.environ["NEUROWINGS_LICENSE_SECRET"] = os.urandom(32).hex()
        old_key = licensing.sign_license_key(dict(v=1, tier="lab", owner="Тест", id="NWK-test",
                                                  issued="2020-01-01", expires=None))
        manager = licensing.LicenseManager()
        self.assertFalse(manager.activate_key(_test_key(other))[0])
        self.assertFalse(manager.activate_key(old_key)[0])
        self.assertFalse(manager.license_path.exists())
        with patch.object(licensing, "_ISSUER_PUBLIC_KEY", b""), patch.object(licensing, "_LOCAL_MODE", False):
            self.assertFalse(manager.activate_key(old_key)[0])
            self.assertFalse(manager.activate_key(_test_key(other))[0])
            dialog = LicenseDialog()
            self.addCleanup(self._close, dialog)
            dialog.show()
            self.assertFalse(dialog.activate_button.isEnabled())
            self.assertIn("Free", dialog.activation_hint.text())

    def test_altered_or_malformed_license(self):
        pro = _test_key(self.signer, tier="pro")
        lab = _test_key(self.signer, tier="lab")
        for key in (
            lab.rsplit(".", 1)[0] + "." + pro.rsplit(".", 1)[1],
            pro + "=", pro[:-1], _test_key(self.signer, v=1), _test_key(self.signer, tier="other"),
            _test_key(self.signer, issued="2026-02-30"), _test_key(self.signer, issued="2099-12-31"),
        ):
            self.assertFalse(licensing.verify_license_key(key, today="2026-12-12")["active"])

    def test_owner_tool_and_public_only_packaging(self):
        private = self.home / "issuer.pem"
        customer = self.home / "client.txt"
        args = ["--private", str(private)]
        output = StringIO()
        with patch.object(license_owner, "getpass", return_value=os.urandom(32).hex()), redirect_stdout(output):
            license_owner.main(args + ["init"])
            original = private.read_bytes()
            self.assertIn(b"ENCRYPTED PRIVATE KEY", original)
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                license_owner.main(args + ["init"])
            self.assertEqual(private.read_bytes(), original)
            license_owner.main(args + ["issue", "--tier", "pro", "--owner", "Тест",
                                       "--out", str(customer), "--perpetual"])
            self.assertEqual(output.getvalue(), "")
            license_owner.main(args + ["public"])
        os.environ["NEUROWINGS_LICENSE_PUBLIC_KEY"] = output.getvalue().strip()
        prepare_issuer(self.home)
        public = runpy.run_path(str(self.home / "_nw_license_issuer.py"))["PUBLIC_KEY"]
        self.assertEqual(len(public), 32)
        os.environ.pop("NEUROWINGS_LICENSE_PUBLIC_KEY")
        private.unlink()
        key = customer.read_text(encoding="ascii")
        with patch.object(licensing, "_ISSUER_PUBLIC_KEY", public):
            self.assertEqual(licensing.verify_license_key(key)["tier"], "pro")

    def test_private_material_is_never_accepted_as_build_input(self):
        os.environ["NEUROWINGS_LICENSE_PUBLIC_KEY"] = "-----BEGIN PRIVATE KEY-----"
        with self.assertRaises(ValueError):
            prepare_issuer(self.home)
        self.assertFalse((self.home / "_nw_license_issuer.py").exists())
        with self.assertRaises(ValueError):
            license_owner._outside_repo(Path(licensing.__file__).resolve().parent / "issuer.pem")
