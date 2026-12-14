"""Обновление EXE с устаревшим именем и с занятой папкой загрузки."""
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import torch  # noqa: F401  # До Qt на Windows.
from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QMessageBox
from neurowings.core import update_manager as updater
from neurowings.ui import main_window as ui


class TestUpdateFilename(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.exe = self.home / "NeuroWings-2.7.2.exe"
        self.exe.write_bytes(b"program 2.8.4")
        self.target = self.home / "NeuroWings-2.8.4.exe"
        self.enterContext(patch.object(Path, "home", return_value=self.home))
        self.enterContext(patch.dict(os.environ, {
            "NEUROWINGS_DISABLE_AUTO_AI": "1", "YOLO_OFFLINE": "true",
            "HOME": str(self.home), "USERPROFILE": str(self.home),
            "LOCALAPPDATA": str(self.home), "APPDATA": str(self.home),
        }))
        self.enterContext(patch.object(tempfile, "gettempdir", return_value=str(self.home)))

    def test_browser_duplicate_and_existing_file(self):
        old = self.home / "NeuroWings-2.7.2 (1).exe"
        self.assertEqual(updater.resolve_updated_exe_path(old, "v2.8.4"), self.target)
        self.target.write_bytes(b"another program")
        numbered = self.home / "NeuroWings-2.8.4 (1).exe"
        self.assertEqual(updater.resolve_updated_exe_path(self.exe, "2.8.4"), numbered)
        self.assertEqual(updater.resolve_updated_exe_path(numbered, "2.8.4"), numbered)
        self.assertEqual(self.target.read_bytes(), b"another program")

    def test_running_exe_with_wrong_version_in_name(self):
        self.target.write_bytes(b"existing file")
        window = self.show_updater()
        self.assertIn(self.exe.name, window.lbl_update_current_ver.text())
        self.assertIn("2.8.4", window.lbl_update_current_ver.text())
        self.assertTrue(window.btn_copy_versioned_exe.isVisible())
        with patch.object(QMessageBox, "information") as note:
            QTest.mouseClick(window.btn_copy_versioned_exe, Qt.LeftButton)
        copy = self.home / "NeuroWings-2.8.4 (1).exe"
        self.assertEqual(copy.read_bytes(), b"program 2.8.4")
        self.assertIn(copy.name, note.call_args.args[2])
        self.assertEqual(self.exe.read_bytes(), b"program 2.8.4")
        self.assertEqual(self.target.read_bytes(), b"existing file")
        self.assertFalse(window.btn_copy_versioned_exe.isEnabled())

    def test_old_shortcut_and_new_file_are_both_preserved(self):
        other = self.home / "NeuroWings-2.9.0.exe"
        other.write_bytes(b"unrelated file")
        win = self.show_updater()
        info = {
            "version": "2.9.0", "update_available": True, "source": "github",
            "download_url": "https://github.com/example/releases/download/v2.9.0/test.exe",
        }
        win._on_update_check_finished(info)
        with patch.object(win, "_start_update_download") as download:
            QTest.mouseClick(win.btn_install_update, Qt.LeftButton)
            download.assert_called_once_with(info)
            with patch.object(QMessageBox, "question", return_value=QMessageBox.No) as ask:
                QTest.mouseClick(win.btn_install_selected_version, Qt.LeftButton)
                self.assertIn("NeuroWings-2.9.0 (1).exe", ask.call_args.args[2])
                self.assertIn("ярлык", ask.call_args.args[2].lower())
            self.assertEqual(download.call_count, 1)
        with patch.object(QMessageBox, "question", return_value=QMessageBox.Yes) as ask, \
                patch.object(ui, "launch_windows_update_script") as launch, \
                patch.object(win, "close", return_value=False):
            win._on_update_download_finished(str(self.home / "download.exe"), info)
        script, dest = launch.call_args.args
        self.assertEqual(dest.name, "NeuroWings-2.9.0 (1).exe")
        self.assertIn(dest.name, ask.call_args.args[2])
        code = script.read_text(encoding="utf-8-sig")
        self.assertIn("$keepOldExe = $true", code)
        self.assertIn("$removeOldExe = $false", code)
        self.assertIn("[System.IO.File]::Copy($source, $target, $false)", code)
        self.assertEqual(other.read_bytes(), b"unrelated file")

    def test_newer_local_build_is_not_called_latest_public_release(self):
        win = self.show_updater()
        with patch.object(QMessageBox, "information") as note:
            win._on_update_check_finished({"version": "2.8.1", "update_available": False}, manual=True)
        self.assertIn("новее", win.lbl_update_latest_ver.text())
        self.assertIn("новее", note.call_args.args[2])
        self.assertFalse(win.btn_install_update.isEnabled())

    def test_check_dropdown_ignore_banner_and_releases(self):
        win = self.show_updater()
        latest = {
            "version": "2.9.0", "source": "github",
            "download_url": "https://github.com/example/releases/download/v2.9.0/test.exe",
        }
        older = dict(latest, version="2.7.2")
        bundle = {"latest": latest, "releases": [latest, older]}
        with patch("neurowings.workers.update.fetch_update_bundle", return_value=bundle), \
                patch.object(QMessageBox, "question", return_value=QMessageBox.No):
            QTest.mouseClick(win.btn_check_update_tab, Qt.LeftButton)
            for _ in range(100):
                QTest.qWait(10)
                if win._update_check_worker is None:
                    break
            self.assertIsNone(win._update_check_worker)
        self.assertIn("2.9.0", win.lbl_update_latest_ver.text())
        self.assertTrue(win.update_banner.isVisible())
        self.assertIn(self.exe.name, win.lbl_update_current_ver.text())
        with patch.object(win, "_start_update_download") as download:
            QTest.mouseClick(win.btn_update_banner, Qt.LeftButton)
            self.assertEqual(download.call_args.args[0]["version"], "2.9.0")
        QTest.keyClick(win.combo_update_versions, Qt.Key_End)
        self.assertIn("Откат", win.btn_install_selected_version.text())
        self.assertIn("2.7.2", win.btn_install_selected_version.text())
        box = win.chk_ignore_latest_update
        QTest.mouseClick(box, Qt.LeftButton, pos=box.rect().topLeft() + QPoint(8, box.height() // 2))
        self.assertEqual(updater.load_update_prefs()["ignored_version"], "2.9.0")
        self.assertFalse(win.update_banner.isVisible())
        QTest.mouseClick(box, Qt.LeftButton, pos=box.rect().topLeft() + QPoint(8, box.height() // 2))
        self.assertFalse(updater.load_update_prefs().get("ignored_version"))
        with patch.object(ui.QDesktopServices, "openUrl") as opener:
            QTest.mouseClick(win.btn_open_github_releases, Qt.LeftButton)
            self.assertEqual(opener.call_args.args[0].toString(), ui.APP_GITHUB_RELEASES_HTML_URL)

    def test_file_appears_while_copying(self):
        copy = updater.shutil.copyfile

        def concurrent_copy(source, destination):
            copy(source, destination)
            self.target.write_bytes(b"arrived during copy")

        with patch.object(updater.shutil, "copyfile", side_effect=concurrent_copy):
            with self.assertRaises(FileExistsError):
                updater.copy_versioned_exe(self.exe, "2.8.4")
        self.assertEqual(self.target.read_bytes(), b"arrived during copy")
        self.assertEqual(self.exe.read_bytes(), b"program 2.8.4")
        self.assertEqual(list(self.home.glob("*.part")), [])

    @unittest.skipUnless(os.name == "nt", "Проверка скрипта обновления на Windows")
    def test_native_script_launches_new_exe_and_keeps_old_shortcut_target(self):
        # Крошечное приложение пишет в рабочую папку только подтверждение запуска.
        source = self.home / "download.exe"
        stub = (
            'public class Demo { public static void Main() { '
            'System.IO.File.WriteAllText("started.txt", "ok"); '
            'System.Threading.Thread.Sleep(3000); } }'
        )
        shell = ["powershell.exe", "-NoProfile", "-NonInteractive"]
        subprocess.run(
            [*shell, "-Command", f"$ErrorActionPreference='Stop'; Add-Type -TypeDefinition '{stub}' "
             "-OutputAssembly download.exe -OutputType ConsoleApplication"],
            cwd=self.home, check=True, timeout=30,
        )
        expected = source.read_bytes()
        script = updater.create_windows_update_script(source, self.target, 0, old_exe_to_keep=self.exe)
        subprocess.run(
            [*shell, "-ExecutionPolicy", "RemoteSigned", "-File", str(script)],
            cwd=self.home, check=True, timeout=45,
        )
        # Дождаться выхода демонстрационной программы до удаления временной папки.
        time.sleep(3)
        self.assertEqual((self.home / "started.txt").read_text(encoding="utf-8-sig"), "ok")
        self.assertEqual(self.target.read_bytes(), expected)
        self.assertEqual(self.exe.read_bytes(), b"program 2.8.4")
        self.assertFalse(source.exists())

    def show_updater(self):
        self.app = QApplication.instance() or QApplication([])
        self.enterContext(patch.object(ui, "APP_VERSION", "2.8.4"))
        fake_sys = self.enterContext(patch.object(ui, "sys", wraps=ui.sys))
        fake_sys.executable, fake_sys.frozen, fake_sys.platform = str(self.exe), True, "win32"
        self.enterContext(patch.object(ui.MainWindow, "_load_models"))
        self.enterContext(patch.object(ui.MainWindow, "_load_gpt_config"))
        self.enterContext(patch.object(ui.MainWindow, "_auto_check_for_updates"))
        win = ui.MainWindow()
        win._skip_unsaved_prompt = True
        self.addCleanup(win.close)
        win.show()
        index = win.tab_widget.indexOf(win.update_tab)
        bar = win.tab_widget.tabBar()
        QTest.mouseClick(bar, Qt.LeftButton, pos=bar.tabRect(index).center())
        self.app.processEvents()
        self.assertIs(win.tab_widget.currentWidget(), win.update_tab)
        return win
