"""Проверка прав при записи TPS из рабочего окна NeuroWings."""

import json
import os
import shutil
from contextlib import contextmanager, nullcontext
from unittest.mock import Mock, patch

from test_v300_ui_smoke import Image, PngImagePlugin, QFileDialog, QMessageBox, UiSmokeCase

from neurowings.core.licensing import LicenseManager, require_tps19_write_access


TPS19_BYTES = b"LM=19\r\n" + b"".join(f"{i}.25 {2 * i}.75\r\n".encode("ascii") for i in range(19))


class Tps19WriteTests(UiSmokeCase):
    def _import_drawwing(self):
        self._activate_lab()
        window = self._window()
        path = self.home / "source.dw.png"
        points = [(10 + 3 * i, 20 + 7 * (i % 5)) for i in range(19)]
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("landmarks", " ".join(str(v) for point in points for v in point))
        Image.new("RGB", (240, 160), "white").save(path, pnginfo=metadata)
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            self._action(window, "Импорт 19 точек").trigger()
        self.assertEqual(window.current_image.path, path)
        self.assertEqual(len(window.current_image.wings[0].points_19), 19)
        self.assertFalse(path.with_suffix(".tps").exists())
        return window, path

    def _clear_lab(self):
        LicenseManager().clear_key()
        self.assertFalse(LicenseManager().check_feature("landmarks_19")[0])

    def _open_owned_on_free(self):
        window, scan = self._import_drawwing()
        self._action(window, "Сохранить TPS").trigger()
        tps = scan.with_suffix(".tps")
        original = tps.read_bytes()
        self.assertIn(b"LM=19", original.splitlines())
        self._close(window)
        self._clear_lab()
        window = self._window()
        window._load_file_paths([scan])
        self.assertEqual(window.current_image.landmark_mode, 19)
        self.assertFalse(window.current_image.is_external_tps)
        self.assertEqual(tps.read_bytes(), original)
        return window, tps, original

    def test_save_after_lab_removal_creates_no_tps19(self):
        window, scan = self._import_drawwing()
        self._clear_lab()
        self._action(window, "Сохранить TPS").trigger()
        self.assertFalse(scan.with_suffix(".tps").exists())

    def test_move_after_lab_removal_creates_no_tps19(self):
        window, scan = self._import_drawwing()
        self._clear_lab()
        wing = window.current_image.wings[0]
        x, y = wing.points[0].x + 2.25, wing.points[0].y + 3.5
        window.view.point_moved.emit(0, 0, x, y)
        self.assertEqual((wing.points[0].x, wing.points[0].y), (x, y))
        self.assertFalse(scan.with_suffix(".tps").exists())
        self.assertTrue(window.current_image.is_modified)

    def test_open_and_mirror_on_free_preserve_owned_tps19_and_scan(self):
        window, tps, original = self._open_owned_on_free()
        scan = window.current_image.path
        scan_bytes = scan.read_bytes()
        self._action(window, "Отразить скан по горизонтали").trigger()
        self.assertEqual(tps.read_bytes(), original)
        self.assertEqual(scan.read_bytes(), scan_bytes)
        self.assertFalse(window.current_image.is_mirrored)
        self.assertFalse(tps.with_suffix(".tps.bak").exists())

    def test_edit_and_save_all_on_free_preserve_owned_tps19(self):
        window, tps, original = self._open_owned_on_free()
        point = window.current_image.wings[0].points[0]
        window.view.point_moved.emit(0, 0, point.x + 5.5, point.y + 2)
        self.assertEqual(tps.read_bytes(), original)
        self._action(window, "Сохранить все TPS").trigger()
        self.assertEqual(tps.read_bytes(), original)
        self.assertTrue(window.current_image.is_modified)

    def test_lab_removed_during_overwrite_confirmation_preserves_external_tps19(self):
        self._activate_lab()
        window = self._window()
        tps, _ = self._open_scan19(window, owned=False)
        original = tps.read_bytes()
        point = window.current_image.wings[0].points[0]
        window.view.point_moved.emit(0, 0, point.x + 4, point.y + 2)
        with patch("neurowings.ui.main_window.QMessageBox") as boxes:
            dialog = boxes.return_value
            overwrite = Mock()
            dialog.addButton.side_effect = [Mock(), overwrite, Mock()]
            dialog.clickedButton.return_value = overwrite
            dialog.exec_.side_effect = self._clear_lab
            self._action(window, "Сохранить TPS").trigger()
            dialog.exec_.assert_called_once()
        self.assertEqual(tps.read_bytes(), original)
        self.assertFalse(tps.with_suffix(".tps.bak").exists())

    def test_lab_removed_during_mirror_install_preserves_original_files(self):
        window, scan = self._import_drawwing()
        self._action(window, "Сохранить TPS").trigger()
        tps = scan.with_suffix(".tps")
        window._load_file_paths([scan])
        self.assertFalse(window.current_image.is_external_tps)
        originals = {path: path.read_bytes() for path in (tps, scan, tps.with_suffix(".nw.json"))}
        # Отзыв во время подготовки копий и после замены первого файла (до TPS).
        for operation, original, trigger in (
            ("shutil.copy2", shutil.copy2, lambda target: target.name == "restore-0"),
            ("os.replace", os.replace, lambda target: target == scan),
        ):
            with self.subTest(operation=operation):
                self._activate_lab()

                def write_then_revoke(source, destination):
                    result = original(source, destination)
                    if trigger(destination):
                        self._clear_lab()
                    return result

                with patch("neurowings.core.image_orientation." + operation, side_effect=write_then_revoke):
                    self._action(window, "Отразить скан по горизонтали").trigger()
                self.assertFalse(LicenseManager().check_feature("landmarks_19")[0])
                for path, content in originals.items():
                    self.assertEqual(path.read_bytes(), content, path.name)
                self.assertFalse(window.current_image.is_mirrored)

    def test_lab_removed_during_tps19_write_preserves_existing_file(self):
        from neurowings.core.landmarks19 import save_tps19

        self._activate_lab()
        tps = self.home / "sample.tps"
        points = [(i, i + 2) for i in range(19)]
        save_tps19([points], tps)
        original = tps.read_bytes()
        sync = os.fsync

        def sync_then_revoke(fd):
            sync(fd)
            self._clear_lab()

        points[0] = (2.5, 3.75)
        with patch("neurowings.core.landmarks19.os.fsync", side_effect=sync_then_revoke):
            with self.assertRaises(PermissionError):
                save_tps19([points], tps, create_backup=True)
        self.assertEqual(tps.read_bytes(), original)
        self.assertFalse(tps.with_suffix(".tps.bak").exists())

    def test_free_writers_preserve_existing_tps19_even_with_classic_input(self):
        from neurowings.core.data_models import ImageData
        from neurowings.core.landmarks19 import save_tps19
        from neurowings.core.tps_io import save_tps_from_image

        window, tps, original = self._open_owned_on_free()
        image = window.current_image
        classic = ImageData(image.path, width=image.width, height=image.height)
        classic.wings = image.wings
        for mode, write in (
            ("19", lambda path: save_tps_from_image(image, path)),
            ("classic", lambda path: save_tps_from_image(classic, path)),
            ("export", lambda path: save_tps19([[(1, 2)] * 19], path)),
        ):
            with self.subTest(mode=mode):
                target = self.home / (mode + ".tps")
                target.write_bytes(original)
                with self.assertRaises(PermissionError):
                    write(target)
                self.assertEqual(target.read_bytes(), original)

    def test_saving_family_details_on_free_preserves_tps19(self):
        window, tps, original = self._open_owned_on_free()
        window.analysis_widget.queen_number_changed.emit("17")
        project = json.loads(tps.with_suffix(".nw.json").read_text(encoding="utf-8"))
        self.assertEqual(project["queen_number"], "17")
        self.assertEqual(tps.read_bytes(), original)

    def _classic_scan(self, window, name, existing_tps=False):
        from neurowings.core.data_models import Wing, WingPoint

        scan = self.home / (name + ".png")
        Image.new("RGB", (240, 160)).save(scan)
        window._load_file_paths([scan])
        image = window.current_image
        image.wings = [Wing(points=[WingPoint(5 + 15 * i, 20 + 7 * (i % 3)) for i in range(8)])]
        tps = scan.with_suffix(".tps")
        if existing_tps:
            image.wings.append(Wing(points=[WingPoint(9 + 15 * i, 40 + 7 * (i % 3)) for i in range(8)]))
            self.assertTrue(window._save_tps(image))
            self.assertEqual(tps.read_bytes().splitlines()[0], b"LM=16")
            image.wings.pop()
        else:
            self.assertFalse(tps.exists())
        image.is_modified = True
        return image, tps

    @staticmethod
    def _allow_concurrent_replace(tps):
        if os.name != "nt":
            return nullcontext()

        import _winapi
        import msvcrt

        open_fd = os.open

        def open_shared(path, flags, *args, **kwargs):
            if os.fspath(path) != str(tps) or flags != (os.O_RDWR | os.O_BINARY):
                return open_fd(path, flags, *args, **kwargs)
            # В тесте разрешаем Windows переименовать файл с открытым дескриптором.
            share_read_write_delete = 1 | 2 | 4
            handle = _winapi.CreateFile(str(tps), _winapi.GENERIC_READ | _winapi.GENERIC_WRITE,
                                        share_read_write_delete, 0, _winapi.OPEN_EXISTING, 0, 0)
            try:
                return msvcrt.open_osfhandle(handle, flags)
            except OSError:
                _winapi.CloseHandle(handle)
                raise

        return patch("neurowings.core.tps_io.os.open", side_effect=open_shared)

    @contextmanager
    def _install_replacement(self, tps, stage):
        from neurowings.core import tps_io

        incoming = tps.with_suffix(".incoming")
        incoming.write_bytes(TPS19_BYTES)

        def replace_open_target():
            try:
                incoming.replace(tps)
            except PermissionError as exc:
                if os.name != "nt" or exc.winerror not in (5, 32):
                    raise
                # Windows разрешает переименовать открытый файл, но может
                # запретить замену поверх него. Оба переноса заканчиваются
                # до следующей операции приложения с файлом.
                tps.replace(tps.with_suffix(".displaced"))
                incoming.replace(tps)

        if stage == "publish_without_links":
            def unavailable_link(source, destination):
                incoming.replace(destination)
                raise OSError("Нет жёстких ссылок")

            with patch.object(tps_io.os, "link", side_effect=unavailable_link):
                yield
        elif stage == "publish":
            link = os.link
            replace = os.replace

            def insert_before(operation, source, destination):
                if os.fspath(destination) == str(tps):
                    replace(incoming, tps)
                return operation(source, destination)

            with (
                patch.object(tps_io.os, "link", side_effect=lambda *args: insert_before(link, *args)),
                patch.object(tps_io.os, "replace", side_effect=lambda *args: insert_before(replace, *args)),
            ):
                yield
        elif stage == "after_read":
            inspect_lines = tps_io._inspect_tps_lines

            def inspect(lines):
                result = inspect_lines(lines)
                if incoming.exists():
                    self.assertEqual(result["landmark_mode"], 8)
                    replace_open_target()
                return result

            # Окно тоже читает TPS. Меняем файл только после разбора в самой записи.
            def save(*args, **kwargs):
                with patch.object(tps_io, "_inspect_tps_lines", side_effect=inspect):
                    return tps_io.save_tps_from_image(*args, **kwargs)

            with self._allow_concurrent_replace(tps), patch("neurowings.ui.main_window.save_tps_from_image", side_effect=save):
                yield
        else:
            sync_target = tps if stage == "during_write" else tps.with_suffix(".tps.bak")
            sync = os.fsync

            def sync_and_replace(fd):
                sync(fd)
                if incoming.exists() and sync_target.exists() and os.path.samestat(os.fstat(fd), sync_target.stat()):
                    replace_open_target()

            with self._allow_concurrent_replace(tps), patch.object(tps_io.os, "fsync", side_effect=sync_and_replace):
                yield
        self.assertFalse(incoming.exists(), f"Не достигнут момент подмены: {stage}")

    def _run_save_handler(self, window, image, handler):
        if handler == "_confirm_close":
            # Qt уже использует offscreen. Включаем обычный вопрос о сохранении.
            confirm = window._confirm_close

            answers = []

            def confirm_and_record():
                result = confirm()
                answers.append(result)
                return result

            with (
                patch.dict(os.environ),
                patch.object(QMessageBox, "question", return_value=QMessageBox.Save) as ask,
                patch.object(window, "_confirm_close", side_effect=confirm_and_record),
            ):
                os.environ.pop("QT_QPA_PLATFORM")
                self.assertIs(window.close(), False)
                ask.assert_called_once()
            self.assertEqual(len(answers), 1)
            self.assertIs(answers[0], False)
            self.assertTrue(window.isVisible())
        elif handler == "_save_all":
            self.assertIs(window._save_all(), False)
            self.assertIn("не удалось сохранить", window.statusBar().currentMessage().lower())
        else:
            self.assertIs(getattr(window, handler)(image), False)

    def test_free_preserves_late_tps19_in_each_save_handler(self):
        self.assertFalse(LicenseManager().check_feature("landmarks_19")[0])
        for stage in ("publish", "publish_without_links", "after_read", "during_write"):
            window = self._window()
            for handler in ("_save_tps", "_auto_save_tps", "_save_all", "_confirm_close"):
                with self.subTest(stage=stage, handler=handler):
                    image, tps = self._classic_scan(
                        window, f"{handler}-{stage}", existing_tps=stage in ("after_read", "during_write")
                    )
                    window.statusBar().clearMessage()
                    with self._install_replacement(tps, stage), patch(
                        "neurowings.core.tps_io.require_tps19_write_access", wraps=require_tps19_write_access
                    ) as check:
                        self._run_save_handler(window, image, handler)
                    check.assert_called()
                    self.assertEqual(tps.read_bytes(), TPS19_BYTES)
                    self.assertTrue(image.is_modified)
                    self.assertNotIn("💾 Сохранено", window.statusBar().currentMessage())
                    self.assertFalse(tps.with_suffix(".tps.bak").exists())
                    self.assertEqual(list(self.home.glob(tps.name + ".*.tmp")), [])

    def test_lab_preserves_late_tps19_while_backing_up_classic_file(self):
        from neurowings.core.tps_io import save_tps_from_image

        self._activate_lab()
        window = self._window()
        image, tps = self._classic_scan(window, "backup", existing_tps=True)
        original = tps.read_bytes()
        with (
            self._install_replacement(tps, "backup"),
            patch("neurowings.core.tps_io.require_tps19_write_access", wraps=require_tps19_write_access) as check,
            self.assertRaisesRegex(OSError, "изменён извне"),
        ):
            save_tps_from_image(image, tps, create_backup=True)
        check.assert_called()
        self.assertEqual(tps.read_bytes(), TPS19_BYTES)
        self.assertEqual(tps.with_suffix(".tps.bak").read_bytes(), original)

    def test_lab_backup_match_metadata_preserves_concurrent_tps19(self):
        from neurowings.core.tps_io import save_tps_from_image

        self._activate_lab()
        image, target = self._classic_scan(self._window(), "backup-match-metadata", existing_tps=True)
        original = target.read_bytes()
        incoming = TPS19_BYTES.ljust(len(original), b" ")
        self.assertEqual(len(incoming), len(original))
        initial = target.stat()
        copy = shutil.copyfileobj

        def edit_during_backup(source, backup):
            copy(source, backup)
            target.write_bytes(incoming)
            os.utime(target, ns=(initial.st_atime_ns, initial.st_mtime_ns))
            current = target.stat()
            self.assertTrue(os.path.samestat(initial, current))
            self.assertEqual((current.st_size, current.st_mtime_ns), (initial.st_size, initial.st_mtime_ns))

        with (
            patch.object(shutil, "copyfileobj", side_effect=edit_during_backup) as copied,
            patch.object(os, "ftruncate", wraps=os.ftruncate) as truncate,
            self.assertRaisesRegex(OSError, "изменён извне"),
        ):
            save_tps_from_image(image, target, create_backup=True)
        copied.assert_called_once()
        truncate.assert_not_called()
        self.assertEqual(target.read_bytes(), incoming)
        self.assertEqual(target.with_suffix(".tps.bak").read_bytes(), original)

    def test_lab_confirmed_overwrite_preserves_replacement_during_backup(self):
        self._activate_lab()
        window = self._window()
        image, tps = self._classic_scan(window, "confirmed-backup", existing_tps=True)
        original = tps.read_bytes()
        image.is_external_tps = True
        with (
            self._install_replacement(tps, "backup"),
            patch("neurowings.ui.main_window.QMessageBox") as boxes,
        ):
            dialog = boxes.return_value
            overwrite = Mock()
            dialog.addButton.side_effect = [Mock(), overwrite, Mock()]
            dialog.clickedButton.return_value = overwrite
            self.assertIs(window._save_tps(image), False)
            dialog.exec_.assert_called_once()
        self.assertTrue(image.is_modified)
        self.assertEqual(tps.read_bytes(), TPS19_BYTES)
        self.assertEqual(tps.with_suffix(".tps.bak").read_bytes(), original)

    def test_free_continues_to_save_classic_tps(self):
        window = self._window()
        scan = self.home / "classic.png"
        Image.new("RGB", (240, 160), "white").save(scan)
        window._load_file_paths([scan])
        window.act_mode_add.trigger()
        for i in range(8):
            window.view.scene_clicked.emit(5 + i * 15, 20 + (i % 3) * 7)
        self._action(window, "Сохранить TPS").trigger()
        tps = scan.with_suffix(".tps")
        self.assertEqual(tps.read_bytes().splitlines()[0], b"LM=8")
        original = tps.read_bytes()
        window.view.point_moved.emit(0, 0, 20, 45)
        self.assertNotEqual(tps.read_bytes(), original)

    def test_create_without_hard_links_respects_exclusive_creation(self):
        from neurowings.core.tps_io import save_tps_from_image

        image, target = self._classic_scan(self._window(), "exclusive")
        with patch("neurowings.core.tps_io.os.link", side_effect=OSError("Нет жёстких ссылок")) as link:
            save_tps_from_image(image, target)
            link.assert_called_once()
        self.assertEqual(target.read_bytes().splitlines()[0], b"LM=8")

        concurrent = self.home / "concurrent.tps"

        def link_unsupported(source, destination):
            concurrent.write_bytes(TPS19_BYTES)
            raise OSError("Нет жёстких ссылок")

        for lab, error in ((False, PermissionError), (True, FileExistsError)):
            with self.subTest(lab=lab):
                if lab:
                    self._activate_lab()
                with patch("neurowings.core.tps_io.os.link", side_effect=link_unsupported):
                    with self.assertRaises(error):
                        save_tps_from_image(image, concurrent)
                self.assertEqual(concurrent.read_bytes(), TPS19_BYTES)
                concurrent.unlink()
        self.assertEqual(list(self.home.glob("*.tmp")), [])

    def test_no_link_uses_native_exclusive_rename_on_supported_systems(self):
        from neurowings.core import tps_io

        payload = b"LM=0\r\n"
        target = self.home / "Проба.tps"
        for system, symbol in (("darwin", "renamex_np"), ("linux", "renameat2")):
            with self.subTest(system=system):
                libc = Mock(spec=[symbol])

                def rename(*args):
                    if system == "darwin":
                        src, dst, flags = args
                        self.assertEqual(flags, 0x00000004)
                    else:
                        src_dir, src, dst_dir, dst, flags = args
                        self.assertEqual((src_dir, dst_dir, flags), (-100, -100, 1))
                    self.assertEqual(dst, os.fsencode(target))
                    with open(src, "rb") as staged:
                        self.assertEqual(staged.read(), payload)
                    self.assertFalse(target.exists())
                    os.rename(src, dst)
                    return 0

                native = getattr(libc, symbol)
                native.side_effect = rename
                with (
                    patch.object(tps_io.sys, "platform", system),
                    patch.object(tps_io.ctypes, "CDLL", return_value=libc),
                    patch.object(os, "link", side_effect=OSError("Нет жёстких ссылок")),
                ):
                    tps_io._publish_new_tps(target, payload)
                native.assert_called_once()
                self.assertEqual(target.read_bytes(), payload)
                target.unlink()

    def test_exclusive_fallback_preserves_file_filled_before_lock(self):
        from neurowings.core import tps_io

        image, target = self._classic_scan(self._window(), "fallback")
        open_fd = os.open

        def create_then_fill(path, flags, *args):
            fd = open_fd(path, flags, *args)
            if path == target and flags & os.O_EXCL:
                target.write_bytes(TPS19_BYTES)
            return fd

        with (
            patch.object(tps_io.os, "link", side_effect=OSError("Нет жёстких ссылок")),
            patch.object(tps_io, "_rename_noreplace", return_value=False),
            patch.object(tps_io.os, "open", side_effect=create_then_fill),
            self.assertRaises(PermissionError),
        ):
            tps_io.save_tps_from_image(image, target)
        self.assertEqual(target.read_bytes(), TPS19_BYTES)
        self.assertEqual(list(self.home.glob("*.tmp")), [])

    def test_in_place_edit_during_payload_build_preserves_new_bytes(self):
        from neurowings.core.data_models import Wing
        from neurowings.core.tps_io import save_tps_from_image

        image, target = self._classic_scan(self._window(), "in-place", existing_tps=True)
        for mode, incoming, error in (
            ("classic", b"LM=0\nCOMMENT=edited\n", OSError),
            ("19", TPS19_BYTES, PermissionError),
        ):
            with self.subTest(mode=mode):
                initial = target.stat()
                get_points = Wing.get_active_points

                def edit_then_get_points(wing):
                    target.write_bytes(incoming)
                    return get_points(wing)

                with patch.object(Wing, "get_active_points", edit_then_get_points):
                    with self.assertRaises(error):
                        save_tps_from_image(image, target)
                self.assertTrue(os.path.samestat(initial, target.stat()))
                self.assertEqual(target.read_bytes(), incoming)

    def test_failed_sync_restores_original_tps_on_same_file(self):
        from neurowings.core.tps_io import save_tps_from_image

        image, target = self._classic_scan(self._window(), "restore", existing_tps=True)
        original = target.read_bytes()
        initial = target.stat()
        sync = os.fsync
        failed = False

        def fail_first_target_sync(fd):
            nonlocal failed
            if not failed and os.path.samestat(initial, os.fstat(fd)):
                failed = True
                raise OSError("Ошибка записи TPS")
            sync(fd)

        with patch("neurowings.core.tps_io.os.fsync", side_effect=fail_first_target_sync):
            with self.assertRaisesRegex(OSError, "Ошибка записи TPS"):
                save_tps_from_image(image, target)
        self.assertTrue(failed)
        self.assertTrue(os.path.samestat(initial, target.stat()))
        self.assertEqual(target.read_bytes(), original)

    def test_backup_cannot_be_a_second_name_for_the_original(self):
        from neurowings.core.tps_io import save_tps_from_image

        image, target = self._classic_scan(self._window(), "linked-backup", existing_tps=True)
        original = target.read_bytes()
        backup = target.with_suffix(".tps.bak")
        os.link(target, backup)
        with self.assertRaisesRegex(OSError, "резервн"):
            save_tps_from_image(image, target, create_backup=True)
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(backup.read_bytes(), original)

    def test_existing_and_exclusive_writes_hold_flock(self):
        try:
            import fcntl
        except ImportError:
            self.skipTest("На этой платформе недоступен flock")
        from neurowings.core import tps_io

        window = self._window()
        write_and_sync = tps_io._write_and_sync
        lock_flags = fcntl.LOCK_EX | fcntl.LOCK_NB
        for existing in (True, False):
            with self.subTest(existing=existing):
                image, target = self._classic_scan(window, f"flock-{existing}", existing_tps=existing)
                checked = False

                def check_lock_and_write(fd, payload):
                    nonlocal checked
                    if target.exists() and os.path.samestat(target.stat(), os.fstat(fd)):
                        with target.open("r+b") as other, self.assertRaises(BlockingIOError):
                            fcntl.flock(other, lock_flags)
                        checked = True
                    write_and_sync(fd, payload)

                with (
                    patch.object(tps_io.os, "link", side_effect=OSError("Нет жёстких ссылок")),
                    patch.object(tps_io, "_rename_noreplace", return_value=False),
                    patch.object(tps_io, "_write_and_sync", side_effect=check_lock_and_write),
                ):
                    tps_io.save_tps_from_image(image, target)
                self.assertTrue(checked)
                with target.open("r+b") as other:
                    fcntl.flock(other, lock_flags)
