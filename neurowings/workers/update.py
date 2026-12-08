#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Workers for update checks and downloads."""

from pathlib import Path

from PyQt5.QtCore import QThread, pyqtSignal

from ..core.update_manager import (
    download_update,
    fetch_update_bundle,
    is_newer_version,
    resolve_release_sha256,
)


class UpdateCheckWorker(QThread):
    """Check the update feed and available releases in the background."""

    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, feed_url: str, current_version: str):
        super().__init__()
        self.feed_url = feed_url
        self.current_version = current_version

    def run(self):
        try:
            bundle = fetch_update_bundle(self.feed_url)
            info = dict(bundle["latest"])
            info["available_releases"] = list(bundle.get("releases") or [])
            info["update_available"] = is_newer_version(info["version"], self.current_version)
            self.finished.emit(info)
        except Exception as exc:
            self.error.emit(str(exc))


class UpdateDownloadWorker(QThread):
    """Download the update EXE in the background."""

    progress = pyqtSignal(int, int)
    finished = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, info: dict, destination: Path):
        super().__init__()
        self.update_info = dict(info) if isinstance(info, dict) else info
        self.info = self.update_info
        self.destination = Path(destination)

    def run(self):
        try:
            if isinstance(self.update_info, dict):
                if not self.update_info.get("sha256") and self.update_info.get("sha256_url"):
                    self.update_info = resolve_release_sha256(self.update_info)
                    self.info = self.update_info
            path = download_update(self.update_info, self.destination, progress_callback=self.progress.emit)
            self.finished.emit(str(path))
        except Exception as exc:
            self.error.emit(str(exc))
