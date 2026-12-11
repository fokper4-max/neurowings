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

    completed = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, feed_url: str, current_version: str):
        super().__init__()
        self.feed_url = feed_url
        self.current_version = current_version

    def run(self):
        try:
            bundle = fetch_update_bundle(
                self.feed_url, timeout=4, is_cancelled=self.isInterruptionRequested,
            )
            info = dict(bundle["latest"])
            info["available_releases"] = list(bundle.get("releases") or [])
            info["update_available"] = is_newer_version(info["version"], self.current_version)
            if not self.isInterruptionRequested():
                self.completed.emit(info)
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.error.emit(str(exc))


class UpdateDownloadWorker(QThread):
    """Download the update EXE in the background."""

    progress = pyqtSignal(int, int)
    completed = pyqtSignal(str)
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
                    self.update_info = resolve_release_sha256(
                        self.update_info, timeout=4, is_cancelled=self.isInterruptionRequested,
                    )
                    self.info = self.update_info
            path = download_update(
                self.update_info, self.destination, progress_callback=self.progress.emit,
                timeout=5, is_cancelled=self.isInterruptionRequested,
            )
            if not self.isInterruptionRequested():
                self.completed.emit(str(path))
        except Exception as exc:
            if not self.isInterruptionRequested():
                self.error.emit(str(exc))
